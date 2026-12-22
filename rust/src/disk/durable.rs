//! Every durability barrier (`fsync` / `fdatasync`) in the crate goes through here.
//!
//! [`set_fsync_enabled`]`(false)` turns all of them off process-wide: WAL appends, checkpoints,
//! index / payload / manifest writes and directory syncs (stronger than
//! [`crate::FsyncPolicy::None`], which still syncs on checkpoint). Files stay byte-identical and
//! crash-*consistent* (checksums, atomic renames), but not crash-*durable*: an OS crash or power
//! loss can lose recent writes. For test suites and throwaway runs. The cost while enabled is
//! one relaxed atomic load per barrier.
//!
//! The `test-nosync` feature (enabled only for this crate's own test builds via a self
//! dev-dependency, never for release builds or wheels) makes "off" the default: within one
//! process the page cache is coherent, so no in-process test can observe a barrier.

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(!cfg!(feature = "test-nosync"));

/// Enable (default) or disable every fsync / fdatasync barrier, process-wide.
pub fn set_fsync_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

/// Whether durability barriers are currently issued.
#[must_use]
pub fn fsync_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Test builds only: let the next `ok_before` barriers succeed, then fail exactly one with an
/// injected I/O error (`None` disarms). Returns the previous setting (`None` once an armed
/// failure fired). Exercises the poisoning paths.
#[cfg(feature = "test-nosync")]
pub fn inject_sync_failure(ok_before: Option<u64>) -> Option<u64> {
    std::mem::replace(
        &mut *INJECT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        ok_before,
    )
}

#[cfg(feature = "test-nosync")]
static INJECT: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// Test builds only: every barrier sleeps `ms` milliseconds first (0 disarms). Returns the
/// previous setting. Makes a sync long enough to observe who waits for it.
#[cfg(feature = "test-nosync")]
pub fn inject_sync_delay_ms(ms: u64) -> u64 {
    DELAY_MS.swap(ms, Ordering::Relaxed)
}

#[cfg(feature = "test-nosync")]
static DELAY_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(feature = "test-nosync")]
fn injected() -> io::Result<()> {
    let delay = DELAY_MS.load(Ordering::Relaxed);
    if delay > 0 {
        std::thread::sleep(std::time::Duration::from_millis(delay));
    }
    let mut g = INJECT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match *g {
        Some(0) => {
            *g = None;
            Err(io::Error::other("injected sync failure"))
        }
        Some(n) => {
            *g = Some(n - 1);
            Ok(())
        }
        None => Ok(()),
    }
}

#[cfg(not(feature = "test-nosync"))]
#[inline(always)]
fn injected() -> io::Result<()> {
    Ok(())
}

#[cfg(feature = "test-nosync")]
thread_local! {
    static PANIC_APPLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test builds only: the calling thread's next store write panics while applying, after its
/// WAL frames are logged (and, under `EveryOp`, synced). Thread-local, so tests running in
/// parallel never see it.
#[cfg(feature = "test-nosync")]
pub fn inject_apply_panic() {
    PANIC_APPLY.set(true);
}

#[cfg(feature = "test-nosync")]
pub(crate) fn injected_apply_panic() {
    assert!(!PANIC_APPLY.replace(false), "injected panic while applying");
}

#[cfg(not(feature = "test-nosync"))]
#[inline(always)]
pub(crate) fn injected_apply_panic() {}

/// `File::sync_all` (data + metadata), unless barriers are disabled.
#[inline]
pub(crate) fn sync_all(f: &File) -> io::Result<()> {
    injected()?;
    if fsync_enabled() {
        f.sync_all()
    } else {
        Ok(())
    }
}

/// `File::sync_data` (data only), unless barriers are disabled. Returns whether it was issued.
#[inline]
pub(crate) fn sync_data(f: &File) -> io::Result<bool> {
    injected()?;
    let issue = fsync_enabled();
    if issue {
        f.sync_data()?;
    }
    Ok(issue)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The only test that toggles the global; the others only read it, and a brief window of
    // real barriers changes no result, so it is safe under a thread-per-test runner too.
    #[test]
    fn switch_controls_barriers() {
        let f = tempfile::tempfile().unwrap();
        set_fsync_enabled(true);
        assert!(fsync_enabled());
        sync_all(&f).unwrap();
        assert!(sync_data(&f).unwrap());
        set_fsync_enabled(false);
        assert!(!fsync_enabled());
        sync_all(&f).unwrap();
        assert!(!sync_data(&f).unwrap());
    }
}
