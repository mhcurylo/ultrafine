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

/// `File::sync_all` (data + metadata), unless barriers are disabled.
#[inline]
pub(crate) fn sync_all(f: &File) -> io::Result<()> {
    if fsync_enabled() {
        f.sync_all()
    } else {
        Ok(())
    }
}

/// `File::sync_data` (data only), unless barriers are disabled.
#[inline]
pub(crate) fn sync_data(f: &File) -> io::Result<()> {
    if fsync_enabled() {
        f.sync_data()
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // nextest runs every test in its own process, so toggling the global is isolated.
    #[test]
    fn switch_controls_barriers() {
        let f = tempfile::tempfile().unwrap();
        set_fsync_enabled(true);
        assert!(fsync_enabled());
        sync_all(&f).unwrap();
        sync_data(&f).unwrap();
        set_fsync_enabled(false);
        assert!(!fsync_enabled());
        sync_all(&f).unwrap();
        sync_data(&f).unwrap();
    }
}
