//! Helpers for tests that race threads over a persisted store.

use std::fs;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError, mpsc};
use std::time::Duration;

use ultrafine_vec::{inject_sync_delay_ms, inject_sync_failure, set_fsync_enabled};

/// Runs one test at a time and starts it with nothing injected and syncs off. For a test that
/// injects sync delays or failures or turns syncs on, which acts on the whole process: every test
/// of its binary takes this first.
pub fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    inject_sync_delay_ms(0);
    inject_sync_failure(None);
    set_fsync_enabled(false);
    guard
}

/// Run `f` on its own thread; a deadlock fails after `secs` instead of hanging.
pub fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    let h = std::thread::spawn(move || {
        let out = f();
        let _ = tx.send(());
        out
    });
    match rx.recv_timeout(Duration::from_secs(secs)) {
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("not done after {secs} s"),
        _ => h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)),
    }
}

/// Whether `dir` holds the work directory of a disk fold.
pub fn has_fold(dir: &Path) -> bool {
    fs::read_dir(dir).is_ok_and(|d| {
        d.flatten()
            .any(|e| e.file_name().to_string_lossy().starts_with(".fold_"))
    })
}
