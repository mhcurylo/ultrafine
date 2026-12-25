//! Exclusive OS writer lock on the store directory.

use std::fs::{File, OpenOptions, TryLockError};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::error::{Result, UltrafineError};

/// Exclusive OS writer lock held on `<persist_dir>/.lock` for the lifetime of `VerifiedStore`.
pub struct DirLock {
    /// Held only for its lock; dropping it closes the fd (see the note below `impl DirLock`).
    _file: File,
}

impl DirLock {
    /// Acquire a shared (reader) OS lock on `<dir>/.lock` without creating or writing anything.
    /// Returns `Ok(None)` when `.lock` does not exist (no writer ever used the directory, e.g.
    /// read-only media); that case is best-effort because a writer could appear afterwards.
    /// Fails with `StoreLocked` while a writer holds the exclusive lock, and with `Io`
    /// (`NotFound`) when the store is removed meanwhile.
    pub fn acquire_shared(dir: &Path) -> Result<Option<Self>> {
        let lock_path = dir.join(".lock");
        if !lock_path.try_exists()? {
            return Ok(None);
        }
        lock_current(dir, || File::open(&lock_path), File::try_lock_shared).map(Some)
    }

    /// Acquire an exclusive OS lock on `<dir>/.lock`, created if missing.
    ///
    /// What `dir` holds may change until this returns: look at it only afterwards.
    pub fn acquire(dir: &Path) -> Result<Self> {
        let lock_path = dir.join(".lock");
        let open = || {
            OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(&lock_path)
        };
        lock_current(dir, open, File::try_lock)
    }
}

/// Whether `path` still names the open `file`. The holder waited for may have removed the
/// directory: a lock on the unlinked file excludes no one who opens `path` again.
#[cfg(unix)]
fn still_at(file: &File, path: &Path) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let held = file.metadata()?;
    match std::fs::metadata(path) {
        Ok(now) => Ok((now.dev(), now.ino()) == (held.dev(), held.ino())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(UltrafineError::Io(e)),
    }
}

#[cfg(not(unix))]
#[allow(clippy::unnecessary_wraps)]
fn still_at(_: &File, _: &Path) -> Result<bool> {
    Ok(true)
}

/// How long a busy `.lock` is retried before `StoreLocked`.
///
/// `flock` belongs to the open file description, and a child forked by any thread of this
/// process shares every description until its `exec` closes the `O_CLOEXEC` ones. A lock this
/// process just released can therefore still be held by such a child for that window (up to
/// ~0.2 ms measured with 8 threads spawning on macOS), so an immediate re-open would fail with
/// `StoreLocked` although no one else uses the store. A lock held for real (another process,
/// or a forked child that never execs) still fails, after this grace period.
const LOCK_GRACE: Duration = Duration::from_millis(50);

/// Lock the `.lock` that `dir` holds, opened by `open`, and again whenever the file locked is no
/// longer the one there. `StoreLocked` after [`LOCK_GRACE`], however often it is replaced.
fn lock_current(
    dir: &Path,
    open: impl Fn() -> std::io::Result<File>,
    try_lock: fn(&File) -> std::result::Result<(), TryLockError>,
) -> Result<DirLock> {
    let lock_path = dir.join(".lock");
    let deadline = Instant::now() + LOCK_GRACE;
    let mut file = open()?;
    loop {
        match try_lock(&file) {
            Ok(()) if still_at(&file, &lock_path)? => return Ok(DirLock { _file: file }),
            Ok(()) => file = open()?,
            Err(TryLockError::Error(e)) => return Err(UltrafineError::Io(e)),
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_micros(100)),
        }
        if Instant::now() >= deadline {
            return Err(UltrafineError::StoreLocked {
                path: dir.display().to_string(),
            });
        }
    }
}

// No `Drop` that unlocks: `flock` belongs to the open file description, which a `fork()`ed child
// shares, so an explicit unlock in a child dropping an inherited handle would release the

#[cfg(test)]
mod tests {
    use super::*;

    /// Failures other than a busy lock are `Io` at once, not retried until `StoreLocked`.
    #[test]
    fn failures_that_are_not_contention_are_io_errors() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join(".lock");
        let open = || File::create(&path);
        let refuse = |_: &File| Err(TryLockError::Error(std::io::Error::other("no locks here")));
        assert!(matches!(
            lock_current(tmp.path(), open, refuse),
            Err(UltrafineError::Io(_))
        ));
        // `.lock/x` cannot be looked up: `.lock` is a file.
        #[cfg(unix)]
        assert!(matches!(
            still_at(&open().unwrap(), &path.join("x")),
            Err(UltrafineError::Io(_))
        ));
    }
}
