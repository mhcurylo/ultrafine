//! Failed compactions, checkpoints and folds that changed nothing: what `stats()` reports, and
//! when a write that makes one due tries again.

use super::VerifiedStore;
use super::inner::StoreInner;
use crate::error::{Result, UltrafineError};
use std::sync::{MutexGuard, PoisonError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Task {
    Compaction,
    Checkpoint,
    Fold,
}

/// Writes that find a task due before it is tried again, after its first failure; doubled by
/// each further one up to [`MAX_RETRY_WRITES`].
const RETRY_WRITES: u64 = 64;
const MAX_RETRY_WRITES: u64 = 4096;

#[derive(Debug)]
struct Failure {
    error: String,
    retry_after: u64,
    /// Writes that found the task due since the failure, and the WAL bytes they appended.
    writes: u64,
    bytes: u64,
}

/// The last failure of each [`Task`], until it succeeds.
#[derive(Debug, Default)]
pub(super) struct Maintenance {
    failures: [Option<Failure>; 3],
}

impl Maintenance {
    fn failed(&mut self, task: Task, error: &UltrafineError) {
        let slot = &mut self.failures[task as usize];
        let retry_after = slot
            .as_ref()
            .map_or(RETRY_WRITES, |f| (2 * f.retry_after).min(MAX_RETRY_WRITES));
        *slot = Some(Failure {
            error: error.to_string(),
            retry_after,
            writes: 0,
            bytes: 0,
        });
    }

    fn succeeded(&mut self, task: Task) {
        if task == Task::Compaction {
            // It wrote a whole generation: the WAL is empty and no chunks are left.
            self.failures = Default::default();
        }
        self.failures[task as usize] = None;
    }

    /// Whether `task`, found due after `writes` more writes of `bytes` WAL bytes, runs now: at once
    /// unless it failed, then after enough of them or `max_bytes`.
    fn admit(&mut self, task: Task, writes: u64, bytes: u64, max_bytes: u64) -> bool {
        let Some(f) = &mut self.failures[task as usize] else {
            return true;
        };
        f.writes = f.writes.saturating_add(writes);
        f.bytes = f.bytes.saturating_add(bytes);
        f.writes >= f.retry_after || f.bytes >= max_bytes
    }

    fn error(&self) -> Option<String> {
        let all: Vec<String> = [Task::Compaction, Task::Checkpoint, Task::Fold]
            .into_iter()
            .filter_map(|t| {
                let f = self.failures[t as usize].as_ref()?;
                Some(format!("{t:?} failed: {}", f.error))
            })
            .collect();
        (!all.is_empty()).then(|| all.join("; "))
    }
}

impl VerifiedStore {
    fn maintenance(&self) -> MutexGuard<'_, Maintenance> {
        self.maintenance
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// `task` failed before its commit, so the disk and memory are what they were: record it and
    /// return `error`. A version with writes that only this task would have persisted is
    /// poisoned.
    pub(super) fn staging_failed(
        &self,
        snap: &StoreInner,
        task: Task,
        error: UltrafineError,
    ) -> UltrafineError {
        if snap.may_hold_unlogged_writes() {
            return snap.wal_sync.poison(error);
        }
        self.maintenance().failed(task, &error);
        error
    }

    pub(super) fn maintenance_succeeded(&self, task: Task) {
        self.maintenance().succeeded(task);
    }

    /// A checkpoint was installed, which gave `inner`. A full one leaves no chunks, so a fold that
    /// failed has nothing left to do.
    pub(super) fn checkpoint_succeeded(&self, inner: &StoreInner) {
        let mut m = self.maintenance();
        m.succeeded(Task::Checkpoint);
        if inner.disk.chunks.is_empty() {
            m.succeeded(Task::Fold);
        }
    }

    pub(super) fn admit_maintenance(
        &self,
        task: Task,
        writes: u64,
        bytes: u64,
        max_bytes: u64,
    ) -> bool {
        self.maintenance().admit(task, writes, bytes, max_bytes)
    }

    pub(super) fn maintenance_error(&self) -> Option<String> {
        self.maintenance().error()
    }

    /// The result of maintenance that a write ran, for that write: a failure that left the store
    /// usable is only in `stats()`, because the write itself was logged and applied.
    pub(super) fn after_write(&self, maintained: Result<()>) -> Result<()> {
        match maintained {
            Err(_) if self.read_inner().wal_sync.check().is_ok() => Ok(()),
            r => r,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_back_off_by_writes_and_bytes_until_a_success() {
        let mut m = Maintenance::default();
        let err = UltrafineError::InvalidParameter("disk".to_string());
        let tries = |m: &mut Maintenance| (1..).find(|_| m.admit(Task::Compaction, 1, 1, u64::MAX));
        assert_eq!(tries(&mut m), Some(1));
        for wait in [64, 128, 256, 512, 1024, 2048, 4096, 4096] {
            m.failed(Task::Compaction, &err);
            assert_eq!(tries(&mut m), Some(wait));
        }
        m.failed(Task::Compaction, &err);
        assert!(!m.admit(Task::Compaction, 1, 99, 100));
        assert!(m.admit(Task::Compaction, 1, 1, 100));

        m.failed(Task::Fold, &err);
        assert!(m.admit(Task::Checkpoint, 1, 0, 1), "tasks are independent");
        let e = m.error().unwrap();
        assert!(e.contains("Compaction failed") && e.contains("Fold failed"));
        m.succeeded(Task::Fold);
        assert!(!m.error().unwrap().contains("Fold"));
        m.succeeded(Task::Compaction);
        assert_eq!(m.error(), None);
    }
}
