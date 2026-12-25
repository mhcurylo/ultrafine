//! Group-commit sync coordinator.

use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::error::{Result, UltrafineError};

/// One store's WAL durability state, shared outside the store lock.
///
/// * `GroupCommit`: writers append under the store lock (recording `appended`), release it,
///   then call [`Self::wait_durable`]. If no sync is in flight the caller becomes the leader:
///   it reads `appended` (every frame fully written so far, by the store-lock happens-before),
///   releases `state`, syncs a second handle on the WAL file, then raises `durable` and wakes
///   every waiter. Frames appended during that sync are covered by the next leader.
/// * `EveryOp`: the store's writer mutex admits one writer, so it leads at once. It appends
///   and waits before applying its write, holding the writer mutex and no store write lock.
/// * Rotation (checkpoint / compaction) swaps the handle and raises `durable` to the snapshot's
///   `last_seq` under `state`, while holding the store lock (lock order: store lock → `state`;
///   a leader never takes the store lock). A leader still syncing the previous handle is
///   harmless: its `target` frames are inside that snapshot, already durable.
/// * The store is poisoned exactly when RAM and disk may differ: a failed WAL write or sync (any
///   policy; after a failed `fsync` the kernel may have dropped the dirty pages), a write
///   interrupted while it was applied, a failure from a manifest rename on, and a failed
///   checkpoint of changes no WAL frame records. Every later write, read and checkpoint then
///   fails until the store is reopened.
#[derive(Debug, Default)]
pub(crate) struct WalSync {
    poisoned: AtomicBool,
    appended: AtomicU64,
    /// Highest seq covered by a sync that was issued (`durable` also advances while
    /// `set_fsync_enabled(false)` skips them).
    synced_seq: AtomicU64,
    state: Mutex<SyncState>,
    synced: Condvar,
}

#[derive(Debug, Default)]
struct SyncState {
    durable: u64,
    file: Option<Arc<File>>,
    syncing: bool,
    reason: Option<String>,
    /// Threads inside `wait_durable` (leader included).
    inside: usize,
    /// `inside` when the last sync finished: the size of the current writer cohort.
    cohort: usize,
    /// Duration of the last sync (bounds the cohort wait).
    last_sync: Duration,
}

impl WalSync {
    fn state(&self) -> MutexGuard<'_, SyncState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `Err(StorePoisoned)` once the store is poisoned.
    pub(crate) fn check(&self) -> Result<()> {
        if self.poisoned.load(Ordering::Acquire) {
            let reason = self.state().reason.clone().unwrap_or_default();
            return Err(UltrafineError::StorePoisoned { reason });
        }
        Ok(())
    }

    /// Poison the store with `err` as the reason; returns `err` for the failing call.
    pub(crate) fn poison(&self, err: UltrafineError) -> UltrafineError {
        let mut st = self.state();
        st.reason.get_or_insert_with(|| err.to_string());
        self.poisoned.store(true, Ordering::Release);
        self.synced.notify_all();
        err
    }

    /// Frames up to `seq` are fully written to the WAL file (called under the store lock).
    pub(crate) fn note_appended(&self, seq: u64) {
        self.appended.store(seq, Ordering::Release);
    }

    /// Highest seq a sync led by [`Self::wait_durable`] is known to cover.
    pub(crate) fn synced_seq(&self) -> u64 {
        self.synced_seq.load(Ordering::Acquire)
    }

    /// Everything up to `durable` is on stable storage; sync `file` from now on (`None`: no
    /// `GroupCommit` file). Called under the store lock.
    pub(crate) fn reset(&self, file: Option<File>, durable: u64) {
        let mut st = self.state();
        st.file = file.map(Arc::new);
        st.durable = st.durable.max(durable);
        self.appended.fetch_max(durable, Ordering::AcqRel);
        self.synced.notify_all();
    }

    /// Everything up to `seq` was synced by the caller (under the store lock).
    pub(crate) fn mark_durable(&self, seq: u64) {
        let mut st = self.state();
        st.durable = st.durable.max(seq);
        self.synced.notify_all();
    }

    /// Return once every frame up to `seq` is durable, syncing as the leader if none is.
    pub(crate) fn wait_durable(&self, seq: u64) -> Result<()> {
        let mut st = self.state();
        st.inside += 1;
        self.synced.notify_all();
        let res = self.wait_durable_inner(st, seq);
        self.state().inside -= 1;
        res
    }

    fn wait_durable_inner<'a>(&'a self, mut st: MutexGuard<'a, SyncState>, seq: u64) -> Result<()> {
        loop {
            if let Some(reason) = &st.reason {
                return Err(UltrafineError::StorePoisoned {
                    reason: reason.clone(),
                });
            }
            if st.durable >= seq {
                return Ok(());
            }
            if st.syncing {
                st = self.synced.wait(st).unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            // Leader. `durable < seq <= appended`, and a `GroupCommit` or deferred-sync append
            // always has a file.
            st.syncing = true;
            // Writers covered by the last sync are on their way back with their next frames
            // (a few µs each): wait (bounded) until that cohort is inside again, so one sync
            // covers all of them instead of alternating half-cohorts. Single writer: no wait.
            if st.cohort > 1 {
                let cap = (st.last_sync / 4).min(Duration::from_micros(200));
                let deadline = Instant::now() + cap;
                while st.inside < st.cohort && st.reason.is_none() {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    st = self
                        .synced
                        .wait_timeout(st, deadline - now)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
            }
            let target = self.appended.load(Ordering::Acquire);
            let file = st.file.clone();
            drop(st);
            let started = Instant::now();
            let res = file
                .as_deref()
                .map_or(Ok(false), crate::disk::durable::sync_data);
            let took = started.elapsed();
            st = self.state();
            st.syncing = false;
            st.cohort = st.inside;
            st.last_sync = took;
            self.synced.notify_all();
            match res {
                Ok(true) => {
                    self.synced_seq.fetch_max(target, Ordering::AcqRel);
                }
                Ok(false) => {}
                Err(e) => {
                    let err = UltrafineError::Io(e);
                    st.reason.get_or_insert_with(|| err.to_string());
                    self.poisoned.store(true, Ordering::Release);
                    return Err(err);
                }
            }
            st.durable = st.durable.max(target);
        }
    }
}

#[cfg(test)]
mod sync_tests {
    use super::*;

    /// The group-commit paths the multi-writer tests hit only by timing, driven
    /// deterministically: the bounded cohort wait, a follower woken by another sync, and a
    /// waiter on a poisoned store.
    #[test]
    fn cohort_wait_follower_and_poisoned_waiter() {
        let s = WalSync::default();
        s.note_appended(3);
        {
            // The last sync covered two writers; only one comes back, so the leader waits the
            // capped min(last_sync / 4, 200 µs) and then syncs alone (no file: nothing to do).
            let mut st = s.state();
            st.cohort = 2;
            st.last_sync = Duration::from_millis(1);
        }
        let t0 = Instant::now();
        s.wait_durable(3).unwrap();
        assert!(t0.elapsed() >= Duration::from_micros(200));
        assert_eq!(s.state().cohort, 1);

        // A sync is in flight: the caller waits as a follower until it is marked durable.
        s.state().syncing = true;
        std::thread::scope(|sc| {
            let h = sc.spawn(|| s.wait_durable(5));
            // `inside` is raised under the same guard the follower then waits on, so once it is
            // visible the follower is parked on the condvar.
            while s.state().inside == 0 {
                std::thread::yield_now();
            }
            s.state().syncing = false;
            s.mark_durable(5);
            h.join().unwrap().unwrap();
        });

        // A real barrier makes every record appended so far durable.
        let synced = WalSync::default();
        synced.note_appended(4);
        synced.state().file = Some(tempfile::tempfile().unwrap().into());
        crate::disk::durable::set_fsync_enabled(true);
        synced.wait_durable(2).unwrap();
        crate::disk::durable::set_fsync_enabled(false);
        assert_eq!(synced.synced_seq.load(Ordering::Acquire), 4);

        // The leader whose sync fails gets the I/O error; whoever comes after is told that the
        // store is poisoned. The injector acts on the process, which nextest gives each test.
        let failed = WalSync::default();
        failed.note_appended(1);
        failed.state().file = Some(tempfile::tempfile().unwrap().into());
        crate::disk::durable::inject_sync_failure(Some(0));
        assert!(matches!(failed.wait_durable(1), Err(UltrafineError::Io(_))));
        assert!(matches!(
            failed.wait_durable(1),
            Err(UltrafineError::StorePoisoned { .. })
        ));

        s.check().unwrap();
        let _ = s.poison(UltrafineError::InvalidParameter("sync failed".into()));
        assert!(matches!(
            s.wait_durable(9),
            Err(UltrafineError::StorePoisoned { .. })
        ));
        assert!(matches!(
            s.check(),
            Err(UltrafineError::StorePoisoned { .. })
        ));
    }
}
