//! Published-version access, the write guard, and the mutation entry points.

use super::VerifiedStore;
use super::inner::{StoreInner, append_frames};
use super::maintenance::Task;
use crate::disk::config::FsyncPolicy;
use crate::disk::wal::{WalOp, WalSync, check_frame_lens};
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::threads::NoFanOut;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// What a write's `plan` step decided (`VerifiedStore::mutate`).
pub(super) enum Planned<P, T> {
    /// Nothing to change or log.
    Done(T),
    /// Log `ops`, then apply `change`.
    Apply { ops: Vec<WalOp>, change: P },
}

/// Tombstone `slots` (live, distinct), logged as one `Delete` per slot; nothing if empty.
pub(super) fn plan_tombstones(
    guard: &StoreInner,
    slots: Vec<usize>,
) -> Result<Planned<Vec<usize>, usize>> {
    if slots.is_empty() {
        return Ok(Planned::Done(0));
    }
    guard.precheck_slot_payloads(slots.iter().copied())?;
    let ops = if guard.logs_to_wal() {
        slots
            .iter()
            .map(|&slot| WalOp::Delete {
                id: guard.slot_to_id[slot],
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(Planned::Apply { ops, change: slots })
}

/// Poisons the store when dropped during a panic: a state change may be half done, or a call's
/// frames logged but not applied. Placed before the lock guards it covers (fields drop in
/// declaration order, locals in reverse), so the flag is set before any lock is released.
pub(super) struct PoisonOnUnwind(Arc<WalSync>);

impl Drop for PoisonOnUnwind {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.poison(UltrafineError::Internal(
                "a panic interrupted a state change".to_string(),
            ));
        }
    }
}

/// A state change in progress (the caller holds the writer mutex); a panic while it is held
/// poisons the store. While no reader holds the published version it is changed in place with
/// the slot locked: readers that arrive wait for the change, so do slow work before. Otherwise
/// the change goes to a copy-on-write clone, published when the guard drops, so readers never
/// wait for it. A clone shares every column, so a write to one goes to the Delta layers.
pub(super) struct InnerWrite<'a> {
    _poison: PoisonOnUnwind,
    slot: &'a Mutex<Arc<StoreInner>>,
    state: WriteState<'a>,
}

enum WriteState<'a> {
    InPlace(MutexGuard<'a, Arc<StoreInner>>),
    Clone(Option<Box<StoreInner>>),
}

impl std::ops::Deref for InnerWrite<'_> {
    type Target = StoreInner;
    fn deref(&self) -> &StoreInner {
        match &self.state {
            WriteState::InPlace(g) => g,
            WriteState::Clone(c) => c.as_deref().expect("published only on drop"),
        }
    }
}

impl std::ops::DerefMut for InnerWrite<'_> {
    fn deref_mut(&mut self) -> &mut StoreInner {
        match &mut self.state {
            WriteState::InPlace(g) => {
                Arc::get_mut(g).expect("no reader can clone the version while the slot is locked")
            }
            WriteState::Clone(c) => c.as_deref_mut().expect("published only on drop"),
        }
    }
}

impl Drop for InnerWrite<'_> {
    /// Publish a cloned version, unless a panic interrupted the change (the store is poisoned
    /// and keeps the last complete version).
    fn drop(&mut self) {
        if let WriteState::Clone(c) = &mut self.state
            && let Some(next) = c.take()
            && !std::thread::panicking()
        {
            let next = Arc::from(next);
            let old = std::mem::replace(
                &mut *self.slot.lock().unwrap_or_else(PoisonError::into_inner),
                next,
            );
            // Freeing what only the old version holds takes time: the slot is unlocked by now.
            drop(old);
        }
    }
}

/// The writer mutex, held. Prepare a write's parallel work before taking it ([`NoFanOut`]).
pub(super) struct WriterLock<'a> {
    _no_fan_out: NoFanOut,
    _guard: MutexGuard<'a, ()>,
}

/// [`VerifiedStore::write_lock`]: the write lock, then the writer mutex, released in that order.
pub(super) struct WriteGuard<'a> {
    inner: InnerWrite<'a>,
    _writer: WriterLock<'a>,
}

impl std::ops::Deref for WriteGuard<'_> {
    type Target = StoreInner;
    fn deref(&self) -> &StoreInner {
        &self.inner
    }
}

impl std::ops::DerefMut for WriteGuard<'_> {
    fn deref_mut(&mut self) -> &mut StoreInner {
        &mut self.inner
    }
}

impl VerifiedStore {
    pub(super) fn read_inner(&self) -> Arc<StoreInner> {
        Arc::clone(&self.inner.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Start a state change (the caller holds the writer mutex).
    pub(super) fn write_inner(&self) -> InnerWrite<'_> {
        let mut slot = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let poison = PoisonOnUnwind(Arc::clone(&slot.wal_sync));
        let state = if Arc::get_mut(&mut slot).is_some() {
            WriteState::InPlace(slot)
        } else {
            let next = Box::new(StoreInner::clone(&slot));
            drop(slot);
            WriteState::Clone(Some(next))
        };
        InnerWrite {
            _poison: poison,
            slot: &self.inner,
            state,
        }
    }

    /// Index every key `filters` use that has no payload index (the caller holds the writer
    /// mutex). Searches do not wait: they read the version without the indexes until all are
    /// built.
    pub(super) fn index_missing<'a>(
        &self,
        filters: impl Iterator<Item = &'a FilterExpr> + Clone,
    ) -> Result<()> {
        let snap = self.read_inner();
        if snap.indexes_all(filters.clone()) {
            return Ok(());
        }
        let meta_index = {
            let mut next = StoreInner::clone(&snap);
            for expr in filters {
                next.build_missing_indexes(expr)?;
            }
            next.meta_index
        };
        drop(snap);
        self.write_inner().meta_index = meta_index;
        Ok(())
    }

    /// Refuse a call that changes the store or uses its files in a forked child. It shares the
    /// parent's lock and WAL file, but not its sequence numbers, generation and slots: what either
    /// writes would destroy the other's.
    ///
    /// Takes no lock: the child may have inherited any of them locked.
    ///
    /// # Errors
    /// `ForkedStore`.
    pub(super) fn ensure_owner(&self) -> Result<()> {
        if std::process::id() == self.owner_pid {
            Ok(())
        } else {
            Err(UltrafineError::ForkedStore)
        }
    }

    /// The writer mutex, for a call that changes the store or uses its files.
    ///
    /// # Errors
    /// As [`Self::ensure_owner`].
    pub(super) fn lock_writer(&self) -> Result<WriterLock<'_>> {
        self.ensure_owner()?;
        Ok(self.lock_writer_in_memory())
    }

    /// The writer mutex, for a change that no caller sees (an index built for a search, a fold in
    /// memory), which a forked child makes too.
    pub(super) fn lock_writer_in_memory(&self) -> WriterLock<'_> {
        WriterLock {
            _guard: self.writer.lock().unwrap_or_else(PoisonError::into_inner),
            _no_fan_out: NoFanOut::new(),
        }
    }

    /// The read lock, refused (`StorePoisoned`) once memory and disk may differ (`WalSync::poison`).
    pub(super) fn read_healthy(&self) -> Result<Arc<StoreInner>> {
        let guard = self.read_inner();
        guard.wal_sync.check()?;
        Ok(guard)
    }

    /// [`Self::read_healthy`] after indexing every key `filters` use that has no payload index
    /// yet (kind implied by the filter value, [`MetaLayers::missing_indexes`]), so every filter
    /// is served from indexes. Indexes are access paths, not state:
    /// results are unchanged, and a read-only store indexes in memory only.
    pub(super) fn read_filtered_many<'a>(
        &self,
        filters: impl Iterator<Item = &'a FilterExpr> + Clone,
    ) -> Result<Arc<StoreInner>> {
        filters.clone().try_for_each(FilterExpr::check_operands)?;
        let guard = self.read_healthy()?;
        if guard.indexes_all(filters.clone()) {
            return Ok(guard);
        }
        drop(guard);
        {
            let _writer = self.lock_writer_in_memory();
            self.index_missing(filters)?;
        }
        self.read_healthy()
    }

    /// Every write, in one order for every `FsyncPolicy`, under the writer mutex:
    ///
    /// Neither `plan` nor `apply` enters rayon ([`WriterLock`]).
    ///
    /// 1. `plan` validates and builds the call's WAL frames from a shared view (read lock); a
    ///    record too long for the format is refused.
    /// 2. The frames are appended with no store lock held.
    /// 3. `EveryOp`: they are synced, still with no store lock held.
    /// 4. `apply` changes the state under the write lock.
    /// 5. The writer mutex is released; `GroupCommit`, or `Batched` with a sync due, then waits
    ///    until the frames are durable.
    ///
    /// Memory is never ahead of the log. Under `EveryOp` a write is visible only once durable;
    /// under `GroupCommit` and `Batched` it is visible after step 4 and durable after step 5.
    ///
    /// Every error a write can return for its input or the stored data comes from step 1, before
    /// anything is logged or applied. A failed append or sync poisons the store with nothing
    /// applied. `apply` fails only on an I/O fault (re-reading a payload `plan` read, creating
    /// the first index file); that, or a panic anywhere after step 2, poisons the store, and
    /// whether the call survives a reopen is then unknown, as for a failed sync.
    ///
    /// A compaction the call made due (`auto_compact_tombstone_ratio`) runs before step 5,
    /// holding only the writer mutex while it builds (see [`Self::compact`]); so does a
    /// checkpoint. One of them, or a fold, that fails without changing the store does not fail
    /// the call: the write is logged and applied, and `stats()` reports the failure.
    pub(super) fn mutate<P, T>(
        &self,
        plan: impl FnOnce(&StoreInner) -> Result<Planned<P, T>>,
        apply: impl FnOnce(&mut StoreInner, P) -> Result<T>,
    ) -> Result<T> {
        self.mutate_holding_writer(self.lock_writer()?, plan, apply)
    }

    pub(super) fn mutate_holding_writer<P, T>(
        &self,
        writer: WriterLock<'_>,
        plan: impl FnOnce(&StoreInner) -> Result<Planned<P, T>>,
        apply: impl FnOnce(&mut StoreInner, P) -> Result<T>,
    ) -> Result<T> {
        let guard = self.read_inner();
        let (ops, change) = match plan(&guard)? {
            Planned::Done(out) => return Ok(out),
            Planned::Apply { ops, change } => (ops, change),
        };
        check_frame_lens(&ops)?;
        guard
            .ids
            .warm(&guard.slot_to_id, &guard.slot_to_doc_id, &guard.tombstones);
        let sync = Arc::clone(&guard.wal_sync);
        let wal = guard.wal.clone().filter(|_| guard.logs_to_wal());
        let (config, every_op) = (
            guard.config,
            guard.config.fsync_policy == FsyncPolicy::EveryOp,
        );
        drop(guard);
        let poison = PoisonOnUnwind(Arc::clone(&sync));
        let appended = match wal.as_deref() {
            Some(wal) if !ops.is_empty() => {
                let a = append_frames(wal, &sync, &config, &ops)?;
                if every_op {
                    sync.wait_durable(a.last_seq)?;
                }
                Some(a)
            }
            _ => None,
        };
        let logged_bytes = appended.as_ref().map_or(0, |a| a.bytes);
        let mut guard = self.write_inner();
        crate::disk::durable::injected_apply_panic();
        let mut res = match apply(&mut guard, change) {
            Ok(out) => guard.finish_applied(appended).map(|()| out),
            Err(e) => Err(guard.wal_sync.poison(e)),
        };
        let compact_due = std::mem::take(&mut guard.compact_due);
        let checkpoint_due = std::mem::take(&mut guard.checkpoint_due);
        let fold_due = guard.ids_fold_due()
            || guard.meta_fold_due()
            || guard.expiry_fold_due()
            || guard.sparse_fold_due();
        let pending = guard.pending_sync.take();
        drop(guard);
        drop(poison);
        let mut disk_fold_due = false;
        if res.is_ok() {
            // A persisted compaction writes a generation too, so it stands in for a checkpoint.
            let admit = |task| self.admit_maintenance(task, 1, logged_bytes, config.wal_max_bytes);
            let maintained = if compact_due && admit(Task::Compaction) {
                self.compact_holding_writer(&writer)
            } else if checkpoint_due && admit(Task::Checkpoint) {
                let (ops, bytes) = self
                    .read_inner()
                    .wal_lock()
                    .map_or((0, 0), |w| (w.ops_written() as u64, w.bytes_written()));
                let done = self.checkpoint_holding_writer(&writer);
                disk_fold_due = done.is_ok()
                    && self.read_inner().disk_fold_due()
                    && self.admit_maintenance(Task::Fold, ops, bytes, config.wal_max_bytes);
                done
            } else {
                Ok(())
            };
            res = self.after_write(maintained).and(res);
        }
        // Group-commit writers must append while a leader syncs: never wait holding `writer`.
        drop(writer);
        let synced = pending.map_or(Ok(()), |seq| sync.wait_durable(seq));
        let out = res?;
        synced?;
        if disk_fold_due {
            self.after_write(self.fold_disk())?;
        }
        if fold_due {
            self.fold_deltas();
        }
        Ok(out)
    }

    /// Exclusive access for a state change: the writer mutex, then the write lock.
    ///
    /// # Errors
    /// As [`Self::lock_writer`].
    pub(super) fn write_lock(&self) -> Result<WriteGuard<'_>> {
        self.ensure_owner()?;
        Ok(self.write_lock_in_memory())
    }

    /// [`Self::write_lock`] on the terms of [`Self::lock_writer_in_memory`].
    pub(super) fn write_lock_in_memory(&self) -> WriteGuard<'_> {
        let writer = self.lock_writer_in_memory();
        WriteGuard {
            inner: self.write_inner(),
            _writer: writer,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::threads::INLINE;
    use crate::{SearchOptions, UpsertRecord, payload};
    use std::panic::{AssertUnwindSafe, catch_unwind};

    fn store() -> VerifiedStore {
        let s = VerifiedStore::options().dim(2).in_memory().unwrap();
        let rec = |i: u64| {
            UpsertRecord::new(vec![1.0f32, i as f32])
                .with_id(i)
                .with_payload(payload!({"a": i, "b": i, "c": i}))
        };
        s.upsert((0..20).map(rec).collect()).unwrap();
        s
    }

    /// A write that panics after it changed a clone: readers keep the version from before it,
    /// and later calls learn that the store is poisoned.
    #[test]
    fn a_panicking_write_never_publishes_its_clone() {
        let s = store();
        let held = s.read_inner();
        let write = || {
            s.mutate(
                |_| {
                    Ok(Planned::Apply {
                        ops: Vec::new(),
                        change: vec![0, 1],
                    })
                },
                |inner, slots| -> Result<()> {
                    assert_eq!(inner.tombstone_slots(&slots)?, 2);
                    assert_eq!(inner.live_count, 18);
                    panic!("half-way through a write");
                },
            )
        };
        assert!(catch_unwind(AssertUnwindSafe(write)).is_err());
        assert!(Arc::ptr_eq(&held, &s.read_inner()));
        assert_eq!(held.live_count, 20);
        assert!((0..20).all(|slot| !held.tombstones.get(slot)));
        let e = s.search(
            &[1.0f32, 0.0],
            &SearchOptions::default().with_threads(INLINE),
        );
        assert!(
            matches!(e, Err(UltrafineError::StorePoisoned { .. })),
            "{e:?}"
        );
    }

    /// A write that panics while it changes the published version in place leaves it half changed:
    /// reads that return a `Result` are refused, and the getters that do not still return.
    #[test]
    fn a_panicking_write_in_place_leaves_the_getters_callable() {
        use crate::ttl::ManualClock;

        let s = VerifiedStore::options().dim(2).in_memory().unwrap();
        s.set_clock(Arc::new(ManualClock::new(100)));
        let recs = (0..10u64).map(|i| {
            UpsertRecord::new(vec![1.0f32, i as f32])
                .with_id(i)
                .with_payload(payload!({"expires_at_ms": if i < 5 { 50 } else { 200 }}))
        });
        s.upsert(recs.collect()).unwrap();
        assert_eq!(s.len(), 5);
        let write = || {
            s.mutate(
                |_| {
                    Ok(Planned::Apply {
                        ops: Vec::new(),
                        change: (),
                    })
                },
                |inner, ()| -> Result<()> {
                    // Fewer live slots than the 5 expired ones.
                    inner.live_count = 2;
                    panic!("half-way through a write");
                },
            )
        };
        assert!(catch_unwind(AssertUnwindSafe(write)).is_err());
        assert_eq!((s.len(), s.info().count, s.stats().count), (0, 0, 0));
        assert!(format!("{s:?}").contains("len: 0"));
        let e = s.search(
            &[1.0f32, 0.0],
            &SearchOptions::default().with_threads(INLINE),
        );
        assert!(
            matches!(e, Err(UltrafineError::StorePoisoned { .. })),
            "{e:?}"
        );
    }

    /// While no reader holds the version, writes go to Main and to the open Delta part in place, so
    /// filters and id lookups have no Delta layer to visit. Only a write that a reader's version
    /// shares goes to the layers.
    #[test]
    fn writes_that_no_reader_shares_leave_no_delta_layers() {
        let s = store();
        let write = |i: u64| {
            let r = UpsertRecord::new(vec![1.0f32, i as f32]).with_id(i);
            s.upsert(vec![r.with_payload(payload!({"a": i}))]).unwrap();
        };
        s.create_payload_index("a", crate::FieldIndexType::Integer)
            .unwrap();
        let layers = || {
            let v = s.read_inner();
            (v.ids.delta_len(), v.meta_index.delta_len())
        };
        (20..60).for_each(write);
        s.delete(&[3u64.into(), 25u64.into()]).unwrap();
        assert_eq!(layers(), (0, 0));
        let held = s.read_inner();
        write(60);
        assert_eq!(layers(), (1, 1));
        assert_eq!(held.live_count, 58);
        drop(held);
        assert_eq!(s.count(Some(&FilterExpr::lt("a", 100))).unwrap(), 59);
    }

    /// The first filter on a key builds its index beside the published one, also while no reader
    /// holds the version: a build in place would keep the index's allocation, and lock every
    /// reader out of the version.
    #[test]
    fn a_missing_index_is_built_beside_the_published_version() {
        let s = store();
        let version = || Arc::as_ptr(&s.read_inner().meta_index);
        let (first, below) = (version(), |key| FilterExpr::lt(key, 5));
        assert_eq!(s.count(Some(&below("a"))).unwrap(), 5);
        let second = version();
        assert_ne!(first, second);
        // Nothing to build: the same index, whoever takes the writer mutex.
        assert_eq!(s.count(Some(&below("a"))).unwrap(), 5);
        s.index_missing([&below("a")].into_iter()).unwrap();
        assert_eq!(version(), second);
        assert_eq!(s.delete_by_filter(&below("b")).unwrap(), 5);
        assert_ne!(version(), second);
        assert_eq!(s.count(Some(&below("c"))).unwrap(), 0);
        assert_eq!(s.list_payload_indexes().len(), 3);
    }
}
