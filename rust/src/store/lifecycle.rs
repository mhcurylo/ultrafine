//! Checkpoint, fold, compact, close, save, snapshot and backup of `VerifiedStore`.

use super::VerifiedStore;
use super::maintenance::Task;
#[cfg(doc)]
use super::options::{Durability, StoreOptions};
use super::version::WriterLock;
use crate::disk::durable::sync_dir;
use crate::disk::manifest::{
    Staging, cleanup_orphaned_files, create_dir_synced, gen_dir_name, read_manifest,
};
use crate::disk::wal::DirLock;
use crate::error::{Result, UltrafineError};
use crate::threads::NoFanOut;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::{fs, io};

fn is_same_dir(persist_dir: Option<&Path>, dst: &Path) -> bool {
    let Some(p) = persist_dir else {
        return false;
    };
    if p == dst {
        return true;
    }
    matches!(
        (fs::canonicalize(p), fs::canonicalize(dst)),
        (Ok(a), Ok(b)) if a == b
    )
}

/// Refuse `dest` if it is the directory `store` or lies inside it, where the store's own cleanup
/// removes what its manifest does not name. A `dest` that does not exist is judged by its nearest
/// ancestor that does.
fn check_outside(store: Option<&Path>, dest: &Path) -> Result<()> {
    let dest_abs = std::path::absolute(dest)?;
    let at = dest_abs.ancestors().find_map(|a| fs::canonicalize(a).ok());
    let store = store.and_then(|s| fs::canonicalize(s).ok());
    if store.zip(at).is_some_and(|(s, d)| d.starts_with(s)) {
        return Err(UltrafineError::InvalidParameter(format!(
            "destination '{}' must be outside the store directory",
            dest.display()
        )));
    }
    Ok(())
}

/// Create `dest`, outside `store` ([`check_outside`]).
fn create_outside(store: Option<&Path>, dest: &Path) -> Result<()> {
    check_outside(store, dest)?;
    create_dir_synced(dest)?;
    // `..` after a missing component leads elsewhere once that component exists.
    check_outside(store, dest)
}

/// The lock of `m`, or `None` while another thread holds it.
fn try_lock(m: &Mutex<()>) -> Option<MutexGuard<'_, ()>> {
    match m.try_lock() {
        Ok(g) => Some(g),
        Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// Refuse a backup destination that holds anything but a `.lock`.
fn check_empty(dest: &Path) -> Result<()> {
    for entry in fs::read_dir(dest)? {
        if entry?.file_name() != ".lock" {
            return Err(UltrafineError::InvalidParameter(format!(
                "backup destination '{}' is not empty",
                dest.display()
            )));
        }
    }
    Ok(())
}

impl VerifiedStore {
    /// Checkpoint current state atomically (a delta chunk, or a new generation; see
    /// `store::chunks`) and reset the WAL; then fold the chunks into a new Main if they are due.
    /// An in-memory store has nothing to write and returns `Ok(())`.
    ///
    /// # Errors
    /// `ReadOnlyStore`, `StoreClosed`, `StorePoisoned`; `ForkedStore` in a forked child;
    /// `CorruptIndex` when a stored vector or payload to be copied fails its CRC32; `Io` when a
    /// file cannot be written. After these two the handle stays usable and the call can be
    /// repeated, unless the failure came while switching `manifest.json`, or before the first
    /// checkpoint of a [`StoreOptions::create`] store: those poison it, because disk and memory
    /// may differ. [`Self::stats`] keeps the error until a later attempt succeeds. `InvalidParameter`, naming the record, for a payload
    /// of 4 GiB or more in a [`Durability::Manual`] store: replace or delete it and call again.
    pub fn checkpoint(&self) -> Result<()> {
        let writer = self.lock_writer()?;
        self.checkpoint_holding_writer(&writer)?;
        let due = self.read_inner().disk_fold_due();
        drop(writer);
        if due { self.fold_disk() } else { Ok(()) }
    }

    /// Checkpoint with `writer` held and `inner` not: write the next generation from a snapshot
    /// (searches continue; `writer` keeps every write out), commit it, then publish the switch.
    /// A failure from the commit on poisons the store; an earlier one as in `staging_failed`.
    pub(super) fn checkpoint_holding_writer(&self, writer: &WriterLock<'_>) -> Result<()> {
        let snap = self.read_inner();
        snap.ensure_writable()?;
        let Some(dir) = snap.persist_dir.clone() else {
            return Ok(());
        };
        drop(snap);
        self.checkpoint_to(writer, &dir, false)
    }

    /// Checkpoint an unlogged state change already published in memory (`create_payload_index`,
    /// `drop_payload_index`), without holding `InnerWrite` across disk I/O. Any failure poisons
    /// the store: memory is then ahead of disk.
    pub(super) fn checkpoint_unlogged_holding_writer(
        &self,
        writer: &WriterLock<'_>,
        dir: &Path,
    ) -> Result<()> {
        self.checkpoint_to(writer, dir, true)
    }

    fn checkpoint_to(
        &self,
        _writer: &WriterLock<'_>,
        dir: &Path,
        poison_on_stage: bool,
    ) -> Result<()> {
        let snap = self.read_inner();
        let written = snap.checkpoint_write(dir).map_err(|e| {
            if poison_on_stage {
                snap.wal_sync.poison(e)
            } else {
                self.staging_failed(&snap, Task::Checkpoint, e)
            }
        })?;
        written
            .staging
            .commit()
            .map_err(|e| snap.wal_sync.poison(e))?;
        drop(snap);
        let manifest = {
            let mut guard = self.write_inner();
            let manifest = guard
                .checkpoint_install(written.files)
                .map_err(|e| guard.wal_sync.poison(e))?;
            self.checkpoint_succeeded(&guard);
            manifest
        };
        let _ = cleanup_orphaned_files(dir, &manifest);
        Ok(())
    }

    /// Flush pending WAL writes to disk according to the underlying file descriptor (`sync_data()`).
    ///
    /// Takes the writer mutex and a read lock: searches continue while it syncs. A closed store
    /// returns `Ok(())`.
    ///
    /// # Errors
    /// `StorePoisoned`; `ForkedStore`; `Io` when the sync fails, which poisons the handle.
    pub fn flush(&self) -> Result<()> {
        let _writer = self.lock_writer()?;
        let guard = self.read_inner();
        if guard.closed {
            return Ok(());
        }
        guard.wal_sync.check()?;
        guard.sync_wal()
    }

    /// Test builds only: hold the current published version until the returned value drops,
    /// as a search in progress does, so writes meanwhile copy what it shares.
    #[cfg(feature = "test-nosync")]
    #[must_use]
    pub fn pin_version(&self) -> Box<dyn std::any::Any + Send + Sync> {
        Box::new(self.read_inner())
    }

    /// Fold the delta chunks into a new Main (see `chunks`): checkpoint and mark the chunks
    /// under the writer mutex, write the new Main from that version holding no lock (writes,
    /// checkpoints and searches continue), then swap the manifest under the writer mutex.
    /// Skipped while another fold runs; dropped if a compaction, clear or full checkpoint
    /// replaced the layout meanwhile, or if [`Self::close`] is waiting: the files are then gone
    /// before `close` returns. A failure poisons the store only from the manifest swap on;
    /// after an earlier one the chunks stay as they are.
    pub(super) fn fold_disk(&self) -> Result<()> {
        // `close()` waits for `fold_io`; disjoint from `fold_deltas`.
        let _no_fan_out = NoFanOut::new();
        let Some(_io) = try_lock(&self.fold_io) else {
            return Ok(());
        };
        let (snap, dir) = {
            let writer = self.lock_writer()?;
            let (due, pending) = {
                let g = self.read_inner();
                if self.cancel_fold.load(Ordering::Acquire) {
                    return Ok(());
                }
                g.wal_sync.check()?;
                let due = !g.read_only && g.disk_fold_due();
                (due, g.last_seq != g.disk.ckpt_seq)
            };
            if !due {
                return Ok(());
            }
            if pending {
                self.checkpoint_holding_writer(&writer)?;
            }
            let mut g = self.write_inner();
            let Some(dir) = g.persist_dir.clone().filter(|_| g.disk_fold_due()) else {
                return Ok(());
            };
            g.disk.folding = g.disk.chunks.len();
            drop(g);
            (self.read_inner(), dir)
        };
        let written = snap.fold_write(&dir, &self.cancel_fold);
        drop(snap);
        let _writer = self.lock_writer()?;
        if self.cancel_fold.load(Ordering::Acquire) {
            // The chunks hold everything the new Main does, so its loss is no failure.
            drop(written);
            self.write_inner().disk.folding = 0;
            return Ok(());
        }
        let snap = self.read_inner();
        let staged = written.and_then(|f| snap.fold_stage(&dir, f));
        let staged = match staged {
            Ok(Some(staged)) => staged,
            not_staged => {
                let res = not_staged
                    .map(drop)
                    .map_err(|e| self.staging_failed(&snap, Task::Fold, e));
                drop(snap);
                self.write_inner().disk.folding = 0;
                return res;
            }
        };
        staged
            .staging
            .commit()
            .map_err(|e| snap.wal_sync.poison(e))?;
        drop(snap);
        let manifest = {
            let mut g = self.write_inner();
            let manifest = g
                .fold_install(staged.main)
                .map_err(|e| g.wal_sync.poison(e))?;
            self.maintenance_succeeded(Task::Fold);
            manifest
        };
        let _ = cleanup_orphaned_files(&dir, &manifest);
        Ok(())
    }

    /// Fold the id, payload-index, expiry and sparse Deltas into their next Mains (see
    /// `LazyIds`, `MetaLayers`, `ExpiryLayers`, `SparseLayers`): freeze them under the writer
    /// mutex, build from that version holding no lock (writes and searches continue), then
    /// install under the writer mutex. Skipped while another delta fold runs; dropped if slots
    /// were renumbered meanwhile.
    pub(super) fn fold_deltas(&self) {
        let Some(_fold) = try_lock(&self.fold_deltas) else {
            return;
        };
        let snap = {
            let _writer = self.lock_writer_in_memory();
            let mut guard = self.write_inner();
            if guard.closed {
                return;
            }
            let n_slots = guard.slot_to_id.len();
            let ids = guard.ids_fold_due() && guard.ids.freeze(n_slots);
            let meta = guard.meta_fold_due() && Arc::make_mut(&mut guard.meta_index).freeze();
            let expiry = guard.expiry_fold_due() && Arc::make_mut(&mut guard.expiry).freeze();
            let sparse = guard.sparse_fold_due() && Arc::make_mut(&mut guard.sparse).freeze();
            if !ids && !meta && !expiry && !sparse {
                return;
            }
            drop(guard);
            (self.read_inner(), ids, meta, expiry, sparse)
        };
        let (snap, ids, meta, expiry, sparse) = snap;
        let next_ids = ids.then(|| {
            snap.ids
                .build_next_main(&snap.slot_to_id, &snap.slot_to_doc_id, &snap.tombstones)
        });
        let next_meta = meta.then(|| snap.meta_index.build_next_main());
        let next_expiry = expiry.then(|| snap.expiry.build_next_main());
        let next_sparse = sparse.then(|| snap.sparse.build_next_main());
        drop(snap);
        let _writer = self.lock_writer_in_memory();
        let mut guard = self.write_inner();
        if let Some(next) = next_ids {
            guard.ids.install_main(next);
        }
        if let Some(next) = next_meta {
            Arc::make_mut(&mut guard.meta_index).install_main(next);
        }
        if let Some(next) = next_expiry {
            Arc::make_mut(&mut guard.expiry).install_main(next);
        }
        if let Some(next) = next_sparse {
            Arc::make_mut(&mut guard.sparse).install_main(next);
        }
    }

    /// Compact with `writer` held and `inner` not: build the new generation from a snapshot
    /// (searches continue; `writer` keeps every write out), commit it, then swap it in. A failure
    /// from the commit on poisons the store; an earlier one as in `staging_failed`.
    pub(super) fn compact_holding_writer(&self, _writer: &WriterLock<'_>) -> Result<()> {
        // The build gathers the quantized rows of Main and every Delta part; none is
        // re-quantized.
        let snap = self.read_inner();
        snap.ensure_writable()?;
        let built = snap
            .compact_build()
            .map_err(|e| self.staging_failed(&snap, Task::Compaction, e))?;
        let Some(mut built) = built else {
            return Ok(());
        };
        if let Some(staging) = built.staging.take() {
            staging.commit().map_err(|e| snap.wal_sync.poison(e))?;
        }
        drop(snap);
        let cleanup = {
            let mut guard = self.write_inner();
            let cleanup = guard
                .compact_install(built)
                .map_err(|e| guard.wal_sync.poison(e))?;
            self.maintenance_succeeded(Task::Compaction);
            cleanup
        };
        if let Some((dir, manifest)) = cleanup {
            let _ = cleanup_orphaned_files(&dir, &manifest);
        }
        Ok(())
    }

    /// Sync the WAL, release the exclusive directory lock and mark the store closed. Idempotent.
    ///
    /// If the final sync fails the store is poisoned, closed anyway and the error returned. A
    /// failed sync is never retried: after an `fsync` error the kernel may have dropped the
    /// dirty pages and cleared the error, so a retry could report success for lost data. A
    /// poisoned store closes without syncing; reopening it replays the WAL that reached disk.
    ///
    /// After close, mutations fail with [`UltrafineError::StoreClosed`]. On a healthy store,
    /// reads, `snapshot()` and `save()` to another directory keep working; on a poisoned one
    /// they fail with [`UltrafineError::StorePoisoned`]. [`Self::verify`], [`Self::scrub`] and
    /// [`Self::backup`] read the directory, which may be another handle's by then, and fail with
    /// `StoreClosed`.
    ///
    /// A fold of delta chunks that another thread runs is cancelled, and waited for up to the end
    /// of the file it is writing. Once any call of `close` returns, this handle changes nothing
    /// in the directory.
    ///
    /// # Errors
    /// `Io` when the final sync fails; `ForkedStore` in a forked child, whose handle stays open.
    pub fn close(&self) -> Result<()> {
        self.ensure_owner()?;
        self.cancel_fold.store(true, Ordering::Release);
        let _io = self.fold_io.lock().unwrap_or_else(PoisonError::into_inner);
        let _writer = self.lock_writer_in_memory();
        let snap = self.read_inner();
        if snap.closed {
            return Ok(());
        }
        let synced = match snap.wal_sync.check() {
            Ok(()) => snap.sync_wal(),
            Err(_) => Ok(()),
        };
        drop(snap);
        {
            let mut guard = self.write_inner();
            guard.wal_sync.reset(None, 0);
            guard.wal = None;
            guard.closed = true;
        }
        *self.dir_lock.lock().unwrap_or_else(PoisonError::into_inner) = None;
        synced
    }

    /// Save a crash-safe checkpointed snapshot to `dir` (reusing `checkpoint()` if `dir` is the
    /// active `persist_dir`).
    ///
    /// Creates `dir` if it is missing. A store already in `dir` is replaced, whatever it holds;
    /// other files there are kept.
    ///
    /// # Errors
    /// `StorePoisoned`; `ForkedStore`; `InvalidParameter` when `dir` is inside `persist_dir`;
    /// `StoreLocked` when another writer holds `dir`; `CorruptIndex` when a stored vector or
    /// payload fails its CRC32; `CorruptIndex` / `UnsupportedFormat` for a `manifest.json` in `dir`
    /// that this build does not read; `Io`. With `dir` equal to `persist_dir`, those of [`Self::checkpoint`].
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir_path = dir.as_ref();
        let writer = self.lock_writer()?;
        let snap = self.read_inner();
        snap.wal_sync.check()?;
        if is_same_dir(snap.persist_dir.as_deref(), dir_path) {
            drop(snap);
            self.checkpoint_holding_writer(&writer)
        } else {
            create_outside(snap.persist_dir.as_deref(), dir_path)?;
            let _temp_lock = DirLock::acquire(dir_path)?;
            snap.write_copy(dir_path)
        }
    }

    /// Export a hot, crash-safe read-only snapshot to `dst_dir` under a shared read lock
    /// (allowing concurrent searches without write-lock stalls).
    ///
    /// Creates `dst_dir` if it is missing. A store already in `dst_dir` is replaced, whatever it
    /// holds; other files there are kept. [`Self::backup`] refuses a directory that is not empty.
    ///
    /// # Errors
    /// `StorePoisoned`; `ForkedStore`; `InvalidParameter` when `dst_dir` is the active
    /// `persist_dir` or inside it; `StoreLocked` when another writer holds `dst_dir`;
    /// `CorruptIndex` when a stored vector or payload fails its CRC32, with a store already in
    /// `dst_dir` left as it was; `CorruptIndex` / `UnsupportedFormat` for a `manifest.json` in
    /// `dst_dir` that this build does not read; `Io`.
    pub fn snapshot(&self, dst_dir: impl AsRef<Path>) -> Result<()> {
        let dst_path = dst_dir.as_ref();
        self.ensure_owner()?;
        let guard = self.read_healthy()?;
        create_outside(guard.persist_dir.as_deref(), dst_path)?;
        let _snap_lock = DirLock::acquire(dst_path)?;
        guard.write_copy(dst_path)
    }

    /// Live backup into a new (or empty, but for a `.lock`) directory `dest`, locked meanwhile: the immutable Main generation
    /// and delta chunks are hard-linked (copied when linking fails, e.g. across filesystems) and the
    /// WAL is copied up to this handle's `last_seq`; `manifest.json` is written last, so a
    /// crash mid-backup leaves no openable half-store. Returns the backup's `last_seq`.
    ///
    /// Cost is `O(WAL tail)` bytes instead of a full rewrite ([`Self::snapshot`]). Writers wait
    /// for the duration (the WAL is synced first); searches continue. On a read-only handle (including
    /// [`StoreOptions::open_readonly_at`]) exactly the replayed WAL prefix is copied, so
    /// `open_readonly_at(dir, at_seq=N).backup(dest)` restores the state at `N`.
    ///
    /// Hard links share inodes with the source: media rot then affects both copies — copy
    /// `dest` to other storage (or run `verify`/`scrub` on it) for an independent backup.
    ///
    /// # Errors
    /// `InvalidParameter` for an in-memory / non-WAL-persisted store (use `snapshot`), a
    /// non-empty `dest`, or `dest` inside / equal to the store directory; `StoreLocked` when
    /// another handle holds `dest`; `ForkedStore`; `Io`.
    pub fn backup(&self, dest: impl AsRef<Path>) -> Result<u64> {
        self.backup_to(dest.as_ref())
    }

    fn backup_to(&self, dest: &Path) -> Result<u64> {
        let _writer = self.lock_writer()?;
        let guard = self.read_inner();
        guard.wal_sync.check()?;
        guard.ensure_open()?;
        let authoritative = guard.read_only || guard.logs_to_wal();
        let src = match guard.persist_dir.clone() {
            Some(dir) if authoritative && guard.gen_id > 0 => dir,
            _ => {
                return Err(UltrafineError::InvalidParameter(
                    "backup() needs a WAL-persisted store in the manifest layout; use \
                     snapshot() for in-memory or Durability::Manual stores"
                        .to_string(),
                ));
            }
        };
        // Before the lock, so that a refused directory gets no `.lock`.
        create_outside(Some(&src), dest)?;
        check_empty(dest)?;
        let _dest_lock = DirLock::acquire(dest)?;
        check_empty(dest)?;

        let manifest = read_manifest(&src)?;
        if manifest.gen_id != guard.gen_id {
            return Err(UltrafineError::CorruptIndex(format!(
                "manifest gen {} != open generation {}",
                manifest.gen_id, guard.gen_id
            )));
        }
        let wal_len = match guard.applied_wal_len {
            Some(len) => len,
            None => {
                guard.sync_wal()?;
                fs::metadata(src.join(&manifest.wal_file))?.len()
            }
        };

        let dirs = std::iter::once(gen_dir_name(manifest.main_gen)).chain(
            manifest
                .chunks
                .iter()
                .map(|&c| crate::disk::manifest::delta_dir_name(c)),
        );
        for name in dirs {
            let (src_gen, dest_gen) = (src.join(&name), dest.join(&name));
            fs::create_dir(&dest_gen)?;
            for entry in fs::read_dir(&src_gen)? {
                let entry = entry?;
                if !entry.file_type()?.is_file() {
                    continue;
                }
                let to = dest_gen.join(entry.file_name());
                if fs::hard_link(entry.path(), &to).is_err() {
                    fs::copy(entry.path(), &to)?;
                    crate::disk::durable::sync_all(&File::open(&to)?)?;
                }
            }
            sync_dir(&dest_gen)?;
        }

        let mut reader = File::open(src.join(&manifest.wal_file))?.take(wal_len);
        let wal_dest = dest.join(&manifest.wal_file);
        let mut out = File::create(&wal_dest)?;
        let copied = io::copy(&mut reader, &mut out)?;
        if copied != wal_len {
            return Err(UltrafineError::CorruptWal(format!(
                "WAL shorter than its replayed prefix ({copied} < {wal_len} bytes)"
            )));
        }
        crate::disk::durable::sync_all(&out)?;
        drop(out);

        let mut staging = Staging::new(dest);
        staging.ready(&manifest)?;
        staging.commit()?;
        Ok(guard.last_seq)
    }

    /// Rewrite the store without its deleted records, as one contiguous index.
    ///
    /// Searches keep running while the new generation is written and its manifest renamed into
    /// place; they wait only for the swap in memory. Writes wait for the whole compaction.
    ///
    /// With a cluster key set ([`Self::cluster_by`]), the compacted slots are ordered by that
    /// field's key; otherwise slot order is kept.
    ///
    /// # Errors
    /// As [`Self::checkpoint`]; `CorruptIndex` when a stored vector or payload fails its CRC32,
    /// which leaves the handle usable and the files as they are.
    pub fn compact(&self) -> Result<()> {
        let writer = self.lock_writer()?;
        self.compact_holding_writer(&writer)
    }

    /// Set the cluster key to `field` and compact, or with `None` clear it without compacting.
    ///
    /// Every compaction under a cluster key (this one, [`Self::compact`], and those due to
    /// `auto_compact_tombstone_ratio`) orders live slots by the key of `field`: keywords by
    /// UTF-8 bytes, integers, floats and datetimes numerically, `false < true`. Slots whose
    /// value is missing, `null`, an array or not of the index's type come last. Ties keep their
    /// previous slot order. A filter on `field` then reads contiguous slot runs. Rows written
    /// after a compaction follow in write order until the next one.
    ///
    /// Search results, `state_hash` and filter results are unchanged: ties between equal
    /// scores break by record id, not slot. [`ListCursor`]s taken before the compaction are
    /// invalidated, and [`Self::list_page`] lists records in the new slot order.
    ///
    /// The key is stored in `manifest.json` under the persistence rule of
    /// [`Self::set_metadata`]. While `field` has no payload index, compactions keep slot order.
    ///
    /// # Errors
    /// `InvalidParameter` when `field` has no payload index ([`Self::create_payload_index`]);
    /// `ReadOnlyStore`, `StoreClosed`, `StorePoisoned`, `ForkedStore`; `Io` when the manifest
    /// cannot be written, or the errors of [`Self::compact`], after which the key stays set.
    ///
    /// [`ListCursor`]: crate::ListCursor
    pub fn cluster_by(&self, field: Option<&str>) -> Result<()> {
        let writer = self.lock_writer()?;
        {
            let mut guard = self.write_inner();
            guard.ensure_writable()?;
            if let Some(f) = field
                && !guard.meta_index.schema().iter().any(|(k, _)| k == f)
            {
                return Err(UltrafineError::InvalidParameter(format!(
                    "cluster key '{f}' has no payload index; create one first"
                )));
            }
            let old = std::mem::replace(&mut guard.cluster_key, field.map(str::to_owned));
            if let Err(e) = guard.persist_metadata() {
                guard.cluster_key = old;
                return Err(e);
            }
        }
        if field.is_none() {
            return Ok(());
        }
        self.compact_holding_writer(&writer)
    }

    /// The payload field compaction orders slots by, if one is set ([`Self::cluster_by`]).
    #[must_use]
    pub fn cluster_key(&self) -> Option<String> {
        self.read_inner().cluster_key.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::index::FieldIndexType;
    use crate::store::inner::DELTA_MIN;
    use crate::{UpsertRecord, payload};

    /// Disk folds (`fold_io`) and in-memory delta folds (`fold_deltas`) use separate gates:
    /// holding one does not block or skip the other.
    #[test]
    fn disk_fold_and_delta_fold_do_not_block_each_other() {
        let tmp = tempfile::TempDir::new().unwrap();
        let s = VerifiedStore::options()
            .dim(2)
            .create(tmp.path().join("s"))
            .unwrap();
        s.create_payload_index("k", FieldIndexType::Integer)
            .unwrap();
        let batch = |from: usize, n: usize| -> Vec<UpsertRecord<f32>> {
            (from..from + n)
                .map(|i| {
                    UpsertRecord::new(vec![1.0, i as f32])
                        .with_id(i as u64)
                        .with_payload(payload!({"k": i as u64}))
                })
                .collect()
        };
        s.upsert(batch(0, DELTA_MIN + 100)).unwrap();
        s.checkpoint().unwrap();
        assert!(s.read_inner().disk.main_slots >= DELTA_MIN);

        // Hold `fold_io` (as if a disk fold were writing Main): `fold_deltas` still folds.
        let io_guard = s.fold_io.lock().unwrap();
        s.upsert(batch(DELTA_MIN + 100, DELTA_MIN + 200)).unwrap();
        assert_eq!(s.read_inner().ids.delta_len(), 0);
        drop(io_guard);

        // Hold `fold_deltas` (as if a delta fold were running): `checkpoint()` still runs the
        // due disk fold instead of silently skipping it.
        let delta_guard = s.fold_deltas.lock().unwrap();
        s.checkpoint().unwrap();
        drop(delta_guard);
        let inner = s.read_inner();
        assert!(inner.disk.chunks.is_empty());
        assert_eq!(inner.disk.main_slots, 2 * DELTA_MIN + 300);
    }
}
