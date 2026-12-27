//! Info, verification, scrub, stats, metadata and clock accessors of `VerifiedStore`.

use super::VerifiedStore;
use super::integrity::verify_dir_unlocked;
#[cfg(doc)]
use super::options::Durability;
use super::types::{
    CollectionInfo, ScrubCursor, ScrubIssue, ScrubProgress, StoreStats, VerifyReport,
};
use super::vectors::Vectors;
use crate::disk::checksum;
use crate::disk::wal::DirLock;
use crate::error::{Result, UltrafineError};
use crate::ttl::Clock;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

const METADATA_MAX_KEYS: usize = 64;

const METADATA_MAX_KEY_BYTES: usize = 128;

const METADATA_MAX_VALUE_BYTES: usize = 4096;

fn validate_metadata(map: &BTreeMap<String, String>) -> Result<()> {
    if map.len() > METADATA_MAX_KEYS {
        return Err(UltrafineError::InvalidParameter(format!(
            "metadata may have at most {METADATA_MAX_KEYS} keys (got {})",
            map.len()
        )));
    }
    for (k, v) in map {
        if k.is_empty() || k.len() > METADATA_MAX_KEY_BYTES {
            return Err(UltrafineError::InvalidParameter(format!(
                "metadata keys must be 1..={METADATA_MAX_KEY_BYTES} bytes (got {})",
                k.len()
            )));
        }
        if v.len() > METADATA_MAX_VALUE_BYTES {
            return Err(UltrafineError::InvalidParameter(format!(
                "metadata value for key '{k}' exceeds {METADATA_MAX_VALUE_BYTES} bytes (got {})",
                v.len()
            )));
        }
    }
    Ok(())
}

impl VerifiedStore {
    /// User metadata stored in `manifest.json` (empty if none was set).
    #[must_use]
    pub fn metadata(&self) -> BTreeMap<String, String> {
        self.read_inner().metadata.clone()
    }

    /// Replace the whole user metadata map (at most 64 keys; keys 1..=128 bytes; values at most
    /// 4096 bytes).
    ///
    /// Metadata is not a WAL operation; it lives in `manifest.json`. Persistence rule:
    /// * no `persist_dir`: in-memory only;
    /// * `persist_dir` with an existing `manifest.json`: the current on-disk manifest is
    ///   re-read, only its `metadata` field is replaced, and it is atomically rewritten
    ///   (regardless of the [`Durability`]; `gen_id`, `wal_file` and `last_seq` are untouched so the
    ///   WAL tail stays valid);
    /// * `persist_dir` without a manifest yet (fresh store): with [`Durability::Wal`] a
    ///   checkpoint is written (which records the metadata); with [`Durability::Manual`] the
    ///   metadata stays in memory until the next explicit `checkpoint()`/`save()`.
    ///
    /// # Errors
    /// `InvalidParameter` for a map outside those limits; `ReadOnlyStore`, `StoreClosed`,
    /// `StorePoisoned`, `ForkedStore`; `Io` / `CorruptIndex` when the manifest cannot be read or rewritten (the
    /// previous map is kept).
    pub fn set_metadata(&self, map: BTreeMap<String, String>) -> Result<()> {
        let mut guard = self.write_lock()?;
        guard.ensure_writable()?;
        validate_metadata(&map)?;
        let old = std::mem::replace(&mut guard.metadata, map);
        let res = guard.persist_metadata();
        if res.is_err() {
            guard.metadata = old;
        }
        res
    }

    /// Replace the clock used for TTL reads and [`Self::purge_expired`] (default:
    /// [`SystemClock`](crate::SystemClock)). Inject a [`ManualClock`](crate::ManualClock) in tests.
    pub fn set_clock(&self, clock: Arc<dyn Clock>) {
        self.write_lock_in_memory().clock = clock;
    }

    /// The store clock's current time (Unix ms).
    #[must_use]
    pub fn now_ms(&self) -> u64 {
        self.read_inner().clock.now_ms()
    }

    /// Name, live count, dimension, metric, tombstone count and mmap use of this store.
    #[must_use]
    pub fn info(&self) -> CollectionInfo {
        let guard = self.read_inner();
        CollectionInfo {
            name: guard.name.clone(),
            count: guard.visible_count(),
            dim: guard.dim,
            metric: guard.metric,
            tombstones: guard.tombstones.len().saturating_sub(guard.live_count),
            is_mmap: guard.vectors.as_ref().is_some_and(Vectors::is_mmap_backed),
        }
    }

    /// Offline integrity scan of this store's persisted directory: manifest, `segment.bin`,
    /// every `payloads.bin` frame (length, CRC32, JSON), `index.ufv` / `exact_i16.bin` header
    /// and layout sizes, every 64 KiB block of every generation file against `checksums.bin`, the
    /// same for each delta chunk (slot ranges contiguous with Main), and every WAL
    /// frame (CRC32, sequence, op decoding). Read-only: nothing is repaired. Writers wait for the
    /// duration; searches do not.
    ///
    /// WAL frames not yet synced under [`FsyncPolicy::Batched`](crate::FsyncPolicy) / `None` are
    /// checked too, but a power loss may still drop them until [`Self::flush`].
    ///
    /// Damage to the last synced WAL frames cannot be told from a crash when nothing was written
    /// after their sync: it is reported as [`VerifyReport::wal_torn_tail`], with
    /// [`VerifyReport::is_ok`] true.
    ///
    /// # Errors
    /// `StoreClosed`; `StorePoisoned`; `ForkedStore`; `InvalidParameter` for an in-memory store; `Io` when the
    /// directory cannot be reached; `UnsupportedFormat` for a store of a format version this build does not read.
    /// Damage is reported in the [`VerifyReport`], not as an error.
    pub fn verify(&self) -> Result<VerifyReport> {
        let _writer = self.lock_writer()?;
        let guard = self.read_healthy()?;
        guard.ensure_open()?;
        let Some(dir) = guard.persist_dir.clone() else {
            return Err(UltrafineError::InvalidParameter(
                "verify() requires a persisted store".to_string(),
            ));
        };
        verify_dir_unlocked(&dir)
    }

    /// [`Self::verify`] a store directory without opening it, under a shared `.lock` (fails
    /// with [`UltrafineError::StoreLocked`] while a writer holds it). Works on stores too
    /// damaged to open. Damage to the last synced WAL frames reads as a torn tail here too.
    ///
    /// # Errors
    /// `StoreLocked`; `UnsupportedFormat`; `Io` when `dir` does not exist or the lock file cannot be opened. Damaged
    /// files are reported in the [`VerifyReport`], not as errors.
    pub fn verify_dir(dir: impl AsRef<Path>) -> Result<VerifyReport> {
        let dir = dir.as_ref();
        let _lock = if dir.is_dir() {
            DirLock::acquire_shared(dir)?
        } else {
            None
        };
        verify_dir_unlocked(dir)
    }

    /// Re-hash up to `max_bytes` (at least one block) of the persisted files (Main's
    /// generation, then each delta chunk) against their `checksums.bin`, starting at `cursor`
    /// (`None` = from the beginning), and return where to resume. Call repeatedly until `next`
    /// is `None` to scrub everything in small, bounded steps; writers wait for one step, searches
    /// do not. Works on writable and read-only stores. A cursor from an older Main restarts the
    /// scrub (`restarted = true`), since a full checkpoint replaced every file. A cursor in a
    /// chunk that a merge removed between steps resumes at the start of the chunk that absorbed
    /// it, so a scrub that runs between checkpoints covers every chunk once.
    ///
    /// # Errors
    /// `StoreClosed`; `StorePoisoned`; `ForkedStore`; `InvalidParameter` for an in-memory store; `CorruptIndex`
    /// when a `checksums.bin` is missing or damaged (see [`Self::verify`] for a full report).
    pub fn scrub(&self, cursor: Option<ScrubCursor>, max_bytes: u64) -> Result<ScrubProgress> {
        let _writer = self.lock_writer()?;
        let guard = self.read_healthy()?;
        guard.ensure_open()?;
        let Some(dir) = guard.persist_dir.clone() else {
            return Err(UltrafineError::InvalidParameter(
                "scrub() requires a persisted store".to_string(),
            ));
        };
        let gen_id = guard.disk.main_gen;
        let mut progress = ScrubProgress {
            gen_id,
            restarted: false,
            blocks_checked: 0,
            bytes_checked: 0,
            issues: Vec::new(),
            next: None,
        };
        if gen_id == 0 {
            return Ok(progress);
        }
        // Main, then each chunk: (chunk id or 0, directory name, checksum entries).
        let mut dirs = Vec::new();
        let mut block_bytes = checksum::BLOCK_BYTES;
        let ids = std::iter::once(0).chain(guard.disk.chunk_ids());
        for (id, name) in ids.zip(guard.disk.dir_names()) {
            let table = checksum::read_checksums(&dir.join(&name))?;
            if id == 0 {
                block_bytes = table.block_bytes;
            }
            dirs.push((id, name, table.files));
        }
        let (mut d, mut file_idx, mut block) = match cursor {
            Some(c) if c.gen_id == gen_id => {
                // Chunk ids grow, and a merge replaces a suffix of the chunks by one newer id.
                match dirs.iter().position(|(id, ..)| *id >= c.chunk) {
                    Some(d) if dirs[d].0 == c.chunk => (d, c.file, c.block),
                    Some(d) => (d, 0, 0),
                    None => (dirs.len(), 0, 0),
                }
            }
            Some(_) => {
                progress.restarted = true;
                (0, 0, 0)
            }
            None => (0, 0, 0),
        };
        let bs = block_bytes;
        let mut budget = usize::try_from(max_bytes / bs as u64)
            .unwrap_or(usize::MAX)
            .max(1);
        while let Some((chunk, dir_name, files)) = dirs.get(d) {
            let Some(f) = files.get(file_idx) else {
                d += 1;
                file_idx = 0;
                block = 0;
                continue;
            };
            if budget == 0 {
                progress.next = Some(ScrubCursor {
                    gen_id,
                    chunk: *chunk,
                    file: file_idx,
                    block,
                });
                break;
            }
            let file = format!("{dir_name}/{}", f.name);
            let path = dir.join(dir_name).join(&f.name);
            match checksum::check_blocks(&path, f, bs, block, budget) {
                Err(e) => {
                    progress.issues.push(ScrubIssue {
                        file,
                        block: None,
                        detail: e.to_string(),
                    });
                    file_idx += 1;
                    block = 0;
                }
                Ok(bc) => {
                    budget -= bc.blocks_checked;
                    progress.blocks_checked += bc.blocks_checked;
                    progress.bytes_checked += bc.bytes_checked;
                    for b in bc.bad_blocks {
                        progress.issues.push(ScrubIssue {
                            file: file.clone(),
                            block: Some(b),
                            detail: format!(
                                "CRC32 mismatch in block {b} (byte {})",
                                b as u64 * bs as u64
                            ),
                        });
                    }
                    block += bc.blocks_checked;
                    if block >= f.block_crcs.len() {
                        file_idx += 1;
                        block = 0;
                    }
                }
            }
        }
        Ok(progress)
    }

    /// Detailed runtime observability metrics, storage sizes, and cumulative search telemetry.
    #[must_use]
    pub fn stats(&self) -> StoreStats {
        let guard = self.read_inner();
        let total_slots = guard.tombstones.len();
        let tombstones = total_slots.saturating_sub(guard.live_count);
        let expired_unpurged = guard.expiry.expired_count(guard.clock.now_ms());
        let tombstone_ratio = if total_slots == 0 {
            0.0
        } else {
            tombstones as f64 / total_slots as f64
        };
        let total_queries = self.telemetry.total_queries.load(Ordering::Relaxed);
        let total_candidates_scanned = self
            .telemetry
            .total_candidates_scanned
            .load(Ordering::Relaxed);
        let total_exact_reads = self.telemetry.total_exact_reads.load(Ordering::Relaxed);
        let total_pruned = self.telemetry.total_pruned.load(Ordering::Relaxed);
        let overall_pruning_ratio = if total_candidates_scanned == 0 {
            0.0
        } else {
            total_pruned as f64 / total_candidates_scanned as f64
        };
        StoreStats {
            name: guard.name.clone(),
            count: guard.live_count.saturating_sub(expired_unpurged),
            total_slots,
            tombstones,
            tombstone_ratio,
            dim: guard.dim,
            metric: guard.metric,
            gen_id: guard.gen_id,
            last_seq: guard.last_seq,
            wal_bytes: guard.wal_lock().map_or(0, |w| w.bytes_written()),
            wal_ops: guard.wal_lock().map_or(0, |w| w.ops_written()),
            is_mmap: guard.vectors.as_ref().is_some_and(Vectors::is_mmap_backed),
            is_payload_disk_backed: guard.payloads.is_disk_backed(),
            quantized_ram_bytes: guard
                .vectors
                .as_ref()
                .map_or(0, Vectors::quantized_ram_bytes),
            exact_store_bytes: guard.vectors.as_ref().map_or(0, Vectors::exact_store_bytes),
            payload_disk_bytes: guard.payloads.disk_bytes(),
            indexed_fields: guard.meta_index.schema(),
            total_queries,
            total_candidates_scanned,
            total_exact_reads,
            total_pruned,
            overall_pruning_ratio,
            ttl_records: guard.expiry.len(),
            expired_unpurged,
            maintenance_error: self.maintenance_error(),
        }
    }

    /// Freeze `active` into `frozen` on both `MetaLayers` and `ExpiryLayers` so tests can observe
    /// three live layers (`main`, `frozen`, `active`) at once.
    #[cfg(feature = "__internals")]
    #[must_use]
    pub fn freeze_side_deltas_for_test(&self) -> (bool, bool) {
        let mut guard = self.write_lock_in_memory();
        let meta = Arc::make_mut(&mut guard.meta_index).freeze();
        let expiry = Arc::make_mut(&mut guard.expiry).freeze();
        (meta, expiry)
    }

    /// Per-layer metadata filter evaluation snapshot alongside the record id of every slot, `None`
    /// for a deleted one.
    #[cfg(feature = "__internals")]
    #[must_use]
    pub fn meta_layer_eval_snapshot(
        &self,
        expr: &crate::filter::FilterExpr,
    ) -> (
        Vec<Option<crate::record_id::RecordId>>,
        crate::filter::index::MetaLayerEvalSnapshot,
    ) {
        let guard = self.read_inner();
        let ids = (0..guard.slot_to_id.len())
            .map(|s| (!guard.tombstones.get(s)).then(|| guard.slot_to_id[s]))
            .collect();
        (ids, guard.meta_index.eval_layer_snapshot(expr))
    }

    /// Per-layer expiry bitmap snapshot at `now_ms` alongside the current slot count.
    #[cfg(feature = "__internals")]
    #[must_use]
    pub fn expiry_layer_snapshot(&self, now_ms: u64) -> (usize, crate::ttl::ExpiryLayerSnapshot) {
        let guard = self.read_inner();
        (guard.slot_to_id.len(), guard.expiry.layer_snapshot(now_ms))
    }
}
