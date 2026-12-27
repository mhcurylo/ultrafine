//! `StoreInner`: the state behind the store lock, and its mutation / persistence path.

use super::chunks::{self, DiskLayout};
use super::ids::LazyIds;
use super::options::Durability;
use super::persist::{fresh_layout_epoch, map_written, write_segment};
use super::types::ExactVector;
use super::vectors::Vectors;
use crate::disk::checksum::ChecksumTable;
use crate::disk::config::{FsyncPolicy, StoreConfig};
use crate::disk::manifest::{
    FORMAT_VERSION, Manifest, Staging, cleanup_orphaned_files, gen_dir_name, next_gen_id,
    read_manifest, wal_file_name,
};
use crate::disk::segment::Segment;
use crate::disk::wal::{WalOp, WalSync, WalWriter};
use crate::engine::{DocRec, VerifiedIndex, padded_dim_for, u_sq_bound};
use crate::error::{Result, UltrafineError};
use crate::filter::index::MetaLayers;
use crate::payload::{PayloadSpan, PayloadStore};
use crate::quant::NORM_Q20_LIMIT;
use crate::record_id::RecordId;
use crate::record_payload::Payload;
use crate::sparse::{SparseLayers, SparseVector};
use crate::ttl::{Clock, ExpiryLayers, expiry_of};
use crate::types::{Metric, S_REF};
use crate::util::bitset::ChunkedBitset;
use crate::util::cow_vec::ChunkedVec;
use roaring::RoaringBitmap;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// One full generation staged into a directory and ready to commit.
struct StagedGen {
    manifest: Manifest,
    gen_dir: PathBuf,
    spans: Vec<Option<PayloadSpan>>,
    table: ChecksumTable,
    wal: WalWriter,
}

/// One published version of the store. A clone shares every column (copy-on-write), so a clone
/// costs `O(slots / 4096)` reference-count increments; see [`crate::util::cow_vec`].
#[derive(Clone)]
pub(super) struct StoreInner {
    pub(super) name: String,
    pub(super) metric: Metric,
    pub(super) dim: Option<usize>,
    /// Main plus Delta vector parts; `None` until the dimension is known.
    pub(super) vectors: Option<Vectors>,
    /// A deleted slot keeps its id until compaction; `tombstones` says which slots are live.
    pub(super) slot_to_id: ChunkedVec<RecordId>,
    pub(super) slot_to_doc_id: ChunkedVec<Option<String>>,
    /// id / doc id → slots, built on first use.
    pub(super) ids: LazyIds,
    pub(super) payloads: PayloadStore,
    pub(super) meta_index: Arc<MetaLayers>,
    /// Q20.20 norms: the persisted integer truth.
    pub(super) doc_norms_q20: ChunkedVec<u64>,
    /// Running maximum of `doc_norms_q20` (an upper bound after deletes; exact after reloads).
    pub(super) max_norm_q20: u64,
    pub(super) tombstones: ChunkedBitset,
    pub(super) live_count: usize,
    pub(super) persist_dir: Option<PathBuf>,
    pub(super) durability: Durability,
    pub(super) use_mmap: bool,
    pub(super) config: StoreConfig,
    pub(super) gen_id: u64,
    pub(super) last_seq: u64,
    /// Appended with no store lock held; the writer mutex serializes appends.
    pub(super) wal: Option<Arc<Mutex<WalWriter>>>,
    pub(super) closed: bool,
    pub(super) read_only: bool,
    pub(super) metadata: BTreeMap<String, String>,
    /// Payload field whose key order compaction lays slots out in (`VerifiedStore::cluster_by`).
    pub(super) cluster_key: Option<String>,
    /// Slot-layout identity for [`ListCursor`]: fresh at construction/open and re-drawn
    /// whenever slots are renumbered (`compact`, `clear`).
    pub(super) layout_epoch: u64,
    /// Records carrying the reserved `expires_at_ms` payload key (TTL as data).
    pub(super) expiry: Arc<ExpiryLayers>,
    pub(super) clock: Arc<dyn Clock>,
    /// Read-only handles: bytes of the generation WAL reflected in memory (header + applied
    /// frames), i.e. the prefix `backup` copies. `None` for writers (they flush and copy the
    /// whole file).
    pub(super) applied_wal_len: Option<u64>,
    /// Per-slot sparse rows (empty rows for slots without one) and their postings.
    pub(super) sparse: Arc<SparseLayers>,
    /// The collection's float → `u16` sparse weight scale, persisted in the manifest.
    pub(super) sparse_scale: Option<u32>,
    /// WAL durability shared outside the lock: group-commit leader sync and poisoning.
    pub(super) wal_sync: Arc<WalSync>,
    /// `GroupCommit`, or `Batched` with a sync due: the last seq this call appended, to be made
    /// durable after unlocking.
    pub(super) pending_sync: Option<u64>,
    /// The auto-compaction threshold was crossed by this call: compact after releasing the
    /// write lock (`VerifiedStore::mutate`).
    pub(super) compact_due: bool,
    /// This call made a checkpoint due: run after publishing (`VerifiedStore::mutate`).
    pub(super) checkpoint_due: bool,
    /// The persisted Main and delta chunks this version extends.
    pub(super) disk: DiskLayout,
}

/// Delta slots past which a fold is due however large Main is.
pub(super) const DELTA_CAP: usize = 65_536;
/// Delta slots below which no fold runs; Main slots below which every checkpoint is full.
pub(super) const DELTA_MIN: usize = 1024;
/// Payload-index, expiry and sparse Delta slots at which a fold is due: a filtered query, a
/// TTL mask or a sparse search visits every Delta shard or chunk, so these Deltas stay below
/// [`DELTA_CAP`] (at 16 Ki on 1M
/// rows, `count` of a keyword filter is 22 µs vs 1 µs folded).
const SIDE_DELTA_CAP: usize = 16_384;

/// A checkpoint written by [`StoreInner::checkpoint_write`]: commit `staging`, then
/// [`StoreInner::checkpoint_install`] `files`.
pub(super) struct Checkpointed {
    pub(super) files: CheckpointFiles,
    /// Last, so that an uncommitted checkpoint is unmapped before its files are removed.
    pub(super) staging: Staging,
}

pub(super) enum CheckpointFiles {
    Full {
        manifest: Manifest,
        /// The mapped generation, for an mmap store.
        vectors: Option<Vectors>,
        payloads: PayloadStore,
        wal: WalWriter,
    },
    Delta(chunks::WrittenChunk),
}

/// A compacted generation built from a shared view of the store by
/// [`StoreInner::compact_build`] and swapped in by [`StoreInner::compact_install`]. Valid only
/// while no write lands in between (the caller holds the store's writer mutex throughout).
pub(super) struct Compacted {
    vectors: Vectors,
    meta_index: MetaLayers,
    payloads: PayloadStore,
    slot_to_id: Vec<RecordId>,
    slot_to_doc_id: Vec<Option<String>>,
    norms: Vec<u64>,
    max_norm_q20: u64,
    tombstones: ChunkedBitset,
    expiry: ExpiryLayers,
    sparse: SparseLayers,
    /// Persisted stores: the WAL and manifest of the generation written to disk.
    disk: Option<(WalWriter, Manifest)>,
    /// Persisted stores: its files, to be committed before the install. Last, so that they are
    /// unmapped before they are removed.
    pub(super) staging: Option<Staging>,
}

/// One call's frames, appended before the call is applied ([`append_frames`]).
pub(super) struct Appended {
    pub(super) last_seq: u64,
    /// `Batched`: the append made a sync due, run after the writer mutex is released.
    pub(super) sync_due: bool,
    pub(super) checkpoint_due: bool,
    pub(super) bytes: u64,
}

/// Append one call's frames with no store lock held; the caller holds the writer mutex. A
/// failed write poisons the store (a torn frame would hide every later one from replay).
/// Pre: `ops` pass `check_frame_lens`.
pub(super) fn append_frames(
    wal: &Mutex<WalWriter>,
    sync: &WalSync,
    config: &StoreConfig,
    ops: &[WalOp],
) -> Result<Appended> {
    sync.check()?;
    let mut wal = wal.lock().unwrap_or_else(PoisonError::into_inner);
    // Before the append, whose failure poisons.
    wal.check_seqs(ops.len())?;
    let before = wal.bytes_written();
    wal.note_durable(sync.synced_seq());
    let last_seq = wal.append_batch(ops).map_err(|e| sync.poison(e))?;
    sync.note_appended(last_seq);
    Ok(Appended {
        last_seq,
        sync_due: wal.take_sync_due(),
        checkpoint_due: wal.should_checkpoint(config),
        bytes: wal.bytes_written() - before,
    })
}

/// One store slot's map record. Store rows are quantized unit vectors, so
/// `U_d <= u_sq_bound(dim) < 2^32` (ingest guarantees it, `upsert_exact` enforces it).
///
/// # Errors
/// `CorruptIndex` when a loaded `u_sq` exceeds `u_sq_bound(dim)`: the integer Dot / L2 map sizes
/// its shift and its 32-bit record field from that bound.
pub(super) fn doc_rec(norm_q20: u64, u_sq: u64, dim: usize) -> Result<DocRec> {
    if u_sq > u_sq_bound(dim) {
        return Err(UltrafineError::CorruptIndex(format!(
            "u_sq {u_sq} exceeds the unit-vector bound {} for dim {dim}",
            u_sq_bound(dim)
        )));
    }
    let u_sq = u32::try_from(u_sq).map_err(|_| {
        UltrafineError::CorruptIndex(format!("u_sq {u_sq} does not fit the 32-bit record"))
    })?;
    Ok(DocRec { norm_q20, u_sq })
}

pub(super) fn validate_exact_vector(codes: &[i16], norm_q20: u64) -> Result<()> {
    if norm_q20 >= NORM_Q20_LIMIT {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector norm_q20 must be < 2^40, got {norm_q20}"
        )));
    }
    if let Some(&c) = codes.iter().find(|&&c| i64::from(c).abs() > S_REF) {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector code {c} outside [-{S_REF}, {S_REF}]"
        )));
    }
    // Ingest contract: the row is a quantized unit vector, so its squared norm obeys the same
    // bound as ingest (the integer Dot / L2 map sizes its shift and its 32-bit record field from it).
    let u_sq: u64 = codes
        .iter()
        .map(|&c| (i64::from(c) * i64::from(c)) as u64)
        .sum();
    if u_sq > u_sq_bound(codes.len()) {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector squared norm {u_sq} exceeds the unit-vector bound {} for dim {}",
            u_sq_bound(codes.len()),
            codes.len()
        )));
    }
    // Ingest contract: `norm_q20 == 0` exactly for the zero vector, whose codes are all zero
    // (a nonzero vector always has a code of magnitude >= S_REF / sqrt(dim) > 0.5).
    if (norm_q20 == 0) != codes.iter().all(|&c| c == 0) {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector norm_q20 must be 0 exactly when all codes are 0, got norm_q20 {norm_q20}"
        )));
    }
    Ok(())
}

impl StoreInner {
    /// Exact stored vector of a live `slot` (unpadded codes + norm).
    pub(super) fn exact_vector(&self, slot: usize, scratch: &mut Vec<i16>) -> ExactVector {
        let v = self.vectors.as_ref().expect("live slot implies vectors");
        let dim = self.dim.expect("live slot implies a dimension");
        scratch.resize(v.padded_dim(), 0);
        let codes = v.exact_row(slot, scratch)[..dim].to_vec();
        ExactVector {
            codes,
            norm_q20: self.doc_norms_q20[slot],
        }
    }

    /// The id Delta has reached its fold size: the Main size while Main is under
    /// [`DELTA_CAP`] slots (so folds cost `O(1)` amortized per write), else `DELTA_CAP`.
    pub(super) fn ids_fold_due(&self) -> bool {
        let delta = self.ids.delta_len();
        let main = self.slot_to_id.len() - delta;
        delta >= main.clamp(DELTA_MIN, DELTA_CAP)
    }

    /// `delta` side-structure Delta slots have reached a fold: the live count while under
    /// [`SIDE_DELTA_CAP`], else `SIDE_DELTA_CAP`.
    fn side_fold_due(&self, delta: usize) -> bool {
        delta > 0 && delta >= self.live_count.clamp(DELTA_MIN, SIDE_DELTA_CAP)
    }

    pub(super) fn meta_fold_due(&self) -> bool {
        self.side_fold_due(self.meta_index.delta_len())
    }

    pub(super) fn expiry_fold_due(&self) -> bool {
        self.side_fold_due(self.expiry.delta_len())
    }

    pub(super) fn sparse_fold_due(&self) -> bool {
        self.side_fold_due(self.sparse.delta_len())
    }

    /// Slot of `id` if it is live and not expired at the store clock's `now`.
    pub(super) fn visible_slot(&self, id: RecordId) -> Option<usize> {
        let slot = self.slot_of(id)?;
        (!self.expiry.is_expired(slot, self.clock.now_ms())).then_some(slot)
    }

    /// Live records not expired now. Saturates: `len()` and the like read a poisoned store too,
    /// whose counts a panic may have left inconsistent.
    pub(super) fn visible_count(&self) -> usize {
        self.live_count
            .saturating_sub(self.expiry.expired_count(self.clock.now_ms()))
    }

    /// Expired-but-unpurged slots at `now`, or `None` when none (the fast path).
    pub(super) fn expired_now(&self) -> Option<RoaringBitmap> {
        self.expiry.expired_bitmap(self.clock.now_ms())
    }

    /// Refuse a call that reads or changes the directory once the store is closed.
    pub(super) fn ensure_open(&self) -> Result<()> {
        if self.closed {
            return Err(UltrafineError::StoreClosed {
                name: self.name.clone(),
            });
        }
        Ok(())
    }

    /// Single choke point for every mutation: refuses writes once a WAL write, sync or
    /// checkpoint failed, once the store is closed, and on stores opened with
    /// `StoreOptions::open_readonly`.
    pub(super) fn ensure_writable(&self) -> Result<()> {
        self.wal_sync.check()?;
        self.ensure_open()?;
        if self.read_only {
            return Err(UltrafineError::ReadOnlyStore {
                name: self.name.clone(),
            });
        }
        Ok(())
    }

    /// Refuse vectors of `dim` values if the store's dimension is another.
    pub(super) fn check_dim(&self, dim: usize) -> Result<()> {
        match self.dim {
            Some(expected) if expected != dim => {
                Err(UltrafineError::DimMismatch { expected, got: dim })
            }
            _ => Ok(()),
        }
    }

    pub(super) fn ensure_dim_and_index(&mut self, dim: usize) -> Result<()> {
        if self.dim.is_some() {
            return Ok(());
        }
        self.vectors = Some(Vectors::new(VerifiedIndex::empty(dim)?, &[])?);
        self.dim = Some(dim);
        Ok(())
    }

    /// Live slot of `id` (expired or not).
    pub(super) fn slot_of(&self, id: RecordId) -> Option<usize> {
        self.ids
            .slot(id, &self.slot_to_id, &self.slot_to_doc_id, &self.tombstones)
    }

    /// Live slots sharing `doc_id`, ascending.
    pub(super) fn doc_slots_of(&self, doc_id: &str) -> Vec<u32> {
        self.ids.doc_slots(
            doc_id,
            &self.slot_to_id,
            &self.slot_to_doc_id,
            &self.tombstones,
        )
    }

    /// Live slots of the records of `doc_ids` whose id is not in `keep`.
    pub(super) fn doc_slots_except(
        &self,
        doc_ids: &HashSet<&str>,
        keep: &[RecordId],
    ) -> Vec<usize> {
        if doc_ids.is_empty() {
            return Vec::new();
        }
        let keep: HashSet<RecordId> = keep.iter().copied().collect();
        doc_ids
            .iter()
            .flat_map(|doc_id| self.doc_slots_of(doc_id))
            .map(|slot| slot as usize)
            .filter(|&slot| !keep.contains(&self.slot_to_id[slot]))
            .collect()
    }

    /// Set `slot`'s expiry, leaving a shared index unshared when nothing changes.
    fn set_expiry(&mut self, slot: usize, at: Option<u64>) {
        if at.is_some() || self.expiry.contains(slot) {
            Arc::make_mut(&mut self.expiry).set(slot, at);
        }
    }

    pub(super) fn tombstone_slot(&mut self, slot: usize) -> Result<()> {
        debug_assert!(!self.tombstones.get(slot));
        self.ids.remove(
            slot,
            &self.slot_to_id,
            &self.slot_to_doc_id,
            &self.tombstones,
        );
        let old_payload = if self.meta_index.has_fields() {
            Some(self.payloads.read_value(slot)?)
        } else {
            None
        };
        Arc::make_mut(&mut self.meta_index).remove_slot(slot, old_payload.as_ref());
        self.set_expiry(slot, None);
        self.tombstones.set(slot, true);
        self.live_count -= 1;
        self.payloads.clear_slot(slot);
        self.slot_to_doc_id.set(slot, None);
        Ok(())
    }

    pub(super) fn check_slot_capacity(&self, add: usize) -> Result<()> {
        // Slots are u32 throughout (id index, payload and expiry bitmaps).
        #[cfg(not(test))]
        let max = u32::MAX as usize;
        #[cfg(test)]
        let max = tests::MAX_SLOTS.get();
        if self.slot_to_id.len().saturating_add(add) > max {
            return Err(UltrafineError::InvalidParameter(
                "store is full: at most 2^32 - 1 slots (compact to reclaim deleted ones)".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn precheck_overwrite_payloads(&self, ids: &[RecordId]) -> Result<()> {
        self.precheck_slot_payloads(ids.iter().filter_map(|&id| self.slot_of(id)))
    }

    /// Read the disk payloads that tombstoning `slots` reads for payload-index maintenance, so a
    /// damaged frame fails the plan, before anything is logged or applied.
    pub(super) fn precheck_slot_payloads(
        &self,
        slots: impl IntoIterator<Item = usize>,
    ) -> Result<()> {
        if self.meta_index.has_fields() && self.payloads.is_disk_backed() {
            for slot in slots {
                let _ = self.payloads.read_value(slot)?;
            }
        }
        Ok(())
    }

    pub(super) fn reserve_slots(&mut self, add: usize) {
        self.tombstones.reserve(add);
    }

    pub(super) fn register_pushed_slot(
        &mut self,
        slot: usize,
        id: RecordId,
        doc_id: Option<String>,
        norm_q20: u64,
        payload: Payload,
        sparse: Option<&SparseVector>,
    ) -> Result<()> {
        if let Some(old_slot) = self.slot_of(id) {
            self.tombstone_slot(old_slot)?;
        }
        debug_assert_eq!(slot, self.slot_to_id.len());
        self.slot_to_id.push(id);
        self.slot_to_doc_id.push(doc_id);
        self.tombstones.push(false);
        self.ids.insert(
            slot,
            &self.slot_to_id,
            &self.slot_to_doc_id,
            &self.tombstones,
        );
        Arc::make_mut(&mut self.meta_index).insert_slot(slot, &payload);
        self.set_expiry(slot, expiry_of(&payload));
        self.payloads.push(payload);
        self.max_norm_q20 = self.max_norm_q20.max(norm_q20);
        self.doc_norms_q20.push(norm_q20);
        Arc::make_mut(&mut self.sparse).push_row(sparse);
        self.live_count += 1;
        Ok(())
    }

    pub(super) fn insert_slot(
        &mut self,
        id: RecordId,
        doc_id: Option<String>,
        padded_i16: &[i16],
        norm_q20: u64,
        payload: Payload,
        sparse: Option<&SparseVector>,
    ) -> Result<()> {
        self.check_slot_capacity(1)?;
        self.precheck_overwrite_payloads(std::slice::from_ref(&id))?;
        let slot = self
            .vectors
            .as_mut()
            .expect("vectors initialized")
            .push_batch(padded_i16, &[norm_q20])?;
        self.register_pushed_slot(slot, id, doc_id, norm_q20, payload, sparse)
    }

    /// Write this version's Main files into `gen_dir`, returning the payload spans and the
    /// streaming block checksums written to `checksums.bin`. `proceed` runs between files; its
    /// error ends the write and is returned.
    pub(super) fn save_gen_files(
        &self,
        gen_dir: &Path,
        proceed: impl Fn() -> Result<()>,
    ) -> Result<(Vec<Option<PayloadSpan>>, ChecksumTable)> {
        fs::create_dir_all(gen_dir)?;
        let mut files = Vec::with_capacity(5);
        if let Some(v) = &self.vectors {
            files.extend(v.save(gen_dir)?);
        }
        proceed()?;
        let slots_to_write: Vec<Option<usize>> = (0..self.tombstones.len())
            .map(|s| (!self.tombstones.get(s)).then_some(s))
            .collect();
        let (spans, payload_crcs) = self.payloads.write_generation_hashed(
            &slots_to_write,
            &gen_dir.join("payloads.bin"),
            |s| self.slot_to_id[s],
        )?;
        files.push(payload_crcs);
        proceed()?;
        let segment = Segment {
            from: 0,
            dim: self.dim,
            sparse_nnz: self.sparse.nnz() as u64,
            indexed_fields: self.meta_index.schema(),
            ids: self.slot_to_id.to_vec(),
            doc_ids: self.slot_to_doc_id.to_vec(),
            payload_spans: spans,
            doc_norms_q20: self.doc_norms_q20.to_vec(),
            patches: Vec::new(),
            expiries: self.expiry.entries(),
            tombstone_words: self.tombstones.words(),
        };
        let table = write_segment(gen_dir, &segment, files, |path| self.sparse.write(path))?;
        Ok((segment.payload_spans, table))
    }

    /// Write this version as generation `gen_id` with a fresh WAL into `staging`, ready to commit.
    fn stage_generation(&self, staging: &mut Staging, gen_id: u64) -> Result<StagedGen> {
        let gen_dir = staging.claim(&gen_dir_name(gen_id))?;
        let (spans, table) = self.save_gen_files(&gen_dir, || Ok(()))?;
        let wal = self.stage_wal(staging, gen_id)?;
        let manifest = self.manifest(gen_id, gen_id, Vec::new());
        staging.ready(&manifest)?;
        Ok(StagedGen {
            manifest,
            gen_dir,
            spans,
            table,
            wal,
        })
    }

    /// The empty WAL of checkpoint `gen_id`.
    pub(super) fn stage_wal(&self, staging: &mut Staging, gen_id: u64) -> Result<WalWriter> {
        let path = staging.claim(&wal_file_name(gen_id))?;
        WalWriter::create_new(&path, gen_id, self.last_seq, self.config.fsync_policy)
    }

    /// Save this version as a store in `dir`, which is not the store's own directory and is
    /// locked by the caller, replacing a store already there.
    pub(super) fn write_copy(&self, dir: &Path) -> Result<()> {
        let old_gen = if dir.join("manifest.json").exists() {
            read_manifest(dir)?.gen_id
        } else {
            0
        };
        let mut staging = Staging::new(dir);
        let staged = self.stage_generation(&mut staging, next_gen_id(old_gen)?)?;
        staging.commit()?;
        let _ = cleanup_orphaned_files(dir, &staged.manifest);
        Ok(())
    }

    /// The manifest naming checkpoint `gen_id` over Main `main_gen` and `chunks`.
    pub(super) fn manifest(&self, gen_id: u64, main_gen: u64, chunks: Vec<u64>) -> Manifest {
        Manifest {
            format_version: FORMAT_VERSION,
            name: self.name.clone(),
            gen_id,
            main_gen,
            chunks,
            wal_file: wal_file_name(gen_id),
            dim: self.dim,
            metric: self.metric,
            last_seq: self.last_seq,
            metadata: self.metadata.clone(),
            cluster_key: self.cluster_key.clone(),
            sparse_scale: self.sparse_scale,
            unique_doc_ids: self.ids.doc_ids_unique(),
        }
    }

    /// Write the next checkpoint of this version into `dir`, the store's own directory: a delta
    /// chunk when [`Self::chunk_plan`] allows one, else a full generation; either with a fresh
    /// WAL. Reads only: a snapshot can write it while searches run. No write may land before the
    /// result is committed and installed.
    pub(super) fn checkpoint_write(&self, dir: &Path) -> Result<Checkpointed> {
        let mut staging = Staging::new(dir);
        let files = if let Some(plan) = self.chunk_plan() {
            CheckpointFiles::Delta(self.write_chunk(&mut staging, plan)?)
        } else {
            let StagedGen {
                manifest,
                gen_dir,
                spans,
                table,
                wal,
            } = self.stage_generation(&mut staging, next_gen_id(self.gen_id)?)?;
            // Map the new files here, so the install is a swap of fields.
            let vectors = match self.vectors.as_ref() {
                Some(_) if self.use_mmap => {
                    let norms = self.doc_norms_q20.to_vec();
                    Some(Vectors::new(map_written(&gen_dir, &table)?, &norms)?)
                }
                _ => None,
            };
            CheckpointFiles::Full {
                manifest,
                vectors,
                payloads: PayloadStore::open_disk(&gen_dir.join("payloads.bin"), spans)?,
                wal,
            }
        };
        Ok(Checkpointed { files, staging })
    }

    /// Switch to the committed checkpoint `files`; requires that no write landed since it was
    /// written. Returns the committed manifest for orphan cleanup after the version is published.
    pub(super) fn checkpoint_install(&mut self, files: CheckpointFiles) -> Result<Manifest> {
        match files {
            CheckpointFiles::Delta(chunk) => self.install_chunk(chunk),
            CheckpointFiles::Full {
                manifest,
                vectors,
                payloads,
                wal,
            } => {
                if let Some(v) = vectors {
                    self.vectors = Some(v);
                }
                self.payloads = payloads;
                self.gen_id = manifest.gen_id;
                self.disk = DiskLayout::full(
                    manifest.gen_id,
                    self.slot_to_id.len(),
                    self.layout_epoch,
                    manifest.last_seq,
                );
                self.install_wal(wal)?;
                Ok(manifest)
            }
        }
    }

    /// Checkpoint a change of this version that no WAL frame records. Any failure poisons the
    /// store: memory is then ahead of the disk.
    pub(super) fn checkpoint_inner(&mut self) -> Result<()> {
        self.ensure_writable()?;
        let Some(dir) = self.persist_dir.clone() else {
            return Ok(());
        };
        let manifest = self
            .checkpoint_write(&dir)
            .and_then(|c| {
                c.staging.commit()?;
                self.checkpoint_install(c.files)
            })
            .map_err(|e| self.wal_sync.poison(e))?;
        let _ = cleanup_orphaned_files(&dir, &manifest);
        Ok(())
    }

    /// Whether this version may hold writes that are neither logged nor checkpointed although
    /// [`Durability::Wal`] promises it: a persisted store before its first checkpoint.
    pub(super) fn may_hold_unlogged_writes(&self) -> bool {
        !self.closed && self.wal_durable() && self.persist_dir.is_some() && self.wal.is_none()
    }

    /// Sync the WAL now (any policy), poisoning the store on failure. The caller holds the
    /// writer mutex, so every appended frame is applied and `last_seq` covers it.
    pub(super) fn sync_wal(&self) -> Result<()> {
        let Some(mut wal) = self.wal_lock() else {
            return Ok(());
        };
        if let Err(e) = wal.flush() {
            return Err(self.wal_sync.poison(e));
        }
        self.wal_sync.mark_durable(self.last_seq);
        Ok(())
    }

    /// Start appending to `wal` (everything up to `last_seq` is durable: a fresh generation
    /// or a synced replay). `GroupCommit` and `Batched` keep a second handle for syncing
    /// outside the lock.
    pub(super) fn install_wal(&mut self, mut wal: WalWriter) -> Result<()> {
        let file = match self.config.fsync_policy {
            FsyncPolicy::GroupCommit => Some(wal.try_clone_file()?),
            FsyncPolicy::EveryOp | FsyncPolicy::Batched { .. } => {
                wal.defer_sync();
                Some(wal.try_clone_file()?)
            }
            FsyncPolicy::None => None,
        };
        self.wal_sync.reset(file, self.last_seq);
        self.wal = Some(Arc::new(Mutex::new(wal)));
        Ok(())
    }

    /// Persist `self.metadata` and `self.cluster_key` per the rule documented on
    /// `VerifiedStore::set_metadata`. On an error the caller restores both; one that may have
    /// left the new values on disk poisons the store.
    pub(super) fn persist_metadata(&mut self) -> Result<()> {
        let Some(dir) = self.persist_dir.clone() else {
            return Ok(());
        };
        if dir.join("manifest.json").exists() {
            let mut manifest = read_manifest(&dir)?;
            manifest.metadata = self.metadata.clone();
            manifest.cluster_key = self.cluster_key.clone();
            let mut staging = Staging::new(&dir);
            staging.write_manifest(&manifest)?;
            return staging.commit().map_err(|e| self.wal_sync.poison(e));
        }
        if self.wal_durable() {
            self.checkpoint_inner()
        } else {
            Ok(())
        }
    }

    /// After a write was applied: record its appended frames (`last_seq`, the sync it leaves
    /// to the caller) and flag a checkpoint it made due, run by the caller after publishing. A
    /// [`Durability::Wal`] store that has no WAL yet flags its first generation instead.
    pub(super) fn finish_applied(&mut self, appended: Option<Appended>) -> Result<()> {
        if !self.wal_durable() || self.persist_dir.is_none() {
            return Ok(());
        }
        if self.wal.is_none() {
            self.checkpoint_due = true;
            return Ok(());
        }
        let Some(a) = appended else {
            return Ok(());
        };
        self.last_seq = a.last_seq;
        match self.config.fsync_policy {
            FsyncPolicy::GroupCommit => self.pending_sync = Some(a.last_seq),
            FsyncPolicy::Batched { .. } if a.sync_due => self.pending_sync = Some(a.last_seq),
            FsyncPolicy::EveryOp | FsyncPolicy::Batched { .. } | FsyncPolicy::None => {}
        }
        self.checkpoint_due |= a.checkpoint_due;
        Ok(())
    }

    /// [`Durability::Wal`]: writes are logged once the store has a directory and a WAL.
    pub(super) fn wal_durable(&self) -> bool {
        self.durability == Durability::Wal
    }

    /// Whether writes build WAL frames: a [`Durability::Wal`] store with a directory. Before its
    /// first checkpoint there is no WAL to append them to; their lengths are checked all the same,
    /// because a record that this checkpoint then refused would poison the store.
    pub(super) fn logs_to_wal(&self) -> bool {
        self.wal_durable() && self.persist_dir.is_some()
    }

    /// The WAL writer, locked (`None` without a WAL).
    pub(super) fn wal_lock(&self) -> Option<MutexGuard<'_, WalWriter>> {
        self.wal
            .as_deref()
            .map(|w| w.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Replace the payload of live `slot`, keeping payload indexes and TTL in step. `old` is the
    /// current payload when the caller has already read it.
    pub(super) fn replace_payload(
        &mut self,
        slot: usize,
        new: Payload,
        old: Option<Payload>,
    ) -> Result<()> {
        if self.meta_index.has_fields() {
            let old = match old {
                Some(v) => v,
                None => self.payloads.read_value(slot)?,
            };
            Arc::make_mut(&mut self.meta_index).update_slot(slot, &old, &new);
        }
        self.set_expiry(slot, expiry_of(&new));
        self.payloads.set(slot, new);
        Ok(())
    }

    /// Tombstone `slots` (live, distinct) and flag an auto-compaction if one is due.
    pub(super) fn tombstone_slots(&mut self, slots: &[usize]) -> Result<usize> {
        for &slot in slots {
            self.tombstone_slot(slot)?;
        }
        self.maybe_auto_compact();
        Ok(slots.len())
    }

    /// Flag a compaction once tombstones reach `auto_compact_tombstone_ratio`; the calling
    /// write runs it after releasing the write lock.
    pub(super) fn maybe_auto_compact(&mut self) {
        let Some(ratio) = self.config.auto_compact_tombstone_ratio else {
            return;
        };
        let total = self.tombstones.len();
        let dead = total.saturating_sub(self.live_count);
        if total > 0 && (dead as f64 / total as f64) >= ratio {
            self.compact_due = true;
        }
    }

    pub(super) fn apply_wal_op(&mut self, op: WalOp) -> Result<()> {
        match op {
            WalOp::Upsert {
                id,
                doc_id,
                vec,
                payload_json,
                sparse,
            } => {
                let payload: Payload = serde_json::from_slice(&payload_json).map_err(|e| {
                    UltrafineError::CorruptWal(format!("invalid WAL payload JSON: {e}"))
                })?;
                let raw_dim = vec.dim();
                if let Some(d) = self.dim
                    && raw_dim != d
                {
                    return Err(UltrafineError::CorruptWal(format!(
                        "WAL upsert dim mismatch: expected {d}, got {raw_dim}"
                    )));
                }
                let padded_dim = padded_dim_for(raw_dim)?;
                validate_exact_vector(&vec.codes, vec.norm_q20)
                    .map_err(|e| UltrafineError::CorruptWal(e.to_string()))?;
                let mut padded_i16 = vec![0i16; padded_dim];
                padded_i16[..raw_dim].copy_from_slice(&vec.codes);
                let norm = vec.norm_q20;
                self.ensure_dim_and_index(raw_dim)?;
                self.insert_slot(id, doc_id, &padded_i16, norm, payload, sparse.as_ref())?;
            }
            WalOp::Delete { id } => {
                if let Some(slot) = self.slot_of(id) {
                    self.tombstone_slot(slot)?;
                }
            }
            WalOp::UpdatePayload { id, payload_json } => {
                let payload: Payload = serde_json::from_slice(&payload_json).map_err(|e| {
                    UltrafineError::CorruptWal(format!("invalid WAL payload JSON: {e}"))
                })?;
                if let Some(slot) = self.slot_of(id) {
                    self.replace_payload(slot, payload, None)?;
                }
            }
            WalOp::Clear => self.clear_state()?,
        }
        Ok(())
    }

    /// Drop every record (keeping `dim`, metric, schema and metadata).
    pub(super) fn clear_state(&mut self) -> Result<()> {
        let dim = self.dim;
        self.vectors = None;
        self.slot_to_id.clear();
        self.slot_to_doc_id.clear();
        self.ids.reset(true);
        self.payloads.clear();
        Arc::make_mut(&mut self.meta_index).clear_data();
        Arc::make_mut(&mut self.expiry).clear();
        self.doc_norms_q20.clear();
        self.max_norm_q20 = 0;
        self.tombstones.clear();
        Arc::make_mut(&mut self.sparse).clear();
        self.layout_epoch = fresh_layout_epoch();
        self.live_count = 0;
        self.dim = None;
        if let Some(d) = dim {
            self.ensure_dim_and_index(d)?;
        }
        Ok(())
    }

    /// Build the compacted generation from a shared view, so readers keep running. `None` when
    /// the store has no index. On a persisted store the new generation, its WAL and its manifest
    /// are on disk on return, to be committed and then installed. Runs on the calling thread, which
    /// holds the writer mutex.
    pub(super) fn compact_build(&self) -> Result<Option<Compacted>> {
        let Some(vectors) = self.vectors.as_ref() else {
            return Ok(None);
        };
        let n_slots = vectors.len();
        let mut live_slots: Vec<usize> =
            (0..n_slots).filter(|&s| !self.tombstones.get(s)).collect();
        if let Some(ranks) = self
            .cluster_key
            .as_deref()
            .and_then(|f| self.meta_index.key_ranks(f, n_slots))
        {
            // Stable: within one key, and among slots without one, slot order is kept.
            live_slots.sort_by_key(|&s| ranks[s]);
        }
        let mut slot_to_id = Vec::with_capacity(self.live_count);
        let mut slot_to_doc_id = Vec::with_capacity(self.live_count);
        let mut norms = Vec::with_capacity(self.live_count);
        for &old_slot in &live_slots {
            slot_to_id.push(self.slot_to_id[old_slot]);
            slot_to_doc_id.push(self.slot_to_doc_id[old_slot].clone());
            norms.push(self.doc_norms_q20[old_slot]);
        }
        let tombstone_words = vec![0u64; self.live_count.div_ceil(64)];
        let tombstones = ChunkedBitset::from_words(&tombstone_words, self.live_count);
        let expiry = self.expiry.remapped(&live_slots);
        let sparse = self.sparse.compacted(&live_slots);

        let mut staging = None;
        let (index, payloads, disk) = if let Some(dir) = self
            .persist_dir
            .clone()
            .filter(|_| self.use_mmap || self.wal_durable())
        {
            let next_gen = next_gen_id(self.gen_id)?;
            let staging = staging.insert(Staging::new(&dir));
            let gen_dir = staging.claim(&gen_dir_name(next_gen))?;
            let (index, vec_crcs) = vectors.gather_to_dir(&live_slots, &gen_dir, self.use_mmap)?;
            let opt_slots: Vec<Option<usize>> = live_slots.iter().copied().map(Some).collect();
            let payload_path = gen_dir.join("payloads.bin");
            let (spans, payload_crcs) =
                self.payloads
                    .write_generation_hashed(&opt_slots, &payload_path, |s| self.slot_to_id[s])?;
            let mut files = Vec::with_capacity(5);
            files.extend(vec_crcs);
            files.push(payload_crcs);
            let segment = Segment {
                from: 0,
                dim: self.dim,
                sparse_nnz: sparse.nnz() as u64,
                indexed_fields: self.meta_index.schema(),
                ids: slot_to_id,
                doc_ids: slot_to_doc_id,
                payload_spans: spans,
                doc_norms_q20: norms,
                patches: Vec::new(),
                expiries: expiry.entries(),
                tombstone_words,
            };
            let table = write_segment(&gen_dir, &segment, files, |path| sparse.write(path))?;
            index.record_exact_blocks(&table)?;
            slot_to_id = segment.ids;
            slot_to_doc_id = segment.doc_ids;
            norms = segment.doc_norms_q20;
            let payloads = PayloadStore::open_disk(&payload_path, segment.payload_spans)?;
            let wal = self.stage_wal(staging, next_gen)?;
            let manifest = self.manifest(next_gen, next_gen, Vec::new());
            staging.ready(&manifest)?;
            (index, payloads, Some((wal, manifest)))
        } else {
            let index = vectors.gather_in_memory(&live_slots)?;
            let mut vals = Vec::with_capacity(self.live_count);
            for &old_slot in &live_slots {
                vals.push(Some(self.payloads.read_value(old_slot)?));
            }
            (index, PayloadStore::from_memory_values(vals), None)
        };
        let mut meta_index = (*self.meta_index).clone();
        meta_index.remap(&live_slots, n_slots);
        let vectors = Vectors::new(index, &norms)?;
        let max_norm_q20 = norms.iter().copied().max().unwrap_or(0);
        Ok(Some(Compacted {
            vectors,
            meta_index,
            payloads,
            slot_to_id,
            slot_to_doc_id,
            norms,
            max_norm_q20,
            tombstones,
            expiry,
            sparse,
            disk,
            staging,
        }))
    }

    /// Swap in `c`, whose files are committed. Requires that no write landed since
    /// [`Self::compact_build`] (same `last_seq`, slots, payload index schema). Returns the store
    /// directory and committed manifest for orphan cleanup after the version is published.
    pub(super) fn compact_install(&mut self, c: Compacted) -> Result<Option<(PathBuf, Manifest)>> {
        let Compacted {
            vectors,
            meta_index,
            payloads,
            slot_to_id,
            slot_to_doc_id,
            norms,
            max_norm_q20,
            tombstones,
            expiry,
            sparse,
            disk,
            staging: _,
        } = c;
        self.layout_epoch = fresh_layout_epoch();
        // Drops the old index, which maps files of the previous generation.
        self.vectors = Some(vectors);
        self.payloads = payloads;
        self.meta_index = Arc::new(meta_index);
        self.slot_to_id = ChunkedVec::from_vec(slot_to_id);
        self.slot_to_doc_id = ChunkedVec::from_vec(slot_to_doc_id);
        // Slots are renumbered: rebuild on the next id use.
        self.ids = LazyIds::new(self.ids.doc_ids_unique());
        self.max_norm_q20 = max_norm_q20;
        self.doc_norms_q20 = ChunkedVec::from_vec(norms);
        self.tombstones = tombstones;
        self.expiry = Arc::new(expiry);
        self.sparse = Arc::new(sparse);
        let mut cleanup = None;
        if let Some((wal, manifest)) = disk {
            self.gen_id = manifest.gen_id;
            self.disk = DiskLayout::full(
                manifest.gen_id,
                self.slot_to_id.len(),
                self.layout_epoch,
                manifest.last_seq,
            );
            self.install_wal(wal)?;
            if let Some(dir) = &self.persist_dir {
                cleanup = Some((dir.clone(), manifest));
            }
        }
        Ok(cleanup)
    }
}

#[cfg(test)]
mod tests {
    use crate::record_id::RecordId;
    use crate::{ExactRecord, Metric, UltrafineError, UpsertRecord, VerifiedStore};

    thread_local! {
        /// The most slots a store written by this thread takes.
        pub(super) static MAX_SLOTS: std::cell::Cell<usize> =
            const { std::cell::Cell::new(u32::MAX as usize) };
    }

    /// Slots are `u32`: a store takes 2^32 - 1 of them and refuses one more.
    #[test]
    fn slots_past_u32_are_refused() {
        let s = VerifiedStore::in_memory(Some(4), Metric::Cosine).unwrap();
        let g = s.read_inner();
        g.check_slot_capacity(u32::MAX as usize).unwrap();
        for add in [u32::MAX as usize + 1, usize::MAX] {
            assert!(matches!(
                g.check_slot_capacity(add),
                Err(UltrafineError::InvalidParameter(_))
            ));
        }
    }

    /// Every write that takes a slot is refused by a full store before it is logged or applied.
    #[test]
    fn a_full_store_refuses_every_write_that_takes_a_slot() {
        let tmp = tempfile::TempDir::new().unwrap();
        let s = VerifiedStore::options()
            .dim(2)
            .metric(Metric::Cosine)
            .create(tmp.path().join("s"))
            .unwrap();
        let rec = |id: u64| UpsertRecord::new(vec![1.0f32, id as f32]).with_id(RecordId::from(id));
        s.upsert(vec![rec(1), rec(2)]).unwrap();
        let page = s.list_page(None, 1, None, true).unwrap();
        let exact = page.vectors.unwrap().remove(0);
        let state = || (s.last_seq(), s.state_hash(None).unwrap());
        let before = state();

        MAX_SLOTS.set(2);
        let refused = [
            s.upsert(vec![rec(3)]).map(drop),
            s.replace_documents(&["d"], vec![rec(3).with_doc_id("d")])
                .map(drop),
            s.upsert_exact(vec![ExactRecord::new(RecordId::from(3), exact)])
                .map(drop),
            s.update_vector(RecordId::from(1), &[0.0f32, 1.0]).map(drop),
        ];
        for (i, r) in refused.into_iter().enumerate() {
            assert!(
                matches!(r, Err(UltrafineError::InvalidParameter(_))),
                "{i}: {r:?}"
            );
        }
        assert_eq!(state(), before);

        MAX_SLOTS.set(3);
        s.upsert(vec![rec(3)]).unwrap();
        assert_eq!(s.len(), 3);
    }
}
