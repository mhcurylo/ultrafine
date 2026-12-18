//! Unified mutable `VerifiedStore` and `StoreManager`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

mod chunks;
mod ids;
mod inner;
mod integrity;
mod manager;
mod persist;
mod search;
mod types;
mod vectors;

use chunks::{DiskLayout, load_layout};
use ids::LazyIds;
use inner::*;
use integrity::*;
use persist::*;
use search::*;
use vectors::{VectorPart, Vectors};

pub use manager::StoreManager;
pub use types::{
    CheckStatus, CollectionInfo, ExactRecord, ExactVector, FileCheck, HybridSearchHit,
    HybridSearchResult, ListCursor, ListPage, Metric, ScrubCursor, ScrubIssue, ScrubProgress,
    SearchOptions, SparseSearchHit, SparseSearchResult, StoreSearchHit, StoreSearchResult,
    StoreStats, StoredRecord, UpsertRecord, UpsertRecordF64, VerifyReport,
};

use crate::bitset::ChunkedBitset;
use crate::checksum;
use crate::cow_vec::ChunkedVec;
use crate::engine::{
    BULK_PAR_MIN_DOCS, DocRec, HybridMapSpec, Identity, IntMapSpec, S_REF, SCAN_PAR_MIN_DOCS,
    ScanMask, SearchCertificate, TieOrder, TiePolicy, VerifiedIndex, mmr_select, padded_dim_for,
    u_sq_bound,
};
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::meta_index::{EvalPlan, FieldIndexType, MetaLayers, MetadataIndex};
use crate::payload::{PayloadSpan, PayloadStore};
pub use crate::quant::NORM_Q20_LIMIT;
use crate::quant::{
    prepare_unit_f32_into, prepare_unit_f32_padded, prepare_unit_f64_into, prepare_unit_f64_padded,
    q20_to_f64, validate_finite_f32, validate_finite_f64,
};
use crate::sparse::{
    SPARSE_FILE, SlotScores, SparseIndex, SparseLayers, SparseSearchStats, SparseVector,
};
use crate::state_hash::StateHasher;
use crate::threads::{INLINE, ThreadBudget, Threads, fan_out};
use crate::threshold;
use crate::ttl::{Clock, ExpiryLayers, SystemClock, expiry_of, validate_expiry};
use crate::wal::{
    DirLock, FsyncPolicy, MANIFEST_FORMAT_VERSION, Manifest, StoreConfig, WalOp, WalSync,
    WalVector, WalWriter, cleanup_orphaned_files, gen_dir_name, read_manifest, replay_wal_with,
    sync_dir, wal_file_name, write_manifest_atomic,
};

#[derive(Default)]
struct SearchTelemetry {
    total_queries: AtomicU64,
    total_candidates_scanned: AtomicU64,
    total_exact_reads: AtomicU64,
    total_pruned: AtomicU64,
}

impl SearchTelemetry {
    fn record(&self, cert: &SearchCertificate) {
        self.total_queries.fetch_add(1, Ordering::Relaxed);
        self.total_candidates_scanned
            .fetch_add(cert.total_docs as u64, Ordering::Relaxed);
        self.total_exact_reads
            .fetch_add(cert.exact_reads_performed as u64, Ordering::Relaxed);
        self.total_pruned
            .fetch_add(cert.pruned_count as u64, Ordering::Relaxed);
    }
}

/// The stored scale wins; a different requested one is an error (it would silently change the
/// meaning of every stored weight). A store without one adopts the requested scale.
fn resolve_sparse_scale(stored: Option<u32>, requested: Option<u32>) -> Result<Option<u32>> {
    match (stored, requested) {
        (Some(a), Some(b)) if a != b => Err(UltrafineError::InvalidParameter(format!(
            "sparse_scale {b} conflicts with the store's persisted scale {a}"
        ))),
        (Some(a), _) => Ok(Some(a)),
        (None, r) => Ok(r),
    }
}

/// A unit query padded to the index width, with its integer norm.
type PaddedQuery = (Vec<i16>, u64);

/// Queries sharing one filter: the filter and their positions in the batch.
type FilterGroup<'a> = (Option<&'a FilterExpr>, Vec<usize>);

trait FloatRecord: Sync {
    fn vector_len(&self) -> usize;
    fn payload(&self) -> &Value;
    fn doc_id(&self) -> Option<&str>;
    fn sparse(&self) -> Option<&SparseVector>;
    fn take_id(&mut self) -> Option<String>;
    fn into_parts(self) -> (Option<String>, Value, Option<SparseVector>);
    fn prepare_into(&self, dst: &mut [i16]) -> Result<u64>;
}

impl FloatRecord for UpsertRecord {
    fn vector_len(&self) -> usize {
        self.vector.len()
    }
    fn payload(&self) -> &Value {
        &self.payload
    }
    fn doc_id(&self) -> Option<&str> {
        self.doc_id.as_deref()
    }
    fn sparse(&self) -> Option<&SparseVector> {
        self.sparse.as_ref()
    }
    fn take_id(&mut self) -> Option<String> {
        self.id.take()
    }
    fn into_parts(self) -> (Option<String>, Value, Option<SparseVector>) {
        (self.doc_id, self.payload, self.sparse)
    }
    fn prepare_into(&self, dst: &mut [i16]) -> Result<u64> {
        prepare_unit_f32_into(&self.vector, dst)
    }
}

impl FloatRecord for UpsertRecordF64 {
    fn vector_len(&self) -> usize {
        self.vector.len()
    }
    fn payload(&self) -> &Value {
        &self.payload
    }
    fn doc_id(&self) -> Option<&str> {
        self.doc_id.as_deref()
    }
    fn sparse(&self) -> Option<&SparseVector> {
        self.sparse.as_ref()
    }
    fn take_id(&mut self) -> Option<String> {
        self.id.take()
    }
    fn into_parts(self) -> (Option<String>, Value, Option<SparseVector>) {
        (self.doc_id, self.payload, self.sparse)
    }
    fn prepare_into(&self, dst: &mut [i16]) -> Result<u64> {
        prepare_unit_f64_into(&self.vector, dst)
    }
}

fn prepare_batch_queries<T>(
    queries: &[Vec<T>],
    dim: usize,
    padded_dim: usize,
    prepare: fn(&[T], usize) -> Result<PaddedQuery>,
) -> Result<(Vec<Vec<i16>>, Vec<u64>)> {
    queries
        .iter()
        .map(|q| {
            if q.len() != dim {
                return Err(UltrafineError::DimMismatch {
                    expected: dim,
                    got: q.len(),
                });
            }
            prepare(q, padded_dim)
        })
        .collect::<Result<Vec<_>>>()
        .map(|pairs| pairs.into_iter().unzip())
}

/// Thread-safe (`Send + Sync`) mutable vector store over `VerifiedIndex`.
pub struct VerifiedStore {
    /// The published version. A read clones the `Arc` and runs on that snapshot with no lock
    /// held; a write publishes a new version ([`InnerWrite`]).
    inner: Mutex<Arc<StoreInner>>,
    /// Serializes every state change. Lock order: `writer`, then `inner`. Holding `writer`
    /// fixes the state while readers continue on snapshots: `compact()` builds the new
    /// generation that way and publishes only the swap.
    writer: Mutex<()>,
    /// Held by the one fold in progress (see [`Self::fold_deltas`]).
    fold: Mutex<()>,
    /// The exclusive directory lock of a writable persisted store, released by `close()`.
    dir_lock: Mutex<Option<DirLock>>,
    telemetry: SearchTelemetry,
    /// Where scans run; queries cap their share with `SearchOptions::threads`.
    threads: ThreadBudget,
    /// Process that opened the handle: a forked child never syncs an inherited WAL on drop.
    owner_pid: u32,
}

impl Drop for VerifiedStore {
    /// Best-effort sync of a still-open writer's WAL (`Batched` / `None` / `GroupCommit` tails),
    /// skipped in a forked child and on a poisoned store. Errors are ignored: call
    /// [`VerifiedStore::close`] to observe them.
    fn drop(&mut self) {
        if std::process::id() != self.owner_pid {
            return;
        }
        let inner = self.read_inner();
        if inner.wal_sync.check().is_ok()
            && let Some(mut wal) = inner.wal_lock()
        {
            let _ = wal.flush();
        }
    }
}

/// What a write's `plan` step decided (`VerifiedStore::mutate`).
enum Planned<P, T> {
    /// Nothing to change or log.
    Done(T),
    /// Log `ops`, then apply `change`.
    Apply { ops: Vec<WalOp>, change: P },
}

/// An `update` / `update_f64` change of one live record.
enum Update {
    Vector {
        doc_id: Option<String>,
        padded_i16: Vec<i16>,
        norm: u64,
        payload: Value,
        sparse: Option<SparseVector>,
    },
    Payload {
        slot: usize,
        payload: Value,
        /// The current payload, when payload indexes need it.
        old: Option<Value>,
    },
}

/// Tombstone `slots` (live, distinct), logged as one `Delete` per slot; nothing if empty.
fn plan_tombstones(guard: &StoreInner, slots: Vec<usize>) -> Result<Planned<Vec<usize>, usize>> {
    if slots.is_empty() {
        return Ok(Planned::Done(0));
    }
    guard.precheck_slot_payloads(slots.iter().copied())?;
    let ops = if guard.logs_to_wal() {
        slots
            .iter()
            .map(|&slot| WalOp::Delete {
                id: guard.slot_to_id[slot]
                    .clone()
                    .expect("live slot must have id"),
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
struct PoisonOnUnwind(Arc<WalSync>);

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
/// the slot locked (readers that arrive wait for the change). Otherwise the change goes to a
/// copy-on-write clone, published when the guard drops, so readers never wait for it.
struct InnerWrite<'a> {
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
            *self.slot.lock().unwrap_or_else(PoisonError::into_inner) = Arc::from(next);
        }
    }
}

/// [`VerifiedStore::write_lock`]: the write lock, then the writer mutex, released in that order.
struct WriteGuard<'a> {
    inner: InnerWrite<'a>,
    _writer: MutexGuard<'a, ()>,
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

fn merge_json_patch(existing: &Value, patch: &Value) -> Value {
    match (existing, patch) {
        (Value::Object(dst), Value::Object(src)) => {
            let mut merged = dst.clone();
            for (k, v) in src {
                let next = match merged.get(k) {
                    Some(prev @ Value::Object(_)) if v.is_object() => merge_json_patch(prev, v),
                    _ => v.clone(),
                };
                merged.insert(k.clone(), next);
            }
            Value::Object(merged)
        }
        _ => patch.clone(),
    }
}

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

/// Read one payload; `strict == false` maps a corrupt frame to `null` (legacy lenient reads).
fn read_payload(payloads: &PayloadStore, slot: usize, strict: bool) -> Result<Value> {
    match payloads.read_value(slot) {
        Ok(v) => Ok(v),
        Err(e) if strict => Err(e),
        Err(_) => Ok(Value::Null),
    }
}

fn encode_payload_json(payload: &Value) -> Vec<u8> {
    serde_json::to_vec(payload).expect("serde_json::Value serialization is infallible")
}

impl VerifiedStore {
    /// A purely in-memory store (no directory, no WAL); `dim` may be `None` to infer it on the
    /// first upsert. Shorthand for `new("memory", dim, metric, None, false, false)`.
    pub fn in_memory(dim: Option<usize>, metric: Metric) -> Result<Self> {
        Self::new("memory", dim, metric, None, false, false)
    }

    /// Run this store's scans on `budget`. Clones of one budget share its pool, so many
    /// stores can split one set of threads.
    #[must_use]
    pub fn with_threads(mut self, budget: ThreadBudget) -> Self {
        self.threads = budget;
        self
    }

    /// The store's thread budget.
    #[must_use]
    pub fn thread_budget(&self) -> &ThreadBudget {
        &self.threads
    }

    /// Create a new `VerifiedStore` (`dim` may be `None` to infer on first upsert).
    pub fn new(
        name: impl Into<String>,
        dim: Option<usize>,
        metric: Metric,
        persist_dir: Option<PathBuf>,
        auto_persist: bool,
        use_mmap: bool,
    ) -> Result<Self> {
        Self::new_with_config(
            name,
            dim,
            metric,
            persist_dir,
            auto_persist,
            use_mmap,
            StoreConfig::default(),
        )
    }

    /// Create a new `VerifiedStore` with explicit WAL & durability configuration.
    pub fn new_with_config(
        name: impl Into<String>,
        dim: Option<usize>,
        metric: Metric,
        persist_dir: Option<PathBuf>,
        auto_persist: bool,
        use_mmap: bool,
        config: StoreConfig,
    ) -> Result<Self> {
        config.validate()?;
        let dir_lock = match persist_dir {
            Some(ref dir) => {
                fs::create_dir_all(dir)?;
                Some(DirLock::acquire(dir)?)
            }
            None => None,
        };
        let mut inner = StoreInner {
            name: name.into(),
            metric,
            dim: None,
            vectors: None,
            slot_to_id: ChunkedVec::new(),
            slot_to_doc_id: ChunkedVec::new(),
            ids: LazyIds::with_unique_hint(Some(true)),
            payloads: PayloadStore::new_memory(),
            meta_index: Arc::new(MetaLayers::new()),
            doc_norms_q20: ChunkedVec::new(),
            max_norm_q20: 0,
            tombstones: ChunkedBitset::new(),
            live_count: 0,
            persist_dir,
            auto_persist,
            use_mmap,
            config,
            gen_id: 0,
            last_seq: 0,
            wal: None,
            closed: false,
            read_only: false,
            metadata: BTreeMap::new(),
            layout_epoch: fresh_layout_epoch(),
            expiry: Arc::default(),
            clock: Arc::new(SystemClock),
            applied_wal_len: None,
            sparse: Arc::default(),
            sparse_scale: config.sparse_scale,
            wal_sync: Arc::default(),
            pending_sync: None,
            compact_due: false,
            checkpoint_due: false,
            disk: DiskLayout::default(),
        };
        if let Some(d) = dim {
            inner.ensure_dim_and_index(d)?;
        }
        Ok(Self {
            inner: Mutex::new(Arc::new(inner)),
            writer: Mutex::new(()),
            fold: Mutex::new(()),
            dir_lock: Mutex::new(dir_lock),
            telemetry: SearchTelemetry::default(),
            threads: ThreadBudget::Global,
            owner_pid: std::process::id(),
        })
    }

    /// Open an existing directory (`manifest.json`), or create a new store there.
    ///
    /// # Example
    ///
    /// ```
    /// use ultrafine_vec::{Metric, UpsertRecord, VerifiedStore};
    ///
    /// # fn main() -> ultrafine_vec::Result<()> {
    /// let dir = tempfile::tempdir().unwrap();
    /// let store = VerifiedStore::open_or_create("docs", dir.path(), Some(4), Metric::Cosine, true, false)?;
    /// store.upsert(vec![UpsertRecord {
    ///     id: Some("a".into()),
    ///     doc_id: None,
    ///     vector: vec![1.0, 0.0, 0.0, 0.0],
    ///     payload: serde_json::json!({}),
    ///     sparse: None,
    /// }])?;
    /// drop(store);
    ///
    /// // Reopening the same directory recovers the data.
    /// let store = VerifiedStore::open_or_create("docs", dir.path(), Some(4), Metric::Cosine, true, false)?;
    /// assert_eq!(store.len(), 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn open_or_create(
        name: impl Into<String>,
        dir: impl AsRef<Path>,
        dim: Option<usize>,
        metric: Metric,
        auto_persist: bool,
        use_mmap: bool,
    ) -> Result<Self> {
        Self::open_or_create_with_config(
            name,
            dir,
            dim,
            metric,
            auto_persist,
            use_mmap,
            StoreConfig::default(),
        )
    }

    /// Open or create a store with explicit WAL & durability configuration.
    pub fn open_or_create_with_config(
        name: impl Into<String>,
        dir: impl AsRef<Path>,
        dim: Option<usize>,
        metric: Metric,
        auto_persist: bool,
        use_mmap: bool,
        config: StoreConfig,
    ) -> Result<Self> {
        config.validate()?;
        let dir_path = dir.as_ref();
        if dir_path.join("manifest.json").exists() {
            Self::load_with_config(dir_path, use_mmap, auto_persist, config)
        } else {
            let store = Self::new_with_config(
                name,
                dim,
                metric,
                Some(dir_path.to_path_buf()),
                auto_persist,
                use_mmap,
                config,
            )?;
            if auto_persist {
                store.checkpoint()?;
            }
            Ok(store)
        }
    }

    /// Load a persisted `VerifiedStore` from `dir` (with WAL replay and crash-tail recovery).
    pub fn load(dir: impl AsRef<Path>, use_mmap: bool, auto_persist: bool) -> Result<Self> {
        Self::load_with_config(dir, use_mmap, auto_persist, StoreConfig::default())
    }

    /// Load a persisted `VerifiedStore` from `dir` with explicit WAL & durability configuration.
    pub fn load_with_config(
        dir: impl AsRef<Path>,
        use_mmap: bool,
        auto_persist: bool,
        config: StoreConfig,
    ) -> Result<Self> {
        Self::open_dir(dir.as_ref(), use_mmap, auto_persist, config, false, None)
    }

    /// Open a persisted store strictly read-only (shared lock, no repair, no writes).
    ///
    /// Many read-only handles may coexist, but they exclude (and are excluded by) a writer:
    /// a writer's `load` fails with `StoreLocked` while any reader is open, and vice versa.
    /// Opening never modifies the directory: orphaned generations are not cleaned up, a torn
    /// WAL tail is skipped in memory rather than truncated, and `.lock` is neither created
    /// nor written. If `.lock` does not exist (no writer ever opened the directory) no lock is
    /// taken at all, which is best-effort: a writer may appear later, so the store is a
    /// point-in-time view. All mutators fail with `ReadOnlyStore`.
    pub fn open_readonly(dir: impl AsRef<Path>, use_mmap: bool) -> Result<Self> {
        Self::open_dir(
            dir.as_ref(),
            use_mmap,
            false,
            StoreConfig::default(),
            true,
            None,
        )
    }

    /// Point-in-time read: open read-only and replay only the WAL frames with `seq <= at_seq`
    /// on top of the current generation, i.e. the state right after op `at_seq` was applied
    /// (sound by the Lean `crash_prefix_split` theorem: a log prefix is a valid state).
    ///
    /// Reachable sequence numbers are `[base, last]`: `base` is the generation's checkpoint
    /// seq (history before the last checkpoint/compaction is not retained) and `last` the
    /// final intact WAL frame. `last_seq()` of the handle reports the applied seq.
    ///
    /// # Errors
    /// `InvalidParameter` if `at_seq` is outside `[base, last]`; plus every error of [`Self::open_readonly`].
    pub fn open_readonly_at(dir: impl AsRef<Path>, use_mmap: bool, at_seq: u64) -> Result<Self> {
        Self::open_dir(
            dir.as_ref(),
            use_mmap,
            false,
            StoreConfig::default(),
            true,
            Some(at_seq),
        )
    }

    fn open_dir(
        dir_path: &Path,
        use_mmap: bool,
        auto_persist: bool,
        config: StoreConfig,
        read_only: bool,
        at_seq: Option<u64>,
    ) -> Result<Self> {
        config.validate()?;
        if !dir_path.exists() {
            return Err(UltrafineError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!("store directory '{}' does not exist", dir_path.display()),
            )));
        }
        let dir_lock = if read_only {
            DirLock::acquire_shared(dir_path)?
        } else {
            Some(DirLock::acquire(dir_path)?)
        };
        let manifest = read_manifest(dir_path)?;
        if !read_only {
            crate::wal::cleanup_at_open(dir_path, &manifest)?;
        }
        let sparse_scale = resolve_sparse_scale(manifest.sparse_scale, config.sparse_scale)?;
        let loaded = load_layout(dir_path, &manifest, use_mmap)?;
        let (state, vectors, payloads, sparse, mut disk) = (
            loaded.state,
            loaded.vectors,
            loaded.payloads,
            loaded.sparse,
            loaded.disk,
        );
        let (meta_index, live_count, some_doc_id_count, expiry) =
            build_loaded_slot_maps(&state, &payloads)?;
        let unique_hint = if some_doc_id_count == 0 {
            Some(true)
        } else if some_doc_id_count < live_count {
            Some(false)
        } else {
            manifest.unique_doc_ids
        };

        let wal_path = dir_path.join(&manifest.wal_file);
        let mut replay =
            replay_wal_with(&wal_path, manifest.gen_id, manifest.last_seq, !read_only)?;
        if let Some(n) = at_seq {
            if n < manifest.last_seq || n > replay.last_seq {
                return Err(UltrafineError::InvalidParameter(format!(
                    "at_seq {n} is not reachable: this generation covers seq {}..={} \
                     (history before the last checkpoint is not retained)",
                    manifest.last_seq, replay.last_seq
                )));
            }
            let keep = replay.seqs.partition_point(|&s| s <= n);
            if keep > 0 && !replay.call_ends[keep - 1] {
                return Err(UltrafineError::InvalidParameter(format!(
                    "at_seq {n} is inside a multi-record call; use a seq that ends a call \
                     (as returned by last_seq())"
                )));
            }
            replay.ops.truncate(keep);
            replay.seqs.truncate(keep);
            replay.frame_ends.truncate(keep);
            replay.last_seq = n;
        }
        let replayed_ops = replay.ops.len();
        let applied_wal_len = read_only.then(|| {
            replay
                .frame_ends
                .last()
                .copied()
                .unwrap_or(crate::wal::WAL_HEADER_LEN as u64)
        });

        let max_norm_q20 = state.doc_norms_q20.iter().copied().max().unwrap_or(0);
        let layout_epoch = fresh_layout_epoch();
        disk.epoch = layout_epoch;
        let mut inner = StoreInner {
            name: state.name,
            metric: state.metric,
            dim: state.dim,
            vectors,
            slot_to_id: ChunkedVec::from_vec(state.slot_to_id),
            slot_to_doc_id: ChunkedVec::from_vec(state.slot_to_doc_id),
            ids: LazyIds::with_unique_hint(unique_hint),
            payloads,
            meta_index: Arc::new(MetaLayers::from_main(meta_index)),
            doc_norms_q20: ChunkedVec::from_vec(state.doc_norms_q20),
            max_norm_q20,
            tombstones: ChunkedBitset::from_bools(&state.tombstones),
            live_count,
            persist_dir: Some(dir_path.to_path_buf()),
            auto_persist,
            use_mmap,
            config,
            gen_id: manifest.gen_id,
            last_seq: manifest.last_seq,
            wal: None,
            closed: false,
            read_only,
            metadata: manifest.metadata.clone(),
            layout_epoch,
            expiry: Arc::new(expiry),
            clock: Arc::new(SystemClock),
            applied_wal_len,
            sparse: Arc::new(SparseLayers::from_main(sparse)),
            sparse_scale,
            wal_sync: Arc::default(),
            pending_sync: None,
            compact_due: false,
            checkpoint_due: false,
            disk,
        };
        if !read_only && manifest.sparse_scale != inner.sparse_scale {
            // Adopt a newly requested scale durably before any weight is quantized with it.
            let mut m = manifest.clone();
            m.sparse_scale = inner.sparse_scale;
            write_manifest_atomic(dir_path, &m)?;
        }
        for op in replay.ops {
            inner.apply_wal_op(op)?;
        }
        inner.last_seq = replay.last_seq;
        if !read_only {
            let mut wal = WalWriter::open_existing(
                &wal_path,
                replay.last_seq,
                replayed_ops,
                config.fsync_policy,
            )?;
            // Replayed frames are visible now: make them durable first (a previous
            // `Batched` / `None` / crashed run may have left them only in the page cache).
            if replayed_ops > 0 {
                wal.flush()?;
            }
            inner.install_wal(wal)?;
        }
        Ok(Self {
            inner: Mutex::new(Arc::new(inner)),
            writer: Mutex::new(()),
            fold: Mutex::new(()),
            dir_lock: Mutex::new(dir_lock),
            telemetry: SearchTelemetry::default(),
            threads: ThreadBudget::Global,
            owner_pid: std::process::id(),
        })
    }

    /// Checkpoint current state atomically (a delta chunk, or a new generation; see
    /// `store::chunks`) and reset the WAL; then fold the chunks into a new Main if they are due.
    pub fn checkpoint(&self) -> Result<()> {
        let writer = self.lock_writer();
        self.checkpoint_holding_writer(&writer)?;
        let due = self.read_inner().disk_fold_due();
        drop(writer);
        if due { self.fold_disk() } else { Ok(()) }
    }

    /// Checkpoint with `writer` held and `inner` not: write the next generation from a snapshot
    /// (searches continue; `writer` keeps every write out), then publish the switch. A failure
    /// poisons the store (the manifest may already name the new generation).
    fn checkpoint_holding_writer(&self, _writer: &MutexGuard<'_, ()>) -> Result<()> {
        let snap = self.read_inner();
        snap.ensure_writable()?;
        let Some(dir) = snap.persist_dir.clone() else {
            return Ok(());
        };
        let written = snap
            .checkpoint_write(&dir, true)
            .map_err(|e| snap.wal_sync.poison(e))?
            .expect("the primary directory returns a generation to install");
        drop(snap);
        let mut guard = self.write_inner();
        guard
            .checkpoint_install(written)
            .map_err(|e| guard.wal_sync.poison(e))
    }

    /// Flush pending WAL writes to disk according to the underlying file descriptor (`sync_data()`).
    ///
    /// Takes the writer mutex and a read lock: searches continue while it syncs.
    pub fn flush(&self) -> Result<()> {
        let _writer = self.lock_writer();
        let guard = self.read_inner();
        if guard.closed {
            return Ok(());
        }
        guard.wal_sync.check()?;
        guard.sync_wal()
    }

    /// The read lock. A panic under the write lock poisons `wal_sync` (`PoisonOnUnwind`), so
    /// the lock's own poison flag carries nothing more and is ignored.
    /// A snapshot of the published version.
    /// Test builds only: hold the current published version until the returned value drops,
    /// as a search in progress does, so writes meanwhile copy what it shares.
    #[cfg(feature = "test-nosync")]
    #[must_use]
    pub fn pin_version(&self) -> Box<dyn std::any::Any + Send + Sync> {
        Box::new(self.read_inner())
    }

    fn read_inner(&self) -> Arc<StoreInner> {
        Arc::clone(&self.inner.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Start a state change (the caller holds the writer mutex).
    fn write_inner(&self) -> InnerWrite<'_> {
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

    fn lock_writer(&self) -> MutexGuard<'_, ()> {
        self.writer.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The read lock, refused (`StorePoisoned`) once a WAL write / sync / checkpoint failed.
    fn read_healthy(&self) -> Result<Arc<StoreInner>> {
        let guard = self.read_inner();
        guard.wal_sync.check()?;
        Ok(guard)
    }

    /// [`Self::read_healthy`] after indexing every key `filter` uses that has no payload index
    /// yet (kind implied by the filter value, [`MetaLayers::missing_indexes`]), so every filter
    /// is served from indexes. Indexes are access paths, not state:
    /// results are unchanged, and a read-only store indexes in memory only.
    fn read_filtered(&self, filter: Option<&FilterExpr>) -> Result<Arc<StoreInner>> {
        self.read_filtered_many(filter.into_iter())
    }

    fn read_filtered_many<'a>(
        &self,
        filters: impl Iterator<Item = &'a FilterExpr> + Clone,
    ) -> Result<Arc<StoreInner>> {
        let guard = self.read_healthy()?;
        if filters
            .clone()
            .all(|expr| guard.meta_index.missing_indexes(expr).is_empty())
        {
            return Ok(guard);
        }
        drop(guard);
        {
            let mut inner = self.write_lock();
            for expr in filters {
                inner.build_missing_indexes(expr)?;
            }
        }
        self.read_healthy()
    }

    fn empty_batch_results<T>(
        &self,
        queries: &[Vec<T>],
        opts: &SearchOptions,
        validate: fn(&[T]) -> Result<()>,
    ) -> Result<Vec<StoreSearchResult>> {
        for q in queries {
            validate(q)?;
        }
        let out: Vec<StoreSearchResult> = queries
            .iter()
            .map(|_| {
                let res = StoreSearchResult {
                    hits: Vec::new(),
                    cert: empty_cert(opts.k, 0),
                };
                self.telemetry.record(&res.cert);
                res
            })
            .collect();
        Ok(out)
    }

    /// Every write, in one order for every `FsyncPolicy`, under the writer mutex:
    ///
    /// 1. `plan` validates and builds the call's WAL frames from a shared view (read lock).
    /// 2. The frames are appended with no store lock held.
    /// 3. `EveryOp`: they are synced, still with no store lock held.
    /// 4. `apply` changes the state under the write lock.
    /// 5. The writer mutex is released; `GroupCommit`, or `Batched` with a sync due, then waits
    ///    until the frames are durable.
    ///
    /// Memory is never ahead of the log. Under `EveryOp` a write is visible only once durable;
    /// under `GroupCommit` and `Batched` it is visible after step 4 and durable after step 5.
    ///
    /// Every error a write can return for its input or the stored data comes from `plan`, before
    /// anything is logged or applied. A failed append or sync poisons the store with nothing
    /// applied. `apply` fails only on an I/O fault (re-reading a payload `plan` read, creating
    /// the first index file); that, or a panic anywhere after step 2, poisons the store, and
    /// whether the call survives a reopen is then unknown, as for a failed sync.
    ///
    /// A compaction the call made due (`auto_compact_tombstone_ratio`) runs before step 5,
    /// holding only the writer mutex while it builds (see [`Self::compact`]).
    fn mutate<P, T>(
        &self,
        plan: impl FnOnce(&StoreInner) -> Result<Planned<P, T>>,
        apply: impl FnOnce(&mut StoreInner, P) -> Result<T>,
    ) -> Result<T> {
        self.mutate_holding_writer(self.lock_writer(), plan, apply)
    }

    fn mutate_holding_writer<P, T>(
        &self,
        writer: MutexGuard<'_, ()>,
        plan: impl FnOnce(&StoreInner) -> Result<Planned<P, T>>,
        apply: impl FnOnce(&mut StoreInner, P) -> Result<T>,
    ) -> Result<T> {
        let guard = self.read_inner();
        let (ops, change) = match plan(&guard)? {
            Planned::Done(out) => return Ok(out),
            Planned::Apply { ops, change } => (ops, change),
        };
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
        let mut guard = self.write_inner();
        crate::durable::injected_apply_panic();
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
            if compact_due {
                res = self.compact_holding_writer(&writer).and(res);
            } else if checkpoint_due {
                res = self.checkpoint_holding_writer(&writer).and(res);
                disk_fold_due = res.is_ok() && self.read_inner().disk_fold_due();
            }
        }
        // Group-commit writers must append while a leader syncs: never wait holding `writer`.
        drop(writer);
        let synced = pending.map_or(Ok(()), |seq| sync.wait_durable(seq));
        let out = res?;
        synced?;
        if disk_fold_due {
            self.fold_disk()?;
        }
        if fold_due {
            self.fold_deltas();
        }
        Ok(out)
    }

    /// Fold the delta chunks into a new Main (see `chunks`): checkpoint and mark the chunks
    /// under the writer mutex, write the new Main from that version holding no lock (writes,
    /// checkpoints and searches continue), then swap the manifest under the writer mutex.
    /// Skipped while another fold runs; dropped if a compaction, clear or full checkpoint
    /// replaced the layout meanwhile. A failed write or swap poisons the store.
    fn fold_disk(&self) -> Result<()> {
        let _fold = match self.fold.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return Ok(()),
        };
        let (snap, dir) = {
            let writer = self.lock_writer();
            let (due, pending) = {
                let g = self.read_inner();
                g.wal_sync.check()?;
                let due = !g.closed && !g.read_only && g.disk_fold_due();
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
        let folded = snap.fold_write(&dir).map_err(|e| snap.wal_sync.poison(e));
        drop(snap);
        let _writer = self.lock_writer();
        let mut g = self.write_inner();
        match folded {
            Ok(f) => g
                .fold_install(&dir, f)
                .map(drop)
                .map_err(|e| g.wal_sync.poison(e)),
            Err(e) => {
                g.disk.folding = 0;
                Err(e)
            }
        }
    }

    /// Fold the id, payload-index, expiry and sparse Deltas into their next Mains (see
    /// `LazyIds`, `MetaLayers`, `ExpiryLayers`, `SparseLayers`): freeze them under the writer
    /// mutex, build from that version holding no lock (writes and searches continue), then
    /// install under the writer mutex. Skipped while another fold runs; dropped if slots were
    /// renumbered meanwhile.
    fn fold_deltas(&self) {
        let _fold = match self.fold.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        let snap = {
            let _writer = self.lock_writer();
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
        let _writer = self.lock_writer();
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

    /// Exclusive access for a state change: the writer mutex, then the write lock.
    fn write_lock(&self) -> WriteGuard<'_> {
        let writer = self.lock_writer();
        WriteGuard {
            inner: self.write_inner(),
            _writer: writer,
        }
    }

    /// Compact with `writer` held and `inner` not: build the new generation under the read
    /// lock (searches continue; `writer` keeps every write out), then swap it in under the
    /// write lock. A failure in either step poisons the store.
    fn compact_holding_writer(&self, _writer: &MutexGuard<'_, ()>) -> Result<()> {
        // The build gathers the quantized rows of Main and every Delta part; none is
        // re-quantized.
        let built = {
            let guard = self.read_inner();
            guard.ensure_writable()?;
            guard
                .compact_build(&self.threads)
                .map_err(|e| guard.wal_sync.poison(e))?
        };
        let Some(built) = built else {
            return Ok(());
        };
        let mut guard = self.write_inner();
        guard
            .compact_install(built)
            .map_err(|e| guard.wal_sync.poison(e))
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
    /// they fail with [`UltrafineError::StorePoisoned`].
    pub fn close(&self) -> Result<()> {
        let mut guard = self.write_lock();
        if guard.closed {
            return Ok(());
        }
        let synced = match guard.wal_sync.check() {
            Ok(()) => guard.sync_wal(),
            Err(_) => Ok(()),
        };
        guard.wal_sync.reset(None, 0);
        guard.wal = None;
        *self.dir_lock.lock().unwrap_or_else(PoisonError::into_inner) = None;
        guard.closed = true;
        synced
    }

    /// Whether this store was opened with [`open_readonly`](Self::open_readonly).
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.read_inner().read_only
    }

    /// Whether [`close`](Self::close) has completed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.read_inner().closed
    }

    /// Directory this store persists to (`None` for an in-memory store).
    #[must_use]
    pub fn persist_dir(&self) -> Option<PathBuf> {
        self.read_inner().persist_dir.clone()
    }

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
    ///   (regardless of `auto_persist`; `gen_id`, `wal_file` and `last_seq` are untouched so the
    ///   WAL tail stays valid);
    /// * `persist_dir` without a manifest yet (fresh store): with
    ///   `auto_persist` a checkpoint is written (which records the metadata); without
    ///   `auto_persist` the metadata stays in memory until the next explicit `checkpoint()`/`save()`.
    ///
    /// Fails with [`UltrafineError::StoreClosed`] after `close()`.
    pub fn set_metadata(&self, map: BTreeMap<String, String>) -> Result<()> {
        let mut guard = self.write_lock();
        guard.ensure_writable()?;
        validate_metadata(&map)?;
        let old = std::mem::replace(&mut guard.metadata, map);
        let res = guard.persist_metadata();
        if res.is_err() {
            guard.metadata = old;
        }
        res
    }

    /// Save a crash-safe checkpointed snapshot to `dir` (reusing `checkpoint()` if `dir` is the
    /// active `persist_dir`).
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir_path = dir.as_ref();
        let writer = self.lock_writer();
        let snap = self.read_inner();
        snap.wal_sync.check()?;
        if is_same_dir(snap.persist_dir.as_deref(), dir_path) {
            drop(snap);
            self.checkpoint_holding_writer(&writer)
        } else {
            fs::create_dir_all(dir_path)?;
            let _temp_lock = DirLock::acquire(dir_path)?;
            snap.checkpoint_write(dir_path, false).map(|_| ())
        }
    }

    /// Export a hot, crash-safe read-only snapshot to `dst_dir` under a shared read lock
    /// (allowing concurrent searches without write-lock stalls).
    pub fn snapshot(&self, dst_dir: impl AsRef<Path>) -> Result<()> {
        let dst_path = dst_dir.as_ref();
        let guard = self.read_healthy()?;
        fs::create_dir_all(dst_path)?;
        if is_same_dir(guard.persist_dir.as_deref(), dst_path) {
            return Err(UltrafineError::InvalidParameter(
                "snapshot destination must differ from active persist_dir; use checkpoint() instead"
                    .to_string(),
            ));
        }
        let _snap_lock = DirLock::acquire(dst_path)?;
        let old_gen = if dst_path.join("manifest.json").exists() {
            read_manifest(dst_path)?.gen_id
        } else {
            0
        };
        let (manifest, _, _) = guard.write_generation_snapshot(dst_path, old_gen)?;
        let _ = cleanup_orphaned_files(dst_path, &manifest);
        Ok(())
    }

    /// Fast live backup into a new (or empty) directory `dest`: the immutable Main generation
    /// and delta chunks are hard-linked (copied when linking fails, e.g. across filesystems) and the
    /// WAL is copied up to this handle's `last_seq`; `manifest.json` is written last, so a
    /// crash mid-backup leaves no openable half-store. Returns the backup's `last_seq`.
    ///
    /// Cost is `O(WAL tail)` bytes instead of a full rewrite ([`Self::snapshot`]). Writers wait
    /// for the duration (the WAL is synced first); searches continue. On a read-only handle (including
    /// [`Self::open_readonly_at`]) exactly the replayed WAL prefix is copied, so
    /// `open_readonly_at(dir, at_seq=N).backup(dest)` restores the state at `N`.
    ///
    /// Hard links share inodes with the source: media rot then affects both copies — copy
    /// `dest` to other storage (or run `verify`/`scrub` on it) for an independent backup.
    ///
    /// # Errors
    /// `InvalidParameter` for an in-memory / non-WAL-persisted store (use `snapshot`), a
    /// non-empty `dest`, or `dest` inside / equal to the store directory; I/O errors.
    pub fn backup(&self, dest: impl AsRef<Path>) -> Result<u64> {
        let dest = dest.as_ref();
        let _writer = self.lock_writer();
        let guard = self.read_inner();
        guard.wal_sync.check()?;
        if guard.closed {
            return Err(UltrafineError::StoreClosed {
                name: guard.name.clone(),
            });
        }
        let authoritative = guard.read_only || (guard.auto_persist && guard.wal.is_some());
        let src = match guard.persist_dir.clone() {
            Some(dir) if authoritative && guard.gen_id > 0 => dir,
            _ => {
                return Err(UltrafineError::InvalidParameter(
                    "backup() needs a WAL-persisted store in the manifest layout; use \
                     snapshot() for in-memory or auto_persist=False stores"
                        .to_string(),
                ));
            }
        };
        if dest.exists() {
            if fs::read_dir(dest)?.next().is_some() {
                return Err(UltrafineError::InvalidParameter(format!(
                    "backup destination '{}' is not empty",
                    dest.display()
                )));
            }
        } else {
            fs::create_dir_all(dest)?;
        }
        let (src_abs, dest_abs) = (fs::canonicalize(&src)?, fs::canonicalize(dest)?);
        if dest_abs.starts_with(&src_abs) {
            return Err(UltrafineError::InvalidParameter(
                "backup destination must be outside the store directory".to_string(),
            ));
        }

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

        let dirs = std::iter::once(gen_dir_name(manifest.main_gen())).chain(
            manifest
                .chunks
                .iter()
                .map(|&c| crate::wal::delta_dir_name(c)),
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
                    crate::durable::sync_all(&File::open(&to)?)?;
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
        crate::durable::sync_all(&out)?;
        drop(out);

        write_manifest_atomic(dest, &manifest)?;
        sync_dir(dest)?;
        Ok(guard.last_seq)
    }

    /// Idempotent upsert (`f32` vectors): creates new records (auto-UUID if `id` is `None`) and
    /// overwrites existing IDs.
    pub fn upsert(&self, records: Vec<UpsertRecord>) -> Result<Vec<String>> {
        self.upsert_float(records)
    }

    fn upsert_float<R: FloatRecord>(&self, mut records: Vec<R>) -> Result<Vec<String>> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let n = records.len();
                if n == 0 {
                    return Ok(Planned::Done(Vec::new()));
                }
                let first_dim = guard.dim.unwrap_or_else(|| records[0].vector_len());
                let padded_dim = padded_dim_for(first_dim)?;
                guard.check_slot_capacity(n)?;
                for rec in &records {
                    if rec.vector_len() != first_dim {
                        return Err(UltrafineError::DimMismatch {
                            expected: first_dim,
                            got: rec.vector_len(),
                        });
                    }
                    validate_expiry(rec.payload())?;
                }

                let mut padded_all = vec![0i16; n * padded_dim];
                let mut norms = vec![0u64; n];
                self.threads.run(None, |t| {
                    if n >= BULK_PAR_MIN_DOCS
                        && let Some(nw) = fan_out(t)
                    {
                        let min_len = n.div_ceil(nw * 4).max(1);
                        records
                            .par_iter()
                            .zip(padded_all.par_chunks_mut(padded_dim))
                            .zip(norms.par_iter_mut())
                            .with_min_len(min_len)
                            .try_for_each(|((rec, dst), norm_out)| {
                                *norm_out = rec.prepare_into(dst)?;
                                Ok::<(), UltrafineError>(())
                            })
                    } else {
                        for ((rec, dst), norm_out) in records
                            .iter()
                            .zip(padded_all.chunks_mut(padded_dim))
                            .zip(norms.iter_mut())
                        {
                            *norm_out = rec.prepare_into(dst)?;
                        }
                        Ok(())
                    }
                })?;

                let ids: Vec<String> = records
                    .iter_mut()
                    .map(|rec| rec.take_id().unwrap_or_else(|| Uuid::new_v4().to_string()))
                    .collect();
                guard.precheck_overwrite_payloads(&ids)?;

                let wal_ops: Vec<WalOp> = if guard.logs_to_wal() {
                    let build_op =
                        |((rec, id), (padded, &norm)): ((&R, &String), (&[i16], &u64))| {
                            WalOp::Upsert {
                                id: id.clone(),
                                doc_id: rec.doc_id().map(str::to_string),
                                vec: WalVector {
                                    codes: padded[..first_dim].to_vec(),
                                    norm_q20: norm,
                                },
                                payload_json: encode_payload_json(rec.payload()),
                                sparse: rec.sparse().filter(|v| v.nnz() > 0).cloned(),
                            }
                        };
                    self.threads.run(None, |t| {
                        if n >= BULK_PAR_MIN_DOCS
                            && let Some(nw) = fan_out(t)
                        {
                            let min_len = n.div_ceil(nw * 4).max(1);
                            records
                                .par_iter()
                                .zip(ids.par_iter())
                                .zip(padded_all.par_chunks(padded_dim).zip(norms.par_iter()))
                                .with_min_len(min_len)
                                .map(build_op)
                                .collect()
                        } else {
                            records
                                .iter()
                                .zip(ids.iter())
                                .zip(padded_all.chunks(padded_dim).zip(norms.iter()))
                                .map(build_op)
                                .collect()
                        }
                    })
                } else {
                    Vec::new()
                };
                Ok(Planned::Apply {
                    ops: wal_ops,
                    change: (first_dim, padded_all, norms, records, ids),
                })
            },
            |guard, (first_dim, padded_all, norms, records, ids)| {
                let n = records.len();
                guard.ensure_dim_and_index(first_dim)?;
                let vectors = guard.vectors.as_mut().expect("vectors initialized");
                let start_slot = self
                    .threads
                    .run(None, |t| vectors.push_batch(&padded_all, &norms, t))?;
                guard.reserve_slots(n);
                for (i, ((rec, id), &norm)) in records
                    .into_iter()
                    .zip(ids.iter())
                    .zip(norms.iter())
                    .enumerate()
                {
                    let (doc_id, payload, sparse) = rec.into_parts();
                    let sparse = sparse.filter(|v| v.nnz() > 0);
                    guard.register_pushed_slot(
                        start_slot + i,
                        id.clone(),
                        doc_id,
                        norm,
                        payload,
                        sparse.as_ref(),
                    )?;
                }
                guard.maybe_auto_compact();
                Ok(ids)
            },
        )
    }

    /// Idempotent upsert of already-quantized [`ExactVector`]s (the lossless import side of
    /// [`Self::list_page`] with vectors): the codes and norm are stored as given, so an export →
    /// `upsert_exact` round trip is bit-identical, including search scores and certificates.
    ///
    /// # Errors
    /// `DimMismatch`; `InvalidParameter` for a code outside `[-S_REF, S_REF]` or a negative /
    /// non-finite norm (nothing is written then).
    pub fn upsert_exact(&self, records: Vec<ExactRecord>) -> Result<Vec<String>> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let n = records.len();
                if n == 0 {
                    return Ok(Planned::Done(Vec::new()));
                }
                let first_dim = guard.dim.unwrap_or(records[0].vector.codes.len());
                let padded_dim = padded_dim_for(first_dim)?;
                guard.check_slot_capacity(n)?;
                for rec in &records {
                    if rec.vector.codes.len() != first_dim {
                        return Err(UltrafineError::DimMismatch {
                            expected: first_dim,
                            got: rec.vector.codes.len(),
                        });
                    }
                    validate_exact_vector(&rec.vector.codes, rec.vector.norm_q20)?;
                    validate_expiry(&rec.payload)?;
                }
                let ids: Vec<String> = records.iter().map(|rec| rec.id.clone()).collect();
                guard.precheck_overwrite_payloads(&ids)?;
                let wal_ops: Vec<WalOp> = if guard.logs_to_wal() {
                    records
                        .iter()
                        .map(|rec| WalOp::Upsert {
                            id: rec.id.clone(),
                            doc_id: rec.doc_id.clone(),
                            vec: WalVector {
                                codes: rec.vector.codes.clone(),
                                norm_q20: rec.vector.norm_q20,
                            },
                            payload_json: encode_payload_json(&rec.payload),
                            sparse: rec.sparse.clone().filter(|v| v.nnz() > 0),
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let mut padded_all = vec![0i16; n * padded_dim];
                for (rec, dst) in records.iter().zip(padded_all.chunks_mut(padded_dim)) {
                    dst[..first_dim].copy_from_slice(&rec.vector.codes);
                }
                Ok(Planned::Apply {
                    ops: wal_ops,
                    change: (first_dim, padded_all, records, ids),
                })
            },
            |guard, (first_dim, padded_all, records, ids)| {
                let n = records.len();
                guard.ensure_dim_and_index(first_dim)?;
                let norms: Vec<u64> = records.iter().map(|r| r.vector.norm_q20).collect();
                let vectors = guard.vectors.as_mut().expect("vectors initialized");
                let start_slot = self
                    .threads
                    .run(None, |t| vectors.push_batch(&padded_all, &norms, t))?;
                guard.reserve_slots(n);
                for (i, rec) in records.into_iter().enumerate() {
                    guard.register_pushed_slot(
                        start_slot + i,
                        rec.id,
                        rec.doc_id,
                        rec.vector.norm_q20,
                        rec.payload,
                        rec.sparse.as_ref().filter(|v| v.nnz() > 0),
                    )?;
                }
                guard.maybe_auto_compact();
                Ok(ids)
            },
        )
    }

    /// Idempotent upsert (`f64` vectors).
    pub fn upsert_f64(&self, records: Vec<UpsertRecordF64>) -> Result<Vec<String>> {
        self.upsert_float(records)
    }

    /// Strict update-only (`f32`): returns `Ok(false)` if `id` does not exist or was deleted.
    /// Never creates or resurrects a record.
    pub fn update(&self, id: &str, vector: Option<&[f32]>, payload: Option<Value>) -> Result<bool> {
        self.update_with(id, vector, payload, prepare_unit_f32_padded)
    }

    /// [`Self::update`] with an `f64` vector (same codes as `f32` for the same values).
    pub fn update_f64(
        &self,
        id: &str,
        vector: Option<&[f64]>,
        payload: Option<Value>,
    ) -> Result<bool> {
        self.update_with(id, vector, payload, prepare_unit_f64_padded)
    }

    fn update_with<T>(
        &self,
        id: &str,
        vector: Option<&[T]>,
        payload: Option<Value>,
        prepare: fn(&[T], usize) -> Result<PaddedQuery>,
    ) -> Result<bool> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let Some(slot) = guard.visible_slot(id) else {
                    return Ok(Planned::Done(false));
                };
                if let Some(ref p) = payload {
                    validate_expiry(p)?;
                }
                let need_wal = guard.logs_to_wal();
                if let Some(vec) = vector {
                    let dim = guard.dim.expect("dim set for existing record");
                    if vec.len() != dim {
                        return Err(UltrafineError::DimMismatch {
                            expected: dim,
                            got: vec.len(),
                        });
                    }
                    let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
                    let (padded_i16, norm) = prepare(vec, padded_dim)?;
                    // The new vector takes a fresh slot and tombstones `slot`.
                    guard.check_slot_capacity(1)?;
                    guard.precheck_slot_payloads([slot])?;
                    let doc_id = guard.slot_to_doc_id[slot].clone();
                    let new_payload = match payload {
                        Some(p) => p,
                        None => guard.payloads.read_value(slot)?,
                    };
                    let sparse = guard.sparse.row(slot);
                    let ops = if need_wal {
                        vec![WalOp::Upsert {
                            id: id.to_string(),
                            doc_id: doc_id.clone(),
                            vec: WalVector {
                                codes: padded_i16[..dim].to_vec(),
                                norm_q20: norm,
                            },
                            payload_json: encode_payload_json(&new_payload),
                            sparse: sparse.clone(),
                        }]
                    } else {
                        Vec::new()
                    };
                    let change = Update::Vector {
                        doc_id,
                        padded_i16,
                        norm,
                        payload: new_payload,
                        sparse,
                    };
                    Ok(Planned::Apply { ops, change })
                } else if let Some(new_payload) = payload {
                    let ops = if need_wal {
                        vec![WalOp::UpdatePayload {
                            id: id.to_string(),
                            payload_json: encode_payload_json(&new_payload),
                        }]
                    } else {
                        Vec::new()
                    };
                    let old = if guard.meta_index.has_fields() {
                        Some(guard.payloads.read_value(slot)?)
                    } else {
                        None
                    };
                    let change = Update::Payload {
                        slot,
                        payload: new_payload,
                        old,
                    };
                    Ok(Planned::Apply { ops, change })
                } else {
                    Ok(Planned::Done(true))
                }
            },
            |guard, change| {
                match change {
                    Update::Vector {
                        doc_id,
                        padded_i16,
                        norm,
                        payload,
                        sparse,
                    } => {
                        guard.insert_slot(
                            id.to_string(),
                            doc_id,
                            &padded_i16,
                            norm,
                            payload,
                            sparse.as_ref(),
                        )?;
                        guard.maybe_auto_compact();
                    }
                    Update::Payload { slot, payload, old } => {
                        guard.replace_payload(slot, payload, old)?;
                    }
                }
                Ok(true)
            },
        )
    }

    /// Strict partial payload merge (`patch` must be a JSON object): deep-merges keys into the
    /// existing payload for `id`. Returns `Ok(false)` if `id` is missing or deleted.
    pub fn patch_payload(&self, id: &str, patch: Value) -> Result<bool> {
        if !patch.is_object() {
            return Err(UltrafineError::InvalidParameter(
                "patch_payload requires a JSON object".to_string(),
            ));
        }
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let Some(slot) = guard.visible_slot(id) else {
                    return Ok(Planned::Done(false));
                };
                let old_payload = guard.payloads.read_value(slot)?;
                let new_payload = merge_json_patch(&old_payload, &patch);
                validate_expiry(&new_payload)?;
                let ops = if guard.logs_to_wal() {
                    vec![WalOp::UpdatePayload {
                        id: id.to_string(),
                        payload_json: encode_payload_json(&new_payload),
                    }]
                } else {
                    Vec::new()
                };
                Ok(Planned::Apply {
                    ops,
                    change: (slot, old_payload, new_payload),
                })
            },
            |guard, (slot, old, new)| {
                guard.replace_payload(slot, new, Some(old))?;
                Ok(true)
            },
        )
    }

    /// Create (or rebuild) an opt-in metadata index on `field` (supports dotted nested keys).
    pub fn create_payload_index(&self, field: &str, kind: FieldIndexType) -> Result<()> {
        if field.is_empty() {
            return Err(UltrafineError::InvalidParameter(
                "indexed field name must be non-empty".to_string(),
            ));
        }
        let mut guard = self.write_lock();
        guard.ensure_writable()?;
        guard.build_payload_index(field, kind)?;
        if guard.auto_persist {
            guard.checkpoint_inner()?;
        }
        Ok(())
    }

    /// Drop an opt-in metadata index by field name, returning `true` if it existed.
    pub fn drop_payload_index(&self, field: &str) -> Result<bool> {
        let mut guard = self.write_lock();
        guard.ensure_writable()?;
        let removed = Arc::make_mut(&mut guard.meta_index).drop_field(field);
        if removed && guard.auto_persist {
            guard.checkpoint_inner()?;
        }
        Ok(removed)
    }

    /// List configured opt-in metadata indexes (`(field, FieldIndexType)` sorted by field name).
    #[must_use]
    pub fn list_payload_indexes(&self) -> Vec<(String, FieldIndexType)> {
        self.read_inner().meta_index.schema()
    }

    /// Delete records by external ID (silent on missing IDs). Returns count deleted.
    pub fn delete(&self, ids: &[String]) -> Result<usize> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let mut seen = HashSet::new();
                let slots: Vec<usize> = ids
                    .iter()
                    .filter_map(|id| guard.slot_of(id))
                    .filter(|&slot| seen.insert(slot))
                    .collect();
                plan_tombstones(guard, slots)
            },
            |guard, slots| guard.tombstone_slots(&slots),
        )
    }

    /// Cascade delete all slots sharing `doc_id`. Returns count deleted.
    pub fn delete_by_doc_id(&self, doc_id: &str) -> Result<usize> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let slots = guard
                    .doc_slots_of(doc_id)
                    .into_iter()
                    .map(|s| s as usize)
                    .collect();
                plan_tombstones(guard, slots)
            },
            |guard, slots| guard.tombstone_slots(&slots),
        )
    }

    /// Delete all live records matching `filter`. Returns count deleted.
    pub fn delete_by_filter(&self, filter: &FilterExpr) -> Result<usize> {
        let writer = self.lock_writer();
        let missing = !self
            .read_inner()
            .meta_index
            .missing_indexes(filter)
            .is_empty();
        if missing {
            let mut guard = self.write_inner();
            guard.ensure_writable()?;
            guard.build_missing_indexes(filter)?;
        }
        self.mutate_holding_writer(
            writer,
            |guard| {
                guard.ensure_writable()?;
                let matching = guard.eval_filter_bitmap(filter, None)?;
                let slots = matching.iter().map(|s| s as usize).collect();
                plan_tombstones(guard, slots)
            },
            |guard, slots| guard.tombstone_slots(&slots),
        )
    }

    /// Fetch one record by ID (`None` if missing or deleted), propagating disk payload errors.
    pub fn try_get(&self, id: &str) -> Result<Option<StoredRecord>> {
        let guard = self.read_healthy()?;
        let Some(slot) = guard.visible_slot(id) else {
            return Ok(None);
        };
        let payload = guard.payloads.read_value(slot)?;
        Ok(Some(StoredRecord {
            id: id.to_string(),
            doc_id: guard.slot_to_doc_id[slot].clone(),
            payload,
        }))
    }

    /// Fetch one record by ID (`None` if missing or deleted). A corrupt on-disk payload also
    /// yields `None`; use [`Self::try_get`] to surface it.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<StoredRecord> {
        self.try_get(id).ok().flatten()
    }

    /// Fetch multiple records by ID (silent on missing IDs, preserves found input order).
    ///
    /// A payload that fails its on-disk CRC32/JSON check is returned as `null`; use
    /// [`Self::try_get_many`] to surface the corruption instead.
    #[must_use]
    pub fn get_many(&self, ids: &[String]) -> Vec<StoredRecord> {
        // Lenient: only a poisoned store errors here, and it yields nothing (see `try_get_many`).
        self.get_many_impl(ids, false).unwrap_or_default()
    }

    /// Like [`Self::get_many`], but a corrupt on-disk payload is an error, not `null`.
    pub fn try_get_many(&self, ids: &[String]) -> Result<Vec<StoredRecord>> {
        self.get_many_impl(ids, true)
    }

    fn get_many_impl(&self, ids: &[String], strict: bool) -> Result<Vec<StoredRecord>> {
        let guard = self.read_healthy()?;
        let mut out = Vec::new();
        for id in ids {
            if let Some(slot) = guard.visible_slot(id) {
                let payload = read_payload(&guard.payloads, slot, strict)?;
                out.push(StoredRecord {
                    id: id.clone(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    payload,
                });
            }
        }
        Ok(out)
    }

    /// List live records matching optional `filter`, capped at optional `limit`.
    ///
    /// A payload that fails its on-disk CRC32/JSON check is returned as `null` (and can then
    /// fail to match a filter); use [`Self::try_list`] to surface the corruption instead.
    #[must_use]
    pub fn list(&self, filter: Option<&FilterExpr>, limit: Option<usize>) -> Vec<StoredRecord> {
        // Lenient: only a poisoned store errors here, and it yields nothing (see `try_list`).
        self.list_impl(filter, limit, false).unwrap_or_default()
    }

    /// Like [`Self::list`], but a corrupt on-disk payload is an error, not `null`.
    pub fn try_list(
        &self,
        filter: Option<&FilterExpr>,
        limit: Option<usize>,
    ) -> Result<Vec<StoredRecord>> {
        self.list_impl(filter, limit, true)
    }

    /// Cursor-paginated listing in slot order, optionally with each record's [`ExactVector`].
    ///
    /// Pass `cursor = None` for the first page and the returned `next` for the following ones.
    /// Every page costs `O(limit)` work plus skipped tombstones/non-matches, not `O(n)`.
    /// Within one layout epoch, records alive and unmodified for the whole walk appear exactly
    /// once, in the same order as [`Self::list`]; a record re-upserted mid-walk moves to a
    /// new, later slot and may appear again. With a filter, `next` points at the next
    /// candidate slot, so the final page can be empty. Corrupt payloads are errors (strict).
    ///
    /// # Errors
    /// `InvalidParameter` for `limit == 0` or a stale cursor (see [`ListCursor`]); disk payload
    /// read errors.
    pub fn list_page(
        &self,
        filter: Option<&FilterExpr>,
        limit: usize,
        cursor: Option<ListCursor>,
        with_vectors: bool,
    ) -> Result<ListPage> {
        if limit == 0 {
            return Err(UltrafineError::InvalidParameter(
                "list_page limit must be > 0".to_string(),
            ));
        }
        let guard = self.read_filtered(filter)?;
        let n_slots = guard.tombstones.len();
        let start = match cursor {
            None => 0,
            Some(c) if c.epoch == guard.layout_epoch => {
                usize::try_from(c.slot).unwrap_or(usize::MAX).min(n_slots)
            }
            Some(_) => {
                return Err(UltrafineError::InvalidParameter(
                    "stale list cursor: slots were renumbered by compact()/clear() or the store \
                     was reopened; restart from the first page"
                        .to_string(),
                ));
            }
        };
        let mut picked: Vec<(usize, Value)> = Vec::new();
        let expired = guard.expired_now().unwrap_or_default();
        let next_slot = if let Some(f) = filter {
            let plan = guard.meta_index.evaluate(f);
            let mut candidates = &plan.definite | &plan.uncertain;
            candidates -= &expired;
            candidates.remove_range(..u32::try_from(start).unwrap_or(u32::MAX));
            let mut it = candidates.iter();
            while picked.len() < limit {
                let Some(slot_u32) = it.next() else { break };
                let slot = slot_u32 as usize;
                let payload = guard.payloads.read_value(slot)?;
                if plan.definite.contains(slot_u32) || f.matches(&payload) {
                    picked.push((slot, payload));
                }
            }
            it.next().map(|s| s as usize)
        } else {
            let mut live = (start..n_slots)
                .filter(|&slot| !guard.tombstones.get(slot) && !expired.contains(slot as u32));
            while picked.len() < limit {
                let Some(slot) = live.next() else { break };
                picked.push((slot, guard.payloads.read_value(slot)?));
            }
            live.next()
        };
        let mut scratch = Vec::new();
        let vectors = with_vectors.then(|| {
            picked
                .iter()
                .map(|&(slot, _)| guard.exact_vector(slot, &mut scratch))
                .collect()
        });
        let sparse = with_vectors.then(|| {
            picked
                .iter()
                .map(|&(slot, _)| guard.sparse.row(slot))
                .collect()
        });
        let records = picked
            .into_iter()
            .map(|(slot, payload)| StoredRecord {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                payload,
            })
            .collect();
        Ok(ListPage {
            records,
            vectors,
            sparse,
            next: next_slot.map(|slot| ListCursor {
                epoch: guard.layout_epoch,
                slot: slot as u64,
            }),
        })
    }

    fn list_impl(
        &self,
        filter: Option<&FilterExpr>,
        limit: Option<usize>,
        strict: bool,
    ) -> Result<Vec<StoredRecord>> {
        let guard = self.read_filtered(filter)?;
        let mut out = Vec::new();
        let cap = limit.unwrap_or(usize::MAX);
        if cap == 0 {
            return Ok(out);
        }
        let expired = guard.expired_now().unwrap_or_default();
        if let Some(f) = filter {
            let plan = guard.meta_index.evaluate(f);
            for slot_u32 in &(&plan.definite | &plan.uncertain) - &expired {
                let slot = slot_u32 as usize;
                let payload = read_payload(&guard.payloads, slot, strict)?;
                if !plan.definite.contains(slot_u32) && !f.matches(&payload) {
                    continue;
                }
                out.push(StoredRecord {
                    id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    payload,
                });
                if out.len() >= cap {
                    break;
                }
            }
        } else {
            for slot in guard.meta_index.live_slots_vec() {
                if expired.contains(slot as u32) {
                    continue;
                }
                let payload = read_payload(&guard.payloads, slot, strict)?;
                out.push(StoredRecord {
                    id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    payload,
                });
                if out.len() >= cap {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Count live, unexpired records, optionally matching `filter` (zero disk payload reads when
    /// covered by opt-in metadata indexes).
    pub fn count(&self, filter: Option<&FilterExpr>) -> Result<usize> {
        let guard = self.read_filtered(filter)?;
        let expired = guard.expired_now();
        match filter {
            None => Ok(guard.visible_count()),
            Some(expr) => {
                let mut matching = guard.eval_filter_bitmap(expr, None)?;
                if let Some(e) = expired {
                    matching -= e;
                }
                Ok(matching.len() as usize)
            }
        }
    }

    /// BLAKE3 fingerprint of the logical live state: equal iff the stores hold
    /// the same visible records, independent of upsert order, tombstones, `compact()`,
    /// generations, WAL vs checkpoint and mmap vs memory. Records expired at `now_ms`
    /// (default: the store clock) are excluded, so replicas compare at one shared instant.
    ///
    /// Encoding (all integers LE, variable fields length-prefixed): domain tag, `metric`,
    /// tagged `dim`, record count, then per record sorted by `id`: `id`, tagged `doc_id`, the
    /// exact `i16` reference row at logical `dim`, the Q20.20 norm, and the canonical payload.
    /// Payload indexes are access paths, not state, so they are excluded.
    pub fn state_hash(&self, now_ms: Option<u64>) -> Result<[u8; 32]> {
        let guard = self.read_healthy()?;
        let now = now_ms.unwrap_or_else(|| guard.clock.now_ms());
        let expired = guard.expiry.expired_bitmap(now).unwrap_or_default();
        let mut live: Vec<(&str, usize)> = guard
            .slot_to_id
            .iter()
            .enumerate()
            .filter(|&(slot, _)| !guard.tombstones.get(slot) && !expired.contains(slot as u32))
            .map(|(slot, id)| (id.as_deref().expect("live slot has an id"), slot))
            .collect();
        live.sort_unstable_by(|a, b| a.0.cmp(b.0));

        let mut h = StateHasher::new();
        h.bytes(guard.metric.as_str().as_bytes());
        match guard.dim {
            None => h.u8(0),
            Some(d) => {
                h.u8(1);
                h.u64(d as u64);
            }
        }
        h.u64(live.len() as u64);
        let mut scratch = Vec::new();
        for &(id, slot) in &live {
            h.bytes(id.as_bytes());
            h.opt_str(guard.slot_to_doc_id[slot].as_deref());
            let v = guard.exact_vector(slot, &mut scratch);
            h.i16s(&v.codes);
            h.u64(v.norm_q20);
            h.json(&guard.payloads.read_value(slot)?);
        }
        // Sparse section, appended (after the length-prefixed record section) only when a
        // visible record has a sparse part, so sparse-free states hash as before. Rows are
        // canonical, hence history-independent.
        if live.iter().any(|&(_, s)| guard.sparse.row_nnz(s) > 0) {
            h.u8(b'S');
            for &(_, slot) in &live {
                let (dims, ws) = guard.sparse.row_parts(slot);
                h.u64(dims.len() as u64);
                for (&d, &w) in dims.iter().zip(ws) {
                    h.u64((u64::from(d) << 16) | u64::from(w));
                }
            }
        }
        Ok(h.finalize())
    }

    /// Replace the clock used for TTL reads and [`Self::purge_expired`] (default:
    /// [`crate::ttl::SystemClock`]). Inject a [`crate::ttl::ManualClock`] in tests.
    pub fn set_clock(&self, clock: Arc<dyn Clock>) {
        self.write_lock().clock = clock;
    }

    /// The store clock's current time (Unix ms).
    #[must_use]
    pub fn now_ms(&self) -> u64 {
        self.read_inner().clock.now_ms()
    }

    /// Physically delete every record whose `expires_at_ms <= now` (store clock), as ordinary
    /// `Delete` WAL ops. Returns the number purged.
    ///
    /// Reads already hide expired records, so a purge at `t` is unobservable to any read at
    /// `t' >= t` (Lean `purge_sound` (`Wal/Model.lean`)); it only reclaims space. If the wall clock steps
    /// backwards past `t`, records purged at `t` stay gone although they would be visible again.
    pub fn purge_expired(&self) -> Result<usize> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let Some(expired) = guard.expired_now() else {
                    return Ok(Planned::Done(0));
                };
                let slots = expired.iter().map(|s| s as usize).collect();
                plan_tombstones(guard, slots)
            },
            |guard, slots| guard.tombstone_slots(&slots),
        )
    }

    /// Remove all records from the store (retaining configured `dim`, `metric`, and payload indexes).
    pub fn clear(&self) -> Result<()> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                Ok(Planned::Apply {
                    ops: vec![WalOp::Clear],
                    change: (),
                })
            },
            |guard, ()| guard.clear_state(),
        )
    }

    /// Compact tombstones and hybrid `MmapPlusDelta` into a dense contiguous index.
    ///
    /// Searches keep running while the new generation is built; they wait only while it is
    /// swapped in (manifest rename, WAL rotation, dropping the old index). Writes wait for the
    /// whole compaction.
    pub fn compact(&self) -> Result<()> {
        let writer = self.lock_writer();
        self.compact_holding_writer(&writer)
    }

    /// Single-query certified exact Top-k search (`f32`).
    pub fn search(&self, query: &[f32], opts: &SearchOptions) -> Result<StoreSearchResult> {
        opts.tie_policy()?;
        let guard = self.read_filtered(opts.filter.as_ref())?;
        let Some(dim) = guard.dim else {
            validate_finite_f32(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (q_padded, q_norm) = prepare_unit_f32_padded(query, padded_dim)?;
        let res = self.threads.run(opts.threads, |t| {
            guard.search_padded(&q_padded, q_norm, opts, t)
        })?;
        self.telemetry.record(&res.cert);
        Ok(res)
    }

    /// Exact sparse top-`k`: `Σ q_j·w_j` over the records' sparse parts, only
    /// records scoring > 0 (so fewer than `k` may come back), ordered by (score desc, id asc)
    /// and equal to brute force. Honours `k`, `filter`, `allowed_ids`, `allowed_doc_ids` and
    /// TTL; the dense-only options `score_threshold` and `dedup_by_doc_id` are rejected.
    pub fn search_sparse(
        &self,
        query: &SparseVector,
        opts: &SearchOptions,
    ) -> Result<SparseSearchResult> {
        if opts.score_threshold.is_some() || opts.dedup_by_doc_id {
            return Err(UltrafineError::InvalidParameter(
                "search_sparse supports k, filter, allowed_ids and allowed_doc_ids only"
                    .to_string(),
            ));
        }
        let policy = opts.tie_policy()?;
        let guard = self.read_filtered(opts.filter.as_ref())?;
        let cands = guard.scan_candidates(opts)?;
        let ids = &guard.slot_to_id;
        let (cand_slots, expired) = match &cands {
            OwnedCandidates::All => (None, None),
            OwnedCandidates::DeadMask { expired, .. } => (None, expired.as_ref()),
            OwnedCandidates::Slots(slots) => (Some(slots.as_slice()), None),
        };
        let mask_live = matches!(cands, OwnedCandidates::DeadMask { .. });
        let (top, stats) = guard.sparse.search_by(
            query,
            opts.k,
            cand_slots,
            |slot| {
                !mask_live
                    || (!guard.tombstones.get(slot)
                        && expired.is_none_or(|e| !e.contains(slot as u32)))
            },
            |slot| ids[slot].as_deref(),
            policy,
        );
        let mut hits = Vec::with_capacity(top.len());
        for (slot, score) in top {
            hits.push(SparseSearchHit {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                score,
                payload: guard.payloads.read_value(slot)?,
            });
        }
        Ok(SparseSearchResult { hits, stats })
    }

    /// Exact linear hybrid top-`k` (cosine stores only): records ranked by
    /// `w_dense·cos + w_sparse·S`, where `cos` is the exact `INT16`-ref cosine `search` returns
    /// and `S` the exact integer score `search_sparse` returns (`0` for a record without a
    /// shared term). Computed as the exact integer key `w_dense·D + w_sparse·S_REF²·S` over the
    /// whole candidate set, not by fusing two truncated lists; ties by id. Honours `k`,
    /// `filter`, `allowed_ids`, `allowed_doc_ids`, TTL and `with_ties` / `max_results`.
    ///
    /// # Errors
    /// `InvalidParameter` for a non-cosine store or `score_threshold` / `dedup_by_doc_id`;
    /// `DimMismatch`. Every weight pair is valid: the exact key stays below `2^127`.
    pub fn search_hybrid(
        &self,
        query: &[f32],
        sparse: &SparseVector,
        w_dense: u32,
        w_sparse: u32,
        opts: &SearchOptions,
    ) -> Result<HybridSearchResult> {
        self.search_hybrid_with(
            query.len(),
            || validate_finite_f32(query),
            |pd| prepare_unit_f32_padded(query, pd),
            sparse,
            [w_dense, w_sparse],
            opts,
        )
    }

    /// [`Self::search_hybrid`] for an `f64` query.
    pub fn search_hybrid_f64(
        &self,
        query: &[f64],
        sparse: &SparseVector,
        w_dense: u32,
        w_sparse: u32,
        opts: &SearchOptions,
    ) -> Result<HybridSearchResult> {
        self.search_hybrid_with(
            query.len(),
            || validate_finite_f64(query),
            |pd| prepare_unit_f64_padded(query, pd),
            sparse,
            [w_dense, w_sparse],
            opts,
        )
    }

    fn search_hybrid_with(
        &self,
        query_len: usize,
        validate: impl FnOnce() -> Result<()>,
        prepare: impl FnOnce(usize) -> Result<(Vec<i16>, u64)>,
        sparse: &SparseVector,
        [w_dense, w_sparse]: [u32; 2],
        opts: &SearchOptions,
    ) -> Result<HybridSearchResult> {
        let bad = |m: &str| Err(UltrafineError::InvalidParameter(m.to_string()));
        if opts.score_threshold.is_some() || opts.dedup_by_doc_id {
            return bad("search_hybrid does not support score_threshold or dedup_by_doc_id");
        }
        let policy = opts.tie_policy()?;
        let guard = self.read_filtered(opts.filter.as_ref())?;
        if guard.metric != Metric::Cosine {
            return bad("search_hybrid needs a cosine store");
        }
        let Some(dim) = guard.dim else {
            validate()?;
            return Ok(HybridSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
                postings_scored: 0,
            });
        };
        if query_len != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query_len,
            });
        }
        let vectors = guard
            .vectors
            .as_ref()
            .expect("vectors initialized when dim is set");
        let (q_padded, n_q) = prepare(vectors.padded_dim())?;
        let (scores, sparse_max, postings_scored) = guard.sparse.scores_all(sparse);
        let cands = guard.scan_candidates(opts)?;
        let total = cands.len(vectors.len());
        if total == 0 || opts.k == 0 {
            return Ok(HybridSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, total),
                postings_scored,
            });
        }
        let tie = ById::new(&guard.slot_to_id, policy);
        let k = opts.k.min(total);
        let (q, mask) = (&q_padded, cands.as_mask(&guard.tombstones));
        let res = self.threads.run(opts.threads, |par| match &scores {
            SlotScores::U32(v) => {
                let spec = |p, b| HybridMapSpec {
                    sparse: &v[b..b + VectorPart::len(p)],
                    sparse_max,
                    w_dense,
                    w_sparse,
                };
                vectors.search(mask, spec, q, n_q, k, par, &tie)
            }
            SlotScores::U64(v) => {
                let spec = |p, b| HybridMapSpec {
                    sparse: &v[b..b + VectorPart::len(p)],
                    sparse_max,
                    w_dense,
                    w_sparse,
                };
                vectors.search(mask, spec, q, n_q, k, par, &tie)
            }
        });
        let s_ref_sq = (S_REF as f64) * (S_REF as f64);
        let mut hits = Vec::with_capacity(res.indices.len());
        for (slot, dot) in res.indices.into_iter().zip(res.raw_scores_i64) {
            let s = scores.get(slot);
            let key = i128::from(w_dense) * i128::from(dot)
                + i128::from(w_sparse) * i128::from(S_REF) * i128::from(S_REF) * i128::from(s);
            hits.push(HybridSearchHit {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                score: key as f64 / s_ref_sq,
                dense_score: dot as f64 / s_ref_sq,
                sparse_score: s,
                payload: guard.payloads.read_value(slot)?,
            });
        }
        self.telemetry.record(&res.cert);
        Ok(HybridSearchResult {
            hits,
            cert: res.cert,
            postings_scored,
        })
    }

    /// The sparse part of a visible record (`None` if absent, expired or without one).
    #[must_use]
    pub fn get_sparse(&self, id: &str) -> Option<SparseVector> {
        let guard = self.read_inner();
        let slot = guard.visible_slot(id)?;
        guard.sparse.row(slot)
    }

    /// The collection's sparse weight scale (set by [`StoreConfig::with_sparse_scale`]).
    #[must_use]
    pub fn sparse_scale(&self) -> Option<u32> {
        self.read_inner().sparse_scale
    }

    /// Quantize float sparse weights with the collection's scale (documents and queries alike):
    /// `round_ties_even(w·scale)` → `u16`, rejecting non-finite, negative or overflowing weights.
    ///
    /// # Errors
    /// `InvalidParameter` when the store has no `sparse_scale`, or on a bad weight.
    pub fn quantize_sparse(&self, indices: Vec<u32>, weights: &[f64]) -> Result<SparseVector> {
        let scale = self.sparse_scale().ok_or_else(|| {
            UltrafineError::InvalidParameter(
                "the store has no sparse_scale (StoreConfig::with_sparse_scale)".to_string(),
            )
        })?;
        crate::sparse::quantize_weights(indices, weights, scale)
    }

    /// Single-query certified exact Top-k search (`f64`).
    pub fn search_f64(&self, query: &[f64], opts: &SearchOptions) -> Result<StoreSearchResult> {
        opts.tie_policy()?;
        let guard = self.read_filtered(opts.filter.as_ref())?;
        let Some(dim) = guard.dim else {
            validate_finite_f64(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (q_padded, q_norm) = prepare_unit_f64_padded(query, padded_dim)?;
        let res = self.threads.run(opts.threads, |t| {
            guard.search_padded(&q_padded, q_norm, opts, t)
        })?;
        self.telemetry.record(&res.cert);
        Ok(res)
    }

    /// Batch search across multiple `f32` queries.
    pub fn search_batch(
        &self,
        queries: &[Vec<f32>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        self.search_batch_with(queries, opts, validate_finite_f32, prepare_unit_f32_padded)
    }

    /// Batch search across multiple `f64` queries: each result equals [`Self::search_f64`].
    pub fn search_batch_f64(
        &self,
        queries: &[Vec<f64>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        self.search_batch_with(queries, opts, validate_finite_f64, prepare_unit_f64_padded)
    }

    /// Batch search where query `i` carries its own filter, `filters[i]` (`None`: unfiltered);
    /// `opts.filter` must be `None`. Queries with equal filters share one
    /// [`Self::search_batch`] scan. A group holding more than its share of the work (allowed
    /// records x queries, over the budget's threads) runs alone on the whole budget, if it is
    /// big enough to fan out; the other groups run side by side, one thread each. Each result equals [`Self::search`] with `opts` and that query's filter;
    /// all groups read one snapshot.
    ///
    /// # Errors
    /// `InvalidParameter` if `filters` and `queries` differ in length or `opts.filter` is set;
    /// otherwise as [`Self::search_batch`].
    pub fn search_batch_filters(
        &self,
        queries: &[Vec<f32>],
        filters: &[Option<FilterExpr>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        self.search_batch_grouped(
            queries,
            filters,
            opts,
            validate_finite_f32,
            prepare_unit_f32_padded,
        )
    }

    /// [`Self::search_batch_filters`] for `f64` queries.
    ///
    /// # Errors
    /// As [`Self::search_batch_filters`].
    pub fn search_batch_filters_f64(
        &self,
        queries: &[Vec<f64>],
        filters: &[Option<FilterExpr>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        self.search_batch_grouped(
            queries,
            filters,
            opts,
            validate_finite_f64,
            prepare_unit_f64_padded,
        )
    }

    fn search_batch_grouped<T>(
        &self,
        queries: &[Vec<T>],
        filters: &[Option<FilterExpr>],
        opts: &SearchOptions,
        validate: fn(&[T]) -> Result<()>,
        prepare: fn(&[T], usize) -> Result<PaddedQuery>,
    ) -> Result<Vec<StoreSearchResult>> {
        if filters.len() != queries.len() {
            return Err(UltrafineError::InvalidParameter(format!(
                "{} filters for {} queries",
                filters.len(),
                queries.len()
            )));
        }
        if opts.filter.is_some() {
            return Err(UltrafineError::InvalidParameter(
                "per-query filters replace opts.filter".into(),
            ));
        }
        opts.tie_policy()?;

        let mut groups: Vec<FilterGroup> = Vec::new();
        let mut none_idx: Option<usize> = None;
        let mut by_json: HashMap<String, usize> = HashMap::new();
        for (i, f) in filters.iter().enumerate() {
            match f.as_ref() {
                None => match none_idx {
                    Some(g) => groups[g].1.push(i),
                    None => {
                        none_idx = Some(groups.len());
                        groups.push((None, vec![i]));
                    }
                },
                Some(expr) => {
                    let key = serde_json::to_string(expr)
                        .expect("FilterExpr serialization is infallible");
                    if let Some(&g) = by_json.get(&key) {
                        groups[g].1.push(i);
                    } else {
                        by_json.insert(key, groups.len());
                        groups.push((Some(expr), vec![i]));
                    }
                }
            }
        }

        let guard = self.read_filtered_many(groups.iter().filter_map(|(f, _)| *f))?;
        let Some(dim) = guard.dim else {
            return self.empty_batch_results(queries, opts, validate);
        };
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (padded, q_norms) = prepare_batch_queries(queries, dim, padded_dim, prepare)?;
        let mut query_slots: Vec<Option<Vec<i16>>> = padded.into_iter().map(Some).collect();

        struct PreparedGroup {
            ix: Vec<usize>,
            padded: Vec<Vec<i16>>,
            q_norms: Vec<u64>,
            opts: SearchOptions,
            cands: OwnedCandidates,
        }

        // (scan_len, work, group), work = allowed records x queries. A group more than its fair
        // share of the total (and big enough for the engine to fan out) runs alone on the whole
        // budget; the rest run side by side, one thread each.
        let mut sized = Vec::with_capacity(groups.len());
        for (f, ix) in groups {
            let group_opts = SearchOptions {
                filter: f.cloned(),
                ..opts.clone()
            };
            let cands = guard.scan_candidates(&group_opts)?;
            let mask = cands.as_mask(&guard.tombstones);
            let m = mask.candidate_count(guard.tombstones.len());
            let scan_len = mask.scan_len(guard.tombstones.len());
            let work = m.max(1) * ix.len();
            let group_padded = ix
                .iter()
                .map(|&i| query_slots[i].take().expect("every query is in one group"))
                .collect();
            let group_norms = ix.iter().map(|&i| q_norms[i]).collect();
            sized.push((
                scan_len,
                work,
                PreparedGroup {
                    ix,
                    padded: group_padded,
                    q_norms: group_norms,
                    opts: group_opts,
                    cands,
                },
            ));
        }

        let run = |g: &PreparedGroup, threads: Threads| {
            guard
                .search_batch_padded_in(
                    &g.padded,
                    &g.q_norms,
                    &g.opts,
                    threads,
                    g.cands.as_mask(&guard.tombstones),
                )
                .map(|rs| g.ix.iter().copied().zip(rs).collect::<Vec<_>>())
        };

        let total: usize = sized.iter().map(|s| s.1).sum();
        let (wide_done, small_done) = self.threads.run(opts.threads, |t| {
            let pool = rayon::current_num_threads();
            let workers = t.map_or(pool, |n| n.get().min(pool));
            let (mut small, mut large) = (Vec::new(), Vec::new());
            for (m, work, g) in &sized {
                if *m >= SCAN_PAR_MIN_DOCS && *work * workers > total {
                    large.push(g);
                } else {
                    small.push((*work, g));
                }
            }
            // Longest work first onto the least-loaded worker.
            small.sort_by_key(|g| std::cmp::Reverse(g.0));

            let wide_done = large.iter().map(|g| run(g, t)).collect::<Result<Vec<_>>>();
            let n = workers.min(small.len()).max(1);
            let mut buckets: Vec<(usize, Vec<&PreparedGroup>)> =
                (0..n).map(|_| (0, Vec::new())).collect();
            for (w, g) in &small {
                let b = buckets.iter_mut().min_by_key(|b| b.0).unwrap();
                b.0 += *w;
                b.1.push(*g);
            }
            let per_bucket = |b: &(usize, Vec<&PreparedGroup>)| -> Result<Vec<_>> {
                let parts =
                    b.1.iter()
                        .map(|g| run(g, INLINE))
                        .collect::<Result<Vec<_>>>()?;
                Ok(parts.into_iter().flatten().collect())
            };
            let small_done: Result<Vec<Vec<(usize, StoreSearchResult)>>> = if n == 1 {
                buckets.iter().map(per_bucket).collect()
            } else {
                use rayon::prelude::*;
                buckets.par_iter().map(per_bucket).collect()
            };
            (wide_done, small_done)
        });

        let mut out: Vec<Option<StoreSearchResult>> = queries.iter().map(|_| None).collect();
        for (i, r) in wide_done?.into_iter().chain(small_done?).flatten() {
            out[i] = Some(r);
        }
        Ok(out
            .into_iter()
            .map(|r| {
                let res = r.expect("every query is in one group");
                self.telemetry.record(&res.cert);
                res
            })
            .collect())
    }

    fn search_batch_with<T>(
        &self,
        queries: &[Vec<T>],
        opts: &SearchOptions,
        validate: fn(&[T]) -> Result<()>,
        prepare: fn(&[T], usize) -> Result<PaddedQuery>,
    ) -> Result<Vec<StoreSearchResult>> {
        opts.tie_policy()?;
        let guard = self.read_filtered(opts.filter.as_ref())?;
        let Some(dim) = guard.dim else {
            return self.empty_batch_results(queries, opts, validate);
        };
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (padded, q_norms) = prepare_batch_queries(queries, dim, padded_dim, prepare)?;
        let results = self.threads.run(opts.threads, |t| {
            guard.search_batch_padded(&padded, &q_norms, opts, t)
        })?;
        for res in &results {
            self.telemetry.record(&res.cert);
        }
        Ok(results)
    }

    /// Exact `i16` Maximal Marginal Relevance (MMR) search, on cosine stores only.
    ///
    /// Relevance and redundancy are both cosine, so `lambda_mult` weighs two quantities on the
    /// same [-1, 1] scale. Dot / L2 stores are rejected rather than silently ranked by cosine.
    ///
    /// # Errors
    /// `InvalidParameter` on a Dot or L2 store, with `with_ties` / `max_results`, or for
    /// `lambda_mult` outside `[0, 1]`; `DimMismatch` for a query of the wrong length.
    pub fn search_mmr(
        &self,
        query: &[f32],
        fetch_k: usize,
        lambda_mult: f32,
        opts: &SearchOptions,
    ) -> Result<StoreSearchResult> {
        self.search_mmr_with(
            query,
            fetch_k,
            lambda_mult,
            opts,
            validate_finite_f32,
            prepare_unit_f32_padded,
        )
    }

    /// [`Self::search_mmr`] with an `f64` query (same result as `f32` for the same values).
    pub fn search_mmr_f64(
        &self,
        query: &[f64],
        fetch_k: usize,
        lambda_mult: f32,
        opts: &SearchOptions,
    ) -> Result<StoreSearchResult> {
        self.search_mmr_with(
            query,
            fetch_k,
            lambda_mult,
            opts,
            validate_finite_f64,
            prepare_unit_f64_padded,
        )
    }

    fn search_mmr_with<T>(
        &self,
        query: &[T],
        fetch_k: usize,
        lambda_mult: f32,
        opts: &SearchOptions,
        validate: fn(&[T]) -> Result<()>,
        prepare: fn(&[T], usize) -> Result<PaddedQuery>,
    ) -> Result<StoreSearchResult> {
        if opts.with_ties || opts.max_results.is_some() {
            return Err(UltrafineError::InvalidParameter(
                "search_mmr re-ranks with its own k: with_ties / max_results are not supported"
                    .to_string(),
            ));
        }
        let guard = self.read_filtered(opts.filter.as_ref())?;
        if guard.metric != Metric::Cosine {
            return Err(UltrafineError::InvalidParameter(
                "search_mmr needs a cosine store".to_string(),
            ));
        }
        let Some(dim) = guard.dim else {
            validate(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let vectors = guard.vectors.as_ref().unwrap();
        let (q_padded, _) = prepare(query, vectors.padded_dim())?;
        let cands = guard.scan_candidates(opts)?;
        let total_candidates = cands.len(vectors.len());
        if total_candidates == 0 || opts.k == 0 {
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, total_candidates),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        }
        let tie = ById::new(&guard.slot_to_id, TiePolicy::Cut);
        let mask = cands.as_mask(&guard.tombstones);
        if !lambda_mult.is_finite() || !(0.0..=1.0).contains(&lambda_mult) {
            return Err(UltrafineError::InvalidParameter(format!(
                "lambda_mult must be in [0.0, 1.0], got {lambda_mult}"
            )));
        }
        let fetch = fetch_k.max(opts.k);
        let base = self.threads.run(opts.threads, |t| {
            vectors.search(mask, |_, _| Identity, &q_padded, 0, fetch, t, &tie)
        });
        let mut scratch = vec![0i16; vectors.padded_dim()];
        let res = mmr_select(base, opts.k, lambda_mult, |slot| {
            vectors.exact_row(slot, &mut scratch).to_vec()
        });
        let mut hits = Vec::with_capacity(res.indices.len());
        for (slot, raw_sc) in res.indices.into_iter().zip(res.scores) {
            let cos = (raw_sc as f64).clamp(-1.0, 1.0);
            let payload = guard.payloads.read_value(slot)?;
            hits.push(StoreSearchHit {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                score: cos.clamp(0.0, 1.0),
                raw_score: cos,
                payload,
            });
        }
        self.telemetry.record(&res.cert);
        Ok(StoreSearchResult {
            hits,
            cert: res.cert,
        })
    }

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

    /// Offline integrity scan of this store's persisted directory: manifest, `store_state.bin`,
    /// every `payloads.bin` frame (length, CRC32, JSON), `index.ufv` / `exact_i16.bin` header
    /// and layout sizes, every 64 KiB block of every generation file against `checksums.bin`
    /// (see [`crate::checksum`]), the same for each delta chunk (`delta.bin`, slot ranges
    /// contiguous with Main), and every WAL frame (CRC32, sequence, op decoding). Read-only:
    /// nothing is repaired. Writers wait for the duration; searches do not.
    ///
    /// Only what is on disk is checked: WAL frames still buffered under
    /// [`FsyncPolicy::Batched`](crate::FsyncPolicy) / `None` are not seen until [`Self::flush`].
    ///
    /// # Errors
    /// [`UltrafineError::InvalidParameter`] for an in-memory store; I/O errors reaching the
    /// directory. Damage is reported in the [`VerifyReport`], not as an error.
    pub fn verify(&self) -> Result<VerifyReport> {
        let _writer = self.lock_writer();
        let guard = self.read_healthy()?;
        let Some(dir) = guard.persist_dir.clone() else {
            return Err(UltrafineError::InvalidParameter(
                "verify() requires a persisted store".to_string(),
            ));
        };
        verify_dir_unlocked(&dir)
    }

    /// [`Self::verify`] a store directory without opening it, under a shared `.lock` (fails
    /// with [`UltrafineError::StoreLocked`] while a writer holds it). Works on stores too
    /// damaged to open.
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
    /// [`UltrafineError::InvalidParameter`] for an in-memory store; `CorruptIndex` when
    /// `checksums.bin` itself is damaged (see [`Self::verify`] for a full report).
    pub fn scrub(&self, cursor: Option<ScrubCursor>, max_bytes: u64) -> Result<ScrubProgress> {
        let _writer = self.lock_writer();
        let guard = self.read_healthy()?;
        let Some(dir) = guard.persist_dir.clone() else {
            return Err(UltrafineError::InvalidParameter(
                "scrub() requires a persisted store".to_string(),
            ));
        };
        let gen_id = guard.disk.main_gen;
        let mut progress = ScrubProgress {
            gen_id,
            has_checksums: false,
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
            let Some(table) = checksum::read_checksums(&dir.join(&name))? else {
                if id == 0 {
                    return Ok(progress);
                }
                continue;
            };
            if id == 0 {
                block_bytes = table.block_bytes;
            }
            dirs.push((id, name, table.files));
        }
        progress.has_checksums = true;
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
            count: guard.live_count - expired_unpurged,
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
        }
    }

    #[must_use]
    /// Number of live records visible now (expired-but-unpurged records excluded).
    pub fn len(&self) -> usize {
        self.read_inner().visible_count()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn dim(&self) -> Option<usize> {
        self.read_inner().dim
    }

    #[must_use]
    pub fn metric(&self) -> Metric {
        self.read_inner().metric
    }

    #[must_use]
    pub fn gen_id(&self) -> u64 {
        self.read_inner().gen_id
    }

    #[must_use]
    pub fn last_seq(&self) -> u64 {
        self.read_inner().last_seq
    }

    #[must_use]
    pub fn is_payload_disk_backed(&self) -> bool {
        self.read_inner().payloads.is_disk_backed()
    }
}
