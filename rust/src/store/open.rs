//! Constructors and the open/load path of `VerifiedStore`.

use super::VerifiedStore;
use super::chunks::{DiskLayout, load_layout};
use super::ids::LazyIds;
use super::inner::StoreInner;
use super::persist::{build_loaded_slot_maps, fresh_layout_epoch};
use super::query::SearchTelemetry;
use super::write::resolve_sparse_scale;
use crate::disk::config::StoreConfig;
use crate::disk::manifest::{read_manifest, write_manifest_atomic};
use crate::disk::wal::{DirLock, WalWriter, replay_wal_with};
use crate::error::{Result, UltrafineError};
use crate::filter::index::MetaLayers;
use crate::payload::PayloadStore;
use crate::sparse::SparseLayers;
use crate::threads::ThreadBudget;
use crate::ttl::SystemClock;
use crate::types::Metric;
use crate::util::bitset::ChunkedBitset;
use crate::util::cow_vec::ChunkedVec;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::{fs, io};

impl VerifiedStore {
    /// A purely in-memory store (no directory, no WAL); `dim` may be `None` to infer it on the
    /// first upsert. Shorthand for `new("memory", dim, metric, None, false, false)`.
    pub fn in_memory(dim: Option<usize>, metric: Metric) -> Result<Self> {
        Self::new("memory", dim, metric, None, false, false)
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
            cluster_key: None,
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
            crate::disk::manifest::cleanup_at_open(dir_path, &manifest)?;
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
                .unwrap_or(crate::disk::wal::WAL_HEADER_LEN as u64)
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
            cluster_key: manifest.cluster_key.clone(),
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
}
