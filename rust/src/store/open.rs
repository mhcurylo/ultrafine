//! Construction and the open/load path of `VerifiedStore` (entry point: `StoreOptions`).

use super::VerifiedStore;
use super::chunks::{DiskLayout, Loaded, load_layout};
use super::ids::LazyIds;
use super::inner::StoreInner;
use super::options::Durability;
use super::persist::fresh_layout_epoch;
use super::write::resolve_sparse_scale;
use crate::disk::config::StoreConfig;
use crate::disk::manifest::{read_manifest, write_manifest_atomic};
use crate::disk::wal::{DirLock, WalWriter, repair_wal, scan_wal};
use crate::error::{Result, UltrafineError};
use crate::filter::index::{MetaLayers, MetadataIndex};
use crate::payload::PayloadStore;
use crate::sparse::SparseLayers;
use crate::threads::ThreadBudget;
use crate::ttl::{ExpiryLayers, SystemClock};
use crate::types::Metric;
use crate::util::bitset::ChunkedBitset;
use crate::util::cow_vec::ChunkedVec;
use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

impl VerifiedStore {
    /// A fresh store, in `persist_dir` or in memory. A directory comes with its lock, under which
    /// the caller found no store there.
    pub(super) fn create_with(
        name: &str,
        dim: Option<usize>,
        metric: Metric,
        persist_dir: Option<(&Path, DirLock)>,
        durability: Durability,
        use_mmap: bool,
        config: StoreConfig,
    ) -> Result<Self> {
        config.validate()?;
        let (persist_dir, dir_lock) = persist_dir.unzip();
        let mut inner = StoreInner {
            name: name.to_string(),
            metric,
            dim: None,
            vectors: None,
            slot_to_id: ChunkedVec::new(),
            slot_to_doc_id: ChunkedVec::new(),
            ids: LazyIds::new(true),
            payloads: PayloadStore::new_memory(),
            meta_index: Arc::new(MetaLayers::new()),
            doc_norms_q20: ChunkedVec::new(),
            max_norm_q20: 0,
            tombstones: ChunkedBitset::new(),
            live_count: 0,
            persist_dir: persist_dir.map(Path::to_path_buf),
            durability,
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
            fold_io: Mutex::new(()),
            cancel_fold: AtomicBool::new(false),
            dir_lock: Mutex::new(dir_lock),
            telemetry: Arc::default(),
            maintenance: Mutex::default(),
            threads: ThreadBudget::Global,
            owner_pid: std::process::id(),
        })
    }

    pub(super) fn open_dir(
        dir_path: &Path,
        use_mmap: bool,
        durability: Durability,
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
        Self::open_locked(
            dir_path, dir_lock, use_mmap, durability, config, read_only, at_seq,
        )
    }

    /// [`Self::open_dir`] with the directory's lock held (`None`: a read-only open of a directory
    /// without a `.lock`). Pre: `config` is valid.
    pub(super) fn open_locked(
        dir_path: &Path,
        dir_lock: Option<DirLock>,
        use_mmap: bool,
        durability: Durability,
        config: StoreConfig,
        read_only: bool,
        at_seq: Option<u64>,
    ) -> Result<Self> {
        let manifest = read_manifest(dir_path).map_err(|e| match e {
            UltrafineError::Io(e) if e.kind() == io::ErrorKind::NotFound => {
                UltrafineError::Io(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("'{}' holds no store (no manifest.json)", dir_path.display()),
                ))
            }
            e => e,
        })?;
        // Before anything is written: a store refused for its WAL keeps every file as it is.
        let wal_path = dir_path.join(&manifest.wal_file);
        let mut replay = scan_wal(&wal_path, manifest.gen_id, manifest.last_seq)?;
        if at_seq.is_none_or(|n| n > replay.last_seq) {
            replay.check_damage()?;
        }
        if !read_only {
            crate::disk::manifest::cleanup_at_open(dir_path, &manifest)?;
        }
        let sparse_scale = resolve_sparse_scale(manifest.sparse_scale, config.sparse_scale)?;
        let loaded = load_layout(dir_path, &manifest, use_mmap)?;
        let live_count = loaded.ids.len() - loaded.tombstones.count_ones_range(0..loaded.ids.len());
        let meta_index = index_payloads(&loaded)?;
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
        let applied_wal_len = read_only.then(|| replay.valid_len());
        if !read_only {
            repair_wal(&wal_path, manifest.gen_id, &replay)?;
        }

        let max_norm_q20 = loaded.norms.iter().copied().max().unwrap_or(0);
        let layout_epoch = fresh_layout_epoch();
        let mut disk = loaded.disk;
        disk.epoch = layout_epoch;
        let mut inner = StoreInner {
            name: manifest.name.clone(),
            metric: manifest.metric,
            dim: manifest.dim,
            vectors: loaded.vectors,
            slot_to_id: ChunkedVec::from_vec(loaded.ids),
            slot_to_doc_id: ChunkedVec::from_vec(loaded.doc_ids),
            ids: LazyIds::new(manifest.unique_doc_ids),
            payloads: loaded.payloads,
            meta_index: Arc::new(MetaLayers::from_main(meta_index)),
            doc_norms_q20: ChunkedVec::from_vec(loaded.norms),
            max_norm_q20,
            tombstones: loaded.tombstones,
            live_count,
            persist_dir: Some(dir_path.to_path_buf()),
            durability,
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
            expiry: Arc::new(ExpiryLayers::from_entries(&loaded.expiries)),
            clock: Arc::new(SystemClock),
            applied_wal_len,
            sparse: Arc::new(SparseLayers::from_main(loaded.sparse)),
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
            fold_io: Mutex::new(()),
            cancel_fold: AtomicBool::new(false),
            dir_lock: Mutex::new(dir_lock),
            telemetry: Arc::default(),
            maintenance: Mutex::default(),
            threads: ThreadBudget::Global,
            owner_pid: std::process::id(),
        })
    }
}

/// The payload indexes of a loaded store. The id index is not built here: it is built on first
/// use (`StoreInner::ids`).
fn index_payloads(loaded: &Loaded) -> Result<MetadataIndex> {
    let mut index = MetadataIndex::new();
    for (field, kind) in &loaded.indexed_fields {
        index.create_empty_field(field.clone(), *kind);
    }
    let has_fields = index.has_fields();
    for slot in (0..loaded.ids.len()).filter(|&s| !loaded.tombstones.get(s)) {
        if has_fields {
            loaded
                .payloads
                .with_value(slot, |payload| index.insert_slot(slot, payload))?;
        } else {
            index.mark_live_only(slot);
        }
    }
    for (field, _) in &loaded.indexed_fields {
        index.settle_field(field);
    }
    Ok(index)
}
