//! [`StoreOptions`]: the builder every `VerifiedStore` is opened or created through.

use super::VerifiedStore;
#[cfg(doc)]
use crate::disk::config::{DEFAULT_WAL_MAX_BYTES, DEFAULT_WAL_MAX_OPS};
use crate::disk::config::{FsyncPolicy, StoreConfig};
use crate::disk::manifest::{
    check_no_store_files, create_dir_synced, creation_begun, deletion_begun, remove_store_files,
};
use crate::disk::wal::DirLock;
use crate::error::{Result, UltrafineError};
use crate::threads::ThreadBudget;
use crate::types::Metric;
use std::fmt;
use std::path::{Path, absolute};
use std::str::FromStr;

/// How a writable directory-backed store persists writes. In-memory and read-only stores
/// ignore it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Durability {
    /// Every write is appended to the write-ahead log before it returns (synced per
    /// [`FsyncPolicy`]); checkpoints fold the log into generation files.
    #[default]
    Wal,
    /// Writes are not logged. They reach the directory only through
    /// [`VerifiedStore::checkpoint`] or [`VerifiedStore::save`]; a crash, a drop or a
    /// [`VerifiedStore::close`] loses every write after the last of those calls. A payload of
    /// 4 GiB or more is refused by those calls, not by the write; the error names its record.
    Manual,
}

impl Durability {
    /// `"wal"` or `"manual"`.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Wal => "wal",
            Self::Manual => "manual",
        }
    }
}

impl fmt::Display for Durability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Durability {
    type Err = UltrafineError;

    /// Parses `"wal"` or `"manual"` (ASCII case-insensitive, surrounding whitespace ignored).
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "wal" => Ok(Self::Wal),
            "manual" => Ok(Self::Manual),
            other => Err(UltrafineError::InvalidParameter(format!(
                "unsupported durability '{other}' (expected wal or manual)"
            ))),
        }
    }
}

/// Options for opening or creating a [`VerifiedStore`]; obtained from
/// [`VerifiedStore::options`].
///
/// Defaults: metric [`Metric::Cosine`], dimension inferred from the first upsert, exact rows
/// memory-mapped (`mmap(true)`), [`Durability::Wal`] with [`FsyncPolicy::EveryOp`], no automatic
/// compaction and [`ThreadBudget::Global`]. The terminal method decides what happens to the
/// directory.
///
/// `name` names a store the call creates; an existing store keeps its own name. A `dim` or
/// `metric` set here must match an existing store that has one, so reopening a directory with
/// the wrong settings fails instead of serving another collection's data.
///
/// # Example
///
/// ```
/// use ultrafine_vec::{Metric, UpsertRecord, VerifiedStore};
///
/// # fn main() -> ultrafine_vec::Result<()> {
/// let dir = tempfile::tempdir().unwrap();
/// let opts = VerifiedStore::options().name("docs").dim(4).metric(Metric::Cosine);
/// let store = opts.clone().open_or_create(dir.path())?;
/// store.upsert(vec![UpsertRecord::new(vec![1.0f32, 0.0, 0.0, 0.0]).with_id(1)])?;
/// drop(store);
///
/// // Reopening the same directory recovers the logged write.
/// let store = opts.open_or_create(dir.path())?;
/// assert_eq!(store.len(), 1);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
#[must_use]
pub struct StoreOptions {
    name: Option<String>,
    dim: Option<usize>,
    metric: Option<Metric>,
    no_mmap: bool,
    durability: Durability,
    config: StoreConfig,
    threads: ThreadBudget,
}

impl VerifiedStore {
    /// Default [`StoreOptions`].
    pub fn options() -> StoreOptions {
        StoreOptions::default()
    }

    /// An in-memory store; `dim: None` infers the dimension from the first upsert. Same as
    /// `VerifiedStore::options().dim(dim).metric(metric).in_memory()`.
    ///
    /// # Errors
    /// `InvalidDim` for `Some(0)` or a dimension above the supported maximum.
    pub fn in_memory(dim: Option<usize>, metric: Metric) -> Result<Self> {
        Self::options().dim(dim).metric(metric).in_memory()
    }
}

impl StoreOptions {
    /// Name recorded in a store this call creates (default `"memory"` for
    /// [`Self::in_memory`], `"default"` otherwise).
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Embedding dimension; `None` (the default) infers it from the first upsert.
    pub fn dim(mut self, dim: impl Into<Option<usize>>) -> Self {
        self.dim = dim.into();
        self
    }

    /// Similarity metric (default [`Metric::Cosine`]).
    pub fn metric(mut self, metric: Metric) -> Self {
        self.metric = Some(metric);
        self
    }

    /// Memory-map the INT16 exact rows (`exact_i16.bin`) of a directory store (default
    /// `true`); `false` reads them into memory. INT8 codes are always in memory.
    pub fn mmap(mut self, mmap: bool) -> Self {
        self.no_mmap = !mmap;
        self
    }

    /// How writes reach the directory (default [`Durability::Wal`]).
    pub fn durability(mut self, durability: Durability) -> Self {
        self.durability = durability;
        self
    }

    /// When WAL appends are synced (default [`FsyncPolicy::EveryOp`]).
    pub fn fsync_policy(mut self, policy: FsyncPolicy) -> Self {
        self.config.fsync_policy = policy;
        self
    }

    /// WAL file length, header included, at which the writing call checkpoints (default
    /// [`DEFAULT_WAL_MAX_BYTES`]).
    pub fn wal_max_bytes(mut self, bytes: u64) -> Self {
        self.config.wal_max_bytes = bytes;
        self
    }

    /// WAL frames since the last checkpoint at which the writing call checkpoints (default
    /// [`DEFAULT_WAL_MAX_OPS`]).
    pub fn wal_max_ops(mut self, ops: usize) -> Self {
        self.config.wal_max_ops = ops;
        self
    }

    /// Compact once `tombstoned / total slots >= ratio`, in `(0.0, 1.0]`; `None` (the default):
    /// never automatically.
    pub fn auto_compact_tombstone_ratio(mut self, ratio: impl Into<Option<f64>>) -> Self {
        self.config.auto_compact_tombstone_ratio = ratio.into();
        self
    }

    /// Integer scale of float sparse weights (see [`VerifiedStore::quantize_sparse`]), at least
    /// 1 and fixed for the store's lifetime once persisted. `None` (the default) keeps the
    /// stored one, or leaves the store integer-only.
    pub fn sparse_scale(mut self, scale: impl Into<Option<u32>>) -> Self {
        self.config.sparse_scale = scale.into();
        self
    }

    /// Where the store's scans run (default [`ThreadBudget::Global`]). Clones of one budget
    /// share its pool, so many stores can split one set of threads.
    pub fn threads(mut self, threads: ThreadBudget) -> Self {
        self.threads = threads;
        self
    }

    pub(super) fn without_collection_fields(mut self) -> Self {
        self.name = None;
        self.dim = None;
        self.metric = None;
        self
    }

    fn finish(&self, mut store: VerifiedStore) -> VerifiedStore {
        store.threads = self.threads.clone();
        store
    }

    pub(super) fn check_existing(&self, store: &VerifiedStore) -> Result<()> {
        let (dim, metric) = (store.dim(), store.metric());
        if let Some(want) = self.dim {
            if let Some(have) = dim {
                if want != have {
                    return Err(UltrafineError::DimMismatch {
                        expected: have,
                        got: want,
                    });
                }
            } else {
                crate::engine::padded_dim_for(want)?;
            }
        }
        if let Some(want) = self.metric
            && want != metric
        {
            return Err(UltrafineError::InvalidParameter(format!(
                "metric {} conflicts with the store's metric {}",
                want.as_str(),
                metric.as_str()
            )));
        }
        Ok(())
    }

    /// Create `dir` if missing and lock it; with the lock, whether it holds a store. No other
    /// handle can create one there while the lock is held.
    fn lock_dir(&self, dir: &Path) -> Result<(DirLock, bool)> {
        self.config.validate()?;
        create_dir_synced(dir)?;
        let lock = DirLock::acquire(dir)?;
        let exists = dir.join("manifest.json").try_exists()?;
        if !exists {
            if deletion_begun(dir)? {
                remove_store_files(dir)?;
            }
            if !creation_begun(dir)? {
                check_no_store_files(dir)?;
            }
        }
        Ok((lock, exists))
    }

    fn create_store(
        &self,
        dir: Option<(&Path, DirLock)>,
        default_name: &str,
    ) -> Result<VerifiedStore> {
        VerifiedStore::create_with(
            self.name.as_deref().unwrap_or(default_name),
            self.dim,
            self.metric.unwrap_or(Metric::Cosine),
            dir,
            self.durability,
            !self.no_mmap,
            self.config,
        )
    }

    /// A store with no directory. `mmap`, `durability`, `fsync_policy` and the
    /// `wal_*` limits have no effect.
    ///
    /// # Errors
    /// `InvalidDim` for a zero or oversized `dim`; `InvalidParameter` for a batched `fsync_policy`
    /// with `max_ops == 0`, an `auto_compact_tombstone_ratio` outside `(0.0, 1.0]` or a zero
    /// `sparse_scale`.
    pub fn in_memory(self) -> Result<VerifiedStore> {
        let store = self.create_store(None, "memory")?;
        Ok(self.finish(store))
    }

    /// Create a new store in `dir` (created if missing) and lock it for this handle. The
    /// first generation is written on the first checkpoint: with [`Durability::Wal`], on the
    /// first write or `set_metadata`.
    ///
    /// # Errors
    /// `Io` with [`std::io::ErrorKind::AlreadyExists`] if `dir` already holds a store
    /// (`manifest.json`); `StoreLocked` if another handle holds `dir`, whether or not a store is
    /// there yet; `CorruptIndex` if `dir` holds the generations, chunks or logged writes of a store
    /// but no `manifest.json`, which are left as they are, unless the first save of a new store was
    /// interrupted there: the next first save replaces those; `InvalidDim` and
    /// `InvalidParameter` as for [`Self::in_memory`]; `Io` if `dir` cannot be created.
    pub fn create(self, dir: impl AsRef<Path>) -> Result<VerifiedStore> {
        let dir = &absolute(dir.as_ref())?;
        let (lock, exists) = self.lock_dir(dir)?;
        if exists {
            return Err(UltrafineError::Io(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("'{}' already holds a store", dir.display()),
            )));
        }
        let store = self.create_store(Some((dir, lock)), "default")?;
        Ok(self.finish(store))
    }

    /// Open the existing store in `dir` for writing: replay its WAL and drop a torn tail.
    ///
    /// A WAL that holds writes is copied to a new synced file, which replaces it: up to
    /// [`Self::wal_max_bytes`] and one call more to write. If that fails, for example on a full
    /// disk, the open fails with `Io` and the store on disk is unchanged.
    ///
    /// Damage to WAL frames that had been synced is refused with `CorruptWal`, and no file is
    /// changed, when an intact frame written after that sync follows. The error names the last
    /// seq `n` that can still be read: `open_readonly_at(dir, n)?.backup(new_dir)` makes a
    /// writable copy up to there. Without such a later frame the damage cannot be told from a
    /// torn write, and the log ends before it.
    ///
    /// # Errors
    /// `Io` with [`std::io::ErrorKind::NotFound`] if `dir` does not exist or holds no store;
    /// `StoreLocked` if another handle holds `dir`; `UnsupportedFormat` for a format version that
    /// this build does not read; `DimMismatch` / `InvalidParameter` if a set `dim` /
    /// `metric` differs from the store's; `InvalidParameter` for a `sparse_scale` other than the
    /// persisted one or a setting that [`Self::in_memory`] refuses; `CorruptIndex` /
    /// `CorruptWal` if a checked file fails validation; `Io` on read failure, or when the WAL
    /// cannot be copied.
    pub fn load(self, dir: impl AsRef<Path>) -> Result<VerifiedStore> {
        let store = VerifiedStore::open_dir(
            &absolute(dir.as_ref())?,
            !self.no_mmap,
            self.durability,
            self.config,
            false,
            None,
        )?;
        self.check_existing(&store)?;
        Ok(self.finish(store))
    }

    /// [`Self::load`] if `dir` holds a store (`manifest.json`), else create one there and
    /// write its first generation at once.
    ///
    /// # Errors
    /// Those of [`Self::load`] and [`Self::create`]; `CorruptIndex` for a store that lost its
    /// `manifest.json` too.
    pub fn open_or_create(self, dir: impl AsRef<Path>) -> Result<VerifiedStore> {
        let dir = &absolute(dir.as_ref())?;
        let (lock, exists) = self.lock_dir(dir)?;
        if exists {
            let store = VerifiedStore::open_locked(
                dir,
                Some(lock),
                !self.no_mmap,
                self.durability,
                self.config,
                false,
                None,
            )?;
            self.check_existing(&store)?;
            return Ok(self.finish(store));
        }
        let store = self.create_store(Some((dir, lock)), "default")?;
        if self.durability == Durability::Wal {
            store.checkpoint()?;
        }
        Ok(self.finish(store))
    }

    /// Open the store in `dir` strictly read-only (shared lock, no repair, no writes);
    /// `durability` and the WAL, compaction and sparse-scale settings do not apply.
    ///
    /// Many read-only handles may coexist, but they exclude (and are excluded by) a writer:
    /// a writer's `load` fails with `StoreLocked` while any reader is open, and vice versa.
    /// Opening never modifies the directory: orphaned generations are not cleaned up, a torn
    /// WAL tail is skipped in memory rather than truncated, and `.lock` is neither created
    /// nor written. If `.lock` does not exist (no writer ever opened the directory) no lock is
    /// taken at all, which is best-effort: a writer may appear later, so the store is a
    /// point-in-time view. All mutators fail with `ReadOnlyStore`.
    ///
    /// # Errors
    /// As [`Self::load`].
    pub fn open_readonly(self, dir: impl AsRef<Path>) -> Result<VerifiedStore> {
        self.readonly(dir.as_ref(), None)
    }

    /// Point-in-time read: open read-only and replay only the WAL frames with `seq <= at_seq`
    /// on top of the current generation, i.e. the state right after op `at_seq` was applied
    /// (sound by the Lean `crash_prefix_split` theorem: a log prefix is a valid state).
    ///
    /// Reachable sequence numbers are `[base, last]`: `base` is the generation's checkpoint
    /// seq (history before the last checkpoint/compaction is not retained) and `last` the
    /// final WAL frame of the intact calls, also when a damaged frame follows them. `last_seq()`
    /// of the handle reports the applied seq.
    ///
    /// # Errors
    /// `InvalidParameter` if `at_seq` is outside `[base, last]` or inside a multi-record
    /// call; `CorruptWal` if it lies past damage to synced frames; plus every other error of
    /// [`Self::open_readonly`].
    pub fn open_readonly_at(self, dir: impl AsRef<Path>, at_seq: u64) -> Result<VerifiedStore> {
        self.readonly(dir.as_ref(), Some(at_seq))
    }

    fn readonly(&self, dir: &Path, at_seq: Option<u64>) -> Result<VerifiedStore> {
        let store = VerifiedStore::open_dir(
            &absolute(dir)?,
            !self.no_mmap,
            Durability::Manual,
            StoreConfig::default(),
            true,
            at_seq,
        )?;
        self.check_existing(&store)?;
        Ok(self.finish(store))
    }
}
