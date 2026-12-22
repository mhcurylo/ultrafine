//! Durability and checkpoint configuration.

use serde::{Deserialize, Serialize};

use crate::error::{Result, UltrafineError};

/// Default [`StoreConfig::wal_max_bytes`]: 16 MiB.
pub const DEFAULT_WAL_MAX_BYTES: u64 = 16 * 1024 * 1024;
/// Default [`StoreConfig::wal_max_ops`].
pub const DEFAULT_WAL_MAX_OPS: usize = 4096;

/// Durability policy controlling `sync_data()` frequency on WAL appends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FsyncPolicy {
    /// Sync each call's frames before applying them: an acknowledged write is durable, and a
    /// write is durable before any reader can see it (the default). In a store, the frames are
    /// written and synced while readers keep running; only other writes wait for the sync.
    #[default]
    EveryOp,
    /// Append under the store lock, sync after releasing it; concurrent writers
    /// share one `sync_data`. An acknowledged write is durable, but a concurrent reader may see
    /// a write before it is synced (and a power loss may then drop it; never an acked write).
    GroupCommit,
    /// Sync once `max_ops` frames are pending, or (checked at the next write) once the oldest
    /// pending frame is `max_ms` old, and on `flush()` / `close()` / drop / checkpoint. Survives
    /// a process crash (frames are in the OS page cache); a power loss may drop the pending tail.
    /// In a store, the write that makes a sync due runs it after releasing the store lock and
    /// returns once it is done; readers and other writers do not wait for it.
    Batched {
        /// Pending frames that make a sync due.
        max_ops: usize,
        /// Age in ms of the oldest pending frame that makes a sync due; `None`: no age limit.
        max_ms: Option<u64>,
    },
    /// Write to the OS page cache only; syncs on checkpoint / `flush()` / `close()` / drop.
    /// Survives a process crash, not a power loss.
    None,
}

impl std::str::FromStr for FsyncPolicy {
    type Err = UltrafineError;

    /// The form `Display` writes, case-insensitive, surrounding whitespace ignored:
    /// `"every_op"`, `"group_commit"`, `"none"`, `"batched:<max_ops>"` or
    /// `"batched:<max_ops>:<max_ms>ms"`.
    ///
    /// # Errors
    /// `InvalidParameter` for any other form, `max_ops == 0`, or a count that does not fit.
    fn from_str(s: &str) -> Result<Self> {
        let name = s.trim().to_ascii_lowercase();
        let bad = || {
            UltrafineError::InvalidParameter(format!(
                "unsupported fsync_policy '{name}' (expected every_op, group_commit, none, \
                 batched:<max_ops> or batched:<max_ops>:<max_ms>ms)"
            ))
        };
        match name.as_str() {
            "every_op" => return Ok(Self::EveryOp),
            "group_commit" => return Ok(Self::GroupCommit),
            "none" => return Ok(Self::None),
            _ => {}
        }
        let rest = name.strip_prefix("batched:").ok_or_else(bad)?;
        let (ops, ms) = match rest.split_once(':') {
            Some((ops, ms)) => (ops, Some(ms.strip_suffix("ms").ok_or_else(bad)?)),
            None => (rest, None),
        };
        let max_ops: usize = ops.parse().map_err(|_| bad())?;
        if max_ops == 0 {
            return Err(UltrafineError::InvalidParameter(
                "batched fsync_policy needs max_ops >= 1".to_string(),
            ));
        }
        let max_ms = ms.map(str::parse::<u64>).transpose().map_err(|_| bad())?;
        Ok(Self::Batched { max_ops, max_ms })
    }
}

impl std::fmt::Display for FsyncPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EveryOp => f.write_str("every_op"),
            Self::GroupCommit => f.write_str("group_commit"),
            Self::None => f.write_str("none"),
            Self::Batched {
                max_ops,
                max_ms: None,
            } => write!(f, "batched:{max_ops}"),
            Self::Batched {
                max_ops,
                max_ms: Some(ms),
            } => write!(f, "batched:{max_ops}:{ms}ms"),
        }
    }
}

/// Configuration for `VerifiedStore` durability, WAL checkpoint, and compaction thresholds.
///
/// `#[non_exhaustive]`: new knobs may be added in minor releases. Construct via
/// [`StoreConfig::default`] plus the `with_*` builder methods.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct StoreConfig {
    /// When WAL appends are synced (default [`FsyncPolicy::EveryOp`]).
    pub fsync_policy: FsyncPolicy,
    /// WAL file length, header included, at which the writing call checkpoints.
    pub wal_max_bytes: u64,
    /// WAL frames since the last checkpoint at which the writing call checkpoints.
    pub wal_max_ops: usize,
    /// Compact once `tombstoned / total slots >= ratio`, in `(0.0, 1.0]`; `None`: never
    /// automatically.
    pub auto_compact_tombstone_ratio: Option<f64>,
    /// Integer scale of float sparse weights (`round_ties_even(w·scale)` → `u16`), fixed for the
    /// collection's lifetime once persisted in the manifest. `None` keeps the stored one (or
    /// leaves the store integer-only).
    pub sparse_scale: Option<u32>,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            fsync_policy: FsyncPolicy::EveryOp,
            wal_max_bytes: DEFAULT_WAL_MAX_BYTES,
            wal_max_ops: DEFAULT_WAL_MAX_OPS,
            auto_compact_tombstone_ratio: None,
            sparse_scale: None,
        }
    }
}

impl StoreConfig {
    /// Set the WAL durability policy.
    #[must_use]
    pub fn with_fsync_policy(mut self, policy: FsyncPolicy) -> Self {
        self.fsync_policy = policy;
        self
    }

    /// Set the collection's sparse weight scale (see [`crate::VerifiedStore::quantize_sparse`]).
    #[must_use]
    pub fn with_sparse_scale(mut self, scale: u32) -> Self {
        self.sparse_scale = Some(scale);
        self
    }

    /// Set the WAL byte size that triggers a checkpoint rollover.
    #[must_use]
    pub fn with_wal_max_bytes(mut self, bytes: u64) -> Self {
        self.wal_max_bytes = bytes;
        self
    }

    /// Set the WAL op count that triggers a checkpoint rollover.
    #[must_use]
    pub fn with_wal_max_ops(mut self, ops: usize) -> Self {
        self.wal_max_ops = ops;
        self
    }

    /// Enable auto-compaction at the given tombstone ratio (validated in `(0.0, 1.0]` on open).
    #[must_use]
    pub fn with_auto_compact(mut self, tombstone_ratio: f64) -> Self {
        self.auto_compact_tombstone_ratio = Some(tombstone_ratio);
        self
    }

    /// Validate configuration parameters: `auto_compact_tombstone_ratio` in `(0.0, 1.0]`,
    /// `sparse_scale` positive, `Batched { max_ops }` at least 1.
    ///
    /// # Errors
    /// `InvalidParameter` for a ratio outside `(0.0, 1.0]`, `sparse_scale == Some(0)` or
    /// `FsyncPolicy::Batched { max_ops: 0, .. }`.
    pub fn validate(&self) -> Result<()> {
        if let FsyncPolicy::Batched { max_ops: 0, .. } = self.fsync_policy {
            return Err(UltrafineError::InvalidParameter(
                "batched fsync_policy needs max_ops >= 1".to_string(),
            ));
        }
        if let Some(ratio) = self.auto_compact_tombstone_ratio
            && (!ratio.is_finite() || ratio <= 0.0 || ratio > 1.0)
        {
            return Err(UltrafineError::InvalidParameter(format!(
                "auto_compact_tombstone_ratio must be in (0.0, 1.0], got {ratio}"
            )));
        }
        if self.sparse_scale == Some(0) {
            return Err(UltrafineError::InvalidParameter(
                "sparse_scale must be positive".to_string(),
            ));
        }
        Ok(())
    }
}
