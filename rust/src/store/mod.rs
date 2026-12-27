//! Unified mutable `VerifiedStore` and `StoreManager`.

mod admin;
mod chunks;
mod ids;
mod inner;
mod integrity;
mod lifecycle;
mod maintenance;
mod manager;
mod open;
mod options;
mod persist;
mod query;
mod read;
mod search;
mod state_hash;
mod types;
mod vectors;
mod version;
mod view;
mod write;

pub use manager::StoreManager;
pub use options::{Durability, StoreOptions};
pub use types::{
    CheckStatus, CollectionInfo, ExactRecord, ExactVector, FileCheck, HybridSearchHit,
    HybridSearchOptions, HybridSearchResult, ListCursor, ListPage, MmrSearchOptions, ScrubCursor,
    ScrubIssue, ScrubProgress, SearchOptions, SparseSearchHit, SparseSearchOptions,
    SparseSearchResult, StoreSearchHit, StoreSearchResult, StoreStats, StoredRecord, UpsertRecord,
    VerifyReport,
};
pub use view::StoreView;

use crate::disk::wal::DirLock;
use crate::threads::ThreadBudget;
use crate::types::Metric;
use inner::StoreInner;
use maintenance::Maintenance;
use query::SearchTelemetry;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use vectors::Vectors;

/// Mutable vector store with record ids, payloads, filters and optional persistence. `Send + Sync`.
///
/// The same live records (ids included), query and options give the same hits, order and score
/// bits, whatever the write history, thread count, batch size or CPU. Hits are best first, ties
/// by `id` ascending as a 128-bit number. The [`Metric`] is fixed per store.
pub struct VerifiedStore {
    /// The published version. A read clones the `Arc` and runs on that snapshot with no lock
    /// held; a write publishes a new version ([`InnerWrite`]).
    inner: Mutex<Arc<StoreInner>>,
    /// Serializes every state change. Lock order: `writer`, then `inner`. Holding `writer`
    /// fixes the state while readers continue on snapshots: `compact()` builds the new
    /// generation that way and publishes only the swap. No rayon work runs under it.
    writer: Mutex<()>,
    /// Held by the one in-memory delta fold in progress (see [`Self::fold_deltas`]). Only ever
    /// tried, never waited for; disjoint from [`Self::fold_io`].
    fold_deltas: Mutex<()>,
    /// Held while a disk fold uses the directory without `writer`, the only change to it made
    /// that way. Tried by [`Self::fold_disk`], waited for by `close()` before it gives up
    /// `dir_lock`. Lock order: `fold_io`, then `writer`. No rayon work runs under it.
    fold_io: Mutex<()>,
    /// Set by `close()` before it waits for `fold_io`, and never cleared: a disk fold in progress
    /// stops after the file it is writing, and none starts.
    cancel_fold: AtomicBool,
    /// The exclusive directory lock of a writable persisted store, released by `close()`.
    dir_lock: Mutex<Option<DirLock>>,
    telemetry: Arc<SearchTelemetry>,
    /// Failed compactions, checkpoints and folds that left the store usable.
    maintenance: Mutex<Maintenance>,
    /// Where scans run; queries cap their share with `SearchOptions::threads`.
    threads: ThreadBudget,
    /// Process that opened the handle: a forked child never uses the files of an inherited one.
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

impl std::fmt::Debug for VerifiedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.read_inner();
        f.debug_struct("VerifiedStore")
            .field("name", &inner.name)
            .field("dir", &inner.persist_dir)
            .field("len", &inner.visible_count())
            .field("dim", &inner.dim)
            .field("metric", &inner.metric)
            .field("read_only", &inner.read_only)
            .field("closed", &inner.closed)
            .finish_non_exhaustive()
    }
}

impl VerifiedStore {
    /// The store's thread budget.
    #[must_use]
    pub fn thread_budget(&self) -> &ThreadBudget {
        &self.threads
    }

    /// Whether this store was opened with [`open_readonly`](StoreOptions::open_readonly).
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

    #[must_use]
    /// Number of live records visible now (expired-but-unpurged records excluded).
    pub fn len(&self) -> usize {
        self.read_inner().visible_count()
    }

    /// `len() == 0`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Vector dimension; `None` until set by the options or the first upsert.
    #[must_use]
    pub fn dim(&self) -> Option<usize> {
        self.read_inner().dim
    }

    /// Similarity metric, fixed at creation.
    #[must_use]
    pub fn metric(&self) -> Metric {
        self.read_inner().metric
    }

    /// Checkpointed Main generation (`0` before the first checkpoint).
    #[must_use]
    pub fn gen_id(&self) -> u64 {
        self.read_inner().gen_id
    }

    /// Sequence number of the last WAL frame appended or replayed (`0` for a store without a WAL).
    #[must_use]
    pub fn last_seq(&self) -> u64 {
        self.read_inner().last_seq
    }

    /// Whether the exact `INT16` rows are memory-mapped from disk rather than held in memory.
    #[must_use]
    pub fn is_mmap_backed(&self) -> bool {
        self.read_inner()
            .vectors
            .as_ref()
            .is_some_and(Vectors::is_mmap_backed)
    }

    /// Whether payloads are read from the generation's payload file rather than held in memory.
    #[must_use]
    pub fn is_payload_disk_backed(&self) -> bool {
        self.read_inner().payloads.is_disk_backed()
    }
}
