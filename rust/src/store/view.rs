//! [`StoreView`], and the read API it shares with [`VerifiedStore`].

#[cfg(doc)]
use super::StoreOptions;
use super::VerifiedStore;
use super::inner::StoreInner;
use super::query::{SearchTelemetry, Searches};
use super::read::Reads;
#[cfg(doc)]
use super::types::ExactVector;
use super::types::{
    HybridSearchOptions, HybridSearchResult, ListCursor, ListPage, MmrSearchOptions, SearchOptions,
    SparseSearchOptions, SparseSearchResult, StoreSearchResult, StoredRecord,
};
#[cfg(doc)]
use crate::engine::SearchCertificate;
use crate::error::Result;
use crate::filter::FilterExpr;
use crate::quant::FloatElem;
use crate::record_id::RecordId;
use crate::sparse::SparseVector;
use crate::threads::ThreadBudget;
use crate::ttl::ManualClock;
use crate::types::Metric;
use std::sync::{Arc, Mutex, PoisonError};

/// Where a read takes its version, threads and counters from.
pub(super) trait Versioned {
    /// The version to read, also after a failed write.
    fn current(&self) -> Arc<StoreInner>;

    /// The version to read, refused (`StorePoisoned`) once a WAL write, sync or checkpoint failed.
    fn version(&self) -> Result<Arc<StoreInner>>;

    /// [`Self::version`] with a payload index on every key `filters` use.
    fn version_for<'a>(
        &self,
        filters: impl Iterator<Item = &'a FilterExpr> + Clone,
    ) -> Result<Arc<StoreInner>>;

    fn budget(&self) -> &ThreadBudget;

    fn telemetry(&self) -> &SearchTelemetry;
}

impl Versioned for VerifiedStore {
    fn current(&self) -> Arc<StoreInner> {
        self.read_inner()
    }

    fn version(&self) -> Result<Arc<StoreInner>> {
        self.read_healthy()
    }

    fn version_for<'a>(
        &self,
        filters: impl Iterator<Item = &'a FilterExpr> + Clone,
    ) -> Result<Arc<StoreInner>> {
        self.read_filtered_many(filters)
    }

    fn budget(&self) -> &ThreadBudget {
        &self.threads
    }

    fn telemetry(&self) -> &SearchTelemetry {
        &self.telemetry
    }
}

/// The public reads, the same on a store (each call on the newest version) and on a view (every
/// call on its one version).
macro_rules! read_api {
    () => {
        /// The live record `id`, or `None` if it is missing, deleted or expired.
        ///
        /// # Errors
        /// `StorePoisoned`; `Io` / `CorruptIndex` when its on-disk payload cannot be read or
        /// fails its CRC32 / JSON check.
        pub fn get(&self, id: impl Into<RecordId>) -> Result<Option<StoredRecord>> {
            Reads::get(self, id)
        }

        /// The live records among `ids`, in input order; missing IDs are skipped.
        ///
        /// # Errors
        /// Those of [`Self::get`].
        pub fn get_many(&self, ids: &[RecordId]) -> Result<Vec<StoredRecord>> {
            Reads::get_many(self, ids)
        }

        /// Live records matching `filter` (all if `None`), in slot order, at most `limit`.
        ///
        /// # Errors
        /// `FilterError` for an operand that is not finite; those of [`Self::get`].
        pub fn list(
            &self,
            filter: Option<&FilterExpr>,
            limit: Option<usize>,
        ) -> Result<Vec<StoredRecord>> {
            Reads::list(self, filter, limit)
        }

        /// Cursor-paginated listing in slot order, optionally with each record's [`ExactVector`].
        ///
        /// Pass `cursor = None` for the first page and the returned `next` for the following ones.
        /// Every page costs `O(limit)` work plus skipped tombstones/non-matches, not `O(n)`.
        /// Within one layout epoch, records alive and unmodified for the whole walk appear exactly
        /// once, in the same order as [`Self::list`]; a record re-upserted mid-walk moves to a
        /// new, later slot and may appear again. With a filter, `next` points at the next
        /// candidate slot, so the final page can be empty.
        ///
        /// # Errors
        /// `InvalidParameter` for `limit == 0` or a stale cursor (see [`ListCursor`]); those of
        /// [`Self::list`].
        pub fn list_page(
            &self,
            filter: Option<&FilterExpr>,
            limit: usize,
            cursor: Option<ListCursor>,
            with_vectors: bool,
        ) -> Result<ListPage> {
            Reads::list_page(self, filter, limit, cursor, with_vectors)
        }

        /// Count live, unexpired records, optionally matching `filter` (zero disk payload reads when
        /// covered by opt-in metadata indexes).
        ///
        /// # Errors
        /// Those of [`Self::list`].
        pub fn count(&self, filter: Option<&FilterExpr>) -> Result<usize> {
            Reads::count(self, filter)
        }

        /// BLAKE3 fingerprint of the logical live state: equal iff the stores hold
        /// the same visible records, independent of upsert order, tombstones, `compact()`,
        /// generations, WAL vs checkpoint and mmap vs memory. Records expired at `now_ms`
        /// (default: the store clock) are excluded, so replicas compare at one shared instant.
        ///
        /// Encoding (all integers LE, variable fields length-prefixed): domain tag, `metric`,
        /// tagged `dim`, record count, then per record in id order: the id (16 bytes), tagged
        /// `doc_id`, the exact `i16` reference row at logical `dim`, the Q20.20 norm, the canonical
        /// payload, and the sparse term count and terms.
        /// Payload indexes are access paths, not state, so they are excluded.
        ///
        /// # Errors
        /// Those of [`Self::get`].
        pub fn state_hash(&self, now_ms: Option<u64>) -> Result<[u8; 32]> {
            Reads::state_hash(self, now_ms)
        }

        /// The sparse part of a visible record (`None` if absent, expired or without one).
        ///
        /// # Errors
        /// `StorePoisoned`.
        pub fn get_sparse(&self, id: impl Into<RecordId>) -> Result<Option<SparseVector>> {
            Reads::get_sparse(self, id)
        }

        /// Top-k for one query, exact relative to `INT16` brute force over the records that pass
        /// `opts`: hits ordered by (exact key desc, id asc), with a [`SearchCertificate`]. An `f32`
        /// query and its `f64` widening return the same result.
        ///
        /// # Errors
        /// `DimMismatch`, `NonFiniteVector`, `NormOutOfRange` for the query; `InvalidParameter` for
        /// a tie cap `<= k` or a `score_threshold` that is not finite; `FilterError` for a filter
        /// operand that is not finite; `StorePoisoned`; `Io` / `CorruptIndex` when a payload cannot
        /// be read.
        pub fn search<T: FloatElem>(
            &self,
            query: &[T],
            opts: &SearchOptions,
        ) -> Result<StoreSearchResult> {
            Searches::search(self, query, opts)
        }

        /// Exact sparse top-`k`: `Σ q_j·w_j` over the records' sparse parts, only
        /// records scoring > 0 (so fewer than `k` may come back), ordered by (score desc, id asc)
        /// and equal to brute force. Expired records are skipped.
        ///
        /// # Errors
        /// `InvalidParameter` for a tie cap `<= k`; `FilterError` for a filter operand that is not
        /// finite; `StorePoisoned`; `Io` / `CorruptIndex` when a payload cannot be read.
        pub fn search_sparse(
            &self,
            query: &SparseVector,
            opts: &SparseSearchOptions,
        ) -> Result<SparseSearchResult> {
            Searches::search_sparse(self, query, opts)
        }

        /// Exact linear hybrid top-`k` (cosine stores only): records ranked by
        /// `w_dense·cos + w_sparse·S`, where `cos` is the exact `INT16`-ref cosine `search` returns
        /// and `S` the exact integer score `search_sparse` returns (`0` for a record without a
        /// shared term). Computed as the exact integer key `w_dense·D + w_sparse·S_REF²·S` over the
        /// whole candidate set, not by fusing two truncated lists; ties by id. `w_dense` and
        /// `w_sparse` come from `opts`; expired records are skipped.
        ///
        /// # Errors
        /// `InvalidParameter` for a non-cosine store or a tie cap `<= k`; `FilterError` for a filter
        /// operand that is not finite; `DimMismatch`, `NonFiniteVector`, `NormOutOfRange` for
        /// `query`; `StorePoisoned`; `Io` / `CorruptIndex` when a payload cannot be read. Every
        /// weight pair is valid: the exact key stays below `2^127`.
        pub fn search_hybrid<T: FloatElem>(
            &self,
            query: &[T],
            sparse: &SparseVector,
            opts: &HybridSearchOptions,
        ) -> Result<HybridSearchResult> {
            Searches::search_hybrid(self, query, sparse, opts)
        }

        /// The collection's sparse weight scale (set by [`StoreOptions::sparse_scale`]).
        #[must_use]
        pub fn sparse_scale(&self) -> Option<u32> {
            Searches::sparse_scale(self)
        }

        /// Quantize float sparse weights with the collection's scale (documents and queries alike):
        /// `round_ties_even(w·scale)` → `u16`, rejecting non-finite, negative or overflowing weights.
        ///
        /// # Errors
        /// `InvalidParameter` when the store has no `sparse_scale`, or on a bad weight.
        pub fn quantize_sparse(&self, indices: Vec<u32>, weights: &[f64]) -> Result<SparseVector> {
            Searches::quantize_sparse(self, indices, weights)
        }

        /// [`Self::search`] for each `dim`-wide row of the row-major `queries`, with one shared
        /// scan; result `i` equals `search` on row `i`. `queries.len()` must be a multiple of `dim`;
        /// an empty store returns one empty result per row.
        ///
        /// # Errors
        /// `InvalidParameter` when `queries` is not a whole number of rows; `DimMismatch` when
        /// `dim` is not the store's dimension; `NonFiniteVector` (index into `queries`),
        /// `NormOutOfRange`; otherwise as [`Self::search`].
        pub fn search_batch<T: FloatElem>(
            &self,
            queries: &[T],
            dim: usize,
            opts: &SearchOptions,
        ) -> Result<Vec<StoreSearchResult>> {
            Searches::search_batch(self, queries, dim, opts)
        }

        /// [`Self::search_batch`] where row `i` carries its own filter, `filters[i]` (`None`:
        /// unfiltered); `opts.filter` must be `None`. Rows with equal filters share one scan. A group
        /// holding more than its share of the work (allowed records x rows, over the budget's
        /// threads) runs alone on the whole budget, if it is big enough to fan out; the other groups
        /// run side by side, one thread each. Result `i` equals [`Self::search`] with `opts` and
        /// filter `i`; all groups read one snapshot.
        ///
        /// # Errors
        /// `InvalidParameter` if `filters.len()` is not the number of rows or `opts.filter` is set;
        /// otherwise as [`Self::search_batch`].
        pub fn search_batch_filters<T: FloatElem>(
            &self,
            queries: &[T],
            dim: usize,
            filters: &[Option<FilterExpr>],
            opts: &SearchOptions,
        ) -> Result<Vec<StoreSearchResult>> {
            Searches::search_batch_filters(self, queries, dim, filters, opts)
        }

        /// Exact `i16` Maximal Marginal Relevance (MMR) search, on cosine stores only.
        ///
        /// The candidates are the hits [`Self::search`] returns for `k = max(opts.fetch_k, opts.k)`
        /// and the same options: `score_threshold` and `dedup_by_doc_id` apply before the re-rank, which then
        /// picks `opts.k` of them.
        ///
        /// Relevance and redundancy are both cosine, so `opts.lambda_mult` weighs two quantities on the
        /// same [-1, 1] scale. Dot / L2 stores are rejected rather than silently ranked by cosine.
        ///
        /// # Errors
        /// `InvalidParameter` on a Dot or L2 store, for `lambda_mult` outside `[0, 1]` or a
        /// `score_threshold` that is not finite; `FilterError` for a filter operand that is not
        /// finite; `DimMismatch`, `NonFiniteVector`, `NormOutOfRange` for `query`; `StorePoisoned`;
        /// `Io` / `CorruptIndex` when a payload cannot be read.
        pub fn search_mmr<T: FloatElem>(
            &self,
            query: &[T],
            opts: &MmrSearchOptions,
        ) -> Result<StoreSearchResult> {
            Searches::search_mmr(self, query, opts)
        }
    };
}

impl VerifiedStore {
    read_api!();

    /// The store as it is now, for several reads that must agree with each other: see
    /// [`StoreView`]. Drop the view when the reads are done: across a compaction it keeps the old
    /// index in memory, up to a second copy of the store.
    ///
    /// # Errors
    /// `StorePoisoned`.
    pub fn view(&self) -> Result<StoreView> {
        let mut version = StoreInner::clone(&*self.read_healthy()?);
        version.clock = Arc::new(ManualClock::new(version.clock.now_ms()));
        // A view never writes, and must not keep the log file open.
        version.wal = None;
        Ok(StoreView {
            version: Mutex::new(Arc::new(version)),
            indexing: Mutex::default(),
            telemetry: Arc::clone(&self.telemetry),
            threads: self.threads.clone(),
        })
    }
}

/// One version of a [`VerifiedStore`], read-only: every call sees the same records, at the same
/// time for `expires_at_ms`, whatever is written, compacted or cleared in the store meanwhile.
///
/// ```
/// use ultrafine_vec::{SearchOptions, UpsertRecord, VerifiedStore};
///
/// let store = VerifiedStore::options().dim(2).in_memory()?;
/// store.upsert(vec![UpsertRecord::new(vec![1.0f32, 0.0]).with_id(1)])?;
/// let view = store.view()?;
/// store.delete(&[1.into()])?;
/// let hits = view.search(&[1.0f32, 0.0], &SearchOptions::default())?.hits;
/// assert!(view.get(hits[0].id)?.is_some());
/// assert!(store.get(1)?.is_none());
/// # Ok::<(), ultrafine_vec::UltrafineError>(())
/// ```
///
/// Writers do not wait for a view. While it lives they copy the parts of the store they change,
/// and a compaction leaves the view the only owner of the old index, so a long-lived view can
/// hold as much memory as the store itself. Drop it when the reads are done.
///
/// A filter on a key without a payload index builds that index in the view only. A view stays
/// readable after [`VerifiedStore::close`]; once a write of the store has failed, its reads fail
/// with `StorePoisoned`, as the store's do.
pub struct StoreView {
    /// Replaced only by itself plus payload indexes.
    version: Mutex<Arc<StoreInner>>,
    /// Held while missing payload indexes are built; `version` is locked only to read or replace
    /// it, so other reads go on.
    indexing: Mutex<()>,
    telemetry: Arc<SearchTelemetry>,
    threads: ThreadBudget,
}

impl std::fmt::Debug for StoreView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let version = self.current();
        f.debug_struct("StoreView")
            .field("name", &version.name)
            .field("len", &version.visible_count())
            .field("dim", &version.dim)
            .field("metric", &version.metric)
            .field("last_seq", &version.last_seq)
            .finish_non_exhaustive()
    }
}

impl Versioned for StoreView {
    fn current(&self) -> Arc<StoreInner> {
        Arc::clone(&self.version.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn version(&self) -> Result<Arc<StoreInner>> {
        let version = self.current();
        version.wal_sync.check()?;
        Ok(version)
    }

    fn version_for<'a>(
        &self,
        filters: impl Iterator<Item = &'a FilterExpr> + Clone,
    ) -> Result<Arc<StoreInner>> {
        filters.clone().try_for_each(FilterExpr::check_operands)?;
        let version = self.version()?;
        if version.indexes_all(filters.clone()) {
            return Ok(version);
        }
        drop(version);
        let _indexing = self.indexing.lock().unwrap_or_else(PoisonError::into_inner);
        let mut next = self.version()?;
        if next.indexes_all(filters.clone()) {
            return Ok(next);
        }
        let inner = Arc::make_mut(&mut next);
        for expr in filters {
            inner.build_missing_indexes(expr)?;
        }
        let old = std::mem::replace(
            &mut *self.version.lock().unwrap_or_else(PoisonError::into_inner),
            Arc::clone(&next),
        );
        // Freed with `version` unlocked.
        drop(old);
        Ok(next)
    }

    fn budget(&self) -> &ThreadBudget {
        &self.threads
    }

    fn telemetry(&self) -> &SearchTelemetry {
        &self.telemetry
    }
}

impl StoreView {
    read_api!();

    /// Number of records, without the expired ones.
    #[must_use]
    pub fn len(&self) -> usize {
        self.current().visible_count()
    }

    /// Whether [`Self::len`] is 0.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Dimension of the vectors, `None` if the store had none yet.
    #[must_use]
    pub fn dim(&self) -> Option<usize> {
        self.current().dim
    }

    /// The store's metric.
    #[must_use]
    pub fn metric(&self) -> Metric {
        self.current().metric
    }

    /// [`VerifiedStore::last_seq`] when the view was taken.
    #[must_use]
    pub fn last_seq(&self) -> u64 {
        self.current().last_seq
    }

    /// The store clock's time (Unix ms) when the view was taken; records are expired as of it.
    #[must_use]
    pub fn now_ms(&self) -> u64 {
        self.current().clock.now_ms()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::threads::INLINE;
    use crate::{UpsertRecord, payload};

    /// While one read builds the index of a new filter key, other reads of the view go on, and
    /// one with the same filter waits for that build instead of building again.
    #[test]
    fn a_view_answers_while_an_index_is_built() {
        let s = VerifiedStore::options().dim(2).in_memory().unwrap();
        let rec = |i: u64| {
            UpsertRecord::new(vec![1.0f32, i as f32])
                .with_id(i)
                .with_payload(payload!({"a": i, "b": i}))
        };
        s.upsert((0..20).map(rec).collect()).unwrap();
        let view = s.view().unwrap();
        let version = || Arc::as_ptr(&view.current());
        let opts = SearchOptions::default().with_k(3).with_threads(INLINE);
        let filter = FilterExpr::lt("a", 5);
        let first = version();
        std::thread::scope(|scope| {
            let building = view.indexing.lock().unwrap(); // as if a build ran
            let filtered = scope.spawn(|| view.count(Some(&filter)));
            for _ in 0..50 {
                assert_eq!(view.search(&[1.0f32, 0.0], &opts).unwrap().hits.len(), 3);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(!filtered.is_finished());
            assert_eq!(version(), first);
            drop(building);
            assert_eq!(filtered.join().unwrap().unwrap(), 5);
        });
        let second = version();
        assert_ne!(first, second);
        assert_eq!(view.count(Some(&filter)).unwrap(), 5);
        assert_eq!(version(), second);
        let both = filter.and(FilterExpr::lt("b", 3));
        assert_eq!(view.count(Some(&both)).unwrap(), 3);
        assert!(s.list_payload_indexes().is_empty());
    }

    /// A waiter blocked on `indexing` re-checks health (seeing a parent poison) and skips a
    /// redundant `version` swap when the index was built before it acquired `indexing`.
    #[test]
    fn a_view_waiter_rechecks_poison_and_skips_redundant_replace() {
        let s = VerifiedStore::options().dim(2).in_memory().unwrap();
        let rec = |i: u64| {
            UpsertRecord::new(vec![1.0f32, i as f32])
                .with_id(i)
                .with_payload(payload!({"a": i, "b": i}))
        };
        s.upsert((0..20).map(rec).collect()).unwrap();
        let view = s.view().unwrap();

        // 1. Index built while waiter is blocked on `indexing`: waiter reuses the published Arc.
        let filter_a = FilterExpr::lt("a", 5);
        let published = std::thread::scope(|scope| {
            let building = view.indexing.lock().unwrap();
            let waiter = scope.spawn(|| view.version_for(std::iter::once(&filter_a)));
            for _ in 0..30 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(!waiter.is_finished());
            let mut next = view.current();
            Arc::make_mut(&mut next)
                .build_missing_indexes(&filter_a)
                .unwrap();
            *view.version.lock().unwrap() = Arc::clone(&next);
            drop(building);
            let got = waiter.join().unwrap().unwrap();
            assert!(Arc::ptr_eq(&got, &next));
            next
        });
        assert!(Arc::ptr_eq(&published, &view.current()));

        // 2. Parent store poisons while waiter is blocked on `indexing`: waiter fails with
        // `StorePoisoned` instead of building and returning a result.
        let filter_b = FilterExpr::lt("b", 5);
        std::thread::scope(|scope| {
            let building = view.indexing.lock().unwrap();
            let waiter = scope.spawn(|| view.count(Some(&filter_b)));
            for _ in 0..30 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(!waiter.is_finished());
            let _ = s
                .read_inner()
                .wal_sync
                .poison(crate::UltrafineError::Internal("poisoned".into()));
            drop(building);
            let err = waiter.join().unwrap().unwrap_err();
            assert!(
                matches!(err, crate::UltrafineError::StorePoisoned { .. }),
                "{err:?}"
            );
        });
    }
}
