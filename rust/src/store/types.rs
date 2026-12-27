//! Public data types of the store API.

#[cfg(doc)]
use super::VerifiedStore;
use crate::engine::SearchCertificate;
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::filter::index::FieldIndexType;
use crate::quant::q20_to_f64;
use crate::record_id::RecordId;
use crate::record_payload::Payload;
use crate::sparse::{SparseSearchStats, SparseVector};
use crate::types::{Metric, S_REF, TiePolicy};
use serde::{Deserialize, Serialize};

/// Input record for [`VerifiedStore::upsert`], with `f32` (default) or `f64` coordinates.
///
/// Built with [`UpsertRecord::new`] and the `with_*` setters:
///
/// ```
/// use ultrafine_vec::{UpsertRecord, payload};
///
/// let r = UpsertRecord::new(vec![1.0f32, 0.0])
///     .with_id(1)
///     .with_payload(payload!({"tenant": "acme"}));
/// assert_eq!(r.id, Some(1.into()));
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct UpsertRecord<T = f32> {
    /// Record id; `None` assigns a random UUID v4.
    pub id: Option<RecordId>,
    /// Document id shared by the records of one source document (`delete_by_doc_id`,
    /// `dedup_by_doc_id`, `allowed_doc_ids`).
    pub doc_id: Option<String>,
    /// Coordinates, as many as the store's dimension.
    pub vector: Vec<T>,
    /// Payload.
    pub payload: Payload,
    /// Optional sparse part (integer weights; see [`VerifiedStore::quantize_sparse`]).
    pub sparse: Option<SparseVector>,
}

impl<T> UpsertRecord<T> {
    /// A record of `vector` with a generated id, no `doc_id`, payload `{}` and no sparse part.
    #[must_use]
    pub fn new(vector: Vec<T>) -> Self {
        Self {
            id: None,
            doc_id: None,
            vector,
            payload: Payload::new(),
            sparse: None,
        }
    }

    /// Set the record id.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<RecordId>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Set the document id.
    #[must_use]
    pub fn with_doc_id(mut self, doc_id: impl Into<String>) -> Self {
        self.doc_id = Some(doc_id.into());
        self
    }

    /// Set the payload.
    #[must_use]
    pub fn with_payload(mut self, payload: impl Into<Payload>) -> Self {
        self.payload = payload.into();
        self
    }

    /// Set the sparse part (`None` clears it).
    #[must_use]
    pub fn with_sparse(mut self, sparse: impl Into<Option<SparseVector>>) -> Self {
        self.sparse = sparse.into();
        self
    }
}

/// Stored metadata record returned by `get` / `list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StoredRecord {
    /// Record id.
    pub id: RecordId,
    /// Document id, if the record has one.
    pub doc_id: Option<String>,
    /// Payload.
    pub payload: Payload,
}

/// Exact stored form of a vector: the unpadded unit `INT16` codes the index scores with
/// (`round_ties_even(clamp(x / ‖x‖, -1, 1) · S_REF)`) plus the original `L2` norm in Q20.20
/// fixed point (`norm_q20 = max(1, round(‖x‖ · 2^20))` for a nonzero `x`, `0` for the zero
/// vector; `‖x‖ < 2^20`). The stored vector is `codes / S_REF · norm_q20 / 2^20`.
///
/// This is the store's integer truth, so [`VerifiedStore::upsert_exact`] of an exported
/// `ExactVector` reproduces the record bit-for-bit (re-quantizing a float reconstruction
/// would not, because renormalization perturbs the rounding).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExactVector {
    /// Unit `INT16` codes, one per dimension, each in `[-S_REF, S_REF]`.
    pub codes: Vec<i16>,
    /// `L2` norm of the original vector in Q20.20 fixed point.
    pub norm_q20: u64,
}

impl ExactVector {
    /// Float reconstruction `codes[i] / S_REF · norm_q20 / 2^20` (within `0.5 / S_REF · ‖x‖`
    /// plus the `2^-21` norm rounding per coordinate of the original, before the unit clamp).
    #[must_use]
    pub fn to_f64(&self) -> Vec<f64> {
        let scale = q20_to_f64(self.norm_q20) / S_REF as f64;
        self.codes.iter().map(|&c| f64::from(c) * scale).collect()
    }
}

/// Record carrying an [`ExactVector`] for [`VerifiedStore::upsert_exact`], built with
/// [`ExactRecord::new`] and the `with_*` setters.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ExactRecord {
    /// Record id.
    pub id: RecordId,
    /// Document id, as [`UpsertRecord::doc_id`].
    pub doc_id: Option<String>,
    /// Exact `INT16` codes and norm.
    pub vector: ExactVector,
    /// Payload.
    pub payload: Payload,
    /// Optional sparse part.
    pub sparse: Option<SparseVector>,
}

impl ExactRecord {
    /// A record `id` of `vector` with no `doc_id`, payload `{}` and no sparse part.
    #[must_use]
    pub fn new(id: impl Into<RecordId>, vector: ExactVector) -> Self {
        Self {
            id: id.into(),
            doc_id: None,
            vector,
            payload: Payload::new(),
            sparse: None,
        }
    }

    /// Set the document id.
    #[must_use]
    pub fn with_doc_id(mut self, doc_id: impl Into<String>) -> Self {
        self.doc_id = Some(doc_id.into());
        self
    }

    /// Set the payload.
    #[must_use]
    pub fn with_payload(mut self, payload: impl Into<Payload>) -> Self {
        self.payload = payload.into();
        self
    }

    /// Set the sparse part (`None` clears it).
    #[must_use]
    pub fn with_sparse(mut self, sparse: impl Into<Option<SparseVector>>) -> Self {
        self.sparse = sparse.into();
        self
    }
}

/// Opaque resume point for [`VerifiedStore::list_page`], from [`ListPage::next`].
///
/// Valid for the open handle until `compact()` / `clear()` renumbers slots (or the store is
/// reopened); a stale cursor is rejected with `InvalidParameter` instead of silently skipping
/// or repeating records.
///
/// To keep one outside Rust, use serde or the conversions to and from `(u64, u64)`. The meaning of
/// the two numbers is not part of the API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListCursor {
    /// Slot layout epoch; `compact()` / `clear()` start a new one.
    pub(super) epoch: u64,
    /// First slot of the next page.
    pub(super) slot: u64,
}

impl From<ListCursor> for (u64, u64) {
    fn from(c: ListCursor) -> Self {
        (c.epoch, c.slot)
    }
}

impl From<(u64, u64)> for ListCursor {
    fn from((epoch, slot): (u64, u64)) -> Self {
        Self { epoch, slot }
    }
}

/// One page of [`VerifiedStore::list_page`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ListPage {
    /// Live records of this page, in slot order.
    pub records: Vec<StoredRecord>,
    /// Parallel to `records` when vectors were requested, else `None`.
    pub vectors: Option<Vec<ExactVector>>,
    /// Parallel to `records` when vectors were requested (each record's sparse part, if any).
    pub sparse: Option<Vec<Option<SparseVector>>>,
    /// `None` once the slot range is exhausted.
    pub next: Option<ListCursor>,
}

/// Options for the dense searches [`VerifiedStore::search`] and `search_batch*`.
///
/// [`SearchOptions::default`] plus the `with_*` setters, or assignment to the fields.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SearchOptions {
    /// Number of hits (default `10`); fewer come back when fewer candidates exist.
    pub k: usize,
    /// Payload filter on the candidates.
    pub filter: Option<FilterExpr>,
    /// Restrict the candidates to these record IDs.
    pub allowed_ids: Option<Vec<RecordId>>,
    /// Restrict the candidates to records of these document IDs.
    pub allowed_doc_ids: Option<Vec<String>>,
    /// Keep only hits whose `score` is `>= threshold`, decided on the exact integer key.
    /// `threshold_on_raw` compares `raw_score` instead. Must be finite.
    pub score_threshold: Option<f64>,
    /// Compare `score_threshold` with `raw_score` instead of `score`: `raw_score >= threshold` on
    /// Cosine and Dot stores, `raw_score <= threshold` on L2 stores, where it is a distance. No
    /// distance is below a negative threshold, so one keeps no hit.
    pub threshold_on_raw: bool,
    /// Keep only the best-ranked hit of each `doc_id`; hits without one are all kept.
    pub dedup_by_doc_id: bool,
    /// Cap on the threads this query's scan may use, clamped to the store's [`ThreadBudget`]:
    /// `None` uses the whole budget, `Some(1)` runs inline on the calling thread.
    ///
    /// [`ThreadBudget`]: crate::ThreadBudget
    pub threads: crate::Threads,
    /// What happens to the candidates tied with the `k`-th exact key (default [`TiePolicy::Cut`]). The
    /// cap of [`TiePolicy::IncludeUpTo`] must be `> k`.
    pub ties: TiePolicy,
    /// Read each hit's payload (default `true`). `false` skips the reads and leaves
    /// `payload` `None`; ids, scores and certificate are the same.
    pub with_payload: bool,
}

/// `InvalidParameter` for a cap that leaves no room for a tie.
fn check_ties(k: usize, ties: TiePolicy) -> Result<TiePolicy> {
    match ties {
        TiePolicy::IncludeUpTo(m) if m <= k => Err(UltrafineError::InvalidParameter(format!(
            "max_results ({m}) must be greater than k ({k}) to include any tie"
        ))),
        _ => Ok(ties),
    }
}

/// The hits a dense search keeps of its ranked candidates.
#[derive(Clone, Copy)]
pub(super) struct PostFilter {
    pub(super) score_threshold: Option<f64>,
    pub(super) threshold_on_raw: bool,
    pub(super) dedup_by_doc_id: bool,
}

impl PostFilter {
    /// `InvalidParameter` for a threshold that is not finite.
    pub(super) fn check(self) -> Result<Self> {
        match self.score_threshold {
            Some(t) if !t.is_finite() => Err(UltrafineError::InvalidParameter(format!(
                "score_threshold must be finite, got {t}"
            ))),
            _ => Ok(self),
        }
    }
}

/// The candidate restriction every search kind shares, borrowed from its options.
#[derive(Clone, Copy)]
pub(super) struct Scope<'a> {
    pub(super) filter: Option<&'a FilterExpr>,
    pub(super) allowed_ids: Option<&'a [RecordId]>,
    pub(super) allowed_doc_ids: Option<&'a [String]>,
}

macro_rules! search_scope {
    ($($ty:ty),*) => {$(
        impl $ty {
            /// Set the number of hits.
            #[must_use]
            pub fn with_k(mut self, k: usize) -> Self {
                self.k = k;
                self
            }

            /// Set the payload filter on the candidates (`None` clears it).
            #[must_use]
            pub fn with_filter(mut self, filter: impl Into<Option<FilterExpr>>) -> Self {
                self.filter = filter.into();
                self
            }

            /// Restrict the candidates to these record IDs.
            #[must_use]
            pub fn with_allowed_ids<I: Into<RecordId>>(
                mut self,
                ids: impl IntoIterator<Item = I>,
            ) -> Self {
                self.allowed_ids = Some(ids.into_iter().map(Into::into).collect());
                self
            }

            /// Restrict the candidates to records of these document IDs.
            #[must_use]
            pub fn with_allowed_doc_ids<S: Into<String>>(
                mut self,
                doc_ids: impl IntoIterator<Item = S>,
            ) -> Self {
                self.allowed_doc_ids = Some(doc_ids.into_iter().map(Into::into).collect());
                self
            }

            /// Set whether hits carry their payload (default `true`).
            #[must_use]
            pub fn with_payload(mut self, with_payload: bool) -> Self {
                self.with_payload = with_payload;
                self
            }

            pub(super) fn scope(&self) -> Scope<'_> {
                Scope {
                    filter: self.filter.as_ref(),
                    allowed_ids: self.allowed_ids.as_deref(),
                    allowed_doc_ids: self.allowed_doc_ids.as_deref(),
                }
            }
        }
    )*};
}
search_scope!(
    SearchOptions,
    SparseSearchOptions,
    HybridSearchOptions,
    MmrSearchOptions
);

macro_rules! tie_option {
    ($($ty:ty),*) => {$(
        impl $ty {
            /// Set what happens to the candidates tied with the `k`-th hit.
            #[must_use]
            pub fn with_ties(mut self, ties: TiePolicy) -> Self {
                self.ties = ties;
                self
            }

            /// The tie policy.
            pub(super) fn checked_ties(&self) -> Result<TiePolicy> {
                check_ties(self.k, self.ties)
            }
        }
    )*};
}
tie_option!(SearchOptions, SparseSearchOptions, HybridSearchOptions);

macro_rules! post_filter_options {
    ($($ty:ty),*) => {$(
        impl $ty {
            /// Set the cap on the scan's threads (see [`SearchOptions::threads`]).
            #[must_use]
            pub fn with_threads(mut self, threads: crate::Threads) -> Self {
                self.threads = threads;
                self
            }

            /// Set the threshold hits must reach (see [`SearchOptions::score_threshold`]; `None` clears
            /// it).
            #[must_use]
            pub fn with_score_threshold(mut self, threshold: impl Into<Option<f64>>) -> Self {
                self.score_threshold = threshold.into();
                self
            }

            /// Set whether `score_threshold` compares `raw_score` instead of `score` (see
            /// [`SearchOptions::threshold_on_raw`]).
            #[must_use]
            pub fn with_threshold_on_raw(mut self, on_raw: bool) -> Self {
                self.threshold_on_raw = on_raw;
                self
            }

            /// Set whether only the best-ranked hit of each `doc_id` is kept.
            #[must_use]
            pub fn with_dedup_by_doc_id(mut self, dedup: bool) -> Self {
                self.dedup_by_doc_id = dedup;
                self
            }

            pub(super) fn post_filter(&self) -> PostFilter {
                PostFilter {
                    score_threshold: self.score_threshold,
                    threshold_on_raw: self.threshold_on_raw,
                    dedup_by_doc_id: self.dedup_by_doc_id,
                }
            }
        }
    )*};
}
post_filter_options!(SearchOptions, MmrSearchOptions);

impl HybridSearchOptions {
    /// Set the cap on the scan's threads (see [`SearchOptions::threads`]).
    #[must_use]
    pub fn with_threads(mut self, threads: crate::Threads) -> Self {
        self.threads = threads;
        self
    }

    /// Set the dense and sparse weights of the ranking key.
    #[must_use]
    pub fn with_weights(mut self, w_dense: u32, w_sparse: u32) -> Self {
        self.w_dense = w_dense;
        self.w_sparse = w_sparse;
        self
    }
}

/// Options for [`VerifiedStore::search_mmr`]: [`MmrSearchOptions::default`] plus the `with_*`
/// setters, or assignment to the fields.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MmrSearchOptions {
    /// Number of hits the re-rank picks (default `10`).
    pub k: usize,
    /// Number of nearest candidates to re-rank (default `20`); a value below `k` counts as `k`.
    pub fetch_k: usize,
    /// Weight of relevance against redundancy, in `[0, 1]` (default `0.5`): `1` ranks by
    /// relevance alone.
    pub lambda_mult: f32,
    /// Payload filter on the candidates.
    pub filter: Option<FilterExpr>,
    /// Restrict the candidates to these record IDs.
    pub allowed_ids: Option<Vec<RecordId>>,
    /// Restrict the candidates to records of these document IDs.
    pub allowed_doc_ids: Option<Vec<String>>,
    /// Re-rank only candidates that reach this, as [`SearchOptions::score_threshold`].
    pub score_threshold: Option<f64>,
    /// As [`SearchOptions::threshold_on_raw`].
    pub threshold_on_raw: bool,
    /// Re-rank only the nearest candidate of each `doc_id`, as [`SearchOptions::dedup_by_doc_id`].
    pub dedup_by_doc_id: bool,
    /// Cap on the threads this query's scan may use, as [`SearchOptions::threads`].
    pub threads: crate::Threads,
    /// Read each hit's payload (default `true`), as [`SearchOptions::with_payload`].
    pub with_payload: bool,
}

impl Default for MmrSearchOptions {
    fn default() -> Self {
        Self {
            k: 10,
            fetch_k: 20,
            lambda_mult: 0.5,
            filter: None,
            allowed_ids: None,
            allowed_doc_ids: None,
            score_threshold: None,
            threshold_on_raw: false,
            dedup_by_doc_id: false,
            threads: None,
            with_payload: true,
        }
    }
}

impl MmrSearchOptions {
    /// Set the number of nearest candidates to re-rank.
    #[must_use]
    pub fn with_fetch_k(mut self, fetch_k: usize) -> Self {
        self.fetch_k = fetch_k;
        self
    }

    /// Set the weight of relevance against redundancy.
    #[must_use]
    pub fn with_lambda_mult(mut self, lambda_mult: f32) -> Self {
        self.lambda_mult = lambda_mult;
        self
    }
}

/// Options for [`VerifiedStore::search_sparse`]: [`SparseSearchOptions::default`] plus the
/// `with_*` setters, or assignment to the fields.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SparseSearchOptions {
    /// Number of hits; fewer come back when fewer records score `> 0`.
    pub k: usize,
    /// Payload filter on the candidates.
    pub filter: Option<FilterExpr>,
    /// Restrict the candidates to these record IDs.
    pub allowed_ids: Option<Vec<RecordId>>,
    /// Restrict the candidates to records of these document IDs.
    pub allowed_doc_ids: Option<Vec<String>>,
    /// What happens to the candidates tied with the `k`-th score (default [`TiePolicy::Cut`]). The
    /// cap of [`TiePolicy::IncludeUpTo`] must be `> k`.
    pub ties: TiePolicy,
    /// Read each hit's payload (default `true`). `false` skips the reads and leaves
    /// `payload` `None`; ids, scores and [`SparseSearchResult`]'s counts are the same.
    pub with_payload: bool,
}

impl Default for SparseSearchOptions {
    fn default() -> Self {
        Self {
            k: 10,
            filter: None,
            allowed_ids: None,
            allowed_doc_ids: None,
            ties: TiePolicy::Cut,
            with_payload: true,
        }
    }
}

/// Options for [`VerifiedStore::search_hybrid`]: [`HybridSearchOptions::default`] plus the
/// `with_*` setters, or assignment to the fields.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HybridSearchOptions {
    /// Number of hits.
    pub k: usize,
    /// Payload filter on the candidates.
    pub filter: Option<FilterExpr>,
    /// Restrict the candidates to these record IDs.
    pub allowed_ids: Option<Vec<RecordId>>,
    /// Restrict the candidates to records of these document IDs.
    pub allowed_doc_ids: Option<Vec<String>>,
    /// Weight of the exact dense cosine in the ranking key (default `1`).
    pub w_dense: u32,
    /// Weight of the exact sparse score in the ranking key (default `1`).
    pub w_sparse: u32,
    /// Cap on the threads this query's scan may use, as [`SearchOptions::threads`].
    pub threads: crate::Threads,
    /// What happens to the candidates tied with the `k`-th exact key (default [`TiePolicy::Cut`]). The
    /// cap of [`TiePolicy::IncludeUpTo`] must be `> k`.
    pub ties: TiePolicy,
    /// Read each hit's payload (default `true`). `false` skips the reads and leaves
    /// `payload` `None`; ids, scores and certificate are the same.
    pub with_payload: bool,
}

impl Default for HybridSearchOptions {
    fn default() -> Self {
        Self {
            k: 10,
            filter: None,
            allowed_ids: None,
            allowed_doc_ids: None,
            w_dense: 1,
            w_sparse: 1,
            threads: None,
            ties: TiePolicy::Cut,
            with_payload: true,
        }
    }
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            k: 10,
            filter: None,
            allowed_ids: None,
            allowed_doc_ids: None,
            score_threshold: None,
            threshold_on_raw: false,
            dedup_by_doc_id: false,
            threads: None,
            ties: TiePolicy::Cut,
            with_payload: true,
        }
    }
}

/// Single ranked hit returned by `VerifiedStore::search*`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StoreSearchHit {
    /// Record id.
    pub id: RecordId,
    /// Document id, if the record has one.
    pub doc_id: Option<String>,
    /// Canonical higher-is-better score (`[0, 1]` for Cosine and L2; raw inner product for Dot):
    /// the exact value rounded down to `f64`. A `score_threshold` of `t` keeps the hit exactly
    /// when `score >= t`.
    pub score: f64,
    /// Raw metric value (`cosine` in `[-1, 1]`, `dot` inner product, or `l2` Euclidean distance `>= 0`):
    /// the exact value rounded to `f64`, down for Cosine and Dot, up for L2. A `score_threshold`
    /// of `t` with `threshold_on_raw` keeps the hit exactly when `raw_score >= t`, on L2 when
    /// `raw_score <= t`.
    pub raw_score: f64,
    /// Payload, a JSON object; `None` when the search ran without `with_payload`.
    pub payload: Option<Payload>,
}

/// One hit of [`VerifiedStore::search_sparse`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SparseSearchHit {
    /// Record id.
    pub id: RecordId,
    /// Document id, if the record has one.
    pub doc_id: Option<String>,
    /// Exact integer score `Σ q_j·w_j` (> 0).
    pub score: u64,
    /// Payload, a JSON object; `None` when the search ran without `with_payload`.
    pub payload: Option<Payload>,
}

/// Response of [`VerifiedStore::search_sparse`]: hits ordered by (score desc, id asc).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SparseSearchResult {
    /// Hits, best first.
    pub hits: Vec<SparseSearchHit>,
    /// Postings read and ties left out.
    pub stats: SparseSearchStats,
}

/// One hit of [`VerifiedStore::search_hybrid`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct HybridSearchHit {
    /// Record id.
    pub id: RecordId,
    /// Document id, if the record has one.
    pub doc_id: Option<String>,
    /// `w_dense·dense_score + w_sparse·sparse_score`: the exact key converted to `f64` with at
    /// most two roundings, not clamped. With weights `(1, 0)` it can differ from `dense_score` in the last bits.
    pub score: f64,
    /// Exact `INT16`-ref cosine `D / S_REF^2`, clamped to `[-1, 1]` and rounded down, as
    /// [`StoreSearchHit::raw_score`].
    pub dense_score: f64,
    /// Exact integer sparse score (`0` without a shared term).
    pub sparse_score: u64,
    /// Payload, a JSON object; `None` when the search ran without `with_payload`.
    pub payload: Option<Payload>,
}

/// Response of [`VerifiedStore::search_hybrid`]: hits ordered by (exact key desc, id asc).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HybridSearchResult {
    /// Hits, best first.
    pub hits: Vec<HybridSearchHit>,
    /// Certificate of the dense scan.
    pub cert: SearchCertificate,
    /// Postings read to score every record's sparse part.
    pub postings_scored: usize,
}

/// Search response from `VerifiedStore`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StoreSearchResult {
    /// Hits ordered by (exact key desc, id asc).
    pub hits: Vec<StoreSearchHit>,
    /// Certificate of the scan.
    pub cert: SearchCertificate,
}

/// Summary information for a collection (`col_info`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CollectionInfo {
    /// Collection name.
    pub name: String,
    /// Live, unexpired records.
    pub count: usize,
    /// Vector dimension; `None` until the first vector fixes it.
    pub dim: Option<usize>,
    /// Similarity metric.
    pub metric: Metric,
    /// Deleted slots not yet compacted away.
    pub tombstones: usize,
    /// The `INT16` exact rows are memory-mapped from disk.
    pub is_mmap: bool,
}

/// Runtime observability metrics and storage footprint summary (`stats()`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StoreStats {
    /// Collection name.
    pub name: String,
    /// Live, unexpired records.
    pub count: usize,
    /// Slots in use: live, tombstoned and expired-unpurged records.
    pub total_slots: usize,
    /// Deleted slots not yet compacted away.
    pub tombstones: usize,
    /// `tombstones / total_slots` (`0` for an empty store).
    pub tombstone_ratio: f64,
    /// Vector dimension; `None` until the first vector fixes it.
    pub dim: Option<usize>,
    /// Similarity metric.
    pub metric: Metric,
    /// Checkpointed Main generation (`0` before the first checkpoint).
    pub gen_id: u64,
    /// Sequence number of the last applied write.
    pub last_seq: u64,
    /// Length of the current WAL file in bytes, header included (`0` without a WAL).
    pub wal_bytes: u64,
    /// Operations in the current WAL file (`0` without a WAL).
    pub wal_ops: usize,
    /// The `INT16` exact rows are memory-mapped from disk.
    pub is_mmap: bool,
    /// Payloads are read from disk files rather than held in RAM.
    pub is_payload_disk_backed: bool,
    /// RAM bytes of the `INT8` codes, block zero-points and steps, and per-row bounds.
    pub quantized_ram_bytes: usize,
    /// Bytes of the `INT16` exact rows (mapped or in RAM).
    pub exact_store_bytes: usize,
    /// Bytes of the payload files on disk (`0` for in-RAM payloads).
    pub payload_disk_bytes: u64,
    /// Payload fields with an index, and each index's type.
    pub indexed_fields: Vec<(String, FieldIndexType)>,
    /// Dense and hybrid searches on this handle (a batch counts each row).
    pub total_queries: u64,
    /// Sum of [`SearchCertificate::total_docs`] over those searches.
    pub total_candidates_scanned: u64,
    /// Sum of [`SearchCertificate::exact_reads_performed`].
    pub total_exact_reads: u64,
    /// Sum of [`SearchCertificate::pruned_count`].
    pub total_pruned: u64,
    /// `total_pruned / total_candidates_scanned` (`0` before any search).
    pub overall_pruning_ratio: f64,
    /// Live records carrying an `expires_at_ms` key.
    pub ttl_records: usize,
    /// Records expired at the store clock's `now` but not yet purged: hidden from every read
    /// and excluded from `count`, but still occupying slots (`count + tombstones +
    /// expired_unpurged == total_slots`).
    pub expired_unpurged: usize,
    /// Compactions, checkpoints and folds that failed without harming the store, each with its
    /// last error, until one of the same kind (or a compaction) succeeds, or for a fold a full
    /// checkpoint. A write that made one due succeeded nonetheless; later writes try again, at
    /// growing intervals. While this is set the WAL or the deleted slots may grow past their
    /// limits.
    pub maintenance_error: Option<String>,
}

/// Outcome of one on-disk check in a [`VerifyReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CheckStatus {
    /// Checked and intact.
    Ok,
    /// Checked and found damaged (checksum, framing, structure or JSON).
    Corrupt,
    /// A file the store needs is absent.
    Missing,
    /// Not checked (nothing persisted yet, or an earlier failure made it impossible).
    Unchecked,
}

/// One file-level result of [`VerifiedStore::verify`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FileCheck {
    /// Path relative to the store directory (e.g. `gen_000002/payloads.bin`).
    pub file: String,
    /// Outcome of the check.
    pub status: CheckStatus,
    /// Human-readable detail: what was checked, or the first errors found.
    pub detail: String,
}

/// Offline integrity report over a store directory (see [`VerifiedStore::verify`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VerifyReport {
    /// Manifest `format_version` (`None` for an unreadable manifest).
    pub format_version: Option<u32>,
    /// Active generation (`None` for an unreadable manifest).
    pub gen_id: Option<u64>,
    /// One entry per checked file, in check order.
    pub checks: Vec<FileCheck>,
    /// Payload frames whose length, CRC32 and JSON were re-checked.
    pub payload_frames_checked: usize,
    /// 64 KiB blocks re-hashed against `checksums.bin`.
    pub blocks_checked: usize,
    /// Intact WAL frames after the checkpoint.
    pub wal_frames: usize,
    /// The WAL ends in a torn frame (a crash artifact; truncated on the next writable open).
    /// Damage to a synced frame reads the same when nothing was written after its sync;
    /// otherwise the WAL's check is [`CheckStatus::Corrupt`] and this is `false`.
    pub wal_torn_tail: bool,
}

impl VerifyReport {
    /// `true` when no check reported [`CheckStatus::Corrupt`] or [`CheckStatus::Missing`].
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.checks
            .iter()
            .all(|c| matches!(c.status, CheckStatus::Ok | CheckStatus::Unchecked))
    }
}

/// Opaque resume point for [`VerifiedStore::scrub`], from [`ScrubProgress::next`].
///
/// To keep one outside Rust, use serde or the conversions to and from `(u64, u64, usize, usize)`.
/// The meaning of the four numbers is not part of the API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubCursor {
    /// Main generation the cursor belongs to; a different Main restarts the scrub.
    pub(super) gen_id: u64,
    /// Delta chunk id the cursor is in, `0` for Main. A chunk merged away between steps
    /// resumes at the start of the first chunk with a larger id (the one it was merged into).
    pub(super) chunk: u64,
    /// Index into the checksummed files of that directory.
    pub(super) file: usize,
    /// Next block of that file.
    pub(super) block: usize,
}

impl From<ScrubCursor> for (u64, u64, usize, usize) {
    fn from(c: ScrubCursor) -> Self {
        (c.gen_id, c.chunk, c.file, c.block)
    }
}

impl From<(u64, u64, usize, usize)> for ScrubCursor {
    fn from((gen_id, chunk, file, block): (u64, u64, usize, usize)) -> Self {
        Self {
            gen_id,
            chunk,
            file,
            block,
        }
    }
}

/// A damaged block or file found by [`VerifiedStore::scrub`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ScrubIssue {
    /// Path relative to the store directory.
    pub file: String,
    /// Damaged block index (`None` when the whole file is unreadable or has the wrong length).
    pub block: Option<usize>,
    /// What failed.
    pub detail: String,
}

/// Result of one budgeted [`VerifiedStore::scrub`] step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ScrubProgress {
    /// Main generation scrubbed (`0` when nothing is checkpointed).
    pub gen_id: u64,
    /// The passed cursor belonged to an older Main, so this step started over.
    pub restarted: bool,
    /// 64 KiB blocks re-hashed in this step.
    pub blocks_checked: usize,
    /// Bytes re-hashed in this step.
    pub bytes_checked: u64,
    /// Damage found in this step.
    pub issues: Vec<ScrubIssue>,
    /// Where to resume; `None` once Main and every chunk have been scrubbed.
    pub next: Option<ScrubCursor>,
}
