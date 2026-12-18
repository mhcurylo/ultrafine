//! Public data types of the store API.

use super::*;

/// Distance/similarity metric supported by `VerifiedStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    Cosine,
    Dot,
    L2,
}

impl Metric {
    /// Parse a metric name (case-insensitive: `"cosine"`, `"dot"`/`"ip"`/`"inner_product"`, `"l2"`/`"euclidean"`).
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cosine" => Ok(Metric::Cosine),
            "dot" | "ip" | "inner_product" => Ok(Metric::Dot),
            "l2" | "euclidean" => Ok(Metric::L2),
            other => Err(UltrafineError::InvalidParameter(format!(
                "unsupported metric '{other}' (expected cosine, dot, or l2)"
            ))),
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Metric::Cosine => "cosine",
            Metric::Dot => "dot",
            Metric::L2 => "l2",
        }
    }
}

/// Input record for `VerifiedStore::upsert` (`f32`).
#[derive(Debug, Clone)]
pub struct UpsertRecord {
    pub id: Option<String>,
    pub doc_id: Option<String>,
    pub vector: Vec<f32>,
    pub payload: Value,
    /// Optional sparse part (integer weights; see [`VerifiedStore::quantize_sparse`]).
    pub sparse: Option<SparseVector>,
}

/// Input record for `VerifiedStore::upsert_f64` (`f64`).
#[derive(Debug, Clone)]
pub struct UpsertRecordF64 {
    pub id: Option<String>,
    pub doc_id: Option<String>,
    pub vector: Vec<f64>,
    pub payload: Value,
    pub sparse: Option<SparseVector>,
}

/// Stored metadata record returned by `get` / `list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredRecord {
    pub id: String,
    pub doc_id: Option<String>,
    pub payload: Value,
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
    pub codes: Vec<i16>,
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

/// Record carrying an [`ExactVector`] for [`VerifiedStore::upsert_exact`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExactRecord {
    pub id: String,
    pub doc_id: Option<String>,
    pub vector: ExactVector,
    pub payload: Value,
    pub sparse: Option<SparseVector>,
}

/// Opaque resume point for [`VerifiedStore::list_page`]: `(layout epoch, next slot)`.
///
/// Valid for the open handle until `compact()` / `clear()` renumbers slots (or the store is
/// reopened); a stale cursor is rejected with `InvalidParameter` instead of silently skipping
/// or repeating records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListCursor {
    pub epoch: u64,
    pub slot: u64,
}

/// One page of [`VerifiedStore::list_page`].
#[derive(Debug, Clone, PartialEq)]
pub struct ListPage {
    pub records: Vec<StoredRecord>,
    /// Parallel to `records` when vectors were requested, else `None`.
    pub vectors: Option<Vec<ExactVector>>,
    /// Parallel to `records` when vectors were requested (each record's sparse part, if any).
    pub sparse: Option<Vec<Option<SparseVector>>>,
    /// `None` once the slot range is exhausted.
    pub next: Option<ListCursor>,
}

/// Search options for `VerifiedStore::search*`.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub k: usize,
    pub filter: Option<FilterExpr>,
    pub allowed_ids: Option<Vec<String>>,
    pub allowed_doc_ids: Option<Vec<String>>,
    pub score_threshold: Option<f64>,
    pub threshold_on_raw: bool,
    pub dedup_by_doc_id: bool,
    /// Cap on the threads this query's scan may use, clamped to the store's [`ThreadBudget`]:
    /// `None` uses the whole budget, `Some(1)` runs inline on the calling thread.
    ///
    /// [`ThreadBudget`]: crate::ThreadBudget
    pub threads: crate::Threads,
    /// Also return the rest of the `k`-th exact key's tie class.
    pub with_ties: bool,
    /// Total hit cap with `with_ties` (must be `> k`); rejected without it.
    pub max_results: Option<usize>,
}

impl SearchOptions {
    /// Parse `with_ties` / `max_results` into a [`TiePolicy`] (the only place it happens).
    ///
    /// # Errors
    /// `InvalidParameter` for `max_results` without `with_ties`, or `max_results <= k`.
    pub fn tie_policy(&self) -> Result<TiePolicy> {
        match (self.with_ties, self.max_results) {
            (false, None) => Ok(TiePolicy::Cut),
            (false, Some(_)) => Err(UltrafineError::InvalidParameter(
                "max_results requires with_ties=true (without ties the cap is k)".to_string(),
            )),
            (true, None) => Ok(TiePolicy::IncludeAll),
            (true, Some(m)) if m > self.k => Ok(TiePolicy::IncludeUpTo(m)),
            (true, Some(m)) => Err(UltrafineError::InvalidParameter(format!(
                "max_results ({m}) must be greater than k ({}) to include any tie",
                self.k
            ))),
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
            with_ties: false,
            max_results: None,
        }
    }
}

/// Single ranked hit returned by `VerifiedStore::search*`.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreSearchHit {
    pub id: String,
    pub doc_id: Option<String>,
    /// Canonical higher-is-better score (`[0, 1]` for Cosine and L2; raw inner product for Dot).
    pub score: f64,
    /// Raw metric value (`cosine` in `[-1, 1]`, `dot` inner product, or `l2` Euclidean distance `>= 0`).
    pub raw_score: f64,
    pub payload: Value,
}

/// One hit of [`VerifiedStore::search_sparse`].
#[derive(Debug, Clone, PartialEq)]
pub struct SparseSearchHit {
    pub id: String,
    pub doc_id: Option<String>,
    /// Exact integer score `Σ q_j·w_j` (> 0).
    pub score: u64,
    pub payload: Value,
}

/// Response of [`VerifiedStore::search_sparse`]: hits ordered by (score desc, id asc).
#[derive(Debug, Clone)]
pub struct SparseSearchResult {
    pub hits: Vec<SparseSearchHit>,
    pub stats: SparseSearchStats,
}

/// One hit of [`VerifiedStore::search_hybrid`].
#[derive(Debug, Clone, PartialEq)]
pub struct HybridSearchHit {
    pub id: String,
    pub doc_id: Option<String>,
    /// `w_dense·dense_score + w_sparse·sparse_score`, a rounding of the exact key.
    pub score: f64,
    /// Exact `INT16`-ref cosine (`D / S_REF^2`).
    pub dense_score: f64,
    /// Exact integer sparse score (`0` without a shared term).
    pub sparse_score: u64,
    pub payload: Value,
}

/// Response of [`VerifiedStore::search_hybrid`]: hits ordered by (exact key desc, id asc).
#[derive(Debug, Clone)]
pub struct HybridSearchResult {
    pub hits: Vec<HybridSearchHit>,
    pub cert: SearchCertificate,
    /// Postings read to score every record's sparse part.
    pub postings_scored: usize,
}

/// Search response from `VerifiedStore`.
#[derive(Debug, Clone)]
pub struct StoreSearchResult {
    pub hits: Vec<StoreSearchHit>,
    pub cert: SearchCertificate,
}

/// Summary information for a collection (`col_info`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectionInfo {
    pub name: String,
    pub count: usize,
    pub dim: Option<usize>,
    pub metric: Metric,
    pub tombstones: usize,
    pub is_mmap: bool,
}

/// Runtime observability metrics and storage footprint summary (`stats()`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoreStats {
    pub name: String,
    pub count: usize,
    pub total_slots: usize,
    pub tombstones: usize,
    pub tombstone_ratio: f64,
    pub dim: Option<usize>,
    pub metric: Metric,
    pub gen_id: u64,
    pub last_seq: u64,
    pub wal_bytes: u64,
    pub wal_ops: usize,
    pub is_mmap: bool,
    pub is_payload_disk_backed: bool,
    pub quantized_ram_bytes: usize,
    pub exact_store_bytes: usize,
    pub payload_disk_bytes: u64,
    pub indexed_fields: Vec<(String, FieldIndexType)>,
    pub total_queries: u64,
    pub total_candidates_scanned: u64,
    pub total_exact_reads: u64,
    pub total_pruned: u64,
    pub overall_pruning_ratio: f64,
    /// Live records carrying an `expires_at_ms` key.
    pub ttl_records: usize,
    /// Records expired at the store clock's `now` but not yet purged: hidden from every read
    /// and excluded from `count`, but still occupying slots (`count + tombstones +
    /// expired_unpurged == total_slots`).
    pub expired_unpurged: usize,
}

/// Outcome of one on-disk check in a [`VerifyReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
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
pub struct FileCheck {
    /// Path relative to the store directory (e.g. `gen_000002/payloads.bin`).
    pub file: String,
    pub status: CheckStatus,
    /// Human-readable detail: what was checked, or the first errors found.
    pub detail: String,
}

/// Offline integrity report over a store directory (see [`VerifiedStore::verify`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyReport {
    /// Manifest `format_version` (`None` for an unreadable manifest).
    pub format_version: Option<u32>,
    /// Active generation (`None` for an unreadable manifest).
    pub gen_id: Option<u64>,
    pub checks: Vec<FileCheck>,
    /// Payload frames whose length, CRC32 and JSON were re-checked.
    pub payload_frames_checked: usize,
    /// 64 KiB blocks re-hashed against `checksums.bin`.
    pub blocks_checked: usize,
    /// Intact WAL frames after the checkpoint.
    pub wal_frames: usize,
    /// The WAL ends in a torn frame (a crash artifact; truncated on the next writable open).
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

/// Resume point for [`VerifiedStore::scrub`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubCursor {
    /// Main generation the cursor belongs to; a different Main restarts the scrub.
    pub gen_id: u64,
    /// Delta chunk id the cursor is in, `0` for Main. A chunk merged away between steps
    /// resumes at the start of the first chunk with a larger id (the one it was merged into).
    pub chunk: u64,
    /// Index into the checksummed files of that directory.
    pub file: usize,
    /// Next block of that file.
    pub block: usize,
}

/// A damaged block or file found by [`VerifiedStore::scrub`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubIssue {
    /// Path relative to the store directory.
    pub file: String,
    /// Damaged block index (`None` when the whole file is unreadable or has the wrong length).
    pub block: Option<usize>,
    pub detail: String,
}

/// Result of one budgeted [`VerifiedStore::scrub`] step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubProgress {
    /// Main generation scrubbed (`0` when nothing is checkpointed).
    pub gen_id: u64,
    /// `false` when the generation has no `checksums.bin` (nothing to scrub).
    pub has_checksums: bool,
    /// The passed cursor belonged to an older Main, so this step started over.
    pub restarted: bool,
    pub blocks_checked: usize,
    pub bytes_checked: u64,
    pub issues: Vec<ScrubIssue>,
    /// Where to resume; `None` once Main and every chunk have been scrubbed.
    pub next: Option<ScrubCursor>,
}
