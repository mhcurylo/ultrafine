//! The dense engine inside a store: quantized rows, exact rows and the top-k search over them.

use crate::disk::checksum::ChecksumTable;
use crate::error::{Result, UltrafineError};
use std::sync::OnceLock;

#[cfg(feature = "__internals")]
mod api;
mod build;
mod certify;
mod compact;
mod exact;
mod finish;
mod metric;
mod mmr;
mod query;
mod rows;
mod scan;
mod segments;
mod ufv;

use crate::types::BLOCK_SIZE;

#[cfg(feature = "__internals")]
pub use api::search_segments_f32;
#[cfg(test)]
pub(crate) use certify::BySlot;
pub use certify::SearchCertificate;
pub(crate) use certify::TieOrder;
#[cfg(feature = "__internals")]
pub use certify::TopKPartition;
#[cfg(feature = "__internals")]
pub use certify::certify_topk_scores;
#[cfg(feature = "__internals")]
pub use certify::partition_with_thresholds;
pub use exact::ExactStore;
pub(crate) use exact::RowCopier;
#[cfg(feature = "__internals")]
pub use metric::lean_bridge;
pub use metric::u_sq_bound;
pub(crate) use metric::{
    BlockBound, DocRec, HybridMapSpec, Identity, IntMapSpec, MapSpec, OffsetScores, SparsePairs,
};
pub(crate) use mmr::mmr_select;
pub(crate) use rows::BULK_PAR_MIN_DOCS;
use rows::QuantRows;
#[cfg(feature = "__internals")]
pub use scan::{
    BATCH_SPLIT_MIN_DOCS_OVERRIDE, BATCH_SPLIT_MIN_WORK_OVERRIDE, CLUSTERED_RULE_OVERRIDE,
    FINISH_PAR_MIN_DOCS_OVERRIDE, SCAN_FILTERED_INLINE, SCAN_PAR_MIN_DOCS_OVERRIDE,
};
pub(crate) use scan::{SCAN_PAR_MIN_DOCS, ScanMask};
pub(crate) use segments::{Segment, search_segments, search_segments_batch};
pub(crate) use ufv::UfvCheck;

/// Maximum supported vector dimension (`1 << 24`).
///
/// Keeps `padded_dim <= u32::MAX` (for `index.ufv`), `u_sq_bound(dim) <= u32::MAX` (for
/// `DocRec::u_sq` and `MapBounds::maps_fit`), and per-row / per-tile byte sizes below
/// `isize::MAX` on 32- and 64-bit platforms.
pub const MAX_DIM: usize = 1 << 24;

/// Compute `padded_dim = logical_dim.checked_next_multiple_of(BLOCK_SIZE)` with validation.
///
/// # Errors
/// `InvalidDim` for `logical_dim == 0` or `logical_dim > MAX_DIM`.
#[inline]
#[must_use = "returns the validated padded dimension"]
pub fn padded_dim_for(logical_dim: usize) -> Result<usize> {
    if logical_dim == 0 || logical_dim > MAX_DIM {
        return Err(UltrafineError::InvalidDim { dim: logical_dim });
    }
    logical_dim
        .checked_next_multiple_of(BLOCK_SIZE)
        .ok_or(UltrafineError::InvalidDim { dim: logical_dim })
}

/// Exact integer ceiling square root: `ceilsqrt_u64(n)` is the smallest `s` with `s * s >= n`.
#[inline]
#[must_use]
pub fn ceilsqrt_u64(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let m = n - 1;
    let s = m.isqrt() + 1;
    debug_assert!((s as u128) * (s as u128) >= n as u128);
    debug_assert!(((s - 1) as u128) * ((s - 1) as u128) < n as u128);
    s
}

/// Search output: exact top-k rows and dot products, and the [`SearchCertificate`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SearchResult {
    /// Document indices of the hits, best first.
    pub indices: Vec<usize>,
    /// Exact integer dot products, parallel to `indices`: `S_REF^2` times the cosine of unit codes.
    pub raw_scores_i64: Vec<i64>,
    /// How the top-`k` set was decided.
    pub cert: SearchCertificate,
}

/// `INT8-block32-asym` vector index (`UFV3` on disk) with two-sided `L2` bounds,
/// addressed by row slot. Top-k is exact relative to `INT16` brute force, ordered by
/// (score desc, slot asc). Scores are dot products of the given codes; [`crate::VerifiedStore`]
/// adds norms (`Dot`, `L2`), record ids, payloads and a WAL. A clone copies the in-RAM codes and
/// shares the exact-row mapping.
#[derive(Clone)]
pub struct VerifiedIndex {
    logical_dim: usize,
    padded_dim: usize,
    n_blocks: usize,
    n_docs: usize,
    /// Quantized rows and their integer norms.
    rows: QuantRows,
    /// `(max r_l2, max d_hat_l2)` over all docs: bounds every Stage-1 error term, so the
    /// integer Dot / L2 map can size its per-query shift soundly. Computed on first use.
    max_rd: OnceLock<(u32, u32)>,
    /// Exact reference `i16` vectors (`mmap`, `mmap+delta`, or in-memory).
    exact: ExactStore,
}

impl VerifiedIndex {
    /// Logical dimension (values per input vector).
    #[must_use]
    pub fn dim(&self) -> usize {
        self.logical_dim
    }

    /// `dim()` rounded up to a multiple of the 32-value block.
    #[must_use]
    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    /// Number of documents.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n_docs
    }

    /// `len() == 0`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n_docs == 0
    }

    /// Resident RAM bytes of the quantized rows: codes, block parameters and integer norms.
    #[must_use]
    pub fn quantized_ram_bytes(&self) -> usize {
        self.rows.ram_bytes()
    }

    /// Size of the exact `i16` fallback store (on disk if `mmap`, in RAM if `Memory`).
    #[must_use]
    pub fn exact_store_bytes(&self) -> usize {
        self.exact.byte_len()
    }

    /// Whether the exact `i16` rows are read from a memory-mapped file.
    #[must_use]
    pub fn is_mmap_backed(&self) -> bool {
        self.exact.is_mmap()
    }

    #[inline]
    /// `(max r_l2, max d_hat_l2)` over all docs (cached; `push` keeps it current).
    pub(crate) fn max_rd(&self) -> (u32, u32) {
        *self.max_rd.get_or_init(|| {
            (
                self.rows.r_l2.iter().copied().max().unwrap_or(0),
                self.rows.d_hat_l2.iter().copied().max().unwrap_or(0),
            )
        })
    }

    /// Exact `||u_d||_2^2` of doc `doc_idx`'s reference `i16` row (persisted, no exact read).
    pub(crate) fn u_sq(&self, doc_idx: usize) -> u64 {
        self.rows.u_sq[doc_idx]
    }

    /// Record the CRC32s of the mapped exact rows, for the copies made from them later. Pre: this
    /// process wrote the segment that `table` covers and this index maps.
    ///
    /// # Errors
    /// `CorruptIndex` when `table` does not describe the mapped file.
    pub(crate) fn record_exact_blocks(&self, table: &ChecksumTable) -> Result<()> {
        self.exact.record_blocks(table)
    }

    /// Compare every block of the mapped exact rows with its recorded CRC32.
    ///
    /// # Errors
    /// `CorruptIndex` naming the first block that differs.
    pub(crate) fn check_exact_blocks(&self) -> Result<()> {
        self.exact.check_blocks()
    }

    /// Reads exact rows to write them elsewhere.
    pub(crate) fn row_copier(&self) -> RowCopier<'_> {
        RowCopier::new(&self.exact, self.padded_dim)
    }

    pub(crate) fn exact_doc_slice<'a>(
        &'a self,
        doc_idx: usize,
        scratch: &'a mut [i16],
    ) -> &'a [i16] {
        self.exact.doc_slice(doc_idx, self.padded_dim, scratch)
    }
}
