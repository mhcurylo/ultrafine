//! Verified index, `mmap` exact-fallback store and Top-k engine.

use crate::error::{Result, UltrafineError};
use std::sync::OnceLock;
use std::time::Instant;

mod api;
mod build;
mod certify;
mod compact;
mod exact;
mod finish;
mod metric;
mod mmr;
mod query;
mod scan;
mod segments;
mod ufv;

use crate::types::BLOCK_SIZE;

pub(crate) use build::BULK_PAR_MIN_DOCS;
pub use build::VerifiedIndexBuilder;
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
#[cfg(feature = "__internals")]
pub use metric::lean_bridge;
pub use metric::u_sq_bound;
pub(crate) use metric::{DocRec, HybridMapSpec, Identity, IntMapSpec, MapSpec};
pub(crate) use mmr::mmr_select;
#[cfg(feature = "__internals")]
pub use scan::{SCAN_FILTERED_INLINE, SCAN_PAR_MIN_DOCS_OVERRIDE};
pub(crate) use scan::{SCAN_PAR_MIN_DOCS, ScanMask};
#[cfg(feature = "__internals")]
pub use segments::search_segments_f32;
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

/// Wall time per search pass, from [`VerifiedIndex::search_f32_timed`] (nanoseconds).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PassTimings {
    /// Query padding/quantization and per-query precomputation.
    pub prepare_ns: u64,
    /// Pass 1: the streaming quantized scan over all candidates (in-RAM codes).
    pub scan_ns: u64,
    /// Stage 1.5: in-RAM exact-query refinement of survivors (0 when it does not trigger).
    pub refine_ns: u64,
    /// Pass 2: exact `INT16` reads of boundary and winner rows.
    pub exact_ns: u64,
    /// End to end, including result assembly.
    pub total_ns: u64,
}

fn elapsed_ns(t0: Instant) -> u64 {
    t0.elapsed().as_nanos() as u64
}

/// Search output: exact Top-k indices, exact (or lower-bound) scores, and the [`SearchCertificate`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SearchResult {
    /// Document indices of the hits, best first.
    pub indices: Vec<usize>,
    /// Exact `INT16`-ref cosine scores (`dot_i64 / S_REF^2`), best first.
    pub scores: Vec<f32>,
    /// Exact integer dot products, parallel to `indices`.
    pub raw_scores_i64: Vec<i64>,
    /// How the top-`k` set was decided.
    pub cert: SearchCertificate,
}

/// `INT8-block32-asym` vertical micro-block (`UFV3`) vector index with two-sided `L2` bounds,
/// addressed by row slot. Top-k is exact relative to `INT16` brute force, ordered by
/// (score desc, slot asc). The `f32` / `f64` constructors store unit codes and discard each
/// row's norm, so scores are cosine; [`Self::from_i16_in_memory`] scores the given codes' raw dot
/// product. [`crate::VerifiedStore`] adds `Dot` / `L2`, record ids, payloads and a WAL. A clone
/// copies the in-RAM codes and shares the exact-row mapping.
#[derive(Clone)]
pub struct VerifiedIndex {
    logical_dim: usize,
    padded_dim: usize,
    n_blocks: usize,
    n_docs: usize,
    n_tiles: usize,
    /// Vertically packed shifted `i8` codes (`c_u8 ^ 0x80`), `[n_tiles * n_blocks * 512]`.
    tile_codes: Vec<i8>,
    /// Vertically packed block zero-points `[n_tiles * n_blocks * TILE_DOCS]`.
    tile_zps: Vec<i16>,
    /// Vertically packed block steps `[n_tiles * n_blocks * TILE_DOCS]` (`>= 1`; padding lanes `1`).
    tile_steps: Vec<u16>,
    /// Whole-vector integer L2 residual norm `ceilsqrt(||d_ref - d_hat||_2^2)` per doc `[n_docs]`.
    r_l2: Vec<u32>,
    /// Whole-vector integer L2 norm `ceilsqrt(||d_hat||_2^2)` per doc `[n_docs]`.
    d_hat_l2: Vec<u32>,
    /// Exact squared norm `||u_d||_2^2` of the reference `i16` row per doc `[n_docs]` (the
    /// integer Dot / L2 map needs it; persisted so an mmap open never scans
    /// `exact_i16.bin`).
    u_sq: Vec<u64>,
    /// `(max r_l2, max d_hat_l2)` over all docs: bounds every Stage-1 error term, so the
    /// integer Dot / L2 map can size its per-query shift soundly. Computed on first use.
    max_rd: OnceLock<(u32, u32)>,
    /// Row-major copy of each doc's zero points and steps, built by the first filtered scan.
    row_meta: OnceLock<Vec<i16>>,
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

    /// Resident RAM bytes used by the compressed quantized index (`tile_codes + tile_zps + tile_steps + r_l2 + d_hat_l2 + u_sq`).
    #[must_use]
    pub fn quantized_ram_bytes(&self) -> usize {
        self.tile_codes.len()
            + self.tile_zps.len() * 2
            + self.tile_steps.len() * 2
            + self.r_l2.len() * 4
            + self.d_hat_l2.len() * 4
            + self.u_sq.len() * 8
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

    /// Zero points then steps (as `i16` bits) of every doc, `2 * n_blocks` values per doc.
    pub(crate) fn row_meta(&self) -> &[i16] {
        self.row_meta.get_or_init(|| {
            let (nb, ms) = (self.n_blocks, self.n_blocks * crate::simd::TILE_DOCS);
            let mut out = build::huge_vec(self.n_docs * 2 * nb, 0i16);
            for (d, row) in out.chunks_exact_mut(2 * nb).enumerate() {
                let at = d / crate::simd::TILE_DOCS * ms + d % crate::simd::TILE_DOCS;
                for b in 0..nb {
                    row[b] = self.tile_zps[at + b * crate::simd::TILE_DOCS];
                    row[nb + b] = self.tile_steps[at + b * crate::simd::TILE_DOCS] as i16;
                }
            }
            out
        })
    }

    #[inline]
    /// `(max r_l2, max d_hat_l2)` over all docs (cached; `push` keeps it current).
    pub(crate) fn max_rd(&self) -> (u32, u32) {
        *self.max_rd.get_or_init(|| {
            (
                self.r_l2.iter().copied().max().unwrap_or(0),
                self.d_hat_l2.iter().copied().max().unwrap_or(0),
            )
        })
    }

    /// Exact `||u_d||_2^2` of doc `doc_idx`'s reference `i16` row (persisted, no exact read).
    pub(crate) fn u_sq(&self, doc_idx: usize) -> u64 {
        self.u_sq[doc_idx]
    }

    pub(crate) fn exact_doc_slice<'a>(
        &'a self,
        doc_idx: usize,
        scratch: &'a mut [i16],
    ) -> &'a [i16] {
        self.exact.doc_slice(doc_idx, self.padded_dim, scratch)
    }

    /// Exact `INT16`-ref dot products for a batch of document indices (used for exact rescoring).
    ///
    /// # Errors
    /// As [`Self::search_i16`]; `OutOfBoundsId` for an index `>= len()`.
    pub fn rescore_exact_i16(
        &self,
        q_i16: &[i16],
        doc_indices: &[usize],
    ) -> Result<Vec<(usize, i64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        let mut out = Vec::with_capacity(doc_indices.len());
        for &doc_idx in doc_indices {
            if doc_idx >= self.n_docs {
                return Err(UltrafineError::OutOfBoundsId {
                    id: doc_idx,
                    n_docs: self.n_docs,
                });
            }
            out.push((
                doc_idx,
                self.exact.dot_i16(doc_idx, self.padded_dim, &q_padded),
            ));
        }
        Ok(out)
    }
}
