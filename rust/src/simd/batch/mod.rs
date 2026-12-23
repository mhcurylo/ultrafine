//! Multi-query batch scoring: query packing and the tier dispatcher.

use crate::simd::QUADS_PER_BLOCK;
use crate::simd::SimdTier;
use crate::simd::TILE_BLOCK_BYTES;
use crate::simd::TILE_DOCS;
use crate::simd::TierKind;
#[cfg(target_arch = "x86_64")]
use crate::simd::avx512;
#[cfg(target_arch = "x86_64")]
use crate::simd::batch::avx2::pack_batch_avx2;
#[cfg(target_arch = "x86_64")]
use crate::simd::batch::avx2::score_tiles_batch_avx2;
#[cfg(target_arch = "aarch64")]
use crate::simd::batch::neon::pack_batch_neon_i8mm;
#[cfg(target_arch = "aarch64")]
use crate::simd::batch::neon::score_tiles_batch_neon_dotprod;
#[cfg(target_arch = "aarch64")]
use crate::simd::batch::neon::score_tiles_batch_neon_i8mm;
use crate::simd::score_tiles_tracked_with_tier;

#[cfg(target_arch = "x86_64")]
pub(in crate::simd) mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;

/// Maximum number of queries scored together per pass over a doc tile (register budget of the
/// NEON micro-kernels: per 4-doc sub-stripe, 1 `i32x4` or 2 `i64x2` accumulators per query + 8 code
/// registers).
pub const MAX_BATCH_Q: usize = 8;

/// Smallest group the SMMLA kernel scores; smaller ones go to SDOT. On Apple cores SDOT is faster
/// at `Q = 2` and `Q = 3`, where an odd group also pairs its last query with itself.
#[cfg(target_arch = "aarch64")]
pub(super) const I8MM_MIN_Q: usize = if cfg!(target_vendor = "apple") { 4 } else { 2 };

/// Queries per register-resident group inside the NEON micro-kernel.
#[cfg(target_arch = "aarch64")]
pub(super) const BATCH_GROUP_Q: usize = 4;

/// Borrowed per-query Stage-1 inputs for [`score_tiles_batch_tracked_with_tier`] (the same slices
/// the single-query kernels take).
#[derive(Clone, Copy)]
pub struct BatchQuery<'a> {
    pub q_i8: &'a [i8],
    pub q_quads: &'a [i32],
    pub q_scales: &'a [i32],
    pub qhat_sums: &'a [i32],
    pub bias_128: &'a [i32],
    pub q_l2: u64,
    pub q_res_l2: u64,
}

/// Integer width in which a batch kernel may accumulate `v = <q_hat, d_hat>` over the blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpilogueWidth {
    /// Modulo `2^32`, sign-extended at the end. Partial sums may wrap; the score is exact iff
    /// `-2^31 <= v < 2^31` (Lean `wrap32_exact`, `Guard/Wrap.lean`).
    I32,
    /// Exact for every input. Kernels without an `i32` form use it at either width.
    I64,
}

impl EpilogueWidth {
    /// The narrowest width that is exact for one query against docs with `||d_hat|| <=
    /// max_d_hat_l2`. By Cauchy-Schwarz and `||q_hat|| <= ||q|| + ||q - q_hat||`,
    /// `|v| <= (q_l2 + q_res_l2) * max_d_hat_l2` (Lean `score_natAbs_le`); no row or query has
    /// to be a unit vector.
    #[inline]
    #[must_use]
    pub const fn for_query(q_l2: u64, q_res_l2: u64, max_d_hat_l2: u32) -> Self {
        if (q_l2 as u128 + q_res_l2 as u128) * (max_d_hat_l2 as u128) < 1 << 31 {
            Self::I32
        } else {
            Self::I64
        }
    }

    /// The narrowest width that is exact for every query in `queries` against docs with
    /// `||d_hat|| <= max_d_hat_l2`.
    #[must_use]
    pub fn for_norms(queries: &[BatchQuery<'_>], max_d_hat_l2: u32) -> Self {
        let fits = queries
            .iter()
            .all(|q| Self::for_query(q.q_l2, q.q_res_l2, max_d_hat_l2) == Self::I32);
        if fits { Self::I32 } else { Self::I64 }
    }
}

/// Pre-packed query broadcast/pair tables for scoring multiple tile ranges with
/// [`BatchQueryPack::score_tiles_tracked`] without re-packing or allocating per tile range.
pub struct BatchQueryPack<'a> {
    tier: SimdTier,
    n_blocks: usize,
    queries: &'a [BatchQuery<'a>],
    #[cfg(target_arch = "aarch64")]
    width: EpilogueWidth,
    #[cfg(target_arch = "aarch64")]
    i8mm_tbl: Vec<i8>,
    #[cfg(target_arch = "x86_64")]
    avx512_tbl: Option<avx512::Avx512BatchTable>,
    #[cfg(target_arch = "x86_64")]
    avx2_tbl: Vec<core::arch::x86_64::__m256i>,
}

impl<'a> BatchQueryPack<'a> {
    /// Pack up to [`MAX_BATCH_Q`] queries once for repeated [`Self::score_tiles_tracked`] calls.
    /// With [`EpilogueWidth::I32`], scores outside `[-2^31, 2^31)` may come out modulo `2^32`.
    #[must_use]
    pub fn new(
        tier: SimdTier,
        width: EpilogueWidth,
        n_blocks: usize,
        queries: &'a [BatchQuery<'a>],
    ) -> Self {
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let _ = width;
        assert!(queries.len() <= MAX_BATCH_Q);
        for q in queries {
            assert_eq!(q.q_i8.len(), n_blocks * 32);
            assert_eq!(q.q_quads.len(), n_blocks * QUADS_PER_BLOCK);
            assert_eq!(q.q_scales.len(), n_blocks);
            assert_eq!(q.qhat_sums.len(), n_blocks);
            assert_eq!(q.bias_128.len(), n_blocks);
        }
        #[cfg(target_arch = "aarch64")]
        let i8mm_tbl = if tier.kind() == TierKind::NeonI8mm && queries.len() >= I8MM_MIN_Q {
            pack_batch_neon_i8mm(n_blocks, queries)
        } else {
            Vec::new()
        };
        #[cfg(target_arch = "x86_64")]
        let avx512_tbl = if queries.len() > 1 {
            avx512::try_pack_batch_avx512vnni(tier, width, n_blocks, queries)
        } else {
            None
        };
        #[cfg(target_arch = "x86_64")]
        let avx2_tbl = if queries.len() > 1
            && avx512_tbl.is_none()
            && matches!(
                tier.kind(),
                TierKind::Avx512Vnni | TierKind::Avx512 | TierKind::Avx2
            ) {
            // SAFETY: `SimdTier` with an x86 SIMD kind is only minted when AVX2 is present.
            unsafe { pack_batch_avx2(n_blocks, queries) }
        } else {
            Vec::new()
        };
        Self {
            tier,
            n_blocks,
            queries,
            #[cfg(target_arch = "aarch64")]
            width,
            #[cfg(target_arch = "aarch64")]
            i8mm_tbl,
            #[cfg(target_arch = "x86_64")]
            avx512_tbl,
            #[cfg(target_arch = "x86_64")]
            avx2_tbl,
        }
    }

    /// Number of queries in this packed group (`0..=MAX_BATCH_Q`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.queries.len()
    }

    /// Returns `true` when this group contains no queries.
    #[inline]
    #[must_use]
    #[cfg(feature = "__internals")]
    pub const fn is_empty(&self) -> bool {
        self.queries.is_empty()
    }

    /// Score full-corpus tiles `[start_tile .. start_tile + n_tiles)` for all queries in `self`
    /// with zero heap allocations. `outs[i]` receives query `i`'s `(val, err)` pairs, bit-identical
    /// to [`score_tiles_tracked_with_tier`] whenever the pack's [`EpilogueWidth`] is exact.
    #[allow(clippy::too_many_arguments)]
    pub fn score_tiles_tracked(
        &self,
        start_tile: usize,
        n_tiles: usize,
        valid_docs: usize,
        tile_codes: &[i8],
        tile_zps: &[i16],
        tile_steps: &[u16],
        r_l2: &[u32],
        d_hat_l2: &[u32],
        outs: &mut [&mut [(i64, u64)]],
    ) {
        assert_eq!(self.queries.len(), outs.len());
        assert!(valid_docs <= n_tiles * TILE_DOCS);
        let tile_code_stride = self.n_blocks * TILE_BLOCK_BYTES;
        let tile_meta_stride = self.n_blocks * TILE_DOCS;
        assert!((start_tile + n_tiles) * tile_code_stride <= tile_codes.len());
        assert!((start_tile + n_tiles) * tile_meta_stride <= tile_zps.len());
        assert!((start_tile + n_tiles) * tile_meta_stride <= tile_steps.len());
        assert!(start_tile * TILE_DOCS + valid_docs <= r_l2.len().min(d_hat_l2.len()));
        for o in outs.iter() {
            assert_eq!(o.len(), valid_docs);
        }
        if valid_docs == 0 || self.queries.is_empty() {
            return;
        }

        #[cfg(target_arch = "aarch64")]
        if self.tier.kind() == TierKind::NeonI8mm && self.queries.len() >= I8MM_MIN_Q {
            let kernel = match self.width {
                EpilogueWidth::I32 => score_tiles_batch_neon_i8mm::<true>,
                EpilogueWidth::I64 => score_tiles_batch_neon_i8mm::<false>,
            };
            // SAFETY: `NeonI8mm` is only minted when dotprod + i8mm are detected; `i8mm_tbl` was
            // packed for `self.n_blocks` and `self.queries`, and slice bounds are asserted above.
            unsafe {
                kernel(
                    start_tile,
                    n_tiles,
                    valid_docs,
                    self.n_blocks,
                    tile_codes,
                    tile_zps,
                    tile_steps,
                    r_l2,
                    d_hat_l2,
                    self.queries,
                    &self.i8mm_tbl,
                    outs,
                );
            }
            return;
        }

        #[cfg(target_arch = "aarch64")]
        if self.tier.has_dotprod() && self.queries.len() > 1 {
            // SAFETY: `NeonDotprod` / `NeonI8mm` is only minted when dotprod is detected; slice
            // bounds are asserted above.
            unsafe {
                score_tiles_batch_neon_dotprod(
                    start_tile,
                    n_tiles,
                    valid_docs,
                    self.n_blocks,
                    tile_codes,
                    tile_zps,
                    tile_steps,
                    r_l2,
                    d_hat_l2,
                    self.queries,
                    outs,
                );
            }
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if self.queries.len() > 1 {
            if avx512::try_score_tiles_batch_avx512vnni(
                self.avx512_tbl.as_ref(),
                start_tile,
                n_tiles,
                valid_docs,
                self.n_blocks,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                self.queries,
                outs,
            ) {
                return;
            }
            if matches!(
                self.tier.kind(),
                TierKind::Avx512Vnni | TierKind::Avx512 | TierKind::Avx2
            ) {
                // SAFETY: x86 SIMD tiers are only minted when AVX2 is present; `avx2_tbl` was
                // packed for `self.n_blocks` and `self.queries`, and slice bounds are asserted.
                unsafe {
                    score_tiles_batch_avx2(
                        start_tile,
                        n_tiles,
                        valid_docs,
                        self.n_blocks,
                        tile_codes,
                        tile_zps,
                        tile_steps,
                        r_l2,
                        d_hat_l2,
                        self.queries,
                        &self.avx2_tbl,
                        outs,
                    );
                }
                return;
            }
        }

        // One query (the single-query kernel is faster there) or the scalar tier: one pass per
        // query (identical results, no bandwidth sharing).
        for (q, o) in self.queries.iter().zip(outs.iter_mut()) {
            score_tiles_tracked_with_tier(
                self.tier,
                start_tile,
                n_tiles,
                valid_docs,
                self.n_blocks,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q.q_i8,
                q.q_quads,
                q.q_scales,
                q.qhat_sums,
                q.bias_128,
                q.q_l2,
                q.q_res_l2,
                o,
            );
        }
    }
}

/// Score full-corpus tiles `[start_tile .. start_tile + n_tiles)` for up to [`MAX_BATCH_Q`] queries
/// in one pass over the codes. `outs[i]` receives query `i`'s `(val, err)` pairs and is
/// bit-identical to [`score_tiles_tracked_with_tier`] for that query alone whenever `width` is
/// exact for the inputs.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "__internals")]
pub fn score_tiles_batch_tracked_with_tier(
    tier: SimdTier,
    width: EpilogueWidth,
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    queries: &[BatchQuery<'_>],
    outs: &mut [&mut [(i64, u64)]],
) {
    BatchQueryPack::new(tier, width, n_blocks, queries).score_tiles_tracked(
        start_tile, n_tiles, valid_docs, tile_codes, tile_zps, tile_steps, r_l2, d_hat_l2, outs,
    );
}
