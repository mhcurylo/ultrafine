//! Query preparation, padding, and per-document scoring.

use super::{VerifiedIndex, ceilsqrt_u64};
use crate::error::{Result, UltrafineError};
use crate::quant::{quantize_f32_to_i16_padded, quantize_f64_to_i16_padded};
use crate::simd::{
    QUADS_PER_BLOCK, SimdTier, TILE_BLOCK_BYTES, TILE_DOCS, score_doc_in_tile_i16,
    score_filtered_tracked_with_tier, score_tiles_tracked_with_tier,
};
use crate::types::BLOCK_SIZE;

/// Precomputed `i8` + `i16` query state for Stage-1 `SDOT` and Stage-1.5 exact-`q_i16` scoring.
pub(crate) struct PreparedQuery {
    pub(crate) q_sums_i16: Vec<i32>,
    pub(crate) q_i8: Vec<i8>,
    pub(crate) q_quads: Vec<i32>,
    pub(crate) q_scales: Vec<i32>,
    pub(crate) qhat_sums: Vec<i32>,
    pub(crate) bias_128: Vec<i32>,
    pub(crate) q_l2: u64,
    pub(crate) q_res_l2: u64,
}

impl VerifiedIndex {
    /// Validate that every `id` in `allowed_ids` is `< self.n_docs` and appears at most once.
    pub(super) fn validate_allowed_ids(&self, allowed_ids: &[usize]) -> Result<()> {
        // Fast path: strictly increasing ids below `n_docs` are in range and duplicate-free (one
        // sequential pass; filters from a bitmap or `np.flatnonzero` are sorted). The bitmap
        // check below costs ~1.7 ms at m = 1M.
        if allowed_ids.windows(2).all(|w| w[0] < w[1])
            && allowed_ids.last().is_none_or(|&last| last < self.n_docs)
        {
            return Ok(());
        }
        let words = self.n_docs.div_ceil(64);
        let mut seen = vec![0u64; words];
        for &id in allowed_ids {
            if id >= self.n_docs {
                return Err(UltrafineError::OutOfBoundsId {
                    id,
                    n_docs: self.n_docs,
                });
            }
            let word = id >> 6;
            let bit = 1u64 << (id & 63);
            if (seen[word] & bit) != 0 {
                return Err(UltrafineError::DuplicateAllowedId { id });
            }
            seen[word] |= bit;
        }
        Ok(())
    }

    pub(super) fn pad_i16_query(&self, q_i16: &[i16]) -> Result<Vec<i16>> {
        if q_i16.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: q_i16.len(),
            });
        }
        let mut padded = vec![0i16; self.padded_dim];
        padded[..self.logical_dim].copy_from_slice(q_i16);
        Ok(padded)
    }

    pub(super) fn pad_f32_query(&self, query_f32: &[f32]) -> Result<Vec<i16>> {
        if query_f32.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: query_f32.len(),
            });
        }
        let mut q_i16 = vec![0i16; self.padded_dim];
        quantize_f32_to_i16_padded(query_f32, &mut q_i16)?;
        Ok(q_i16)
    }

    pub(super) fn pad_f64_query(&self, query_f64: &[f64]) -> Result<Vec<i16>> {
        if query_f64.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: query_f64.len(),
            });
        }
        let mut q_i16 = vec![0i16; self.padded_dim];
        quantize_f64_to_i16_padded(query_f64, &mut q_i16)?;
        Ok(q_i16)
    }

    /// Compute the exact-`q_i16` `(val, err)` tracked score for `doc_idx` in `UFV3` tiles.
    #[inline]
    pub(crate) fn score_doc_i16_tracked(
        &self,
        doc_idx: usize,
        q_padded: &[i16],
        prepared: &PreparedQuery,
    ) -> (i64, u64) {
        let tile = doc_idx / TILE_DOCS;
        let lane = doc_idx % TILE_DOCS;
        let code_stride = self.n_blocks * TILE_BLOCK_BYTES;
        let meta_stride = self.n_blocks * TILE_DOCS;
        let tc = &self.tile_codes[tile * code_stride..(tile + 1) * code_stride];
        let tz = &self.tile_zps[tile * meta_stride..(tile + 1) * meta_stride];
        let ts = &self.tile_steps[tile * meta_stride..(tile + 1) * meta_stride];
        let val = score_doc_in_tile_i16(
            self.n_blocks,
            tc,
            tz,
            ts,
            lane,
            q_padded,
            &prepared.q_sums_i16,
        );
        let err = prepared.q_l2 * (self.r_l2[doc_idx] as u64);
        (val, err)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn score_candidates_into(
        &self,
        tier: SimdTier,
        prepared: &PreparedQuery,
        allowed_ids: Option<&[usize]>,
        base: usize,
        count: usize,
        out: &mut [(i64, u64)],
    ) {
        match allowed_ids {
            None => {
                debug_assert!(base.is_multiple_of(TILE_DOCS));
                let start_tile = base / TILE_DOCS;
                let n_tiles = count.div_ceil(TILE_DOCS);
                score_tiles_tracked_with_tier(
                    tier,
                    start_tile,
                    n_tiles,
                    count,
                    self.n_blocks,
                    &self.tile_codes,
                    &self.tile_zps,
                    &self.tile_steps,
                    &self.r_l2,
                    &self.d_hat_l2,
                    &prepared.q_i8,
                    &prepared.q_quads,
                    &prepared.q_scales,
                    &prepared.qhat_sums,
                    &prepared.bias_128,
                    prepared.q_l2,
                    prepared.q_res_l2,
                    out,
                );
            }
            Some(ids) => {
                score_filtered_tracked_with_tier(
                    tier,
                    ids,
                    base,
                    count,
                    self.n_blocks,
                    &self.tile_codes,
                    &self.tile_zps,
                    &self.tile_steps,
                    &self.r_l2,
                    &self.d_hat_l2,
                    &prepared.q_i8,
                    &prepared.q_quads,
                    &prepared.q_scales,
                    &prepared.qhat_sums,
                    &prepared.bias_128,
                    prepared.q_l2,
                    prepared.q_res_l2,
                    out,
                );
            }
        }
    }

    /// Compute all Stage-1 `(val, err)` scores for an exact `i16` query (used for Lean differential tests).
    ///
    /// # Errors
    /// As [`Self::search_i16`].
    pub fn tracked_scores_i16(&self, q_i16: &[i16]) -> Result<Vec<(i64, u64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        let prepared = self.prepare_query(&q_padded);
        let mut out = vec![(0i64, 0u64); self.n_docs];
        self.score_candidates_into(
            SimdTier::detect(),
            &prepared,
            None,
            0,
            self.n_docs,
            &mut out,
        );
        Ok(out)
    }

    /// Compute Stage-1 `(val, err)` scores strictly on `allowed_ids` (used for Lean differential tests).
    ///
    /// # Errors
    /// As [`Self::search_filtered_i16`].
    pub fn tracked_scores_filtered_i16(
        &self,
        q_i16: &[i16],
        allowed_ids: &[usize],
    ) -> Result<Vec<(i64, u64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        self.validate_allowed_ids(allowed_ids)?;
        let prepared = self.prepare_query(&q_padded);
        let mut out = vec![(0i64, 0u64); allowed_ids.len()];
        self.score_candidates_into(
            SimdTier::detect(),
            &prepared,
            Some(allowed_ids),
            0,
            allowed_ids.len(),
            &mut out,
        );
        Ok(out)
    }

    #[inline]
    pub(crate) fn prepare_query(&self, q_padded: &[i16]) -> PreparedQuery {
        let mut q_sums_i16 = vec![0i32; self.n_blocks];
        let mut q_i8 = vec![0i8; self.padded_dim];
        let mut q_quads = Vec::with_capacity(self.n_blocks * QUADS_PER_BLOCK);
        let mut q_scales = vec![1i32; self.n_blocks];
        let mut qhat_sums = vec![0i32; self.n_blocks];
        let mut bias_128 = vec![0i32; self.n_blocks];
        let mut q_sq: u64 = 0;
        let mut q_res_sq: u64 = 0;

        for b in 0..self.n_blocks {
            let off = b * BLOCK_SIZE;
            let q_blk = &q_padded[off..off + BLOCK_SIZE];
            let mut s_i16: i32 = 0;
            let mut max_abs: i32 = 0;
            for &v in q_blk {
                let vi = v as i32;
                s_i16 += vi;
                let vl = vi as i64;
                q_sq += (vl * vl) as u64;
                let a = vi.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            q_sums_i16[b] = s_i16;

            let q_scale = ((max_abs + 126) / 127).max(1);
            let half = q_scale / 2;
            q_scales[b] = q_scale;

            let mut qs_sum: i32 = 0;
            let qi8_blk = &mut q_i8[off..off + BLOCK_SIZE];
            for (dst, &v) in qi8_blk.iter_mut().zip(q_blk.iter()) {
                let x = v as i32;
                let qs = if x >= 0 {
                    (x + half) / q_scale
                } else {
                    -((-x + half) / q_scale)
                };
                debug_assert!((-127..=127).contains(&qs));
                *dst = qs as i8;
                qs_sum += qs;
                let r = (x - qs * q_scale) as i64;
                q_res_sq += (r * r) as u64;
            }
            qhat_sums[b] = q_scale * qs_sum;
            bias_128[b] = 128 * qs_sum;

            for g in 0..QUADS_PER_BLOCK {
                let g_off = g * 4;
                let bytes = [
                    qi8_blk[g_off] as u8,
                    qi8_blk[g_off + 1] as u8,
                    qi8_blk[g_off + 2] as u8,
                    qi8_blk[g_off + 3] as u8,
                ];
                q_quads.push(i32::from_ne_bytes(bytes));
            }
        }

        PreparedQuery {
            q_sums_i16,
            q_i8,
            q_quads,
            q_scales,
            qhat_sums,
            bias_128,
            q_l2: ceilsqrt_u64(q_sq),
            q_res_l2: ceilsqrt_u64(q_res_sq),
        }
    }

    pub(super) fn pad_f32_batch(&self, queries: &[f32]) -> Result<Vec<Vec<i16>>> {
        if self.logical_dim == 0 || !queries.len().is_multiple_of(self.logical_dim) {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: queries.len(),
            });
        }
        queries
            .chunks_exact(self.logical_dim)
            .map(|q| self.pad_f32_query(q))
            .collect()
    }
}
