//! Query preparation, padding, and per-document scoring.

use super::{VerifiedIndex, ceilsqrt_u64};
use crate::error::{Result, UltrafineError};
use crate::quant::FloatElem;
use crate::simd::{
    EpilogueWidth, QUADS_PER_BLOCK, SimdTier, TILE_BLOCK_BYTES, TILE_DOCS, score_doc_in_tile_i16,
    score_filtered_tracked_opts, score_tiles_tracked_with_tier, score_tiles_values_with_tier,
};
use crate::types::BLOCK_SIZE;

/// Maximum blocks stored inline in [`PreparedQuery`] (`64 * 32 = 2048` dims, zero heap allocs).
const MAX_INLINE_BLOCKS: usize = 64;
const MAX_INLINE_QUADS: usize = MAX_INLINE_BLOCKS * QUADS_PER_BLOCK;

/// Maximum `q_scale = ((max_abs + 126) / 127).max(1)` over all `i16` values (`i16::MIN` -> `259`).
const MAX_Q_SCALE: usize = 32_768_usize.div_ceil(127);

/// Exact Barrett multipliers `ceil(2^32 / d)` for `d in 1..=259`.
/// For every `d in 1..=259` and `n in 0..=32_897` (max `|i16| + 259 / 2`),
/// `((n as u64) * BARRETT_M[d]) >> 32 == (n / d) as u64`.
const BARRETT_M: [u64; MAX_Q_SCALE + 1] = {
    let mut t = [0u64; MAX_Q_SCALE + 1];
    let mut d = 1usize;
    while d <= MAX_Q_SCALE {
        t[d] = (1u64 << 32).div_ceil(d as u64);
        d += 1;
    }
    t
};

/// Stack-backed `i32` buffer up to `N` elements, spilling to `Vec` for larger dimensions.
pub(crate) enum SmallI32<const N: usize> {
    Inline { buf: [i32; N], len: usize },
    Heap(Vec<i32>),
}

impl<const N: usize> SmallI32<N> {
    #[inline]
    fn zeroed(len: usize) -> Self {
        if len <= N {
            Self::Inline { buf: [0; N], len }
        } else {
            Self::Heap(vec![0; len])
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[i32] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [i32] {
        match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v,
        }
    }
}

/// Precomputed `i8` + `i16` query state for Stage-1 `SDOT` and Stage-1.5 exact-`q_i16` scoring.
/// `q_quads` holds the packed `i8` query bytes in 4-byte-aligned native-endian `i32`s, so
/// [`Self::q_i8`] borrows the same buffer without a second copy.
pub(crate) struct PreparedQuery {
    pub(crate) q_sums_i16: SmallI32<MAX_INLINE_BLOCKS>,
    pub(crate) q_quads: SmallI32<MAX_INLINE_QUADS>,
    pub(crate) q_scales: SmallI32<MAX_INLINE_BLOCKS>,
    pub(crate) qhat_sums: SmallI32<MAX_INLINE_BLOCKS>,
    pub(crate) bias_128: SmallI32<MAX_INLINE_BLOCKS>,
    pub(crate) q_l2: u64,
    pub(crate) q_res_l2: u64,
}

impl PreparedQuery {
    /// The `padded_dim` quantized `i8` query coordinates, borrowed directly from `q_quads`.
    #[inline]
    pub(crate) fn q_i8(&self) -> &[i8] {
        let quads = self.q_quads.as_slice();
        // SAFETY: `i32` has align 4 >= align_of::<i8>(), every element was packed via
        // `i32::from_ne_bytes` from four `i8`s, and `quads.len() * 4` bytes are initialized.
        unsafe { std::slice::from_raw_parts(quads.as_ptr().cast::<i8>(), quads.len() * 4) }
    }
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

    pub(super) fn pad_float_query<T: FloatElem>(&self, query: &[T]) -> Result<Vec<i16>> {
        if query.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: query.len(),
            });
        }
        let mut q_i16 = vec![0i16; self.padded_dim];
        T::prepare_unit_into(query, &mut q_i16)?;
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
            prepared.q_sums_i16.as_slice(),
        );
        let err = prepared.q_l2 * (self.r_l2[doc_idx] as u64);
        (val, err)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn score_filtered_into(
        &self,
        tier: SimdTier,
        prepared: &PreparedQuery,
        width: EpilogueWidth,
        v_skip_thresh: i64,
        allowed_ids: &[usize],
        base: usize,
        count: usize,
        out: &mut [(i64, u64)],
    ) {
        score_filtered_tracked_opts(
            tier,
            width,
            v_skip_thresh,
            allowed_ids,
            base,
            count,
            self.n_blocks,
            &self.tile_codes,
            &self.tile_zps,
            &self.tile_steps,
            &self.r_l2,
            &self.d_hat_l2,
            prepared.q_i8(),
            prepared.q_quads.as_slice(),
            prepared.q_scales.as_slice(),
            prepared.qhat_sums.as_slice(),
            prepared.bias_128.as_slice(),
            prepared.q_l2,
            prepared.q_res_l2,
            out,
        );
    }

    /// Stage-1 centres of the tiles from doc `base` (a multiple of `TILE_DOCS`), whole tiles, and
    /// with `TOPS_FROM_VALUES` the largest centre of each tile.
    #[inline]
    pub(crate) fn score_values_into(
        &self,
        tier: SimdTier,
        prepared: &PreparedQuery,
        base: usize,
        out: &mut [i64],
        tops: &mut [i64],
    ) {
        debug_assert!(base.is_multiple_of(TILE_DOCS));
        score_tiles_values_with_tier(
            tier,
            base / TILE_DOCS,
            self.n_blocks,
            &self.tile_codes,
            &self.tile_zps,
            &self.tile_steps,
            prepared.q_i8(),
            prepared.q_quads.as_slice(),
            prepared.q_scales.as_slice(),
            prepared.qhat_sums.as_slice(),
            prepared.bias_128.as_slice(),
            out,
            tops,
        );
    }

    /// Stage-1 error bounds of docs `doc..doc + out.len()`.
    #[inline(always)]
    pub(crate) fn stage1_errs(&self, prepared: &PreparedQuery, doc: usize, out: &mut [u64]) {
        #[cfg(test)]
        ERR_DOCS.set(ERR_DOCS.get() + out.len());
        let d_hat = &self.d_hat_l2[doc..][..out.len()];
        let r = &self.r_l2[doc..][..out.len()];
        for ((o, &h), &r) in out.iter_mut().zip(d_hat).zip(r) {
            *o = prepared.q_res_l2 * u64::from(h) + prepared.q_l2 * u64::from(r);
        }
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
                    prepared.q_i8(),
                    prepared.q_quads.as_slice(),
                    prepared.q_scales.as_slice(),
                    prepared.qhat_sums.as_slice(),
                    prepared.bias_128.as_slice(),
                    prepared.q_l2,
                    prepared.q_res_l2,
                    out,
                );
            }
            Some(ids) => {
                let width =
                    EpilogueWidth::for_query(prepared.q_l2, prepared.q_res_l2, self.max_rd().1);
                self.score_filtered_into(tier, prepared, width, i64::MIN, ids, base, count, out);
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
        let mut q_sums_i16 = SmallI32::zeroed(self.n_blocks);
        let mut q_quads = SmallI32::zeroed(self.n_blocks * QUADS_PER_BLOCK);
        let mut q_scales = SmallI32::zeroed(self.n_blocks);
        let mut qhat_sums = SmallI32::zeroed(self.n_blocks);
        let mut bias_128 = SmallI32::zeroed(self.n_blocks);
        let sums_s = q_sums_i16.as_mut_slice();
        let quads_s = q_quads.as_mut_slice();
        let scales_s = q_scales.as_mut_slice();
        let qhat_s = qhat_sums.as_mut_slice();
        let bias_s = bias_128.as_mut_slice();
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
            sums_s[b] = s_i16;

            let q_scale = ((max_abs + 126) / 127).max(1);
            let half = (q_scale / 2) as u32;
            let mult = BARRETT_M[q_scale as usize];
            scales_s[b] = q_scale;

            let mut qs_sum: i32 = 0;
            let mut blk_i8 = [0i8; BLOCK_SIZE];
            for (dst, &v) in blk_i8.iter_mut().zip(q_blk.iter()) {
                let x = v as i32;
                let mag = (((x.unsigned_abs() + half) as u64 * mult) >> 32) as i32;
                let qs = if x >= 0 { mag } else { -mag };
                debug_assert!((-127..=127).contains(&qs));
                *dst = qs as i8;
                qs_sum += qs;
                let r = (x - qs * q_scale) as i64;
                q_res_sq += (r * r) as u64;
            }
            qhat_s[b] = q_scale * qs_sum;
            bias_s[b] = 128 * qs_sum;

            let q_off = b * QUADS_PER_BLOCK;
            for g in 0..QUADS_PER_BLOCK {
                let g_off = g * 4;
                quads_s[q_off + g] = i32::from_ne_bytes([
                    blk_i8[g_off] as u8,
                    blk_i8[g_off + 1] as u8,
                    blk_i8[g_off + 2] as u8,
                    blk_i8[g_off + 3] as u8,
                ]);
            }
        }

        PreparedQuery {
            q_sums_i16,
            q_quads,
            q_scales,
            qhat_sums,
            bias_128,
            q_l2: ceilsqrt_u64(q_sq),
            q_res_l2: ceilsqrt_u64(q_res_sq),
        }
    }

    pub(super) fn pad_float_batch<T: FloatElem>(&self, queries: &[T]) -> Result<Vec<Vec<i16>>> {
        if self.logical_dim == 0 || !queries.len().is_multiple_of(self.logical_dim) {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: queries.len(),
            });
        }
        queries
            .chunks_exact(self.logical_dim)
            .map(|q| self.pad_float_query(q))
            .collect()
    }
}

#[cfg(test)]
thread_local! {
    /// Docs whose error bounds [`VerifiedIndex::stage1_errs`] computed on this thread.
    pub(super) static ERR_DOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barrett_table_matches_exact_division_exhaustively() {
        for q_scale in 1..=(MAX_Q_SCALE as i32) {
            let half = q_scale / 2;
            let mult = BARRETT_M[q_scale as usize];
            for v in i16::MIN..=i16::MAX {
                let x = v as i32;
                let exact = if x >= 0 {
                    (x + half) / q_scale
                } else {
                    -((-x + half) / q_scale)
                };
                let mag = (((x.unsigned_abs() + half as u32) as u64 * mult) >> 32) as i32;
                let got = if x >= 0 { mag } else { -mag };
                assert_eq!(got, exact, "q_scale={q_scale} v={v}");
            }
        }
    }

    #[test]
    fn prepared_query_heap_spill_above_2048_dims_matches_exact() {
        let dim = (MAX_INLINE_BLOCKS + 1) * BLOCK_SIZE; // 2080 > 2048 -> Heap variant
        let docs: Vec<i16> = (0..4 * dim)
            .map(|i| (((i * 131 + 17) % 1024) as i16) - 512)
            .collect();
        let ix = VerifiedIndex::from_i16_in_memory(dim, docs).unwrap();
        let q: Vec<i16> = (0..dim)
            .map(|i| {
                if i == 0 {
                    i16::MIN
                } else {
                    ((i * 97) % 700) as i16 - 350
                }
            })
            .collect();
        let prep = ix.prepare_query(&q);
        assert!(matches!(prep.q_scales, SmallI32::Heap(_)));
        assert_eq!(prep.q_i8().len(), dim);
        assert_eq!(prep.q_scales.as_slice()[0], MAX_Q_SCALE as i32);
        let res = ix.search_i16(&q, 3, crate::threads::INLINE).unwrap();
        let exact = ix.exact_brute_force_i16(&q, 3).unwrap();
        assert_eq!(res.indices.len(), exact.len());
        for (&idx, (&score, &(eidx, escore))) in res
            .indices
            .iter()
            .zip(res.raw_scores_i64.iter().zip(&exact))
        {
            assert_eq!((idx, score), (eidx, escore));
        }
    }

    #[test]
    fn centres_and_errors_equal_the_tracked_scores_on_every_tier() {
        let (dim, n) = (3 * BLOCK_SIZE, 5 * TILE_DOCS + 3);
        let docs: Vec<i16> = (0..n * dim)
            .map(|i| ((i * 7919 + i / dim * 131) % 65_535) as i16)
            .collect();
        let ix = VerifiedIndex::from_i16_in_memory(dim, docs).unwrap();
        let q: Vec<i16> = (0..dim).map(|i| ((i * 9973) % 65_535) as i16).collect();
        let prep = ix.prepare_query(&q);
        for tier in SimdTier::supported() {
            for base in [0, 2 * TILE_DOCS] {
                let mut want = vec![(0i64, 0u64); n - base];
                ix.score_candidates_into(tier, &prep, None, base, n - base, &mut want);
                let mut vals = vec![0i64; (n - base).next_multiple_of(TILE_DOCS)];
                let mut tops = vec![0i64; vals.len() / TILE_DOCS];
                ix.score_values_into(tier, &prep, base, &mut vals, &mut tops);
                let largest = vals.chunks(TILE_DOCS).map(|t| *t.iter().max().unwrap());
                assert!(
                    !crate::simd::TOPS_FROM_VALUES || largest.eq(tops),
                    "{tier:?} base={base}"
                );
                let mut errs = vec![0u64; n - base];
                ix.stage1_errs(&prep, base, &mut errs);
                let got: Vec<_> = vals.into_iter().zip(errs).collect();
                assert_eq!(got, want, "{tier:?} base={base}");
            }
        }
    }
}
