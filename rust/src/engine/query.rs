//! Query preparation, padding, and per-document scoring.

use super::{VerifiedIndex, ceilsqrt_u64};
use crate::error::{Result, UltrafineError};
use crate::quant::FloatElem;
use crate::simd::SimdTier;
#[cfg(target_arch = "x86_64")]
use crate::simd::TierKind;
use crate::simd::rows::RowQuery;
use crate::types::BLOCK_SIZE;

/// Maximum blocks stored inline in [`PreparedQuery`] (`64 * 32 = 2048` dims, zero heap allocs).
const MAX_INLINE_BLOCKS: usize = 64;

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

/// A query as Stage 1 (`i8` codes, in [`RowQuery`]) and Stage 1.5 (block sums of the `i16` query)
/// read it.
pub(crate) struct PreparedQuery {
    pub(crate) q_sums_i16: SmallI32<MAX_INLINE_BLOCKS>,
    pub(crate) codes: RowQuery,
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

    /// Stage-1.5 `(centre, error bound)` of doc `doc_idx` for the exact `i16` query.
    #[inline]
    pub(crate) fn score_doc_i16_tracked(
        &self,
        doc_idx: usize,
        q_padded: &[i16],
        prepared: &PreparedQuery,
    ) -> (i64, u64) {
        let sums = prepared.q_sums_i16.as_slice();
        let v = self
            .rows
            .view()
            .value_i16(SimdTier::detect(), doc_idx, q_padded, sums);
        (v, prepared.q_l2 * u64::from(self.rows.r_l2[doc_idx]))
    }

    /// Stage-1 error bounds of docs `doc..doc + out.len()`.
    #[inline(always)]
    pub(crate) fn stage1_errs(&self, prepared: &PreparedQuery, doc: usize, out: &mut [u64]) {
        #[cfg(test)]
        ERR_DOCS.set(ERR_DOCS.get() + out.len());
        let d_hat = &self.rows.d_hat_l2[doc..][..out.len()];
        let r = &self.rows.r_l2[doc..][..out.len()];
        for ((o, &h), &r) in out.iter_mut().zip(d_hat).zip(r) {
            *o = prepared.q_res_l2 * u64::from(h) + prepared.q_l2 * u64::from(r);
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
        self.rows
            .view()
            .score(SimdTier::detect(), &prepared.codes, u32::MAX, 0, &mut out);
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
        let tier = SimdTier::detect();
        self.rows
            .view()
            .score_ids(tier, &prepared.codes, i64::MIN, allowed_ids, &mut out);
        Ok(out)
    }

    #[inline]
    pub(crate) fn prepare_query(&self, q_padded: &[i16]) -> PreparedQuery {
        let mut q_sums_i16 = SmallI32::zeroed(self.n_blocks);
        let mut codes = RowQuery::zeroed(self.n_blocks);
        let sums = q_sums_i16.as_mut_slice();
        let (q_sq, q_res_sq) = match SimdTier::detect().kind() {
            // SAFETY (both arms): the tier has the feature.
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx512Vnni | TierKind::Avx512 => unsafe {
                fill_query_avx512(q_padded, sums, &mut codes)
            },
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx2 => unsafe { fill_query_avx2(q_padded, sums, &mut codes) },
            _ => fill_query(q_padded, sums, &mut codes),
        };
        codes.q_l2 = ceilsqrt_u64(q_sq);
        codes.q_res_l2 = ceilsqrt_u64(q_res_sq);

        PreparedQuery {
            q_sums_i16,
            q_l2: codes.q_l2,
            q_res_l2: codes.q_res_l2,
            codes,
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

/// Fill the block sums of `q_padded` and its `i8` codes; returns the squared norms of the query and
/// of what the codes leave out.
#[inline(always)]
fn fill_query(q_padded: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
    let (mut q_sq, mut q_res_sq) = (0u64, 0u64);
    let blocks = q_padded.as_chunks::<BLOCK_SIZE>().0;
    for (b, (q_blk, sum)) in blocks.iter().zip(sums).enumerate() {
        let (mut s, mut max_abs, mut sq) = (0i32, 0i32, 0u64);
        for &v in q_blk {
            let v = i32::from(v);
            s += v;
            sq += u64::from((v * v).unsigned_abs());
            max_abs = max_abs.max(v.abs());
        }
        *sum = s;
        q_sq += sq;

        let q_scale = ((max_abs + 126) / 127).max(1);
        let half = (q_scale / 2).unsigned_abs();
        let mult = BARRETT_M[q_scale as usize];

        let mut blk_i8 = [0i8; BLOCK_SIZE];
        // A residual is at most 129, so its square fits.
        let mut res_sq = 0i32;
        for (dst, &v) in blk_i8.iter_mut().zip(q_blk) {
            let x = i32::from(v);
            let mag = ((u64::from(x.unsigned_abs() + half) * mult) >> 32) as i32;
            let qs = if x >= 0 { mag } else { -mag };
            debug_assert!((-127..=127).contains(&qs));
            *dst = qs as i8;
            let r = x - qs * q_scale;
            res_sq += r * r;
        }
        q_res_sq += u64::from(res_sq.unsigned_abs());
        codes.set_block(b, &blk_i8, q_scale);
    }
    (q_sq, q_res_sq)
}

/// [`fill_query`] with AVX-512 registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn fill_query_avx512(q: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
    fill_query(q, sums, codes)
}

/// [`fill_query`] with AVX-2 registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fill_query_avx2(q: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
    fill_query(q, sums, codes)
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
        assert!(matches!(prep.q_sums_i16, SmallI32::Heap(_)));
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
        let (dim, n) = (3 * BLOCK_SIZE, 300);
        let docs: Vec<i16> = (0..n * dim)
            .map(|i| ((i * 7919 + i / dim * 131) % 65_535) as i16)
            .collect();
        let ix = VerifiedIndex::from_i16_in_memory(dim, docs).unwrap();
        let q: Vec<i16> = (0..dim).map(|i| ((i * 9973) % 65_535) as i16).collect();
        let prep = ix.prepare_query(&q);
        for tier in SimdTier::supported() {
            for base in [0, 35] {
                let mut want = vec![(0i64, 0u64); n - base];
                ix.rows
                    .view()
                    .score(tier, &prep.codes, u32::MAX, base, &mut want);
                let mut vals = vec![0i64; n - base];
                ix.rows
                    .view()
                    .values(tier, &prep.codes, ix.max_rd().1, base, &mut vals);
                let mut errs = vec![0u64; n - base];
                ix.stage1_errs(&prep, base, &mut errs);
                let got: Vec<_> = vals.into_iter().zip(errs).collect();
                assert_eq!(got, want, "{tier:?} base={base}");
            }
        }
    }
}
