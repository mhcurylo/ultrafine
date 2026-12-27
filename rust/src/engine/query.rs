//! Query preparation, padding, and per-document scoring.

use super::{VerifiedIndex, ceilsqrt_u64};
use crate::error::{Result, UltrafineError};
use crate::quant::FloatElem;
use crate::simd::SimdTier;
use crate::simd::quantize::fill_query;
use crate::simd::rows::RowQuery;

/// Maximum blocks stored inline in [`PreparedQuery`] (`64 * 32 = 2048` dims, zero heap allocs).
const MAX_INLINE_BLOCKS: usize = 64;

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

    /// Stage-1 error bound of doc `doc`.
    #[inline(always)]
    pub(crate) fn stage1_err(&self, prepared: &PreparedQuery, doc: usize) -> u64 {
        #[cfg(test)]
        ERR_DOCS.set(ERR_DOCS.get() + 1);
        prepared.q_res_l2 * u64::from(self.rows.d_hat_l2[doc])
            + prepared.q_l2 * u64::from(self.rows.r_l2[doc])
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
        self.rows.view().score_ids(
            tier,
            &prepared.codes,
            u32::MAX,
            i64::MIN,
            allowed_ids,
            &mut out,
        );
        Ok(out)
    }

    #[inline]
    pub(crate) fn prepare_query(&self, q_padded: &[i16]) -> PreparedQuery {
        let mut q_sums_i16 = SmallI32::zeroed(self.n_blocks);
        let mut codes = RowQuery::zeroed(self.n_blocks);
        let sums = q_sums_i16.as_mut_slice();
        let (q_sq, q_res_sq) = fill_query(SimdTier::detect(), q_padded, sums, &mut codes);
        codes.q_l2 = ceilsqrt_u64(q_sq);
        codes.q_res_l2 = ceilsqrt_u64(q_res_sq);

        PreparedQuery {
            q_sums_i16,
            q_l2: codes.q_l2,
            q_res_l2: codes.q_res_l2,
            codes,
        }
    }

    pub(super) fn pad_float_batch<T: FloatElem>(&self, queries: &[T]) -> Result<Vec<i16>> {
        if self.logical_dim == 0 || !queries.len().is_multiple_of(self.logical_dim) {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: queries.len(),
            });
        }
        let n = queries.len() / self.logical_dim;
        let mut padded = vec![0i16; n * self.padded_dim];
        for (q, dst) in queries
            .chunks_exact(self.logical_dim)
            .zip(padded.chunks_exact_mut(self.padded_dim))
        {
            T::prepare_unit_into(q, dst)?;
        }
        Ok(padded)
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
    use crate::types::BLOCK_SIZE;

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

    #[test]
    fn step_one_and_scale_one_and_value_i16_groups_match_scalar() {
        use crate::simd::TierKind;
        // 5 blocks (160 dims = 1 full 4-block group + 1 tail block), covering `q_scale == 1`,
        // `step == 1`, `step >= 2`, and `value_i16` group+tail paths on every supported tier.
        let dim = 5 * BLOCK_SIZE;
        let mut docs = vec![0i16; 3 * dim];
        for (i, d) in docs.iter_mut().enumerate() {
            // Doc 0: small span (`step == 1`); Doc 1: wide span (`step >= 2`); Doc 2: extreme i16.
            let doc = i / dim;
            *d = match doc {
                0 => ((i % 100) as i16) - 50,
                1 => (((i * 7919) % 40_000) as i32 - 20_000) as i16,
                _ => {
                    if i % 2 == 0 {
                        i16::MIN
                    } else {
                        i16::MAX
                    }
                }
            };
        }
        let ix = VerifiedIndex::from_i16_in_memory(dim, docs).unwrap();
        let q_small: Vec<i16> = (0..dim).map(|i| ((i % 50) as i16) - 25).collect();
        let q_wide: Vec<i16> = (0..dim)
            .map(|i| {
                if i % 7 == 0 {
                    i16::MIN
                } else {
                    ((i * 997) % 30_000) as i16 - 15_000
                }
            })
            .collect();
        let scalar = SimdTier::try_new(TierKind::Scalar).unwrap();
        for q in [&q_small, &q_wide] {
            let prep = ix.prepare_query(q);
            let sums = prep.q_sums_i16.as_slice();
            for id in 0..3 {
                let want = ix.rows.view().value_i16(scalar, id, q, sums);
                for tier in SimdTier::supported() {
                    let got = ix.rows.view().value_i16(tier, id, q, sums);
                    assert_eq!(got, want, "tier={tier:?} id={id}");
                }
            }
        }
    }
}
