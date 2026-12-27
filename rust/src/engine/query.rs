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

/// Exact 16-bit Granlund-Montgomery multipliers `(m, sh)` for `d in 2..=259`:
/// for every `n in 0..=32_897` (max `|i16| + 259 / 2`),
/// `(((u32::from(n) * u32::from(m)) >> 16) >> sh) == u32::from(n) / d`.
/// Every element stays 16-bit so LLVM emits `vpmulhuw` / `umull` across a 32-element block.
const GM16: [(u16, u8); MAX_Q_SCALE + 1] = {
    let mut t = [(0u16, 0u8); MAX_Q_SCALE + 1];
    let mut d = 2usize;
    while d <= MAX_Q_SCALE {
        let mut sh = 0u8;
        let mut best = (0u16, 0u8);
        while sh < 16 {
            let num = 1u64 << (16 + sh as u32);
            let m = num.div_ceil(d as u64);
            if m > u16::MAX as u64 {
                break;
            }
            best = (m as u16, sh);
            sh += 1;
        }
        t[d] = best;
        d += 1;
    }
    t
};

/// Exact 32-bit Barrett multipliers `ceil(2^32 / d)` for `d in 2..=259`:
/// for every `n in 0..=65_663` (max `span + 257 / 2`),
/// `((u64::from(n) * u64::from(BARRETT_M32[d])) >> 32) == u64::from(n / d)`.
pub(super) const BARRETT_M32: [u32; MAX_Q_SCALE + 1] = {
    let mut t = [0u32; MAX_Q_SCALE + 1];
    let mut d = 2usize;
    while d <= MAX_Q_SCALE {
        t[d] = (1u64 << 32).div_ceil(d as u64) as u32;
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
        let (q_sq, q_res_sq) = {
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is baseline on aarch64.
                unsafe { fill_query_neon(q_padded, sums, &mut codes) }
            }
            #[cfg(target_arch = "x86_64")]
            match SimdTier::detect().kind() {
                // SAFETY (both arms): the tier has the feature.
                TierKind::Avx512Vnni | TierKind::Avx512 => unsafe {
                    fill_query_avx512(q_padded, sums, &mut codes)
                },
                TierKind::Avx2 => unsafe { fill_query_avx2(q_padded, sums, &mut codes) },
                TierKind::Scalar => fill_query_scalar(q_padded, sums, &mut codes),
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                fill_query_scalar(q_padded, sums, &mut codes)
            }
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

/// Fill the block sums of `q_padded` and its `i8` codes; returns the squared norms of the query and
/// of what the codes leave out.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn fill_query_scalar(q_padded: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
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
        let mut blk_i8 = [0i8; BLOCK_SIZE];
        let mut res_sq = 0i32;
        if q_scale == 1 {
            for (dst, &v) in blk_i8.iter_mut().zip(q_blk) {
                *dst = v as i8;
            }
        } else {
            let half = (q_scale / 2) as u16;
            let (mult, sh) = GM16[q_scale as usize];
            let scale_i16 = q_scale as i16;
            for (dst, &v) in blk_i8.iter_mut().zip(q_blk) {
                let n = v.unsigned_abs().wrapping_add(half);
                let mag = (((u32::from(n) * u32::from(mult)) >> 16) >> sh) as i16;
                let qs = if v >= 0 { mag } else { -mag };
                debug_assert!((-127..=127).contains(&qs));
                *dst = qs as i8;
                // True residual lies in `[-129, 129]`, so wrapping 16-bit subtraction is exact
                // even when `qs * q_scale` reaches `-32_893` (`v == i16::MIN, q_scale == 259`).
                let r = i32::from(v.wrapping_sub(qs.wrapping_mul(scale_i16)));
                res_sq += r * r;
            }
        }
        q_res_sq += u64::from(res_sq.unsigned_abs());
        codes.set_block(b, &blk_i8, q_scale);
    }
    (q_sq, q_res_sq)
}

/// Fill the block sums of `q_padded` and its `i8` codes with NEON 16-bit arithmetic.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
fn fill_query_neon(q_padded: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
    use core::arch::aarch64::{
        vabsq_s16, vaddq_s32, vaddq_u16, vaddvq_s32, vaddvq_u64, vbslq_s16, vcltzq_s16,
        vcombine_s8, vcombine_u16, vdupq_n_s16, vdupq_n_s32, vdupq_n_u16, vdupq_n_u64,
        vget_low_s16, vget_low_u16, vld1q_s16, vmaxq_u16, vmaxvq_u16, vmlal_high_s16, vmlal_s16,
        vmovn_s16, vmull_high_s16, vmull_high_u16, vmull_s16, vmull_u16, vmulq_s16, vnegq_s16,
        vpadalq_u32, vpaddlq_s16, vreinterpretq_s16_u16, vreinterpretq_u16_s16,
        vreinterpretq_u32_s32, vshlq_u16, vshrn_n_u32, vst1q_s8, vsubq_s16,
    };
    let mut q_sq_vec = vdupq_n_u64(0);
    let mut q_res_sq = 0u64;
    let blocks = q_padded.as_chunks::<BLOCK_SIZE>().0;
    for (b, (q_blk, sum)) in blocks.iter().zip(sums).enumerate() {
        let mut blk_i8 = [0i8; BLOCK_SIZE];
        // SAFETY: `q_blk` has 32 `i16`s and `blk_i8` has 32 `i8`s.
        let q_scale = unsafe {
            let p = q_blk.as_ptr();
            let v = [
                vld1q_s16(p),
                vld1q_s16(p.add(8)),
                vld1q_s16(p.add(16)),
                vld1q_s16(p.add(24)),
            ];
            // `vabsq_s16(i16::MIN)` wraps to `0x8000 == 32768u16`.
            let a = [
                vreinterpretq_u16_s16(vabsq_s16(v[0])),
                vreinterpretq_u16_s16(vabsq_s16(v[1])),
                vreinterpretq_u16_s16(vabsq_s16(v[2])),
                vreinterpretq_u16_s16(vabsq_s16(v[3])),
            ];
            let max_abs = i32::from(vmaxvq_u16(vmaxq_u16(
                vmaxq_u16(a[0], a[1]),
                vmaxq_u16(a[2], a[3]),
            )));
            let s01 = vaddq_s32(vpaddlq_s16(v[0]), vpaddlq_s16(v[1]));
            let s23 = vaddq_s32(vpaddlq_s16(v[2]), vpaddlq_s16(v[3]));
            *sum = vaddvq_s32(vaddq_s32(s01, s23));
            for vi in v {
                let sq_lo = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(vi), vget_low_s16(vi)));
                let sq_hi = vreinterpretq_u32_s32(vmull_high_s16(vi, vi));
                q_sq_vec = vpadalq_u32(vpadalq_u32(q_sq_vec, sq_lo), sq_hi);
            }

            let q_scale = ((max_abs + 126) / 127).max(1);
            if q_scale == 1 {
                vst1q_s8(
                    blk_i8.as_mut_ptr(),
                    vcombine_s8(vmovn_s16(v[0]), vmovn_s16(v[1])),
                );
                vst1q_s8(
                    blk_i8.as_mut_ptr().add(16),
                    vcombine_s8(vmovn_s16(v[2]), vmovn_s16(v[3])),
                );
            } else {
                let half = vdupq_n_u16((q_scale / 2) as u16);
                let (mult, sh) = GM16[q_scale as usize];
                let vmult = vdupq_n_u16(mult);
                let vmult_lo = vget_low_u16(vmult);
                let vneg_sh = vdupq_n_s16(-i16::from(sh));
                let vscale = vdupq_n_s16(q_scale as i16);
                let mut res_acc = vdupq_n_s32(0);
                let mut qs = [vdupq_n_s16(0); 4];
                for i in 0..4 {
                    let n = vaddq_u16(a[i], half);
                    let lo = vshrn_n_u32::<16>(vmull_u16(vget_low_u16(n), vmult_lo));
                    let hi = vshrn_n_u32::<16>(vmull_high_u16(n, vmult));
                    let mag = vreinterpretq_s16_u16(vshlq_u16(vcombine_u16(lo, hi), vneg_sh));
                    let q = vbslq_s16(vcltzq_s16(v[i]), vnegq_s16(mag), mag);
                    qs[i] = q;
                    let r = vsubq_s16(v[i], vmulq_s16(q, vscale));
                    res_acc = vmlal_s16(res_acc, vget_low_s16(r), vget_low_s16(r));
                    res_acc = vmlal_high_s16(res_acc, r, r);
                }
                vst1q_s8(
                    blk_i8.as_mut_ptr(),
                    vcombine_s8(vmovn_s16(qs[0]), vmovn_s16(qs[1])),
                );
                vst1q_s8(
                    blk_i8.as_mut_ptr().add(16),
                    vcombine_s8(vmovn_s16(qs[2]), vmovn_s16(qs[3])),
                );
                q_res_sq += u64::from(vaddvq_s32(res_acc).unsigned_abs());
            }
            q_scale
        };
        codes.set_block(b, &blk_i8, q_scale);
    }
    (vaddvq_u64(q_sq_vec), q_res_sq)
}

/// Fill the block sums of `q_padded` and its `i8` codes with AVX-512 16-bit arithmetic.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn fill_query_avx512(q_padded: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
    use core::arch::x86_64::{
        _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_max_epu16, _mm_shuffle_epi32, _mm_srli_epi32,
        _mm_unpackhi_epi64, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_max_epu16,
        _mm256_storeu_si256, _mm512_abs_epi16, _mm512_add_epi16, _mm512_add_epi32,
        _mm512_add_epi64, _mm512_castsi512_si256, _mm512_cvtepi16_epi8, _mm512_cvtepi16_epi32,
        _mm512_cvtepu32_epi64, _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_madd_epi16,
        _mm512_mask_sub_epi16, _mm512_movepi16_mask, _mm512_mulhi_epu16, _mm512_mullo_epi16,
        _mm512_mullo_epi32, _mm512_reduce_add_epi32, _mm512_reduce_add_epi64, _mm512_set1_epi16,
        _mm512_setzero_si512, _mm512_srl_epi16, _mm512_sub_epi16,
    };
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi16(1);
    let mut q_sq_vec = zero;
    let mut q_res_sq = 0u64;
    let blocks = q_padded.as_chunks::<BLOCK_SIZE>().0;
    for (b, (q_blk, sum)) in blocks.iter().zip(sums).enumerate() {
        let mut blk_i8 = [0i8; BLOCK_SIZE];
        // SAFETY: `q_blk` has 32 `i16`s and `blk_i8` has 32 `i8`s.
        let q_scale = unsafe {
            let v = _mm512_loadu_si512(q_blk.as_ptr().cast());
            let vabs = _mm512_abs_epi16(v);
            let m256 = _mm256_max_epu16(
                _mm512_castsi512_si256(vabs),
                _mm512_extracti64x4_epi64::<1>(vabs),
            );
            let m128 = _mm_max_epu16(
                _mm256_castsi256_si128(m256),
                _mm256_extracti128_si256::<1>(m256),
            );
            let m128 = _mm_max_epu16(m128, _mm_unpackhi_epi64(m128, m128));
            let m128 = _mm_max_epu16(m128, _mm_shuffle_epi32::<0x01>(m128));
            let m128 = _mm_max_epu16(m128, _mm_srli_epi32::<16>(m128));
            let max_abs = _mm_cvtsi128_si32(m128) & 0xffff;
            *sum = _mm512_reduce_add_epi32(_mm512_madd_epi16(v, ones));

            let lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v));
            let hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(v));
            let sq32 = _mm512_add_epi32(_mm512_mullo_epi32(lo, lo), _mm512_mullo_epi32(hi, hi));
            q_sq_vec = _mm512_add_epi64(
                q_sq_vec,
                _mm512_add_epi64(
                    _mm512_cvtepu32_epi64(_mm512_castsi512_si256(sq32)),
                    _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(sq32)),
                ),
            );

            let q_scale = ((max_abs + 126) / 127).max(1);
            if q_scale == 1 {
                _mm256_storeu_si256(blk_i8.as_mut_ptr().cast(), _mm512_cvtepi16_epi8(v));
            } else {
                let half = _mm512_set1_epi16((q_scale / 2) as i16);
                let (mult, sh) = GM16[q_scale as usize];
                let n = _mm512_add_epi16(vabs, half);
                let mag = _mm512_srl_epi16(
                    _mm512_mulhi_epu16(n, _mm512_set1_epi16(mult as i16)),
                    _mm_cvtsi32_si128(i32::from(sh)),
                );
                let qs = _mm512_mask_sub_epi16(mag, _mm512_movepi16_mask(v), zero, mag);
                _mm256_storeu_si256(blk_i8.as_mut_ptr().cast(), _mm512_cvtepi16_epi8(qs));
                let r =
                    _mm512_sub_epi16(v, _mm512_mullo_epi16(qs, _mm512_set1_epi16(q_scale as i16)));
                q_res_sq +=
                    u64::from(_mm512_reduce_add_epi32(_mm512_madd_epi16(r, r)).unsigned_abs());
            }
            q_scale
        };
        codes.set_block(b, &blk_i8, q_scale);
    }
    (_mm512_reduce_add_epi64(q_sq_vec) as u64, q_res_sq)
}

/// Fill the block sums of `q_padded` and its `i8` codes with AVX2 16-bit arithmetic.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fill_query_avx2(q_padded: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
    use core::arch::x86_64::{
        _mm_add_epi32, _mm_add_epi64, _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_cvtsi128_si64,
        _mm_max_epu16, _mm_shuffle_epi32, _mm_srli_epi32, _mm_unpackhi_epi64, _mm256_abs_epi16,
        _mm256_add_epi16, _mm256_add_epi32, _mm256_add_epi64, _mm256_castsi256_si128,
        _mm256_cvtepi16_epi32, _mm256_cvtepu32_epi64, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_max_epu16, _mm256_mulhi_epu16, _mm256_mullo_epi16,
        _mm256_mullo_epi32, _mm256_packs_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm256_sign_epi16, _mm256_srl_epi16, _mm256_storeu_si256,
        _mm256_sub_epi16,
    };
    let hsum_i32 = |v| {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
        _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0x01>(s)))
    };
    let ones = _mm256_set1_epi16(1);
    let mut q_sq_vec = _mm256_setzero_si256();
    let mut q_res_sq = 0u64;
    let blocks = q_padded.as_chunks::<BLOCK_SIZE>().0;
    for (b, (q_blk, sum)) in blocks.iter().zip(sums).enumerate() {
        let mut blk_i8 = [0i8; BLOCK_SIZE];
        // SAFETY: `q_blk` has 32 `i16`s and `blk_i8` has 32 `i8`s.
        let q_scale = unsafe {
            let p = q_blk.as_ptr();
            let v0 = _mm256_loadu_si256(p.cast());
            let v1 = _mm256_loadu_si256(p.add(16).cast());
            let a0 = _mm256_abs_epi16(v0);
            let a1 = _mm256_abs_epi16(v1);
            let m256 = _mm256_max_epu16(a0, a1);
            let m128 = _mm_max_epu16(
                _mm256_castsi256_si128(m256),
                _mm256_extracti128_si256::<1>(m256),
            );
            let m128 = _mm_max_epu16(m128, _mm_unpackhi_epi64(m128, m128));
            let m128 = _mm_max_epu16(m128, _mm_shuffle_epi32::<0x01>(m128));
            let m128 = _mm_max_epu16(m128, _mm_srli_epi32::<16>(m128));
            let max_abs = _mm_cvtsi128_si32(m128) & 0xffff;
            *sum = hsum_i32(_mm256_add_epi32(
                _mm256_madd_epi16(v0, ones),
                _mm256_madd_epi16(v1, ones),
            ));

            let sq_pair = |x, y| {
                let x = _mm256_cvtepi16_epi32(x);
                let y = _mm256_cvtepi16_epi32(y);
                let s = _mm256_add_epi32(_mm256_mullo_epi32(x, x), _mm256_mullo_epi32(y, y));
                _mm256_add_epi64(
                    _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s)),
                    _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(s)),
                )
            };
            q_sq_vec = _mm256_add_epi64(
                q_sq_vec,
                _mm256_add_epi64(
                    sq_pair(
                        _mm256_castsi256_si128(v0),
                        _mm256_extracti128_si256::<1>(v0),
                    ),
                    sq_pair(
                        _mm256_castsi256_si128(v1),
                        _mm256_extracti128_si256::<1>(v1),
                    ),
                ),
            );

            let q_scale = ((max_abs + 126) / 127).max(1);
            if q_scale == 1 {
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(v0, v1));
                _mm256_storeu_si256(blk_i8.as_mut_ptr().cast(), packed);
            } else {
                let half = _mm256_set1_epi16((q_scale / 2) as i16);
                let (mult, sh) = GM16[q_scale as usize];
                let vmult = _mm256_set1_epi16(mult as i16);
                let vsh = _mm_cvtsi32_si128(i32::from(sh));
                let vscale = _mm256_set1_epi16(q_scale as i16);
                let q0 = _mm256_sign_epi16(
                    _mm256_srl_epi16(_mm256_mulhi_epu16(_mm256_add_epi16(a0, half), vmult), vsh),
                    v0,
                );
                let q1 = _mm256_sign_epi16(
                    _mm256_srl_epi16(_mm256_mulhi_epu16(_mm256_add_epi16(a1, half), vmult), vsh),
                    v1,
                );
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(q0, q1));
                _mm256_storeu_si256(blk_i8.as_mut_ptr().cast(), packed);
                let r0 = _mm256_sub_epi16(v0, _mm256_mullo_epi16(q0, vscale));
                let r1 = _mm256_sub_epi16(v1, _mm256_mullo_epi16(q1, vscale));
                let res = hsum_i32(_mm256_add_epi32(
                    _mm256_madd_epi16(r0, r0),
                    _mm256_madd_epi16(r1, r1),
                ));
                q_res_sq += u64::from(res.unsigned_abs());
            }
            q_scale
        };
        codes.set_block(b, &blk_i8, q_scale);
    }
    let s = _mm_add_epi64(
        _mm256_castsi256_si128(q_sq_vec),
        _mm256_extracti128_si256::<1>(q_sq_vec),
    );
    let q_sq = _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s))) as u64;
    (q_sq, q_res_sq)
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
        for q_scale in 2..=(MAX_Q_SCALE as i32) {
            let half = (q_scale / 2) as u16;
            let (mult, sh) = GM16[q_scale as usize];
            let scale_i16 = q_scale as i16;
            for v in i16::MIN..=i16::MAX {
                let x = v as i32;
                let exact = if x >= 0 {
                    (x + i32::from(half)) / q_scale
                } else {
                    -((-x + i32::from(half)) / q_scale)
                };
                let n = v.unsigned_abs().wrapping_add(half);
                let mag = (((u32::from(n) * u32::from(mult)) >> 16) >> sh) as i16;
                let got = if v >= 0 { mag } else { -mag };
                assert_eq!(i32::from(got), exact, "q_scale={q_scale} v={v}");
                let r = i32::from(v.wrapping_sub(got.wrapping_mul(scale_i16)));
                assert_eq!(r, x - exact * q_scale, "residual q_scale={q_scale} v={v}");
            }
        }
        for (step, &m) in BARRETT_M32.iter().enumerate().take(258).skip(2) {
            let mult = u64::from(m);
            let max_n = 65_535 + step / 2;
            for n in 0..=max_n {
                let got = ((n as u64 * mult) >> 32) as usize;
                assert_eq!(got, n / step, "step={step} n={n}");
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
