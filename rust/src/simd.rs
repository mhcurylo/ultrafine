//! Exact integer SIMD kernels (`aarch64` NEON, `x86_64` AVX-512BW / AVX2, + portable scalar fallback).
//!
//! All kernels are overflow-free across the full `i16` domain (`i16::MIN..=i16::MAX`) and `u8`
//! (`0..=255`), matching unbounded Lean 4 `Int` arithmetic bit-for-bit.

/// Runtime-detected SIMD execution tier for inner scoring loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdTier {
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Scalar,
}

impl SimdTier {
    /// Detect the highest supported exact integer SIMD tier on the current CPU.
    #[inline]
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self::Neon
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
            {
                Self::Avx512
            } else if std::is_x86_feature_detected!("avx2") {
                Self::Avx2
            } else {
                Self::Scalar
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Self::Scalar
        }
    }
}

/// Portable scalar reference for a 32-element `i16 · u8` dot product.
#[inline]
pub fn dot_i16_u8_32_scalar(q: &[i16], dq: &[u8]) -> i32 {
    assert!(q.len() >= 32 && dq.len() >= 32);
    let mut acc: i32 = 0;
    for i in 0..32 {
        acc += (q[i] as i32) * (dq[i] as i32);
    }
    acc
}

/// Exact 32-element `i16 · u8` dot product (NEON on `aarch64`, runtime AVX-512BW / AVX2 on `x86_64`).
///
/// Max magnitude: `32 * 32768 * 255 = 267_386_880 < i32::MAX` (guaranteed overflow-free).
#[inline(always)]
pub fn dot_i16_u8_32(q: &[i16], dq: &[u8]) -> i32 {
    assert!(q.len() >= 32 && dq.len() >= 32);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets; slice bounds checked above.
        unsafe { dot_i16_u8_32_neon(q.as_ptr(), dq.as_ptr()) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
        {
            // SAFETY: AVX-512F+BW enabled at compile time; slice bounds checked above.
            unsafe { dot_i16_u8_32_avx512(q.as_ptr(), dq.as_ptr()) }
        }
        #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw")))]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
            {
                // SAFETY: AVX-512F+BW verified at runtime and slice lengths >= 32.
                unsafe { dot_i16_u8_32_avx512(q.as_ptr(), dq.as_ptr()) }
            } else if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 availability verified at runtime and slice lengths >= 32.
                unsafe { dot_i16_u8_32_avx2(q.as_ptr(), dq.as_ptr()) }
            } else {
                dot_i16_u8_32_scalar(q, dq)
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_i16_u8_32_scalar(q, dq)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn dot_i16_u8_32_avx512(q: *const i16, dq: *const u8) -> i32 {
    use core::arch::x86_64::*;

    let d_u8 = _mm256_loadu_si256(dq as *const __m256i);
    let d_i16 = _mm512_cvtepu8_epi16(d_u8);
    let q_i16 = _mm512_loadu_si512(q as *const __m512i);
    let prod = _mm512_madd_epi16(q_i16, d_i16);
    _mm512_reduce_add_epi32(prod)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_i16_u8_32_avx2(q: *const i16, dq: *const u8) -> i32 {
    use core::arch::x86_64::*;

    let d0 = _mm_loadu_si128(dq as *const __m128i);
    let d1 = _mm_loadu_si128(dq.add(16) as *const __m128i);

    let d0_16 = _mm256_cvtepu8_epi16(d0);
    let d1_16 = _mm256_cvtepu8_epi16(d1);

    let q0 = _mm256_loadu_si256(q as *const __m256i);
    let q1 = _mm256_loadu_si256(q.add(16) as *const __m256i);

    let p0 = _mm256_madd_epi16(q0, d0_16);
    let p1 = _mm256_madd_epi16(q1, d1_16);
    let sum = _mm256_add_epi32(p0, p1);

    let lo = _mm256_castsi256_si128(sum);
    let hi = _mm256_extracti128_si256(sum, 1);
    let s128 = _mm_add_epi32(lo, hi);
    let shuf1 = _mm_shuffle_epi32(s128, 0b01_00_11_10);
    let s64 = _mm_add_epi32(s128, shuf1);
    let shuf2 = _mm_shuffle_epi32(s64, 0b10_11_00_01);
    let s32 = _mm_add_epi32(s64, shuf2);
    _mm_cvtsi128_si32(s32)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_i16_u8_32_neon(q: *const i16, dq: *const u8) -> i32 {
    use core::arch::aarch64::*;

    let d0 = vld1q_u8(dq);
    let d1 = vld1q_u8(dq.add(16));

    let d0_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(d0)));
    let d0_hi = vreinterpretq_s16_u16(vmovl_high_u8(d0));
    let d1_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(d1)));
    let d1_hi = vreinterpretq_s16_u16(vmovl_high_u8(d1));

    let q0 = vld1q_s16(q);
    let q1 = vld1q_s16(q.add(8));
    let q2 = vld1q_s16(q.add(16));
    let q3 = vld1q_s16(q.add(24));

    let mut acc0 = vmull_s16(vget_low_s16(q0), vget_low_s16(d0_lo));
    let mut acc1 = vmull_high_s16(q0, d0_lo);
    acc0 = vmlal_s16(acc0, vget_low_s16(q1), vget_low_s16(d0_hi));
    acc1 = vmlal_high_s16(acc1, q1, d0_hi);

    acc0 = vmlal_s16(acc0, vget_low_s16(q2), vget_low_s16(d1_lo));
    acc1 = vmlal_high_s16(acc1, q2, d1_lo);
    acc0 = vmlal_s16(acc0, vget_low_s16(q3), vget_low_s16(d1_hi));
    acc1 = vmlal_high_s16(acc1, q3, d1_hi);

    vaddvq_s32(vaddq_s32(acc0, acc1))
}

/// Portable scalar whole-document `score_doc_blocks` reference matching `score_doc_blocks` bit-for-bit.
#[inline]
pub fn score_doc_blocks_scalar(
    q_padded: &[i16],
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    q_sums: &[i32],
) -> i64 {
    let n_blocks = zps.len();
    assert_eq!(steps.len(), n_blocks);
    assert_eq!(q_sums.len(), n_blocks);
    assert_eq!(q_padded.len(), n_blocks * 32);
    assert_eq!(codes.len(), n_blocks * 32);

    let mut val: i64 = 0;
    for b in 0..n_blocks {
        let off = b * 32;
        let dot_b = dot_i16_u8_32_scalar(&q_padded[off..off + 32], &codes[off..off + 32]);
        val += (zps[b] as i64) * (q_sums[b] as i64) + (steps[b] as i64) * (dot_b as i64);
    }
    val
}

/// Whole-document quantized tracked value (`sum_b (zp_b * q_sum_b + step_b * (q_b · c_b))`).
#[inline]
pub fn score_doc_blocks(
    q_padded: &[i16],
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    q_sums: &[i32],
) -> i64 {
    let n_blocks = zps.len();
    assert_eq!(steps.len(), n_blocks);
    assert_eq!(q_sums.len(), n_blocks);
    assert_eq!(q_padded.len(), n_blocks * 32);
    assert_eq!(codes.len(), n_blocks * 32);

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets; lengths checked above.
        unsafe { score_doc_blocks_neon(q_padded, codes, zps, steps, q_sums) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        match SimdTier::detect() {
            SimdTier::Avx512 => unsafe {
                score_doc_blocks_avx512(q_padded, codes, zps, steps, q_sums)
            },
            SimdTier::Avx2 => unsafe { score_doc_blocks_avx2(q_padded, codes, zps, steps, q_sums) },
            SimdTier::Scalar => score_doc_blocks_scalar(q_padded, codes, zps, steps, q_sums),
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        score_doc_blocks_scalar(q_padded, codes, zps, steps, q_sums)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn score_doc_blocks_neon(
    q_padded: &[i16],
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    q_sums: &[i32],
) -> i64 {
    let qp = q_padded.as_ptr();
    let cp = codes.as_ptr();
    let mut val: i64 = 0;
    for b in 0..zps.len() {
        let off = b * 32;
        let dot_b = dot_i16_u8_32_neon(qp.add(off), cp.add(off));
        val += (zps[b] as i64) * (q_sums[b] as i64) + (steps[b] as i64) * (dot_b as i64);
    }
    val
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce4_and_madd_avx2(
    s: [core::arch::x86_64::__m256i; 4],
    zps_ptr: *const i16,
    steps_ptr: *const u16,
    qsums_ptr: *const i32,
    acc: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;

    // Single-uop unpack + add 4-way horizontal reduction of four 8xi32 vectors.
    let u01 = _mm256_add_epi32(
        _mm256_unpacklo_epi32(s[0], s[1]),
        _mm256_unpackhi_epi32(s[0], s[1]),
    );
    let u23 = _mm256_add_epi32(
        _mm256_unpacklo_epi32(s[2], s[3]),
        _mm256_unpackhi_epi32(s[2], s[3]),
    );
    let w = _mm256_add_epi32(
        _mm256_unpacklo_epi64(u01, u23),
        _mm256_unpackhi_epi64(u01, u23),
    );
    let dots_128 = _mm_add_epi32(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));

    // Every operand fits in signed i32, so vpmuldq (_mm256_mul_epi32) produces exact i64 products
    // without requiring AVX-512DQ/VL (_mm256_mullo_epi64).
    let dots_64 = _mm256_cvtepi32_epi64(dots_128);
    let steps_64 = _mm256_cvtepu16_epi64(_mm_loadl_epi64(steps_ptr as *const __m128i));
    let zps_64 = _mm256_cvtepi16_epi64(_mm_loadl_epi64(zps_ptr as *const __m128i));
    let qsums_64 = _mm256_cvtepi32_epi64(_mm_loadu_si128(qsums_ptr as *const __m128i));

    let prod_step = _mm256_mul_epi32(dots_64, steps_64);
    let prod_zp = _mm256_mul_epi32(zps_64, qsums_64);
    _mm256_add_epi64(acc, _mm256_add_epi64(prod_step, prod_zp))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn block_partial_avx2(qp: *const i16, cp: *const u8) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;

    let d0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(cp as *const __m128i));
    let d1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(cp.add(16) as *const __m128i));
    let q0 = _mm256_loadu_si256(qp as *const __m256i);
    let q1 = _mm256_loadu_si256(qp.add(16) as *const __m256i);
    _mm256_add_epi32(_mm256_madd_epi16(q0, d0), _mm256_madd_epi16(q1, d1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn score_doc_blocks_avx512(
    q_padded: &[i16],
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    q_sums: &[i32],
) -> i64 {
    use core::arch::x86_64::*;

    let n_blocks = zps.len();
    let qp = q_padded.as_ptr();
    let cp = codes.as_ptr();
    let zp = zps.as_ptr();
    let sp = steps.as_ptr();
    let qsp = q_sums.as_ptr();

    let mut acc = _mm256_setzero_si256();
    let mut b = 0usize;
    while b + 4 <= n_blocks {
        let off = b * 32;
        let p0 = _mm512_madd_epi16(
            _mm512_loadu_si512(qp.add(off) as *const __m512i),
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(cp.add(off) as *const __m256i)),
        );
        let p1 = _mm512_madd_epi16(
            _mm512_loadu_si512(qp.add(off + 32) as *const __m512i),
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(cp.add(off + 32) as *const __m256i)),
        );
        let p2 = _mm512_madd_epi16(
            _mm512_loadu_si512(qp.add(off + 64) as *const __m512i),
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(cp.add(off + 64) as *const __m256i)),
        );
        let p3 = _mm512_madd_epi16(
            _mm512_loadu_si512(qp.add(off + 96) as *const __m512i),
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(cp.add(off + 96) as *const __m256i)),
        );

        let s0 = _mm256_add_epi32(_mm512_castsi512_si256(p0), _mm512_extracti64x4_epi64(p0, 1));
        let s1 = _mm256_add_epi32(_mm512_castsi512_si256(p1), _mm512_extracti64x4_epi64(p1, 1));
        let s2 = _mm256_add_epi32(_mm512_castsi512_si256(p2), _mm512_extracti64x4_epi64(p2, 1));
        let s3 = _mm256_add_epi32(_mm512_castsi512_si256(p3), _mm512_extracti64x4_epi64(p3, 1));

        acc = reduce4_and_madd_avx2([s0, s1, s2, s3], zp.add(b), sp.add(b), qsp.add(b), acc);
        b += 4;
    }

    let mut lanes = [0i64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut val = lanes[0] + lanes[1] + lanes[2] + lanes[3];

    while b < n_blocks {
        let off = b * 32;
        let dot_b = dot_i16_u8_32_avx512(qp.add(off), cp.add(off));
        val += (zps[b] as i64) * (q_sums[b] as i64) + (steps[b] as i64) * (dot_b as i64);
        b += 1;
    }
    val
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn score_doc_blocks_avx2(
    q_padded: &[i16],
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    q_sums: &[i32],
) -> i64 {
    use core::arch::x86_64::*;

    let n_blocks = zps.len();
    let qp = q_padded.as_ptr();
    let cp = codes.as_ptr();
    let zp = zps.as_ptr();
    let sp = steps.as_ptr();
    let qsp = q_sums.as_ptr();

    let mut acc = _mm256_setzero_si256();
    let mut b = 0usize;
    while b + 4 <= n_blocks {
        let off = b * 32;
        let s0 = block_partial_avx2(qp.add(off), cp.add(off));
        let s1 = block_partial_avx2(qp.add(off + 32), cp.add(off + 32));
        let s2 = block_partial_avx2(qp.add(off + 64), cp.add(off + 64));
        let s3 = block_partial_avx2(qp.add(off + 96), cp.add(off + 96));

        acc = reduce4_and_madd_avx2([s0, s1, s2, s3], zp.add(b), sp.add(b), qsp.add(b), acc);
        b += 4;
    }

    let mut lanes = [0i64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut val = lanes[0] + lanes[1] + lanes[2] + lanes[3];

    while b < n_blocks {
        let off = b * 32;
        let dot_b = dot_i16_u8_32_avx2(qp.add(off), cp.add(off));
        val += (zps[b] as i64) * (q_sums[b] as i64) + (steps[b] as i64) * (dot_b as i64);
        b += 1;
    }
    val
}

/// Score a contiguous batch of documents using a pre-detected `SimdTier`, entering the target
/// ISA feature region (`avx512f,avx512bw` or `avx2` on `x86_64`) **once per batch**.
#[allow(clippy::too_many_arguments)]
pub fn score_docs_tracked_with_tier<F>(
    tier: SimdTier,
    base: usize,
    count: usize,
    padded_dim: usize,
    n_blocks: usize,
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    r_l2: &[u32],
    q_padded: &[i16],
    q_sums: &[i32],
    q_l2: u64,
    doc_at: &F,
    out: &mut [(i64, u64)],
) where
    F: Fn(usize) -> usize,
{
    assert!(out.len() >= count);
    assert_eq!(q_padded.len(), padded_dim);
    assert_eq!(q_sums.len(), n_blocks);
    assert_eq!(padded_dim, n_blocks * 32);

    match tier {
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => {
            for (j, slot) in out[..count].iter_mut().enumerate() {
                let doc_idx = doc_at(base + j);
                let code_base = doc_idx * padded_dim;
                let blk_base = doc_idx * n_blocks;
                let v = unsafe {
                    score_doc_blocks_neon(
                        q_padded,
                        &codes[code_base..code_base + padded_dim],
                        &zps[blk_base..blk_base + n_blocks],
                        &steps[blk_base..blk_base + n_blocks],
                        q_sums,
                    )
                };
                *slot = (v, q_l2 * (r_l2[doc_idx] as u64));
            }
        }
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512 => unsafe {
            score_docs_tracked_avx512(
                base, count, padded_dim, n_blocks, codes, zps, steps, r_l2, q_padded, q_sums, q_l2,
                doc_at, out,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx2 => unsafe {
            score_docs_tracked_avx2(
                base, count, padded_dim, n_blocks, codes, zps, steps, r_l2, q_padded, q_sums, q_l2,
                doc_at, out,
            );
        },
        SimdTier::Scalar => {
            for (j, slot) in out[..count].iter_mut().enumerate() {
                let doc_idx = doc_at(base + j);
                let code_base = doc_idx * padded_dim;
                let blk_base = doc_idx * n_blocks;
                let v = score_doc_blocks_scalar(
                    q_padded,
                    &codes[code_base..code_base + padded_dim],
                    &zps[blk_base..blk_base + n_blocks],
                    &steps[blk_base..blk_base + n_blocks],
                    q_sums,
                );
                *slot = (v, q_l2 * (r_l2[doc_idx] as u64));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_docs_tracked_avx512<F>(
    base: usize,
    count: usize,
    padded_dim: usize,
    n_blocks: usize,
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    r_l2: &[u32],
    q_padded: &[i16],
    q_sums: &[i32],
    q_l2: u64,
    doc_at: &F,
    out: &mut [(i64, u64)],
) where
    F: Fn(usize) -> usize,
{
    for (j, slot) in out[..count].iter_mut().enumerate() {
        let doc_idx = doc_at(base + j);
        let code_base = doc_idx * padded_dim;
        let blk_base = doc_idx * n_blocks;
        let v = score_doc_blocks_avx512(
            q_padded,
            &codes[code_base..code_base + padded_dim],
            &zps[blk_base..blk_base + n_blocks],
            &steps[blk_base..blk_base + n_blocks],
            q_sums,
        );
        *slot = (v, q_l2 * (r_l2[doc_idx] as u64));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_docs_tracked_avx2<F>(
    base: usize,
    count: usize,
    padded_dim: usize,
    n_blocks: usize,
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    r_l2: &[u32],
    q_padded: &[i16],
    q_sums: &[i32],
    q_l2: u64,
    doc_at: &F,
    out: &mut [(i64, u64)],
) where
    F: Fn(usize) -> usize,
{
    for (j, slot) in out[..count].iter_mut().enumerate() {
        let doc_idx = doc_at(base + j);
        let code_base = doc_idx * padded_dim;
        let blk_base = doc_idx * n_blocks;
        let v = score_doc_blocks_avx2(
            q_padded,
            &codes[code_base..code_base + padded_dim],
            &zps[blk_base..blk_base + n_blocks],
            &steps[blk_base..blk_base + n_blocks],
            q_sums,
        );
        *slot = (v, q_l2 * (r_l2[doc_idx] as u64));
    }
}

/// Portable scalar exact `i16 · i16 -> i64` dot product.
#[inline]
pub fn dot_i16_i16_scalar(a: &[i16], b: &[i16]) -> i64 {
    assert_eq!(a.len(), b.len());
    let mut acc: i64 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as i64) * (y as i64);
    }
    acc
}

/// Exact `i16 · i16 -> i64` dot product (NEON on `aarch64`, runtime AVX-512BW / AVX2 on `x86_64`).
#[inline]
pub fn dot_i16_i16(a: &[i16], b: &[i16]) -> i64 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets; lengths match.
        unsafe { dot_i16_i16_neon(a, b) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            // SAFETY: AVX-512F+BW verified at runtime; lengths match.
            unsafe { dot_i16_i16_avx512(a, b) }
        } else if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified at runtime; lengths match.
            unsafe { dot_i16_i16_avx2(a, b) }
        } else {
            dot_i16_i16_scalar(a, b)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_i16_i16_scalar(a, b)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_i16_i16_avx512(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::x86_64::*;

    let n = a.len();
    let mut i = 0usize;
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let min_i32 = _mm512_set1_epi32(i32::MIN);
    let mut ovf_count: i64 = 0;
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 32 <= n {
        let a0 = _mm512_loadu_si512(pa.add(i) as *const __m512i);
        let b0 = _mm512_loadu_si512(pb.add(i) as *const __m512i);
        // Note: a_k*b_k + a_{k+1}*b_{k+1} overflows i32 iff both pairs are (-32768, -32768),
        // wrapping +2^31 uniquely to i32::MIN. Counting i32::MIN lanes restores exact i64.
        let prod = _mm512_madd_epi16(a0, b0);
        ovf_count += _mm512_cmpeq_epi32_mask(prod, min_i32).count_ones() as i64;
        let lo64 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(prod));
        let hi64 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(prod, 1));
        acc0 = _mm512_add_epi64(acc0, lo64);
        acc1 = _mm512_add_epi64(acc1, hi64);
        i += 32;
    }

    let mut total = _mm512_reduce_add_epi64(_mm512_add_epi64(acc0, acc1)) + (ovf_count << 32);
    while i < n {
        total += (a[i] as i64) * (b[i] as i64);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i16_i16_avx2(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::x86_64::*;

    let n = a.len();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let min_i32 = _mm256_set1_epi32(i32::MIN);
    let mut ovf = _mm256_setzero_si256();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 16 <= n {
        let a0 = _mm256_loadu_si256(pa.add(i) as *const __m256i);
        let b0 = _mm256_loadu_si256(pb.add(i) as *const __m256i);
        let prod = _mm256_madd_epi16(a0, b0);
        // Only (+2^31) overflows signed 32-bit madd_epi16, wrapping uniquely to i32::MIN.
        let eq = _mm256_cmpeq_epi32(prod, min_i32);
        ovf = _mm256_sub_epi32(ovf, eq);
        let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
        let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
        acc0 = _mm256_add_epi64(acc0, lo64);
        acc1 = _mm256_add_epi64(acc1, hi64);
        i += 16;
    }

    let acc = _mm256_add_epi64(acc0, acc1);
    let mut tmp = [0i64; 4];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
    let mut ovf_lanes = [0u32; 8];
    _mm256_storeu_si256(ovf_lanes.as_mut_ptr() as *mut __m256i, ovf);
    let ovf_total: i64 = ovf_lanes.iter().map(|&x| x as i64).sum();
    let mut total = tmp[0] + tmp[1] + tmp[2] + tmp[3] + (ovf_total << 32);
    while i < n {
        total += (a[i] as i64) * (b[i] as i64);
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_i16_i16_neon(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::aarch64::*;

    let n = a.len();
    let mut i = 0usize;
    let mut acc0 = vdupq_n_s64(0);
    let mut acc1 = vdupq_n_s64(0);
    let mut acc2 = vdupq_n_s64(0);
    let mut acc3 = vdupq_n_s64(0);
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 32 <= n {
        let a0 = vld1q_s16(pa.add(i));
        let b0 = vld1q_s16(pb.add(i));
        let a1 = vld1q_s16(pa.add(i + 8));
        let b1 = vld1q_s16(pb.add(i + 8));
        let a2 = vld1q_s16(pa.add(i + 16));
        let b2 = vld1q_s16(pb.add(i + 16));
        let a3 = vld1q_s16(pa.add(i + 24));
        let b3 = vld1q_s16(pb.add(i + 24));

        let p0_lo = vmull_s16(vget_low_s16(a0), vget_low_s16(b0));
        let p0_hi = vmull_high_s16(a0, b0);
        let p1_lo = vmull_s16(vget_low_s16(a1), vget_low_s16(b1));
        let p1_hi = vmull_high_s16(a1, b1);
        let p2_lo = vmull_s16(vget_low_s16(a2), vget_low_s16(b2));
        let p2_hi = vmull_high_s16(a2, b2);
        let p3_lo = vmull_s16(vget_low_s16(a3), vget_low_s16(b3));
        let p3_hi = vmull_high_s16(a3, b3);

        acc0 = vpadalq_s32(acc0, p0_lo);
        acc1 = vpadalq_s32(acc1, p0_hi);
        acc2 = vpadalq_s32(acc2, p1_lo);
        acc3 = vpadalq_s32(acc3, p1_hi);
        acc0 = vpadalq_s32(acc0, p2_lo);
        acc1 = vpadalq_s32(acc1, p2_hi);
        acc2 = vpadalq_s32(acc2, p3_lo);
        acc3 = vpadalq_s32(acc3, p3_hi);

        i += 32;
    }

    while i + 16 <= n {
        let a0 = vld1q_s16(pa.add(i));
        let b0 = vld1q_s16(pb.add(i));
        let a1 = vld1q_s16(pa.add(i + 8));
        let b1 = vld1q_s16(pb.add(i + 8));

        acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a0), vget_low_s16(b0)));
        acc1 = vpadalq_s32(acc1, vmull_high_s16(a0, b0));
        acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a1), vget_low_s16(b1)));
        acc3 = vpadalq_s32(acc3, vmull_high_s16(a1, b1));

        i += 16;
    }

    let sum01 = vaddq_s64(acc0, acc1);
    let sum23 = vaddq_s64(acc2, acc3);
    let mut total = vaddvq_s64(vaddq_s64(sum01, sum23));
    while i < n {
        total += (a[i] as i64) * (b[i] as i64);
        i += 1;
    }
    total
}

/// Portable scalar exact `i16 · le_bytes_i16 -> i64` dot product.
#[inline]
pub fn dot_i16_le_bytes_scalar(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    assert_eq!(doc_le_bytes.len(), q.len() * 2);
    let mut acc: i64 = 0;
    for (&x, chunk) in q.iter().zip(doc_le_bytes.as_chunks::<2>().0.iter()) {
        acc += (x as i64) * (i16::from_le_bytes(*chunk) as i64);
    }
    acc
}

/// Zero-copy exact dot product between `q: &[i16]` and raw little-endian `i16` bytes (`mmap`).
#[inline]
pub fn dot_i16_le_bytes(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    assert_eq!(doc_le_bytes.len(), q.len() * 2);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON mandatory on aarch64, target is little-endian, and byte len == 2 * q.len().
        unsafe { dot_i16_le_bytes_neon(q, doc_le_bytes) }
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            unsafe { dot_i16_le_bytes_avx512(q, doc_le_bytes) }
        } else if std::is_x86_feature_detected!("avx2") {
            unsafe { dot_i16_le_bytes_avx2(q, doc_le_bytes) }
        } else {
            dot_i16_le_bytes_scalar(q, doc_le_bytes)
        }
    }
    #[cfg(not(all(
        target_endian = "little",
        any(target_arch = "aarch64", target_arch = "x86_64")
    )))]
    {
        dot_i16_le_bytes_scalar(q, doc_le_bytes)
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
unsafe fn dot_i16_le_bytes_neon(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::aarch64::*;

    let n = q.len();
    let mut i = 0usize;
    let mut acc0 = vdupq_n_s64(0);
    let mut acc1 = vdupq_n_s64(0);
    let mut acc2 = vdupq_n_s64(0);
    let mut acc3 = vdupq_n_s64(0);
    let pq = q.as_ptr();
    let pb = doc_le_bytes.as_ptr();

    while i + 32 <= n {
        let a0 = vld1q_s16(pq.add(i));
        let b0 = vreinterpretq_s16_u8(vld1q_u8(pb.add(i * 2)));
        let a1 = vld1q_s16(pq.add(i + 8));
        let b1 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 8) * 2)));
        let a2 = vld1q_s16(pq.add(i + 16));
        let b2 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 16) * 2)));
        let a3 = vld1q_s16(pq.add(i + 24));
        let b3 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 24) * 2)));

        acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a0), vget_low_s16(b0)));
        acc1 = vpadalq_s32(acc1, vmull_high_s16(a0, b0));
        acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a1), vget_low_s16(b1)));
        acc3 = vpadalq_s32(acc3, vmull_high_s16(a1, b1));
        acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a2), vget_low_s16(b2)));
        acc1 = vpadalq_s32(acc1, vmull_high_s16(a2, b2));
        acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a3), vget_low_s16(b3)));
        acc3 = vpadalq_s32(acc3, vmull_high_s16(a3, b3));

        i += 32;
    }

    while i + 16 <= n {
        let a0 = vld1q_s16(pq.add(i));
        let b0 = vreinterpretq_s16_u8(vld1q_u8(pb.add(i * 2)));
        let a1 = vld1q_s16(pq.add(i + 8));
        let b1 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 8) * 2)));

        acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a0), vget_low_s16(b0)));
        acc1 = vpadalq_s32(acc1, vmull_high_s16(a0, b0));
        acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a1), vget_low_s16(b1)));
        acc3 = vpadalq_s32(acc3, vmull_high_s16(a1, b1));

        i += 16;
    }

    let sum01 = vaddq_s64(acc0, acc1);
    let sum23 = vaddq_s64(acc2, acc3);
    let mut total = vaddvq_s64(vaddq_s64(sum01, sum23));
    while i < n {
        let v = i16::from_le_bytes([doc_le_bytes[i * 2], doc_le_bytes[i * 2 + 1]]);
        total += (q[i] as i64) * (v as i64);
        i += 1;
    }
    total
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_i16_le_bytes_avx512(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::x86_64::*;

    let n = q.len();
    let mut i = 0usize;
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let min_i32 = _mm512_set1_epi32(i32::MIN);
    let mut ovf_count: i64 = 0;
    let pq = q.as_ptr();
    let pb = doc_le_bytes.as_ptr();

    while i + 32 <= n {
        let a0 = _mm512_loadu_si512(pq.add(i) as *const __m512i);
        let b0 = _mm512_loadu_si512(pb.add(i * 2) as *const __m512i);
        let prod = _mm512_madd_epi16(a0, b0);
        ovf_count += _mm512_cmpeq_epi32_mask(prod, min_i32).count_ones() as i64;
        let lo64 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(prod));
        let hi64 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(prod, 1));
        acc0 = _mm512_add_epi64(acc0, lo64);
        acc1 = _mm512_add_epi64(acc1, hi64);
        i += 32;
    }

    let mut total = _mm512_reduce_add_epi64(_mm512_add_epi64(acc0, acc1)) + (ovf_count << 32);
    while i < n {
        let v = i16::from_le_bytes([doc_le_bytes[i * 2], doc_le_bytes[i * 2 + 1]]);
        total += (q[i] as i64) * (v as i64);
        i += 1;
    }
    total
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_i16_le_bytes_avx2(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::x86_64::*;

    let n = q.len();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let min_i32 = _mm256_set1_epi32(i32::MIN);
    let mut ovf = _mm256_setzero_si256();
    let pq = q.as_ptr();
    let pb = doc_le_bytes.as_ptr();

    while i + 16 <= n {
        let a0 = _mm256_loadu_si256(pq.add(i) as *const __m256i);
        let b0 = _mm256_loadu_si256(pb.add(i * 2) as *const __m256i);
        let prod = _mm256_madd_epi16(a0, b0);
        let eq = _mm256_cmpeq_epi32(prod, min_i32);
        ovf = _mm256_sub_epi32(ovf, eq);
        let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
        let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
        acc0 = _mm256_add_epi64(acc0, lo64);
        acc1 = _mm256_add_epi64(acc1, hi64);
        i += 16;
    }

    let acc = _mm256_add_epi64(acc0, acc1);
    let mut tmp = [0i64; 4];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
    let mut ovf_lanes = [0u32; 8];
    _mm256_storeu_si256(ovf_lanes.as_mut_ptr() as *mut __m256i, ovf);
    let ovf_total: i64 = ovf_lanes.iter().map(|&x| x as i64).sum();
    let mut total = tmp[0] + tmp[1] + tmp[2] + tmp[3] + (ovf_total << 32);
    while i < n {
        let v = i16::from_le_bytes([doc_le_bytes[i * 2], doc_le_bytes[i * 2 + 1]]);
        total += (q[i] as i64) * (v as i64);
        i += 1;
    }
    total
}
