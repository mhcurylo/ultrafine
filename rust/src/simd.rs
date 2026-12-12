//! Exact integer SIMD kernels (`aarch64` NEON, `x86_64` AVX-512BW / AVX2, + portable scalar fallback).
//!
//! All kernels are overflow-free across the full `i16` domain (`i16::MIN..=i16::MAX`) and `u8`
//! (`0..=255`), matching unbounded Lean 4 `Int` arithmetic bit-for-bit.

/// Number of documents packed into one vertical micro-block tile (`16`).
pub const TILE_DOCS: usize = 16;
/// Number of documents per cache-line-aligned vertical sub-stripe (`4`).
pub const SUBTILE_DOCS: usize = 4;
/// Number of 4-dim quads inside a 32-dim quantization block (`32 / 4 = 8`).
pub const QUADS_PER_BLOCK: usize = 8;
/// Byte size of one 4-doc × 32-dim sub-stripe (`128` bytes, 1 Apple Silicon cache line).
pub const SUBTILE_BLOCK_BYTES: usize = 128;
/// Byte size of one 16-doc × 32-dim tile (`512` bytes).
pub const TILE_BLOCK_BYTES: usize = 512;

/// Runtime-detected SIMD execution tier for inner scoring loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdTier {
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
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
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx512vnni")
            {
                Self::Avx512Vnni
            } else if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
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
            SimdTier::Avx512Vnni | SimdTier::Avx512 => unsafe {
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
#[inline]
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
        SimdTier::Avx512Vnni | SimdTier::Avx512 => unsafe {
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

// ============================================================================
// UFV3 Vertical Micro-Block Kernels (TILE_DOCS = 16, SUBTILE_DOCS = 4)
// ============================================================================

#[inline(always)]
pub(crate) fn tile_code_offset(
    tile: usize,
    n_blocks: usize,
    b: usize,
    lane: usize,
    g: usize,
) -> usize {
    let sub = lane >> 2;
    let d = lane & 3;
    ((tile * n_blocks + b) * 4 + sub) * SUBTILE_BLOCK_BYTES + g * 16 + d * 4
}

/// Portable scalar reference for scoring one 16-doc vertical tile using shifted `i8` codes
/// (`c_s = (c_u8 as i32 - 128) as i8`) and per-block symmetric `i8` query quantization.
///
/// Matches [`score_tile_sdot`] bit-for-bit across the entire valid `i8`/`i16`/`u16` domain
/// provided `bias_128[b] == 128 * sum_{j=0..32} q_i8[b*32 + j]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_tile_sdot_scalar(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);

    out.fill(0);
    for b in 0..n_blocks {
        let q_blk = &q_i8[b * 32..(b + 1) * 32];
        let qsum = qhat_sums[b] as i64;
        let bias = bias_128[b];
        let qscale = q_scales[b];
        let meta_base = b * TILE_DOCS;
        let code_blk_base = b * TILE_BLOCK_BYTES;

        for lane in 0..TILE_DOCS {
            let sub = lane >> 2;
            let d = lane & 3;
            let sub_base = code_blk_base + sub * SUBTILE_BLOCK_BYTES + d * 4;
            let mut dot_s: i32 = 0;
            for g in 0..QUADS_PER_BLOCK {
                let c_off = sub_base + g * 16;
                let q_off = g * 4;
                for k in 0..4 {
                    dot_s += (q_blk[q_off + k] as i32) * (tile_codes[c_off + k] as i32);
                }
            }
            let scaled_dot = (dot_s + bias) * qscale;
            let zp = tile_zps[meta_base + lane] as i64;
            let step = tile_steps[meta_base + lane] as i64;
            out[lane] += zp * qsum + step * (scaled_dot as i64);
        }
    }
}

/// Score one 16-doc vertical tile using the highest available SIMD `SDOT`/`VPDPBUSD`/AVX2 tier.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_tile_sdot(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_quads.len(), n_blocks * QUADS_PER_BLOCK);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);

    match SimdTier::detect() {
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => unsafe {
            score_tile_sdot_neon_dispatch(
                n_blocks, tile_codes, tile_zps, tile_steps, q_i8, q_quads, q_scales, qhat_sums,
                bias_128, out,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni => unsafe {
            score_tile_sdot_avx512vnni(
                n_blocks, tile_codes, tile_zps, tile_steps, q_quads, q_scales, qhat_sums, out,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512 | SimdTier::Avx2 => unsafe {
            score_tile_sdot_avx2(
                n_blocks, tile_codes, tile_zps, tile_steps, q_quads, q_scales, qhat_sums, bias_128,
                out,
            );
        },
        SimdTier::Scalar => score_tile_sdot_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, q_i8, q_scales, qhat_sums, bias_128, out,
        ),
    }
}

/// Portable scalar reference for scoring one 4-doc vertical sub-stripe (`sub in 0..4`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_subtile4_sdot_scalar(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) {
    assert!(sub < 4);
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);

    out.fill(0);
    for b in 0..n_blocks {
        let q_blk = &q_i8[b * 32..(b + 1) * 32];
        let qsum = qhat_sums[b] as i64;
        let bias = bias_128[b];
        let qscale = q_scales[b];
        let meta_base = b * TILE_DOCS + sub * SUBTILE_DOCS;
        let sub_base = b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES;

        for d in 0..SUBTILE_DOCS {
            let mut dot_s: i32 = 0;
            for g in 0..QUADS_PER_BLOCK {
                let c_off = sub_base + g * 16 + d * 4;
                let q_off = g * 4;
                for k in 0..4 {
                    dot_s += (q_blk[q_off + k] as i32) * (tile_codes[c_off + k] as i32);
                }
            }
            let scaled_dot = (dot_s + bias) * qscale;
            let zp = tile_zps[meta_base + d] as i64;
            let step = tile_steps[meta_base + d] as i64;
            out[d] += zp * qsum + step * (scaled_dot as i64);
        }
    }
}

/// Score one 4-doc vertical sub-stripe (`sub in 0..4`) touching only 128 B/block.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_subtile4_sdot(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) {
    assert!(sub < 4);
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_quads.len(), n_blocks * QUADS_PER_BLOCK);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);

    match SimdTier::detect() {
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => unsafe {
            score_subtile4_sdot_neon_dispatch(
                n_blocks, tile_codes, tile_zps, tile_steps, sub, q_i8, q_quads, q_scales,
                qhat_sums, bias_128, out,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni => unsafe {
            score_subtile4_sdot_avx512vnni(
                n_blocks, tile_codes, tile_zps, tile_steps, sub, q_quads, q_scales, qhat_sums, out,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512 | SimdTier::Avx2 => unsafe {
            score_subtile4_sdot_avx2(
                n_blocks, tile_codes, tile_zps, tile_steps, sub, q_quads, q_scales, qhat_sums,
                bias_128, out,
            );
        },
        SimdTier::Scalar => score_subtile4_sdot_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, sub, q_i8, q_scales, qhat_sums, bias_128,
            out,
        ),
    }
}

/// Portable scalar reference for scoring a single document `(lane in 0..16)` inside a tile
/// using `q_i8` (touches only its 128-byte sub-stripe per block).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_doc_in_tile_sdot_scalar(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
) -> i64 {
    assert!(lane < TILE_DOCS);
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);

    let sub = lane >> 2;
    let d = lane & 3;
    let mut acc: i64 = 0;
    for b in 0..n_blocks {
        let q_blk = &q_i8[b * 32..(b + 1) * 32];
        let sub_base = b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES + d * 4;
        let mut dot_s: i32 = 0;
        for g in 0..QUADS_PER_BLOCK {
            let c_off = sub_base + g * 16;
            let q_off = g * 4;
            for k in 0..4 {
                dot_s += (q_blk[q_off + k] as i32) * (tile_codes[c_off + k] as i32);
            }
        }
        let scaled_dot = (dot_s + bias_128[b]) * q_scales[b];
        let meta_idx = b * TILE_DOCS + lane;
        acc += (tile_zps[meta_idx] as i64) * (qhat_sums[b] as i64)
            + (tile_steps[meta_idx] as i64) * (scaled_dot as i64);
    }
    acc
}

/// Score a single document `(lane in 0..16)` inside a tile using `q_i8` via SIMD.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_doc_in_tile_sdot(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
) -> i64 {
    assert!(lane < TILE_DOCS);
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);

    match SimdTier::detect() {
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => unsafe {
            score_doc_in_tile_sdot_neon_dispatch(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums,
                bias_128,
            )
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni => unsafe {
            score_doc_in_tile_sdot_avx512vnni(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums,
            )
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512 | SimdTier::Avx2 => unsafe {
            score_doc_in_tile_sdot_avx2(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums,
                bias_128,
            )
        },
        SimdTier::Scalar => score_doc_in_tile_sdot_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums, bias_128,
        ),
    }
}

/// Portable scalar reference for exact-`q_i16` single-document scoring inside a vertical tile
/// (recovers `c_u8 = (c_s as u8) ^ 0x80` for Stage-1.5 exact-query refinement).
#[inline]
pub fn score_doc_in_tile_i16_scalar(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_padded: &[i16],
    q_sums: &[i32],
) -> i64 {
    assert!(lane < TILE_DOCS);
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_padded.len(), n_blocks * 32);
    assert_eq!(q_sums.len(), n_blocks);

    let sub = lane >> 2;
    let d = lane & 3;
    let mut val: i64 = 0;
    for b in 0..n_blocks {
        let q_blk = &q_padded[b * 32..(b + 1) * 32];
        let sub_base = b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES + d * 4;
        let mut dot_b: i32 = 0;
        for g in 0..QUADS_PER_BLOCK {
            let c_off = sub_base + g * 16;
            let q_off = g * 4;
            for k in 0..4 {
                let c_u8 = (tile_codes[c_off + k] as u8) ^ 0x80;
                dot_b += (q_blk[q_off + k] as i32) * (c_u8 as i32);
            }
        }
        let meta_idx = b * TILE_DOCS + lane;
        val += (tile_zps[meta_idx] as i64) * (q_sums[b] as i64)
            + (tile_steps[meta_idx] as i64) * (dot_b as i64);
    }
    val
}

/// Exact-`q_i16` single-document scoring inside a vertical tile (SIMD accelerated).
#[inline]
pub fn score_doc_in_tile_i16(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_padded: &[i16],
    q_sums: &[i32],
) -> i64 {
    assert!(lane < TILE_DOCS);
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_padded.len(), n_blocks * 32);
    assert_eq!(q_sums.len(), n_blocks);

    match SimdTier::detect() {
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => unsafe {
            score_doc_in_tile_i16_neon(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_padded, q_sums,
            )
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni | SimdTier::Avx512 => unsafe {
            score_doc_in_tile_i16_avx512(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_padded, q_sums,
            )
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx2 => unsafe {
            score_doc_in_tile_i16_avx2(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_padded, q_sums,
            )
        },
        SimdTier::Scalar => score_doc_in_tile_i16_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, lane, q_padded, q_sums,
        ),
    }
}

/// Score a contiguous range of full-corpus tiles `[start_tile .. start_tile + n_tiles)` into `out`
/// (`valid_docs <= n_tiles * TILE_DOCS`) with a pre-detected `SimdTier`.
#[allow(clippy::too_many_arguments)]
pub fn score_tiles_tracked_with_tier(
    tier: SimdTier,
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    assert_eq!(out.len(), valid_docs);
    assert!(valid_docs <= n_tiles * TILE_DOCS);
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_quads.len(), n_blocks * QUADS_PER_BLOCK);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);
    if valid_docs == 0 {
        return;
    }

    let tile_code_stride = n_blocks * TILE_BLOCK_BYTES;
    let tile_meta_stride = n_blocks * TILE_DOCS;

    match tier {
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => unsafe {
            score_tiles_tracked_neon_dispatch(
                start_tile,
                n_tiles,
                valid_docs,
                n_blocks,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q_i8,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                q_l2,
                q_res_l2,
                out,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni => unsafe {
            score_tiles_tracked_avx512vnni(
                start_tile,
                n_tiles,
                valid_docs,
                n_blocks,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q_quads,
                q_scales,
                qhat_sums,
                q_l2,
                q_res_l2,
                out,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512 | SimdTier::Avx2 => unsafe {
            score_tiles_tracked_avx2(
                start_tile,
                n_tiles,
                valid_docs,
                n_blocks,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                q_l2,
                q_res_l2,
                out,
            );
        },
        SimdTier::Scalar => {
            let mut tile_vals = [0i64; TILE_DOCS];
            for t in 0..n_tiles {
                let tile = start_tile + t;
                let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
                let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                score_tile_sdot_scalar(
                    n_blocks,
                    tc,
                    tz,
                    ts,
                    q_i8,
                    q_scales,
                    qhat_sums,
                    bias_128,
                    &mut tile_vals,
                );
                let out_off = t * TILE_DOCS;
                let doc_base = tile * TILE_DOCS;
                let take = (valid_docs - out_off).min(TILE_DOCS);
                for lane in 0..take {
                    let doc_idx = doc_base + lane;
                    let err = q_res_l2 * (d_hat_l2[doc_idx] as u64) + q_l2 * (r_l2[doc_idx] as u64);
                    out[out_off + lane] = (tile_vals[lane], err);
                }
            }
        }
    }
}

/// Score a filtered slice `allowed_ids[base..base + count]` by coalescing consecutive IDs within
/// the same 16-doc tile or 4-doc sub-stripe and dispatching sparse outliers to `score_doc_in_tile_sdot`.
#[allow(clippy::too_many_arguments)]
pub fn score_filtered_tracked_with_tier(
    tier: SimdTier,
    allowed_ids: &[usize],
    base: usize,
    count: usize,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    assert!(out.len() >= count);
    assert!(base + count <= allowed_ids.len());
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_quads.len(), n_blocks * QUADS_PER_BLOCK);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);
    if count == 0 {
        return;
    }

    let ids = &allowed_ids[base..base + count];
    let tile_code_stride = n_blocks * TILE_BLOCK_BYTES;
    let tile_meta_stride = n_blocks * TILE_DOCS;

    match tier {
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => unsafe {
            score_filtered_tracked_neon_dispatch(
                ids,
                n_blocks,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q_i8,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                q_l2,
                q_res_l2,
                &mut out[..count],
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni => unsafe {
            score_filtered_tracked_avx512vnni(
                ids,
                n_blocks,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q_i8,
                q_quads,
                q_scales,
                qhat_sums,
                q_l2,
                q_res_l2,
                &mut out[..count],
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512 | SimdTier::Avx2 => unsafe {
            score_filtered_tracked_avx2(
                ids,
                n_blocks,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q_i8,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                q_l2,
                q_res_l2,
                &mut out[..count],
            );
        },
        SimdTier::Scalar => {
            let mut tile_vals = [0i64; TILE_DOCS];
            let mut sub_vals = [0i64; SUBTILE_DOCS];
            let mut pos = 0usize;
            while pos < count {
                let first_id = ids[pos];
                let tile = first_id / TILE_DOCS;
                let mut run = 1usize;
                while pos + run < count && (ids[pos + run] / TILE_DOCS) == tile {
                    run += 1;
                }
                let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
                let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                if run >= 4 {
                    score_tile_sdot_scalar(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        q_i8,
                        q_scales,
                        qhat_sums,
                        bias_128,
                        &mut tile_vals,
                    );
                    for r in 0..run {
                        let id = ids[pos + r];
                        let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                        out[pos + r] = (tile_vals[id % TILE_DOCS], err);
                    }
                    pos += run;
                } else {
                    let sub_id = first_id / SUBTILE_DOCS;
                    let mut sub_run = 1usize;
                    while pos + sub_run < count && (ids[pos + sub_run] / SUBTILE_DOCS) == sub_id {
                        sub_run += 1;
                    }
                    if sub_run >= 2 {
                        let sub = (first_id % TILE_DOCS) / SUBTILE_DOCS;
                        score_subtile4_sdot_scalar(
                            n_blocks,
                            tc,
                            tz,
                            ts,
                            sub,
                            q_i8,
                            q_scales,
                            qhat_sums,
                            bias_128,
                            &mut sub_vals,
                        );
                        for r in 0..sub_run {
                            let id = ids[pos + r];
                            let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                            out[pos + r] = (sub_vals[id % SUBTILE_DOCS], err);
                        }
                        pos += sub_run;
                    } else {
                        let lane = first_id % TILE_DOCS;
                        let v = score_doc_in_tile_sdot_scalar(
                            n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums, bias_128,
                        );
                        let err =
                            q_res_l2 * (d_hat_l2[first_id] as u64) + q_l2 * (r_l2[first_id] as u64);
                        out[pos] = (v, err);
                        pos += 1;
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// aarch64 NEON (`dotprod` `vdotq_s32`) Vertical Tile Kernels
// ----------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
#[inline]
unsafe fn score_tile_sdot_neon_dotprod(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    use core::arch::aarch64::*;

    let mut acc00 = vdupq_n_s64(0);
    let mut acc01 = vdupq_n_s64(0);
    let mut acc10 = vdupq_n_s64(0);
    let mut acc11 = vdupq_n_s64(0);
    let mut acc20 = vdupq_n_s64(0);
    let mut acc21 = vdupq_n_s64(0);
    let mut acc30 = vdupq_n_s64(0);
    let mut acc31 = vdupq_n_s64(0);

    let cp_base = tile_codes.as_ptr();
    let zp_base = tile_zps.as_ptr();
    let sp_base = tile_steps.as_ptr();
    let qq_base = q_quads.as_ptr();

    for b in 0..n_blocks {
        let p0 = cp_base.add(b * TILE_BLOCK_BYTES);
        let p1 = p0.add(SUBTILE_BLOCK_BYTES);
        let p2 = p0.add(2 * SUBTILE_BLOCK_BYTES);
        let p3 = p0.add(3 * SUBTILE_BLOCK_BYTES);
        let qq = qq_base.add(b * QUADS_PER_BLOCK);

        let mut a0 = vdupq_n_s32(0);
        let mut a1 = vdupq_n_s32(0);
        let mut a2 = vdupq_n_s32(0);
        let mut a3 = vdupq_n_s32(0);
        let mut b0 = vdupq_n_s32(0);
        let mut b1 = vdupq_n_s32(0);
        let mut b2 = vdupq_n_s32(0);
        let mut b3 = vdupq_n_s32(0);

        for g in 0..4usize {
            let ge = g * 2;
            let go = ge + 1;
            let q_e = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(ge)));
            let q_o = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(go)));
            let off_e = ge * 16;
            let off_o = go * 16;

            a0 = vdotq_s32(a0, vld1q_s8(p0.add(off_e)), q_e);
            a1 = vdotq_s32(a1, vld1q_s8(p1.add(off_e)), q_e);
            a2 = vdotq_s32(a2, vld1q_s8(p2.add(off_e)), q_e);
            a3 = vdotq_s32(a3, vld1q_s8(p3.add(off_e)), q_e);

            b0 = vdotq_s32(b0, vld1q_s8(p0.add(off_o)), q_o);
            b1 = vdotq_s32(b1, vld1q_s8(p1.add(off_o)), q_o);
            b2 = vdotq_s32(b2, vld1q_s8(p2.add(off_o)), q_o);
            b3 = vdotq_s32(b3, vld1q_s8(p3.add(off_o)), q_o);
        }

        let bias_v = vdupq_n_s32(*bias_128.get_unchecked(b));
        let qscale = *q_scales.get_unchecked(b);
        let qsum_v = vdupq_n_s32(*qhat_sums.get_unchecked(b));
        let qsum_lo = vget_low_s32(qsum_v);

        let d0 = vmulq_n_s32(vaddq_s32(vaddq_s32(a0, b0), bias_v), qscale);
        let d1 = vmulq_n_s32(vaddq_s32(vaddq_s32(a1, b1), bias_v), qscale);
        let d2 = vmulq_n_s32(vaddq_s32(vaddq_s32(a2, b2), bias_v), qscale);
        let d3 = vmulq_n_s32(vaddq_s32(vaddq_s32(a3, b3), bias_v), qscale);

        let meta_off = b * TILE_DOCS;
        let z01 = vld1q_s16(zp_base.add(meta_off));
        let z23 = vld1q_s16(zp_base.add(meta_off + 8));
        let s01 = vld1q_u16(sp_base.add(meta_off));
        let s23 = vld1q_u16(sp_base.add(meta_off + 8));

        let zp0 = vmovl_s16(vget_low_s16(z01));
        let zp1 = vmovl_high_s16(z01);
        let zp2 = vmovl_s16(vget_low_s16(z23));
        let zp3 = vmovl_high_s16(z23);

        let st0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s01)));
        let st1 = vreinterpretq_s32_u32(vmovl_high_u16(s01));
        let st2 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s23)));
        let st3 = vreinterpretq_s32_u32(vmovl_high_u16(s23));

        acc00 = vmlal_s32(acc00, vget_low_s32(zp0), qsum_lo);
        acc01 = vmlal_high_s32(acc01, zp0, qsum_v);
        acc00 = vmlal_s32(acc00, vget_low_s32(st0), vget_low_s32(d0));
        acc01 = vmlal_high_s32(acc01, st0, d0);

        acc10 = vmlal_s32(acc10, vget_low_s32(zp1), qsum_lo);
        acc11 = vmlal_high_s32(acc11, zp1, qsum_v);
        acc10 = vmlal_s32(acc10, vget_low_s32(st1), vget_low_s32(d1));
        acc11 = vmlal_high_s32(acc11, st1, d1);

        acc20 = vmlal_s32(acc20, vget_low_s32(zp2), qsum_lo);
        acc21 = vmlal_high_s32(acc21, zp2, qsum_v);
        acc20 = vmlal_s32(acc20, vget_low_s32(st2), vget_low_s32(d2));
        acc21 = vmlal_high_s32(acc21, st2, d2);

        acc30 = vmlal_s32(acc30, vget_low_s32(zp3), qsum_lo);
        acc31 = vmlal_high_s32(acc31, zp3, qsum_v);
        acc30 = vmlal_s32(acc30, vget_low_s32(st3), vget_low_s32(d3));
        acc31 = vmlal_high_s32(acc31, st3, d3);
    }

    let op = out.as_mut_ptr();
    vst1q_s64(op, acc00);
    vst1q_s64(op.add(2), acc01);
    vst1q_s64(op.add(4), acc10);
    vst1q_s64(op.add(6), acc11);
    vst1q_s64(op.add(8), acc20);
    vst1q_s64(op.add(10), acc21);
    vst1q_s64(op.add(12), acc30);
    vst1q_s64(op.add(14), acc31);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
#[inline]
unsafe fn score_subtile4_sdot_neon_dotprod(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) {
    use core::arch::aarch64::*;

    let mut acc0 = vdupq_n_s64(0);
    let mut acc1 = vdupq_n_s64(0);
    let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES);
    let zp_base = tile_zps.as_ptr().add(sub * SUBTILE_DOCS);
    let sp_base = tile_steps.as_ptr().add(sub * SUBTILE_DOCS);
    let qq_base = q_quads.as_ptr();

    for b in 0..n_blocks {
        let p = cp_base.add(b * TILE_BLOCK_BYTES);
        let qq = qq_base.add(b * QUADS_PER_BLOCK);
        let mut a = vdupq_n_s32(0);
        let mut c = vdupq_n_s32(0);

        for g in 0..4usize {
            let ge = g * 2;
            let go = ge + 1;
            let q_e = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(ge)));
            let q_o = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(go)));
            a = vdotq_s32(a, vld1q_s8(p.add(ge * 16)), q_e);
            c = vdotq_s32(c, vld1q_s8(p.add(go * 16)), q_o);
        }

        let bias_v = vdupq_n_s32(*bias_128.get_unchecked(b));
        let sd = vmulq_n_s32(
            vaddq_s32(vaddq_s32(a, c), bias_v),
            *q_scales.get_unchecked(b),
        );
        let qsum_v = vdupq_n_s32(*qhat_sums.get_unchecked(b));

        let meta_off = b * TILE_DOCS;
        let z4 = vld1_s16(zp_base.add(meta_off));
        let s4 = vld1_u16(sp_base.add(meta_off));
        let zp = vmovl_s16(z4);
        let st = vreinterpretq_s32_u32(vmovl_u16(s4));

        acc0 = vmlal_s32(acc0, vget_low_s32(zp), vget_low_s32(qsum_v));
        acc1 = vmlal_high_s32(acc1, zp, qsum_v);
        acc0 = vmlal_s32(acc0, vget_low_s32(st), vget_low_s32(sd));
        acc1 = vmlal_high_s32(acc1, st, sd);
    }

    vst1q_s64(out.as_mut_ptr(), acc0);
    vst1q_s64(out.as_mut_ptr().add(2), acc1);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
#[inline]
unsafe fn score_doc_in_tile_sdot_neon_dotprod(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
) -> i64 {
    use core::arch::aarch64::*;

    let sub = lane >> 2;
    let d = lane & 3;
    let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
    let zp_base = tile_zps.as_ptr().add(lane);
    let sp_base = tile_steps.as_ptr().add(lane);
    let qp_base = q_i8.as_ptr();

    let mut acc: i64 = 0;
    for b in 0..n_blocks {
        let p = cp_base.add(b * TILE_BLOCK_BYTES);
        let c0 = core::ptr::read_unaligned(p as *const i32);
        let c1 = core::ptr::read_unaligned(p.add(16) as *const i32);
        let c2 = core::ptr::read_unaligned(p.add(32) as *const i32);
        let c3 = core::ptr::read_unaligned(p.add(48) as *const i32);
        let c4 = core::ptr::read_unaligned(p.add(64) as *const i32);
        let c5 = core::ptr::read_unaligned(p.add(80) as *const i32);
        let c6 = core::ptr::read_unaligned(p.add(96) as *const i32);
        let c7 = core::ptr::read_unaligned(p.add(112) as *const i32);

        let v_lo = vld1q_s32([c0, c1, c2, c3].as_ptr());
        let v_hi = vld1q_s32([c4, c5, c6, c7].as_ptr());
        let qp = qp_base.add(b * 32);
        let q_lo = vld1q_s8(qp);
        let q_hi = vld1q_s8(qp.add(16));

        let dot_v = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_s32(v_lo), q_lo),
            vreinterpretq_s8_s32(v_hi),
            q_hi,
        );
        let dot_s = vaddvq_s32(dot_v);
        let scaled_dot = (dot_s + *bias_128.get_unchecked(b)) * *q_scales.get_unchecked(b);
        let meta_off = b * TILE_DOCS;
        acc += (*zp_base.add(meta_off) as i64) * (*qhat_sums.get_unchecked(b) as i64)
            + (*sp_base.add(meta_off) as i64) * (scaled_dot as i64);
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn score_doc_in_tile_i16_neon(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_padded: &[i16],
    q_sums: &[i32],
) -> i64 {
    use core::arch::aarch64::*;

    let sub = lane >> 2;
    let d = lane & 3;
    let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
    let zp_base = tile_zps.as_ptr().add(lane);
    let sp_base = tile_steps.as_ptr().add(lane);
    let qp_base = q_padded.as_ptr();
    let mask_80 = vdupq_n_u8(0x80);

    let mut val: i64 = 0;
    for b in 0..n_blocks {
        let p = cp_base.add(b * TILE_BLOCK_BYTES);
        let c0 = core::ptr::read_unaligned(p as *const i32);
        let c1 = core::ptr::read_unaligned(p.add(16) as *const i32);
        let c2 = core::ptr::read_unaligned(p.add(32) as *const i32);
        let c3 = core::ptr::read_unaligned(p.add(48) as *const i32);
        let c4 = core::ptr::read_unaligned(p.add(64) as *const i32);
        let c5 = core::ptr::read_unaligned(p.add(80) as *const i32);
        let c6 = core::ptr::read_unaligned(p.add(96) as *const i32);
        let c7 = core::ptr::read_unaligned(p.add(112) as *const i32);

        let d0 = veorq_u8(
            vreinterpretq_u8_s32(vld1q_s32([c0, c1, c2, c3].as_ptr())),
            mask_80,
        );
        let d1 = veorq_u8(
            vreinterpretq_u8_s32(vld1q_s32([c4, c5, c6, c7].as_ptr())),
            mask_80,
        );

        let d0_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(d0)));
        let d0_hi = vreinterpretq_s16_u16(vmovl_high_u8(d0));
        let d1_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(d1)));
        let d1_hi = vreinterpretq_s16_u16(vmovl_high_u8(d1));

        let qp = qp_base.add(b * 32);
        let q0 = vld1q_s16(qp);
        let q1 = vld1q_s16(qp.add(8));
        let q2 = vld1q_s16(qp.add(16));
        let q3 = vld1q_s16(qp.add(24));

        let mut acc0 = vmull_s16(vget_low_s16(q0), vget_low_s16(d0_lo));
        let mut acc1 = vmull_high_s16(q0, d0_lo);
        acc0 = vmlal_s16(acc0, vget_low_s16(q1), vget_low_s16(d0_hi));
        acc1 = vmlal_high_s16(acc1, q1, d0_hi);
        acc0 = vmlal_s16(acc0, vget_low_s16(q2), vget_low_s16(d1_lo));
        acc1 = vmlal_high_s16(acc1, q2, d1_lo);
        acc0 = vmlal_s16(acc0, vget_low_s16(q3), vget_low_s16(d1_hi));
        acc1 = vmlal_high_s16(acc1, q3, d1_hi);

        let dot_b = vaddvq_s32(vaddq_s32(acc0, acc1));
        let meta_off = b * TILE_DOCS;
        val += (*zp_base.add(meta_off) as i64) * (*q_sums.get_unchecked(b) as i64)
            + (*sp_base.add(meta_off) as i64) * (dot_b as i64);
    }
    val
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_tiles_tracked_neon_dotprod(
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    let mut tile_vals = [0i64; TILE_DOCS];
    for t in 0..n_tiles {
        let tile = start_tile + t;
        let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
        let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        score_tile_sdot_neon_dotprod(
            n_blocks,
            tc,
            tz,
            ts,
            q_quads,
            q_scales,
            qhat_sums,
            bias_128,
            &mut tile_vals,
        );
        let out_off = t * TILE_DOCS;
        let doc_base = tile * TILE_DOCS;
        let take = (valid_docs - out_off).min(TILE_DOCS);
        for (lane, &tv) in tile_vals.iter().enumerate().take(take) {
            let doc_idx = doc_base + lane;
            let err = q_res_l2 * (*d_hat_l2.get_unchecked(doc_idx) as u64)
                + q_l2 * (*r_l2.get_unchecked(doc_idx) as u64);
            *out.get_unchecked_mut(out_off + lane) = (tv, err);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_filtered_tracked_neon_dotprod(
    ids: &[usize],
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    let count = ids.len();
    let mut tile_vals = [0i64; TILE_DOCS];
    let mut sub_vals = [0i64; SUBTILE_DOCS];
    let mut pos = 0usize;
    while pos < count {
        let first_id = ids[pos];
        let tile = first_id / TILE_DOCS;
        let mut run = 1usize;
        while pos + run < count && (ids[pos + run] / TILE_DOCS) == tile {
            run += 1;
        }
        let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
        let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        if run >= 4 {
            score_tile_sdot_neon_dotprod(
                n_blocks,
                tc,
                tz,
                ts,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                &mut tile_vals,
            );
            for r in 0..run {
                let id = ids[pos + r];
                let err = q_res_l2 * (*d_hat_l2.get_unchecked(id) as u64)
                    + q_l2 * (*r_l2.get_unchecked(id) as u64);
                out[pos + r] = (tile_vals[id % TILE_DOCS], err);
            }
            pos += run;
        } else {
            let sub_id = first_id / SUBTILE_DOCS;
            let mut sub_run = 1usize;
            while pos + sub_run < count && (ids[pos + sub_run] / SUBTILE_DOCS) == sub_id {
                sub_run += 1;
            }
            if sub_run >= 2 {
                let sub = (first_id % TILE_DOCS) / SUBTILE_DOCS;
                score_subtile4_sdot_neon_dotprod(
                    n_blocks,
                    tc,
                    tz,
                    ts,
                    sub,
                    q_quads,
                    q_scales,
                    qhat_sums,
                    bias_128,
                    &mut sub_vals,
                );
                for r in 0..sub_run {
                    let id = ids[pos + r];
                    let err = q_res_l2 * (*d_hat_l2.get_unchecked(id) as u64)
                        + q_l2 * (*r_l2.get_unchecked(id) as u64);
                    out[pos + r] = (sub_vals[id % SUBTILE_DOCS], err);
                }
                pos += sub_run;
            } else {
                let lane = first_id % TILE_DOCS;
                let v = score_doc_in_tile_sdot_neon_dotprod(
                    n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums, bias_128,
                );
                let err = q_res_l2 * (*d_hat_l2.get_unchecked(first_id) as u64)
                    + q_l2 * (*r_l2.get_unchecked(first_id) as u64);
                out[pos] = (v, err);
                pos += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_tile_sdot_neon_dispatch(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    #[cfg(target_feature = "dotprod")]
    {
        let _ = q_i8;
        score_tile_sdot_neon_dotprod(
            n_blocks, tile_codes, tile_zps, tile_steps, q_quads, q_scales, qhat_sums, bias_128, out,
        );
    }
    #[cfg(not(target_feature = "dotprod"))]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            score_tile_sdot_neon_dotprod(
                n_blocks, tile_codes, tile_zps, tile_steps, q_quads, q_scales, qhat_sums, bias_128,
                out,
            );
        } else {
            let _ = q_quads;
            score_tile_sdot_scalar(
                n_blocks, tile_codes, tile_zps, tile_steps, q_i8, q_scales, qhat_sums, bias_128,
                out,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_subtile4_sdot_neon_dispatch(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) {
    #[cfg(target_feature = "dotprod")]
    {
        let _ = q_i8;
        score_subtile4_sdot_neon_dotprod(
            n_blocks, tile_codes, tile_zps, tile_steps, sub, q_quads, q_scales, qhat_sums,
            bias_128, out,
        );
    }
    #[cfg(not(target_feature = "dotprod"))]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            score_subtile4_sdot_neon_dotprod(
                n_blocks, tile_codes, tile_zps, tile_steps, sub, q_quads, q_scales, qhat_sums,
                bias_128, out,
            );
        } else {
            let _ = q_quads;
            score_subtile4_sdot_scalar(
                n_blocks, tile_codes, tile_zps, tile_steps, sub, q_i8, q_scales, qhat_sums,
                bias_128, out,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_doc_in_tile_sdot_neon_dispatch(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
) -> i64 {
    #[cfg(target_feature = "dotprod")]
    {
        score_doc_in_tile_sdot_neon_dotprod(
            n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums, bias_128,
        )
    }
    #[cfg(not(target_feature = "dotprod"))]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            score_doc_in_tile_sdot_neon_dotprod(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums,
                bias_128,
            )
        } else {
            score_doc_in_tile_sdot_scalar(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums,
                bias_128,
            )
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_tiles_tracked_neon_dispatch(
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    #[cfg(target_feature = "dotprod")]
    {
        let _ = q_i8;
        score_tiles_tracked_neon_dotprod(
            start_tile,
            n_tiles,
            valid_docs,
            n_blocks,
            tile_code_stride,
            tile_meta_stride,
            tile_codes,
            tile_zps,
            tile_steps,
            r_l2,
            d_hat_l2,
            q_quads,
            q_scales,
            qhat_sums,
            bias_128,
            q_l2,
            q_res_l2,
            out,
        );
    }
    #[cfg(not(target_feature = "dotprod"))]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            score_tiles_tracked_neon_dotprod(
                start_tile,
                n_tiles,
                valid_docs,
                n_blocks,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                q_l2,
                q_res_l2,
                out,
            );
        } else {
            let _ = q_quads;
            let mut tile_vals = [0i64; TILE_DOCS];
            for t in 0..n_tiles {
                let tile = start_tile + t;
                let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
                let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                score_tile_sdot_scalar(
                    n_blocks,
                    tc,
                    tz,
                    ts,
                    q_i8,
                    q_scales,
                    qhat_sums,
                    bias_128,
                    &mut tile_vals,
                );
                let out_off = t * TILE_DOCS;
                let doc_base = tile * TILE_DOCS;
                let take = (valid_docs - out_off).min(TILE_DOCS);
                for lane in 0..take {
                    let doc_idx = doc_base + lane;
                    let err = q_res_l2 * (d_hat_l2[doc_idx] as u64) + q_l2 * (r_l2[doc_idx] as u64);
                    out[out_off + lane] = (tile_vals[lane], err);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_filtered_tracked_neon_dispatch(
    ids: &[usize],
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    #[cfg(target_feature = "dotprod")]
    {
        score_filtered_tracked_neon_dotprod(
            ids,
            n_blocks,
            tile_code_stride,
            tile_meta_stride,
            tile_codes,
            tile_zps,
            tile_steps,
            r_l2,
            d_hat_l2,
            q_i8,
            q_quads,
            q_scales,
            qhat_sums,
            bias_128,
            q_l2,
            q_res_l2,
            out,
        );
    }
    #[cfg(not(target_feature = "dotprod"))]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            score_filtered_tracked_neon_dotprod(
                ids,
                n_blocks,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q_i8,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                q_l2,
                q_res_l2,
                out,
            );
        } else {
            let _ = q_quads;
            for (pos, &id) in ids.iter().enumerate() {
                let tile = id / TILE_DOCS;
                let lane = id % TILE_DOCS;
                let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
                let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                let v = score_doc_in_tile_sdot_scalar(
                    n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums, bias_128,
                );
                let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                out[pos] = (v, err);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// x86_64 AVX-512 VNNI (`_mm512_dpbusd_epi32`) & AVX2 Vertical Tile Kernels
// ----------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn m512_q_quads(q0: i32, q1: i32, q2: i32, q3: i32) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;
    let mut v = _mm512_castsi128_si512(_mm_set1_epi32(q0));
    v = _mm512_inserti32x4::<1>(v, _mm_set1_epi32(q1));
    v = _mm512_inserti32x4::<2>(v, _mm_set1_epi32(q2));
    _mm512_inserti32x4::<3>(v, _mm_set1_epi32(q3))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn subtile_dpbusd_avx512vnni(
    sub_ptr: *const i8,
    q_lo: core::arch::x86_64::__m512i,
    q_hi: core::arch::x86_64::__m512i,
    mask_80: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    let c_lo = _mm512_xor_si512(_mm512_loadu_si512(sub_ptr as *const __m512i), mask_80);
    let c_hi = _mm512_xor_si512(
        _mm512_loadu_si512(sub_ptr.add(64) as *const __m512i),
        mask_80,
    );
    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c_lo, q_lo);
    let acc = _mm512_dpbusd_epi32(acc, c_hi, q_hi);
    let s256 = _mm256_add_epi32(
        _mm512_castsi512_si256(acc),
        _mm512_extracti64x4_epi64::<1>(acc),
    );
    _mm_add_epi32(
        _mm256_castsi256_si128(s256),
        _mm256_extracti128_si256::<1>(s256),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn accum_subtile4_avx2(
    acc: core::arch::x86_64::__m256i,
    dot_128: core::arch::x86_64::__m128i,
    zp_ptr: *const i16,
    sp_ptr: *const u16,
    qsum_64: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let dots_64 = _mm256_cvtepi32_epi64(dot_128);
    let steps_64 = _mm256_cvtepu16_epi64(_mm_loadl_epi64(sp_ptr as *const __m128i));
    let zps_64 = _mm256_cvtepi16_epi64(_mm_loadl_epi64(zp_ptr as *const __m128i));
    let prod_step = _mm256_mul_epi32(dots_64, steps_64);
    let prod_zp = _mm256_mul_epi32(zps_64, qsum_64);
    _mm256_add_epi64(acc, _mm256_add_epi64(prod_step, prod_zp))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_tile_sdot_avx512vnni(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    use core::arch::x86_64::*;

    let mask_80 = _mm512_set1_epi8(-128);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();

    let cp_base = tile_codes.as_ptr();
    let zp_base = tile_zps.as_ptr();
    let sp_base = tile_steps.as_ptr();

    for b in 0..n_blocks {
        let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
        let q_lo = m512_q_quads(qq[0], qq[1], qq[2], qq[3]);
        let q_hi = m512_q_quads(qq[4], qq[5], qq[6], qq[7]);

        let p0 = cp_base.add(b * TILE_BLOCK_BYTES);
        let d0 = subtile_dpbusd_avx512vnni(p0, q_lo, q_hi, mask_80);
        let d1 = subtile_dpbusd_avx512vnni(p0.add(SUBTILE_BLOCK_BYTES), q_lo, q_hi, mask_80);
        let d2 = subtile_dpbusd_avx512vnni(p0.add(2 * SUBTILE_BLOCK_BYTES), q_lo, q_hi, mask_80);
        let d3 = subtile_dpbusd_avx512vnni(p0.add(3 * SUBTILE_BLOCK_BYTES), q_lo, q_hi, mask_80);

        let qscale_v = _mm_set1_epi32(q_scales[b]);
        let qsum_64 = _mm256_set1_epi64x(qhat_sums[b] as i64);
        let meta_off = b * TILE_DOCS;

        acc0 = accum_subtile4_avx2(
            acc0,
            _mm_mullo_epi32(d0, qscale_v),
            zp_base.add(meta_off),
            sp_base.add(meta_off),
            qsum_64,
        );
        acc1 = accum_subtile4_avx2(
            acc1,
            _mm_mullo_epi32(d1, qscale_v),
            zp_base.add(meta_off + 4),
            sp_base.add(meta_off + 4),
            qsum_64,
        );
        acc2 = accum_subtile4_avx2(
            acc2,
            _mm_mullo_epi32(d2, qscale_v),
            zp_base.add(meta_off + 8),
            sp_base.add(meta_off + 8),
            qsum_64,
        );
        acc3 = accum_subtile4_avx2(
            acc3,
            _mm_mullo_epi32(d3, qscale_v),
            zp_base.add(meta_off + 12),
            sp_base.add(meta_off + 12),
            qsum_64,
        );
    }

    let op = out.as_mut_ptr();
    _mm256_storeu_si256(op as *mut __m256i, acc0);
    _mm256_storeu_si256(op.add(4) as *mut __m256i, acc1);
    _mm256_storeu_si256(op.add(8) as *mut __m256i, acc2);
    _mm256_storeu_si256(op.add(12) as *mut __m256i, acc3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_subtile4_sdot_avx512vnni(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) {
    use core::arch::x86_64::*;

    let mask_80 = _mm512_set1_epi8(-128);
    let mut acc = _mm256_setzero_si256();
    let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES);
    let zp_base = tile_zps.as_ptr().add(sub * SUBTILE_DOCS);
    let sp_base = tile_steps.as_ptr().add(sub * SUBTILE_DOCS);

    for b in 0..n_blocks {
        let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
        let q_lo = m512_q_quads(qq[0], qq[1], qq[2], qq[3]);
        let q_hi = m512_q_quads(qq[4], qq[5], qq[6], qq[7]);
        let d = subtile_dpbusd_avx512vnni(cp_base.add(b * TILE_BLOCK_BYTES), q_lo, q_hi, mask_80);
        let sd = _mm_mullo_epi32(d, _mm_set1_epi32(q_scales[b]));
        let qsum_64 = _mm256_set1_epi64x(qhat_sums[b] as i64);
        let meta_off = b * TILE_DOCS;
        acc = accum_subtile4_avx2(
            acc,
            sd,
            zp_base.add(meta_off),
            sp_base.add(meta_off),
            qsum_64,
        );
    }
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_doc_in_tile_sdot_avx512vnni(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
) -> i64 {
    use core::arch::x86_64::*;

    let sub = lane >> 2;
    let d = lane & 3;
    let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
    let zp_base = tile_zps.as_ptr().add(lane);
    let sp_base = tile_steps.as_ptr().add(lane);
    let qp_base = q_i8.as_ptr();
    let mask_80 = _mm256_set1_epi8(-128);

    let mut acc: i64 = 0;
    for b in 0..n_blocks {
        let p = cp_base.add(b * TILE_BLOCK_BYTES);
        let c0 = core::ptr::read_unaligned(p as *const i32);
        let c1 = core::ptr::read_unaligned(p.add(16) as *const i32);
        let c2 = core::ptr::read_unaligned(p.add(32) as *const i32);
        let c3 = core::ptr::read_unaligned(p.add(48) as *const i32);
        let c4 = core::ptr::read_unaligned(p.add(64) as *const i32);
        let c5 = core::ptr::read_unaligned(p.add(80) as *const i32);
        let c6 = core::ptr::read_unaligned(p.add(96) as *const i32);
        let c7 = core::ptr::read_unaligned(p.add(112) as *const i32);
        let c_s = _mm256_set_epi32(c7, c6, c5, c4, c3, c2, c1, c0);
        let c_u8 = _mm256_xor_si256(c_s, mask_80);
        let q_256 = _mm256_loadu_si256(qp_base.add(b * 32) as *const __m256i);
        let dot_v = _mm256_dpbusd_epi32(_mm256_setzero_si256(), c_u8, q_256);
        let s128 = _mm_add_epi32(
            _mm256_castsi256_si128(dot_v),
            _mm256_extracti128_si256::<1>(dot_v),
        );
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0b01_00_11_10));
        let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0b10_11_00_01));
        let dot_u8 = _mm_cvtsi128_si32(s32);
        let scaled_dot = dot_u8 * q_scales[b];
        let meta_off = b * TILE_DOCS;
        acc += (*zp_base.add(meta_off) as i64) * (qhat_sums[b] as i64)
            + (*sp_base.add(meta_off) as i64) * (scaled_dot as i64);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn subtile_dot_s_avx2(
    sub_ptr: *const i8,
    qq: &[i32],
    bias: i32,
    qscale: i32,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;

    let mut pair_acc = _mm256_setzero_si256();
    for (g, &q_quad) in qq.iter().enumerate().take(QUADS_PER_BLOCK) {
        let c_128 = _mm_loadu_si128(sub_ptr.add(g * 16) as *const __m128i);
        let c_16 = _mm256_cvtepi8_epi16(c_128);
        let q_16 = _mm256_cvtepi8_epi16(_mm_set1_epi32(q_quad));
        pair_acc = _mm256_add_epi32(pair_acc, _mm256_madd_epi16(c_16, q_16));
    }
    let shuf = _mm256_shuffle_epi32(pair_acc, 0b10_11_00_01);
    let summed = _mm256_add_epi32(pair_acc, shuf);
    let lo = _mm_castsi128_ps(_mm256_castsi256_si128(summed));
    let hi = _mm_castsi128_ps(_mm256_extracti128_si256::<1>(summed));
    let dot_s = _mm_castps_si128(_mm_shuffle_ps(lo, hi, 0b10_00_10_00));
    _mm_mullo_epi32(
        _mm_add_epi32(dot_s, _mm_set1_epi32(bias)),
        _mm_set1_epi32(qscale),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_tile_sdot_avx2(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    use core::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();

    let cp_base = tile_codes.as_ptr();
    let zp_base = tile_zps.as_ptr();
    let sp_base = tile_steps.as_ptr();

    for b in 0..n_blocks {
        let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
        let bias = bias_128[b];
        let qscale = q_scales[b];
        let qsum_64 = _mm256_set1_epi64x(qhat_sums[b] as i64);
        let p0 = cp_base.add(b * TILE_BLOCK_BYTES);

        let d0 = subtile_dot_s_avx2(p0, qq, bias, qscale);
        let d1 = subtile_dot_s_avx2(p0.add(SUBTILE_BLOCK_BYTES), qq, bias, qscale);
        let d2 = subtile_dot_s_avx2(p0.add(2 * SUBTILE_BLOCK_BYTES), qq, bias, qscale);
        let d3 = subtile_dot_s_avx2(p0.add(3 * SUBTILE_BLOCK_BYTES), qq, bias, qscale);

        let meta_off = b * TILE_DOCS;
        acc0 = accum_subtile4_avx2(
            acc0,
            d0,
            zp_base.add(meta_off),
            sp_base.add(meta_off),
            qsum_64,
        );
        acc1 = accum_subtile4_avx2(
            acc1,
            d1,
            zp_base.add(meta_off + 4),
            sp_base.add(meta_off + 4),
            qsum_64,
        );
        acc2 = accum_subtile4_avx2(
            acc2,
            d2,
            zp_base.add(meta_off + 8),
            sp_base.add(meta_off + 8),
            qsum_64,
        );
        acc3 = accum_subtile4_avx2(
            acc3,
            d3,
            zp_base.add(meta_off + 12),
            sp_base.add(meta_off + 12),
            qsum_64,
        );
    }

    let op = out.as_mut_ptr();
    _mm256_storeu_si256(op as *mut __m256i, acc0);
    _mm256_storeu_si256(op.add(4) as *mut __m256i, acc1);
    _mm256_storeu_si256(op.add(8) as *mut __m256i, acc2);
    _mm256_storeu_si256(op.add(12) as *mut __m256i, acc3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_subtile4_sdot_avx2(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) {
    use core::arch::x86_64::*;

    let mut acc = _mm256_setzero_si256();
    let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES);
    let zp_base = tile_zps.as_ptr().add(sub * SUBTILE_DOCS);
    let sp_base = tile_steps.as_ptr().add(sub * SUBTILE_DOCS);

    for b in 0..n_blocks {
        let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
        let sd = subtile_dot_s_avx2(
            cp_base.add(b * TILE_BLOCK_BYTES),
            qq,
            bias_128[b],
            q_scales[b],
        );
        let qsum_64 = _mm256_set1_epi64x(qhat_sums[b] as i64);
        let meta_off = b * TILE_DOCS;
        acc = accum_subtile4_avx2(
            acc,
            sd,
            zp_base.add(meta_off),
            sp_base.add(meta_off),
            qsum_64,
        );
    }
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_doc_in_tile_sdot_avx2(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
) -> i64 {
    use core::arch::x86_64::*;

    let sub = lane >> 2;
    let d = lane & 3;
    let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
    let zp_base = tile_zps.as_ptr().add(lane);
    let sp_base = tile_steps.as_ptr().add(lane);
    let qp_base = q_i8.as_ptr();

    let mut acc: i64 = 0;
    for b in 0..n_blocks {
        let p = cp_base.add(b * TILE_BLOCK_BYTES);
        let c0 = core::ptr::read_unaligned(p as *const i32);
        let c1 = core::ptr::read_unaligned(p.add(16) as *const i32);
        let c2 = core::ptr::read_unaligned(p.add(32) as *const i32);
        let c3 = core::ptr::read_unaligned(p.add(48) as *const i32);
        let c4 = core::ptr::read_unaligned(p.add(64) as *const i32);
        let c5 = core::ptr::read_unaligned(p.add(80) as *const i32);
        let c6 = core::ptr::read_unaligned(p.add(96) as *const i32);
        let c7 = core::ptr::read_unaligned(p.add(112) as *const i32);

        let c_lo = _mm256_cvtepi8_epi16(_mm_set_epi32(c3, c2, c1, c0));
        let c_hi = _mm256_cvtepi8_epi16(_mm_set_epi32(c7, c6, c5, c4));
        let qp = qp_base.add(b * 32);
        let q_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp as *const __m128i));
        let q_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.add(16) as *const __m128i));

        let sum = _mm256_add_epi32(_mm256_madd_epi16(c_lo, q_lo), _mm256_madd_epi16(c_hi, q_hi));
        let s128 = _mm_add_epi32(
            _mm256_castsi256_si128(sum),
            _mm256_extracti128_si256::<1>(sum),
        );
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0b01_00_11_10));
        let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0b10_11_00_01));
        let dot_s = _mm_cvtsi128_si32(s32);

        let scaled_dot = (dot_s + bias_128[b]) * q_scales[b];
        let meta_off = b * TILE_DOCS;
        acc += (*zp_base.add(meta_off) as i64) * (qhat_sums[b] as i64)
            + (*sp_base.add(meta_off) as i64) * (scaled_dot as i64);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn score_doc_in_tile_i16_avx512(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_padded: &[i16],
    q_sums: &[i32],
) -> i64 {
    use core::arch::x86_64::*;

    let sub = lane >> 2;
    let d = lane & 3;
    let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
    let zp_base = tile_zps.as_ptr().add(lane);
    let sp_base = tile_steps.as_ptr().add(lane);
    let qp_base = q_padded.as_ptr();
    let mask_80 = _mm256_set1_epi8(-128);

    let mut val: i64 = 0;
    for (b, &q_sum) in q_sums.iter().enumerate().take(n_blocks) {
        let p = cp_base.add(b * TILE_BLOCK_BYTES);
        let c0 = core::ptr::read_unaligned(p as *const i32);
        let c1 = core::ptr::read_unaligned(p.add(16) as *const i32);
        let c2 = core::ptr::read_unaligned(p.add(32) as *const i32);
        let c3 = core::ptr::read_unaligned(p.add(48) as *const i32);
        let c4 = core::ptr::read_unaligned(p.add(64) as *const i32);
        let c5 = core::ptr::read_unaligned(p.add(80) as *const i32);
        let c6 = core::ptr::read_unaligned(p.add(96) as *const i32);
        let c7 = core::ptr::read_unaligned(p.add(112) as *const i32);
        let c_u8 = _mm256_xor_si256(_mm256_set_epi32(c7, c6, c5, c4, c3, c2, c1, c0), mask_80);
        let d_i16 = _mm512_cvtepu8_epi16(c_u8);
        let q_i16 = _mm512_loadu_si512(qp_base.add(b * 32) as *const __m512i);
        let dot_b = _mm512_reduce_add_epi32(_mm512_madd_epi16(q_i16, d_i16));
        let meta_off = b * TILE_DOCS;
        val += (*zp_base.add(meta_off) as i64) * (q_sum as i64)
            + (*sp_base.add(meta_off) as i64) * (dot_b as i64);
    }
    val
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn score_doc_in_tile_i16_avx2(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_padded: &[i16],
    q_sums: &[i32],
) -> i64 {
    use core::arch::x86_64::*;

    let sub = lane >> 2;
    let d = lane & 3;
    let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
    let zp_base = tile_zps.as_ptr().add(lane);
    let sp_base = tile_steps.as_ptr().add(lane);
    let qp_base = q_padded.as_ptr();
    let mask_80 = _mm_set1_epi8(-128);

    let mut val: i64 = 0;
    for (b, &q_sum) in q_sums.iter().enumerate().take(n_blocks) {
        let p = cp_base.add(b * TILE_BLOCK_BYTES);
        let c0 = core::ptr::read_unaligned(p as *const i32);
        let c1 = core::ptr::read_unaligned(p.add(16) as *const i32);
        let c2 = core::ptr::read_unaligned(p.add(32) as *const i32);
        let c3 = core::ptr::read_unaligned(p.add(48) as *const i32);
        let c4 = core::ptr::read_unaligned(p.add(64) as *const i32);
        let c5 = core::ptr::read_unaligned(p.add(80) as *const i32);
        let c6 = core::ptr::read_unaligned(p.add(96) as *const i32);
        let c7 = core::ptr::read_unaligned(p.add(112) as *const i32);

        let d0 = _mm256_cvtepu8_epi16(_mm_xor_si128(_mm_set_epi32(c3, c2, c1, c0), mask_80));
        let d1 = _mm256_cvtepu8_epi16(_mm_xor_si128(_mm_set_epi32(c7, c6, c5, c4), mask_80));
        let qp = qp_base.add(b * 32);
        let q0 = _mm256_loadu_si256(qp as *const __m256i);
        let q1 = _mm256_loadu_si256(qp.add(16) as *const __m256i);

        let sum = _mm256_add_epi32(_mm256_madd_epi16(q0, d0), _mm256_madd_epi16(q1, d1));
        let s128 = _mm_add_epi32(
            _mm256_castsi256_si128(sum),
            _mm256_extracti128_si256::<1>(sum),
        );
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0b01_00_11_10));
        let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0b10_11_00_01));
        let dot_b = _mm_cvtsi128_si32(s32);

        let meta_off = b * TILE_DOCS;
        val += (*zp_base.add(meta_off) as i64) * (q_sum as i64)
            + (*sp_base.add(meta_off) as i64) * (dot_b as i64);
    }
    val
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_tiles_tracked_avx512vnni(
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    let mut tile_vals = [0i64; TILE_DOCS];
    for t in 0..n_tiles {
        let tile = start_tile + t;
        let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
        let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        score_tile_sdot_avx512vnni(
            n_blocks,
            tc,
            tz,
            ts,
            q_quads,
            q_scales,
            qhat_sums,
            &mut tile_vals,
        );
        let out_off = t * TILE_DOCS;
        let doc_base = tile * TILE_DOCS;
        let take = (valid_docs - out_off).min(TILE_DOCS);
        for lane in 0..take {
            let doc_idx = doc_base + lane;
            let err = q_res_l2 * (d_hat_l2[doc_idx] as u64) + q_l2 * (r_l2[doc_idx] as u64);
            out[out_off + lane] = (tile_vals[lane], err);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_tiles_tracked_avx2(
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    let mut tile_vals = [0i64; TILE_DOCS];
    for t in 0..n_tiles {
        let tile = start_tile + t;
        let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
        let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        score_tile_sdot_avx2(
            n_blocks,
            tc,
            tz,
            ts,
            q_quads,
            q_scales,
            qhat_sums,
            bias_128,
            &mut tile_vals,
        );
        let out_off = t * TILE_DOCS;
        let doc_base = tile * TILE_DOCS;
        let take = (valid_docs - out_off).min(TILE_DOCS);
        for lane in 0..take {
            let doc_idx = doc_base + lane;
            let err = q_res_l2 * (d_hat_l2[doc_idx] as u64) + q_l2 * (r_l2[doc_idx] as u64);
            out[out_off + lane] = (tile_vals[lane], err);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_filtered_tracked_avx512vnni(
    ids: &[usize],
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    let count = ids.len();
    let mut tile_vals = [0i64; TILE_DOCS];
    let mut sub_vals = [0i64; SUBTILE_DOCS];
    let mut pos = 0usize;
    while pos < count {
        let first_id = ids[pos];
        let tile = first_id / TILE_DOCS;
        let mut run = 1usize;
        while pos + run < count && (ids[pos + run] / TILE_DOCS) == tile {
            run += 1;
        }
        let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
        let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        if run >= 4 {
            score_tile_sdot_avx512vnni(
                n_blocks,
                tc,
                tz,
                ts,
                q_quads,
                q_scales,
                qhat_sums,
                &mut tile_vals,
            );
            for r in 0..run {
                let id = ids[pos + r];
                let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                out[pos + r] = (tile_vals[id % TILE_DOCS], err);
            }
            pos += run;
        } else {
            let sub_id = first_id / SUBTILE_DOCS;
            let mut sub_run = 1usize;
            while pos + sub_run < count && (ids[pos + sub_run] / SUBTILE_DOCS) == sub_id {
                sub_run += 1;
            }
            if sub_run >= 2 {
                let sub = (first_id % TILE_DOCS) / SUBTILE_DOCS;
                score_subtile4_sdot_avx512vnni(
                    n_blocks,
                    tc,
                    tz,
                    ts,
                    sub,
                    q_quads,
                    q_scales,
                    qhat_sums,
                    &mut sub_vals,
                );
                for r in 0..sub_run {
                    let id = ids[pos + r];
                    let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                    out[pos + r] = (sub_vals[id % SUBTILE_DOCS], err);
                }
                pos += sub_run;
            } else {
                let lane = first_id % TILE_DOCS;
                let v = score_doc_in_tile_sdot_avx512vnni(
                    n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums,
                );
                let err = q_res_l2 * (d_hat_l2[first_id] as u64) + q_l2 * (r_l2[first_id] as u64);
                out[pos] = (v, err);
                pos += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_filtered_tracked_avx2(
    ids: &[usize],
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    let count = ids.len();
    let mut tile_vals = [0i64; TILE_DOCS];
    let mut sub_vals = [0i64; SUBTILE_DOCS];
    let mut pos = 0usize;
    while pos < count {
        let first_id = ids[pos];
        let tile = first_id / TILE_DOCS;
        let mut run = 1usize;
        while pos + run < count && (ids[pos + run] / TILE_DOCS) == tile {
            run += 1;
        }
        let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
        let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        if run >= 4 {
            score_tile_sdot_avx2(
                n_blocks,
                tc,
                tz,
                ts,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                &mut tile_vals,
            );
            for r in 0..run {
                let id = ids[pos + r];
                let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                out[pos + r] = (tile_vals[id % TILE_DOCS], err);
            }
            pos += run;
        } else {
            let sub_id = first_id / SUBTILE_DOCS;
            let mut sub_run = 1usize;
            while pos + sub_run < count && (ids[pos + sub_run] / SUBTILE_DOCS) == sub_id {
                sub_run += 1;
            }
            if sub_run >= 2 {
                let sub = (first_id % TILE_DOCS) / SUBTILE_DOCS;
                score_subtile4_sdot_avx2(
                    n_blocks,
                    tc,
                    tz,
                    ts,
                    sub,
                    q_quads,
                    q_scales,
                    qhat_sums,
                    bias_128,
                    &mut sub_vals,
                );
                for r in 0..sub_run {
                    let id = ids[pos + r];
                    let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                    out[pos + r] = (sub_vals[id % SUBTILE_DOCS], err);
                }
                pos += sub_run;
            } else {
                let lane = first_id % TILE_DOCS;
                let v = score_doc_in_tile_sdot_avx2(
                    n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums, bias_128,
                );
                let err = q_res_l2 * (d_hat_l2[first_id] as u64) + q_l2 * (r_l2[first_id] as u64);
                out[pos] = (v, err);
                pos += 1;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Batched (multi-query) full-corpus tile scoring (roadmap step 7)
// ----------------------------------------------------------------------------

/// Maximum number of queries scored together per pass over a doc tile (register budget of the
/// NEON micro-kernel: 2 `i64x2` accumulators per query + 8 code registers).
pub const MAX_BATCH_Q: usize = 8;
/// Queries per register-resident group inside the NEON micro-kernel.
#[cfg(target_arch = "aarch64")]
const BATCH_GROUP_Q: usize = 4;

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

/// Score full-corpus tiles `[start_tile .. start_tile + n_tiles)` for up to [`MAX_BATCH_Q`] queries
/// in one pass over the codes. `outs[i]` receives query `i`'s `(val, err)` pairs and is
/// bit-identical to [`score_tiles_tracked_with_tier`] for that query alone (exact integer
/// arithmetic; only the loop order differs).
#[allow(clippy::too_many_arguments)]
pub fn score_tiles_batch_tracked_with_tier(
    tier: SimdTier,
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
    assert_eq!(queries.len(), outs.len());
    assert!(queries.len() <= MAX_BATCH_Q);
    assert!(valid_docs <= n_tiles * TILE_DOCS);
    let tile_code_stride = n_blocks * TILE_BLOCK_BYTES;
    let tile_meta_stride = n_blocks * TILE_DOCS;
    assert!((start_tile + n_tiles) * tile_code_stride <= tile_codes.len());
    assert!((start_tile + n_tiles) * tile_meta_stride <= tile_zps.len());
    assert!((start_tile + n_tiles) * tile_meta_stride <= tile_steps.len());
    assert!(start_tile * TILE_DOCS + valid_docs <= r_l2.len().min(d_hat_l2.len()));
    for (q, o) in queries.iter().zip(outs.iter()) {
        assert_eq!(o.len(), valid_docs);
        assert_eq!(q.q_i8.len(), n_blocks * 32);
        assert_eq!(q.q_quads.len(), n_blocks * QUADS_PER_BLOCK);
        assert_eq!(q.q_scales.len(), n_blocks);
        assert_eq!(q.qhat_sums.len(), n_blocks);
        assert_eq!(q.bias_128.len(), n_blocks);
    }
    if valid_docs == 0 || queries.is_empty() {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if tier == SimdTier::Neon && queries.len() > 1 && neon_dotprod_available() {
        // SAFETY: dotprod is available; every slice bound used by the kernel is asserted above.
        unsafe {
            score_tiles_batch_neon_dotprod(
                start_tile, n_tiles, valid_docs, n_blocks, tile_codes, tile_zps, tile_steps, r_l2,
                d_hat_l2, queries, outs,
            );
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if queries.len() > 1
        && matches!(
            tier,
            SimdTier::Avx512Vnni | SimdTier::Avx512 | SimdTier::Avx2
        )
    {
        // SAFETY: `tier` came from `SimdTier::detect()`, so its features are present; every slice
        // bound used by the kernels is asserted above.
        unsafe {
            if tier == SimdTier::Avx512Vnni {
                score_tiles_batch_avx512vnni(
                    start_tile, n_tiles, valid_docs, n_blocks, tile_codes, tile_zps, tile_steps,
                    r_l2, d_hat_l2, queries, outs,
                );
            } else {
                score_tiles_batch_avx2(
                    start_tile, n_tiles, valid_docs, n_blocks, tile_codes, tile_zps, tile_steps,
                    r_l2, d_hat_l2, queries, outs,
                );
            }
        }
        return;
    }

    // One query (the single-query kernel is faster there) or the scalar tier: one pass per query
    // (identical results, no bandwidth sharing).
    for (q, o) in queries.iter().zip(outs.iter_mut()) {
        score_tiles_tracked_with_tier(
            tier,
            start_tile,
            n_tiles,
            valid_docs,
            n_blocks,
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

#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_dotprod_available() -> bool {
    #[cfg(target_feature = "dotprod")]
    {
        true
    }
    #[cfg(not(target_feature = "dotprod"))]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn score_tiles_batch_neon_dotprod(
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
    let mut vals = [[0i64; SUBTILE_DOCS]; MAX_BATCH_Q];
    let nq = queries.len();
    for t in 0..n_tiles {
        let tile = start_tile + t;
        let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
        let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
        let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
        let out_off = t * TILE_DOCS;
        let take = (valid_docs - out_off).min(TILE_DOCS);
        for sub in 0..take.div_ceil(SUBTILE_DOCS) {
            // Groups of <= 4 queries keep the accumulators in registers; later groups re-read
            // the sub-stripe's codes from L1, so DRAM traffic is still one pass per batch.
            let mut g0 = 0usize;
            while g0 < nq {
                let g = (nq - g0).min(BATCH_GROUP_Q);
                let qg = &queries[g0..g0 + g];
                let vg = &mut vals[g0..g0 + g];
                match g {
                    1 => subtile_batch_neon::<1>(n_blocks, tc, tz, ts, sub, qg, vg),
                    2 => subtile_batch_neon::<2>(n_blocks, tc, tz, ts, sub, qg, vg),
                    3 => subtile_batch_neon::<3>(n_blocks, tc, tz, ts, sub, qg, vg),
                    _ => subtile_batch_neon::<4>(n_blocks, tc, tz, ts, sub, qg, vg),
                }
                g0 += g;
            }
            let lane0 = sub * SUBTILE_DOCS;
            let lanes = (take - lane0).min(SUBTILE_DOCS);
            for (qi, (q, o)) in queries.iter().zip(outs.iter_mut()).enumerate() {
                for (l, &v) in vals[qi].iter().enumerate().take(lanes) {
                    let doc_idx = tile * TILE_DOCS + lane0 + l;
                    let err = q.q_res_l2 * (*d_hat_l2.get_unchecked(doc_idx) as u64)
                        + q.q_l2 * (*r_l2.get_unchecked(doc_idx) as u64);
                    *o.get_unchecked_mut(out_off + lane0 + l) = (v, err);
                }
            }
        }
    }
}

/// One 4-doc sub-stripe × `Q` queries over all blocks: each 128-byte code block is loaded once
/// and reused by every query (`vdotq_laneq_s32` broadcasts the query quads from 2 registers).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::incompatible_msrv)]
#[inline]
unsafe fn subtile_batch_neon<const Q: usize>(
    n_blocks: usize,
    tc: *const i8,
    tz: *const i16,
    ts: *const u16,
    sub: usize,
    queries: &[BatchQuery<'_>],
    out: &mut [[i64; SUBTILE_DOCS]],
) {
    use core::arch::aarch64::*;
    let mut lo = [vdupq_n_s64(0); Q];
    let mut hi = [vdupq_n_s64(0); Q];
    let mut qq = [core::ptr::null::<i32>(); Q];
    let mut qsc = [core::ptr::null::<i32>(); Q];
    let mut qhs = [core::ptr::null::<i32>(); Q];
    let mut qbs = [core::ptr::null::<i32>(); Q];
    for i in 0..Q {
        let q = queries.get_unchecked(i);
        qq[i] = q.q_quads.as_ptr();
        qsc[i] = q.q_scales.as_ptr();
        qhs[i] = q.qhat_sums.as_ptr();
        qbs[i] = q.bias_128.as_ptr();
    }
    for b in 0..n_blocks {
        let p = tc.add(b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES);
        let c0 = vld1q_s8(p);
        let c1 = vld1q_s8(p.add(16));
        let c2 = vld1q_s8(p.add(32));
        let c3 = vld1q_s8(p.add(48));
        let c4 = vld1q_s8(p.add(64));
        let c5 = vld1q_s8(p.add(80));
        let c6 = vld1q_s8(p.add(96));
        let c7 = vld1q_s8(p.add(112));
        let meta = b * TILE_DOCS + sub * SUBTILE_DOCS;
        let zp = vmovl_s16(vld1_s16(tz.add(meta)));
        let st = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(ts.add(meta))));
        for i in 0..Q {
            let qv0 = vreinterpretq_s8_s32(vld1q_s32(qq[i].add(b * QUADS_PER_BLOCK)));
            let qv1 = vreinterpretq_s8_s32(vld1q_s32(qq[i].add(b * QUADS_PER_BLOCK + 4)));
            // Seed one accumulator with the zero-point bias (saves an add).
            let mut a = vdotq_laneq_s32::<0>(vdupq_n_s32(*qbs[i].add(b)), c0, qv0);
            let mut e = vdotq_laneq_s32::<1>(vdupq_n_s32(0), c1, qv0);
            a = vdotq_laneq_s32::<2>(a, c2, qv0);
            e = vdotq_laneq_s32::<3>(e, c3, qv0);
            a = vdotq_laneq_s32::<0>(a, c4, qv1);
            e = vdotq_laneq_s32::<1>(e, c5, qv1);
            a = vdotq_laneq_s32::<2>(a, c6, qv1);
            e = vdotq_laneq_s32::<3>(e, c7, qv1);
            let d = vmulq_n_s32(vaddq_s32(a, e), *qsc[i].add(b));
            let qh = vdupq_n_s32(*qhs[i].add(b));
            lo[i] = vmlal_s32(lo[i], vget_low_s32(zp), vget_low_s32(qh));
            hi[i] = vmlal_high_s32(hi[i], zp, qh);
            lo[i] = vmlal_s32(lo[i], vget_low_s32(st), vget_low_s32(d));
            hi[i] = vmlal_high_s32(hi[i], st, d);
        }
    }
    for i in 0..Q {
        let op = out.get_unchecked_mut(i).as_mut_ptr();
        vst1q_s64(op, lo[i]);
        vst1q_s64(op.add(2), hi[i]);
    }
}

/// Writes one 4-doc sub-stripe's values for one query into its output slice (with `err`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_subtile_batch(
    vals: &[i64; SUBTILE_DOCS],
    lanes: usize,
    doc0: usize,
    out_pos: usize,
    q: &BatchQuery<'_>,
    r_l2: &[u32],
    d_hat_l2: &[u32],
    o: &mut [(i64, u64)],
) {
    for (l, &v) in vals.iter().enumerate().take(lanes) {
        let doc_idx = doc0 + l;
        let err = q.q_res_l2 * (*d_hat_l2.get_unchecked(doc_idx) as u64)
            + q.q_l2 * (*r_l2.get_unchecked(doc_idx) as u64);
        *o.get_unchecked_mut(out_pos + l) = (v, err);
    }
}

/// AVX2 batch: the single-query sub-stripe arithmetic (`subtile_dot_s_avx2` +
/// `accum_subtile4_avx2`), reordered tile → sub-stripe → query → block so each 4-doc sub-stripe
/// is read from DRAM once and from L1 for every further query.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_tiles_batch_avx2(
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
    use core::arch::x86_64::*;
    let mut vals = [0i64; SUBTILE_DOCS];
    for t in 0..n_tiles {
        let tile = start_tile + t;
        let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
        let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
        let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
        let out_off = t * TILE_DOCS;
        let take = (valid_docs - out_off).min(TILE_DOCS);
        for sub in 0..take.div_ceil(SUBTILE_DOCS) {
            let lane0 = sub * SUBTILE_DOCS;
            let lanes = (take - lane0).min(SUBTILE_DOCS);
            for (q, o) in queries.iter().zip(outs.iter_mut()) {
                let mut acc = _mm256_setzero_si256();
                for b in 0..n_blocks {
                    let qq = q
                        .q_quads
                        .get_unchecked(b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK);
                    let d = subtile_dot_s_avx2(
                        tc.add(b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES),
                        qq,
                        *q.bias_128.get_unchecked(b),
                        *q.q_scales.get_unchecked(b),
                    );
                    let meta = b * TILE_DOCS + lane0;
                    acc = accum_subtile4_avx2(
                        acc,
                        d,
                        tz.add(meta),
                        ts.add(meta),
                        _mm256_set1_epi64x(*q.qhat_sums.get_unchecked(b) as i64),
                    );
                }
                _mm256_storeu_si256(vals.as_mut_ptr() as *mut __m256i, acc);
                store_subtile_batch(
                    &vals,
                    lanes,
                    tile * TILE_DOCS + lane0,
                    out_off + lane0,
                    q,
                    r_l2,
                    d_hat_l2,
                    o,
                );
            }
        }
    }
}

/// AVX-512 VNNI batch: the single-query `subtile_dpbusd_avx512vnni` arithmetic in the same
/// tile → sub-stripe → query → block order as [`score_tiles_batch_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_tiles_batch_avx512vnni(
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
    use core::arch::x86_64::*;
    let mask_80 = _mm512_set1_epi8(-128);
    let mut vals = [0i64; SUBTILE_DOCS];
    for t in 0..n_tiles {
        let tile = start_tile + t;
        let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
        let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
        let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
        let out_off = t * TILE_DOCS;
        let take = (valid_docs - out_off).min(TILE_DOCS);
        for sub in 0..take.div_ceil(SUBTILE_DOCS) {
            let lane0 = sub * SUBTILE_DOCS;
            let lanes = (take - lane0).min(SUBTILE_DOCS);
            for (q, o) in queries.iter().zip(outs.iter_mut()) {
                let mut acc = _mm256_setzero_si256();
                for b in 0..n_blocks {
                    let qq = q
                        .q_quads
                        .get_unchecked(b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK);
                    let q_lo = m512_q_quads(qq[0], qq[1], qq[2], qq[3]);
                    let q_hi = m512_q_quads(qq[4], qq[5], qq[6], qq[7]);
                    let d = subtile_dpbusd_avx512vnni(
                        tc.add(b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES),
                        q_lo,
                        q_hi,
                        mask_80,
                    );
                    let sd = _mm_mullo_epi32(d, _mm_set1_epi32(*q.q_scales.get_unchecked(b)));
                    let meta = b * TILE_DOCS + lane0;
                    acc = accum_subtile4_avx2(
                        acc,
                        sd,
                        tz.add(meta),
                        ts.add(meta),
                        _mm256_set1_epi64x(*q.qhat_sums.get_unchecked(b) as i64),
                    );
                }
                _mm256_storeu_si256(vals.as_mut_ptr() as *mut __m256i, acc);
                store_subtile_batch(
                    &vals,
                    lanes,
                    tile * TILE_DOCS + lane0,
                    out_off + lane0,
                    q,
                    r_l2,
                    d_hat_l2,
                    o,
                );
            }
        }
    }
}
