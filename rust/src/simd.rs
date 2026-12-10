//! Exact integer SIMD kernels (`aarch64` NEON, `x86_64` AVX2, + portable scalar fallback).
//!
//! All kernels are strictly overflow-free for `i16` inputs in `[-32767, 32767]` and `u8` in `[0, 255]`,
//! matching unbounded Lean 4 `Int` arithmetic bit-for-bit.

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

/// Exact 32-element `i16 · u8` dot product (NEON on `aarch64`, runtime AVX2 on `x86_64`).
///
/// Max magnitude: `32 * 32767 * 255 = 267_378_720 < i32::MAX` (guaranteed overflow-free).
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
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime and slice lengths >= 32.
            unsafe { dot_i16_u8_32_avx2(q.as_ptr(), dq.as_ptr()) }
        } else {
            dot_i16_u8_32_scalar(q, dq)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_i16_u8_32_scalar(q, dq)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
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

/// Exact `i16 · i16 -> i64` dot product (NEON on `aarch64`, runtime AVX2 on `x86_64`).
#[inline]
pub fn dot_i16_i16(a: &[i16], b: &[i16]) -> i64 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { dot_i16_i16_neon(a, b) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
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
#[target_feature(enable = "avx2")]
unsafe fn dot_i16_i16_avx2(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::x86_64::*;

    let n = a.len();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 16 <= n {
        let a0 = _mm256_loadu_si256(pa.add(i) as *const __m256i);
        let b0 = _mm256_loadu_si256(pb.add(i) as *const __m256i);
        // Max magnitude per i32 lane: 2 * 32767^2 = 2_147_352_578 < i32::MAX (overflow-free for [-32767, 32767])
        let prod = _mm256_madd_epi16(a0, b0);
        let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
        let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
        acc0 = _mm256_add_epi64(acc0, lo64);
        acc1 = _mm256_add_epi64(acc1, hi64);
        i += 16;
    }

    let acc = _mm256_add_epi64(acc0, acc1);
    let mut tmp = [0i64; 4];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
    let mut total = tmp[0] + tmp[1] + tmp[2] + tmp[3];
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
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 16 <= n {
        let a0 = vld1q_s16(pa.add(i));
        let b0 = vld1q_s16(pb.add(i));
        let a1 = vld1q_s16(pa.add(i + 8));
        let b1 = vld1q_s16(pb.add(i + 8));

        let p0_lo = vmull_s16(vget_low_s16(a0), vget_low_s16(b0));
        let p0_hi = vmull_high_s16(a0, b0);
        let p1_lo = vmull_s16(vget_low_s16(a1), vget_low_s16(b1));
        let p1_hi = vmull_high_s16(a1, b1);

        acc0 = vpadalq_s32(acc0, p0_lo);
        acc1 = vpadalq_s32(acc1, p0_hi);
        acc0 = vpadalq_s32(acc0, p1_lo);
        acc1 = vpadalq_s32(acc1, p1_hi);

        i += 16;
    }

    let mut total = vaddvq_s64(vaddq_s64(acc0, acc1));
    while i < n {
        total += (a[i] as i64) * (b[i] as i64);
        i += 1;
    }
    total
}
