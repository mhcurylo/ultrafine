//! Exact integer SIMD kernels (`aarch64` NEON, `x86_64` AVX-512BW / AVX2, + portable scalar fallback).
//!
//! All kernels are overflow-free across the full `i16` domain (`i16::MIN..=i16::MAX`) and `u8`
//! (`0..=255`), matching unbounded Lean 4 `Int` arithmetic bit-for-bit.

// AVX-512 kernels live in their own file so `cargo xtask verify --coverage` can drop just them
// on runners without AVX-512 VNNI (they cannot execute there).
#[cfg(target_arch = "x86_64")]
mod avx512;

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

/// Which kernel family a [`SimdTier`] selects (plain data: naming a kind grants nothing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TierKind {
    Scalar,
    /// Plain NEON (ARMv8.0, e.g. Cortex-A72): SDOT kernels fall back to the scalar block path.
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// NEON + `dotprod` (SDOT; ARMv8.2+: Apple M, Neoverse, Graviton 2+, Cortex-A76+).
    #[cfg(target_arch = "aarch64")]
    NeonDotprod,
    /// `NeonDotprod` + `i8mm` (SMMLA; ARMv8.6+: Neoverse V1+ / N2+, Graviton 3+, Apple M2+).
    /// Batches use the SMMLA kernel; single-query kernels are the SDOT ones.
    #[cfg(target_arch = "aarch64")]
    NeonI8mm,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
}

/// Runtime-verified SIMD execution tier for inner scoring loops.
///
/// A sealed capability witness: the field is private, so a `SimdTier` can only come from
/// [`SimdTier::detect`], [`SimdTier::scalar`], [`SimdTier::try_new`] or [`SimdTier::supported`],
/// all of which verify the CPU. That makes every `*_with_tier` entry point sound to call from
/// safe code with any tier value (the `unsafe` kernel calls behind it rely on this).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimdTier(TierKind);

impl SimdTier {
    /// Detect the highest supported exact integer SIMD tier on the current CPU.
    #[inline]
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            // `NeonI8mm` (SMMLA batch kernel, bit-identical to SDOT) is auto-selected only off
            // Apple: Neoverse V3 1.03x / 1.05x SDOT at Q = 4 / 8, Apple M5 0.90x.
            #[cfg(not(target_vendor = "apple"))]
            if std::arch::is_aarch64_feature_detected!("dotprod")
                && std::arch::is_aarch64_feature_detected!("i8mm")
            {
                return Self(TierKind::NeonI8mm);
            }
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                Self(TierKind::NeonDotprod)
            } else {
                Self(TierKind::Neon)
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if let Some(t) = avx512::detect_tier() {
                t
            } else if std::is_x86_feature_detected!("avx2") {
                Self(TierKind::Avx2)
            } else {
                Self(TierKind::Scalar)
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Self(TierKind::Scalar)
        }
    }

    /// The portable scalar tier (always available).
    #[inline]
    #[must_use]
    pub const fn scalar() -> Self {
        Self(TierKind::Scalar)
    }

    /// `kind` as a tier if this CPU can run it (for pinning a lower tier in tests / benches).
    #[must_use]
    pub fn try_new(kind: TierKind) -> Option<Self> {
        match kind {
            TierKind::Scalar => Some(Self(kind)),
            // NEON is mandatory on aarch64.
            #[cfg(target_arch = "aarch64")]
            TierKind::Neon => Some(Self(kind)),
            #[cfg(target_arch = "aarch64")]
            TierKind::NeonDotprod => {
                std::arch::is_aarch64_feature_detected!("dotprod").then_some(Self(kind))
            }
            #[cfg(target_arch = "aarch64")]
            TierKind::NeonI8mm => (std::arch::is_aarch64_feature_detected!("dotprod")
                && std::arch::is_aarch64_feature_detected!("i8mm"))
            .then_some(Self(kind)),
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx2 => std::is_x86_feature_detected!("avx2").then_some(Self(kind)),
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx512 | TierKind::Avx512Vnni => avx512::try_new_tier(kind),
        }
    }

    /// Every tier this CPU can run, lowest first (`Scalar` .. [`SimdTier::detect`]).
    #[must_use]
    pub fn supported() -> Vec<Self> {
        let mut kinds = vec![TierKind::Scalar];
        #[cfg(target_arch = "aarch64")]
        kinds.extend([TierKind::Neon, TierKind::NeonDotprod, TierKind::NeonI8mm]);
        #[cfg(target_arch = "x86_64")]
        kinds.extend([TierKind::Avx2, TierKind::Avx512, TierKind::Avx512Vnni]);
        kinds.into_iter().filter_map(Self::try_new).collect()
    }

    /// SDOT is available (`NeonDotprod` or `NeonI8mm`, both minted only after detection).
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[must_use]
    pub const fn has_dotprod(self) -> bool {
        matches!(self.0, TierKind::NeonDotprod | TierKind::NeonI8mm)
    }

    /// The kernel family this tier selects.
    #[inline]
    #[must_use]
    pub const fn kind(self) -> TierKind {
        self.0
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

/// Row-major whole-document reference (`sum_b zp_b * q_sum_b + step_b * (q_b · c_b)`); tests use it
/// to check the UFV3 tile kernels.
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
/// One dispatch path: [`dot_i16_i16_with_tier`] at the detected tier (the feature checks are
/// cached atomic loads in `std`).
#[inline]
pub fn dot_i16_i16(a: &[i16], b: &[i16]) -> i64 {
    dot_i16_i16_with_tier(SimdTier::detect(), a, b)
}

/// [`dot_i16_i16`] with an explicit tier.
/// `tier` must be supported by this CPU (see [`SimdTier::detect`]); tests pin every supported tier.
#[inline]
pub fn dot_i16_i16_with_tier(tier: SimdTier, a: &[i16], b: &[i16]) -> i64 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if let Some(v) = avx512::try_dot_i16_i16_tier(tier, a, b) {
        return v;
    }
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64; lengths match.
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            dot_i16_i16_neon(a, b)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: x86 SIMD tiers are only minted when AVX2 is present (sealed `SimdTier`).
        TierKind::Avx512Vnni | TierKind::Avx512 | TierKind::Avx2 => unsafe {
            dot_i16_i16_avx2(a, b)
        },
        _ => dot_i16_i16_scalar(a, b),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i16_i16_avx2(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::x86_64::*;
    unsafe {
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
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_i16_i16_neon(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::aarch64::*;
    unsafe {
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

/// Zero-copy exact dot product between `q: &[i16]` and raw little-endian `i16` bytes (`mmap`),
/// at the detected tier ([`dot_i16_le_bytes_with_tier`]).
#[inline]
pub fn dot_i16_le_bytes(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    dot_i16_le_bytes_with_tier(SimdTier::detect(), q, doc_le_bytes)
}

/// [`dot_i16_le_bytes`] with an explicit tier.
/// `tier` must be supported by this CPU (see [`SimdTier::detect`]); tests pin every supported tier.
#[inline]
pub fn dot_i16_le_bytes_with_tier(tier: SimdTier, q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    assert_eq!(doc_le_bytes.len(), q.len() * 2);
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if let Some(v) = avx512::try_dot_i16_le_bytes_tier(tier, q, doc_le_bytes) {
        return v;
    }
    match tier.kind() {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        // SAFETY: NEON mandatory on aarch64, little-endian, byte len == 2 * q.len().
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            dot_i16_le_bytes_neon(q, doc_le_bytes)
        },
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        // SAFETY: x86 SIMD tiers are only minted when AVX2 is present (sealed `SimdTier`).
        TierKind::Avx512Vnni | TierKind::Avx512 | TierKind::Avx2 => unsafe {
            dot_i16_le_bytes_avx2(q, doc_le_bytes)
        },
        _ => dot_i16_le_bytes_scalar(q, doc_le_bytes),
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
unsafe fn dot_i16_le_bytes_neon(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::aarch64::*;
    unsafe {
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
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_i16_le_bytes_avx2(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::x86_64::*;
    unsafe {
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
}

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

/// Hint L1d read prefetch for `ptr` (no-op on targets without a prefetch intrinsic).
#[inline(always)]
fn prefetch_read_l1(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm pldl1keep` is a non-faulting hint instruction; no memory is read by Rust.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting hint available on all x86_64 CPUs (SSE).
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(ptr as *const i8);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

/// Prefetch the leading blocks and quantization metadata of `doc_id` ahead of a sparse gather
/// when its tile is more than 2 tiles from `cur_tile` (both 64 B halves per 128 B subtile on
/// non-Apple targets).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn prefetch_doc_in_tile(
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    cur_tile: usize,
    doc_id: usize,
) {
    let tile = doc_id / TILE_DOCS;
    if tile.abs_diff(cur_tile) <= 2 {
        return;
    }
    debug_assert!(n_blocks > 0);
    debug_assert!((tile + 1) * tile_code_stride <= tile_codes.len());
    debug_assert!((tile + 1) * tile_meta_stride <= tile_zps.len().min(tile_steps.len()));
    let lane = doc_id % TILE_DOCS;
    let sub = lane >> 2;
    let base = tile * tile_code_stride + sub * SUBTILE_BLOCK_BYTES;
    let meta = tile * tile_meta_stride + lane;
    // SAFETY: `tile` bounds are checked above for all `b in 0..n_blocks` and `lane < TILE_DOCS`.
    unsafe {
        prefetch_read_l1(tile_zps.as_ptr().add(meta) as *const u8);
        prefetch_read_l1(tile_steps.as_ptr().add(meta) as *const u8);
        let cp = tile_codes.as_ptr().add(base);
        for b in 0..n_blocks.min(4) {
            let p = cp.add(b * TILE_BLOCK_BYTES) as *const u8;
            prefetch_read_l1(p);
            #[cfg(not(target_vendor = "apple"))]
            prefetch_read_l1(p.add(64));
        }
    }
}

/// Copy one document (`src_id`) from `tile_codes`/`tile_zps`/`tile_steps` into `dst_lane` of a
/// single-tile L1 scratch buffer (`UFV3` layout), so batched scans can score sparse filtered rows
/// with the full vertical batch kernel.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn pack_doc_into_scratch_tile(
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    src_id: usize,
    dst_lane: usize,
    sc_codes: &mut [i8],
    sc_zps: &mut [i16],
    sc_steps: &mut [u16],
) {
    debug_assert_eq!(tile_code_stride, n_blocks * TILE_BLOCK_BYTES);
    debug_assert_eq!(tile_meta_stride, n_blocks * TILE_DOCS);
    let src_tile = src_id / TILE_DOCS;
    let src_lane = src_id % TILE_DOCS;
    assert!(n_blocks > 0);
    assert!(dst_lane < TILE_DOCS);
    assert!((src_tile + 1) * tile_code_stride <= tile_codes.len());
    assert!((src_tile + 1) * tile_meta_stride <= tile_zps.len().min(tile_steps.len()));
    assert!(sc_codes.len() >= tile_code_stride);
    assert!(sc_zps.len() >= tile_meta_stride);
    assert!(sc_steps.len() >= tile_meta_stride);

    let src_sub = src_lane >> 2;
    let src_d = src_lane & 3;
    let dst_sub = dst_lane >> 2;
    let dst_d = dst_lane & 3;
    let src_code_off = src_tile * tile_code_stride + src_sub * SUBTILE_BLOCK_BYTES + src_d * 4;
    let dst_code_off = dst_sub * SUBTILE_BLOCK_BYTES + dst_d * 4;
    let src_meta_off = src_tile * tile_meta_stride + src_lane;
    let dst_meta_off = dst_lane;

    // SAFETY: All bounds for `b in 0..n_blocks` and `g in 0..QUADS_PER_BLOCK` (4 bytes at
    // `code_off + b * TILE_BLOCK_BYTES + g * 16`, strictly inside each tile's `tile_code_stride`)
    // and meta offsets (`meta_off + b * TILE_DOCS < tile_meta_stride`) are asserted above.
    unsafe {
        let s_codes = tile_codes.as_ptr().add(src_code_off);
        let d_codes = sc_codes.as_mut_ptr().add(dst_code_off);
        let s_zps = tile_zps.as_ptr().add(src_meta_off);
        let d_zps = sc_zps.as_mut_ptr().add(dst_meta_off);
        let s_steps = tile_steps.as_ptr().add(src_meta_off);
        let d_steps = sc_steps.as_mut_ptr().add(dst_meta_off);
        for b in 0..n_blocks {
            let sp = s_codes.add(b * TILE_BLOCK_BYTES);
            let dp = d_codes.add(b * TILE_BLOCK_BYTES);
            for g in 0..QUADS_PER_BLOCK {
                let v = core::ptr::read_unaligned(sp.add(g * 16) as *const u32);
                core::ptr::write_unaligned(dp.add(g * 16) as *mut u32, v);
            }
            let mo = b * TILE_DOCS;
            *d_zps.add(mo) = *s_zps.add(mo);
            *d_steps.add(mo) = *s_steps.add(mo);
        }
    }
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
    score_tile_sdot_with_tier(
        SimdTier::detect(),
        n_blocks,
        tile_codes,
        tile_zps,
        tile_steps,
        q_i8,
        q_quads,
        q_scales,
        qhat_sums,
        bias_128,
        out,
    )
}

/// [`score_tile_sdot`] with an explicit tier (tests pin `Scalar` / every supported SIMD tier);
/// `tier` must be supported by this CPU (see [`SimdTier::detect`]).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_tile_sdot_with_tier(
    tier: SimdTier,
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

    #[cfg(target_arch = "x86_64")]
    if avx512::try_score_tile_sdot_avx512vnni(
        tier, n_blocks, tile_codes, tile_zps, tile_steps, q_quads, q_scales, qhat_sums, out,
    ) {
        return;
    }
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            score_tile_sdot_neon_dispatch(
                tier.has_dotprod(),
                n_blocks,
                tile_codes,
                tile_zps,
                tile_steps,
                q_i8,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                out,
            );
        },
        #[cfg(target_arch = "x86_64")]
        TierKind::Avx512Vnni | TierKind::Avx512 | TierKind::Avx2 => unsafe {
            score_tile_sdot_avx2(
                n_blocks, tile_codes, tile_zps, tile_steps, q_quads, q_scales, qhat_sums, bias_128,
                out,
            );
        },
        TierKind::Scalar => score_tile_sdot_scalar(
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
    score_subtile4_sdot_with_tier(
        SimdTier::detect(),
        n_blocks,
        tile_codes,
        tile_zps,
        tile_steps,
        sub,
        q_i8,
        q_quads,
        q_scales,
        qhat_sums,
        bias_128,
        out,
    )
}

/// [`score_subtile4_sdot`] with an explicit tier (tests pin `Scalar` / every supported SIMD tier);
/// `tier` must be supported by this CPU (see [`SimdTier::detect`]).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_subtile4_sdot_with_tier(
    tier: SimdTier,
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

    #[cfg(target_arch = "x86_64")]
    if avx512::try_score_subtile4_sdot_avx512vnni(
        tier, n_blocks, tile_codes, tile_zps, tile_steps, sub, q_quads, q_scales, qhat_sums, out,
    ) {
        return;
    }
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            score_subtile4_sdot_neon_dispatch(
                tier.has_dotprod(),
                n_blocks,
                tile_codes,
                tile_zps,
                tile_steps,
                sub,
                q_i8,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                out,
            );
        },
        #[cfg(target_arch = "x86_64")]
        TierKind::Avx512Vnni | TierKind::Avx512 | TierKind::Avx2 => unsafe {
            score_subtile4_sdot_avx2(
                n_blocks, tile_codes, tile_zps, tile_steps, sub, q_quads, q_scales, qhat_sums,
                bias_128, out,
            );
        },
        TierKind::Scalar => score_subtile4_sdot_scalar(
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
    score_doc_in_tile_sdot_with_tier(
        SimdTier::detect(),
        n_blocks,
        tile_codes,
        tile_zps,
        tile_steps,
        lane,
        q_i8,
        q_scales,
        qhat_sums,
        bias_128,
    )
}

/// [`score_doc_in_tile_sdot`] with an explicit tier (tests pin `Scalar` / every supported SIMD tier);
/// `tier` must be supported by this CPU (see [`SimdTier::detect`]).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_doc_in_tile_sdot_with_tier(
    tier: SimdTier,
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

    #[cfg(target_arch = "x86_64")]
    if let Some(v) = avx512::try_score_doc_in_tile_sdot_avx512vnni(
        tier, n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums,
    ) {
        return v;
    }
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            score_doc_in_tile_sdot_neon_dispatch(
                tier.has_dotprod(),
                n_blocks,
                tile_codes,
                tile_zps,
                tile_steps,
                lane,
                q_i8,
                q_scales,
                qhat_sums,
                bias_128,
            )
        },
        #[cfg(target_arch = "x86_64")]
        TierKind::Avx512Vnni | TierKind::Avx512 | TierKind::Avx2 => unsafe {
            score_doc_in_tile_sdot_avx2(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums,
                bias_128,
            )
        },
        TierKind::Scalar => score_doc_in_tile_sdot_scalar(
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
    score_doc_in_tile_i16_with_tier(
        SimdTier::detect(),
        n_blocks,
        tile_codes,
        tile_zps,
        tile_steps,
        lane,
        q_padded,
        q_sums,
    )
}

/// [`score_doc_in_tile_i16`] with an explicit tier (tests pin `Scalar` / every supported SIMD tier);
/// `tier` must be supported by this CPU (see [`SimdTier::detect`]).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_doc_in_tile_i16_with_tier(
    tier: SimdTier,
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

    #[cfg(target_arch = "x86_64")]
    if let Some(v) = avx512::try_score_doc_in_tile_i16_avx512(
        tier, n_blocks, tile_codes, tile_zps, tile_steps, lane, q_padded, q_sums,
    ) {
        return v;
    }
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            score_doc_in_tile_i16_neon(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_padded, q_sums,
            )
        },
        #[cfg(target_arch = "x86_64")]
        TierKind::Avx512Vnni | TierKind::Avx512 | TierKind::Avx2 => unsafe {
            score_doc_in_tile_i16_avx2(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_padded, q_sums,
            )
        },
        TierKind::Scalar => score_doc_in_tile_i16_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, lane, q_padded, q_sums,
        ),
    }
}

/// Pre-packed per-query SIMD state shared across worker partitions of a single query.
pub(crate) struct QueryPack {
    #[cfg(target_arch = "x86_64")]
    avx512: Option<avx512::Avx512QueryPack>,
}

impl QueryPack {
    /// Pre-pack `q_quads` for `tier` once before parallel or windowed tile scans.
    #[inline]
    #[must_use]
    pub(crate) fn new(tier: SimdTier, n_blocks: usize, q_quads: &[i32]) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx512: avx512::try_new_query_pack(tier, n_blocks, q_quads),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (tier, n_blocks, q_quads);
            Self {}
        }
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
    score_tiles_tracked_with_pack(
        tier, None, start_tile, n_tiles, valid_docs, n_blocks, tile_codes, tile_zps, tile_steps,
        r_l2, d_hat_l2, q_i8, q_quads, q_scales, qhat_sums, bias_128, q_l2, q_res_l2, out,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_tiles_tracked_with_pack(
    tier: SimdTier,
    pack: Option<&QueryPack>,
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
    #[cfg(not(target_arch = "x86_64"))]
    let _ = pack;
    assert_eq!(out.len(), valid_docs);
    assert!(valid_docs <= n_tiles * TILE_DOCS);
    // The NEON kernel reads `r_l2` / `d_hat_l2` unchecked per doc: bound them here (O(1)).
    assert!(start_tile * TILE_DOCS + valid_docs <= r_l2.len().min(d_hat_l2.len()));
    assert!((start_tile + n_tiles) * n_blocks * TILE_BLOCK_BYTES <= tile_codes.len());
    assert!((start_tile + n_tiles) * n_blocks * TILE_DOCS <= tile_zps.len().min(tile_steps.len()));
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

    #[cfg(target_arch = "x86_64")]
    if avx512::try_score_tiles_tracked_avx512vnni(
        tier,
        pack.and_then(|p| p.avx512.as_ref()),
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
    ) {
        return;
    }
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            score_tiles_tracked_neon_dispatch(
                tier.has_dotprod(),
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
        TierKind::Avx512Vnni | TierKind::Avx512 | TierKind::Avx2 => unsafe {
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
        TierKind::Scalar => {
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
    score_filtered_tracked_with_pack(
        tier,
        None,
        allowed_ids,
        base,
        count,
        n_blocks,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_filtered_tracked_with_pack(
    tier: SimdTier,
    pack: Option<&QueryPack>,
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
    #[cfg(not(target_arch = "x86_64"))]
    let _ = pack;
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

    #[cfg(target_arch = "x86_64")]
    if avx512::try_score_filtered_tracked_avx512vnni(
        tier,
        pack.and_then(|p| p.avx512.as_ref()),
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
    ) {
        return;
    }
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            score_filtered_tracked_neon_dispatch(
                tier.has_dotprod(),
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
        TierKind::Avx512Vnni | TierKind::Avx512 | TierKind::Avx2 => unsafe {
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
        TierKind::Scalar => {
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
    unsafe {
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
    unsafe {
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
    unsafe {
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
    unsafe {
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
    unsafe {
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
    unsafe {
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
                        let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                        out[pos + r] = (sub_vals[id % SUBTILE_DOCS], err);
                    }
                    pos += sub_run;
                } else {
                    const PF: usize = 2;
                    if pos + PF < count {
                        prefetch_doc_in_tile(
                            n_blocks,
                            tile_code_stride,
                            tile_meta_stride,
                            tile_codes,
                            tile_zps,
                            tile_steps,
                            tile,
                            ids[pos + PF],
                        );
                    }
                    let lane = first_id % TILE_DOCS;
                    let v = score_doc_in_tile_sdot_neon_dotprod(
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

/// # Safety
/// `dotprod` must only be `true` on a CPU with `dotprod` (callers pass
/// `tier.has_dotprod()`, which `SimdTier` only mints after detection).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_tile_sdot_neon_dispatch(
    dotprod: bool,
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
    if dotprod {
        unsafe {
            score_tile_sdot_neon_dotprod(
                n_blocks, tile_codes, tile_zps, tile_steps, q_quads, q_scales, qhat_sums, bias_128,
                out,
            );
        }
    } else {
        let _ = q_quads;
        score_tile_sdot_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, q_i8, q_scales, qhat_sums, bias_128, out,
        );
    }
}

/// # Safety
/// `dotprod` must only be `true` on a CPU with `dotprod` (callers pass
/// `tier.has_dotprod()`, which `SimdTier` only mints after detection).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_subtile4_sdot_neon_dispatch(
    dotprod: bool,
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
    if dotprod {
        unsafe {
            score_subtile4_sdot_neon_dotprod(
                n_blocks, tile_codes, tile_zps, tile_steps, sub, q_quads, q_scales, qhat_sums,
                bias_128, out,
            );
        }
    } else {
        let _ = q_quads;
        score_subtile4_sdot_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, sub, q_i8, q_scales, qhat_sums, bias_128,
            out,
        );
    }
}

/// # Safety
/// `dotprod` must only be `true` on a CPU with `dotprod` (callers pass
/// `tier.has_dotprod()`, which `SimdTier` only mints after detection).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_doc_in_tile_sdot_neon_dispatch(
    dotprod: bool,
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
    if dotprod {
        unsafe {
            score_doc_in_tile_sdot_neon_dotprod(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums,
                bias_128,
            )
        }
    } else {
        score_doc_in_tile_sdot_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums, bias_128,
        )
    }
}

/// # Safety
/// `dotprod` must only be `true` on a CPU with `dotprod` (callers pass
/// `tier.has_dotprod()`, which `SimdTier` only mints after detection).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_tiles_tracked_neon_dispatch(
    dotprod: bool,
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
    if dotprod {
        unsafe {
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

/// # Safety
/// `dotprod` must only be `true` on a CPU with `dotprod` (callers pass
/// `tier.has_dotprod()`, which `SimdTier` only mints after detection).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_filtered_tracked_neon_dispatch(
    dotprod: bool,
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
    if dotprod {
        unsafe {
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
    unsafe {
        let dots_64 = _mm256_cvtepi32_epi64(dot_128);
        let steps_64 = _mm256_cvtepu16_epi64(_mm_loadl_epi64(sp_ptr as *const __m128i));
        let zps_64 = _mm256_cvtepi16_epi64(_mm_loadl_epi64(zp_ptr as *const __m128i));
        let prod_step = _mm256_mul_epi32(dots_64, steps_64);
        let prod_zp = _mm256_mul_epi32(zps_64, qsum_64);
        _mm256_add_epi64(acc, _mm256_add_epi64(prod_step, prod_zp))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_pair_acc_avx2(
    pair_acc: core::arch::x86_64::__m256i,
    bias: i32,
    qscale: i32,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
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
#[inline]
unsafe fn subtile_dot_s_avx2(
    sub_ptr: *const i8,
    qq: &[i32],
    bias: i32,
    qscale: i32,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    unsafe {
        let mut pair_acc = _mm256_setzero_si256();
        for (g, &q_quad) in qq.iter().enumerate().take(QUADS_PER_BLOCK) {
            let c_128 = _mm_loadu_si128(sub_ptr.add(g * 16) as *const __m128i);
            let c_16 = _mm256_cvtepi8_epi16(c_128);
            let q_16 = _mm256_cvtepi8_epi16(_mm_set1_epi32(q_quad));
            pair_acc = _mm256_add_epi32(pair_acc, _mm256_madd_epi16(c_16, q_16));
        }
        reduce_pair_acc_avx2(pair_acc, bias, qscale)
    }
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
    unsafe {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        let cp_base = tile_codes.as_ptr();
        let zp_base = tile_zps.as_ptr();
        let sp_base = tile_steps.as_ptr();

        for b in 0..n_blocks {
            let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
            let p0 = cp_base.add(b * TILE_BLOCK_BYTES);
            let p1 = p0.add(SUBTILE_BLOCK_BYTES);
            let p2 = p0.add(2 * SUBTILE_BLOCK_BYTES);
            let p3 = p0.add(3 * SUBTILE_BLOCK_BYTES);

            // Hoist query quad widening across the four 4-doc sub-stripes of the tile.
            let mut pa0 = _mm256_setzero_si256();
            let mut pa1 = _mm256_setzero_si256();
            let mut pa2 = _mm256_setzero_si256();
            let mut pa3 = _mm256_setzero_si256();
            for (g, &q_quad) in qq.iter().enumerate().take(QUADS_PER_BLOCK) {
                let q_16 = _mm256_cvtepi8_epi16(_mm_set1_epi32(q_quad));
                let off = g * 16;
                let c0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(off) as *const __m128i));
                let c1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(off) as *const __m128i));
                let c2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(off) as *const __m128i));
                let c3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(off) as *const __m128i));
                pa0 = _mm256_add_epi32(pa0, _mm256_madd_epi16(c0, q_16));
                pa1 = _mm256_add_epi32(pa1, _mm256_madd_epi16(c1, q_16));
                pa2 = _mm256_add_epi32(pa2, _mm256_madd_epi16(c2, q_16));
                pa3 = _mm256_add_epi32(pa3, _mm256_madd_epi16(c3, q_16));
            }

            let bias = bias_128[b];
            let qscale = q_scales[b];
            let d0 = reduce_pair_acc_avx2(pa0, bias, qscale);
            let d1 = reduce_pair_acc_avx2(pa1, bias, qscale);
            let d2 = reduce_pair_acc_avx2(pa2, bias, qscale);
            let d3 = reduce_pair_acc_avx2(pa3, bias, qscale);

            let qsum_64 = _mm256_set1_epi64x(qhat_sums[b] as i64);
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
    unsafe {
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
    unsafe {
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

            let sum =
                _mm256_add_epi32(_mm256_madd_epi16(c_lo, q_lo), _mm256_madd_epi16(c_hi, q_hi));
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
    unsafe {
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
        unsafe {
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
        }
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
            unsafe {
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
            }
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
                unsafe {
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
                }
                for r in 0..sub_run {
                    let id = ids[pos + r];
                    let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                    out[pos + r] = (sub_vals[id % SUBTILE_DOCS], err);
                }
                pos += sub_run;
            } else {
                const PF: usize = 2;
                if pos + PF < count {
                    prefetch_doc_in_tile(
                        n_blocks,
                        tile_code_stride,
                        tile_meta_stride,
                        tile_codes,
                        tile_zps,
                        tile_steps,
                        tile,
                        ids[pos + PF],
                    );
                }
                let lane = first_id % TILE_DOCS;
                let v = unsafe {
                    score_doc_in_tile_sdot_avx2(
                        n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums, bias_128,
                    )
                };
                let err = q_res_l2 * (d_hat_l2[first_id] as u64) + q_l2 * (r_l2[first_id] as u64);
                out[pos] = (v, err);
                pos += 1;
            }
        }
    }
}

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

/// Pre-packed query broadcast/pair tables for scoring multiple tile ranges with
/// [`BatchQueryPack::score_tiles_tracked`] without re-packing or allocating per tile range.
pub struct BatchQueryPack<'a> {
    tier: SimdTier,
    n_blocks: usize,
    queries: &'a [BatchQuery<'a>],
    #[cfg(target_arch = "aarch64")]
    i8mm_tbl: Vec<i8>,
    #[cfg(target_arch = "x86_64")]
    avx512_tbl: Option<avx512::Avx512BatchTable>,
    #[cfg(target_arch = "x86_64")]
    avx2_tbl: Vec<core::arch::x86_64::__m256i>,
}

impl<'a> BatchQueryPack<'a> {
    /// Pack up to [`MAX_BATCH_Q`] queries once for repeated [`Self::score_tiles_tracked`] calls.
    #[must_use]
    pub fn new(tier: SimdTier, n_blocks: usize, queries: &'a [BatchQuery<'a>]) -> Self {
        assert!(queries.len() <= MAX_BATCH_Q);
        for q in queries {
            assert_eq!(q.q_i8.len(), n_blocks * 32);
            assert_eq!(q.q_quads.len(), n_blocks * QUADS_PER_BLOCK);
            assert_eq!(q.q_scales.len(), n_blocks);
            assert_eq!(q.qhat_sums.len(), n_blocks);
            assert_eq!(q.bias_128.len(), n_blocks);
        }
        #[cfg(target_arch = "aarch64")]
        let i8mm_tbl = if tier.kind() == TierKind::NeonI8mm && queries.len() > 1 {
            pack_batch_neon_i8mm(n_blocks, queries)
        } else {
            Vec::new()
        };
        #[cfg(target_arch = "x86_64")]
        let avx512_tbl = if queries.len() > 1 {
            avx512::try_pack_batch_avx512vnni(tier, n_blocks, queries)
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
    pub const fn is_empty(&self) -> bool {
        self.queries.is_empty()
    }

    /// Score full-corpus tiles `[start_tile .. start_tile + n_tiles)` for all queries in `self`
    /// with zero heap allocations. `outs[i]` receives query `i`'s `(val, err)` pairs, bit-identical
    /// to [`score_tiles_tracked_with_tier`].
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
        if self.tier.kind() == TierKind::NeonI8mm && self.queries.len() > 1 {
            // SAFETY: `NeonI8mm` is only minted when dotprod + i8mm are detected; `i8mm_tbl` was
            // packed for `self.n_blocks` and `self.queries`, and slice bounds are asserted above.
            unsafe {
                score_tiles_batch_neon_i8mm(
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
    BatchQueryPack::new(tier, n_blocks, queries).score_tiles_tracked(
        start_tile, n_tiles, valid_docs, tile_codes, tile_zps, tile_steps, r_l2, d_hat_l2, outs,
    );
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
    unsafe {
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
    unsafe {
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
}

/// `acc += smmla(a, b)`: the 2x2 `i32` block `acc[2i + j] += Σ_k a[8i + k]·b[8j + k]` (one
/// ARMv8.6 `SMMLA`). Inline `asm!` because `vmmlaq_s32` is still unstable (rust#117223).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
#[inline]
unsafe fn smmla(
    mut acc: core::arch::aarch64::int32x4_t,
    a: core::arch::aarch64::int8x16_t,
    b: core::arch::aarch64::int8x16_t,
) -> core::arch::aarch64::int32x4_t {
    unsafe {
        core::arch::asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// Pack query pairs for [`score_tiles_batch_neon_i8mm`].
///
/// Block-major layout per `(block b, pair p)` (`PAIR_ROW` bytes): 4 octets (dims `8k..8k+8`) as
/// 16 bytes `[q_2p | q_2p+1]`, then `[bias_a, bias_b] x 2`, `[scale_a, scale_b] x 2`, and
/// `[qsum_a, qsum_b] x 2` as `i32` (matching the SMMLA 2x2 doc-major, query-minor output). An odd
/// final query pairs with itself and its duplicate output is discarded.
#[cfg(target_arch = "aarch64")]
fn pack_batch_neon_i8mm(n_blocks: usize, queries: &[BatchQuery<'_>]) -> Vec<i8> {
    let nq = queries.len();
    let np = nq.div_ceil(2);
    let mut qtab = vec![0i8; np * n_blocks * PAIR_ROW];
    for b in 0..n_blocks {
        for p in 0..np {
            let qa = &queries[2 * p];
            let qb = &queries[(2 * p + 1).min(nq - 1)];
            let row = (b * np + p) * PAIR_ROW;
            for k in 0..4 {
                let dst = row + k * 16;
                let src = b * 32 + k * 8;
                qtab[dst..dst + 8].copy_from_slice(&qa.q_i8[src..src + 8]);
                qtab[dst + 8..dst + 16].copy_from_slice(&qb.q_i8[src..src + 8]);
            }
            let words = [
                (qa.bias_128[b], qb.bias_128[b]),
                (qa.q_scales[b], qb.q_scales[b]),
                (qa.qhat_sums[b], qb.qhat_sums[b]),
            ];
            for (w, &(x, y)) in words.iter().enumerate() {
                for (j, v) in [x, y, x, y].into_iter().enumerate() {
                    let dst = row + 64 + w * 16 + j * 4;
                    for (o, byte) in v.to_ne_bytes().into_iter().enumerate() {
                        qtab[dst + o] = byte as i8;
                    }
                }
            }
        }
    }
    qtab
}

/// Batch kernel on `i8mm`: queries go in pairs, and one `SMMLA` scores 2 docs x 2 queries x 8
/// dims (32 MACs, twice an `SDOT`). Per `(block, 4-doc sub-stripe, k octet)` the 2-doc x 8-dim code
/// rows are zipped once and shared across all `np <= 4` query pairs in one pass (`24` live NEON
/// registers at `Q = 8`). The `i64` epilogue is the SDOT batch kernel's, so results are
/// bit-identical.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,i8mm")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_tiles_batch_neon_i8mm(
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
    qtab: &[i8],
    outs: &mut [&mut [(i64, u64)]],
) {
    let nq = queries.len();
    let np = nq.div_ceil(2);
    debug_assert!((2..=MAX_BATCH_Q).contains(&nq));
    debug_assert_eq!(qtab.len(), np * n_blocks * PAIR_ROW);
    let mut vals = [[0i64; SUBTILE_DOCS]; MAX_BATCH_Q];
    unsafe {
        for t in 0..n_tiles {
            let tile = start_tile + t;
            let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
            let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let out_off = t * TILE_DOCS;
            let take = (valid_docs - out_off).min(TILE_DOCS);
            for sub in 0..take.div_ceil(SUBTILE_DOCS) {
                match np {
                    1 => subtile_batch_i8mm::<1>(n_blocks, tc, tz, ts, sub, qtab, &mut vals[..2]),
                    2 => subtile_batch_i8mm::<2>(n_blocks, tc, tz, ts, sub, qtab, &mut vals[..4]),
                    3 => subtile_batch_i8mm::<3>(n_blocks, tc, tz, ts, sub, qtab, &mut vals[..6]),
                    _ => subtile_batch_i8mm::<4>(n_blocks, tc, tz, ts, sub, qtab, &mut vals[..8]),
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
}

/// Bytes per (query pair, block) row of the `i8mm` pair table: 64 code-dim bytes + 3 x 16.
#[cfg(target_arch = "aarch64")]
const PAIR_ROW: usize = 112;

/// One 4-doc sub-stripe x all `P` query pairs (`P <= 4`, `Q <= 8`) in one pass over all blocks.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,i8mm")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn subtile_batch_i8mm<const P: usize>(
    n_blocks: usize,
    tc: *const i8,
    tz: *const i16,
    ts: *const u16,
    sub: usize,
    qtab: &[i8],
    out: &mut [[i64; SUBTILE_DOCS]],
) {
    use core::arch::aarch64::*;
    unsafe {
        let mut lo_a = [vdupq_n_s64(0); P];
        let mut hi_a = [vdupq_n_s64(0); P];
        let mut lo_b = [vdupq_n_s64(0); P];
        let mut hi_b = [vdupq_n_s64(0); P];
        let qt = qtab.as_ptr();
        for b in 0..n_blocks {
            let block_qt = qt.add(b * P * PAIR_ROW);
            let mut r01 = [vdupq_n_s32(0); P];
            let mut r23 = [vdupq_n_s32(0); P];
            for pp in 0..P {
                // Seeded with the zero-point bias, as the SDOT kernel seeds its accumulator.
                let bias = vld1q_s32(block_qt.add(pp * PAIR_ROW + 64).cast::<i32>());
                r01[pp] = bias;
                r23[pp] = bias;
            }
            let p = tc.add(b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES);
            for k in 0..4 {
                let ce = vreinterpretq_s32_s8(vld1q_s8(p.add(32 * k)));
                let co = vreinterpretq_s32_s8(vld1q_s8(p.add(32 * k + 16)));
                let d01 = vreinterpretq_s8_s32(vzip1q_s32(ce, co));
                let d23 = vreinterpretq_s8_s32(vzip2q_s32(ce, co));
                for pp in 0..P {
                    let qk = vld1q_s8(block_qt.add(pp * PAIR_ROW + 16 * k));
                    r01[pp] = smmla(r01[pp], d01, qk);
                    r23[pp] = smmla(r23[pp], d23, qk);
                }
            }
            let meta = b * TILE_DOCS + sub * SUBTILE_DOCS;
            let zp = vmovl_s16(vld1_s16(tz.add(meta)));
            let st = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(ts.add(meta))));
            for pp in 0..P {
                let row = block_qt.add(pp * PAIR_ROW);
                let sc = vld1q_s32(row.add(80).cast::<i32>());
                let r01_s = vmulq_s32(r01[pp], sc);
                let r23_s = vmulq_s32(r23[pp], sc);
                let qh = vld1q_s32(row.add(96).cast::<i32>());
                // r01_s = [d0 qa, d0 qb, d1 qa, d1 qb] (likewise r23_s): de-interleave per query.
                let (da, db) = (vuzp1q_s32(r01_s, r23_s), vuzp2q_s32(r01_s, r23_s));
                lo_a[pp] = vmlal_laneq_s32::<0>(lo_a[pp], vget_low_s32(zp), qh);
                hi_a[pp] = vmlal_high_laneq_s32::<0>(hi_a[pp], zp, qh);
                lo_a[pp] = vmlal_s32(lo_a[pp], vget_low_s32(st), vget_low_s32(da));
                hi_a[pp] = vmlal_high_s32(hi_a[pp], st, da);
                lo_b[pp] = vmlal_laneq_s32::<1>(lo_b[pp], vget_low_s32(zp), qh);
                hi_b[pp] = vmlal_high_laneq_s32::<1>(hi_b[pp], zp, qh);
                lo_b[pp] = vmlal_s32(lo_b[pp], vget_low_s32(st), vget_low_s32(db));
                hi_b[pp] = vmlal_high_s32(hi_b[pp], st, db);
            }
        }
        for pp in 0..P {
            let oa = out.get_unchecked_mut(2 * pp).as_mut_ptr();
            vst1q_s64(oa, lo_a[pp]);
            vst1q_s64(oa.add(2), hi_a[pp]);
            let ob = out.get_unchecked_mut(2 * pp + 1).as_mut_ptr();
            vst1q_s64(ob, lo_b[pp]);
            vst1q_s64(ob.add(2), hi_b[pp]);
        }
    }
}

/// Writes up to `lanes` doc scores for one query into its output slice (with `err`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_subtile_batch(
    vals: &[i64],
    lanes: usize,
    doc0: usize,
    out_pos: usize,
    q: &BatchQuery<'_>,
    r_l2: &[u32],
    d_hat_l2: &[u32],
    o: &mut [(i64, u64)],
) {
    unsafe {
        for (l, &v) in vals.iter().enumerate().take(lanes) {
            let doc_idx = doc0 + l;
            let err = q.q_res_l2 * (*d_hat_l2.get_unchecked(doc_idx) as u64)
                + q.q_l2 * (*r_l2.get_unchecked(doc_idx) as u64);
            *o.get_unchecked_mut(out_pos + l) = (v, err);
        }
    }
}

/// Pack query quad broadcasts for [`score_tiles_batch_avx2`] in `(b, g, q)` order:
/// `tbl[(b * 8 + g) * nq + q]` sign-extends query `q`'s quad `g` of block `b` to `i16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_batch_avx2(
    n_blocks: usize,
    queries: &[BatchQuery<'_>],
) -> Vec<core::arch::x86_64::__m256i> {
    use core::arch::x86_64::*;
    let mut tbl = Vec::with_capacity(queries.len() * n_blocks * QUADS_PER_BLOCK);
    for b in 0..n_blocks {
        for g in 0..QUADS_PER_BLOCK {
            let idx = b * QUADS_PER_BLOCK + g;
            for q in queries {
                tbl.push(_mm256_cvtepi8_epi16(_mm_set1_epi32(q.q_quads[idx])));
            }
        }
    }
    tbl
}

/// One 4-doc sub-stripe x `G` queries (`G <= 4`, starting at `q0`) over `n_blocks` in ~10 YMMs
/// (zero YMM register spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn subtile_batch_avx2<const G: usize>(
    n_blocks: usize,
    tc: *const i8,
    tz: *const i16,
    ts: *const u16,
    sub: usize,
    queries: &[BatchQuery<'_>],
    nq: usize,
    q0: usize,
    tbl: &[core::arch::x86_64::__m256i],
    out: &mut [[i64; SUBTILE_DOCS]],
) {
    use core::arch::x86_64::*;
    unsafe {
        let mut acc = [_mm256_setzero_si256(); G];
        let tb_ptr = tbl.as_ptr();
        for b in 0..n_blocks {
            let p = tc.add(b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES);
            let mut pair_acc = [_mm256_setzero_si256(); G];
            for g in 0..QUADS_PER_BLOCK {
                let cg = _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(g * 16) as *const __m128i));
                let qt = tb_ptr.add((b * QUADS_PER_BLOCK + g) * nq + q0);
                for (qi, pa) in pair_acc.iter_mut().enumerate().take(G) {
                    *pa = _mm256_add_epi32(*pa, _mm256_madd_epi16(cg, *qt.add(qi)));
                }
            }
            let meta = b * TILE_DOCS + sub * SUBTILE_DOCS;
            let steps_64 = _mm256_cvtepu16_epi64(_mm_loadl_epi64(ts.add(meta) as *const __m128i));
            let zps_64 = _mm256_cvtepi16_epi64(_mm_loadl_epi64(tz.add(meta) as *const __m128i));
            for qi in 0..G {
                let q = queries.get_unchecked(q0 + qi);
                let d = reduce_pair_acc_avx2(
                    pair_acc[qi],
                    *q.bias_128.get_unchecked(b),
                    *q.q_scales.get_unchecked(b),
                );
                let qsum_64 = _mm256_set1_epi64x(*q.qhat_sums.get_unchecked(b) as i64);
                let prod_step = _mm256_mul_epi32(_mm256_cvtepi32_epi64(d), steps_64);
                let prod_zp = _mm256_mul_epi32(zps_64, qsum_64);
                acc[qi] = _mm256_add_epi64(acc[qi], _mm256_add_epi64(prod_step, prod_zp));
            }
        }
        for (qi, &acc_q) in acc.iter().enumerate().take(G) {
            _mm256_storeu_si256(
                out.get_unchecked_mut(qi).as_mut_ptr() as *mut __m256i,
                acc_q,
            );
        }
    }
}

/// AVX2 batch, register-blocked in groups of up to 4 queries with `sub` outside `b` so all
/// accumulators stay in YMM registers (no spills). Arithmetic matches `subtile_dot_s_avx2` +
/// `accum_subtile4_avx2` (bit-identical).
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
    tbl: &[core::arch::x86_64::__m256i],
    outs: &mut [&mut [(i64, u64)]],
) {
    unsafe {
        let nq = queries.len();
        debug_assert!((2..=MAX_BATCH_Q).contains(&nq));
        debug_assert_eq!(tbl.len(), nq * n_blocks * QUADS_PER_BLOCK);
        let mut vals = [[0i64; SUBTILE_DOCS]; MAX_BATCH_Q];
        for t in 0..n_tiles {
            let tile = start_tile + t;
            let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
            let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let out_off = t * TILE_DOCS;
            let take = (valid_docs - out_off).min(TILE_DOCS);
            for sub in 0..take.div_ceil(SUBTILE_DOCS) {
                let mut q0 = 0usize;
                while q0 < nq {
                    let g = (nq - q0).min(4);
                    let out_g = &mut vals[q0..q0 + g];
                    match g {
                        1 => subtile_batch_avx2::<1>(
                            n_blocks, tc, tz, ts, sub, queries, nq, q0, tbl, out_g,
                        ),
                        2 => subtile_batch_avx2::<2>(
                            n_blocks, tc, tz, ts, sub, queries, nq, q0, tbl, out_g,
                        ),
                        3 => subtile_batch_avx2::<3>(
                            n_blocks, tc, tz, ts, sub, queries, nq, q0, tbl, out_g,
                        ),
                        _ => subtile_batch_avx2::<4>(
                            n_blocks, tc, tz, ts, sub, queries, nq, q0, tbl, out_g,
                        ),
                    }
                    q0 += g;
                }
                let lane0 = sub * SUBTILE_DOCS;
                let lanes = (take - lane0).min(SUBTILE_DOCS);
                for (qi, (q, o)) in queries.iter().zip(outs.iter_mut()).enumerate() {
                    store_subtile_batch(
                        &vals[qi],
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
}
