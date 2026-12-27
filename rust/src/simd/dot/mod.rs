//! Exact `i16` dot products.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "aarch64")]
mod neon;
mod scalar;

pub use scalar::dot_i16_i16_scalar;
pub use scalar::dot_i16_le_bytes_scalar;

use super::{SimdTier, TierKind};
#[cfg(target_arch = "x86_64")]
use avx2::{dot_i16_i16_avx2, dot_i16_le_bytes_avx2};
#[cfg(target_arch = "x86_64")]
use avx512::{dot_i16_i16_avx512, dot_i16_le_bytes_avx512};
#[cfg(target_arch = "aarch64")]
use neon::dot_i16_i16_neon;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use neon::dot_i16_le_bytes_neon;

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
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64; lengths match.
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            dot_i16_i16_neon(a, b)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX-512 F and BW; lengths match.
        TierKind::Avx512Vnni | TierKind::Avx512 => unsafe { dot_i16_i16_avx512(a, b) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX2; lengths match.
        TierKind::Avx2 => unsafe { dot_i16_i16_avx2(a, b) },
        _ => dot_i16_i16_scalar(a, b),
    }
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
    match tier.kind() {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        // SAFETY: NEON mandatory on aarch64, little-endian, byte len == 2 * q.len().
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            dot_i16_le_bytes_neon(q, doc_le_bytes)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX-512 F and BW; byte len == 2 * q.len().
        TierKind::Avx512Vnni | TierKind::Avx512 => unsafe {
            dot_i16_le_bytes_avx512(q, doc_le_bytes)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX2; byte len == 2 * q.len().
        TierKind::Avx2 => unsafe { dot_i16_le_bytes_avx2(q, doc_le_bytes) },
        _ => dot_i16_le_bytes_scalar(q, doc_le_bytes),
    }
}
