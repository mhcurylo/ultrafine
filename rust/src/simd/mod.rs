//! Exact integer SIMD kernels (`aarch64` NEON, `x86_64` AVX-512BW / AVX2, + portable scalar fallback).
//!
//! All kernels are overflow-free across the full `i16` domain (`i16::MIN..=i16::MAX`) and `u8`
//! (`0..=255`), matching unbounded Lean 4 `Int` arithmetic bit-for-bit.

// AVX-512 kernels live in files of their own so `cargo xtask verify --coverage` can drop just them
// on runners without AVX-512 VNNI (they cannot execute there).
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod rows;
mod scalar;

pub use scalar::dot_i16_i16_scalar;
pub use scalar::dot_i16_le_bytes_scalar;

#[cfg(target_arch = "x86_64")]
use avx2::dot_i16_i16_avx2;
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
use avx2::dot_i16_le_bytes_avx2;
#[cfg(target_arch = "aarch64")]
use neon::dot_i16_i16_neon;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use neon::dot_i16_le_bytes_neon;

/// Docs that a Dot or L2 scan may drop together, and the row granularity of builder chunks.
pub const TILE_DOCS: usize = 16;

/// Which kernel family a [`SimdTier`] selects (plain data: naming a kind grants nothing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TierKind {
    #[cfg_attr(
        all(target_arch = "aarch64", not(feature = "__internals")),
        expect(
            dead_code,
            reason = "aarch64 detection never selects Scalar; tests pin it via try_new"
        )
    )]
    Scalar,
    /// Plain NEON (ARMv8.0, e.g. Cortex-A72): Stage 1 uses the scalar kernels.
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// NEON + `dotprod` (SDOT; ARMv8.2+: Apple M, Neoverse, Graviton 2+, Cortex-A76+).
    #[cfg(target_arch = "aarch64")]
    NeonDotprod,
    /// `NeonDotprod` + `i8mm` (USDOT, USMMLA; ARMv8.6+: Neoverse V1+ / N2+, Graviton 3+, Apple M2+).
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

/// The highest NEON tier of a CPU with these features. The `i8mm` kernels also use `dotprod`.
#[cfg(target_arch = "aarch64")]
const fn neon_kind(dotprod: bool, i8mm: bool) -> TierKind {
    match (dotprod, i8mm) {
        (true, true) => TierKind::NeonI8mm,
        (true, false) => TierKind::NeonDotprod,
        (false, _) => TierKind::Neon,
    }
}

impl SimdTier {
    /// Detect the highest supported exact integer SIMD tier on the current CPU.
    #[inline]
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self(neon_kind(
                std::arch::is_aarch64_feature_detected!("dotprod"),
                std::arch::is_aarch64_feature_detected!("i8mm"),
            ))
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
    #[cfg(feature = "__internals")]
    pub const fn scalar() -> Self {
        Self(TierKind::Scalar)
    }

    /// `kind` as a tier if this CPU can run it (for pinning a lower tier in tests / benches).
    #[must_use]
    #[cfg(feature = "__internals")]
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
    #[cfg(feature = "__internals")]
    pub fn supported() -> Vec<Self> {
        let mut kinds = vec![TierKind::Scalar];
        #[cfg(target_arch = "aarch64")]
        kinds.extend([TierKind::Neon, TierKind::NeonDotprod, TierKind::NeonI8mm]);
        #[cfg(target_arch = "x86_64")]
        kinds.extend([TierKind::Avx2, TierKind::Avx512, TierKind::Avx512Vnni]);
        kinds.into_iter().filter_map(Self::try_new).collect()
    }

    /// The kernel family this tier selects.
    #[inline]
    #[must_use]
    pub const fn kind(self) -> TierKind {
        self.0
    }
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

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    /// `i8mm` without `dotprod` does not select kernels that need both.
    #[test]
    fn neon_tier_needs_every_feature_its_kernels_use() {
        assert_eq!(neon_kind(true, true), TierKind::NeonI8mm);
        assert_eq!(neon_kind(true, false), TierKind::NeonDotprod);
        assert_eq!(neon_kind(false, true), TierKind::Neon);
        assert_eq!(neon_kind(false, false), TierKind::Neon);
    }
}
