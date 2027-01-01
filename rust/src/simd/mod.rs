//! Exact integer SIMD kernels (`aarch64` NEON, `x86_64` AVX-512BW / AVX2, + portable scalar fallback).
//!
//! All kernels are overflow-free across the full `i16` domain (`i16::MIN..=i16::MAX`) and `u8`
//! (`0..=255`), matching unbounded Lean 4 `Int` arithmetic bit-for-bit.

// Every AVX-512 kernel lives in an `avx512.rs`, so that `cargo xtask verify --coverage` can drop just
// these files on runners without AVX-512 VNNI (they cannot execute there).
mod dot;
pub(crate) mod quantize;
pub mod rows;

pub use dot::dot_i16_i16;
#[cfg(feature = "__internals")]
pub use dot::{
    dot_i16_i16_scalar, dot_i16_i16_with_tier, dot_i16_le_bytes, dot_i16_le_bytes_scalar,
    dot_i16_le_bytes_with_tier,
};
#[cfg(not(feature = "__internals"))]
pub(crate) use dot::{dot_i16_i16_with_tier, dot_i16_le_bytes_with_tier};

/// Consecutive docs that a scan drops together when none of them can reach the top `k`. Parallel
/// chunks start at a multiple of it. Rows are stored one after another, not by tile.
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

/// The highest x86 tier of a CPU with these features: `avx512` stands for F, BW and VL. The AVX-512
/// kernels also call AVX2 helpers.
#[cfg(target_arch = "x86_64")]
const fn x86_kind(avx2: bool, avx512: bool, vnni: bool) -> TierKind {
    match (avx2, avx512, vnni) {
        (true, true, true) => TierKind::Avx512Vnni,
        (true, true, false) => TierKind::Avx512,
        (true, false, _) => TierKind::Avx2,
        (false, _, _) => TierKind::Scalar,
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
            let avx512 = std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl");
            Self(x86_kind(
                std::is_x86_feature_detected!("avx2"),
                avx512,
                avx512 && std::is_x86_feature_detected!("avx512vnni"),
            ))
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
            // Each x86 tier has the features of the lower ones.
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx2 | TierKind::Avx512 | TierKind::Avx512Vnni => {
                (kind <= Self::detect().kind()).then_some(Self(kind))
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// `i8mm` without `dotprod` does not select kernels that need both.
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_tier_needs_every_feature_its_kernels_use() {
        assert_eq!(neon_kind(true, true), TierKind::NeonI8mm);
        assert_eq!(neon_kind(true, false), TierKind::NeonDotprod);
        assert_eq!(neon_kind(false, true), TierKind::Neon);
        assert_eq!(neon_kind(false, false), TierKind::Neon);
    }

    /// AVX-512 without AVX2, and VNNI without the rest, do not select kernels that need them.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn x86_tier_needs_every_feature_its_kernels_use() {
        assert_eq!(x86_kind(true, true, true), TierKind::Avx512Vnni);
        assert_eq!(x86_kind(true, true, false), TierKind::Avx512);
        assert_eq!(x86_kind(true, false, true), TierKind::Avx2);
        assert_eq!(x86_kind(true, false, false), TierKind::Avx2);
        assert_eq!(x86_kind(false, true, true), TierKind::Scalar);
    }
}
