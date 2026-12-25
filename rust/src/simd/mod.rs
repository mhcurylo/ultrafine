//! Exact integer SIMD kernels (`aarch64` NEON, `x86_64` AVX-512BW / AVX2, + portable scalar fallback).
//!
//! All kernels are overflow-free across the full `i16` domain (`i16::MIN..=i16::MAX`) and `u8`
//! (`0..=255`), matching unbounded Lean 4 `Int` arithmetic bit-for-bit.

// AVX-512 kernels live in their own file so `cargo xtask verify --coverage` can drop just them
// on runners without AVX-512 VNNI (they cannot execute there).
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
mod batch;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod gather;
#[cfg(target_arch = "aarch64")]
mod neon;
mod scalar;
mod tile;

pub use batch::BatchQuery;
pub use batch::BatchQueryPack;
pub use batch::EpilogueWidth;
pub use batch::MAX_BATCH_Q;
pub use batch::TileCentres;
pub use batch::WINDOW_TILES;
#[cfg(feature = "__internals")]
pub use batch::score_tiles_batch_tracked_with_tier;
pub use scalar::dot_i16_i16_scalar;
pub use scalar::dot_i16_le_bytes_scalar;
#[cfg(feature = "__internals")]
pub use scalar::dot_i16_u8_32_scalar;
#[cfg(feature = "__internals")]
pub use scalar::score_doc_blocks_scalar;
pub use scalar::score_doc_in_tile_i16_scalar;
pub use scalar::score_doc_in_tile_sdot_scalar;
pub use scalar::score_subtile4_sdot_scalar;
pub use scalar::score_tile_sdot_scalar;
pub(crate) use tile::pack_doc_into_scratch_tile;
pub(crate) use tile::prefetch_doc_in_tile;
pub(crate) use tile::tile_code_offset;

#[cfg(target_arch = "x86_64")]
use avx2::dot_i16_i16_avx2;
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
use avx2::dot_i16_le_bytes_avx2;
#[cfg(target_arch = "x86_64")]
use avx2::score_doc_in_tile_i16_avx2;
#[cfg(target_arch = "x86_64")]
#[cfg(feature = "__internals")]
use avx2::score_doc_in_tile_sdot_avx2;
#[cfg(target_arch = "x86_64")]
use avx2::score_filtered_tracked_avx2;
#[cfg(target_arch = "x86_64")]
#[cfg(feature = "__internals")]
use avx2::score_subtile4_sdot_avx2;
#[cfg(all(target_arch = "x86_64", feature = "__internals"))]
use avx2::score_tile_sdot_avx2;
#[cfg(target_arch = "x86_64")]
use avx2::score_tiles_tracked_avx2;
#[cfg(target_arch = "x86_64")]
use avx2::score_tiles_values_avx2;
#[cfg(target_arch = "aarch64")]
use neon::dot_i16_i16_neon;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use neon::dot_i16_le_bytes_neon;
#[cfg(target_arch = "aarch64")]
use neon::score_doc_in_tile_i16_neon;
#[cfg(target_arch = "aarch64")]
#[cfg(feature = "__internals")]
use neon::score_doc_in_tile_sdot_neon_dispatch;
#[cfg(target_arch = "aarch64")]
use neon::score_filtered_tracked_neon_dispatch;
#[cfg(target_arch = "aarch64")]
#[cfg(feature = "__internals")]
use neon::score_subtile4_sdot_neon_dispatch;
#[cfg(target_arch = "aarch64")]
#[cfg(feature = "__internals")]
use neon::score_tile_sdot_neon_dispatch;
#[cfg(target_arch = "aarch64")]
use neon::score_tiles_tracked_neon_dispatch;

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
    #[cfg_attr(
        all(target_arch = "aarch64", not(feature = "__internals")),
        expect(
            dead_code,
            reason = "aarch64 detection never selects Scalar; tests pin it via try_new"
        )
    )]
    Scalar,
    /// Plain NEON (ARMv8.0, e.g. Cortex-A72): SDOT kernels fall back to the scalar block path.
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// NEON + `dotprod` (SDOT; ARMv8.2+: Apple M, Neoverse, Graviton 2+, Cortex-A76+).
    #[cfg(target_arch = "aarch64")]
    NeonDotprod,
    /// `NeonDotprod` + `i8mm` (SMMLA; ARMv8.6+: Neoverse V1+ / N2+, Graviton 3+, Apple M2+).
    /// Batches of at least `I8MM_MIN_Q` queries use the SMMLA kernel; smaller batches and
    /// single queries use the SDOT ones.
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

/// Score one 16-doc vertical tile using the highest available SIMD `SDOT`/`VPDPBUSD`/AVX2 tier.
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(feature = "__internals")]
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
#[cfg(feature = "__internals")]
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

/// Score one 4-doc vertical sub-stripe (`sub in 0..4`) touching only 128 B/block.
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(feature = "__internals")]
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
#[cfg(feature = "__internals")]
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

/// Score a single document `(lane in 0..16)` inside a tile using `q_i8` via SIMD.
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(feature = "__internals")]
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
#[cfg(feature = "__internals")]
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

/// Whether [`score_tiles_values_with_tier`] writes the largest centre of each tile. On aarch64 it
/// does not: [`tile_top`] next to the test that reads it is 3-5% faster on 8,192 docs x 128.
pub(crate) const TOPS_FROM_VALUES: bool = cfg!(not(target_arch = "aarch64"));

/// The largest of a tile's centres.
#[inline(always)]
pub(crate) fn tile_top(vals: &[i64; TILE_DOCS]) -> i64 {
    vals.iter().fold(i64::MIN, |m, &v| m.max(v))
}

/// Stage-1 centres of every lane of tiles `start_tile..start_tile + out.len() / TILE_DOCS`, without
/// error terms, and with [`TOPS_FROM_VALUES`] the largest centre of each tile in `tops`. Padding
/// lanes of the last tile hold unspecified values, which its entry of `tops` covers too.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_tiles_values_with_tier(
    tier: SimdTier,
    start_tile: usize,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64],
    tops: &mut [i64],
) {
    let (tiles, rest) = out.as_chunks_mut::<TILE_DOCS>();
    assert!(rest.is_empty());
    assert_eq!(tiles.len(), tops.len());
    let end = start_tile + tiles.len();
    let (cs, ms) = (n_blocks * TILE_BLOCK_BYTES, n_blocks * TILE_DOCS);
    assert!(end * cs <= tile_codes.len());
    assert!(end * ms <= tile_zps.len().min(tile_steps.len()));
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_quads.len(), n_blocks * QUADS_PER_BLOCK);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);
    let codes = &tile_codes[start_tile * cs..];
    let zps = &tile_zps[start_tile * ms..];
    let steps = &tile_steps[start_tile * ms..];

    #[cfg(target_arch = "x86_64")]
    if avx512::try_score_tiles_values_avx512vnni(
        tier, n_blocks, codes, zps, steps, q_quads, q_scales, qhat_sums, tiles, tops,
    ) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if tier.has_dotprod() {
        // SAFETY: `has_dotprod` is only minted after detection; lengths are asserted above.
        unsafe {
            neon::score_tiles_values_neon_dotprod(
                n_blocks, codes, zps, steps, q_quads, q_scales, qhat_sums, bias_128, tiles,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if tier != SimdTier(TierKind::Scalar) {
        // SAFETY: every other x86 tier is only minted after AVX2 is detected; lengths are
        // asserted above.
        unsafe {
            score_tiles_values_avx2(
                n_blocks, codes, zps, steps, q_quads, q_scales, qhat_sums, bias_128, tiles, tops,
            );
        }
        return;
    }
    for ((t, vals), top) in tiles.iter_mut().enumerate().zip(tops) {
        let (tc, tz, ts) = (&codes[t * cs..], &zps[t * ms..], &steps[t * ms..]);
        score_tile_sdot_scalar(
            n_blocks, tc, tz, ts, q_i8, q_scales, qhat_sums, bias_128, vals,
        );
        if TOPS_FROM_VALUES {
            *top = tile_top(vals);
        }
    }
}

/// Score a filtered slice `allowed_ids[base..base + count]` with default exact `i64` epilogue
/// and no lazy error skip.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "__internals")]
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
    score_filtered_tracked_opts(
        tier,
        EpilogueWidth::I64,
        i64::MIN,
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

/// Score a filtered slice `allowed_ids[base..base + count]` (reading `allowed_ids[base + count..]`
/// only as prefetch lookahead) using subtile-aware dispatch, 4-way interleaved isolated gathers,
/// rolling in-loop prefetch, `width` epilogue selection, and optional Cosine lazy error skip
/// (`v < v_skip_thresh` emits `(i64::MIN, 0)` without reading `r_l2`/`d_hat_l2`).
#[allow(clippy::too_many_arguments)]
pub fn score_filtered_tracked_opts(
    tier: SimdTier,
    width: EpilogueWidth,
    v_skip_thresh: i64,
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

    // Keep lookahead past `base + count` visible to the rolling prefetcher across batch boundaries.
    let ids = &allowed_ids[base..];
    let tile_code_stride = n_blocks * TILE_BLOCK_BYTES;
    let tile_meta_stride = n_blocks * TILE_DOCS;

    #[cfg(target_arch = "x86_64")]
    if avx512::try_score_filtered_tracked_avx512vnni(
        tier,
        ids,
        count,
        width,
        v_skip_thresh,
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
    ) {
        return;
    }
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            score_filtered_tracked_neon_dispatch(
                tier.has_dotprod(),
                ids,
                count,
                width,
                v_skip_thresh,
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
                count,
                v_skip_thresh,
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
            let _ = width;
            let mut tile_vals = [0i64; TILE_DOCS];
            let mut sub_vals = [0i64; SUBTILE_DOCS];
            let mut pos = 0usize;
            while pos < count {
                let first_id = ids[pos];
                let tile = first_id / TILE_DOCS;
                let mut run = 1usize;
                let mut sub_mask = 1u8 << ((first_id % TILE_DOCS) >> 2);
                while pos + run < count && (ids[pos + run] / TILE_DOCS) == tile {
                    sub_mask |= 1u8 << ((ids[pos + run] % TILE_DOCS) >> 2);
                    run += 1;
                }
                let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
                let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                if run >= 2 {
                    if sub_mask.count_ones() >= 3 {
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
                    } else {
                        let mut m = sub_mask;
                        while m != 0 {
                            let sub = m.trailing_zeros() as usize;
                            m &= m - 1;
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
                            tile_vals[sub * SUBTILE_DOCS..(sub + 1) * SUBTILE_DOCS]
                                .copy_from_slice(&sub_vals);
                        }
                    }
                    for r in 0..run {
                        let id = ids[pos + r];
                        tile::emit_tracked(
                            &mut out[..count],
                            pos + r,
                            id,
                            tile_vals[id % TILE_DOCS],
                            v_skip_thresh,
                            q_l2,
                            q_res_l2,
                            r_l2,
                            d_hat_l2,
                        );
                    }
                    pos += run;
                } else {
                    let lane = first_id % TILE_DOCS;
                    let v = score_doc_in_tile_sdot_scalar(
                        n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums, bias_128,
                    );
                    tile::emit_tracked(
                        &mut out[..count],
                        pos,
                        first_id,
                        v,
                        v_skip_thresh,
                        q_l2,
                        q_res_l2,
                        r_l2,
                        d_hat_l2,
                    );
                    pos += 1;
                }
            }
        }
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
