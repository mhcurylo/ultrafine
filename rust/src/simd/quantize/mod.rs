//! Quantization kernels: float unit vectors to exact `i16` codes, blocks of exact values to `u8`
//! codes, and exact queries to `i8` codes. Every tier gives the same bits.

mod scalar;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(test)]
mod tests;

pub(crate) use scalar::unit_codes;

use super::rows::RowQuery;
use super::{SimdTier, TierKind};
use crate::types::BLOCK_SIZE;

const Q_RANGE: i32 = 255; // u8::MAX for INT8 asymmetric quantization

/// Largest block step [`quantize_block`] gives: `ceil(65535 / Q_RANGE)`, for a block that spans
/// the whole `i16` range.
pub(crate) const MAX_STEP: u16 = 257;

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
const BARRETT_M32: [u32; MAX_Q_SCALE + 1] = {
    let mut t = [0u32; MAX_Q_SCALE + 1];
    let mut d = 2usize;
    while d <= MAX_Q_SCALE {
        t[d] = (1u64 << 32).div_ceil(d as u64) as u32;
        d += 1;
    }
    t
};

/// `1.5 * 2^52`: adding it to `y` with `|y| <= 32767` rounds ties-to-even and places the integer
/// in the low 16 mantissa bits in two's complement.
const ROUND_SHIFT: f64 = 6_755_399_441_055_744.0;

/// One quantized block: the value of dimension `i` is `zp + step * codes[i]`.
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct QuantBlock {
    pub(crate) codes: [u8; BLOCK_SIZE],
    pub(crate) zp: i16,
    pub(crate) step: u16,
    /// Squared norms of the residual, of the quantized block, and of the exact block.
    pub(crate) res_sq: u64,
    pub(crate) d_hat_sq: u64,
    pub(crate) u_sq: u64,
}

/// Quantize 32 exact values with their minimum as zero point and the smallest step that spans them.
#[inline]
pub(crate) fn quantize_block(tier: SimdTier, blk: &[i16; BLOCK_SIZE]) -> QuantBlock {
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            neon::quantize_block(blk)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX-512 F, BW and VL.
        TierKind::Avx512Vnni | TierKind::Avx512 => unsafe { avx512::quantize_block(blk) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX2.
        TierKind::Avx2 => unsafe { avx2::quantize_block(blk) },
        TierKind::Scalar => scalar::quantize_block(blk),
    }
}

/// Fill the block sums of `q_padded` and its `i8` codes; returns the squared norms of the query and
/// of what the codes leave out.
#[inline]
pub(crate) fn fill_query(
    tier: SimdTier,
    q_padded: &[i16],
    sums: &mut [i32],
    codes: &mut RowQuery,
) -> (u64, u64) {
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            neon::fill_query(q_padded, sums, codes)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX-512 F, BW and VL.
        TierKind::Avx512Vnni | TierKind::Avx512 => unsafe {
            avx512::fill_query(q_padded, sums, codes)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX2.
        TierKind::Avx2 => unsafe { avx2::fill_query(q_padded, sums, codes) },
        TierKind::Scalar => scalar::fill_query(q_padded, sums, codes),
    }
}

/// [`unit_codes`] of `f32` values, each widened as it is.
#[inline]
pub(crate) fn unit_codes_f32(tier: SimdTier, v: &[f32], dst: &mut [i16], norm: f64) {
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            neon::unit_codes_f32(v, dst, norm)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX-512 F, BW and VL.
        TierKind::Avx512Vnni | TierKind::Avx512 => unsafe { avx512::unit_codes_f32(v, dst, norm) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX2.
        TierKind::Avx2 => unsafe { avx2::unit_codes_f32(v, dst, norm) },
        TierKind::Scalar => scalar::unit_codes(v, dst, norm, f64::from),
    }
}

/// [`unit_codes`] of `f64` values as they are.
#[inline]
pub(crate) fn unit_codes_f64(tier: SimdTier, v: &[f64], dst: &mut [i16], norm: f64) {
    match tier.kind() {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is mandatory on aarch64.
        TierKind::Neon | TierKind::NeonDotprod | TierKind::NeonI8mm => unsafe {
            neon::unit_codes_f64(v, dst, norm)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX-512 F, BW and VL.
        TierKind::Avx512Vnni | TierKind::Avx512 => unsafe { avx512::unit_codes_f64(v, dst, norm) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the tier has AVX2.
        TierKind::Avx2 => unsafe { avx2::unit_codes_f64(v, dst, norm) },
        TierKind::Scalar => scalar::unit_codes(v, dst, norm, |x| x),
    }
}
