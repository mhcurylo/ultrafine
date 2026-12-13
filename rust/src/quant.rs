//! Float to integer boundary: every conversion of `f32` / `f64` input into the integer
//! domain (finite checks, `i16` code quantization, unit-vector preparation, Q20.20 norms).

use crate::engine::S_REF;
use crate::error::{Result, UltrafineError};

/// Validate that all `f32` coordinates are finite.
#[inline]
pub fn validate_finite_f32(src: &[f32]) -> Result<()> {
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
    }
    Ok(())
}

/// Validate that all `f64` coordinates are finite.
#[inline]
pub fn validate_finite_f64(src: &[f64]) -> Result<()> {
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
    }
    Ok(())
}

/// Quantize `src` (`logical_dim`) into `dst` (`padded_dim >= logical_dim`), zero-padding trailing
/// elements. Rejects any `NaN`/`Inf` coordinate.
#[inline]
pub fn quantize_f32_to_i16_padded(src: &[f32], dst: &mut [i16]) -> Result<()> {
    if dst.len() < src.len() {
        return Err(UltrafineError::DimMismatch {
            expected: src.len(),
            got: dst.len(),
        });
    }
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
        let clamped = x.clamp(-1.0, 1.0);
        let scaled = (clamped as f64 * (S_REF as f64)).round_ties_even() as i64;
        dst[idx] = scaled.clamp(-S_REF, S_REF) as i16;
    }
    dst[src.len()..].fill(0);
    Ok(())
}

/// Quantize `f64` `src` (`logical_dim`) into `dst` (`padded_dim >= logical_dim`), zero-padding
/// trailing elements. Rejects any `NaN`/`Inf` coordinate.
#[inline]
pub fn quantize_f64_to_i16_padded(src: &[f64], dst: &mut [i16]) -> Result<()> {
    if dst.len() < src.len() {
        return Err(UltrafineError::DimMismatch {
            expected: src.len(),
            got: dst.len(),
        });
    }
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
        let clamped = x.clamp(-1.0, 1.0);
        let scaled = (clamped * (S_REF as f64)).round_ties_even() as i64;
        dst[idx] = scaled.clamp(-S_REF, S_REF) as i16;
    }
    dst[src.len()..].fill(0);
    Ok(())
}

/// Convert a single `f32` vector (typically L2-normalized in `[-1, 1]`) to exact `i16` reference.
/// Uses `round_ties_even` (`f32::round_ties_even` matches NumPy `np.rint`).
#[inline]
pub fn quantize_f32_to_i16(src: &[f32], dst: &mut [i16]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(UltrafineError::DimMismatch {
            expected: src.len(),
            got: dst.len(),
        });
    }
    quantize_f32_to_i16_padded(src, dst)
}

/// Exclusive upper bound of a Q20.20 norm (`‖x‖ < 2^20`).
pub const NORM_Q20_LIMIT: u64 = 1 << 40;

/// `‖x‖` → Q20.20 at the ingest boundary: `0` only for the zero vector, else
/// `max(1, round_ties_even(‖x‖ · 2^20))`; `NormOutOfRange` unless `0 <= ‖x‖ < 2^20`.
pub(crate) fn norm_to_q20(norm: f64) -> Result<u64> {
    if !(0.0..(1u64 << 20) as f64).contains(&norm) {
        return Err(UltrafineError::NormOutOfRange { norm });
    }
    if norm == 0.0 {
        return Ok(0);
    }
    Ok(((norm * (1u64 << 20) as f64).round_ties_even() as u64).clamp(1, NORM_Q20_LIMIT - 1))
}

/// Exact `f64` value of a Q20.20 norm (`q < 2^40` fits the 53-bit mantissa).
#[inline]
pub(crate) fn q20_to_f64(q: u64) -> f64 {
    q as f64 / (1u64 << 20) as f64
}

/// `0` for a subnormal, else `x`. Decided on the bits, so a thread whose FPU flushes or ignores
/// subnormals (FTZ / DAZ, set by a `-ffast-math` library in the same process) computes the same
/// operands as a default thread. Every other value on the boundary path is normal or rounds to
/// code `0` in both modes (`tests/component_ftz.rs`).
#[inline]
pub(crate) fn flush_subnormal_f32(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0
    } else {
        x
    }
}

/// [`flush_subnormal_f32`] for `f64`.
#[inline]
pub(crate) fn flush_subnormal_f64(x: f64) -> f64 {
    if x.is_subnormal() {
        0.0
    } else {
        x
    }
}

/// `0` for `|x| < 2^-511` (biased exponent below 512), else `x`. Every surviving nonzero square
/// is then `>= 2^-1022`, a normal `f64`, so `sum x_i^2 >= x_j^2` holds in every FTZ / DAZ mode and
/// `|x_j / ‖x‖| <= 1` keeps `U_d <= u_sq_bound(d)`. Flushing only subnormal squares would drop
/// `x_j^2` from the norm while `x_j / ‖x‖` stays near `1`.
#[inline]
pub(crate) fn flush_tiny_f64(x: f64) -> f64 {
    const EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
    if x.to_bits() & EXP_MASK < 512 << 52 {
        0.0
    } else {
        x
    }
}

pub(crate) fn prepare_unit_f32_padded(v: &[f32], padded_dim: usize) -> Result<(Vec<i16>, u64)> {
    validate_finite_f32(v)?;
    let mut sq = 0.0f64;
    for &x in v {
        // A normal f32 squared is a normal f64 (>= 2^-252): no flush needed after the product.
        let xd = flush_subnormal_f32(x) as f64;
        sq += xd * xd;
    }
    let norm = sq.sqrt();
    let norm_q20 = norm_to_q20(norm)?;
    let mut padded_i16 = vec![0i16; padded_dim];
    if norm == 0.0 {
        return Ok((padded_i16, 0));
    }
    let scale = S_REF as f64;
    for (dst, &x) in padded_i16.iter_mut().zip(v.iter()) {
        let unit = ((flush_subnormal_f32(x) as f64) / norm) as f32;
        let scaled = (unit.clamp(-1.0, 1.0) as f64 * scale).round_ties_even() as i64;
        *dst = scaled.clamp(-S_REF, S_REF) as i16;
    }
    Ok((padded_i16, norm_q20))
}

pub(crate) fn prepare_unit_f64_padded(v: &[f64], padded_dim: usize) -> Result<(Vec<i16>, u64)> {
    validate_finite_f64(v)?;
    let mut sq = 0.0f64;
    for &x in v {
        let x = flush_tiny_f64(x);
        sq += x * x;
    }
    let norm = sq.sqrt();
    let norm_q20 = norm_to_q20(norm)?;
    let mut padded_i16 = vec![0i16; padded_dim];
    if norm == 0.0 {
        return Ok((padded_i16, 0));
    }
    let scale = S_REF as f64;
    for (dst, &x) in padded_i16.iter_mut().zip(v.iter()) {
        let unit = (flush_tiny_f64(x) / norm).clamp(-1.0, 1.0);
        let scaled = (unit * scale).round_ties_even() as i64;
        *dst = scaled.clamp(-S_REF, S_REF) as i16;
    }
    Ok((padded_i16, norm_q20))
}
