//! Float to integer boundary: every conversion of `f32` / `f64` input into the integer
//! domain (finite checks, `i16` code quantization, unit-vector preparation, Q20.20 norms).

use crate::error::{Result, UltrafineError};
use crate::simd::SimdTier;
use crate::simd::quantize::{unit_codes, unit_codes_f32, unit_codes_f64};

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

/// Quantize `src` (`logical_dim`) into `dst` (`padded_dim >= logical_dim`) by the unit rule of
/// [`quantize_f32_to_i16`], zero-padding trailing elements.
///
/// # Errors
/// `DimMismatch` when `dst.len() < src.len()`; `NonFiniteVector`, `NormOutOfRange`.
#[inline]
pub fn quantize_f32_to_i16_padded(src: &[f32], dst: &mut [i16]) -> Result<()> {
    check_padded(src.len(), dst.len())?;
    prepare_unit_f32_into(src, dst).map(|_| ())
}

/// `f64` form of [`quantize_f32_to_i16_padded`] (same codes for the same values).
///
/// # Errors
/// As [`quantize_f32_to_i16_padded`].
#[cfg(feature = "__internals")]
#[inline]
pub fn quantize_f64_to_i16_padded(src: &[f64], dst: &mut [i16]) -> Result<()> {
    check_padded(src.len(), dst.len())?;
    prepare_unit_f64_into(src, dst).map(|_| ())
}

/// Quantize `src` into `dst` (`dst.len() == src.len()`) by the unit rule: each value widened
/// exactly to `f64`, values with `|x| < 2^-511` count as `0`, `unit = x / ‖x‖` in `f64` clamped
/// to `[-1, 1]`, `code = round_ties_even(unit · 32767)`; every code of the zero vector is `0`.
/// [`VerifiedStore`](crate::VerifiedStore) quantizes documents and queries with this rule.
/// Rejects any `NaN`/`Inf` coordinate (`NonFiniteVector`) and `‖x‖ >= 2^20` (`NormOutOfRange`).
///
/// # Errors
/// `DimMismatch` when the lengths differ; `NonFiniteVector`, `NormOutOfRange`.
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

/// `e` from quantizing row `row` of a `[n * dim]` buffer, with `NonFiniteVector::index` made an
/// index into the whole buffer.
pub(crate) fn in_row(e: UltrafineError, row: usize, dim: usize) -> UltrafineError {
    match e {
        UltrafineError::NonFiniteVector { index } => UltrafineError::NonFiniteVector {
            index: row * dim + index,
        },
        e => e,
    }
}

fn check_padded(logical: usize, padded: usize) -> Result<()> {
    if padded < logical {
        return Err(UltrafineError::DimMismatch {
            expected: logical,
            got: padded,
        });
    }
    Ok(())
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
    // `0 < y < 2^40 < 2^52`: adding `2^52` rounds ties-to-even in one FP add (no `rint` call)
    // and leaves the integer in the 52 mantissa bits.
    const SHIFT: f64 = (1u64 << 52) as f64;
    let y = norm * (1u64 << 20) as f64;
    let q = (y + SHIFT).to_bits() & ((1u64 << 52) - 1);
    Ok(q.clamp(1, NORM_Q20_LIMIT - 1))
}

/// Exact `f64` value of a Q20.20 norm (`q < 2^40` fits the 53-bit mantissa).
#[inline]
pub(crate) fn q20_to_f64(q: u64) -> f64 {
    q as f64 / (1u64 << 20) as f64
}

/// `x` widened to `f64` exactly, independent of the FPU mode. A subnormal `f32` is rebuilt from
/// its bits (`mantissa · 2^-149`, all operands normal), because a thread with denormals-are-zero
/// set (by a `-ffast-math` library in the same process) would read it as `0` in a plain `as f64`.
/// Every widened value is a normal `f64` above `2^-511`, so the `f64` boundary path below treats
/// it like any other input (`tests/component_ftz.rs`).
#[inline]
pub fn widen_f32(x: f32) -> f64 {
    if x.is_subnormal() {
        const TWO_POW_M149: f64 = f64::from_bits((1023 - 149) << 52);
        let v = f64::from(x.to_bits() & 0x7f_ffff) * TWO_POW_M149;
        if x.is_sign_negative() { -v } else { v }
    } else {
        f64::from(x)
    }
}

/// `0` for a subnormal `f64`, else `x`; decided on the bits, so FTZ / DAZ cannot change it.
#[inline]
pub(crate) fn flush_subnormal_f64(x: f64) -> f64 {
    if x.is_subnormal() { 0.0 } else { x }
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

/// Unit codes and Q20.20 norm of an `f32` vector: each value widened exactly to `f64`, then the
/// [`prepare_unit_f64_padded`] rule. An `f32` vector and the same values as `f64` give identical
/// codes, so every binding and adapter stores and queries the same integers.
pub(crate) fn prepare_unit_f32_padded(v: &[f32], padded_dim: usize) -> Result<(Vec<i16>, u64)> {
    let mut padded = vec![0i16; padded_dim];
    let norm = prepare_unit_f32_into(v, &mut padded)?;
    Ok((padded, norm))
}

/// Unit codes and Q20.20 norm of an `f64` vector, the one float-to-integer rule for stored and
/// query vectors: values with `|x| < 2^-511` count as `0`; `unit = x / ‖x‖` in `f64`, clamped to
/// `[-1, 1]`; `code = round_ties_even(unit · 32767)`.
pub(crate) fn prepare_unit_f64_padded(v: &[f64], padded_dim: usize) -> Result<(Vec<i16>, u64)> {
    let mut padded = vec![0i16; padded_dim];
    let norm = prepare_unit_f64_into(v, &mut padded)?;
    Ok((padded, norm))
}

/// Quantize a unit `f32` vector directly into a pre-allocated padded `i16` slice (`dst.len() >= v.len()`).
pub(crate) fn prepare_unit_f32_into(v: &[f32], dst: &mut [i16]) -> Result<u64> {
    debug_assert!(dst.len() >= v.len());
    // Detect any non-finite (`exp == 0xff`) or subnormal (`exp == 0 && mant != 0`) element in one
    // branch-free pass. Normal finite `f32` values satisfy `|x| >= 2^-126 > 2^-511`, so neither
    // `widen_f32` nor `flush_tiny_f64` alters them.
    let mut bad = 0u32;
    for &x in v {
        let b = x.to_bits() & 0x7fff_ffff;
        bad |= u32::from(b >= 0x7f80_0000) | u32::from(b.wrapping_sub(1) < 0x007f_ffff);
    }
    let any_special = bad != 0;
    let mut sq = 0.0f64;
    if any_special {
        validate_finite_f32(v)?;
        for &x in v {
            let x = widen_f32(x);
            sq += x * x;
        }
    } else {
        for &x in v {
            let x = f64::from(x);
            sq += x * x;
        }
    }
    let plain = |v: &[f32], dst: &mut [i16], norm| unit_codes_f32(SimdTier::detect(), v, dst, norm);
    finish_unit_into(v, dst, sq, !any_special, plain, widen_f32)
}

/// Quantize a unit `f64` vector directly into a pre-allocated padded `i16` slice (`dst.len() >= v.len()`).
pub(crate) fn prepare_unit_f64_into(v: &[f64], dst: &mut [i16]) -> Result<u64> {
    validate_finite_f64(v)?;
    debug_assert!(dst.len() >= v.len());
    let mut sq = 0.0f64;
    for &x in v {
        let x = flush_tiny_f64(x);
        sq += x * x;
    }
    let plain = |v: &[f64], dst: &mut [i16], norm| unit_codes_f64(SimdTier::detect(), v, dst, norm);
    finish_unit_into(v, dst, sq, false, plain, flush_tiny_f64)
}

fn finish_unit_into<T: Copy>(
    v: &[T],
    dst: &mut [i16],
    sq: f64,
    all_normal: bool,
    plain: impl FnOnce(&[T], &mut [i16], f64),
    to_f64: impl Fn(T) -> f64,
) -> Result<u64> {
    /// `2^-100`.
    const PLAIN_MIN_NORM: f64 = f64::from_bits((1023 - 100) << 52);
    let norm = sq.sqrt();
    let norm_q20 = norm_to_q20(norm)?;
    if norm == 0.0 {
        dst.fill(0);
        return Ok(0);
    }
    let (codes, padding) = dst.split_at_mut(v.len());
    // With `norm >= 2^-100` (or when every value is already normal), every value that `to_f64`
    // treats specially is below `2^-126`, so its unit value is below `2^-26` and its code is 0
    // also without it. The plain loop has no branch per value and runs explicit SIMD.
    if all_normal || norm >= PLAIN_MIN_NORM {
        plain(v, codes, norm);
    } else {
        unit_codes(v, codes, norm, to_f64);
    }
    padding.fill(0);
    Ok(norm_q20)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::S_REF;

    /// The rule that rounds the unit value to `f32` before scaling; it disagrees with the `f64`
    /// rule on some inputs.
    fn f32_rounded_unit_codes(v: &[f32]) -> Vec<i16> {
        let norm = v
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        v.iter()
            .map(|&x| {
                let unit = (f64::from(x) / norm) as f32;
                (f64::from(unit.clamp(-1.0, 1.0)) * S_REF as f64).round_ties_even() as i16
            })
            .collect()
    }

    /// Deterministic normal-ish samples (sum of uniforms), no RNG dependency.
    fn vectors(n: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| ((0..4).map(|_| uniform()).sum::<f64>() - 2.0) as f32)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn f32_and_f64_inputs_give_identical_codes() {
        let dim = 768;
        let mut rows = vectors(1000, dim);
        let tiny = f32::from_bits(1);
        rows.push(vec![tiny; dim]); // all subnormal: a unit vector, not zero
        rows.push([vec![-tiny; dim - 1], vec![0.5]].concat());
        rows.push([vec![3.0e5_f32; 3], vec![1.0e-30; dim - 3]].concat());
        let mut f32_rule_differs = 0;
        for v in &rows {
            let wide: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
            let a = prepare_unit_f32_padded(v, dim).unwrap();
            let b = prepare_unit_f64_padded(&wide, dim).unwrap();
            assert_eq!(a, b);
            f32_rule_differs += usize::from(a.0 != f32_rounded_unit_codes(v));
        }
        // The sample hits inputs where the two rules disagree (~1.25% of random 768-d vectors).
        assert!(
            f32_rule_differs >= 3,
            "only {f32_rule_differs} vectors hit the f32-rounding disagreement"
        );
        let (codes, norm) = prepare_unit_f32_padded(&vec![tiny; dim], dim).unwrap();
        assert!(norm == 0 || codes.iter().all(|&c| c != 0));
    }

    /// The documented rule, value by value: on both sides of the norm where the loop changes, and
    /// near `2^-511`, where the flush decides codes.
    #[test]
    fn codes_follow_the_documented_rule_at_every_norm() {
        let dim = 96;
        let base = vectors(40, dim);
        let mut flushed = 0;
        for exp in [-507, -505, -500, -160, -140, -101, -100, -99, -60, 0, 19] {
            let scale = f64::from_bits(((1023 + exp) as u64) << 52);
            for row in &base {
                let mut v: Vec<f64> = row.iter().map(|&x| f64::from(x) * scale / 16.0).collect();
                v[0] = f64::from_bits(1);
                v[1] = f64::from_bits(511 << 52);
                if exp >= -160 {
                    // Alone it would set the norm of the smaller rows.
                    v[2] = f64::from(f32::from_bits(1));
                }
                let norm = v
                    .iter()
                    .map(|&x| flush_tiny_f64(x) * flush_tiny_f64(x))
                    .sum::<f64>()
                    .sqrt();
                let want: Vec<i16> = v
                    .iter()
                    .map(|&x| (flush_tiny_f64(x) / norm).clamp(-1.0, 1.0) * S_REF as f64)
                    .map(|y| y.round_ties_even() as i16)
                    .collect();
                let unflushed = |x: f64| (x / norm * S_REF as f64).round_ties_even() as i16;
                flushed += v
                    .iter()
                    .zip(&want)
                    .filter(|&(&x, &w)| w != unflushed(x))
                    .count();
                let mut got = vec![7i16; dim + 32];
                prepare_unit_f64_into(&v, &mut got).unwrap();
                assert_eq!(got[..dim], want[..], "norm {norm:e}");
                assert_eq!(got[dim..], [0; 32]);
            }
        }
        assert!(flushed > 100, "the flush decides only {flushed} codes");
    }

    #[test]
    fn widen_f32_is_exact() {
        for bits in (0..0x0080_0000u32).step_by(4099).chain([
            1,
            0x7f_ffff,
            0x0080_0000,
            0x3f80_0000,
            0x7f7f_ffff,
        ]) {
            for x in [f32::from_bits(bits), -f32::from_bits(bits)] {
                assert_eq!(widen_f32(x).to_bits(), f64::from(x).to_bits(), "{x:e}");
            }
        }
    }

    #[test]
    fn norm_to_q20_matches_round_ties_even() {
        let scale = (1u64 << 20) as f64;
        for norm in [
            0.0,
            1e-300,
            0.5 / scale,
            1.5 / scale,
            2.5 / scale,
            3.5 / scale,
            1.0,
            1234.5678,
            (1u64 << 20) as f64 - 0.1 / scale,
            (1u64 << 20) as f64 - 1.5 / scale,
        ] {
            let got = norm_to_q20(norm).unwrap();
            let want = if norm == 0.0 {
                0
            } else {
                ((norm * scale).round_ties_even() as u64).clamp(1, NORM_Q20_LIMIT - 1)
            };
            assert_eq!(got, want, "norm={norm:e}");
        }
    }
}

/// Float coordinate type accepted by the `VerifiedStore` vector APIs: `f32` or `f64`.
///
/// Both widen exactly to `f64` before quantization, so an `f32` vector and its `f64` widening
/// produce the same codes, norms, results and certificates. Sealed: no other type implements it.
pub trait FloatElem: sealed::Sealed + Copy + Send + Sync + 'static {}

impl FloatElem for f32 {}
impl FloatElem for f64 {}

pub(crate) mod sealed {
    use crate::error::Result;

    /// The per-type quantization entry points behind [`super::FloatElem`].
    #[allow(
        unnameable_types,
        reason = "unnameable outside the crate, so no other type can implement FloatElem"
    )]
    pub trait Sealed: Sized {
        /// `NonFiniteVector` at the first `NaN` / `Inf` coordinate.
        fn validate_finite(src: &[Self]) -> Result<()>;
        /// Unit codes padded to `padded_dim`, and the Q20.20 norm.
        fn prepare_unit_padded(src: &[Self], padded_dim: usize) -> Result<(Vec<i16>, u64)>;
        /// Unit codes written into `dst` (`dst.len() >= src.len()`), returning the Q20.20 norm.
        fn prepare_unit_into(src: &[Self], dst: &mut [i16]) -> Result<u64>;
    }

    impl Sealed for f32 {
        #[inline]
        fn validate_finite(src: &[Self]) -> Result<()> {
            super::validate_finite_f32(src)
        }
        #[inline]
        fn prepare_unit_padded(src: &[Self], padded_dim: usize) -> Result<(Vec<i16>, u64)> {
            super::prepare_unit_f32_padded(src, padded_dim)
        }
        #[inline]
        fn prepare_unit_into(src: &[Self], dst: &mut [i16]) -> Result<u64> {
            super::prepare_unit_f32_into(src, dst)
        }
    }

    impl Sealed for f64 {
        #[inline]
        fn validate_finite(src: &[Self]) -> Result<()> {
            super::validate_finite_f64(src)
        }
        #[inline]
        fn prepare_unit_padded(src: &[Self], padded_dim: usize) -> Result<(Vec<i16>, u64)> {
            super::prepare_unit_f64_padded(src, padded_dim)
        }
        #[inline]
        fn prepare_unit_into(src: &[Self], dst: &mut [i16]) -> Result<u64> {
            super::prepare_unit_f64_into(src, dst)
        }
    }
}
