//! Exact `score_threshold` for all three metrics.
//!
//! Hits carry exact integers: Dot `P = N_q N_d D` with score `P / Q`; L2 `num = Q dist^2 >= 0`
//! with score `1 / (1 + dist)`; cosine the exact `INT16`-ref dot `D` with value `D / S_REF^2`
//! (clamped to `[-1, 1]` raw, `[0, 1]` canonical); `Q = S_REF^2 2^40`. A finite `f64` threshold is exactly
//! `t = ±m 2^e` (`m < 2^53`), so every comparison below is decided in integers with no rounding
//! rule: the presented `f64` score never takes part. Every width is bounded by the operand
//! *types* (`|P| < 2^127`, `num < 2^128`), not by the norm contract.

use crate::engine::S_REF;

/// `Q = S_REF^2 2^40` (`< 2^70`).
const Q: u128 = ((S_REF as u128) * (S_REF as u128)) << 40;

/// A finite nonzero `f64` as `(negative, m, e)` with `|t| = m 2^e`, `0 < m < 2^53`.
fn decompose(t: f64) -> (bool, u64, i32) {
    let bits = t.to_bits();
    let neg = bits >> 63 == 1;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if exp == 0 {
        (neg, frac, -1074)
    } else {
        (neg, frac | (1u64 << 52), exp - 1075)
    }
}

/// 256-bit unsigned as `(hi, lo)`; tuple order is numeric order.
type U256 = (u128, u128);

fn mul_wide(a: u128, b: u128) -> U256 {
    let (a1, a0) = (a >> 64, a & u128::from(u64::MAX));
    let (b1, b0) = (b >> 64, b & u128::from(u64::MAX));
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 64) + (p01 & u128::from(u64::MAX)) + (p10 & u128::from(u64::MAX));
    let lo = (p00 & u128::from(u64::MAX)) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (hi, lo)
}

/// `x 2^s`, or `None` if it does not fit 256 bits.
fn shl(x: U256, s: u32) -> Option<U256> {
    let (hi, lo) = x;
    if x == (0, 0) {
        return Some(x);
    }
    let bits = if hi != 0 {
        256 - hi.leading_zeros()
    } else {
        128 - lo.leading_zeros()
    };
    if bits + s > 256 {
        return None;
    }
    Some(match s {
        0 => x,
        1..=127 => ((hi << s) | (lo >> (128 - s)), lo << s),
        _ => (lo << (s - 128), 0),
    })
}

/// Dot (score = raw): `P / Q >= t`, i.e. `P >= ceil(t Q)`.
pub(crate) fn dot_at_least(p: i128, t: f64) -> bool {
    if t.is_nan() {
        return false;
    }
    if t.is_infinite() {
        return t < 0.0;
    }
    if t == 0.0 {
        return p >= 0;
    }
    let (neg, m, e) = decompose(t);
    // x = ±m S^2 (< 2^83); cutoff = ceil(x 2^(40 + e)).
    let x = i128::from(m) * i128::from(S_REF) * i128::from(S_REF);
    let x = if neg { -x } else { x };
    let sh = 40 + e;
    let cutoff = if sh >= 0 {
        let sh = sh as u32;
        if 128 - x.unsigned_abs().leading_zeros() + sh > 126 {
            // |t Q| >= 2^126 > |P| for every stored P (< 2^111): sign decides.
            return neg;
        }
        x << sh
    } else {
        // ceil(x / 2^k) = -floor(-x / 2^k); |x| < 2^83, so k >= 127 is the same as k = 127.
        let k = (-sh).min(127) as u32;
        -((-x) >> k)
    };
    p >= cutoff
}

/// Cosine: `clamp(D / S_REF^2, lo, 1) >= t`, with `lo = -1` (raw) or `0` (canonical score).
/// For `lo < t <= 1` the clamp does not change the answer, and `D / S_REF^2 = (D 2^40) / Q`
/// (`|D 2^40| < 2^104`), so the test is [`dot_at_least`] on `D 2^40`.
pub(crate) fn cosine_at_least(d: i64, t: f64, lo: f64) -> bool {
    if t.is_nan() {
        return false;
    }
    if t <= lo {
        return true; // value >= lo (and -inf)
    }
    if t > 1.0 {
        return false; // value <= 1 (and +inf)
    }
    dot_at_least(i128::from(d) << 40, t)
}

/// L2 score: `1 / (1 + dist) >= t` with `dist^2 = num / Q`.
pub(crate) fn l2_score_at_least(num: u128, t: f64) -> bool {
    if t.is_nan() {
        return false;
    }
    if t <= 0.0 {
        return true; // score > 0 (and -inf)
    }
    if t > 1.0 {
        return false; // score <= 1 (and +inf)
    }
    if t == 1.0 {
        return num == 0;
    }
    // 0 < t = m / 2^k < 1:  dist <= (2^k - m) / m  <=>  num m^2 <= Q (2^k - m)^2.
    let (_, m, e) = decompose(t);
    let k = (-e) as u32;
    if k >= 83 {
        // t < 2^-30, so 2^k - m > 2^(k-1): RHS >= Q 2^(2k-2) >= 2^234 > num m^2 (< 2^234).
        return true;
    }
    let a = (1u128 << k) - u128::from(m); // < 2^82
    let (a2h, a2l) = mul_wide(a, a); // < 2^164
    let (h1, l1) = mul_wide(a2l, Q);
    let rhs = (h1 + a2h * Q, l1); // < 2^234
    let m = u128::from(m);
    mul_wide(num, m * m) <= rhs
}

/// L2 raw (`raw = dist`): `dist >= t`, i.e. `num >= Q t^2`.
pub(crate) fn l2_dist_at_least(num: u128, t: f64) -> bool {
    if t.is_nan() {
        return false;
    }
    if t <= 0.0 {
        return true; // dist >= 0 (and -inf)
    }
    if t.is_infinite() {
        return false;
    }
    let (_, m, e) = decompose(t);
    let m = u128::from(m);
    let qm2 = mul_wide(Q, m * m); // < 2^176
    if e >= 0 {
        // num >= Q m^2 2^(2e); num < 2^128.
        match shl(qm2, 2 * e as u32) {
            Some(rhs) => (0, num) >= rhs,
            None => false,
        }
    } else {
        // num 2^(2k) >= Q m^2.
        match shl((0, num), 2 * (-e) as u32) {
            Some(lhs) => lhs >= qm2,
            None => true, // lhs >= 2^256 > qm2 (num > 0 here, else shl fits)
        }
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)] // powers of two: exact
mod tests {
    use super::*;

    #[test]
    fn decompose_is_exact() {
        for t in [1.0, 0.3, -2.5, 1e-310, f64::MAX, f64::MIN_POSITIVE, 5e-324] {
            let (neg, m, e) = decompose(t);
            assert!(m < 1 << 53);
            let back = (m as f64) * 2f64.powi(e.max(-1022)) * 2f64.powi((e + 1022).min(0));
            assert_eq!(if neg { -back } else { back }, t, "{t}");
        }
    }

    #[test]
    fn wide_arithmetic() {
        assert_eq!(mul_wide(u128::MAX, u128::MAX), (u128::MAX - 1, 1));
        assert_eq!(mul_wide(1 << 100, 1 << 100), (1 << 72, 0));
        assert_eq!(shl((0, 3), 200), Some((3 << 72, 0)));
        assert_eq!(shl((0, 1), 127), Some((0, 1 << 127)));
        assert_eq!(shl((1, 0), 127), Some((1 << 127, 0)));
        assert_eq!(shl((1, 0), 128), None);
        assert_eq!(shl((0, 0), 300), Some((0, 0)));
        assert_eq!(shl((5, 7), 0), Some((5, 7)));
    }

    #[test]
    fn dot_boundaries_are_exact() {
        let q = Q as i128;
        // t = 0.5: cutoff exactly Q/2.
        assert!(dot_at_least(q / 2, 0.5));
        assert!(!dot_at_least(q / 2 - 1, 0.5));
        // t = 3 * 2^-60: t Q = 3 S^2 / 2^20 is not an integer; cutoff is its ceiling.
        let t = 3.0 * 2f64.powi(-60);
        let x = 3 * i128::from(S_REF) * i128::from(S_REF);
        let c = (x + (1 << 20) - 1) >> 20;
        assert!(dot_at_least(c, t) && !dot_at_least(c - 1, t));
        // Negative: t = -t; cutoff = ceil(-x / 2^20) = -floor(x / 2^20).
        let c = -(x >> 20);
        assert!(dot_at_least(c, -t) && !dot_at_least(c - 1, -t));
        // Zero, tiny, huge, non-finite.
        assert!(dot_at_least(0, 0.0) && dot_at_least(0, -0.0) && !dot_at_least(-1, 0.0));
        assert!(dot_at_least(1, 5e-324) && !dot_at_least(0, 5e-324));
        assert!(dot_at_least(0, -5e-324) && !dot_at_least(-1, -5e-324));
        assert!(!dot_at_least(1 << 110, 1e30) && dot_at_least(-(1 << 110), -1e30));
        assert!(!dot_at_least(i128::MAX, f64::INFINITY));
        assert!(dot_at_least(i128::MIN, f64::NEG_INFINITY));
        assert!(!dot_at_least(0, f64::NAN));
        // Large positive shift that still fits: t = 2^40 -> cutoff S^2 2^80.
        let big = (i128::from(S_REF) * i128::from(S_REF)) << 80;
        assert!(dot_at_least(big, 2f64.powi(40)) && !dot_at_least(big - 1, 2f64.powi(40)));
    }

    #[test]
    fn cosine_boundaries_are_exact() {
        let s2 = S_REF * S_REF;
        // t = 1/2: D >= S^2 / 2 (S^2 odd, so the cutoff is (S^2 + 1) / 2).
        assert!(cosine_at_least((s2 + 1) / 2, 0.5, -1.0));
        assert!(!cosine_at_least(s2 / 2, 0.5, -1.0));
        // Non-dyadic t: the exact cutoff is ceil(t S^2), checked by an independent i128 compare
        // (t = m 2^-k: D 2^k >= m S^2).
        for t in [0.3, std::f64::consts::FRAC_1_SQRT_2, 0.999_999, -0.3, 1e-9] {
            let (neg, m, e) = decompose(t);
            let k = (-e) as u32;
            let rhs = i128::from(m) * i128::from(s2) * if neg { -1 } else { 1 };
            let exact = |d: i64| (i128::from(d) << k) >= rhs;
            let c = (t * s2 as f64).round() as i64;
            for d in c - 2..=c + 2 {
                assert_eq!(cosine_at_least(d, t, -1.0), exact(d), "t={t} d={d}");
            }
        }
        // The rounded presentation is not the contract: f32(D / S^2) can round up onto t.
        let d = s2 - 1; // value 1 - 1/S^2, which f32 rounds to 1.0
        assert_eq!((d as f64 / s2 as f64) as f32, 1.0);
        assert!(!cosine_at_least(d, 1.0, -1.0) && cosine_at_least(s2, 1.0, -1.0));
        // Clamps: raw in [-1, 1], canonical in [0, 1]; D beyond S^2 (estimate) clamps to 1.
        assert!(cosine_at_least(-s2 * 2, -1.0, -1.0) && !cosine_at_least(-s2 * 2, -0.5, -1.0));
        assert!(cosine_at_least(-5, 0.0, 0.0) && cosine_at_least(-5, -0.0, 0.0));
        assert!(!cosine_at_least(-5, 5e-324, 0.0) && cosine_at_least(1, 5e-324, 0.0));
        assert!(
            cosine_at_least(2 * s2, 1.0, 0.0) && !cosine_at_least(2 * s2, 1.0000000000000002, 0.0)
        );
        assert!(!cosine_at_least(0, f64::NAN, -1.0) && !cosine_at_least(s2, f64::INFINITY, 0.0));
        assert!(cosine_at_least(-s2, f64::NEG_INFINITY, -1.0));
    }

    #[test]
    fn l2_score_boundaries_are_exact() {
        // t = 1/2 <=> dist <= 1 <=> num <= Q.
        assert!(l2_score_at_least(Q, 0.5) && !l2_score_at_least(Q + 1, 0.5));
        // t = 1/4 <=> dist <= 3 <=> num <= 9Q.
        assert!(l2_score_at_least(9 * Q, 0.25) && !l2_score_at_least(9 * Q + 1, 0.25));
        // t = 0.3 (not dyadic): compare against the exact rational by hand.
        let (_, m, e) = decompose(0.3);
        let k = (-e) as u32;
        let a = (1u128 << k) - u128::from(m);
        // num m^2 <= Q a^2; pick num = floor(Q a^2 / m^2) via f64-free long division in U256
        // is overkill: check monotonicity around an f64 estimate instead.
        let est = ((Q as f64) * (a as f64 / m as f64).powi(2)) as u128;
        let pass = |n| l2_score_at_least(n, 0.3);
        let mut lo = est.saturating_sub(1 << 20);
        let mut hi = est + (1 << 20);
        assert!(pass(lo) && !pass(hi));
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if pass(mid) {
                lo = mid
            } else {
                hi = mid
            }
        }
        // `lo` is the exact largest passing num: lo m^2 <= Q a^2 < (lo + 1) m^2.
        let m2 = u128::from(m) * u128::from(m);
        let (h, l) = mul_wide(a, a);
        let (h1, l1) = mul_wide(l, Q);
        let rhs = (h1 + h * Q, l1);
        assert!(mul_wide(lo, m2) <= rhs && mul_wide(lo + 1, m2) > rhs);
        // Edges.
        assert!(l2_score_at_least(u128::MAX, 0.0) && l2_score_at_least(u128::MAX, -1.0));
        assert!(l2_score_at_least(u128::MAX, 1e-10)); // k >= 83 short-circuit
        assert!(l2_score_at_least(0, 1.0) && !l2_score_at_least(1, 1.0));
        assert!(!l2_score_at_least(0, 1.0000000000000002) && !l2_score_at_least(0, f64::NAN));
        assert!(l2_score_at_least(5, f64::NEG_INFINITY) && !l2_score_at_least(0, f64::INFINITY));
        // k = 82 (largest computed): t = 2^-82 * m with m odd small -> RHS huge, passes.
        assert!(l2_score_at_least(u128::MAX, 2f64.powi(-80) * 3.0));
    }

    #[test]
    fn l2_dist_boundaries_are_exact() {
        // dist >= 3 <=> num >= 9Q.
        assert!(l2_dist_at_least(9 * Q, 3.0) && !l2_dist_at_least(9 * Q - 1, 3.0));
        // dist >= 1/2 <=> 4 num >= Q.
        assert!(l2_dist_at_least(Q / 4, 0.5) && !l2_dist_at_least(Q / 4 - 1, 0.5));
        assert!(l2_dist_at_least(0, 0.0) && l2_dist_at_least(0, -3.0));
        assert!(!l2_dist_at_least(0, 5e-324) && l2_dist_at_least(1, 5e-324));
        assert!(!l2_dist_at_least(u128::MAX, 1e300) && !l2_dist_at_least(u128::MAX, f64::INFINITY));
        assert!(!l2_dist_at_least(0, f64::NAN) && l2_dist_at_least(0, f64::NEG_INFINITY));
        // e >= 0 (t >= 2^53, m = 2^52): Q m^2 2^(2e) > 2^128 > num, decided in 256 bits.
        assert!(!l2_dist_at_least(u128::MAX, 2f64.powi(53)));
        // Large e that still fits: t = 2^20 -> num >= Q 2^40.
        assert!(l2_dist_at_least(Q << 40, 2f64.powi(20)));
        assert!(!l2_dist_at_least((Q << 40) - 1, 2f64.powi(20)));
    }
}
