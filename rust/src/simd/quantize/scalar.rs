//! Portable quantization kernels; the SIMD kernels are tested for equality against these.

use super::{BARRETT_M32, GM16, Q_RANGE, QuantBlock, ROUND_SHIFT};
use crate::simd::rows::RowQuery;
use crate::types::{BLOCK_SIZE, S_REF};

#[inline(always)]
pub(super) fn quantize_block(blk: &[i16; BLOCK_SIZE]) -> QuantBlock {
    let mut mn = blk[0];
    let mut mx = blk[0];
    for &v in &blk[1..] {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let zp = mn as i32;
    let span = (mx as i32) - zp;
    let step = ((span + Q_RANGE - 1) / Q_RANGE).max(1);

    let mut codes = [0u8; BLOCK_SIZE];
    let mut u_sq = 0u64;
    if step == 1 {
        for (c, &x) in codes.iter_mut().zip(blk) {
            let x = x as i32;
            u_sq += (x * x) as u32 as u64;
            *c = (x - zp) as u8;
        }
        return QuantBlock {
            codes,
            zp: mn,
            step: 1,
            res_sq: 0,
            d_hat_sq: u_sq,
            u_sq,
        };
    }

    let half = (step / 2) as u32;
    let mult = u64::from(BARRETT_M32[step as usize]);
    let (mut res_sq, mut d_hat_sq) = (0u64, 0u64);
    for (c, &x) in codes.iter_mut().zip(blk) {
        let x = x as i32;
        u_sq += (x * x) as u32 as u64;
        let num = (x - zp) as u32 + half;
        let dq = ((u64::from(num) * mult) >> 32) as i32;
        debug_assert!((0..=255).contains(&dq));
        *c = dq as u8;
        let recon = zp + dq * step;
        let r = x - recon;
        res_sq += (r * r) as u32 as u64;
        d_hat_sq += (i64::from(recon) * i64::from(recon)) as u64;
    }
    QuantBlock {
        codes,
        zp: mn,
        step: step as u16,
        res_sq,
        d_hat_sq,
        u_sq,
    }
}

/// Fill the block sums of `q_padded` and its `i8` codes; returns the squared norms of the query and
/// of what the codes leave out.
#[inline(always)]
pub(super) fn fill_query(q_padded: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
    let (mut q_sq, mut q_res_sq) = (0u64, 0u64);
    let blocks = q_padded.as_chunks::<BLOCK_SIZE>().0;
    for (b, (q_blk, sum)) in blocks.iter().zip(sums).enumerate() {
        let (mut s, mut max_abs, mut sq) = (0i32, 0i32, 0u64);
        for &v in q_blk {
            let v = i32::from(v);
            s += v;
            sq += u64::from((v * v).unsigned_abs());
            max_abs = max_abs.max(v.abs());
        }
        *sum = s;
        q_sq += sq;

        let q_scale = ((max_abs + 126) / 127).max(1);
        let mut blk_i8 = [0i8; BLOCK_SIZE];
        let mut res_sq = 0i32;
        if q_scale == 1 {
            for (dst, &v) in blk_i8.iter_mut().zip(q_blk) {
                *dst = v as i8;
            }
        } else {
            let half = (q_scale / 2) as u16;
            let (mult, sh) = GM16[q_scale as usize];
            let scale_i16 = q_scale as i16;
            for (dst, &v) in blk_i8.iter_mut().zip(q_blk) {
                let n = v.unsigned_abs().wrapping_add(half);
                let mag = (((u32::from(n) * u32::from(mult)) >> 16) >> sh) as i16;
                let qs = if v >= 0 { mag } else { -mag };
                debug_assert!((-127..=127).contains(&qs));
                *dst = qs as i8;
                // True residual lies in `[-129, 129]`, so wrapping 16-bit subtraction is exact
                // even when `qs * q_scale` reaches `-32_893` (`v == i16::MIN, q_scale == 259`).
                let r = i32::from(v.wrapping_sub(qs.wrapping_mul(scale_i16)));
                res_sq += r * r;
            }
        }
        q_res_sq += u64::from(res_sq.unsigned_abs());
        codes.set_block(b, &blk_i8, q_scale);
    }
    (q_sq, q_res_sq)
}

/// The code of `to_f64(x) / norm`, clamped to `[-1, 1]`, for every `x` of `v`.
#[inline(always)]
pub(crate) fn unit_codes<T: Copy>(v: &[T], dst: &mut [i16], norm: f64, to_f64: impl Fn(T) -> f64) {
    for (slot, &x) in dst.iter_mut().zip(v) {
        let unit = (to_f64(x) / norm).clamp(-1.0, 1.0);
        *slot = round_code(unit * S_REF as f64);
    }
}

/// `round_ties_even(y)` for `|y| <= 32767`, without the library call that `f64::round_ties_even`
/// is on x86-64 below SSE4.1.
#[inline]
pub(super) fn round_code(y: f64) -> i16 {
    (y + ROUND_SHIFT).to_bits() as i16
}
