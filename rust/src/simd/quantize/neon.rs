//! NEON quantization kernels.

use super::scalar::unit_codes;
use super::{BARRETT_M32, GM16, Q_RANGE, QuantBlock, ROUND_SHIFT};
use crate::simd::rows::RowQuery;
use crate::types::{BLOCK_SIZE, S_REF};

#[target_feature(enable = "neon")]
#[inline]
pub(super) fn quantize_block(blk: &[i16; BLOCK_SIZE]) -> QuantBlock {
    use core::arch::aarch64::{
        vaddq_u32, vaddvq_s32, vaddvq_u64, vcombine_u8, vcombine_u16, vcombine_u32, vdupq_n_s16,
        vdupq_n_s32, vdupq_n_u16, vdupq_n_u32, vdupq_n_u64, vget_low_s16, vget_low_u32, vld1q_s16,
        vmaxq_s16, vmaxvq_s16, vminq_s16, vminvq_s16, vmlaq_s32, vmovl_high_s16, vmovl_s16,
        vmovn_u16, vmovn_u32, vmull_high_s16, vmull_high_u32, vmull_s16, vmull_u32, vmulq_s32,
        vpadalq_u32, vreinterpretq_s32_u32, vreinterpretq_u16_s16, vreinterpretq_u32_s32,
        vshrn_n_u64, vst1q_u8, vsubq_s16, vsubq_s32,
    };
    let mut codes = [0u8; BLOCK_SIZE];
    // SAFETY: `blk` has 32 `i16`s and `codes` has 32 `u8`s.
    unsafe {
        let p = blk.as_ptr();
        let v = [
            vld1q_s16(p),
            vld1q_s16(p.add(8)),
            vld1q_s16(p.add(16)),
            vld1q_s16(p.add(24)),
        ];
        let mn = vminvq_s16(vminq_s16(vminq_s16(v[0], v[1]), vminq_s16(v[2], v[3])));
        let mx = vmaxvq_s16(vmaxq_s16(vmaxq_s16(v[0], v[1]), vmaxq_s16(v[2], v[3])));
        let zp = i32::from(mn);
        let span = i32::from(mx) - zp;
        let step = ((span + Q_RANGE - 1) / Q_RANGE).max(1);

        let mut u_sq_vec = vdupq_n_u64(0);
        for vi in v {
            let sq_lo = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(vi), vget_low_s16(vi)));
            let sq_hi = vreinterpretq_u32_s32(vmull_high_s16(vi, vi));
            u_sq_vec = vpadalq_u32(vpadalq_u32(u_sq_vec, sq_lo), sq_hi);
        }
        let u_sq = vaddvq_u64(u_sq_vec);

        if step == 1 {
            let vzp = vdupq_n_s16(mn);
            let d = v.map(|vi| vreinterpretq_u16_s16(vsubq_s16(vi, vzp)));
            vst1q_u8(
                codes.as_mut_ptr(),
                vcombine_u8(vmovn_u16(d[0]), vmovn_u16(d[1])),
            );
            vst1q_u8(
                codes.as_mut_ptr().add(16),
                vcombine_u8(vmovn_u16(d[2]), vmovn_u16(d[3])),
            );
            return QuantBlock {
                codes,
                zp: mn,
                step: 1,
                res_sq: 0,
                d_hat_sq: u_sq,
                u_sq,
            };
        }

        let vzp = vdupq_n_s32(zp);
        let vhalf = vdupq_n_u32((step / 2) as u32);
        let vmult = vdupq_n_u32(BARRETT_M32[step as usize]);
        let vmult_lo = vget_low_u32(vmult);
        let vstep = vdupq_n_s32(step);
        let mut res_acc = vdupq_n_s32(0);
        let mut d_hat_sq_vec = vdupq_n_u64(0);
        let mut dq16 = [vdupq_n_u16(0); 4];
        for (i, vi) in v.into_iter().enumerate() {
            let mut proc_half = |x| {
                let num = vaddq_u32(vreinterpretq_u32_s32(vsubq_s32(x, vzp)), vhalf);
                let dq_lo = vshrn_n_u64::<32>(vmull_u32(vget_low_u32(num), vmult_lo));
                let dq_hi = vshrn_n_u64::<32>(vmull_high_u32(num, vmult));
                let dq_u32 = vcombine_u32(dq_lo, dq_hi);
                let dq = vreinterpretq_s32_u32(dq_u32);
                let recon = vmlaq_s32(vzp, dq, vstep);
                let r = vsubq_s32(x, recon);
                res_acc = vmlaq_s32(res_acc, r, r);
                // `|recon| <= 32_895`, so `recon * recon < 2^31` fits `u32`.
                d_hat_sq_vec =
                    vpadalq_u32(d_hat_sq_vec, vreinterpretq_u32_s32(vmulq_s32(recon, recon)));
                vmovn_u32(dq_u32)
            };
            let q_lo = proc_half(vmovl_s16(vget_low_s16(vi)));
            let q_hi = proc_half(vmovl_high_s16(vi));
            dq16[i] = vcombine_u16(q_lo, q_hi);
        }
        vst1q_u8(
            codes.as_mut_ptr(),
            vcombine_u8(vmovn_u16(dq16[0]), vmovn_u16(dq16[1])),
        );
        vst1q_u8(
            codes.as_mut_ptr().add(16),
            vcombine_u8(vmovn_u16(dq16[2]), vmovn_u16(dq16[3])),
        );
        QuantBlock {
            codes,
            zp: mn,
            step: step as u16,
            res_sq: u64::from(vaddvq_s32(res_acc).unsigned_abs()),
            d_hat_sq: vaddvq_u64(d_hat_sq_vec),
            u_sq,
        }
    }
}

/// Fill the block sums of `q_padded` and its `i8` codes with NEON 16-bit arithmetic.
#[target_feature(enable = "neon")]
#[inline]
pub(super) fn fill_query(q_padded: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
    use core::arch::aarch64::{
        vabsq_s16, vaddq_s32, vaddq_u16, vaddvq_s32, vaddvq_u64, vbslq_s16, vcltzq_s16,
        vcombine_s8, vcombine_u16, vdupq_n_s16, vdupq_n_s32, vdupq_n_u16, vdupq_n_u64,
        vget_low_s16, vget_low_u16, vld1q_s16, vmaxq_u16, vmaxvq_u16, vmlal_high_s16, vmlal_s16,
        vmovn_s16, vmull_high_s16, vmull_high_u16, vmull_s16, vmull_u16, vmulq_s16, vnegq_s16,
        vpadalq_u32, vpaddlq_s16, vreinterpretq_s16_u16, vreinterpretq_u16_s16,
        vreinterpretq_u32_s32, vshlq_u16, vshrn_n_u32, vst1q_s8, vsubq_s16,
    };
    let mut q_sq_vec = vdupq_n_u64(0);
    let mut q_res_sq = 0u64;
    let blocks = q_padded.as_chunks::<BLOCK_SIZE>().0;
    for (b, (q_blk, sum)) in blocks.iter().zip(sums).enumerate() {
        let mut blk_i8 = [0i8; BLOCK_SIZE];
        // SAFETY: `q_blk` has 32 `i16`s and `blk_i8` has 32 `i8`s.
        let q_scale = unsafe {
            let p = q_blk.as_ptr();
            let v = [
                vld1q_s16(p),
                vld1q_s16(p.add(8)),
                vld1q_s16(p.add(16)),
                vld1q_s16(p.add(24)),
            ];
            // `vabsq_s16(i16::MIN)` wraps to `0x8000 == 32768u16`.
            let a = [
                vreinterpretq_u16_s16(vabsq_s16(v[0])),
                vreinterpretq_u16_s16(vabsq_s16(v[1])),
                vreinterpretq_u16_s16(vabsq_s16(v[2])),
                vreinterpretq_u16_s16(vabsq_s16(v[3])),
            ];
            let max_abs = i32::from(vmaxvq_u16(vmaxq_u16(
                vmaxq_u16(a[0], a[1]),
                vmaxq_u16(a[2], a[3]),
            )));
            let s01 = vaddq_s32(vpaddlq_s16(v[0]), vpaddlq_s16(v[1]));
            let s23 = vaddq_s32(vpaddlq_s16(v[2]), vpaddlq_s16(v[3]));
            *sum = vaddvq_s32(vaddq_s32(s01, s23));
            for vi in v {
                let sq_lo = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(vi), vget_low_s16(vi)));
                let sq_hi = vreinterpretq_u32_s32(vmull_high_s16(vi, vi));
                q_sq_vec = vpadalq_u32(vpadalq_u32(q_sq_vec, sq_lo), sq_hi);
            }

            let q_scale = ((max_abs + 126) / 127).max(1);
            if q_scale == 1 {
                vst1q_s8(
                    blk_i8.as_mut_ptr(),
                    vcombine_s8(vmovn_s16(v[0]), vmovn_s16(v[1])),
                );
                vst1q_s8(
                    blk_i8.as_mut_ptr().add(16),
                    vcombine_s8(vmovn_s16(v[2]), vmovn_s16(v[3])),
                );
            } else {
                let half = vdupq_n_u16((q_scale / 2) as u16);
                let (mult, sh) = GM16[q_scale as usize];
                let vmult = vdupq_n_u16(mult);
                let vmult_lo = vget_low_u16(vmult);
                let vneg_sh = vdupq_n_s16(-i16::from(sh));
                let vscale = vdupq_n_s16(q_scale as i16);
                let mut res_acc = vdupq_n_s32(0);
                let mut qs = [vdupq_n_s16(0); 4];
                for i in 0..4 {
                    let n = vaddq_u16(a[i], half);
                    let lo = vshrn_n_u32::<16>(vmull_u16(vget_low_u16(n), vmult_lo));
                    let hi = vshrn_n_u32::<16>(vmull_high_u16(n, vmult));
                    let mag = vreinterpretq_s16_u16(vshlq_u16(vcombine_u16(lo, hi), vneg_sh));
                    let q = vbslq_s16(vcltzq_s16(v[i]), vnegq_s16(mag), mag);
                    qs[i] = q;
                    let r = vsubq_s16(v[i], vmulq_s16(q, vscale));
                    res_acc = vmlal_s16(res_acc, vget_low_s16(r), vget_low_s16(r));
                    res_acc = vmlal_high_s16(res_acc, r, r);
                }
                vst1q_s8(
                    blk_i8.as_mut_ptr(),
                    vcombine_s8(vmovn_s16(qs[0]), vmovn_s16(qs[1])),
                );
                vst1q_s8(
                    blk_i8.as_mut_ptr().add(16),
                    vcombine_s8(vmovn_s16(qs[2]), vmovn_s16(qs[3])),
                );
                q_res_sq += u64::from(vaddvq_s32(res_acc).unsigned_abs());
            }
            q_scale
        };
        codes.set_block(b, &blk_i8, q_scale);
    }
    (vaddvq_u64(q_sq_vec), q_res_sq)
}

#[target_feature(enable = "neon")]
#[inline]
pub(super) fn unit_codes_f32(v: &[f32], dst: &mut [i16], norm: f64) {
    use core::arch::aarch64::{
        vaddq_f64, vcombine_u32, vcvt_f64_f32, vcvt_high_f64_f32, vdivq_f64, vdupq_n_f64,
        vget_low_f32, vld1q_f32, vmaxq_f64, vminq_f64, vmovn_u32, vmovn_u64, vmulq_f64,
        vreinterpret_s16_u16, vreinterpretq_u64_f64, vst1_s16,
    };
    let (v_chunks, v_rest) = v.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    let vnorm = vdupq_n_f64(norm);
    let vneg1 = vdupq_n_f64(-1.0);
    let vpos1 = vdupq_n_f64(1.0);
    let vsref = vdupq_n_f64(S_REF as f64);
    let vshift = vdupq_n_f64(ROUND_SHIFT);
    for (vc, dc) in v_chunks.iter().zip(d_chunks) {
        // SAFETY: `vc` has 4 `f32`s and `dc` has 4 `i16`s.
        unsafe {
            let f = vld1q_f32(vc.as_ptr());
            let d0 = vcvt_f64_f32(vget_low_f32(f));
            let d1 = vcvt_high_f64_f32(f);
            let u0 = vminq_f64(vmaxq_f64(vdivq_f64(d0, vnorm), vneg1), vpos1);
            let u1 = vminq_f64(vmaxq_f64(vdivq_f64(d1, vnorm), vneg1), vpos1);
            let r0 = vreinterpretq_u64_f64(vaddq_f64(vmulq_f64(u0, vsref), vshift));
            let r1 = vreinterpretq_u64_f64(vaddq_f64(vmulq_f64(u1, vsref), vshift));
            let packed = vmovn_u32(vcombine_u32(vmovn_u64(r0), vmovn_u64(r1)));
            vst1_s16(dc.as_mut_ptr(), vreinterpret_s16_u16(packed));
        }
    }
    unit_codes(v_rest, d_rest, norm, f64::from);
}

#[target_feature(enable = "neon")]
#[inline]
pub(super) fn unit_codes_f64(v: &[f64], dst: &mut [i16], norm: f64) {
    use core::arch::aarch64::{
        vaddq_f64, vcombine_u32, vdivq_f64, vdupq_n_f64, vld1q_f64, vmaxq_f64, vminq_f64,
        vmovn_u32, vmovn_u64, vmulq_f64, vreinterpret_s16_u16, vreinterpretq_u64_f64, vst1_s16,
    };
    let (v_chunks, v_rest) = v.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    let vnorm = vdupq_n_f64(norm);
    let vneg1 = vdupq_n_f64(-1.0);
    let vpos1 = vdupq_n_f64(1.0);
    let vsref = vdupq_n_f64(S_REF as f64);
    let vshift = vdupq_n_f64(ROUND_SHIFT);
    for (vc, dc) in v_chunks.iter().zip(d_chunks) {
        // SAFETY: `vc` has 4 `f64`s and `dc` has 4 `i16`s.
        unsafe {
            let d0 = vld1q_f64(vc.as_ptr());
            let d1 = vld1q_f64(vc.as_ptr().add(2));
            let u0 = vminq_f64(vmaxq_f64(vdivq_f64(d0, vnorm), vneg1), vpos1);
            let u1 = vminq_f64(vmaxq_f64(vdivq_f64(d1, vnorm), vneg1), vpos1);
            let r0 = vreinterpretq_u64_f64(vaddq_f64(vmulq_f64(u0, vsref), vshift));
            let r1 = vreinterpretq_u64_f64(vaddq_f64(vmulq_f64(u1, vsref), vshift));
            let packed = vmovn_u32(vcombine_u32(vmovn_u64(r0), vmovn_u64(r1)));
            vst1_s16(dc.as_mut_ptr(), vreinterpret_s16_u16(packed));
        }
    }
    unit_codes(v_rest, d_rest, norm, |x| x);
}
