//! `aarch64` NEON single-query kernels and their tier dispatch helpers.

use crate::simd::QUADS_PER_BLOCK;
use crate::simd::SUBTILE_BLOCK_BYTES;
use crate::simd::SUBTILE_DOCS;
use crate::simd::TILE_BLOCK_BYTES;
use crate::simd::TILE_DOCS;
use crate::simd::scalar::score_doc_in_tile_sdot_scalar;
#[cfg(feature = "__internals")]
use crate::simd::scalar::score_subtile4_sdot_scalar;
use crate::simd::scalar::score_tile_sdot_scalar;
use crate::simd::tile::prefetch_doc_in_tile;

/// Prototype switch: hint kind (0 off, 1 L1, 2 L2) and distance in code bytes.
pub static SCAN_PREFETCH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A non-faulting hint: `p` may lie past the array.
#[inline(always)]
fn scan_hint<const PF: u8>(p: *const u8) {
    // SAFETY: `prfm` never dereferences `p`.
    unsafe {
        if PF == 1 {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags));
        } else {
            core::arch::asm!("prfm pldl2keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) unsafe fn dot_i16_i16_neon(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::aarch64::{
        vaddq_s64, vaddvq_s64, vdupq_n_s64, vget_low_s16, vld1q_s16, vmull_high_s16, vmull_s16,
        vpadalq_s32,
    };
    unsafe {
        let n = a.len();
        let mut i = 0usize;
        let mut acc0 = vdupq_n_s64(0);
        let mut acc1 = vdupq_n_s64(0);
        let mut acc2 = vdupq_n_s64(0);
        let mut acc3 = vdupq_n_s64(0);
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        while i + 32 <= n {
            let a0 = vld1q_s16(pa.add(i));
            let b0 = vld1q_s16(pb.add(i));
            let a1 = vld1q_s16(pa.add(i + 8));
            let b1 = vld1q_s16(pb.add(i + 8));
            let a2 = vld1q_s16(pa.add(i + 16));
            let b2 = vld1q_s16(pb.add(i + 16));
            let a3 = vld1q_s16(pa.add(i + 24));
            let b3 = vld1q_s16(pb.add(i + 24));

            let p0_lo = vmull_s16(vget_low_s16(a0), vget_low_s16(b0));
            let p0_hi = vmull_high_s16(a0, b0);
            let p1_lo = vmull_s16(vget_low_s16(a1), vget_low_s16(b1));
            let p1_hi = vmull_high_s16(a1, b1);
            let p2_lo = vmull_s16(vget_low_s16(a2), vget_low_s16(b2));
            let p2_hi = vmull_high_s16(a2, b2);
            let p3_lo = vmull_s16(vget_low_s16(a3), vget_low_s16(b3));
            let p3_hi = vmull_high_s16(a3, b3);

            acc0 = vpadalq_s32(acc0, p0_lo);
            acc1 = vpadalq_s32(acc1, p0_hi);
            acc2 = vpadalq_s32(acc2, p1_lo);
            acc3 = vpadalq_s32(acc3, p1_hi);
            acc0 = vpadalq_s32(acc0, p2_lo);
            acc1 = vpadalq_s32(acc1, p2_hi);
            acc2 = vpadalq_s32(acc2, p3_lo);
            acc3 = vpadalq_s32(acc3, p3_hi);

            i += 32;
        }

        while i + 16 <= n {
            let a0 = vld1q_s16(pa.add(i));
            let b0 = vld1q_s16(pb.add(i));
            let a1 = vld1q_s16(pa.add(i + 8));
            let b1 = vld1q_s16(pb.add(i + 8));

            acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a0), vget_low_s16(b0)));
            acc1 = vpadalq_s32(acc1, vmull_high_s16(a0, b0));
            acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a1), vget_low_s16(b1)));
            acc3 = vpadalq_s32(acc3, vmull_high_s16(a1, b1));

            i += 16;
        }

        let sum01 = vaddq_s64(acc0, acc1);
        let sum23 = vaddq_s64(acc2, acc3);
        let mut total = vaddvq_s64(vaddq_s64(sum01, sum23));
        while i < n {
            total += (a[i] as i64) * (b[i] as i64);
            i += 1;
        }
        total
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(super) unsafe fn dot_i16_le_bytes_neon(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::aarch64::{
        vaddq_s64, vaddvq_s64, vdupq_n_s64, vget_low_s16, vld1q_s16, vld1q_u8, vmull_high_s16,
        vmull_s16, vpadalq_s32, vreinterpretq_s16_u8,
    };
    unsafe {
        let n = q.len();
        let mut i = 0usize;
        let mut acc0 = vdupq_n_s64(0);
        let mut acc1 = vdupq_n_s64(0);
        let mut acc2 = vdupq_n_s64(0);
        let mut acc3 = vdupq_n_s64(0);
        let pq = q.as_ptr();
        let pb = doc_le_bytes.as_ptr();

        while i + 32 <= n {
            let a0 = vld1q_s16(pq.add(i));
            let b0 = vreinterpretq_s16_u8(vld1q_u8(pb.add(i * 2)));
            let a1 = vld1q_s16(pq.add(i + 8));
            let b1 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 8) * 2)));
            let a2 = vld1q_s16(pq.add(i + 16));
            let b2 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 16) * 2)));
            let a3 = vld1q_s16(pq.add(i + 24));
            let b3 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 24) * 2)));

            acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a0), vget_low_s16(b0)));
            acc1 = vpadalq_s32(acc1, vmull_high_s16(a0, b0));
            acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a1), vget_low_s16(b1)));
            acc3 = vpadalq_s32(acc3, vmull_high_s16(a1, b1));
            acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a2), vget_low_s16(b2)));
            acc1 = vpadalq_s32(acc1, vmull_high_s16(a2, b2));
            acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a3), vget_low_s16(b3)));
            acc3 = vpadalq_s32(acc3, vmull_high_s16(a3, b3));

            i += 32;
        }

        while i + 16 <= n {
            let a0 = vld1q_s16(pq.add(i));
            let b0 = vreinterpretq_s16_u8(vld1q_u8(pb.add(i * 2)));
            let a1 = vld1q_s16(pq.add(i + 8));
            let b1 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 8) * 2)));

            acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a0), vget_low_s16(b0)));
            acc1 = vpadalq_s32(acc1, vmull_high_s16(a0, b0));
            acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a1), vget_low_s16(b1)));
            acc3 = vpadalq_s32(acc3, vmull_high_s16(a1, b1));

            i += 16;
        }

        let sum01 = vaddq_s64(acc0, acc1);
        let sum23 = vaddq_s64(acc2, acc3);
        let mut total = vaddvq_s64(vaddq_s64(sum01, sum23));
        while i < n {
            let v = i16::from_le_bytes([doc_le_bytes[i * 2], doc_le_bytes[i * 2 + 1]]);
            total += (q[i] as i64) * (v as i64);
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
#[inline]
unsafe fn score_tile_sdot_neon_dotprod<const PF: u8>(
    dist: usize,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    use core::arch::aarch64::{
        vaddq_s32, vdotq_s32, vdupq_n_s32, vdupq_n_s64, vget_low_s16, vget_low_s32, vget_low_u16,
        vld1q_s8, vld1q_s16, vld1q_u16, vmlal_high_s32, vmlal_s32, vmovl_high_s16, vmovl_high_u16,
        vmovl_s16, vmovl_u16, vmulq_n_s32, vreinterpretq_s8_s32, vreinterpretq_s32_u32, vst1q_s64,
    };
    unsafe {
        let mut acc00 = vdupq_n_s64(0);
        let mut acc01 = vdupq_n_s64(0);
        let mut acc10 = vdupq_n_s64(0);
        let mut acc11 = vdupq_n_s64(0);
        let mut acc20 = vdupq_n_s64(0);
        let mut acc21 = vdupq_n_s64(0);
        let mut acc30 = vdupq_n_s64(0);
        let mut acc31 = vdupq_n_s64(0);

        let cp_base = tile_codes.as_ptr();
        let zp_base = tile_zps.as_ptr();
        let sp_base = tile_steps.as_ptr();
        let qq_base = q_quads.as_ptr();

        for b in 0..n_blocks {
            let p0 = cp_base.add(b * TILE_BLOCK_BYTES);
            if PF != 0 {
                let c = p0.cast::<u8>().wrapping_add(dist);
                for line in 0..TILE_BLOCK_BYTES / 64 {
                    scan_hint::<PF>(c.wrapping_add(line * 64));
                }
                if b & 1 == 0 {
                    let m = b * TILE_DOCS * 2 + dist / 16;
                    scan_hint::<PF>(zp_base.cast::<u8>().wrapping_add(m));
                    scan_hint::<PF>(sp_base.cast::<u8>().wrapping_add(m));
                }
            }
            let p1 = p0.add(SUBTILE_BLOCK_BYTES);
            let p2 = p0.add(2 * SUBTILE_BLOCK_BYTES);
            let p3 = p0.add(3 * SUBTILE_BLOCK_BYTES);
            let qq = qq_base.add(b * QUADS_PER_BLOCK);

            let mut a0 = vdupq_n_s32(0);
            let mut a1 = vdupq_n_s32(0);
            let mut a2 = vdupq_n_s32(0);
            let mut a3 = vdupq_n_s32(0);
            let mut b0 = vdupq_n_s32(0);
            let mut b1 = vdupq_n_s32(0);
            let mut b2 = vdupq_n_s32(0);
            let mut b3 = vdupq_n_s32(0);

            for g in 0..4usize {
                let ge = g * 2;
                let go = ge + 1;
                let q_e = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(ge)));
                let q_o = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(go)));
                let off_e = ge * 16;
                let off_o = go * 16;

                a0 = vdotq_s32(a0, vld1q_s8(p0.add(off_e)), q_e);
                a1 = vdotq_s32(a1, vld1q_s8(p1.add(off_e)), q_e);
                a2 = vdotq_s32(a2, vld1q_s8(p2.add(off_e)), q_e);
                a3 = vdotq_s32(a3, vld1q_s8(p3.add(off_e)), q_e);

                b0 = vdotq_s32(b0, vld1q_s8(p0.add(off_o)), q_o);
                b1 = vdotq_s32(b1, vld1q_s8(p1.add(off_o)), q_o);
                b2 = vdotq_s32(b2, vld1q_s8(p2.add(off_o)), q_o);
                b3 = vdotq_s32(b3, vld1q_s8(p3.add(off_o)), q_o);
            }

            let bias_v = vdupq_n_s32(*bias_128.get_unchecked(b));
            let qscale = *q_scales.get_unchecked(b);
            let qsum_v = vdupq_n_s32(*qhat_sums.get_unchecked(b));
            let qsum_lo = vget_low_s32(qsum_v);

            let d0 = vmulq_n_s32(vaddq_s32(vaddq_s32(a0, b0), bias_v), qscale);
            let d1 = vmulq_n_s32(vaddq_s32(vaddq_s32(a1, b1), bias_v), qscale);
            let d2 = vmulq_n_s32(vaddq_s32(vaddq_s32(a2, b2), bias_v), qscale);
            let d3 = vmulq_n_s32(vaddq_s32(vaddq_s32(a3, b3), bias_v), qscale);

            let meta_off = b * TILE_DOCS;
            let z01 = vld1q_s16(zp_base.add(meta_off));
            let z23 = vld1q_s16(zp_base.add(meta_off + 8));
            let s01 = vld1q_u16(sp_base.add(meta_off));
            let s23 = vld1q_u16(sp_base.add(meta_off + 8));

            let zp0 = vmovl_s16(vget_low_s16(z01));
            let zp1 = vmovl_high_s16(z01);
            let zp2 = vmovl_s16(vget_low_s16(z23));
            let zp3 = vmovl_high_s16(z23);

            let st0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s01)));
            let st1 = vreinterpretq_s32_u32(vmovl_high_u16(s01));
            let st2 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s23)));
            let st3 = vreinterpretq_s32_u32(vmovl_high_u16(s23));

            acc00 = vmlal_s32(acc00, vget_low_s32(zp0), qsum_lo);
            acc01 = vmlal_high_s32(acc01, zp0, qsum_v);
            acc00 = vmlal_s32(acc00, vget_low_s32(st0), vget_low_s32(d0));
            acc01 = vmlal_high_s32(acc01, st0, d0);

            acc10 = vmlal_s32(acc10, vget_low_s32(zp1), qsum_lo);
            acc11 = vmlal_high_s32(acc11, zp1, qsum_v);
            acc10 = vmlal_s32(acc10, vget_low_s32(st1), vget_low_s32(d1));
            acc11 = vmlal_high_s32(acc11, st1, d1);

            acc20 = vmlal_s32(acc20, vget_low_s32(zp2), qsum_lo);
            acc21 = vmlal_high_s32(acc21, zp2, qsum_v);
            acc20 = vmlal_s32(acc20, vget_low_s32(st2), vget_low_s32(d2));
            acc21 = vmlal_high_s32(acc21, st2, d2);

            acc30 = vmlal_s32(acc30, vget_low_s32(zp3), qsum_lo);
            acc31 = vmlal_high_s32(acc31, zp3, qsum_v);
            acc30 = vmlal_s32(acc30, vget_low_s32(st3), vget_low_s32(d3));
            acc31 = vmlal_high_s32(acc31, st3, d3);
        }

        let op = out.as_mut_ptr();
        vst1q_s64(op, acc00);
        vst1q_s64(op.add(2), acc01);
        vst1q_s64(op.add(4), acc10);
        vst1q_s64(op.add(6), acc11);
        vst1q_s64(op.add(8), acc20);
        vst1q_s64(op.add(10), acc21);
        vst1q_s64(op.add(12), acc30);
        vst1q_s64(op.add(14), acc31);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
#[inline]
unsafe fn score_subtile4_sdot_neon_dotprod(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) {
    use core::arch::aarch64::{
        vaddq_s32, vdotq_s32, vdupq_n_s32, vdupq_n_s64, vget_low_s32, vld1_s16, vld1_u16, vld1q_s8,
        vmlal_high_s32, vmlal_s32, vmovl_s16, vmovl_u16, vmulq_n_s32, vreinterpretq_s8_s32,
        vreinterpretq_s32_u32, vst1q_s64,
    };
    unsafe {
        let mut acc0 = vdupq_n_s64(0);
        let mut acc1 = vdupq_n_s64(0);
        let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES);
        let zp_base = tile_zps.as_ptr().add(sub * SUBTILE_DOCS);
        let sp_base = tile_steps.as_ptr().add(sub * SUBTILE_DOCS);
        let qq_base = q_quads.as_ptr();

        for b in 0..n_blocks {
            let p = cp_base.add(b * TILE_BLOCK_BYTES);
            let qq = qq_base.add(b * QUADS_PER_BLOCK);
            let mut a = vdupq_n_s32(0);
            let mut c = vdupq_n_s32(0);

            for g in 0..4usize {
                let ge = g * 2;
                let go = ge + 1;
                let q_e = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(ge)));
                let q_o = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(go)));
                a = vdotq_s32(a, vld1q_s8(p.add(ge * 16)), q_e);
                c = vdotq_s32(c, vld1q_s8(p.add(go * 16)), q_o);
            }

            let bias_v = vdupq_n_s32(*bias_128.get_unchecked(b));
            let sd = vmulq_n_s32(
                vaddq_s32(vaddq_s32(a, c), bias_v),
                *q_scales.get_unchecked(b),
            );
            let qsum_v = vdupq_n_s32(*qhat_sums.get_unchecked(b));

            let meta_off = b * TILE_DOCS;
            let z4 = vld1_s16(zp_base.add(meta_off));
            let s4 = vld1_u16(sp_base.add(meta_off));
            let zp = vmovl_s16(z4);
            let st = vreinterpretq_s32_u32(vmovl_u16(s4));

            acc0 = vmlal_s32(acc0, vget_low_s32(zp), vget_low_s32(qsum_v));
            acc1 = vmlal_high_s32(acc1, zp, qsum_v);
            acc0 = vmlal_s32(acc0, vget_low_s32(st), vget_low_s32(sd));
            acc1 = vmlal_high_s32(acc1, st, sd);
        }

        vst1q_s64(out.as_mut_ptr(), acc0);
        vst1q_s64(out.as_mut_ptr().add(2), acc1);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
#[inline]
unsafe fn score_doc_in_tile_sdot_neon_dotprod(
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
    use core::arch::aarch64::{
        vaddvq_s32, vdotq_s32, vdupq_n_s32, vld1q_s8, vld1q_s32, vreinterpretq_s8_s32,
    };
    unsafe {
        let sub = lane >> 2;
        let d = lane & 3;
        let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
        let zp_base = tile_zps.as_ptr().add(lane);
        let sp_base = tile_steps.as_ptr().add(lane);
        let qp_base = q_i8.as_ptr();

        let mut acc: i64 = 0;
        for b in 0..n_blocks {
            let p = cp_base.add(b * TILE_BLOCK_BYTES);
            let c0 = core::ptr::read_unaligned(p as *const i32);
            let c1 = core::ptr::read_unaligned(p.add(16) as *const i32);
            let c2 = core::ptr::read_unaligned(p.add(32) as *const i32);
            let c3 = core::ptr::read_unaligned(p.add(48) as *const i32);
            let c4 = core::ptr::read_unaligned(p.add(64) as *const i32);
            let c5 = core::ptr::read_unaligned(p.add(80) as *const i32);
            let c6 = core::ptr::read_unaligned(p.add(96) as *const i32);
            let c7 = core::ptr::read_unaligned(p.add(112) as *const i32);

            let v_lo = vld1q_s32([c0, c1, c2, c3].as_ptr());
            let v_hi = vld1q_s32([c4, c5, c6, c7].as_ptr());
            let qp = qp_base.add(b * 32);
            let q_lo = vld1q_s8(qp);
            let q_hi = vld1q_s8(qp.add(16));

            let dot_v = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_s32(v_lo), q_lo),
                vreinterpretq_s8_s32(v_hi),
                q_hi,
            );
            let dot_s = vaddvq_s32(dot_v);
            let scaled_dot = (dot_s + *bias_128.get_unchecked(b)) * *q_scales.get_unchecked(b);
            let meta_off = b * TILE_DOCS;
            acc += (*zp_base.add(meta_off) as i64) * (*qhat_sums.get_unchecked(b) as i64)
                + (*sp_base.add(meta_off) as i64) * (scaled_dot as i64);
        }
        acc
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) unsafe fn score_doc_in_tile_i16_neon(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_padded: &[i16],
    q_sums: &[i32],
) -> i64 {
    use core::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vdupq_n_u8, veorq_u8, vget_low_s16, vget_low_u8, vld1q_s16,
        vld1q_s32, vmlal_high_s16, vmlal_s16, vmovl_high_u8, vmovl_u8, vmull_high_s16, vmull_s16,
        vreinterpretq_s16_u16, vreinterpretq_u8_s32,
    };
    unsafe {
        let sub = lane >> 2;
        let d = lane & 3;
        let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
        let zp_base = tile_zps.as_ptr().add(lane);
        let sp_base = tile_steps.as_ptr().add(lane);
        let qp_base = q_padded.as_ptr();
        let mask_80 = vdupq_n_u8(0x80);

        let mut val: i64 = 0;
        for b in 0..n_blocks {
            let p = cp_base.add(b * TILE_BLOCK_BYTES);
            let c0 = core::ptr::read_unaligned(p as *const i32);
            let c1 = core::ptr::read_unaligned(p.add(16) as *const i32);
            let c2 = core::ptr::read_unaligned(p.add(32) as *const i32);
            let c3 = core::ptr::read_unaligned(p.add(48) as *const i32);
            let c4 = core::ptr::read_unaligned(p.add(64) as *const i32);
            let c5 = core::ptr::read_unaligned(p.add(80) as *const i32);
            let c6 = core::ptr::read_unaligned(p.add(96) as *const i32);
            let c7 = core::ptr::read_unaligned(p.add(112) as *const i32);

            let d0 = veorq_u8(
                vreinterpretq_u8_s32(vld1q_s32([c0, c1, c2, c3].as_ptr())),
                mask_80,
            );
            let d1 = veorq_u8(
                vreinterpretq_u8_s32(vld1q_s32([c4, c5, c6, c7].as_ptr())),
                mask_80,
            );

            let d0_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(d0)));
            let d0_hi = vreinterpretq_s16_u16(vmovl_high_u8(d0));
            let d1_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(d1)));
            let d1_hi = vreinterpretq_s16_u16(vmovl_high_u8(d1));

            let qp = qp_base.add(b * 32);
            let q0 = vld1q_s16(qp);
            let q1 = vld1q_s16(qp.add(8));
            let q2 = vld1q_s16(qp.add(16));
            let q3 = vld1q_s16(qp.add(24));

            let mut acc0 = vmull_s16(vget_low_s16(q0), vget_low_s16(d0_lo));
            let mut acc1 = vmull_high_s16(q0, d0_lo);
            acc0 = vmlal_s16(acc0, vget_low_s16(q1), vget_low_s16(d0_hi));
            acc1 = vmlal_high_s16(acc1, q1, d0_hi);
            acc0 = vmlal_s16(acc0, vget_low_s16(q2), vget_low_s16(d1_lo));
            acc1 = vmlal_high_s16(acc1, q2, d1_lo);
            acc0 = vmlal_s16(acc0, vget_low_s16(q3), vget_low_s16(d1_hi));
            acc1 = vmlal_high_s16(acc1, q3, d1_hi);

            let dot_b = vaddvq_s32(vaddq_s32(acc0, acc1));
            let meta_off = b * TILE_DOCS;
            val += (*zp_base.add(meta_off) as i64) * (*q_sums.get_unchecked(b) as i64)
                + (*sp_base.add(meta_off) as i64) * (dot_b as i64);
        }
        val
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_tiles_tracked_neon_dotprod<const PF: u8>(
    dist: usize,
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    let mut tile_vals = [0i64; TILE_DOCS];
    unsafe {
        for t in 0..n_tiles {
            let tile = start_tile + t;
            let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
            let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
            let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
            score_tile_sdot_neon_dotprod::<PF>(
                dist,
                n_blocks,
                tc,
                tz,
                ts,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                &mut tile_vals,
            );
            let out_off = t * TILE_DOCS;
            let doc_base = tile * TILE_DOCS;
            let take = (valid_docs - out_off).min(TILE_DOCS);
            for (lane, &tv) in tile_vals.iter().enumerate().take(take) {
                let doc_idx = doc_base + lane;
                let err = q_res_l2 * (*d_hat_l2.get_unchecked(doc_idx) as u64)
                    + q_l2 * (*r_l2.get_unchecked(doc_idx) as u64);
                *out.get_unchecked_mut(out_off + lane) = (tv, err);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_filtered_tracked_neon_dotprod(
    ids: &[usize],
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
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
    let count = ids.len();
    let mut tile_vals = [0i64; TILE_DOCS];
    let mut sub_vals = [0i64; SUBTILE_DOCS];
    let mut pos = 0usize;
    unsafe {
        while pos < count {
            let first_id = ids[pos];
            let tile = first_id / TILE_DOCS;
            let mut run = 1usize;
            while pos + run < count && (ids[pos + run] / TILE_DOCS) == tile {
                run += 1;
            }
            let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
            let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
            let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
            if run >= 4 {
                score_tile_sdot_neon_dotprod::<0>(
                    0,
                    n_blocks,
                    tc,
                    tz,
                    ts,
                    q_quads,
                    q_scales,
                    qhat_sums,
                    bias_128,
                    &mut tile_vals,
                );
                for r in 0..run {
                    let id = ids[pos + r];
                    let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                    out[pos + r] = (tile_vals[id % TILE_DOCS], err);
                }
                pos += run;
            } else {
                let sub_id = first_id / SUBTILE_DOCS;
                let mut sub_run = 1usize;
                while pos + sub_run < count && (ids[pos + sub_run] / SUBTILE_DOCS) == sub_id {
                    sub_run += 1;
                }
                if sub_run >= 2 {
                    let sub = (first_id % TILE_DOCS) / SUBTILE_DOCS;
                    score_subtile4_sdot_neon_dotprod(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        sub,
                        q_quads,
                        q_scales,
                        qhat_sums,
                        bias_128,
                        &mut sub_vals,
                    );
                    for r in 0..sub_run {
                        let id = ids[pos + r];
                        let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                        out[pos + r] = (sub_vals[id % SUBTILE_DOCS], err);
                    }
                    pos += sub_run;
                } else {
                    const PF: usize = 2;
                    if pos + PF < count {
                        prefetch_doc_in_tile(
                            n_blocks,
                            tile_code_stride,
                            tile_meta_stride,
                            tile_codes,
                            tile_zps,
                            tile_steps,
                            tile,
                            ids[pos + PF],
                        );
                    }
                    let lane = first_id % TILE_DOCS;
                    let v = score_doc_in_tile_sdot_neon_dotprod(
                        n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums, bias_128,
                    );
                    let err =
                        q_res_l2 * (d_hat_l2[first_id] as u64) + q_l2 * (r_l2[first_id] as u64);
                    out[pos] = (v, err);
                    pos += 1;
                }
            }
        }
    }
}

/// # Safety
/// `dotprod` must only be `true` on a CPU with `dotprod` (callers pass
/// `tier.has_dotprod()`, which `SimdTier` only mints after detection).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(feature = "__internals")]
pub(super) unsafe fn score_tile_sdot_neon_dispatch(
    dotprod: bool,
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
    if dotprod {
        unsafe {
            score_tile_sdot_neon_dotprod::<0>(
                0, n_blocks, tile_codes, tile_zps, tile_steps, q_quads, q_scales, qhat_sums,
                bias_128, out,
            );
        }
    } else {
        let _ = q_quads;
        score_tile_sdot_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, q_i8, q_scales, qhat_sums, bias_128, out,
        );
    }
}

/// # Safety
/// `dotprod` must only be `true` on a CPU with `dotprod` (callers pass
/// `tier.has_dotprod()`, which `SimdTier` only mints after detection).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(feature = "__internals")]
pub(super) unsafe fn score_subtile4_sdot_neon_dispatch(
    dotprod: bool,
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
    if dotprod {
        unsafe {
            score_subtile4_sdot_neon_dotprod(
                n_blocks, tile_codes, tile_zps, tile_steps, sub, q_quads, q_scales, qhat_sums,
                bias_128, out,
            );
        }
    } else {
        let _ = q_quads;
        score_subtile4_sdot_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, sub, q_i8, q_scales, qhat_sums, bias_128,
            out,
        );
    }
}

/// # Safety
/// `dotprod` must only be `true` on a CPU with `dotprod` (callers pass
/// `tier.has_dotprod()`, which `SimdTier` only mints after detection).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(feature = "__internals")]
pub(super) unsafe fn score_doc_in_tile_sdot_neon_dispatch(
    dotprod: bool,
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
    if dotprod {
        unsafe {
            score_doc_in_tile_sdot_neon_dotprod(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums,
                bias_128,
            )
        }
    } else {
        score_doc_in_tile_sdot_scalar(
            n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums, bias_128,
        )
    }
}

/// # Safety
/// `dotprod` must only be `true` on a CPU with `dotprod` (callers pass
/// `tier.has_dotprod()`, which `SimdTier` only mints after detection).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn score_tiles_tracked_neon_dispatch(
    dotprod: bool,
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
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
    if dotprod {
        unsafe {
            let v = SCAN_PREFETCH.load(std::sync::atomic::Ordering::Relaxed);
            match v & 3 {
                1 => score_tiles_tracked_neon_dotprod::<1>(
                    v >> 2,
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
                ),
                2 => score_tiles_tracked_neon_dotprod::<2>(
                    v >> 2,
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
                ),
                _ => score_tiles_tracked_neon_dotprod::<0>(
                    v >> 2,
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
                ),
            }
        }
    } else {
        let _ = q_quads;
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

/// # Safety
/// `dotprod` must only be `true` on a CPU with `dotprod` (callers pass
/// `tier.has_dotprod()`, which `SimdTier` only mints after detection).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn score_filtered_tracked_neon_dispatch(
    dotprod: bool,
    ids: &[usize],
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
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
    if dotprod {
        unsafe {
            score_filtered_tracked_neon_dotprod(
                ids,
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
        }
    } else {
        let _ = q_quads;
        for (pos, &id) in ids.iter().enumerate() {
            let tile = id / TILE_DOCS;
            let lane = id % TILE_DOCS;
            let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
            let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
            let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
            let v = score_doc_in_tile_sdot_scalar(
                n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums, bias_128,
            );
            let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
            out[pos] = (v, err);
        }
    }
}
