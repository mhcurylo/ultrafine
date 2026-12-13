//! D-046 progressive-level kernel (aarch64 `SDOT`): scores one level (up to `LEVEL_BLOCKS`
//! blocks) of one tile into the 16 running `i64` dots and drops the lanes whose upper bound
//! `V_l + rad_l` falls below the cutoff.

use crate::simd::{QUADS_PER_BLOCK, SUBTILE_BLOCK_BYTES, TILE_BLOCK_BYTES, TILE_DOCS};

/// One tile level: the code / meta slices start at the level's first block (tile layout), and
/// the query slices cover exactly the level's blocks.
pub(super) struct LevelArgs<'a> {
    pub codes: &'a [i8],
    pub zps: &'a [i16],
    pub steps: &'a [u16],
    /// Blocks in this level (1 or 2).
    pub n_blocks: usize,
    /// Last level of the index: no bound check (the dot is complete).
    pub last: bool,
    pub q_quads: &'a [i32],
    pub q_scales: &'a [i32],
    pub qhat_sums: &'a [i32],
    pub bias_128: &'a [i32],
    /// `[rq_pre, hq_pre, hq_suf]` for this level (see `PreparedQuery::lvl`).
    pub lvl: [u64; 3],
    pub gamma: u64,
}

/// `vals += ` the level dot of the tile in `a`; then (unless `a.last` or `cut == i64::MIN`)
/// drop lanes with `vals + rad_l < cut`, where
/// `rad_l = rq_pre * dh + hq_pre * NR_pre + hq_suf * NH_suf + gamma`. `ln`: the tile's
/// `[2][16]` level norms `(NR_pre, NH_suf)` for this level. Returns the surviving lanes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn level_neon(
    a: &LevelArgs<'_>,
    ln: &[u32],
    dh: &[u32; TILE_DOCS],
    cut: i64,
    mut alive: u32,
    vals: &mut [i64; TILE_DOCS],
) -> u32 {
    use core::arch::aarch64::*;
    debug_assert!(a.codes.len() >= a.n_blocks * TILE_BLOCK_BYTES);
    debug_assert!(a.zps.len() >= a.n_blocks * TILE_DOCS && a.steps.len() >= a.n_blocks * TILE_DOCS);
    debug_assert!(a.q_quads.len() == a.n_blocks * QUADS_PER_BLOCK && ln.len() == 2 * TILE_DOCS);
    let vp = vals.as_mut_ptr();
    let mut acc = [vdupq_n_s64(0); 8];
    for k in 0..8 {
        acc[k] = vld1q_s64(vp.add(2 * k));
    }
    let (cp, zp, sp) = (a.codes.as_ptr(), a.zps.as_ptr(), a.steps.as_ptr());
    for b in 0..a.n_blocks {
        let p0 = cp.add(b * TILE_BLOCK_BYTES);
        let qq = a.q_quads.as_ptr().add(b * QUADS_PER_BLOCK);
        let mut s = [vdupq_n_s32(0); 4];
        let mut t = [vdupq_n_s32(0); 4];
        for g in 0..4usize {
            let (ge, go) = (2 * g, 2 * g + 1);
            let q_e = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(ge)));
            let q_o = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(go)));
            for k in 0..4 {
                let pk = p0.add(k * SUBTILE_BLOCK_BYTES);
                s[k] = vdotq_s32(s[k], vld1q_s8(pk.add(ge * 16)), q_e);
                t[k] = vdotq_s32(t[k], vld1q_s8(pk.add(go * 16)), q_o);
            }
        }
        let bias_v = vdupq_n_s32(*a.bias_128.get_unchecked(b));
        let qscale = *a.q_scales.get_unchecked(b);
        let qsum_v = vdupq_n_s32(*a.qhat_sums.get_unchecked(b));
        let mo = b * TILE_DOCS;
        let z01 = vld1q_s16(zp.add(mo));
        let z23 = vld1q_s16(zp.add(mo + 8));
        let s01 = vld1q_u16(sp.add(mo));
        let s23 = vld1q_u16(sp.add(mo + 8));
        let zs = [
            vmovl_s16(vget_low_s16(z01)),
            vmovl_high_s16(z01),
            vmovl_s16(vget_low_s16(z23)),
            vmovl_high_s16(z23),
        ];
        let ss = [
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s01))),
            vreinterpretq_s32_u32(vmovl_high_u16(s01)),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s23))),
            vreinterpretq_s32_u32(vmovl_high_u16(s23)),
        ];
        for k in 0..4 {
            let d = vmulq_n_s32(vaddq_s32(vaddq_s32(s[k], t[k]), bias_v), qscale);
            acc[2 * k] = vmlal_s32(acc[2 * k], vget_low_s32(zs[k]), vget_low_s32(qsum_v));
            acc[2 * k + 1] = vmlal_high_s32(acc[2 * k + 1], zs[k], qsum_v);
            acc[2 * k] = vmlal_s32(acc[2 * k], vget_low_s32(ss[k]), vget_low_s32(d));
            acc[2 * k + 1] = vmlal_high_s32(acc[2 * k + 1], ss[k], d);
        }
    }
    for k in 0..8 {
        vst1q_s64(vp.add(2 * k), acc[k]);
    }
    if a.last || cut == i64::MIN {
        return alive;
    }
    let [rq, hp, hs] = a.lvl;
    let (rq, hp, hs) = (rq as u32, hp as u32, hs as u32);
    let cut_v = vdupq_n_s64(cut);
    let gamma_v = vdupq_n_u64(a.gamma);
    let nr = ln.as_ptr();
    let nh = nr.add(TILE_DOCS);
    let mut dead = [vdupq_n_u32(0); 4];
    for j in 0..4 {
        let mut m = [vdupq_n_u64(0); 2];
        for h in 0..2 {
            let o = 4 * j + 2 * h;
            let mut rad = vmull_n_u32(vld1_u32(dh.as_ptr().add(o)), rq);
            rad = vmlal_n_u32(rad, vld1_u32(nr.add(o)), hp);
            rad = vmlal_n_u32(rad, vld1_u32(nh.add(o)), hs);
            rad = vaddq_u64(rad, gamma_v);
            let ub = vaddq_s64(acc[2 * j + h], vreinterpretq_s64_u64(rad));
            m[h] = vcltq_s64(ub, cut_v);
        }
        dead[j] = vcombine_u32(vmovn_u64(m[0]), vmovn_u64(m[1]));
    }
    let w_lo: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    let w_hi: [u16; 8] = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
    let lo = vcombine_u16(vmovn_u32(dead[0]), vmovn_u32(dead[1]));
    let hi = vcombine_u16(vmovn_u32(dead[2]), vmovn_u32(dead[3]));
    let bits = u32::from(vaddvq_u16(vandq_u16(lo, vld1q_u16(w_lo.as_ptr()))))
        | u32::from(vaddvq_u16(vandq_u16(hi, vld1q_u16(w_hi.as_ptr()))));
    alive &= !bits;
    alive
}
