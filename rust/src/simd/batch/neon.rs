//! `aarch64` NEON batch kernels (SDOT and SMMLA).

use crate::simd::QUADS_PER_BLOCK;
use crate::simd::SUBTILE_BLOCK_BYTES;
use crate::simd::SUBTILE_DOCS;
use crate::simd::TILE_BLOCK_BYTES;
use crate::simd::TILE_DOCS;
#[cfg(target_arch = "aarch64")]
use crate::simd::batch::BATCH_GROUP_Q;
use crate::simd::batch::BatchQuery;
use crate::simd::batch::I8MM_MIN_Q;
use crate::simd::batch::MAX_BATCH_Q;
use crate::simd::tile::prefetch_read_l2;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
pub(super) unsafe fn score_tiles_batch_neon_dotprod(
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    queries: &[BatchQuery<'_>],
    outs: &mut [&mut [(i64, u64)]],
) {
    let mut vals = [[0i64; SUBTILE_DOCS]; MAX_BATCH_Q];
    let nq = queries.len();
    unsafe {
        for t in 0..n_tiles {
            let tile = start_tile + t;
            let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
            let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let out_off = t * TILE_DOCS;
            let take = (valid_docs - out_off).min(TILE_DOCS);
            for sub in 0..take.div_ceil(SUBTILE_DOCS) {
                // Groups of <= 4 queries keep the accumulators in registers; later groups re-read
                // the sub-stripe's codes from L1, so DRAM traffic is still one pass per batch.
                let mut g0 = 0usize;
                while g0 < nq {
                    let g = (nq - g0).min(BATCH_GROUP_Q);
                    let qg = &queries[g0..g0 + g];
                    let vg = &mut vals[g0..g0 + g];
                    match g {
                        1 => subtile_batch_neon::<1>(n_blocks, tc, tz, ts, sub, qg, vg),
                        2 => subtile_batch_neon::<2>(n_blocks, tc, tz, ts, sub, qg, vg),
                        3 => subtile_batch_neon::<3>(n_blocks, tc, tz, ts, sub, qg, vg),
                        _ => subtile_batch_neon::<4>(n_blocks, tc, tz, ts, sub, qg, vg),
                    }
                    g0 += g;
                }
                let lane0 = sub * SUBTILE_DOCS;
                let lanes = (take - lane0).min(SUBTILE_DOCS);
                for (qi, (q, o)) in queries.iter().zip(outs.iter_mut()).enumerate() {
                    for (l, &v) in vals[qi].iter().enumerate().take(lanes) {
                        let doc_idx = tile * TILE_DOCS + lane0 + l;
                        let err = q.q_res_l2 * (*d_hat_l2.get_unchecked(doc_idx) as u64)
                            + q.q_l2 * (*r_l2.get_unchecked(doc_idx) as u64);
                        *o.get_unchecked_mut(out_off + lane0 + l) = (v, err);
                    }
                }
            }
        }
    }
}

/// One 4-doc sub-stripe × `Q` queries over all blocks: each 128-byte code block is loaded once
/// and reused by every query (`vdotq_laneq_s32` broadcasts the query quads from 2 registers).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::incompatible_msrv)]
#[inline]
unsafe fn subtile_batch_neon<const Q: usize>(
    n_blocks: usize,
    tc: *const i8,
    tz: *const i16,
    ts: *const u16,
    sub: usize,
    queries: &[BatchQuery<'_>],
    out: &mut [[i64; SUBTILE_DOCS]],
) {
    use core::arch::aarch64::{
        vaddq_s32, vdotq_laneq_s32, vdupq_n_s32, vdupq_n_s64, vget_low_s32, vld1_s16, vld1_u16,
        vld1q_s8, vld1q_s32, vmlal_high_s32, vmlal_s32, vmovl_s16, vmovl_u16, vmulq_n_s32,
        vreinterpretq_s8_s32, vreinterpretq_s32_u32, vst1q_s64,
    };
    unsafe {
        let mut lo = [vdupq_n_s64(0); Q];
        let mut hi = [vdupq_n_s64(0); Q];
        let mut qq = [core::ptr::null::<i32>(); Q];
        let mut qsc = [core::ptr::null::<i32>(); Q];
        let mut qhs = [core::ptr::null::<i32>(); Q];
        let mut qbs = [core::ptr::null::<i32>(); Q];
        for i in 0..Q {
            let q = queries.get_unchecked(i);
            qq[i] = q.q_quads.as_ptr();
            qsc[i] = q.q_scales.as_ptr();
            qhs[i] = q.qhat_sums.as_ptr();
            qbs[i] = q.bias_128.as_ptr();
        }
        for b in 0..n_blocks {
            let p = tc.add(b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES);
            let c0 = vld1q_s8(p);
            let c1 = vld1q_s8(p.add(16));
            let c2 = vld1q_s8(p.add(32));
            let c3 = vld1q_s8(p.add(48));
            let c4 = vld1q_s8(p.add(64));
            let c5 = vld1q_s8(p.add(80));
            let c6 = vld1q_s8(p.add(96));
            let c7 = vld1q_s8(p.add(112));
            let meta = b * TILE_DOCS + sub * SUBTILE_DOCS;
            let zp = vmovl_s16(vld1_s16(tz.add(meta)));
            let st = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(ts.add(meta))));
            for i in 0..Q {
                let qv0 = vreinterpretq_s8_s32(vld1q_s32(qq[i].add(b * QUADS_PER_BLOCK)));
                let qv1 = vreinterpretq_s8_s32(vld1q_s32(qq[i].add(b * QUADS_PER_BLOCK + 4)));
                // Seed one accumulator with the zero-point bias (saves an add).
                let mut a = vdotq_laneq_s32::<0>(vdupq_n_s32(*qbs[i].add(b)), c0, qv0);
                let mut e = vdotq_laneq_s32::<1>(vdupq_n_s32(0), c1, qv0);
                a = vdotq_laneq_s32::<2>(a, c2, qv0);
                e = vdotq_laneq_s32::<3>(e, c3, qv0);
                a = vdotq_laneq_s32::<0>(a, c4, qv1);
                e = vdotq_laneq_s32::<1>(e, c5, qv1);
                a = vdotq_laneq_s32::<2>(a, c6, qv1);
                e = vdotq_laneq_s32::<3>(e, c7, qv1);
                let d = vmulq_n_s32(vaddq_s32(a, e), *qsc[i].add(b));
                let qh = vdupq_n_s32(*qhs[i].add(b));
                lo[i] = vmlal_s32(lo[i], vget_low_s32(zp), vget_low_s32(qh));
                hi[i] = vmlal_high_s32(hi[i], zp, qh);
                lo[i] = vmlal_s32(lo[i], vget_low_s32(st), vget_low_s32(d));
                hi[i] = vmlal_high_s32(hi[i], st, d);
            }
        }
        for i in 0..Q {
            let op = out.get_unchecked_mut(i).as_mut_ptr();
            vst1q_s64(op, lo[i]);
            vst1q_s64(op.add(2), hi[i]);
        }
    }
}

/// `acc += smmla(a, b)`: the 2x2 `i32` block `acc[2i + j] += Σ_k a[8i + k]·b[8j + k]` (one
/// ARMv8.6 `SMMLA`). Inline `asm!` because `vmmlaq_s32` is still unstable (rust#117223).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
#[inline]
unsafe fn smmla(
    mut acc: core::arch::aarch64::int32x4_t,
    a: core::arch::aarch64::int8x16_t,
    b: core::arch::aarch64::int8x16_t,
) -> core::arch::aarch64::int32x4_t {
    unsafe {
        core::arch::asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// Pack query pairs for [`score_tiles_batch_neon_i8mm`].
///
/// Block-major layout per `(block b, pair p)` (`PAIR_ROW` bytes): 4 octets (dims `8k..8k+8`) as
/// 16 bytes `[q_2p | q_2p+1]`, then `[bias_a, bias_b] x 2`, `[scale_a, scale_b] x 2`, and
/// `[qsum_a, qsum_b] x 2` as `i32` (matching the SMMLA 2x2 doc-major, query-minor output). An odd
/// final query pairs with itself and its duplicate output is discarded.
#[cfg(target_arch = "aarch64")]
pub(super) fn pack_batch_neon_i8mm(n_blocks: usize, queries: &[BatchQuery<'_>]) -> Vec<i8> {
    let nq = queries.len();
    let np = nq.div_ceil(2);
    let mut qtab = vec![0i8; np * n_blocks * PAIR_ROW];
    for b in 0..n_blocks {
        for p in 0..np {
            let qa = &queries[2 * p];
            let qb = &queries[(2 * p + 1).min(nq - 1)];
            let row = (b * np + p) * PAIR_ROW;
            for k in 0..4 {
                let dst = row + k * 16;
                let src = b * 32 + k * 8;
                qtab[dst..dst + 8].copy_from_slice(&qa.q_i8[src..src + 8]);
                qtab[dst + 8..dst + 16].copy_from_slice(&qb.q_i8[src..src + 8]);
            }
            let words = [
                (qa.bias_128[b], qb.bias_128[b]),
                (qa.q_scales[b], qb.q_scales[b]),
                (qa.qhat_sums[b], qb.qhat_sums[b]),
            ];
            for (w, &(x, y)) in words.iter().enumerate() {
                for (j, v) in [x, y, x, y].into_iter().enumerate() {
                    let dst = row + 64 + w * 16 + j * 4;
                    for (o, byte) in v.to_ne_bytes().into_iter().enumerate() {
                        qtab[dst + o] = byte as i8;
                    }
                }
            }
        }
    }
    qtab
}

/// Batch kernel on `i8mm`: queries go in pairs, and one `SMMLA` scores 2 docs x 2 queries x 8
/// dims (32 MACs, twice an `SDOT`). Per `(block, 4-doc sub-stripe, k octet)` the 2-doc x 8-dim code
/// rows are zipped once and shared across all `np <= 4` query pairs in one pass (`24` live NEON
/// registers at `Q = 8`). The `i64` epilogue is the SDOT batch kernel's; the `i32` one computes the
/// same sums modulo `2^32`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,i8mm")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn score_tiles_batch_neon_i8mm<const I32: bool>(
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    queries: &[BatchQuery<'_>],
    qtab: &[i8],
    outs: &mut [&mut [(i64, u64)]],
) {
    let nq = queries.len();
    let np = nq.div_ceil(2);
    debug_assert!((I8MM_MIN_Q..=MAX_BATCH_Q).contains(&nq));
    debug_assert_eq!(qtab.len(), np * n_blocks * PAIR_ROW);
    let mut vals = [[0i64; SUBTILE_DOCS]; MAX_BATCH_Q];
    unsafe {
        for t in 0..n_tiles {
            let tile = start_tile + t;
            let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
            let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let out_off = t * TILE_DOCS;
            let take = (valid_docs - out_off).min(TILE_DOCS);
            for sub in 0..take.div_ceil(SUBTILE_DOCS) {
                match np {
                    1 => subtile_batch_i8mm::<1, I32>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        sub,
                        qtab,
                        &mut vals[..2],
                    ),
                    2 => subtile_batch_i8mm::<2, I32>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        sub,
                        qtab,
                        &mut vals[..4],
                    ),
                    3 => subtile_batch_i8mm::<3, I32>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        sub,
                        qtab,
                        &mut vals[..6],
                    ),
                    _ => subtile_batch_i8mm::<4, I32>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        sub,
                        qtab,
                        &mut vals[..8],
                    ),
                }
                let lane0 = sub * SUBTILE_DOCS;
                let lanes = (take - lane0).min(SUBTILE_DOCS);
                for (qi, (q, o)) in queries.iter().zip(outs.iter_mut()).enumerate() {
                    for (l, &v) in vals[qi].iter().enumerate().take(lanes) {
                        let doc_idx = tile * TILE_DOCS + lane0 + l;
                        let err = q.q_res_l2 * (*d_hat_l2.get_unchecked(doc_idx) as u64)
                            + q.q_l2 * (*r_l2.get_unchecked(doc_idx) as u64);
                        *o.get_unchecked_mut(out_off + lane0 + l) = (v, err);
                    }
                }
            }
        }
    }
}

/// How far ahead of the block being scored the `i8mm` kernel hints, in tile code bytes. The hint
/// goes to L2: on Apple cores a short L1 hint slows the scan.
#[cfg(target_arch = "aarch64")]
const I8MM_PREFETCH_BYTES: usize = 16 * 1024;

/// Bytes per (query pair, block) row of the `i8mm` pair table: 64 code-dim bytes + 3 x 16.
#[cfg(target_arch = "aarch64")]
const PAIR_ROW: usize = 112;

/// One 4-doc sub-stripe x all `P` query pairs (`P <= 4`, `Q <= 8`) in one pass over all blocks.
/// `I32` accumulates modulo `2^32` (see [`EpilogueWidth`](super::EpilogueWidth)) in the SMMLA lane
/// order and de-interleaves once at the end; the `i64` form de-interleaves per block.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,i8mm")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn subtile_batch_i8mm<const P: usize, const I32: bool>(
    n_blocks: usize,
    tc: *const i8,
    tz: *const i16,
    ts: *const u16,
    sub: usize,
    qtab: &[i8],
    out: &mut [[i64; SUBTILE_DOCS]],
) {
    use core::arch::aarch64::{
        vdupq_n_s32, vdupq_n_s64, vget_low_s32, vld1_s16, vld1_u16, vld1q_s8, vld1q_s32,
        vmlal_high_laneq_s32, vmlal_high_s32, vmlal_laneq_s32, vmlal_s32, vmlaq_s32,
        vmovl_high_s32, vmovl_s16, vmovl_s32, vmovl_u16, vmulq_s32, vreinterpretq_s8_s32,
        vreinterpretq_s32_s8, vreinterpretq_s32_u32, vst1q_s64, vuzp1q_s32, vuzp2q_s32, vzip1q_s32,
        vzip2q_s32,
    };
    unsafe {
        let mut a01 = [vdupq_n_s32(0); P];
        let mut a23 = [vdupq_n_s32(0); P];
        let mut lo_a = [vdupq_n_s64(0); P];
        let mut hi_a = [vdupq_n_s64(0); P];
        let mut lo_b = [vdupq_n_s64(0); P];
        let mut hi_b = [vdupq_n_s64(0); P];
        let qt = qtab.as_ptr();
        for b in 0..n_blocks {
            let block_qt = qt.add(b * P * PAIR_ROW);
            let mut r01 = [vdupq_n_s32(0); P];
            let mut r23 = [vdupq_n_s32(0); P];
            for pp in 0..P {
                // Seeded with the zero-point bias, as the SDOT kernel seeds its accumulator.
                let bias = vld1q_s32(block_qt.add(pp * PAIR_ROW + 64).cast::<i32>());
                r01[pp] = bias;
                r23[pp] = bias;
            }
            let p = tc.add(b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES);
            // `wrapping_add`: near the end of the arrays the hinted addresses lie past them.
            let ahead = p.cast::<u8>().wrapping_add(I8MM_PREFETCH_BYTES);
            prefetch_read_l2(ahead);
            prefetch_read_l2(ahead.wrapping_add(64));
            // One 64-byte line of each metadata array covers two blocks of all four sub-stripes.
            if sub == 0 && b.is_multiple_of(2) {
                let meta = (b + I8MM_PREFETCH_BYTES / TILE_BLOCK_BYTES) * TILE_DOCS;
                prefetch_read_l2(tz.wrapping_add(meta).cast());
                prefetch_read_l2(ts.wrapping_add(meta).cast());
            }
            for k in 0..4 {
                let ce = vreinterpretq_s32_s8(vld1q_s8(p.add(32 * k)));
                let co = vreinterpretq_s32_s8(vld1q_s8(p.add(32 * k + 16)));
                let d01 = vreinterpretq_s8_s32(vzip1q_s32(ce, co));
                let d23 = vreinterpretq_s8_s32(vzip2q_s32(ce, co));
                for pp in 0..P {
                    let qk = vld1q_s8(block_qt.add(pp * PAIR_ROW + 16 * k));
                    r01[pp] = smmla(r01[pp], d01, qk);
                    r23[pp] = smmla(r23[pp], d23, qk);
                }
            }
            let meta = b * TILE_DOCS + sub * SUBTILE_DOCS;
            let zp = vmovl_s16(vld1_s16(tz.add(meta)));
            let st = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(ts.add(meta))));
            let (z01, z23) = (vzip1q_s32(zp, zp), vzip2q_s32(zp, zp));
            let (s01, s23) = (vzip1q_s32(st, st), vzip2q_s32(st, st));
            for pp in 0..P {
                let row = block_qt.add(pp * PAIR_ROW);
                let sc = vld1q_s32(row.add(80).cast::<i32>());
                let r01_s = vmulq_s32(r01[pp], sc);
                let r23_s = vmulq_s32(r23[pp], sc);
                let qh = vld1q_s32(row.add(96).cast::<i32>());
                if I32 {
                    a01[pp] = vmlaq_s32(vmlaq_s32(a01[pp], z01, qh), s01, r01_s);
                    a23[pp] = vmlaq_s32(vmlaq_s32(a23[pp], z23, qh), s23, r23_s);
                    continue;
                }
                // r01_s = [d0 qa, d0 qb, d1 qa, d1 qb] (likewise r23_s): de-interleave per query.
                let (da, db) = (vuzp1q_s32(r01_s, r23_s), vuzp2q_s32(r01_s, r23_s));
                lo_a[pp] = vmlal_laneq_s32::<0>(lo_a[pp], vget_low_s32(zp), qh);
                hi_a[pp] = vmlal_high_laneq_s32::<0>(hi_a[pp], zp, qh);
                lo_a[pp] = vmlal_s32(lo_a[pp], vget_low_s32(st), vget_low_s32(da));
                hi_a[pp] = vmlal_high_s32(hi_a[pp], st, da);
                lo_b[pp] = vmlal_laneq_s32::<1>(lo_b[pp], vget_low_s32(zp), qh);
                hi_b[pp] = vmlal_high_laneq_s32::<1>(hi_b[pp], zp, qh);
                lo_b[pp] = vmlal_s32(lo_b[pp], vget_low_s32(st), vget_low_s32(db));
                hi_b[pp] = vmlal_high_s32(hi_b[pp], st, db);
            }
        }
        for pp in 0..P {
            if I32 {
                let (va, vb) = (vuzp1q_s32(a01[pp], a23[pp]), vuzp2q_s32(a01[pp], a23[pp]));
                lo_a[pp] = vmovl_s32(vget_low_s32(va));
                hi_a[pp] = vmovl_high_s32(va);
                lo_b[pp] = vmovl_s32(vget_low_s32(vb));
                hi_b[pp] = vmovl_high_s32(vb);
            }
            let oa = out.get_unchecked_mut(2 * pp).as_mut_ptr();
            vst1q_s64(oa, lo_a[pp]);
            vst1q_s64(oa.add(2), hi_a[pp]);
            let ob = out.get_unchecked_mut(2 * pp + 1).as_mut_ptr();
            vst1q_s64(ob, lo_b[pp]);
            vst1q_s64(ob.add(2), hi_b[pp]);
        }
    }
}
