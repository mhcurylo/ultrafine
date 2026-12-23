//! Throwaway: i64 epilogue vs wrapping i32 epilogue vs one epilogue per 64 dims (aarch64).
#![allow(clippy::all, unused)]
use core::arch::aarch64::*;
use std::hint::black_box;
use std::time::Instant;
use ultrafine_vec::VerifiedIndex;
use ultrafine_vec::simd::*;

struct Q { q8: Vec<i8>, quads: Vec<i32>, sc: Vec<i32>, qs: Vec<i32>, bias: Vec<i32>, l2: u64, rl2: u64, i16: Vec<i16> }
fn csq(x: u64) -> u64 { let r = x.isqrt(); if r * r == x { r } else { r + 1 } }
fn prep(q: &[i16], blk: usize) -> Q {
    let (mut q8, mut quads, mut sc, mut qs, mut bias, mut s, mut r) = (vec![], vec![], vec![], vec![], vec![], 0u64, 0u64);
    for b in q.chunks(blk) {
        let m = b.iter().map(|v| (*v as i32).abs()).max().unwrap();
        let sca = ((m + 126) / 127).max(1); let h = sca / 2; let mut sum = 0;
        for &v in b { let x = v as i32; let c = if x >= 0 { (x + h) / sca } else { -((-x + h) / sca) };
            q8.push(c as i8); sum += c; s += (x as i64 * x as i64) as u64; let e = (x - c * sca) as i64; r += (e * e) as u64; }
        sc.push(sca); qs.push(sca * sum); bias.push(128 * sum);
    }
    for g in q8.chunks(4) { quads.push(i32::from_ne_bytes([g[0] as u8, g[1] as u8, g[2] as u8, g[3] as u8])); }
    Q { q8, quads, sc, qs, bias, l2: csq(s), rl2: csq(r), i16: q.to_vec() }
}
fn unit(q: &[f32]) -> Vec<i16> { let n = q.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    q.iter().map(|x| ((*x as f64 / n) * 32767.0).round_ties_even() as i16).collect() }

/// Q=1, one 16-doc tile. BPE = 32-dim code blocks per epilogue (1 = UFV3 as is, 2 = 64-dim blocks).
#[target_feature(enable = "dotprod")]
unsafe fn tile_w32<const BPE: usize>(nb: usize, c: *const i8, z: *const i16, s: *const u16, q: &Q, out: &mut [i64; 16]) {
    let mut acc = [vdupq_n_s32(0); 4];
    for e in 0..nb / BPE {
        let bias = vdupq_n_s32(*q.bias.get_unchecked(e));
        let mut a = [bias; 4]; let mut o = [vdupq_n_s32(0); 4];
        for i in 0..BPE {
            let b = e * BPE + i; let p = c.add(b * TILE_BLOCK_BYTES); let qq = q.quads.as_ptr().add(b * 8);
            for g in 0..4 {
                let qe = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(2 * g))); let qo = vreinterpretq_s8_s32(vdupq_n_s32(*qq.add(2 * g + 1)));
                for t in 0..4 { let pt = p.add(t * 128 + g * 32);
                    a[t] = vdotq_s32(a[t], vld1q_s8(pt), qe); o[t] = vdotq_s32(o[t], vld1q_s8(pt.add(16)), qo); }
            }
        }
        let qsc = *q.sc.get_unchecked(e); let qh = vdupq_n_s32(*q.qs.get_unchecked(e));
        let (zp, sp) = (z.add(e * 16), s.add(e * 16));
        for h in 0..2 {
            let zz = vld1q_s16(zp.add(8 * h)); let ss = vld1q_u16(sp.add(8 * h));
            let zs = [vmovl_s16(vget_low_s16(zz)), vmovl_high_s16(zz)];
            let st = [vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(ss))), vreinterpretq_s32_u32(vmovl_high_u16(ss))];
            for l in 0..2 { let t = 2 * h + l;
                let d = vmulq_n_s32(vaddq_s32(a[t], o[t]), qsc);
                acc[t] = vmlaq_s32(vmlaq_s32(acc[t], zs[l], qh), st[l], d); }
        }
    }
    for t in 0..4 { vst1q_s64(out.as_mut_ptr().add(4 * t), vmovl_s32(vget_low_s32(acc[t]))); vst1q_s64(out.as_mut_ptr().add(4 * t + 2), vmovl_high_s32(acc[t])); }
}
type A<'a> = (&'a [i8], &'a [i16], &'a [u16], &'a [u32], &'a [u32]);
#[target_feature(enable = "dotprod")]
unsafe fn scan1<const BPE: usize>(t0: usize, nt: usize, nb: usize, a: A, q: &Q, out: &mut [(i64, u64)]) {
    let mut v = [0i64; 16];
    for t in 0..nt { let ti = t0 + t;
        tile_w32::<BPE>(nb, a.0.as_ptr().add(ti * nb * 512), a.1.as_ptr().add(ti * nb / BPE * 16), a.2.as_ptr().add(ti * nb / BPE * 16), q, &mut v);
        for l in 0..16 { let d = ti * 16 + l; *out.get_unchecked_mut(t * 16 + l) = (v[l], q.rl2 * a.4[d] as u64 + q.l2 * a.3[d] as u64); } }
}
/// SDOT batch, 4 docs x 4 queries.
#[target_feature(enable = "dotprod")]
unsafe fn sub_b4<const BPE: usize>(nb: usize, c: *const i8, z: *const i16, s: *const u16, sub: usize, qs: &[Q], out: &mut [[i64; 4]]) {
    let mut acc = [vdupq_n_s32(0); 4];
    for e in 0..nb / BPE {
        let mut a = [vdupq_n_s32(0); 4]; let mut o = [vdupq_n_s32(0); 4];
        for i in 0..4 { a[i] = vdupq_n_s32(*qs[i].bias.get_unchecked(e)); }
        for k in 0..BPE { let b = e * BPE + k; let p = c.add(b * 512 + sub * 128);
            let cc: [int8x16_t; 8] = core::array::from_fn(|j| vld1q_s8(p.add(16 * j)));
            for i in 0..4 { let qp = qs[i].quads.as_ptr().add(b * 8);
                let q0 = vreinterpretq_s8_s32(vld1q_s32(qp)); let q1 = vreinterpretq_s8_s32(vld1q_s32(qp.add(4)));
                a[i] = vdotq_laneq_s32::<0>(a[i], cc[0], q0); o[i] = vdotq_laneq_s32::<1>(o[i], cc[1], q0);
                a[i] = vdotq_laneq_s32::<2>(a[i], cc[2], q0); o[i] = vdotq_laneq_s32::<3>(o[i], cc[3], q0);
                a[i] = vdotq_laneq_s32::<0>(a[i], cc[4], q1); o[i] = vdotq_laneq_s32::<1>(o[i], cc[5], q1);
                a[i] = vdotq_laneq_s32::<2>(a[i], cc[6], q1); o[i] = vdotq_laneq_s32::<3>(o[i], cc[7], q1); } }
        let m = e * 16 + sub * 4; let zz = vmovl_s16(vld1_s16(z.add(m))); let st = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(s.add(m))));
        for i in 0..4 { let d = vmulq_n_s32(vaddq_s32(a[i], o[i]), *qs[i].sc.get_unchecked(e));
            acc[i] = vmlaq_s32(vmlaq_n_s32(acc[i], zz, *qs[i].qs.get_unchecked(e)), st, d); }
    }
    for i in 0..4 { let p = out[i].as_mut_ptr(); vst1q_s64(p, vmovl_s32(vget_low_s32(acc[i]))); vst1q_s64(p.add(2), vmovl_high_s32(acc[i])); }
}
#[target_feature(enable = "neon,i8mm")]
#[inline]
unsafe fn mm(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    core::arch::asm!("smmla {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) a, in(vreg) b, options(pure, nomem, nostack, preserves_flags)); acc }
struct Pk { rows: Vec<[i8; 16]>, w: Vec<[i32; 4]> }
fn pack(qs: &[Q], nb: usize, bpe: usize) -> Pk {
    let mut rows = vec![]; let mut w = vec![];
    for b in 0..nb { for k in 0..4 { for p in 0..4 { let mut r = [0i8; 16]; let s = b * 32 + k * 8;
        r[..8].copy_from_slice(&qs[2 * p].q8[s..s + 8]); r[8..].copy_from_slice(&qs[2 * p + 1].q8[s..s + 8]); rows.push(r); } } }
    for e in 0..nb / bpe { for p in 0..4 { let (x, y) = (&qs[2 * p], &qs[2 * p + 1]);
        w.push([x.bias[e], y.bias[e], x.bias[e], y.bias[e]]); w.push([x.sc[e], y.sc[e], x.sc[e], y.sc[e]]); w.push([x.qs[e], y.qs[e], x.qs[e], y.qs[e]]); } }
    Pk { rows, w }
}
/// SMMLA batch, 4 docs x 8 queries; accumulators stay in the 2x2 SMMLA layout.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn sub_mm<const BPE: usize>(nb: usize, c: *const i8, z: *const i16, s: *const u16, sub: usize, pk: &Pk, out: &mut [[i64; 4]]) {
    let mut a0 = [vdupq_n_s32(0); 4]; let mut a1 = [vdupq_n_s32(0); 4];
    for e in 0..nb / BPE {
        let w = pk.w.as_ptr().add(e * 12);
        let mut r0 = [vdupq_n_s32(0); 4]; let mut r1 = r0;
        for p in 0..4 { let b = vld1q_s32(w.add(3 * p) as *const i32); r0[p] = b; r1[p] = b; }
        for kk in 0..BPE { let b = e * BPE + kk; let p = c.add(b * 512 + sub * 128);
            for k in 0..4 { let ce = vreinterpretq_s32_s8(vld1q_s8(p.add(32 * k))); let co = vreinterpretq_s32_s8(vld1q_s8(p.add(32 * k + 16)));
                let d0 = vreinterpretq_s8_s32(vzip1q_s32(ce, co)); let d1 = vreinterpretq_s8_s32(vzip2q_s32(ce, co));
                for pp in 0..4 { let q = vld1q_s8(pk.rows.as_ptr().add(b * 16 + k * 4 + pp) as *const i8); r0[pp] = mm(r0[pp], d0, q); r1[pp] = mm(r1[pp], d1, q); } } }
        let m = e * 16 + sub * 4; let zz = vmovl_s16(vld1_s16(z.add(m))); let st = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(s.add(m))));
        let (z0, z1, s0, s1) = (vzip1q_s32(zz, zz), vzip2q_s32(zz, zz), vzip1q_s32(st, st), vzip2q_s32(st, st));
        for p in 0..4 { let sc = vld1q_s32(w.add(3 * p + 1) as *const i32); let qh = vld1q_s32(w.add(3 * p + 2) as *const i32);
            a0[p] = vmlaq_s32(vmlaq_s32(a0[p], z0, qh), s0, vmulq_s32(r0[p], sc)); a1[p] = vmlaq_s32(vmlaq_s32(a1[p], z1, qh), s1, vmulq_s32(r1[p], sc)); }
    }
    for p in 0..4 { let x = vuzp1q_s32(a0[p], a1[p]); let y = vuzp2q_s32(a0[p], a1[p]);
        for (j, v) in [(2 * p, x), (2 * p + 1, y)] { let o = out[j].as_mut_ptr(); vst1q_s64(o, vmovl_s32(vget_low_s32(v))); vst1q_s64(o.add(2), vmovl_high_s32(v)); } }
}
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn scan8<const BPE: usize, const MM: bool>(t0: usize, nt: usize, nb: usize, a: A, qs: &[Q], pk: &Pk, outs: &mut [Vec<(i64, u64)>]) {
    let mut v = [[0i64; 4]; 8];
    for t in 0..nt { let ti = t0 + t; let (c, z, s) = (a.0.as_ptr().add(ti * nb * 512), a.1.as_ptr().add(ti * nb / BPE * 16), a.2.as_ptr().add(ti * nb / BPE * 16));
        for sub in 0..4 {
            if MM { sub_mm::<BPE>(nb, c, z, s, sub, pk, &mut v) } else { sub_b4::<BPE>(nb, c, z, s, sub, &qs[..4], &mut v[..4]); sub_b4::<BPE>(nb, c, z, s, sub, &qs[4..], &mut v[4..]); }
            for (i, q) in qs.iter().enumerate() { for l in 0..4 { let d = ti * 16 + sub * 4 + l; *outs[i].get_unchecked_mut(t * 16 + sub * 4 + l) = (v[i][l], q.rl2 * a.4[d] as u64 + q.l2 * a.3[d] as u64); } }
        } }
}
fn med(mut v: Vec<f64>) -> f64 { v.sort_by(f64::total_cmp); v[v.len() / 2] }
fn rd(p: &str) -> Vec<f32> { std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() }
fn main() {
    let a: Vec<String> = std::env::args().collect(); let dim: usize = a[3].parse().unwrap(); let nb = dim / 32;
    let docs = rd(&a[1]); let qf = rd(&a[2]);
    let q32: Vec<Q> = (0..8).map(|i| prep(&unit(&qf[i * dim..(i + 1) * dim]), 32)).collect();
    let q64: Vec<Q> = q32.iter().map(|q| prep(&q.i16, 64)).collect();
    for n in [2048usize, docs.len() / dim / 16 * 16] {
        let ix = VerifiedIndex::from_f32_in_memory(dim, &docs[..n * dim]).unwrap(); let ar: A = ix.audit_arrays();
        // 64-dim layout: timing only (codes reused, every second metadata row kept).
        let half = |r: usize| -> bool { (r / 16) % 2 == 0 };
        let z64: Vec<i16> = ar.1.iter().enumerate().filter(|(i, _)| half(*i)).map(|x| *x.1).collect();
        let s64: Vec<u16> = ar.2.iter().enumerate().filter(|(i, _)| half(*i)).map(|x| *x.1).collect();
        let a64: A = (ar.0, &z64, &s64, ar.3, ar.4);
        let tier = SimdTier::detect(); let mmt = SimdTier::try_new(TierKind::NeonI8mm).unwrap();
        let vw: Vec<BatchQuery> = q32.iter().map(|q| BatchQuery { q_i8: &q.q8, q_quads: &q.quads, q_scales: &q.sc, qhat_sums: &q.qs, bias_128: &q.bias, q_l2: q.l2, q_res_l2: q.rl2 }).collect();
        let (pd, pm) = (BatchQueryPack::new(tier, nb, &vw), BatchQueryPack::new(mmt, nb, &vw));
        let (k32, k64) = (pack(&q32, nb, 1), pack(&q64, nb, 2));
        let mut o1 = vec![(0i64, 0u64); 128]; let mut o8: Vec<Vec<(i64, u64)>> = vec![vec![(0, 0); 128]; 8]; let mut r8 = o8.clone();
        let base1 = |t0, q: &Q, o: &mut [(i64, u64)]| score_tiles_tracked_with_tier(tier, t0, 8, 128, nb, ar.0, ar.1, ar.2, ar.3, ar.4, &q.q8, &q.quads, &q.sc, &q.qs, &q.bias, q.l2, q.rl2, o);
        let base8 = |p: &BatchQueryPack, t0, o: &mut [Vec<(i64, u64)>]| { let mut it = o.iter_mut(); let mut outs: [&mut [(i64, u64)]; 8] = core::array::from_fn(|_| it.next().unwrap().as_mut_slice()); p.score_tiles_tracked(t0, 8, 128, ar.0, ar.1, ar.2, ar.3, ar.4, &mut outs) };
        let nw = n / 128; let mut mx = 0i64;
        for w in 0..nw { base8(&pd, w * 8, &mut r8);
            unsafe { scan1::<1>(w * 8, 8, nb, ar, &q32[0], &mut o1); assert_eq!(o1, r8[0]);
                scan8::<1, false>(w * 8, 8, nb, ar, &q32, &k32, &mut o8); assert_eq!(o8, r8); scan8::<1, true>(w * 8, 8, nb, ar, &q32, &k32, &mut o8); assert_eq!(o8, r8); }
            for r in &r8 { for x in r { mx = mx.max(x.0.abs() + x.1 as i64); } } }
        println!("n={n} dim={dim} bit-identical; max |v|+e = 2^{:.2}", (mx as f64).log2());
        let reps = if n < 5000 { 200 } else { 7 }; let rounds = 15;
        let names = ["Q1 i64 (today)", "Q1 wrap32", "Q1 wrap32 blk64", "Q8 sdot i64 (today)", "Q8 sdot wrap32", "Q8 sdot wrap32 blk64", "Q8 i8mm i64 (today)", "Q8 i8mm wrap32", "Q8 i8mm wrap32 blk64"];
        let mut t: Vec<Vec<f64>> = vec![vec![]; 9];
        for r in 0..rounds { for vi in 0..9 { let v = (vi + r) % 9; let s = Instant::now();
            for _ in 0..reps { for w in 0..nw { let t0 = w * 8; unsafe { match v {
                0 => base1(t0, &q32[0], &mut o1), 1 => scan1::<1>(t0, 8, nb, ar, &q32[0], &mut o1), 2 => scan1::<2>(t0, 8, nb, a64, &q64[0], &mut o1),
                3 => base8(&pd, t0, &mut o8), 4 => scan8::<1, false>(t0, 8, nb, ar, &q32, &k32, &mut o8), 5 => scan8::<2, false>(t0, 8, nb, a64, &q64, &k64, &mut o8),
                6 => base8(&pm, t0, &mut o8), 7 => scan8::<1, true>(t0, 8, nb, ar, &q32, &k32, &mut o8), _ => scan8::<2, true>(t0, 8, nb, a64, &q64, &k64, &mut o8) } } black_box(&o1); black_box(&o8); } }
            t[v].push(s.elapsed().as_nanos() as f64 / (reps * nw * 128) as f64 / if v < 3 { 1.0 } else { 8.0 }); } }
        let m: Vec<f64> = t.into_iter().map(med).collect();
        for v in 0..9 { println!("  {:24} {:6.2} ns/doc/query  {:.2}x", names[v], m[v], m[v / 3 * 3] / m[v]); }
        let mut e: Vec<f64> = vec![]; for i in 0..60 { let s = Instant::now(); black_box(ix.search_i16(&q32[i % 8].i16, 10, ultrafine_vec::INLINE).unwrap()); e.push(s.elapsed().as_nanos() as f64 / n as f64); }
        println!("  engine search_i16 1T     {:6.2} ns/doc", med(e));
    }
}
