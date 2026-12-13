//! D-046 wall-clock prototype: progressive INT8 levels over a PCA rotation, running tau, 1 thread.
//! Usage: d046_proto <prepared dir> [reps]
use memmap2::Mmap;
use std::arch::aarch64::*;
use std::fs::File;
use std::time::Instant;

const K: usize = 10;
const W: usize = 64;
const T: usize = 16;
const EPS: f32 = 2e-5;

fn map(dir: &str, f: &str) -> Mmap {
    unsafe { Mmap::map(&File::open(format!("{dir}/{f}")).unwrap()).unwrap() }
}
fn as_slice<X>(m: &Mmap) -> &[X] {
    unsafe { std::slice::from_raw_parts(m.as_ptr() as *const X, m.len() / size_of::<X>()) }
}

struct Data {
    n: usize,
    d: usize,
    nl: usize,
    rot: Mmap,
    l0c: Mmap,
    l0m: Mmap,
    codes: Mmap,
    meta: Mmap,
    tcodes: Mmap,
    tmeta: Mmap,
    vlev: usize,
    pf_dist: usize,
    pf_levels: usize,
}

struct QPrep {
    quads: Vec<i32>, // d/4 packed i8 quads
    qi8: Vec<i8>,
    a: Vec<f32>,  // per block: sum of dequantized q
    b: Vec<f32>,  // per block: q scale
    c: Vec<f32>,  // per block: 128 * sum(qi8)
    qh: Vec<f32>, // per level end e: |qhat_<e|
    qr: Vec<f32>, // |q - qhat|_<e
    qs: Vec<f32>, // |q_>=e|
}

fn prep(q: &[f32], nl: usize) -> QPrep {
    let d = q.len();
    let nb = d / 32;
    let mut qi8 = vec![0i8; d];
    let (mut a, mut b, mut c) = (vec![0f32; nb], vec![0f32; nb], vec![0f32; nb]);
    let mut h2 = vec![0f64; d];
    let mut r2 = vec![0f64; d];
    for blk in 0..nb {
        let x = &q[blk * 32..blk * 32 + 32];
        let mx = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        let mut isum = 0i32;
        for j in 0..32 {
            let v = (x[j] / s).round().clamp(-127.0, 127.0) as i8;
            qi8[blk * 32 + j] = v;
            isum += v as i32;
            let hv = v as f64 * s as f64;
            h2[blk * 32 + j] = hv * hv;
            r2[blk * 32 + j] = (x[j] as f64 - hv).powi(2);
        }
        a[blk] = isum as f32 * s;
        b[blk] = s;
        c[blk] = 128.0 * isum as f32;
    }
    let tot: f64 = q.iter().map(|v| (*v as f64).powi(2)).sum();
    let (mut qh, mut qr, mut qs) = (vec![0f32; nl], vec![0f32; nl], vec![0f32; nl]);
    let (mut sh, mut sr, mut sq) = (0f64, 0f64, 0f64);
    for i in 0..d {
        sh += h2[i];
        sr += r2[i];
        sq += (q[i] as f64).powi(2);
        if (i + 1) % W == 0 {
            let l = i / W;
            qh[l] = sh.sqrt() as f32;
            qr[l] = sr.sqrt() as f32;
            qs[l] = (tot - sq).max(0.0).sqrt() as f32;
        }
    }
    let quads = qi8.chunks(4).map(|ch| i32::from_le_bytes([ch[0] as u8, ch[1] as u8, ch[2] as u8, ch[3] as u8])).collect();
    QPrep { quads, qi8, a, b, c, qh, qr, qs }
}

#[derive(Default)]
struct Stats {
    l0_alive: usize,
    level_reads: usize,
    cands: usize,
    rescored: usize,
}

#[inline(always)]
fn rad(qp: &QPrep, l: usize, errpre: f32, suf: f32) -> f32 {
    // |d_<e| <= |d| = 1: drops a sqrt; qr (query rounding residual) is small, so little tightness is lost
    qp.qh[l] * errpre + qp.qs[l] * suf + (qp.qr[l] + EPS)
}

struct TopK {
    v: [f32; K],
    filled: usize,
    min_i: usize,
}
impl TopK {
    fn new() -> Self {
        TopK { v: [f32::NEG_INFINITY; K], filled: 0, min_i: 0 }
    }
    #[inline]
    fn tau(&self) -> f32 {
        if self.filled < K { f32::NEG_INFINITY } else { self.v[self.min_i] }
    }
    #[inline]
    fn push(&mut self, x: f32) {
        if self.filled < K {
            self.v[self.filled] = x;
            self.filled += 1;
        } else if x > self.v[self.min_i] {
            self.v[self.min_i] = x;
        } else {
            return;
        }
        if self.filled == K {
            let mut mi = 0;
            for i in 1..K {
                if self.v[i] < self.v[mi] {
                    mi = i;
                }
            }
            self.min_i = mi;
        }
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn dot64(c: *const i8, q: *const i8) -> (i32, i32) {
    unsafe {
        let z = vdupq_n_s32(0);
        let a = vdotq_s32(vdotq_s32(z, vld1q_s8(c), vld1q_s8(q)), vld1q_s8(c.add(16)), vld1q_s8(q.add(16)));
        let b = vdotq_s32(vdotq_s32(z, vld1q_s8(c.add(32)), vld1q_s8(q.add(32))), vld1q_s8(c.add(48)), vld1q_s8(q.add(48)));
        (vaddvq_s32(a), vaddvq_s32(b))
    }
}

/// Level 0 for one 16-doc tile: raw block dots [block][doc].
#[target_feature(enable = "dotprod")]
unsafe fn tile_l0(c: *const i8, quads: &[i32]) -> [[i32; T]; 2] {
    unsafe {
        let mut out = [[0i32; T]; 2];
        for b in 0..2 {
            let mut acc = [vdupq_n_s32(0); 4];
            for g in 0..8 {
                let qv = vreinterpretq_s8_s32(vdupq_n_s32(quads[b * 8 + g]));
                let p = c.add((b * 8 + g) * 64);
                for s in 0..4 {
                    acc[s] = vdotq_s32(acc[s], vld1q_s8(p.add(s * 16)), qv);
                }
            }
            for s in 0..4 {
                vst1q_s32(out[b].as_mut_ptr().add(s * 4), acc[s]);
            }
        }
        out
    }
}

/// One level of one 16-doc tile, fused: SDOT, f32 estimate, radius, alive mask. Returns any-alive.
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn tile_level(
    c: *const i8,
    quads: &[i32],
    m: *const f32,
    k: &[f32; 8],
    tau: f32,
    est: &mut [float32x4_t; 4],
    rad: &mut [float32x4_t; 4],
    alive: &mut [uint32x4_t; 4],
) -> bool {
    unsafe {
        let mut acc = [[vdupq_n_s32(0); 4]; 2];
        for b in 0..2 {
            for g in 0..8 {
                let qv = vreinterpretq_s8_s32(vdupq_n_s32(*quads.get_unchecked(b * 8 + g)));
                let p = c.add((b * 8 + g) * 64);
                for s in 0..4 {
                    acc[b][s] = vdotq_s32(acc[b][s], vld1q_s8(p.add(s * 16)), qv);
                }
            }
        }
        // k = [a0, b0, b0*c0, a1, b1, b1*c1, qh, qs]; k-th entry of rad constant passed in rad0 below
        let tv = vdupq_n_f32(tau);
        let mut any = vdupq_n_u32(0);
        for s in 0..4 {
            let lo0 = vld1q_f32(m.add(s * 4));
            let lo1 = vld1q_f32(m.add(T + s * 4));
            let st0 = vld1q_f32(m.add(2 * T + s * 4));
            let st1 = vld1q_f32(m.add(3 * T + s * 4));
            let ep = vld1q_f32(m.add(4 * T + s * 4));
            let sf = vld1q_f32(m.add(5 * T + s * 4));
            let r0 = vfmaq_n_f32(vdupq_n_f32(k[2]), vcvtq_f32_s32(acc[0][s]), k[1]);
            let r1 = vfmaq_n_f32(vdupq_n_f32(k[5]), vcvtq_f32_s32(acc[1][s]), k[4]);
            let mut e = vfmaq_n_f32(est[s], lo0, k[0]);
            e = vfmaq_f32(e, st0, r0);
            e = vfmaq_n_f32(e, lo1, k[3]);
            e = vfmaq_f32(e, st1, r1);
            est[s] = e;
            let r = vfmaq_n_f32(vfmaq_n_f32(rad[s], ep, k[6]), sf, k[7]);
            rad[s] = r;
            alive[s] = vandq_u32(alive[s], vcgeq_f32(vaddq_f32(e, r), tv));
            any = vorrq_u32(any, alive[s]);
        }
        vmaxvq_u32(any) != 0
    }
}

/// Rescoring dot: 8 NEON f32 accumulators (each sums d/32 products), combined in f64.
fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); 8];
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        for i in (0..a.len()).step_by(32) {
            for j in 0..8 {
                acc[j] = vfmaq_f32(acc[j], vld1q_f32(pa.add(i + 4 * j)), vld1q_f32(pb.add(i + 4 * j)));
            }
        }
        let mut s = 0f64;
        for v in acc {
            s += vgetq_lane_f32(v, 0) as f64 + vgetq_lane_f32(v, 1) as f64 + vgetq_lane_f32(v, 2) as f64 + vgetq_lane_f32(v, 3) as f64;
        }
        s
    }
}

#[inline(always)]
fn prefetch(p: *const u8) {
    unsafe { std::arch::asm!("prfm pldl2keep, [{x}]", x = in(reg) p, options(nostack, readonly, preserves_flags)) };
}

fn search(dt: &Data, q: &[f32], st: &mut Stats) -> Vec<u32> {
    let (n, d, nl) = (dt.n, dt.d, dt.nl);
    let qp = prep(q, nl);
    let codes: &[i8] = as_slice(&dt.codes);
    let meta: &[f32] = as_slice(&dt.meta);
    let mut top = TopK::new();
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(4096);
    let nt = n.div_ceil(T);
    let tc: &[i8] = as_slice(&dt.tcodes);
    let tm: &[f32] = as_slice(&dt.tmeta);
    let vl = dt.vlev;
    for t in 0..nt {
        let take = (n - t * T).min(T);
        let pf = t + dt.pf_dist;
        if pf < nt {
            for l in 0..vl.min(dt.pf_levels) {
                let cp = unsafe { tc.as_ptr().add((l * nt + pf) * 1024) } as *const u8;
                for o in (0..1024).step_by(128) {
                    prefetch(unsafe { cp.add(o) });
                }
                let mp = unsafe { tm.as_ptr().add((l * nt + pf) * 6 * T) } as *const u8;
                for o in (0..384).step_by(128) {
                    prefetch(unsafe { mp.add(o) });
                }
            }
        }
        let mut ev = [unsafe { vdupq_n_f32(0.0) }; 4];
        let mut rv = [unsafe { vdupq_n_f32(0.0) }; 4];
        let mut av = [unsafe { vdupq_n_u32(u32::MAX) }; 4];
        if take < T {
            let mut lanes = [0u32; T];
            for j in 0..take {
                lanes[j] = u32::MAX;
            }
            for s in 0..4 {
                av[s] = unsafe { vld1q_u32(lanes.as_ptr().add(s * 4)) };
            }
        }
        let mut lv = 0;
        for l in 0..vl {
            let b0 = 2 * l;
            let kk = [qp.a[b0], qp.b[b0], qp.b[b0] * qp.c[b0], qp.a[b0 + 1], qp.b[b0 + 1], qp.b[b0 + 1] * qp.c[b0 + 1], qp.qh[l], qp.qs[l]];
            // radius resets per level: it is recomputed from the level's own norms
            let r0 = qp.qr[l] + EPS;
            for s in 0..4 {
                rv[s] = unsafe { vdupq_n_f32(r0) };
            }
            let any = unsafe {
                tile_level(tc.as_ptr().add((l * nt + t) * 1024), &qp.quads[l * 16..l * 16 + 16], tm.as_ptr().add((l * nt + t) * 6 * T), &kk, top.tau(), &mut ev, &mut rv, &mut av)
            };
            st.level_reads += T;
            lv = l;
            if !any {
                break;
            }
        }
        let _ = lv;
        let mut est = [0f32; T];
        let mut r = [0f32; T];
        let mut am = [0u32; T];
        for s in 0..4 {
            unsafe {
                vst1q_f32(est.as_mut_ptr().add(s * 4), ev[s]);
                vst1q_f32(r.as_mut_ptr().add(s * 4), rv[s]);
                vst1q_u32(am.as_mut_ptr().add(s * 4), av[s]);
            }
        }
        let alive: [bool; T] = std::array::from_fn(|j| am[j] != 0);
        for j in 0..take {
            if !alive[j] {
                continue;
            }
            st.l0_alive += 1;
            let doc = t * T + j;
            let mut e = est[j];
            let mut rr = r[j];
            let mut ok = true;
            for l in vl..nl {
                st.level_reads += 1;
                let base = (l - 1) * n + doc;
                let (d0, d1) = unsafe { dot64(codes.as_ptr().add(base * W), qp.qi8.as_ptr().add(l * W)) };
                let mm = &meta[base * 6..base * 6 + 6];
                let b0 = 2 * l;
                e += mm[0] * qp.a[b0] + mm[2] * qp.b[b0] * (d0 as f32 + qp.c[b0])
                    + mm[1] * qp.a[b0 + 1] + mm[3] * qp.b[b0 + 1] * (d1 as f32 + qp.c[b0 + 1]);
                rr = rad(&qp, l, mm[4], mm[5]);
                if e + rr < top.tau() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            cands.push((doc as u32, e + rr));
            top.push(e - rr);
        }
    }
    let tau = top.tau();
    let rot: &[f32] = as_slice(&dt.rot);
    let mut scored: Vec<(f64, u32)> = Vec::new();
    st.cands += cands.len();
    for &(doc, ub) in &cands {
        if ub < tau {
            continue;
        }
        st.rescored += 1;
        let row = &rot[doc as usize * d..doc as usize * d + d];
        scored.push((dot_f32(row, q), doc));
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    scored.truncate(K);
    scored.into_iter().map(|x| x.1).collect()
}

/// Floor: every level of every tile through SDOT, no bounds, no epilogue (bandwidth + SDOT only).
fn floor_scan(dt: &Data, q: &[f32]) -> i32 {
    let qp = prep(q, dt.nl);
    let tc: &[i8] = as_slice(&dt.tcodes);
    let nt = dt.n.div_ceil(T);
    let mut sink = vdupq_n_s32_safe();
    for l in 0..dt.nl {
        for t in 0..nt {
            let raw = unsafe { tile_l0(tc.as_ptr().add((l * nt + t) * 1024), &qp.quads[l * 16..l * 16 + 16]) };
            sink ^= raw[0][t & 15] ^ raw[1][(t + 3) & 15];
        }
    }
    sink
}
fn vdupq_n_s32_safe() -> i32 { 0 }

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = &args[1];
    let reps: usize = args.get(2).map_or(3, |s| s.parse().unwrap());
    let info = std::fs::read_to_string(format!("{dir}/info.txt")).unwrap();
    let v: Vec<usize> = info.split_whitespace().map(|s| s.parse().unwrap()).collect();
    let (n, d, nq, nl) = (v[0], v[1], v[2], v[3]);
    let dt = Data { n, d, nl, rot: map(dir, "rot.bin"), l0c: map(dir, "l0codes.bin"), l0m: map(dir, "l0meta.bin"), codes: map(dir, "codes.bin"), meta: map(dir, "meta.bin"), tcodes: map(dir, "tcodes.bin"), tmeta: map(dir, "tmeta.bin"), vlev: args.get(3).map_or(1, |s| s.parse::<usize>().unwrap().min(nl)), pf_dist: std::env::var("PF_DIST").map_or(8, |s| s.parse().unwrap()), pf_levels: std::env::var("PF_LEVELS").map_or(4, |s| s.parse().unwrap()) };
    let qm = map(dir, "q.bin");
    let qs: &[f32] = as_slice(&qm);
    let gm = map(dir, "gt.bin");
    let gt: &[u32] = as_slice(&gm);
    let rot: &[f32] = as_slice(&dt.rot);
    if args.get(4).is_some_and(|a| a == "floor") {
        let mut xs = Vec::new();
        let mut sink = 0;
        for qi in 0..nq.min(50) {
            let t0 = Instant::now();
            sink ^= floor_scan(&dt, &qs[qi * d..(qi + 1) * d]);
            xs.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("floor (all levels, SDOT only, {:.0} MB codes): p50 {:.3} ms sink {sink}", (dt.nl * n) as f64 * 64.0 / 1e6, xs[xs.len() / 2]);
        return;
    }
    // warm the page cache / TLB
    let mut st = Stats::default();
    for qi in 0..nq.min(5) {
        search(&dt, &qs[qi * d..(qi + 1) * d], &mut st);
    }
    let mut times = Vec::new();
    let mut st = Stats::default();
    let (mut exact_ok, mut tie_ok, mut bad) = (0, 0, 0);
    for rep in 0..reps {
        for qi in 0..nq {
            let q = &qs[qi * d..(qi + 1) * d];
            let t0 = Instant::now();
            let ids = search(&dt, q, &mut st);
            times.push(t0.elapsed().as_secs_f64() * 1e3);
            if rep == 0 {
                let g = &gt[qi * K..(qi + 1) * K];
                let mut a = ids.clone();
                let mut b = g.to_vec();
                a.sort();
                b.sort();
                if a == b {
                    exact_ok += 1;
                } else {
                    // tie check: the k-th exact score must match within 1e-6
                    let sc = |doc: u32| -> f64 { rot[doc as usize * d..doc as usize * d + d].iter().zip(q).map(|(x, y)| *x as f64 * *y as f64).sum() };
                    let mut sa: Vec<f64> = ids.iter().map(|&x| sc(x)).collect();
                    let mut sb: Vec<f64> = g.iter().map(|&x| sc(x)).collect();
                    sa.sort_by(|x, y| y.partial_cmp(x).unwrap());
                    sb.sort_by(|x, y| y.partial_cmp(x).unwrap());
                    if sa.iter().zip(&sb).all(|(x, y)| (x - y).abs() < 1e-6) {
                        tie_ok += 1;
                    } else {
                        bad += 1;
                        eprintln!("q{qi}: mismatch ours {sa:?} gt {sb:?}");
                    }
                }
            }
        }
    }
    let mut s = times.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let nrun = (nq * reps) as f64;
    let bpd = 88.0 * st.level_reads as f64 / nrun / n as f64;
    println!(
        "{dir} V={}: n={n} d={d} levels={nl} | 1T mean {:.3} p50 {:.3} p99 {:.3} ms | exact {exact_ok}/{nq} ties {tie_ok} BAD {bad} | past-vertical {:.0} cands {:.0} rescored {:.0} | B/doc read {:.1} (f32 meta)",
        dt.vlev,
        times.iter().sum::<f64>() / nrun,
        s[s.len() / 2],
        s[s.len() * 99 / 100],
        st.l0_alive as f64 / nrun,
        st.cands as f64 / nrun,
        st.rescored as f64 / nrun,
        bpd
    );
}
