//! PROTOTYPE (roadmap step 9 engine gate; branch `v0.4-int4-proto`; not part of the on-disk
//! format). A first pass over a rank-16 integer projection plus a certified INT4 residual,
//! then an exact INT16 second pass over the same `exact_i16.bin` rows the INT8 engine uses.
//!
//! All integer, two-sided, exact. With `B` (16 x d, integer), `M = B Bᵀ`, `c = round(tr M / 16)`:
//!
//! - doc: `u_d = B d` (i32), `e_d = c d − Bᵀ u_d`, `e_d' = round(e_d / c)`, INT4 block-32
//!   `dq = zp + code · step` of `e_d'`, `R = e_d − c dq`; store codes, zp, step, `u_d`,
//!   `⌈‖R‖⌉`, `⌈‖dq‖⌉`.
//! - query: `u_q = B q`, `e_q = c q − Bᵀ u_q`, `e_q' = round(e_q / c)`, `σ = e_q − c e_q'`,
//!   `w = 2c u_q − M u_q`.
//! - identity: `c² (q·d) = w·u_d + c² e_q'·dq + c σ·dq + e_q·R`, so
//!   `est = w·u_d + c² e_q'·dq` and `|c² q·d − est| ≤ ‖e_q‖ ‖R‖ + c ‖σ‖ ‖dq‖`.
//! - the kernel uses `e_q' = s_b qh + rq` per 32-dim block (`qh` i8, like the INT8 engine's
//!   query): `est = w·u_d + c² Σ_b s_b qh·dq`, radius `+ c² ‖rq‖ ‖dq‖` (still exact top-k).
//!
//! The i64 accumulations cannot wrap: `open` proves `|w·u_d| + c² |e_q'·dq| < 2^63` (for
//! every prefix too) for all inputs of norm `≤ x_max`, from the integer Gershgorin interval
//! of `M` (`overflow_bound`). Queries above `x_max` are rejected.
//!
//! INT4 packing is ggml-`Q4_1`-style split nibbles per 32-dim block: byte `j` holds dim `j`
//! in its low nibble and dim `j + 16` in its high nibble, so NEON unpacks a block with one
//! `AND` and one `SHR` (no shuffles), then two `sdot`s against `qh`.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::Mmap;
use rayon::prelude::*;

use crate::engine::{quantize_f32_to_i16_padded, ExactStore, PassTimings, S_REF};
use crate::error::{Result, UltrafineError};

/// Projection rank.
pub const RANK: usize = 16;
const QB: usize = 32;
const PREFETCH_WINDOW: usize = 256;

fn bad(msg: impl Into<String>) -> UltrafineError {
    UltrafineError::InvalidParameter(msg.into())
}

/// `⌈√n⌉` for `u128`.
pub fn ceilsqrt_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let mut r = (n as f64).sqrt() as u128;
    while r * r > n {
        r -= 1;
    }
    while r * r < n {
        r += 1;
    }
    r
}

fn round_div(x: i64, c: i64) -> i64 {
    (x + c / 2).div_euclid(c)
}

/// Integer Gershgorin overflow certificate: an upper bound on `|w·u_d| + c² |e_q'·dq|` (and on
/// every prefix of both sums, by Cauchy–Schwarz) over all `q`, `d` with `‖·‖ ≤ x_max`.
pub fn overflow_bound(m: &[[i64; RANK]; RANK], c: i64, padded_dim: usize, x_max: u128) -> u128 {
    let mut lam_hi: i128 = 0;
    let mut lam_lo: i128 = i128::MAX;
    for (i, row) in m.iter().enumerate() {
        let off: i128 = row
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, &v)| (v as i128).abs())
            .sum();
        lam_hi = lam_hi.max(row[i] as i128 + off);
        lam_lo = lam_lo.min(row[i] as i128 - off);
    }
    let c = c as i128;
    let x = x_max as i128;
    let s_d = ceilsqrt_u128(padded_dim as u128) as i128;
    let half = (s_d + 1) / 2;
    let bop = ceilsqrt_u128(lam_hi.max(0) as u128) as i128;
    let u2 = bop * x; // ‖B x‖
    let e2 = c.max(lam_hi - c) * x; // ‖(cI − BᵀB) x‖
    let e_over_c = (e2 + c - 1) / c;
    let ep_inf = e_over_c + 1;
    // ‖e'‖ plus the per-block i8 requantization residual ‖rq‖ ≤ √d·s_max/2.
    let s_max = (ep_inf + 126) / 127 + 1;
    let ep2 = e_over_c + half + (s_d * s_max + 1) / 2;
    let step = (2 * ep_inf + 14) / 15 + 1;
    let dq2 = ep2 + (s_d * step + 1) / 2; // ‖dq‖
    let wf = (2 * c - lam_lo).abs().max((2 * c - lam_hi).abs()); // ‖2cI − M‖
    let t1 = wf * u2 * u2;
    let t2 = c * c * ep2 * dq2;
    (t1 + t2) as u128
}

/// Rank-16 integer projection + certified INT4 residual index over an exact `i16` row file.
pub struct LowRankProto {
    logical_dim: usize,
    padded_dim: usize,
    n_blocks: usize,
    n_docs: usize,
    b: Vec<i32>,
    m: [[i64; RANK]; RANK],
    c: i64,
    x_max: u128,
    bound: u128,
    codes: Vec<u8>,
    zps: Vec<i16>,
    steps: Vec<u16>,
    max_step: u16,
    u: Vec<i32>,
    r_l2: Vec<u64>,
    dq_l2: Vec<u64>,
    exact: ExactStore,
}

/// Per-query precomputation.
struct Prepared {
    q_padded: Vec<i16>,
    qh: Vec<i8>,
    q_scales: Vec<i32>,
    q_sums: Vec<i32>,
    use_neon: bool,
    w_hi: [i32; RANK],
    w_lo: [i32; RANK],
    eq_l2: u64,
    c_sigma_l2: u64,
}

struct Scanned {
    top_lb: Vec<i64>,
    cands: Vec<(usize, i64)>,
}

/// Search output of the prototype.
#[derive(Debug, Clone)]
pub struct ProtoResult {
    pub indices: Vec<usize>,
    pub raw_scores_i64: Vec<i64>,
    pub scores: Vec<f32>,
    /// Docs whose upper bound reached the pass-1 threshold (= exact INT16 reads).
    pub survivors: usize,
}

impl LowRankProto {
    /// Build from an exact row file (`n · padded_dim` little-endian `i16`, the INT8 index's
    /// `exact_i16.bin`) and an integer basis `b` (`RANK × padded_dim`, row-major).
    pub fn open(
        exact_path: &Path,
        logical_dim: usize,
        padded_dim: usize,
        b: Vec<i32>,
    ) -> Result<Self> {
        if padded_dim == 0 || !padded_dim.is_multiple_of(QB) || logical_dim > padded_dim {
            return Err(bad(
                "padded_dim must be a positive multiple of 32 and >= logical_dim",
            ));
        }
        if b.len() != RANK * padded_dim {
            return Err(bad(format!("basis must be {RANK} x {padded_dim}")));
        }
        let file = std::fs::File::open(exact_path)?;
        // SAFETY: read-only map of a file this process does not modify.
        let mmap = unsafe { Mmap::map(&file)? };
        let row_bytes = padded_dim * 2;
        if mmap.len() % row_bytes != 0 {
            return Err(bad("exact file length is not a multiple of the row size"));
        }
        let n_docs = mmap.len() / row_bytes;
        let n_blocks = padded_dim / QB;

        let mut m = [[0i64; RANK]; RANK];
        for i in 0..RANK {
            for j in 0..RANK {
                let (ri, rj) = (
                    &b[i * padded_dim..][..padded_dim],
                    &b[j * padded_dim..][..padded_dim],
                );
                m[i][j] = ri.iter().zip(rj).map(|(&x, &y)| x as i64 * y as i64).sum();
            }
        }
        let trace: i64 = (0..RANK).map(|i| m[i][i]).sum();
        let c = (trace + RANK as i64 / 2) / RANK as i64;
        if c <= 0 {
            return Err(bad("basis is zero"));
        }

        let row = |d: usize| -> Vec<i64> {
            mmap[d * row_bytes..(d + 1) * row_bytes]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|ch| i16::from_le_bytes(*ch) as i64)
                .collect()
        };
        let norm2 = |x: &[i64]| -> u128 { x.iter().map(|&v| (v * v) as u128).sum() };
        let doc_max = (0..n_docs)
            .into_par_iter()
            .map(|d| norm2(&row(d)))
            .max()
            .unwrap_or(0);
        let unit = S_REF as u128 + (ceilsqrt_u128(padded_dim as u128)).div_ceil(2);
        let x_max = unit.max(ceilsqrt_u128(doc_max));
        let bound = overflow_bound(&m, c, padded_dim, x_max);
        if bound >= 1u128 << 63 {
            return Err(bad(format!(
                "overflow certificate fails: bound 2^{:.2} >= 2^63; use a smaller scale S",
                (bound as f64).log2()
            )));
        }

        struct DocOut {
            codes: Vec<u8>,
            zps: Vec<i16>,
            steps: Vec<u16>,
            u: [i32; RANK],
            r_l2: u64,
            dq_l2: u64,
        }
        let build_doc = |d: usize| -> Result<DocOut> {
            let x = row(d);
            let mut u = [0i64; RANK];
            for (j, uj) in u.iter_mut().enumerate() {
                *uj = b[j * padded_dim..][..padded_dim]
                    .iter()
                    .zip(&x)
                    .map(|(&bv, &xv)| bv as i64 * xv)
                    .sum();
            }
            let mut e = vec![0i64; padded_dim];
            for (i, ei) in e.iter_mut().enumerate() {
                let bt_u: i64 = (0..RANK).map(|j| b[j * padded_dim + i] as i64 * u[j]).sum();
                *ei = c * x[i] - bt_u;
            }
            let ep: Vec<i64> = e.iter().map(|&v| round_div(v, c)).collect();
            let mut out = DocOut {
                codes: vec![0u8; n_blocks * 16],
                zps: vec![0i16; n_blocks],
                steps: vec![0u16; n_blocks],
                u: [0; RANK],
                r_l2: 0,
                dq_l2: 0,
            };
            for j in 0..RANK {
                out.u[j] = i32::try_from(u[j]).map_err(|_| bad("u_d does not fit i32"))?;
            }
            let (mut r2, mut dq2) = (0u128, 0u128);
            for blk in 0..n_blocks {
                let xs = &ep[blk * QB..][..QB];
                let lo = *xs.iter().min().unwrap();
                let hi = *xs.iter().max().unwrap();
                let step = ((hi - lo + 14) / 15).max(1);
                out.zps[blk] = i16::try_from(lo).map_err(|_| bad("zero-point does not fit i16"))?;
                out.steps[blk] = u16::try_from(step).map_err(|_| bad("step does not fit u16"))?;
                let mut code = [0u8; QB];
                for (t, &v) in xs.iter().enumerate() {
                    let cd = ((2 * (v - lo) + step).div_euclid(2 * step)).clamp(0, 15);
                    code[t] = cd as u8;
                    let dq = lo + cd * step;
                    let r = e[blk * QB + t] - c * dq;
                    r2 += (r as i128 * r as i128) as u128;
                    dq2 += (dq * dq) as u128;
                }
                for t in 0..16 {
                    out.codes[blk * 16 + t] = code[t] | (code[t + 16] << 4);
                }
            }
            out.r_l2 = u64::try_from(ceilsqrt_u128(r2)).map_err(|_| bad("‖R‖ overflow"))?;
            out.dq_l2 = u64::try_from(ceilsqrt_u128(dq2)).map_err(|_| bad("‖dq‖ overflow"))?;
            Ok(out)
        };
        let docs: Vec<DocOut> = (0..n_docs)
            .into_par_iter()
            .map(build_doc)
            .collect::<Result<_>>()?;

        let mut idx = Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs,
            b,
            m,
            c,
            x_max,
            bound,
            codes: Vec::with_capacity(n_docs * n_blocks * 16),
            zps: Vec::with_capacity(n_docs * n_blocks),
            steps: Vec::with_capacity(n_docs * n_blocks),
            max_step: 0,
            u: Vec::with_capacity(n_docs * RANK),
            r_l2: Vec::with_capacity(n_docs),
            dq_l2: Vec::with_capacity(n_docs),
            exact: ExactStore::Mmap {
                mmap,
                path: PathBuf::from(exact_path),
            },
        };
        for d in docs {
            idx.codes.extend_from_slice(&d.codes);
            idx.zps.extend_from_slice(&d.zps);
            idx.steps.extend_from_slice(&d.steps);
            idx.max_step = idx.max_step.max(d.steps.iter().copied().max().unwrap_or(0));
            idx.u.extend_from_slice(&d.u);
            idx.r_l2.push(d.r_l2);
            idx.dq_l2.push(d.dq_l2);
        }
        Ok(idx)
    }

    pub fn len(&self) -> usize {
        self.n_docs
    }

    pub fn is_empty(&self) -> bool {
        self.n_docs == 0
    }

    pub fn c(&self) -> i64 {
        self.c
    }

    /// `log2` of the certified i64 accumulation bound (must be `< 63`).
    pub fn bound_log2(&self) -> f64 {
        (self.bound as f64).log2()
    }

    /// RAM-resident first-pass bytes per document.
    pub fn bytes_per_doc(&self) -> usize {
        self.n_blocks * 16 + self.n_blocks * 4 + RANK * 4 + 16
    }

    pub fn ram_bytes(&self) -> usize {
        self.n_docs * self.bytes_per_doc()
    }

    fn prepare(&self, query: &[f32]) -> Result<Prepared> {
        if query.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: query.len(),
            });
        }
        let pd = self.padded_dim;
        let mut q_padded = vec![0i16; pd];
        quantize_f32_to_i16_padded(query, &mut q_padded)?;
        let q: Vec<i64> = q_padded.iter().map(|&v| v as i64).collect();
        let qn2: u128 = q.iter().map(|&v| (v * v) as u128).sum();
        if ceilsqrt_u128(qn2) > self.x_max {
            return Err(bad("query norm exceeds the certified x_max"));
        }
        let c = self.c;
        let mut uq = [0i64; RANK];
        for (j, uj) in uq.iter_mut().enumerate() {
            *uj = self.b[j * pd..][..pd]
                .iter()
                .zip(&q)
                .map(|(&bv, &xv)| bv as i64 * xv)
                .sum();
        }
        let mut w = [0i64; RANK];
        for j in 0..RANK {
            let mu: i128 = (0..RANK)
                .map(|l| self.m[j][l] as i128 * uq[l] as i128)
                .sum();
            w[j] = i64::try_from(2 * c as i128 * uq[j] as i128 - mu)
                .map_err(|_| bad("w does not fit i64"))?;
        }
        let mut eqp = vec![0i32; pd];
        let (mut eq2, mut sig2) = (0u128, 0u128);
        for i in 0..pd {
            let bt_u: i64 = (0..RANK).map(|j| self.b[j * pd + i] as i64 * uq[j]).sum();
            let e = c * q[i] - bt_u;
            let ep = round_div(e, c);
            let s = e - c * ep;
            eq2 += (e as i128 * e as i128) as u128;
            sig2 += (s as i128 * s as i128) as u128;
            eqp[i] = i32::try_from(ep).map_err(|_| bad("e_q' does not fit i32"))?;
        }
        let mut qh = vec![0i8; pd];
        let mut q_scales = vec![1i32; self.n_blocks];
        let mut q_sums = vec![0i32; self.n_blocks];
        let mut rq2 = 0u128;
        for blk in 0..self.n_blocks {
            let xs = &eqp[blk * QB..][..QB];
            let mx = xs.iter().map(|v| v.unsigned_abs()).max().unwrap() as i32;
            let sb = ((mx + 126) / 127).max(1);
            q_scales[blk] = sb;
            let mut qs = 0i32;
            for (t, &v) in xs.iter().enumerate() {
                let h = (2 * v + sb).div_euclid(2 * sb).clamp(-127, 127);
                qh[blk * QB + t] = h as i8;
                qs += h;
                let r = (v - sb * h) as i128;
                rq2 += (r * r) as u128;
            }
            q_sums[blk] = sb * qs;
        }
        // w = w_hi·2^24 + w_lo with w_lo ∈ [0, 2^24): both i32 (|w| < 2^55 checked), so w·u_d
        // is two i32×i32→i64 dot products (vectorizable widening multiplies).
        let mut w_hi = [0i32; RANK];
        let mut w_lo = [0i32; RANK];
        for j in 0..RANK {
            let lo = w[j].rem_euclid(1 << 24);
            w_lo[j] = lo as i32;
            w_hi[j] = i32::try_from((w[j] - lo) >> 24).map_err(|_| bad("w exceeds 2^55"))?;
        }
        #[cfg(target_arch = "aarch64")]
        let use_neon = std::arch::is_aarch64_feature_detected!("dotprod")
            && (self.max_step as i64) * (*q_scales.iter().max().unwrap() as i64) <= i32::MAX as i64;
        #[cfg(not(target_arch = "aarch64"))]
        let use_neon = false;
        Ok(Prepared {
            q_padded,
            qh,
            q_scales,
            q_sums,
            use_neon,
            w_hi,
            w_lo,
            eq_l2: u64::try_from(ceilsqrt_u128(eq2)).unwrap_or(u64::MAX),
            // Both query-side residuals multiply ‖dq‖: c‖σ‖ + c²‖rq‖.
            c_sigma_l2: u64::try_from(
                c as u128 * ceilsqrt_u128(sig2) + (c * c) as u128 * ceilsqrt_u128(rq2),
            )
            .unwrap_or(u64::MAX),
        })
    }

    /// `Σ_b (zp_b q_sum_b + step_b Σ_j e_q'_j code_j)` = `e_q'·dq` for doc `d` (exact).
    #[inline]
    fn residual_dot(&self, p: &Prepared, d: usize) -> i64 {
        let nb = self.n_blocks;
        let codes = &self.codes[d * nb * 16..][..nb * 16];
        let zps = &self.zps[d * nb..][..nb];
        let steps = &self.steps[d * nb..][..nb];
        let zp_part: i64 = zps
            .iter()
            .zip(&p.q_sums)
            .map(|(&z, &s)| z as i64 * s as i64)
            .sum();
        #[cfg(target_arch = "aarch64")]
        if p.use_neon {
            // SAFETY: dotprod detected; slice lengths are nb·16 codes and nb·32 digits.
            return zp_part + unsafe { step_dot_neon(codes, steps, &p.qh, &p.q_scales) };
        }
        zp_part + step_dot_scalar(codes, steps, &p.qh, &p.q_scales)
    }

    /// `est` for docs `start..start + out.len()` (NEON batch kernel when available).
    fn est_batch(&self, p: &Prepared, start: usize, out: &mut [i64]) {
        #[cfg(target_arch = "aarch64")]
        if p.use_neon {
            // SAFETY: dotprod detected; all slices are sized by n_blocks / RANK per doc.
            unsafe { est_batch_neon(self, p, start, out) };
            return;
        }
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.score(p, start + i).0;
        }
    }

    #[inline]
    fn rad(&self, p: &Prepared, d: usize) -> i64 {
        let rad = p
            .eq_l2
            .saturating_mul(self.r_l2[d])
            .saturating_add(p.c_sigma_l2.saturating_mul(self.dq_l2[d]));
        i64::try_from(rad).unwrap_or(i64::MAX)
    }

    #[inline]
    fn score(&self, p: &Prepared, d: usize) -> (i64, i64) {
        let ud = &self.u[d * RANK..][..RANK];
        let hi: i64 = p
            .w_hi
            .iter()
            .zip(ud)
            .map(|(&w, &u)| w as i64 * u as i64)
            .sum();
        let lo: i64 = p
            .w_lo
            .iter()
            .zip(ud)
            .map(|(&w, &u)| w as i64 * u as i64)
            .sum();
        let wu = (hi << 24) + lo;
        let c2 = self.c * self.c;
        let est = wu + c2 * self.residual_dot(p, d);
        (est, self.rad(p, d))
    }

    fn scan(&self, p: &Prepared, start: usize, end: usize, k: usize) -> Scanned {
        const BATCH: usize = 64;
        let mut heap: BinaryHeap<Reverse<i64>> = BinaryHeap::with_capacity(k + 1);
        let mut tau = i64::MIN;
        let mut cands = Vec::new();
        let mut est = [0i64; BATCH];
        let mut pos = start;
        while pos < end {
            let cnt = (end - pos).min(BATCH);
            self.est_batch(p, pos, &mut est[..cnt]);
            for (i, &e) in est[..cnt].iter().enumerate() {
                let d = pos + i;
                let rad = self.rad(p, d);
                let lb = e.saturating_sub(rad);
                let ub = e.saturating_add(rad);
                if ub >= tau {
                    cands.push((d, ub));
                }
                if heap.len() < k {
                    heap.push(Reverse(lb));
                    if heap.len() == k {
                        tau = heap.peek().unwrap().0;
                    }
                } else if lb > tau {
                    heap.pop();
                    heap.push(Reverse(lb));
                    tau = heap.peek().unwrap().0;
                }
            }
            pos += cnt;
        }
        Scanned {
            top_lb: heap.into_iter().map(|r| r.0).collect(),
            cands,
        }
    }

    /// Certified exact top-`k` (ties by ascending doc index) with per-pass wall times.
    pub fn search_timed(
        &self,
        query: &[f32],
        k: usize,
        parallel: bool,
    ) -> Result<(ProtoResult, PassTimings)> {
        let t0 = Instant::now();
        let mut t = PassTimings::default();
        let p = self.prepare(query)?;
        let t1 = Instant::now();
        t.prepare_ns = (t1 - t0).as_nanos() as u64;
        let k = k.min(self.n_docs);
        if k == 0 {
            t.total_ns = t0.elapsed().as_nanos() as u64;
            let empty = ProtoResult {
                indices: vec![],
                raw_scores_i64: vec![],
                scores: vec![],
                survivors: 0,
            };
            return Ok((empty, t));
        }
        let parts: Vec<Scanned> = if parallel && self.n_docs >= 8192 {
            let threads = rayon::current_num_threads().max(1);
            let chunk = (self.n_docs / (threads * 4)).clamp(1024, 16384);
            let n_chunks = self.n_docs.div_ceil(chunk);
            (0..n_chunks)
                .into_par_iter()
                .map(|ci| self.scan(&p, ci * chunk, ((ci + 1) * chunk).min(self.n_docs), k))
                .collect()
        } else {
            vec![self.scan(&p, 0, self.n_docs, k)]
        };
        let mut lbs: Vec<i64> = parts
            .iter()
            .flat_map(|s| s.top_lb.iter().copied())
            .collect();
        lbs.sort_unstable_by(|a, b| b.cmp(a));
        let tau = lbs[k - 1];
        let mut surv: Vec<usize> = parts
            .iter()
            .flat_map(|s| {
                s.cands
                    .iter()
                    .filter(|&&(_, ub)| ub >= tau)
                    .map(|&(d, _)| d)
            })
            .collect();
        surv.sort_unstable();
        let t2 = Instant::now();
        t.scan_ns = (t2 - t1).as_nanos() as u64;

        let mut scored: Vec<(usize, i64)> = Vec::with_capacity(surv.len());
        let mut hinted = 0usize;
        for (i, &d) in surv.iter().enumerate() {
            if i + PREFETCH_WINDOW / 2 >= hinted && hinted < surv.len() {
                let upto = (i + PREFETCH_WINDOW).min(surv.len());
                self.exact
                    .prefetch_rows(&surv[hinted..upto], self.padded_dim);
                hinted = upto;
            }
            scored.push((d, self.exact.dot_i16(d, self.padded_dim, &p.q_padded)));
        }
        scored.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        t.exact_ns = t2.elapsed().as_nanos() as u64;
        let inv = 1.0f64 / (S_REF as f64 * S_REF as f64);
        let res = ProtoResult {
            indices: scored.iter().map(|s| s.0).collect(),
            raw_scores_i64: scored.iter().map(|s| s.1).collect(),
            scores: scored.iter().map(|s| (s.1 as f64 * inv) as f32).collect(),
            survivors: surv.len(),
        };
        t.total_ns = t0.elapsed().as_nanos() as u64;
        Ok((res, t))
    }

    /// Exact brute-force top-`k` over the row file (test oracle).
    pub fn brute_force(&self, query: &[f32], k: usize) -> Result<Vec<(usize, i64)>> {
        let p = self.prepare(query)?;
        let mut all: Vec<(usize, i64)> = (0..self.n_docs)
            .map(|d| (d, self.exact.dot_i16(d, self.padded_dim, &p.q_padded)))
            .collect();
        all.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(k);
        Ok(all)
    }

    /// `(est, rad)` per doc and the exact `c² q·d` (test hook for the bound).
    pub fn debug_bounds(&self, query: &[f32]) -> Result<Vec<(i64, i64, i128)>> {
        let p = self.prepare(query)?;
        let c2 = (self.c as i128) * (self.c as i128);
        Ok((0..self.n_docs)
            .map(|d| {
                let mut e = [0i64; 1];
                self.est_batch(&p, d, &mut e);
                let (est, rad) = (e[0], self.rad(&p, d));
                assert_eq!(est, self.score(&p, d).0, "batch kernel == scalar");
                let exact = self.exact.dot_i16(d, self.padded_dim, &p.q_padded) as i128 * c2;
                (est, rad, exact)
            })
            .collect())
    }

    /// Scalar and SIMD residual dots agree (test hook).
    pub fn debug_residual_paths(&self, query: &[f32]) -> Result<Vec<(i64, i64)>> {
        let p = self.prepare(query)?;
        let nb = self.n_blocks;
        Ok((0..self.n_docs)
            .map(|d| {
                let codes = &self.codes[d * nb * 16..][..nb * 16];
                let steps = &self.steps[d * nb..][..nb];
                let zps = &self.zps[d * nb..][..nb];
                let zp: i64 = zps
                    .iter()
                    .zip(&p.q_sums)
                    .map(|(&z, &s)| z as i64 * s as i64)
                    .sum();
                (
                    self.residual_dot(&p, d),
                    zp + step_dot_scalar(codes, steps, &p.qh, &p.q_scales),
                )
            })
            .collect())
    }
}

fn step_dot_scalar(codes: &[u8], steps: &[u16], qh: &[i8], q_scales: &[i32]) -> i64 {
    let mut acc = 0i64;
    for (blk, &st) in steps.iter().enumerate() {
        let mut dot = 0i64;
        for t in 0..16 {
            let byte = codes[blk * 16 + t];
            dot += qh[blk * QB + t] as i64 * (byte & 0x0F) as i64;
            dot += qh[blk * QB + t + 16] as i64 * (byte >> 4) as i64;
        }
        acc += (st as i64 * q_scales[blk] as i64) * dot;
    }
    acc
}

/// `Σ_b step_b s_b Σ_j qh_j code_j`: per block one `AND` + one `SHR` unpack, two `sdot`s, and a
/// widening multiply-accumulate by `step_b·s_b` into i64 lanes; four blocks per iteration into
/// independent accumulators.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::incompatible_msrv)]
#[inline]
unsafe fn step_dot_neon(codes: &[u8], steps: &[u16], qh: &[i8], q_scales: &[i32]) -> i64 {
    use core::arch::aarch64::*;
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let (cp, hp) = (codes.as_ptr(), qh.as_ptr());
    #[inline(always)]
    unsafe fn block(
        cp: *const u8,
        hp: *const i8,
        blk: usize,
        mask: uint8x16_t,
        zero: int32x4_t,
    ) -> int32x4_t {
        let raw = vld1q_u8(cp.add(blk * 16));
        let lo = vreinterpretq_s8_u8(vandq_u8(raw, mask));
        let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
        let q = blk * QB;
        vdotq_s32(
            vdotq_s32(zero, lo, vld1q_s8(hp.add(q))),
            hi,
            vld1q_s8(hp.add(q + 16)),
        )
    }
    let mut acc = [vdupq_n_s64(0); 8];
    let nb = steps.len();
    let mut blk = 0;
    while blk + 4 <= nb {
        for g in 0..4 {
            let a = block(cp, hp, blk + g, mask, zero);
            // `prepare` only selects this kernel when max_step · max s_b ≤ i32::MAX.
            let s = (*steps.get_unchecked(blk + g) as i32)
                .wrapping_mul(*q_scales.get_unchecked(blk + g));
            acc[2 * g] = vmlal_n_s32(acc[2 * g], vget_low_s32(a), s);
            acc[2 * g + 1] = vmlal_high_n_s32(acc[2 * g + 1], a, s);
        }
        blk += 4;
    }
    while blk < nb {
        let a = block(cp, hp, blk, mask, zero);
        let s = (*steps.get_unchecked(blk) as i32).wrapping_mul(*q_scales.get_unchecked(blk));
        acc[0] = vmlal_n_s32(acc[0], vget_low_s32(a), s);
        acc[1] = vmlal_high_n_s32(acc[1], a, s);
        blk += 1;
    }
    let s01 = vaddq_s64(vaddq_s64(acc[0], acc[1]), vaddq_s64(acc[2], acc[3]));
    let s23 = vaddq_s64(vaddq_s64(acc[4], acc[5]), vaddq_s64(acc[6], acc[7]));
    vaddvq_s64(vaddq_s64(s01, s23))
}

/// Whole-doc `est = w·u_d + c²·(zp·q_sums + Σ_b step_b s_b qh·code)` for a batch of docs.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::incompatible_msrv)]
unsafe fn est_batch_neon(ix: &LowRankProto, p: &Prepared, start: usize, out: &mut [i64]) {
    use core::arch::aarch64::*;
    let nb = ix.n_blocks;
    let c2 = ix.c * ix.c;
    let wh = [
        vld1q_s32(p.w_hi.as_ptr()),
        vld1q_s32(p.w_hi.as_ptr().add(4)),
        vld1q_s32(p.w_hi.as_ptr().add(8)),
        vld1q_s32(p.w_hi.as_ptr().add(12)),
    ];
    let wl = [
        vld1q_s32(p.w_lo.as_ptr()),
        vld1q_s32(p.w_lo.as_ptr().add(4)),
        vld1q_s32(p.w_lo.as_ptr().add(8)),
        vld1q_s32(p.w_lo.as_ptr().add(12)),
    ];
    let qs = p.q_sums.as_ptr();
    for (i, o) in out.iter_mut().enumerate() {
        let d = start + i;
        let up = ix.u.as_ptr().add(d * RANK);
        let mut ah = vdupq_n_s64(0);
        let mut al = vdupq_n_s64(0);
        for g in 0..4 {
            let u = vld1q_s32(up.add(4 * g));
            ah = vmlal_s32(ah, vget_low_s32(wh[g]), vget_low_s32(u));
            ah = vmlal_high_s32(ah, wh[g], u);
            al = vmlal_s32(al, vget_low_s32(wl[g]), vget_low_s32(u));
            al = vmlal_high_s32(al, wl[g], u);
        }
        let wu = (vaddvq_s64(ah) << 24) + vaddvq_s64(al);

        let zp = ix.zps.as_ptr().add(d * nb);
        let mut az = vdupq_n_s64(0);
        let mut b = 0;
        while b + 8 <= nb {
            let z = vld1q_s16(zp.add(b));
            let (z0, z1) = (vmovl_s16(vget_low_s16(z)), vmovl_high_s16(z));
            let (s0, s1) = (vld1q_s32(qs.add(b)), vld1q_s32(qs.add(b + 4)));
            az = vmlal_s32(az, vget_low_s32(z0), vget_low_s32(s0));
            az = vmlal_high_s32(az, z0, s0);
            az = vmlal_s32(az, vget_low_s32(z1), vget_low_s32(s1));
            az = vmlal_high_s32(az, z1, s1);
            b += 8;
        }
        let mut zp_part = vaddvq_s64(az);
        while b < nb {
            zp_part += *zp.add(b) as i64 * *qs.add(b) as i64;
            b += 1;
        }
        let codes = core::slice::from_raw_parts(ix.codes.as_ptr().add(d * nb * 16), nb * 16);
        let steps = core::slice::from_raw_parts(ix.steps.as_ptr().add(d * nb), nb);
        *o = wu + c2 * (zp_part + step_dot_neon(codes, steps, &p.qh, &p.q_scales));
    }
}
