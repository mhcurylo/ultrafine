//! Prototype: exact INT16 scan of an id list, no Stage 1.

use super::certify::{SearchCertificate, TieOrder};
use super::finish::dot_score;
use super::metric::ScoreMap;
use super::scan::{Seg, single_chunk_size};
use super::{SearchResult, VerifiedIndex};
use crate::threads::Threads;
use rayon::prelude::*;

type Hit = (usize, i64, i128);

impl VerifiedIndex {
    pub(super) fn search_direct<M: ScoreMap, T: TieOrder>(
        q: &[i16],
        seg: &Seg<'_, M>,
        ids: &[usize],
        eff_k: usize,
        threads: Threads,
        tie: &T,
        prefetch: bool,
    ) -> SearchResult {
        let ix = seg.index;
        let map = &seg.maps[0];
        let cmp = |a: &Hit, b: &Hit| b.2.cmp(&a.2).then_with(|| tie.tie_cmp(a.0, b.0));
        let insert = |top: &mut Vec<Hit>, h: Hit| {
            if top.len() == eff_k {
                if cmp(&h, &top[eff_k - 1]).is_ge() {
                    return;
                }
                top.pop();
            }
            let at = top.partition_point(|x| cmp(x, &h).is_lt());
            top.insert(at, h);
        };
        let scan = |top: &mut Vec<Hit>, lo: usize, hi: usize| {
            for p in lo..hi {
                if prefetch && p + 2 < hi {
                    ix.exact.prefetch_row_l1(ids[p + 2], ix.padded_dim);
                }
                let doc = ids[p];
                let dot = ix.exact.dot_i16(doc, ix.padded_dim, q);
                insert(top, (doc, dot, map.exact(doc, dot)));
            }
        };
        let m = ids.len();
        let new = || Vec::with_capacity(eff_k + 1);
        let top = if let Some(c) = single_chunk_size(std::slice::from_ref(seg), threads, m) {
            (0..m.div_ceil(c))
                .into_par_iter()
                .fold(new, |mut t, ci| {
                    scan(&mut t, ci * c, ((ci + 1) * c).min(m));
                    t
                })
                .reduce(new, |mut a, b| {
                    b.into_iter().for_each(|h| insert(&mut a, h));
                    a
                })
        } else {
            let mut t = new();
            scan(&mut t, 0, m);
            t
        };
        let raw: Vec<i64> = top.iter().map(|h| h.1).collect();
        SearchResult {
            indices: top.iter().map(|h| h.0).collect(),
            scores: raw.iter().map(|&s| dot_score(s)).collect(),
            raw_scores_i64: raw,
            cert: SearchCertificate::empty(eff_k, m),
        }
    }
}

/// Doc-contiguous INT8 copy: `[codes; padded_dim][(zp, step); n_blocks]` per doc, codes shifted as
/// in the tiles.
pub static ROW_MAJOR: std::sync::RwLock<Vec<u8>> = std::sync::RwLock::new(Vec::new());

impl VerifiedIndex {
    pub fn build_row_major(&self) {
        use crate::simd::{TILE_BLOCK_BYTES, TILE_DOCS, tile_code_offset};
        let (nb, pd) = (self.n_blocks, self.padded_dim);
        let stride = pd + nb * 4;
        let mut v: Vec<u8> = super::build::huge_vec(self.n_docs * stride, 0u8);
        v.par_chunks_mut(stride).enumerate().for_each(|(d, row)| {
            let (t, lane) = (d / TILE_DOCS, d % TILE_DOCS);
            for b in 0..nb {
                for g in 0..8 {
                    let o = tile_code_offset(t, nb, b, lane, g);
                    for i in 0..4 {
                        row[b * 32 + g * 4 + i] = self.tile_codes[o + i] as u8;
                    }
                }
                let mo = (t * nb + b) * TILE_DOCS + lane;
                row[pd + b * 4..pd + b * 4 + 2].copy_from_slice(&self.tile_zps[mo].to_le_bytes());
                row[pd + b * 4 + 2..pd + b * 4 + 4]
                    .copy_from_slice(&self.tile_steps[mo].to_le_bytes());
            }
        });
        let _ = TILE_BLOCK_BYTES;
        *ROW_MAJOR.write().unwrap() = v;
    }

    pub(super) fn score_row_major(
        &self,
        p: &super::query::PreparedQuery,
        ids: &[usize],
        out: &mut [(i64, u64)],
    ) {
        let rows = ROW_MAJOR.read().unwrap();
        let stride = self.padded_dim + self.n_blocks * 4;
        let line = if cfg!(target_vendor = "apple") { 128 } else { 64 };
        let mut done = 0;
        #[cfg(target_arch = "aarch64")]
        while done + 4 <= ids.len() && ids[done + 3] == ids[done] + 3 {
            let id = ids[done];
            let r = &rows[id * stride..(id + 4) * stride];
            let v = unsafe { row_dot4(self.n_blocks, stride, r, p) };
            for j in 0..4 {
                let e = p.q_res_l2 * u64::from(self.d_hat_l2[id + j])
                    + p.q_l2 * u64::from(self.r_l2[id + j]);
                out[done + j] = (v[j], e);
            }
            done += 4;
        }
        for (i, (&id, o)) in ids[done..].iter().zip(&mut out[done..]).enumerate() {
            let ids = &ids[done..];
            if let Some(&nx) = ids.get(i + 2) {
                for off in (0..stride).step_by(line) {
                    crate::simd::prefetch_read_l1(rows.as_ptr().wrapping_add(nx * stride + off));
                }
            }
            let row = &rows[id * stride..(id + 1) * stride];
            let v = unsafe { row_dot(self.n_blocks, row, p) };
            *o = (
                v,
                p.q_res_l2 * u64::from(self.d_hat_l2[id]) + p.q_l2 * u64::from(self.r_l2[id]),
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn row_dot(nb: usize, row: &[u8], p: &super::query::PreparedQuery) -> i64 {
    use core::arch::aarch64::*;
    unsafe {
        let c = row.as_ptr().cast::<i8>();
        let meta = row.as_ptr().add(nb * 32);
        let q = p.q_i8.as_ptr();
        let (mut s0, mut s1) = (vdupq_n_s64(0), vdupq_n_s64(0));
        let blk = |b: usize| {
            let z = vdupq_n_s32(0);
            let a = vdotq_s32(z, vld1q_s8(c.add(b * 32)), vld1q_s8(q.add(b * 32)));
            vdotq_s32(a, vld1q_s8(c.add(b * 32 + 16)), vld1q_s8(q.add(b * 32 + 16)))
        };
        let mut b = 0;
        while b + 4 <= nb {
            let d = vpaddq_s32(
                vpaddq_s32(blk(b), blk(b + 1)),
                vpaddq_s32(blk(b + 2), blk(b + 3)),
            );
            let d = vmulq_s32(
                vaddq_s32(d, vld1q_s32(p.bias_128.as_ptr().add(b))),
                vld1q_s32(p.q_scales.as_ptr().add(b)),
            );
            let m = vld2_s16(meta.add(b * 4).cast::<i16>());
            let zp = vmovl_s16(m.0);
            let st = vreinterpretq_s32_u32(vmovl_u16(vreinterpret_u16_s16(m.1)));
            let qs = vld1q_s32(p.qhat_sums.as_ptr().add(b));
            s0 = vmlal_s32(s0, vget_low_s32(zp), vget_low_s32(qs));
            s1 = vmlal_high_s32(s1, zp, qs);
            s0 = vmlal_s32(s0, vget_low_s32(st), vget_low_s32(d));
            s1 = vmlal_high_s32(s1, st, d);
            b += 4;
        }
        let mut v = vaddvq_s64(vaddq_s64(s0, s1));
        while b < nb {
            let d = (vaddvq_s32(blk(b)) + p.bias_128[b]) * p.q_scales[b];
            let zp = i16::from_le_bytes([row[nb * 32 + b * 4], row[nb * 32 + b * 4 + 1]]);
            let st = u16::from_le_bytes([row[nb * 32 + b * 4 + 2], row[nb * 32 + b * 4 + 3]]);
            v += i64::from(zp) * i64::from(p.qhat_sums[b]) + i64::from(st) * i64::from(d);
            b += 1;
        }
        v
    }
}
#[cfg(not(target_arch = "aarch64"))]
unsafe fn row_dot(_: usize, _: &[u8], _: &super::query::PreparedQuery) -> i64 {
    unimplemented!()
}

/// Four adjacent docs at once: query vectors are loaded once per 4 blocks.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn row_dot4(
    nb: usize,
    stride: usize,
    rows: &[u8],
    p: &super::query::PreparedQuery,
) -> [i64; 4] {
    use core::arch::aarch64::*;
    unsafe {
        let q = p.q_i8.as_ptr();
        let mut s = [[vdupq_n_s64(0); 2]; 4];
        let full = nb / 4 * 4;
        let mut b = 0;
        while b < full {
            let qv: [int8x16_t; 8] = core::array::from_fn(|i| vld1q_s8(q.add(b * 32 + i * 16)));
            let bias = vld1q_s32(p.bias_128.as_ptr().add(b));
            let sc = vld1q_s32(p.q_scales.as_ptr().add(b));
            let qs = vld1q_s32(p.qhat_sums.as_ptr().add(b));
            for (d, s) in s.iter_mut().enumerate() {
                let row = rows.as_ptr().add(d * stride);
                let c = row.cast::<i8>().add(b * 32);
                let z = vdupq_n_s32(0);
                let k = |i: usize| {
                    vdotq_s32(
                        vdotq_s32(z, vld1q_s8(c.add(i * 32)), qv[2 * i]),
                        vld1q_s8(c.add(i * 32 + 16)),
                        qv[2 * i + 1],
                    )
                };
                let v = vpaddq_s32(vpaddq_s32(k(0), k(1)), vpaddq_s32(k(2), k(3)));
                let v = vmulq_s32(vaddq_s32(v, bias), sc);
                let m = vld1q_s16(row.add(nb * 32 + b * 4).cast::<i16>());
                let zp = vmovl_s16(vget_low_s16(vuzp1q_s16(m, m)));
                let st = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vreinterpretq_u16_s16(
                    vuzp2q_s16(m, m),
                ))));
                s[0] = vmlal_s32(s[0], vget_low_s32(zp), vget_low_s32(qs));
                s[1] = vmlal_high_s32(s[1], zp, qs);
                s[0] = vmlal_s32(s[0], vget_low_s32(st), vget_low_s32(v));
                s[1] = vmlal_high_s32(s[1], st, v);
            }
            b += 4;
        }
        core::array::from_fn(|d| {
            let mut v = vaddvq_s64(vaddq_s64(s[d][0], s[d][1]));
            if full < nb {
                v = row_dot(nb, &rows[d * stride..(d + 1) * stride], p);
            }
            v
        })
    }
}
