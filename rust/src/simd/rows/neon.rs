//! NEON kernels: `sdot` or `usdot` per doc, `usmmla` for batches.

use super::{
    BLOCK_SIZE, Docs, GROUP_BLOCKS, GROUP_CODES, GROUP_METAS, HALF, MAX_BATCH_Q, MAX_DOCS,
    TILE_DOCS, Tops,
};
use super::{GATHER_AHEAD, QueryGroup, RowCodes, RowQuery, SCALE_AT, SUM_AT, hinted, zp_offset};
use core::arch::aarch64::{
    int8x16_t, int32x4_t, uint8x16_t, vaddq_s64, vaddvq_s32, vaddvq_s64, vdupq_n_s32, vdupq_n_s64,
    vdupq_n_u8, veorq_u8, vextq_s16, vget_low_s16, vget_low_s32, vget_low_u8, vget_low_u16,
    vld1q_s8, vld1q_s16, vld1q_s32, vld1q_u8, vmaxvq_s32, vmlal_high_s16, vmlal_high_s32,
    vmlal_s16, vmlal_s32, vmlaq_n_s32, vmlaq_s32, vmovl_high_s32, vmovl_high_u8, vmovl_high_u16,
    vmovl_s16, vmovl_s32, vmovl_u8, vmovl_u16, vmulq_s32, vpaddq_s32, vreinterpretq_s8_u8,
    vreinterpretq_s16_u16, vreinterpretq_s32_u32, vreinterpretq_u8_u64, vreinterpretq_u16_s16,
    vreinterpretq_u64_u8, vst1q_s64, vtrn1q_u64, vtrn2q_u64, vuzp1q_s32, vuzp2q_s32, vzip1_s16,
    vzip1_u16, vzip1q_s16, vzip2_s16, vzip2_u16, vzip2q_s16,
};
use core::arch::asm;

/// Queries that share one pass over a doc: 2 accumulators each, next to 8 code registers.
const PASS_Q: usize = 4;

/// Docs scored together by the `usmmla` kernel.
const DOCS: usize = 4;

/// How far ahead of the codes being scored a scan hints into L2. On Apple cores a short L1 hint
/// slows a scan.
const SCAN_AHEAD: usize = 16 * 1024;

#[inline(always)]
fn hint_l1(p: *const u8) {
    // SAFETY: a hint may name any address.
    unsafe {
        asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags));
    }
}

#[inline(always)]
fn hint_l2(p: *const u8) {
    // SAFETY: a hint may name any address.
    unsafe {
        asm!("prfm pldl2keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags));
    }
}

/// Hint `n` metadata values at `p` into L1.
#[inline(always)]
fn hint_metas_l1(p: *const i16, n: usize) {
    for i in (0..n).step_by(32) {
        hint_l1(p.wrapping_add(i).cast());
    }
}

/// Hint `n` metadata values at `p` into L2.
#[inline(always)]
fn hint_metas(p: *const i16, n: usize) {
    for i in (0..n).step_by(32) {
        hint_l2(p.wrapping_add(i).cast());
    }
}

/// `acc[i] += Σ_k a[4i + k]·b[4i + k]` for `u8` `a` and `i8` `b`. `vusdotq_s32` is unstable.
#[target_feature(enable = "neon,i8mm")]
#[inline]
fn usdot(mut acc: int32x4_t, a: uint8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: the target feature is enabled; registers only.
    unsafe {
        asm!(
            "usdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// `acc[i] += Σ_k a[4i + k]·b[4i + k]` for `i8` lanes. `vdotq_s32` needs a newer Rust than the MSRV.
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: the target feature is enabled; registers only.
    unsafe {
        asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// `acc[2i + j] += Σ_k a[8i + k]·b[8j + k]` for `u8` `a` and `i8` `b`. `vusmmlaq_s32` is unstable.
#[target_feature(enable = "neon,i8mm")]
#[inline]
fn usmmla(mut acc: int32x4_t, a: uint8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: the target feature is enabled; registers only.
    unsafe {
        asm!(
            "usmmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// The kernels that score doc by doc: `$dot` adds the dots of one half-block, with the code sum's
/// share `$bias * sum` missing from it.
macro_rules! define_doc_kernels {
    (
        $feature:literal, $dot:ident, $bias:literal,
        $scan:ident, $gather_pair:ident, $one:ident, $values:ident, $gather_values:ident, $batch:ident, $batch_docs:ident
    ) => {
        /// `N` consecutive docs against one query, in `i32` modulo `2^32` if `W32`, else in `i64`;
        /// hints what is [`SCAN_AHEAD`] of them into L2.
        ///
        /// # Safety
        /// `c` and `m` hold `N` docs of `ng` groups, `q` holds `ng` groups.
        #[target_feature(enable = $feature)]
        #[inline]
        unsafe fn $scan<const N: usize, const W32: bool>(
            ng: usize,
            (c, m): (*const u8, *const i16),
            q: *const QueryGroup,
        ) -> [i64; N] {
            let mut acc = [vdupq_n_s32(0); N];
            let mut lo = [vdupq_n_s64(0); N];
            let mut hi = [vdupq_n_s64(0); N];
            let metas_ahead = SCAN_AHEAD / GROUP_CODES * GROUP_METAS;
            hint_metas(m.wrapping_add(metas_ahead), N * ng * GROUP_METAS);
            for g in 0..ng {
                // SAFETY: `g < ng`.
                unsafe {
                    let q = &*q.add(g);
                    let load = |i: usize| vld1q_s8(q.codes.as_ptr().add(i * HALF));
                    let codes = [
                        load(0),
                        load(1),
                        load(2),
                        load(3),
                        load(4),
                        load(5),
                        load(6),
                        load(7),
                    ];
                    let scales = vld1q_s32(q.scales.as_ptr());
                    let sums = vld1q_s32(q.scaled_sums.as_ptr());
                    for d in 0..N {
                        let c = c.add((d * ng + g) * GROUP_CODES);
                        hint_l2(c.wrapping_add(SCAN_AHEAD));
                        #[cfg(not(target_vendor = "apple"))]
                        hint_l2(c.wrapping_add(SCAN_AHEAD + 64));
                        let part = |acc, i: usize| $dot(acc, vld1q_u8(c.add(i * HALF)), codes[i]);
                        let block = |k: usize| part(part(vdupq_n_s32(0), k), k + GROUP_BLOCKS);
                        let dot = vpaddq_s32(
                            vpaddq_s32(block(0), block(1)),
                            vpaddq_s32(block(2), block(3)),
                        );
                        let mut dot = vmulq_s32(dot, scales);
                        if $bias != 0 {
                            dot = vmlaq_n_s32(dot, sums, $bias);
                        }
                        let meta = vld1q_s16(m.add((d * ng + g) * GROUP_METAS));
                        let zps = vmovl_s16(vget_low_s16(meta));
                        let steps =
                            vreinterpretq_s32_u32(vmovl_high_u16(vreinterpretq_u16_s16(meta)));
                        if W32 {
                            acc[d] = vmlaq_s32(acc[d], dot, steps);
                            acc[d] = vmlaq_s32(acc[d], zps, sums);
                        } else {
                            lo[d] = vmlal_s32(lo[d], vget_low_s32(dot), vget_low_s32(steps));
                            hi[d] = vmlal_high_s32(hi[d], dot, steps);
                            lo[d] = vmlal_s32(lo[d], vget_low_s32(zps), vget_low_s32(sums));
                            hi[d] = vmlal_high_s32(hi[d], zps, sums);
                        }
                    }
                }
            }
            let mut v = [0i64; N];
            for d in 0..N {
                v[d] = if W32 {
                    i64::from(vaddvq_s32(acc[d]))
                } else {
                    vaddvq_s64(vaddq_s64(lo[d], hi[d]))
                };
            }
            v
        }

        /// Two gathered docs against one query, in `i32` modulo `2^32` if `W32`, else in `i64`;
        /// hints the same offsets of the codes at `ahead` into L1.
        ///
        /// # Safety
        /// `c`, `m` and `q` hold `ng` groups.
        #[target_feature(enable = $feature)]
        #[inline]
        unsafe fn $gather_pair<const W32: bool>(
            ng: usize,
            c: [*const u8; 2],
            m: [*const i16; 2],
            q: *const QueryGroup,
            ahead: [*const u8; 2],
        ) -> [i64; 2] {
            let mut acc = [vdupq_n_s32(0); 2];
            let mut lo = [vdupq_n_s64(0); 2];
            let mut hi = [vdupq_n_s64(0); 2];
            for g in 0..ng {
                for p in ahead {
                    hint_l1(p.wrapping_add(g * GROUP_CODES));
                    #[cfg(not(target_vendor = "apple"))]
                    hint_l1(p.wrapping_add(g * GROUP_CODES + 64));
                }
                // SAFETY: `g < ng`.
                unsafe {
                    let q = &*q.add(g);
                    let load = |i: usize| vld1q_s8(q.codes.as_ptr().add(i * HALF));
                    let codes = [
                        load(0),
                        load(1),
                        load(2),
                        load(3),
                        load(4),
                        load(5),
                        load(6),
                        load(7),
                    ];
                    let scales = vld1q_s32(q.scales.as_ptr());
                    let sums = vld1q_s32(q.scaled_sums.as_ptr());
                    for d in 0..2 {
                        let c = c[d].add(g * GROUP_CODES);
                        let part = |acc, i: usize| $dot(acc, vld1q_u8(c.add(i * HALF)), codes[i]);
                        let block = |k: usize| part(part(vdupq_n_s32(0), k), k + GROUP_BLOCKS);
                        let dot = vpaddq_s32(
                            vpaddq_s32(block(0), block(1)),
                            vpaddq_s32(block(2), block(3)),
                        );
                        let mut dot = vmulq_s32(dot, scales);
                        if $bias != 0 {
                            dot = vmlaq_n_s32(dot, sums, $bias);
                        }
                        let meta = vld1q_s16(m[d].add(g * GROUP_METAS));
                        let zps = vmovl_s16(vget_low_s16(meta));
                        let steps =
                            vreinterpretq_s32_u32(vmovl_high_u16(vreinterpretq_u16_s16(meta)));
                        if W32 {
                            acc[d] = vmlaq_s32(acc[d], dot, steps);
                            acc[d] = vmlaq_s32(acc[d], zps, sums);
                        } else {
                            lo[d] = vmlal_s32(lo[d], vget_low_s32(dot), vget_low_s32(steps));
                            hi[d] = vmlal_high_s32(hi[d], dot, steps);
                            lo[d] = vmlal_s32(lo[d], vget_low_s32(zps), vget_low_s32(sums));
                            hi[d] = vmlal_high_s32(hi[d], zps, sums);
                        }
                    }
                }
            }
            let mut v = [0i64; 2];
            for d in 0..2 {
                v[d] = if W32 {
                    i64::from(vaddvq_s32(acc[d]))
                } else {
                    vaddvq_s64(vaddq_s64(lo[d], hi[d]))
                };
            }
            v
        }

        /// One doc against `Q` queries, in `i32` modulo `2^32` if `W32`, else in `i64`; hints the
        /// same offsets of the codes at `ahead` if `PF`.
        ///
        /// # Safety
        /// `c`, `m` and each of `qs` hold `ng` groups.
        #[target_feature(enable = $feature)]
        #[inline]
        unsafe fn $one<const Q: usize, const PF: bool, const W32: bool>(
            ng: usize,
            c: *const u8,
            m: *const i16,
            qs: [*const QueryGroup; Q],
            ahead: *const u8,
        ) -> [i64; Q] {
            let mut acc = [vdupq_n_s32(0); Q];
            let mut lo = [vdupq_n_s64(0); Q];
            let mut hi = [vdupq_n_s64(0); Q];
            for g in 0..ng {
                if PF {
                    hint_l1(ahead.wrapping_add(g * GROUP_CODES));
                    #[cfg(not(target_vendor = "apple"))]
                    hint_l1(ahead.wrapping_add(g * GROUP_CODES + 64));
                }
                // SAFETY: `g < ng`.
                unsafe {
                    let c = c.add(g * GROUP_CODES);
                    // No `array::from_fn`: a closure with these features is not inlined through it.
                    let load = |i: usize| vld1q_u8(c.add(i * HALF));
                    let codes = [
                        load(0),
                        load(1),
                        load(2),
                        load(3),
                        load(4),
                        load(5),
                        load(6),
                        load(7),
                    ];
                    let meta = vld1q_s16(m.add(g * GROUP_METAS));
                    let zps = vmovl_s16(vget_low_s16(meta));
                    let steps = vreinterpretq_s32_u32(vmovl_high_u16(vreinterpretq_u16_s16(meta)));
                    for i in 0..Q {
                        let q = &*qs[i].add(g);
                        let part = |acc, i: usize| {
                            $dot(acc, codes[i], vld1q_s8(q.codes.as_ptr().add(i * HALF)))
                        };
                        let block = |k: usize| part(part(vdupq_n_s32(0), k), k + GROUP_BLOCKS);
                        let dot = vpaddq_s32(
                            vpaddq_s32(block(0), block(1)),
                            vpaddq_s32(block(2), block(3)),
                        );
                        let sums = vld1q_s32(q.scaled_sums.as_ptr());
                        let mut dot = vmulq_s32(dot, vld1q_s32(q.scales.as_ptr()));
                        if $bias != 0 {
                            dot = vmlaq_n_s32(dot, sums, $bias);
                        }
                        if W32 {
                            acc[i] = vmlaq_s32(acc[i], dot, steps);
                            acc[i] = vmlaq_s32(acc[i], zps, sums);
                        } else {
                            lo[i] = vmlal_s32(lo[i], vget_low_s32(dot), vget_low_s32(steps));
                            hi[i] = vmlal_high_s32(hi[i], dot, steps);
                            lo[i] = vmlal_s32(lo[i], vget_low_s32(zps), vget_low_s32(sums));
                            hi[i] = vmlal_high_s32(hi[i], zps, sums);
                        }
                    }
                }
            }
            let mut v = [0i64; Q];
            for i in 0..Q {
                v[i] = if W32 {
                    i64::from(vaddvq_s32(acc[i]))
                } else {
                    vaddvq_s64(vaddq_s64(lo[i], hi[i]))
                };
            }
            v
        }

        /// # Safety
        /// The CPU has the features, `start..start + out.len()` are docs and `q` has the rows'
        /// groups. `W32` only if [`EpilogueWidth::I32`](super::EpilogueWidth) holds for them.
        #[target_feature(enable = $feature)]
        pub(super) unsafe fn $values<const W32: bool>(
            rows: &RowCodes<'_>,
            q: &RowQuery,
            start: usize,
            out: &mut [i64],
        ) {
            let ng = rows.n_groups;
            let q = q.groups().as_ptr();
            let (pairs, last) = out.as_chunks_mut::<2>();
            let last_doc = start + 2 * pairs.len();
            for (d, o) in (start..).step_by(2).zip(pairs) {
                // SAFETY: both docs are in range.
                *o = unsafe { $scan::<2, W32>(ng, rows.at(d), q) };
            }
            for o in last {
                // SAFETY: a doc in range.
                [*o] = unsafe { $scan::<1, W32>(ng, rows.at(last_doc), q) };
            }
        }

        /// # Safety
        /// The CPU has the features, `ids[..out.len()]` are docs and `q` has the rows' groups.
        /// `W32` only if [`EpilogueWidth::I32`](super::EpilogueWidth) holds for them.
        #[target_feature(enable = $feature)]
        pub(super) unsafe fn $gather_values<const W32: bool>(
            rows: &RowCodes<'_>,
            q: &RowQuery,
            ids: &[usize],
            out: &mut [i64],
        ) {
            let ng = rows.n_groups;
            let nm = ng * GROUP_METAS;
            let q_ptr = q.groups().as_ptr();
            let ahead = |j: usize| {
                let (pc, pm) = rows.at(hinted(ids, j + GATHER_AHEAD));
                hint_metas_l1(pm, nm);
                pc
            };
            let (pairs, last) = out.as_chunks_mut::<2>();
            let last_idx = 2 * pairs.len();
            for (i, o) in pairs.iter_mut().enumerate() {
                let j = 2 * i;
                let ((c0, m0), (c1, m1)) = (rows.at(ids[j]), rows.at(ids[j + 1]));
                let pc = [ahead(j), ahead(j + 1)];
                // SAFETY: both `ids[j]` and `ids[j + 1]` are docs.
                *o = unsafe { $gather_pair::<W32>(ng, [c0, c1], [m0, m1], q_ptr, pc) };
            }
            for o in last {
                let pc = ahead(last_idx);
                let (c, m) = rows.at(ids[last_idx]);
                // SAFETY: `ids[last_idx]` is a doc.
                [*o] = unsafe { $one::<1, true, W32>(ng, c, m, [q_ptr], pc) };
            }
        }

        /// # Safety
        /// The CPU has the features, `queries` have the rows' groups, the first
        /// `count <= MAX_DOCS` of `docs` are docs. `W32` only if
        /// [`EpilogueWidth::I32`](super::EpilogueWidth) holds for every query.
        #[target_feature(enable = $feature)]
        pub(super) unsafe fn $batch<const W32: bool>(
            rows: &RowCodes<'_>,
            queries: &[&RowQuery],
            docs: Docs<'_>,
            count: usize,
            vals: &mut [[i64; MAX_DOCS]; MAX_BATCH_Q],
        ) {
            // SAFETY (both arms): the caller's contract.
            unsafe {
                match docs {
                    Docs::From(s) => {
                        $batch_docs::<false, W32>(rows, queries, |j| s + j, count, vals)
                    }
                    Docs::Ids(ids) => {
                        $batch_docs::<true, W32>(rows, queries, |j| hinted(ids, j), count, vals)
                    }
                }
            }
        }

        /// # Safety
        /// As the batch function, for docs `id(0)..id(count - 1)`; `id` gives hints from `count` on.
        #[target_feature(enable = $feature)]
        #[inline]
        unsafe fn $batch_docs<const PF: bool, const W32: bool>(
            rows: &RowCodes<'_>,
            queries: &[&RowQuery],
            id: impl Fn(usize) -> usize,
            count: usize,
            vals: &mut [[i64; MAX_DOCS]; MAX_BATCH_Q],
        ) {
            let ng = rows.n_groups;
            let nm = ng * GROUP_METAS;
            for j in 0..count {
                let ((c, m), (pc, pm)) = (rows.at(id(j)), rows.at(id(j + 2)));
                if PF {
                    hint_metas_l1(pm, nm);
                }
                for (qs, vals) in queries.chunks(PASS_Q).zip(vals.chunks_mut(PASS_Q)) {
                    let q = |i: usize| qs[i].groups().as_ptr();
                    // SAFETY (all arms): `id` is a doc.
                    unsafe {
                        match qs.len() {
                            1 => put(vals, j, $one::<1, PF, W32>(ng, c, m, [q(0)], pc)),
                            2 => put(vals, j, $one::<2, PF, W32>(ng, c, m, [q(0), q(1)], pc)),
                            3 => put(
                                vals,
                                j,
                                $one::<3, PF, W32>(ng, c, m, [q(0), q(1), q(2)], pc),
                            ),
                            _ => put(
                                vals,
                                j,
                                $one::<4, PF, W32>(ng, c, m, [q(0), q(1), q(2), q(3)], pc),
                            ),
                        }
                    }
                }
            }
        }
    };
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
fn sdot_shifted(acc: int32x4_t, c: uint8x16_t, q: int8x16_t) -> int32x4_t {
    sdot(acc, vreinterpretq_s8_u8(veorq_u8(c, vdupq_n_u8(0x80))), q)
}

define_doc_kernels!(
    "neon,dotprod,i8mm",
    usdot,
    0,
    scan_usdot,
    gather_pair_usdot,
    one_usdot,
    values_i8mm,
    gather_values_i8mm,
    batch_usdot,
    batch_docs_usdot
);
define_doc_kernels!(
    "neon,dotprod",
    sdot_shifted,
    128,
    scan_dotprod,
    gather_pair_dotprod,
    one_dotprod,
    values_dotprod,
    gather_values_dotprod,
    batch_dotprod,
    batch_docs_dotprod
);

#[inline(always)]
fn put<const Q: usize>(vals: &mut [[i64; MAX_DOCS]], j: usize, v: [i64; Q]) {
    for (vals, v) in vals.iter_mut().zip(v) {
        vals[j] = v;
    }
}

/// Two queries' part of a block group for the `usmmla` kernel.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(super) struct PairGroup {
    /// Per block and 8 codes: those of the first query, then those of the second.
    codes: [[[i8; 16]; 4]; GROUP_BLOCKS],
    /// Per block, `[first, second, first, second]`.
    scales: [[i32; 4]; GROUP_BLOCKS],
    scaled_sums: [[i32; 4]; GROUP_BLOCKS],
}

/// `[g * pairs + p]`: block group `g` of queries `2p` and `2p + 1`. An odd last query is paired with
/// itself.
pub(super) fn pack(queries: &[&RowQuery]) -> Vec<PairGroup> {
    let ng = queries[0].groups().len();
    let mut table = Vec::with_capacity(ng * queries.len().div_ceil(2));
    for g in 0..ng {
        for pair in queries.chunks(2) {
            let q = [&pair[0].groups()[g], &pair[pair.len() - 1].groups()[g]];
            table.push(PairGroup {
                codes: core::array::from_fn(|k| {
                    core::array::from_fn(|o| {
                        let at = o / 2 * (GROUP_CODES / 2) + k * HALF + o % 2 * 8;
                        core::array::from_fn(|i| q[i / 8].codes[at + i % 8])
                    })
                }),
                scales: core::array::from_fn(|k| {
                    core::array::from_fn(|i| q[i % 2].scales[SCALE_AT[k]])
                }),
                scaled_sums: core::array::from_fn(|k| {
                    core::array::from_fn(|i| q[i % 2].scaled_sums[SUM_AT[k]])
                }),
            });
        }
    }
    table
}

/// 4 docs against `P` query pairs modulo `2^32`: one `usmmla` scores 2 docs x 2 queries x 8 codes.
/// The score of doc `d` for query `q` goes to `vals[q][j + d]`, and the returned array holds the
/// per-query `i32` max across these 4 docs. Hints the same offsets of the codes at `ahead`.
///
/// # Safety
/// `c` and `m` hold `ng` groups each, `t` holds `ng * P`, and `j + 4 <= MAX_DOCS`.
#[target_feature(enable = "neon,dotprod,i8mm")]
#[inline]
unsafe fn four<const P: usize>(
    ng: usize,
    c: [*const u8; DOCS],
    m: [*const i16; DOCS],
    ahead: [*const u8; DOCS],
    t: *const PairGroup,
    j: usize,
    vals: &mut [[i64; MAX_DOCS]; MAX_BATCH_Q],
) -> [[i32; 2]; P] {
    // [doc 0 q a, doc 0 q b, doc 1 q a, doc 1 q b] and the same of docs 2 and 3.
    let mut acc01 = [vdupq_n_s32(0); P];
    let mut acc23 = [vdupq_n_s32(0); P];
    for g in 0..ng {
        for p in ahead {
            hint_l2(p.wrapping_add(g * GROUP_CODES));
            #[cfg(not(target_vendor = "apple"))]
            hint_l2(p.wrapping_add(g * GROUP_CODES + 64));
        }
        // SAFETY: `g < ng`.
        unsafe {
            let t = t.add(g * P);
            let load = |d: usize| vld1q_s16(m[d].add(g * GROUP_METAS));
            let meta = [load(0), load(1), load(2), load(3)];
            // Keep metadata packed in 4 16-bit registers (`[d0_b0, d1_b0, d0_b1, d1_b1, ...]`).
            // `P <= 2` pairs two blocks per iteration (`0` spills, `ldp`-paired doc loads); `P >= 3`
            // loops one block at a time (`vextq_s16::<2>`) so live registers stay within 32 NEON
            // regs with zero inner-loop spills and zero `k % 2` branches.
            let (mut z01_16, mut z23_16) =
                (vzip1q_s16(meta[0], meta[1]), vzip1q_s16(meta[2], meta[3]));
            let (mut s01_16, mut s23_16) =
                (vzip2q_s16(meta[0], meta[1]), vzip2q_s16(meta[2], meta[3]));
            macro_rules! block {
                ($k:expr, $zips:ident, $zipu:ident) => {{
                    let k = $k;
                    let at = g * GROUP_CODES + k * HALF;
                    let load = |d: usize, h: usize| {
                        vreinterpretq_u64_u8(vld1q_u8(c[d].add(at + h * (GROUP_CODES / 2))))
                    };
                    // Codes `8o..8o + 8` of two docs.
                    let pair = |d: usize, o: usize| {
                        let (x, y) = (load(d, o / 2), load(d + 1, o / 2));
                        vreinterpretq_u8_u64(if o.is_multiple_of(2) {
                            vtrn1q_u64(x, y)
                        } else {
                            vtrn2q_u64(x, y)
                        })
                    };
                    let d01 = [pair(0, 0), pair(0, 1), pair(0, 2), pair(0, 3)];
                    let d23 = [pair(2, 0), pair(2, 1), pair(2, 2), pair(2, 3)];
                    let widen_z = |x| {
                        let lo = vget_low_s16(x);
                        vmovl_s16($zips(lo, lo))
                    };
                    let widen_s = |x| {
                        let lo = vget_low_u16(vreinterpretq_u16_s16(x));
                        vreinterpretq_s32_u32(vmovl_u16($zipu(lo, lo)))
                    };
                    let (z01, z23) = (widen_z(z01_16), widen_z(z23_16));
                    let (s01, s23) = (widen_s(s01_16), widen_s(s23_16));
                    for p in 0..P {
                        let q = &*t.add(p);
                        let mut r01 = vdupq_n_s32(0);
                        let mut r23 = vdupq_n_s32(0);
                        for o in 0..4 {
                            let codes = vld1q_s8(q.codes[k][o].as_ptr());
                            r01 = usmmla(r01, d01[o], codes);
                            r23 = usmmla(r23, d23[o], codes);
                        }
                        let scales = vld1q_s32(q.scales[k].as_ptr());
                        let sums = vld1q_s32(q.scaled_sums[k].as_ptr());
                        acc01[p] =
                            vmlaq_s32(vmlaq_s32(acc01[p], z01, sums), s01, vmulq_s32(r01, scales));
                        acc23[p] =
                            vmlaq_s32(vmlaq_s32(acc23[p], z23, sums), s23, vmulq_s32(r23, scales));
                    }
                }};
            }
            if P <= 2 {
                for half in 0..2 {
                    block!(half * 2, vzip1_s16, vzip1_u16);
                    block!(half * 2 + 1, vzip2_s16, vzip2_u16);
                    z01_16 = vextq_s16::<4>(z01_16, z01_16);
                    z23_16 = vextq_s16::<4>(z23_16, z23_16);
                    s01_16 = vextq_s16::<4>(s01_16, s01_16);
                    s23_16 = vextq_s16::<4>(s23_16, s23_16);
                }
            } else {
                for k in 0..GROUP_BLOCKS {
                    block!(k, vzip1_s16, vzip1_u16);
                    z01_16 = vextq_s16::<2>(z01_16, z01_16);
                    z23_16 = vextq_s16::<2>(z23_16, z23_16);
                    s01_16 = vextq_s16::<2>(s01_16, s01_16);
                    s23_16 = vextq_s16::<2>(s23_16, s23_16);
                }
            }
        }
    }
    let mut step_max = [[0i32; 2]; P];
    for p in 0..P {
        let halves = [
            vuzp1q_s32(acc01[p], acc23[p]),
            vuzp2q_s32(acc01[p], acc23[p]),
        ];
        for (i, v) in halves.into_iter().enumerate() {
            step_max[p][i] = vmaxvq_s32(v);
            let out: &mut [i64] = &mut vals[2 * p + i][j..j + DOCS];
            // SAFETY: `out` has 4 elements.
            unsafe {
                vst1q_s64(out.as_mut_ptr(), vmovl_s32(vget_low_s32(v)));
                vst1q_s64(out.as_mut_ptr().add(2), vmovl_high_s32(v));
            }
        }
    }
    step_max
}

/// # Safety
/// The CPU has the features, `t` is [`pack`] of `nq` queries with the rows' groups, the first
/// `count <= MAX_DOCS` of `docs` are docs.
#[target_feature(enable = "neon,dotprod,i8mm")]
pub(super) unsafe fn batch_i8mm(
    rows: &RowCodes<'_>,
    t: &[PairGroup],
    nq: usize,
    docs: Docs<'_>,
    count: usize,
    vals: &mut [[i64; MAX_DOCS]; MAX_BATCH_Q],
    tops: &mut [Tops; MAX_BATCH_Q],
) {
    // SAFETY (all arms): the caller's contract.
    unsafe {
        match nq.div_ceil(2) {
            1 => batch_p::<1>(rows, t, docs, count, vals, tops),
            2 => batch_p::<2>(rows, t, docs, count, vals, tops),
            3 => batch_p::<3>(rows, t, docs, count, vals, tops),
            _ => batch_p::<4>(rows, t, docs, count, vals, tops),
        }
    }
}

/// # Safety
/// As [`batch_i8mm`] for `P` pairs.
#[target_feature(enable = "neon,dotprod,i8mm")]
#[inline(never)]
unsafe fn batch_p<const P: usize>(
    rows: &RowCodes<'_>,
    t: &[PairGroup],
    docs: Docs<'_>,
    count: usize,
    vals: &mut [[i64; MAX_DOCS]; MAX_BATCH_Q],
    tops: &mut [Tops; MAX_BATCH_Q],
) {
    let ng = rows.n_groups;
    assert!(t.len() == ng * P);
    let (nc, nm) = (ng * GROUP_CODES, ng * GROUP_METAS);
    let docs_ahead = SCAN_AHEAD.div_ceil(nc);
    for (tile, t0) in (0..count).step_by(TILE_DOCS).enumerate() {
        let mut tile_max = [[0i32; 2]; P];
        let tile_end = (t0 + TILE_DOCS).min(count);
        for j in (t0..tile_end).step_by(DOCS) {
            let (mut c, mut m, mut ahead) = (
                [core::ptr::null(); DOCS],
                [core::ptr::null(); DOCS],
                [core::ptr::null(); DOCS],
            );
            // A short last step repeats its last doc, leaving `tile_max` exact.
            let last = count - 1 - j;
            match docs {
                Docs::From(s) => {
                    let (pc0, pm0) = rows.at(s + j + docs_ahead);
                    hint_metas(pm0, DOCS * nm);
                    for d in 0..DOCS {
                        (c[d], m[d]) = rows.at(s + j + d.min(last));
                        ahead[d] = pc0.wrapping_add(d * nc);
                    }
                }
                Docs::Ids(ids) => {
                    for d in 0..DOCS {
                        (c[d], m[d]) = rows.at(ids[j + d.min(last)]);
                        let (pc, pm) = rows.at(hinted(ids, j + d + 2 * DOCS));
                        ahead[d] = pc;
                        hint_metas(pm, nm);
                        // The values may start inside a line.
                        hint_l2(pm.wrapping_add(nm - 1).cast());
                    }
                }
            }
            // SAFETY: the pointers are those of docs, and `j + 4 <= MAX_DOCS`, a multiple of 4.
            let step_max = unsafe { four::<P>(ng, c, m, ahead, t.as_ptr(), j, vals) };
            for p in 0..P {
                for i in 0..2 {
                    tile_max[p][i] = if j == t0 {
                        step_max[p][i]
                    } else {
                        tile_max[p][i].max(step_max[p][i])
                    };
                }
            }
        }
        for p in 0..P {
            tops[2 * p][tile] = i64::from(tile_max[p][0]);
            tops[2 * p + 1][tile] = i64::from(tile_max[p][1]);
        }
    }
}

/// # Safety
/// `id` is a doc, and `q` and `q_sums` have the rows' groups.
#[target_feature(enable = "neon")]
pub(super) unsafe fn value_i16(rows: &RowCodes<'_>, id: usize, q: &[i16], q_sums: &[i32]) -> i64 {
    let (c, m) = rows.at(id);
    let blocks = q.as_chunks::<BLOCK_SIZE>().0;
    let full_groups = q_sums.len() / GROUP_BLOCKS;
    let (mut lo_acc, mut hi_acc) = (vdupq_n_s64(0), vdupq_n_s64(0));
    for g in 0..full_groups {
        // SAFETY: group `g` lies in `rows`, `q`, and `q_sums`.
        unsafe {
            let cg = c.add(g * GROUP_CODES);
            let block_dot = |k: usize| {
                let ck = cg.add(k * HALF);
                let qk = blocks.get_unchecked(g * GROUP_BLOCKS + k).as_ptr();
                let mut dot = vdupq_n_s32(0);
                for h in 0..2 {
                    let codes = vld1q_u8(ck.add(h * (GROUP_CODES / 2)));
                    let lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(codes)));
                    let hi = vreinterpretq_s16_u16(vmovl_high_u8(codes));
                    let (q0, q1) = (vld1q_s16(qk.add(h * HALF)), vld1q_s16(qk.add(h * HALF + 8)));
                    dot = vmlal_s16(dot, vget_low_s16(lo), vget_low_s16(q0));
                    dot = vmlal_high_s16(dot, lo, q0);
                    dot = vmlal_s16(dot, vget_low_s16(hi), vget_low_s16(q1));
                    dot = vmlal_high_s16(dot, hi, q1);
                }
                dot
            };
            // `32 * 255 * 32768 < 2^31`: each block dot fits `i32`.
            let dots = vpaddq_s32(
                vpaddq_s32(block_dot(0), block_dot(1)),
                vpaddq_s32(block_dot(2), block_dot(3)),
            );
            let meta = vld1q_s16(m.add(g * GROUP_METAS));
            let zps = vmovl_s16(vget_low_s16(meta));
            let steps = vreinterpretq_s32_u32(vmovl_high_u16(vreinterpretq_u16_s16(meta)));
            let sums = vld1q_s32(q_sums.as_ptr().add(g * GROUP_BLOCKS));
            lo_acc = vmlal_s32(lo_acc, vget_low_s32(zps), vget_low_s32(sums));
            hi_acc = vmlal_high_s32(hi_acc, zps, sums);
            lo_acc = vmlal_s32(lo_acc, vget_low_s32(steps), vget_low_s32(dots));
            hi_acc = vmlal_high_s32(hi_acc, steps, dots);
        }
    }
    let mut v = vaddvq_s64(vaddq_s64(lo_acc, hi_acc));
    for b in full_groups * GROUP_BLOCKS..q_sums.len() {
        // SAFETY: block `b` lies in the doc's groups; `blocks[b]` has 32 values.
        unsafe {
            let cb = c.add(super::code_offset(b, 0));
            let mut dot = vdupq_n_s32(0);
            for h in 0..2 {
                let codes = vld1q_u8(cb.add(h * (GROUP_CODES / 2)));
                let lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(codes)));
                let hi = vreinterpretq_s16_u16(vmovl_high_u8(codes));
                let (q0, q1) = (
                    vld1q_s16(blocks[b].as_ptr().add(h * HALF)),
                    vld1q_s16(blocks[b].as_ptr().add(h * HALF + 8)),
                );
                dot = vmlal_s16(dot, vget_low_s16(lo), vget_low_s16(q0));
                dot = vmlal_high_s16(dot, lo, q0);
                dot = vmlal_s16(dot, vget_low_s16(hi), vget_low_s16(q1));
                dot = vmlal_high_s16(dot, hi, q1);
            }
            let mb = m.add(zp_offset(b));
            v += i64::from(*mb) * i64::from(q_sums[b])
                + i64::from(*mb.add(GROUP_BLOCKS) as u16) * i64::from(vaddvq_s32(dot));
        }
    }
    v
}
