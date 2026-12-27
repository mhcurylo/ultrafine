//! AVX-512 kernels. The Stage-1 ones need VNNI; `value_i16` needs only F and BW.

use super::{
    BLOCK_SIZE, Docs, GROUP_BLOCKS, GROUP_CODES, GROUP_METAS, HALF, MAX_BATCH_Q, MAX_DOCS,
};
use super::{
    GATHER_AHEAD, QueryGroup, RowCodes, RowQuery, SCALE_AT, SUM_AT, TILE_DOCS, Tops, hinted,
    zp_offset,
};
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _MM_HINT_T0, _mm_add_epi32, _mm_add_epi64, _mm_cvtsi128_si64,
    _mm_loadu_si128, _mm_prefetch, _mm_set1_epi32, _mm_storeu_si128, _mm_unpackhi_epi64,
    _mm256_add_epi32, _mm256_add_epi64, _mm256_castsi128_si256, _mm256_castsi256_si128,
    _mm256_cvtepi16_epi64, _mm256_cvtepi32_epi64, _mm256_cvtepu16_epi64, _mm256_extracti128_si256,
    _mm256_inserti128_si256, _mm256_load_si256, _mm256_maskz_loadu_epi32,
    _mm256_maskz_permutexvar_epi16, _mm256_mul_epi32, _mm256_setr_epi16, _mm256_setzero_si256,
    _mm256_srli_epi64, _mm256_storeu_si256, _mm256_unpackhi_epi64, _mm256_unpacklo_epi64,
    _mm512_add_epi32, _mm512_add_epi64, _mm512_castsi128_si512, _mm512_castsi256_si512,
    _mm512_castsi512_si128, _mm512_castsi512_si256, _mm512_cvtepi32_epi64, _mm512_cvtepu8_epi16,
    _mm512_cvtepu32_epi64, _mm512_dpbusd_epi32, _mm512_dpwssd_epi32, _mm512_extracti64x4_epi64,
    _mm512_inserti32x4, _mm512_load_si512, _mm512_loadu_si512, _mm512_madd_epi16,
    _mm512_mask_storeu_epi64, _mm512_maskz_loadu_epi64, _mm512_maskz_permutexvar_epi16,
    _mm512_max_epi32, _mm512_max_epi64, _mm512_mul_epi32, _mm512_mul_epu32, _mm512_mullo_epi32,
    _mm512_permutex2var_epi64, _mm512_permutexvar_epi32, _mm512_reduce_add_epi32,
    _mm512_reduce_max_epi64, _mm512_set1_epi32, _mm512_set1_epi64, _mm512_setr_epi32,
    _mm512_setr_epi64, _mm512_setzero_si512, _mm512_shuffle_i32x4, _mm512_slli_epi32,
    _mm512_srai_epi32, _mm512_srli_epi64, _mm512_storeu_si512, _mm512_unpackhi_epi32,
    _mm512_unpackhi_epi64, _mm512_unpacklo_epi32, _mm512_unpacklo_epi64, _mm512_zextsi128_si512,
};

/// How far ahead of the codes being scored a scan for one query hints.
const SCAN_AHEAD: usize = 4096;

/// As [`SCAN_AHEAD`], for docs of one group, past the [`DOCS`] being scored.
const SHORT_AHEAD: usize = 8192;

/// As [`SHORT_AHEAD`], for a batch.
const BATCH_AHEAD: usize = 4096;

/// Docs scored together.
const DOCS: usize = 4;

/// Cache lines of the codes of a group of [`DOCS`] docs.
const HINTS: usize = DOCS * GROUP_CODES / 64;

/// Fewest docs between the ones a batch scores and the ones it hints.
const AHEAD: usize = 2 * DOCS;

#[inline(always)]
fn hint(p: *const u8) {
    // SAFETY: a hint may name any address.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) };
}

/// Hint `n` metadata values at `p`.
#[inline(always)]
fn hint_metas(p: *const i16, n: usize) {
    for i in (0..n).step_by(32) {
        hint(p.wrapping_add(i).cast());
    }
}

/// Hint every line of the `n` metadata values of one doc at `p`, which may start inside a line.
#[inline(always)]
fn hint_doc_metas(p: *const i16, n: usize) {
    hint_metas(p, n);
    hint(p.wrapping_add(n - 1).cast());
}

/// Line `l` of the codes of the docs at `p`, group by group.
#[inline(always)]
fn line_of(p: [*const u8; DOCS], l: usize) -> *const u8 {
    p[l / 2 % DOCS].wrapping_add(l / HINTS * GROUP_CODES + l % 2 * 64)
}

/// One doc against one query, exact in `i64`; hints the same offsets of the codes at `ahead`.
///
/// # Safety
/// `c`, `m` and `q` hold `ng` groups.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn one(
    ng: usize,
    c: *const u8,
    m: *const i16,
    q: *const QueryGroup,
    ahead: *const u8,
) -> i64 {
    // Steps of blocks 0, 2, 1, 3 as 64-bit elements.
    let step_order = _mm256_setr_epi16(4, 0, 0, 0, 6, 0, 0, 0, 5, 0, 0, 0, 7, 0, 0, 0);
    let mut acc = _mm256_setzero_si256();
    for g in 0..ng {
        hint(ahead.wrapping_add(g * GROUP_CODES));
        hint(ahead.wrapping_add(g * GROUP_CODES + 64));
        // SAFETY: `g < ng`.
        unsafe {
            let q = &*q.add(g);
            let c = c.add(g * GROUP_CODES);
            let d = _mm512_dpbusd_epi32(
                _mm512_setzero_si512(),
                _mm512_loadu_si512(c.cast()),
                _mm512_load_si512(q.codes.as_ptr().cast()),
            );
            // Lane = block, 4 partial sums each.
            let d = _mm512_dpbusd_epi32(
                d,
                _mm512_loadu_si512(c.add(64).cast()),
                _mm512_load_si512(q.codes.as_ptr().add(64).cast()),
            );
            let (lo, hi) = (_mm512_castsi512_si256(d), _mm512_extracti64x4_epi64::<1>(d));
            let s = _mm256_add_epi32(_mm256_unpacklo_epi64(lo, hi), _mm256_unpackhi_epi64(lo, hi));
            // The low halves are the dots of blocks 0, 2, 1, 3.
            let dot = _mm256_add_epi32(s, _mm256_srli_epi64::<32>(s));
            let meta = _mm_loadu_si128(m.add(g * GROUP_METAS).cast());
            let step =
                _mm256_maskz_permutexvar_epi16(0x1111, step_order, _mm256_castsi128_si256(meta));
            let weight = _mm256_mul_epi32(step, _mm256_load_si256(q.scales.as_ptr().cast()));
            let zp = _mm256_mul_epi32(
                _mm256_cvtepi16_epi64(meta),
                _mm256_load_si256(q.scaled_sums.as_ptr().cast()),
            );
            acc = _mm256_add_epi64(acc, _mm256_add_epi64(_mm256_mul_epi32(dot, weight), zp));
        }
    }
    let s = _mm_add_epi64(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s)))
}

/// [`one`] for 4 docs at once, in `i32` modulo `2^32` if `W32`, else in `i64`; hints the lines
/// `ahead(0..ng * HINTS)`.
///
/// # Safety
/// `at(0..4)` are the codes and metadata of docs, and they and `q` hold `ng` groups. `W32` only
/// if [`EpilogueWidth::I32`](super::EpilogueWidth) holds for them.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn one_by_four<const W32: bool>(
    ng: usize,
    at: impl Fn(usize) -> (*const u8, *const i16),
    q: *const QueryGroup,
    ahead: impl Fn(usize) -> *const u8,
) -> __m256i {
    let per_lane = |at: [usize; GROUP_BLOCKS]| {
        let at = at.map(|i| i as i32);
        _mm512_setr_epi32(
            at[0], at[0], at[0], at[0], at[1], at[1], at[1], at[1], at[2], at[2], at[2], at[2],
            at[3], at[3], at[3], at[3],
        )
    };
    let scale_order = per_lane(SCALE_AT);
    let sum_order = per_lane(if W32 { SUM_AT.map(|i| i + 1) } else { SUM_AT });
    let (zp_order, step_order) = meta_orders();
    // For `!W32`, move `zp` to the high half of each dword so the arithmetic shift sign-extends it.
    let zp_order_hi = _mm512_slli_epi32::<16>(zp_order);
    // Lane = block; `W32`: 32-bit doc `0..3` per lane. `!W32`: 64-bit docs 0 and 2, docs 1 and 3.
    let mut acc = _mm512_setzero_si512();
    let (mut even, mut odd) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    for g in 0..ng {
        for l in 0..HINTS {
            hint(ahead(g * HINTS + l));
        }
        // SAFETY: `g < ng`.
        unsafe {
            let q = &*q.add(g);
            let ql = _mm512_load_si512(q.codes.as_ptr().cast());
            let qh = _mm512_load_si512(q.codes.as_ptr().add(64).cast());
            let load =
                |d: usize, i: usize| _mm512_loadu_si512(at(d).0.add(g * GROUP_CODES + i).cast());
            let dp = |d: usize| {
                let lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), load(d, 0), ql);
                _mm512_dpbusd_epi32(lo, load(d, 64), qh)
            };
            let dot = fold_partials(dp(0), dp(1), dp(2), dp(3));
            let z = metas_of(&at, g);
            let steps = _mm512_maskz_permutexvar_epi16(0x5555_5555, step_order, z);
            let own = |p: &[i32; 8]| _mm512_castsi256_si512(_mm256_load_si256(p.as_ptr().cast()));
            let scales = _mm512_permutexvar_epi32(scale_order, own(&q.scales));
            let sums = _mm512_permutexvar_epi32(sum_order, own(&q.scaled_sums));
            if W32 {
                // `zps` has `zp` in low 16 bits and `0` in high 16 bits; `sums` holds raw `i16`
                // block sums in low 16 bits, so `dpwssd` adds `zp * sum` mod `2^32`.
                let zps = _mm512_maskz_permutexvar_epi16(0x5555_5555, zp_order, z);
                let term = _mm512_dpwssd_epi32(_mm512_mullo_epi32(dot, steps), zps, sums);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(term, scales));
            } else {
                let zps = _mm512_maskz_permutexvar_epi16(0xAAAA_AAAA, zp_order_hi, z);
                let zps = _mm512_srai_epi32::<16>(zps);
                // `65535 * 259 < 2^31`.
                let weight = _mm512_mullo_epi32(steps, scales);
                let up = |x| _mm512_srli_epi64::<32>(x);
                let term = |dot, weight, zps| {
                    _mm512_add_epi64(_mm512_mul_epi32(dot, weight), _mm512_mul_epi32(zps, sums))
                };
                even = _mm512_add_epi64(even, term(dot, weight, zps));
                odd = _mm512_add_epi64(odd, term(up(dot), up(weight), up(zps)));
            }
        }
    }
    if W32 {
        let s256 = _mm256_add_epi32(
            _mm512_castsi512_si256(acc),
            _mm512_extracti64x4_epi64::<1>(acc),
        );
        let s128 = _mm_add_epi32(
            _mm256_castsi256_si128(s256),
            _mm256_extracti128_si256::<1>(s256),
        );
        return _mm256_cvtepi32_epi64(s128);
    }
    let (x, y) = (
        _mm512_unpacklo_epi64(even, odd),
        _mm512_unpackhi_epi64(even, odd),
    );
    let s = _mm512_add_epi64(
        _mm512_shuffle_i32x4::<0x88>(x, y),
        _mm512_shuffle_i32x4::<0xDD>(x, y),
    );
    _mm256_add_epi64(
        _mm512_castsi512_si256(_mm512_shuffle_i32x4::<0x88>(s, s)),
        _mm512_castsi512_si256(_mm512_shuffle_i32x4::<0xDD>(s, s)),
    )
}

/// # Safety
/// The CPU has the features, `start..start + out.len()` are docs and `q` has the rows' groups.
/// `W32` only if [`EpilogueWidth::I32`](super::EpilogueWidth) holds for them.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn values<const W32: bool>(
    rows: &RowCodes<'_>,
    q: &RowQuery,
    start: usize,
    out: &mut [i64],
) {
    let ng = rows.n_groups;
    let q = q.groups().as_ptr();
    let (nc, nm) = (ng * GROUP_CODES, ng * GROUP_METAS);
    let mut done = 0;
    // Longer docs are faster one by one from memory: the prefetcher sees one stream.
    if ng == 1 {
        let next = DOCS * nc + SHORT_AHEAD;
        let next = (next, next.div_ceil(nc) * nm);
        for (i, o) in out.as_chunks_mut::<DOCS>().0.iter_mut().enumerate() {
            let (c, m) = rows.at(start + i * DOCS);
            hint_metas(m.wrapping_add(next.1), DOCS * nm);
            let at = |d| (c.wrapping_add(d * nc), m.wrapping_add(d * nm));
            // SAFETY: the 4 docs are in range; `o` has 4 elements.
            unsafe {
                let v = one_by_four::<W32>(ng, at, q, |l| c.wrapping_add(next.0 + l * 64));
                _mm256_storeu_si256(o.as_mut_ptr().cast(), v);
            }
            done += DOCS;
        }
    }
    let metas_ahead = SCAN_AHEAD.div_ceil(nc) * nm;
    for (i, o) in out.iter_mut().enumerate().skip(done) {
        let (c, m) = rows.at(start + i);
        hint_metas(m.wrapping_add(metas_ahead), nm);
        // SAFETY: `c` and `m` are those of a doc in range.
        *o = unsafe { one(ng, c, m, q, c.wrapping_add(SCAN_AHEAD)) };
    }
}

/// # Safety
/// The CPU has the features, `ids[..out.len()]` are docs and `q` has the rows' groups. `W32` only
/// if [`EpilogueWidth::I32`](super::EpilogueWidth) holds for them.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn gather_values<const W32: bool>(
    rows: &RowCodes<'_>,
    q: &RowQuery,
    ids: &[usize],
    out: &mut [i64],
) {
    let ng = rows.n_groups;
    let q = q.groups().as_ptr();
    let ahead = |j: usize| {
        let (pc, pm) = rows.at(hinted(ids, j + GATHER_AHEAD));
        hint_doc_metas(pm, ng * GROUP_METAS);
        pc
    };
    let (fours, rest) = out.as_chunks_mut::<DOCS>();
    let rest_at = fours.len() * DOCS;
    for (i, o) in fours.iter_mut().enumerate() {
        let j = i * DOCS;
        let at = [0, 1, 2, 3].map(|d| rows.at(ids[j + d]));
        let pc = [0, 1, 2, 3].map(|d| ahead(j + d));
        // SAFETY: the scored ids are docs; `o` has 4 elements.
        unsafe {
            let v = one_by_four::<W32>(ng, |d| at[d], q, |l| line_of(pc, l));
            _mm256_storeu_si256(o.as_mut_ptr().cast(), v);
        }
    }
    for (j, o) in (rest_at..).zip(rest) {
        let pc = ahead(j);
        let (c, m) = rows.at(ids[j]);
        // SAFETY: `ids[j]` is a doc.
        *o = unsafe { one(ng, c, m, q, pc) };
    }
}

const _: () = assert!(
    size_of::<(i64, u64)>() == 16
        && core::mem::offset_of!((i64, u64), 0) == 0
        && core::mem::offset_of!((i64, u64), 1) == 8
);

/// `(v, q_res_l2 * d + q_l2 * r)` per doc. LLVM does not vectorize the portable loop here.
///
/// # Safety
/// The CPU has the features and the slices have one length.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn zip_errors(
    vals: &[i64],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_l2: u32,
    q_res_l2: u32,
    out: &mut [(i64, u64)],
) {
    let n = out.len();
    let (q_l2, q_res_l2) = (
        _mm512_set1_epi64(i64::from(q_l2)),
        _mm512_set1_epi64(i64::from(q_res_l2)),
    );
    let lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    let hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    for i in (0..n).step_by(8) {
        let k = (n - i).min(8);
        let one = ((1u32 << k) - 1) as u8;
        let two = (1u32 << (2 * k)) - 1;
        // SAFETY: the masks keep every access inside the `n` elements.
        unsafe {
            let v = _mm512_maskz_loadu_epi64(one, vals.as_ptr().add(i));
            let norms = |p: &[u32]| {
                _mm512_cvtepu32_epi64(_mm256_maskz_loadu_epi32(one, p.as_ptr().add(i).cast()))
            };
            let e = _mm512_add_epi64(
                _mm512_mul_epu32(norms(d_hat_l2), q_res_l2),
                _mm512_mul_epu32(norms(r_l2), q_l2),
            );
            let o = out.as_mut_ptr().add(i).cast::<i64>();
            _mm512_mask_storeu_epi64(o, two as u8, _mm512_permutex2var_epi64(v, lo, e));
            let rest = (two >> 8) as u8;
            _mm512_mask_storeu_epi64(o.wrapping_add(8), rest, _mm512_permutex2var_epi64(v, hi, e));
        }
    }
}

/// One query's part of a block group for the batch kernel.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(super) struct BatchGroup {
    codes: [i8; GROUP_CODES],
    /// Lane = block: its query scale, 4 times.
    scales: [i32; 16],
    /// Lane = block: its query code sum, 4 times.
    sums: [i32; 16],
}

/// `[g * queries.len() + q]`: block group `g` of query `q`.
pub(super) fn pack(queries: &[&RowQuery]) -> Vec<BatchGroup> {
    let ng = queries[0].groups().len();
    let mut table = Vec::with_capacity(ng * queries.len());
    for g in 0..ng {
        for q in queries {
            let q = &q.groups()[g];
            let [sc0, sc1, sc2, sc3] = SCALE_AT.map(|at| q.scales[at]);
            let [su0, su1, su2, su3] = SUM_AT.map(|at| q.scaled_sums[at + 1]);
            table.push(BatchGroup {
                codes: q.codes,
                scales: [
                    sc0, sc0, sc0, sc0, sc1, sc1, sc1, sc1, sc2, sc2, sc2, sc2, sc3, sc3, sc3, sc3,
                ],
                sums: [
                    su0, su0, su0, su0, su1, su1, su1, su1, su2, su2, su2, su2, su3, su3, su3, su3,
                ],
            });
        }
    }
    table
}

/// Orders that take the zero points and the steps of [`metas_of`] to lane = block, dword = doc.
#[target_feature(enable = "avx512f")]
#[inline]
fn meta_orders() -> (__m512i, __m512i) {
    let zps = _mm512_setr_epi32(0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27);
    (
        zps,
        _mm512_add_epi32(zps, _mm512_set1_epi32(GROUP_BLOCKS as i32)),
    )
}

/// The metadata of group `g` of 4 docs, one doc per lane.
///
/// # Safety
/// `at(0..4)` are docs of more than `g` groups.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn metas_of(at: &impl Fn(usize) -> (*const u8, *const i16), g: usize) -> __m512i {
    // SAFETY: the caller's contract.
    let meta = |d: usize| unsafe { _mm_loadu_si128(at(d).1.add(g * GROUP_METAS).cast()) };
    let z = _mm512_castsi128_si512(meta(0));
    let z = _mm512_inserti32x4::<1>(z, meta(1));
    let z = _mm512_inserti32x4::<2>(z, meta(2));
    _mm512_inserti32x4::<3>(z, meta(3))
}

/// 4 docs against `Q` queries modulo `2^32`: `sums[q][i]` is the sum over the groups, lane = block
/// of a group, dword = doc. The query scale is factored out of the block term,
/// `scale * (step * dot + zp * sum)`; `vpdpwssd` adds `zp * sum` exactly, because the zero point is
/// zero-extended and `|sum| <= 32 * 128`. Hints the lines `ahead(0..ng * HINTS)`.
///
/// # Safety
/// `at(0..4)` are the codes and metadata of docs of `ng` groups and `t` holds `ng * Q`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn four<const Q: usize>(
    ng: usize,
    at: impl Fn(usize) -> (*const u8, *const i16),
    ahead: impl Fn(usize) -> *const u8,
    t: *const BatchGroup,
    sums: &mut [[__m512i; TILE_DOCS / DOCS]; Q],
    i: usize,
) {
    let zero = _mm512_setzero_si512();
    let (zp_order, step_order) = meta_orders();
    let mut acc = [zero; Q];
    for g in 0..ng {
        for l in 0..HINTS {
            hint(ahead(g * HINTS + l));
        }
        // SAFETY: `g < ng`.
        unsafe {
            // No `array::from_fn`: a closure with these features is not inlined through it.
            let load =
                |d: usize, i: usize| _mm512_loadu_si512(at(d).0.add(g * GROUP_CODES + i).cast());
            let lo = [load(0, 0), load(1, 0), load(2, 0), load(3, 0)];
            let hi = [load(0, 64), load(1, 64), load(2, 64), load(3, 64)];
            let z = metas_of(&at, g);
            let zps = _mm512_maskz_permutexvar_epi16(0x5555_5555, zp_order, z);
            let steps = _mm512_maskz_permutexvar_epi16(0x5555_5555, step_order, z);
            for (q, acc) in acc.iter_mut().enumerate() {
                let e = &*t.add(g * Q + q);
                let ql = _mm512_load_si512(e.codes.as_ptr().cast());
                let qh = _mm512_load_si512(e.codes.as_ptr().add(64).cast());
                // Lane = block, 4 partial sums each.
                let dp =
                    |d: usize| _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, lo[d], ql), hi[d], qh);
                let dot = fold_partials(dp(0), dp(1), dp(2), dp(3));
                let sums = _mm512_load_si512(e.sums.as_ptr().cast());
                let term = _mm512_dpwssd_epi32(_mm512_mullo_epi32(dot, steps), zps, sums);
                let scales = _mm512_load_si512(e.scales.as_ptr().cast());
                *acc = _mm512_add_epi32(*acc, _mm512_mullo_epi32(term, scales));
            }
        }
    }
    for (sums, acc) in sums.iter_mut().zip(acc) {
        sums[i] = acc;
    }
}

/// Lane `i`, dword `j`: the sum of lane `i` of input `j`.
#[target_feature(enable = "avx512f")]
#[inline]
fn fold_partials(z0: __m512i, z1: __m512i, z2: __m512i, z3: __m512i) -> __m512i {
    let a = _mm512_add_epi32(_mm512_unpacklo_epi32(z0, z1), _mm512_unpackhi_epi32(z0, z1));
    let b = _mm512_add_epi32(_mm512_unpacklo_epi32(z2, z3), _mm512_unpackhi_epi32(z2, z3));
    _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b))
}

/// Lane `j`: the sum of the 4 lanes of input `j`.
#[target_feature(enable = "avx512f")]
#[inline]
fn fold_lanes(z0: __m512i, z1: __m512i, z2: __m512i, z3: __m512i) -> __m512i {
    let pair = |x, y| {
        _mm512_add_epi32(
            _mm512_shuffle_i32x4::<0x88>(x, y),
            _mm512_shuffle_i32x4::<0xDD>(x, y),
        )
    };
    pair(pair(z0, z1), pair(z2, z3))
}

/// The largest `i32` of each input.
#[target_feature(enable = "avx512f")]
#[inline]
fn max_of_each(z0: __m512i, z1: __m512i, z2: __m512i, z3: __m512i) -> __m128i {
    let pair = |x, y| {
        _mm512_max_epi32(
            _mm512_shuffle_i32x4::<0x88>(x, y),
            _mm512_shuffle_i32x4::<0xDD>(x, y),
        )
    };
    // Lane = input.
    let m = pair(pair(z0, z1), pair(z2, z3));
    let m = _mm512_max_epi32(m, _mm512_unpackhi_epi64(m, m));
    let m = _mm512_max_epi32(m, _mm512_srli_epi64::<32>(m));
    _mm512_castsi512_si128(_mm512_permutexvar_epi32(
        _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        m,
    ))
}

/// The scores of query `q` go to `vals[q][..count]`, the largest of each [`TILE_DOCS`] of them to
/// `tops[q]`.
///
/// # Safety
/// The CPU has the features, `t` is [`pack`] of `nq` queries with the rows' groups, the first
/// `count <= MAX_DOCS` of `docs` are docs.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn batch(
    rows: &RowCodes<'_>,
    t: &[BatchGroup],
    nq: usize,
    docs: Docs<'_>,
    count: usize,
    vals: &mut [[i64; MAX_DOCS]; MAX_BATCH_Q],
    tops: &mut [Tops; MAX_BATCH_Q],
) {
    // SAFETY (all arms): the caller's contract.
    unsafe {
        match nq {
            2 => batch_q::<2>(rows, t, docs, count, vals, tops),
            3 => batch_q::<3>(rows, t, docs, count, vals, tops),
            4 => batch_q::<4>(rows, t, docs, count, vals, tops),
            5 => batch_q::<5>(rows, t, docs, count, vals, tops),
            6 => batch_q::<6>(rows, t, docs, count, vals, tops),
            7 => batch_q::<7>(rows, t, docs, count, vals, tops),
            _ => batch_q::<8>(rows, t, docs, count, vals, tops),
        }
    }
}

/// # Safety
/// As [`batch`] for `Q` queries.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline(never)]
unsafe fn batch_q<const Q: usize>(
    rows: &RowCodes<'_>,
    t: &[BatchGroup],
    docs: Docs<'_>,
    count: usize,
    vals: &mut [[i64; MAX_DOCS]; MAX_BATCH_Q],
    tops: &mut [Tops; MAX_BATCH_Q],
) {
    let ng = rows.n_groups;
    assert!(t.len() == ng * Q);
    let (nc, nm) = (ng * GROUP_CODES, ng * GROUP_METAS);
    let far = AHEAD.max(DOCS + BATCH_AHEAD.div_ceil(nc));
    // Its lanes sum to the least score.
    let none = _mm512_zextsi128_si512(_mm_set1_epi32(i32::MIN));
    let mut accs = [[none; TILE_DOCS / DOCS]; Q];
    for (tile, j) in (0..count).step_by(TILE_DOCS).enumerate() {
        if count - j < TILE_DOCS {
            accs = [[none; TILE_DOCS / DOCS]; Q];
        }
        for i in 0..(count - j).min(TILE_DOCS).div_ceil(DOCS) {
            let j = j + i * DOCS;
            match docs {
                Docs::From(s) if count - j >= DOCS => {
                    let (c, m) = rows.at(s + j);
                    hint_metas(m.wrapping_add(far * nm), DOCS * nm);
                    let at = |d| (c.wrapping_add(d * nc), m.wrapping_add(d * nm));
                    let line = |l: usize| match Q {
                        // Address order: few queries are limited by memory.
                        ..=4 => l * 64,
                        // Doc by doc in each group.
                        _ => l / HINTS * GROUP_CODES + l / 2 % DOCS * nc + l % 2 * 64,
                    };
                    let ahead = |l| c.wrapping_add(far * nc + line(l));
                    // SAFETY: the 4 docs are in range.
                    unsafe { four(ng, at, ahead, t.as_ptr(), &mut accs, i) };
                }
                _ => {
                    // A short last step repeats its last doc.
                    let of = |j: usize| match docs {
                        Docs::From(s) => rows.at(s + j.min(count - 1)),
                        Docs::Ids(ids) => rows.at(ids[j.min(count - 1)]),
                    };
                    let next = |j: usize| match docs {
                        Docs::From(s) => rows.at(s + j),
                        Docs::Ids(ids) => rows.at(hinted(ids, j)),
                    };
                    let at = [0, 1, 2, 3].map(|d| of(j + d));
                    let pc = [0, 1, 2, 3].map(|d| {
                        let (pc, pm) = next(j + AHEAD + d);
                        hint_doc_metas(pm, nm);
                        pc
                    });
                    let ahead = |l| line_of(pc, l);
                    // SAFETY: the pointers are those of docs.
                    unsafe { four(ng, |d| at[d], ahead, t.as_ptr(), &mut accs, i) };
                }
            }
        }
        let mut sums = [none; MAX_BATCH_Q];
        for q in 0..Q {
            // Dword = doc.
            let s = fold_lanes(accs[q][0], accs[q][1], accs[q][2], accs[q][3]);
            sums[q] = s;
            let out: &mut [i64] = &mut vals[q][j..j + TILE_DOCS];
            let (out, hi) = (out.as_mut_ptr(), _mm512_extracti64x4_epi64::<1>(s));
            // SAFETY: `out` has 16 elements.
            unsafe {
                let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(s));
                _mm512_storeu_si512(out.cast(), lo);
                _mm512_storeu_si512(out.add(8).cast(), _mm512_cvtepi32_epi64(hi));
            }
        }
        for q0 in (0..Q).step_by(4) {
            let m = max_of_each(sums[q0], sums[q0 + 1], sums[q0 + 2], sums[q0 + 3]);
            let mut top = [0i32; 4];
            // SAFETY: `top` has 16 bytes.
            unsafe { _mm_storeu_si128(top.as_mut_ptr().cast(), m) };
            for (tops, top) in tops[q0..].iter_mut().zip(top) {
                tops[tile] = i64::from(top);
            }
        }
    }
}

/// # Safety
/// The CPU has the features, `id` is a doc, and `q` and `q_sums` have the rows' groups.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn value_i16(rows: &RowCodes<'_>, id: usize, q: &[i16], q_sums: &[i32]) -> i64 {
    let (c, m) = rows.at(id);
    let blocks = q.as_chunks::<BLOCK_SIZE>().0;
    let full_groups = q_sums.len() / GROUP_BLOCKS;
    let mut acc = _mm256_setzero_si256();
    for g in 0..full_groups {
        // SAFETY: group `g` lies in `rows`, `q`, and `q_sums`.
        unsafe {
            let cg = c.add(g * GROUP_CODES);
            let madd = |k: usize| {
                let ck = cg.add(k * HALF);
                let half = _mm256_castsi128_si256(_mm_loadu_si128(ck.cast()));
                let codes = _mm256_inserti128_si256::<1>(
                    half,
                    _mm_loadu_si128(ck.add(GROUP_CODES / 2).cast()),
                );
                let qk = blocks.get_unchecked(g * GROUP_BLOCKS + k).as_ptr();
                _mm512_madd_epi16(_mm512_cvtepu8_epi16(codes), _mm512_loadu_si512(qk.cast()))
            };
            // `32 * 255 * 32768 < 2^31`: each block dot fits `i32`.
            let p = fold_partials(madd(0), madd(1), madd(2), madd(3));
            let p256 =
                _mm256_add_epi32(_mm512_castsi512_si256(p), _mm512_extracti64x4_epi64::<1>(p));
            let dots = _mm_add_epi32(
                _mm256_castsi256_si128(p256),
                _mm256_extracti128_si256::<1>(p256),
            );
            let meta = _mm_loadu_si128(m.add(g * GROUP_METAS).cast());
            let zps = _mm256_cvtepi16_epi64(meta);
            let steps = _mm256_cvtepu16_epi64(_mm_unpackhi_epi64(meta, meta));
            let sums = _mm256_cvtepi32_epi64(_mm_loadu_si128(
                q_sums.as_ptr().add(g * GROUP_BLOCKS).cast(),
            ));
            let dots64 = _mm256_cvtepi32_epi64(dots);
            acc = _mm256_add_epi64(
                acc,
                _mm256_add_epi64(_mm256_mul_epi32(zps, sums), _mm256_mul_epi32(steps, dots64)),
            );
        }
    }
    let s = _mm_add_epi64(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    let mut v = _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s)));
    for b in full_groups * GROUP_BLOCKS..q_sums.len() {
        // SAFETY: block `b` lies in the doc's groups; `blocks[b]` has 32 values.
        unsafe {
            let cb = c.add(super::code_offset(b, 0));
            let half = _mm256_castsi128_si256(_mm_loadu_si128(cb.cast()));
            let codes =
                _mm256_inserti128_si256::<1>(half, _mm_loadu_si128(cb.add(GROUP_CODES / 2).cast()));
            let dot = _mm512_reduce_add_epi32(_mm512_madd_epi16(
                _mm512_cvtepu8_epi16(codes),
                _mm512_loadu_si512(blocks[b].as_ptr().cast()),
            ));
            let mb = m.add(zp_offset(b));
            v += i64::from(*mb) * i64::from(q_sums[b])
                + i64::from(*mb.add(GROUP_BLOCKS) as u16) * i64::from(dot);
        }
    }
    v
}

const _: () = assert!(HALF == 16);

/// [`super::tile_tops`] with 512-bit integer maximums.
#[target_feature(enable = "avx512f,avx512vl")]
pub(super) fn tile_tops(vals: &[i64]) -> Tops {
    let mut tops = [i64::MIN; MAX_DOCS / TILE_DOCS];
    let (tiles, rest) = vals.as_chunks::<TILE_DOCS>();
    for (top, tile) in tops.iter_mut().zip(tiles) {
        // SAFETY: `tile` holds `TILE_DOCS == 16` `i64`s.
        unsafe {
            let a = _mm512_loadu_si512(tile.as_ptr().cast());
            let b = _mm512_loadu_si512(tile.as_ptr().add(8).cast());
            *top = _mm512_reduce_max_epi64(_mm512_max_epi64(a, b));
        }
    }
    if let Some(top) = tops.get_mut(tiles.len()) {
        *top = rest.iter().fold(i64::MIN, |m, &v| m.max(v));
    }
    tops
}
