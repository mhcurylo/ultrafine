//! AVX-512 kernels. The Stage-1 ones need VNNI; `value_i16` needs only F and BW.

use super::{
    BLOCK_SIZE, Docs, GROUP_BLOCKS, GROUP_CODES, GROUP_METAS, HALF, MAX_BATCH_Q, MAX_DOCS,
};
use super::{GATHER_AHEAD, QueryGroup, RowCodes, RowQuery, SCALE_AT, SUM_AT, hinted, zp_offset};
use core::arch::x86_64::{
    __m128i, __m512i, _MM_HINT_T0, _mm_add_epi64, _mm_cvtsi128_si64, _mm_loadu_si128, _mm_prefetch,
    _mm_unpackhi_epi64, _mm256_add_epi32, _mm256_add_epi64, _mm256_castsi128_si256,
    _mm256_castsi256_si128, _mm256_cvtepi16_epi64, _mm256_cvtepi32_epi64, _mm256_extracti128_si256,
    _mm256_inserti128_si256, _mm256_load_si256, _mm256_maskz_loadu_epi32,
    _mm256_maskz_permutexvar_epi16, _mm256_mul_epi32, _mm256_setr_epi16, _mm256_setzero_si256,
    _mm256_srli_epi64, _mm256_storeu_si256, _mm256_unpackhi_epi64, _mm256_unpacklo_epi64,
    _mm512_add_epi32, _mm512_add_epi64, _mm512_castsi128_si512, _mm512_castsi512_si128,
    _mm512_castsi512_si256, _mm512_cvtepu8_epi16, _mm512_cvtepu32_epi64, _mm512_dpbusd_epi32,
    _mm512_dpwssd_epi32, _mm512_extracti32x4_epi32, _mm512_extracti64x4_epi64, _mm512_inserti32x4,
    _mm512_load_si512, _mm512_loadu_si512, _mm512_madd_epi16, _mm512_mask_storeu_epi64,
    _mm512_maskz_loadu_epi64, _mm512_maskz_permutexvar_epi16, _mm512_mul_epu32, _mm512_mullo_epi32,
    _mm512_permutex2var_epi64, _mm512_reduce_add_epi32, _mm512_set1_epi32, _mm512_set1_epi64,
    _mm512_setr_epi32, _mm512_setr_epi64, _mm512_setzero_si512, _mm512_shuffle_i32x4,
    _mm512_unpackhi_epi32, _mm512_unpackhi_epi64, _mm512_unpacklo_epi32, _mm512_unpacklo_epi64,
};

/// How far ahead of the codes being scored a scan for one query hints.
const SCAN_AHEAD: usize = 2048;

/// Docs scored together by the batch kernel.
const DOCS: usize = 4;

/// Docs between the ones a batch scores and the ones it hints.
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

/// # Safety
/// The CPU has the features, `start..start + out.len()` are docs and `q` has the rows' groups.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn values(rows: &RowCodes<'_>, q: &RowQuery, start: usize, out: &mut [i64]) {
    let ng = rows.n_groups;
    let q = q.groups().as_ptr();
    let (mut c, mut m) = rows.at(start);
    let metas_ahead = SCAN_AHEAD.div_ceil(ng * GROUP_CODES) * ng * GROUP_METAS;
    for o in out {
        hint_metas(m.wrapping_add(metas_ahead), ng * GROUP_METAS);
        // SAFETY: `c` and `m` are those of a doc in range.
        *o = unsafe { one(ng, c, m, q, c.wrapping_add(SCAN_AHEAD)) };
        (c, m) = (
            c.wrapping_add(ng * GROUP_CODES),
            m.wrapping_add(ng * GROUP_METAS),
        );
    }
}

/// # Safety
/// The CPU has the features, `ids[..out.len()]` are docs and `q` has the rows' groups.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) unsafe fn gather_values(
    rows: &RowCodes<'_>,
    q: &RowQuery,
    ids: &[usize],
    out: &mut [i64],
) {
    let ng = rows.n_groups;
    let q = q.groups().as_ptr();
    for (j, o) in out.iter_mut().enumerate() {
        let (pc, pm) = rows.at(hinted(ids, j + GATHER_AHEAD));
        hint_metas(pm, ng * GROUP_METAS);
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
            let scale = |i: usize| q.scales[SCALE_AT[i / 4]];
            table.push(BatchGroup {
                codes: q.codes,
                scales: core::array::from_fn(scale),
                // A block past the query's last one has scale 0.
                sums: core::array::from_fn(|i| q.scaled_sums[SUM_AT[i / 4]] / scale(i).max(1)),
            });
        }
    }
    table
}

/// 4 docs against `Q` queries modulo `2^32`; the score of doc `d` for query `q` goes to
/// `vals[q][j + d]`. The query scale is factored out of the block term,
/// `scale * (step * dot + zp * sum)`; `vpdpwssd` adds `zp * sum` exactly, because the zero point is
/// zero-extended and `|sum| <= 32 * 128`. Hints the same offsets of the codes at `ahead`.
///
/// # Safety
/// `c` and `m` hold `ng` groups each, `t` holds `ng * Q`, and `j + 4 <= MAX_DOCS`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn four<const Q: usize>(
    ng: usize,
    c: [*const u8; DOCS],
    m: [*const i16; DOCS],
    ahead: [*const u8; DOCS],
    t: *const BatchGroup,
    j: usize,
    vals: &mut [[i64; MAX_DOCS]; MAX_BATCH_Q],
) {
    let zero = _mm512_setzero_si512();
    // From lane = doc to lane = block, dword = doc.
    let zp_order = _mm512_setr_epi32(0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27);
    let step_order = _mm512_add_epi32(zp_order, _mm512_set1_epi32(GROUP_BLOCKS as i32));
    let mut acc = [zero; Q];
    for g in 0..ng {
        for p in ahead {
            hint(p.wrapping_add(g * GROUP_CODES));
            hint(p.wrapping_add(g * GROUP_CODES + 64));
        }
        // SAFETY: `g < ng`.
        unsafe {
            // No `array::from_fn`: a closure with these features is not inlined through it.
            let load =
                |d: usize, at: usize| _mm512_loadu_si512(c[d].add(g * GROUP_CODES + at).cast());
            let lo = [load(0, 0), load(1, 0), load(2, 0), load(3, 0)];
            let hi = [load(0, 64), load(1, 64), load(2, 64), load(3, 64)];
            let meta = |d: usize| _mm_loadu_si128(m[d].add(g * GROUP_METAS).cast());
            let z = _mm512_castsi128_si512(meta(0));
            let z = _mm512_inserti32x4::<1>(z, meta(1));
            let z = _mm512_inserti32x4::<2>(z, meta(2));
            let z = _mm512_inserti32x4::<3>(z, meta(3));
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
    for q0 in (0..Q).step_by(4) {
        let a = |i: usize| if q0 + i < Q { acc[q0 + i] } else { zero };
        // Lane = query, dword = doc.
        let f = fold_lanes(a(0), a(1), a(2), a(3));
        let mut put = |i: usize, x: __m128i| {
            if q0 + i < Q {
                let out: &mut [i64] = &mut vals[q0 + i][j..j + DOCS];
                // SAFETY: `out` has 4 elements.
                unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm256_cvtepi32_epi64(x)) };
            }
        };
        put(0, _mm512_castsi512_si128(f));
        put(1, _mm512_extracti32x4_epi32::<1>(f));
        put(2, _mm512_extracti32x4_epi32::<2>(f));
        put(3, _mm512_extracti32x4_epi32::<3>(f));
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
) {
    // SAFETY (all arms): the caller's contract.
    unsafe {
        match nq {
            2 => batch_q::<2>(rows, t, docs, count, vals),
            3 => batch_q::<3>(rows, t, docs, count, vals),
            4 => batch_q::<4>(rows, t, docs, count, vals),
            5 => batch_q::<5>(rows, t, docs, count, vals),
            6 => batch_q::<6>(rows, t, docs, count, vals),
            7 => batch_q::<7>(rows, t, docs, count, vals),
            _ => batch_q::<8>(rows, t, docs, count, vals),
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
) {
    let ng = rows.n_groups;
    assert!(t.len() == ng * Q);
    let (nc, nm) = (ng * GROUP_CODES, ng * GROUP_METAS);
    for j in (0..count).step_by(DOCS) {
        let (mut c, mut m, mut ahead) = (
            [core::ptr::null(); DOCS],
            [core::ptr::null(); DOCS],
            [core::ptr::null(); DOCS],
        );
        // A short last step repeats its last doc.
        let last = count - 1 - j;
        match docs {
            Docs::From(s) => {
                let (c0, m0) = rows.at(s + j);
                hint_metas(m0.wrapping_add(AHEAD * nm), DOCS * nm);
                for d in 0..DOCS {
                    c[d] = c0.wrapping_add(d.min(last) * nc);
                    m[d] = m0.wrapping_add(d.min(last) * nm);
                    ahead[d] = c0.wrapping_add((AHEAD + d) * nc);
                }
            }
            Docs::Ids(ids) => {
                for d in 0..DOCS {
                    (c[d], m[d]) = rows.at(ids[j + d.min(last)]);
                    let (pc, pm) = rows.at(hinted(ids, j + AHEAD + d));
                    ahead[d] = pc;
                    hint_metas(pm, nm);
                }
            }
        }
        // SAFETY: the pointers are those of docs, and `j + 4 <= MAX_DOCS`, a multiple of 4.
        unsafe { four::<Q>(ng, c, m, ahead, t.as_ptr(), j, vals) };
    }
}

/// # Safety
/// The CPU has the features, `id` is a doc, and `q` and `q_sums` have the rows' groups.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn value_i16(rows: &RowCodes<'_>, id: usize, q: &[i16], q_sums: &[i32]) -> i64 {
    let (c, m) = rows.at(id);
    let mut v = 0i64;
    for (b, (q, &sum)) in q.as_chunks::<BLOCK_SIZE>().0.iter().zip(q_sums).enumerate() {
        // SAFETY: block `b` lies in the doc's groups; `q` has 32 values.
        unsafe {
            let c = c.add(super::code_offset(b, 0));
            let half = _mm256_castsi128_si256(_mm_loadu_si128(c.cast()));
            let codes =
                _mm256_inserti128_si256::<1>(half, _mm_loadu_si128(c.add(GROUP_CODES / 2).cast()));
            // `32 * 255 * 32768 < 2^31`.
            let dot = _mm512_reduce_add_epi32(_mm512_madd_epi16(
                _mm512_cvtepu8_epi16(codes),
                _mm512_loadu_si512(q.as_ptr().cast()),
            ));
            let m = m.add(zp_offset(b));
            v += i64::from(*m) * i64::from(sum)
                + i64::from(*m.add(GROUP_BLOCKS) as u16) * i64::from(dot);
        }
    }
    v
}

const _: () = assert!(HALF == 16);
