//! AVX2 kernels.

use super::{
    BLOCK_SIZE, Docs, GROUP_BLOCKS, GROUP_CODES, GROUP_METAS, HALF, MAX_BATCH_Q, MAX_DOCS,
};
use super::{GATHER_AHEAD, QueryGroup, RowCodes, RowQuery, hinted, zp_offset};
use core::arch::x86_64::{
    _MM_HINT_T0, _mm_add_epi32, _mm_add_epi64, _mm_cvtsi128_si32, _mm_cvtsi128_si64,
    _mm_load_si128, _mm_loadu_si128, _mm_prefetch, _mm_shuffle_epi32, _mm_unpackhi_epi64,
    _mm256_add_epi32, _mm256_add_epi64, _mm256_blendv_epi8, _mm256_castsi256_si128,
    _mm256_cmpgt_epi64, _mm256_cvtepi8_epi16, _mm256_cvtepi16_epi64, _mm256_cvtepi32_epi64,
    _mm256_cvtepu8_epi16, _mm256_cvtepu16_epi64, _mm256_extracti128_si256, _mm256_hadd_epi32,
    _mm256_load_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_mul_epi32,
    _mm256_permute4x64_epi64, _mm256_setzero_si256, _mm256_storeu_si256,
};

/// How far ahead of the codes being scored a scan hints.
const SCAN_AHEAD: usize = 2048;

/// Queries that share one pass over a doc.
const PASS_Q: usize = 4;

#[inline(always)]
fn hint(p: *const u8) {
    // SAFETY: a hint may name any address.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) };
}

/// One doc against `Q` queries, exact in `i64`; hints the same offsets of the codes at `ahead`.
///
/// # Safety
/// `c`, `m` and each of `qs` hold `ng` groups.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn one<const Q: usize>(
    ng: usize,
    c: *const u8,
    m: *const i16,
    qs: [*const QueryGroup; Q],
    ahead: *const u8,
) -> [i64; Q] {
    let mut acc = [_mm256_setzero_si256(); Q];
    for g in 0..ng {
        hint(ahead.wrapping_add(g * GROUP_CODES));
        hint(ahead.wrapping_add(g * GROUP_CODES + 64));
        // SAFETY: `g < ng`.
        unsafe {
            let c = c.add(g * GROUP_CODES);
            // No `array::from_fn`: a closure with these features is not inlined through it.
            let w = |i: usize| _mm256_cvtepu8_epi16(_mm_loadu_si128(c.add(i * HALF).cast()));
            let wide = [w(0), w(1), w(2), w(3), w(4), w(5), w(6), w(7)];
            let meta = _mm_loadu_si128(m.add(g * GROUP_METAS).cast());
            let zps = _mm256_cvtepi16_epi64(meta);
            // Steps of blocks 0, 2, 1, 3.
            let steps = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_cvtepu16_epi64(
                _mm_unpackhi_epi64(meta, meta),
            ));
            for (acc, q) in acc.iter_mut().zip(qs) {
                let q = &*q.add(g);
                let part = |i: usize| {
                    let q =
                        _mm256_cvtepi8_epi16(_mm_load_si128(q.codes.as_ptr().add(i * HALF).cast()));
                    _mm256_madd_epi16(wide[i], q)
                };
                let block = |k: usize| _mm256_add_epi32(part(k), part(k + GROUP_BLOCKS));
                let s = _mm256_hadd_epi32(
                    _mm256_hadd_epi32(block(0), block(2)),
                    _mm256_hadd_epi32(block(1), block(3)),
                );
                // Dots of blocks 0, 2, 1, 3.
                let dot =
                    _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
                let weight = _mm256_mul_epi32(steps, _mm256_load_si256(q.scales.as_ptr().cast()));
                let zp = _mm256_mul_epi32(zps, _mm256_load_si256(q.scaled_sums.as_ptr().cast()));
                let term = _mm256_mul_epi32(_mm256_cvtepi32_epi64(dot), weight);
                *acc = _mm256_add_epi64(*acc, _mm256_add_epi64(term, zp));
            }
        }
    }
    let mut v = [0i64; Q];
    for (v, acc) in v.iter_mut().zip(acc) {
        let s = _mm_add_epi64(
            _mm256_castsi256_si128(acc),
            _mm256_extracti128_si256::<1>(acc),
        );
        *v = _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s)));
    }
    v
}

/// # Safety
/// The CPU has AVX2, `start..start + out.len()` are docs and `q` has the rows' groups.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn values(rows: &RowCodes<'_>, q: &RowQuery, start: usize, out: &mut [i64]) {
    let q = [q.groups().as_ptr()];
    for (i, o) in out.iter_mut().enumerate() {
        let (c, m) = rows.at(start + i);
        // SAFETY: a doc in range.
        [*o] = unsafe { one(rows.n_groups, c, m, q, c.wrapping_add(SCAN_AHEAD)) };
    }
}

/// # Safety
/// The CPU has AVX2, `ids[..out.len()]` are docs and `q` has the rows' groups.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn gather_values(
    rows: &RowCodes<'_>,
    q: &RowQuery,
    ids: &[usize],
    out: &mut [i64],
) {
    let q = [q.groups().as_ptr()];
    for (j, o) in out.iter_mut().enumerate() {
        let (pc, pm) = rows.at(hinted(ids, j + GATHER_AHEAD));
        hint(pm.cast());
        let (c, m) = rows.at(ids[j]);
        // SAFETY: `ids[j]` is a doc.
        [*o] = unsafe { one(rows.n_groups, c, m, q, pc) };
    }
}

/// # Safety
/// The CPU has AVX2, `queries` have the rows' groups, the first `count <= MAX_DOCS` of `docs` are
/// docs.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn batch(
    rows: &RowCodes<'_>,
    queries: &[&RowQuery],
    docs: Docs<'_>,
    count: usize,
    vals: &mut [[i64; MAX_DOCS]; MAX_BATCH_Q],
) {
    let ng = rows.n_groups;
    for j in 0..count {
        let (id, next) = match docs {
            Docs::From(s) => (s + j, s + j + 2),
            Docs::Ids(ids) => (ids[j], hinted(ids, j + 2)),
        };
        let ((c, m), (pc, pm)) = (rows.at(id), rows.at(next));
        hint(pm.cast());
        for (qs, vals) in queries.chunks(PASS_Q).zip(vals.chunks_mut(PASS_Q)) {
            let q = |i: usize| qs[i].groups().as_ptr();
            // SAFETY (all arms): `id` is a doc.
            unsafe {
                match qs.len() {
                    1 => put(vals, j, one(ng, c, m, [q(0)], pc)),
                    2 => put(vals, j, one(ng, c, m, [q(0), q(1)], pc)),
                    3 => put(vals, j, one(ng, c, m, [q(0), q(1), q(2)], pc)),
                    _ => put(vals, j, one(ng, c, m, [q(0), q(1), q(2), q(3)], pc)),
                }
            }
        }
    }
}

#[inline(always)]
fn put<const Q: usize>(vals: &mut [[i64; MAX_DOCS]], j: usize, v: [i64; Q]) {
    for (vals, v) in vals.iter_mut().zip(v) {
        vals[j] = v;
    }
}

/// # Safety
/// The CPU has AVX2, `id` is a doc, and `q` and `q_sums` have the rows' groups.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn value_i16(rows: &RowCodes<'_>, id: usize, q: &[i16], q_sums: &[i32]) -> i64 {
    let (c, m) = rows.at(id);
    let mut v = 0i64;
    for (b, (q, &sum)) in q.as_chunks::<BLOCK_SIZE>().0.iter().zip(q_sums).enumerate() {
        // SAFETY: block `b` lies in the doc's groups; `q` has 32 values.
        unsafe {
            let c = c.add(super::code_offset(b, 0));
            let part = |h: usize| {
                let c = _mm256_cvtepu8_epi16(_mm_loadu_si128(c.add(h * (GROUP_CODES / 2)).cast()));
                _mm256_madd_epi16(c, _mm256_loadu_si256(q.as_ptr().add(h * HALF).cast()))
            };
            // `32 * 255 * 32768 < 2^31`.
            let s = _mm256_add_epi32(part(0), part(1));
            let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
            let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
            let dot = _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<1>(s)));
            let m = m.add(zp_offset(b));
            v += i64::from(*m) * i64::from(sum)
                + i64::from(*m.add(GROUP_BLOCKS) as u16) * i64::from(dot);
        }
    }
    v
}

/// [`super::tile_tops`] with 256-bit signed comparisons.
#[target_feature(enable = "avx2")]
pub(super) fn tile_tops(vals: &[i64]) -> [i64; MAX_DOCS / super::TILE_DOCS] {
    let mut tops = [i64::MIN; MAX_DOCS / super::TILE_DOCS];
    let (tiles, rest) = vals.as_chunks::<{ super::TILE_DOCS }>();
    let max4 = |a, b| _mm256_blendv_epi8(b, a, _mm256_cmpgt_epi64(a, b));
    for (top, tile) in tops.iter_mut().zip(tiles) {
        // SAFETY: `tile` holds `TILE_DOCS == 16` `i64`s.
        unsafe {
            let p = tile.as_ptr();
            let a = max4(
                _mm256_loadu_si256(p.cast()),
                _mm256_loadu_si256(p.add(4).cast()),
            );
            let b = max4(
                _mm256_loadu_si256(p.add(8).cast()),
                _mm256_loadu_si256(p.add(12).cast()),
            );
            let m = max4(a, b);
            let mut lanes = [0i64; 4];
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), m);
            *top = lanes[0].max(lanes[1]).max(lanes[2].max(lanes[3]));
        }
    }
    if let Some(top) = tops.get_mut(tiles.len()) {
        *top = rest.iter().fold(i64::MIN, |m, &v| m.max(v));
    }
    tops
}
