//! `x86_64` AVX2 batch kernels.

use crate::simd::QUADS_PER_BLOCK;
use crate::simd::SUBTILE_BLOCK_BYTES;
use crate::simd::SUBTILE_DOCS;
use crate::simd::TILE_BLOCK_BYTES;
use crate::simd::TILE_DOCS;
use crate::simd::batch::BatchQuery;
use crate::simd::batch::MAX_BATCH_Q;

/// Writes up to `lanes` doc scores for one query into its output slice (with `err`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(in crate::simd) unsafe fn store_subtile_batch(
    vals: &[i64],
    lanes: usize,
    doc0: usize,
    out_pos: usize,
    q: &BatchQuery<'_>,
    r_l2: &[u32],
    d_hat_l2: &[u32],
    o: &mut [(i64, u64)],
) {
    unsafe {
        for (l, &v) in vals.iter().enumerate().take(lanes) {
            let doc_idx = doc0 + l;
            let err = q.q_res_l2 * (*d_hat_l2.get_unchecked(doc_idx) as u64)
                + q.q_l2 * (*r_l2.get_unchecked(doc_idx) as u64);
            *o.get_unchecked_mut(out_pos + l) = (v, err);
        }
    }
}

/// Pack query quad broadcasts for [`score_tiles_batch_avx2`]: `tbl[(q * n_blocks + b) * 8 + g]`
/// sign-extends query `q`'s quad `g` of block `b` to `i16` across the 4 docs of a sub-stripe.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_batch_avx2(
    n_blocks: usize,
    queries: &[BatchQuery<'_>],
) -> Vec<core::arch::x86_64::__m256i> {
    use core::arch::x86_64::{_mm_set1_epi32, _mm256_cvtepi8_epi16};
    let mut tbl = Vec::with_capacity(queries.len() * n_blocks * QUADS_PER_BLOCK);
    for q in queries {
        for &quad in q.q_quads {
            tbl.push(_mm256_cvtepi8_epi16(_mm_set1_epi32(quad)));
        }
    }
    tbl
}

/// AVX2 batch, register-blocked across queries. Per (block, 4-doc sub-stripe) the 8 code quads
/// are widened to `i16` once and the zero-point / step lanes to `i64` once; each query then costs
/// 8 `vpmaddwd` against its precomputed broadcast table plus the shared epilogue. The arithmetic
/// is `subtile_dot_s_avx2` + `accum_subtile4_avx2` exactly (bit-identical), only regrouped.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn score_tiles_batch_avx2(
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
    tbl: &[core::arch::x86_64::__m256i],
    outs: &mut [&mut [(i64, u64)]],
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_add_epi32, _mm_castps_si128, _mm_castsi128_ps, _mm_loadl_epi64,
        _mm_loadu_si128, _mm_mullo_epi32, _mm_set1_epi32, _mm_shuffle_ps, _mm256_add_epi32,
        _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_cvtepi16_epi64,
        _mm256_cvtepi32_epi64, _mm256_cvtepu16_epi64, _mm256_extracti128_si256, _mm256_madd_epi16,
        _mm256_mul_epi32, _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_shuffle_epi32,
        _mm256_storeu_si256,
    };
    unsafe {
        let nq = queries.len();
        debug_assert_eq!(tbl.len(), nq * n_blocks * QUADS_PER_BLOCK);
        let mut acc = [[_mm256_setzero_si256(); SUBTILE_DOCS]; MAX_BATCH_Q];
        let mut vals = [0i64; SUBTILE_DOCS];
        for t in 0..n_tiles {
            let tile = start_tile + t;
            let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
            let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let out_off = t * TILE_DOCS;
            let take = (valid_docs - out_off).min(TILE_DOCS);
            let n_sub = take.div_ceil(SUBTILE_DOCS);
            for a in acc.iter_mut().take(nq) {
                *a = [_mm256_setzero_si256(); SUBTILE_DOCS];
            }
            for b in 0..n_blocks {
                for sub in 0..n_sub {
                    let p = tc.add(b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES);
                    let mut c = [_mm256_setzero_si256(); QUADS_PER_BLOCK];
                    for (g, cg) in c.iter_mut().enumerate() {
                        *cg =
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(g * 16) as *const __m128i));
                    }
                    let meta = b * TILE_DOCS + sub * SUBTILE_DOCS;
                    let steps_64 =
                        _mm256_cvtepu16_epi64(_mm_loadl_epi64(ts.add(meta) as *const __m128i));
                    let zps_64 =
                        _mm256_cvtepi16_epi64(_mm_loadl_epi64(tz.add(meta) as *const __m128i));
                    for (qi, q) in queries.iter().enumerate() {
                        let qt = tbl.as_ptr().add((qi * n_blocks + b) * QUADS_PER_BLOCK);
                        let mut p0 = _mm256_madd_epi16(c[0], *qt);
                        let mut p1 = _mm256_madd_epi16(c[1], *qt.add(1));
                        p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(c[2], *qt.add(2)));
                        p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(c[3], *qt.add(3)));
                        p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(c[4], *qt.add(4)));
                        p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(c[5], *qt.add(5)));
                        p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(c[6], *qt.add(6)));
                        p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(c[7], *qt.add(7)));
                        let pair_acc = _mm256_add_epi32(p0, p1);
                        let shuf = _mm256_shuffle_epi32(pair_acc, 0b10_11_00_01);
                        let summed = _mm256_add_epi32(pair_acc, shuf);
                        let lo = _mm_castsi128_ps(_mm256_castsi256_si128(summed));
                        let hi = _mm_castsi128_ps(_mm256_extracti128_si256::<1>(summed));
                        let dot_s = _mm_castps_si128(_mm_shuffle_ps(lo, hi, 0b10_00_10_00));
                        let d = _mm_mullo_epi32(
                            _mm_add_epi32(dot_s, _mm_set1_epi32(*q.bias_128.get_unchecked(b))),
                            _mm_set1_epi32(*q.q_scales.get_unchecked(b)),
                        );
                        let qsum_64 = _mm256_set1_epi64x(*q.qhat_sums.get_unchecked(b) as i64);
                        let prod_step = _mm256_mul_epi32(_mm256_cvtepi32_epi64(d), steps_64);
                        let prod_zp = _mm256_mul_epi32(zps_64, qsum_64);
                        let a = acc.get_unchecked_mut(qi).get_unchecked_mut(sub);
                        *a = _mm256_add_epi64(*a, _mm256_add_epi64(prod_step, prod_zp));
                    }
                }
            }
            for sub in 0..n_sub {
                let lane0 = sub * SUBTILE_DOCS;
                let lanes = (take - lane0).min(SUBTILE_DOCS);
                for (qi, (q, o)) in queries.iter().zip(outs.iter_mut()).enumerate() {
                    _mm256_storeu_si256(
                        vals.as_mut_ptr() as *mut __m256i,
                        *acc.get_unchecked(qi).get_unchecked(sub),
                    );
                    store_subtile_batch(
                        &vals,
                        lanes,
                        tile * TILE_DOCS + lane0,
                        out_off + lane0,
                        q,
                        r_l2,
                        d_hat_l2,
                        o,
                    );
                }
            }
        }
    }
}
