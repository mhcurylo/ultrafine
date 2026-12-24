//! AVX-512 (`avx512f` / `avx512bw` / `avx512vl` / `avx512vnni`) kernels, split out of `simd` so the
//! coverage gate can exclude exactly these on runners whose CPU cannot execute them.

#![allow(clippy::too_many_arguments)]

use super::avx2::accum_subtile4_avx2;
use super::batch::{
    BatchQuery, CentreSink, EpilogueWidth, MAX_BATCH_Q, TileCentres, TrackedSink,
    store_subtile_batch,
};
use super::gather::{
    PrefetchTarget, SPARSE_PF_DIST, collect_prefetch_targets, prefetch_doc_block,
    prefetch_tile_block,
};
use super::tile::{emit_tracked, is_dense_at, prefetch_read_l1};
use super::{
    QUADS_PER_BLOCK, SUBTILE_BLOCK_BYTES, SUBTILE_DOCS, SimdTier, TILE_BLOCK_BYTES, TILE_DOCS,
    TierKind,
};

/// How far ahead of the block being scored a full scan hints, in tile code bytes. Shorter leaves
/// Xeon 8581C waiting on DRAM; at 3 KiB, four EPYC 9B45 threads at the memory limit get slower.
const SCAN_PREFETCH_BYTES: usize = 2048;

/// Hint the codes and metadata `ahead` code bytes past block `b` of the tile at `tc` / `tz` / `ts`.
#[inline(always)]
fn prefetch_block_ahead(tc: *const i8, tz: *const i16, ts: *const u16, b: usize, ahead: usize) {
    // `wrapping_add`: near the end of the arrays the hinted addresses lie past them.
    let codes = tc.cast::<u8>().wrapping_add(b * TILE_BLOCK_BYTES + ahead);
    for line in 0..TILE_BLOCK_BYTES / 64 {
        prefetch_read_l1(codes.wrapping_add(line * 64));
    }
    // One 64-byte line of each metadata array covers two blocks.
    if b.is_multiple_of(2) {
        let meta = (b + ahead / TILE_BLOCK_BYTES) * TILE_DOCS;
        prefetch_read_l1(tz.wrapping_add(meta).cast());
        prefetch_read_l1(ts.wrapping_add(meta).cast());
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn dot_i16_i16_avx512(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_castsi512_si256, _mm512_cmpeq_epi32_mask,
        _mm512_cvtepi32_epi64, _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_madd_epi16,
        _mm512_reduce_add_epi64, _mm512_set1_epi32, _mm512_setzero_si512,
    };
    unsafe {
        let n = a.len();
        let mut i = 0usize;
        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let min_i32 = _mm512_set1_epi32(i32::MIN);
        let mut ovf_count: i64 = 0;
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        while i + 32 <= n {
            let a0 = _mm512_loadu_si512(pa.add(i) as *const __m512i);
            let b0 = _mm512_loadu_si512(pb.add(i) as *const __m512i);
            // Note: a_k*b_k + a_{k+1}*b_{k+1} overflows i32 iff both pairs are (-32768, -32768),
            // wrapping +2^31 uniquely to i32::MIN. Counting i32::MIN lanes restores exact i64.
            let prod = _mm512_madd_epi16(a0, b0);
            ovf_count += _mm512_cmpeq_epi32_mask(prod, min_i32).count_ones() as i64;
            let lo64 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(prod));
            let hi64 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(prod, 1));
            acc0 = _mm512_add_epi64(acc0, lo64);
            acc1 = _mm512_add_epi64(acc1, hi64);
            i += 32;
        }

        let mut total = _mm512_reduce_add_epi64(_mm512_add_epi64(acc0, acc1)) + (ovf_count << 32);
        while i < n {
            total += (a[i] as i64) * (b[i] as i64);
            i += 1;
        }
        total
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn dot_i16_le_bytes_avx512(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_castsi512_si256, _mm512_cmpeq_epi32_mask,
        _mm512_cvtepi32_epi64, _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_madd_epi16,
        _mm512_reduce_add_epi64, _mm512_set1_epi32, _mm512_setzero_si512,
    };
    unsafe {
        let n = q.len();
        let mut i = 0usize;
        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let min_i32 = _mm512_set1_epi32(i32::MIN);
        let mut ovf_count: i64 = 0;
        let pq = q.as_ptr();
        let pb = doc_le_bytes.as_ptr();

        while i + 32 <= n {
            let a0 = _mm512_loadu_si512(pq.add(i) as *const __m512i);
            let b0 = _mm512_loadu_si512(pb.add(i * 2) as *const __m512i);
            let prod = _mm512_madd_epi16(a0, b0);
            ovf_count += _mm512_cmpeq_epi32_mask(prod, min_i32).count_ones() as i64;
            let lo64 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(prod));
            let hi64 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(prod, 1));
            acc0 = _mm512_add_epi64(acc0, lo64);
            acc1 = _mm512_add_epi64(acc1, hi64);
            i += 32;
        }

        let mut total = _mm512_reduce_add_epi64(_mm512_add_epi64(acc0, acc1)) + (ovf_count << 32);
        while i < n {
            let v = i16::from_le_bytes([doc_le_bytes[i * 2], doc_le_bytes[i * 2 + 1]]);
            total += (q[i] as i64) * (v as i64);
            i += 1;
        }
        total
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
pub(super) unsafe fn m512_q_quads(
    q0: i32,
    q1: i32,
    q2: i32,
    q3: i32,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::{_mm_set1_epi32, _mm512_castsi128_si512, _mm512_inserti32x4};
    let mut v = _mm512_castsi128_si512(_mm_set1_epi32(q0));
    v = _mm512_inserti32x4::<1>(v, _mm_set1_epi32(q1));
    v = _mm512_inserti32x4::<2>(v, _mm_set1_epi32(q2));
    _mm512_inserti32x4::<3>(v, _mm_set1_epi32(q3))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
pub(super) unsafe fn subtile_dpbusd_avx512vnni(
    sub_ptr: *const i8,
    q_lo: core::arch::x86_64::__m512i,
    q_hi: core::arch::x86_64::__m512i,
    mask_80: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::{
        __m512i, _mm_add_epi32, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256,
        _mm512_castsi512_si256, _mm512_dpbusd_epi32, _mm512_extracti64x4_epi64, _mm512_loadu_si512,
        _mm512_setzero_si512, _mm512_xor_si512,
    };
    unsafe {
        let c_lo = _mm512_xor_si512(_mm512_loadu_si512(sub_ptr as *const __m512i), mask_80);
        let c_hi = _mm512_xor_si512(
            _mm512_loadu_si512(sub_ptr.add(64) as *const __m512i),
            mask_80,
        );
        let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c_lo, q_lo);
        let acc = _mm512_dpbusd_epi32(acc, c_hi, q_hi);
        let s256 = _mm256_add_epi32(
            _mm512_castsi512_si256(acc),
            _mm512_extracti64x4_epi64::<1>(acc),
        );
        _mm_add_epi32(
            _mm256_castsi256_si128(s256),
            _mm256_extracti128_si256::<1>(s256),
        )
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn score_tile_sdot_avx512vnni<const AHEAD: usize, const PF_ROLL: bool>(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    pf_self: bool,
    next_pf: &[PrefetchTarget],
    out: &mut [i64; TILE_DOCS],
) {
    use core::arch::x86_64::{
        __m256i, _mm_mullo_epi32, _mm_set1_epi32, _mm256_set1_epi64x, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm512_set1_epi8,
    };
    unsafe {
        let mask_80 = _mm512_set1_epi8(-128);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        let cp_base = tile_codes.as_ptr();
        let zp_base = tile_zps.as_ptr();
        let sp_base = tile_steps.as_ptr();
        let pf_dist = SPARSE_PF_DIST.min(n_blocks);
        let tail_start = n_blocks - pf_dist;

        for b in 0..n_blocks {
            let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
            let q_lo = m512_q_quads(qq[0], qq[1], qq[2], qq[3]);
            let q_hi = m512_q_quads(qq[4], qq[5], qq[6], qq[7]);

            let p0 = cp_base.add(b * TILE_BLOCK_BYTES);
            if AHEAD != 0 {
                prefetch_block_ahead(cp_base, zp_base, sp_base, b, AHEAD);
            }
            if PF_ROLL {
                if b < tail_start {
                    if pf_self {
                        prefetch_tile_block(cp_base, zp_base, sp_base, b + pf_dist);
                    }
                } else {
                    let nb = b - tail_start;
                    for t in next_pf {
                        prefetch_doc_block(t.cp, t.zp, t.sp, nb);
                    }
                }
            }
            let d0 = subtile_dpbusd_avx512vnni(p0, q_lo, q_hi, mask_80);
            let d1 = subtile_dpbusd_avx512vnni(p0.add(SUBTILE_BLOCK_BYTES), q_lo, q_hi, mask_80);
            let d2 =
                subtile_dpbusd_avx512vnni(p0.add(2 * SUBTILE_BLOCK_BYTES), q_lo, q_hi, mask_80);
            let d3 =
                subtile_dpbusd_avx512vnni(p0.add(3 * SUBTILE_BLOCK_BYTES), q_lo, q_hi, mask_80);

            let qscale_v = _mm_set1_epi32(q_scales[b]);
            let qsum_64 = _mm256_set1_epi64x(qhat_sums[b] as i64);
            let meta_off = b * TILE_DOCS;

            acc0 = accum_subtile4_avx2(
                acc0,
                _mm_mullo_epi32(d0, qscale_v),
                zp_base.add(meta_off),
                sp_base.add(meta_off),
                qsum_64,
            );
            acc1 = accum_subtile4_avx2(
                acc1,
                _mm_mullo_epi32(d1, qscale_v),
                zp_base.add(meta_off + 4),
                sp_base.add(meta_off + 4),
                qsum_64,
            );
            acc2 = accum_subtile4_avx2(
                acc2,
                _mm_mullo_epi32(d2, qscale_v),
                zp_base.add(meta_off + 8),
                sp_base.add(meta_off + 8),
                qsum_64,
            );
            acc3 = accum_subtile4_avx2(
                acc3,
                _mm_mullo_epi32(d3, qscale_v),
                zp_base.add(meta_off + 12),
                sp_base.add(meta_off + 12),
                qsum_64,
            );
        }

        let op = out.as_mut_ptr();
        _mm256_storeu_si256(op as *mut __m256i, acc0);
        _mm256_storeu_si256(op.add(4) as *mut __m256i, acc1);
        _mm256_storeu_si256(op.add(8) as *mut __m256i, acc2);
        _mm256_storeu_si256(op.add(12) as *mut __m256i, acc3);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn score_subtile4_sdot_avx512vnni<const PF_ROLL: bool>(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    pf_self: bool,
    next_pf: &[PrefetchTarget],
    out: &mut [i64; SUBTILE_DOCS],
) {
    use core::arch::x86_64::{
        __m256i, _mm_mullo_epi32, _mm_set1_epi32, _mm256_set1_epi64x, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm512_set1_epi8,
    };
    unsafe {
        let mask_80 = _mm512_set1_epi8(-128);
        let mut acc = _mm256_setzero_si256();
        let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES);
        let zp_base = tile_zps.as_ptr().add(sub * SUBTILE_DOCS);
        let sp_base = tile_steps.as_ptr().add(sub * SUBTILE_DOCS);
        let pf_dist = SPARSE_PF_DIST.min(n_blocks);
        let tail_start = n_blocks - pf_dist;

        for b in 0..n_blocks {
            if PF_ROLL {
                if b < tail_start {
                    if pf_self {
                        prefetch_doc_block(cp_base, zp_base, sp_base, b + pf_dist);
                    }
                } else {
                    let nb = b - tail_start;
                    for t in next_pf {
                        prefetch_doc_block(t.cp, t.zp, t.sp, nb);
                    }
                }
            }
            let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
            let q_lo = m512_q_quads(qq[0], qq[1], qq[2], qq[3]);
            let q_hi = m512_q_quads(qq[4], qq[5], qq[6], qq[7]);
            let d =
                subtile_dpbusd_avx512vnni(cp_base.add(b * TILE_BLOCK_BYTES), q_lo, q_hi, mask_80);
            let sd = _mm_mullo_epi32(d, _mm_set1_epi32(q_scales[b]));
            let qsum_64 = _mm256_set1_epi64x(qhat_sums[b] as i64);
            let meta_off = b * TILE_DOCS;
            acc = accum_subtile4_avx2(
                acc,
                sd,
                zp_base.add(meta_off),
                sp_base.add(meta_off),
                qsum_64,
            );
        }
        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc);
    }
}

/// Fold two 4-doc `dpbusd` accumulators into 8 `i32` dot sums `[d0..d7]` using 256-bit shuffles.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn dpbusd_pair_to_dot8(
    dp0: core::arch::x86_64::__m512i,
    dp1: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_permute2x128_si256, _mm512_castsi512_si256,
        _mm512_extracti64x4_epi64,
    };
    let s0 = _mm256_add_epi32(
        _mm512_castsi512_si256(dp0),
        _mm512_extracti64x4_epi64::<1>(dp0),
    );
    let s1 = _mm256_add_epi32(
        _mm512_castsi512_si256(dp1),
        _mm512_extracti64x4_epi64::<1>(dp1),
    );
    let lo = _mm256_permute2x128_si256::<0x20>(s0, s1);
    let hi = _mm256_permute2x128_si256::<0x31>(s0, s1);
    _mm256_add_epi32(lo, hi)
}

/// Score four isolated documents in parallel across arbitrary tiles using 4-doc vertical
/// `vpdpbusd` and rolling in-loop prefetch. When `I32` is true, accumulates modulo `2^32`
/// (exact when `EpilogueWidth::for_query == I32`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_4docs_sdot_avx512vnni<const I32: bool, const PF: bool>(
    n_blocks: usize,
    cp: [*const i8; 4],
    zp: [*const i16; 4],
    sp: [*const u16; 4],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    next_pf: &[PrefetchTarget],
    out: &mut [i64; SUBTILE_DOCS],
) {
    use core::arch::x86_64::{
        __m256i, _mm_add_epi32, _mm_cvtepu16_epi32, _mm_dpwssd_epi32, _mm_mullo_epi32,
        _mm_set_epi16, _mm_set_epi32, _mm_set1_epi32, _mm_setzero_si128, _mm256_add_epi32,
        _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cvtepi16_epi64, _mm256_cvtepi32_epi64,
        _mm256_cvtepu16_epi64, _mm256_extracti128_si256, _mm256_mul_epi32, _mm256_set_m128i,
        _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_storeu_si256, _mm512_castsi256_si512,
        _mm512_castsi512_si256, _mm512_dpbusd_epi32, _mm512_extracti64x4_epi64, _mm512_inserti64x4,
        _mm512_set1_epi8, _mm512_setzero_si512, _mm512_xor_si512,
    };
    unsafe {
        let mask_80 = _mm512_set1_epi8(-128);
        let zero512 = _mm512_setzero_si512();
        let mut acc32 = _mm_setzero_si128();
        let mut acc64 = _mm256_setzero_si256();
        let [cp0, cp1, cp2, cp3] = cp;
        let [zp0, zp1, zp2, zp3] = zp;
        let [sp0, sp1, sp2, sp3] = sp;
        let pf_dist = SPARSE_PF_DIST.min(n_blocks);
        let tail_start = n_blocks - pf_dist;

        macro_rules! score_block {
            ($b:expr) => {{
                let qq = &q_quads[$b * QUADS_PER_BLOCK..($b + 1) * QUADS_PER_BLOCK];
                let q_lo = m512_q_quads(qq[0], qq[1], qq[2], qq[3]);
                let q_hi = m512_q_quads(qq[4], qq[5], qq[6], qq[7]);

                let boff = $b * TILE_BLOCK_BYTES;
                let p0 = cp0.add(boff);
                let p1 = cp1.add(boff);
                let p2 = cp2.add(boff);
                let p3 = cp3.add(boff);

                macro_rules! load_quad {
                    ($off:expr) => {
                        _mm_set_epi32(
                            core::ptr::read_unaligned(p3.add($off) as *const i32),
                            core::ptr::read_unaligned(p2.add($off) as *const i32),
                            core::ptr::read_unaligned(p1.add($off) as *const i32),
                            core::ptr::read_unaligned(p0.add($off) as *const i32),
                        )
                    };
                }

                let c_lo = _mm512_xor_si512(
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_set_m128i(load_quad!(16), load_quad!(0))),
                        _mm256_set_m128i(load_quad!(48), load_quad!(32)),
                    ),
                    mask_80,
                );
                let c_hi = _mm512_xor_si512(
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_set_m128i(load_quad!(80), load_quad!(64))),
                        _mm256_set_m128i(load_quad!(112), load_quad!(96)),
                    ),
                    mask_80,
                );

                let dp = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero512, c_lo, q_lo), c_hi, q_hi);
                let s256 = _mm256_add_epi32(
                    _mm512_castsi512_si256(dp),
                    _mm512_extracti64x4_epi64::<1>(dp),
                );
                let dot4 = _mm_add_epi32(
                    _mm256_castsi256_si128(s256),
                    _mm256_extracti128_si256::<1>(s256),
                );

                let meta_off = $b * TILE_DOCS;
                let z4 = _mm_set_epi16(
                    0,
                    0,
                    0,
                    0,
                    *zp3.add(meta_off),
                    *zp2.add(meta_off),
                    *zp1.add(meta_off),
                    *zp0.add(meta_off),
                );
                let s4 = _mm_set_epi16(
                    0,
                    0,
                    0,
                    0,
                    *sp3.add(meta_off) as i16,
                    *sp2.add(meta_off) as i16,
                    *sp1.add(meta_off) as i16,
                    *sp0.add(meta_off) as i16,
                );

                if I32 {
                    let steps = _mm_cvtepu16_epi32(s4);
                    let zps = _mm_cvtepu16_epi32(z4);
                    let q_sum = *bias_128.get_unchecked($b) >> 7;
                    let term =
                        _mm_dpwssd_epi32(_mm_mullo_epi32(dot4, steps), zps, _mm_set1_epi32(q_sum));
                    let scale = _mm_set1_epi32(*q_scales.get_unchecked($b));
                    acc32 = _mm_add_epi32(acc32, _mm_mullo_epi32(term, scale));
                } else {
                    let sd = _mm_mullo_epi32(dot4, _mm_set1_epi32(*q_scales.get_unchecked($b)));
                    let qsum_64 = _mm256_set1_epi64x(*qhat_sums.get_unchecked($b) as i64);
                    let dots_64 = _mm256_cvtepi32_epi64(sd);
                    let steps_64 = _mm256_cvtepu16_epi64(s4);
                    let zps_64 = _mm256_cvtepi16_epi64(z4);
                    acc64 = _mm256_add_epi64(
                        acc64,
                        _mm256_add_epi64(
                            _mm256_mul_epi32(dots_64, steps_64),
                            _mm256_mul_epi32(zps_64, qsum_64),
                        ),
                    );
                }
            }};
        }

        if PF {
            for b in 0..tail_start {
                let pb = b + pf_dist;
                prefetch_doc_block(cp0, zp0, sp0, pb);
                prefetch_doc_block(cp1, zp1, sp1, pb);
                prefetch_doc_block(cp2, zp2, sp2, pb);
                prefetch_doc_block(cp3, zp3, sp3, pb);
                score_block!(b);
            }
            for b in tail_start..n_blocks {
                let nb = b - tail_start;
                for t in next_pf {
                    prefetch_doc_block(t.cp, t.zp, t.sp, nb);
                }
                score_block!(b);
            }
        } else {
            for b in 0..n_blocks {
                score_block!(b);
            }
        }

        if I32 {
            acc64 = _mm256_cvtepi32_epi64(acc32);
        }
        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc64);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn score_doc_in_tile_sdot_avx512vnni(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
) -> i64 {
    use core::arch::x86_64::{
        __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_castsi256_si128,
        _mm256_dpbusd_epi32, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set_epi32,
        _mm256_set1_epi8, _mm256_setzero_si256, _mm256_xor_si256,
    };
    unsafe {
        let sub = lane >> 2;
        let d = lane & 3;
        let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
        let zp_base = tile_zps.as_ptr().add(lane);
        let sp_base = tile_steps.as_ptr().add(lane);
        let qp_base = q_i8.as_ptr();
        let mask_80 = _mm256_set1_epi8(-128);

        let mut acc: i64 = 0;
        for b in 0..n_blocks {
            let p = cp_base.add(b * TILE_BLOCK_BYTES);
            let c0 = core::ptr::read_unaligned(p as *const i32);
            let c1 = core::ptr::read_unaligned(p.add(16) as *const i32);
            let c2 = core::ptr::read_unaligned(p.add(32) as *const i32);
            let c3 = core::ptr::read_unaligned(p.add(48) as *const i32);
            let c4 = core::ptr::read_unaligned(p.add(64) as *const i32);
            let c5 = core::ptr::read_unaligned(p.add(80) as *const i32);
            let c6 = core::ptr::read_unaligned(p.add(96) as *const i32);
            let c7 = core::ptr::read_unaligned(p.add(112) as *const i32);
            let c_s = _mm256_set_epi32(c7, c6, c5, c4, c3, c2, c1, c0);
            let c_u8 = _mm256_xor_si256(c_s, mask_80);
            let q_256 = _mm256_loadu_si256(qp_base.add(b * 32) as *const __m256i);
            let dot_v = _mm256_dpbusd_epi32(_mm256_setzero_si256(), c_u8, q_256);
            let s128 = _mm_add_epi32(
                _mm256_castsi256_si128(dot_v),
                _mm256_extracti128_si256::<1>(dot_v),
            );
            let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0b01_00_11_10));
            let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0b10_11_00_01));
            let dot_u8 = _mm_cvtsi128_si32(s32);
            let scaled_dot = dot_u8 * q_scales[b];
            let meta_off = b * TILE_DOCS;
            acc += (*zp_base.add(meta_off) as i64) * (qhat_sums[b] as i64)
                + (*sp_base.add(meta_off) as i64) * (scaled_dot as i64);
        }
        acc
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub(super) unsafe fn score_doc_in_tile_i16_avx512(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_padded: &[i16],
    q_sums: &[i32],
) -> i64 {
    use core::arch::x86_64::{
        __m512i, _mm256_set_epi32, _mm256_set1_epi8, _mm256_xor_si256, _mm512_cvtepu8_epi16,
        _mm512_loadu_si512, _mm512_madd_epi16, _mm512_reduce_add_epi32,
    };
    unsafe {
        let sub = lane >> 2;
        let d = lane & 3;
        let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
        let zp_base = tile_zps.as_ptr().add(lane);
        let sp_base = tile_steps.as_ptr().add(lane);
        let qp_base = q_padded.as_ptr();
        let mask_80 = _mm256_set1_epi8(-128);

        let mut val: i64 = 0;
        for (b, &q_sum) in q_sums.iter().enumerate().take(n_blocks) {
            let p = cp_base.add(b * TILE_BLOCK_BYTES);
            let c0 = core::ptr::read_unaligned(p as *const i32);
            let c1 = core::ptr::read_unaligned(p.add(16) as *const i32);
            let c2 = core::ptr::read_unaligned(p.add(32) as *const i32);
            let c3 = core::ptr::read_unaligned(p.add(48) as *const i32);
            let c4 = core::ptr::read_unaligned(p.add(64) as *const i32);
            let c5 = core::ptr::read_unaligned(p.add(80) as *const i32);
            let c6 = core::ptr::read_unaligned(p.add(96) as *const i32);
            let c7 = core::ptr::read_unaligned(p.add(112) as *const i32);
            let c_u8 = _mm256_xor_si256(_mm256_set_epi32(c7, c6, c5, c4, c3, c2, c1, c0), mask_80);
            let d_i16 = _mm512_cvtepu8_epi16(c_u8);
            let q_i16 = _mm512_loadu_si512(qp_base.add(b * 32) as *const __m512i);
            let dot_b = _mm512_reduce_add_epi32(_mm512_madd_epi16(q_i16, d_i16));
            let meta_off = b * TILE_DOCS;
            val += (*zp_base.add(meta_off) as i64) * (q_sum as i64)
                + (*sp_base.add(meta_off) as i64) * (dot_b as i64);
        }
        val
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn score_tiles_tracked_avx512vnni(
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    let mut tile_vals = [0i64; TILE_DOCS];
    for t in 0..n_tiles {
        let tile = start_tile + t;
        let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
        let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        unsafe {
            score_tile_sdot_avx512vnni::<SCAN_PREFETCH_BYTES, false>(
                n_blocks,
                tc,
                tz,
                ts,
                q_quads,
                q_scales,
                qhat_sums,
                false,
                &[],
                &mut tile_vals,
            );
        }
        let out_off = t * TILE_DOCS;
        let doc_base = tile * TILE_DOCS;
        let take = (valid_docs - out_off).min(TILE_DOCS);
        for lane in 0..take {
            let doc_idx = doc_base + lane;
            let err = q_res_l2 * (d_hat_l2[doc_idx] as u64) + q_l2 * (r_l2[doc_idx] as u64);
            out[out_off + lane] = (tile_vals[lane], err);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn score_filtered_tracked_avx512vnni(
    ids: &[usize],
    count: usize,
    width: EpilogueWidth,
    v_skip_thresh: i64,
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    let max_tiles = (tile_codes.len() / tile_code_stride)
        .min(tile_zps.len() / tile_meta_stride)
        .min(tile_steps.len() / tile_meta_stride);
    let mut tile_vals = [0i64; TILE_DOCS];
    let mut sub_vals = [0i64; SUBTILE_DOCS];
    let mut next_pf = [PrefetchTarget::EMPTY; 4];
    let mut iso = [(0usize, 0usize); 4];
    let mut iso_len = 0usize;
    let mut prev_tile = usize::MAX;
    let mut pos = 0usize;

    while pos < count {
        let first_id = ids[pos];
        let tile = first_id / TILE_DOCS;
        let mut run = 1usize;
        let mut sub_mask = 1u8 << ((first_id % TILE_DOCS) >> 2);
        while pos + run < count && (ids[pos + run] / TILE_DOCS) == tile {
            sub_mask |= 1u8 << ((ids[pos + run] % TILE_DOCS) >> 2);
            run += 1;
        }
        if run >= 4 {
            let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
            let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
            let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
            let pf_self = tile.abs_diff(prev_tile) > 2;
            let next_far = pos + run < ids.len() && (ids[pos + run] / TILE_DOCS).abs_diff(tile) > 2;
            let n_next = if next_far {
                collect_prefetch_targets(
                    ids,
                    pos + run,
                    tile,
                    max_tiles,
                    tile_code_stride,
                    tile_meta_stride,
                    tile_codes,
                    tile_zps,
                    tile_steps,
                    &mut next_pf,
                )
            } else {
                0
            };
            let use_full_tile = sub_mask.count_ones() >= 3
                || (!pf_self && n_next == 0 && sub_mask.count_ones() >= 2);
            if use_full_tile {
                unsafe {
                    if pf_self || n_next > 0 {
                        score_tile_sdot_avx512vnni::<0, true>(
                            n_blocks,
                            tc,
                            tz,
                            ts,
                            q_quads,
                            q_scales,
                            qhat_sums,
                            pf_self,
                            &next_pf[..n_next],
                            &mut tile_vals,
                        );
                    } else {
                        score_tile_sdot_avx512vnni::<0, false>(
                            n_blocks,
                            tc,
                            tz,
                            ts,
                            q_quads,
                            q_scales,
                            qhat_sums,
                            false,
                            &[],
                            &mut tile_vals,
                        );
                    }
                }
            } else {
                let mut m = sub_mask;
                while m != 0 {
                    let sub = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let tail_pf = if m == 0 { &next_pf[..n_next] } else { &[] };
                    unsafe {
                        if pf_self || !tail_pf.is_empty() {
                            score_subtile4_sdot_avx512vnni::<true>(
                                n_blocks,
                                tc,
                                tz,
                                ts,
                                sub,
                                q_quads,
                                q_scales,
                                qhat_sums,
                                pf_self,
                                tail_pf,
                                &mut sub_vals,
                            );
                        } else {
                            score_subtile4_sdot_avx512vnni::<false>(
                                n_blocks,
                                tc,
                                tz,
                                ts,
                                sub,
                                q_quads,
                                q_scales,
                                qhat_sums,
                                false,
                                &[],
                                &mut sub_vals,
                            );
                        }
                    }
                    tile_vals[sub * SUBTILE_DOCS..(sub + 1) * SUBTILE_DOCS]
                        .copy_from_slice(&sub_vals);
                }
            }
            for r in 0..run {
                let id = ids[pos + r];
                emit_tracked(
                    out,
                    pos + r,
                    id,
                    tile_vals[id % TILE_DOCS],
                    v_skip_thresh,
                    q_l2,
                    q_res_l2,
                    r_l2,
                    d_hat_l2,
                );
            }
            prev_tile = tile;
            pos += run;
        } else {
            let sub_id = first_id / SUBTILE_DOCS;
            let mut sub_run = 1usize;
            while pos + sub_run < count && (ids[pos + sub_run] / SUBTILE_DOCS) == sub_id {
                sub_run += 1;
            }
            if sub_run >= 2 {
                let sub = (first_id % TILE_DOCS) / SUBTILE_DOCS;
                let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
                let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                let next_far = pos + sub_run < ids.len()
                    && (ids[pos + sub_run] / TILE_DOCS).abs_diff(tile) > 2;
                let n_next = if next_far {
                    collect_prefetch_targets(
                        ids,
                        pos + sub_run,
                        tile,
                        max_tiles,
                        tile_code_stride,
                        tile_meta_stride,
                        tile_codes,
                        tile_zps,
                        tile_steps,
                        &mut next_pf,
                    )
                } else {
                    0
                };
                let pf_self = tile.abs_diff(prev_tile) > 2;
                unsafe {
                    if pf_self || n_next > 0 {
                        score_subtile4_sdot_avx512vnni::<true>(
                            n_blocks,
                            tc,
                            tz,
                            ts,
                            sub,
                            q_quads,
                            q_scales,
                            qhat_sums,
                            pf_self,
                            &next_pf[..n_next],
                            &mut sub_vals,
                        );
                    } else {
                        score_subtile4_sdot_avx512vnni::<false>(
                            n_blocks,
                            tc,
                            tz,
                            ts,
                            sub,
                            q_quads,
                            q_scales,
                            qhat_sums,
                            false,
                            &[],
                            &mut sub_vals,
                        );
                    }
                }
                for r in 0..sub_run {
                    let id = ids[pos + r];
                    emit_tracked(
                        out,
                        pos + r,
                        id,
                        sub_vals[id % SUBTILE_DOCS],
                        v_skip_thresh,
                        q_l2,
                        q_res_l2,
                        r_l2,
                        d_hat_l2,
                    );
                }
                prev_tile = tile;
                pos += sub_run;
            } else if is_dense_at(ids, pos) {
                let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
                let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
                let lane = first_id % TILE_DOCS;
                let v = unsafe {
                    score_doc_in_tile_sdot_avx512vnni(
                        n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums,
                    )
                };
                emit_tracked(
                    out,
                    pos,
                    first_id,
                    v,
                    v_skip_thresh,
                    q_l2,
                    q_res_l2,
                    r_l2,
                    d_hat_l2,
                );
                prev_tile = tile;
                pos += 1;
            } else {
                iso[iso_len] = (pos, first_id);
                iso_len += 1;
                pos += 1;
                if iso_len == 4 {
                    let cur_tile = iso[3].1 / TILE_DOCS;
                    let next_far = pos < ids.len() && (ids[pos] / TILE_DOCS).abs_diff(cur_tile) > 2;
                    let n_next = if next_far {
                        collect_prefetch_targets(
                            ids,
                            pos,
                            cur_tile,
                            max_tiles,
                            tile_code_stride,
                            tile_meta_stride,
                            tile_codes,
                            tile_zps,
                            tile_steps,
                            &mut next_pf,
                        )
                    } else {
                        0
                    };
                    let mut cp = [core::ptr::null::<i8>(); 4];
                    let mut zp = [core::ptr::null::<i16>(); 4];
                    let mut sp = [core::ptr::null::<u16>(); 4];
                    let mut pf_mask = 0u8;
                    let mut last_t = prev_tile;
                    unsafe {
                        for k in 0..4 {
                            let id = iso[k].1;
                            let t = id / TILE_DOCS;
                            assert!(t < max_tiles, "filtered doc tile out of bounds");
                            if t.abs_diff(last_t) > 2 {
                                pf_mask |= 1u8 << k;
                            }
                            last_t = t;
                            let lane = id % TILE_DOCS;
                            let sub = lane >> 2;
                            let d = lane & 3;
                            cp[k] = tile_codes
                                .as_ptr()
                                .add(t * tile_code_stride + sub * SUBTILE_BLOCK_BYTES + d * 4);
                            zp[k] = tile_zps.as_ptr().add(t * tile_meta_stride + lane);
                            sp[k] = tile_steps.as_ptr().add(t * tile_meta_stride + lane);
                        }
                        let do_pf = pf_mask != 0 || n_next > 0;
                        match (width, do_pf) {
                            (EpilogueWidth::I32, true) => {
                                score_4docs_sdot_avx512vnni::<true, true>(
                                    n_blocks,
                                    cp,
                                    zp,
                                    sp,
                                    q_quads,
                                    q_scales,
                                    qhat_sums,
                                    bias_128,
                                    &next_pf[..n_next],
                                    &mut sub_vals,
                                )
                            }
                            (EpilogueWidth::I32, false) => {
                                score_4docs_sdot_avx512vnni::<true, false>(
                                    n_blocks,
                                    cp,
                                    zp,
                                    sp,
                                    q_quads,
                                    q_scales,
                                    qhat_sums,
                                    bias_128,
                                    &[],
                                    &mut sub_vals,
                                )
                            }
                            (EpilogueWidth::I64, true) => {
                                score_4docs_sdot_avx512vnni::<false, true>(
                                    n_blocks,
                                    cp,
                                    zp,
                                    sp,
                                    q_quads,
                                    q_scales,
                                    qhat_sums,
                                    bias_128,
                                    &next_pf[..n_next],
                                    &mut sub_vals,
                                )
                            }
                            (EpilogueWidth::I64, false) => {
                                score_4docs_sdot_avx512vnni::<false, false>(
                                    n_blocks,
                                    cp,
                                    zp,
                                    sp,
                                    q_quads,
                                    q_scales,
                                    qhat_sums,
                                    bias_128,
                                    &[],
                                    &mut sub_vals,
                                )
                            }
                        }
                    }
                    for k in 0..4 {
                        let (out_idx, id) = iso[k];
                        emit_tracked(
                            out,
                            out_idx,
                            id,
                            sub_vals[k],
                            v_skip_thresh,
                            q_l2,
                            q_res_l2,
                            r_l2,
                            d_hat_l2,
                        );
                    }
                    prev_tile = cur_tile;
                    iso_len = 0;
                }
            }
        }
    }

    // Isolated remainder (1..=3 docs): `subtile4` with prefetch across the batch boundary, or the
    // single-doc kernel when neither the doc nor its successor is far enough to prefetch.
    if iso_len > 0 {
        let last_tile = iso[iso_len - 1].1 / TILE_DOCS;
        let next_far = count < ids.len() && (ids[count] / TILE_DOCS).abs_diff(last_tile) > 2;
        let n_next = if next_far {
            collect_prefetch_targets(
                ids,
                count,
                last_tile,
                max_tiles,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                &mut next_pf,
            )
        } else {
            0
        };
        for (k, &(out_idx, id)) in iso.iter().enumerate().take(iso_len) {
            let tile = id / TILE_DOCS;
            let sub = (id % TILE_DOCS) / SUBTILE_DOCS;
            let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
            let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
            let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
            let tail_pf = if k + 1 == iso_len {
                &next_pf[..n_next]
            } else {
                &[]
            };
            let pf_self = tile.abs_diff(prev_tile) > 2;
            let v = unsafe {
                if pf_self || !tail_pf.is_empty() {
                    score_subtile4_sdot_avx512vnni::<true>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        sub,
                        q_quads,
                        q_scales,
                        qhat_sums,
                        pf_self,
                        tail_pf,
                        &mut sub_vals,
                    );
                    sub_vals[id % SUBTILE_DOCS]
                } else {
                    score_doc_in_tile_sdot_avx512vnni(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        id % TILE_DOCS,
                        q_i8,
                        q_scales,
                        qhat_sums,
                    )
                }
            };
            emit_tracked(
                out,
                out_idx,
                id,
                v,
                v_skip_thresh,
                q_l2,
                q_res_l2,
                r_l2,
                d_hat_l2,
            );
            prev_tile = tile;
        }
    }
}

/// Fold four 4-doc `dpbusd` accumulators into the 16 `i32` dot sums of a tile, in lane order.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn dpbusd_quad_to_dot16(
    dp0: core::arch::x86_64::__m512i,
    dp1: core::arch::x86_64::__m512i,
    dp2: core::arch::x86_64::__m512i,
    dp3: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::{_mm512_add_epi32, _mm512_shuffle_i32x4};
    let s01 = _mm512_add_epi32(
        _mm512_shuffle_i32x4::<0x88>(dp0, dp1),
        _mm512_shuffle_i32x4::<0xDD>(dp0, dp1),
    );
    let s23 = _mm512_add_epi32(
        _mm512_shuffle_i32x4::<0x88>(dp2, dp3),
        _mm512_shuffle_i32x4::<0xDD>(dp2, dp3),
    );
    _mm512_add_epi32(
        _mm512_shuffle_i32x4::<0x88>(s01, s23),
        _mm512_shuffle_i32x4::<0xDD>(s01, s23),
    )
}

/// Packed AVX-512 VNNI query data of one kernel pass in block-major order:
/// - `tbl[(b * nq + q) * 2 + h]` holds query `q`'s quads `4h..4h+4` of block `b`, one quad per 128-bit lane;
/// - `q_scales[b * nq + q]` holds query `q`'s per-block scale;
/// - `zp_weights[b * nq + q]` is what the zero points are multiplied by: `qhat_sums` for the `i64`
///   kernels, the unscaled code sum `q_sum` for the `i32` kernels.
pub(super) struct Avx512GroupTable {
    tbl: Vec<core::arch::x86_64::__m512i>,
    q_scales: Vec<i32>,
    zp_weights: Vec<i32>,
}

/// Pre-packed query table(s) for [`score_tiles_batch_avx512vnni`].
pub(super) enum Avx512BatchTable {
    /// One pass per tile for every `Q`: a tile's 16 accumulators fit one ZMM per query.
    I32(Avx512GroupTable),
    /// Two ZMM accumulators per query: `Q >= 5` splits into two balanced `<= 4`-query groups
    /// processed back-to-back per tile.
    I64(Avx512GroupTable, Option<Avx512GroupTable>),
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn pack_group_avx512vnni(
    width: EpilogueWidth,
    n_blocks: usize,
    queries: &[BatchQuery<'_>],
) -> Avx512GroupTable {
    let n_entries = queries.len() * n_blocks;
    let mut tbl = Vec::with_capacity(n_entries * 2);
    let mut q_scales = Vec::with_capacity(n_entries);
    let mut zp_weights = Vec::with_capacity(n_entries);
    unsafe {
        for b in 0..n_blocks {
            let boff = b * QUADS_PER_BLOCK;
            for q in queries {
                let qq = &q.q_quads[boff..boff + QUADS_PER_BLOCK];
                tbl.push(m512_q_quads(qq[0], qq[1], qq[2], qq[3]));
                tbl.push(m512_q_quads(qq[4], qq[5], qq[6], qq[7]));
                q_scales.push(*q.q_scales.get_unchecked(b));
                zp_weights.push(match width {
                    // `bias_128 = 128 * q_sum`.
                    EpilogueWidth::I32 => *q.bias_128.get_unchecked(b) >> 7,
                    EpilogueWidth::I64 => *q.qhat_sums.get_unchecked(b),
                });
            }
        }
    }
    Avx512GroupTable {
        tbl,
        q_scales,
        zp_weights,
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn pack_batch_avx512vnni(
    width: EpilogueWidth,
    n_blocks: usize,
    queries: &[BatchQuery<'_>],
) -> Avx512BatchTable {
    let pack = |qs| unsafe { pack_group_avx512vnni(width, n_blocks, qs) };
    match width {
        EpilogueWidth::I32 => Avx512BatchTable::I32(pack(queries)),
        EpilogueWidth::I64 if queries.len() <= 4 => Avx512BatchTable::I64(pack(queries), None),
        EpilogueWidth::I64 => {
            let (q0, q1) = queries.split_at(queries.len().div_ceil(2));
            Avx512BatchTable::I64(pack(q0), Some(pack(q1)))
        }
    }
}

/// Pack `queries` for [`score_tiles_batch_avx512vnni`] when `tier` is `Avx512Vnni`; `None`
/// otherwise.
#[inline]
pub(super) fn try_pack_batch_avx512vnni(
    tier: SimdTier,
    width: EpilogueWidth,
    n_blocks: usize,
    queries: &[BatchQuery<'_>],
) -> Option<Avx512BatchTable> {
    if matches!(tier.kind(), TierKind::Avx512Vnni) {
        // SAFETY: `tier` is a sealed `SimdTier`, so AVX-512F/BW/VL/VNNI are present on this CPU.
        Some(unsafe { pack_batch_avx512vnni(width, n_blocks, queries) })
    } else {
        None
    }
}

macro_rules! define_batch_avx512vnni_1pass {
    ($fn_name:ident, $q:literal, [$(($idx:tt, $acc_lo:ident, $acc_hi:ident)),+ $(,)?]) => {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        unsafe fn $fn_name(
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
            table: &Avx512GroupTable,
            outs: &mut [&mut [(i64, u64)]],
        ) {
            use core::arch::x86_64::{__m128i, __m512i, _mm_loadu_si128, _mm256_mullo_epi32, _mm256_set1_epi32, _mm512_add_epi64, _mm512_cvtepi16_epi64, _mm512_cvtepi32_epi64, _mm512_cvtepu16_epi64, _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_mul_epi32, _mm512_set1_epi64, _mm512_set1_epi8, _mm512_setzero_si512, _mm512_storeu_si512, _mm512_xor_si512};
            unsafe {
                let mask_80 = _mm512_set1_epi8(-128);
                let tbl_ptr = table.tbl.as_ptr();
                let scales_ptr = table.q_scales.as_ptr();
                let sums_ptr = table.zp_weights.as_ptr();
                let mut vals = [[0i64; TILE_DOCS]; $q];
                for t in 0..n_tiles {
                    let tile = start_tile + t;
                    let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
                    let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
                    let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
                    $(
                        let mut $acc_lo = _mm512_setzero_si512();
                        let mut $acc_hi = _mm512_setzero_si512();
                    )+
                    for b in 0..n_blocks {
                        prefetch_block_ahead(tc, tz, ts, b, SCAN_PREFETCH_BYTES);
                        let p0 = tc.add(b * TILE_BLOCK_BYTES);
                        let p1 = p0.add(SUBTILE_BLOCK_BYTES);
                        let c0_lo = _mm512_xor_si512(_mm512_loadu_si512(p0 as *const __m512i), mask_80);
                        let c0_hi = _mm512_xor_si512(
                            _mm512_loadu_si512(p0.add(64) as *const __m512i),
                            mask_80,
                        );
                        let c1_lo = _mm512_xor_si512(_mm512_loadu_si512(p1 as *const __m512i), mask_80);
                        let c1_hi = _mm512_xor_si512(
                            _mm512_loadu_si512(p1.add(64) as *const __m512i),
                            mask_80,
                        );
                        let meta_lo = b * TILE_DOCS;
                        let steps_lo =
                            _mm512_cvtepu16_epi64(_mm_loadu_si128(ts.add(meta_lo) as *const __m128i));
                        let zps_lo =
                            _mm512_cvtepi16_epi64(_mm_loadu_si128(tz.add(meta_lo) as *const __m128i));
                        $(
                            {
                                let q_off = b * $q + $idx;
                                let qt = tbl_ptr.add(q_off * 2);
                                let q_lo = *qt;
                                let q_hi = *qt.add(1);
                                let dp0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c0_lo, q_lo);
                                let dp0 = _mm512_dpbusd_epi32(dp0, c0_hi, q_hi);
                                let dp1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c1_lo, q_lo);
                                let dp1 = _mm512_dpbusd_epi32(dp1, c1_hi, q_hi);
                                let dot8 = dpbusd_pair_to_dot8(dp0, dp1);
                                let scaled = _mm256_mullo_epi32(
                                    dot8,
                                    _mm256_set1_epi32(*scales_ptr.add(q_off)),
                                );
                                let dots_64 = _mm512_cvtepi32_epi64(scaled);
                                let prod_step = _mm512_mul_epi32(dots_64, steps_lo);
                                let qsum_64 = _mm512_set1_epi64(*sums_ptr.add(q_off) as i64);
                                let prod_zp = _mm512_mul_epi32(zps_lo, qsum_64);
                                $acc_lo = _mm512_add_epi64(
                                    $acc_lo,
                                    _mm512_add_epi64(prod_step, prod_zp),
                                );
                            }
                        )+

                        let p2 = p0.add(2 * SUBTILE_BLOCK_BYTES);
                        let p3 = p0.add(3 * SUBTILE_BLOCK_BYTES);
                        let c2_lo = _mm512_xor_si512(_mm512_loadu_si512(p2 as *const __m512i), mask_80);
                        let c2_hi = _mm512_xor_si512(
                            _mm512_loadu_si512(p2.add(64) as *const __m512i),
                            mask_80,
                        );
                        let c3_lo = _mm512_xor_si512(_mm512_loadu_si512(p3 as *const __m512i), mask_80);
                        let c3_hi = _mm512_xor_si512(
                            _mm512_loadu_si512(p3.add(64) as *const __m512i),
                            mask_80,
                        );
                        let meta_hi = meta_lo + 8;
                        let steps_hi =
                            _mm512_cvtepu16_epi64(_mm_loadu_si128(ts.add(meta_hi) as *const __m128i));
                        let zps_hi =
                            _mm512_cvtepi16_epi64(_mm_loadu_si128(tz.add(meta_hi) as *const __m128i));
                        $(
                            {
                                let q_off = b * $q + $idx;
                                let qt = tbl_ptr.add(q_off * 2);
                                let q_lo = *qt;
                                let q_hi = *qt.add(1);
                                let dp0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c2_lo, q_lo);
                                let dp0 = _mm512_dpbusd_epi32(dp0, c2_hi, q_hi);
                                let dp1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c3_lo, q_lo);
                                let dp1 = _mm512_dpbusd_epi32(dp1, c3_hi, q_hi);
                                let dot8 = dpbusd_pair_to_dot8(dp0, dp1);
                                let scaled = _mm256_mullo_epi32(
                                    dot8,
                                    _mm256_set1_epi32(*scales_ptr.add(q_off)),
                                );
                                let dots_64 = _mm512_cvtepi32_epi64(scaled);
                                let prod_step = _mm512_mul_epi32(dots_64, steps_hi);
                                let qsum_64 = _mm512_set1_epi64(*sums_ptr.add(q_off) as i64);
                                let prod_zp = _mm512_mul_epi32(zps_hi, qsum_64);
                                $acc_hi = _mm512_add_epi64(
                                    $acc_hi,
                                    _mm512_add_epi64(prod_step, prod_zp),
                                );
                            }
                        )+
                    }
                    let out_off = t * TILE_DOCS;
                    let take = (valid_docs - out_off).min(TILE_DOCS);
                    $(
                        let vp = vals[$idx].as_mut_ptr();
                        _mm512_storeu_si512(vp as *mut __m512i, $acc_lo);
                        _mm512_storeu_si512(vp.add(8) as *mut __m512i, $acc_hi);
                        store_subtile_batch(
                            &vals[$idx],
                            take,
                            tile * TILE_DOCS,
                            out_off,
                            queries.get_unchecked($idx),
                            r_l2,
                            d_hat_l2,
                            outs.get_unchecked_mut($idx),
                        );
                    )+
                }
            }
        }
    };
}

define_batch_avx512vnni_1pass!(
    score_tiles_batch_avx512vnni_q2,
    2,
    [(0, acc_lo0, acc_hi0), (1, acc_lo1, acc_hi1)]
);
define_batch_avx512vnni_1pass!(
    score_tiles_batch_avx512vnni_q3,
    3,
    [
        (0, acc_lo0, acc_hi0),
        (1, acc_lo1, acc_hi1),
        (2, acc_lo2, acc_hi2)
    ]
);
define_batch_avx512vnni_1pass!(
    score_tiles_batch_avx512vnni_q4,
    4,
    [
        (0, acc_lo0, acc_hi0),
        (1, acc_lo1, acc_hi1),
        (2, acc_lo2, acc_hi2),
        (3, acc_lo3, acc_hi3)
    ]
);

/// `i32` counterpart of `define_batch_avx512vnni_1pass!`: one ZMM accumulates a tile's 16 scores
/// modulo `2^32` (see [`EpilogueWidth`]). The scale is factored out of the block term,
/// `scale * (step * dot + zp * q_sum)`; `vpdpwssd` adds `zp * q_sum` exactly, because the zero
/// point is zero-extended and `|q_sum| <= 32 * 128`. `sink` takes the centres of each tile.
macro_rules! define_batch_avx512vnni_i32 {
    ($fn_name:ident, $q:literal, [$(($idx:tt, $acc:ident)),+ $(,)?]) => {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        #[inline(never)]
        unsafe fn $fn_name<S: CentreSink + ?Sized>(
            start_tile: usize,
            n_tiles: usize,
            valid_docs: usize,
            n_blocks: usize,
            tile_codes: &[i8],
            tile_zps: &[i16],
            tile_steps: &[u16],
            table: &Avx512GroupTable,
            sink: &mut S,
        ) {
            use core::arch::x86_64::{__m256i, __m512i, _mm256_loadu_si256, _mm512_add_epi32, _mm512_castsi512_si256, _mm512_cvtepi32_epi64, _mm512_cvtepu16_epi32, _mm512_dpbusd_epi32, _mm512_dpwssd_epi32, _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_mullo_epi32, _mm512_reduce_max_epi32, _mm512_set1_epi8, _mm512_set1_epi32, _mm512_setzero_si512, _mm512_storeu_si512, _mm512_xor_si512};
            unsafe {
                let mask_80 = _mm512_set1_epi8(-128);
                let zero = _mm512_setzero_si512();
                let tbl_ptr = table.tbl.as_ptr();
                let scales_ptr = table.q_scales.as_ptr();
                let sums_ptr = table.zp_weights.as_ptr();
                let mut vals = [0i64; TILE_DOCS];
                for t in 0..n_tiles {
                    let tile = start_tile + t;
                    let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
                    let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
                    let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
                    $(let mut $acc = zero;)+
                    for b in 0..n_blocks {
                        prefetch_block_ahead(tc, tz, ts, b, SCAN_PREFETCH_BYTES);
                        let p = tc.add(b * TILE_BLOCK_BYTES);
                        let code = |i: usize| {
                            _mm512_xor_si512(_mm512_loadu_si512(p.add(i * 64) as *const __m512i), mask_80)
                        };
                        let (c0, c1, c2, c3) = (code(0), code(1), code(2), code(3));
                        let (c4, c5, c6, c7) = (code(4), code(5), code(6), code(7));
                        let meta = b * TILE_DOCS;
                        let steps = _mm512_cvtepu16_epi32(_mm256_loadu_si256(ts.add(meta) as *const __m256i));
                        let zps = _mm512_cvtepu16_epi32(_mm256_loadu_si256(tz.add(meta) as *const __m256i));
                        $(
                            {
                                let q_off = b * $q + $idx;
                                let q_lo = *tbl_ptr.add(q_off * 2);
                                let q_hi = *tbl_ptr.add(q_off * 2 + 1);
                                let dot = dpbusd_quad_to_dot16(
                                    _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, c0, q_lo), c1, q_hi),
                                    _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, c2, q_lo), c3, q_hi),
                                    _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, c4, q_lo), c5, q_hi),
                                    _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, c6, q_lo), c7, q_hi),
                                );
                                let term = _mm512_dpwssd_epi32(
                                    _mm512_mullo_epi32(dot, steps),
                                    zps,
                                    _mm512_set1_epi32(*sums_ptr.add(q_off)),
                                );
                                let scale = _mm512_set1_epi32(*scales_ptr.add(q_off));
                                $acc = _mm512_add_epi32($acc, _mm512_mullo_epi32(term, scale));
                            }
                        )+
                    }
                    let take = (valid_docs - t * TILE_DOCS).min(TILE_DOCS);
                    $(
                        let vp = vals.as_mut_ptr();
                        let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256($acc));
                        let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>($acc));
                        _mm512_storeu_si512(vp as *mut __m512i, lo);
                        _mm512_storeu_si512(vp.add(8) as *mut __m512i, hi);
                        let top = if S::TOPS { _mm512_reduce_max_epi32($acc) } else { 0 };
                        sink.put($idx, t, 0, &vals, take, top);
                    )+
                }
            }
        }
    };
}

define_batch_avx512vnni_i32!(
    score_tiles_batch_avx512vnni_i32_q2,
    2,
    [(0, acc0), (1, acc1)]
);
define_batch_avx512vnni_i32!(
    score_tiles_batch_avx512vnni_i32_q3,
    3,
    [(0, acc0), (1, acc1), (2, acc2)]
);
define_batch_avx512vnni_i32!(
    score_tiles_batch_avx512vnni_i32_q4,
    4,
    [(0, acc0), (1, acc1), (2, acc2), (3, acc3)]
);
define_batch_avx512vnni_i32!(
    score_tiles_batch_avx512vnni_i32_q5,
    5,
    [(0, acc0), (1, acc1), (2, acc2), (3, acc3), (4, acc4)]
);
define_batch_avx512vnni_i32!(
    score_tiles_batch_avx512vnni_i32_q6,
    6,
    [
        (0, acc0),
        (1, acc1),
        (2, acc2),
        (3, acc3),
        (4, acc4),
        (5, acc5)
    ]
);
define_batch_avx512vnni_i32!(
    score_tiles_batch_avx512vnni_i32_q7,
    7,
    [
        (0, acc0),
        (1, acc1),
        (2, acc2),
        (3, acc3),
        (4, acc4),
        (5, acc5),
        (6, acc6)
    ]
);
define_batch_avx512vnni_i32!(
    score_tiles_batch_avx512vnni_i32_q8,
    8,
    [
        (0, acc0),
        (1, acc1),
        (2, acc2),
        (3, acc3),
        (4, acc4),
        (5, acc5),
        (6, acc6),
        (7, acc7)
    ]
);

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn dispatch_1pass_slice(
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
    table: &Avx512GroupTable,
    outs: &mut [&mut [(i64, u64)]],
    doc0: usize,
) {
    debug_assert_eq!(queries.len(), outs.len());
    let end = doc0 + valid_docs;
    unsafe {
        match outs {
            [o0, o1] => {
                let mut g_outs = [&mut o0[doc0..end], &mut o1[doc0..end]];
                score_tiles_batch_avx512vnni_q2(
                    start_tile,
                    n_tiles,
                    valid_docs,
                    n_blocks,
                    tile_codes,
                    tile_zps,
                    tile_steps,
                    r_l2,
                    d_hat_l2,
                    queries,
                    table,
                    &mut g_outs,
                );
            }
            [o0, o1, o2] => {
                let mut g_outs = [&mut o0[doc0..end], &mut o1[doc0..end], &mut o2[doc0..end]];
                score_tiles_batch_avx512vnni_q3(
                    start_tile,
                    n_tiles,
                    valid_docs,
                    n_blocks,
                    tile_codes,
                    tile_zps,
                    tile_steps,
                    r_l2,
                    d_hat_l2,
                    queries,
                    table,
                    &mut g_outs,
                );
            }
            [o0, o1, o2, o3] => {
                let mut g_outs = [
                    &mut o0[doc0..end],
                    &mut o1[doc0..end],
                    &mut o2[doc0..end],
                    &mut o3[doc0..end],
                ];
                score_tiles_batch_avx512vnni_q4(
                    start_tile,
                    n_tiles,
                    valid_docs,
                    n_blocks,
                    tile_codes,
                    tile_zps,
                    tile_steps,
                    r_l2,
                    d_hat_l2,
                    queries,
                    table,
                    &mut g_outs,
                );
            }
            _ => unreachable!("1-pass AVX-512 sub-group sizes are always 2..=4"),
        }
    }
}

/// One pass of `nq` (`2..=8`) queries of an `I32` table over whole tiles.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn score_tiles_batch_avx512vnni_i32<S: CentreSink + ?Sized>(
    nq: usize,
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    group: &Avx512GroupTable,
    sink: &mut S,
) {
    debug_assert_eq!(group.tbl.len(), nq * n_blocks * 2);
    debug_assert_eq!(group.q_scales.len(), nq * n_blocks);
    debug_assert_eq!(group.zp_weights.len(), nq * n_blocks);
    let kernel = match nq {
        2 => score_tiles_batch_avx512vnni_i32_q2::<S>,
        3 => score_tiles_batch_avx512vnni_i32_q3::<S>,
        4 => score_tiles_batch_avx512vnni_i32_q4::<S>,
        5 => score_tiles_batch_avx512vnni_i32_q5::<S>,
        6 => score_tiles_batch_avx512vnni_i32_q6::<S>,
        7 => score_tiles_batch_avx512vnni_i32_q7::<S>,
        _ => score_tiles_batch_avx512vnni_i32_q8::<S>,
    };
    unsafe {
        kernel(
            start_tile, n_tiles, valid_docs, n_blocks, tile_codes, tile_zps, tile_steps, group,
            sink,
        );
    }
}

/// One pass of 2 to 4 queries of an `I64` table over whole tiles.
type Kernel = unsafe fn(
    usize,
    usize,
    usize,
    usize,
    &[i8],
    &[i16],
    &[u16],
    &[u32],
    &[u32],
    &[BatchQuery<'_>],
    &Avx512GroupTable,
    &mut [&mut [(i64, u64)]],
);

/// AVX-512 VNNI batch, register-blocked across queries at full 512-bit ZMM width. An `I32` table
/// runs one pass for every `Q` (`Q` ZMM accumulators). An `I64` table runs one pass for
/// `Q = 2..=4` (`2 * Q` ZMM accumulators) and splits `Q = 5..=8` into two balanced groups
/// (`Q/2` ceil, floor) per 16-doc tile, so the tile stays L1d-hot for the second.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn score_tiles_batch_avx512vnni(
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
    table: &Avx512BatchTable,
    outs: &mut [&mut [(i64, u64)]],
) {
    let nq = queries.len();
    debug_assert!((2..=MAX_BATCH_Q).contains(&nq));
    let one_pass = match (table, nq) {
        (Avx512BatchTable::I32(group), _) => {
            let mut sink = TrackedSink {
                start_tile,
                queries,
                r_l2,
                d_hat_l2,
                outs,
            };
            // SAFETY: the caller's contract is this function's.
            unsafe {
                score_tiles_batch_avx512vnni_i32(
                    nq, start_tile, n_tiles, valid_docs, n_blocks, tile_codes, tile_zps,
                    tile_steps, group, &mut sink,
                );
            }
            return;
        }
        (Avx512BatchTable::I64(g, None), 2) => Some((score_tiles_batch_avx512vnni_q2 as Kernel, g)),
        (Avx512BatchTable::I64(g, None), 3) => Some((score_tiles_batch_avx512vnni_q3 as Kernel, g)),
        (Avx512BatchTable::I64(g, None), _) => Some((score_tiles_batch_avx512vnni_q4 as Kernel, g)),
        (Avx512BatchTable::I64(_, Some(_)), _) => None,
    };
    unsafe {
        if let Some((kernel, group)) = one_pass {
            debug_assert_eq!(group.tbl.len(), nq * n_blocks * 2);
            debug_assert_eq!(group.q_scales.len(), nq * n_blocks);
            debug_assert_eq!(group.zp_weights.len(), nq * n_blocks);
            kernel(
                start_tile, n_tiles, valid_docs, n_blocks, tile_codes, tile_zps, tile_steps, r_l2,
                d_hat_l2, queries, group, outs,
            );
        } else if let Avx512BatchTable::I64(g0, Some(g1)) = table {
            let split = nq.div_ceil(2);
            let rest = nq - split;
            debug_assert_eq!(g0.tbl.len(), split * n_blocks * 2);
            debug_assert_eq!(g1.tbl.len(), rest * n_blocks * 2);
            for t in 0..n_tiles {
                let doc0 = t * TILE_DOCS;
                if doc0 >= valid_docs {
                    break;
                }
                let valid = (valid_docs - doc0).min(TILE_DOCS);
                let (outs0, outs1) = outs.split_at_mut(split);
                dispatch_1pass_slice(
                    start_tile + t,
                    1,
                    valid,
                    n_blocks,
                    tile_codes,
                    tile_zps,
                    tile_steps,
                    r_l2,
                    d_hat_l2,
                    &queries[..split],
                    g0,
                    outs0,
                    doc0,
                );
                dispatch_1pass_slice(
                    start_tile + t,
                    1,
                    valid,
                    n_blocks,
                    tile_codes,
                    tile_zps,
                    tile_steps,
                    r_l2,
                    d_hat_l2,
                    &queries[split..],
                    g1,
                    outs1,
                    doc0,
                );
            }
        }
    }
}

/// Runs [`score_tile_sdot_avx512vnni`] when `tier` is Avx512Vnni; `false` otherwise (the caller falls through
/// to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller still runs).
#[inline]
#[cfg(feature = "__internals")]
pub(super) fn try_score_tile_sdot_avx512vnni(
    tier: SimdTier,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    out: &mut [i64; TILE_DOCS],
) -> bool {
    if matches!(tier.kind(), TierKind::Avx512Vnni) {
        // SAFETY: tiers come from `SimdTier::detect()` (the callers' contract), so the CPU has the
        // features this kernel enables; argument invariants are asserted by the callers.
        unsafe {
            score_tile_sdot_avx512vnni::<0, false>(
                n_blocks,
                tile_codes,
                tile_zps,
                tile_steps,
                q_quads,
                q_scales,
                qhat_sums,
                false,
                &[],
                out,
            )
        }
        true
    } else {
        false
    }
}

/// Runs [`score_subtile4_sdot_avx512vnni`] when `tier` is Avx512Vnni; `false` otherwise (the caller falls through
/// to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller still runs).
#[inline]
#[cfg(feature = "__internals")]
pub(super) fn try_score_subtile4_sdot_avx512vnni(
    tier: SimdTier,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) -> bool {
    if matches!(tier.kind(), TierKind::Avx512Vnni) {
        // SAFETY: tiers come from `SimdTier::detect()` (the callers' contract), so the CPU has the
        // features this kernel enables; argument invariants are asserted by the callers.
        unsafe {
            score_subtile4_sdot_avx512vnni::<false>(
                n_blocks,
                tile_codes,
                tile_zps,
                tile_steps,
                sub,
                q_quads,
                q_scales,
                qhat_sums,
                false,
                &[],
                out,
            )
        }
        true
    } else {
        false
    }
}

/// Runs [`score_doc_in_tile_sdot_avx512vnni`] when `tier` is Avx512Vnni; `None` otherwise (the caller falls through
/// to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller still runs).
#[inline]
#[cfg(feature = "__internals")]
pub(super) fn try_score_doc_in_tile_sdot_avx512vnni(
    tier: SimdTier,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
) -> Option<i64> {
    if matches!(tier.kind(), TierKind::Avx512Vnni) {
        // SAFETY: tiers come from `SimdTier::detect()` (the callers' contract), so the CPU has the
        // features this kernel enables; argument invariants are asserted by the callers.
        Some(unsafe {
            score_doc_in_tile_sdot_avx512vnni(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_i8, q_scales, qhat_sums,
            )
        })
    } else {
        None
    }
}

/// Runs [`score_doc_in_tile_i16_avx512`] when `tier` is Avx512Vnni or Avx512; `None` otherwise (the caller falls through
/// to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller still runs).
#[inline]
pub(super) fn try_score_doc_in_tile_i16_avx512(
    tier: SimdTier,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_padded: &[i16],
    q_sums: &[i32],
) -> Option<i64> {
    if matches!(tier.kind(), TierKind::Avx512Vnni | TierKind::Avx512) {
        // SAFETY: tiers come from `SimdTier::detect()` (the callers' contract), so the CPU has the
        // features this kernel enables; argument invariants are asserted by the callers.
        Some(unsafe {
            score_doc_in_tile_i16_avx512(
                n_blocks, tile_codes, tile_zps, tile_steps, lane, q_padded, q_sums,
            )
        })
    } else {
        None
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_tiles_values_avx512vnni(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    out: &mut [[i64; TILE_DOCS]],
    tops: &mut [i64],
) {
    use core::arch::x86_64::{
        _mm256_loadu_si256, _mm256_max_epi64, _mm512_castsi256_si512, _mm512_mask_reduce_max_epi64,
    };
    let (cs, ms) = (n_blocks * TILE_BLOCK_BYTES, n_blocks * TILE_DOCS);
    for ((t, vals), top) in out.iter_mut().enumerate().zip(tops) {
        unsafe {
            score_tile_sdot_avx512vnni::<SCAN_PREFETCH_BYTES, false>(
                n_blocks,
                &tile_codes[t * cs..(t + 1) * cs],
                &tile_zps[t * ms..(t + 1) * ms],
                &tile_steps[t * ms..(t + 1) * ms],
                q_quads,
                q_scales,
                qhat_sums,
                false,
                &[],
                vals,
            );
            // Loads as wide as the kernel's stores, so that they are forwarded.
            let at = |i: usize| _mm256_loadu_si256(vals.as_ptr().add(i).cast());
            let m = _mm256_max_epi64(
                _mm256_max_epi64(at(0), at(4)),
                _mm256_max_epi64(at(8), at(12)),
            );
            *top = _mm512_mask_reduce_max_epi64(0xf, _mm512_castsi256_si512(m));
        }
    }
}

/// Runs [`score_tiles_values_avx512vnni`] when `tier` is Avx512Vnni; `false` otherwise.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_score_tiles_values_avx512vnni(
    tier: SimdTier,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    out: &mut [[i64; TILE_DOCS]],
    tops: &mut [i64],
) -> bool {
    if !matches!(tier.kind(), TierKind::Avx512Vnni) {
        return false;
    }
    // SAFETY: tiers come from `SimdTier::detect()`, so the CPU has the features this kernel
    // enables; the caller asserts the lengths.
    unsafe {
        score_tiles_values_avx512vnni(
            n_blocks, tile_codes, tile_zps, tile_steps, q_quads, q_scales, qhat_sums, out, tops,
        );
    }
    true
}

/// Runs [`score_tiles_tracked_avx512vnni`] when `tier` is Avx512Vnni; `false` otherwise (the caller falls through
/// to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller still runs).
#[inline]
pub(super) fn try_score_tiles_tracked_avx512vnni(
    tier: SimdTier,
    start_tile: usize,
    n_tiles: usize,
    valid_docs: usize,
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) -> bool {
    if matches!(tier.kind(), TierKind::Avx512Vnni) {
        // SAFETY: tiers come from `SimdTier::detect()` (the callers' contract), so the CPU has the
        // features this kernel enables; argument invariants are asserted by the callers.
        unsafe {
            score_tiles_tracked_avx512vnni(
                start_tile,
                n_tiles,
                valid_docs,
                n_blocks,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q_quads,
                q_scales,
                qhat_sums,
                q_l2,
                q_res_l2,
                out,
            )
        }
        true
    } else {
        false
    }
}

/// Runs [`score_filtered_tracked_avx512vnni`] when `tier` is Avx512Vnni; `false` otherwise (the caller falls through
/// to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller still runs).
#[inline]
pub(super) fn try_score_filtered_tracked_avx512vnni(
    tier: SimdTier,
    ids: &[usize],
    count: usize,
    width: EpilogueWidth,
    v_skip_thresh: i64,
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    q_i8: &[i8],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) -> bool {
    if matches!(tier.kind(), TierKind::Avx512Vnni) {
        // SAFETY: tiers come from `SimdTier::detect()` (the callers' contract), so the CPU has the
        // features this kernel enables; argument invariants are asserted by the callers.
        unsafe {
            score_filtered_tracked_avx512vnni(
                ids,
                count,
                width,
                v_skip_thresh,
                n_blocks,
                tile_code_stride,
                tile_meta_stride,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                q_i8,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                q_l2,
                q_res_l2,
                out,
            )
        }
        true
    } else {
        false
    }
}

/// Runs [`score_tiles_batch_avx512vnni`] when `table` is `Some`; `false` otherwise (the caller
/// falls through to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller
/// still runs).
#[inline]
pub(super) fn try_score_tiles_batch_avx512vnni(
    table: Option<&Avx512BatchTable>,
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
) -> bool {
    if let Some(table) = table {
        // SAFETY: `Avx512BatchTable` is only constructed by `try_pack_batch_avx512vnni` when
        // `SimdTier` verified AVX-512F/BW/VL/VNNI; argument invariants are asserted by callers.
        unsafe {
            score_tiles_batch_avx512vnni(
                start_tile, n_tiles, valid_docs, n_blocks, tile_codes, tile_zps, tile_steps, r_l2,
                d_hat_l2, queries, table, outs,
            )
        }
        true
    } else {
        false
    }
}

/// Centres and tile maxima of whole tiles for every query of an `I32` table; `false` without one.
#[inline]
pub(super) fn try_score_tile_centres_avx512vnni(
    table: Option<&Avx512BatchTable>,
    start_tile: usize,
    n_tiles: usize,
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    outs: &mut [TileCentres],
) -> bool {
    let Some(Avx512BatchTable::I32(group)) = table else {
        return false;
    };
    // SAFETY: the table is only packed when `SimdTier` verified AVX-512F/BW/VL/VNNI; slice bounds
    // and `outs.len()` are asserted by the caller.
    unsafe {
        score_tiles_batch_avx512vnni_i32(
            outs.len(),
            start_tile,
            n_tiles,
            n_tiles * TILE_DOCS,
            n_blocks,
            tile_codes,
            tile_zps,
            tile_steps,
            group,
            outs,
        );
    }
    true
}

/// `Some(Avx512Vnni | Avx512)` when the CPU has those features, `None` otherwise.
#[inline]
pub(super) fn detect_tier() -> Option<SimdTier> {
    // The AVX-512 kernels also call `#[target_feature(enable = "avx2")]` helpers, so AVX2 is
    // checked explicitly instead of relying on the compiler's feature-implication table.
    let f_bw = std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw");
    if f_bw
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512vnni")
    {
        Some(SimdTier(TierKind::Avx512Vnni))
    } else if f_bw {
        Some(SimdTier(TierKind::Avx512))
    } else {
        None
    }
}

/// `kind` (`Avx512` or `Avx512Vnni`) as a tier if this CPU can run it.
#[cfg(feature = "__internals")]
pub(super) fn try_new_tier(kind: TierKind) -> Option<SimdTier> {
    let best = detect_tier()?.kind();
    (kind == TierKind::Avx512 || best == TierKind::Avx512Vnni).then_some(SimdTier(kind))
}

/// [`dot_i16_i16_avx512`] when AVX-512F+BW is available.
#[inline]
pub(super) fn try_dot_i16_i16(a: &[i16], b: &[i16]) -> Option<i64> {
    if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
        // SAFETY: AVX-512F+BW verified at run time; the caller asserted equal lengths.
        Some(unsafe { dot_i16_i16_avx512(a, b) })
    } else {
        None
    }
}

/// [`dot_i16_le_bytes_avx512`] when AVX-512F+BW is available.
#[inline]
pub(super) fn try_dot_i16_le_bytes(q: &[i16], doc_le_bytes: &[u8]) -> Option<i64> {
    if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
        // SAFETY: AVX-512F+BW verified at run time; the caller asserted the byte length.
        Some(unsafe { dot_i16_le_bytes_avx512(q, doc_le_bytes) })
    } else {
        None
    }
}

/// [`try_dot_i16_i16`] only when `tier` asks for AVX-512 (the CPU is still re-checked).
#[inline]
pub(super) fn try_dot_i16_i16_tier(tier: SimdTier, a: &[i16], b: &[i16]) -> Option<i64> {
    if matches!(tier.kind(), TierKind::Avx512Vnni | TierKind::Avx512) {
        try_dot_i16_i16(a, b)
    } else {
        None
    }
}

/// [`try_dot_i16_le_bytes`] only when `tier` asks for AVX-512 (the CPU is still re-checked).
#[inline]
pub(super) fn try_dot_i16_le_bytes_tier(
    tier: SimdTier,
    q: &[i16],
    doc_le_bytes: &[u8],
) -> Option<i64> {
    if matches!(tier.kind(), TierKind::Avx512Vnni | TierKind::Avx512) {
        try_dot_i16_le_bytes(q, doc_le_bytes)
    } else {
        None
    }
}
