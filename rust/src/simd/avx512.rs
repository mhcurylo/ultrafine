//! AVX-512 (`avx512f` / `avx512bw` / `avx512vl` / `avx512vnni`) kernels, split out of `simd` so the
//! coverage gate can exclude exactly these on runners whose CPU cannot execute them.

#![allow(clippy::too_many_arguments)]

use super::avx2::accum_subtile4_avx2;
use super::batch::avx2::store_subtile_batch;
use super::batch::{BatchQuery, EpilogueWidth, MAX_BATCH_Q};
use super::tile::prefetch_read_l1;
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
pub(super) unsafe fn score_tile_sdot_avx512vnni<const AHEAD: usize>(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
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

        for b in 0..n_blocks {
            let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
            let q_lo = m512_q_quads(qq[0], qq[1], qq[2], qq[3]);
            let q_hi = m512_q_quads(qq[4], qq[5], qq[6], qq[7]);

            let p0 = cp_base.add(b * TILE_BLOCK_BYTES);
            if AHEAD != 0 {
                prefetch_block_ahead(cp_base, zp_base, sp_base, b, AHEAD);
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
pub(super) unsafe fn score_subtile4_sdot_avx512vnni(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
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

        for b in 0..n_blocks {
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
            score_tile_sdot_avx512vnni::<SCAN_PREFETCH_BYTES>(
                n_blocks,
                tc,
                tz,
                ts,
                q_quads,
                q_scales,
                qhat_sums,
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
    q_l2: u64,
    q_res_l2: u64,
    out: &mut [(i64, u64)],
) {
    let count = ids.len();
    let mut tile_vals = [0i64; TILE_DOCS];
    let mut sub_vals = [0i64; SUBTILE_DOCS];
    let mut pos = 0usize;
    while pos < count {
        let first_id = ids[pos];
        let tile = first_id / TILE_DOCS;
        let mut run = 1usize;
        while pos + run < count && (ids[pos + run] / TILE_DOCS) == tile {
            run += 1;
        }
        let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
        let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        if run >= 4 {
            unsafe {
                score_tile_sdot_avx512vnni::<0>(
                    n_blocks,
                    tc,
                    tz,
                    ts,
                    q_quads,
                    q_scales,
                    qhat_sums,
                    &mut tile_vals,
                );
            }
            for r in 0..run {
                let id = ids[pos + r];
                let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                out[pos + r] = (tile_vals[id % TILE_DOCS], err);
            }
            pos += run;
        } else {
            let sub_id = first_id / SUBTILE_DOCS;
            let mut sub_run = 1usize;
            while pos + sub_run < count && (ids[pos + sub_run] / SUBTILE_DOCS) == sub_id {
                sub_run += 1;
            }
            if sub_run >= 2 {
                let sub = (first_id % TILE_DOCS) / SUBTILE_DOCS;
                unsafe {
                    score_subtile4_sdot_avx512vnni(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        sub,
                        q_quads,
                        q_scales,
                        qhat_sums,
                        &mut sub_vals,
                    );
                }
                for r in 0..sub_run {
                    let id = ids[pos + r];
                    let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                    out[pos + r] = (sub_vals[id % SUBTILE_DOCS], err);
                }
                pos += sub_run;
            } else {
                const PF: usize = 2;
                if pos + PF < count {
                    super::prefetch_doc_in_tile(
                        n_blocks,
                        tile_code_stride,
                        tile_meta_stride,
                        tile_codes,
                        tile_zps,
                        tile_steps,
                        tile,
                        ids[pos + PF],
                    );
                }
                let lane = first_id % TILE_DOCS;
                let v = unsafe {
                    score_doc_in_tile_sdot_avx512vnni(
                        n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums,
                    )
                };
                let err = q_res_l2 * (d_hat_l2[first_id] as u64) + q_l2 * (r_l2[first_id] as u64);
                out[pos] = (v, err);
                pos += 1;
            }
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
/// point is zero-extended and `|q_sum| <= 32 * 128`.
macro_rules! define_batch_avx512vnni_i32 {
    ($fn_name:ident, $q:literal, [$(($idx:tt, $acc:ident)),+ $(,)?]) => {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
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
            use core::arch::x86_64::{__m256i, __m512i, _mm256_loadu_si256, _mm512_add_epi32, _mm512_castsi512_si256, _mm512_cvtepi32_epi64, _mm512_cvtepu16_epi32, _mm512_dpbusd_epi32, _mm512_dpwssd_epi32, _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_mullo_epi32, _mm512_set1_epi8, _mm512_set1_epi32, _mm512_setzero_si512, _mm512_storeu_si512, _mm512_xor_si512};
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
                    let out_off = t * TILE_DOCS;
                    let take = (valid_docs - out_off).min(TILE_DOCS);
                    $(
                        let vp = vals.as_mut_ptr();
                        let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256($acc));
                        let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>($acc));
                        _mm512_storeu_si512(vp as *mut __m512i, lo);
                        _mm512_storeu_si512(vp.add(8) as *mut __m512i, hi);
                        store_subtile_batch(
                            &vals,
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

/// One pass of up to 8 queries over whole tiles.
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
        (Avx512BatchTable::I32(g), 2) => Some((score_tiles_batch_avx512vnni_i32_q2 as Kernel, g)),
        (Avx512BatchTable::I32(g), 3) => Some((score_tiles_batch_avx512vnni_i32_q3 as Kernel, g)),
        (Avx512BatchTable::I32(g), 4) => Some((score_tiles_batch_avx512vnni_i32_q4 as Kernel, g)),
        (Avx512BatchTable::I32(g), 5) => Some((score_tiles_batch_avx512vnni_i32_q5 as Kernel, g)),
        (Avx512BatchTable::I32(g), 6) => Some((score_tiles_batch_avx512vnni_i32_q6 as Kernel, g)),
        (Avx512BatchTable::I32(g), 7) => Some((score_tiles_batch_avx512vnni_i32_q7 as Kernel, g)),
        (Avx512BatchTable::I32(g), _) => Some((score_tiles_batch_avx512vnni_i32_q8 as Kernel, g)),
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
            score_tile_sdot_avx512vnni::<0>(
                n_blocks, tile_codes, tile_zps, tile_steps, q_quads, q_scales, qhat_sums, out,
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
            score_subtile4_sdot_avx512vnni(
                n_blocks, tile_codes, tile_zps, tile_steps, sub, q_quads, q_scales, qhat_sums, out,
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
