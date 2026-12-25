//! `x86_64` AVX2 single-query kernels.

use crate::simd::QUADS_PER_BLOCK;
use crate::simd::SUBTILE_BLOCK_BYTES;
use crate::simd::SUBTILE_DOCS;
use crate::simd::TILE_BLOCK_BYTES;
use crate::simd::TILE_DOCS;
use crate::simd::tile::{emit_tracked, prefetch_doc_in_tile};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_i16_i16_avx2(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cmpeq_epi32,
        _mm256_cvtepi32_epi64, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_set1_epi32, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_sub_epi32,
    };
    unsafe {
        let n = a.len();
        let mut i = 0usize;
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let min_i32 = _mm256_set1_epi32(i32::MIN);
        let mut ovf = _mm256_setzero_si256();
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        while i + 16 <= n {
            let a0 = _mm256_loadu_si256(pa.add(i) as *const __m256i);
            let b0 = _mm256_loadu_si256(pb.add(i) as *const __m256i);
            let prod = _mm256_madd_epi16(a0, b0);
            // Only (+2^31) overflows signed 32-bit madd_epi16, wrapping uniquely to i32::MIN.
            let eq = _mm256_cmpeq_epi32(prod, min_i32);
            ovf = _mm256_sub_epi32(ovf, eq);
            let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
            let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
            acc0 = _mm256_add_epi64(acc0, lo64);
            acc1 = _mm256_add_epi64(acc1, hi64);
            i += 16;
        }

        let acc = _mm256_add_epi64(acc0, acc1);
        let mut tmp = [0i64; 4];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
        let mut ovf_lanes = [0u32; 8];
        _mm256_storeu_si256(ovf_lanes.as_mut_ptr() as *mut __m256i, ovf);
        let ovf_total: i64 = ovf_lanes.iter().map(|&x| x as i64).sum();
        let mut total = tmp[0] + tmp[1] + tmp[2] + tmp[3] + (ovf_total << 32);
        while i < n {
            total += (a[i] as i64) * (b[i] as i64);
            i += 1;
        }
        total
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_i16_le_bytes_avx2(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cmpeq_epi32,
        _mm256_cvtepi32_epi64, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_set1_epi32, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_sub_epi32,
    };
    unsafe {
        let n = q.len();
        let mut i = 0usize;
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let min_i32 = _mm256_set1_epi32(i32::MIN);
        let mut ovf = _mm256_setzero_si256();
        let pq = q.as_ptr();
        let pb = doc_le_bytes.as_ptr();

        while i + 16 <= n {
            let a0 = _mm256_loadu_si256(pq.add(i) as *const __m256i);
            let b0 = _mm256_loadu_si256(pb.add(i * 2) as *const __m256i);
            let prod = _mm256_madd_epi16(a0, b0);
            let eq = _mm256_cmpeq_epi32(prod, min_i32);
            ovf = _mm256_sub_epi32(ovf, eq);
            let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
            let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
            acc0 = _mm256_add_epi64(acc0, lo64);
            acc1 = _mm256_add_epi64(acc1, hi64);
            i += 16;
        }

        let acc = _mm256_add_epi64(acc0, acc1);
        let mut tmp = [0i64; 4];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
        let mut ovf_lanes = [0u32; 8];
        _mm256_storeu_si256(ovf_lanes.as_mut_ptr() as *mut __m256i, ovf);
        let ovf_total: i64 = ovf_lanes.iter().map(|&x| x as i64).sum();
        let mut total = tmp[0] + tmp[1] + tmp[2] + tmp[3] + (ovf_total << 32);
        while i < n {
            let v = i16::from_le_bytes([doc_le_bytes[i * 2], doc_le_bytes[i * 2 + 1]]);
            total += (q[i] as i64) * (v as i64);
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn accum_subtile4_avx2(
    acc: core::arch::x86_64::__m256i,
    dot_128: core::arch::x86_64::__m128i,
    zp_ptr: *const i16,
    sp_ptr: *const u16,
    qsum_64: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{
        __m128i, _mm_loadl_epi64, _mm256_add_epi64, _mm256_cvtepi16_epi64, _mm256_cvtepi32_epi64,
        _mm256_cvtepu16_epi64, _mm256_mul_epi32,
    };
    unsafe {
        let dots_64 = _mm256_cvtepi32_epi64(dot_128);
        let steps_64 = _mm256_cvtepu16_epi64(_mm_loadl_epi64(sp_ptr as *const __m128i));
        let zps_64 = _mm256_cvtepi16_epi64(_mm_loadl_epi64(zp_ptr as *const __m128i));
        let prod_step = _mm256_mul_epi32(dots_64, steps_64);
        let prod_zp = _mm256_mul_epi32(zps_64, qsum_64);
        _mm256_add_epi64(acc, _mm256_add_epi64(prod_step, prod_zp))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn subtile_dot_s_avx2(
    sub_ptr: *const i8,
    qq: &[i32],
    bias: i32,
    qscale: i32,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_castps_si128, _mm_castsi128_ps, _mm_loadu_si128,
        _mm_mullo_epi32, _mm_set1_epi32, _mm_shuffle_ps, _mm256_add_epi32, _mm256_castsi256_si128,
        _mm256_cvtepi8_epi16, _mm256_extracti128_si256, _mm256_madd_epi16, _mm256_setzero_si256,
        _mm256_shuffle_epi32,
    };
    unsafe {
        let mut pair_acc = _mm256_setzero_si256();
        for (g, &q_quad) in qq.iter().enumerate().take(QUADS_PER_BLOCK) {
            let c_128 = _mm_loadu_si128(sub_ptr.add(g * 16) as *const __m128i);
            let c_16 = _mm256_cvtepi8_epi16(c_128);
            let q_16 = _mm256_cvtepi8_epi16(_mm_set1_epi32(q_quad));
            pair_acc = _mm256_add_epi32(pair_acc, _mm256_madd_epi16(c_16, q_16));
        }
        let shuf = _mm256_shuffle_epi32(pair_acc, 0b10_11_00_01);
        let summed = _mm256_add_epi32(pair_acc, shuf);
        let lo = _mm_castsi128_ps(_mm256_castsi256_si128(summed));
        let hi = _mm_castsi128_ps(_mm256_extracti128_si256::<1>(summed));
        let dot_s = _mm_castps_si128(_mm_shuffle_ps(lo, hi, 0b10_00_10_00));
        _mm_mullo_epi32(
            _mm_add_epi32(dot_s, _mm_set1_epi32(bias)),
            _mm_set1_epi32(qscale),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn score_tile_sdot_avx2(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    use core::arch::x86_64::{
        __m256i, _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_storeu_si256,
    };
    unsafe {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        let cp_base = tile_codes.as_ptr();
        let zp_base = tile_zps.as_ptr();
        let sp_base = tile_steps.as_ptr();

        for b in 0..n_blocks {
            let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
            let bias = bias_128[b];
            let qscale = q_scales[b];
            let qsum_64 = _mm256_set1_epi64x(qhat_sums[b] as i64);
            let p0 = cp_base.add(b * TILE_BLOCK_BYTES);

            let d0 = subtile_dot_s_avx2(p0, qq, bias, qscale);
            let d1 = subtile_dot_s_avx2(p0.add(SUBTILE_BLOCK_BYTES), qq, bias, qscale);
            let d2 = subtile_dot_s_avx2(p0.add(2 * SUBTILE_BLOCK_BYTES), qq, bias, qscale);
            let d3 = subtile_dot_s_avx2(p0.add(3 * SUBTILE_BLOCK_BYTES), qq, bias, qscale);

            let meta_off = b * TILE_DOCS;
            acc0 = accum_subtile4_avx2(
                acc0,
                d0,
                zp_base.add(meta_off),
                sp_base.add(meta_off),
                qsum_64,
            );
            acc1 = accum_subtile4_avx2(
                acc1,
                d1,
                zp_base.add(meta_off + 4),
                sp_base.add(meta_off + 4),
                qsum_64,
            );
            acc2 = accum_subtile4_avx2(
                acc2,
                d2,
                zp_base.add(meta_off + 8),
                sp_base.add(meta_off + 8),
                qsum_64,
            );
            acc3 = accum_subtile4_avx2(
                acc3,
                d3,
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn score_subtile4_sdot_avx2(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) {
    use core::arch::x86_64::{
        __m256i, _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_storeu_si256,
    };
    unsafe {
        let mut acc = _mm256_setzero_si256();
        let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES);
        let zp_base = tile_zps.as_ptr().add(sub * SUBTILE_DOCS);
        let sp_base = tile_steps.as_ptr().add(sub * SUBTILE_DOCS);

        for b in 0..n_blocks {
            let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
            let sd = subtile_dot_s_avx2(
                cp_base.add(b * TILE_BLOCK_BYTES),
                qq,
                bias_128[b],
                q_scales[b],
            );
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn score_doc_in_tile_sdot_avx2(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
) -> i64 {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_loadu_si128, _mm_set_epi32,
        _mm_shuffle_epi32, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepi8_epi16,
        _mm256_extracti128_si256, _mm256_madd_epi16,
    };
    unsafe {
        let sub = lane >> 2;
        let d = lane & 3;
        let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
        let zp_base = tile_zps.as_ptr().add(lane);
        let sp_base = tile_steps.as_ptr().add(lane);
        let qp_base = q_i8.as_ptr();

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

            let c_lo = _mm256_cvtepi8_epi16(_mm_set_epi32(c3, c2, c1, c0));
            let c_hi = _mm256_cvtepi8_epi16(_mm_set_epi32(c7, c6, c5, c4));
            let qp = qp_base.add(b * 32);
            let q_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp as *const __m128i));
            let q_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.add(16) as *const __m128i));

            let sum =
                _mm256_add_epi32(_mm256_madd_epi16(c_lo, q_lo), _mm256_madd_epi16(c_hi, q_hi));
            let s128 = _mm_add_epi32(
                _mm256_castsi256_si128(sum),
                _mm256_extracti128_si256::<1>(sum),
            );
            let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0b01_00_11_10));
            let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0b10_11_00_01));
            let dot_s = _mm_cvtsi128_si32(s32);

            let scaled_dot = (dot_s + bias_128[b]) * q_scales[b];
            let meta_off = b * TILE_DOCS;
            acc += (*zp_base.add(meta_off) as i64) * (qhat_sums[b] as i64)
                + (*sp_base.add(meta_off) as i64) * (scaled_dot as i64);
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn score_doc_in_tile_i16_avx2(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_padded: &[i16],
    q_sums: &[i32],
) -> i64 {
    use core::arch::x86_64::{
        __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_set_epi32, _mm_set1_epi8, _mm_shuffle_epi32,
        _mm_xor_si128, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepu8_epi16,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
    };
    unsafe {
        let sub = lane >> 2;
        let d = lane & 3;
        let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES + d * 4);
        let zp_base = tile_zps.as_ptr().add(lane);
        let sp_base = tile_steps.as_ptr().add(lane);
        let qp_base = q_padded.as_ptr();
        let mask_80 = _mm_set1_epi8(-128);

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

            let d0 = _mm256_cvtepu8_epi16(_mm_xor_si128(_mm_set_epi32(c3, c2, c1, c0), mask_80));
            let d1 = _mm256_cvtepu8_epi16(_mm_xor_si128(_mm_set_epi32(c7, c6, c5, c4), mask_80));
            let qp = qp_base.add(b * 32);
            let q0 = _mm256_loadu_si256(qp as *const __m256i);
            let q1 = _mm256_loadu_si256(qp.add(16) as *const __m256i);

            let sum = _mm256_add_epi32(_mm256_madd_epi16(q0, d0), _mm256_madd_epi16(q1, d1));
            let s128 = _mm_add_epi32(
                _mm256_castsi256_si128(sum),
                _mm256_extracti128_si256::<1>(sum),
            );
            let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0b01_00_11_10));
            let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0b10_11_00_01));
            let dot_b = _mm_cvtsi128_si32(s32);

            let meta_off = b * TILE_DOCS;
            val += (*zp_base.add(meta_off) as i64) * (q_sum as i64)
                + (*sp_base.add(meta_off) as i64) * (dot_b as i64);
        }
        val
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn score_tiles_tracked_avx2(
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
    bias_128: &[i32],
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
            score_tile_sdot_avx2(
                n_blocks,
                tc,
                tz,
                ts,
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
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

/// The centres of whole tiles into `out` and the largest centre of each tile into `tops`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn score_tiles_values_avx2(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [[i64; TILE_DOCS]],
    tops: &mut [i64],
) {
    use core::arch::x86_64::{
        _mm_cvtsi128_si64, _mm256_blendv_epi8, _mm256_castsi256_si128, _mm256_cmpgt_epi64,
        _mm256_loadu_si256, _mm256_permute4x64_epi64, _mm256_unpackhi_epi64,
    };
    let (cs, ms) = (n_blocks * TILE_BLOCK_BYTES, n_blocks * TILE_DOCS);
    for ((t, vals), top) in out.iter_mut().enumerate().zip(tops) {
        unsafe {
            score_tile_sdot_avx2(
                n_blocks,
                &tile_codes[t * cs..(t + 1) * cs],
                &tile_zps[t * ms..(t + 1) * ms],
                &tile_steps[t * ms..(t + 1) * ms],
                q_quads,
                q_scales,
                qhat_sums,
                bias_128,
                vals,
            );
            // Without a branch: which lane is the largest is unpredictable.
            let max = |a, b| _mm256_blendv_epi8(b, a, _mm256_cmpgt_epi64(a, b));
            let at = |i: usize| _mm256_loadu_si256(vals.as_ptr().add(i).cast());
            let m = max(max(at(0), at(4)), max(at(8), at(12)));
            let m = max(m, _mm256_permute4x64_epi64::<0b01_00_11_10>(m));
            let m = max(m, _mm256_unpackhi_epi64(m, m));
            *top = _mm_cvtsi128_si64(_mm256_castsi256_si128(m));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn score_filtered_tracked_avx2(
    ids: &[usize],
    count: usize,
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
    let mut tile_vals = [0i64; TILE_DOCS];
    let mut sub_vals = [0i64; SUBTILE_DOCS];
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
        let tc = &tile_codes[tile * tile_code_stride..(tile + 1) * tile_code_stride];
        let tz = &tile_zps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        let ts = &tile_steps[tile * tile_meta_stride..(tile + 1) * tile_meta_stride];
        if run >= 2 {
            if sub_mask.count_ones() >= 3 {
                unsafe {
                    score_tile_sdot_avx2(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        q_quads,
                        q_scales,
                        qhat_sums,
                        bias_128,
                        &mut tile_vals,
                    );
                }
            } else {
                let mut m = sub_mask;
                while m != 0 {
                    let sub = m.trailing_zeros() as usize;
                    m &= m - 1;
                    unsafe {
                        score_subtile4_sdot_avx2(
                            n_blocks,
                            tc,
                            tz,
                            ts,
                            sub,
                            q_quads,
                            q_scales,
                            qhat_sums,
                            bias_128,
                            &mut sub_vals,
                        );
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
            pos += run;
        } else {
            const PF: usize = 2;
            if pos + PF < ids.len() {
                prefetch_doc_in_tile(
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
                score_doc_in_tile_sdot_avx2(
                    n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums, bias_128,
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
            pos += 1;
        }
    }
}
