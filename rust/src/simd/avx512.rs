//! AVX-512 (`avx512f` / `avx512bw` / `avx512vl` / `avx512vnni`) kernels, split out of `simd` so the
//! coverage gate can exclude exactly these on runners whose CPU cannot execute them.

#![allow(clippy::too_many_arguments)]

use super::*;

#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub(super) unsafe fn dot_i16_u8_32_avx512(q: *const i16, dq: *const u8) -> i32 {
    use core::arch::x86_64::*;

    let d_u8 = _mm256_loadu_si256(dq as *const __m256i);
    let d_i16 = _mm512_cvtepu8_epi16(d_u8);
    let q_i16 = _mm512_loadu_si512(q as *const __m512i);
    let prod = _mm512_madd_epi16(q_i16, d_i16);
    _mm512_reduce_add_epi32(prod)
}

#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub(super) unsafe fn score_doc_blocks_avx512(
    q_padded: &[i16],
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    q_sums: &[i32],
) -> i64 {
    use core::arch::x86_64::*;

    let n_blocks = zps.len();
    let qp = q_padded.as_ptr();
    let cp = codes.as_ptr();
    let zp = zps.as_ptr();
    let sp = steps.as_ptr();
    let qsp = q_sums.as_ptr();

    let mut acc = _mm256_setzero_si256();
    let mut b = 0usize;
    while b + 4 <= n_blocks {
        let off = b * 32;
        let p0 = _mm512_madd_epi16(
            _mm512_loadu_si512(qp.add(off) as *const __m512i),
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(cp.add(off) as *const __m256i)),
        );
        let p1 = _mm512_madd_epi16(
            _mm512_loadu_si512(qp.add(off + 32) as *const __m512i),
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(cp.add(off + 32) as *const __m256i)),
        );
        let p2 = _mm512_madd_epi16(
            _mm512_loadu_si512(qp.add(off + 64) as *const __m512i),
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(cp.add(off + 64) as *const __m256i)),
        );
        let p3 = _mm512_madd_epi16(
            _mm512_loadu_si512(qp.add(off + 96) as *const __m512i),
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(cp.add(off + 96) as *const __m256i)),
        );

        let s0 = _mm256_add_epi32(_mm512_castsi512_si256(p0), _mm512_extracti64x4_epi64(p0, 1));
        let s1 = _mm256_add_epi32(_mm512_castsi512_si256(p1), _mm512_extracti64x4_epi64(p1, 1));
        let s2 = _mm256_add_epi32(_mm512_castsi512_si256(p2), _mm512_extracti64x4_epi64(p2, 1));
        let s3 = _mm256_add_epi32(_mm512_castsi512_si256(p3), _mm512_extracti64x4_epi64(p3, 1));

        acc = reduce4_and_madd_avx2([s0, s1, s2, s3], zp.add(b), sp.add(b), qsp.add(b), acc);
        b += 4;
    }

    let mut lanes = [0i64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut val = lanes[0] + lanes[1] + lanes[2] + lanes[3];

    while b < n_blocks {
        let off = b * 32;
        let dot_b = dot_i16_u8_32_avx512(qp.add(off), cp.add(off));
        val += (zps[b] as i64) * (q_sums[b] as i64) + (steps[b] as i64) * (dot_b as i64);
        b += 1;
    }
    val
}

#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn score_docs_tracked_avx512<F>(
    base: usize,
    count: usize,
    padded_dim: usize,
    n_blocks: usize,
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    r_l2: &[u32],
    q_padded: &[i16],
    q_sums: &[i32],
    q_l2: u64,
    doc_at: &F,
    out: &mut [(i64, u64)],
) where
    F: Fn(usize) -> usize,
{
    for (j, slot) in out[..count].iter_mut().enumerate() {
        let doc_idx = doc_at(base + j);
        let code_base = doc_idx * padded_dim;
        let blk_base = doc_idx * n_blocks;
        let v = score_doc_blocks_avx512(
            q_padded,
            &codes[code_base..code_base + padded_dim],
            &zps[blk_base..blk_base + n_blocks],
            &steps[blk_base..blk_base + n_blocks],
            q_sums,
        );
        *slot = (v, q_l2 * (r_l2[doc_idx] as u64));
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn dot_i16_i16_avx512(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::x86_64::*;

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

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn dot_i16_le_bytes_avx512(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::x86_64::*;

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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
pub(super) unsafe fn m512_q_quads(
    q0: i32,
    q1: i32,
    q2: i32,
    q3: i32,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;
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
    use core::arch::x86_64::*;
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn score_tile_sdot_avx512vnni(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    use core::arch::x86_64::*;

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
        let d0 = subtile_dpbusd_avx512vnni(p0, q_lo, q_hi, mask_80);
        let d1 = subtile_dpbusd_avx512vnni(p0.add(SUBTILE_BLOCK_BYTES), q_lo, q_hi, mask_80);
        let d2 = subtile_dpbusd_avx512vnni(p0.add(2 * SUBTILE_BLOCK_BYTES), q_lo, q_hi, mask_80);
        let d3 = subtile_dpbusd_avx512vnni(p0.add(3 * SUBTILE_BLOCK_BYTES), q_lo, q_hi, mask_80);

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
    use core::arch::x86_64::*;

    let mask_80 = _mm512_set1_epi8(-128);
    let mut acc = _mm256_setzero_si256();
    let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES);
    let zp_base = tile_zps.as_ptr().add(sub * SUBTILE_DOCS);
    let sp_base = tile_steps.as_ptr().add(sub * SUBTILE_DOCS);

    for b in 0..n_blocks {
        let qq = &q_quads[b * QUADS_PER_BLOCK..(b + 1) * QUADS_PER_BLOCK];
        let q_lo = m512_q_quads(qq[0], qq[1], qq[2], qq[3]);
        let q_hi = m512_q_quads(qq[4], qq[5], qq[6], qq[7]);
        let d = subtile_dpbusd_avx512vnni(cp_base.add(b * TILE_BLOCK_BYTES), q_lo, q_hi, mask_80);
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
    use core::arch::x86_64::*;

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
    use core::arch::x86_64::*;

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
        score_tile_sdot_avx512vnni(
            n_blocks,
            tc,
            tz,
            ts,
            q_quads,
            q_scales,
            qhat_sums,
            &mut tile_vals,
        );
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
            score_tile_sdot_avx512vnni(
                n_blocks,
                tc,
                tz,
                ts,
                q_quads,
                q_scales,
                qhat_sums,
                &mut tile_vals,
            );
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
                for r in 0..sub_run {
                    let id = ids[pos + r];
                    let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
                    out[pos + r] = (sub_vals[id % SUBTILE_DOCS], err);
                }
                pos += sub_run;
            } else {
                let lane = first_id % TILE_DOCS;
                let v = score_doc_in_tile_sdot_avx512vnni(
                    n_blocks, tc, tz, ts, lane, q_i8, q_scales, qhat_sums,
                );
                let err = q_res_l2 * (d_hat_l2[first_id] as u64) + q_l2 * (r_l2[first_id] as u64);
                out[pos] = (v, err);
                pos += 1;
            }
        }
    }
}

/// AVX-512 VNNI batch, register-blocked across queries. Per (block, 4-doc sub-stripe) the two
/// 64-byte code halves are loaded and biased (`^ 0x80`) once and the zero-point / step lanes are
/// widened once; each query then costs 2 `vpdpbusd` against its precomputed quad broadcasts plus
/// the shared epilogue. Same arithmetic as `subtile_dpbusd_avx512vnni` + `accum_subtile4_avx2`.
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
    outs: &mut [&mut [(i64, u64)]],
) {
    use core::arch::x86_64::*;
    let nq = queries.len();
    let mask_80 = _mm512_set1_epi8(-128);
    // tbl[(q * n_blocks + b) * 2 + h]: query q's quads 4h..4h+4 of block b, one per 128-bit lane.
    let mut tbl: Vec<__m512i> = Vec::with_capacity(nq * n_blocks * 2);
    for q in queries {
        for qq in q.q_quads.as_chunks::<QUADS_PER_BLOCK>().0 {
            tbl.push(m512_q_quads(qq[0], qq[1], qq[2], qq[3]));
            tbl.push(m512_q_quads(qq[4], qq[5], qq[6], qq[7]));
        }
    }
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
                let c_lo = _mm512_xor_si512(_mm512_loadu_si512(p as *const __m512i), mask_80);
                let c_hi =
                    _mm512_xor_si512(_mm512_loadu_si512(p.add(64) as *const __m512i), mask_80);
                let meta = b * TILE_DOCS + sub * SUBTILE_DOCS;
                let steps_64 =
                    _mm256_cvtepu16_epi64(_mm_loadl_epi64(ts.add(meta) as *const __m128i));
                let zps_64 = _mm256_cvtepi16_epi64(_mm_loadl_epi64(tz.add(meta) as *const __m128i));
                for (qi, q) in queries.iter().enumerate() {
                    let qt = tbl.as_ptr().add((qi * n_blocks + b) * 2);
                    let dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c_lo, *qt);
                    let dp = _mm512_dpbusd_epi32(dp, c_hi, *qt.add(1));
                    let s256 = _mm256_add_epi32(
                        _mm512_castsi512_si256(dp),
                        _mm512_extracti64x4_epi64::<1>(dp),
                    );
                    let dot = _mm_add_epi32(
                        _mm256_castsi256_si128(s256),
                        _mm256_extracti128_si256::<1>(s256),
                    );
                    let d = _mm_mullo_epi32(dot, _mm_set1_epi32(*q.q_scales.get_unchecked(b)));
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

/// Runs [`score_doc_blocks_avx512`] when `tier` is Avx512Vnni or Avx512; `None` otherwise (the caller falls through
/// to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller still runs).
#[inline]
pub(super) fn try_score_doc_blocks_avx512(
    tier: SimdTier,
    q_padded: &[i16],
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    q_sums: &[i32],
) -> Option<i64> {
    if matches!(tier.kind(), TierKind::Avx512Vnni | TierKind::Avx512) {
        // SAFETY: tiers come from `SimdTier::detect()` (the callers' contract), so the CPU has the
        // features this kernel enables; argument invariants are asserted by the callers.
        Some(unsafe { score_doc_blocks_avx512(q_padded, codes, zps, steps, q_sums) })
    } else {
        None
    }
}

/// Runs [`score_docs_tracked_avx512`] when `tier` is Avx512Vnni or Avx512; `false` otherwise (the caller falls through
/// to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller still runs).
#[inline]
pub(super) fn try_score_docs_tracked_avx512<F>(
    tier: SimdTier,
    base: usize,
    count: usize,
    padded_dim: usize,
    n_blocks: usize,
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    r_l2: &[u32],
    q_padded: &[i16],
    q_sums: &[i32],
    q_l2: u64,
    doc_at: &F,
    out: &mut [(i64, u64)],
) -> bool
where
    F: Fn(usize) -> usize,
{
    if matches!(tier.kind(), TierKind::Avx512Vnni | TierKind::Avx512) {
        // SAFETY: tiers come from `SimdTier::detect()` (the callers' contract), so the CPU has the
        // features this kernel enables; argument invariants are asserted by the callers.
        unsafe {
            score_docs_tracked_avx512(
                base, count, padded_dim, n_blocks, codes, zps, steps, r_l2, q_padded, q_sums, q_l2,
                doc_at, out,
            )
        }
        true
    } else {
        false
    }
}

/// Runs [`score_tile_sdot_avx512vnni`] when `tier` is Avx512Vnni; `false` otherwise (the caller falls through
/// to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller still runs).
#[inline]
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
            score_tile_sdot_avx512vnni(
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

/// Runs [`score_tiles_batch_avx512vnni`] when `tier` is Avx512Vnni; `false` otherwise (the caller falls through
/// to its AVX2 / scalar arms, so on CPUs without AVX-512 every line of the caller still runs).
#[inline]
pub(super) fn try_score_tiles_batch_avx512vnni(
    tier: SimdTier,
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
    if matches!(tier.kind(), TierKind::Avx512Vnni) {
        // SAFETY: tiers come from `SimdTier::detect()` (the callers' contract), so the CPU has the
        // features this kernel enables; argument invariants are asserted by the callers.
        unsafe {
            score_tiles_batch_avx512vnni(
                start_tile, n_tiles, valid_docs, n_blocks, tile_codes, tile_zps, tile_steps, r_l2,
                d_hat_l2, queries, outs,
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
pub(super) fn try_new_tier(kind: TierKind) -> Option<SimdTier> {
    let best = detect_tier()?.kind();
    (kind == TierKind::Avx512 || best == TierKind::Avx512Vnni).then_some(SimdTier(kind))
}

/// [`dot_i16_u8_32_avx512`] when AVX-512F+BW is available (compile time or run time).
#[inline]
pub(super) fn try_dot_i16_u8_32(q: &[i16], dq: &[u8]) -> Option<i32> {
    if cfg!(all(target_feature = "avx512f", target_feature = "avx512bw"))
        || (std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw"))
    {
        // SAFETY: AVX-512F+BW verified above; the caller asserted both slices hold >= 32 values.
        Some(unsafe { dot_i16_u8_32_avx512(q.as_ptr(), dq.as_ptr()) })
    } else {
        None
    }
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

/// [`try_dot_i16_u8_32`] only when `tier` asks for AVX-512 (the CPU is still re-checked).
#[inline]
pub(super) fn try_dot_i16_u8_32_tier(tier: SimdTier, q: &[i16], dq: &[u8]) -> Option<i32> {
    if matches!(tier.kind(), TierKind::Avx512Vnni | TierKind::Avx512) {
        try_dot_i16_u8_32(q, dq)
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
