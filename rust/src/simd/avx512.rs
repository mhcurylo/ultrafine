//! AVX-512 (`avx512f` / `avx512bw` / `avx512vl` / `avx512vnni`) kernels, split out of `simd` so the
//! coverage gate can exclude exactly these on runners whose CPU cannot execute them.

#![allow(clippy::too_many_arguments)]

use super::*;

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn dot_i16_i16_avx512(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::x86_64::*;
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
    use core::arch::x86_64::*;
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

/// Up to `2048` dimensions (`64` blocks x `2` ZMM vectors) fits inline without heap allocation.
const STACK_PACK_BLOCKS: usize = 64;

/// Pre-packed query quad broadcasts (`2 * n_blocks` `__m512i` entries) shared across tiles.
pub(super) struct Avx512QueryPack {
    n_blocks: usize,
    inline: [core::mem::MaybeUninit<core::arch::x86_64::__m512i>; STACK_PACK_BLOCKS * 2],
    heap: Vec<core::arch::x86_64::__m512i>,
}

// SAFETY: populated once in `Avx512QueryPack::new` and never mutated afterward; `__m512i` is `Copy + Send + Sync`.
unsafe impl Sync for Avx512QueryPack {}

impl Avx512QueryPack {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn new_inner(n_blocks: usize, q_quads: &[i32]) -> Self {
        use core::mem::MaybeUninit;
        let mut inline = [MaybeUninit::uninit(); STACK_PACK_BLOCKS * 2];
        let mut heap = Vec::new();
        if n_blocks <= STACK_PACK_BLOCKS {
            for (b, qq) in q_quads.as_chunks::<QUADS_PER_BLOCK>().0.iter().enumerate() {
                // SAFETY: `qq` has length 8 and AVX-512F/BW/VL/VNNI is active.
                inline[2 * b].write(unsafe { m512_q_quads(qq[0], qq[1], qq[2], qq[3]) });
                inline[2 * b + 1].write(unsafe { m512_q_quads(qq[4], qq[5], qq[6], qq[7]) });
            }
        } else {
            heap.reserve_exact(n_blocks * 2);
            for qq in q_quads.as_chunks::<QUADS_PER_BLOCK>().0 {
                // SAFETY: `qq` has length 8 and AVX-512F/BW/VL/VNNI is active.
                heap.push(unsafe { m512_q_quads(qq[0], qq[1], qq[2], qq[3]) });
                heap.push(unsafe { m512_q_quads(qq[4], qq[5], qq[6], qq[7]) });
            }
        }
        Self {
            n_blocks,
            inline,
            heap,
        }
    }

    #[inline]
    pub(super) fn new(n_blocks: usize, q_quads: &[i32]) -> Self {
        assert_eq!(q_quads.len(), n_blocks * QUADS_PER_BLOCK);
        // SAFETY: only constructed when `SimdTier` verified AVX-512F/BW/VL/VNNI.
        unsafe { Self::new_inner(n_blocks, q_quads) }
    }

    #[inline]
    fn as_ptr(&self) -> *const core::arch::x86_64::__m512i {
        if self.n_blocks <= STACK_PACK_BLOCKS {
            self.inline.as_ptr().cast()
        } else {
            self.heap.as_ptr()
        }
    }
}

/// Pack `q_quads` once for AVX-512 VNNI single-query scoring when `tier` is `Avx512Vnni`.
#[inline]
pub(super) fn try_new_query_pack(
    tier: SimdTier,
    n_blocks: usize,
    q_quads: &[i32],
) -> Option<Avx512QueryPack> {
    matches!(tier.kind(), TierKind::Avx512Vnni).then(|| Avx512QueryPack::new(n_blocks, q_quads))
}

/// Fold two 4-doc `dpbusd` accumulators into 8 `i32` dot sums `[d0..d7]`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn dpbusd_pair_to_dot8(
    dp0: core::arch::x86_64::__m512i,
    dp1: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let lo = _mm512_shuffle_i64x2::<0x88>(dp0, dp1);
    let hi = _mm512_shuffle_i64x2::<0xDD>(dp0, dp1);
    let sum = _mm512_add_epi32(lo, hi);
    let ac = _mm512_castsi512_si256(_mm512_shuffle_i64x2::<0x88>(sum, sum));
    let bd = _mm512_castsi512_si256(_mm512_shuffle_i64x2::<0xDD>(sum, sum));
    _mm256_add_epi32(ac, bd)
}

/// Widen and accumulate 8 scaled `i32` dot products plus `zp * qhat_sum` at full 512-bit ZMM width.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn accum_subtile8_avx512(
    acc: core::arch::x86_64::__m512i,
    scaled_dot8: core::arch::x86_64::__m256i,
    zp_ptr: *const i16,
    step_ptr: *const u16,
    qsum_64: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;
    unsafe {
        let dots_64 = _mm512_cvtepi32_epi64(scaled_dot8);
        let steps_64 = _mm512_cvtepu16_epi64(_mm_loadu_si128(step_ptr as *const __m128i));
        let zps_64 = _mm512_cvtepi16_epi64(_mm_loadu_si128(zp_ptr as *const __m128i));
        let prod_step = _mm512_mul_epi32(dots_64, steps_64);
        let prod_zp = _mm512_mul_epi32(zps_64, qsum_64);
        _mm512_add_epi64(acc, _mm512_add_epi64(prod_step, prod_zp))
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_tile_sdot_avx512vnni_packed(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_packed: *const core::arch::x86_64::__m512i,
    q_scales: &[i32],
    qhat_sums: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    use core::arch::x86_64::*;
    unsafe {
        let mask_80 = _mm512_set1_epi8(-128);
        let mut acc01 = _mm512_setzero_si512();
        let mut acc23 = _mm512_setzero_si512();

        let cp_base = tile_codes.as_ptr();
        let zp_base = tile_zps.as_ptr();
        let sp_base = tile_steps.as_ptr();

        for b in 0..n_blocks {
            let q_lo = *q_packed.add(2 * b);
            let q_hi = *q_packed.add(2 * b + 1);

            let p0 = cp_base.add(b * TILE_BLOCK_BYTES);
            let c0_lo = _mm512_xor_si512(_mm512_loadu_si512(p0 as *const __m512i), mask_80);
            let c0_hi = _mm512_xor_si512(_mm512_loadu_si512(p0.add(64) as *const __m512i), mask_80);
            let dp0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c0_lo, q_lo);
            let dp0 = _mm512_dpbusd_epi32(dp0, c0_hi, q_hi);

            let p1 = p0.add(SUBTILE_BLOCK_BYTES);
            let c1_lo = _mm512_xor_si512(_mm512_loadu_si512(p1 as *const __m512i), mask_80);
            let c1_hi = _mm512_xor_si512(_mm512_loadu_si512(p1.add(64) as *const __m512i), mask_80);
            let dp1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c1_lo, q_lo);
            let dp1 = _mm512_dpbusd_epi32(dp1, c1_hi, q_hi);

            let p2 = p0.add(2 * SUBTILE_BLOCK_BYTES);
            let c2_lo = _mm512_xor_si512(_mm512_loadu_si512(p2 as *const __m512i), mask_80);
            let c2_hi = _mm512_xor_si512(_mm512_loadu_si512(p2.add(64) as *const __m512i), mask_80);
            let dp2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c2_lo, q_lo);
            let dp2 = _mm512_dpbusd_epi32(dp2, c2_hi, q_hi);

            let p3 = p0.add(3 * SUBTILE_BLOCK_BYTES);
            let c3_lo = _mm512_xor_si512(_mm512_loadu_si512(p3 as *const __m512i), mask_80);
            let c3_hi = _mm512_xor_si512(_mm512_loadu_si512(p3.add(64) as *const __m512i), mask_80);
            let dp3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c3_lo, q_lo);
            let dp3 = _mm512_dpbusd_epi32(dp3, c3_hi, q_hi);

            let qscale_v = _mm256_set1_epi32(q_scales[b]);
            let d01 = _mm256_mullo_epi32(dpbusd_pair_to_dot8(dp0, dp1), qscale_v);
            let d23 = _mm256_mullo_epi32(dpbusd_pair_to_dot8(dp2, dp3), qscale_v);
            let qsum_64 = _mm512_set1_epi64(qhat_sums[b] as i64);
            let meta_off = b * TILE_DOCS;

            acc01 = accum_subtile8_avx512(
                acc01,
                d01,
                zp_base.add(meta_off),
                sp_base.add(meta_off),
                qsum_64,
            );
            acc23 = accum_subtile8_avx512(
                acc23,
                d23,
                zp_base.add(meta_off + 8),
                sp_base.add(meta_off + 8),
                qsum_64,
            );
        }

        let op = out.as_mut_ptr();
        _mm512_storeu_si512(op as *mut __m512i, acc01);
        _mm512_storeu_si512(op.add(8) as *mut __m512i, acc23);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_tile_sdot_avx512vnni(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_quads: &[i32],
    q_scales: &[i32],
    qhat_sums: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    let pack = Avx512QueryPack::new(n_blocks, q_quads);
    unsafe {
        score_tile_sdot_avx512vnni_packed(
            n_blocks,
            tile_codes,
            tile_zps,
            tile_steps,
            pack.as_ptr(),
            q_scales,
            qhat_sums,
            out,
        );
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_subtile4_sdot_avx512vnni_packed(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_packed: *const core::arch::x86_64::__m512i,
    q_scales: &[i32],
    qhat_sums: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) {
    use core::arch::x86_64::*;
    unsafe {
        let mask_80 = _mm512_set1_epi8(-128);
        let mut acc = _mm256_setzero_si256();
        let cp_base = tile_codes.as_ptr().add(sub * SUBTILE_BLOCK_BYTES);
        let zp_base = tile_zps.as_ptr().add(sub * SUBTILE_DOCS);
        let sp_base = tile_steps.as_ptr().add(sub * SUBTILE_DOCS);

        for b in 0..n_blocks {
            let q_lo = *q_packed.add(2 * b);
            let q_hi = *q_packed.add(2 * b + 1);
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn score_subtile4_sdot_avx512vnni(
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
    let pack = Avx512QueryPack::new(n_blocks, q_quads);
    unsafe {
        score_subtile4_sdot_avx512vnni_packed(
            n_blocks,
            tile_codes,
            tile_zps,
            tile_steps,
            sub,
            pack.as_ptr(),
            q_scales,
            qhat_sums,
            out,
        );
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
    use core::arch::x86_64::*;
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
    use core::arch::x86_64::*;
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
    q_packed: *const core::arch::x86_64::__m512i,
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
            score_tile_sdot_avx512vnni_packed(
                n_blocks,
                tc,
                tz,
                ts,
                q_packed,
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
    q_packed: *const core::arch::x86_64::__m512i,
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
                score_tile_sdot_avx512vnni_packed(
                    n_blocks,
                    tc,
                    tz,
                    ts,
                    q_packed,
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
                    score_subtile4_sdot_avx512vnni_packed(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        sub,
                        q_packed,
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

/// Packed AVX-512 VNNI query quad broadcasts in block-major order: `tbl[(b * nq + q) * 2 + h]`
/// holds query `q`'s quads `4h..4h+4` of block `b`, one quad per 128-bit lane.
pub(super) struct Avx512BatchTable {
    tbl: Vec<core::arch::x86_64::__m512i>,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn pack_batch_avx512vnni(n_blocks: usize, queries: &[BatchQuery<'_>]) -> Avx512BatchTable {
    let mut tbl = Vec::with_capacity(queries.len() * n_blocks * 2);
    unsafe {
        for b in 0..n_blocks {
            let boff = b * QUADS_PER_BLOCK;
            for q in queries {
                let qq = &q.q_quads[boff..boff + QUADS_PER_BLOCK];
                tbl.push(m512_q_quads(qq[0], qq[1], qq[2], qq[3]));
                tbl.push(m512_q_quads(qq[4], qq[5], qq[6], qq[7]));
            }
        }
    }
    Avx512BatchTable { tbl }
}

/// Pack `queries` for [`score_tiles_batch_avx512vnni`] when `tier` is `Avx512Vnni`; `None`
/// otherwise.
#[inline]
pub(super) fn try_pack_batch_avx512vnni(
    tier: SimdTier,
    n_blocks: usize,
    queries: &[BatchQuery<'_>],
) -> Option<Avx512BatchTable> {
    if matches!(tier.kind(), TierKind::Avx512Vnni) {
        // SAFETY: `tier` is a sealed `SimdTier`, so AVX-512F/BW/VL/VNNI are present on this CPU.
        Some(unsafe { pack_batch_avx512vnni(n_blocks, queries) })
    } else {
        None
    }
}

/// One 8-doc half-tile (`half` in `0..2`, sub-stripes `2*half` and `2*half+1`) x all `Q` queries
/// (`Q <= 8`) with `Q` ZMM accumulators kept live in registers over `n_blocks`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn half_tile_batch_avx512vnni<const Q: usize>(
    n_blocks: usize,
    tc: *const i8,
    tz: *const i16,
    ts: *const u16,
    half: usize,
    queries: &[BatchQuery<'_>],
    tbl: &[core::arch::x86_64::__m512i],
    out: &mut [[i64; 8]],
) {
    use core::arch::x86_64::*;
    unsafe {
        let mask_80 = _mm512_set1_epi8(-128);
        let mut acc = [_mm512_setzero_si512(); Q];
        let tbl_ptr = tbl.as_ptr();
        for b in 0..n_blocks {
            let p0 = tc.add(b * TILE_BLOCK_BYTES + half * 2 * SUBTILE_BLOCK_BYTES);
            let p1 = p0.add(SUBTILE_BLOCK_BYTES);
            let c0_lo = _mm512_xor_si512(_mm512_loadu_si512(p0 as *const __m512i), mask_80);
            let c0_hi = _mm512_xor_si512(_mm512_loadu_si512(p0.add(64) as *const __m512i), mask_80);
            let c1_lo = _mm512_xor_si512(_mm512_loadu_si512(p1 as *const __m512i), mask_80);
            let c1_hi = _mm512_xor_si512(_mm512_loadu_si512(p1.add(64) as *const __m512i), mask_80);
            let meta = b * TILE_DOCS + half * 8;
            let steps_64 = _mm512_cvtepu16_epi64(_mm_loadu_si128(ts.add(meta) as *const __m128i));
            let zps_64 = _mm512_cvtepi16_epi64(_mm_loadu_si128(tz.add(meta) as *const __m128i));
            for (qi, acc_q) in acc.iter_mut().enumerate().take(Q) {
                let q = queries.get_unchecked(qi);
                let qt = tbl_ptr.add((b * Q + qi) * 2);
                let q_lo = *qt;
                let q_hi = *qt.add(1);
                let dp0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c0_lo, q_lo);
                let dp0 = _mm512_dpbusd_epi32(dp0, c0_hi, q_hi);
                let dp1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c1_lo, q_lo);
                let dp1 = _mm512_dpbusd_epi32(dp1, c1_hi, q_hi);
                let dot8 = dpbusd_pair_to_dot8(dp0, dp1);
                let scaled =
                    _mm256_mullo_epi32(dot8, _mm256_set1_epi32(*q.q_scales.get_unchecked(b)));
                let dots_64 = _mm512_cvtepi32_epi64(scaled);
                let prod_step = _mm512_mul_epi32(dots_64, steps_64);
                let qsum_64 = _mm512_set1_epi64(*q.qhat_sums.get_unchecked(b) as i64);
                let prod_zp = _mm512_mul_epi32(zps_64, qsum_64);
                *acc_q = _mm512_add_epi64(*acc_q, _mm512_add_epi64(prod_step, prod_zp));
            }
        }
        for (qi, &acc_q) in acc.iter().enumerate().take(Q) {
            _mm512_storeu_si512(
                out.get_unchecked_mut(qi).as_mut_ptr() as *mut __m512i,
                acc_q,
            );
        }
    }
}

/// AVX-512 VNNI batch, register-blocked across queries at full 512-bit ZMM width. Each 8-doc
/// half-tile walks `n_blocks` once with all `<= 8` query accumulators in `ZMM` registers,
/// folding 8 docs at a time via [`dpbusd_pair_to_dot8`].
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
    tbl: &[core::arch::x86_64::__m512i],
    outs: &mut [&mut [(i64, u64)]],
) {
    unsafe {
        let nq = queries.len();
        debug_assert!((2..=MAX_BATCH_Q).contains(&nq));
        debug_assert_eq!(tbl.len(), nq * n_blocks * 2);
        let mut vals = [[0i64; 8]; MAX_BATCH_Q];
        for t in 0..n_tiles {
            let tile = start_tile + t;
            let tc = tile_codes.as_ptr().add(tile * n_blocks * TILE_BLOCK_BYTES);
            let tz = tile_zps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let ts = tile_steps.as_ptr().add(tile * n_blocks * TILE_DOCS);
            let out_off = t * TILE_DOCS;
            let take = (valid_docs - out_off).min(TILE_DOCS);
            for half in 0..take.div_ceil(8) {
                match nq {
                    2 => half_tile_batch_avx512vnni::<2>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        half,
                        queries,
                        tbl,
                        &mut vals[..2],
                    ),
                    3 => half_tile_batch_avx512vnni::<3>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        half,
                        queries,
                        tbl,
                        &mut vals[..3],
                    ),
                    4 => half_tile_batch_avx512vnni::<4>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        half,
                        queries,
                        tbl,
                        &mut vals[..4],
                    ),
                    5 => half_tile_batch_avx512vnni::<5>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        half,
                        queries,
                        tbl,
                        &mut vals[..5],
                    ),
                    6 => half_tile_batch_avx512vnni::<6>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        half,
                        queries,
                        tbl,
                        &mut vals[..6],
                    ),
                    7 => half_tile_batch_avx512vnni::<7>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        half,
                        queries,
                        tbl,
                        &mut vals[..7],
                    ),
                    _ => half_tile_batch_avx512vnni::<8>(
                        n_blocks,
                        tc,
                        tz,
                        ts,
                        half,
                        queries,
                        tbl,
                        &mut vals[..8],
                    ),
                }
                let lane0 = half * 8;
                let lanes = (take - lane0).min(8);
                for (qi, (q, o)) in queries.iter().zip(outs.iter_mut()).enumerate() {
                    store_subtile_batch(
                        &vals[qi][..8],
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
    pack: Option<&Avx512QueryPack>,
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
        let owned;
        let pack = match pack {
            Some(p) => {
                assert_eq!(p.n_blocks, n_blocks);
                p
            }
            None => {
                owned = Avx512QueryPack::new(n_blocks, q_quads);
                &owned
            }
        };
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
                pack.as_ptr(),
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
    pack: Option<&Avx512QueryPack>,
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
        let owned;
        let pack = match pack {
            Some(p) => {
                assert_eq!(p.n_blocks, n_blocks);
                p
            }
            None => {
                owned = Avx512QueryPack::new(n_blocks, q_quads);
                &owned
            }
        };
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
                pack.as_ptr(),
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
                d_hat_l2, queries, &table.tbl, outs,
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
