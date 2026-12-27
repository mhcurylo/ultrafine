//! AVX-512 (F, BW, VL) quantization kernels.

use super::scalar::unit_codes;
use super::{BARRETT_M32, GM16, Q_RANGE, QuantBlock, ROUND_SHIFT};
use crate::simd::rows::RowQuery;
use crate::types::{BLOCK_SIZE, S_REF};

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) fn quantize_block(blk: &[i16; BLOCK_SIZE]) -> QuantBlock {
    use core::arch::x86_64::{
        _mm_cvtsi128_si32, _mm_max_epi16, _mm_min_epi16, _mm_shuffle_epi32, _mm_srli_epi32,
        _mm_storeu_si128, _mm_unpackhi_epi64, _mm256_castsi256_si128, _mm256_extracti128_si256,
        _mm256_max_epi16, _mm256_min_epi16, _mm256_storeu_si256, _mm512_add_epi32,
        _mm512_add_epi64, _mm512_castsi512_si256, _mm512_cvtepi16_epi8, _mm512_cvtepi16_epi32,
        _mm512_cvtepi32_epi8, _mm512_cvtepu32_epi64, _mm512_extracti64x4_epi64, _mm512_loadu_si512,
        _mm512_mask_blend_epi32, _mm512_mul_epu32, _mm512_mullo_epi32, _mm512_reduce_add_epi32,
        _mm512_reduce_add_epi64, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_srli_epi64,
        _mm512_sub_epi16, _mm512_sub_epi32,
    };
    let mut codes = [0u8; BLOCK_SIZE];
    // SAFETY: `blk` has 32 `i16`s and `codes` has 32 `u8`s.
    unsafe {
        let v = _mm512_loadu_si512(blk.as_ptr().cast());
        let (v_lo, v_hi) = (_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
        let mn256 = _mm256_min_epi16(v_lo, v_hi);
        let mn128 = _mm_min_epi16(
            _mm256_castsi256_si128(mn256),
            _mm256_extracti128_si256::<1>(mn256),
        );
        let mn128 = _mm_min_epi16(mn128, _mm_unpackhi_epi64(mn128, mn128));
        let mn128 = _mm_min_epi16(mn128, _mm_shuffle_epi32::<0x01>(mn128));
        let mn = _mm_cvtsi128_si32(_mm_min_epi16(mn128, _mm_srli_epi32::<16>(mn128))) as i16;

        let mx256 = _mm256_max_epi16(v_lo, v_hi);
        let mx128 = _mm_max_epi16(
            _mm256_castsi256_si128(mx256),
            _mm256_extracti128_si256::<1>(mx256),
        );
        let mx128 = _mm_max_epi16(mx128, _mm_unpackhi_epi64(mx128, mx128));
        let mx128 = _mm_max_epi16(mx128, _mm_shuffle_epi32::<0x01>(mx128));
        let mx = _mm_cvtsi128_si32(_mm_max_epi16(mx128, _mm_srli_epi32::<16>(mx128))) as i16;

        let zp = i32::from(mn);
        let span = i32::from(mx) - zp;
        let step = ((span + Q_RANGE - 1) / Q_RANGE).max(1);

        let lo = _mm512_cvtepi16_epi32(v_lo);
        let hi = _mm512_cvtepi16_epi32(v_hi);
        let u_sq32 = _mm512_add_epi32(_mm512_mullo_epi32(lo, lo), _mm512_mullo_epi32(hi, hi));
        let u_sq = _mm512_reduce_add_epi64(_mm512_add_epi64(
            _mm512_cvtepu32_epi64(_mm512_castsi512_si256(u_sq32)),
            _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(u_sq32)),
        )) as u64;

        if step == 1 {
            let diff = _mm512_sub_epi16(v, _mm512_set1_epi16(mn));
            _mm256_storeu_si256(codes.as_mut_ptr().cast(), _mm512_cvtepi16_epi8(diff));
            return QuantBlock {
                codes,
                zp: mn,
                step: 1,
                res_sq: 0,
                d_hat_sq: u_sq,
                u_sq,
            };
        }

        let vzp = _mm512_set1_epi32(zp);
        let vhalf = _mm512_set1_epi32(step / 2);
        let vmult = _mm512_set1_epi32(BARRETT_M32[step as usize] as i32);
        let vstep = _mm512_set1_epi32(step);
        let quant_half = |x| {
            let num = _mm512_add_epi32(_mm512_sub_epi32(x, vzp), vhalf);
            let dq_ev = _mm512_srli_epi64::<32>(_mm512_mul_epu32(num, vmult));
            let dq_od = _mm512_mul_epu32(_mm512_srli_epi64::<32>(num), vmult);
            let dq = _mm512_mask_blend_epi32(0xAAAA, dq_ev, dq_od);
            let recon = _mm512_add_epi32(vzp, _mm512_mullo_epi32(dq, vstep));
            let r = _mm512_sub_epi32(x, recon);
            (
                dq,
                _mm512_mullo_epi32(r, r),
                _mm512_mullo_epi32(recon, recon),
            )
        };
        let (dq_lo, res_lo, dh_lo) = quant_half(lo);
        let (dq_hi, res_hi, dh_hi) = quant_half(hi);
        _mm_storeu_si128(codes.as_mut_ptr().cast(), _mm512_cvtepi32_epi8(dq_lo));
        _mm_storeu_si128(
            codes.as_mut_ptr().add(16).cast(),
            _mm512_cvtepi32_epi8(dq_hi),
        );
        let res_sq =
            u64::from(_mm512_reduce_add_epi32(_mm512_add_epi32(res_lo, res_hi)).unsigned_abs());
        let dh32 = _mm512_add_epi32(dh_lo, dh_hi);
        let d_hat_sq = _mm512_reduce_add_epi64(_mm512_add_epi64(
            _mm512_cvtepu32_epi64(_mm512_castsi512_si256(dh32)),
            _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(dh32)),
        )) as u64;
        QuantBlock {
            codes,
            zp: mn,
            step: step as u16,
            res_sq,
            d_hat_sq,
            u_sq,
        }
    }
}

/// Fill the block sums of `q_padded` and its `i8` codes with AVX-512 16-bit arithmetic.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) fn fill_query(q_padded: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
    use core::arch::x86_64::{
        _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_max_epu16, _mm_shuffle_epi32, _mm_srli_epi32,
        _mm_unpackhi_epi64, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_max_epu16,
        _mm256_storeu_si256, _mm512_abs_epi16, _mm512_add_epi16, _mm512_add_epi32,
        _mm512_add_epi64, _mm512_castsi512_si256, _mm512_cvtepi16_epi8, _mm512_cvtepi16_epi32,
        _mm512_cvtepu32_epi64, _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_madd_epi16,
        _mm512_mask_sub_epi16, _mm512_movepi16_mask, _mm512_mulhi_epu16, _mm512_mullo_epi16,
        _mm512_mullo_epi32, _mm512_reduce_add_epi32, _mm512_reduce_add_epi64, _mm512_set1_epi16,
        _mm512_setzero_si512, _mm512_srl_epi16, _mm512_sub_epi16,
    };
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi16(1);
    let mut q_sq_vec = zero;
    let mut q_res_sq = 0u64;
    let blocks = q_padded.as_chunks::<BLOCK_SIZE>().0;
    for (b, (q_blk, sum)) in blocks.iter().zip(sums).enumerate() {
        let mut blk_i8 = [0i8; BLOCK_SIZE];
        // SAFETY: `q_blk` has 32 `i16`s and `blk_i8` has 32 `i8`s.
        let q_scale = unsafe {
            let v = _mm512_loadu_si512(q_blk.as_ptr().cast());
            let vabs = _mm512_abs_epi16(v);
            let m256 = _mm256_max_epu16(
                _mm512_castsi512_si256(vabs),
                _mm512_extracti64x4_epi64::<1>(vabs),
            );
            let m128 = _mm_max_epu16(
                _mm256_castsi256_si128(m256),
                _mm256_extracti128_si256::<1>(m256),
            );
            let m128 = _mm_max_epu16(m128, _mm_unpackhi_epi64(m128, m128));
            let m128 = _mm_max_epu16(m128, _mm_shuffle_epi32::<0x01>(m128));
            let m128 = _mm_max_epu16(m128, _mm_srli_epi32::<16>(m128));
            let max_abs = _mm_cvtsi128_si32(m128) & 0xffff;
            *sum = _mm512_reduce_add_epi32(_mm512_madd_epi16(v, ones));

            let lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v));
            let hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(v));
            let sq32 = _mm512_add_epi32(_mm512_mullo_epi32(lo, lo), _mm512_mullo_epi32(hi, hi));
            q_sq_vec = _mm512_add_epi64(
                q_sq_vec,
                _mm512_add_epi64(
                    _mm512_cvtepu32_epi64(_mm512_castsi512_si256(sq32)),
                    _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(sq32)),
                ),
            );

            let q_scale = ((max_abs + 126) / 127).max(1);
            if q_scale == 1 {
                _mm256_storeu_si256(blk_i8.as_mut_ptr().cast(), _mm512_cvtepi16_epi8(v));
            } else {
                let half = _mm512_set1_epi16((q_scale / 2) as i16);
                let (mult, sh) = GM16[q_scale as usize];
                let n = _mm512_add_epi16(vabs, half);
                let mag = _mm512_srl_epi16(
                    _mm512_mulhi_epu16(n, _mm512_set1_epi16(mult as i16)),
                    _mm_cvtsi32_si128(i32::from(sh)),
                );
                let qs = _mm512_mask_sub_epi16(mag, _mm512_movepi16_mask(v), zero, mag);
                _mm256_storeu_si256(blk_i8.as_mut_ptr().cast(), _mm512_cvtepi16_epi8(qs));
                let r =
                    _mm512_sub_epi16(v, _mm512_mullo_epi16(qs, _mm512_set1_epi16(q_scale as i16)));
                q_res_sq +=
                    u64::from(_mm512_reduce_add_epi32(_mm512_madd_epi16(r, r)).unsigned_abs());
            }
            q_scale
        };
        codes.set_block(b, &blk_i8, q_scale);
    }
    (_mm512_reduce_add_epi64(q_sq_vec) as u64, q_res_sq)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) fn unit_codes_f32(v: &[f32], dst: &mut [i16], norm: f64) {
    use core::arch::x86_64::{
        _mm_storeu_si128, _mm256_loadu_ps, _mm512_add_pd, _mm512_castpd_si512,
        _mm512_cvtepi64_epi16, _mm512_cvtps_pd, _mm512_div_pd, _mm512_max_pd, _mm512_min_pd,
        _mm512_mul_pd, _mm512_set1_pd,
    };
    let (v_chunks, v_rest) = v.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    let vnorm = _mm512_set1_pd(norm);
    let vneg1 = _mm512_set1_pd(-1.0);
    let vpos1 = _mm512_set1_pd(1.0);
    let vsref = _mm512_set1_pd(S_REF as f64);
    let vshift = _mm512_set1_pd(ROUND_SHIFT);
    for (vc, dc) in v_chunks.iter().zip(d_chunks) {
        // SAFETY: `vc` has 8 `f32`s and `dc` has 8 `i16`s.
        unsafe {
            let d = _mm512_cvtps_pd(_mm256_loadu_ps(vc.as_ptr()));
            let u = _mm512_min_pd(_mm512_max_pd(_mm512_div_pd(d, vnorm), vneg1), vpos1);
            let r = _mm512_add_pd(_mm512_mul_pd(u, vsref), vshift);
            _mm_storeu_si128(
                dc.as_mut_ptr().cast(),
                _mm512_cvtepi64_epi16(_mm512_castpd_si512(r)),
            );
        }
    }
    unit_codes(v_rest, d_rest, norm, f64::from);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) fn unit_codes_f64(v: &[f64], dst: &mut [i16], norm: f64) {
    use core::arch::x86_64::{
        _mm_storeu_si128, _mm512_add_pd, _mm512_castpd_si512, _mm512_cvtepi64_epi16, _mm512_div_pd,
        _mm512_loadu_pd, _mm512_max_pd, _mm512_min_pd, _mm512_mul_pd, _mm512_set1_pd,
    };
    let (v_chunks, v_rest) = v.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    let vnorm = _mm512_set1_pd(norm);
    let vneg1 = _mm512_set1_pd(-1.0);
    let vpos1 = _mm512_set1_pd(1.0);
    let vsref = _mm512_set1_pd(S_REF as f64);
    let vshift = _mm512_set1_pd(ROUND_SHIFT);
    for (vc, dc) in v_chunks.iter().zip(d_chunks) {
        // SAFETY: `vc` has 8 `f64`s and `dc` has 8 `i16`s.
        unsafe {
            let d = _mm512_loadu_pd(vc.as_ptr());
            let u = _mm512_min_pd(_mm512_max_pd(_mm512_div_pd(d, vnorm), vneg1), vpos1);
            let r = _mm512_add_pd(_mm512_mul_pd(u, vsref), vshift);
            _mm_storeu_si128(
                dc.as_mut_ptr().cast(),
                _mm512_cvtepi64_epi16(_mm512_castpd_si512(r)),
            );
        }
    }
    unit_codes(v_rest, d_rest, norm, |x| x);
}
