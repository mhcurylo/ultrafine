//! AVX2 quantization kernels.

use super::scalar::unit_codes;
use super::{BARRETT_M32, GM16, Q_RANGE, QuantBlock, ROUND_SHIFT};
use crate::simd::rows::RowQuery;
use crate::types::{BLOCK_SIZE, S_REF};

#[target_feature(enable = "avx2")]
pub(super) fn quantize_block(blk: &[i16; BLOCK_SIZE]) -> QuantBlock {
    use core::arch::x86_64::{
        _mm_add_epi32, _mm_add_epi64, _mm_cvtsi128_si32, _mm_cvtsi128_si64, _mm_max_epi16,
        _mm_min_epi16, _mm_shuffle_epi32, _mm_srli_epi32, _mm_unpackhi_epi64, _mm256_add_epi32,
        _mm256_add_epi64, _mm256_blend_epi32, _mm256_castsi256_si128, _mm256_cvtepi16_epi32,
        _mm256_cvtepu32_epi64, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_max_epi16,
        _mm256_min_epi16, _mm256_mul_epu32, _mm256_mullo_epi32, _mm256_packus_epi16,
        _mm256_packus_epi32, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_srli_epi64, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_sub_epi32,
    };
    let hsum_u64 = |v| {
        let s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s))) as u64
    };
    let hsum_i32 = |v| {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
        _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0x01>(s)))
    };
    let mut codes = [0u8; BLOCK_SIZE];
    // SAFETY: `blk` has 32 `i16`s and `codes` has 32 `u8`s.
    unsafe {
        let p = blk.as_ptr();
        let v0 = _mm256_loadu_si256(p.cast());
        let v1 = _mm256_loadu_si256(p.add(16).cast());
        let mn256 = _mm256_min_epi16(v0, v1);
        let mn128 = _mm_min_epi16(
            _mm256_castsi256_si128(mn256),
            _mm256_extracti128_si256::<1>(mn256),
        );
        let mn128 = _mm_min_epi16(mn128, _mm_unpackhi_epi64(mn128, mn128));
        let mn128 = _mm_min_epi16(mn128, _mm_shuffle_epi32::<0x01>(mn128));
        let mn = _mm_cvtsi128_si32(_mm_min_epi16(mn128, _mm_srli_epi32::<16>(mn128))) as i16;

        let mx256 = _mm256_max_epi16(v0, v1);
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

        let x = [
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v0)),
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v0)),
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v1)),
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v1)),
        ];
        let sq_pair = |a, b| {
            let s = _mm256_add_epi32(_mm256_mullo_epi32(a, a), _mm256_mullo_epi32(b, b));
            _mm256_add_epi64(
                _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s)),
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(s)),
            )
        };
        let u_sq = hsum_u64(_mm256_add_epi64(sq_pair(x[0], x[1]), sq_pair(x[2], x[3])));

        if step == 1 {
            let vzp = _mm256_set1_epi16(mn);
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(
                _mm256_sub_epi16(v0, vzp),
                _mm256_sub_epi16(v1, vzp),
            ));
            _mm256_storeu_si256(codes.as_mut_ptr().cast(), packed);
            return QuantBlock {
                codes,
                zp: mn,
                step: 1,
                res_sq: 0,
                d_hat_sq: u_sq,
                u_sq,
            };
        }

        let vzp = _mm256_set1_epi32(zp);
        let vhalf = _mm256_set1_epi32(step / 2);
        let vmult = _mm256_set1_epi32(BARRETT_M32[step as usize] as i32);
        let vstep = _mm256_set1_epi32(step);
        let quant8 = |xi| {
            let num = _mm256_add_epi32(_mm256_sub_epi32(xi, vzp), vhalf);
            let dq_ev = _mm256_srli_epi64::<32>(_mm256_mul_epu32(num, vmult));
            let dq_od = _mm256_mul_epu32(_mm256_srli_epi64::<32>(num), vmult);
            let dq = _mm256_blend_epi32::<0xAA>(dq_ev, dq_od);
            let recon = _mm256_add_epi32(vzp, _mm256_mullo_epi32(dq, vstep));
            let r = _mm256_sub_epi32(xi, recon);
            (
                dq,
                _mm256_mullo_epi32(r, r),
                _mm256_mullo_epi32(recon, recon),
            )
        };
        let (q0, r0, d0) = quant8(x[0]);
        let (q1, r1, d1) = quant8(x[1]);
        let (q2, r2, d2) = quant8(x[2]);
        let (q3, r3, d3) = quant8(x[3]);
        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(q0, q1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(q2, q3));
        let bytes = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p01, p23));
        _mm256_storeu_si256(codes.as_mut_ptr().cast(), bytes);

        let res_sq = u64::from(
            hsum_i32(_mm256_add_epi32(
                _mm256_add_epi32(r0, r1),
                _mm256_add_epi32(r2, r3),
            ))
            .unsigned_abs(),
        );
        let d01 = _mm256_add_epi32(d0, d1);
        let d23 = _mm256_add_epi32(d2, d3);
        let d_hat_sq = hsum_u64(_mm256_add_epi64(
            _mm256_add_epi64(
                _mm256_cvtepu32_epi64(_mm256_castsi256_si128(d01)),
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(d01)),
            ),
            _mm256_add_epi64(
                _mm256_cvtepu32_epi64(_mm256_castsi256_si128(d23)),
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(d23)),
            ),
        ));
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

/// Fill the block sums of `q_padded` and its `i8` codes with AVX2 16-bit arithmetic.
#[target_feature(enable = "avx2")]
pub(super) fn fill_query(q_padded: &[i16], sums: &mut [i32], codes: &mut RowQuery) -> (u64, u64) {
    use core::arch::x86_64::{
        _mm_add_epi32, _mm_add_epi64, _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_cvtsi128_si64,
        _mm_max_epu16, _mm_shuffle_epi32, _mm_srli_epi32, _mm_unpackhi_epi64, _mm256_abs_epi16,
        _mm256_add_epi16, _mm256_add_epi32, _mm256_add_epi64, _mm256_castsi256_si128,
        _mm256_cvtepi16_epi32, _mm256_cvtepu32_epi64, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_max_epu16, _mm256_mulhi_epu16, _mm256_mullo_epi16,
        _mm256_mullo_epi32, _mm256_packs_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm256_sign_epi16, _mm256_srl_epi16, _mm256_storeu_si256,
        _mm256_sub_epi16,
    };
    let hsum_i32 = |v| {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
        _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0x01>(s)))
    };
    let ones = _mm256_set1_epi16(1);
    let mut q_sq_vec = _mm256_setzero_si256();
    let mut q_res_sq = 0u64;
    let blocks = q_padded.as_chunks::<BLOCK_SIZE>().0;
    for (b, (q_blk, sum)) in blocks.iter().zip(sums).enumerate() {
        let mut blk_i8 = [0i8; BLOCK_SIZE];
        // SAFETY: `q_blk` has 32 `i16`s and `blk_i8` has 32 `i8`s.
        let q_scale = unsafe {
            let p = q_blk.as_ptr();
            let v0 = _mm256_loadu_si256(p.cast());
            let v1 = _mm256_loadu_si256(p.add(16).cast());
            let a0 = _mm256_abs_epi16(v0);
            let a1 = _mm256_abs_epi16(v1);
            let m256 = _mm256_max_epu16(a0, a1);
            let m128 = _mm_max_epu16(
                _mm256_castsi256_si128(m256),
                _mm256_extracti128_si256::<1>(m256),
            );
            let m128 = _mm_max_epu16(m128, _mm_unpackhi_epi64(m128, m128));
            let m128 = _mm_max_epu16(m128, _mm_shuffle_epi32::<0x01>(m128));
            let m128 = _mm_max_epu16(m128, _mm_srli_epi32::<16>(m128));
            let max_abs = _mm_cvtsi128_si32(m128) & 0xffff;
            *sum = hsum_i32(_mm256_add_epi32(
                _mm256_madd_epi16(v0, ones),
                _mm256_madd_epi16(v1, ones),
            ));

            let sq_pair = |x, y| {
                let x = _mm256_cvtepi16_epi32(x);
                let y = _mm256_cvtepi16_epi32(y);
                let s = _mm256_add_epi32(_mm256_mullo_epi32(x, x), _mm256_mullo_epi32(y, y));
                _mm256_add_epi64(
                    _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s)),
                    _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(s)),
                )
            };
            q_sq_vec = _mm256_add_epi64(
                q_sq_vec,
                _mm256_add_epi64(
                    sq_pair(
                        _mm256_castsi256_si128(v0),
                        _mm256_extracti128_si256::<1>(v0),
                    ),
                    sq_pair(
                        _mm256_castsi256_si128(v1),
                        _mm256_extracti128_si256::<1>(v1),
                    ),
                ),
            );

            let q_scale = ((max_abs + 126) / 127).max(1);
            if q_scale == 1 {
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(v0, v1));
                _mm256_storeu_si256(blk_i8.as_mut_ptr().cast(), packed);
            } else {
                let half = _mm256_set1_epi16((q_scale / 2) as i16);
                let (mult, sh) = GM16[q_scale as usize];
                let vmult = _mm256_set1_epi16(mult as i16);
                let vsh = _mm_cvtsi32_si128(i32::from(sh));
                let vscale = _mm256_set1_epi16(q_scale as i16);
                let q0 = _mm256_sign_epi16(
                    _mm256_srl_epi16(_mm256_mulhi_epu16(_mm256_add_epi16(a0, half), vmult), vsh),
                    v0,
                );
                let q1 = _mm256_sign_epi16(
                    _mm256_srl_epi16(_mm256_mulhi_epu16(_mm256_add_epi16(a1, half), vmult), vsh),
                    v1,
                );
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(q0, q1));
                _mm256_storeu_si256(blk_i8.as_mut_ptr().cast(), packed);
                let r0 = _mm256_sub_epi16(v0, _mm256_mullo_epi16(q0, vscale));
                let r1 = _mm256_sub_epi16(v1, _mm256_mullo_epi16(q1, vscale));
                let res = hsum_i32(_mm256_add_epi32(
                    _mm256_madd_epi16(r0, r0),
                    _mm256_madd_epi16(r1, r1),
                ));
                q_res_sq += u64::from(res.unsigned_abs());
            }
            q_scale
        };
        codes.set_block(b, &blk_i8, q_scale);
    }
    let s = _mm_add_epi64(
        _mm256_castsi256_si128(q_sq_vec),
        _mm256_extracti128_si256::<1>(q_sq_vec),
    );
    let q_sq = _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s))) as u64;
    (q_sq, q_res_sq)
}

#[target_feature(enable = "avx2")]
pub(super) fn unit_codes_f32(v: &[f32], dst: &mut [i16], norm: f64) {
    use core::arch::x86_64::{
        _mm_loadu_ps, _mm_storel_epi64, _mm_unpacklo_epi32, _mm256_add_pd, _mm256_castpd_si256,
        _mm256_castsi256_si128, _mm256_cvtps_pd, _mm256_div_pd, _mm256_extracti128_si256,
        _mm256_max_pd, _mm256_min_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setr_epi8,
        _mm256_shuffle_epi8,
    };
    let (v_chunks, v_rest) = v.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    let vnorm = _mm256_set1_pd(norm);
    let vneg1 = _mm256_set1_pd(-1.0);
    let vpos1 = _mm256_set1_pd(1.0);
    let vsref = _mm256_set1_pd(S_REF as f64);
    let vshift = _mm256_set1_pd(ROUND_SHIFT);
    let shuf = _mm256_setr_epi8(
        0, 1, 8, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 8, 9, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1,
    );
    for (vc, dc) in v_chunks.iter().zip(d_chunks) {
        // SAFETY: `vc` has 4 `f32`s and `dc` has 4 `i16`s.
        unsafe {
            let d = _mm256_cvtps_pd(_mm_loadu_ps(vc.as_ptr()));
            let u = _mm256_min_pd(_mm256_max_pd(_mm256_div_pd(d, vnorm), vneg1), vpos1);
            let r = _mm256_add_pd(_mm256_mul_pd(u, vsref), vshift);
            let s = _mm256_shuffle_epi8(_mm256_castpd_si256(r), shuf);
            let packed =
                _mm_unpacklo_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
            _mm_storel_epi64(dc.as_mut_ptr().cast(), packed);
        }
    }
    unit_codes(v_rest, d_rest, norm, f64::from);
}

#[target_feature(enable = "avx2")]
pub(super) fn unit_codes_f64(v: &[f64], dst: &mut [i16], norm: f64) {
    use core::arch::x86_64::{
        _mm_storel_epi64, _mm_unpacklo_epi32, _mm256_add_pd, _mm256_castpd_si256,
        _mm256_castsi256_si128, _mm256_div_pd, _mm256_extracti128_si256, _mm256_loadu_pd,
        _mm256_max_pd, _mm256_min_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setr_epi8,
        _mm256_shuffle_epi8,
    };
    let (v_chunks, v_rest) = v.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    let vnorm = _mm256_set1_pd(norm);
    let vneg1 = _mm256_set1_pd(-1.0);
    let vpos1 = _mm256_set1_pd(1.0);
    let vsref = _mm256_set1_pd(S_REF as f64);
    let vshift = _mm256_set1_pd(ROUND_SHIFT);
    let shuf = _mm256_setr_epi8(
        0, 1, 8, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 8, 9, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1,
    );
    for (vc, dc) in v_chunks.iter().zip(d_chunks) {
        // SAFETY: `vc` has 4 `f64`s and `dc` has 4 `i16`s.
        unsafe {
            let d = _mm256_loadu_pd(vc.as_ptr());
            let u = _mm256_min_pd(_mm256_max_pd(_mm256_div_pd(d, vnorm), vneg1), vpos1);
            let r = _mm256_add_pd(_mm256_mul_pd(u, vsref), vshift);
            let s = _mm256_shuffle_epi8(_mm256_castpd_si256(r), shuf);
            let packed =
                _mm_unpacklo_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
            _mm_storel_epi64(dc.as_mut_ptr().cast(), packed);
        }
    }
    unit_codes(v_rest, d_rest, norm, |x| x);
}
