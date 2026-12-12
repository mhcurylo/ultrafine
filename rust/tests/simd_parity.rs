//! Narrow unit-test exception: SIMD vs scalar kernel parity & integer `ceilsqrt_u64` boundaries.

use ultrafine_vec::engine::ceilsqrt_u64;
use ultrafine_vec::simd::{
    dot_i16_i16, dot_i16_i16_scalar, dot_i16_i16_with_tier, dot_i16_le_bytes,
    dot_i16_le_bytes_with_tier, dot_i16_u8_32, dot_i16_u8_32_scalar, dot_i16_u8_32_with_tier,
    score_doc_blocks, score_doc_blocks_scalar, score_doc_blocks_with_tier, score_doc_in_tile_i16,
    score_doc_in_tile_i16_scalar, score_doc_in_tile_i16_with_tier, score_doc_in_tile_sdot,
    score_doc_in_tile_sdot_scalar, score_doc_in_tile_sdot_with_tier,
    score_filtered_tracked_with_tier, score_subtile4_sdot, score_subtile4_sdot_scalar,
    score_subtile4_sdot_with_tier, score_tile_sdot, score_tile_sdot_scalar,
    score_tile_sdot_with_tier, score_tiles_tracked_with_tier, SimdTier, QUADS_PER_BLOCK,
    SUBTILE_BLOCK_BYTES, SUBTILE_DOCS, TILE_BLOCK_BYTES, TILE_DOCS,
};

/// Every SIMD tier this CPU can run (plus `Scalar`), so each kernel is checked even where
/// [`SimdTier::detect`] would pick a higher tier (e.g. AVX2 kernels on an AVX-512 host).
fn supported_tiers() -> Vec<SimdTier> {
    #[allow(unused_mut)]
    let mut tiers = vec![SimdTier::Scalar];
    #[cfg(target_arch = "aarch64")]
    tiers.push(SimdTier::Neon);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            tiers.push(SimdTier::Avx2);
        }
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            tiers.push(SimdTier::Avx512);
        }
        if SimdTier::detect() == SimdTier::Avx512Vnni {
            tiers.push(SimdTier::Avx512Vnni);
        }
    }
    tiers
}

#[test]
fn test_dot_i16_u8_32_extreme_and_random() {
    let tiers = supported_tiers();
    eprintln!("simd parity tiers: {tiers:?}");
    let q_max = [32767i16; 32];
    let q_min = [-32767i16; 32];
    let q_zero = [0i16; 32];
    let dq_max = [255u8; 32];
    let dq_zero = [0u8; 32];

    assert_eq!(
        dot_i16_u8_32(&q_max, &dq_max),
        dot_i16_u8_32_scalar(&q_max, &dq_max)
    );
    assert_eq!(
        dot_i16_u8_32(&q_min, &dq_max),
        dot_i16_u8_32_scalar(&q_min, &dq_max)
    );
    assert_eq!(dot_i16_u8_32(&q_zero, &dq_max), 0);
    assert_eq!(dot_i16_u8_32(&q_max, &dq_zero), 0);
    assert_eq!(dot_i16_u8_32(&q_max, &dq_max), 32 * 32767 * 255);
    assert_eq!(dot_i16_u8_32(&q_min, &dq_max), -32 * 32767 * 255);

    let mut state: u64 = 0x1234_5678_9abc_def0;
    for _ in 0..300 {
        let mut q = [0i16; 32];
        let mut dq = [0u8; 32];
        for j in 0..32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            q[j] = ((state >> 32) as i16).clamp(-32767, 32767);
            dq[j] = ((state >> 24) & 0xff) as u8;
        }
        let want = dot_i16_u8_32_scalar(&q, &dq);
        assert_eq!(dot_i16_u8_32(&q, &dq), want);
        for &t in &tiers {
            assert_eq!(dot_i16_u8_32_with_tier(t, &q, &dq), want, "{t:?}");
        }
    }
    for &t in &tiers {
        assert_eq!(
            dot_i16_u8_32_with_tier(t, &q_max, &dq_max),
            32 * 32767 * 255
        );
        assert_eq!(
            dot_i16_u8_32_with_tier(t, &q_min, &dq_max),
            -32 * 32767 * 255
        );
    }
}

#[test]
fn test_dot_i16_i16_extreme_and_tails() {
    let a = vec![-32767i16; 384];
    let b = vec![-32767i16; 384];
    assert_eq!(dot_i16_i16(&a, &b), dot_i16_i16_scalar(&a, &b));
    assert_eq!(dot_i16_i16(&a, &b), 384i64 * 32767 * 32767);

    let mut state: u64 = 0xdead_beef_cafe_babe;
    for len in (0..=65).chain([128, 384, 768, 1024]) {
        let mut x = Vec::with_capacity(len);
        let mut y = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            x.push(((state >> 32) as i16).clamp(-32767, 32767));
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            y.push(((state >> 32) as i16).clamp(-32767, 32767));
        }
        let want = dot_i16_i16_scalar(&x, &y);
        assert_eq!(dot_i16_i16(&x, &y), want);
        let y_le: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(dot_i16_le_bytes(&x, &y_le), want);
        for &t in &supported_tiers() {
            assert_eq!(dot_i16_i16_with_tier(t, &x, &y), want, "{t:?} len={len}");
            assert_eq!(
                dot_i16_le_bytes_with_tier(t, &x, &y_le),
                want,
                "{t:?} len={len}"
            );
        }
    }
}

#[test]
fn test_ceilsqrt_u64_boundaries() {
    for n in 0u64..10_000 {
        let s = ceilsqrt_u64(n);
        assert!((s as u128) * (s as u128) >= n as u128);
        if s > 0 {
            assert!(((s - 1) as u128) * ((s - 1) as u128) < n as u128);
        }
    }
    let big = 384u64 * 32767 * 32767;
    for &n in &[big - 1, big, big + 1, u64::MAX - 1, u64::MAX] {
        let s = ceilsqrt_u64(n);
        assert!((s as u128) * (s as u128) >= n as u128);
        assert!(((s - 1) as u128) * ((s - 1) as u128) < n as u128);
    }
}

#[test]
fn test_vertical_tile_sdot_and_i16_parity() {
    let tiers = supported_tiers();
    fn pack_q_quads(q_i8: &[i8]) -> Vec<i32> {
        q_i8.as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_ne_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
            .collect()
    }

    let mut state: u64 = 0xfeed_face_caf0_1234;
    let mut next_u64 = || -> u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };

    for &(dim, extreme) in &[(32usize, true), (384, false), (768, false), (1536, false)] {
        let n_blocks = dim / 32;
        let mut tile_codes = vec![0i8; n_blocks * TILE_BLOCK_BYTES];
        let mut tile_zps = vec![0i16; n_blocks * TILE_DOCS];
        let mut tile_steps = vec![1u16; n_blocks * TILE_DOCS];
        let mut q_i8 = vec![0i8; dim];
        let mut q_i16 = vec![0i16; dim];
        let mut q_scales = vec![1i32; n_blocks];
        let mut qhat_sums = vec![0i32; n_blocks];
        let mut bias_128 = vec![0i32; n_blocks];
        let mut q_sums_i16 = vec![0i32; n_blocks];

        for b in 0..n_blocks {
            for j in 0..32 {
                let qi = if extreme {
                    if j % 2 == 0 {
                        127i8
                    } else {
                        -127i8
                    }
                } else {
                    (((next_u64() >> 32) as i32) % 255 - 127) as i8
                };
                q_i8[b * 32 + j] = qi;
                q_i16[b * 32 + j] = if extreme {
                    if j % 2 == 0 {
                        32767
                    } else {
                        -32767
                    }
                } else {
                    ((next_u64() >> 32) as i16).clamp(-32767, 32767)
                };
            }
            let qs_sum: i32 = q_i8[b * 32..(b + 1) * 32].iter().map(|&x| x as i32).sum();
            let q_scale = if extreme {
                259
            } else {
                ((next_u64() % 259) + 1) as i32
            };
            q_scales[b] = q_scale;
            qhat_sums[b] = q_scale * qs_sum;
            bias_128[b] = 128 * qs_sum;
            q_sums_i16[b] = q_i16[b * 32..(b + 1) * 32].iter().map(|&x| x as i32).sum();

            for lane in 0..TILE_DOCS {
                tile_zps[b * TILE_DOCS + lane] = if extreme {
                    if lane % 2 == 0 {
                        32767
                    } else {
                        -32767
                    }
                } else {
                    ((next_u64() >> 32) as i16).clamp(-32767, 32767)
                };
                tile_steps[b * TILE_DOCS + lane] = if extreme {
                    257
                } else {
                    ((next_u64() % 512) + 1) as u16
                };
                let sub = lane >> 2;
                let d = lane & 3;
                for g in 0..QUADS_PER_BLOCK {
                    let off = b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES + g * 16 + d * 4;
                    for k in 0..4 {
                        tile_codes[off + k] = if extreme {
                            if (lane + k).is_multiple_of(2) {
                                127
                            } else {
                                -128
                            }
                        } else {
                            ((next_u64() >> 24) & 0xff) as i8
                        };
                    }
                }
            }
        }

        let q_quads = pack_q_quads(&q_i8);
        let mut out_scalar = [0i64; TILE_DOCS];
        let mut out_simd = [0i64; TILE_DOCS];
        score_tile_sdot_scalar(
            n_blocks,
            &tile_codes,
            &tile_zps,
            &tile_steps,
            &q_i8,
            &q_scales,
            &qhat_sums,
            &bias_128,
            &mut out_scalar,
        );
        score_tile_sdot(
            n_blocks,
            &tile_codes,
            &tile_zps,
            &tile_steps,
            &q_i8,
            &q_quads,
            &q_scales,
            &qhat_sums,
            &bias_128,
            &mut out_simd,
        );
        assert_eq!(out_simd, out_scalar, "tile sdot mismatch at dim={dim}");
        for &tier in &tiers {
            let mut out_tier = [0i64; TILE_DOCS];
            score_tile_sdot_with_tier(
                tier,
                n_blocks,
                &tile_codes,
                &tile_zps,
                &tile_steps,
                &q_i8,
                &q_quads,
                &q_scales,
                &qhat_sums,
                &bias_128,
                &mut out_tier,
            );
            assert_eq!(out_tier, out_scalar, "{tier:?}");
        }

        for sub in 0..4 {
            let mut sub_scalar = [0i64; SUBTILE_DOCS];
            let mut sub_simd = [0i64; SUBTILE_DOCS];
            score_subtile4_sdot_scalar(
                n_blocks,
                &tile_codes,
                &tile_zps,
                &tile_steps,
                sub,
                &q_i8,
                &q_scales,
                &qhat_sums,
                &bias_128,
                &mut sub_scalar,
            );
            score_subtile4_sdot(
                n_blocks,
                &tile_codes,
                &tile_zps,
                &tile_steps,
                sub,
                &q_i8,
                &q_quads,
                &q_scales,
                &qhat_sums,
                &bias_128,
                &mut sub_simd,
            );
            assert_eq!(sub_simd, sub_scalar);
            for &tier in &tiers {
                let mut sub_tier = [0i64; SUBTILE_DOCS];
                score_subtile4_sdot_with_tier(
                    tier,
                    n_blocks,
                    &tile_codes,
                    &tile_zps,
                    &tile_steps,
                    sub,
                    &q_i8,
                    &q_quads,
                    &q_scales,
                    &qhat_sums,
                    &bias_128,
                    &mut sub_tier,
                );
                assert_eq!(sub_tier, sub_scalar, "{tier:?}");
            }
            assert_eq!(&sub_simd[..], &out_scalar[sub * 4..(sub + 1) * 4]);
        }

        for lane in 0..TILE_DOCS {
            let doc_scalar = score_doc_in_tile_sdot_scalar(
                n_blocks,
                &tile_codes,
                &tile_zps,
                &tile_steps,
                lane,
                &q_i8,
                &q_scales,
                &qhat_sums,
                &bias_128,
            );
            let doc_simd = score_doc_in_tile_sdot(
                n_blocks,
                &tile_codes,
                &tile_zps,
                &tile_steps,
                lane,
                &q_i8,
                &q_scales,
                &qhat_sums,
                &bias_128,
            );
            assert_eq!(doc_scalar, out_scalar[lane]);
            assert_eq!(doc_simd, out_scalar[lane]);
            for &tier in &tiers {
                assert_eq!(
                    score_doc_in_tile_sdot_with_tier(
                        tier,
                        n_blocks,
                        &tile_codes,
                        &tile_zps,
                        &tile_steps,
                        lane,
                        &q_i8,
                        &q_scales,
                        &qhat_sums,
                        &bias_128,
                    ),
                    out_scalar[lane],
                    "{tier:?}"
                );
            }

            // Exact-q_i16 tile scoring vs row-major score_doc_blocks_scalar
            let sub = lane >> 2;
            let d = lane & 3;
            let mut row_codes = vec![0u8; dim];
            let mut row_zps = vec![0i16; n_blocks];
            let mut row_steps = vec![0u16; n_blocks];
            for b in 0..n_blocks {
                row_zps[b] = tile_zps[b * TILE_DOCS + lane];
                row_steps[b] = tile_steps[b * TILE_DOCS + lane];
                for g in 0..QUADS_PER_BLOCK {
                    let off = b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES + g * 16 + d * 4;
                    for k in 0..4 {
                        row_codes[b * 32 + g * 4 + k] = (tile_codes[off + k] as u8) ^ 0x80;
                    }
                }
            }
            let expected_i16 =
                score_doc_blocks_scalar(&q_i16, &row_codes, &row_zps, &row_steps, &q_sums_i16);
            let tile_i16_scalar = score_doc_in_tile_i16_scalar(
                n_blocks,
                &tile_codes,
                &tile_zps,
                &tile_steps,
                lane,
                &q_i16,
                &q_sums_i16,
            );
            let tile_i16_simd = score_doc_in_tile_i16(
                n_blocks,
                &tile_codes,
                &tile_zps,
                &tile_steps,
                lane,
                &q_i16,
                &q_sums_i16,
            );
            assert_eq!(tile_i16_scalar, expected_i16);
            assert_eq!(tile_i16_simd, expected_i16);
            for &tier in &tiers {
                assert_eq!(
                    score_doc_in_tile_i16_with_tier(
                        tier,
                        n_blocks,
                        &tile_codes,
                        &tile_zps,
                        &tile_steps,
                        lane,
                        &q_i16,
                        &q_sums_i16,
                    ),
                    expected_i16,
                    "{tier:?}"
                );
                assert_eq!(
                    score_doc_blocks_with_tier(
                        tier,
                        &q_i16,
                        &row_codes,
                        &row_zps,
                        &row_steps,
                        &q_sums_i16
                    ),
                    expected_i16,
                    "{tier:?}"
                );
            }
            assert_eq!(
                score_doc_blocks(&q_i16, &row_codes, &row_zps, &row_steps, &q_sums_i16),
                expected_i16
            );
        }

        // Empty-batch early returns
        let mut empty_out: [(i64, u64); 0] = [];
        score_tiles_tracked_with_tier(
            SimdTier::Scalar,
            0,
            0,
            0,
            n_blocks,
            &tile_codes,
            &tile_zps,
            &tile_steps,
            &[],
            &[],
            &q_i8,
            &q_quads,
            &q_scales,
            &qhat_sums,
            &bias_128,
            0,
            0,
            &mut empty_out,
        );
        score_filtered_tracked_with_tier(
            SimdTier::Scalar,
            &[],
            0,
            0,
            n_blocks,
            &tile_codes,
            &tile_zps,
            &tile_steps,
            &[],
            &[],
            &q_i8,
            &q_quads,
            &q_scales,
            &qhat_sums,
            &bias_128,
            0,
            0,
            &mut empty_out,
        );
    }
}
