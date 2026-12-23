//! Narrow unit-test exception: SIMD vs scalar kernel parity & integer `ceilsqrt_u64` boundaries.

use ultrafine_vec::engine::ceilsqrt_u64;
use ultrafine_vec::simd::{
    QUADS_PER_BLOCK, SUBTILE_BLOCK_BYTES, SUBTILE_DOCS, SimdTier, TILE_BLOCK_BYTES, TILE_DOCS,
    dot_i16_i16, dot_i16_i16_scalar, dot_i16_i16_with_tier, dot_i16_le_bytes,
    dot_i16_le_bytes_with_tier, score_doc_blocks_scalar, score_doc_in_tile_i16,
    score_doc_in_tile_i16_scalar, score_doc_in_tile_i16_with_tier, score_doc_in_tile_sdot,
    score_doc_in_tile_sdot_scalar, score_doc_in_tile_sdot_with_tier, score_filtered_tracked_opts,
    score_filtered_tracked_with_tier, score_subtile4_sdot, score_subtile4_sdot_scalar,
    score_subtile4_sdot_with_tier, score_tile_sdot, score_tile_sdot_scalar,
    score_tile_sdot_with_tier, score_tiles_tracked_with_tier,
};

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
        for &t in &SimdTier::supported() {
            assert_eq!(dot_i16_i16_with_tier(t, &x, &y), want, "{t:?} len={len}");
            assert_eq!(
                dot_i16_le_bytes_with_tier(t, &x, &y_le),
                want,
                "{t:?} len={len}"
            );
        }
    }
}

/// `i16::MIN * i16::MIN` pairs overflow a lane-wise `madd` (2 * 2^30 = 2^31); every tier must
/// still return the exact `i64` dot product.
#[test]
fn dot_i16_i16_i16_min_is_exact_on_every_tier() {
    let mixes: [(i16, i16); 6] = [
        (i16::MIN, i16::MIN),
        (i16::MIN, i16::MAX),
        (i16::MAX, i16::MAX),
        (i16::MAX, i16::MIN),
        (i16::MIN, 0),
        (i16::MIN, -1),
    ];
    for len in [1usize, 15, 16, 31, 32, 33, 64, 384, 1024] {
        for &(a, b) in &mixes {
            let x = vec![a; len];
            let y = vec![b; len];
            let want = len as i64 * i64::from(a) * i64::from(b);
            let y_le: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(dot_i16_i16_scalar(&x, &y), want, "scalar {a} {b} len={len}");
            assert_eq!(dot_i16_i16(&x, &y), want, "{a} {b} len={len}");
            assert_eq!(dot_i16_le_bytes(&x, &y_le), want, "le {a} {b} len={len}");
            for &t in &SimdTier::supported() {
                assert_eq!(
                    dot_i16_i16_with_tier(t, &x, &y),
                    want,
                    "{t:?} {a} {b} len={len}"
                );
                assert_eq!(
                    dot_i16_le_bytes_with_tier(t, &x, &y_le),
                    want,
                    "{t:?} le {a} {b} len={len}"
                );
            }
        }
        // Alternating signs: partial sums of opposite sign.
        let x: Vec<i16> = (0..len)
            .map(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX })
            .collect();
        let y: Vec<i16> = (0..len)
            .map(|i| if i % 3 == 0 { i16::MIN } else { i16::MAX })
            .collect();
        let want: i64 = x
            .iter()
            .zip(&y)
            .map(|(&a, &b)| i64::from(a) * i64::from(b))
            .sum();
        for &t in &SimdTier::supported() {
            assert_eq!(
                dot_i16_i16_with_tier(t, &x, &y),
                want,
                "{t:?} mixed len={len}"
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
    let tiers = SimdTier::supported();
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
                    if j % 2 == 0 { 127i8 } else { -127i8 }
                } else {
                    (((next_u64() >> 32) as i32) % 255 - 127) as i8
                };
                q_i8[b * 32 + j] = qi;
                q_i16[b * 32 + j] = if extreme {
                    if j % 2 == 0 { 32767 } else { -32767 }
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
                    if lane % 2 == 0 { 32767 } else { -32767 }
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
            }
        }

        // Empty-batch early returns
        let mut empty_out: [(i64, u64); 0] = [];
        score_tiles_tracked_with_tier(
            SimdTier::scalar(),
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
            SimdTier::scalar(),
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

#[test]
fn simd_tier_is_a_verified_capability() {
    let all = SimdTier::supported();
    assert_eq!(all.first(), Some(&SimdTier::scalar()));
    assert_eq!(all.last(), Some(&SimdTier::detect()));
    assert!(all.windows(2).all(|w| w[0].kind() < w[1].kind()));
    for t in &all {
        assert_eq!(SimdTier::try_new(t.kind()), Some(*t));
    }
    #[cfg(target_arch = "x86_64")]
    {
        let vnni = SimdTier::detect().kind() == ultrafine_vec::simd::TierKind::Avx512Vnni;
        assert_eq!(
            SimdTier::try_new(ultrafine_vec::simd::TierKind::Avx512Vnni).is_some(),
            vnni
        );
        assert_eq!(
            SimdTier::try_new(ultrafine_vec::simd::TierKind::Avx2).is_some(),
            std::is_x86_feature_detected!("avx2")
        );
    }
}

/// One-block tiles + a matching query: (codes, zps, steps, q_i8, q_quads, q_scales, sums, bias).
#[allow(clippy::type_complexity)]
fn tiny_tiles(
    n_tiles: usize,
) -> (
    Vec<i8>,
    Vec<i16>,
    Vec<u16>,
    Vec<i8>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
) {
    let q_i8 = vec![3i8; 32];
    let q_quads = vec![i32::from_ne_bytes([3, 3, 3, 3]); QUADS_PER_BLOCK];
    (
        vec![5i8; n_tiles * TILE_BLOCK_BYTES],
        vec![7i16; n_tiles * TILE_DOCS],
        vec![9u16; n_tiles * TILE_DOCS],
        q_i8,
        q_quads,
        vec![2],
        vec![2 * 96],
        vec![128 * 96],
    )
}

#[test]
fn tracked_kernels_reject_out_of_bounds_inputs_on_every_tier() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let (codes, zps, steps, q_i8, q_quads, q_scales, sums, bias) = tiny_tiles(2);
    for tier in SimdTier::supported() {
        // r_l2 / d_hat_l2 one doc short of the 16 scored docs.
        let short = vec![1u32; TILE_DOCS - 1];
        let full = vec![1u32; 2 * TILE_DOCS];
        let mut out = vec![(0i64, 0u64); TILE_DOCS];
        let r = catch_unwind(AssertUnwindSafe(|| {
            score_tiles_tracked_with_tier(
                tier, 0, 1, TILE_DOCS, 1, &codes, &zps, &steps, &short, &full, &q_i8, &q_quads,
                &q_scales, &sums, &bias, 1, 1, &mut out,
            )
        }));
        assert!(r.is_err(), "{tier:?}: short r_l2 accepted");
        // Filtered id 17 sits inside the code tiles but past r_l2 / d_hat_l2 (len 16).
        let one_tile = vec![1u32; TILE_DOCS];
        let mut fout = vec![(0i64, 0u64); 1];
        let r = catch_unwind(AssertUnwindSafe(|| {
            score_filtered_tracked_with_tier(
                tier,
                &[17],
                0,
                1,
                1,
                &codes,
                &zps,
                &steps,
                &one_tile,
                &one_tile,
                &q_i8,
                &q_quads,
                &q_scales,
                &sums,
                &bias,
                1,
                1,
                &mut fout,
            )
        }));
        assert!(r.is_err(), "{tier:?}: out-of-range filtered id accepted");
    }
}

/// The filtered gather kernel equals the scalar tier on every tier (NEON with and without
/// SDOT, AVX2 / AVX-512): random codes and query, scattered and repeated ids, a sub-range
/// (`base`, `count`) of the id list.
#[test]
fn filtered_tracked_matches_scalar_on_every_tier() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let n_blocks = 3;
    let n_tiles = 4;
    let n_docs = n_tiles * TILE_DOCS;
    let codes: Vec<i8> = (0..n_tiles * n_blocks * TILE_BLOCK_BYTES)
        .map(|_| next() as i8)
        .collect();
    let zps: Vec<i16> = (0..n_tiles * n_blocks * TILE_DOCS)
        .map(|_| (next() % 2001) as i16 - 1000)
        .collect();
    let steps: Vec<u16> = (0..n_tiles * n_blocks * TILE_DOCS)
        .map(|_| (next() % 4000) as u16)
        .collect();
    let r_l2: Vec<u32> = (0..n_docs).map(|_| next() % 10_000).collect();
    let d_hat_l2: Vec<u32> = (0..n_docs).map(|_| next() % 10_000).collect();
    // Query blocks as `prepare_query` builds them: `q_i8` in [-127, 127] and, per block,
    // `qhat_sums = scale * sum(q)` and `bias_128 = 128 * sum(q)` (the VNNI kernels rely on the
    // latter to undo their unsigned code offset).
    let q_i8: Vec<i8> = (0..n_blocks * 32)
        .map(|_| ((next() % 255) as i32 - 127) as i8)
        .collect();
    let q_quads: Vec<i32> = q_i8
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_ne_bytes(c.map(|x| x as u8)))
        .collect();
    assert_eq!(q_quads.len(), n_blocks * QUADS_PER_BLOCK);
    let q_scales: Vec<i32> = (0..n_blocks).map(|_| (next() % 500) as i32 + 1).collect();
    let q_sums: Vec<i32> = q_i8
        .chunks(32)
        .map(|b| b.iter().map(|&x| i32::from(x)).sum())
        .collect();
    let qhat_sums: Vec<i32> = q_sums.iter().zip(&q_scales).map(|(s, c)| s * c).collect();
    let bias: Vec<i32> = q_sums.iter().map(|s| 128 * s).collect();
    let ids: Vec<usize> = vec![0, 15, 16, 17, 33, 33, 47, 48, 63, 5, 62, 31];
    let run = |tier: SimdTier, base: usize, count: usize| {
        let mut out = vec![(0i64, 0u64); count];
        score_filtered_tracked_with_tier(
            tier, &ids, base, count, n_blocks, &codes, &zps, &steps, &r_l2, &d_hat_l2, &q_i8,
            &q_quads, &q_scales, &qhat_sums, &bias, 7, 3, &mut out,
        );
        out
    };
    for (base, count) in [(0, ids.len()), (3, 5), (11, 1)] {
        let want = run(SimdTier::scalar(), base, count);
        for tier in SimdTier::supported() {
            assert_eq!(
                run(tier, base, count),
                want,
                "{tier:?} base={base} count={count}"
            );
        }
    }
}

/// Sparse gather: 4-way isolated gathers (including remainders of 1, 2, 3), subtile-aware
/// dispatch (1, 2, 3, and 4 active subtiles), rolling prefetch across `count < ids.len()`,
/// `EpilogueWidth::I32` vs `I64`, and Cosine lazy error skip (`v < v_skip_thresh`) all match
/// scalar bit-for-bit across every supported tier and block count (`<` and `>` `SPARSE_PF_DIST`).
#[test]
fn filtered_tracked_opts_match_scalar_on_every_tier() {
    use ultrafine_vec::simd::EpilogueWidth;
    let mut s = 0x517c_c1b7_2722_0a95u64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let n_tiles = 24;
    let n_docs = n_tiles * TILE_DOCS;
    for n_blocks in [1usize, 2, 3, 12] {
        let codes: Vec<i8> = (0..n_tiles * n_blocks * TILE_BLOCK_BYTES)
            .map(|_| next() as i8)
            .collect();
        let zps: Vec<i16> = (0..n_tiles * n_blocks * TILE_DOCS)
            .map(|_| ((next() % 401) as i16) - 200)
            .collect();
        let steps: Vec<u16> = (0..n_tiles * n_blocks * TILE_DOCS)
            .map(|_| (next() % 200) as u16 + 1)
            .collect();
        let r_l2: Vec<u32> = (0..n_docs).map(|_| next() % 5000).collect();
        let d_hat_l2: Vec<u32> = (0..n_docs).map(|_| next() % 5000).collect();
        let q_i8: Vec<i8> = (0..n_blocks * 32)
            .map(|_| ((next() % 255) as i32 - 127) as i8)
            .collect();
        let q_quads: Vec<i32> = q_i8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_ne_bytes(c.map(|x| x as u8)))
            .collect();
        let q_scales: Vec<i32> = (0..n_blocks).map(|_| (next() % 30) as i32 + 1).collect();
        let q_sums: Vec<i32> = q_i8
            .chunks(32)
            .map(|b| b.iter().map(|&x| i32::from(x)).sum())
            .collect();
        let qhat_sums: Vec<i32> = q_sums.iter().zip(&q_scales).map(|(a, c)| a * c).collect();
        let bias: Vec<i32> = q_sums.iter().map(|a| 128 * a).collect();

        // Crafted candidate stream covering:
        // - tile 0: 4 docs in 1 subtile (sub_mask popcnt == 1)
        // - tile 1: 4 docs in 2 subtiles (sub_mask popcnt == 2, close to tile 0)
        // - tile 5: 3 docs in 3 subtiles (sub_mask popcnt == 3, distant -> full tile)
        // - tile 10: 5 docs in 4 subtiles (sub_mask popcnt == 4, distant -> full tile)
        // - 7 isolated docs across distant tiles (one full 4-way group + remainder of 3)
        // - trailing lookahead past `count` with close + duplicate-subtile + 4 distant tiles
        let ids: Vec<usize> = vec![
            0, 1, 2, 3, // tile 0, sub 0 only
            16, 17, 28, 29, // tile 1, sub 0 + sub 3
            80, 85, 90, // tile 5, sub 0 + 1 + 2 (full tile)
            160, 165, 170, 175, 161, // tile 10, all 4 subtiles
            // 7 isolated docs (tiles 12, 15, 18, 21, 2, 6, 13):
            192, 241, 290, 339, 33, 97, 209,
            // lookahead past count (duplicate subtiles + close + >=4 distant targets):
            210, 211, 256, 257, 304, 352, 112, 144,
        ];
        // Test counts ending with isolated remainders of 0, 1, 2, and 3 docs.
        for count in [16usize, 17, 18, 19, 20, 21, 22, 23] {
            let mut want_full = vec![(0i64, 0u64); count];
            score_filtered_tracked_opts(
                SimdTier::scalar(),
                EpilogueWidth::I64,
                i64::MIN,
                &ids,
                0,
                count,
                n_blocks,
                &codes,
                &zps,
                &steps,
                &r_l2,
                &d_hat_l2,
                &q_i8,
                &q_quads,
                &q_scales,
                &qhat_sums,
                &bias,
                7,
                3,
                &mut want_full,
            );
            // Mid-range threshold so some docs skip and some stay.
            let mut vals: Vec<i64> = want_full.iter().map(|&(v, _)| v).collect();
            vals.sort_unstable();
            let mid_thresh = vals[vals.len() / 2];

            for v_skip in [i64::MIN, mid_thresh] {
                let mut want = vec![(0i64, 0u64); count];
                score_filtered_tracked_opts(
                    SimdTier::scalar(),
                    EpilogueWidth::I64,
                    v_skip,
                    &ids,
                    0,
                    count,
                    n_blocks,
                    &codes,
                    &zps,
                    &steps,
                    &r_l2,
                    &d_hat_l2,
                    &q_i8,
                    &q_quads,
                    &q_scales,
                    &qhat_sums,
                    &bias,
                    7,
                    3,
                    &mut want,
                );
                for width in [EpilogueWidth::I64, EpilogueWidth::I32] {
                    for tier in SimdTier::supported() {
                        let mut got = vec![(0i64, 0u64); count];
                        score_filtered_tracked_opts(
                            tier, width, v_skip, &ids, 0, count, n_blocks, &codes, &zps, &steps,
                            &r_l2, &d_hat_l2, &q_i8, &q_quads, &q_scales, &qhat_sums, &bias, 7, 3,
                            &mut got,
                        );
                        assert_eq!(
                            got, want,
                            "n_blocks={n_blocks} count={count} width={width:?} v_skip={v_skip} tier={tier:?}"
                        );
                    }
                }
            }
        }
    }
}
