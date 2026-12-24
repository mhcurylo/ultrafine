//! Narrow unit-test exception: SIMD vs scalar kernel parity & integer `ceilsqrt_u64` boundaries.

use ultrafine_vec::engine::ceilsqrt_u64;
use ultrafine_vec::simd::{
    SimdTier, dot_i16_i16, dot_i16_i16_scalar, dot_i16_i16_with_tier, dot_i16_le_bytes,
    dot_i16_le_bytes_with_tier,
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
