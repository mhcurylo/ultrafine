//! Narrow unit-test exception: SIMD vs scalar kernel parity & integer `ceilsqrt_u64` boundaries.

use ultrafine_vec::engine::ceilsqrt_u64;
use ultrafine_vec::simd::{dot_i16_i16, dot_i16_i16_scalar, dot_i16_u8_32, dot_i16_u8_32_scalar};

#[test]
fn test_dot_i16_u8_32_extreme_and_random() {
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
        assert_eq!(dot_i16_u8_32(&q, &dq), dot_i16_u8_32_scalar(&q, &dq));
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
        assert_eq!(dot_i16_i16(&x, &y), dot_i16_i16_scalar(&x, &y));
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
