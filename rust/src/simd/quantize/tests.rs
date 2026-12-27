//! Every tier of the CPU against the scalar kernels, and the scalar arithmetic against its rule.

use super::scalar::round_code;
use super::*;
use crate::types::S_REF;

/// Uniform `u64`s, the same in every run.
fn random() -> impl FnMut() -> u64 {
    let mut s = 0x9e37_79b9_7f4a_7c15_u64;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

#[test]
fn barrett_table_matches_exact_division_exhaustively() {
    for q_scale in 2..=(MAX_Q_SCALE as i32) {
        let half = (q_scale / 2) as u16;
        let (mult, sh) = GM16[q_scale as usize];
        let scale_i16 = q_scale as i16;
        for v in i16::MIN..=i16::MAX {
            let x = v as i32;
            let exact = if x >= 0 {
                (x + i32::from(half)) / q_scale
            } else {
                -((-x + i32::from(half)) / q_scale)
            };
            let n = v.unsigned_abs().wrapping_add(half);
            let mag = (((u32::from(n) * u32::from(mult)) >> 16) >> sh) as i16;
            let got = if v >= 0 { mag } else { -mag };
            assert_eq!(i32::from(got), exact, "q_scale={q_scale} v={v}");
            let r = i32::from(v.wrapping_sub(got.wrapping_mul(scale_i16)));
            assert_eq!(r, x - exact * q_scale, "residual q_scale={q_scale} v={v}");
        }
    }
    for (step, &m) in BARRETT_M32.iter().enumerate().take(258).skip(2) {
        let mult = u64::from(m);
        let max_n = 65_535 + step / 2;
        for n in 0..=max_n {
            let got = ((n as u64 * mult) >> 32) as usize;
            assert_eq!(got, n / step, "step={step} n={n}");
        }
    }
}

#[test]
fn round_code_is_round_ties_even() {
    for half in -65_534..=65_534i32 {
        let y = f64::from(half) / 2.0;
        for y in [y.next_down(), y, y.next_up()] {
            if y.abs() <= S_REF as f64 {
                assert_eq!(
                    i64::from(round_code(y)),
                    y.round_ties_even() as i64,
                    "{y:e}"
                );
            }
        }
    }
}

/// Blocks of every step, with the smallest and the largest value in every lane.
#[test]
fn every_tier_quantizes_blocks_like_scalar() {
    let mut next = random();
    let mut blocks = vec![
        [0; BLOCK_SIZE],
        [i16::MIN; BLOCK_SIZE],
        [i16::MAX; BLOCK_SIZE],
    ];
    for step in 1..=i32::from(MAX_STEP) {
        // The smallest and the largest span of the step.
        for span in [(step - 1) * Q_RANGE + 1, (step * Q_RANGE).min(65_535)] {
            for lane in 0..BLOCK_SIZE {
                let room = (65_535 - span) as u64 + 1;
                let lo = i32::from(i16::MIN) + (next() % room) as i32;
                let mut blk = [0i16; BLOCK_SIZE];
                blk.fill_with(|| (lo + (next() % (span as u64 + 1)) as i32) as i16);
                blk[lane] = lo as i16;
                blk[(lane + 1 + step as usize % 31) % BLOCK_SIZE] = (lo + span) as i16;
                blocks.push(blk);
            }
        }
    }
    let mut steps = std::collections::BTreeSet::new();
    for blk in &blocks {
        let want = quantize_block(SimdTier::scalar(), blk);
        steps.insert(want.step);
        for tier in SimdTier::supported() {
            assert_eq!(quantize_block(tier, blk), want, "{tier:?} {blk:?}");
        }
    }
    assert!(steps.into_iter().eq(1..=MAX_STEP));
}

/// Queries whose blocks have every scale, with the largest magnitude in every lane and of both signs.
#[test]
fn every_tier_fills_queries_like_scalar() {
    let mut next = random();
    let mut q = Vec::new();
    for scale in 1..=MAX_Q_SCALE as i32 {
        let max_abs = (scale * 127).min(32_768);
        for lane in 0..BLOCK_SIZE {
            let mut blk = [0i16; BLOCK_SIZE];
            let mut draw = || (next() % (2 * max_abs as u64)) as i32 - max_abs;
            blk.fill_with(|| draw() as i16);
            let positive = lane % 2 == 0 && max_abs <= 32_767;
            blk[lane] = if positive { max_abs } else { -max_abs } as i16;
            q.extend(blk);
        }
    }
    q.extend([0; BLOCK_SIZE]);
    let fill = |tier, q: &[i16]| {
        let n_blocks = q.len() / BLOCK_SIZE;
        let mut sums = vec![0; n_blocks];
        let mut codes = RowQuery::zeroed(n_blocks);
        let norms = fill_query(tier, q, &mut sums, &mut codes);
        (norms, sums, codes.contents())
    };
    // One block, a group with a rest, and all blocks: norms add up over blocks.
    for len in [BLOCK_SIZE, 7 * BLOCK_SIZE, q.len()] {
        for q in q.chunks_exact(len) {
            let want = fill(SimdTier::scalar(), q);
            for tier in SimdTier::supported() {
                assert!(
                    fill(tier, q) == want,
                    "{tier:?} {} blocks",
                    len / BLOCK_SIZE
                );
            }
        }
    }
}

/// Lengths with every rest of a vector register, values at rounding ties and beyond the norm.
#[test]
fn every_tier_gives_the_scalar_unit_codes() {
    let mut next = random();
    for len in (0..=33).chain([768, 1000]) {
        for norm in [1.0, 0.75, 32_767.0, 1e-30, 3e30] {
            let wide: Vec<f64> = (0..len)
                .map(|i| match i % 4 {
                    // Half-way between two codes, exactly so for the norm 32767.
                    0 => ((next() % 65_534) as f64 - 32_766.5) / S_REF as f64 * norm,
                    1 => [1.5, -1.5, 1.0, -1.0, 0.0, -0.0][next() as usize % 6] * norm,
                    _ => ((next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0) * norm,
                })
                .collect();
            let narrow: Vec<f32> = wide.iter().map(|&x| x as f32).collect();
            let run64 = |tier| {
                let mut codes = vec![7; len];
                unit_codes_f64(tier, &wide, &mut codes, norm);
                codes
            };
            let run32 = |tier| {
                let mut codes = vec![7; len];
                unit_codes_f32(tier, &narrow, &mut codes, norm);
                codes
            };
            let (want64, want32) = (run64(SimdTier::scalar()), run32(SimdTier::scalar()));
            for tier in SimdTier::supported() {
                assert_eq!(run64(tier), want64, "{tier:?} f64 len={len} norm={norm:e}");
                assert_eq!(run32(tier), want32, "{tier:?} f32 len={len} norm={norm:e}");
            }
        }
    }
}
