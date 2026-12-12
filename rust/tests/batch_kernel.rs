//! Step 7: batched multi-query tile kernel — bit-parity with the single-query kernel, plus an
//! `#[ignore]` throughput kill test (`cargo test --release --test batch_kernel -- --ignored --nocapture`).

use std::time::Instant;
use ultrafine_vec::simd::{
    score_tiles_batch_tracked_with_tier, score_tiles_tracked_with_tier, BatchQuery, SimdTier,
    MAX_BATCH_Q, QUADS_PER_BLOCK, TILE_BLOCK_BYTES, TILE_DOCS,
};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() as i64).rem_euclid(hi - lo + 1)
    }
}

struct Tiles {
    n_blocks: usize,
    codes: Vec<i8>,
    zps: Vec<i16>,
    steps: Vec<u16>,
    r_l2: Vec<u32>,
    d_hat_l2: Vec<u32>,
}

fn tiles(rng: &mut Lcg, n_tiles: usize, n_blocks: usize) -> Tiles {
    let n = n_tiles * TILE_DOCS;
    Tiles {
        n_blocks,
        codes: (0..n_tiles * n_blocks * TILE_BLOCK_BYTES)
            .map(|_| rng.range(-128, 127) as i8)
            .collect(),
        zps: (0..n * n_blocks)
            .map(|_| rng.range(-32768, 32767) as i16)
            .collect(),
        steps: (0..n * n_blocks)
            .map(|_| rng.range(0, 65535) as u16)
            .collect(),
        r_l2: (0..n).map(|_| rng.range(0, 1 << 20) as u32).collect(),
        d_hat_l2: (0..n).map(|_| rng.range(0, 1 << 20) as u32).collect(),
    }
}

struct Q {
    q_i8: Vec<i8>,
    q_quads: Vec<i32>,
    q_scales: Vec<i32>,
    qhat_sums: Vec<i32>,
    bias_128: Vec<i32>,
    q_l2: u64,
    q_res_l2: u64,
}

fn query(rng: &mut Lcg, n_blocks: usize) -> Q {
    let q_i8: Vec<i8> = (0..n_blocks * 32)
        .map(|_| rng.range(-127, 127) as i8)
        .collect();
    let q_quads = q_i8
        .chunks(4)
        .map(|c| i32::from_ne_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
        .collect::<Vec<_>>();
    assert_eq!(q_quads.len(), n_blocks * QUADS_PER_BLOCK);
    let q_scales: Vec<i32> = (0..n_blocks).map(|_| rng.range(1, 259) as i32).collect();
    let sums: Vec<i32> = q_i8
        .chunks(32)
        .map(|c| c.iter().map(|&v| v as i32).sum())
        .collect();
    Q {
        qhat_sums: sums.iter().zip(&q_scales).map(|(s, c)| s * c).collect(),
        bias_128: sums.iter().map(|s| 128 * s).collect(),
        q_i8,
        q_quads,
        q_scales,
        q_l2: rng.range(0, 1 << 22) as u64,
        q_res_l2: rng.range(0, 1 << 22) as u64,
    }
}

fn view(q: &Q) -> BatchQuery<'_> {
    BatchQuery {
        q_i8: &q.q_i8,
        q_quads: &q.q_quads,
        q_scales: &q.q_scales,
        qhat_sums: &q.qhat_sums,
        bias_128: &q.bias_128,
        q_l2: q.q_l2,
        q_res_l2: q.q_res_l2,
    }
}

fn single(
    tier: SimdTier,
    t: &Tiles,
    start: usize,
    nt: usize,
    valid: usize,
    q: &Q,
) -> Vec<(i64, u64)> {
    let mut out = vec![(0, 0); valid];
    score_tiles_tracked_with_tier(
        tier,
        start,
        nt,
        valid,
        t.n_blocks,
        &t.codes,
        &t.zps,
        &t.steps,
        &t.r_l2,
        &t.d_hat_l2,
        &q.q_i8,
        &q.q_quads,
        &q.q_scales,
        &q.qhat_sums,
        &q.bias_128,
        q.q_l2,
        q.q_res_l2,
        &mut out,
    );
    out
}

fn batch(
    tier: SimdTier,
    t: &Tiles,
    start: usize,
    nt: usize,
    valid: usize,
    qs: &[Q],
) -> Vec<Vec<(i64, u64)>> {
    let mut outs: Vec<Vec<(i64, u64)>> = qs.iter().map(|_| vec![(0, 0); valid]).collect();
    let views: Vec<BatchQuery<'_>> = qs.iter().map(view).collect();
    let mut refs: Vec<&mut [(i64, u64)]> = outs.iter_mut().map(|o| o.as_mut_slice()).collect();
    score_tiles_batch_tracked_with_tier(
        tier,
        start,
        nt,
        valid,
        t.n_blocks,
        &t.codes,
        &t.zps,
        &t.steps,
        &t.r_l2,
        &t.d_hat_l2,
        &views,
        &mut refs,
    );
    outs
}

/// Every tier this CPU supports (an AVX-512 VNNI runner also checks the AVX2 kernels).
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
fn batch_kernel_is_bit_identical_to_single_query_kernel() {
    let tiers = supported_tiers();
    eprintln!("batch parity tiers: {tiers:?}");
    let mut rng = Lcg(7);
    for &n_blocks in &[1usize, 3, 24] {
        let t = tiles(&mut rng, 5, n_blocks);
        for nq in 0..=MAX_BATCH_Q {
            let qs: Vec<Q> = (0..nq).map(|_| query(&mut rng, n_blocks)).collect();
            // Full range, a ragged tail (valid not a multiple of 4 or 16), and an offset start.
            for &(start, nt, valid) in
                &[(0usize, 5usize, 80usize), (0, 5, 71), (2, 3, 33), (4, 1, 1)]
            {
                for &tier in &tiers {
                    let got = batch(tier, &t, start, nt, valid, &qs);
                    for (q, g) in qs.iter().zip(&got) {
                        assert_eq!(
                            *g,
                            single(SimdTier::Scalar, &t, start, nt, valid, q),
                            "{tier:?}"
                        );
                        assert_eq!(*g, single(tier, &t, start, nt, valid, q), "{tier:?}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "throughput kill test; run in release with --ignored --nocapture"]
fn batch_kernel_throughput_kill_test() {
    let tier = SimdTier::detect();
    let n_blocks = 24; // 768 dims
    for &n_docs in &[100_000usize, 1_000_000] {
        let mut rng = Lcg(11);
        let nt = n_docs / TILE_DOCS;
        let t = tiles(&mut rng, nt, n_blocks);
        let qs: Vec<Q> = (0..MAX_BATCH_Q)
            .map(|_| query(&mut rng, n_blocks))
            .collect();
        let reps = if n_docs > 200_000 { 3 } else { 20 };
        let _ = batch(tier, &t, 0, nt, n_docs, &qs[..1]);
        let t0 = Instant::now();
        for _ in 0..reps {
            for q in &qs {
                std::hint::black_box(single(tier, &t, 0, nt, n_docs, q));
            }
        }
        let s = t0.elapsed().as_secs_f64() / (reps * qs.len()) as f64;
        // Multi-thread: tiles split across rayon workers (the engine's chunked scan pattern).
        let par = |bq: usize| {
            use rayon::prelude::*;
            let chunk_tiles = 256usize;
            let t0 = Instant::now();
            for _ in 0..reps {
                for group in qs.chunks(bq) {
                    (0..nt.div_ceil(chunk_tiles))
                        .into_par_iter()
                        .for_each(|ci| {
                            let st = ci * chunk_tiles;
                            let n = chunk_tiles.min(nt - st);
                            if group.len() == 1 {
                                std::hint::black_box(single(
                                    tier,
                                    &t,
                                    st,
                                    n,
                                    n * TILE_DOCS,
                                    &group[0],
                                ));
                            } else {
                                std::hint::black_box(batch(tier, &t, st, n, n * TILE_DOCS, group));
                            }
                        });
                }
            }
            t0.elapsed().as_secs_f64() / (reps * qs.len()) as f64
        };
        let p1 = par(1);
        for &bq in &[2usize, 4, 8] {
            let pb = par(bq);
            println!(
                "n={n_docs} {}T: single {:.2} ms/q | batch Q={bq} {:.2} ms/q  ({:.2}x)",
                rayon::current_num_threads(),
                p1 * 1e3,
                pb * 1e3,
                p1 / pb
            );
        }
        for &bq in &[1usize, 2, 4, 8] {
            let t0 = Instant::now();
            for _ in 0..reps {
                for chunk in qs.chunks(bq) {
                    std::hint::black_box(batch(tier, &t, 0, nt, n_docs, chunk));
                }
            }
            let b = t0.elapsed().as_secs_f64() / (reps * qs.len()) as f64;
            println!(
                "n={n_docs} 1T: single {:.2} ms/q | batch Q={bq} {:.2} ms/q  ({:.2}x)",
                s * 1e3,
                b * 1e3,
                s / b
            );
        }
    }
}
