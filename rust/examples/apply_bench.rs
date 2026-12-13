//! Micro-benchmark of `Basis::apply` (query rotation) at 384/768/1536 dims.
use std::time::Instant;
use ultrafine_vec::engine::{Basis, BASIS_SHIFT};

fn main() {
    for d in [384usize, 768, 1536] {
        // A dense signed-permutation-free matrix with full-size entries: timing only, but
        // from_matrix must accept it, so use a scaled identity plus nothing (gamma = 0) and
        // overwrite timing-irrelevant values is not possible; identity has the same cost.
        let mut m = vec![0i32; d * d];
        for i in 0..d {
            m[i * d + i] = 1 << BASIS_SHIFT;
        }
        let b = Basis::from_matrix(d, m).unwrap();
        let mut s = 12345u64;
        let xs: Vec<Vec<i16>> = (0..64)
            .map(|_| {
                (0..d)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (s >> 48) as i16
                    })
                    .collect()
            })
            .collect();
        let mut h = vec![0i64; d];
        let iters = 4000 * 384 * 384 / (d * d);
        for x in &xs {
            b.apply(x, &mut h);
        }
        let t0 = Instant::now();
        for i in 0..iters {
            b.apply(&xs[i % 64], &mut h);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gf = (d * d) as f64 / us / 1e3;
        println!("d={d:5}  {us:8.1} us  {gf:5.1} GFMA/s  h0={}", h[0]);
    }
}
