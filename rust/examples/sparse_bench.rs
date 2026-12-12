//! Sparse search timing on synthetic SPLADE-like data (Zipfian vocabulary).
//!
//! `sparse_bench <n_docs> <doc_nnz> <query_nnz> <k>`; prints median query latency, pruning stats
//! and the brute-force (no pruning) time for comparison.

#![allow(clippy::disallowed_methods)] // oracle / workload math, outside the ingest boundary
use std::time::Instant;
use ultrafine_vec::sparse::{SparseIndex, SparseVector};

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

/// Zipf-ish term id over a 30k vocabulary (common terms are long posting lists).
fn term(s: &mut u64) -> u32 {
    let u = (lcg(s) % 1_000_000) as f64 / 1e6;
    ((30_000f64).powf(u) - 1.0) as u32
}

fn sv(s: &mut u64, nnz: usize) -> SparseVector {
    let mut t: Vec<u32> = (0..nnz).map(|_| term(s)).collect();
    t.sort_unstable();
    t.dedup();
    let w = t.iter().map(|_| 1 + (lcg(s) % 300) as u16).collect();
    SparseVector::new(t, w).unwrap()
}

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|x| x.parse().unwrap())
        .collect();
    let (n, dnnz, qnnz, k) = (a[0], a[1], a[2], a[3]);
    let mut s = 3u64;
    let mut idx = SparseIndex::with_empty_rows(0);
    let docs: Vec<SparseVector> = (0..n).map(|_| sv(&mut s, dnnz)).collect();
    let t0 = Instant::now();
    for d in &docs {
        idx.push_row(Some(d));
    }
    println!(
        "build {:.2} s, nnz {}",
        t0.elapsed().as_secs_f64(),
        idx.nnz()
    );
    let (mut lat, mut brute, mut scored, mut touched) = (vec![], vec![], 0usize, 0usize);
    for _ in 0..50 {
        let q = sv(&mut s, qnnz);
        let t = Instant::now();
        let (r, st) = idx.search(&q, k, |_| true);
        lat.push(t.elapsed().as_secs_f64() * 1e3);
        scored += st.windows_scored;
        touched += st.windows_touched;
        let t = Instant::now();
        let mut all: Vec<(u64, usize)> = docs
            .iter()
            .enumerate()
            .map(|(i, d)| (d.dot(&q), i))
            .collect();
        all.sort_unstable_by_key(|&(sc, i)| (std::cmp::Reverse(sc), i));
        brute.push(t.elapsed().as_secs_f64() * 1e3);
        let want: Vec<(usize, u64)> = all
            .into_iter()
            .filter(|x| x.0 > 0)
            .take(k)
            .map(|(sc, i)| (i, sc))
            .collect();
        assert_eq!(r, want);
    }
    lat.sort_by(f64::total_cmp);
    brute.sort_by(f64::total_cmp);
    println!(
        "n={n} doc_nnz={dnnz} q_nnz={qnnz} k={k}: median {:.3} ms (brute {:.1} ms), windows scored {:.1}% of touched",
        lat[25],
        brute[25],
        100.0 * scored as f64 / touched as f64
    );
}
