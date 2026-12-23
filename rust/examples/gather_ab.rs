//! Filtered-gather latency for A/B runs of two builds (D-147).
//! args: docs.f32 queries.f32 dim label full_threads

use std::hint::black_box;
use std::time::Instant;
use ultrafine_vec::simd::SimdTier;
use ultrafine_vec::{INLINE, VerifiedIndex, threads_from};

fn next_u64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn read_f32(path: &str) -> Vec<f32> {
    std::fs::read(path)
        .expect("read f32")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p) as usize]
}

fn fnv_mix(h: &mut u64, x: u64) {
    *h ^= x;
    *h = h.wrapping_mul(0x100000001b3);
}

fn hash_res(h: &mut u64, r: &ultrafine_vec::SearchResult) {
    for &i in &r.indices {
        fnv_mix(h, i as u64);
    }
    for &s in &r.raw_scores_i64 {
        fnv_mix(h, s as u64);
    }
    fnv_mix(h, r.cert.tau as u64);
    fnv_mix(h, r.cert.sigma as u64);
    fnv_mix(h, r.cert.pruned_count as u64);
    fnv_mix(h, r.cert.sure_winners_count as u64);
    fnv_mix(h, r.cert.boundary_rescore_count as u64);
    fnv_mix(h, r.cert.ties_beyond_k as u64);
}

fn make_random_sets(n: usize, m: usize, n_sets: usize) -> Vec<Vec<usize>> {
    (0..n_sets)
        .map(|s| {
            let mut st = 77 + (m * 31 + s * 997) as u64;
            let mut bs = std::collections::BTreeSet::new();
            while bs.len() < m {
                bs.insert((next_u64(&mut st) as usize) % n);
            }
            bs.into_iter().collect()
        })
        .collect()
}

fn make_runs10_sets(n: usize, m: usize, n_sets: usize) -> Vec<Vec<usize>> {
    let run_len = 10usize;
    let n_runs = m / run_len;
    (0..n_sets)
        .map(|s| {
            let mut st = 1337 + (m * 17 + s * 997) as u64;
            let mut bs = std::collections::BTreeSet::new();
            while bs.len() < n_runs * run_len {
                let start = (next_u64(&mut st) as usize) % (n - run_len);
                for j in 0..run_len {
                    bs.insert(start + j);
                }
            }
            bs.into_iter().take(m).collect()
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let docs = read_f32(&a[1]);
    let q = read_f32(&a[2]);
    let dim: usize = a[3].parse().unwrap();
    let label = &a[4];
    let ft: usize = a[5].parse().unwrap();

    let n = docs.len() / dim;
    let nq = q.len() / dim;
    let ix = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
    drop(docs);
    let full = threads_from(Some(ft)).unwrap();

    println!(
        "INFO {label} n={n} dim={dim} ft={ft} tier={:?}",
        SimdTier::detect()
    );

    // Warmup
    for i in 0..8 {
        black_box(
            ix.search_f32(&q[(i % nq) * dim..(i % nq + 1) * dim], 10, INLINE)
                .unwrap(),
        );
    }

    // 1. Unfiltered Q=1 (1T and FT)
    for (tname, th) in [("1T", INLINE), ("FT", full)] {
        let reps = if n >= 1_000_000 { 24 } else { 80 };
        let mut ts = Vec::with_capacity(reps);
        let mut h = 0xcbf29ce484222325u64;
        for i in 0..reps {
            let qq = &q[(i % nq) * dim..(i % nq + 1) * dim];
            let s = Instant::now();
            let r = ix.search_f32(qq, 10, th).unwrap();
            ts.push(s.elapsed().as_secs_f64() * 1e6);
            if i < 16 {
                hash_res(&mut h, &r);
            }
            black_box(r);
        }
        println!(
            "RESULT {label} unfilt_q1_{tname} p50={:.2} p99={:.2} hash={h:016x}",
            pct(&mut ts, 0.5),
            pct(&mut ts, 0.99)
        );
    }

    // 2. Random scattered Q=1 (1T, plus FT for m >= 10000)
    let ms: Vec<usize> = if n >= 1_000_000 {
        vec![64, 256, 1024, 4096, 10_000, 100_000]
    } else {
        vec![64, 256, 1024, 5000, 10_000]
    };

    const SETS: usize = 16;
    for &m in &ms {
        let sets = make_random_sets(n, m, SETS);
        let reps = (1_200_000 / (m + 200)).clamp(24, 320);
        for (tname, th) in [("1T", INLINE), ("FT", full)] {
            if tname == "FT" && m < 8192 {
                continue;
            }
            let mut ts = Vec::with_capacity(reps);
            let mut h = 0xcbf29ce484222325u64;
            for i in 0..reps {
                let qq = &q[((i * 7) % nq) * dim..((i * 7) % nq + 1) * dim];
                let ids = &sets[i % SETS];
                let s = Instant::now();
                let r = ix.search_filtered_f32(qq, ids, 10, th).unwrap();
                ts.push(s.elapsed().as_secs_f64() * 1e6);
                if i < 16 {
                    hash_res(&mut h, &r);
                }
                black_box(r);
            }
            println!(
                "RESULT {label} rand_m{m}_q1_{tname} p50={:.2} p99={:.2} hash={h:016x}",
                pct(&mut ts, 0.5),
                pct(&mut ts, 0.99)
            );
        }
    }

    // 3. Runs-of-10 Q=1 (1T)
    let r10_m = if n >= 1_000_000 { 10_000 } else { 1_000 };
    {
        let sets = make_runs10_sets(n, r10_m, SETS);
        let reps = (1_200_000 / (r10_m + 200)).clamp(32, 320);
        let mut ts = Vec::with_capacity(reps);
        let mut h = 0xcbf29ce484222325u64;
        for i in 0..reps {
            let qq = &q[((i * 7) % nq) * dim..((i * 7) % nq + 1) * dim];
            let ids = &sets[i % SETS];
            let s = Instant::now();
            let r = ix.search_filtered_f32(qq, ids, 10, INLINE).unwrap();
            ts.push(s.elapsed().as_secs_f64() * 1e6);
            if i < 16 {
                hash_res(&mut h, &r);
            }
            black_box(r);
        }
        println!(
            "RESULT {label} runs10_m{r10_m}_q1_1T p50={:.2} p99={:.2} hash={h:016x}",
            pct(&mut ts, 0.5),
            pct(&mut ts, 0.99)
        );
    }

    // 4. Filtered Q=2 (1T) and Q=8 (1T and FT)
    for &m in &[1024usize, 10_000] {
        let sets = make_random_sets(n, m, SETS);
        for &(bq, do_ft) in &[(2usize, false), (8, true)] {
            let reps = if m >= 10_000 { 24 } else { 64 };
            let mut qbuf = vec![0.0f32; bq * dim];
            for (tname, th) in [("1T", INLINE), ("FT", full)] {
                if tname == "FT" && !do_ft {
                    continue;
                }
                let mut ts = Vec::with_capacity(reps);
                let mut h = 0xcbf29ce484222325u64;
                for i in 0..reps {
                    for j in 0..bq {
                        let qi = (i * 7 + j) % nq;
                        qbuf[j * dim..(j + 1) * dim].copy_from_slice(&q[qi * dim..(qi + 1) * dim]);
                    }
                    let ids = &sets[i % SETS];
                    let s = Instant::now();
                    let rs = ix.search_batch_filtered_f32(&qbuf, ids, 10, th).unwrap();
                    ts.push(s.elapsed().as_secs_f64() * 1e6 / bq as f64);
                    if i < 8 {
                        for r in &rs {
                            hash_res(&mut h, r);
                        }
                    }
                    black_box(rs);
                }
                println!(
                    "RESULT {label} rand_m{m}_q{bq}_{tname} p50={:.2} p99={:.2} hash={h:016x}",
                    pct(&mut ts, 0.5),
                    pct(&mut ts, 0.99)
                );
            }
        }
    }

    // 5. Concurrent 1-caller-per-core (FT callers, each INLINE) at m=1024 and m=10000
    for &m in &[1024usize, 10_000] {
        let sets = make_random_sets(n, m, SETS);
        let per = if m >= 10_000 { 40 } else { 120 };
        let s = Instant::now();
        std::thread::scope(|sc| {
            for w in 0..ft {
                let (ix, q, sets) = (&ix, &q, &sets);
                sc.spawn(move || {
                    for i in 0..per {
                        let j = (i * 5 + w * 13) % nq;
                        black_box(
                            ix.search_filtered_f32(
                                &q[j * dim..(j + 1) * dim],
                                &sets[(i + w * 4) % SETS],
                                10,
                                INLINE,
                            )
                            .unwrap(),
                        );
                    }
                });
            }
        });
        let us_per_q = s.elapsed().as_secs_f64() * 1e6 / (per * ft) as f64;
        println!(
            "RESULT {label} conc{ft}_m{m}_q1 p50={us_per_q:.2} p99={us_per_q:.2} hash=0000000000000000"
        );
    }
}
