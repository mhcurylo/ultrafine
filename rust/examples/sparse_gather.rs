//! Prototype kill test: per-candidate cost of a single filtered query, by candidate access path.
//! args: arxiv768_1m.npz|docs.f32 queries.f32 n mmap|ram
#![allow(clippy::all)]
use std::hint::black_box;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;
use ultrafine_vec::engine::DIRECT_I16;
use ultrafine_vec::simd::PF_BLOCKS;
use ultrafine_vec::*;
const D: usize = 768;
const SETS: usize = 16;
fn next(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn pct(v: &mut Vec<f64>, p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p) as usize]
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[3].parse().unwrap();
    let mut f = std::fs::File::open(&a[1]).unwrap();
    if a[1].ends_with(".npz") {
        // Stored (uncompressed) D_fp32.npy: local header, npy header of 128 bytes.
        let mut h = [0u8; 30];
        f.read_exact(&mut h).unwrap();
        let skip = u16::from_le_bytes([h[26], h[27]]) as u64 + u16::from_le_bytes([h[28], h[29]]) as u64;
        f.seek(SeekFrom::Start(30 + skip + 128)).unwrap();
    }
    let q = f32s(&std::fs::read(&a[2]).unwrap());
    let nq = q.len() / D;
    let tmp = std::env::temp_dir().join(format!("sparse_gather_{}", std::process::id()));
    let mut b = if a[4] == "mmap" {
        VerifiedIndexBuilder::mmap(D, n, &tmp).unwrap()
    } else {
        VerifiedIndexBuilder::in_memory(D, n).unwrap()
    };
    let mut buf = vec![0u8; 4096 * D * 4];
    let mut left = n;
    while left > 0 {
        let c = left.min(4096);
        f.read_exact(&mut buf[..c * D * 4]).unwrap();
        b.push_f32(&f32s(&buf[..c * D * 4])).unwrap();
        left -= c;
    }
    let ix = b.finish().unwrap();
    ix.build_row_major();
    let four = threads_from(Some(4)).unwrap();
    let modes: [(&str, usize, usize); 5] = [
        ("int8-tile", 0, 4), ("int8-tile full-pf", 0, 99), ("i16-row", 1, 4), ("i16-row pf", 2, 4), ("int8-row pf", 3, 4),
    ];
    let set = |m: usize| { DIRECT_I16.store(modes[m].1, Relaxed); PF_BLOCKS.store(modes[m].2, Relaxed); };
    // Page the exact rows in once.
    let ones = vec![1i16; D]; black_box(ix.exact_brute_force_i16(&ones, 1).unwrap());
    set(0);
    let mut full: Vec<f64> = (0..40).map(|i| { let s = Instant::now(); black_box(ix.search_f32(&q[i % nq * D..(i % nq + 1) * D], 10, INLINE).unwrap()); s.elapsed().as_secs_f64() * 1e6 }).collect();
    let mut full4: Vec<f64> = (0..40).map(|i| { let s = Instant::now(); black_box(ix.search_f32(&q[i % nq * D..(i % nq + 1) * D], 10, four).unwrap()); s.elapsed().as_secs_f64() * 1e6 }).collect();
    println!("n={n} {} unfiltered: 1T p50 {:.0} us, 4T p50 {:.0} us", a[4], pct(&mut full, 0.5), pct(&mut full4, 0.5));
    println!("{:>8} {:>7} {:<18} {:>9} {:>9} {:>8} {:>7} {:>9} {:>10}", "m", "sel", "path", "1T p50us", "1T p99us", "ns/cand", "x", "4T p50us", "4-call QPS");
    let mut ms = vec![64usize, 256, 1024, 4096, n / 20, n / 10, n / 4];
    if n > 100_000 { ms = vec![256, 1024, 4096, 10_000, 50_000, 100_000, 250_000]; }
    if let Some(l) = a.get(5) { ms = l.split(',').map(|x| x.parse().unwrap()).collect(); }
    for m in ms {
        let sets: Vec<Vec<usize>> = (0..SETS).map(|s| {
            let mut st = 77 + (m * 31 + s) as u64;
            let mut bs = std::collections::BTreeSet::new();
            if m == n { return (0..n).collect(); }
            while bs.len() < m { bs.insert(next(&mut st) as usize % n); }
            bs.into_iter().collect()
        }).collect();
        let reps = (1_500_000 / (m + 200)).clamp(24, 480);
        let mut t1 = vec![vec![]; 5];
        let mut t4 = vec![vec![]; 5];
        for i in 0..reps {
            let (qq, ids) = (&q[i * 7 % nq * D..(i * 7 % nq + 1) * D], &sets[i % SETS]);
            let mut want: Option<Vec<i64>> = None;
            for k in 0..5 {
                // Rotate order; use a different id set per mode so no mode warms the cache for the next.
                let md = (i + k) % 5;
                set(md);
                let ids2 = &sets[(i + k * 3) % SETS];
                let s = Instant::now();
                black_box(ix.search_filtered_f32(qq, ids2, 10, INLINE).unwrap());
                t1[md].push(s.elapsed().as_secs_f64() * 1e6);
                if i % 4 == 0 {
                    let s = Instant::now();
                    black_box(ix.search_filtered_f32(qq, &sets[(i + k * 3 + 1) % SETS], 10, four).unwrap());
                    t4[md].push(s.elapsed().as_secs_f64() * 1e6);
                }
                if i < 32 {
                    let r = ix.search_filtered_f32(qq, ids, 10, INLINE).unwrap();
                    let mut key: Vec<i64> = r.indices.iter().map(|&x| x as i64).collect();
                    key.extend(&r.raw_scores_i64);
                    if let Some(w) = &want { assert_eq!(w, &key, "mode {md}"); } else { want = Some(key); }
                }
            }
        }
        let base = pct(&mut t1[0].clone(), 0.5);
        for md in 0..5 {
            set(md);
            let per = (reps / 2).max(24);
            let s = Instant::now();
            std::thread::scope(|sc| for w in 0..4usize {
                let (ix, q, sets) = (&ix, &q, &sets);
                sc.spawn(move || for i in 0..per {
                    let j = i * 5 + w * 13;
                    black_box(ix.search_filtered_f32(&q[j % nq * D..(j % nq + 1) * D], &sets[(i + w * 4) % SETS], 10, INLINE).unwrap());
                });
            });
            let qps = (per * 4) as f64 / s.elapsed().as_secs_f64();
            let p = pct(&mut t1[md], 0.5);
            println!("{m:>8} {:>6.2}% {:<18} {p:>9.1} {:>9.1} {:>8.1} {:>7.2} {:>9.1} {qps:>10.0}", m as f64 / n as f64 * 100.0, modes[md].0, pct(&mut t1[md], 0.99), p * 1e3 / m as f64, base / p, pct(&mut t4[md], 0.5));
        }
    }
    let _ = std::fs::remove_file(&tmp);
}
