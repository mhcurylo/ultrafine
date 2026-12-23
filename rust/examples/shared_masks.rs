//! Prototype kill test: 8 queries with 8 different random filters, separately or in one masked pass.
//! args: arxiv768_1m.npz|docs.f32 queries.f32 n mmap|ram
#![allow(clippy::all)]
use std::hint::black_box;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;
use ultrafine_vec::engine::QUERY_MASKS;
use ultrafine_vec::*;
const D: usize = 768;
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
    let four = threads_from(Some(4)).unwrap();
    let ones = vec![1i16; D];
    black_box(ix.exact_brute_force_i16(&ones, 1).unwrap());
    println!("n={n} {}: ms per query, 8 queries with 8 different filters", a[4]);
    println!("{:>6} {:>7} | {:>10} {:>10} {:>6} | {:>12} {:>10} {:>6}", "sel", "union", "1T each", "1T shared", "x", "4T best-sep", "4T shared", "x");
    for pm in [20u64, 50, 100, 250, 500] {
        let mut st = 5 + pm;
        let sets: Vec<Vec<usize>> = (0..8).map(|_| (0..n).filter(|_| next(&mut st) % 1000 < pm).collect()).collect();
        let reps = if n > 200_000 { 7 } else { 41 };
        let mut t = vec![vec![]; 5];
        let mut un = 0;
        for r in 0..reps {
            let o = r * 8 % (nq - 8);
            let qs = &q[o * D..(o + 8) * D];
            let one = |i: usize, th| ix.search_filtered_f32(&qs[i * D..(i + 1) * D], &sets[i], 10, th).unwrap();
            let s = Instant::now();
            let want: Vec<_> = (0..8).map(|i| one(i, INLINE)).collect();
            t[0].push(s.elapsed().as_secs_f64() * 125.0);
            let s = Instant::now();
            for i in 0..8 { black_box(one(i, four)); }
            t[1].push(s.elapsed().as_secs_f64() * 125.0);
            let s = Instant::now();
            std::thread::scope(|sc| for w in 0..4 { let one = &one; sc.spawn(move || for i in [w, w + 4] { black_box(one(i, INLINE)); }); });
            t[2].push(s.elapsed().as_secs_f64() * 125.0);
            for (slot, th) in [(3, INLINE), (4, four)] {
                // Union and masks are built inside the timed region.
                let s = Instant::now();
                let mut masks = vec![vec![0u64; n.div_ceil(64)]; 8];
                for (m, ids) in masks.iter_mut().zip(&sets) { for &i in ids { m[i >> 6] |= 1 << (i & 63); } }
                let mut union = vec![];
                for w in 0..masks[0].len() { let mut b = masks.iter().fold(0, |x, m| x | m[w]); while b != 0 { union.push(w * 64 + b.trailing_zeros() as usize); b &= b - 1; } }
                *QUERY_MASKS.write().unwrap() = masks;
                let got = ix.search_batch_filtered_f32(qs, &union, 10, th).unwrap();
                t[slot].push(s.elapsed().as_secs_f64() * 125.0);
                QUERY_MASKS.write().unwrap().clear();
                un = union.len();
                if un * 10 >= n * 3 { for (g, w) in got.iter().zip(&want) { assert_eq!((&g.indices, &g.raw_scores_i64), (&w.indices, &w.raw_scores_i64)); } }
            }
        }
        let m: Vec<f64> = t.iter_mut().map(|v| pct(v, 0.5)).collect();
        let sep = m[1].min(m[2]);
        if un * 10 < n * 3 { println!("{:>5.1}% {:>6.1}% | below the dense-batch cut, not run through the masked pass", pm as f64 / 10.0, un as f64 / n as f64 * 100.0); continue; }
        println!("{:>5.1}% {:>6.1}% | {:>10.3} {:>10.3} {:>6.2} | {:>12.3} {:>10.3} {:>6.2}", pm as f64 / 10.0, un as f64 / n as f64 * 100.0, m[0], m[3], m[0] / m[3], sep, m[4], sep / m[4]);
    }
    let _ = std::fs::remove_file(&tmp);
}
