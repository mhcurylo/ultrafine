//! Throwaway engine-level A/B timing. args: docs.f32 queries.f32 dim label
#![allow(clippy::all)]
use std::hint::black_box; use std::time::Instant; use ultrafine_vec::*;
fn med(mut v: Vec<f64>) -> f64 { v.sort_by(f64::total_cmp); v[v.len() / 2] }
fn rd(p: &str) -> Vec<f32> { std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() }
fn t(n: usize, mut f: impl FnMut(usize)) -> f64 { med((0..n).map(|i| { let s = Instant::now(); f(i); s.elapsed().as_secs_f64() * 1e3 }).collect()) }
fn main() {
    let a: Vec<String> = std::env::args().collect(); let d: usize = a[3].parse().unwrap();
    let (docs, q) = (rd(&a[1]), rd(&a[2])); let nq = q.len() / d; let n = docs.len() / d;
    let ix = VerifiedIndex::from_f32_in_memory(d, &docs).unwrap();
    let four = threads_from(Some(4)).unwrap();
    let mut h = 0xcbf29ce484222325u64;
    for th in [INLINE, four] { for r in ix.search_batch_f32(&q[..64.min(nq) * d], 10, th).unwrap() { for x in format!("{:?}{:?}{:?}", r.indices, r.raw_scores_i64, r.cert).bytes() { h = (h ^ x as u64).wrapping_mul(0x100000001b3); } } }
    let mut o = vec![];
    for (nm, th) in [("1T", INLINE), ("4T", four)] { for b in [1usize, 4, 8, 32] {
        let g = nq / b; let ms = t(if b < 8 { 60 } else { 24 }, |i| { let s = (i % g) * b * d; if b == 1 { black_box(ix.search_f32(&q[s..s + d], 10, th).unwrap()); } else { black_box(ix.search_batch_f32(&q[s..s + b * d], 10, th).unwrap()); } });
        o.push(format!("{nm} Q{b} {:.3}", ms / b as f64)); } }
    println!("{:9} n={n} d={d} hash={h:016x} ms/q: {}", a[4], o.join("  "));
    if a.len() > 5 {
        let mut x = 7u64; let mut rnd = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 33) as usize % 1000 };
        for pm in [10usize, 100, 300, 500, 900] {
            let bm: roaring::RoaringBitmap = (0..n as u32).filter(|_| rnd() < pm).collect();
            let c = t(40, |_| { black_box(bm.iter().map(|s| s as usize).collect::<Vec<usize>>()); });
            let ids: Vec<usize> = bm.iter().map(|s| s as usize).collect();
            let s1 = t(40, |i| { black_box(ix.search_filtered_f32(&q[(i % nq) * d..(i % nq + 1) * d], &ids, 10, INLINE).unwrap()); });
            let s4 = t(40, |i| { black_box(ix.search_filtered_f32(&q[(i % nq) * d..(i % nq + 1) * d], &ids, 10, four).unwrap()); });
            println!("  filter {:4.1}% random: slot list {:.3} ms, search 1T {:.3} ms, 4T {:.3} ms", pm as f64 / 10.0, c, s1, s4);
        }
    }
}
