//! D-157 A/B: one build and layout per process, runs alternate outside.
//! args: docs.f32 queries.f32 dim label full_threads. `UF_CELLS=a,b` keeps cells starting with one of these.
//! Prints p50 and p99 in us per query and a hash over hits, raw scores and certificates.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::time::Instant;
use ultrafine_vec::simd::SimdTier;
use ultrafine_vec::{INLINE, SearchResult, Threads, VerifiedIndex, threads_from};

/// With `UF_ALIGN=1`, allocations of 1 MiB and more start on a cache line.
struct Aligned;
static ALIGN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn widen(l: Layout) -> Layout {
    if l.size() >= 1 << 20 && ALIGN.load(std::sync::atomic::Ordering::Relaxed) {
        l.align_to(64).unwrap()
    } else {
        l
    }
}
// SAFETY: forwards to `System`; `ALIGN` is set before the first allocation of 1 MiB, so a block is
// freed with the layout it was allocated with.
unsafe impl GlobalAlloc for Aligned {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        unsafe { System.alloc(widen(l)) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        unsafe { System.alloc_zeroed(widen(l)) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, widen(l)) }
    }
}
#[global_allocator]
static GLOBAL: Aligned = Aligned;

fn rd(p: &str) -> Vec<f32> {
    let b = std::fs::read(p).unwrap();
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}
fn mix(h: &mut u64, x: u64) {
    *h = (*h ^ x).wrapping_mul(0x100000001b3);
}
const H0: u64 = 0xcbf29ce484222325;
fn hash(h: &mut u64, r: &SearchResult) {
    r.indices.iter().for_each(|&i| mix(h, i as u64));
    r.raw_scores_i64.iter().for_each(|&s| mix(h, s as u64));
    format!("{:?}", r.cert)
        .bytes()
        .for_each(|b| mix(h, u64::from(b)));
}
fn next(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (*s ^ (*s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
/// `k` sorted sets of `m` ids, in runs of `run` consecutive ones.
fn sets(k: usize, n: usize, m: usize, run: usize) -> Vec<Vec<usize>> {
    (0..k as u64)
        .map(|s| {
            let mut st = 77 + m as u64 * 31 + s * 997;
            let mut b = std::collections::BTreeSet::new();
            while b.len() < m {
                let i = next(&mut st) as usize % (n - run + 1);
                b.extend(i..i + run);
            }
            b.into_iter().take(m).collect()
        })
        .collect()
}

struct Run<'a> {
    label: &'a str,
    only: Vec<String>,
}
impl Run<'_> {
    /// `call(i)` runs call `i` of `nq` queries; the first 16 are hashed, then timed for `ms`.
    fn cell(
        &self,
        name: &str,
        ms: f64,
        nq: usize,
        mut call: impl FnMut(usize) -> Vec<SearchResult>,
    ) {
        if !self.only.is_empty() && !self.only.iter().any(|o| name.starts_with(o.as_str())) {
            return;
        }
        let ms = ms * std::env::var("UF_MS").map_or(1.0, |s| s.parse::<f64>().unwrap());
        let mut h = H0;
        for i in 0..16 {
            call(i).iter().for_each(|r| hash(&mut h, r));
        }
        let (mut v, s, mut i) = (vec![], Instant::now(), 0);
        while i < 15 || s.elapsed().as_secs_f64() * 1e3 < ms {
            let t = Instant::now();
            black_box(call(i));
            v.push(t.elapsed().as_secs_f64() * 1e6 / nq as f64);
            i += 1;
        }
        v.sort_by(f64::total_cmp);
        let (p50, p99) = (v[v.len() / 2], v[v.len() * 99 / 100]);
        println!(
            "RESULT {} {name} p50={p50:.2} p99={p99:.2} n={i} hash={h:016x}",
            self.label
        );
    }
}

fn main() {
    ALIGN.store(
        std::env::var("UF_ALIGN").is_ok(),
        std::sync::atomic::Ordering::Relaxed,
    );
    let a: Vec<String> = std::env::args().collect();
    let (docs, q) = (rd(&a[1]), rd(&a[2]));
    let (d, label, ft): (usize, &str, usize) =
        (a[3].parse().unwrap(), &a[4], a[5].parse().unwrap());
    let (n, nq) = (docs.len() / d, q.len() / d);
    let full: Threads = threads_from(Some(ft)).unwrap();
    let ix = VerifiedIndex::from_f32_in_memory(d, &docs).unwrap();
    drop(docs);
    println!(
        "INFO {label} n={n} d={d} ft={ft} tier={:?}",
        SimdTier::detect()
    );
    let only = std::env::var("UF_CELLS").unwrap_or_default();
    let only = only
        .split(',')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    let run = Run { label, only };
    // Prime stride, so consecutive calls differ in every query.
    let qs = |i: usize, b: usize| -> Vec<f32> {
        (0..b)
            .flat_map(|j| {
                let k = (i * 7 + j) % nq;
                q[k * d..(k + 1) * d].iter().copied()
            })
            .collect()
    };
    let batches = |b: usize| -> Vec<Vec<f32>> { (0..16).map(|i| qs(i, b)).collect() };
    let threads = [("1T", INLINE), ("FT", full)];

    // Every Stage-1 score and error of 4 queries, over all docs and over a filter.
    {
        let mut h = H0;
        let ids = &sets(1, n, n / 20, 3)[0];
        for i in 0..4 {
            let v = qs(i, 1);
            let norm = v
                .iter()
                .map(|x| f64::from(*x) * f64::from(*x))
                .sum::<f64>()
                .sqrt();
            let qi: Vec<i16> = v
                .iter()
                .map(|x| (f64::from(*x) / norm * 16384.0).round() as i16)
                .collect();
            for (s, e) in ix
                .tracked_scores_i16(&qi)
                .unwrap()
                .into_iter()
                .chain(ix.tracked_scores_filtered_i16(&qi, ids).unwrap())
            {
                mix(&mut h, s as u64);
                mix(&mut h, e);
            }
        }
        println!("CHECK {label} stage1 hash={h:016x}");
    }

    let one = batches(1);
    for (t, th) in threads {
        run.cell(&format!("unfilt_q1_{t}"), 1500.0, 1, |i| {
            vec![ix.search_f32(&one[i % 16], 10, th).unwrap()]
        });
        for b in [2, 4, 8] {
            let bs = batches(b);
            let ms = if b == 8 { 2500.0 } else { 1200.0 };
            run.cell(&format!("unfilt_q{b}_{t}"), ms, b, |i| {
                ix.search_batch_f32(&bs[i % 16], 10, th).unwrap()
            });
        }
    }
    let big = n >= 1_000_000;
    for (m, r) in [
        (64, 1),
        (256, 1),
        (1024, 1),
        (10_000, 1),
        (10_000, 10),
        (n / 10, 1),
        (n / 4, 1),
    ] {
        if r == 1 && m == n / 10 && !big {
            continue;
        }
        // Enough distinct sets that their rows exceed the 260 MiB L3 of c4 at 1M docs.
        let k = (1_300_000 / m).clamp(16, 1024);
        let kind = if r == 1 { "cold" } else { "runs10" };
        let wanted =
            |c: String| run.only.is_empty() || run.only.iter().any(|o| c.starts_with(o.as_str()));
        if !wanted(format!("{kind}_m{m}_q")) && !wanted(format!("conc_m{m}_q1")) {
            continue;
        }
        let ss = sets(k, n, m, r);
        for (t, th) in threads {
            if t == "FT" && m < 8192 {
                continue;
            }
            run.cell(&format!("{kind}_m{m}_q1_{t}"), 900.0, 1, |i| {
                vec![
                    ix.search_filtered_f32(&one[i % 16], &ss[i % k], 10, th)
                        .unwrap(),
                ]
            });
            if r == 1 && (m == 1024 || m == 10_000) {
                for b in [2, 8] {
                    let bs = batches(b);
                    run.cell(&format!("{kind}_m{m}_q{b}_{t}"), 500.0, b, |i| {
                        ix.search_batch_filtered_f32(&bs[i % 16], &ss[i % k], 10, th)
                            .unwrap()
                    });
                }
            }
        }
        // One caller per core, each on one thread.
        if r == 1 && (m == 1024 || m == 10_000) {
            let per = 1_500_000 / (m + 500);
            let name = format!("conc_m{m}_q1");
            if !run.only.is_empty() && !run.only.iter().any(|o| name.starts_with(o.as_str())) {
                continue;
            }
            let s = Instant::now();
            std::thread::scope(|sc| {
                for w in 0..ft {
                    let (ix, one, ss) = (&ix, &one, &ss);
                    sc.spawn(move || {
                        for i in 0..per {
                            black_box(
                                ix.search_filtered_f32(
                                    &one[(i + w * 5) % 16],
                                    &ss[(i + w * (k / ft)) % k],
                                    10,
                                    INLINE,
                                )
                                .unwrap(),
                            );
                        }
                    });
                }
            });
            let us = s.elapsed().as_secs_f64() * 1e6 / (per * ft) as f64;
            println!(
                "RESULT {label} {name} p50={us:.2} p99={us:.2} n={per} hash={:016x}",
                0
            );
        }
    }
}
