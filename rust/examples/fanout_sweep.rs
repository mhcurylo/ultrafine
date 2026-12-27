//! Split sweep: latency of one call (a query or a batch) under several rules for splitting its
//! scan across threads, on an idle machine, per candidate layout and candidate count `m`:
//!
//! - `dense`: an unfiltered index of exactly `m` docs.
//! - `random`: `m` uniformly drawn docs of the whole index, as a bitmap.
//! - `block`: `m` contiguous docs of the whole index, as a bitmap (a clustered tenant).
//!
//! Rules: `1T` never splits; `today` is the engine's; `size` puts the limit at the bytes of 8,192
//! docs of 768 dims; `open` always lets the engine split; a `-nc` suffix drops the rule for batches
//! over clustered filters; `fin0` finishes every batch in parallel. The rules run interleaved per
//! call in shuffled order, each after `--gap` microseconds of a busy caller and an idle pool, and
//! must return the same ids and score bits.
//!
//! Output: one line per cell and rule, tab separated: dim, n, layout, m, queries, rule, p50 ms,
//! p99 ms, calls, p50 of `today` over this p50.
//!
//! ```sh
//! RAYON_NUM_THREADS=4 cargo run --release -p ultrafine-vec --example fanout_sweep -- \
//!     --docs docs.f32 --queries queries.f32 --dim 768 --n 100000
//! ```

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use roaring::RoaringBitmap;
use ultrafine_vec::engine::{
    BATCH_SPLIT_MIN_DOCS_OVERRIDE, BATCH_SPLIT_MIN_WORK_OVERRIDE, CLUSTERED_RULE_OVERRIDE,
    FINISH_PAR_MIN_DOCS_OVERRIDE, SCAN_PAR_MIN_DOCS_OVERRIDE,
};
use ultrafine_vec::engine::{SearchResult, VerifiedIndex};
use ultrafine_vec::{INLINE, Threads};

const K: usize = 10;
/// Candidate sets per filtered cell, used in turn, so that no call finds its docs in cache.
const SETS: usize = 8;
/// Untimed calls of each rule before the timed ones.
const WARM: usize = 4;

fn read_f32(path: &str, max: usize) -> Vec<f32> {
    use std::io::Read;
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut bytes = Vec::new();
    file.take(max as u64 * 4).read_to_end(&mut bytes).unwrap();
    let rows = bytes.as_chunks::<4>().0.iter();
    rows.map(|c| f32::from_le_bytes(*c)).collect()
}

/// splitmix64
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `m` distinct ids below `n` (Floyd's sampling).
fn random_ids(n: usize, m: usize, seed: u64) -> RoaringBitmap {
    let mut s = seed;
    let mut set = RoaringBitmap::new();
    for j in n - m..n {
        let t = (next(&mut s) % (j as u64 + 1)) as u32;
        if !set.insert(t) {
            set.insert(j as u32);
        }
    }
    set
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

/// Limits of a rule, in the order of [`apply`].
#[derive(Clone, Copy)]
struct Rule {
    name: &'static str,
    threads: Threads,
    limits: [usize; 5],
}

const TODAY: [usize; 5] = [8192, 512, 4096, 4096, 1];

fn apply(limits: [usize; 5]) {
    let statics: [&AtomicUsize; 5] = [
        &SCAN_PAR_MIN_DOCS_OVERRIDE,
        &BATCH_SPLIT_MIN_DOCS_OVERRIDE,
        &BATCH_SPLIT_MIN_WORK_OVERRIDE,
        &FINISH_PAR_MIN_DOCS_OVERRIDE,
        &CLUSTERED_RULE_OVERRIDE,
    ];
    for (s, v) in statics.into_iter().zip(limits) {
        s.store(v, Ordering::Relaxed);
    }
}

fn rules(nq: usize, layout: &str, padded: usize) -> Vec<Rule> {
    let r = |name, threads, limits| Rule {
        name,
        threads,
        limits,
    };
    let [scan, docs, work, fin, _] = TODAY;
    let mut v = vec![r("1T", INLINE, TODAY), r("today", None, TODAY)];
    if nq == 1 {
        if padded != 768 {
            v.push(r("size", None, [scan * 768 / padded, docs, work, fin, 1]));
        }
        v.push(r("open", None, [0, docs, work, fin, 1]));
        return v;
    }
    v.push(r("open", None, [scan, 0, 0, fin, 1]));
    v.push(r("fin0", None, [scan, docs, work, 0, 1]));
    if layout == "block" {
        v.push(r("today-nc", None, [scan, docs, work, fin, 0]));
        v.push(r("open-nc", None, [scan, 0, 0, fin, 0]));
    }
    v
}

struct Cell<'a> {
    layout: &'static str,
    index: &'a VerifiedIndex,
    /// Candidate sets (empty: unfiltered).
    allowed: Vec<RoaringBitmap>,
    m: usize,
    nq: usize,
}

struct Run<'a> {
    queries: &'a [f32],
    dim: usize,
    secs: f64,
    gap: Duration,
}

impl Run<'_> {
    fn cell(&self, cell: &Cell<'_>) {
        let (dim, nq) = (self.dim, cell.nq);
        let total = self.queries.len() / dim;
        let rules = rules(nq, cell.layout, cell.index.padded_dim());
        let search = |i: usize, q: &[f32], threads: Threads| -> Vec<SearchResult> {
            match cell.allowed.get(i % SETS) {
                Some(ids) => cell.index.search_batch_bitmap_f32(q, ids, K, threads),
                None => cell.index.search_batch_f32(q, K, threads),
            }
            .unwrap()
        };
        let mut lat: Vec<Vec<f64>> = vec![Vec::new(); rules.len()];
        let mut order: Vec<usize> = (0..rules.len()).collect();
        let mut rng = 0x5EED_u64;
        let mut q = Vec::with_capacity(nq * dim);
        let started = Instant::now();
        let mut i = 0;
        while i < WARM + 20 || started.elapsed().as_secs_f64() < self.secs {
            q.clear();
            for j in 0..nq {
                let at = (i * nq + j) % total;
                q.extend_from_slice(&self.queries[at * dim..(at + 1) * dim]);
            }
            for j in (1..order.len()).rev() {
                order.swap(j, (next(&mut rng) % (j as u64 + 1)) as usize);
            }
            let mut first: Option<Vec<SearchResult>> = None;
            for &ri in &order {
                apply(rules[ri].limits);
                let idle = Instant::now();
                while idle.elapsed() < self.gap {
                    std::hint::spin_loop();
                }
                let t0 = Instant::now();
                let res = search(i, &q, rules[ri].threads);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if i >= WARM {
                    lat[ri].push(ms);
                }
                let Some(want) = &first else {
                    first = Some(res);
                    continue;
                };
                for (a, b) in want.iter().zip(&res) {
                    assert_eq!(a.indices, b.indices, "ids differ between rules");
                    assert_eq!(a.raw_scores_i64, b.raw_scores_i64, "scores differ");
                }
            }
            i += 1;
        }
        for l in &mut lat {
            l.sort_by(f64::total_cmp);
        }
        let today = pct(&lat[1], 0.5);
        for (r, l) in rules.iter().zip(&lat) {
            let p50 = pct(l, 0.5);
            println!(
                "{dim}\t{}\t{}\t{}\t{nq}\t{}\t{p50:.4}\t{:.4}\t{}\t{:.3}",
                cell.index.len(),
                cell.layout,
                cell.m,
                r.name,
                pct(l, 0.99),
                l.len(),
                today / p50
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
    let list = |name: &str, default: &str| -> Vec<usize> {
        let v = arg(name).unwrap_or_else(|| default.to_owned());
        v.split(',').map(|x| x.parse().unwrap()).collect()
    };
    let dim = list("--dim", "768")[0];
    let n = list("--n", "100000")[0];
    let ms = list(
        "--m",
        "256,512,1024,2048,3072,4096,6144,8192,12288,16384,32768,49152,65536",
    );
    let nqs = list("--nq", "1,8,64");
    let batch_max = list("--batch-max-m", "8192")[0];
    let queries = read_f32(&arg("--queries").expect("--queries PATH"), 1000 * dim);
    let docs = read_f32(&arg("--docs").expect("--docs PATH"), n * dim);
    assert_eq!(docs.len(), n * dim, "the file holds fewer than --n rows");
    let run = Run {
        queries: &queries,
        dim,
        secs: arg("--secs").map_or(0.5, |s| s.parse().unwrap()),
        gap: Duration::from_micros(list("--gap", "200")[0] as u64),
    };
    let threads = rayon::current_num_threads();
    assert!(threads > 1, "needs a rayon pool of at least 2 threads");
    eprintln!("k={K} threads={threads} gap={:?}", run.gap);
    let cells = |layout, index: &VerifiedIndex, m, allowed: Vec<RoaringBitmap>| {
        for &nq in nqs.iter().filter(|&&nq| nq == 1 || m <= batch_max) {
            run.cell(&Cell {
                layout,
                index,
                allowed: allowed.clone(),
                m,
                nq,
            });
        }
    };
    for &m in ms.iter().filter(|&&m| m <= n) {
        let index = VerifiedIndex::from_f32_in_memory(dim, &docs[..m * dim]).unwrap();
        cells("dense", &index, m, Vec::new());
    }
    let index = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
    drop(docs);
    for &m in ms.iter().filter(|&&m| m < n) {
        let seed = |i: usize| 2026 + m as u64 + 1000 * i as u64;
        let sets = (0..SETS).map(|i| random_ids(n, m, seed(i))).collect();
        cells("random", &index, m, sets);
        let block = |i: usize| {
            let start = (next(&mut seed(i)) as usize % (n - m + 1)) as u32;
            (start..start + m as u32).collect()
        };
        cells("block", &index, m, (0..SETS).map(block).collect());
    }
}
