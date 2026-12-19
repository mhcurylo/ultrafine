//! Single-query Pass-1 fan-out sweep: latency of one query run inline against the same query
//! fanned out over each `--widths` cap (default 2, 4, 8, 16, those below the pool size) and over
//! the whole pool, per candidate count `m`, for these candidate layouts:
//!
//! - `dense`: an unfiltered index of exactly `m` docs (the first `m` arXiv rows), tile scan.
//! - `random`: `m` uniformly drawn, sorted ids of a loaded generation (gather, stride ~ n / m).
//! - `block`: `m` contiguous ids of a loaded generation (gather over a clustered tenant).
//! - `full`: an unfiltered scan of a whole loaded generation (`m = n`), the cost a masked dense
//!   scan of that generation cannot go below.
//!
//! `SCAN_PAR_MIN_DOCS_OVERRIDE` is set to 0, so every `threads > 1` call fans out. The settings
//! run interleaved per query (rotating order) and must return identical ids. `p50` / `p99` are
//! over `queries x reps` calls per setting; `x` is inline p50 / fan-out p50. `boundary` and
//! `exact reads` are per-call means of the certificate counts (Stage 1.5 / 2 work, serial).
//! `--ram` loads generations into RAM instead of mmap. `--sets N` draws `N` allowed sets per
//! filtered cell and uses them round-robin by query (`1`: one set, cache-warm across calls).
//!
//! ```sh
//! cargo build --release --example fanout_sweep -p ultrafine-vec
//! bench/.venv/bin/python bench/run_pinned.py --cores 4 -- target/release/examples/fanout_sweep \
//!     --docs bench/cache/arxiv768_100k_docs.f32 \
//!     --queries bench/cache/arxiv768_100k_queries.f32 \
//!     --gen bench/cache/cloud/arxiv768_100k/store/gen_000001 \
//!     --gen bench/cache/cloud/arxiv768_1m/store/gen_000001
//! ```

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Instant;

use ultrafine_vec::engine::SCAN_PAR_MIN_DOCS_OVERRIDE;
use ultrafine_vec::{INLINE, Threads, VerifiedIndex};

const DIM: usize = 768;
const K: usize = 10;

fn read_f32(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// splitmix64
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `m` distinct sorted ids below `n` (Floyd's sampling).
fn random_ids(n: usize, m: usize, seed: u64) -> Vec<usize> {
    let mut s = seed;
    let mut set = std::collections::BTreeSet::new();
    for j in n - m..n {
        let t = (next(&mut s) % (j as u64 + 1)) as usize;
        if !set.insert(t) {
            set.insert(j);
        }
    }
    set.into_iter().collect()
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    let i = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[i]
}

struct Cell<'a> {
    layout: &'static str,
    n: usize,
    index: &'a VerifiedIndex,
    /// Allowed sets, used round-robin by query (empty: unfiltered).
    allowed: Vec<Vec<usize>>,
    m: usize,
}

fn run_cell(cell: &Cell<'_>, queries: &[f32], reps: usize, settings: &[(String, Threads)]) {
    let nq = queries.len() / DIM;
    let search = |qi: usize, q: &[f32], t: Threads| {
        if cell.allowed.is_empty() {
            cell.index.search_f32(q, K, t).unwrap()
        } else {
            let ids = &cell.allowed[qi % cell.allowed.len()];
            cell.index.search_filtered_f32(q, ids, K, t).unwrap()
        }
    };
    // Warm-up: one pass per setting.
    for qi in 0..nq.min(20) {
        for (_, t) in settings {
            std::hint::black_box(search(qi, &queries[qi * DIM..(qi + 1) * DIM], *t));
        }
    }
    let mut lat: Vec<Vec<f64>> = vec![Vec::with_capacity(nq * reps); settings.len()];
    let mut call = 0usize;
    let (mut boundary, mut exact) = (0usize, 0usize);
    for _ in 0..reps {
        for qi in 0..nq {
            let q = &queries[qi * DIM..(qi + 1) * DIM];
            let mut ids0: Option<Vec<usize>> = None;
            for off in 0..settings.len() {
                let si = (call + off) % settings.len();
                let t0 = Instant::now();
                let r = search(qi, q, settings[si].1);
                lat[si].push(t0.elapsed().as_secs_f64() * 1e3);
                if si == 0 {
                    boundary += r.cert.boundary_rescore_count;
                    exact += r.cert.exact_reads_performed;
                }
                match &ids0 {
                    None => ids0 = Some(r.indices),
                    Some(i0) => assert_eq!(i0, &r.indices, "ids differ across settings"),
                }
            }
            call += 1;
        }
    }
    for l in &mut lat {
        l.sort_by(f64::total_cmp);
    }
    let base = pct(&lat[0], 0.5);
    let mut line = format!("| {} | {} | {} |", cell.layout, cell.n, cell.m);
    for (si, l) in lat.iter().enumerate() {
        let p50 = pct(l, 0.5);
        let p99 = pct(l, 0.99);
        if si == 0 {
            line += &format!(" {p50:.4} | {p99:.4} |");
        } else {
            line += &format!(" {p50:.4} | {p99:.4} | {:.2}x |", base / p50);
        }
    }
    let calls = (nq * reps) as f64;
    line += &format!(
        " {:.0} | {:.0} |",
        boundary as f64 / calls,
        exact as f64 / calls
    );
    println!("{line}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| -> Vec<String> {
        args.windows(2)
            .filter(|w| w[0] == name)
            .map(|w| w[1].clone())
            .collect()
    };
    let docs_path = arg("--docs").pop().expect("--docs PATH");
    let queries_path = arg("--queries").pop().expect("--queries PATH");
    let gens = arg("--gen");
    let use_mmap = !args.iter().any(|a| a == "--ram");
    let sets: usize = arg("--sets").pop().map_or(1, |s| s.parse().unwrap());
    let reps: usize = arg("--reps").pop().map_or(5, |s| s.parse().unwrap());
    let dense_m: Vec<usize> = arg("--dense-m")
        .pop()
        .map_or(vec![512, 1024, 2048, 4096, 8192, 16384, 32768], |s| {
            s.split(',').map(|x| x.parse().unwrap()).collect()
        });
    let filt_m: Vec<usize> = arg("--filt-m")
        .pop()
        .map_or(vec![256, 512, 1024, 2048, 4096, 8192, 16384, 32768], |s| {
            s.split(',').map(|x| x.parse().unwrap()).collect()
        });

    SCAN_PAR_MIN_DOCS_OVERRIDE.store(0, Ordering::Relaxed);
    let pool = rayon::current_num_threads();
    // 1T, then each `--widths` cap below the pool size, then the whole pool.
    let widths: Vec<usize> = arg("--widths").pop().map_or(vec![2, 4, 8, 16], |s| {
        s.split(',').map(|x| x.parse().unwrap()).collect()
    });
    let mut settings: Vec<(String, Threads)> = vec![("1T".into(), INLINE)];
    for w in widths.into_iter().filter(|&w| w > 1 && w < pool) {
        settings.push((format!("{w}T"), NonZeroUsize::new(w)));
    }
    if pool > 1 {
        settings.push((format!("{pool}T"), None));
    }

    let queries = read_f32(&queries_path);
    let docs = read_f32(&docs_path);
    println!(
        "### fan-out sweep: k={K}, d={DIM}, rayon pool {pool}, {} queries x {reps} reps per setting\n",
        queries.len() / DIM
    );
    let mut header = String::from("| layout | n | m | 1T p50 ms | 1T p99 ms |");
    let mut rule = String::from("|---|---:|---:|---:|---:|");
    for (name, _) in &settings[1..] {
        header += &format!(" {name} p50 | {name} p99 | {name} x |");
        rule += "---:|---:|---:|";
    }
    header += " boundary | exact reads |";
    rule += "---:|---:|";
    println!("{header}\n{rule}");

    for &m in &dense_m {
        if m * DIM > docs.len() {
            continue;
        }
        let ix = VerifiedIndex::from_f32_in_memory(DIM, &docs[..m * DIM]).unwrap();
        let cell = Cell {
            layout: "dense",
            n: m,
            index: &ix,
            allowed: Vec::new(),
            m,
        };
        run_cell(&cell, &queries, reps, &settings);
    }
    drop(docs);

    for g in &gens {
        let ix = VerifiedIndex::load(Path::new(g), use_mmap).unwrap();
        let n = ix.len();
        let full = Cell {
            layout: "full",
            n,
            index: &ix,
            allowed: Vec::new(),
            m: n,
        };
        run_cell(&full, &queries, reps, &settings);
        for &m in &filt_m {
            if m > n {
                continue;
            }
            let rnd = Cell {
                layout: "random",
                n,
                index: &ix,
                allowed: (0..sets)
                    .map(|i| random_ids(n, m, 2026 + m as u64 + 1000 * i as u64))
                    .collect(),
                m,
            };
            run_cell(&rnd, &queries, reps, &settings);
            let blk = Cell {
                layout: "block",
                n,
                index: &ix,
                allowed: (0..sets)
                    .map(|i| {
                        let start =
                            (next(&mut (m as u64 * 7919 + i as u64)) as usize) % (n - m + 1);
                        (start..start + m).collect()
                    })
                    .collect(),
                m,
            };
            run_cell(&blk, &queries, reps, &settings);
        }
    }
}
