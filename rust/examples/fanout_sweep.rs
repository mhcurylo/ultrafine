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
//! The width settings force fan-out (count rule, threshold 0). Two more settings use the whole
//! pool under a gate: `auto` (the cost model in `engine/scan.rs`) and `count` (`m >= 8192`). The
//! settings run interleaved per query (order shuffled per query, so no setting always follows
//! the same one) and must return identical ids. `p50` /
//! `p99` are over `queries x reps` calls per setting; `x` is inline p50 / that setting's p50.
//! `auto/best` is `auto` p50 over the lower of the inline and forced whole-pool p50 (D-112 kill
//! test 1: at most 1.10 in every cell). `boundary` and `exact reads` are per-call means of the
//! certificate counts (Stage 1.5 / 2 work, serial).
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

use ultrafine_vec::engine::{SCAN_PAR_COUNT_RULE, SCAN_PAR_MIN_DOCS_OVERRIDE};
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

/// How a setting decides single-query fan-out.
#[derive(Clone, Copy, PartialEq)]
enum Gate {
    /// Count rule, threshold 0: every `threads > 1` call fans out.
    Force,
    /// The engine's cost model.
    Cost,
    /// Count rule, `m >= 8192`.
    Count,
}

fn set_gate(g: Gate) {
    let (count, min) = match g {
        Gate::Force => (true, 0),
        Gate::Cost => (false, 0),
        Gate::Count => (true, 8192),
    };
    SCAN_PAR_COUNT_RULE.store(count, Ordering::Relaxed);
    SCAN_PAR_MIN_DOCS_OVERRIDE.store(min, Ordering::Relaxed);
}

struct Setting {
    name: String,
    threads: Threads,
    gate: Gate,
}

/// Runs one cell and returns its `auto/best` ratio.
fn run_cell(cell: &Cell<'_>, queries: &[f32], reps: usize, settings: &[Setting]) -> f64 {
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
        for st in settings {
            set_gate(st.gate);
            std::hint::black_box(search(qi, &queries[qi * DIM..(qi + 1) * DIM], st.threads));
        }
    }
    let mut lat: Vec<Vec<f64>> = vec![Vec::with_capacity(nq * reps); settings.len()];
    let mut rng = 0x5EED_u64;
    let mut order: Vec<usize> = (0..settings.len()).collect();
    let (mut boundary, mut exact) = (0usize, 0usize);
    for _ in 0..reps {
        for qi in 0..nq {
            let q = &queries[qi * DIM..(qi + 1) * DIM];
            let mut ids0: Option<Vec<usize>> = None;
            for i in (1..order.len()).rev() {
                order.swap(i, (next(&mut rng) % (i as u64 + 1)) as usize);
            }
            for &si in &order {
                set_gate(settings[si].gate);
                let t0 = Instant::now();
                let r = search(qi, q, settings[si].threads);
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
    let p50_of = |name: &str| {
        let i = settings.iter().position(|s| s.name == name).unwrap();
        pct(&lat[i], 0.5)
    };
    let full = settings
        .iter()
        .rposition(|s| s.gate == Gate::Force)
        .unwrap();
    let best = base.min(pct(&lat[full], 0.5));
    let ratio = p50_of("auto") / best;
    line += &format!(" {ratio:.2} |");
    let calls = (nq * reps) as f64;
    line += &format!(
        " {:.0} | {:.0} |",
        boundary as f64 / calls,
        exact as f64 / calls
    );
    println!("{line}");
    ratio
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

    let pool = rayon::current_num_threads();
    // 1T, then each `--widths` cap below the pool size, then the whole pool.
    let widths: Vec<usize> = arg("--widths").pop().map_or(vec![2, 4, 8, 16], |s| {
        s.split(',').map(|x| x.parse().unwrap()).collect()
    });
    assert!(pool > 1, "needs a rayon pool of at least 2 threads");
    let force = |name: String, threads: Threads| Setting {
        name,
        threads,
        gate: Gate::Force,
    };
    let mut settings = vec![force("1T".into(), INLINE)];
    for w in widths.into_iter().filter(|&w| w > 1 && w < pool) {
        settings.push(force(format!("{w}T"), NonZeroUsize::new(w)));
    }
    settings.push(force(format!("{pool}T"), None));
    for (name, gate) in [("auto", Gate::Cost), ("count", Gate::Count)] {
        settings.push(Setting {
            name: name.into(),
            threads: None,
            gate,
        });
    }

    let queries = read_f32(&queries_path);
    let docs = read_f32(&docs_path);
    println!(
        "### fan-out sweep: k={K}, d={DIM}, rayon pool {pool}, {} queries x {reps} reps per setting\n",
        queries.len() / DIM
    );
    let mut header = String::from("| layout | n | m | 1T p50 ms | 1T p99 ms |");
    let mut rule = String::from("|---|---:|---:|---:|---:|");
    for st in &settings[1..] {
        let name = &st.name;
        header += &format!(" {name} p50 | {name} p99 | {name} x |");
        rule += "---:|---:|---:|";
    }
    header += " auto/best | boundary | exact reads |";
    rule += "---:|---:|---:|";
    let mut worst = (0.0f64, String::new());
    let mut note = |r: f64, what: String| {
        if r > worst.0 {
            worst = (r, what);
        }
    };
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
        note(
            run_cell(&cell, &queries, reps, &settings),
            format!("dense m={m}"),
        );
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
        note(
            run_cell(&full, &queries, reps, &settings),
            format!("full n={n}"),
        );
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
            note(
                run_cell(&rnd, &queries, reps, &settings),
                format!("random n={n} m={m}"),
            );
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
            note(
                run_cell(&blk, &queries, reps, &settings),
                format!("block n={n} m={m}"),
            );
        }
    }
    println!(
        "\nworst auto/best: {:.2} ({}); kill test 1 {}",
        worst.0,
        worst.1,
        if worst.0 <= 1.10 { "passes" } else { "fails" }
    );
}
