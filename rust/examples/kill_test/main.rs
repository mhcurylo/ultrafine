//! Kill test of one engine change: the change against the release path in one binary, over every
//! search shape the engine has. Put the change behind a run-time switch, set it in [`select`], run
//! this on the VMs. As committed, both variants are the release path, so a run shows the noise of
//! the machine.
//!
//! args: docs.f32 queries.f32 dim n_docs [--threads N] [--secs S] [--batch Q,...] [--only WORD,...]
//!   raw little-endian `f32` rows; `--threads`: the larger thread count (default 4); `--secs`: per
//!   arm and round (default 0.3); `--batch`: batch sizes (default `1,8`, at most 256); `--only`:
//!   cells whose name has every word, e.g. `cos,q8,1T`
//!
//! Every cell runs in three rounds with a control arm (see `ab.rs`) and compares hits, raw scores
//! and certificates. The last lines list what the run leaves open.

mod ab;

use ab::{Counters, Reading, compare};
use ultrafine_vec::{
    FieldIndexType, FilterExpr, INLINE, Metric, Result, SearchOptions, StoreSearchResult,
    UpsertRecord, VerifiedStore, payload, threads_from,
};

const ROUNDS: usize = 3;
/// Docs of the small corpus: at 768 dims its code table is 7 MB, inside the L3 of the bench VMs.
const SMALL: usize = 8_192;

/// Turns the change on (`1`) or off (`0`) for the searches that follow.
fn select(_variant: usize) {}

fn read_f32(path: &str, max: usize) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("readable vector file");
    let rows = bytes.as_chunks::<4>().0.iter().take(max);
    rows.map(|c| f32::from_le_bytes(*c)).collect()
}

fn count(v: f64) -> String {
    if v.is_nan() {
        "-".to_owned()
    } else {
        format!("{v:.0}")
    }
}

fn digest(results: &Vec<StoreSearchResult>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for r in results {
        let hits: Vec<_> = r
            .hits
            .iter()
            .map(|x| (&x.id, x.raw_score.to_bits()))
            .collect();
        for b in format!("{:?}{hits:?}", r.cert).bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn build(docs: &[f32], dim: usize, metric: Metric) -> Result<VerifiedStore> {
    let store = VerifiedStore::in_memory(Some(dim), metric)?;
    for (c, chunk) in docs.chunks(65_536 * dim).enumerate() {
        let row = |(i, v): (usize, &[f32])| {
            let id = (c * 65_536 + i) as u64;
            // Scattered over the tiles.
            let g = (id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % 100;
            UpsertRecord::new(v.to_vec())
                .with_id(id)
                .with_payload(payload!({"g": g as i64}))
        };
        store.upsert(chunk.chunks_exact(dim).enumerate().map(row).collect())?;
    }
    store.create_payload_index("g", FieldIndexType::Integer)?;
    store.compact()?;
    Ok(store)
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut flag = |name: &str| {
        let at = args.iter().position(|a| a == name)?;
        args.remove(at);
        Some(args.remove(at))
    };
    let all: usize = flag("--threads").map_or(4, |v| v.parse().expect("--threads N"));
    let secs: f64 = flag("--secs").map_or(0.3, |v| v.parse().expect("--secs S"));
    let batch = flag("--batch").unwrap_or_else(|| "1,8".to_owned());
    let batch: Vec<usize> = batch
        .split(',')
        .map(|q| q.parse().expect("--batch Q,.."))
        .collect();
    let only = flag("--only").unwrap_or_default();
    let [docs, queries, dim, n] = args.as_slice() else {
        eprintln!(
            "args: docs.f32 queries.f32 dim n_docs [--threads N] [--secs S] [--batch Q,..] \
             [--only WORD,..]"
        );
        std::process::exit(2);
    };
    let (dim, n): (usize, usize) = (dim.parse().expect("dim"), n.parse().expect("n_docs"));
    let docs = read_f32(docs, n * dim);
    let queries = read_f32(queries, 256 * dim);
    assert_eq!(docs.len(), n * dim, "the file holds fewer than n_docs rows");

    let counters = Counters::open();
    if counters.is_none() {
        println!("No hardware counters: cells that never run the change cannot be told apart.\n");
    }
    println!(
        "{:<28}{:>10}{:>10}  {:<22}{:>6}{:>8}{:>12}{:>16}  reading",
        "cell", "p50 us", "changed", "speedup (range)", "noise", "instr", "IPC", "branch misses"
    );
    let mut readings: Vec<(String, Reading)> = Vec::new();
    let mut skipped = Vec::new();
    let sizes: &[usize] = if n > SMALL { &[SMALL, n] } else { &[n] };
    for (metric_name, metric) in [
        ("cos", Metric::Cosine),
        ("l2", Metric::L2),
        ("dot", Metric::Dot),
    ] {
        for &size in sizes {
            let mut store = None;
            for mask in ["all", "filter1%", "deleted3%"] {
                for (threads_name, threads) in [("1T".to_owned(), 1), (format!("{all}T"), all)] {
                    for &q in &batch {
                        let cell = format!("{metric_name} {size} {mask} {threads_name} q{q}");
                        let words: Vec<&str> = cell.split(' ').collect();
                        if !only.split(',').all(|w| w.is_empty() || words.contains(&w)) {
                            skipped.push(cell);
                            continue;
                        }
                        if store.is_none() {
                            store = Some(build(&docs[..size * dim], dim, metric)?);
                        }
                        let store = store.as_ref().expect("built above");
                        if mask == "deleted3%" && store.len() == size {
                            let dead = (0..size as u64)
                                .filter(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59 == 0);
                            store.delete(&dead.map(Into::into).collect::<Vec<_>>())?;
                        }
                        let filter = (mask == "filter1%").then(|| FilterExpr::eq("g", 7i64));
                        let opts = SearchOptions::default()
                            .with_k(10)
                            .with_filter(filter)
                            .with_threads(if threads == 1 {
                                INLINE
                            } else {
                                threads_from(Some(threads))?
                            });
                        let batches = queries.len() / dim / q;
                        let search = |variant, i: usize| {
                            select(variant);
                            let b = i % batches * q * dim;
                            store
                                .search_batch(&queries[b..b + q * dim], dim, &opts)
                                .expect("search")
                        };
                        let row = compare(counters.as_ref(), ROUNDS, secs, search, digest);
                        let (mid, lo, hi) = row.speedup;
                        println!(
                            "{cell:<28}{:>10.0}{:>10.0}  {:<22}{:>5.1}%{:>+7.1}%{:>6.2}{:>6.2}{:>8}{:>8}  {}",
                            row.p50_us[0],
                            row.p50_us[1],
                            format!("{mid:.3}x ({lo:.3}-{hi:.3})"),
                            100.0 * row.noise,
                            100.0 * (row.instructions - 1.0),
                            row.ipc[0],
                            row.ipc[1],
                            count(row.branch_misses[0]),
                            count(row.branch_misses[1]),
                            row.reading.text()
                        );
                        readings.push((cell, row.reading));
                    }
                }
            }
        }
    }
    summary(&readings, &skipped);
    Ok(())
}

/// What the run does not settle, in words that fit the `Not measured` line of an entry.
fn summary(readings: &[(String, Reading)], skipped: &[String]) {
    let cells = |wanted: &[Reading]| -> Vec<&str> {
        let hit = readings.iter().filter(|(_, r)| wanted.contains(r));
        hit.map(|(c, _)| c.as_str()).collect()
    };
    let part = |label: &str, cells: &[&str]| {
        if !cells.is_empty() {
            println!("{label} ({}): {}", cells.len(), cells.join("; "));
        }
    };
    println!();
    part("INVALID, results differ", &cells(&[Reading::Differs]));
    part("Faster", &cells(&[Reading::Faster]));
    part("Slower", &cells(&[Reading::Slower, Reading::StalledSlower]));
    part(
        "Fewer instructions without a gain; find what stalls before closing the idea",
        &cells(&[Reading::StalledSlower, Reading::StalledEven]),
    );
    part(
        "No evidence either way, the change did not run",
        &cells(&[Reading::NotExercised]),
    );
    part("Noise hides the answer", &cells(&[Reading::Unresolved]));
    let skipped: Vec<&str> = skipped.iter().map(String::as_str).collect();
    part("Not measured", &skipped);
    println!(
        "Not measured: any CPU but this {} {}, other dimensions and data, load from \
         other callers, and other builds: code placement alone can move a cell by over 10%.",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
}
