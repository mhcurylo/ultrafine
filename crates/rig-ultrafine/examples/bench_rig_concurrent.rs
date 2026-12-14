//! Concurrent Rig `top_n` on one shared store (D-050 / D-057), plus the cloud-run sweeps (D-058).
//!
//! Every timing goes through the path `rig-ultrafine` uses in production: a Tokio runtime,
//! store work in `spawn_blocking`, the adapter's `SearchOptions`, one store with one thread budget.
//!
//! **Modes table** (default): `C ∈ {1, 4, 8, 16}` Tokio tasks in a closed loop, three ways:
//! - **A** (the old adapter): `search_f64` called straight from the async task, whole pool.
//! - **B** (offloaded, unbatched): `spawn_blocking`, each query on one thread.
//! - **C** (offloaded + coalescer): concurrent unfiltered queries share `search_batch` scans.
//!
//! Reported: QPS, p50 / p99 latency, ExSet@10 against a sequential reference, the worst lag of a
//! 1 ms Tokio heartbeat (a blocked worker shows up there), and queries per scan: every scan
//! streams the whole quantized table, so a query costs `table / (queries per scan)` bytes. A last
//! row mixes 1%-filtered queries into the C=16 storm: they bypass the batcher.
//!
//! **`--sweep 1,2,8`**: one caller, one batch of Q queries at a time, exactly as the coalescer runs
//! a wave (Q = 1: `search_f64`; Q > 1: `search_batch_f64`) on the whole budget. Batch p50 / p99,
//! ms per query, QPS, and table bytes / batch p50 (the Pass-1 bandwidth the batch achieved).
//!
//! **`--slots 1,2,4`**: D-058 emulated without adapter changes: `s` concurrent `spawn_blocking`
//! loops, each running batches of 8 with `SearchOptions.threads = cores / s` on the one store
//! pool, as drain slots inside the adapter would. Aggregate QPS and batch p50 / p99.
//!
//! Options: `--cores N` (store budget and Tokio workers; default 4; pin with `run_pinned.py`),
//! `--store DIR` (open `DIR/store` mmap-backed with queries from `DIR/queries.f32`, as written by
//! `bench/cloud/prepare.py`), `--queries N` (default 200), `--repeats N` (default 3, medians
//! reported), `--seconds S` (per sweep / slot point, default 3), `--modes B,C`, `--conc 1,4,8,16`,
//! `--out FILE` (JSON), `--direct` (diagnostic: run sweep / slot waves on the Tokio worker,
//! without `spawn_blocking`, to isolate the hand-off cost). A bare first argument `PREFIX` reads `PREFIX_{docs,queries}.f32` into an
//! in-memory store; with neither, a seeded 100k x 768 clustered corpus.
//!
//! ```text
//! cargo build --release -p rig-ultrafine --example bench_rig_concurrent
//! bench/.venv/bin/python bench/run_pinned.py --cores 4 -- \
//!   target/release/examples/bench_rig_concurrent bench/cache/arxiv768_100k
//! bench/.venv/bin/python bench/run_pinned.py --cores 16 -- target/release/examples/bench_rig_concurrent \
//!   --cores 16 --store bench/cache/cloud/arxiv768_1m --sweep 1,8 --out stage2.json
//! ```

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::stream;
use rig_core::driver::{DynModel, Exchange, Local, Model, Opened, Opening, Step, Transport};
use rig_core::embeddings::{Embedding, EmbeddingResponse};
use rig_core::operation::Embedding as EmbeddingOp;
use rig_core::vector_store::request::{Filter, SearchFilter, VectorSearchRequest};
use rig_core::vector_store::VectorStoreIndex;
use rig_ultrafine::UltrafineVectorStore;
use serde_json::{json, Value};
use ultrafine_vec::store::{Metric, SearchOptions, UpsertRecordF64, VerifiedStore};
use ultrafine_vec::{FilterExpr, ThreadBudget, INLINE};

const DIM: usize = 768;
const K: usize = 10;
const PER_CONFIG: usize = 640;
/// The widest wave the coalescer runs.
const MAX_WAVE: usize = rig_ultrafine::MAX_BATCH_SIZE;

#[derive(Clone)]
struct QueryTransport(Arc<HashMap<String, Vec<f64>>>);

impl Transport<Local<EmbeddingOp>> for QueryTransport {
    fn send(&self, texts: Vec<String>, _exchange: Exchange) -> Opening<Step<EmbeddingOp>> {
        let map = Arc::clone(&self.0);
        Opening::new(async move {
            let out = texts
                .into_iter()
                .map(|t| Embedding {
                    vec: map[&t].clone(),
                    document: t,
                })
                .collect();
            Ok(Opened::new(stream::iter([Ok(Step::End(
                EmbeddingResponse::new(out),
            ))])))
        })
    }
}

fn read_f32(path: &str) -> Option<Vec<f64>> {
    let bytes = std::fs::read(path).ok()?;
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f64::from(f32::from_le_bytes(*c)))
            .collect(),
    )
}

/// `(docs, queries, label)`: arXiv from `<prefix>_{docs,queries}.f32`, else seeded clusters.
fn corpus(prefix: Option<&str>) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, String) {
    if let Some(prefix) = prefix {
        let d = read_f32(&format!("{prefix}_docs.f32")).expect("docs .f32");
        let q = read_f32(&format!("{prefix}_queries.f32")).expect("queries .f32");
        return (rows(d), rows(q), prefix.to_owned());
    }
    let mut rng = fastrand::Rng::with_seed(0x5eed);
    let centers: Vec<Vec<f64>> = (0..200)
        .map(|_| (0..DIM).map(|_| rng.f64() - 0.5).collect())
        .collect();
    let mut near =
        |c: &[f64]| -> Vec<f64> { c.iter().map(|x| x + 0.05 * (rng.f64() - 0.5)).collect() };
    let docs = (0..100_000).map(|i| near(&centers[i % 200])).collect();
    let queries = (0..100).map(|i| near(&centers[(i * 7) % 200])).collect();
    (docs, queries, "synthetic 100k x 768 (200 clusters)".into())
}

fn rows(v: Vec<f64>) -> Vec<Vec<f64>> {
    v.as_chunks::<DIM>().0.iter().map(|c| c.to_vec()).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    A,
    B,
    C,
}

struct Row {
    qps: f64,
    /// Queries answered per scan of the code table.
    per_scan: f64,
    p50: f64,
    p99: f64,
    exact: f64,
    lag_ms: f64,
    filtered: Option<(f64, f64)>,
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

async fn run(
    mode: Mode,
    conc: usize,
    with_filtered: bool,
    store: &Arc<VerifiedStore>,
    rig: &UltrafineVectorStore,
    queries: &Arc<Vec<Vec<f64>>>,
    want: &Arc<Vec<Vec<String>>>,
) -> Row {
    // Heartbeat: a 1 ms tick on the same runtime; its worst lateness is the worker stall.
    let stop = Arc::new(AtomicBool::new(false));
    let lag_us = Arc::new(AtomicU64::new(0));
    let hb = {
        let (stop, lag_us) = (Arc::clone(&stop), Arc::clone(&lag_us));
        tokio::spawn(async move {
            let mut last = Instant::now();
            while !stop.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(1)).await;
                let now = Instant::now();
                let late = now
                    .duration_since(last)
                    .saturating_sub(Duration::from_millis(1));
                lag_us.fetch_max(late.as_micros() as u64, Ordering::Relaxed);
                last = now;
            }
        })
    };
    let stats0 = rig.batch_stats();
    let per_task = PER_CONFIG.div_ceil(conc);
    let filtered_tasks = if with_filtered { 4 } else { 0 };
    let t0 = Instant::now();
    let mut set = tokio::task::JoinSet::new();
    for t in 0..conc + filtered_tasks {
        let filtered = t >= conc;
        let (rig, store, queries, want) = (
            rig.clone(),
            Arc::clone(store),
            Arc::clone(queries),
            Arc::clone(want),
        );
        set.spawn(async move {
            let mut lat = Vec::with_capacity(per_task);
            let mut exact = 0usize;
            for i in 0..per_task {
                let qi = (t * per_task + i) % queries.len();
                let s = Instant::now();
                let ids: Vec<String> = if mode != Mode::C {
                    // The adapter's options, by hand: A on the Tokio worker with the whole
                    // pool, B in `spawn_blocking` on one thread.
                    let opts = SearchOptions {
                        k: K,
                        threshold_on_raw: true,
                        dedup_by_doc_id: true,
                        filter: filtered.then(|| FilterExpr::Eq {
                            key: "g".into(),
                            value: json!((qi % 100) as i64),
                        }),
                        threads: if mode == Mode::B { INLINE } else { None },
                        ..SearchOptions::default()
                    };
                    let r = if mode == Mode::A {
                        store.search_f64(&queries[qi], &opts).unwrap()
                    } else {
                        let (store, queries) = (Arc::clone(&store), Arc::clone(&queries));
                        tokio::task::spawn_blocking(move || store.search_f64(&queries[qi], &opts))
                            .await
                            .unwrap()
                            .unwrap()
                    };
                    r.hits.into_iter().map(|h| h.id).collect()
                } else {
                    let b = VectorSearchRequest::builder()
                        .query(format!("q{qi}"))
                        .samples(K as u64);
                    let req = if filtered {
                        b.filter(Filter::eq("g", json!((qi % 100) as i64))).build()
                    } else {
                        b.build()
                    };
                    rig.top_n_ids(req)
                        .await
                        .unwrap()
                        .into_iter()
                        .map(|r| r.id)
                        .collect()
                };
                lat.push(s.elapsed().as_secs_f64() * 1e3);
                exact += usize::from(filtered || ids == want[qi]);
            }
            (filtered, lat, exact)
        });
    }
    let (mut lat, mut flat, mut exact, mut n) = (Vec::new(), Vec::new(), 0, 0);
    while let Some(r) = set.join_next().await {
        let (filtered, l, e) = r.unwrap();
        if filtered {
            flat.extend(l);
        } else {
            n += l.len();
            exact += e;
            lat.extend(l);
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    hb.await.unwrap();
    let (a, b) = (stats0, rig.batch_stats());
    let per_scan = if mode == Mode::C && b.scans > a.scans {
        (b.queries - a.queries) as f64 / (b.scans - a.scans) as f64
    } else {
        1.0
    };
    Row {
        qps: n as f64 / secs,
        per_scan,
        p50: pct(&mut lat, 0.5),
        p99: pct(&mut lat, 0.99),
        exact: exact as f64 / n as f64,
        lag_ms: lag_us.load(Ordering::Relaxed) as f64 / 1e3,
        filtered: (!flat.is_empty()).then(|| (pct(&mut flat, 0.5), pct(&mut flat, 0.99))),
    }
}

struct Args {
    prefix: Option<String>,
    store: Option<PathBuf>,
    cores: usize,
    queries: usize,
    repeats: usize,
    seconds: f64,
    sweep: Option<Vec<usize>>,
    slots: Option<Vec<usize>>,
    modes: Vec<Mode>,
    conc: Vec<usize>,
    out: Option<PathBuf>,
    direct: bool,
}

fn list(v: &str) -> Vec<usize> {
    v.split(',')
        .map(|x| x.trim().parse().expect("a list of integers"))
        .collect()
}

fn parse_args() -> Args {
    let mut a = Args {
        prefix: None,
        store: None,
        cores: 4,
        queries: 200,
        repeats: 3,
        seconds: 3.0,
        sweep: None,
        slots: None,
        modes: vec![Mode::A, Mode::B, Mode::C],
        conc: vec![1, 4, 8, 16],
        out: None,
        direct: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--cores" => a.cores = val().parse().expect("--cores N"),
            "--store" => a.store = Some(PathBuf::from(val())),
            "--queries" => a.queries = val().parse().expect("--queries N"),
            "--repeats" => a.repeats = val().parse().expect("--repeats N"),
            "--seconds" => a.seconds = val().parse().expect("--seconds S"),
            "--sweep" => a.sweep = Some(list(&val())),
            "--slots" => a.slots = Some(list(&val())),
            "--conc" => a.conc = list(&val()),
            "--out" => a.out = Some(PathBuf::from(val())),
            "--direct" => a.direct = true,
            "--modes" => {
                a.modes = val()
                    .split(',')
                    .map(|m| match m.trim() {
                        "A" => Mode::A,
                        "B" => Mode::B,
                        "C" => Mode::C,
                        o => panic!("unknown mode {o} (A, B or C)"),
                    })
                    .collect();
            }
            f if f.starts_with("--") => panic!("unknown option {f}"),
            p => a.prefix = Some(p.to_owned()),
        }
    }
    assert!(a.cores >= 1 && a.repeats >= 1 && a.queries >= 1);
    a
}

fn median(v: &mut [f64]) -> f64 {
    pct(v, 0.5)
}

/// The options the adapter builds for an unfiltered `top_n` (cosine store).
fn adapter_opts(threads: ultrafine_vec::Threads) -> SearchOptions {
    SearchOptions {
        k: K,
        threshold_on_raw: true,
        dedup_by_doc_id: true,
        threads,
        ..SearchOptions::default()
    }
}

/// One wave as the coalescer runs it: Q = 1 alone, Q > 1 as one `search_batch_f64`.
fn wave(store: &VerifiedStore, qs: &[Vec<f64>], opts: &SearchOptions) -> Vec<Vec<String>> {
    let ids =
        |hits: Vec<ultrafine_vec::store::StoreSearchHit>| hits.into_iter().map(|h| h.id).collect();
    if qs.len() == 1 {
        vec![ids(store.search_f64(&qs[0], opts).unwrap().hits)]
    } else {
        store
            .search_batch_f64(qs, opts)
            .unwrap()
            .into_iter()
            .map(|r| ids(r.hits))
            .collect()
    }
}

/// `slots` concurrent loops of waves of `q`, each capped at `threads`, for `seconds`:
/// `(queries answered, exact answers, batch latencies ms, wall seconds)`.
/// The store, its queries and the sequential reference answers.
struct Ctx {
    store: Arc<VerifiedStore>,
    queries: Arc<Vec<Vec<f64>>>,
    want: Arc<Vec<Vec<String>>>,
}

async fn waves(
    ctx: &Ctx,
    q: usize,
    slots: usize,
    threads: ultrafine_vec::Threads,
    seconds: f64,
    direct: bool,
) -> (usize, usize, Vec<f64>, f64) {
    let t0 = Instant::now();
    let deadline = t0 + Duration::from_secs_f64(seconds);
    let mut set = tokio::task::JoinSet::new();
    for slot in 0..slots {
        let (store, queries, want) = (
            Arc::clone(&ctx.store),
            Arc::clone(&ctx.queries),
            Arc::clone(&ctx.want),
        );
        set.spawn(async move {
            let (mut n, mut exact, mut lat) = (0usize, 0usize, Vec::new());
            let mut next = slot * q * 7;
            // At least 10 waves per slot, so short time budgets still give a p99.
            while Instant::now() < deadline || lat.len() < 10 {
                let idx: Vec<usize> = (0..q).map(|i| (next + i) % queries.len()).collect();
                next += q;
                let qs: Vec<Vec<f64>> = idx.iter().map(|&i| queries[i].clone()).collect();
                let (st, opts) = (Arc::clone(&store), adapter_opts(threads));
                let s = Instant::now();
                // `direct`: diagnostic only, the wave runs on the Tokio worker (no hand-off).
                let got = if direct {
                    wave(&st, &qs, &opts)
                } else {
                    tokio::task::spawn_blocking(move || wave(&st, &qs, &opts))
                        .await
                        .unwrap()
                };
                lat.push(s.elapsed().as_secs_f64() * 1e3);
                n += q;
                exact += idx
                    .iter()
                    .zip(&got)
                    .filter(|(&i, g)| **g == want[i])
                    .count();
            }
            (n, exact, lat)
        });
    }
    let (mut n, mut exact, mut lat) = (0, 0, Vec::new());
    while let Some(r) = set.join_next().await {
        let (a, b, l) = r.unwrap();
        n += a;
        exact += b;
        lat.extend(l);
    }
    (n, exact, lat, t0.elapsed().as_secs_f64())
}

/// Median over repeats of each named metric; QPS also keeps its min and max.
fn summarize(runs: &[Value]) -> Value {
    let mut out = runs[0].clone();
    for key in [
        "qps",
        "p50_ms",
        "p99_ms",
        "ms_per_query",
        "pass1_gb_s",
        "exset",
    ] {
        let mut v: Vec<f64> = runs.iter().filter_map(|r| r[key].as_f64()).collect();
        if v.is_empty() {
            continue;
        }
        out[key] = json!(median(&mut v));
        if key == "qps" {
            out["qps_min"] = json!(v[0]);
            out["qps_max"] = json!(v[v.len() - 1]);
        }
    }
    out["repeats"] = json!(runs.len());
    out
}

fn main() {
    let args = parse_args();
    let cores = args.cores;
    let budget = ThreadBudget::new(NonZeroUsize::new(cores)).unwrap();
    let (store, queries, label) = if let Some(dir) = &args.store {
        let store =
            VerifiedStore::load(dir.join("store"), true, false).expect("open --store DIR/store");
        let q = rows(read_f32(dir.join("queries.f32").to_str().unwrap()).expect("DIR/queries.f32"));
        (store, q, dir.display().to_string())
    } else {
        let (docs, q, label) = corpus(args.prefix.as_deref());
        let store =
            VerifiedStore::new("bench", Some(DIM), Metric::Cosine, None, false, false).unwrap();
        let recs = docs
            .into_iter()
            .enumerate()
            // Records as `insert_documents` writes them: `<doc>#<chunk>` with a doc id, so the
            // adapter's `dedup_by_doc_id` does real work (4×k fetch, as in production).
            .map(|(i, v)| UpsertRecordF64 {
                id: Some(format!("d{i:06}#0")),
                doc_id: Some(format!("d{i:06}")),
                vector: v,
                payload: json!({"g": (i % 100) as i64}),
                sparse: None,
            })
            .collect();
        store.upsert_f64(recs).unwrap();
        (store, q, label)
    };
    let store = Arc::new(store.with_threads(budget));
    let queries: Vec<Vec<f64>> = queries.into_iter().take(args.queries).collect();
    let n = store.stats().count;
    let table_bytes = store.stats().quantized_ram_bytes as f64;
    let table_mb = table_bytes / 1e6;
    let visible = std::thread::available_parallelism().map_or(0, NonZeroUsize::get);
    if cfg!(target_os = "linux") && visible > cores {
        eprintln!("warning: {visible} CPUs visible for --cores {cores}: run under bench/run_pinned.py --cores {cores}");
    }

    // The sequential reference every row is checked against.
    let want: Vec<Vec<String>> = queries
        .iter()
        .map(|q| wave(&store, std::slice::from_ref(q), &adapter_opts(INLINE)).remove(0))
        .collect();
    let map = queries
        .iter()
        .enumerate()
        .map(|(i, q)| (format!("q{i}"), q.clone()))
        .collect();
    let model: DynModel<EmbeddingOp> = Model::new(
        Local::<EmbeddingOp>::new("q"),
        QueryTransport(Arc::new(map)),
    )
    .erase();
    let rig = UltrafineVectorStore::new(Arc::clone(&store), model);
    let (queries, want) = (Arc::new(queries), Arc::new(want));
    let ctx = Ctx {
        store: Arc::clone(&store),
        queries: Arc::clone(&queries),
        want: Arc::clone(&want),
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(cores)
        .enable_all()
        .build()
        .unwrap();
    let mut report = json!({
        "label": label,
        "n": n,
        "k": K,
        "cores": cores,
        "visible_cpus": visible,
        "arch": std::env::consts::ARCH,
        "table_bytes": table_bytes,
        "queries": queries.len(),
        "repeats": args.repeats,
    });
    println!("### Rig path: {label}, n={n}, k={K}, {cores} Tokio workers, store pool {cores}, code table {table_mb:.0} MB, {} runs per row (medians)\n", args.repeats);
    rt.block_on(async {
        // Warm the pool, the page cache and the code paths.
        waves(&ctx, 8, 1, None, 0.0, false).await;

        if let Some(sizes) = &args.sweep {
            println!("| Q | batch p50 ms | batch p99 ms | ms / query | QPS | Pass-1 GB/s | ExSet@10 |");
            println!("|---:|---:|---:|---:|---:|---:|---:|");
            let mut rows_out = Vec::new();
            for &q in sizes {
                let runs: Vec<Value> = {
                    let mut runs = Vec::new();
                    for _ in 0..args.repeats {
                        let (done, exact, mut lat, secs) =
                            waves(&ctx, q, 1, None, args.seconds, args.direct).await;
                        let p50 = pct(&mut lat, 0.5);
                        runs.push(json!({
                            "q": q,
                            "batches": lat.len(),
                            "p50_ms": p50,
                            "p99_ms": pct(&mut lat, 0.99),
                            "ms_per_query": p50 / q as f64,
                            "qps": done as f64 / secs,
                            "pass1_gb_s": table_bytes / (p50 / 1e3) / 1e9,
                            "exset": exact as f64 / done as f64,
                        }));
                    }
                    runs
                };
                let r = summarize(&runs);
                println!(
                    "| {q} | {:.3} | {:.3} | {:.3} | {:.0} | {:.1} | {:.1}% |",
                    r["p50_ms"].as_f64().unwrap(),
                    r["p99_ms"].as_f64().unwrap(),
                    r["ms_per_query"].as_f64().unwrap(),
                    r["qps"].as_f64().unwrap(),
                    r["pass1_gb_s"].as_f64().unwrap(),
                    r["exset"].as_f64().unwrap() * 100.0
                );
                rows_out.push(r);
            }
            report["sweep"] = json!(rows_out);
        }

        if let Some(slots) = &args.slots {
            println!("\n| slots | threads / slot | QPS | batch p50 ms | batch p99 ms | ExSet@10 |");
            println!("|---:|---:|---:|---:|---:|---:|");
            let mut rows_out = Vec::new();
            for &s in slots {
                assert!(s >= 1 && cores.is_multiple_of(s), "--slots {s} must divide --cores {cores}");
                let per = cores / s;
                let threads = if s == 1 { None } else { NonZeroUsize::new(per) };
                let mut runs = Vec::new();
                for _ in 0..args.repeats {
                    let (done, exact, mut lat, secs) =
                        waves(&ctx, MAX_WAVE, s, threads, args.seconds, args.direct).await;
                    runs.push(json!({
                        "slots": s,
                        "threads_per_slot": per,
                        "qps": done as f64 / secs,
                        "p50_ms": pct(&mut lat, 0.5),
                        "p99_ms": pct(&mut lat, 0.99),
                        "exset": exact as f64 / done as f64,
                    }));
                }
                let r = summarize(&runs);
                println!(
                    "| {s} | {per} | {:.0} | {:.3} | {:.3} | {:.1}% |",
                    r["qps"].as_f64().unwrap(),
                    r["p50_ms"].as_f64().unwrap(),
                    r["p99_ms"].as_f64().unwrap(),
                    r["exset"].as_f64().unwrap() * 100.0
                );
                rows_out.push(r);
            }
            report["slots"] = json!(rows_out);
        }

        if args.sweep.is_none() && args.slots.is_none() {
            println!("| mode | C | QPS | p50 ms | p99 ms | ExSet@10 | heartbeat max lag ms | queries / scan | MB scanned / query |");
            println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
            let mut rows_out = Vec::new();
            for &mode in &args.modes {
                let name = match mode {
                    Mode::A => "A sync on Tokio",
                    Mode::B => "B offloaded 1T",
                    Mode::C => "C coalesced",
                };
                for &conc in &args.conc {
                    let mut runs = Vec::new();
                    for _ in 0..args.repeats {
                        let r = run(mode, conc, false, &store, &rig, &queries, &want).await;
                        runs.push(json!({
                            "mode": name, "c": conc, "qps": r.qps, "p50_ms": r.p50, "p99_ms": r.p99,
                            "exset": r.exact, "lag_ms": r.lag_ms, "per_scan": r.per_scan,
                        }));
                    }
                    let r = summarize(&runs);
                    let per_scan = r["per_scan"].as_f64().unwrap();
                    println!(
                        "| {name} | {conc} | {:.0} | {:.3} | {:.3} | {:.1}% | {:.2} | {per_scan:.2} | {:.1} |",
                        r["qps"].as_f64().unwrap(),
                        r["p50_ms"].as_f64().unwrap(),
                        r["p99_ms"].as_f64().unwrap(),
                        r["exset"].as_f64().unwrap() * 100.0,
                        r["lag_ms"].as_f64().unwrap(),
                        table_mb / per_scan
                    );
                    rows_out.push(r);
                }
            }
            report["modes"] = json!(rows_out);
            println!("\nMixed: C=16 unfiltered plus 4 tasks of 1%-filtered queries (bypass the batcher)\n");
            println!("| mode | unfiltered QPS | unfiltered p99 ms | filtered p50 ms | filtered p99 ms |");
            println!("|---|---:|---:|---:|---:|");
            let mut mixed = Vec::new();
            for (mode, name) in [(Mode::B, "B offloaded 1T"), (Mode::C, "C coalesced")] {
                if !args.modes.contains(&mode) {
                    continue;
                }
                let r = run(mode, 16, true, &store, &rig, &queries, &want).await;
                let (f50, f99) = r.filtered.unwrap();
                println!("| {name} | {:.0} | {:.3} | {f50:.3} | {f99:.3} |", r.qps, r.p99);
                mixed.push(json!({"mode": name, "qps": r.qps, "p99_ms": r.p99, "filtered_p50_ms": f50, "filtered_p99_ms": f99}));
            }
            report["mixed"] = json!(mixed);
        }
    });
    if let Some(out) = &args.out {
        std::fs::write(out, serde_json::to_string_pretty(&report).unwrap()).expect("write --out");
        println!("\n[saved] {}", out.display());
    }
}
