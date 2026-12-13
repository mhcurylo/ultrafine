//! D-050 kill test: concurrent Rig `top_n` on one shared store, three ways.
//!
//! - **A** (the old adapter): `search_f64` called straight from the async task, whole pool.
//! - **B** (offloaded, unbatched): `spawn_blocking`, each query on one thread.
//! - **C** (offloaded + coalescer): concurrent unfiltered queries share `search_batch` scans.
//!
//! Each runs `C ∈ {1, 4, 8, 16}` Tokio tasks in a closed loop on a 4-worker runtime over a
//! store with a 4-thread budget. Reported: QPS, p50 / p99 latency, ExSet@10 against a
//! sequential reference, the worst lag of a 1 ms Tokio heartbeat (a blocked worker shows up
//! there), and queries per scan: every scan streams the whole quantized table, so a query costs
//! `table / (queries per scan)` bytes. That counts bytes scanned, not DRAM traffic: concurrent
//! unbatched scans of one table partly share cache lines. A last row mixes 1%-filtered queries into the C=16 storm: they bypass the batcher.
//! Kill the coalescer if C ≥ 4 is not ≥ 1.5× B, or C = 1 regresses.
//!
//! ```text
//! # arXiv 100k (else a seeded 100k x 768 clustered corpus):
//! .venv-test/bin/python -c "import numpy as np; z=np.load('bench/cache/arxiv768_100k.npz'); \
//!   z['D_fp32'].tofile('bench/cache/arxiv768_100k_docs.f32'); z['Q_fp32'].tofile('bench/cache/arxiv768_100k_queries.f32')"
//! cargo build --release -p rig-ultrafine --example bench_rig_concurrent
//! bench/.venv/bin/python bench/run_pinned.py --cores 4 -- \
//!   target/release/examples/bench_rig_concurrent bench/cache/arxiv768_100k
//! ```

use std::collections::HashMap;
use std::num::NonZeroUsize;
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
use serde_json::json;
use ultrafine_vec::store::{Metric, SearchOptions, UpsertRecordF64, VerifiedStore};
use ultrafine_vec::{FilterExpr, ThreadBudget, INLINE};

const DIM: usize = 768;
const K: usize = 10;
const THREADS: usize = 4;
const PER_CONFIG: usize = 640;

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
fn corpus() -> (Vec<Vec<f64>>, Vec<Vec<f64>>, String) {
    let chunk = |v: Vec<f64>| {
        v.as_chunks::<DIM>()
            .0
            .iter()
            .map(|c| c.to_vec())
            .collect::<Vec<_>>()
    };
    if let Some(prefix) = std::env::args().nth(1) {
        let d = read_f32(&format!("{prefix}_docs.f32")).expect("docs .f32");
        let q = read_f32(&format!("{prefix}_queries.f32")).expect("queries .f32");
        return (chunk(d), chunk(q), prefix);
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

fn main() {
    let (docs, queries, label) = corpus();
    let budget = ThreadBudget::new(NonZeroUsize::new(THREADS)).unwrap();
    let store = Arc::new(
        VerifiedStore::new("bench", Some(DIM), Metric::Cosine, None, false, false)
            .unwrap()
            .with_threads(budget),
    );
    let n = docs.len();
    let recs = docs
        .into_iter()
        .enumerate()
        .map(|(i, v)| UpsertRecordF64 {
            id: Some(format!("d{i:06}")),
            doc_id: None,
            vector: v,
            payload: json!({"g": (i % 100) as i64}),
            sparse: None,
        })
        .collect();
    store.upsert_f64(recs).unwrap();
    let table_mb = store.stats().quantized_ram_bytes as f64 / 1e6;
    let opts = SearchOptions {
        k: K,
        threshold_on_raw: true,
        dedup_by_doc_id: true,
        threads: INLINE,
        ..SearchOptions::default()
    };
    let want: Vec<Vec<String>> = queries
        .iter()
        .map(|q| {
            let r = store.search_f64(q, &opts).unwrap();
            r.hits.into_iter().map(|h| h.id).collect()
        })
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

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(THREADS)
        .enable_all()
        .build()
        .unwrap();
    println!("### Rig concurrent top_n: {label}, n={n}, k={K}, {THREADS} Tokio workers, store pool {THREADS}, {PER_CONFIG} queries per row\n");
    println!("Code table {table_mb:.0} MB, read once per scan.\n");
    println!("| mode | C | QPS | p50 ms | p99 ms | ExSet@10 | heartbeat max lag ms | queries / scan | MB scanned / query |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    rt.block_on(async {
        // Warm the pool, the page cache and the code paths.
        run(Mode::C, 4, false, &store, &rig, &queries, &want).await;
        for (mode, name) in [
            (Mode::A, "A sync on Tokio"),
            (Mode::B, "B offloaded 1T"),
            (Mode::C, "C coalesced"),
        ] {
            for conc in [1, 4, 8, 16] {
                let r = run(mode, conc, false, &store, &rig, &queries, &want).await;
                let mb = table_mb / r.per_scan;
                println!(
                    "| {name} | {conc} | {:.0} | {:.3} | {:.3} | {:.1}% | {:.2} | {:.2} | {mb:.1} |",
                    r.qps, r.p50, r.p99, r.exact * 100.0, r.lag_ms, r.per_scan
                );
            }
        }
        println!("\nMixed: C=16 unfiltered plus 4 tasks of 1%-filtered queries (bypass the batcher)\n");
        println!("| mode | unfiltered QPS | unfiltered p99 ms | filtered p50 ms | filtered p99 ms |");
        println!("|---|---:|---:|---:|---:|");
        for (mode, name) in [(Mode::B, "B offloaded 1T"), (Mode::C, "C coalesced")] {
            let r = run(mode, 16, true, &store, &rig, &queries, &want).await;
            let (f50, f99) = r.filtered.unwrap();
            println!("| {name} | {:.0} | {:.3} | {f50:.3} | {f99:.3} |", r.qps, r.p99);
        }
    });
}
