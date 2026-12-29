//! Concurrent Rig `top_n` on one shared store, plus the cloud-run sweeps.
//!
//! Every timing goes through the path `rig-ultrafine` uses in production: a Tokio runtime,
//! store work in `spawn_blocking`, the adapter's `SearchOptions`, one store with one thread budget.
//!
//! **Modes table** (default): `C ∈ {1, 4, 8, 16}` Tokio tasks in a closed loop, three ways:
//! - **A** (no offload): `search` called straight from the async task, whole pool.
//! - **B** (offloaded, unbatched): `spawn_blocking`, each query on one thread.
//! - **C** (offloaded + coalescer): concurrent unfiltered queries share `search_batch` scans.
//!
//! Reported: QPS, p50 / p99 latency, ExSet@10 against a sequential reference, the worst lag of a
//! 1 ms Tokio heartbeat (a blocked worker shows up there), and queries per scan: every scan
//! streams the whole quantized table, so a query costs `table / (queries per scan)` bytes. A last
//! row mixes 1%-filtered queries into the C=16 storm: they bypass the batcher.
//!
//! **`--sweep 1,2,8`**: one caller, one batch of Q queries at a time, exactly as the coalescer runs
//! a wave (Q = 1: `search`; Q > 1: `search_batch`) on the whole budget. Batch p50 / p99,
//! ms per query, QPS, and table bytes / batch p50 (the Pass-1 bandwidth the batch achieved).
//!
//! **`--slots 1,2,4`**: several drain slots, emulated without adapter changes: `s` concurrent `spawn_blocking`
//! loops, each running batches of 8 with `SearchOptions.threads = cores / s` on the one store
//! pool, as drain slots inside the adapter would. Aggregate QPS and batch p50 / p99.
//!
//! **`--load 0.5,0.8,0.95`** / **`--rate 100,300`**: open loop through the real adapter
//! (`top_n_ids`, the coalescer forms the waves). Requests are due at fixed intervals, request `i`
//! at `t0 + i / R`, no randomness; each latency is counted from when the request was *due*, so a
//! server (or sender) that falls behind pays for every request it delays (no coordinated
//! omission). `--load` is a fraction of capacity = the QPS of back-to-back waves of 8 on the whole
//! budget, measured first. Per point: offered and achieved QPS, p50 / p99 / p99.9 / max latency,
//! and the sender's lag p99 / max (how late it sent; a row whose p99 exceeds 0.25 ms is marked
//! `sender late: rerun`: the machine stalled, so the tail is not the engine's).
//! At least 1,000 requests per point (`--seconds` is stretched for low rates). With `--slots`,
//! the same rates are also served by emulated drain slots (under live load): one shared
//! queue, `s` drain loops each taking up to 8 waiting requests as one wave on `cores / s`
//! threads; the `1 slot` row checks the emulation against the real adapter row.
//! **`--auto-slots MAX`** adds a load-adaptive server to the open loop: the 1-slot coalescer at
//! light load, opening up to `MAX` slots only while full waves queue up (see `AutoServer`).
//!
//! Options: `--cores N` (store budget and Tokio workers; default 4; pin with `run_pinned.py`),
//! `--store DIR` (open `DIR/store` mmap-backed with queries from `DIR/queries.f32`, as written by
//! `bench/cloud/prepare.py`), `--queries N` (default 200), `--repeats N` (default 3, medians
//! reported), `--seconds S` (per sweep / slot point, default 3), `--modes B,C`, `--conc 1,4,8,16`,
//! `--out FILE` (JSON), `--direct` (diagnostic: run sweep / slot waves on the Tokio worker,
//! without `spawn_blocking`, to isolate the hand-off cost), `--perf-ctl CTL,ACK` (`--sweep` under
//! `perf -D -1 --control fifo:CTL,ACK`: count the sweep alone, not the store load and the reference
//! answers). A bare first argument `PREFIX` reads `PREFIX_{docs,queries}.f32` into an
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
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use futures::stream;
use rig_core::driver::{DynModel, Exchange, Local, Model, Opened, Opening, Step, Transport};
use rig_core::embeddings::{Embedding, EmbeddingResponse};
use rig_core::operation::Embedding as EmbeddingOp;
use rig_core::vector_store::VectorStoreIndex;
use rig_core::vector_store::request::{Filter, SearchFilter, VectorSearchRequest};
use rig_ultrafine::UltrafineVectorStore;
use serde_json::{Value, json};
use ultrafine_vec::Durability;
use ultrafine_vec::{FilterExpr, INLINE, ThreadBudget};
use ultrafine_vec::{Metric, RecordId, SearchOptions, UpsertRecord, VerifiedStore, payload};

const DIM: usize = 768;
const K: usize = 10;
const PER_CONFIG: usize = 640;
/// Open loop: a row whose sender p99 lag exceeds this is flagged as a machine stall.
const SENDER_LATE_MS: f64 = 0.25;
/// `--hold-frac F`: the emulated drains' coalescing wait, as a fraction of the last scan. The
/// adapter waits 0; a nonzero value emulates a coalescing wait.
static HOLD_FRAC: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
/// `--sender-cpu N` (Linux): pin the open-loop sender to a CPU outside the server's set, so it
/// never waits behind a scan.
static SENDER_CPU: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

fn hold(scan: Duration) -> Duration {
    scan.mul_f64(*HOLD_FRAC.get().unwrap_or(&0.0))
}

#[cfg(target_os = "linux")]
fn pin_sender() {
    if let Some(&cpu) = SENDER_CPU.get() {
        assert!(
            cpu < libc::CPU_SETSIZE as usize,
            "--sender-cpu {cpu} exceeds CPU_SETSIZE ({})",
            libc::CPU_SETSIZE
        );
        // SAFETY: a zeroed cpu_set_t is valid, `cpu < CPU_SETSIZE`, and pid 0 is the calling
        // thread.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(cpu, &mut set);
            let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            assert_eq!(rc, 0, "--sender-cpu {cpu}: sched_setaffinity failed");
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn pin_sender() {}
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

#[allow(clippy::too_many_arguments)]
async fn run(
    mode: Mode,
    conc: usize,
    with_filtered: bool,
    store: &Arc<VerifiedStore>,
    rig: &UltrafineVectorStore,
    queries: &Arc<Vec<Vec<f64>>>,
    want: &Arc<Vec<Vec<String>>>,
    want_doc: &Arc<Vec<Vec<String>>>,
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
        // The adapter answers with doc ids; direct store calls with record ids.
        let (rig, store, queries, want) = (
            rig.clone(),
            Arc::clone(store),
            Arc::clone(queries),
            Arc::clone(if mode == Mode::C { want_doc } else { want }),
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
                    let opts = SearchOptions::default()
                        .with_k(K)
                        .with_threshold_on_raw(true)
                        .with_dedup_by_doc_id(true)
                        .with_filter(
                            filtered.then(|| FilterExpr::eq("g", json!((qi % 100) as i64))),
                        )
                        .with_threads(if mode == Mode::B { INLINE } else { None });
                    let r = if mode == Mode::A {
                        store.search(&queries[qi], &opts).unwrap()
                    } else {
                        let (store, queries) = (Arc::clone(&store), Arc::clone(&queries));
                        tokio::task::spawn_blocking(move || store.search(&queries[qi], &opts))
                            .await
                            .unwrap()
                            .unwrap()
                    };
                    r.hits.into_iter().map(|h| h.id.to_string()).collect()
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
    perf_ctl: Option<PerfCtl>,
    load: Option<Vec<f64>>,
    rate: Option<Vec<f64>>,
    auto_slots: Option<usize>,
}

fn list(v: &str) -> Vec<usize> {
    v.split(',')
        .map(|x| x.trim().parse().expect("a list of integers"))
        .collect()
}

fn flist(v: &str) -> Vec<f64> {
    v.split(',')
        .map(|x| x.trim().parse().expect("a list of numbers"))
        .collect()
}

/// One open-loop request in flight: `(latency ms from its due time, exact, completion instant)`.
type Done = tokio::task::JoinHandle<(f64, bool, Instant)>;
/// Starts query `qi`, due at the given instant, on the runtime.
type Submit = Arc<dyn Fn(usize, Instant) -> Done + Send + Sync>;

/// The adapter as the server: `top_n_ids` (its coalescer forms the waves), checked against the
/// doc-level reference.
fn submit_adapter(rig: &UltrafineVectorStore, want_doc: &Arc<Vec<Vec<String>>>) -> Submit {
    let (rig, want) = (rig.clone(), Arc::clone(want_doc));
    let handle = tokio::runtime::Handle::current();
    Arc::new(move |qi, due| {
        let (rig, want) = (rig.clone(), Arc::clone(&want));
        handle.spawn(async move {
            let req = VectorSearchRequest::builder()
                .query(format!("q{qi}"))
                .samples(K as u64)
                .build();
            let ids: Vec<String> = rig
                .top_n_ids(req)
                .await
                .unwrap()
                .into_iter()
                .map(|r| r.id)
                .collect();
            let done = Instant::now();
            (
                done.duration_since(due).as_secs_f64() * 1e3,
                ids == want[qi],
                done,
            )
        })
    })
}

/// Drain slots emulated under live load, mirroring the adapter's drain (`coalesce.rs`) per slot:
/// one shared queue, `slots` drain threads; each waits briefly (at most a quarter of its last
/// scan) for as many requests as its last wave had, takes up to `MAX_WAVE`, and runs them as
/// one wave with the adapter's options and a `threads` cap. With `slots = 1` and no cap it is
/// the adapter's coalescer, which the `1 slot` row checks against the `adapter` row.
struct SlotServer {
    shared: Arc<SlotQueue>,
    drains: Vec<std::thread::JoinHandle<()>>,
}

/// A queued request: query index and where its answer goes.
type Pending = (usize, tokio::sync::oneshot::Sender<Vec<String>>);

struct SlotQueue {
    q: std::sync::Mutex<(std::collections::VecDeque<Pending>, bool)>,
    arrived: std::sync::Condvar,
}

impl SlotServer {
    fn start(ctx: &Ctx, slots: usize, threads: ultrafine_vec::Threads) -> Self {
        let shared = Arc::new(SlotQueue {
            q: std::sync::Mutex::new((std::collections::VecDeque::new(), false)),
            arrived: std::sync::Condvar::new(),
        });
        let drains = (0..slots)
            .map(|_| {
                let shared = Arc::clone(&shared);
                let (store, queries) = (Arc::clone(&ctx.store), Arc::clone(&ctx.queries));
                std::thread::spawn(move || {
                    let mut last: Option<(usize, Duration)> = None;
                    loop {
                        let group: Vec<Pending> = {
                            let mut g = shared.q.lock().unwrap();
                            if let Some((w, scan)) = last
                                && g.0.len() < w
                            {
                                g = shared
                                    .arrived
                                    .wait_timeout_while(g, hold(scan), |g| g.0.len() < w && !g.1)
                                    .unwrap()
                                    .0;
                            }
                            g = shared
                                .arrived
                                .wait_while(g, |g| g.0.is_empty() && !g.1)
                                .unwrap();
                            if g.0.is_empty() {
                                return; // closed and drained
                            }
                            let n = g.0.len().min(MAX_WAVE);
                            g.0.drain(..n).collect()
                        };
                        let qs: Vec<Vec<f64>> =
                            group.iter().map(|(qi, _)| queries[*qi].clone()).collect();
                        let t0 = Instant::now();
                        let got = wave(&store, &qs, &adapter_opts(threads));
                        last = Some((group.len(), t0.elapsed()));
                        for ((_, tx), ids) in group.into_iter().zip(got) {
                            let _ = tx.send(ids);
                        }
                    }
                })
            })
            .collect();
        Self { shared, drains }
    }

    fn submit(&self, want: &Arc<Vec<Vec<String>>>) -> Submit {
        let (shared, want) = (Arc::clone(&self.shared), Arc::clone(want));
        let handle = tokio::runtime::Handle::current();
        Arc::new(move |qi, due| {
            let (tx, rx) = tokio::sync::oneshot::channel();
            shared.q.lock().unwrap().0.push_back((qi, tx));
            shared.arrived.notify_one();
            let want = Arc::clone(&want);
            handle.spawn(async move {
                let ids = rx.await.unwrap();
                let done = Instant::now();
                (
                    done.duration_since(due).as_secs_f64() * 1e3,
                    ids == want[qi],
                    done,
                )
            })
        })
    }

    fn stop(self) {
        self.shared.q.lock().unwrap().1 = true;
        self.shared.arrived.notify_all();
        for d in self.drains {
            d.join().unwrap();
        }
    }
}

/// Load-adaptive slots (under overload only): one shared queue, up to `max` drain threads
/// that open slots under backlog and close them when it clears. No timers: the queue depth
/// decides. A drain may start a wave when
/// - no other drain is scanning or holding the coalescing wait: it is the *base* drain, exactly
///   the adapter's coalescer (including its wait of up to a quarter scan for as many requests as
///   its last wave had);
/// - it just finished a wave and a full wave (8) is still queued: its slot stays open;
/// - it was parked and `8 × (running + 1)` are queued: a new slot opens only when every slot,
///   the new one included, gets a full wave, so bytes per query stay at 1/8.
///
/// Opening at `8·(d+1)` queued and closing below 8 leaves a gap, so the slot count does not
/// flap. A wave runs on the whole budget when it is the only one, else on `cores / d` threads
/// for the `d` waves running when it starts (all on the one pool, so mixed caps share threads).
/// At light load this is the 1-slot server; the `slots_mean` / `slots_max` columns show how
/// often it opened more.
struct AutoServer {
    shared: Arc<AutoQueue>,
    drains: Vec<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct AutoState {
    pending: std::collections::VecDeque<Pending>,
    closed: bool,
    /// Waves scanning now.
    running: usize,
    /// A base drain is in its coalescing wait (it holds the base role).
    base_waiting: bool,
    waves: u64,
    /// Sum over waves of the waves running when each started (itself included).
    slot_sum: u64,
    slot_max: usize,
}

#[derive(Default)]
struct AutoQueue {
    q: std::sync::Mutex<AutoState>,
    cv: std::sync::Condvar,
}

impl AutoServer {
    fn start(ctx: &Ctx, max: usize, cores: usize) -> Self {
        let shared = Arc::new(AutoQueue::default());
        let drains = (0..max)
            .map(|_| {
                let shared = Arc::clone(&shared);
                let (store, queries) = (Arc::clone(&ctx.store), Arc::clone(&ctx.queries));
                std::thread::spawn(move || {
                    // The last wave's size and scan time, if this drain has just run one.
                    let mut last: Option<(usize, Duration)> = None;
                    loop {
                        let (group, slots) = {
                            let mut g = shared.q.lock().unwrap();
                            if let Some((w, scan)) = last
                                && g.running == 0
                                && !g.base_waiting
                                && g.pending.len() < w
                            {
                                g.base_waiting = true;
                                g = shared
                                    .cv
                                    .wait_timeout_while(g, hold(scan), |g| {
                                        g.pending.len() < w && !g.closed
                                    })
                                    .unwrap()
                                    .0;
                                g.base_waiting = false;
                            }
                            let mut keep_slot = last.is_some();
                            g = shared
                                .cv
                                .wait_while(g, |g| {
                                    let l = g.pending.len();
                                    let base = g.running == 0 && !g.base_waiting;
                                    let need = if keep_slot { 1 } else { g.running + 1 };
                                    let go = l > 0 && (base || l >= MAX_WAVE * need);
                                    // Parked: next time it needs the grow threshold.
                                    keep_slot &= go;
                                    !go && !g.closed
                                })
                                .unwrap();
                            if g.pending.is_empty() {
                                return; // closed and drained
                            }
                            let n = g.pending.len().min(MAX_WAVE);
                            g.running += 1;
                            let slots = g.running;
                            g.waves += 1;
                            g.slot_sum += slots as u64;
                            g.slot_max = g.slot_max.max(slots);
                            (g.pending.drain(..n).collect::<Vec<Pending>>(), slots)
                        };
                        let threads = if slots == 1 {
                            None
                        } else {
                            NonZeroUsize::new((cores / slots).max(1))
                        };
                        let qs: Vec<Vec<f64>> =
                            group.iter().map(|(qi, _)| queries[*qi].clone()).collect();
                        let t0 = Instant::now();
                        let got = wave(&store, &qs, &adapter_opts(threads));
                        last = Some((group.len(), t0.elapsed()));
                        shared.q.lock().unwrap().running -= 1;
                        shared.cv.notify_all();
                        for ((_, tx), ids) in group.into_iter().zip(got) {
                            let _ = tx.send(ids);
                        }
                    }
                })
            })
            .collect();
        Self { shared, drains }
    }

    fn submit(&self, want: &Arc<Vec<Vec<String>>>) -> Submit {
        let (shared, want) = (Arc::clone(&self.shared), Arc::clone(want));
        let handle = tokio::runtime::Handle::current();
        Arc::new(move |qi, due| {
            let (tx, rx) = tokio::sync::oneshot::channel();
            shared.q.lock().unwrap().pending.push_back((qi, tx));
            // Every parked drain re-checks the grow threshold.
            shared.cv.notify_all();
            let want = Arc::clone(&want);
            handle.spawn(async move {
                let ids = rx.await.unwrap();
                let done = Instant::now();
                (
                    done.duration_since(due).as_secs_f64() * 1e3,
                    ids == want[qi],
                    done,
                )
            })
        })
    }

    /// Stop the drains; `(mean, max)` waves running when a wave started.
    fn stop(self) -> (f64, usize) {
        self.shared.q.lock().unwrap().closed = true;
        self.shared.cv.notify_all();
        for d in self.drains {
            d.join().unwrap();
        }
        let g = self.shared.q.lock().unwrap();
        (g.slot_sum as f64 / g.waves.max(1) as f64, g.slot_max)
    }
}

/// An open-loop server, by kind.
enum Server {
    Adapter,
    Slots(usize, ultrafine_vec::Threads),
    Auto(usize),
}

/// A started emulated server, stopped after its point.
enum Running {
    None,
    Slots(SlotServer),
    Auto(AutoServer),
}

/// One open-loop point at `rate` requests / s, constant spacing, served by `submit`.
/// A dedicated OS thread sends: it sleeps in slices of at most 500 µs to ~60 µs before each due
/// time, then spins (at most ~15% of one core at 2,500 QPS, inside the pinned set), and starts
/// the request on the runtime (Tokio's own timer ticks at 1 ms, which would bunch arrivals).
/// `(answered, exact, latencies ms from the due time, wall seconds, send lag p99 / max ms)`.
async fn open_loop(
    submit: Submit,
    nq: usize,
    rate: f64,
    seconds: f64,
) -> (usize, usize, Vec<f64>, f64, (f64, f64)) {
    let total = ((rate * seconds).ceil() as usize).max(1000);
    let gap = Duration::from_secs_f64(1.0 / rate);
    let t0 = Instant::now() + Duration::from_millis(5);
    let sender = std::thread::spawn(move || {
        pin_sender();
        let mut tasks = Vec::with_capacity(total);
        let mut send_lag = Vec::with_capacity(total);
        for i in 0..total {
            let due = t0 + gap.mul_f64(i as f64);
            // Short sleeps: macOS lets a sleep overrun in proportion to its length (~20%).
            loop {
                let left = due.saturating_duration_since(Instant::now());
                if left <= Duration::from_micros(60) {
                    break;
                }
                std::thread::sleep(
                    (left - Duration::from_micros(60)).min(Duration::from_micros(500)),
                );
            }
            while Instant::now() < due {
                std::hint::spin_loop();
            }
            send_lag.push(Instant::now().saturating_duration_since(due).as_secs_f64() * 1e3);
            tasks.push(submit(i % nq, due));
        }
        (tasks, send_lag)
    });
    let (tasks, mut send_lag) = tokio::task::spawn_blocking(move || sender.join().unwrap())
        .await
        .unwrap();
    let (mut lat, mut exact, mut last) = (Vec::with_capacity(total), 0, t0);
    for t in tasks {
        let (l, ok, done) = t.await.unwrap();
        lat.push(l);
        exact += usize::from(ok);
        last = last.max(done);
    }
    let secs = last.duration_since(t0).as_secs_f64();
    let lag = (pct(&mut send_lag, 0.99), pct(&mut send_lag, 1.0));
    (total, exact, lat, secs, lag)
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
        perf_ctl: None,
        load: None,
        rate: None,
        auto_slots: None,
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
            "--perf-ctl" => a.perf_ctl = Some(PerfCtl::open(&val())),
            "--load" => a.load = Some(flist(&val())),
            "--rate" => a.rate = Some(flist(&val())),
            "--hold-frac" => HOLD_FRAC
                .set(val().parse().expect("--hold-frac F"))
                .unwrap(),
            "--sender-cpu" => SENDER_CPU
                .set(val().parse().expect("--sender-cpu N"))
                .unwrap(),
            "--auto-slots" => a.auto_slots = Some(val().parse().expect("--auto-slots MAX")),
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
    SearchOptions::default()
        .with_k(K)
        .with_threshold_on_raw(true)
        .with_dedup_by_doc_id(true)
        .with_threads(threads)
}

/// One wave as the coalescer runs it: Q = 1 alone, Q > 1 as one `search_batch`.
fn wave(store: &VerifiedStore, qs: &[Vec<f64>], opts: &SearchOptions) -> Vec<Vec<String>> {
    let ids = |hits: Vec<ultrafine_vec::StoreSearchHit>| {
        hits.into_iter().map(|h| h.id.to_string()).collect()
    };
    if qs.len() == 1 {
        vec![ids(store.search(&qs[0], opts).unwrap().hits)]
    } else {
        store
            .search_batch(&qs.concat(), qs[0].len(), opts)
            .unwrap()
            .into_iter()
            .map(|r| ids(r.hits))
            .collect()
    }
}

/// The fifos of a `perf --control fifo:CTL,ACK`.
struct PerfCtl {
    ctl: std::fs::File,
    ack: std::fs::File,
}

impl PerfCtl {
    fn open(fifos: &str) -> Self {
        let (ctl, ack) = fifos.split_once(',').expect("--perf-ctl CTL,ACK");
        let ctl = std::fs::OpenOptions::new().write(true).open(ctl).unwrap();
        let ack = std::fs::File::open(ack).unwrap();
        Self { ctl, ack }
    }

    /// Send `enable` or `disable`; returns once perf has done it.
    fn send(&mut self, cmd: &str) {
        use std::io::{Read, Write};
        writeln!(self.ctl, "{cmd}").unwrap();
        assert!(self.ack.read(&mut [0; 16]).unwrap() > 0, "perf has exited");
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
                    .filter(|&(&i, g)| *g == want[i])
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
        "p999_ms",
        "max_ms",
        "send_lag_ms",
        "send_lag_p99_ms",
        "ms_per_query",
        "pass1_gb_s",
        "exset",
        "slots_mean",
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
    let mut args = parse_args();
    let cores = args.cores;
    let budget = ThreadBudget::new(NonZeroUsize::new(cores)).unwrap();
    let (store, queries, label) = if let Some(dir) = &args.store {
        let store = VerifiedStore::options()
            .durability(Durability::Manual)
            .threads(budget.clone())
            .load(dir.join("store"))
            .expect("open --store DIR/store");
        let q = rows(read_f32(dir.join("queries.f32").to_str().unwrap()).expect("DIR/queries.f32"));
        (store, q, dir.display().to_string())
    } else {
        let (docs, q, label) = corpus(args.prefix.as_deref());
        let store = VerifiedStore::options()
            .name("bench")
            .dim(DIM)
            .metric(Metric::Cosine)
            .threads(budget.clone())
            .in_memory()
            .unwrap();
        let recs = docs
            .into_iter()
            .enumerate()
            // Records as `insert_documents` writes them: `<doc>#<chunk>` with a doc id, so the
            // adapter's `dedup_by_doc_id` does real work (4×k fetch, as in production).
            .map(|(i, v)| {
                UpsertRecord::<f64>::new(v)
                    .with_id(RecordId::from_name(&format!("d{i:06}#0")))
                    .with_doc_id(format!("d{i:06}"))
                    .with_payload(payload!({"g": (i % 100) as i64}))
            })
            .collect();
        store.upsert(recs).unwrap();
        (store, q, label)
    };
    let store = Arc::new(store);
    let queries: Vec<Vec<f64>> = queries.into_iter().take(args.queries).collect();
    let n = store.stats().count;
    let table_bytes = store.stats().quantized_ram_bytes as f64;
    let table_mb = table_bytes / 1e6;
    let visible = std::thread::available_parallelism().map_or(0, NonZeroUsize::get);
    if cfg!(target_os = "linux") && visible > cores {
        eprintln!(
            "warning: {visible} CPUs visible for --cores {cores}: run under bench/run_pinned.py --cores {cores}"
        );
    }

    // The sequential reference every row is checked against.
    let want: Vec<Vec<String>> = queries
        .iter()
        .map(|q| wave(&store, std::slice::from_ref(q), &adapter_opts(INLINE)).remove(0))
        .collect();
    // What the adapter returns for the same queries: each hit's doc id, else its id.
    let want_doc: Vec<Vec<String>> = queries
        .iter()
        .map(|q| {
            let r = store.search(q, &adapter_opts(INLINE)).unwrap();
            r.hits
                .into_iter()
                .map(|h| h.doc_id.unwrap_or_else(|| h.id.to_string()))
                .collect()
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
    let (queries, want, want_doc) = (Arc::new(queries), Arc::new(want), Arc::new(want_doc));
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
    println!(
        "### Rig path: {label}, n={n}, k={K}, {cores} Tokio workers, store pool {cores}, code table {table_mb:.0} MB, {} runs per row (medians)\n",
        args.repeats
    );
    rt.block_on(async {
        // Warm the pool, the page cache and the code paths.
        waves(&ctx, 8, 1, None, 0.0, false).await;

        if let Some(sizes) = &args.sweep {
            println!("| Q | batch p50 ms | batch p99 ms | ms / query | QPS | Pass-1 GB/s | ExSet@10 |");
            println!("|---:|---:|---:|---:|---:|---:|---:|");
            let mut rows_out = Vec::new();
            if let Some(p) = &mut args.perf_ctl {
                p.send("enable");
            }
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
            if let Some(p) = &mut args.perf_ctl {
                p.send("disable");
            }
            report["sweep"] = json!(rows_out);
        }

        if let Some(slots) = args.slots.as_ref().filter(|_| args.load.is_none() && args.rate.is_none()) {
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

        if args.load.is_some() || args.rate.is_some() {
            let mut cap = Vec::new();
            for _ in 0..args.repeats {
                let (done, _, _, secs) = waves(&ctx, MAX_WAVE, 1, None, args.seconds, false).await;
                cap.push(done as f64 / secs);
            }
            let capacity = median(&mut cap);
            let mut rates: Vec<(Option<f64>, f64)> = args
                .load
                .iter()
                .flatten()
                .map(|&f| (Some(f), f * capacity))
                .collect();
            rates.extend(args.rate.iter().flatten().map(|&r| (None, r)));
            // Servers: the real adapter, then emulated slots (`--slots`), all at the same rates.
            let mut servers: Vec<(String, Server)> = vec![("adapter".to_owned(), Server::Adapter)];
            for &sl in args.slots.iter().flatten() {
                assert!(sl >= 1 && cores.is_multiple_of(sl), "--slots {sl} must divide --cores {cores}");
                let threads = if sl == 1 { None } else { NonZeroUsize::new(cores / sl) };
                servers.push((format!("{sl} slot x {}T", cores / sl), Server::Slots(sl, threads)));
            }
            if let Some(max) = args.auto_slots {
                assert!((1..=cores).contains(&max), "--auto-slots {max} must be in 1..={cores}");
                servers.push((format!("auto <= {max} slots"), Server::Auto(max)));
            }
            println!("\nOpen loop: constant arrivals, latency from the due time; capacity (waves of {MAX_WAVE} back to back, whole budget) {capacity:.0} QPS\n");
            println!("| server | load | offered QPS | achieved QPS | p50 ms | p99 ms | p99.9 ms | max ms | ExSet@10 | send lag p99 / max ms |");
            println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
            let mut rows_out = Vec::new();
            for (name, slot) in &servers {
            for &(frac, rate) in &rates {
                let mut runs = Vec::new();
                for _ in 0..args.repeats {
                    let (running, submit) = match slot {
                        Server::Adapter => (Running::None, submit_adapter(&rig, &want_doc)),
                        Server::Slots(sl, threads) => {
                            let srv = SlotServer::start(&ctx, *sl, *threads);
                            let sub = srv.submit(&want);
                            (Running::Slots(srv), sub)
                        }
                        Server::Auto(max) => {
                            let srv = AutoServer::start(&ctx, *max, cores);
                            let sub = srv.submit(&want);
                            (Running::Auto(srv), sub)
                        }
                    };
                    let (done, exact, mut lat, secs, lag) =
                        open_loop(submit, queries.len(), rate, args.seconds).await;
                    let slots_used = match running {
                        Running::None => None,
                        Running::Slots(srv) => {
                            srv.stop();
                            None
                        }
                        Running::Auto(srv) => Some(srv.stop()),
                    };
                    let mut row = json!({
                        "server": name, "load": frac, "offered_qps": rate, "qps": done as f64 / secs,
                        "p50_ms": pct(&mut lat, 0.5), "p99_ms": pct(&mut lat, 0.99),
                        "p999_ms": pct(&mut lat, 0.999), "max_ms": pct(&mut lat, 1.0),
                        "exset": exact as f64 / done as f64, "send_lag_p99_ms": lag.0, "send_lag_ms": lag.1,
                    });
                    if let Some((mean, max)) = slots_used {
                        row["slots_mean"] = json!(mean);
                        row["slots_max"] = json!(max);
                    }
                    runs.push(row);
                }
                let r = summarize(&runs);
                let mut load = frac.map_or_else(|| "-".to_owned(), |f| format!("{:.0}%", f * 100.0));
                // The sender itself ran late: the machine stalled, the row is not the engine's.
                if r["send_lag_p99_ms"].as_f64().unwrap() > SENDER_LATE_MS {
                    load.push_str(" (sender late: rerun)");
                }
                println!(
                    "| {name} | {load} | {rate:.0} | {:.0} | {:.3} | {:.3} | {:.3} | {:.3} | {:.1}% | {:.3} / {:.2} |",
                    r["qps"].as_f64().unwrap(),
                    r["p50_ms"].as_f64().unwrap(),
                    r["p99_ms"].as_f64().unwrap(),
                    r["p999_ms"].as_f64().unwrap(),
                    r["max_ms"].as_f64().unwrap(),
                    r["exset"].as_f64().unwrap() * 100.0,
                    r["send_lag_p99_ms"].as_f64().unwrap(),
                    r["send_lag_ms"].as_f64().unwrap(),
                );
                if let Some(mean) = r["slots_mean"].as_f64() {
                    println!("|   ↳ slots per wave: mean {mean:.2}, max {} (first repeat) | | | | | | | | | |", r["slots_max"]);
                }
                rows_out.push(r);
            }
            }
            report["open_loop"] = json!({"capacity_qps": capacity, "rows": rows_out});
        }

        if args.sweep.is_none() && args.slots.is_none() && args.load.is_none() && args.rate.is_none() {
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
                        let r = run(mode, conc, false, &store, &rig, &queries, &want, &want_doc).await;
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
                let r = run(mode, 16, true, &store, &rig, &queries, &want, &want_doc).await;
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
