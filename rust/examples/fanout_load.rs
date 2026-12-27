//! Open-loop filtered requests from concurrent direct callers under two or more fan-out gates
//! (`--min-docs BASE,ALT[,ALT...]`, default `8192,0`: the engine's rule against always fanning out;
//! see `set_gate` for the forms), with and without unfiltered traffic.
//!
//! The store is in memory, cosine. Its payload field `sets` names the row sets that a row is in: per
//! cell `--sets` sets of `m` rows, layout `random` or `block`. A filtered request is a search with
//! the filter `sets in [name]` on the indexed field, one set per request, round-robin. `--callers`
//! threads (default: the rayon pool size) serve them, each calling `search_batch` with `--nq`
//! queries (default 1). In the `both` mix, unfiltered requests are served as the Rig adapter drains
//! them: one thread takes every waiting request, up to 8, as one `search_batch` wave. Requests are
//! due at fixed intervals; each latency is counted from its due time, so a late sender or server
//! pays for every delayed request. A gate that repeats `BASE` (`8192:512:4096:1`) shows the noise.
//!
//! Load is a fraction of capacity, measured once per cell under `BASE`: filtered capacity is
//! `--callers` threads back to back, unfiltered capacity is waves of 8 back to back. `filtered`
//! offers `L x` filtered capacity; `both` offers `L / 2 x` each. All gates run every point
//! on the same offered rates, in alternating order. The summary lists `ALT / BASE` p99 (filtered
//! and unfiltered) at every load, worst first. `gate cap` is the filtered capacity measured under
//! the row's own gate.
//!
//! The rows are the first `--n` of `--docs`, or those of the store `--src`, which is opened
//! read-only, up to `--n`.
//!
//! ```sh
//! RAYON_NUM_THREADS=8 cargo run --release -p ultrafine-vec --example fanout_load -- \
//!     --docs docs.f32 --queries queries.f32 --dim 768 --n 100000
//! ```

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use roaring::RoaringBitmap;
use ultrafine_vec::engine::{
    BATCH_SPLIT_MIN_DOCS_OVERRIDE, BATCH_SPLIT_MIN_WORK_OVERRIDE, CLUSTERED_RULE_OVERRIDE,
    SCAN_FILTERED_INLINE, SCAN_PAR_MIN_DOCS_OVERRIDE,
};
use ultrafine_vec::{
    ExactRecord, FieldIndexType, FilterExpr, INLINE, Metric, Payload, SearchOptions, UpsertRecord,
    VerifiedStore, payload,
};

const K: usize = 10;
const WAVE: usize = 8;
/// Records per upsert while the store is filled.
const LOAD_ROWS: usize = 50_000;
/// Sender wake-up period: requests due by each wake-up are sent together.
const SEND_TICK: Duration = Duration::from_micros(50);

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
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

/// Applies a `--min-docs` gate: `N` (the release rule at threshold `N`), `N:DOCS:WORK:CLUSTERED`
/// (also the batch limits and the clustered rule, `0` or `1`) or `inline` (a single
/// filtered query never fans out; batches and unfiltered Q = 1 keep the release rule). A `+rig`
/// suffix applies the Rig adapter's rule on top: a filtered request that starts while an
/// unfiltered wave runs scans inline (`threads = INLINE`) beside the pool.
fn set_gate(gate: &str) {
    let (rule, rig) = match gate.strip_suffix("+rig") {
        Some(g) => (g, true),
        None => (gate, false),
    };
    RIG.store(rig, Ordering::Relaxed);
    let inline = rule == "inline";
    let mut limits = [8192, 512, 4096, 1];
    if !inline {
        for (l, v) in limits.iter_mut().zip(rule.split(':')) {
            *l = v
                .parse()
                .expect("--min-docs N[:DOCS:WORK:CLUSTERED] or inline, optionally +rig");
        }
    }
    let statics = [
        &SCAN_PAR_MIN_DOCS_OVERRIDE,
        &BATCH_SPLIT_MIN_DOCS_OVERRIDE,
        &BATCH_SPLIT_MIN_WORK_OVERRIDE,
        &CLUSTERED_RULE_OVERRIDE,
    ];
    for (l, v) in statics.into_iter().zip(limits) {
        l.store(v, Ordering::Relaxed);
    }
    SCAN_FILTERED_INLINE.store(inline, Ordering::Relaxed);
}

/// `+rig`: filtered requests run inline while [`WAVE_RUNNING`] is set.
static RIG: AtomicBool = AtomicBool::new(false);
/// An unfiltered wave is scanning.
static WAVE_RUNNING: AtomicBool = AtomicBool::new(false);

/// A request queue: `(request number, due time)`.
struct Queue {
    q: Mutex<VecDeque<(usize, Instant)>>,
    cv: Condvar,
    closed: AtomicBool,
}

impl Queue {
    fn new() -> Self {
        Self {
            q: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }

    /// Up to `max` waiting requests; empty once closed and drained.
    fn take(&self, max: usize) -> Vec<(usize, Instant)> {
        let mut g = self.q.lock().unwrap();
        loop {
            if !g.is_empty() {
                let n = g.len().min(max);
                return g.drain(..n).collect();
            }
            if self.closed.load(Ordering::Acquire) {
                return Vec::new();
            }
            g = self.cv.wait(g).unwrap();
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let _g = self.q.lock().unwrap();
        self.cv.notify_all();
    }
}

/// Sends `count` requests due at `t0 + i / rate` to `q`; returns the send lags in ms.
fn send(q: &Queue, rate: f64, count: usize, t0: Instant) -> Vec<f64> {
    let mut lags = Vec::with_capacity(count);
    let mut i = 0;
    while i < count {
        let now = Instant::now();
        let mut batch = 0;
        {
            let mut g = q.q.lock().unwrap();
            while i < count {
                let due = t0 + Duration::from_secs_f64(i as f64 / rate);
                if due > now {
                    break;
                }
                g.push_back((i, due));
                lags.push((now - due).as_secs_f64() * 1e3);
                i += 1;
                batch += 1;
            }
        }
        if batch > 0 {
            q.cv.notify_all();
        }
        std::thread::sleep(SEND_TICK);
    }
    lags
}

struct Point {
    f_lat: Vec<f64>,
    u_lat: Vec<f64>,
    f_qps: f64,
    u_qps: f64,
    lag_p99: f64,
}

struct Ctx<'a> {
    store: &'a VerifiedStore,
    queries: &'a [f32],
    dim: usize,
    /// Queries per filtered request.
    nq: usize,
    /// The filter of each row set.
    filters: &'a [FilterExpr],
    callers: usize,
}

impl Ctx<'_> {
    /// Filtered request `i`, with filter `i mod sets`.
    fn filtered(&self, i: usize) {
        let inline = RIG.load(Ordering::Relaxed) && WAVE_RUNNING.load(Ordering::Acquire);
        let opts = SearchOptions::default()
            .with_k(K)
            .with_filter(self.filters[i % self.filters.len()].clone())
            .with_threads(if inline { INLINE } else { None });
        let first = i * self.nq;
        self.search((first..first + self.nq).map(|q| self.query(q)), &opts);
    }

    /// Unfiltered requests `ids` as one batch.
    fn wave(&self, ids: impl Iterator<Item = usize>) {
        let opts = SearchOptions::default().with_k(K);
        self.search(ids.map(|i| self.query(i)), &opts);
    }

    fn search<'q>(&self, queries: impl Iterator<Item = &'q [f32]>, opts: &SearchOptions) {
        let flat: Vec<f32> = queries.flatten().copied().collect();
        std::hint::black_box(self.store.search_batch(&flat, self.dim, opts).unwrap());
    }

    fn query(&self, i: usize) -> &[f32] {
        let qi = i % (self.queries.len() / self.dim);
        &self.queries[qi * self.dim..(qi + 1) * self.dim]
    }

    /// Filtered QPS of `callers` threads back to back for `secs`.
    fn filtered_capacity(&self, secs: f64) -> f64 {
        let stop = AtomicBool::new(false);
        let done: usize = std::thread::scope(|s| {
            let hs: Vec<_> = (0..self.callers)
                .map(|c| {
                    let stop = &stop;
                    s.spawn(move || {
                        let mut n = 0;
                        while !stop.load(Ordering::Relaxed) {
                            self.filtered(c + n * self.callers);
                            n += 1;
                        }
                        n
                    })
                })
                .collect();
            std::thread::sleep(Duration::from_secs_f64(secs));
            stop.store(true, Ordering::Relaxed);
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        done as f64 / secs
    }

    /// Unfiltered QPS of waves of `WAVE` back to back for `secs`.
    fn unfiltered_capacity(&self, secs: f64) -> f64 {
        let t0 = Instant::now();
        let mut n = 0;
        while t0.elapsed().as_secs_f64() < secs {
            self.wave(n..n + WAVE);
            n += WAVE;
        }
        n as f64 / t0.elapsed().as_secs_f64()
    }

    /// One open-loop point: `f_rate` filtered and `u_rate` unfiltered requests / s for `secs`.
    fn open_loop(&self, f_rate: f64, u_rate: f64, secs: f64) -> Point {
        let fq = Arc::new(Queue::new());
        let uq = Arc::new(Queue::new());
        let f_count = (f_rate * secs).round() as usize;
        let u_count = (u_rate * secs).round() as usize;
        let t0 = Instant::now() + Duration::from_millis(5);
        let (f_lat, u_lat, lags) = std::thread::scope(|s| {
            let callers: Vec<_> = (0..self.callers)
                .map(|_| {
                    let fq = &fq;
                    s.spawn(move || {
                        let mut lat = Vec::new();
                        loop {
                            let got = fq.take(1);
                            let Some(&(i, due)) = got.first() else {
                                break;
                            };
                            self.filtered(i);
                            lat.push(due.elapsed().as_secs_f64() * 1e3);
                        }
                        lat
                    })
                })
                .collect();
            let drain = (u_count > 0).then(|| {
                let uq = &uq;
                s.spawn(move || {
                    let mut lat = Vec::new();
                    loop {
                        let got = uq.take(WAVE);
                        if got.is_empty() {
                            break;
                        }
                        WAVE_RUNNING.store(true, Ordering::Release);
                        self.wave(got.iter().map(|g| g.0));
                        WAVE_RUNNING.store(false, Ordering::Release);
                        for &(_, due) in &got {
                            lat.push(due.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    lat
                })
            });
            let u_sender = (u_count > 0).then(|| {
                let uq = &uq;
                s.spawn(move || {
                    let l = send(uq, u_rate, u_count, t0);
                    uq.close();
                    l
                })
            });
            let mut lags = send(&fq, f_rate, f_count, t0);
            fq.close();
            let mut f_lat: Vec<f64> = callers
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect();
            let mut u_lat = drain.map(|h| h.join().unwrap()).unwrap_or_default();
            if let Some(h) = u_sender {
                lags.extend(h.join().unwrap());
            }
            f_lat.sort_by(f64::total_cmp);
            u_lat.sort_by(f64::total_cmp);
            lags.sort_by(f64::total_cmp);
            (f_lat, u_lat, lags)
        });
        let wall = t0.elapsed().as_secs_f64();
        Point {
            f_qps: f_lat.len() as f64 / wall,
            u_qps: u_lat.len() as f64 / wall,
            lag_p99: pct(&lags, 0.99),
            f_lat,
            u_lat,
        }
    }
}

/// Row sets of one `layout:m` cell.
fn row_sets(layout: &str, m: usize, n: usize, n_sets: usize) -> Vec<RoaringBitmap> {
    (0..n_sets)
        .map(|i| match layout {
            "random" => random_ids(n, m, 2026 + m as u64 + 1000 * i as u64),
            "block" => {
                let start = (next(&mut (m as u64 * 7919 + i as u64)) as usize) % (n - m + 1);
                (start as u32..(start + m) as u32).collect()
            }
            other => panic!("layout {other}"),
        })
        .collect()
}

fn set_name(layout: &str, m: usize, i: usize) -> String {
    format!("{layout}:{m}/{i}")
}

/// An in-memory store with an indexed `sets` field.
struct Loader<'a> {
    store: VerifiedStore,
    sets: &'a [(String, RoaringBitmap)],
    rows: usize,
}

impl<'a> Loader<'a> {
    fn new(dim: usize, sets: &'a [(String, RoaringBitmap)]) -> Self {
        let store = VerifiedStore::in_memory(Some(dim), Metric::Cosine).unwrap();
        store
            .create_payload_index("sets", FieldIndexType::Keyword)
            .unwrap();
        Self {
            store,
            sets,
            rows: 0,
        }
    }

    /// Id and payload of the next row.
    fn next_row(&mut self) -> (u64, Payload) {
        let row = self.rows as u32;
        self.rows += 1;
        let of_row = self.sets.iter().filter(|(_, rows)| rows.contains(row));
        let names: Vec<&str> = of_row.map(|(name, _)| name.as_str()).collect();
        (u64::from(row), payload!({ "sets": names }))
    }

    fn finish(self) -> VerifiedStore {
        self.store.compact().unwrap();
        self.store
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| -> Vec<String> {
        args.windows(2)
            .filter(|w| w[0] == name)
            .map(|w| w[1].clone())
            .collect()
    };
    let list = |name: &str, default: &str| -> Vec<String> {
        arg(name)
            .pop()
            .unwrap_or_else(|| default.into())
            .split(',')
            .map(str::to_owned)
            .collect()
    };
    let num = |name: &str, default: usize| -> usize {
        arg(name).pop().map_or(default, |s| s.parse().unwrap())
    };
    let nq = num("--nq", 1);
    let n_sets: usize = arg("--sets").pop().map_or(8, |s| s.parse().unwrap());
    let secs: f64 = arg("--seconds").pop().map_or(4.0, |s| s.parse().unwrap());
    let pool = rayon::current_num_threads();
    let callers: usize = arg("--callers").pop().map_or(pool, |s| s.parse().unwrap());
    let loads: Vec<f64> = list("--load", "0.1,0.3,0.5,0.8,0.95")
        .iter()
        .map(|x| x.parse().unwrap())
        .collect();
    // `layout:m` cells.
    let cells: Vec<(String, usize)> = list(
        "--cells",
        "random:512,random:2048,random:6144,block:4096,block:6144",
    )
    .iter()
    .map(|c| {
        let (l, m) = c.split_once(':').expect("layout:m");
        (l.to_owned(), m.parse().unwrap())
    })
    .collect();
    let path = |name: &str| arg(name).pop().unwrap_or_else(|| panic!("{name} PATH"));
    let source = arg("--src")
        .pop()
        .map(|dir| VerifiedStore::options().open_readonly(dir).unwrap());
    let (dim, n) = match &source {
        Some(s) => {
            let n = s.count(None).unwrap();
            (s.info().dim.expect("an empty store"), num("--n", n).min(n))
        }
        None => (num("--dim", 768), num("--n", 100_000)),
    };
    let queries = read_f32(&path("--queries"), 1000 * dim);
    let sets: Vec<(String, RoaringBitmap)> = cells
        .iter()
        .flat_map(|(layout, m)| {
            let sets = row_sets(layout, *m, n, n_sets).into_iter().enumerate();
            sets.map(move |(i, rows)| (set_name(layout, *m, i), rows))
        })
        .collect();
    let mut loader = Loader::new(dim, &sets);
    if let Some(source) = source {
        let mut cursor = None;
        while loader.rows < n {
            let limit = LOAD_ROWS.min(n - loader.rows);
            let page = source.list_page(None, limit, cursor, true).unwrap();
            let vectors = page.vectors.unwrap().into_iter();
            let records = vectors.map(|v| {
                let (id, payload) = loader.next_row();
                ExactRecord::new(id, v).with_payload(payload)
            });
            let records = records.collect();
            loader.store.upsert_exact(records).unwrap();
            cursor = page.next;
        }
    } else {
        let docs = read_f32(&path("--docs"), n * dim);
        assert_eq!(docs.len(), n * dim, "the file holds fewer than --n rows");
        for rows in docs.chunks(LOAD_ROWS * dim) {
            let records = rows.chunks_exact(dim).map(|row| {
                let (id, payload) = loader.next_row();
                UpsertRecord::new(row.to_vec())
                    .with_id(id)
                    .with_payload(payload)
            });
            let records = records.collect();
            loader.store.upsert(records).unwrap();
        }
    }
    let store = loader.finish();
    let mixes = list("--mix", "filtered,both");
    let min_docs = list("--min-docs", "8192,0");
    assert!(min_docs.len() >= 2, "--min-docs BASE,ALT[,ALT...]");
    let g_n = min_docs.len();

    println!(
        "### fan-out under load: k={K}, d={dim}, nq={nq}, rayon pool {pool}, {callers} callers, \
         {n_sets} sets, {secs} s per point; latency ms from due time\n"
    );
    println!(
        "| n | layout | m | mix | load | f cap | u cap | min docs | f QPS | f p50 | f p99 | f p99.9 | u QPS | u p50 | u p99 | lag p99 | gate cap |"
    );
    println!("|---:|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut verdicts = Vec::new();
    let mut flip = false;
    for (layout, m) in &cells {
        let m = *m;
        let filters: Vec<FilterExpr> = (0..n_sets)
            .map(|i| FilterExpr::is_in("sets", [set_name(layout, m, i)]))
            .collect();
        let ctx = Ctx {
            store: &store,
            queries: &queries,
            dim,
            nq,
            filters: &filters,
            callers,
        };
        let mut gate_cap = vec![0.0; g_n];
        // BASE last, so its gate is set when the unfiltered capacity is measured.
        for ri in (0..g_n).rev() {
            set_gate(&min_docs[ri]);
            ctx.filtered_capacity(0.5);
            gate_cap[ri] = ctx.filtered_capacity(2.0);
        }
        let f_cap = gate_cap[0];
        let u_cap = if mixes.iter().any(|x| x == "both") {
            ctx.unfiltered_capacity(2.0)
        } else {
            0.0
        };
        for mix in &mixes {
            for &load in &loads {
                let (f_rate, u_rate) = match mix.as_str() {
                    "filtered" => (load * f_cap, 0.0),
                    "both" => (load * f_cap / 2.0, load * u_cap / 2.0),
                    other => panic!("mix {other}"),
                };
                flip = !flip;
                let order: Vec<usize> = if flip {
                    (0..g_n).collect()
                } else {
                    (0..g_n).rev().collect()
                };
                let mut p99 = vec![(0.0, 0.0); g_n];
                for ri in order {
                    let name = &min_docs[ri];
                    set_gate(name);
                    let p = ctx.open_loop(f_rate, u_rate, secs);
                    let (fp99, up99) = (pct(&p.f_lat, 0.99), pct(&p.u_lat, 0.99));
                    p99[ri] = (fp99, up99);
                    println!(
                        "| {n} | {layout} | {m} | {mix} | {load:.2} | {f_cap:.0} | {u_cap:.0} | {name} | {:.0} | {:.3} | {fp99:.3} | {:.3} | {:.0} | {:.3} | {up99:.3} | {:.3} | {:.0} |",
                        p.f_qps,
                        pct(&p.f_lat, 0.5),
                        pct(&p.f_lat, 0.999),
                        p.u_qps,
                        pct(&p.u_lat, 0.5),
                        p.lag_p99,
                        gate_cap[ri],
                    );
                }
                let base = p99[0];
                for (ri, alt) in p99.iter().enumerate().skip(1) {
                    let rf = alt.0 / base.0;
                    let ru = if u_rate > 0.0 { alt.1 / base.1 } else { 0.0 };
                    verdicts.push((
                        rf.max(ru),
                        format!(
                            "{} n={n} {layout} m={m} {mix} L={load}: f {rf:.2}, u {ru:.2}",
                            min_docs[ri]
                        ),
                    ));
                }
            }
        }
    }
    verdicts.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("\nALT / {} p99, worst first:", min_docs[0]);
    for (_, v) in verdicts.iter().take(8) {
        println!("- {v}");
    }
}
