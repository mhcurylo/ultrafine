//! Open-loop single filtered queries from concurrent direct callers under two single-query
//! fan-out gates (`--min-docs BASE,ALT`, default `8192,0`: the engine's rule against always
//! fanning out; see `set_gate` for `soloLO-HI`, `inline`, `+noopH` and `+idleH`), with and without
//! unfiltered traffic.
//!
//! Filtered requests (one allowed set of `m` ids per request, `--sets` sets round-robin, layout
//! `random` or `block`) are served by `--callers` threads (default: the rayon pool size), each
//! calling `search_filtered_f32(.., None)`. In the `both` mix, unfiltered requests are served as
//! the Rig adapter drains them: one thread takes every waiting request, up to 8, as one
//! `search_batch_f32(.., None)` wave. Requests are due at fixed intervals; each latency is
//! counted from its due time, so a late sender or server pays for every delayed request.
//!
//! Load is a fraction of capacity, measured once per cell under `BASE`: filtered capacity is
//! `--callers` threads back to back, unfiltered capacity is waves of 8 back to back. `filtered`
//! offers `L x` filtered capacity; `both` offers `L / 2 x` each. Both thresholds run every point
//! on the same offered rates, in alternating order. The summary lists `ALT / BASE` p99 (filtered
//! and unfiltered) at every load, worst first. `gate cap` is the filtered capacity measured under
//! the row's own gate.
//!
//! A `+noopH` gate posts `H` empty jobs to the rayon pool (`rayon::spawn`) before each filtered
//! request runs: the cost a caller-runs scan pays for helpers that arrive after the work is
//! claimed. `h on time` is the fraction of those jobs that started before their request
//! returned, `h free` the fraction that also found a core free (fewer than `pool` threads busy
//! in filtered requests and unfiltered waves, a wave counting `pool`), and `h wake us` the mean
//! post-to-start time. An on-time helper without a free core would time-slice with a caller.
//! `+idleH` posts `min(H, pool - busy)` instead, counting the request itself: only onto cores
//! that no request occupies when the request starts.
//!
//! ```sh
//! cargo build --release --example fanout_load -p ultrafine-vec
//! bench/.venv/bin/python bench/run_pinned.py --cores 8 -- target/release/examples/fanout_load \
//!     --queries bench/cache/cloud/arxiv768_100k/queries.f32 \
//!     --gen bench/cache/cloud/arxiv768_100k/store/gen_000001
//! ```

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ultrafine_vec::engine::{SCAN_PAR_MIN_DOCS_OVERRIDE, SCAN_SOLO_TILES};
use ultrafine_vec::{INLINE, VerifiedIndex};

const DIM: usize = 768;
const K: usize = 10;
const WAVE: usize = 8;
/// Sender wake-up period: requests due by each wake-up are sent together.
const SEND_TICK: Duration = Duration::from_micros(50);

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
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

/// Applies a `--min-docs` gate and returns its no-op helper count: `N` (the release rule at
/// threshold `N`), `inline` (a single query never fans out; batches keep the release rule), or `soloLO-HI` (inline below `LO` distinct 16-doc
/// tiles, fan out from `HI`, in between only when no other scan is in flight); any of them with
/// `+noopH` appended posts `H` empty pool jobs per filtered request, `+idleH` at most `H` and
/// no more than the cores free (`HELPERS.idle_only`). A `+rig` suffix (outermost) applies the
/// Rig adapter's rule on top: a filtered request that starts while an unfiltered wave runs
/// scans inline (`threads = INLINE`) beside the pool.
fn set_gate(gate: &str) -> usize {
    let (gate, rig) = match gate.strip_suffix("+rig") {
        Some(g) => (g, true),
        None => (gate, false),
    };
    HELPERS.rig.store(rig, Ordering::Relaxed);
    let (rule, helpers, idle) = if let Some((r, h)) = gate.split_once("+noop") {
        (r, h.parse().expect("--min-docs GATE+noopH"), false)
    } else if let Some((r, h)) = gate.split_once("+idle") {
        (r, h.parse().expect("--min-docs GATE+idleH"), true)
    } else {
        (gate, 0, false)
    };
    HELPERS.idle_only.store(idle, Ordering::Relaxed);
    let (lo, hi, m) = match rule.strip_prefix("solo") {
        Some(r) => {
            let (lo, hi) = r.split_once('-').expect("--min-docs soloLO-HI");
            (lo.parse().unwrap(), hi.parse().unwrap(), 8192)
        }
        // A single filtered query never fans out (the solo gate with `LO` unreachable; the solo
        // gate skips unfiltered scans); batches and unfiltered Q = 1 keep the release rule.
        None if rule == "inline" => (usize::MAX, 1, 8192),
        None => (
            0,
            0,
            rule.parse().expect("--min-docs N, inline or soloLO-HI"),
        ),
    };
    SCAN_PAR_MIN_DOCS_OVERRIDE.store(m, Ordering::Relaxed);
    SCAN_SOLO_TILES[1].store(hi, Ordering::Relaxed);
    SCAN_SOLO_TILES[0].store(lo, Ordering::Relaxed);
    helpers
}

/// No-op helper counters since the last [`Helpers::take`].
struct Helpers {
    posted: AtomicU64,
    started: AtomicU64,
    on_time: AtomicU64,
    free: AtomicU64,
    wake_ns: AtomicU64,
    /// Threads busy in requests: one per filtered request, `pool` per unfiltered wave.
    busy: AtomicUsize,
    pool: AtomicUsize,
    /// `+idleH`: post only onto cores free when the request starts.
    idle_only: AtomicBool,
    /// `+rig`: filtered requests run inline while `wave` is set.
    rig: AtomicBool,
    /// An unfiltered wave is scanning.
    wave: AtomicBool,
}

static HELPERS: Helpers = Helpers {
    posted: AtomicU64::new(0),
    started: AtomicU64::new(0),
    on_time: AtomicU64::new(0),
    free: AtomicU64::new(0),
    wake_ns: AtomicU64::new(0),
    busy: AtomicUsize::new(0),
    pool: AtomicUsize::new(0),
    idle_only: AtomicBool::new(false),
    rig: AtomicBool::new(false),
    wave: AtomicBool::new(false),
};

impl Helpers {
    /// Posts `n` empty jobs; each records its wake-up time and whether `done` was still unset.
    fn post(&self, n: usize, done: &Arc<AtomicBool>) {
        let posted = Instant::now();
        for _ in 0..n {
            self.posted.fetch_add(1, Ordering::Relaxed);
            let done = Arc::clone(done);
            rayon::spawn(move || {
                let h = &HELPERS;
                h.wake_ns
                    .fetch_add(posted.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if !done.load(Ordering::Acquire) {
                    h.on_time.fetch_add(1, Ordering::Relaxed);
                    if h.busy.load(Ordering::Relaxed) < h.pool.load(Ordering::Relaxed) {
                        h.free.fetch_add(1, Ordering::Relaxed);
                    }
                }
                h.started.fetch_add(1, Ordering::Release);
            });
        }
    }

    /// Waits (up to 2 s) for every posted job to start, then returns `(on-time fraction,
    /// free-core fraction, mean wake-up us)` and resets the counters; NaN when none were posted.
    fn take(&self) -> (f64, f64, f64) {
        let t0 = Instant::now();
        while self.started.load(Ordering::Acquire) < self.posted.load(Ordering::Relaxed)
            && t0.elapsed() < Duration::from_secs(2)
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        let started = self.started.swap(0, Ordering::Relaxed);
        self.posted.store(0, Ordering::Relaxed);
        let on_time = self.on_time.swap(0, Ordering::Relaxed);
        let free = self.free.swap(0, Ordering::Relaxed);
        let wake = self.wake_ns.swap(0, Ordering::Relaxed);
        if started == 0 {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let n = started as f64;
        (on_time as f64 / n, free as f64 / n, wake as f64 / n / 1e3)
    }
}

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
    /// `(on-time, free-core, mean wake-up us)` of no-op helpers; NaN without `+noopH`.
    helpers: (f64, f64, f64),
}

struct Ctx<'a> {
    ix: &'a VerifiedIndex,
    queries: &'a [f32],
    sets: &'a [Vec<usize>],
    callers: usize,
    /// No-op pool jobs posted per filtered request (`+noopH`).
    helpers: AtomicUsize,
}

impl Ctx<'_> {
    /// Filtered request `i`: set `i mod sets` of `ix`.
    fn filtered(&self, i: usize, helpers: usize) {
        let ids = &self.sets[i % self.sets.len()];
        let threads = (HELPERS.rig.load(Ordering::Relaxed) && HELPERS.wave.load(Ordering::Acquire))
            .then_some(INLINE)
            .flatten();
        let busy = HELPERS.busy.fetch_add(1, Ordering::Relaxed) + 1;
        let helpers = if HELPERS.idle_only.load(Ordering::Relaxed) {
            helpers.min(HELPERS.pool.load(Ordering::Relaxed).saturating_sub(busy))
        } else {
            helpers
        };
        let done = (helpers > 0).then(|| {
            let d = Arc::new(AtomicBool::new(false));
            HELPERS.post(helpers, &d);
            d
        });
        std::hint::black_box(
            self.ix
                .search_filtered_f32(self.query(i), ids, K, threads)
                .unwrap(),
        );
        if let Some(d) = done {
            d.store(true, Ordering::Release);
        }
        HELPERS.busy.fetch_sub(1, Ordering::Relaxed);
    }

    fn query(&self, i: usize) -> &[f32] {
        let nq = self.queries.len() / DIM;
        let qi = i % nq;
        &self.queries[qi * DIM..(qi + 1) * DIM]
    }

    /// Filtered QPS of `callers` threads back to back for `secs`.
    fn filtered_capacity(&self, secs: f64) -> f64 {
        let stop = AtomicBool::new(false);
        let helpers = self.helpers.load(Ordering::Relaxed);
        let done: usize = std::thread::scope(|s| {
            let hs: Vec<_> = (0..self.callers)
                .map(|c| {
                    let stop = &stop;
                    s.spawn(move || {
                        let mut n = 0;
                        while !stop.load(Ordering::Relaxed) {
                            self.filtered(c + n * self.callers, helpers);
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
            let mut qs = Vec::with_capacity(WAVE * DIM);
            for j in 0..WAVE {
                qs.extend_from_slice(self.query(n + j));
            }
            std::hint::black_box(self.ix.search_batch_f32(&qs, K, None).unwrap());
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
        let helpers = self.helpers.load(Ordering::Relaxed);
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
                            self.filtered(i, helpers);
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
                    let mut qs = Vec::with_capacity(WAVE * DIM);
                    loop {
                        let got = uq.take(WAVE);
                        if got.is_empty() {
                            break;
                        }
                        qs.clear();
                        for &(i, _) in &got {
                            qs.extend_from_slice(self.query(i));
                        }
                        let pool = HELPERS.pool.load(Ordering::Relaxed);
                        HELPERS.busy.fetch_add(pool, Ordering::Relaxed);
                        HELPERS.wave.store(true, Ordering::Release);
                        std::hint::black_box(self.ix.search_batch_f32(&qs, K, None).unwrap());
                        HELPERS.wave.store(false, Ordering::Release);
                        HELPERS.busy.fetch_sub(pool, Ordering::Relaxed);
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
            helpers: HELPERS.take(),
            f_lat,
            u_lat,
        }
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
    let queries = read_f32(&arg("--queries").pop().expect("--queries PATH"));
    let gens = arg("--gen");
    let n_sets: usize = arg("--sets").pop().map_or(8, |s| s.parse().unwrap());
    let secs: f64 = arg("--seconds").pop().map_or(4.0, |s| s.parse().unwrap());
    let pool = rayon::current_num_threads();
    HELPERS.pool.store(pool, Ordering::Relaxed);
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
    let mixes = list("--mix", "filtered,both");
    let min_docs = list("--min-docs", "8192,0");
    assert!(min_docs.len() >= 2, "--min-docs BASE,ALT[,ALT...]");
    let g_n = min_docs.len();

    println!(
        "### fan-out under load: k={K}, d={DIM}, rayon pool {pool}, {callers} callers, \
         {n_sets} sets, {secs} s per point; latency ms from due time\n"
    );
    println!(
        "| n | layout | m | mix | load | f cap | u cap | min docs | f QPS | f p50 | f p99 | f p99.9 | u QPS | u p50 | u p99 | lag p99 | gate cap | h on time | h free | h wake us |"
    );
    println!(
        "|---:|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    let mut verdicts = Vec::new();
    let mut flip = false;
    for g in &gens {
        let ix = VerifiedIndex::load(Path::new(g), true).unwrap();
        let n = ix.len();
        for (layout, m) in &cells {
            let m = *m;
            let sets: Vec<Vec<usize>> = (0..n_sets)
                .map(|i| match layout.as_str() {
                    "random" => random_ids(n, m, 2026 + m as u64 + 1000 * i as u64),
                    "block" => {
                        let start =
                            (next(&mut (m as u64 * 7919 + i as u64)) as usize) % (n - m + 1);
                        (start..start + m).collect()
                    }
                    other => panic!("layout {other}"),
                })
                .collect();
            let ctx = Ctx {
                ix: &ix,
                queries: &queries,
                sets: &sets,
                callers,
                helpers: AtomicUsize::new(0),
            };
            let mut gate_cap = vec![0.0; g_n];
            // BASE last, so its gate is set when the unfiltered capacity is measured.
            for ri in (0..g_n).rev() {
                ctx.helpers
                    .store(set_gate(&min_docs[ri]), Ordering::Relaxed);
                ctx.filtered_capacity(0.5);
                gate_cap[ri] = ctx.filtered_capacity(2.0);
                HELPERS.take();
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
                        ctx.helpers.store(set_gate(name), Ordering::Relaxed);
                        let p = ctx.open_loop(f_rate, u_rate, secs);
                        let (fp99, up99) = (pct(&p.f_lat, 0.99), pct(&p.u_lat, 0.99));
                        p99[ri] = (fp99, up99);
                        println!(
                            "| {n} | {layout} | {m} | {mix} | {load:.2} | {f_cap:.0} | {u_cap:.0} | {name} | {:.0} | {:.3} | {fp99:.3} | {:.3} | {:.0} | {:.3} | {up99:.3} | {:.3} | {:.0} | {:.3} | {:.3} | {:.1} |",
                            p.f_qps,
                            pct(&p.f_lat, 0.5),
                            pct(&p.f_lat, 0.999),
                            p.u_qps,
                            pct(&p.u_lat, 0.5),
                            p.lag_p99,
                            gate_cap[ri],
                            p.helpers.0,
                            p.helpers.1,
                            p.helpers.2,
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
    }
    verdicts.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("\nALT / {} p99, worst first:", min_docs[0]);
    for (_, v) in verdicts.iter().take(8) {
        println!("- {v}");
    }
}
