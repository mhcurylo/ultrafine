//! `cluster_by` on a real store: filtered latency before and after clustering by a tenant field,
//! by filter shape, and the time and memory of the clustering compaction.
//!
//! The exact rows of `--src` (opened read-only, never written) are copied into an in-memory
//! store with a synthetic payload `{"tenant", "t", "cat", "archived"}`: `tenant` drawn i.i.d. from
//! a Zipf(`--zipf`) law over `--tenants` tenants (so each tenant is scattered), `t` the insertion
//! index (so a `t` range is contiguous before clustering), `cat` uniform in `0..100`, `archived`
//! true with probability 1/10. With `--shared F`, a row is shared with a second Zipf tenant with
//! probability `F` and its `tenant` is the array `[A, B]`; tenant filters are then `in [A]`
//! (`eq` does not match array elements). All four fields are indexed.
//!
//! Size bands: for each `--m` target, up to `--band` tenants with `m / sqrt 2 <= size <= m sqrt 2`,
//! closest first. A probe holds one filter per band member, and query `i` uses filter
//! `i mod band`, so consecutive queries read different rows. Shapes per band: `tenant`,
//! `tenant AND t >= n/2` (correlated with the stable sort: a contiguous sub-run), `tenant AND cat
//! < 10` and `tenant AND NOT archived` (uncorrelated: strided inside the run), `t` ranges of the
//! same size (contiguous before, scattered after), and `floor`: an unfiltered search on a store
//! holding exactly that tenant's rows, the contiguous scan a per-tenant store gives. Global
//! probes: unfiltered, `cat < s` for s in 1, 10, 50, and `tenant in {..}` over `k` tenants drawn
//! uniformly (mostly small ones) for k in 2, 8, 64, eight sets each, alone, `AND t >= n/2` and
//! `AND cat < 10` (the same sets).
//!
//! Each probe runs `--nq` queries x `--reps` after one untimed pass; `p50` / `p99` in ms, plus
//! `eval`: p50 of `count(filter)` (filter evaluation alone). Batches: `Q = 8` blocks share one
//! tenant filter (block `j` uses filter `j mod band`); `Q = 256` blocks give query `i` filter
//! `i mod band` (`search_batch_filters`). Phases: `before` (one compacted Main in insertion
//! order), `after` (`cluster_by("tenant")`; ids and score bits must equal `before`, and `floor`
//! must equal `tenant`), `tail` (`after` plus `--tail` rows written since, not compacted).
//! Memory (Linux only): resident MB after each compaction and the peak during it
//! (`VmHWM`, reset through `/proc/self/clear_refs`).
//!
//! `--threads inline` (default) runs every search on the calling thread; `--threads pool` uses
//! the rayon pool (`RAYON_NUM_THREADS`, set by `run_pinned.py`). `--out PATH` writes JSON.
//!
//! ```sh
//! cargo build --release --example cluster_bench -p ultrafine-vec
//! bench/.venv/bin/python bench/run_pinned.py --cores 4 -- target/release/examples/cluster_bench \
//!     --src bench/cache/cloud/arxiv768_1m/store --queries bench/cache/cloud/arxiv768_1m/queries.f32
//! ```

#![allow(clippy::disallowed_methods)] // workload math (Zipf weights), outside the ingest boundary
use std::time::Instant;

use serde_json::{Value, json};
use ultrafine_vec::{
    ExactRecord, FieldIndexType, FilterExpr, INLINE, Metric, SearchOptions, StoreSearchResult,
    Threads, VerifiedStore,
};

const K: usize = 10;

/// splitmix64
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(state: &mut u64) -> f64 {
    (next(state) >> 11) as f64 / (1u64 << 53) as f64
}

struct Zipf(Vec<f64>);

impl Zipf {
    fn new(n: usize, s: f64) -> Self {
        let mut acc = 0.0;
        let mut cdf: Vec<f64> = (1..=n)
            .map(|k| {
                acc += 1.0 / (k as f64).powf(s);
                acc
            })
            .collect();
        for c in &mut cdf {
            *c /= acc;
        }
        Self(cdf)
    }

    fn sample(&self, rng: &mut u64) -> usize {
        let u = unit(rng);
        self.0.partition_point(|&c| c < u).min(self.0.len() - 1)
    }
}

fn read_f32(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

/// Resident and peak resident MB (`VmRSS`, `VmHWM`); `None` off Linux.
fn rss_mb() -> Option<(f64, f64)> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = |name: &str| -> Option<f64> {
        let line = s.lines().find(|l| l.starts_with(name))?;
        let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb / 1024.0)
    };
    Some((field("VmRSS:")?, field("VmHWM:")?))
}

/// Reset `VmHWM` to the current RSS (Linux >= 4.0); a no-op elsewhere.
fn reset_peak() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// `(wall ms, resident MB after, peak MB during)` of `f`.
fn timed_mem(f: impl FnOnce()) -> (f64, Option<f64>, Option<f64>) {
    reset_peak();
    let t0 = Instant::now();
    f();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let m = rss_mb();
    (ms, m.map(|x| x.0), m.map(|x| x.1))
}

fn tenant_name(k: usize) -> String {
    format!("t{k:04}")
}

struct Probe {
    shape: String,
    /// Band target size (0 for global probes).
    target: usize,
    /// Allowed rows of each filter.
    ms: Vec<usize>,
    filters: Vec<Option<FilterExpr>>,
    /// Per-tenant stores, searched unfiltered (the `floor` shape); empty: the main store.
    floor: Vec<VerifiedStore>,
    /// Also measured at `Q = 8` and `Q = 256`.
    batch: bool,
}

type Answers = Vec<Vec<(String, u64)>>;

#[derive(Clone)]
struct Stat {
    p50: f64,
    p99: f64,
    ms_per_q: f64,
}

struct Measured {
    single: Stat,
    eval_p50: Option<f64>,
    q8: Option<Stat>,
    q256: Option<Stat>,
    answers: Answers,
}

fn stat(mut lat: Vec<f64>, queries_per_call: usize) -> Stat {
    let total: f64 = lat.iter().sum();
    let n = lat.len();
    lat.sort_by(f64::total_cmp);
    Stat {
        p50: pct(&lat, 0.5),
        p99: pct(&lat, 0.99),
        ms_per_q: total / (n * queries_per_call) as f64,
    }
}

fn hits(r: &StoreSearchResult) -> Vec<(String, u64)> {
    r.hits
        .iter()
        .map(|h| (h.id.clone(), h.score.to_bits()))
        .collect()
}

fn opts(filter: Option<FilterExpr>, threads: Threads) -> SearchOptions {
    SearchOptions {
        k: K,
        filter,
        threads,
        ..Default::default()
    }
}

fn measure(
    store: &VerifiedStore,
    p: &Probe,
    queries: &[Vec<f32>],
    reps: usize,
    threads: Threads,
) -> Measured {
    let b = p.filters.len();
    let one = |i: usize, q: &[f32]| {
        let o = opts(p.filters[i % b].clone(), threads);
        let s = if p.floor.is_empty() {
            store
        } else {
            &p.floor[i % b]
        };
        s.search(q, &o).unwrap()
    };
    for (i, q) in queries.iter().enumerate() {
        std::hint::black_box(one(i, q));
    }
    let mut lat = Vec::with_capacity(queries.len() * reps);
    let mut answers = Vec::with_capacity(queries.len());
    for rep in 0..reps {
        for (i, q) in queries.iter().enumerate() {
            let t0 = Instant::now();
            let r = one(i, q);
            lat.push(t0.elapsed().as_secs_f64() * 1e3);
            if rep == 0 {
                answers.push(hits(&r));
            }
        }
    }
    let single = stat(lat, 1);

    let eval_p50 = (p.floor.is_empty() && p.filters[0].is_some()).then(|| {
        let mut e = Vec::with_capacity(queries.len() * reps);
        for i in 0..queries.len() * reps {
            let f = p.filters[i % b].as_ref();
            let t0 = Instant::now();
            std::hint::black_box(store.count(f).unwrap());
            e.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        e.sort_by(f64::total_cmp);
        pct(&e, 0.5)
    });

    let (mut q8, mut q256) = (None, None);
    if p.batch && p.floor.is_empty() {
        // Q = 8: block j shares filter j mod b.
        let qdim = queries[0].len();
        let blocks: Vec<Vec<f32>> = queries
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| b.concat())
            .collect();
        let run8 = |j: usize| {
            store
                .search_batch(&blocks[j], qdim, &opts(p.filters[j % b].clone(), threads))
                .unwrap()
        };
        for j in 0..blocks.len() {
            std::hint::black_box(run8(j));
        }
        let mut lat = Vec::new();
        for rep in 0..reps {
            for j in 0..blocks.len() {
                let t0 = Instant::now();
                let r = run8(j);
                lat.push(t0.elapsed().as_secs_f64() * 1e3);
                if rep == 0 {
                    answers.extend(r.iter().map(hits));
                }
            }
        }
        q8 = Some(stat(lat, 8));
        // Q = 256: query i has filter i mod b; at least 30 calls.
        let big: Vec<f32> = queries
            .iter()
            .cycle()
            .take(256)
            .flatten()
            .copied()
            .collect();
        let fs: Vec<Option<FilterExpr>> = (0..256).map(|i| p.filters[i % b].clone()).collect();
        let o = opts(None, threads);
        let r = store.search_batch_filters(&big, qdim, &fs, &o).unwrap();
        answers.extend(r.iter().map(hits));
        let mut lat = Vec::new();
        for _ in 0..reps.max(30) {
            let t0 = Instant::now();
            std::hint::black_box(store.search_batch_filters(&big, qdim, &fs, &o).unwrap());
            lat.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        q256 = Some(stat(lat, 256));
    }
    Measured {
        single,
        eval_p50,
        q8,
        q256,
        answers,
    }
}

fn stat_json(s: &Stat) -> Value {
    json!({"p50_ms": s.p50, "p99_ms": s.p99, "ms_per_q": s.ms_per_q})
}

fn measured_json(m: &Measured) -> Value {
    json!({
        "q1": stat_json(&m.single),
        "eval_p50_ms": m.eval_p50,
        "q8": m.q8.as_ref().map(stat_json),
        "q256": m.q256.as_ref().map(stat_json),
    })
}

fn eq(key: &str, v: Value) -> FilterExpr {
    FilterExpr::Eq {
        key: key.into(),
        value: v,
    }
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
    let src = arg("--src").expect("--src STORE_DIR");
    let queries_path = arg("--queries").expect("--queries PATH");
    let n_tenants: usize = arg("--tenants").map_or(2000, |s| s.parse().unwrap());
    let zipf_s: f64 = arg("--zipf").map_or(1.0, |s| s.parse().unwrap());
    let reps: usize = arg("--reps").map_or(3, |s| s.parse().unwrap());
    let nq: usize = arg("--nq").map_or(128, |s| s.parse().unwrap());
    let tail: usize = arg("--tail").map_or(65_536, |s| s.parse().unwrap());
    let max_rows: usize = arg("--n").map_or(usize::MAX, |s| s.parse().unwrap());
    let band: usize = arg("--band").map_or(8, |s| s.parse().unwrap());
    let shared: f64 = arg("--shared").map_or(0.0, |s| s.parse().unwrap());
    let out = arg("--out");
    let threads: Threads = match arg("--threads").as_deref() {
        None | Some("inline") => INLINE,
        Some("pool") => None,
        Some(x) => panic!("--threads inline|pool, got {x}"),
    };
    let targets: Vec<usize> = arg("--m").map_or(vec![256, 1024, 4096, 16384, 65536], |s| {
        s.split(',').map(|x| x.parse().unwrap()).collect()
    });

    let source = VerifiedStore::options().open_readonly(&src).unwrap();
    let dim = source.info().dim.expect("source has a dimension");
    let n = source.count(None).unwrap().min(max_rows);
    let flat = read_f32(&queries_path);
    let queries: Vec<Vec<f32>> = flat
        .chunks_exact(dim)
        .cycle()
        .take(nq.div_ceil(8) * 8)
        .map(<[f32]>::to_vec)
        .collect();

    // Payloads first, so bands (and their per-tenant floor stores) are known before the copy.
    let zipf = Zipf::new(n_tenants, zipf_s);
    let mut rng = 2026u64;
    let mut members = vec![0usize; n_tenants];
    let rows: Vec<(usize, Option<usize>, u64, bool)> = (0..n)
        .map(|_| {
            let a = zipf.sample(&mut rng);
            let b = (shared > 0.0 && unit(&mut rng) < shared)
                .then(|| zipf.sample(&mut rng))
                .filter(|&b| b != a);
            let cat = next(&mut rng) % 100;
            let archived = next(&mut rng).is_multiple_of(10);
            members[a] += 1;
            if let Some(b) = b {
                members[b] += 1;
            }
            (a, b, cat, archived)
        })
        .collect();
    let payload = |row: usize, (a, b, cat, archived): (usize, Option<usize>, u64, bool)| {
        let tenant = match b {
            Some(b) => json!([tenant_name(a), tenant_name(b)]),
            None => json!(tenant_name(a)),
        };
        json!({"tenant": tenant, "t": row, "cat": cat, "archived": archived})
    };
    let tenant_filter = |k: usize| {
        if shared > 0.0 {
            FilterExpr::In {
                key: "tenant".into(),
                values: vec![json!(tenant_name(k))],
            }
        } else {
            eq("tenant", json!(tenant_name(k)))
        }
    };

    let bands: Vec<(usize, Vec<usize>)> = targets
        .iter()
        .map(|&m| {
            let lo = (m as f64 / std::f64::consts::SQRT_2).floor() as usize;
            let hi = (m as f64 * std::f64::consts::SQRT_2).ceil() as usize;
            let mut ks: Vec<usize> = (0..n_tenants)
                .filter(|&k| (lo..=hi).contains(&members[k]))
                .collect();
            ks.sort_by_key(|&k| members[k].abs_diff(m));
            ks.truncate(band);
            (m, ks)
        })
        .filter(|(_, ks)| !ks.is_empty())
        .collect();

    let new_store = |name: &str| {
        let s = VerifiedStore::options()
            .name(name)
            .dim(dim)
            .metric(Metric::Cosine)
            .in_memory()
            .unwrap();
        s.create_payload_index("tenant", FieldIndexType::Keyword)
            .unwrap();
        s.create_payload_index("t", FieldIndexType::Integer)
            .unwrap();
        s.create_payload_index("cat", FieldIndexType::Integer)
            .unwrap();
        s.create_payload_index("archived", FieldIndexType::Bool)
            .unwrap();
        s
    };
    let store = new_store("cluster");
    let floor_of: Vec<usize> = bands.iter().flat_map(|(_, ks)| ks.clone()).collect();
    let floors: Vec<VerifiedStore> = floor_of.iter().map(|_| new_store("floor")).collect();

    let mut row = 0usize;
    let mut cursor = None;
    let mut template: Vec<ExactRecord> = Vec::new();
    let t0 = Instant::now();
    while row < n {
        let page = source.list_page(None, 65_536, cursor, true).unwrap();
        let vectors = page.vectors.unwrap();
        let mut recs = Vec::with_capacity(page.records.len());
        let mut floor_recs: Vec<Vec<ExactRecord>> = vec![Vec::new(); floors.len()];
        for (r, v) in page.records.into_iter().zip(vectors) {
            if row >= n {
                break;
            }
            let p = rows[row];
            if template.len() < tail {
                template.push(ExactRecord {
                    id: String::new(),
                    doc_id: None,
                    vector: v.clone(),
                    payload: json!(null),
                    sparse: None,
                });
            }
            let rec = ExactRecord {
                id: r.id,
                doc_id: None,
                vector: v,
                payload: payload(row, p),
                sparse: None,
            };
            for (f, &k) in floor_of.iter().enumerate() {
                if p.0 == k || p.1 == Some(k) {
                    floor_recs[f].push(rec.clone());
                }
            }
            recs.push(rec);
            row += 1;
        }
        store.upsert_exact(recs).unwrap();
        for (f, fr) in floors.iter().zip(floor_recs) {
            if !fr.is_empty() {
                f.upsert_exact(fr).unwrap();
            }
        }
        cursor = page.next;
        if cursor.is_none() {
            break;
        }
    }
    drop(source);
    let n = row;
    for f in &floors {
        f.compact().unwrap();
    }
    let copy_s = t0.elapsed().as_secs_f64();
    println!(
        "### cluster_by: n={n}, d={dim}, {n_tenants} tenants Zipf({zipf_s}), shared={shared}, {} queries x {reps}, threads={}\n",
        queries.len(),
        if threads.is_none() { "pool" } else { "inline" }
    );
    println!("copy (+ floor stores): {copy_s:.1} s");
    let plain = timed_mem(|| store.compact().unwrap());
    println!(
        "compact (insertion order): {:.0} ms, rss {:?} MB, peak {:?} MB",
        plain.0, plain.1, plain.2
    );

    // Probes.
    let mut probes = vec![Probe {
        shape: "unfiltered".into(),
        target: 0,
        ms: vec![n],
        filters: vec![None],
        floor: Vec::new(),
        batch: true,
    }];
    let mut floors = floors.into_iter();
    for (target, ks) in &bands {
        let ms: Vec<usize> = ks.iter().map(|&k| members[k]).collect();
        let tf = |extra: Option<FilterExpr>| -> Vec<Option<FilterExpr>> {
            ks.iter()
                .map(|&k| {
                    Some(match &extra {
                        None => tenant_filter(k),
                        Some(e) => FilterExpr::And {
                            filters: vec![tenant_filter(k), e.clone()],
                        },
                    })
                })
                .collect()
        };
        let mut push = |shape: &str,
                        ms: Vec<usize>,
                        filters: Vec<Option<FilterExpr>>,
                        floor: Vec<VerifiedStore>,
                        batch: bool| {
            probes.push(Probe {
                shape: shape.into(),
                target: *target,
                ms,
                filters,
                floor,
                batch,
            });
        };
        push("tenant", ms.clone(), tf(None), Vec::new(), true);
        push(
            "floor (per-tenant store)",
            ms.clone(),
            vec![None; ks.len()],
            floors.by_ref().take(ks.len()).collect(),
            false,
        );
        push(
            "tenant AND t >= n/2",
            ms.iter().map(|m| m / 2).collect(),
            tf(Some(FilterExpr::Gte {
                key: "t".into(),
                value: json!(n / 2),
            })),
            Vec::new(),
            false,
        );
        push(
            "tenant AND cat < 10",
            ms.iter().map(|m| m / 10).collect(),
            tf(Some(FilterExpr::Lt {
                key: "cat".into(),
                value: json!(10),
            })),
            Vec::new(),
            true,
        );
        push(
            "tenant AND NOT archived",
            ms.iter().map(|m| m * 9 / 10).collect(),
            tf(Some(FilterExpr::Not {
                filter: Box::new(eq("archived", json!(true))),
            })),
            Vec::new(),
            false,
        );
        let ranges: Vec<Option<FilterExpr>> = ms
            .iter()
            .map(|&m| {
                let start = (next(&mut rng) as usize) % (n - m);
                Some(FilterExpr::And {
                    filters: vec![
                        FilterExpr::Gte {
                            key: "t".into(),
                            value: json!(start),
                        },
                        FilterExpr::Lt {
                            key: "t".into(),
                            value: json!(start + m),
                        },
                    ],
                })
            })
            .collect();
        push("t range (no tenant)", ms.clone(), ranges, Vec::new(), false);
    }
    for s in [1u64, 10, 50] {
        probes.push(Probe {
            shape: format!("cat < {s} (no tenant)"),
            target: 0,
            ms: vec![n * s as usize / 100],
            filters: vec![Some(FilterExpr::Lt {
                key: "cat".into(),
                value: json!(s),
            })],
            floor: Vec::new(),
            batch: false,
        });
    }
    let present: Vec<usize> = (0..n_tenants).filter(|&k| members[k] > 0).collect();
    for k in [2usize, 8, 64] {
        let mut ms: Vec<usize> = Vec::new();
        let sets: Vec<FilterExpr> = (0..band)
            .map(|_| {
                let mut set: Vec<usize> = Vec::with_capacity(k);
                while set.len() < k.min(present.len()) {
                    let t = present[(next(&mut rng) as usize) % present.len()];
                    if !set.contains(&t) {
                        set.push(t);
                    }
                }
                ms.push(set.iter().map(|&t| members[t]).sum());
                FilterExpr::In {
                    key: "tenant".into(),
                    values: set.iter().map(|&t| json!(tenant_name(t))).collect(),
                }
            })
            .collect();
        let and = |extra: &FilterExpr| -> Vec<Option<FilterExpr>> {
            sets.iter()
                .map(|f| {
                    Some(FilterExpr::And {
                        filters: vec![f.clone(), extra.clone()],
                    })
                })
                .collect()
        };
        let half = and(&FilterExpr::Gte {
            key: "t".into(),
            value: json!(n / 2),
        });
        let low_cat = and(&FilterExpr::Lt {
            key: "cat".into(),
            value: json!(10),
        });
        for (shape, ms, filters, batch) in [
            (
                "",
                ms.clone(),
                sets.iter().cloned().map(Some).collect(),
                k == 8,
            ),
            (
                " AND t >= n/2",
                ms.iter().map(|m| m / 2).collect(),
                half,
                false,
            ),
            (
                " AND cat < 10",
                ms.iter().map(|m| m / 10).collect(),
                low_cat,
                k == 8,
            ),
        ] {
            probes.push(Probe {
                shape: format!("tenant in {{{k} tenants}}{shape}"),
                target: 0,
                ms,
                filters,
                floor: Vec::new(),
                batch,
            });
        }
    }
    if shared > 0.0 {
        // Pairs sharing documents: `tenant has A AND tenant has B`.
        let mut ms = Vec::new();
        let mut seen = Vec::new();
        for &(a, b, _, _) in &rows {
            if let Some(b) = b
                && seen.len() < band
                && !seen.contains(&(a, b))
            {
                seen.push((a, b));
            }
        }
        let filters = seen
            .iter()
            .map(|&(a, b)| {
                ms.push(
                    rows.iter()
                        .filter(|r| (r.0, r.1) == (a, Some(b)) || (r.0, r.1) == (b, Some(a)))
                        .count(),
                );
                Some(FilterExpr::And {
                    filters: vec![tenant_filter(a), tenant_filter(b)],
                })
            })
            .collect();
        if !seen.is_empty() {
            probes.push(Probe {
                shape: "tenant A AND tenant B (shared docs)".into(),
                target: 0,
                ms,
                filters,
                floor: Vec::new(),
                batch: false,
            });
        }
    }

    let before: Vec<Measured> = probes
        .iter()
        .map(|p| measure(&store, p, &queries, reps, threads))
        .collect();

    let clustered = timed_mem(|| store.cluster_by(Some("tenant")).unwrap());
    println!(
        "cluster_by(\"tenant\"): {:.0} ms, rss {:?} MB, peak {:?} MB",
        clustered.0, clustered.1, clustered.2
    );
    let again = timed_mem(|| store.compact().unwrap());
    println!(
        "compact (clustered, already sorted): {:.0} ms, rss {:?} MB, peak {:?} MB\n",
        again.0, again.1, again.2
    );

    let after: Vec<Measured> = probes
        .iter()
        .map(|p| measure(&store, p, &queries, reps, threads))
        .collect();
    for (i, (p, (b, a))) in probes.iter().zip(before.iter().zip(&after)).enumerate() {
        assert_eq!(
            b.answers, a.answers,
            "answers differ after cluster_by: {}",
            p.shape
        );
        if !p.floor.is_empty() {
            // The floor probe follows its band's `tenant` probe.
            let tenant = &after[i - 1];
            assert_eq!(
                a.answers[..],
                tenant.answers[..a.answers.len()],
                "per-tenant store answers differ from the tenant filter (target {})",
                p.target
            );
        }
    }

    // Tail: `tail` new rows (vectors of the first rows, fresh ids and payloads), not compacted.
    let recs: Vec<ExactRecord> = template
        .into_iter()
        .enumerate()
        .map(|(i, mut r)| {
            let a = zipf.sample(&mut rng);
            let cat = next(&mut rng) % 100;
            let archived = next(&mut rng).is_multiple_of(10);
            r.id = format!("tail{i:06}");
            r.payload = payload(n + i, (a, None, cat, archived));
            r
        })
        .collect();
    let tail_n = recs.len();
    store.upsert_exact(recs).unwrap();
    let tailed: Vec<Option<Measured>> = probes
        .iter()
        .map(|p| {
            p.floor
                .is_empty()
                .then(|| measure(&store, p, &queries, reps, threads))
        })
        .collect();

    println!(
        "| shape | band m | m (mean) | before p50 | before p99 | after p50 | after p99 | p99 x | eval after | +{tail_n} tail p99 | Q=8 ms/q before / after | Q=256 ms/q before / after |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut json_rows = Vec::new();
    for (i, p) in probes.iter().enumerate() {
        let (b, a, t) = (&before[i], &after[i], &tailed[i]);
        let m_mean = p.ms.iter().sum::<usize>() as f64 / p.ms.len() as f64;
        let fmt2 = |x: &Option<Stat>, y: &Option<Stat>| match (x, y) {
            (Some(x), Some(y)) => format!("{:.4} / {:.4}", x.ms_per_q, y.ms_per_q),
            _ => "-".into(),
        };
        println!(
            "| {} | {} | {:.0} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {} | {} | {} | {} |",
            p.shape,
            p.target,
            m_mean,
            b.single.p50,
            b.single.p99,
            a.single.p50,
            a.single.p99,
            b.single.p99 / a.single.p99,
            a.eval_p50.map_or("-".into(), |e| format!("{e:.3}")),
            t.as_ref()
                .map_or("-".into(), |t| format!("{:.3}", t.single.p99)),
            fmt2(&b.q8, &a.q8),
            fmt2(&b.q256, &a.q256),
        );
        json_rows.push(json!({
            "shape": p.shape,
            "band_m": p.target,
            "ms": p.ms,
            "n_filters": p.filters.len(),
            "before": measured_json(b),
            "after": measured_json(a),
            "tail": t.as_ref().map(measured_json),
        }));
    }
    if let Some(path) = out {
        let doc = json!({
            "bench": "cluster_bench",
            "n": n, "dim": dim, "tenants": n_tenants, "zipf": zipf_s, "shared": shared,
            "queries": queries.len(), "reps": reps, "band": band, "tail": tail_n,
            "threads": if threads.is_none() { "pool" } else { "inline" },
            "rayon_threads": std::env::var("RAYON_NUM_THREADS").ok(),
            "copy_s": copy_s,
            "compact_plain": {"ms": plain.0, "rss_mb": plain.1, "peak_mb": plain.2},
            "cluster_by": {"ms": clustered.0, "rss_mb": clustered.1, "peak_mb": clustered.2},
            "compact_clustered": {"ms": again.0, "rss_mb": again.1, "peak_mb": again.2},
            "bands": bands.iter().map(|(m, ks)| json!({"target": m, "tenants": ks.len()})).collect::<Vec<_>>(),
            "rows": json_rows,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
        println!("\nwrote {path}");
    }
}
