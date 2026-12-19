//! `cluster_by` on a real store: single-query filtered latency before and after clustering by
//! a tenant field, and the cost of the clustering compaction.
//!
//! The exact rows of `--src` (opened read-only, never written) are copied into an in-memory
//! store with a synthetic payload `{"tenant": "tNNNN", "t": row}`: tenants drawn i.i.d. from a
//! Zipf(`--zipf`) law over `--tenants` tenants (so each tenant is scattered), `t` the insertion
//! index (so a `t` range is contiguous before clustering). Both fields are indexed.
//!
//! Probes: `tenant == X` for the tenants whose sizes are closest to each `--m` target, a `t`
//! range of the same size, `tenant == X AND t >= median of X`, and unfiltered. Each probe runs
//! `--nq` queries x `--reps` on the calling thread (`threads = 1`); `p50` / `p99` in ms.
//! Phases: `before` (one compacted Main in insertion order), `after` (`cluster_by("tenant")`;
//! ids and score bits must equal `before`), `tail` (`after` plus `--tail` rows written since,
//! not compacted).
//!
//! ```sh
//! cargo build --release --example cluster_bench -p ultrafine-vec
//! bench/.venv/bin/python bench/run_pinned.py --cores 4 -- target/release/examples/cluster_bench \
//!     --src bench/cache/cloud/arxiv768_1m/store --queries bench/cache/cloud/arxiv768_1m/queries.f32
//! ```

#![allow(clippy::disallowed_methods)] // workload math (Zipf weights), outside the ingest boundary
use std::time::Instant;

use serde_json::json;
use ultrafine_vec::{
    ExactRecord, FieldIndexType, FilterExpr, INLINE, Metric, SearchOptions, VerifiedStore,
};

/// splitmix64
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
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
        let u = (next(rng) >> 11) as f64 / (1u64 << 53) as f64;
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

struct Probe {
    name: String,
    m: usize,
    filter: Option<FilterExpr>,
}

type Answers = Vec<Vec<(String, u64)>>;

/// `(p50, p99, answers)` of `probe` over `queries`.
fn run(
    store: &VerifiedStore,
    probe: &Probe,
    queries: &[f32],
    dim: usize,
    reps: usize,
) -> (f64, f64, Answers) {
    let opts = SearchOptions {
        k: 10,
        filter: probe.filter.clone(),
        threads: INLINE,
        ..Default::default()
    };
    let nq = queries.len() / dim;
    for q in queries.chunks(dim).take(10) {
        std::hint::black_box(store.search(q, &opts).unwrap());
    }
    let mut lat = Vec::with_capacity(nq * reps);
    let mut answers = Vec::with_capacity(nq);
    for rep in 0..reps {
        for q in queries.chunks(dim) {
            let t0 = Instant::now();
            let r = store.search(q, &opts).unwrap();
            lat.push(t0.elapsed().as_secs_f64() * 1e3);
            if rep == 0 {
                answers.push(
                    r.hits
                        .iter()
                        .map(|h| (h.id.clone(), h.score.to_bits()))
                        .collect(),
                );
            }
        }
    }
    lat.sort_by(f64::total_cmp);
    (pct(&lat, 0.5), pct(&lat, 0.99), answers)
}

fn eq(key: &str, v: serde_json::Value) -> FilterExpr {
    FilterExpr::Eq {
        key: key.into(),
        value: v,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
    let src = arg("--src").expect("--src STORE_DIR");
    let queries_path = arg("--queries").expect("--queries PATH");
    let n_tenants: usize = arg("--tenants").map_or(2000, |s| s.parse().unwrap());
    let zipf_s: f64 = arg("--zipf").map_or(1.0, |s| s.parse().unwrap());
    let reps: usize = arg("--reps").map_or(3, |s| s.parse().unwrap());
    let nq: usize = arg("--nq").map_or(100, |s| s.parse().unwrap());
    let tail: usize = arg("--tail").map_or(65_536, |s| s.parse().unwrap());
    let max_rows: usize = arg("--n").map_or(usize::MAX, |s| s.parse().unwrap());
    let targets: Vec<usize> = arg("--m").map_or(vec![256, 1024, 4096, 16384, 65536], |s| {
        s.split(',').map(|x| x.parse().unwrap()).collect()
    });

    let source = VerifiedStore::open_readonly(&src, true).unwrap();
    let dim = source.info().dim.expect("source has a dimension");
    let queries = read_f32(&queries_path);
    let queries = &queries[..queries.len().min(nq * dim)];

    let store =
        VerifiedStore::new("cluster", Some(dim), Metric::Cosine, None, false, false).unwrap();
    store
        .create_payload_index("tenant", FieldIndexType::Keyword)
        .unwrap();
    store
        .create_payload_index("t", FieldIndexType::Integer)
        .unwrap();
    let zipf = Zipf::new(n_tenants, zipf_s);
    let mut rng = 2026u64;
    let mut sizes = vec![0usize; n_tenants];
    let mut row = 0usize;
    let mut cursor = None;
    let mut template: Vec<ExactRecord> = Vec::new();
    let t0 = Instant::now();
    loop {
        let page = source.list_page(None, 65_536, cursor, true).unwrap();
        let vectors = page.vectors.unwrap();
        let mut recs = Vec::with_capacity(page.records.len());
        for (r, v) in page.records.into_iter().zip(vectors) {
            if row >= max_rows {
                break;
            }
            let k = zipf.sample(&mut rng);
            sizes[k] += 1;
            if template.len() < tail {
                template.push(ExactRecord {
                    id: String::new(),
                    doc_id: None,
                    vector: v.clone(),
                    payload: json!(null),
                    sparse: None,
                });
            }
            recs.push(ExactRecord {
                id: r.id,
                doc_id: None,
                vector: v,
                payload: json!({"tenant": format!("t{k:04}"), "t": row}),
                sparse: None,
            });
            row += 1;
        }
        store.upsert_exact(recs).unwrap();
        cursor = page.next;
        if cursor.is_none() || row >= max_rows {
            break;
        }
    }
    drop(source);
    let n = row;
    println!(
        "### cluster_by: n={n}, d={dim}, {n_tenants} tenants Zipf({zipf_s}), {} queries x {reps}, threads=1\n",
        queries.len() / dim
    );
    println!("copy: {:.1} s", t0.elapsed().as_secs_f64());
    let t0 = Instant::now();
    store.compact().unwrap();
    println!(
        "compact (insertion order): {:.0} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );

    // Probes: the tenant closest to each target size, and a `t` range of that size.
    let mut probes = vec![Probe {
        name: "unfiltered".into(),
        m: n,
        filter: None,
    }];
    let mut used = Vec::new();
    for &target in &targets {
        let Some(k) = (0..n_tenants)
            .filter(|k| !used.contains(k) && sizes[*k] > 0)
            .min_by_key(|&k| sizes[k].abs_diff(target))
        else {
            continue;
        };
        used.push(k);
        let m = sizes[k];
        let tenant = format!("t{k:04}");
        probes.push(Probe {
            name: format!("tenant {tenant}"),
            m,
            filter: Some(eq("tenant", json!(tenant))),
        });
        // `tenant AND t >= start`, `start` chosen so about half of the tenant's rows match.
        probes.push(Probe {
            name: format!("tenant {tenant} AND t >= n/2"),
            m: m / 2,
            filter: Some(FilterExpr::And {
                filters: vec![
                    eq("tenant", json!(tenant)),
                    FilterExpr::Gte {
                        key: "t".into(),
                        value: json!(n / 2),
                    },
                ],
            }),
        });
        let start = (next(&mut rng) as usize) % (n - m);
        probes.push(Probe {
            name: format!("t in [{start}, +{m})"),
            m,
            filter: Some(FilterExpr::And {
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
            }),
        });
    }

    let before: Vec<(f64, f64, Answers)> = probes
        .iter()
        .map(|p| run(&store, p, queries, dim, reps))
        .collect();

    let t0 = Instant::now();
    store.cluster_by(Some("tenant")).unwrap();
    println!(
        "cluster_by(\"tenant\"): {:.0} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
    let t0 = Instant::now();
    store.compact().unwrap();
    println!(
        "compact (clustered, already sorted): {:.0} ms\n",
        t0.elapsed().as_secs_f64() * 1e3
    );

    let after: Vec<(f64, f64, Answers)> = probes
        .iter()
        .map(|p| run(&store, p, queries, dim, reps))
        .collect();
    for (p, (b, a)) in probes.iter().zip(before.iter().zip(&after)) {
        assert_eq!(b.2, a.2, "answers differ after cluster_by: {}", p.name);
    }

    // Tail: `tail` new rows (vectors of the first rows, fresh ids and tenants), not compacted.
    let recs: Vec<ExactRecord> = template
        .into_iter()
        .enumerate()
        .map(|(i, mut r)| {
            let k = zipf.sample(&mut rng);
            r.id = format!("tail{i:06}");
            r.payload = json!({"tenant": format!("t{k:04}"), "t": n + i});
            r
        })
        .collect();
    let tail_n = recs.len();
    store.upsert_exact(recs).unwrap();
    let tailed: Vec<(f64, f64, Answers)> = probes
        .iter()
        .map(|p| run(&store, p, queries, dim, reps))
        .collect();

    println!(
        "| probe | m | before p50 | before p99 | after p50 | after p99 | p99 x | +{tail_n} tail p50 | tail p99 |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (i, p) in probes.iter().enumerate() {
        let (b, a, t) = (&before[i], &after[i], &tailed[i]);
        println!(
            "| {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {:.3} | {:.3} |",
            p.name,
            p.m,
            b.0,
            b.1,
            a.0,
            a.1,
            b.1 / a.1,
            t.0,
            t.1
        );
    }
}
