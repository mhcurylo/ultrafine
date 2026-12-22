//! Roadmap 16: cross-architecture golden search fixture. Every CI architecture (x86_64 with
//! its AVX2 / AVX-512 tiers, aarch64 NEON) must produce bit-identical search results: hit ids,
//! score and raw-score bits, and every certificate field (sure winners, boundary, exact reads,
//! pruned, boundary-empty flag, tau, sigma). The input is exact dyadic floats from integer PRNG bits
//! (no libm), so ingest is identical everywhere; the 16a golden `state_hash` pins that part.
//! Changing a golden value means search semantics changed: update deliberately.
//!
//! MMR re-ranks its candidate pool in f64 (D-022's one float exception). Rust never contracts
//! float expressions into FMA and `sqrt` / `/` are correctly rounded, so it should be bit-identical
//! too; `golden_mmr_transcript` checks that rather than assuming it.

use crate::common;
use common::SearchRows;
use common::ids::{IdName, rid};
use common::mmr_of;
use serde_json::json;
use ultrafine_vec::{
    FilterExpr, Metric, SearchOptions, StoreSearchResult, UpsertRecord, VerifiedStore, payload,
};
use ultrafine_vec::{INLINE, Threads, UltrafineError};

/// `parallel` as a thread cap: the whole pool, or inline.
fn threads(parallel: bool) -> Threads {
    if parallel { None } else { INLINE }
}

const DIM: usize = 40;
const N: usize = 9_000;

fn lcg(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
}

/// Clustered docs (so pruning, boundaries and near-ties all occur) with power-of-two scales.
fn corpus() -> Vec<Vec<f32>> {
    let mut s = 11u64;
    let centres: Vec<Vec<f32>> = (0..12)
        .map(|_| (0..DIM).map(|_| lcg(&mut s)).collect())
        .collect();
    (0..N)
        .map(|i| {
            let scale = [0.25f32, 1.0, 4.0, 64.0][i % 4];
            let c = &centres[i % centres.len()];
            c.iter()
                .map(|&x| (x + 0.125 * lcg(&mut s)) * scale)
                .collect()
        })
        .collect()
}

fn queries() -> Vec<Vec<f32>> {
    let mut s = 23u64;
    (0..6)
        .map(|i| {
            let scale = [0.5f32, 2.0, 32.0][i % 3];
            (0..DIM).map(|_| lcg(&mut s) * scale).collect()
        })
        .collect()
}

fn store(metric: Metric) -> VerifiedStore {
    let s = VerifiedStore::options()
        .name("x")
        .metric(metric)
        .in_memory()
        .unwrap();
    s.upsert(
        corpus()
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                UpsertRecord::new(v)
                    .with_id(rid(format!("d{i:05}")))
                    .with_payload(payload!({"g": i % 7}))
            })
            .collect(),
    )
    .unwrap();
    s
}

fn line(r: &StoreSearchResult) -> String {
    let c = &r.cert;
    let mut out = format!(
        "cert k={} n={} sw={} b={} reads={} pruned={} zr={} tau={} sigma={}\n",
        c.k,
        c.total_docs,
        c.sure_winners_count,
        c.boundary_rescore_count,
        c.exact_reads_performed,
        c.pruned_count,
        c.boundary_empty,
        c.tau,
        c.sigma
    );
    for h in &r.hits {
        out += &format!(
            "  {} {:016x} {:016x}\n",
            h.id.name(),
            h.score.to_bits(),
            h.raw_score.to_bits()
        );
    }
    out
}

/// The full transcript for one metric: single queries and batches, filtered and unfiltered,
/// k in {1, 10, 50}. Serial and parallel must agree, so only one copy
/// is kept.
fn transcript(metric: Metric) -> String {
    let s = store(metric);
    let qs = queries();
    let mut out = String::new();
    for filter in [None, Some(FilterExpr::eq("g", json!(3)))] {
        for k in [1usize, 10, 50] {
            let opts = |parallel| {
                SearchOptions::default()
                    .with_k(k)
                    .with_filter(filter.clone())
                    .with_threads(threads(parallel))
            };
            out += &format!("== {filter:?} k={k}\n");
            for q in &qs {
                let a = line(&s.search(q, &opts(false)).unwrap());
                let b = line(&s.search(q, &opts(true)).unwrap());
                assert_eq!(a, b, "{metric:?}: parallel differs from serial");
                out += &a;
            }
            let batch: Vec<String> = s
                .search_rows(&qs, &opts(true))
                .unwrap()
                .iter()
                .map(line)
                .collect();
            let serial: Vec<String> = s
                .search_rows(&qs, &opts(false))
                .unwrap()
                .iter()
                .map(line)
                .collect();
            assert_eq!(batch, serial, "{metric:?}: parallel batch differs");
            out += "batch\n";
            out += &batch.concat();
        }
    }
    out
}

#[test]
fn golden_search_transcript() {
    let got: Vec<String> = [Metric::Cosine, Metric::Dot, Metric::L2]
        .into_iter()
        .map(|m| {
            let t = transcript(m);
            blake3::hash(t.as_bytes()).to_hex().to_string()
        })
        .collect();
    if got != GOLDEN {
        // Print the transcripts so a CI diff between architectures is readable.
        for m in [Metric::Cosine, Metric::Dot, Metric::L2] {
            eprintln!("---- {m:?}\n{}", transcript(m));
        }
    }
    assert_eq!(got, GOLDEN, "golden search transcript changed: {got:#?}");
}

const GOLDEN: [&str; 3] = [
    "666f2465740a64dd142cc5ee83e22eaba0e54fad9d42e02a64c6688a3e438d76",
    "05da8c36dca1b5bae8234356d4d5dfa036aa6cff20e84069967cb042a6b99425",
    "ee519f3893884464dba1fcf70a14b935488b13172899d376e7dd7ce69ea292a1",
];

/// MMR transcript (cosine stores only): filtered and unfiltered, several `lambda_mult` values
/// (including the pure-relevance and pure-diversity ends) and `fetch_k` pool sizes.
fn mmr_transcript() -> String {
    let s = store(Metric::Cosine);
    let qs = queries();
    let mut out = String::new();
    for filter in [None, Some(FilterExpr::eq("g", json!(3)))] {
        for (k, fetch_k) in [(5usize, 20usize), (10, 50), (20, 200)] {
            for lambda in [0.0f32, 0.3, 0.5, 0.9, 1.0] {
                let opts = |parallel| {
                    SearchOptions::default()
                        .with_k(k)
                        .with_filter(filter.clone())
                        .with_threads(threads(parallel))
                };
                out += &format!("== {filter:?} k={k} fetch_k={fetch_k} lambda={lambda}\n");
                for q in &qs {
                    let a = line(
                        &s.search_mmr(q, &mmr_of(&opts(false), fetch_k, lambda))
                            .unwrap(),
                    );
                    let b = line(
                        &s.search_mmr(q, &mmr_of(&opts(true), fetch_k, lambda))
                            .unwrap(),
                    );
                    assert_eq!(a, b, "parallel MMR differs from serial");
                    out += &a;
                }
            }
        }
    }
    out
}

#[test]
fn golden_mmr_transcript() {
    let t = mmr_transcript();
    let got = blake3::hash(t.as_bytes()).to_hex().to_string();
    if got != GOLDEN_MMR {
        eprintln!("---- MMR\n{t}");
    }
    assert_eq!(got, GOLDEN_MMR, "golden MMR transcript changed");
}

#[test]
fn mmr_rejects_dot_and_l2_stores() {
    for metric in [Metric::Dot, Metric::L2] {
        let s = VerifiedStore::options()
            .name("x")
            .dim(DIM)
            .metric(metric)
            .in_memory()
            .unwrap();
        let err = s
            .search_mmr(&queries()[0], &mmr_of(&SearchOptions::default(), 20, 0.5))
            .unwrap_err();
        assert!(
            matches!(&err, UltrafineError::InvalidParameter(m) if m.contains("cosine store")),
            "{metric:?}: {err:?}"
        );
    }
}

const GOLDEN_MMR: &str = "c4bfeeaa2f4f4a323373708d7691d0e9c5aa1865b6ce4f13f090ceb4b11be13a";
