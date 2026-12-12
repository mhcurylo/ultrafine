//! Roadmap 16: cross-architecture golden search fixture. Every CI architecture (x86_64 with
//! its AVX2 / AVX-512 tiers, aarch64 NEON) must produce bit-identical search results: hit ids,
//! score and raw-score bits, and every certificate field (sure winners, boundary, exact reads,
//! pruned, zero-read flag, tau, sigma). The input is exact dyadic floats from integer PRNG bits
//! (no libm), so ingest is identical everywhere; the 16a golden `state_hash` pins that part.
//! Changing a golden value means search semantics changed: update deliberately.

use serde_json::json;
use ultrafine_vec::{
    FilterExpr, Metric, SearchOptions, StoreSearchResult, UpsertRecord, VerifiedStore,
};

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
    let s = VerifiedStore::new("x", None, metric, None, false, false).unwrap();
    s.upsert(
        corpus()
            .into_iter()
            .enumerate()
            .map(|(i, v)| UpsertRecord {
                id: Some(format!("d{i:05}")),
                doc_id: None,
                vector: v,
                payload: json!({"g": i % 7}),
                sparse: None,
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
        c.certified_zero_read,
        c.tau,
        c.sigma
    );
    for h in &r.hits {
        out += &format!(
            "  {} {:016x} {:016x}\n",
            h.id,
            h.score.to_bits(),
            h.raw_score.to_bits()
        );
    }
    out
}

/// The full transcript for one metric: single queries and batches, filtered and unfiltered,
/// k in {1, 10, 50}, ordered and unordered. Serial and parallel must agree, so only one copy
/// is kept.
fn transcript(metric: Metric) -> String {
    let s = store(metric);
    let qs = queries();
    let mut out = String::new();
    for filter in [
        None,
        Some(FilterExpr::Eq {
            key: "g".into(),
            value: json!(3),
        }),
    ] {
        for k in [1usize, 10, 50] {
            for ordered in [true, false] {
                let opts = |parallel| SearchOptions {
                    k,
                    filter: filter.clone(),
                    ordered,
                    parallel,
                    ..SearchOptions::default()
                };
                out += &format!("== {filter:?} k={k} ordered={ordered}\n");
                for q in &qs {
                    let a = line(&s.search(q, &opts(false)).unwrap());
                    let b = line(&s.search(q, &opts(true)).unwrap());
                    assert_eq!(a, b, "{metric:?}: parallel differs from serial");
                    out += &a;
                }
                let batch: Vec<String> = s
                    .search_batch(&qs, &opts(true))
                    .unwrap()
                    .iter()
                    .map(line)
                    .collect();
                let serial: Vec<String> = s
                    .search_batch(&qs, &opts(false))
                    .unwrap()
                    .iter()
                    .map(line)
                    .collect();
                assert_eq!(batch, serial, "{metric:?}: parallel batch differs");
                out += "batch\n";
                out += &batch.concat();
            }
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
    "d03a036aa480cf26695071ccf878b646df7422112ff37a746f91c07b33344743",
    "03da45ac8c0b8b258434247baa27ca86006615ca4d251b9ec68f70a6663fa628",
    "971c38d33336849cd8d072089d4dd1486453d627dd07a4f46101252b7523ce88",
];
