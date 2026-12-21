//! A store whose rows sit in many Delta parts must answer every search kind exactly as the same
//! store after `compact()` (one Main part): same ids, same score bits, for every metric, with
//! deletes, overwrites, filters, batches, MMR and hybrid.

#![allow(clippy::disallowed_methods)] // workload math, outside the ingest boundary
use serde_json::json;
use ultrafine_vec::{
    FilterExpr, INLINE, Metric, SearchOptions, SparseVector, StoreSearchResult, UpsertRecord,
    VerifiedStore,
};

mod common;
use common::{SearchRows, hybrid_of};

const DIM: usize = 40;

fn lcg(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
}

fn record(i: usize, s: &mut u64, version: u32) -> UpsertRecord {
    let sc = [0.01f32, 1.0, 30.0][i % 3];
    let mut vector: Vec<f32> = (0..DIM).map(|_| lcg(s) * sc).collect();
    if i.is_multiple_of(17) {
        // Duplicate direction and norm: equal keys order by id.
        vector = (0..DIM).map(|d| d as f32 - 7.0).collect();
    }
    let sparse = (!i.is_multiple_of(4))
        .then(|| SparseVector::new(vec![(i % 7) as u32, 9], vec![(i % 5 + 1) as u16, 2]).unwrap());
    UpsertRecord {
        id: Some(format!("r{i:05}")),
        doc_id: None,
        vector,
        payload: json!({"g": i % 5, "v": version}),
        sparse,
    }
}

/// Rows written in batches of 1..=37 (many Delta parts, one fold past 4096 rows), with
/// overwrites and deletes interleaved.
fn build(metric: Metric, n: usize) -> VerifiedStore {
    let store = VerifiedStore::options()
        .name("d")
        .metric(metric)
        .in_memory()
        .unwrap();
    let mut s = 11u64;
    let mut i = 0;
    let mut step = 1;
    while i < n {
        let end = (i + step).min(n);
        store
            .upsert((i..end).map(|j| record(j, &mut s, 0)).collect())
            .unwrap();
        if i.is_multiple_of(5) && i > 0 {
            store.upsert(vec![record(i / 2, &mut s, 1)]).unwrap();
            store.delete(&[format!("r{:05}", i / 3)]).unwrap();
        }
        i = end;
        step = step % 37 + 1;
    }
    store
}

fn hits(r: &StoreSearchResult) -> Vec<(String, u64)> {
    r.hits
        .iter()
        .map(|h| (h.id.clone(), h.score.to_bits()))
        .collect()
}

fn check(metric: Metric, n: usize) {
    let delta = build(metric, n);
    let main = build(metric, n);
    main.compact().unwrap();
    let mut s = 99u64;
    let mut queries: Vec<Vec<f32>> = (0..6)
        .map(|_| (0..DIM).map(|_| lcg(&mut s)).collect())
        .collect();
    queries.push((0..DIM).map(|d| d as f32 - 7.0).collect());
    let sq = SparseVector::new(vec![2, 9], vec![3, 1]).unwrap();
    for filter in [
        None,
        Some(FilterExpr::Eq {
            key: "g".into(),
            value: json!(2),
        }),
    ] {
        for threads in [INLINE, None] {
            for k in [1usize, 10, 100] {
                let opts = SearchOptions {
                    k,
                    filter: filter.clone(),
                    threads,
                    ..SearchOptions::default()
                };
                let ctx = format!("{metric:?} n{n} k{k} {filter:?} {threads:?}");
                for q in &queries {
                    let a = delta.search(q, &opts).unwrap();
                    let b = main.search(q, &opts).unwrap();
                    assert_eq!(hits(&a), hits(&b), "search {ctx}");
                    if metric == Metric::Cosine {
                        let a = delta.search_mmr(q, 3 * k, 0.6, &opts).unwrap();
                        let b = main.search_mmr(q, 3 * k, 0.6, &opts).unwrap();
                        assert_eq!(hits(&a), hits(&b), "mmr {ctx}");
                        let a = delta
                            .search_hybrid(q, &sq, &hybrid_of(&opts, 3, 5))
                            .unwrap();
                        let b = main.search_hybrid(q, &sq, &hybrid_of(&opts, 3, 5)).unwrap();
                        let ids = |r: Vec<(String, f64)>| -> Vec<(String, u64)> {
                            r.into_iter().map(|(i, s)| (i, s.to_bits())).collect()
                        };
                        let a: Vec<(String, f64)> =
                            a.hits.iter().map(|h| (h.id.clone(), h.score)).collect();
                        let b: Vec<(String, f64)> =
                            b.hits.iter().map(|h| (h.id.clone(), h.score)).collect();
                        assert_eq!(ids(a), ids(b), "hybrid {ctx}");
                    }
                }
                let a = delta.search_rows(&queries, &opts).unwrap();
                let b = main.search_rows(&queries, &opts).unwrap();
                for (x, y) in a.iter().zip(&b) {
                    assert_eq!(hits(x), hits(y), "batch {ctx}");
                }
            }
        }
    }
    assert_eq!(delta.info().count, main.info().count);
}

#[test]
fn delta_parts_answer_like_one_main() {
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        check(metric, 700);
        check(metric, 5000);
    }
}
