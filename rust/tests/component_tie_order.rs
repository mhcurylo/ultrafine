//! Roadmap 16c: store search breaks exact-key ties by record id (`str` byte order), never by
//! storage slot, so the same logical records give the same results whatever the insertion
//! order, re-upserts, compaction, checkpoint / reopen or WAL replay.
//!
//! Corpus: `q = e0`. `top = 1.5·e0` beats everything; a tie class (`e0 + e1`, identical vectors)
//! with ids in mixed case and non-ASCII sits right below it; fillers point away from `q`. So
//! `k = 2..4` cuts through the tie class, and only the id order can decide who is kept.

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{
    FilterExpr, Metric, SearchOptions, SparseVector, StoreSearchResult, UpsertRecord, VerifiedStore,
};

const DIM: usize = 8;
const N_FILL: usize = 300;
/// Tied ids, mixed case and non-ASCII, in neither insertion nor byte order.
const TIES: [&str; 5] = ["é", "m", "B", "ä", "z"];
/// `TIES` in `str` byte order: "B" 0x42 < "m" 0x6d < "z" 0x7a < "ä" 0xc3a4 < "é" 0xc3a9.
const TIES_SORTED: [&str; 5] = ["B", "m", "z", "ä", "é"];

fn unit(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[i] = 1.0;
    v
}

fn records() -> Vec<UpsertRecord> {
    let mut out = Vec::new();
    let rec = |id: String, v: Vec<f32>, g: usize, sparse: Option<SparseVector>| UpsertRecord {
        id: Some(id),
        doc_id: Some(if g == 1 { "D".into() } else { "x".into() }),
        vector: v,
        payload: json!({ "g": g }),
        sparse,
    };
    out.push(rec(
        "top".into(),
        // 1.5·e0: cosine 1, dot 1.5, L2 distance 0.5; the tie class has 0.71 / 1 / 1.
        unit(0).iter().map(|x| x * 1.5).collect(),
        0,
        Some(SparseVector::new(vec![0, 1], vec![9, 9]).unwrap()),
    ));
    for id in TIES {
        let mut v = unit(0);
        v[1] = 1.0;
        out.push(rec(
            (*id).into(),
            v,
            1,
            Some(SparseVector::new(vec![0, 1], vec![5, 5]).unwrap()),
        ));
    }
    for j in 0..N_FILL {
        let mut v = vec![0.0; DIM];
        v[0] = -1.0 - (j % 5) as f32;
        v[2 + j % 6] = 0.25 * (1 + j % 3) as f32;
        let sp = SparseVector::new(vec![0, 7], vec![1 + (j % 3) as u16, 1]).unwrap();
        out.push(rec(format!("f{j:04}"), v, 2 + j % 3, Some(sp)));
    }
    out
}

fn store_in(order: &[usize]) -> VerifiedStore {
    let s = VerifiedStore::new("t", Some(DIM), Metric::Cosine, None, false, false).unwrap();
    fill(&s, order);
    s
}

fn fill(s: &VerifiedStore, order: &[usize]) {
    let recs = records();
    // One call per record: slots follow `order`.
    for &i in order {
        s.upsert(vec![recs[i].clone()]).unwrap();
    }
}

fn orders() -> Vec<Vec<usize>> {
    let n = records().len();
    let asc: Vec<usize> = (0..n).collect();
    let desc: Vec<usize> = (0..n).rev().collect();
    let mut shuf = asc.clone();
    let mut s = 7u64;
    for i in (1..n).rev() {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        shuf.swap(i, ((s >> 33) % (i as u64 + 1)) as usize);
    }
    vec![asc, desc, shuf]
}

fn metric_store(metric: Metric, order: &[usize]) -> VerifiedStore {
    let s = VerifiedStore::new("t", Some(DIM), metric, None, false, false).unwrap();
    fill(&s, order);
    s
}

/// Ordered mode: ids plus score bits. Set mode: the sorted id set.
fn key(r: &StoreSearchResult, ordered: bool) -> Vec<String> {
    let mut v: Vec<String> = r
        .hits
        .iter()
        .map(|h| {
            if ordered {
                format!(
                    "{} {:x} {:x}",
                    h.id,
                    h.score.to_bits(),
                    h.raw_score.to_bits()
                )
            } else {
                h.id.clone()
            }
        })
        .collect();
    if !ordered {
        v.sort();
    }
    v
}

fn ids(r: &StoreSearchResult) -> Vec<&str> {
    r.hits.iter().map(|h| h.id.as_str()).collect()
}

fn opts(k: usize, ordered: bool, parallel: bool, filter: Option<FilterExpr>) -> SearchOptions {
    SearchOptions {
        k,
        ordered,
        parallel,
        filter,
        ..SearchOptions::default()
    }
}

fn filters() -> [Option<FilterExpr>; 2] {
    [
        None,
        Some(FilterExpr::Lt {
            key: "g".into(),
            value: json!(3),
        }),
    ]
}

#[test]
fn boundary_ties_go_to_the_smallest_id_for_every_metric_and_mode() {
    let q = unit(0);
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        for order in orders() {
            let s = metric_store(metric, &order);
            for filter in filters() {
                for parallel in [false, true] {
                    for k in 1..=6 {
                        let want: Vec<&str> =
                            std::iter::once("top").chain(TIES_SORTED).take(k).collect();
                        let r = s
                            .search(&q, &opts(k, true, parallel, filter.clone()))
                            .unwrap();
                        assert_eq!(ids(&r), want, "{metric:?} k={k} ordered");
                        let u = s
                            .search(&q, &opts(k, false, parallel, filter.clone()))
                            .unwrap();
                        let mut got = ids(&u);
                        got.sort_unstable();
                        let mut want_set = want.clone();
                        want_set.sort_unstable();
                        assert_eq!(got, want_set, "{metric:?} k={k} set");
                    }
                    // Batch: each result equals the single search.
                    let qs = vec![q.clone(), unit(1), q.clone()];
                    for ordered in [true, false] {
                        let o = opts(3, ordered, parallel, filter.clone());
                        let b = s.search_batch(&qs, &o).unwrap();
                        for (qq, rb) in qs.iter().zip(&b) {
                            assert_eq!(key(rb, ordered), key(&s.search(qq, &o).unwrap(), ordered));
                        }
                        assert_eq!(
                            key(&b[0], ordered),
                            if ordered {
                                key(&s.search(&q, &o).unwrap(), true)
                            } else {
                                let mut w = vec!["B".to_string(), "m".into(), "top".into()];
                                w.sort();
                                w
                            }
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cosine_quantization_collisions_are_decided_by_id() {
    // Distinct f32 inputs (power-of-two scales) with identical unit codes: exact cosine ties.
    let s = VerifiedStore::new("t", Some(DIM), Metric::Cosine, None, false, false).unwrap();
    let mut v = unit(0);
    v[1] = 1.0;
    let mk = |id: &str, scale: f32| UpsertRecord {
        id: Some(id.into()),
        doc_id: None,
        vector: v.iter().map(|x| x * scale).collect(),
        payload: json!({}),
        sparse: None,
    };
    for (id, sc) in [("c", 1.0f32), ("b", 4.0), ("a", 0.5)] {
        s.upsert(vec![mk(id, sc)]).unwrap();
    }
    let r = s.search(&unit(0), &opts(1, true, false, None)).unwrap();
    assert_eq!(ids(&r), ["a"]);
    let r = s.search(&unit(0), &opts(2, true, true, None)).unwrap();
    assert_eq!(ids(&r), ["a", "b"]);
}

#[test]
fn insert_order_does_not_change_state_hash_or_results() {
    let qs: Vec<Vec<f32>> = vec![
        unit(0),
        unit(1),
        {
            let mut v = unit(0);
            v[2] = -0.5;
            v
        },
        vec![-1.0; DIM],
    ];
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let stores: Vec<VerifiedStore> = orders().iter().map(|o| metric_store(metric, o)).collect();
        let h0 = stores[0].state_hash(None).unwrap();
        for s in &stores[1..] {
            assert_eq!(s.state_hash(None).unwrap(), h0);
        }
        for q in &qs {
            for filter in filters() {
                for k in [1usize, 3, 7, 40] {
                    for ordered in [true, false] {
                        let o = opts(k, ordered, true, filter.clone());
                        let first = key(&stores[0].search(q, &o).unwrap(), ordered);
                        for s in &stores[1..] {
                            assert_eq!(key(&s.search(q, &o).unwrap(), ordered), first);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn re_upsert_compact_reopen_and_replay_keep_the_id_order() {
    let tmp = TempDir::new().unwrap();
    let q = unit(0);
    let want2 = ["top", "B"];
    {
        let s =
            VerifiedStore::open_or_create("t", tmp.path(), Some(DIM), Metric::Cosine, true, false)
                .unwrap();
        fill(&s, &(0..records().len()).collect::<Vec<_>>());
        // Move "B" (the tied winner) past every other tie: a payload-only re-upsert.
        let mut b = records()
            .into_iter()
            .find(|r| r.id.as_deref() == Some("B"))
            .unwrap();
        b.payload = json!({"g": 1, "v": 2});
        s.upsert(vec![b]).unwrap();
        assert_eq!(
            ids(&s.search(&q, &opts(2, true, false, None)).unwrap()),
            want2
        );
        s.compact().unwrap();
        assert_eq!(
            ids(&s.search(&q, &opts(2, true, false, None)).unwrap()),
            want2
        );
        s.checkpoint().unwrap();
        // A post-checkpoint re-upsert of "m" lives only in the WAL: replayed on reopen.
        let mut m = records()
            .into_iter()
            .find(|r| r.id.as_deref() == Some("m"))
            .unwrap();
        m.payload = json!({"g": 1, "v": 3});
        s.upsert(vec![m]).unwrap();
        assert_eq!(
            ids(&s.search(&q, &opts(3, true, false, None)).unwrap()),
            ["top", "B", "m"]
        );
    }
    let s = VerifiedStore::open_or_create("t", tmp.path(), Some(DIM), Metric::Cosine, true, false)
        .unwrap();
    assert_eq!(
        ids(&s.search(&q, &opts(3, true, true, None)).unwrap()),
        ["top", "B", "m"]
    );
    assert_eq!(
        ids(&s.search(&q, &opts(2, false, true, None)).unwrap()).len(),
        2
    );
}

#[test]
fn dedup_threshold_and_mmr_follow_the_id_order() {
    let q = unit(0);
    let results: Vec<_> = orders()
        .iter()
        .map(|o| {
            let s = store_in(o);
            // All ties share doc_id "D": dedup keeps the smallest id.
            let dd = s
                .search(
                    &q,
                    &SearchOptions {
                        k: 3,
                        dedup_by_doc_id: true,
                        ..SearchOptions::default()
                    },
                )
                .unwrap();
            // Every other record has doc_id "x" (kept once, by "top").
            assert_eq!(ids(&dd), ["top", "B"]);
            // A threshold that keeps the tie class: over-fetch with ties at the fetch edge.
            let th = s
                .search(
                    &q,
                    &SearchOptions {
                        k: 3,
                        score_threshold: Some(0.5),
                        ..SearchOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(ids(&th), ["top", "B", "m"]);
            let mmr = s
                .search_mmr(&q, 6, 1.0, &opts(3, true, false, None))
                .unwrap();
            (key(&dd, true), key(&th, true), key(&mmr, true))
        })
        .collect();
    for r in &results[1..] {
        assert_eq!(r, &results[0]);
    }
}

#[test]
fn sparse_ties_go_to_the_smallest_id() {
    let q = SparseVector::new(vec![0, 1], vec![1, 1]).unwrap();
    let mut first = None;
    for order in orders() {
        let s = store_in(&order);
        for k in 1..=6 {
            let r = s
                .search_sparse(
                    &q,
                    &SearchOptions {
                        k,
                        ..SearchOptions::default()
                    },
                )
                .unwrap();
            let got: Vec<&str> = r.hits.iter().map(|h| h.id.as_str()).collect();
            let want: Vec<&str> = std::iter::once("top").chain(TIES_SORTED).take(k).collect();
            assert_eq!(got, want, "k={k}");
        }
        let all = s
            .search_sparse(
                &q,
                &SearchOptions {
                    k: 50,
                    ..SearchOptions::default()
                },
            )
            .unwrap();
        let t: Vec<(String, u64)> = all.hits.iter().map(|h| (h.id.clone(), h.score)).collect();
        match &first {
            None => first = Some(t),
            Some(f) => assert_eq!(&t, f),
        }
    }
}
