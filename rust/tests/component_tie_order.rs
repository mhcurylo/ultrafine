//! Store search breaks exact-key ties by record id (as a number), never by storage slot, so the
//! same logical records give the same results whatever the insertion order, re-upserts,
//! compaction, checkpoint / reopen or WAL replay.
//!
//! Corpus: `q = e0`. `TOP = 1.5·e0` beats everything; a tie class (`e0 + e1`, identical vectors)
//! sits right below it; fillers point away from `q`. So `k = 2..4` cuts through the tie class,
//! and only the id order can decide who is kept.

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{
    FilterExpr, Metric, RecordId, SearchOptions, SparseVector, StoreSearchResult, UpsertRecord,
    Uuid, VerifiedStore, payload,
};
use ultrafine_vec::{INLINE, Threads};

use crate::common;
use common::mmr_of;
use common::{SearchRows, sparse_of};

/// `parallel` as a thread cap: the whole pool, or inline.
fn threads(parallel: bool) -> Threads {
    if parallel { None } else { INLINE }
}

const DIM: usize = 8;
const N_FILL: usize = 300;
/// The best record; its id is above every other number.
const TOP: u64 = u64::MAX;
/// Tied ids in neither insertion, numeric nor decimal-string order. [`UUID`] ties with them.
const TIES: [u64; 4] = [100, 9, 10, 2];
/// A UUID whose text (`0000…`) sorts before "2" and whose value is above every number.
const UUID: Uuid = Uuid::from_u128(0x0000_0001_0000_4000_8000_0000_0000_0000);

/// The tie class in id order.
fn ties_sorted() -> [RecordId; 5] {
    [2.into(), 9.into(), 10.into(), 100.into(), UUID.into()]
}

/// The first `k` of [`TOP`] and the tie class.
fn best(k: usize) -> Vec<RecordId> {
    std::iter::once(TOP.into())
        .chain(ties_sorted())
        .take(k)
        .collect()
}

fn unit(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[i] = 1.0;
    v
}

fn records() -> Vec<UpsertRecord> {
    let mut out = Vec::new();
    let rec = |id: RecordId, v: Vec<f32>, g: usize, sparse: Option<SparseVector>| {
        UpsertRecord::new(v)
            .with_id(id)
            .with_doc_id(if g == 1 { "D" } else { "x" })
            .with_payload(payload!({ "g": g }))
            .with_sparse(sparse)
    };
    out.push(rec(
        TOP.into(),
        // 1.5·e0: cosine 1, dot 1.5, L2 distance 0.5; the tie class has 0.71 / 1 / 1.
        unit(0).iter().map(|x| x * 1.5).collect(),
        0,
        Some(SparseVector::new(vec![0, 1], vec![9, 9]).unwrap()),
    ));
    for id in TIES.map(RecordId::from).into_iter().chain([UUID.into()]) {
        let mut v = unit(0);
        v[1] = 1.0;
        out.push(rec(
            id,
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
        out.push(rec((1000 + j as u64).into(), v, 2 + j % 3, Some(sp)));
    }
    out
}

fn store_in(order: &[usize]) -> VerifiedStore {
    let s = VerifiedStore::options()
        .name("t")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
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
    let s = VerifiedStore::options()
        .name("t")
        .dim(DIM)
        .metric(metric)
        .in_memory()
        .unwrap();
    fill(&s, order);
    s
}

/// Ids plus score bits, in result order.
fn key(r: &StoreSearchResult) -> Vec<String> {
    r.hits
        .iter()
        .map(|h| {
            format!(
                "{} {:x} {:x}",
                h.id,
                h.score.to_bits(),
                h.raw_score.to_bits()
            )
        })
        .collect()
}

fn ids(r: &StoreSearchResult) -> Vec<RecordId> {
    r.hits.iter().map(|h| h.id).collect()
}

fn opts(k: usize, parallel: bool, filter: Option<FilterExpr>) -> SearchOptions {
    SearchOptions::default()
        .with_k(k)
        .with_threads(threads(parallel))
        .with_filter(filter)
}

fn filters() -> [Option<FilterExpr>; 2] {
    [None, Some(FilterExpr::lt("g", json!(3)))]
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
                        let r = s.search(&q, &opts(k, parallel, filter.clone())).unwrap();
                        assert_eq!(ids(&r), best(k), "{metric:?} k={k}");
                    }
                    // Batch: each result equals the single search.
                    let qs = vec![q.clone(), unit(1), q.clone()];
                    let o = opts(3, parallel, filter.clone());
                    let b = s.search_rows(&qs, &o).unwrap();
                    for (qq, rb) in qs.iter().zip(&b) {
                        assert_eq!(key(rb), key(&s.search(qq, &o).unwrap()));
                    }
                    assert_eq!(ids(&b[0]), best(3));
                }
            }
        }
    }
}

#[test]
fn cosine_quantization_collisions_are_decided_by_id() {
    // Distinct f32 inputs (power-of-two scales) with identical unit codes: exact cosine ties.
    let s = VerifiedStore::options()
        .name("t")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let mut v = unit(0);
    v[1] = 1.0;
    let mk =
        |id: u64, scale: f32| UpsertRecord::new(v.iter().map(|x| x * scale).collect()).with_id(id);
    for (id, sc) in [(30, 1.0f32), (4, 4.0), (3, 0.5)] {
        s.upsert(vec![mk(id, sc)]).unwrap();
    }
    let r = s.search(&unit(0), &opts(1, false, None)).unwrap();
    assert_eq!(ids(&r), [3.into()]);
    let r = s.search(&unit(0), &opts(2, true, None)).unwrap();
    assert_eq!(ids(&r), [3.into(), 4.into()]);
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
                    let o = opts(k, true, filter.clone());
                    let first = key(&stores[0].search(q, &o).unwrap());
                    for s in &stores[1..] {
                        assert_eq!(key(&s.search(q, &o).unwrap()), first);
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
    let want2 = best(2);
    {
        let s = VerifiedStore::options()
            .name("t")
            .dim(DIM)
            .metric(Metric::Cosine)
            .mmap(false)
            .open_or_create(tmp.path())
            .unwrap();
        fill(&s, &(0..records().len()).collect::<Vec<_>>());
        // Move 2 (the tied winner) past every other tie: a payload-only re-upsert.
        let mut b = records()
            .into_iter()
            .find(|r| r.id == Some(2.into()))
            .unwrap();
        b.payload = payload!({"g": 1, "v": 2});
        s.upsert(vec![b]).unwrap();
        assert_eq!(ids(&s.search(&q, &opts(2, false, None)).unwrap()), want2);
        s.compact().unwrap();
        assert_eq!(ids(&s.search(&q, &opts(2, false, None)).unwrap()), want2);
        s.checkpoint().unwrap();
        // A post-checkpoint re-upsert of 9 lives only in the WAL: replayed on reopen.
        let mut m = records()
            .into_iter()
            .find(|r| r.id == Some(9.into()))
            .unwrap();
        m.payload = payload!({"g": 1, "v": 3});
        s.upsert(vec![m]).unwrap();
        assert_eq!(ids(&s.search(&q, &opts(3, false, None)).unwrap()), best(3));
    }
    let s = VerifiedStore::options()
        .name("t")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(tmp.path())
        .unwrap();
    assert_eq!(ids(&s.search(&q, &opts(3, true, None)).unwrap()), best(3));
    assert_eq!(ids(&s.search(&q, &opts(2, true, None)).unwrap()), best(2));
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
                    &SearchOptions::default()
                        .with_k(3)
                        .with_dedup_by_doc_id(true),
                )
                .unwrap();
            // Every other record has doc_id "x" (kept once, by `TOP`).
            assert_eq!(ids(&dd), best(2));
            // A threshold that keeps the tie class: over-fetch with ties at the fetch edge.
            let th = s
                .search(
                    &q,
                    &SearchOptions::default().with_k(3).with_score_threshold(0.5),
                )
                .unwrap();
            assert_eq!(ids(&th), best(3));
            let mmr = s
                .search_mmr(&q, &mmr_of(&opts(3, false, None), 6, 1.0))
                .unwrap();
            (key(&dd), key(&th), key(&mmr))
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
                .search_sparse(&q, &sparse_of(&SearchOptions::default().with_k(k)))
                .unwrap();
            let got: Vec<RecordId> = r.hits.iter().map(|h| h.id).collect();
            assert_eq!(got, best(k), "k={k}");
        }
        let all = s
            .search_sparse(&q, &sparse_of(&SearchOptions::default().with_k(50)))
            .unwrap();
        let t: Vec<(RecordId, u64)> = all.hits.iter().map(|h| (h.id, h.score)).collect();
        match &first {
            None => first = Some(t),
            Some(f) => assert_eq!(&t, f),
        }
    }
}
