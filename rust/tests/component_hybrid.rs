//! D-042: `search_hybrid` equals brute force over the exact key `w_d·D + w_s·S_REF²·S`
//! (D: exact `INT16`-ref dot, S: exact sparse score) with (key desc, id asc), across filters,
//! TTL, deletes, overwrites, compaction, tie policies and extreme weights.

use std::sync::Arc;
use ultrafine_vec::{INLINE, Threads};

use serde_json::{Value, json};
use ultrafine_vec::{
    FilterExpr, ManualClock, Metric, S_REF, SearchOptions, SparseVector, UltrafineError,
    UpsertRecord, VerifiedStore,
};

/// `parallel` as a thread cap: the whole pool, or inline.
fn threads(parallel: bool) -> Threads {
    if parallel { None } else { INLINE }
}

const DIM: usize = 8;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn small(&mut self) -> f32 {
        // Few distinct values, so exact dense ties occur.
        (self.next() % 5) as f32 - 2.0
    }
}

fn sparse_for(rng: &mut Lcg) -> Option<SparseVector> {
    let nnz = rng.next() % 5;
    let mut idx: Vec<u32> = (0..nnz).map(|_| (rng.next() % 12) as u32).collect();
    idx.sort_unstable();
    idx.dedup();
    let ws = idx.iter().map(|_| (rng.next() % 4) as u16).collect();
    (nnz > 0).then(|| SparseVector::new(idx, ws).unwrap())
}

fn dense_for(rng: &mut Lcg) -> Vec<f32> {
    let mut v: Vec<f32> = (0..DIM).map(|_| rng.small()).collect();
    if v.iter().all(|&x| x == 0.0) {
        v[0] = 1.0;
    }
    v
}

fn rec(i: usize, rng: &mut Lcg, payload: Value) -> UpsertRecord {
    UpsertRecord {
        id: Some(format!("r{i:03}")),
        doc_id: Some(format!("d{}", i % 7)),
        vector: dense_for(rng),
        payload,
        sparse: sparse_for(rng),
    }
}

/// The `INT16` codes a query is scored with: the store quantizes records and queries alike.
fn query_codes(q: &[f32]) -> Vec<i64> {
    let s = VerifiedStore::options()
        .name("q")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    s.upsert(vec![UpsertRecord {
        id: Some("q".into()),
        doc_id: None,
        vector: q.to_vec(),
        payload: json!({}),
        sparse: None,
    }])
    .unwrap();
    let page = s.list_page(None, 1, None, true).unwrap();
    page.vectors.unwrap()[0]
        .codes
        .iter()
        .map(|&c| i64::from(c))
        .collect()
}

/// `(id, key)` of every visible record `keep` accepts, ranked by (key desc, id asc).
fn brute(
    store: &VerifiedStore,
    q: &[f32],
    sq: &SparseVector,
    w: (u32, u32),
    keep: impl Fn(&Value) -> bool,
) -> Vec<(String, i128)> {
    let qc = query_codes(q);
    let page = store.list_page(None, 1 << 20, None, true).unwrap();
    let mut all: Vec<(String, i128)> = page
        .records
        .into_iter()
        .zip(page.vectors.unwrap())
        .zip(page.sparse.unwrap())
        .filter(|((r, _), _)| keep(&r.payload))
        .map(|((r, v), sv)| {
            let d: i64 = v
                .codes
                .iter()
                .zip(&qc)
                .map(|(&a, &b)| i64::from(a) * b)
                .sum();
            let s = sv.map_or(0, |v| v.dot(sq));
            let key = i128::from(w.0) * i128::from(d)
                + i128::from(w.1) * i128::from(S_REF) * i128::from(S_REF) * i128::from(s);
            (r.id, key)
        })
        .collect();
    all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    all
}

/// `(id, key)` of `search_hybrid`, the key recovered from the presented parts.
fn got(
    store: &VerifiedStore,
    q: &[f32],
    sq: &SparseVector,
    w: (u32, u32),
    opts: &SearchOptions,
) -> (Vec<(String, i128)>, usize) {
    let s2 = (S_REF as f64) * (S_REF as f64);
    let res = store.search_hybrid(q, sq, w.0, w.1, opts).unwrap();
    let hits = res
        .hits
        .into_iter()
        .map(|h| {
            let d = (h.dense_score * s2).round() as i64;
            let key = i128::from(w.0) * i128::from(d)
                + i128::from(w.1)
                    * i128::from(S_REF)
                    * i128::from(S_REF)
                    * i128::from(h.sparse_score);
            assert_eq!(h.score, key as f64 / s2);
            (h.id, key)
        })
        .collect();
    (hits, res.cert.ties_beyond_k)
}

/// The top `k` plus the whole `k`-th key class (`with_ties`), and the class count left out
/// otherwise.
fn cut(all: &[(String, i128)], k: usize, with_ties: bool) -> (Vec<(String, i128)>, usize) {
    if all.len() <= k || k == 0 {
        return (all[..k.min(all.len())].to_vec(), 0);
    }
    let key_k = all[k - 1].1;
    let run = all[k..].iter().take_while(|h| h.1 == key_k).count();
    if with_ties {
        (all[..k + run].to_vec(), 0)
    } else {
        (all[..k].to_vec(), run)
    }
}

const WEIGHTS: [(u32, u32); 5] = [(1, 0), (0, 1), (1, 1), (3_000_000_000, 7), (1, u32::MAX)];

fn check_all(store: &VerifiedStore, rng: &mut Lcg, label: &str) {
    let even = FilterExpr::from_json(r#"{"op":"eq","key":"even","value":true}"#).unwrap();
    for qi in 0..12 {
        let q = dense_for(rng);
        let sq = sparse_for(rng).unwrap_or_default();
        for w in WEIGHTS {
            let all = brute(store, &q, &sq, w, |_| true);
            let evens = brute(store, &q, &sq, w, |p| p["even"] == json!(true));
            for k in [1, 4, 10, 1000] {
                for with_ties in [false, true] {
                    for parallel in [false, true] {
                        let opts = SearchOptions {
                            k,
                            with_ties,
                            threads: threads(parallel),
                            ..SearchOptions::default()
                        };
                        let (want, beyond) = cut(&all, k, with_ties);
                        assert_eq!(
                            got(store, &q, &sq, w, &opts),
                            (want, beyond),
                            "{label} q{qi} w{w:?} k{k} ties{with_ties}"
                        );
                        let opts = SearchOptions {
                            filter: Some(even.clone()),
                            ..opts
                        };
                        assert_eq!(
                            got(store, &q, &sq, w, &opts),
                            cut(&evens, k, with_ties),
                            "{label} filtered q{qi} w{w:?} k{k}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn hybrid_equals_brute_force_over_exact_keys() {
    let mut rng = Lcg(5);
    let store = VerifiedStore::options()
        .name("h")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    store
        .upsert(
            (0..300)
                .map(|i| rec(i, &mut rng, json!({"even": i % 2 == 0})))
                .collect(),
        )
        .unwrap();
    check_all(&store, &mut rng, "fresh");

    store
        .upsert(
            (0..40)
                .map(|i| rec(i * 3, &mut rng, json!({"even": true})))
                .collect(),
        )
        .unwrap();
    store
        .delete(
            &(0..30)
                .map(|i| format!("r{:03}", i * 7 + 1))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    check_all(&store, &mut rng, "mutated");
    store.compact().unwrap();
    check_all(&store, &mut rng, "compacted");
}

#[test]
fn hybrid_scopes_ttl_and_rejections() {
    let store = VerifiedStore::options()
        .name("h")
        .dim(2)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let clock = Arc::new(ManualClock::new(0));
    store.set_clock(clock.clone());
    let sv = |w: u16| Some(SparseVector::new(vec![3], vec![w]).unwrap());
    let r = |i: usize, v: [f32; 2], s, p| UpsertRecord {
        id: Some(format!("r{i}")),
        doc_id: Some(format!("d{i}")),
        vector: v.to_vec(),
        payload: p,
        sparse: s,
    };
    store
        .upsert(vec![
            r(0, [1.0, 0.0], sv(1), json!({})),
            r(1, [0.0, 1.0], sv(9), json!({"expires_at_ms": 100})),
            r(2, [0.0, 1.0], None, json!({})),
            r(3, [-1.0, 0.0], sv(2), json!({})),
        ])
        .unwrap();
    let q = [1.0f32, 0.0];
    let sq = SparseVector::new(vec![3], vec![1]).unwrap();
    let ids = |w_s: u32, o: &SearchOptions| {
        store
            .search_hybrid(&q, &sq, 1, w_s, o)
            .unwrap()
            .hits
            .into_iter()
            .map(|h| h.id)
            .collect::<Vec<_>>()
    };
    let all = SearchOptions::default();
    assert_eq!(
        ids(0, &all),
        ["r0", "r1", "r2", "r3"],
        "dense only: r1/r2 tie by id"
    );
    assert_eq!(ids(1, &all), ["r1", "r0", "r3", "r2"], "cos + sparse");
    clock.set(100);
    assert_eq!(ids(1, &all), ["r0", "r3", "r2"], "TTL hides r1");
    let o = SearchOptions {
        allowed_ids: Some(vec!["r2".into(), "r0".into()]),
        ..SearchOptions::default()
    };
    assert_eq!(ids(1, &o), ["r0", "r2"]);
    let o = SearchOptions {
        allowed_doc_ids: Some(vec!["d3".into()]),
        ..SearchOptions::default()
    };
    assert_eq!(ids(1, &o), ["r3"]);
    let o = SearchOptions {
        k: 0,
        ..SearchOptions::default()
    };
    assert!(ids(1, &o).is_empty());

    for bad in [
        SearchOptions {
            score_threshold: Some(0.5),
            ..SearchOptions::default()
        },
        SearchOptions {
            dedup_by_doc_id: true,
            ..SearchOptions::default()
        },
    ] {
        assert!(matches!(
            store.search_hybrid(&q, &sq, 1, 1, &bad),
            Err(UltrafineError::InvalidParameter(_))
        ));
    }
    assert!(matches!(
        store.search_hybrid(&[1.0], &sq, 1, 1, &all),
        Err(UltrafineError::DimMismatch { .. })
    ));

    // The largest weights over a 64-term query at maximal weights rank exactly.
    let big = VerifiedStore::options()
        .name("b")
        .dim(2)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let full = SparseVector::new((0..64).collect(), vec![u16::MAX; 64]).unwrap();
    big.upsert(vec![
        r(0, [1.0, 0.0], Some(full.clone()), json!({})),
        r(1, [-1.0, 0.0], Some(full.clone()), json!({})),
    ])
    .unwrap();
    let res = big
        .search_hybrid(&q, &full, u32::MAX, u32::MAX, &all)
        .unwrap();
    assert_eq!(res.hits[0].id, "r0");
    assert_eq!(res.hits[0].sparse_score, 64 * 65535 * 65535);

    for metric in [Metric::Dot, Metric::L2] {
        let s = VerifiedStore::options()
            .name("m")
            .dim(2)
            .metric(metric)
            .in_memory()
            .unwrap();
        assert!(matches!(
            s.search_hybrid(&q, &sq, 1, 1, &all),
            Err(UltrafineError::InvalidParameter(_))
        ));
    }
    // f64 queries, and a query term no record has.
    let sq2 = SparseVector::new(vec![3, 999], vec![1, 5]).unwrap();
    let f64_ids: Vec<String> = store
        .search_hybrid_f64(&[1.0, 0.0], &sq2, 1, 1, &all)
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    assert_eq!(f64_ids, ["r0", "r3", "r2"]);

    let empty = VerifiedStore::options()
        .name("e")
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    assert!(
        empty
            .search_hybrid(&q, &sq, 1, 1, &all)
            .unwrap()
            .hits
            .is_empty()
    );
    assert!(
        empty
            .search_hybrid_f64(&[1.0, 0.0], &sq, 1, 1, &all)
            .unwrap()
            .hits
            .is_empty()
    );
}
