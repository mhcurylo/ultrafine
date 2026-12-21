//! D-049 thread control: every `(store budget, query cap)` pair returns bit-identical results.
//!
//! The store's budget decides which pool a scan runs in and the query's cap decides how many
//! chunks it is cut into (fine-grained with the whole pool, exactly `k` with a cap `k`), so
//! these pairs cover every chunking. Corpus above the 8192-doc fan-out threshold, with few
//! distinct coordinate values so exact ties cross chunk boundaries.

use std::num::NonZeroUsize;

use serde_json::json;
use ultrafine_vec::{
    FilterExpr, INLINE, Metric, SearchOptions, SparseVector, StoreManager, ThreadBudget, Threads,
    UltrafineError, UpsertRecord, VerifiedStore, threads_from,
};

mod common;
use common::hybrid_of;

const DIM: usize = 40;
const N: usize = 12_000;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn vec(&mut self) -> Vec<f32> {
        let mut v: Vec<f32> = (0..DIM).map(|_| (self.next() % 5) as f32 - 2.0).collect();
        v[0] += 0.5;
        v
    }
}

fn caps() -> [Threads; 4] {
    [None, INLINE, NonZeroUsize::new(2), NonZeroUsize::new(4)]
}

fn budget(t: Threads) -> ThreadBudget {
    ThreadBudget::new(t).unwrap()
}

fn store(metric: Metric, threads: Threads) -> VerifiedStore {
    let mut rng = Lcg(7);
    let s = VerifiedStore::options()
        .name("t")
        .dim(DIM)
        .metric(metric)
        .threads(budget(threads))
        .in_memory()
        .unwrap();
    let recs = (0..N)
        .map(|i| {
            let nnz = (rng.next() % 3) as u32;
            let idx: Vec<u32> = (0..nnz).map(|j| j * 5 + (rng.next() % 5) as u32).collect();
            let ws = idx.iter().map(|_| 1 + (rng.next() % 3) as u16).collect();
            UpsertRecord {
                id: Some(format!("r{i:05}")),
                doc_id: Some(format!("d{}", i % 1000)),
                vector: rng.vec(),
                payload: json!({"g": i % 3}),
                sparse: (nnz > 0).then(|| SparseVector::new(idx, ws).unwrap()),
            }
        })
        .collect();
    s.upsert(recs).unwrap();
    s
}

/// Everything a search returns that must not depend on threads: ids, score bits, certificate.
fn transcript(s: &VerifiedStore, cap: Threads, qs: &[Vec<f32>]) -> String {
    let mut out = String::new();
    let filters = [
        None,
        Some(FilterExpr::Eq {
            key: "g".into(),
            value: json!(1),
        }),
    ];
    for filter in filters {
        for k in [1usize, 10, 50] {
            let opts = SearchOptions {
                k,
                filter: filter.clone(),
                threads: cap,
                ..SearchOptions::default()
            };
            for q in qs {
                let r = s.search(q, &opts).unwrap();
                for h in &r.hits {
                    out += &format!("{} {:x};", h.id, h.score.to_bits());
                }
                out += &format!("\n{:?}\n", r.cert);
            }
            for r in s.search_batch(qs, &opts).unwrap() {
                for h in &r.hits {
                    out += &format!("{} {:x};", h.id, h.score.to_bits());
                }
                out += &format!("\n{:?}\n", r.cert);
            }
            let dedup = SearchOptions {
                dedup_by_doc_id: true,
                ..opts.clone()
            };
            let r = s.search(&qs[0], &dedup).unwrap();
            out += &format!("{:?}\n", r.hits.iter().map(|h| &h.id).collect::<Vec<_>>());
            if s.metric() == Metric::Cosine {
                let sq = SparseVector::new(vec![0, 5, 11], vec![2, 1, 3]).unwrap();
                let r = s
                    .search_hybrid(&qs[0], &sq, &hybrid_of(&opts, 1, 1))
                    .unwrap();
                for h in &r.hits {
                    out += &format!("{} {:x};", h.id, h.score.to_bits());
                }
                out += &format!("\n{:?}\n", r.cert);
                let r = s.search_mmr(&qs[0], 3 * k, 0.5, &opts).unwrap();
                out += &format!("{:?}\n", r.hits.iter().map(|h| &h.id).collect::<Vec<_>>());
            }
        }
    }
    out
}

fn parity(metric: Metric) {
    let mut rng = Lcg(99);
    let qs: Vec<Vec<f32>> = (0..5).map(|_| rng.vec()).collect();
    let mut want: Option<String> = None;
    let mut hash = None;
    for store_t in caps() {
        let s = store(metric, store_t);
        let h = s.state_hash(Some(0)).unwrap();
        assert_eq!(
            *hash.get_or_insert(h),
            h,
            "state_hash differs for store {store_t:?}"
        );
        for query_t in caps() {
            let got = transcript(&s, query_t, &qs);
            let want = want.get_or_insert_with(|| got.clone());
            assert!(
                *want == got,
                "{metric:?}: store {store_t:?} x query {query_t:?} differs"
            );
        }
    }
}

#[test]
fn every_thread_pair_is_bit_identical_cosine() {
    parity(Metric::Cosine);
}

#[test]
fn every_thread_pair_is_bit_identical_dot() {
    parity(Metric::Dot);
}

#[test]
fn every_thread_pair_is_bit_identical_l2() {
    parity(Metric::L2);
}

#[test]
fn zero_threads_is_rejected_and_budgets_report_their_size() {
    assert!(matches!(
        threads_from(Some(0)),
        Err(UltrafineError::InvalidParameter(_))
    ));
    assert_eq!(threads_from(None).unwrap(), None);
    assert_eq!(threads_from(Some(3)).unwrap(), NonZeroUsize::new(3));
    assert!(matches!(budget(None), ThreadBudget::Global));
    assert!(matches!(budget(INLINE), ThreadBudget::Inline));
    assert_eq!(budget(NonZeroUsize::new(3)).threads(), NonZeroUsize::new(3));
    assert_eq!(budget(INLINE).threads(), INLINE);
    assert_eq!(budget(None).threads(), None);
    assert_eq!(format!("{:?}", budget(NonZeroUsize::new(2))), "Pool(2)");
    assert_eq!(format!("{:?}", budget(INLINE)), "Inline");
    assert_eq!(format!("{:?}", budget(None)), "Global");
}

#[test]
fn query_cap_above_the_store_budget_is_clamped() {
    let s = store(Metric::Cosine, NonZeroUsize::new(2));
    let q = Lcg(3).vec();
    let opts = |t| SearchOptions {
        k: 10,
        threads: t,
        ..SearchOptions::default()
    };
    let a = s.search(&q, &opts(NonZeroUsize::new(64))).unwrap();
    let b = s.search(&q, &opts(None)).unwrap();
    assert_eq!(a.hits, b.hits);
}

#[test]
fn manager_collections_share_one_budget() {
    let pool = budget(NonZeroUsize::new(2));
    let dir = tempfile::tempdir().unwrap();
    let opts = VerifiedStore::options().mmap(false).threads(pool.clone());
    let m = StoreManager::open(Some(dir.path().into()), opts.clone()).unwrap();
    let a = m.create_collection("a", Some(4), Metric::Cosine).unwrap();
    let ThreadBudget::Pool(p) = &pool else {
        unreachable!()
    };
    let ThreadBudget::Pool(pa) = a.thread_budget() else {
        panic!("collection did not get the manager's pool")
    };
    assert!(std::sync::Arc::ptr_eq(p, pa));
    drop(a);
    drop(m);
    // Collections loaded from disk get the budget too.
    let m = StoreManager::open(Some(dir.path().into()), opts).unwrap();
    let ThreadBudget::Pool(pa) = m.get_collection("a").unwrap().thread_budget().clone() else {
        panic!("loaded collection did not get the manager's pool")
    };
    assert!(std::sync::Arc::ptr_eq(p, &pa));
}

/// An inline store never starts a thread: no rayon pool, not even the global one. Counted from
/// `/proc`, and nextest runs each test in its own process, so no other test's pool is visible.
#[cfg(target_os = "linux")]
#[test]
fn inline_store_spawns_no_threads() {
    let count = || {
        std::fs::read_dir("/proc/self/task")
            .unwrap()
            .filter_map(std::result::Result::ok)
            .count()
    };
    let before = count();
    let s = store(Metric::Cosine, INLINE);
    let q = Lcg(3).vec();
    for t in caps() {
        let opts = SearchOptions {
            k: 10,
            threads: t,
            ..SearchOptions::default()
        };
        s.search(&q, &opts).unwrap();
        s.search_batch(&[q.clone(), q.clone()], &opts).unwrap();
    }
    assert_eq!(count(), before);
}

#[test]
fn search_batch_f64_equals_search_f64() {
    let mut rng = Lcg(5);
    let qs: Vec<Vec<f64>> = (0..6)
        .map(|_| rng.vec().into_iter().map(f64::from).collect())
        .collect();
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let s = store(metric, NonZeroUsize::new(2));
        let opts = SearchOptions {
            k: 10,
            dedup_by_doc_id: true,
            ..SearchOptions::default()
        };
        let batch = s.search_batch_f64(&qs, &opts).unwrap();
        for (q, b) in qs.iter().zip(batch) {
            let one = s.search_f64(q, &opts).unwrap();
            assert_eq!(b.hits, one.hits, "{metric:?}");
            assert_eq!(b.cert, one.cert, "{metric:?}");
        }
        let filters = vec![
            None,
            Some(FilterExpr::Eq {
                key: "g".into(),
                value: json!(1),
            }),
            Some(FilterExpr::Eq {
                key: "g".into(),
                value: json!(99),
            }),
            Some(FilterExpr::Eq {
                key: "g".into(),
                value: json!(1),
            }),
            None,
            Some(FilterExpr::Eq {
                key: "g".into(),
                value: json!(2),
            }),
        ];
        let grouped = s.search_batch_filters_f64(&qs, &filters, &opts).unwrap();
        for ((q, flt), g) in qs.iter().zip(filters).zip(grouped) {
            let per_q = SearchOptions {
                filter: flt,
                ..opts.clone()
            };
            let one = s.search_f64(q, &per_q).unwrap();
            assert_eq!(g.hits, one.hits, "{metric:?}");
            assert_eq!(g.cert, one.cert, "{metric:?}");
        }
    }
    let empty = VerifiedStore::in_memory(None, Metric::Cosine).unwrap();
    let r = empty
        .search_batch_f64(&qs, &SearchOptions::default())
        .unwrap();
    assert!(r.iter().all(|r| r.hits.is_empty()));
    assert!(
        empty
            .search_batch_f64(&[vec![f64::NAN]], &SearchOptions::default())
            .is_err()
    );
}

#[test]
fn filtered_sparse_and_clustered_batch_is_bit_identical_across_metrics_and_threads() {
    let mut rng = Lcg(17);
    let qs: Vec<Vec<f32>> = (0..20).map(|_| rng.vec()).collect();
    // Payload filter ~5% of N=12_000 (600 docs): exercises `m >= 512 && m * nq >= 4096`
    // parallel batching as well as sparse scratch-tile packing across all 3 metrics.
    let sparse_filter = FilterExpr::Eq {
        key: "doc_id_mod".into(),
        value: json!(0),
    };
    let clustered_filter = FilterExpr::Lt {
        key: "slot".into(),
        value: json!(600),
    };
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let mut r = Lcg(23);
        let s = VerifiedStore::options()
            .name("t")
            .dim(DIM)
            .metric(metric)
            .threads(budget(NonZeroUsize::new(4)))
            .in_memory()
            .unwrap();
        let recs = (0..N)
            .map(|i| UpsertRecord {
                id: Some(format!("r{i:05}")),
                doc_id: Some(format!("d{}", i % 1000)),
                vector: r.vec(),
                payload: json!({"doc_id_mod": i % 20, "slot": i}),
                sparse: None,
            })
            .collect();
        s.upsert(recs).unwrap();

        for (fname, flt) in [("sparse", &sparse_filter), ("clustered", &clustered_filter)] {
            for &nq in &[2usize, 8, 9, 20] {
                let want: Vec<_> = qs[..nq]
                    .iter()
                    .map(|q| {
                        s.search(
                            q,
                            &SearchOptions {
                                k: 10,
                                filter: Some(flt.clone()),
                                threads: INLINE,
                                ..SearchOptions::default()
                            },
                        )
                        .unwrap()
                    })
                    .collect();
                for t in [INLINE, NonZeroUsize::new(2), NonZeroUsize::new(4), None] {
                    let got = s
                        .search_batch(
                            &qs[..nq],
                            &SearchOptions {
                                k: 10,
                                filter: Some(flt.clone()),
                                threads: t,
                                ..SearchOptions::default()
                            },
                        )
                        .unwrap();
                    assert_eq!(got.len(), nq);
                    for (qi, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            g.hits.len(),
                            w.hits.len(),
                            "{metric:?} {fname} nq={nq} t={t:?} q={qi}"
                        );
                        for (gh, wh) in g.hits.iter().zip(&w.hits) {
                            assert_eq!(gh.id, wh.id);
                            assert_eq!(gh.score.to_bits(), wh.score.to_bits());
                        }
                        assert_eq!(g.cert, w.cert);
                    }
                }
            }
        }
    }
}
