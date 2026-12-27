//! Thread control: every `(store budget, query cap)` pair returns bit-identical results.
//!
//! The store's budget decides which pool a scan runs in and the query's cap decides how many
//! chunks it is cut into (fine-grained with the whole pool, at most `k` with a cap `k`), so
//! these pairs cover every chunking. Corpus above the 8192-doc fan-out threshold, with few
//! distinct coordinate values so exact ties cross chunk boundaries.

use std::num::NonZeroUsize;

use serde_json::json;
use ultrafine_vec::{
    ExactRecord, ExactVector, FilterExpr, INLINE, Metric, SearchCertificate, SearchOptions,
    SparseVector, StoreManager, ThreadBudget, Threads, UltrafineError, UpsertRecord, VerifiedStore,
    payload, threads_from,
};

use crate::common;
use common::ids::rid;
use common::mmr_of;
use common::{SearchRows, hybrid_of};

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

fn empty_store(metric: Metric, threads: Threads) -> VerifiedStore {
    VerifiedStore::options()
        .name("t")
        .dim(DIM)
        .metric(metric)
        .threads(budget(threads))
        .in_memory()
        .unwrap()
}

fn records() -> Vec<UpsertRecord> {
    let mut rng = Lcg(7);
    (0..N)
        .map(|i| {
            let nnz = (rng.next() % 3) as u32;
            let idx: Vec<u32> = (0..nnz).map(|j| j * 5 + (rng.next() % 5) as u32).collect();
            let ws = idx.iter().map(|_| 1 + (rng.next() % 3) as u16).collect();
            UpsertRecord::new(rng.vec())
                .with_id(rid(format!("r{i:05}")))
                .with_doc_id(format!("d{}", i % 1000))
                .with_payload(payload!({"g": i % 3}))
                .with_sparse((nnz > 0).then(|| SparseVector::new(idx, ws).unwrap()))
        })
        .collect()
}

fn store(metric: Metric, threads: Threads) -> VerifiedStore {
    let s = empty_store(metric, threads);
    s.upsert(records()).unwrap();
    s
}

/// The records of [`store`] in parts of 7500, 3000, 1100 and 400 rows: a write while a view shares
/// the last part starts a new one, and a part absorbs the next only if that is at least half its
/// size.
fn store_of_parts(metric: Metric, threads: Threads) -> VerifiedStore {
    let s = empty_store(metric, threads);
    let mut recs = records();
    let mut views = Vec::new();
    for n in [7500, 3000, 1100, 400] {
        s.upsert(recs.drain(..n).collect()).unwrap();
        views.push(s.view().unwrap());
    }
    assert!(recs.is_empty());
    s
}

/// Everything a search returns that must not depend on threads: ids, score bits, certificate.
fn transcript(s: &VerifiedStore, cap: Threads, qs: &[Vec<f32>]) -> String {
    let mut out = String::new();
    let filters = [None, Some(FilterExpr::eq("g", json!(1)))];
    for filter in filters {
        for k in [1usize, 10, 50] {
            let opts = SearchOptions::default()
                .with_k(k)
                .with_filter(filter.clone())
                .with_threads(cap);
            for q in qs {
                let r = s.search(q, &opts).unwrap();
                for h in &r.hits {
                    out += &format!("{} {:x};", h.id, h.score.to_bits());
                }
                out += &format!("\n{:?}\n", r.cert);
            }
            for r in s.search_rows(qs, &opts).unwrap() {
                for h in &r.hits {
                    out += &format!("{} {:x};", h.id, h.score.to_bits());
                }
                out += &format!("\n{:?}\n", r.cert);
            }
            let dedup = opts.clone().with_dedup_by_doc_id(true);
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
                let r = s.search_mmr(&qs[0], &mmr_of(&opts, 3 * k, 0.5)).unwrap();
                out += &format!("{:?}\n", r.hits.iter().map(|h| &h.id).collect::<Vec<_>>());
            }
        }
    }
    out
}

fn parity(metric: Metric, store: fn(Metric, Threads) -> VerifiedStore) {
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
    parity(Metric::Cosine, store);
}

#[test]
fn every_thread_pair_is_bit_identical_dot() {
    parity(Metric::Dot, store);
}

#[test]
fn every_thread_pair_is_bit_identical_l2() {
    parity(Metric::L2, store);
}

/// The chunks of a scan cross the parts of the store.
#[test]
fn every_thread_pair_is_bit_identical_over_many_parts() {
    parity(Metric::Cosine, store_of_parts);
    parity(Metric::L2, store_of_parts);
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
    let opts = |t| SearchOptions::default().with_k(10).with_threads(t);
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
    assert_eq!((p, p.threads()), (pa, 2));
    drop(a);
    drop(m);
    // Collections loaded from disk get the budget too.
    let m = StoreManager::open(Some(dir.path().into()), opts).unwrap();
    let ThreadBudget::Pool(pa) = m.get_collection("a").unwrap().thread_budget().clone() else {
        panic!("loaded collection did not get the manager's pool")
    };
    assert_eq!(p, &pa);
    let ThreadBudget::Pool(other) = budget(NonZeroUsize::new(2)) else {
        unreachable!()
    };
    assert_ne!(p, &other);
    assert_eq!(format!("{other:?}"), "ThreadPool(2)");
}

/// An inline store never starts a thread: no rayon pool, not even the global one. Counted from
/// `/proc`, and nextest runs each test in its own process, so no other test's pool is visible.
#[cfg(target_os = "linux")]
#[test]
fn inline_store_spawns_no_threads() {
    assert!(
        std::env::var_os("NEXTEST").is_some(),
        "needs a process of its own: run the tests with `cargo xtask test`"
    );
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
        let opts = SearchOptions::default().with_k(10).with_threads(t);
        s.search(&q, &opts).unwrap();
        s.search_rows(&[q.clone(), q.clone()], &opts).unwrap();
    }
    assert_eq!(count(), before);
}

#[test]
fn f64_search_batch_equals_search() {
    let mut rng = Lcg(5);
    let qs: Vec<Vec<f64>> = (0..6)
        .map(|_| rng.vec().into_iter().map(f64::from).collect())
        .collect();
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let s = store(metric, NonZeroUsize::new(2));
        let opts = SearchOptions::default()
            .with_k(10)
            .with_dedup_by_doc_id(true);
        let batch = s.search_rows(&qs, &opts).unwrap();
        for (q, b) in qs.iter().zip(batch) {
            let one = s.search(q, &opts).unwrap();
            assert_eq!(b.hits, one.hits, "{metric:?}");
            assert_eq!(b.cert, one.cert, "{metric:?}");
        }
        let filters = vec![
            None,
            Some(FilterExpr::eq("g", json!(1))),
            Some(FilterExpr::eq("g", json!(99))),
            Some(FilterExpr::eq("g", json!(1))),
            None,
            Some(FilterExpr::eq("g", json!(2))),
        ];
        let grouped = s.search_rows_filters(&qs, &filters, &opts).unwrap();
        for ((q, flt), g) in qs.iter().zip(filters).zip(grouped) {
            let per_q = opts.clone().with_filter(flt);
            let one = s.search(q, &per_q).unwrap();
            assert_eq!(g.hits, one.hits, "{metric:?}");
            assert_eq!(g.cert, one.cert, "{metric:?}");
        }
    }
    let empty = VerifiedStore::in_memory(None, Metric::Cosine).unwrap();
    let r = empty.search_rows(&qs, &SearchOptions::default()).unwrap();
    assert!(r.iter().all(|r| r.hits.is_empty()));
    assert!(
        empty
            .search_rows(&[vec![f64::NAN]], &SearchOptions::default())
            .is_err()
    );
}

#[test]
fn filtered_sparse_and_clustered_batch_is_bit_identical_across_metrics_and_threads() {
    let mut rng = Lcg(17);
    let qs: Vec<Vec<f32>> = (0..20).map(|_| rng.vec()).collect();
    // Payload filter ~5% of N=12_000 (600 docs): exercises `m >= 512 && m * nq >= 4096`
    // parallel batching as well as scoring scattered rows by id, across all 3 metrics.
    let sparse_filter = FilterExpr::eq("doc_id_mod", json!(0));
    let clustered_filter = FilterExpr::lt("slot", json!(600));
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
            .map(|i| {
                UpsertRecord::new(r.vec())
                    .with_id(rid(format!("r{i:05}")))
                    .with_doc_id(format!("d{}", i % 1000))
                    .with_payload(payload!({"doc_id_mod": i % 20, "slot": i}))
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
                            &SearchOptions::default()
                                .with_k(10)
                                .with_filter(flt.clone())
                                .with_threads(INLINE),
                        )
                        .unwrap()
                    })
                    .collect();
                for t in [INLINE, NonZeroUsize::new(2), NonZeroUsize::new(4), None] {
                    let got = s
                        .search_rows(
                            &qs[..nq],
                            &SearchOptions::default()
                                .with_k(10)
                                .with_filter(flt.clone())
                                .with_threads(t),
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

/// Keys one unit apart around the `(k + 1)`-th: the certificate, `sigma` included, is that of the
/// inline scan for every run on 8 threads. Rows have norm `2^-20` and small codes, so the engine's
/// `i64` keys are the exact keys (shift 0) and one row's upper end is one unit above all others'.
#[test]
fn certificate_is_stable_on_near_equal_keys() {
    const DIM: usize = 96;
    const N: u64 = 20_000;
    let mut q = vec![0f64; DIM];
    q[0] = 32766.0;
    q[32..64].fill(45.2);
    q[64] = 1.0;
    // The query's codes are `q` rounded; its norm is `2^-20`, the smallest nonzero one.
    let len = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let tiny: Vec<f64> = q.iter().map(|x| x / len / f64::from(1 << 20)).collect();

    // Code 64 of a filler row and of the one row above them. With query code 1 the keys are the
    // code itself (dot, hybrid) and `2x - x^2` (L2).
    for (metric, filler, above, sigma) in [
        (Metric::Dot, 199i16, 200i16, 202),
        (Metric::L2, 2, 1, 3),
        (Metric::Cosine, 199, 200, 202),
    ] {
        let s = VerifiedStore::in_memory(Some(DIM), metric).unwrap();
        let recs = (0..N)
            .map(|i| {
                let mut codes = vec![0i16; DIM];
                match i {
                    0 | 1 => codes[0] = 32000,
                    _ if i == N / 2 + 5 => codes[64] = above,
                    _ => codes[64] = filler,
                }
                ExactRecord::new(i, ExactVector { codes, norm_q20: 1 })
            })
            .collect();
        s.upsert_exact(recs).unwrap();
        let run = |cap: Threads| -> (Vec<String>, SearchCertificate) {
            let opts = SearchOptions::default().with_k(2).with_threads(cap);
            if metric == Metric::Cosine {
                // No row has the term, so the hybrid key is the dot.
                let sq = SparseVector::new(vec![9], vec![1]).unwrap();
                let r = s
                    .search_hybrid(&tiny, &sq, &hybrid_of(&opts, 1, 1))
                    .unwrap();
                (r.hits.iter().map(|h| h.id.to_string()).collect(), r.cert)
            } else {
                let r = s.search(&tiny, &opts).unwrap();
                (r.hits.iter().map(|h| h.id.to_string()).collect(), r.cert)
            }
        };
        let want = run(INLINE);
        assert_eq!(want.0, ["0", "1"], "{metric:?}");
        assert_eq!(want.1.sigma, sigma, "{metric:?}: {:?}", want.1);
        for _ in 0..200 {
            assert_eq!(run(NonZeroUsize::new(8)), want, "{metric:?}");
        }
    }
}

/// Runs `f` in a forked child; `false` if it panicked or did not return within 10 s.
#[cfg(unix)]
fn in_forked_child(f: impl FnOnce()) -> bool {
    unsafe extern "C" {
        fn fork() -> i32;
        fn alarm(seconds: u32) -> u32;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        fn _exit(status: i32) -> !;
    }
    // SAFETY: plain libc calls. The child runs only `f`, on the thread that forked, and leaves
    // through `_exit`; SIGALRM ends it if `f` waits for a thread that it does not have.
    unsafe {
        let pid = fork();
        assert!(pid >= 0, "fork failed");
        if pid == 0 {
            alarm(10);
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_ok();
            _exit(i32::from(!ok));
        }
        let mut status = -1;
        assert_eq!(waitpid(pid, &mut status, 0), pid);
        status == 0
    }
}

/// A host's call from a worker of rayon's global pool is a use of that pool: a child forked later
/// searches on its own thread.
#[cfg(unix)]
#[test]
fn a_child_does_not_wait_for_a_pool_used_from_the_hosts_workers() {
    let q = Lcg(5).vec();
    let opts = SearchOptions::default().with_k(10);
    // `join` runs both closures on workers of the global pool.
    let ((s, want), ()) = rayon::join(
        || {
            let s = store(Metric::Cosine, None);
            let want = s.search(&q, &opts).unwrap();
            (s, want)
        },
        || (),
    );
    assert!(in_forked_child(|| {
        assert_eq!(s.search(&q, &opts).unwrap().hits, want.hits);
    }));
}
