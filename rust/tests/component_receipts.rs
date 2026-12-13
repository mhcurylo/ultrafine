//! D-053: search receipts verify bit for bit, at the past `seq` they were issued at, and
//! catch every kind of difference (digest, state, query, results).

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::store::{ReceiptVerdict, SearchReceipt};
use ultrafine_vec::{
    Clock, FilterExpr, ManualClock, Metric, SearchOptions, ThreadBudget, UltrafineError,
    UpsertRecord, VerifiedStore, INLINE,
};

const DIM: usize = 24;

fn vec_at(i: usize) -> Vec<f32> {
    (0..DIM)
        .map(|j| ((i * 7 + j * 3) % 11) as f32 - 5.0 + if j == 0 { 0.5 } else { 0.0 })
        .collect()
}

fn recs(range: std::ops::Range<usize>, expires: Option<u64>) -> Vec<UpsertRecord> {
    range
        .map(|i| {
            let mut payload = json!({"g": i % 3});
            let mut vector = vec_at(i);
            if let Some(t) = expires {
                payload["expires_at_ms"] = json!(t);
                vector[1] += 0.25; // apart from every record that does not expire
            }
            UpsertRecord {
                id: Some(format!("r{i:04}")),
                doc_id: Some(format!("d{}", i % 50)),
                vector,
                payload,
                sparse: None,
            }
        })
        .collect()
}

fn widen(q: &[f32]) -> Vec<f64> {
    q.iter().map(|&x| f64::from(x)).collect()
}

fn opts() -> SearchOptions {
    SearchOptions {
        k: 10,
        filter: Some(FilterExpr::Eq {
            key: "g".into(),
            value: json!(1),
        }),
        score_threshold: Some(-0.5),
        dedup_by_doc_id: true,
        ..SearchOptions::default()
    }
}

fn mem_store() -> VerifiedStore {
    let s = VerifiedStore::new("r", Some(DIM), Metric::Cosine, None, false, false).unwrap();
    s.upsert(recs(0..300, None)).unwrap();
    s
}

#[test]
fn a_receipt_verifies_on_the_same_state_and_round_trips_through_json() {
    let s = mem_store();
    let q = vec_at(1000);
    let (res, r) = s.search_with_receipt(&q, &opts()).unwrap();
    assert_eq!(res.hits, s.search(&q, &opts()).unwrap().hits);
    assert!(!r.hits.is_empty());
    assert!(r.check_digest());
    assert_eq!(r.state_hash, s.state_hash(Some(r.now_ms)).unwrap());
    // f32 and its exact f64 widening are the same quantized query.
    let (_, r64) = s.search_f64_with_receipt(&widen(&q), &opts()).unwrap();
    assert_eq!(r64.query_hash, r.query_hash);
    assert_eq!(r64.hits, r.hits);
    assert_eq!(
        s.verify_receipt(&r, &widen(&q)).unwrap(),
        ReceiptVerdict::Valid
    );
    let back = SearchReceipt::from_json(&r.to_json()).unwrap();
    assert_eq!(back, r);
    assert_eq!(
        s.verify_receipt(&back, &widen(&q)).unwrap(),
        ReceiptVerdict::Valid
    );
}

#[test]
fn threads_do_not_enter_the_receipt() {
    let s = mem_store().with_threads(ThreadBudget::new(NonZeroUsize::new(3)).unwrap());
    s.set_clock(Arc::new(ManualClock::new(42))); // `now_ms` is in the digest
    let q = vec_at(7);
    let mut digests = Vec::new();
    for t in [None, INLINE, NonZeroUsize::new(2)] {
        let o = SearchOptions {
            threads: t,
            ..opts()
        };
        let (_, r) = s.search_with_receipt(&q, &o).unwrap();
        digests.push(r.digest);
    }
    assert!(digests.windows(2).all(|w| w[0] == w[1]));
}

#[test]
fn every_difference_has_its_verdict() {
    let s = mem_store();
    let q = vec_at(1000);
    let (_, r) = s.search_with_receipt(&q, &opts()).unwrap();

    let mut edited = r.clone();
    edited.hits[0].score_bits ^= 1;
    assert_eq!(
        s.verify_receipt(&edited, &widen(&q)).unwrap(),
        ReceiptVerdict::DigestMismatch
    );
    // Resealed, the edit passes the digest and is caught by the re-run.
    edited.seal();
    assert_eq!(
        s.verify_receipt(&edited, &widen(&q)).unwrap(),
        ReceiptVerdict::ResultsDiffer
    );
    let mut cert = r.clone();
    cert.cert.exact_reads_performed += 1;
    cert.seal();
    assert_eq!(
        s.verify_receipt(&cert, &widen(&q)).unwrap(),
        ReceiptVerdict::ResultsDiffer
    );

    let other = widen(&vec_at(5));
    assert_eq!(
        s.verify_receipt(&r, &other).unwrap(),
        ReceiptVerdict::QueryDiffers
    );

    // An in-memory store (no WAL, `seq` stays 0) still invalidates its cached state hash.
    s.upsert(recs(300..301, None)).unwrap();
    assert_eq!(s.last_seq(), r.seq);
    assert_eq!(
        s.verify_receipt(&r, &widen(&q)).unwrap(),
        ReceiptVerdict::StateDiffers
    );
    let (_, r2) = s.search_with_receipt(&q, &opts()).unwrap();
    assert_ne!(r2.state_hash, r.state_hash);
    assert_eq!(r2.state_hash, s.state_hash(Some(r2.now_ms)).unwrap());

    assert!(matches!(
        SearchReceipt::from_json("{}"),
        Err(UltrafineError::InvalidParameter(_))
    ));
    let mut bad = r.to_json();
    bad = bad.replacen(&hex(&r.digest), &"+f".repeat(32), 1);
    assert!(SearchReceipt::from_json(&bad).is_err());
    bad = r.to_json().replacen(&hex(&r.digest), "ab", 1);
    assert!(SearchReceipt::from_json(&bad).is_err());
}

fn hex(b: &[u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn a_receipt_verifies_at_its_seq_after_later_writes() {
    let tmp = TempDir::new().unwrap();
    let s = VerifiedStore::open_or_create("p", tmp.path(), Some(DIM), Metric::Cosine, true, false)
        .unwrap();
    s.upsert(recs(0..200, None)).unwrap();
    let q = vec_at(1000);
    let (_, r) = s.search_with_receipt(&q, &opts()).unwrap();
    assert_eq!(r.seq, s.last_seq());
    s.upsert(recs(200..400, None)).unwrap();
    s.delete(&["r0001".to_string(), "r0004".to_string()])
        .unwrap();
    let (_, later) = s.search_with_receipt(&q, &opts()).unwrap();
    assert_eq!(
        s.verify_receipt(&r, &widen(&q)).unwrap(),
        ReceiptVerdict::StateDiffers
    );
    s.close().unwrap();
    drop(s);

    let at = |r: &SearchReceipt| VerifiedStore::verify_receipt_at(tmp.path(), false, r, &widen(&q));
    assert_eq!(at(&r).unwrap(), ReceiptVerdict::Valid);
    assert_eq!(at(&later).unwrap(), ReceiptVerdict::Valid);
    let mut edited = r.clone();
    edited.hits.pop();
    assert_eq!(at(&edited).unwrap(), ReceiptVerdict::DigestMismatch);

    // A checkpoint drops the history before it: the old seq is gone, the new one verifies.
    let s = VerifiedStore::open_or_create("p", tmp.path(), Some(DIM), Metric::Cosine, true, false)
        .unwrap();
    s.checkpoint().unwrap();
    s.close().unwrap();
    drop(s);
    assert!(matches!(at(&r), Err(UltrafineError::InvalidParameter(_))));
    assert_eq!(at(&later).unwrap(), ReceiptVerdict::Valid);
}

#[test]
fn ttl_visibility_is_pinned_by_now_ms() {
    let tmp = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(1_000));
    let s = VerifiedStore::open_or_create("t", tmp.path(), Some(DIM), Metric::Cosine, true, false)
        .unwrap();
    s.set_clock(clock.clone());
    s.upsert(recs(0..100, None)).unwrap();
    s.upsert(recs(100..200, Some(5_000))).unwrap();
    let mut q = vec_at(150);
    q[1] += 0.25;
    let o = SearchOptions {
        k: 5,
        ..SearchOptions::default()
    };
    let (_, early) = s.search_with_receipt(&q, &o).unwrap();
    assert!(early.hits.iter().any(|h| h.id == "r0150"));
    clock.set(4_000); // nothing expired in between: the live store still verifies
    assert_eq!(
        s.verify_receipt(&early, &widen(&q)).unwrap(),
        ReceiptVerdict::Valid
    );
    clock.set(6_000);
    let (_, late) = s.search_with_receipt(&q, &o).unwrap();
    assert!(late.hits.iter().all(|h| h.id != "r0150"));
    assert_ne!(late.state_hash, early.state_hash);
    // The live clock is past an expiry: only a frozen-clock open can verify `early`.
    assert!(matches!(
        s.verify_receipt(&early, &widen(&q)),
        Err(UltrafineError::InvalidParameter(_))
    ));
    assert_eq!(
        s.verify_receipt(&late, &widen(&q)).unwrap(),
        ReceiptVerdict::Valid
    );
    s.close().unwrap();
    drop(s);
    for r in [&early, &late] {
        let v = VerifiedStore::verify_receipt_at(tmp.path(), true, r, &widen(&q)).unwrap();
        assert_eq!(v, ReceiptVerdict::Valid);
    }
}

#[test]
fn errors_and_the_empty_store() {
    let empty = VerifiedStore::in_memory(None, Metric::Cosine).unwrap();
    let (res, r) = empty
        .search_with_receipt(&[1.0, 2.0], &SearchOptions::default())
        .unwrap();
    assert!(res.hits.is_empty());
    assert_eq!(
        empty.verify_receipt(&r, &[1.0, 2.0]).unwrap(),
        ReceiptVerdict::Valid
    );
    assert_eq!(
        empty.verify_receipt(&r, &[1.0]).unwrap(),
        ReceiptVerdict::QueryDiffers
    );
    assert!(empty
        .search_with_receipt(&[f32::NAN], &SearchOptions::default())
        .is_err());

    let s = mem_store();
    assert!(matches!(
        s.search_with_receipt(&[1.0; 3], &opts()),
        Err(UltrafineError::DimMismatch { .. })
    ));
    let bad = SearchOptions {
        max_results: Some(3),
        ..opts()
    };
    assert!(s.search_with_receipt(&vec_at(1), &bad).is_err());
    let (_, r) = s.search_with_receipt(&vec_at(1), &opts()).unwrap();
    assert!(s.verify_receipt(&r, &[0.0; 3]).is_err());
    assert_eq!(ReceiptVerdict::Valid.as_str(), "valid");
    let names: Vec<_> = [
        ReceiptVerdict::DigestMismatch,
        ReceiptVerdict::StateDiffers,
        ReceiptVerdict::QueryDiffers,
        ReceiptVerdict::ResultsDiffer,
    ]
    .iter()
    .map(|v| v.as_str())
    .collect();
    assert_eq!(
        names,
        [
            "digest_mismatch",
            "state_differs",
            "query_differs",
            "results_differ"
        ]
    );
}

/// Advances 1 ms on every read, so expiries land inside searches.
#[derive(Debug)]
struct Tick(AtomicU64);

impl Clock for Tick {
    fn now_ms(&self) -> u64 {
        self.0.fetch_add(1, Ordering::SeqCst)
    }
}

/// Records expire every 10 ms while receipts are issued and verified: every receipt's
/// hits are exactly the records visible at its `now_ms`, and a verification either agrees
/// or refuses (never a wrong verdict).
#[test]
fn expiries_during_a_search_are_retried_or_refused() {
    let s = VerifiedStore::new("x", Some(DIM), Metric::Cosine, None, false, false).unwrap();
    s.set_clock(Arc::new(Tick(AtomicU64::new(0))));
    let mut all = recs(0..40, None);
    for (i, r) in all.iter_mut().enumerate() {
        r.payload["expires_at_ms"] = json!(30 + 10 * i as u64);
        r.vector[1] += 0.25;
    }
    s.upsert(all).unwrap();
    let q = vec_at(3);
    let o = SearchOptions {
        k: 40,
        ..SearchOptions::default()
    };
    let mut valid = 0;
    while s.now_ms() < 450 {
        let (_, r) = s.search_with_receipt(&q, &o).unwrap();
        let visible = (0..40).filter(|i| 30 + 10 * i > r.now_ms).count();
        assert_eq!(r.hits.len(), visible, "now_ms {}", r.now_ms);
        match s.verify_receipt(&r, &widen(&q)) {
            Ok(v) => {
                assert_eq!(v, ReceiptVerdict::Valid);
                valid += 1;
            }
            Err(UltrafineError::InvalidParameter(_)) => {}
            Err(e) => panic!("{e}"),
        }
    }
    assert!(valid > 0);
}

#[test]
fn id_scopes_are_part_of_the_receipt() {
    let s = mem_store();
    let q = vec_at(1000);
    let o = SearchOptions {
        k: 3,
        allowed_ids: Some((0..60).map(|i| format!("r{i:04}")).collect()),
        allowed_doc_ids: Some(vec!["d1".into(), "d2".into(), "d7".into()]),
        with_ties: true,
        max_results: Some(5),
        ..SearchOptions::default()
    };
    let (res, r) = s.search_with_receipt(&q, &o).unwrap();
    assert!(!res.hits.is_empty());
    assert_eq!(
        r.options.to_search_options().allowed_doc_ids,
        o.allowed_doc_ids
    );
    assert_eq!(
        s.verify_receipt(&r, &widen(&q)).unwrap(),
        ReceiptVerdict::Valid
    );
    let mut wider = r.clone();
    wider.options.allowed_doc_ids = None;
    wider.seal();
    assert_ne!(wider.digest, r.digest);
    assert_eq!(
        s.verify_receipt(&wider, &widen(&q)).unwrap(),
        ReceiptVerdict::ResultsDiffer
    );
}

/// Reads `first` once, then `then` forever: an expiry lands between a search's first and
/// later clock reads.
#[derive(Debug)]
struct Jump {
    first: u64,
    then: u64,
    read: std::sync::atomic::AtomicBool,
}

impl Jump {
    fn arm(first: u64, then: u64) -> Arc<Self> {
        Arc::new(Self {
            first,
            then,
            read: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

impl Clock for Jump {
    fn now_ms(&self) -> u64 {
        if self.read.swap(true, Ordering::SeqCst) {
            self.then
        } else {
            self.first
        }
    }
}

#[test]
fn an_expiry_inside_a_search_retries_issue_and_refuses_verification() {
    let s = VerifiedStore::new("j", Some(DIM), Metric::Cosine, None, false, false).unwrap();
    s.set_clock(Arc::new(ManualClock::new(0)));
    s.upsert(recs(0..20, None)).unwrap();
    s.upsert(recs(20..21, Some(150))).unwrap();
    let mut q = vec_at(20);
    q[1] += 0.25;
    let o = SearchOptions {
        k: 3,
        ..SearchOptions::default()
    };
    // Issue: the first attempt saw r0020 alive at 100 and dead at 200, so it retries at 200.
    s.set_clock(Jump::arm(100, 200));
    let (res, r) = s.search_with_receipt(&q, &o).unwrap();
    assert_eq!(r.now_ms, 200);
    assert!(res.hits.iter().all(|h| h.id != "r0020"));

    s.set_clock(Arc::new(ManualClock::new(100)));
    let (_, alive) = s.search_with_receipt(&q, &o).unwrap();
    assert_eq!(alive.hits[0].id, "r0020");
    // Verify: visibility agreed at the start (100) and changed mid-search (200).
    s.set_clock(Jump::arm(100, 200));
    let err = s.verify_receipt(&alive, &widen(&q)).unwrap_err();
    assert!(err.to_string().contains("during verification"), "{err}");
}
