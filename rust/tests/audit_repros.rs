//! Edge cases of the engine and the store that ended in a panic, a SIGBUS or a wrong result. Each
//! test states the contract it checks.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::{
    Clock, FieldIndexType, FilterExpr, Metric, SearchOptions, UpsertRecord, VerifiedStore, payload,
};

const BAD_TZ: &str = "2024-01-01T00:00+a\u{e9}b";

/// A string operand that is not a date is an ordinary string.
#[test]
fn non_ascii_utc_offset_in_a_filter_does_not_panic() {
    let s = VerifiedStore::in_memory(Some(2), Metric::Cosine).unwrap();
    s.upsert(vec![UpsertRecord::new(vec![1.0f32, 0.0]).with_id(1)])
        .unwrap();
    let opts = SearchOptions::default().with_filter(FilterExpr::eq("t", BAD_TZ));
    assert!(s.search(&[1.0f32, 0.0], &opts).unwrap().hits.is_empty());
}

/// A payload string that is not a date is an ordinary string; the logged write must replay.
#[test]
fn non_ascii_utc_offset_in_a_payload_keeps_the_store_usable() {
    let dir = tempfile::tempdir().unwrap();
    let s = VerifiedStore::options()
        .dim(2)
        .open_or_create(dir.path())
        .unwrap();
    s.create_payload_index("t", FieldIndexType::Keyword)
        .unwrap();
    let write = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        s.upsert(vec![
            UpsertRecord::new(vec![1.0f32, 0.0])
                .with_id(1)
                .with_payload(payload!({"t": BAD_TZ})),
        ])
        .map(drop)
    }));
    let read = s.search(&[1.0f32, 0.0], &SearchOptions::default());
    drop(s);
    let reopen = std::panic::catch_unwind(|| VerifiedStore::options().load(dir.path()).map(drop));
    let seen = format!(
        "write: {:?}, read: {:?}, reopen: {:?}",
        write.as_ref().map_err(|_| "panic"),
        read.as_ref().map(|r| r.hits.len()),
        reopen.as_ref().map_err(|_| "panic"),
    );
    assert!(
        matches!(write, Ok(Ok(()))) && read.is_ok() && matches!(reopen, Ok(Ok(()))),
        "{seen}"
    );
}

/// One ms per reading, as a wall clock may do between two groups.
#[derive(Debug)]
struct Ticking(AtomicU64);

impl Clock for Ticking {
    fn now_ms(&self) -> u64 {
        self.0.fetch_add(1, Ordering::SeqCst)
    }
}

/// `search_batch_filters`: "all groups read one snapshot". Two filters every record passes must
/// see the same records.
#[test]
fn batch_filter_groups_share_one_expiry_instant() {
    let s = VerifiedStore::in_memory(Some(2), Metric::Cosine).unwrap();
    s.upsert(vec![
        UpsertRecord::new(vec![1.0f32, 0.0])
            .with_id(1)
            .with_payload(payload!({"g": 1, "expires_at_ms": 101})),
    ])
    .unwrap();
    let filters = [
        Some(FilterExpr::eq("g", json!(1))),
        Some(FilterExpr::is_in("g", [json!(1)])),
    ];
    let q = [1.0f32, 0.0, 1.0, 0.0];
    for start in 90..110 {
        s.set_clock(Arc::new(Ticking(AtomicU64::new(start))));
        let r = s
            .search_batch_filters(&q, 2, &filters, &SearchOptions::default())
            .unwrap();
        assert_eq!(r[0].hits.len(), r[1].hits.len(), "clock starts at {start}");
    }
}

/// `SearchCertificate::k`: "the requested `k` ... capped at `total_docs`".
#[test]
fn certificate_k_is_capped_over_no_candidates() {
    let ix = VerifiedIndex::from_f32_in_memory(2, &[]).unwrap();
    let c = ix.search_f32(&[1.0, 0.0], 5, None).unwrap().cert;
    assert_eq!((c.k, c.total_docs), (0, 0));
}
