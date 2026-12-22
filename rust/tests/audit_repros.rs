//! Minimal repros of the correctness findings of the engine audit. Each states the contract it checks.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use ultrafine_vec::{
    Clock, FieldIndexType, FilterExpr, Metric, SearchOptions, UpsertRecord, VerifiedIndex,
    VerifiedStore, payload,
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

/// Deleting a record whose indexed array repeats a string.
#[test]
fn deleting_a_repeated_keyword_array_keeps_the_store_usable() {
    let dir = tempfile::tempdir().unwrap();
    let s = VerifiedStore::options()
        .dim(2)
        .open_or_create(dir.path())
        .unwrap();
    s.create_payload_index("tags", FieldIndexType::Keyword)
        .unwrap();
    s.upsert(vec![
        UpsertRecord::new(vec![1.0f32, 0.0])
            .with_id(1)
            .with_payload(payload!({"tags": ["a", "a"]})),
    ])
    .unwrap();
    let write = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        s.delete(&[1.into()]).map(drop)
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

/// The same delete with no explicit index: the first filter on `tags` builds it.
#[test]
fn deleting_a_repeated_keyword_array_after_a_filtered_search() {
    let s = VerifiedStore::in_memory(Some(2), Metric::Cosine).unwrap();
    s.upsert(vec![
        UpsertRecord::new(vec![1.0f32, 0.0])
            .with_id(1)
            .with_payload(payload!({"tags": ["a", "a"]})),
    ])
    .unwrap();
    let opts = SearchOptions::default().with_filter(FilterExpr::is_in("tags", ["a"]));
    assert_eq!(s.search(&[1.0f32, 0.0], &opts).unwrap().hits.len(), 1);
    assert_eq!(s.delete(&[1.into()]).unwrap(), 1);
}

/// `from_f32_mmap` with no rows must not shorten a file a live index maps. Run in a child process:
/// the read past the shortened file is a SIGBUS.
#[test]
fn an_empty_mmap_build_leaves_a_live_index_readable() {
    const DIR: &str = "ULTRAFINE_AUDIT_SIGBUS_DIR";
    let name = "audit_repros::an_empty_mmap_build_leaves_a_live_index_readable";
    if let Some(dir) = std::env::var_os(DIR) {
        let path = std::path::Path::new(&dir).join("exact.bin");
        let docs: Vec<f32> = (0..4096 * 32)
            .map(|i| ((i * 7) % 13) as f32 - 6.0)
            .collect();
        let live = VerifiedIndex::from_f32_mmap(32, &docs, &path).unwrap();
        let before = live.search_f32(&docs[..32], 5, None).unwrap().indices;
        VerifiedIndex::from_f32_mmap(32, &[], &path).unwrap();
        let after = live.search_f32(&docs[..32], 5, None).unwrap().indices;
        assert_eq!(before, after);
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--test-threads=1"])
        .env(DIR, dir.path())
        .output()
        .unwrap()
        .status;
    assert!(status.success(), "child ended with {status}");
}

/// `save` writes this index's rows, also when another build replaced the file it maps.
#[test]
#[allow(clippy::disallowed_methods)] // any distinct rows do
fn save_after_the_mapped_file_was_replaced_writes_its_own_rows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("exact_i16.bin");
    let n = 64usize;
    let row = |i: usize, flip: bool| {
        let a = (if flip { n - 1 - i } else { i }) as f32 * 0.02;
        [a.cos(), a.sin()]
    };
    let docs = |flip| (0..n).flat_map(|i| row(i, flip)).collect::<Vec<f32>>();
    let a = VerifiedIndex::from_f32_mmap(2, &docs(false), &path).unwrap();
    let want = a.search_f32(&[1.0, 0.0], 5, None).unwrap();
    let _b = VerifiedIndex::from_f32_mmap(2, &docs(true), &path).unwrap();
    a.save(dir.path()).unwrap();
    let got = VerifiedIndex::load(dir.path(), true)
        .unwrap()
        .search_f32(&[1.0, 0.0], 5, None)
        .unwrap();
    assert_eq!(got.raw_scores_i64, want.raw_scores_i64);
    assert_eq!(got.indices, want.indices);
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
