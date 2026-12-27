//! Bug specimen `royal_bug`.
//!
//! Each test ends in an assertion marked FALSE, which fails on purpose. To make a specimen, keep
//! the test closest to your bug, delete the others, and replace the FALSE assertion with what
//! you expected. Then check that it compiles and fails:
//!
//! ```sh
//! cargo xtask bug test royal_bug.rs
//! ```

#![allow(unused_imports)] // The imports cover more than one specimen needs.

use std::path::Path;
use std::sync::Arc;

use proptest::prelude::*;
use serde_json::{Value, json};
use tempfile::TempDir;

use ultrafine_vec::{
    Durability, FieldIndexType, FilterExpr, FilterValue, FsyncPolicy, HybridSearchOptions, INLINE,
    ManualClock, Metric, MmrSearchOptions, RecordId, SearchOptions, SparseSearchOptions,
    SparseVector, StoreManager, StoreOptions, ThreadBudget, Threads, TiePolicy, UltrafineError,
    UpsertRecord, Uuid, VerifiedIndex, VerifiedStore, payload,
};

// Internal modules: not a stable API.
use ultrafine_vec::{disk, engine, filter, quant, simd, sparse};

// Fault injectors. Fsync starts off in specimens; `set_fsync_enabled(true)` turns it on. That
// switch, `inject_sync_failure` and `inject_sync_delay_ms` act on the whole process, so keep a
// test that uses them alone in its file.
use ultrafine_vec::{
    inject_apply_panic, inject_sync_delay_ms, inject_sync_failure, set_fsync_enabled,
};

const DIM: usize = 4;
const QUERY: [f32; DIM] = [1.0, 0.0, 0.0, 0.0];

/// Three records. By cosine to `QUERY`, nearest first: 1, 3, 2.
fn records() -> Vec<UpsertRecord> {
    vec![
        UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0])
            .with_id(1u64)
            .with_payload(payload!({"kind": "beetle"})),
        UpsertRecord::new(vec![0.0, 1.0, 0.0, 0.0])
            .with_id(2u64)
            .with_payload(payload!({"kind": "moth"})),
        UpsertRecord::new(vec![0.6, 0.8, 0.0, 0.0])
            .with_id(3u64)
            .with_payload(payload!({"kind": "beetle"})),
    ]
}

fn in_memory() -> VerifiedStore {
    let store = VerifiedStore::in_memory(Some(DIM), Metric::Cosine).unwrap();
    store.upsert(records()).unwrap();
    store
}

fn open(dir: &Path) -> VerifiedStore {
    VerifiedStore::options()
        .dim(DIM)
        .metric(Metric::Cosine)
        .durability(Durability::Wal)
        .open_or_create(dir)
        .unwrap()
}

/// Wrong search results.
#[test]
fn royal_bug_search() {
    let store = in_memory();
    let opts = SearchOptions::default()
        .with_k(2)
        .with_filter(FilterExpr::eq("kind", json!("beetle")));
    let hits = store.search(&QUERY, &opts).unwrap().hits;
    let ids: Vec<RecordId> = hits.iter().map(|hit| hit.id).collect();

    let expected = [RecordId::from(3u64), RecordId::from(1u64)];
    assert_eq!(ids, expected, "FALSE: record 1 is nearer than record 3");
}

/// Records lost or changed when a directory store is reopened.
#[test]
fn royal_bug_reopen() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("store");
    let store = open(&dir);
    store.upsert(records()).unwrap();
    store.close().unwrap();
    drop(store);

    let reopened = open(&dir);
    assert_eq!(reopened.len(), 0, "FALSE: the 3 records survive a reopen");
}

/// A missing or unexpected error.
#[test]
fn royal_bug_error() {
    let store = in_memory();
    let result = store.search(&QUERY, &SearchOptions::default());
    assert!(result.is_err(), "FALSE: a {DIM}-dimensional query is valid");
}

proptest! {
    // `failure_persistence: None`: a regressions file next to the specimen would fail the PR check.
    #![proptest_config(ProptestConfig {
        cases: 32,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    /// A property that some generated input breaks.
    #[test]
    fn royal_bug_property(
        query in prop::collection::vec(0.1f32..1.0, DIM),
        k in 1usize..=3,
    ) {
        let store = in_memory();
        let hits = store.search(&query, &SearchOptions::default().with_k(k)).unwrap().hits;
        prop_assert_eq!(hits.len(), k + 1, "FALSE: a search returns at most k hits");
    }
}
