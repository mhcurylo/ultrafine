//! Closed-store semantics and manifest user metadata.

use std::path::Path;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, FsyncPolicy, Metric, SearchOptions, StoreConfig, UltrafineError,
    UpsertRecord, UpsertRecordF64, VerifiedStore,
};

const DIM: usize = 8;

fn vec_for(seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(1);
    (0..DIM)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn rec(id: &str, seed: u64) -> UpsertRecord {
    UpsertRecord {
        id: Some(id.to_string()),
        doc_id: None,
        vector: vec_for(seed),
        payload: json!({"k": seed}),
    }
}

fn open(dir: &Path, auto_persist: bool, config: StoreConfig) -> VerifiedStore {
    VerifiedStore::open_or_create_with_config(
        "s",
        dir,
        Some(DIM),
        Metric::Cosine,
        auto_persist,
        false,
        config,
    )
    .unwrap()
}

fn is_closed<T: std::fmt::Debug>(r: ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::StoreClosed { .. }))
}

fn dir_listing(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

#[test]
fn close_is_idempotent_and_reads_keep_working() {
    let tmp = TempDir::new().unwrap();
    let live = tmp.path().join("live");
    let store = open(&live, true, StoreConfig::default());
    store.upsert(vec![rec("a", 1), rec("b", 2)]).unwrap();
    assert!(!store.is_closed());
    store.close().unwrap();
    assert!(store.is_closed());
    store.close().unwrap();
    store.flush().unwrap();

    assert_eq!(store.len(), 2);
    assert!(store.get("a").is_some());
    assert_eq!(store.count(None).unwrap(), 2);
    let res = store
        .search(&vec_for(1), &SearchOptions::default())
        .unwrap();
    assert!(!res.hits.is_empty());
    // save to a different directory still works after close.
    let other = tmp.path().join("other");
    store.save(&other).unwrap();
    let copy = VerifiedStore::load(&other, false, false).unwrap();
    assert_eq!(copy.len(), 2);
    drop(copy);
    let snap = tmp.path().join("snap");
    store.snapshot(&snap).unwrap();
    // ... but saving over the live directory does not.
    assert!(is_closed(store.save(&live)));
}

#[test]
fn every_mutator_rejected_after_close_without_touching_disk() {
    for auto_persist in [true, false] {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("store");
        let store = open(&dir, auto_persist, StoreConfig::default());
        store.upsert(vec![rec("a", 1)]).unwrap();
        store.checkpoint().unwrap();
        store.close().unwrap();

        let listing = dir_listing(&dir);
        let manifest = std::fs::read(dir.join("manifest.json")).unwrap();

        assert!(is_closed(store.upsert(vec![rec("x", 3)])));
        assert!(is_closed(store.upsert(Vec::new())));
        assert!(is_closed(store.upsert_f64(vec![UpsertRecordF64 {
            id: Some("y".into()),
            doc_id: None,
            vector: vec![0.5; DIM],
            payload: json!({}),
        }])));
        assert!(is_closed(store.update("a", Some(&vec_for(9)), None)));
        assert!(is_closed(store.update("missing", None, None)));
        assert!(is_closed(store.patch_payload("a", json!({"z": 1}))));
        assert!(is_closed(
            store.create_payload_index("k", FieldIndexType::Integer)
        ));
        assert!(is_closed(store.drop_payload_index("k")));
        assert!(is_closed(store.delete(&["a".to_string()])));
        assert!(is_closed(store.delete_by_doc_id("d")));
        assert!(is_closed(store.delete_by_filter(&FilterExpr::Eq {
            key: "k".into(),
            value: json!(1)
        })));
        assert!(is_closed(store.clear()));
        assert!(is_closed(store.compact()));
        assert!(is_closed(store.checkpoint()));
        assert!(is_closed(store.save(&dir)));

        assert_eq!(dir_listing(&dir), listing, "no new files/generations");
        assert_eq!(std::fs::read(dir.join("manifest.json")).unwrap(), manifest);
        assert_eq!(store.len(), 1);

        // lock released: a new writer can load and sees the pre-close state.
        let again = VerifiedStore::load(&dir, false, true).unwrap();
        assert_eq!(again.len(), 1);
        assert!(again.get("a").is_some());
        again.upsert(vec![rec("b", 2)]).unwrap();
    }
}

#[test]
fn ops_before_close_survive_with_relaxed_fsync() {
    for policy in [FsyncPolicy::Batched { max_ops: 1000 }, FsyncPolicy::None] {
        let tmp = TempDir::new().unwrap();
        let cfg = StoreConfig::default().with_fsync_policy(policy);
        let store = open(tmp.path(), true, cfg);
        store.upsert(vec![rec("a", 1)]).unwrap();
        store.checkpoint().unwrap();
        store.upsert(vec![rec("b", 2), rec("c", 3)]).unwrap();
        store.delete(&["a".to_string()]).unwrap();
        store.close().unwrap();
        let reloaded = VerifiedStore::load_with_config(tmp.path(), false, true, cfg).unwrap();
        assert_eq!(reloaded.len(), 2);
        assert!(reloaded.get("a").is_none());
        assert!(reloaded.get("b").is_some() && reloaded.get("c").is_some());
    }
}

#[test]
fn in_memory_store_close_rejects_mutation() {
    let store = VerifiedStore::new("m", Some(DIM), Metric::Cosine, None, false, false).unwrap();
    store.upsert(vec![rec("a", 1)]).unwrap();
    store.close().unwrap();
    assert!(store.is_closed());
    assert!(is_closed(store.upsert(vec![rec("b", 2)])));
    assert_eq!(store.len(), 1);
}
