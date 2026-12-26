//! Closed-store semantics and manifest user metadata.

use crate::ids;
use ids::rid;

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, FsyncPolicy, Metric, SearchOptions, StoreOptions, UltrafineError,
    UpsertRecord, VerifiedStore, payload,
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
    UpsertRecord::new(vec_for(seed))
        .with_id(rid(id))
        .with_payload(payload!({"k": seed}))
}

fn open(dir: &Path, durability: Durability, config: StoreOptions) -> VerifiedStore {
    config
        .name("s")
        .dim(DIM)
        .metric(Metric::Cosine)
        .durability(durability)
        .mmap(false)
        .open_or_create(dir)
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
    let store = open(&live, Durability::Wal, VerifiedStore::options());
    store.upsert(vec![rec("a", 1), rec("b", 2)]).unwrap();
    assert!(!store.is_closed());
    store.close().unwrap();
    assert!(store.is_closed());
    store.close().unwrap();
    store.flush().unwrap();

    assert_eq!(store.len(), 2);
    assert!(store.get(rid("a")).unwrap().is_some());
    assert_eq!(store.count(None).unwrap(), 2);
    let res = store
        .search(&vec_for(1), &SearchOptions::default())
        .unwrap();
    assert!(!res.hits.is_empty());
    // save to a different directory still works after close.
    let other = tmp.path().join("other");
    store.save(&other).unwrap();
    let copy = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&other)
        .unwrap();
    assert_eq!(copy.len(), 2);
    drop(copy);
    let snap = tmp.path().join("snap");
    store.snapshot(&snap).unwrap();
    // ... but saving over the live directory does not.
    assert!(is_closed(store.save(&live)));
}

#[test]
fn every_mutator_rejected_after_close_without_touching_disk() {
    for durability in [Durability::Wal, Durability::Manual] {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("store");
        let store = open(&dir, durability, VerifiedStore::options());
        store.upsert(vec![rec("a", 1)]).unwrap();
        store.checkpoint().unwrap();
        store.close().unwrap();

        let listing = dir_listing(&dir);
        let manifest = std::fs::read(dir.join("manifest.json")).unwrap();

        assert!(is_closed(store.upsert(vec![rec("x", 3)])));
        assert!(is_closed(store.upsert::<f32>(Vec::new())));
        assert!(is_closed(store.upsert(vec![
            UpsertRecord::<f64>::new(vec![0.5; DIM]).with_id(rid("y"))
        ])));
        assert!(is_closed(store.update_vector(rid("a"), &vec_for(9))));
        assert!(is_closed(
            store.update_payload(rid("missing"), payload!({}))
        ));
        assert!(is_closed(
            store.update_payload(rid("a"), payload!({"z": 2}))
        ));
        assert!(is_closed(store.patch_payload(rid("a"), payload!({"z": 1}))));
        assert!(is_closed(
            store.create_payload_index("k", FieldIndexType::Integer)
        ));
        assert!(is_closed(store.drop_payload_index("k")));
        assert!(is_closed(store.delete(&[rid("a")])));
        assert!(is_closed(store.delete_by_doc_id("d")));
        assert!(is_closed(
            store.delete_by_filter(&FilterExpr::eq("k", json!(1)))
        ));
        assert!(is_closed(store.clear()));
        assert!(is_closed(store.compact()));
        assert!(is_closed(store.checkpoint()));
        assert!(is_closed(store.save(&dir)));

        assert_eq!(dir_listing(&dir), listing, "no new files/generations");
        assert_eq!(std::fs::read(dir.join("manifest.json")).unwrap(), manifest);
        assert_eq!(store.len(), 1);

        // lock released: a new writer can load and sees the pre-close state.
        let again = VerifiedStore::options().mmap(false).load(&dir).unwrap();
        assert_eq!(again.len(), 1);
        assert!(again.get(rid("a")).unwrap().is_some());
        again.upsert(vec![rec("b", 2)]).unwrap();
    }
}

#[test]
fn ops_before_close_survive_with_relaxed_fsync() {
    for policy in [
        FsyncPolicy::Batched {
            max_ops: 1000,
            max_ms: None,
        },
        FsyncPolicy::None,
    ] {
        let tmp = TempDir::new().unwrap();
        let cfg = VerifiedStore::options().fsync_policy(policy);
        let store = open(tmp.path(), Durability::Wal, cfg.clone());
        store.upsert(vec![rec("a", 1)]).unwrap();
        store.checkpoint().unwrap();
        store.upsert(vec![rec("b", 2), rec("c", 3)]).unwrap();
        store.delete(&[rid("a")]).unwrap();
        store.close().unwrap();
        let reloaded = cfg.mmap(false).load(tmp.path()).unwrap();
        assert_eq!(reloaded.len(), 2);
        assert!(reloaded.get(rid("a")).unwrap().is_none());
        assert!(
            reloaded.get(rid("b")).unwrap().is_some() && reloaded.get(rid("c")).unwrap().is_some()
        );
    }
}

#[test]
fn in_memory_store_close_rejects_mutation() {
    let store = VerifiedStore::options()
        .name("m")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    store.upsert(vec![rec("a", 1)]).unwrap();
    store.close().unwrap();
    assert!(store.is_closed());
    assert!(is_closed(store.upsert(vec![rec("b", 2)])));
    assert_eq!(store.len(), 1);
}

fn md(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

#[test]
fn metadata_roundtrip_and_interleaved_with_wal_ops() {
    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path(), Durability::Wal, VerifiedStore::options());
    assert!(store.metadata().is_empty());
    store
        .set_metadata(md(&[("embedder", "bge-small"), ("v", "1")]))
        .unwrap();
    store.close().unwrap();
    let r = VerifiedStore::options()
        .mmap(false)
        .load(tmp.path())
        .unwrap();
    assert_eq!(r.metadata(), md(&[("embedder", "bge-small"), ("v", "1")]));
    drop(r);

    // set -> upsert -> reload (last_seq hazard: manifest.last_seq must stay the checkpoint base)
    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path(), Durability::Wal, VerifiedStore::options());
    store.upsert(vec![rec("a", 1)]).unwrap();
    store.checkpoint().unwrap();
    store.upsert(vec![rec("b", 2)]).unwrap();
    store.set_metadata(md(&[("k", "v")])).unwrap();
    store.upsert(vec![rec("c", 3)]).unwrap();
    store.close().unwrap();
    let r = VerifiedStore::options()
        .mmap(false)
        .load(tmp.path())
        .unwrap();
    assert_eq!(r.len(), 3);
    assert_eq!(r.metadata(), md(&[("k", "v")]));
    drop(r);

    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path(), Durability::Wal, VerifiedStore::options());
    store
        .create_payload_index("k", FieldIndexType::Integer)
        .unwrap();
    store.upsert(vec![rec("a", 1)]).unwrap();
    store.set_metadata(md(&[("x", "1"), ("y", "2")])).unwrap();
    store.upsert(vec![rec("b", 2)]).unwrap();
    store.set_metadata(md(&[("x", "3")])).unwrap();
    store.upsert(vec![rec("c", 3)]).unwrap();
    assert!(store.drop_payload_index("k").unwrap());
    store.upsert(vec![rec("d", 4)]).unwrap();
    store.close().unwrap();
    let r = VerifiedStore::options()
        .mmap(false)
        .load(tmp.path())
        .unwrap();
    assert_eq!(r.len(), 4);
    assert!(r.list_payload_indexes().is_empty());
    assert_eq!(r.metadata(), md(&[("x", "3")]));
}

#[test]
fn metadata_survives_checkpoint_compact_and_save() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("live");
    let store = open(&dir, Durability::Wal, VerifiedStore::options());
    store.upsert(vec![rec("a", 1), rec("b", 2)]).unwrap();
    store.set_metadata(md(&[("m", "1")])).unwrap();
    store.checkpoint().unwrap();
    store.delete(&[rid("a")]).unwrap();
    store.compact().unwrap();
    let other = tmp.path().join("other");
    store.save(&other).unwrap();
    store.close().unwrap();
    let r = VerifiedStore::options().mmap(false).load(&dir).unwrap();
    assert_eq!(r.metadata(), md(&[("m", "1")]));
    assert_eq!(r.len(), 1);
    let o = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&other)
        .unwrap();
    assert_eq!(o.metadata(), md(&[("m", "1")]));
}

#[test]
fn metadata_with_manual_durability_updates_existing_manifest_only() {
    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path(), Durability::Manual, VerifiedStore::options());
    // no manifest yet and manual durability: stays in memory
    store.set_metadata(md(&[("a", "1")])).unwrap();
    assert!(!tmp.path().join("manifest.json").exists());
    store.upsert(vec![rec("a", 1)]).unwrap();
    store.checkpoint().unwrap();
    store.set_metadata(md(&[("a", "2")])).unwrap();
    store.close().unwrap();
    let r = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(tmp.path())
        .unwrap();
    assert_eq!(r.metadata(), md(&[("a", "2")]));
}

/// A store of version 2 opens, and keeps its version until a checkpoint writes files that a build
/// for version 2 cannot read.
#[test]
fn a_version_2_store_opens_and_a_checkpoint_makes_it_version_3() {
    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path(), Durability::Wal, VerifiedStore::options());
    store.upsert(vec![rec("a", 1), rec("b", 2)]).unwrap();
    store.checkpoint().unwrap();
    store.close().unwrap();
    drop(store);
    let path = tmp.path().join("manifest.json");
    let read =
        || -> serde_json::Value { serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap() };
    let mut manifest = read();
    assert_eq!(manifest["format_version"], json!(3));
    manifest["format_version"] = json!(2);
    std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();

    let ro = VerifiedStore::options().open_readonly(tmp.path()).unwrap();
    assert_eq!(ro.count(None).unwrap(), 2);
    drop(ro);
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert!(rep.is_ok(), "{rep:#?}");
    assert_eq!(rep.format_version, Some(2));

    let store = open(tmp.path(), Durability::Wal, VerifiedStore::options());
    store.upsert(vec![rec("c", 3)]).unwrap();
    assert_eq!(read()["format_version"], json!(2));
    store.checkpoint().unwrap();
    assert_eq!(read()["format_version"], json!(3));
    store.close().unwrap();
    drop(store);
    let store = open(tmp.path(), Durability::Wal, VerifiedStore::options());
    assert_eq!(store.count(None).unwrap(), 3);
}

/// A directory of another format version is refused by every way in, and left as it was.
#[test]
fn other_format_versions_are_refused_and_left_alone() {
    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path(), Durability::Wal, VerifiedStore::options());
    store.upsert(vec![rec("a", 1)]).unwrap();
    store.close().unwrap();
    drop(store);
    let path = tmp.path().join("manifest.json");
    // The manifest of version 1 has fields this version does not know, and lacks others.
    let old = br#"{"format_version":1,"gen_id":7,"wal_file":"wal_000007.bin","dim":4,"metric":"cosine","last_seq":0}"#;
    // A generation the manifest does not name: opening a readable store would remove it.
    std::fs::create_dir(tmp.path().join("gen_000099")).unwrap();
    let names = || {
        let mut v: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        v.sort();
        v
    };
    let mut newer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    newer["format_version"] = json!(4);
    for (want, manifest) in [(1, old.to_vec()), (4, serde_json::to_vec(&newer).unwrap())] {
        std::fs::write(&path, &manifest).unwrap();
        let before = names();
        let o = || VerifiedStore::options().mmap(false);
        let refused = |what: &str, r: ultrafine_vec::Result<()>| match r {
            Err(UltrafineError::UnsupportedFormat { found, supported }) => {
                assert_eq!((found, supported), (want, 3), "{what}");
            }
            other => panic!("{what}: {other:?}"),
        };
        refused("load", o().load(tmp.path()).map(|_| ()));
        refused(
            "open_or_create",
            o().name("s")
                .dim(DIM)
                .metric(Metric::Cosine)
                .open_or_create(tmp.path())
                .map(|_| ()),
        );
        refused("open_readonly", o().open_readonly(tmp.path()).map(|_| ()));
        refused(
            "verify_dir",
            VerifiedStore::verify_dir(tmp.path()).map(|_| ()),
        );
        let mem = VerifiedStore::options()
            .name("m")
            .dim(DIM)
            .metric(Metric::Cosine)
            .in_memory()
            .unwrap();
        refused("save over it", mem.save(tmp.path()));
        assert_eq!(names(), before);
        assert_eq!(std::fs::read(&path).unwrap(), manifest);
    }
}

#[test]
fn metadata_validation_and_closed() {
    let store = VerifiedStore::options()
        .name("m")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let invalid = |m: BTreeMap<String, String>| {
        matches!(
            store.set_metadata(m),
            Err(UltrafineError::InvalidParameter(_))
        )
    };
    assert!(invalid(md(&[("", "v")])));
    assert!(invalid(
        [("k".repeat(129), "v".to_string())].into_iter().collect()
    ));
    assert!(invalid(
        [("k".to_string(), "v".repeat(4097))].into_iter().collect()
    ));
    assert!(invalid(
        (0..65).map(|i| (format!("k{i}"), String::new())).collect()
    ));
    // boundaries are accepted
    let ok: BTreeMap<String, String> = (0..64)
        .map(|i| (format!("{i:0>128}"), "v".repeat(4096)))
        .collect();
    store.set_metadata(ok.clone()).unwrap();
    assert_eq!(store.metadata(), ok);
    // a rejected set leaves the old value in place
    assert!(invalid(md(&[("", "v")])));
    assert_eq!(store.metadata(), ok);
    store.close().unwrap();
    assert!(is_closed(store.set_metadata(md(&[("a", "b")]))));
    assert_eq!(store.metadata(), ok);
}
