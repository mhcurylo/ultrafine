//! Closed-store semantics and manifest user metadata.

use crate::ids;
use ids::rid;

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::{
    ExactRecord, FieldIndexType, FilterExpr, FsyncPolicy, Metric, SearchOptions, StoreOptions,
    UltrafineError, UpsertRecord, VerifiedStore, payload,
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

/// A copy of `fixtures/store_v0_4_1`, written by 0.4.1: Main, two delta chunks and a WAL tail, with
/// deletions, payload patches, expiries, sparse parts, a payload index and metadata.
fn store_v0_4_1(dir: &Path) {
    fn copy(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).unwrap();
        for e in std::fs::read_dir(src).unwrap().map(Result::unwrap) {
            let to = dst.join(e.file_name());
            if e.path().is_dir() {
                copy(&e.path(), &to);
            } else {
                std::fs::copy(e.path(), &to).unwrap();
            }
        }
    }
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/store_v0_4_1");
    copy(&src, dir);
}

/// The manifest's `format_version`, and the version of each `index.ufv`, Main first.
fn versions(dir: &Path) -> (u32, Vec<u32>) {
    let m = ultrafine_vec::disk::manifest::read_manifest(dir).unwrap();
    let main = std::iter::once(format!("gen_{:06}", m.main_gen));
    let files = main.chain(m.chunks.iter().map(|c| format!("delta_{c:06}")));
    let version = |d: String| {
        let bytes = std::fs::read(dir.join(d).join("index.ufv")).unwrap();
        u32::from_le_bytes(bytes[8..12].try_into().unwrap())
    };
    (m.format_version, files.map(version).collect())
}

/// The version in the header of the active WAL.
fn wal_version(dir: &Path) -> u32 {
    let m = ultrafine_vec::disk::manifest::read_manifest(dir).unwrap();
    let bytes = std::fs::read(dir.join(m.wal_file)).unwrap();
    u32::from_le_bytes(bytes[4..8].try_into().unwrap())
}

/// Every hit of `s` equals that of an in-memory store of the same exact vectors.
fn assert_searches_right(s: &VerifiedStore) {
    let page = s.list_page(None, usize::MAX, None, true).unwrap();
    let rows = page.records.into_iter().zip(page.vectors.unwrap());
    let fresh = VerifiedStore::in_memory(Some(DIM), Metric::Cosine).unwrap();
    let rows = rows.map(|(r, v)| ExactRecord::new(r.id, v).with_payload(r.payload));
    fresh.upsert_exact(rows.collect()).unwrap();
    let opts = SearchOptions::default().with_k(20);
    let filtered = opts.clone().with_filter(FilterExpr::eq("g", 1));
    for seed in 0..20 {
        for o in [&opts, &filtered] {
            let [got, want] = [s, &fresh].map(|s| s.search(&vec_for(seed), o).unwrap().hits);
            let key = |h: &ultrafine_vec::StoreSearchHit| (h.id, h.score.to_bits());
            assert_eq!(got.len(), 20);
            assert!(got.iter().map(key).eq(want.iter().map(key)), "query {seed}");
        }
    }
}

/// A store of 0.4.1 is read as 0.4.1 read it. It stays version 2, with files that 0.4.1 reads,
/// until a checkpoint writes an `index.ufv` that 0.4.1 cannot read.
#[test]
fn a_store_of_0_4_1_opens_and_a_checkpoint_makes_it_version_3() {
    // `state_hash(now_ms=0)` of 0.4.1.
    const HASH: &str = "e1fd7db87be6fc75a86fe30fea2ad7b41d87a866f91a0bdc84eb9fa6106175e7";
    let hash = |s: &VerifiedStore| -> String {
        let h = s.state_hash(Some(0)).unwrap();
        h.iter().map(|b| format!("{b:02x}")).collect()
    };
    let load = |dir: &Path| VerifiedStore::options().load(dir).unwrap();
    let check = |dir: &Path, want: &str| {
        let rep = VerifiedStore::verify_dir(dir).unwrap();
        assert!(rep.is_ok(), "{rep:#?}");
        for mmap in [false, true] {
            let o = VerifiedStore::options().mmap(mmap);
            let s = o.open_readonly(dir).unwrap();
            assert_eq!(hash(&s), want);
            assert_searches_right(&s);
        }
        versions(dir)
    };
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    store_v0_4_1(&dir);
    assert_eq!(check(&dir, HASH), (2, vec![4, 4, 4]));

    // Writes that only log or only change the manifest.
    let s = load(&dir);
    assert_eq!((s.last_seq(), s.metadata()), (1084, md(&[("by", "0.4.1")])));
    s.set_metadata(md(&[("by", "0.5.0")])).unwrap();
    s.upsert(vec![rec("a", 1)]).unwrap();
    let copy = tmp.path().join("backup");
    s.backup(&copy).unwrap();
    let want = hash(&s);
    drop(s);
    assert_eq!(check(&dir, &want), (2, vec![4, 4, 4]));
    assert_eq!(check(&copy, &want), (2, vec![4, 4, 4]));
    assert_eq!((wal_version(&dir), wal_version(&copy)), (3, 3));

    // A delta chunk on top of files of version 4.
    let s = load(&dir);
    s.checkpoint().unwrap();
    drop(s);
    let (version, files) = check(&dir, &want);
    assert_eq!((version, files[0], files.last()), (3, 4, Some(&5)));
    assert_eq!(wal_version(&dir), 4);

    // A fold reads files of both versions and writes one of the current version.
    let s = load(&dir);
    s.upsert((0..1100).map(|i| rec(&format!("f{i}"), i)).collect())
        .unwrap();
    s.checkpoint().unwrap();
    let want = hash(&s);
    drop(s);
    assert_eq!(check(&dir, &want), (3, vec![5]));

    // A compaction without a checkpoint before it.
    let s = load(&copy);
    let want = hash(&s);
    s.compact().unwrap();
    drop(s);
    assert_eq!(check(&copy, &want), (3, vec![5]));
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
