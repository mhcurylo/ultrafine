//! Read-only shared open mode (`VerifiedStore::open_readonly`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, Metric, SearchOptions, StoreConfig, UltrafineError, UpsertRecord,
    UpsertRecordF64, VerifiedStore,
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
        sparse: None,
    }
}

fn open(dir: &Path, dim: Option<usize>, use_mmap: bool) -> VerifiedStore {
    VerifiedStore::open_or_create_with_config(
        "s",
        dir,
        dim,
        Metric::Cosine,
        true,
        use_mmap,
        StoreConfig::default(),
    )
    .unwrap()
}

fn md(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn is_ro<T: std::fmt::Debug>(r: ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::ReadOnlyStore { .. }))
}

fn is_closed<T: std::fmt::Debug>(r: ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::StoreClosed { .. }))
}

fn is_locked<T>(r: ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::StoreLocked { .. }))
}

/// a deleted, b + c live (b checkpointed, c and the delete only in the WAL).
fn seeded(dir: &Path) {
    let s = open(dir, Some(DIM), false);
    s.upsert(vec![rec("a", 1), rec("b", 2)]).unwrap();
    s.checkpoint().unwrap();
    s.upsert(vec![rec("c", 3)]).unwrap();
    s.delete(&["a".to_string()]).unwrap();
    s.close().unwrap();
}

type Tree = Vec<(String, u64, SystemTime)>;

fn tree(dir: &Path) -> Tree {
    fn walk(dir: &Path, base: &Path, out: &mut Tree) {
        for e in std::fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            let md = e.metadata().unwrap();
            let rel = e
                .path()
                .strip_prefix(base)
                .unwrap()
                .to_string_lossy()
                .into_owned();
            out.push((rel, md.len(), md.modified().unwrap()));
            if md.is_dir() {
                walk(&e.path(), base, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

fn active_wal(dir: &Path) -> PathBuf {
    let m: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    dir.join(m["wal_file"].as_str().unwrap())
}

#[test]
fn many_readers_match_writer_and_exclude_writers() {
    for mmap in [false, true] {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("s");
        let w = open(&dir, Some(DIM), mmap);
        w.upsert(vec![rec("a", 1), rec("b", 2), rec("c", 3)])
            .unwrap();
        w.delete(&["a".to_string()]).unwrap();
        let q = vec_for(2);
        let expect = w.search(&q, &SearchOptions::default()).unwrap();
        let expect_ids: Vec<_> = expect.hits.iter().map(|h| h.id.clone()).collect();
        let expect_len = w.len();
        let expect_b = w.get("b");
        assert!(is_locked(VerifiedStore::open_readonly(&dir, mmap)));
        w.close().unwrap();

        let r1 = VerifiedStore::open_readonly(&dir, mmap).unwrap();
        let r2 = VerifiedStore::open_readonly(&dir, mmap).unwrap();
        for r in [&r1, &r2] {
            assert!(r.is_read_only());
            assert_eq!(r.len(), expect_len);
            assert_eq!(r.get("b"), expect_b);
            assert!(r.get("a").is_none());
            let got = r.search(&q, &SearchOptions::default()).unwrap();
            let ids: Vec<_> = got.hits.iter().map(|h| h.id.clone()).collect();
            assert_eq!(ids, expect_ids);
        }
        assert!(is_locked(VerifiedStore::load(&dir, mmap, true)));
        assert!(is_locked(VerifiedStore::open_or_create(
            "s",
            &dir,
            Some(DIM),
            Metric::Cosine,
            true,
            mmap
        )));
        r1.close().unwrap();
        assert!(is_locked(VerifiedStore::load(&dir, mmap, true)));
        drop(r2);
        let w2 = VerifiedStore::load(&dir, mmap, true).unwrap();
        assert_eq!(w2.len(), expect_len);
    }
}

#[test]
fn rejects_every_mutator_then_closed() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    seeded(&dir);
    let r = VerifiedStore::open_readonly(&dir, false).unwrap();
    let before = tree(&dir);
    let eq = FilterExpr::Eq {
        key: "k".into(),
        value: json!(1),
    };
    macro_rules! all {
        ($pred:ident) => {{
            assert!($pred(r.upsert(vec![rec("x", 3)])));
            assert!($pred(r.upsert(Vec::new())));
            assert!($pred(r.upsert_f64(vec![UpsertRecordF64 {
                id: Some("y".into()),
                doc_id: None,
                vector: vec![0.5; DIM],
                payload: json!({}),
                sparse: None,
            }])));
            assert!($pred(r.update("b", Some(&vec_for(9)), None)));
            assert!($pred(r.update("missing", None, None)));
            assert!($pred(r.patch_payload("b", json!({"z": 1}))));
            assert!($pred(r.create_payload_index("k", FieldIndexType::Integer)));
            assert!($pred(r.drop_payload_index("k")));
            assert!($pred(r.delete(&["b".to_string()])));
            assert!($pred(r.delete_by_doc_id("d")));
            assert!($pred(r.delete_by_filter(&eq)));
            assert!($pred(r.clear()));
            assert!($pred(r.compact()));
            assert!($pred(r.checkpoint()));
            assert!($pred(r.save(&dir)));
            assert!($pred(r.set_metadata(md(&[("a", "b")]))));
        }};
    }
    all!(is_ro);
    r.flush().unwrap();
    assert_eq!(r.len(), 2);
    assert_eq!(tree(&dir), before, "rejected mutations touched disk");

    // save/snapshot into a different directory keep working.
    let other = tmp.path().join("other");
    r.save(&other).unwrap();
    let snap = tmp.path().join("snap");
    r.snapshot(&snap).unwrap();
    assert_eq!(VerifiedStore::load(&other, false, false).unwrap().len(), 2);
    assert_eq!(VerifiedStore::load(&snap, false, false).unwrap().len(), 2);
    assert!(!r.is_closed());

    r.close().unwrap();
    assert!(r.is_closed());
    r.close().unwrap();
    all!(is_closed);
    assert_eq!(tree(&dir), before);
}

#[test]
fn metadata_readable_not_writable() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let w = open(&dir, Some(DIM), false);
    w.upsert(vec![rec("a", 1)]).unwrap();
    w.set_metadata(md(&[("embedder", "bge")])).unwrap();
    w.close().unwrap();
    let r = VerifiedStore::open_readonly(&dir, false).unwrap();
    assert_eq!(r.metadata(), md(&[("embedder", "bge")]));
    assert!(is_ro(r.set_metadata(BTreeMap::new())));
    assert_eq!(r.metadata(), md(&[("embedder", "bge")]));
}

#[test]
fn torn_wal_tail_is_skipped_without_repair() {
    let garbages: Vec<Vec<u8>> = vec![
        vec![0xAA, 0xBB],             // rem < 4
        vec![0x40, 0, 0, 0, 1, 2, 3], // partial frame
        {
            let mut v = vec![9u8, 0, 0, 0]; // complete frame with bad CRC
            v.extend_from_slice(&[0u8; 9 + 4]);
            v
        },
    ];
    for garbage in garbages {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("s");
        seeded(&dir);
        let wal = active_wal(&dir);
        let mut f = std::fs::OpenOptions::new().append(true).open(&wal).unwrap();
        std::io::Write::write_all(&mut f, &garbage).unwrap();
        drop(f);
        let bytes_before = std::fs::read(&wal).unwrap();
        let tree_before = tree(&dir);

        let r = VerifiedStore::open_readonly(&dir, false).unwrap();
        assert_eq!(r.len(), 2, "intact ops visible (b, c)");
        assert!(r.get("c").is_some() && r.get("a").is_none());
        drop(r);
        assert_eq!(std::fs::read(&wal).unwrap(), bytes_before);
        assert_eq!(tree(&dir), tree_before);

        // a writer still repairs it.
        let w = VerifiedStore::load(&dir, false, true).unwrap();
        assert_eq!(w.len(), 2);
        drop(w);
        assert_eq!(
            std::fs::read(&wal).unwrap().len(),
            bytes_before.len() - garbage.len()
        );
    }
}

#[test]
fn short_wal_header_is_not_rewritten() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    seeded(&dir);
    let wal = active_wal(&dir);
    let full = std::fs::read(&wal).unwrap();
    std::fs::write(&wal, &full[..5]).unwrap();
    let r = VerifiedStore::open_readonly(&dir, false).unwrap();
    assert_eq!(r.len(), 2, "only the checkpointed state (a, b)");
    drop(r);
    assert_eq!(std::fs::read(&wal).unwrap(), &full[..5]);
    // writer repairs: header rewritten in full (longer than the 5-byte prefix).
    drop(VerifiedStore::load(&dir, false, true).unwrap());
    let fixed = std::fs::read(&wal).unwrap();
    assert!(fixed.len() > 5 && fixed[..5] == full[..5]);
}

#[test]
fn open_leaves_directory_untouched() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    seeded(&dir);
    // orphans a writer would delete
    std::fs::create_dir(dir.join("gen_000099")).unwrap();
    std::fs::write(dir.join("gen_000099").join("junk"), b"x").unwrap();
    std::fs::write(dir.join("wal_000099.bin"), b"junk").unwrap();
    let before = tree(&dir);
    let r = VerifiedStore::open_readonly(&dir, true).unwrap();
    assert_eq!(r.len(), 2);
    drop(r);
    assert_eq!(tree(&dir), before);

    // no .lock: not created, open still works.
    std::fs::remove_file(dir.join(".lock")).unwrap();
    let before = tree(&dir);
    let r = VerifiedStore::open_readonly(&dir, true).unwrap();
    assert_eq!(r.len(), 2);
    assert!(!dir.join(".lock").exists());
    drop(r);
    assert_eq!(tree(&dir), before);
    assert!(!dir.join(".lock").exists());

    // missing dir -> NotFound, nothing created
    let missing = tmp.path().join("nope");
    assert!(matches!(
        VerifiedStore::open_readonly(&missing, false),
        Err(UltrafineError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound
    ));
    assert!(!missing.exists());
}

#[test]
fn mmap_store_whose_first_upsert_is_wal_only_stays_in_memory() {
    // dim unknown at checkpoint time: a writer would create exact_i16.bin when replaying.
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let w = open(&dir, None, true);
    w.checkpoint().unwrap();
    w.upsert(vec![rec("a", 1)]).unwrap();
    w.close().unwrap();
    let before = tree(&dir);
    let r = VerifiedStore::open_readonly(&dir, true).unwrap();
    assert_eq!(r.len(), 1);
    assert!(!r
        .search(&vec_for(1), &SearchOptions::default())
        .unwrap()
        .hits
        .is_empty());
    drop(r);
    assert_eq!(tree(&dir), before);
}

#[test]
fn legacy_root_layout() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let w = open(&dir, Some(DIM), false);
    w.upsert(vec![rec("a", 1), rec("b", 2)]).unwrap();
    w.checkpoint().unwrap();
    w.close().unwrap();
    drop(w);
    // Rebuild a legacy root layout from the generation directory.
    let wal = active_wal(&dir);
    let gen = dir.join(format!(
        "gen_{}",
        &wal.file_name().unwrap().to_string_lossy()[4..10]
    ));
    for e in std::fs::read_dir(&gen).unwrap() {
        let e = e.unwrap();
        std::fs::copy(e.path(), dir.join(e.file_name())).unwrap();
    }
    std::fs::remove_dir_all(&gen).unwrap();
    std::fs::remove_file(dir.join("manifest.json")).unwrap();
    std::fs::remove_file(wal).unwrap();
    let before = tree(&dir);
    let r = VerifiedStore::open_readonly(&dir, true).unwrap();
    assert_eq!(r.len(), 2);
    assert!(r.get("a").is_some());
    assert!(is_ro(r.upsert(vec![rec("z", 5)])));
    assert!(is_ro(r.checkpoint()));
    drop(r);
    assert_eq!(tree(&dir), before, "legacy layout must not be upgraded");
    // a writer upgrades it as before
    let w = VerifiedStore::load(&dir, false, true).unwrap();
    w.upsert(vec![rec("z", 5)]).unwrap();
    assert!(dir.join("manifest.json").exists());
}
