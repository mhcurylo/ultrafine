//! Read-only shared open mode (`VerifiedStore::open_readonly`).

use crate::ids;
use ids::{IdName, rid};

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, Metric, SearchOptions, UltrafineError, UpsertRecord, VerifiedStore,
    payload,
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

fn open(dir: &Path, dim: Option<usize>, use_mmap: bool) -> VerifiedStore {
    VerifiedStore::options()
        .name("s")
        .dim(dim)
        .metric(Metric::Cosine)
        .mmap(use_mmap)
        .open_or_create(dir)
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
    s.delete(&[rid("a")]).unwrap();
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
        w.delete(&[rid("a")]).unwrap();
        let q = vec_for(2);
        let expect = w.search(&q, &SearchOptions::default()).unwrap();
        let expect_ids: Vec<_> = expect.hits.iter().map(|h| h.id.name()).collect();
        let expect_len = w.len();
        let expect_b = w.get(rid("b")).unwrap();
        assert!(is_locked(
            VerifiedStore::options().mmap(mmap).open_readonly(&dir)
        ));
        w.close().unwrap();

        let r1 = VerifiedStore::options()
            .mmap(mmap)
            .open_readonly(&dir)
            .unwrap();
        let r2 = VerifiedStore::options()
            .mmap(mmap)
            .open_readonly(&dir)
            .unwrap();
        for r in [&r1, &r2] {
            assert!(r.is_read_only());
            assert_eq!(r.len(), expect_len);
            assert_eq!(r.get(rid("b")).unwrap(), expect_b);
            assert!(r.get(rid("a")).unwrap().is_none());
            let got = r.search(&q, &SearchOptions::default()).unwrap();
            let ids: Vec<_> = got.hits.iter().map(|h| h.id.name()).collect();
            assert_eq!(ids, expect_ids);
        }
        assert!(is_locked(VerifiedStore::options().mmap(mmap).load(&dir)));
        assert!(is_locked(
            VerifiedStore::options()
                .name("s")
                .dim(DIM)
                .metric(Metric::Cosine)
                .mmap(mmap)
                .open_or_create(&dir)
        ));
        r1.close().unwrap();
        assert!(is_locked(VerifiedStore::options().mmap(mmap).load(&dir)));
        drop(r2);
        let w2 = VerifiedStore::options().mmap(mmap).load(&dir).unwrap();
        assert_eq!(w2.len(), expect_len);
    }
}

#[test]
fn rejects_every_mutator_then_closed() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    seeded(&dir);
    let r = VerifiedStore::options()
        .mmap(false)
        .open_readonly(&dir)
        .unwrap();
    let before = tree(&dir);
    let eq = FilterExpr::eq("k", json!(1));
    macro_rules! all {
        ($pred:ident) => {{
            assert!($pred(r.upsert(vec![rec("x", 3)])));
            assert!($pred(r.upsert::<f32>(Vec::new())));
            assert!($pred(r.upsert(vec![UpsertRecord::<f64>::new(vec![0.5; DIM]).with_id(rid("y"))])));
            assert!($pred(r.update_vector(rid("b"), &vec_for(9))));
            assert!($pred(r.update_payload(rid("missing"), payload!({}))));
            assert!($pred(r.update_payload(rid("b"), payload!({"z": 2}))));
            assert!($pred(r.patch_payload(rid("b"), payload!({"z": 1}))));
            assert!($pred(r.create_payload_index("k", FieldIndexType::Integer)));
            assert!($pred(r.drop_payload_index("k")));
            assert!($pred(r.delete(&[rid("b")])));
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
    assert_eq!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&other)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&snap)
            .unwrap()
            .len(),
        2
    );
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
    let r = VerifiedStore::options()
        .mmap(false)
        .open_readonly(&dir)
        .unwrap();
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

        let r = VerifiedStore::options()
            .mmap(false)
            .open_readonly(&dir)
            .unwrap();
        assert_eq!(r.len(), 2, "intact ops visible (b, c)");
        assert!(r.get(rid("c")).unwrap().is_some() && r.get(rid("a")).unwrap().is_none());
        drop(r);
        assert_eq!(std::fs::read(&wal).unwrap(), bytes_before);
        assert_eq!(tree(&dir), tree_before);

        // a writer still repairs it.
        let w = VerifiedStore::options().mmap(false).load(&dir).unwrap();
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
    let r = VerifiedStore::options()
        .mmap(false)
        .open_readonly(&dir)
        .unwrap();
    assert_eq!(r.len(), 2, "only the checkpointed state (a, b)");
    drop(r);
    assert_eq!(std::fs::read(&wal).unwrap(), &full[..5]);
    // writer repairs: header rewritten in full (longer than the 5-byte prefix).
    drop(VerifiedStore::options().mmap(false).load(&dir).unwrap());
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
    let r = VerifiedStore::options().open_readonly(&dir).unwrap();
    assert_eq!(r.len(), 2);
    drop(r);
    assert_eq!(tree(&dir), before);

    // no .lock: not created, open still works.
    std::fs::remove_file(dir.join(".lock")).unwrap();
    let before = tree(&dir);
    let r = VerifiedStore::options().open_readonly(&dir).unwrap();
    assert_eq!(r.len(), 2);
    assert!(!dir.join(".lock").exists());
    drop(r);
    assert_eq!(tree(&dir), before);
    assert!(!dir.join(".lock").exists());

    // missing dir -> NotFound, nothing created
    let missing = tmp.path().join("nope");
    assert!(matches!(
        VerifiedStore::options().mmap(false).open_readonly(&missing),
        Err(UltrafineError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound
    ));
    assert!(!missing.exists());

    // a directory without a store -> NotFound naming it
    let empty = tmp.path().join("empty");
    std::fs::create_dir(&empty).unwrap();
    let Err(UltrafineError::Io(e)) = VerifiedStore::options().open_readonly(&empty) else {
        panic!("an empty directory opened")
    };
    assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
    assert!(e.to_string().contains(&*empty.to_string_lossy()), "{e}");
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
    let r = VerifiedStore::options().open_readonly(&dir).unwrap();
    assert_eq!(r.len(), 1);
    assert!(
        !r.search(&vec_for(1), &SearchOptions::default())
            .unwrap()
            .hits
            .is_empty()
    );
    drop(r);
    assert_eq!(tree(&dir), before);
}
