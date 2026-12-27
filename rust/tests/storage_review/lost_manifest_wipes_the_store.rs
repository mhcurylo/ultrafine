//! `open_or_create` does not take a store whose `manifest.json` is missing for an empty directory.

use std::fs;
use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::{UltrafineError, UpsertRecord, VerifiedStore, payload};

const DIM: usize = 4;

fn rec(id: u64) -> UpsertRecord {
    UpsertRecord::new(vec![1.0, id as f32, 0.5, -0.25])
        .with_id(id)
        .with_payload(payload!({ "n": id }))
}

fn open(dir: &Path) -> ultrafine_vec::Result<VerifiedStore> {
    VerifiedStore::options().dim(DIM).open_or_create(dir)
}

#[test]
fn a_store_without_its_manifest_is_not_overwritten() {
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path()).unwrap();
    s.upsert(vec![rec(1), rec(2)]).unwrap();
    s.checkpoint().unwrap();
    s.upsert(vec![rec(3)]).unwrap();
    let old = tmp.path().join(format!("gen_{:06}", s.gen_id()));
    s.close().unwrap();
    drop(s);
    let manifest = fs::read(tmp.path().join("manifest.json")).unwrap();
    fs::remove_file(tmp.path().join("manifest.json")).unwrap();

    let opened = open(tmp.path()).map(|s| s.len());
    assert!(
        old.is_dir(),
        "open_or_create returned {opened:?} and deleted the old generation"
    );
    fs::write(tmp.path().join("manifest.json"), manifest).unwrap();
    assert_eq!(open(tmp.path()).unwrap().len(), 3);
}

/// Each kind of file that holds records is enough, whatever else is lost.
#[test]
fn any_part_of_a_store_is_enough() {
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path()).unwrap();
    s.upsert(vec![rec(1)]).unwrap();
    let (id, wal) = (s.gen_id(), format!("wal_{:06}.bin", s.gen_id()));
    s.close().unwrap();
    assert_eq!(id, 1);
    for part in [wal.as_str(), "gen_000002", "delta_000002"] {
        let lost = TempDir::new().unwrap();
        if part == wal {
            fs::copy(tmp.path().join(&wal), lost.path().join(&wal)).unwrap();
        } else {
            fs::create_dir(lost.path().join(part)).unwrap();
        }
        assert!(
            matches!(open(lost.path()), Err(UltrafineError::CorruptIndex(_))),
            "{part}"
        );
        assert!(lost.path().join(part).exists());
    }
}

/// A crash while the first generation was written leaves files without a manifest, and no record.
#[test]
fn a_create_that_crashed_can_be_repeated() {
    let tmp = TempDir::new().unwrap();
    open(tmp.path()).unwrap().close().unwrap();
    fs::remove_file(tmp.path().join("manifest.json")).unwrap();
    assert!(tmp.path().join("gen_000001/checksums.bin").exists());
    assert!(tmp.path().join("wal_000001.bin").exists());
    open(tmp.path()).unwrap().close().unwrap();

    fs::remove_file(tmp.path().join("manifest.json")).unwrap();
    fs::remove_file(tmp.path().join("wal_000001.bin")).unwrap();
    fs::remove_file(tmp.path().join("gen_000001/checksums.bin")).unwrap();
    assert!(open(tmp.path()).unwrap().is_empty());
}
