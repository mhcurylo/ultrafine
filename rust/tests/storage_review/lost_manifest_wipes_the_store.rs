//! `open_or_create` does not take a store whose `manifest.json` is missing for an empty directory.

use std::fs;
use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::{CheckStatus, UltrafineError, UpsertRecord, VerifiedStore, payload};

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

/// What an interrupted first save marked is replaced by the next one: with new files, and nothing
/// is left of the old ones. Until then no other call takes the directory for a store. A file of
/// someone else stays.
#[test]
fn a_marked_first_save_starts_again() {
    const MARKER: &str = ".manifest.json.creating";
    let tmp = TempDir::new().unwrap();
    let dir = &tmp.path().join("s");
    let s = VerifiedStore::options().dim(DIM).in_memory().unwrap();
    s.upsert(vec![rec(1)]).unwrap();
    s.snapshot(dir).unwrap();
    let s = open(dir).unwrap();
    s.upsert(vec![rec(3)]).unwrap();
    s.close().unwrap();
    drop(s);
    fs::remove_file(dir.join("manifest.json")).unwrap();
    let old = ["wal_000001.bin", "gen_000001/segment.bin"];
    let kept: Vec<Vec<u8>> = (old.iter().enumerate())
        .map(|(i, f)| {
            fs::hard_link(dir.join(f), tmp.path().join(i.to_string())).unwrap();
            fs::read(dir.join(f)).unwrap()
        })
        .collect();
    let ours = [
        "gen_000001/sparse.bin",
        "gen_000001/.checksums.bin.tmp.1",
        ".manifest.json.tmp.1.0",
        ".wal_000001.bin.tmp",
        ".fold_gen_000002/index.ufv",
        "gen_000003/segment.bin",
        "delta_000002/segment.bin",
        "wal_000002.bin",
    ];
    for f in ours {
        fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
        fs::write(dir.join(f), [7; 100]).unwrap();
    }
    fs::write(dir.join("notes.txt"), "mine").unwrap();
    assert!(matches!(open(dir), Err(UltrafineError::CorruptIndex(_))));
    fs::write(dir.join(MARKER), "").unwrap();

    let not_found = |r: ultrafine_vec::Result<VerifiedStore>| matches!(r, Err(UltrafineError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound);
    assert!(not_found(VerifiedStore::options().open_readonly(dir)));
    assert!(not_found(VerifiedStore::options().load(dir)));
    let report = VerifiedStore::verify_dir(dir).unwrap();
    assert_eq!((report.format_version, report.gen_id), (None, None));
    assert_eq!(report.checks.len(), 1);
    assert_eq!(report.checks[0].status, CheckStatus::Unchecked);
    assert!(ours.iter().all(|f| dir.join(f).exists()));

    let s = open(dir).unwrap();
    assert!(s.is_empty());
    s.upsert(vec![rec(2)]).unwrap();
    s.close().unwrap();
    drop(s);
    let mut names: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            ".lock",
            "gen_000001",
            "manifest.json",
            "notes.txt",
            "wal_000001.bin"
        ]
    );
    assert_eq!(fs::read(dir.join("notes.txt")).unwrap(), b"mine");
    assert!(!dir.join("gen_000001/sparse.bin").exists());
    assert!(!dir.join("gen_000001/.checksums.bin.tmp.1").exists());
    for (i, bytes) in kept.iter().enumerate() {
        assert_eq!(&fs::read(tmp.path().join(i.to_string())).unwrap(), bytes);
        assert_ne!(&fs::read(dir.join(old[i])).unwrap(), bytes);
    }

    // The marker went with the commit, so the loss of this manifest is seen. An open removes one
    // that was copied here.
    let manifest = fs::read(dir.join("manifest.json")).unwrap();
    fs::remove_file(dir.join("manifest.json")).unwrap();
    assert!(matches!(open(dir), Err(UltrafineError::CorruptIndex(_))));
    fs::write(dir.join("manifest.json"), manifest).unwrap();
    fs::write(dir.join(MARKER), "").unwrap();
    assert_eq!(open(dir).unwrap().len(), 1);
    assert!(!dir.join(MARKER).exists());
}
