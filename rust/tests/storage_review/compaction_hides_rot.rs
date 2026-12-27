//! A damaged INT16 row is never copied under fresh checksums.
//!
//! The bytes of a mapped `exact_i16.bin` are not checked at open. Checkpoints, folds, compactions
//! and copies check each block they read, so the checksums that show the damage stay.

use std::fs;
use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::{ExactVector, UltrafineError, UpsertRecord, VerifiedStore, payload};

const DIM: usize = 4;

fn rec(id: u64) -> UpsertRecord {
    UpsertRecord::new(vec![1.0, id as f32, 0.5, -0.25])
        .with_id(id)
        .with_payload(payload!({ "n": id }))
}

fn open(dir: &Path) -> ultrafine_vec::Result<VerifiedStore> {
    VerifiedStore::options().dim(DIM).open_or_create(dir)
}

fn vectors(s: &VerifiedStore) -> Vec<ExactVector> {
    s.list_page(None, 100, None, true).unwrap().vectors.unwrap()
}

/// A store of 8 records whose first stored vector was damaged on disk, and the vectors written.
fn damaged(tmp: &TempDir) -> (VerifiedStore, Vec<ExactVector>) {
    let s = open(tmp.path()).unwrap();
    s.upsert((1..=8).map(rec).collect()).unwrap();
    s.checkpoint().unwrap();
    let written = vectors(&s);
    let exact = tmp
        .path()
        .join(format!("gen_{:06}/exact_i16.bin", s.gen_id()));
    s.close().unwrap();
    drop(s);

    let mut b = fs::read(&exact).unwrap();
    b[0] ^= 0x10;
    fs::write(&exact, b).unwrap();

    let s = open(tmp.path()).unwrap();
    assert!(
        !s.verify().unwrap().is_ok(),
        "control: the damage is found before"
    );
    (s, written)
}

#[test]
fn damage_that_verify_finds_is_still_found_after_a_compaction() {
    let tmp = TempDir::new().unwrap();
    let (s, written) = damaged(&tmp);
    let compacted = s.compact();
    let ok = s.verify().unwrap().is_ok();
    assert!(
        compacted.is_err() || !ok || vectors(&s) == written,
        "compact() returned Ok, verify() is clean, and a stored vector differs from the one written"
    );
}

/// No call here asks for a compaction: only upserts and checkpoints.
#[test]
fn damage_that_verify_finds_is_still_found_after_ordinary_writes() {
    let tmp = TempDir::new().unwrap();
    let (s, written) = damaged(&tmp);
    for round in 0..20u64 {
        let from = 100 + round * 200;
        s.upsert((from..from + 200).map(rec).collect()).unwrap();
        if s.checkpoint().is_err() {
            return;
        }
    }
    let ok = s.verify().unwrap().is_ok();
    assert!(
        !ok || vectors(&s)[..8] == written[..],
        "damage was given valid checksums"
    );
}

#[test]
fn a_snapshot_of_a_damaged_store_is_refused_or_reports_it() {
    let tmp = TempDir::new().unwrap();
    let (s, _) = damaged(&tmp);
    let dest = TempDir::new().unwrap();
    let dest = dest.path().join("copy");
    if s.snapshot(&dest).is_ok() {
        assert!(
            !VerifiedStore::verify_dir(&dest).unwrap().is_ok(),
            "the copy verifies clean"
        );
    }
}

/// Read into memory, the rows are checked at open.
#[test]
fn damaged_rows_are_not_loaded_into_memory() {
    let tmp = TempDir::new().unwrap();
    drop(damaged(&tmp));
    let r = VerifiedStore::options().mmap(false).load(tmp.path());
    assert!(matches!(r, Err(UltrafineError::CorruptIndex(m)) if m.contains("exact_i16.bin")));
}

/// Damage in a chunk that later writes would merge into the Delta in memory: they succeed, keep
/// the chunk's file as the source of its rows, and every copy to disk is refused.
#[test]
fn damage_in_a_chunk_is_found_after_the_delta_merged() {
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path()).unwrap();
    s.upsert((0..5000).map(rec).collect()).unwrap();
    s.checkpoint().unwrap();
    let main = s.gen_id();
    for ids in [5000..5040u64, 5040..5055] {
        s.upsert(ids.map(rec).collect()).unwrap();
        s.checkpoint().unwrap();
    }
    let chunk = tmp
        .path()
        .join(format!("delta_{:06}/exact_i16.bin", s.gen_id()));
    let chunks = [main + 1, main + 2].map(|g| tmp.path().join(format!("delta_{g:06}")));
    assert!(chunks.iter().all(|c| c.exists()), "control: two chunks");
    drop(s);
    let mut b = fs::read(&chunk).unwrap();
    b[0] ^= 0x10;
    fs::write(&chunk, b).unwrap();

    let s = open(tmp.path()).unwrap();
    // A view shares the last part, so that the next write starts another and merges.
    let mut views = Vec::new();
    for id in 6000..6100 {
        s.upsert(vec![rec(id)]).unwrap();
        views.push(s.view().unwrap());
    }
    drop(views);
    assert_eq!(s.len(), 5155);
    let other = TempDir::new().unwrap();
    let dest = other.path().join("copy");
    for r in [s.compact(), s.snapshot(&dest), s.save(&dest)] {
        assert!(matches!(r, Err(UltrafineError::CorruptIndex(m)) if m.contains("exact_i16.bin")));
    }
    assert!(!dest.join("manifest.json").exists());
    assert!(!s.verify().unwrap().is_ok());
    s.close().unwrap();
    drop(s);
    assert_eq!(
        open(tmp.path()).unwrap().len(),
        5155,
        "the writes are in the log"
    );
}
