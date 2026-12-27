//! A store opened by a relative path stays the store of that directory after a `chdir`.
//!
//! The working directory belongs to the process: nextest runs each test in its own.

use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::{UpsertRecord, VerifiedStore, payload};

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
fn a_checkpoint_after_chdir_leaves_other_stores_alone() {
    let (a, b) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    // Another handle holds b/db, locked, throughout.
    let other = open(&b.path().join("db")).unwrap();
    other.upsert(vec![rec(100), rec(101)]).unwrap();

    std::env::set_current_dir(a.path()).unwrap();
    let mine = open(Path::new("db")).unwrap();
    mine.upsert(vec![rec(1)]).unwrap();
    std::env::set_current_dir(b.path()).unwrap();
    mine.checkpoint().unwrap();
    mine.upsert(vec![rec(2)]).unwrap();
    drop((mine, other));

    let other = open(&b.path().join("db")).unwrap();
    let ids: Vec<String> = other
        .list(None, None)
        .unwrap()
        .iter()
        .map(|r| r.id.to_string())
        .collect();
    assert_eq!(
        ids,
        ["100", "101"],
        "b/db was replaced by the store of a/db"
    );
    let mine = open(&a.path().join("db")).unwrap();
    assert!(
        mine.get(2u64).unwrap().is_some(),
        "a/db lost an acknowledged write"
    );
}
