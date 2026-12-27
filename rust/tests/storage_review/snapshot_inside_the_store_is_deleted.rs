//! `snapshot()` and `save()` refuse a destination inside the store directory, where every
//! checkpoint removes the `gen_*` and `delta_*` directories that the manifest does not name.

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
fn a_copy_inside_the_store_is_refused() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let s = open(&dir).unwrap();
    s.upsert(vec![rec(1)]).unwrap();
    let inside = [
        dir.join("gen_before_migration"),
        dir.join("a/b"),
        tmp.path().join("missing/../s/copy"),
    ];
    for dest in &inside {
        for r in [s.snapshot(dest), s.save(dest), s.backup(dest).map(drop)] {
            assert!(
                matches!(r, Err(UltrafineError::InvalidParameter(_))),
                "{r:?}"
            );
        }
        assert!(!dest.join("manifest.json").exists());
    }
    assert!(matches!(
        s.snapshot(&dir),
        Err(UltrafineError::InvalidParameter(_))
    ));
    // Next to the store, with a name that starts like its own.
    s.snapshot(tmp.path().join("s2")).unwrap();
}
