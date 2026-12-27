//! A store with damaged sparse weights does not open.

use std::fs;
use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::{SparseVector, UpsertRecord, VerifiedStore, payload};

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
fn damaged_sparse_weights_are_refused_or_right() {
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path()).unwrap();
    let weights = |id: u64| SparseVector::new(vec![7], vec![100 + id as u16]).unwrap();
    s.upsert((1..=3).map(|id| rec(id).with_sparse(weights(id))).collect())
        .unwrap();
    s.checkpoint().unwrap();
    let file = tmp.path().join(format!("gen_{:06}/sparse.bin", s.gen_id()));
    s.close().unwrap();
    drop(s);

    // The weights are the last column.
    let mut b = fs::read(&file).unwrap();
    let at = b.len() - 1;
    b[at] ^= 0x40;
    fs::write(&file, b).unwrap();
    assert!(
        !VerifiedStore::verify_dir(tmp.path()).unwrap().is_ok(),
        "control"
    );

    if let Ok(s) = open(tmp.path()) {
        assert_eq!(
            s.get_sparse(3u64).unwrap(),
            Some(weights(3)),
            "opened with a changed weight"
        );
    }
}
