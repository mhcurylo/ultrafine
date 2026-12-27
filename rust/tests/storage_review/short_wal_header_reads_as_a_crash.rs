//! A WAL cut inside its header is damage: the header is synced before a manifest names the file,
//! so no crash leaves less.

use std::fs;
use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::{UltrafineError, UpsertRecord, VerifiedStore, payload, set_fsync_enabled};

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
fn a_named_wal_without_a_whole_header_is_corrupt() {
    set_fsync_enabled(true);
    let mut silent = Vec::new();
    for len in [0u64, 1, 15] {
        let tmp = TempDir::new().unwrap();
        let s = open(tmp.path()).unwrap();
        s.upsert(vec![rec(1)]).unwrap();
        let wal = tmp.path().join(format!("wal_{:06}.bin", s.gen_id()));
        s.close().unwrap();
        drop(s);
        fs::OpenOptions::new()
            .write(true)
            .open(&wal)
            .unwrap()
            .set_len(len)
            .unwrap();
        let verified = VerifiedStore::verify_dir(tmp.path()).unwrap().is_ok();
        match open(tmp.path()) {
            Err(UltrafineError::CorruptWal(_)) => {}
            r => silent.push((len, verified, r.map(|s| s.len()).map_err(|e| e.to_string()))),
        }
    }
    assert!(
        silent.is_empty(),
        "(WAL bytes, verify is_ok, records after open): {silent:?}"
    );
}
