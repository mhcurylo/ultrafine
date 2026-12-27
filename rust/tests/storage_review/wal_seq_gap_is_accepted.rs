//! A log with a missing frame is corrupt: within one file `seq` grows by one per frame.

use std::fs;
use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::disk::wal::scan_wal;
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
fn a_log_with_a_missing_frame_is_corrupt() {
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path()).unwrap();
    for id in 1..=4 {
        s.upsert(vec![rec(id)]).unwrap();
    }
    s.close().unwrap();
    drop(s);
    let m = read_manifest(tmp.path()).unwrap();
    let wal = tmp.path().join(&m.wal_file);
    let r = scan_wal(&wal, m.gen_id, m.last_seq).unwrap();
    assert!(r.ops.len() >= 3, "control: {} frames", r.ops.len());
    let mut b = fs::read(&wal).unwrap();
    b.drain(r.frame_ends[0] as usize..r.frame_ends[1] as usize);
    fs::write(&wal, b).unwrap();

    match open(tmp.path()) {
        Err(UltrafineError::CorruptWal(_)) => {}
        r => panic!(
            "opened with {:?} of 4 records, verify is_ok = {}",
            r.map(|s| s.len()).map_err(|e| e.to_string()),
            VerifiedStore::verify_dir(tmp.path()).unwrap().is_ok()
        ),
    }
}
