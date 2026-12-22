//! Damage inside the WAL: refused when a later frame proves the damaged one had been synced,
//! dropped as a torn tail otherwise.
//!
//! Proof needs syncs that are really issued, which test builds turn off by default. The switch is
//! process-wide, so every test takes `serial()` first.

#[path = "common/ids.rs"]
mod ids;
use ids::{IdName, rid};

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::disk::wal::{WAL_HEADER_LEN, replay_wal_with};
use ultrafine_vec::{
    CheckStatus, FsyncPolicy, UltrafineError, UpsertRecord, VerifiedStore, set_fsync_enabled,
};

/// Serializes this file's tests and turns syncs on.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set_fsync_enabled(true);
    guard
}

fn rec(id: &str) -> UpsertRecord {
    UpsertRecord::new(vec![0.5, 1.0, -0.25, 0.75])
        .with_id(rid(id))
        .with_payload(json!({ "id": id }))
}

fn open(dir: &Path, policy: FsyncPolicy) -> ultrafine_vec::Result<VerifiedStore> {
    VerifiedStore::options()
        .dim(4)
        .fsync_policy(policy)
        .open_or_create(dir)
}

fn names(s: &VerifiedStore) -> BTreeSet<String> {
    let all = s.list(None, None).unwrap();
    all.into_iter().map(|r| r.id.name()).collect()
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(ToString::to_string).collect()
}

/// A closed store: `base` in the generation, then one call per entry of `calls` in the WAL.
fn build(policy: FsyncPolicy, calls: &[&[&str]]) -> TempDir {
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path(), policy).unwrap();
    s.upsert(vec![rec("base")]).unwrap();
    s.checkpoint().unwrap();
    for call in calls {
        s.upsert(call.iter().map(|id| rec(id)).collect()).unwrap();
    }
    s.close().unwrap();
    tmp
}

fn wal_path(dir: &Path) -> PathBuf {
    dir.join(read_manifest(dir).unwrap().wal_file)
}

/// Byte range of each frame of an intact WAL.
fn frames(dir: &Path) -> Vec<std::ops::Range<usize>> {
    let m = read_manifest(dir).unwrap();
    let r = replay_wal_with(&wal_path(dir), m.gen_id, m.last_seq, false).unwrap();
    let mut start = WAL_HEADER_LEN;
    let ends = r.frame_ends.iter().map(|&e| e as usize);
    ends.map(|end| std::mem::replace(&mut start, end)..end)
        .collect()
}

fn flip(path: &Path, at: usize) {
    let mut b = fs::read(path).unwrap();
    b[at] ^= 0x5A;
    fs::write(path, b).unwrap();
}

/// Every file below `dir` but `.lock`, with its bytes.
fn contents(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    for e in fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            out.extend(contents(&p));
        } else if !p.ends_with(".lock") {
            out.insert(p.clone(), fs::read(&p).unwrap());
        }
    }
    out
}

fn corrupt_wal<T>(r: ultrafine_vec::Result<T>) -> String {
    match r {
        Err(UltrafineError::CorruptWal(m)) => m,
        Err(e) => panic!("expected CorruptWal, got {e}"),
        Ok(_) => panic!("expected CorruptWal, got Ok"),
    }
}

/// `(status, detail)` of the WAL check, and the report's `wal_torn_tail`.
fn verify_wal(dir: &Path) -> (CheckStatus, String, bool) {
    let rep = VerifiedStore::verify_dir(dir).unwrap();
    let c = rep.checks.iter().find(|c| c.file.starts_with("wal_"));
    let c = c.unwrap();
    (c.status, c.detail.clone(), rep.wal_torn_tail)
}

#[test]
fn any_flipped_byte_of_a_synced_frame_refuses_the_store_and_changes_nothing() {
    let _serial = serial();
    let tmp = build(FsyncPolicy::EveryOp, &[&["a"], &["b"], &["c"]]);
    let dir = tmp.path();
    // Leftovers a successful open deletes.
    fs::create_dir(dir.join("gen_000099")).unwrap();
    fs::write(dir.join("gen_000099/x"), b"x").unwrap();
    fs::write(dir.join("wal_000099.bin"), b"x").unwrap();
    let wal = wal_path(dir);
    let pristine = fs::read(&wal).unwrap();
    let frames = frames(dir);
    assert_eq!(frames.len(), 3);
    for (i, frame) in frames.iter().enumerate() {
        for at in frame.clone() {
            flip(&wal, at);
            let before = contents(dir);
            let (status, detail, torn) = verify_wal(dir);
            if i < 2 {
                let m = corrupt_wal(open(dir, FsyncPolicy::EveryOp));
                let last_good = 1 + i;
                assert!(m.contains(&format!("at seq {last_good} ")), "{at}: {m}");
                assert!(m.contains(&format!("at byte {}", frame.start)), "{m}");
                corrupt_wal(VerifiedStore::options().open_readonly(dir));
                assert_eq!((status, torn), (CheckStatus::Corrupt, false), "{at}");
            } else {
                // Nothing was written after the last frame's sync: it reads as a torn write.
                assert_eq!((status, torn), (CheckStatus::Ok, true), "{at}: {detail}");
            }
            assert_eq!(contents(dir), before, "flip at {at}");
            fs::write(&wal, &pristine).unwrap();
        }
    }
    flip(&wal, frames[2].start + 30);
    let s = open(dir, FsyncPolicy::EveryOp).unwrap();
    assert_eq!(names(&s), set(&["base", "a", "b"]));
    assert!(!dir.join("gen_000099").exists());
}

#[test]
fn a_zeroed_synced_frame_is_damage() {
    let _serial = serial();
    let tmp = build(FsyncPolicy::EveryOp, &[&["a"], &["b"], &["c"]]);
    let wal = wal_path(tmp.path());
    let mut b = fs::read(&wal).unwrap();
    b[frames(tmp.path())[0].clone()].fill(0);
    fs::write(&wal, b).unwrap();
    corrupt_wal(open(tmp.path(), FsyncPolicy::EveryOp));
}

#[test]
fn a_backup_at_the_last_good_seq_recovers_the_calls_before_the_damage() {
    let _serial = serial();
    // seqs: base 1, then a 2, (b1 b2) 3-4, c 5, d 6.
    let calls: &[&[&str]] = &[&["a"], &["b1", "b2"], &["c"], &["d"]];
    for (damaged, last_good, expect) in [
        (0, 1, set(&["base"])), // the first frame after the checkpoint
        (1, 2, set(&["base", "a"])),
        (2, 2, set(&["base", "a"])), // inside a call: the whole call is out of reach
        (3, 4, set(&["base", "a", "b1", "b2"])),
    ] {
        let tmp = build(FsyncPolicy::EveryOp, calls);
        let dir = tmp.path();
        assert_eq!(read_manifest(dir).unwrap().last_seq, 1);
        flip(&wal_path(dir), frames(dir)[damaged].start + 30);
        let m = corrupt_wal(open(dir, FsyncPolicy::EveryOp));
        assert!(m.contains(&format!("at seq {last_good} ")), "{m}");

        for beyond in [last_good + 1, 6, 100] {
            corrupt_wal(VerifiedStore::options().open_readonly_at(dir, beyond));
        }
        let before = contents(dir);
        let old = VerifiedStore::options()
            .open_readonly_at(dir, last_good)
            .unwrap();
        assert_eq!(names(&old), expect);
        let dest = TempDir::new().unwrap();
        assert_eq!(old.backup(dest.path()).unwrap(), last_good);
        drop(old);
        assert_eq!(contents(dir), before);

        let s = open(dest.path(), FsyncPolicy::EveryOp).unwrap();
        assert_eq!(names(&s), expect);
        s.upsert(vec![rec("new")]).unwrap();
        drop(s);
        let s = open(dest.path(), FsyncPolicy::EveryOp).unwrap();
        assert_eq!(s.len(), expect.len() + 1);
    }
}

#[test]
fn a_hole_in_unsynced_frames_is_a_torn_tail_under_every_policy() {
    let _serial = serial();
    // One call is one write: a power loss can keep its later frames and lose an earlier one.
    for policy in [FsyncPolicy::EveryOp, FsyncPolicy::GroupCommit] {
        let tmp = build(policy, &[&["a"], &["b1", "b2", "b3"]]);
        flip(&wal_path(tmp.path()), frames(tmp.path())[1].start + 30);
        let (status, detail, torn) = verify_wal(tmp.path());
        assert_eq!((status, torn), (CheckStatus::Ok, true));
        assert!(detail.contains("holds 2 intact frames"), "{detail}");
        let s = open(tmp.path(), policy).unwrap();
        assert_eq!(names(&s), set(&["base", "a"]));
    }
    // Several calls between two syncs.
    let batched = FsyncPolicy::Batched {
        max_ops: 100,
        max_ms: None,
    };
    for policy in [batched, FsyncPolicy::None] {
        let tmp = build(policy, &[&["a"], &["b"], &["c"]]);
        flip(&wal_path(tmp.path()), frames(tmp.path())[0].start + 30);
        let s = open(tmp.path(), policy).unwrap();
        assert_eq!(names(&s), set(&["base"]));
    }
}

#[test]
fn every_policy_records_the_syncs_it_makes() {
    let _serial = serial();
    let batched = FsyncPolicy::Batched {
        max_ops: 2,
        max_ms: None,
    };
    for policy in [FsyncPolicy::EveryOp, FsyncPolicy::GroupCommit, batched] {
        let tmp = build(policy, &[&["a"], &["b"], &["c"]]);
        flip(&wal_path(tmp.path()), frames(tmp.path())[0].start + 30);
        corrupt_wal(open(tmp.path(), policy));
    }
    // An explicit flush, and the sync of replayed frames at open.
    for reopen in [false, true] {
        let tmp = build(FsyncPolicy::None, &[&["a"]]);
        let s = open(tmp.path(), FsyncPolicy::None).unwrap();
        s.upsert(vec![rec("b")]).unwrap();
        let damaged = if reopen {
            0
        } else {
            s.flush().unwrap();
            1
        };
        s.upsert(vec![rec("c")]).unwrap();
        drop(s);
        flip(
            &wal_path(tmp.path()),
            frames(tmp.path())[damaged].start + 30,
        );
        corrupt_wal(open(tmp.path(), FsyncPolicy::None));
    }
}

#[test]
fn skipped_syncs_prove_nothing() {
    let _serial = serial();
    set_fsync_enabled(false);
    let tmp = build(FsyncPolicy::EveryOp, &[&["a"], &["b"]]);
    // Reopening does not count the replayed frames as synced either.
    let s = open(tmp.path(), FsyncPolicy::EveryOp).unwrap();
    set_fsync_enabled(true);
    s.upsert(vec![rec("c")]).unwrap();
    drop(s);
    flip(&wal_path(tmp.path()), frames(tmp.path())[0].start + 30);
    let s = open(tmp.path(), FsyncPolicy::EveryOp).unwrap();
    assert_eq!(names(&s), set(&["base"]));
}

#[test]
fn a_frame_that_claims_a_sync_of_itself_is_corrupt() {
    let _serial = serial();
    let tmp = build(FsyncPolicy::EveryOp, &[&["a"]]);
    let wal = wal_path(tmp.path());
    let mut b = fs::read(&wal).unwrap();
    let f = frames(tmp.path())[0].clone();
    b.copy_within(f.start + 5..f.start + 13, f.start + 13);
    let crc = crc32fast::hash(&b[f.start..f.end - 4]);
    b[f.end - 4..f.end].copy_from_slice(&crc.to_le_bytes());
    fs::write(&wal, b).unwrap();
    let m = corrupt_wal(open(tmp.path(), FsyncPolicy::EveryOp));
    assert!(m.contains("impossible WAL sequence"), "{m}");
}
