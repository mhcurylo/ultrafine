//! Failed compactions, checkpoints and folds: one that fails before its manifest rename leaves
//! the store as it was, one that fails from the rename on poisons it.
//!
//! The sync-failure injector and the step trace are process-wide, so every test takes `serial()`
//! first.

use crate::common::threads::serial;
use crate::ids;
use ids::{rid, rids};

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::{
    Durability, FieldIndexType, FsyncPolicy, IoStep, SearchOptions, StoreOptions, UltrafineError,
    UpsertRecord, VerifiedStore, inject_max_frame_len, inject_sync_delay_ms, inject_sync_failure,
    payload, trace_io_steps,
};

const DIM: usize = 8;

fn rec(id: &str, i: usize) -> UpsertRecord {
    let mut v = vec![0.25f32; DIM];
    v[i % DIM] = 1.0;
    UpsertRecord::new(v)
        .with_id(rid(id))
        .with_payload(payload!({ "i": i }))
}

fn recs(tag: &str, n: usize) -> Vec<UpsertRecord> {
    (0..n).map(|i| rec(&format!("{tag}{i}"), i)).collect()
}

fn options(mmap: bool) -> StoreOptions {
    VerifiedStore::options().dim(DIM).mmap(mmap)
}

fn open(dir: &Path, mmap: bool) -> VerifiedStore {
    options(mmap).open_or_create(dir).unwrap()
}

fn hash(s: &VerifiedStore) -> [u8; 32] {
    s.state_hash(Some(0)).unwrap()
}

fn poisoned<T>(r: ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::StorePoisoned { .. }))
}

fn is_io<T>(r: &ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::Io(_)))
}

/// Upserts `n` new ids, patches and deletes some `b` rows: rows and patches for a chunk.
fn change(s: &VerifiedStore, tag: &str, n: usize) {
    s.upsert(recs(tag, n)).unwrap();
    for i in (0..n).step_by(9) {
        s.update_payload(rid(format!("b{i}")), payload!({ "p": tag }))
            .unwrap();
    }
    s.delete(&rids((0..n).step_by(13).map(|i| format!("b{}", i + 1))))
        .unwrap();
}

/// Everything a store writes into `dir` is named by its manifest.
fn assert_no_leftovers(dir: &Path, what: &str) {
    let m = read_manifest(dir).unwrap();
    let mut named: BTreeSet<String> = [".lock", "manifest.json"].map(String::from).into();
    named.insert(m.wal_file.clone());
    named.insert(format!("gen_{:06}", m.main_gen));
    named.extend(m.chunks.iter().map(|c| format!("delta_{c:06}")));
    for e in fs::read_dir(dir).unwrap() {
        let name = e.unwrap().file_name().into_string().unwrap();
        assert!(named.contains(&name), "{what}: {name} is left over");
    }
}

fn assert_reopens_to(dir: &Path, want: [u8; 32], what: &str) {
    for mmap in [false, true] {
        let re = open(dir, mmap);
        assert_eq!(hash(&re), want, "{what}");
        re.close().unwrap();
    }
    let rep = VerifiedStore::verify_dir(dir).unwrap();
    assert!(rep.is_ok(), "{what}: {rep:#?}");
}

/// Reads, views, writes, a copy and a reopen of a store that failed maintenance left alone.
fn assert_unharmed(s: &VerifiedStore, want: [u8; 32], what: &str) {
    assert_eq!(hash(s), want, "{what}");
    assert!(s.stats().maintenance_error.is_some(), "{what}");
    let hits = s.search(&[1.0; DIM], &SearchOptions::default()).unwrap();
    assert!(!hits.hits.is_empty());
    let view = s.view().unwrap();
    assert!(s.get(rid("b0")).unwrap().is_some());
    s.upsert(vec![rec("later", 9)]).unwrap();
    assert!(view.get(rid("later")).unwrap().is_none());
    assert!(s.get(rid("later")).unwrap().is_some());
    s.delete(&[rid("later")]).unwrap();
    assert_eq!(hash(s), want, "{what}");
    assert!(s.verify().unwrap().is_ok(), "{what}");
}

type Op = fn(&VerifiedStore) -> ultrafine_vec::Result<()>;

/// Fail each sync of `op` in turn on a store made by `setup`. The store must be poisoned exactly
/// when a manifest had been renamed and the sync after it failed; else it works on and `op`
/// succeeds when repeated. Returns `(unharmed, poisoned)` counts.
fn fail_every_sync(mmap: bool, setup: fn(&VerifiedStore), op: Op) -> (usize, usize) {
    let (mut unharmed, mut dead) = (0, 0);
    for ok_before in 0.. {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let s = open(dir, mmap);
        s.upsert(recs("b", 1100)).unwrap();
        s.checkpoint().unwrap();
        setup(&s);
        let want = hash(&s);
        let what = format!("mmap {mmap}, sync {ok_before}");
        trace_io_steps();
        inject_sync_failure(Some(ok_before));
        let res = op(&s);
        let fired = inject_sync_failure(None).is_none();
        let steps = trace_io_steps();
        if !fired {
            res.unwrap();
            assert_eq!(s.stats().maintenance_error, None);
            assert_no_leftovers(dir, &what);
            break;
        }
        assert!(is_io(&res), "{what}: {res:?}");
        let in_commit =
            matches!(steps.last(), Some(IoStep::Rename(p)) if p.ends_with("manifest.json"));
        if in_commit {
            dead += 1;
            assert!(poisoned(s.get(rid("b0"))), "{what}");
            assert!(poisoned(s.upsert(vec![rec("x", 0)])), "{what}");
            assert!(poisoned(s.compact()), "{what}");
        } else {
            unharmed += 1;
            assert_no_leftovers(dir, &what);
            assert_unharmed(&s, want, &what);
            op(&s).unwrap();
            assert_eq!(s.stats().maintenance_error, None, "{what}");
            assert_eq!(hash(&s), want, "{what}");
            assert_no_leftovers(dir, &what);
        }
        s.close().unwrap();
        drop(s);
        assert_reopens_to(dir, want, &what);
    }
    (unharmed, dead)
}

#[test]
fn compaction_failing_at_any_sync() {
    let _serial = serial();
    for mmap in [false, true] {
        let (unharmed, dead) = fail_every_sync(mmap, |s| change(s, "c", 40), |s| s.compact());
        assert!(unharmed > 4, "{unharmed}");
        assert_eq!(dead, 1);
    }
}

#[test]
fn delta_checkpoint_failing_at_any_sync() {
    let _serial = serial();
    for mmap in [false, true] {
        let setup = |s: &VerifiedStore| {
            change(s, "c", 200);
            s.checkpoint().unwrap();
            change(s, "d", 40);
        };
        let (unharmed, dead) = fail_every_sync(mmap, setup, |s| s.checkpoint());
        assert!(unharmed > 4, "{unharmed}");
        assert_eq!(dead, 1);
    }
}

#[test]
fn full_checkpoint_failing_at_any_sync() {
    let _serial = serial();
    for mmap in [false, true] {
        // A clear renumbers the slots, so the next checkpoint writes a whole generation.
        let setup = |s: &VerifiedStore| {
            s.clear().unwrap();
            s.upsert(recs("b", 20)).unwrap();
        };
        let (unharmed, dead) = fail_every_sync(mmap, setup, |s| s.checkpoint());
        assert!(unharmed > 4, "{unharmed}");
        assert_eq!(dead, 1);
    }
}

#[test]
fn fold_failing_at_any_sync() {
    let _serial = serial();
    for mmap in [false, true] {
        let setup = |s: &VerifiedStore| {
            change(s, "c", 600);
            s.checkpoint().unwrap();
            change(s, "d", 600);
        };
        // The checkpoint and the fold behind it each have a commit.
        let (unharmed, dead) = fail_every_sync(mmap, setup, |s| s.checkpoint());
        assert!(unharmed > 9, "{unharmed}");
        assert_eq!(dead, 2);
    }
}

#[test]
fn a_failed_save_leaves_the_store_and_the_copy_behind_it() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = open(&tmp.path().join("s"), true);
    s.upsert(recs("b", 3)).unwrap();
    let dest = tmp.path().join("copy");
    s.save(&dest).unwrap();
    let old = hash(&s);
    s.upsert(recs("c", 3)).unwrap();
    let new = hash(&s);
    for ok_before in 0.. {
        inject_sync_failure(Some(ok_before));
        let res = s.save(&dest);
        if inject_sync_failure(None).is_some() {
            res.unwrap();
            assert!(ok_before > 4);
            break;
        }
        assert!(is_io(&res));
        assert_eq!(hash(&s), new);
        let copy = open(&dest, true);
        assert!([old, new].contains(&hash(&copy)));
    }
    assert_reopens_to(&dest, new, "copy");
}

/// The first write of a `create`d store is in no log until its checkpoint succeeds.
#[test]
fn a_failed_first_checkpoint_poisons() {
    let _serial = serial();
    for compact in [false, true] {
        let tmp = TempDir::new().unwrap();
        let s = options(false).create(tmp.path()).unwrap();
        if compact {
            // Nothing written yet, but the same rule: there is no WAL.
            inject_sync_failure(Some(0));
            assert!(is_io(&s.compact()));
        } else {
            inject_sync_failure(Some(0));
            assert!(is_io(&s.upsert(vec![rec("x", 0)])));
        }
        assert!(poisoned(s.get(rid("x"))));
        s.close().unwrap();
    }
}

/// A write whose compaction fails has succeeded; the compaction is retried after a pause that
/// grows with each failure, and its success clears the error.
#[test]
fn a_failed_automatic_compaction_does_not_fail_the_write_and_backs_off() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = options(true)
        .auto_compact_tombstone_ratio(0.1)
        .fsync_policy(FsyncPolicy::None)
        .open_or_create(tmp.path())
        .unwrap();
    s.upsert(recs("b", 1000)).unwrap();
    s.checkpoint().unwrap();
    s.delete(&rids((0..99).map(|i| format!("b{i}")))).unwrap();
    // Under `None` a delete syncs nothing itself: an armed failure fires in the compaction.
    let mut attempts = Vec::new();
    for i in 99..400 {
        inject_sync_failure(Some(0));
        assert_eq!(s.delete(&[rid(format!("b{i}"))]).unwrap(), 1);
        if inject_sync_failure(None).is_none() {
            attempts.push(i);
        }
        assert_eq!(s.len(), 999 - i);
        let e = s.stats().maintenance_error.unwrap();
        assert!(
            e.contains("Compaction failed") && e.contains("injected"),
            "{e}"
        );
    }
    assert_eq!(attempts, [99, 99 + 64, 99 + 64 + 128]);
    let want = hash(&s);
    for i in 400..600 {
        s.delete(&[rid(format!("b{i}"))]).unwrap();
    }
    let st = s.stats();
    assert_eq!(st.maintenance_error, None);
    assert!(st.tombstone_ratio < 0.1, "compacted: {st:?}");
    assert_ne!(hash(&s), want);
    let want = hash(&s);
    drop(s);
    assert_reopens_to(tmp.path(), want, "after the retry");
}

/// As above for the checkpoint a write makes due: the WAL grows past its limit meanwhile.
#[test]
fn a_failed_automatic_checkpoint_does_not_fail_the_write_and_backs_off() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = options(true)
        .wal_max_ops(10)
        .fsync_policy(FsyncPolicy::None)
        .open_or_create(tmp.path())
        .unwrap();
    s.upsert(recs("a", 9)).unwrap();
    let mut attempts = Vec::new();
    for i in 0..80 {
        inject_sync_failure(Some(0));
        s.upsert(vec![rec(&format!("b{i}"), i)]).unwrap();
        if inject_sync_failure(None).is_none() {
            attempts.push(i);
        }
    }
    assert_eq!(attempts, [0, 64]);
    let st = s.stats();
    assert_eq!(st.wal_ops, 89);
    assert!(st.maintenance_error.unwrap().contains("Checkpoint failed"));
    s.checkpoint().unwrap();
    let st = s.stats();
    assert_eq!((st.wal_ops, st.maintenance_error), (0, None));
    let want = hash(&s);
    drop(s);
    assert_reopens_to(tmp.path(), want, "after the checkpoint");
}

/// Folds that keep failing leave a Delta far beyond the size at which one is due (also beyond
/// `DELTA_CAP`, 65,536 rows); checkpoints, reads, reopening and the next fold handle it.
#[test]
fn a_delta_past_its_cap_still_checkpoints_reopens_and_folds() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path();
    let s = open(dir, true);
    s.upsert(recs("b", 1100)).unwrap();
    s.checkpoint().unwrap();
    s.upsert(vec![rec("small", 0)]).unwrap();
    trace_io_steps();
    s.checkpoint().unwrap();
    let is_sync = |s: &&IoStep| !matches!(s, IoStep::Rename(_));
    let checkpoint_syncs = trace_io_steps().iter().filter(is_sync).count() as u64;
    for round in 0..4 {
        // The write is synced, the checkpoint it makes due commits, then the first sync of the
        // fold fails. The write has succeeded.
        inject_sync_failure(Some(1 + checkpoint_syncs));
        s.upsert(recs(&format!("r{round}-"), 20_000)).unwrap();
        assert!(inject_sync_failure(None).is_none());
        let e = s.stats().maintenance_error.unwrap();
        assert!(e.starts_with("Fold failed"), "{e}");
        let m = read_manifest(dir).unwrap();
        assert_eq!((m.main_gen, s.stats().wal_ops), (2, 0), "{m:?}");
    }
    let want = hash(&s);
    s.close().unwrap();
    drop(s);
    let s = open(dir, true);
    assert_eq!((s.len(), hash(&s)), (81_101, want));
    s.upsert(vec![rec("one", 1)]).unwrap();
    s.checkpoint().unwrap();
    let m = read_manifest(dir).unwrap();
    assert!(m.chunks.is_empty() && m.main_gen > 2, "folded: {m:?}");
    let want = hash(&s);
    drop(s);
    assert_reopens_to(dir, want, "folded");
}

/// A failure that is not a sync: the store directory takes no new entries, its open files
/// still work.
#[cfg(unix)]
#[test]
fn a_directory_that_refuses_new_files() {
    use std::os::unix::fs::PermissionsExt;
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let s = open(&dir, true);
    s.upsert(recs("b", 20)).unwrap();
    s.delete(&[rid("b3")]).unwrap();
    let want = hash(&s);
    let mode = |m| fs::set_permissions(&dir, fs::Permissions::from_mode(m)).unwrap();
    mode(0o555);
    if fs::write(dir.join("probe"), b"").is_ok() {
        mode(0o755); // running as root: nothing to observe
        return;
    }
    let (compacted, checkpointed) = (s.compact(), s.checkpoint());
    let metadata = s.set_metadata([("k".to_string(), "v".to_string())].into());
    assert!(is_io(&compacted) && is_io(&checkpointed) && is_io(&metadata));
    assert!(s.metadata().is_empty());
    assert_unharmed(&s, want, "read-only directory");
    mode(0o755);
    s.compact().unwrap();
    assert_eq!(s.stats().maintenance_error, None);
    drop(s);
    assert_reopens_to(&dir, want, "after chmod");
}

/// `set_metadata` keeps memory and disk equal: a failure before the rename changes neither, the
/// one after it poisons.
#[test]
fn metadata_failing_at_any_sync() {
    let _serial = serial();
    let mut outcomes = Vec::new();
    for ok_before in 0.. {
        let tmp = TempDir::new().unwrap();
        let s = open(tmp.path(), true);
        s.upsert(recs("b", 2)).unwrap();
        inject_sync_failure(Some(ok_before));
        let res = s.set_metadata([("k".to_string(), "v".to_string())].into());
        if inject_sync_failure(None).is_some() {
            res.unwrap();
            break;
        }
        assert!(is_io(&res));
        let dead = poisoned(s.count(None));
        if !dead {
            assert!(s.metadata().is_empty());
            assert!(read_manifest(tmp.path()).unwrap().metadata.is_empty());
        }
        outcomes.push(dead);
    }
    assert_eq!(outcomes, [false, true]);
}

/// Before the manifest is renamed over the old one, the directory that holds the new files'
/// names has been synced; after it, again.
#[test]
fn new_files_are_durable_before_the_manifest_names_them() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("a").join("s");
    let check = |what: &str, store_dir: &Path, commits: usize| {
        let first = matches!(what, "create" | "save" | "snapshot");
        let steps = trace_io_steps();
        let manifest = IoStep::Rename(store_dir.join("manifest.json"));
        let at: Vec<usize> = (0..steps.len()).filter(|&i| steps[i] == manifest).collect();
        assert_eq!(at.len(), commits, "{what}: {steps:?}");
        for i in at {
            let synced = IoStep::SyncDir(store_dir.to_path_buf());
            assert_eq!((&steps[i - 1], &steps[i + 1]), (&synced, &synced), "{what}");
            // The first manifest of a directory takes the place of the marker before that sync.
            let marker = IoStep::Rename(store_dir.join(".manifest.json.creating"));
            assert_eq!(steps[i - 2] == marker, first, "{what}");
            assert_eq!(
                steps[i - 2 - usize::from(first)],
                IoStep::SyncFile,
                "{what}"
            );
        }
        steps
    };
    trace_io_steps();
    let s = open(&dir, true);
    let steps = check("create", &dir, 1);
    // The directories created for the store are durable first.
    let parents = [tmp.path().to_path_buf(), tmp.path().join("a")];
    assert_eq!(steps[..2], parents.map(IoStep::SyncDir));

    s.upsert(recs("b", 1100)).unwrap();
    s.checkpoint().unwrap();
    check("full checkpoint", &dir, 1);
    change(&s, "c", 40);
    s.checkpoint().unwrap();
    check("delta checkpoint", &dir, 1);
    s.upsert(recs("d", 1200)).unwrap();
    s.checkpoint().unwrap();
    let steps = check("checkpoint and fold", &dir, 2);
    let is_fold = |s: &IoStep| matches!(s, IoStep::Rename(p) if p.parent() == Some(&dir) && !p.ends_with("manifest.json"));
    assert_eq!(steps.iter().filter(|s| is_fold(s)).count(), 1);
    s.compact().unwrap();
    check("compaction", &dir, 1);
    for (i, copy) in ["save", "snapshot", "backup"].into_iter().enumerate() {
        let dest = tmp.path().join(copy);
        match i {
            0 => s.save(&dest).unwrap(),
            1 => s.snapshot(&dest).unwrap(),
            _ => drop(s.backup(&dest).unwrap()),
        }
        let steps = check(copy, &dest, 1);
        assert_eq!(
            steps
                .iter()
                .filter(|s| **s == IoStep::SyncDir(tmp.path().into()))
                .count(),
            1
        );
    }
}

/// The first save of a store fails at each of its syncs. Before the commit it leaves nothing behind,
/// or the marker of an earlier attempt, and can be repeated.
#[test]
fn a_first_save_failing_at_any_sync() {
    let _serial = serial();
    let src = options(true).in_memory().unwrap();
    src.upsert(recs("b", 3)).unwrap();
    let marker = ".manifest.json.creating";
    for marked in [false, true] {
        let mut failed = 0;
        for ok_before in 0.. {
            let tmp = TempDir::new().unwrap();
            let dir = tmp.path();
            if marked {
                fs::write(dir.join(marker), "").unwrap();
            }
            inject_sync_failure(Some(ok_before));
            let res = src.snapshot(dir);
            let fired = inject_sync_failure(None).is_none();
            let what = format!("marked {marked}, sync {ok_before}");
            if fired {
                assert!(is_io(&res), "{what}: {res:?}");
                failed += 1;
                if !dir.join("manifest.json").exists() {
                    let left: BTreeSet<String> = (fs::read_dir(dir).unwrap())
                        .map(|e| e.unwrap().file_name().into_string().unwrap())
                        .collect();
                    let mut want = BTreeSet::from([".lock".to_string()]);
                    want.extend(marked.then(|| marker.to_string()));
                    assert_eq!(left, want, "{what}");
                }
                src.snapshot(dir).unwrap();
            } else {
                res.unwrap();
            }
            assert_no_leftovers(dir, &what);
            assert_reopens_to(dir, hash(&src), &what);
            if !fired {
                break;
            }
        }
        assert!(failed > 6, "{failed}");
    }
}

/// A record too long for its length prefix is refused before it is logged.
#[test]
fn an_oversized_record_changes_nothing() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path(), true);
    s.upsert(vec![rec("x", 0)]).unwrap();
    let wal = tmp.path().join(read_manifest(tmp.path()).unwrap().wal_file);
    let (want, bytes) = (hash(&s), fs::read(&wal).unwrap());
    inject_max_frame_len(200);
    let long = || payload!({ "text": "x".repeat(200) });
    for res in [
        s.upsert(vec![rec("ok", 1), rec("y", 1).with_payload(long())])
            .map(drop),
        s.update_payload(rid("x"), long()).map(drop),
    ] {
        let e = res.unwrap_err();
        assert!(matches!(e, UltrafineError::InvalidParameter(_)), "{e}");
        assert!(e.to_string().contains("the limit is 200"), "{e}");
    }
    let e = s.update_payload(rid("x"), long()).unwrap_err();
    assert!(
        e.to_string().contains(&format!("record {} ", rid("x"))),
        "{e}"
    );
    assert_eq!(hash(&s), want);
    assert_eq!(fs::read(&wal).unwrap(), bytes);
    s.upsert(vec![rec("ok", 1)]).unwrap();
    s.checkpoint().unwrap();

    // Without a WAL the checkpoint finds it; the record can be replaced.
    let dir = tmp.path().join("manual");
    let m = options(true)
        .durability(Durability::Manual)
        .create(&dir)
        .unwrap();
    m.upsert(vec![rec("x", 0).with_payload(long())]).unwrap();
    for res in [m.checkpoint(), m.compact()] {
        let e = res.unwrap_err();
        assert!(matches!(e, UltrafineError::InvalidParameter(_)), "{e}");
        assert!(
            e.to_string().contains(&format!("record {} ", rid("x"))),
            "{e}"
        );
    }
    m.update_payload(rid("x"), payload!({})).unwrap();
    m.checkpoint().unwrap();

    // Before the first checkpoint there is no WAL either, and a failed one would poison.
    let w = options(true).create(tmp.path().join("wal")).unwrap();
    let e = w
        .upsert(vec![rec("y", 1).with_payload(long())])
        .unwrap_err();
    assert!(
        e.to_string().contains(&format!("record {} ", rid("y"))),
        "{e}"
    );
    assert!(w.is_empty());
    w.upsert(vec![rec("y", 1)]).unwrap();
    assert!(w.get(rid("y")).unwrap().is_some());
    inject_max_frame_len(u32::MAX);
}

/// An error is dropped once other work has done what the failed task was for.
#[test]
fn a_maintenance_error_ends_with_its_cause() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path(), true);
    s.upsert(recs("b", 1100)).unwrap();
    s.checkpoint().unwrap();

    // A payload index is recorded by a checkpoint of its own.
    for create in [true, false] {
        s.upsert(vec![rec("x", 0)]).unwrap();
        inject_sync_failure(Some(0));
        assert!(is_io(&s.checkpoint()));
        assert!(s.stats().maintenance_error.is_some());
        if create {
            s.create_payload_index("i", FieldIndexType::Integer)
                .unwrap();
        } else {
            assert!(s.drop_payload_index("i").unwrap());
        }
        assert_eq!(s.stats().maintenance_error, None);
    }

    // A fold fails after its checkpoint; a delta checkpoint leaves its chunks, a full one none.
    s.upsert(vec![rec("y", 0)]).unwrap();
    trace_io_steps();
    s.checkpoint().unwrap();
    let is_sync = |s: &&IoStep| !matches!(s, IoStep::Rename(_));
    let checkpoint_syncs = trace_io_steps().iter().filter(is_sync).count() as u64;
    s.upsert(recs("c", 1500)).unwrap();
    inject_sync_failure(Some(checkpoint_syncs));
    assert!(is_io(&s.checkpoint()));
    let e = s.stats().maintenance_error.unwrap();
    assert!(e.starts_with("Fold failed"), "{e}");
    s.clear().unwrap();
    assert!(s.stats().maintenance_error.is_some());
    s.checkpoint().unwrap();
    assert_eq!(s.stats().maintenance_error, None);
}

/// A failed compaction of a store with payload indexes and a cluster key: the key stays, and
/// the retry orders by it.
#[test]
fn cluster_by_keeps_its_key_when_the_compaction_fails() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path(), true);
    s.upsert(recs("b", 30)).unwrap();
    s.create_payload_index("i", FieldIndexType::Integer)
        .unwrap();
    inject_sync_failure(Some(2)); // the manifest with the key takes two
    assert!(is_io(&s.cluster_by(Some("i"))));
    assert_eq!(s.cluster_key().as_deref(), Some("i"));
    s.compact().unwrap();
    drop(s);
    assert_eq!(open(tmp.path(), true).cluster_key().as_deref(), Some("i"));
}

/// `close` releases the directory while a fold runs: the fold must not touch the manifest, which
/// another handle may own by then.
#[test]
fn close_during_a_fold_leaves_the_directory_alone() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path();
    let s = open(dir, false);
    s.upsert(recs("b", 1100)).unwrap();
    s.checkpoint().unwrap();
    change(&s, "c", 1200);
    let want = hash(&s);
    inject_sync_delay_ms(15);
    let manifest = std::thread::scope(|sc| {
        let folder = sc.spawn(|| s.checkpoint());
        let t0 = std::time::Instant::now();
        while !dir.join(".fold_gen_000003").exists() {
            assert!(t0.elapsed().as_secs() < 10, "no fold started");
            std::thread::yield_now();
        }
        s.close().unwrap();
        let manifest = fs::read(dir.join("manifest.json")).unwrap();
        folder.join().unwrap().unwrap();
        manifest
    });
    inject_sync_delay_ms(0);
    assert_eq!(fs::read(dir.join("manifest.json")).unwrap(), manifest);
    assert_eq!(hash(&s), want, "a closed store still reads");
    drop(s);
    assert_reopens_to(dir, want, "closed during a fold");
    assert_no_leftovers(dir, "reopened");
}

/// An open whose rewrite of the log fails leaves the log as it was, until the rename.
#[test]
fn a_failed_log_rewrite_fails_the_open_and_keeps_the_log() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let s = VerifiedStore::options()
        .dim(2)
        .open_or_create(&dir)
        .unwrap();
    let rec = |id| UpsertRecord::new(vec![1.0, 0.0]).with_id(rid(id));
    s.upsert(vec![rec("a")]).unwrap();
    s.upsert(vec![rec("b")]).unwrap();
    s.close().unwrap();
    let wal = dir.join(read_manifest(&dir).unwrap().wal_file);
    let bytes = fs::read(&wal).unwrap();
    // The sync of the new file, then that of the directory after the rename.
    for ok_before in [0, 1] {
        inject_sync_failure(Some(ok_before));
        let r = VerifiedStore::options().load(&dir);
        assert!(matches!(r, Err(UltrafineError::Io(_))));
        assert_eq!(inject_sync_failure(None), None, "the failure was not hit");
        assert_eq!(fs::read(&wal).unwrap(), bytes);
        assert!(!dir.join(".wal_000001.bin.tmp").exists());
    }
    assert_eq!(VerifiedStore::options().load(&dir).unwrap().len(), 2);
}
