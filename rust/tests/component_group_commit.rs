//! Roadmap 14: group-commit WAL, crash-atomic calls, poisoning, lossy-policy syncs.
//!
//! The sync-failure injector (`inject_sync_failure`, test builds only) and the sync counter are
//! process-wide. nextest runs every test in its own process; plain `cargo test` runs them as
//! threads of one process, so every test here takes `serial()` first and they never overlap.

#[path = "common/ids.rs"]
mod ids;
use ids::{IdName, rid, rids};

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::disk::manifest::{read_manifest, wal_file_name};
use ultrafine_vec::{
    FsyncPolicy, Metric, SearchOptions, StoreConfig, UltrafineError, UpsertRecord, VerifiedStore,
    inject_apply_panic, inject_sync_delay_ms, inject_sync_failure,
};

const DIM: usize = 8;

/// Serializes this file's tests under a thread-per-test runner (see the module doc).
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn rec(id: &str, i: usize) -> UpsertRecord {
    let mut v = vec![0.25f32; DIM];
    v[i % DIM] = 1.0;
    UpsertRecord::new(v)
        .with_id(rid(id))
        .with_payload(json!({ "i": i }))
}

fn open(dir: &Path, cfg: StoreConfig) -> VerifiedStore {
    VerifiedStore::options()
        .name("g")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(false)
        .config(cfg)
        .open_or_create(dir)
        .unwrap()
}

fn ids(s: &VerifiedStore) -> BTreeSet<String> {
    s.list(None, None)
        .unwrap()
        .into_iter()
        .map(|r| r.id.name())
        .collect()
}

fn poisoned<T: std::fmt::Debug>(r: ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::StorePoisoned { .. }))
}

fn copy_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        if entry.file_name() == ".lock" {
            continue;
        }
        let out = dst.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &out);
        } else {
            fs::copy(entry.path(), &out).unwrap();
        }
    }
}

#[test]
fn policy_names_parse() {
    let _serial = serial();
    assert_eq!(
        " Group_Commit ".parse::<FsyncPolicy>().unwrap(),
        FsyncPolicy::GroupCommit
    );
    assert_eq!(
        "batched:8:250ms".parse::<FsyncPolicy>().unwrap(),
        FsyncPolicy::Batched {
            max_ops: 8,
            max_ms: Some(250)
        }
    );
    for p in [
        FsyncPolicy::EveryOp,
        FsyncPolicy::GroupCommit,
        FsyncPolicy::None,
        FsyncPolicy::Batched {
            max_ops: 3,
            max_ms: None,
        },
        FsyncPolicy::Batched {
            max_ops: 64,
            max_ms: Some(5),
        },
    ] {
        assert_eq!(p.to_string().parse::<FsyncPolicy>().unwrap(), p, "{p}");
    }
    let err = "sometimes".parse::<FsyncPolicy>().unwrap_err();
    assert!(err.to_string().contains("group_commit"), "{err}");
    for bad in [
        "batched",
        "batched:",
        "batched:0",
        "batched:x",
        "batched:4:5",
        "batched:4:xms",
        "batched:-1",
    ] {
        assert!(
            matches!(
                bad.parse::<FsyncPolicy>(),
                Err(UltrafineError::InvalidParameter(_))
            ),
            "{bad}"
        );
    }
}

/// `Batched { max_ops: 0 }` is refused at open, for a fresh and an existing directory.
#[test]
fn batched_with_zero_max_ops_is_refused_at_open() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let zero = StoreConfig::default().with_fsync_policy(FsyncPolicy::Batched {
        max_ops: 0,
        max_ms: Some(5),
    });
    let try_open = |cfg| {
        VerifiedStore::options()
            .name("g")
            .dim(DIM)
            .metric(Metric::Cosine)
            .config(cfg)
            .open_or_create(tmp.path())
    };
    assert!(matches!(
        try_open(zero),
        Err(UltrafineError::InvalidParameter(m)) if m.contains("max_ops")
    ));
    open(tmp.path(), StoreConfig::default()).close().unwrap();
    assert!(matches!(
        try_open(zero),
        Err(UltrafineError::InvalidParameter(_))
    ));
}

/// 8 writers × mixed single-record calls under `GroupCommit`, with a tiny `wal_max_ops` so
/// rotations race the leader syncs. Every acknowledged call survives a reopen, and the replayed
/// state hashes equal to the live one.
#[test]
fn concurrent_group_commit_keeps_every_acked_call_across_rotations() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let cfg = StoreConfig::default()
        .with_fsync_policy(FsyncPolicy::GroupCommit)
        .with_wal_max_ops(37);
    let store = Arc::new(open(tmp.path(), cfg));
    const THREADS: usize = 8;
    const PER: usize = 60;
    std::thread::scope(|s| {
        for t in 0..THREADS {
            let store = Arc::clone(&store);
            s.spawn(move || {
                for i in 0..PER {
                    let id = format!("t{t}_{i}");
                    store.upsert(vec![rec(&id, t * PER + i)]).unwrap();
                    if i % 3 == 0 {
                        assert!(store.patch_payload(rid(&id), json!({ "p": i })).unwrap());
                    }
                    if i % 5 == 4 {
                        assert_eq!(store.delete(&[rid(format!("t{t}_{}", i - 1))]).unwrap(), 1);
                    }
                }
            });
        }
    });
    let want: BTreeSet<String> = (0..THREADS)
        .flat_map(|t| {
            (0..PER)
                .filter(|i| i % 5 != 3)
                .map(move |i| format!("t{t}_{i}"))
        })
        .collect();
    assert_eq!(ids(&store), want);
    let live_hash = store.state_hash(Some(0)).unwrap();
    let seq = store.last_seq();
    store.close().unwrap();
    drop(store);

    let re = open(tmp.path(), StoreConfig::default());
    assert_eq!(ids(&re), want);
    assert_eq!(re.state_hash(Some(0)).unwrap(), live_hash);
    assert_eq!(re.last_seq(), seq);
    let hit = re.get(rid("t0_0")).unwrap().unwrap();
    assert_eq!(hit.payload, json!({ "i": 0, "p": 0 }));
}

/// A WAL with a whole call torn off its end recovers the calls before it, never part of it.
#[test]
fn torn_multi_record_call_is_dropped_whole() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let cfg = StoreConfig::default().with_fsync_policy(FsyncPolicy::GroupCommit);
    let s = open(tmp.path(), cfg);
    s.upsert(vec![rec("first", 0)]).unwrap();
    s.upsert(vec![rec("solo", 1)]).unwrap();
    s.upsert(vec![rec("a", 2), rec("b", 3), rec("c", 4)])
        .unwrap();
    let gen_id = s.gen_id();
    s.close().unwrap();
    drop(s);

    let wal = tmp.path().join(wal_file_name(gen_id));
    let bytes = fs::read(&wal).unwrap();
    fs::write(&wal, &bytes[..bytes.len() - 3]).unwrap();
    let re = open(tmp.path(), StoreConfig::default());
    assert_eq!(
        ids(&re),
        ["first", "solo"].iter().map(|s| s.to_string()).collect()
    );
    // The repaired WAL is appendable and the next call lands after "solo".
    re.upsert(vec![rec("d", 5)]).unwrap();
    re.close().unwrap();
    drop(re);
    let re2 = open(tmp.path(), StoreConfig::default());
    assert_eq!(
        ids(&re2),
        ["d", "first", "solo"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    );
}

/// Opening a brand-new directory checkpoints at once: `wal_000001.bin` is created (and
/// synced) before `write_manifest_atomic` renames in the manifest naming it and syncs the
/// directory, never lazily on the first write.
#[test]
fn fresh_store_creates_wal_before_the_manifest_names_it() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = open(
        tmp.path(),
        StoreConfig::default().with_fsync_policy(FsyncPolicy::GroupCommit),
    );
    let m = read_manifest(tmp.path()).unwrap();
    assert_eq!(
        (m.gen_id, m.wal_file.as_str()),
        (1, wal_file_name(1).as_str())
    );
    let wal = tmp.path().join(&m.wal_file);
    assert_eq!(
        fs::metadata(&wal).unwrap().len(),
        16,
        "header only, before any write"
    );
    s.upsert(vec![rec("x", 0)]).unwrap();
    assert_eq!(read_manifest(tmp.path()).unwrap().gen_id, 1);
    assert!(
        fs::metadata(&wal).unwrap().len() > 16,
        "the first write appends to it"
    );
}

fn assert_fully_poisoned(s: &VerifiedStore, dest: &Path) {
    assert_poisoned_by(s, dest, "injected sync failure");
}

fn assert_poisoned_by(s: &VerifiedStore, dest: &Path, reason: &str) {
    assert!(poisoned(s.upsert(vec![rec("later", 9)])));
    assert!(poisoned(s.delete(&[rid("x")])));
    assert!(poisoned(s.get(rid("x"))));
    assert!(poisoned(s.get_sparse(rid("x"))));
    assert!(poisoned(s.search(&[1.0; DIM], &SearchOptions::default())));
    assert!(poisoned(s.count(None)));
    assert!(poisoned(s.state_hash(Some(0))));
    assert!(poisoned(s.checkpoint()));
    assert!(poisoned(s.flush()));
    assert!(poisoned(s.backup(dest)));
    assert!(poisoned(s.snapshot(dest)));
    assert!(poisoned(s.save(dest)));
    assert!(poisoned(s.verify()));
    assert!(poisoned(s.list(None, None)));
    assert!(poisoned(s.get_many(&[rid("x")])));
    let err = s.get(rid("x")).unwrap_err().to_string();
    assert!(err.contains(reason) && err.contains("reopen"), "{err}");
}

/// A panic while a logged write is applied poisons the whole handle (reads too: the state may
/// be half applied); `close` releases the lock and a reopen replays the logged write.
#[test]
fn panic_while_applying_poisons_reads_and_writes() {
    let _serial = serial();
    for policy in [
        FsyncPolicy::EveryOp,
        FsyncPolicy::GroupCommit,
        FsyncPolicy::None,
    ] {
        let tmp = TempDir::new().unwrap();
        let s = open(tmp.path(), StoreConfig::default().with_fsync_policy(policy));
        s.upsert(vec![rec("x", 0), rec("y", 1)]).unwrap();
        inject_apply_panic();
        let caught =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.upsert(vec![rec("z", 2)])));
        assert!(
            caught.is_err(),
            "{policy:?}: the injected panic must propagate"
        );
        assert_poisoned_by(
            &s,
            &tmp.path().join("dest"),
            "panic interrupted a state change",
        );
        s.close().unwrap();
        drop(s);
        let re = open(tmp.path(), StoreConfig::default());
        let want: BTreeSet<String> = ["x", "y", "z"].iter().map(|s| s.to_string()).collect();
        assert_eq!(ids(&re), want, "{policy:?}");
    }
}

/// The first failed WAL sync poisons the whole handle (`EveryOp` and `GroupCommit`); `close`
/// still succeeds and releases the lock, so the same process can reopen.
#[test]
fn failed_wal_sync_poisons_the_handle_for_every_policy() {
    let _serial = serial();
    for policy in [FsyncPolicy::EveryOp, FsyncPolicy::GroupCommit] {
        let tmp = TempDir::new().unwrap();
        let s = open(tmp.path(), StoreConfig::default().with_fsync_policy(policy));
        s.upsert(vec![rec("x", 0)]).unwrap();
        s.upsert(vec![rec("y", 1)]).unwrap();
        inject_sync_failure(Some(0));
        let err = s.upsert(vec![rec("z", 2)]).unwrap_err();
        assert!(matches!(err, UltrafineError::Io(_)), "{policy:?}: {err}");
        assert_fully_poisoned(&s, &tmp.path().join("dest"));
        // Drop / close skip the sync on a poisoned store; close still releases the lock.
        inject_sync_failure(Some(0));
        s.close().unwrap();
        assert!(s.is_closed());
        assert_eq!(
            inject_sync_failure(None),
            Some(0),
            "no sync after poisoning"
        );
        drop(s);
        // "z" reached the page cache (no real fsync in tests): an unacked write may survive.
        let re = open(tmp.path(), StoreConfig::default());
        assert!(ids(&re).is_superset(&["x", "y"].iter().map(|s| s.to_string()).collect()));
    }
}

#[test]
fn failed_checkpoint_poisons_and_failed_close_still_closes() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = open(
        tmp.path(),
        StoreConfig::default().with_fsync_policy(FsyncPolicy::None),
    );
    s.upsert(vec![rec("x", 0)]).unwrap();
    inject_sync_failure(Some(0));
    assert!(matches!(s.checkpoint(), Err(UltrafineError::Io(_))));
    assert_fully_poisoned(&s, &tmp.path().join("dest"));
    s.close().unwrap();
    drop(s);

    // A failing final sync in close(): the error is returned, the store is closed anyway.
    let s = open(
        tmp.path(),
        StoreConfig::default().with_fsync_policy(FsyncPolicy::None),
    );
    s.upsert(vec![rec("y", 1)]).unwrap();
    inject_sync_failure(Some(0));
    assert!(matches!(s.close(), Err(UltrafineError::Io(_))));
    assert!(s.is_closed());
    assert!(s.close().is_ok());
    drop(s);
    let re = open(tmp.path(), StoreConfig::default());
    assert!(re.get(rid("y")).unwrap().is_some());
}

/// A compaction that fails at any sync, building or installing the new generation, poisons the
/// store; a reopen serves the same records from whichever generation the manifest names.
#[test]
fn failed_compaction_poisons() {
    let _serial = serial();
    for ok_before in 0.. {
        let tmp = TempDir::new().unwrap();
        let s = open(tmp.path(), StoreConfig::default());
        s.upsert(vec![rec("x", 0), rec("y", 1)]).unwrap();
        s.delete(&[rid("y")]).unwrap();
        inject_sync_failure(Some(ok_before));
        let res = s.compact();
        if inject_sync_failure(None).is_some() {
            res.unwrap();
            assert!(ok_before > 1, "the build and install sync more than once");
            break;
        }
        assert!(
            matches!(res, Err(UltrafineError::Io(_))),
            "{ok_before}: {res:?}"
        );
        assert_fully_poisoned(&s, &tmp.path().join("dest"));
        drop(s);
        let re = open(tmp.path(), StoreConfig::default());
        assert_eq!(ids(&re), BTreeSet::from(["x".to_string()]), "{ok_before}");
    }
}

/// A checkpoint (a delta chunk on top of an earlier generation) that fails at any sync poisons
/// the store. After a failed checkpoint or `save`, a reopen serves every acknowledged record.
#[test]
fn failed_checkpoint_or_save_at_every_sync_loses_no_record() {
    let _serial = serial();
    for save in [false, true] {
        for ok_before in 0.. {
            let tmp = TempDir::new().unwrap();
            let s = open(tmp.path(), StoreConfig::default());
            s.upsert(vec![rec("x", 0), rec("y", 1)]).unwrap();
            s.checkpoint().unwrap();
            s.upsert(vec![rec("z", 2)]).unwrap();
            inject_sync_failure(Some(ok_before));
            let res = if save {
                s.save(tmp.path().join("copy"))
            } else {
                s.checkpoint()
            };
            if inject_sync_failure(None).is_some() {
                res.unwrap();
                assert!(ok_before > 1, "a checkpoint syncs more than once");
                break;
            }
            assert!(
                matches!(res, Err(UltrafineError::Io(_))),
                "save={save} {ok_before}: {res:?}"
            );
            if !save {
                assert_fully_poisoned(&s, &tmp.path().join("dest"));
            }
            drop(s);
            let re = open(tmp.path(), StoreConfig::default());
            assert_eq!(
                ids(&re),
                ["x", "y", "z"].iter().map(|s| s.to_string()).collect(),
                "save={save} {ok_before}"
            );
        }
    }
}

/// A `GroupCommit` follower whose frames the failed leader sync did not cover gets the poison.
#[test]
fn group_commit_waiter_after_failed_leader_is_poisoned() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = Arc::new(open(
        tmp.path(),
        StoreConfig::default().with_fsync_policy(FsyncPolicy::GroupCommit),
    ));
    s.upsert(vec![rec("x", 0)]).unwrap();
    inject_sync_failure(Some(0));
    let results: Vec<_> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..4)
            .map(|t| {
                let s = Arc::clone(&s);
                sc.spawn(move || s.upsert(vec![rec(&format!("w{t}"), t)]))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    // Exactly one call saw the I/O error; every other failed call saw the poison (a call
    // covered by an earlier successful leader may have returned Ok before the failure).
    let io = results
        .iter()
        .filter(|r| matches!(r, Err(UltrafineError::Io(_))))
        .count();
    assert_eq!(io, 1);
    assert!(results.iter().all(|r| r.is_ok()
        || matches!(
            r,
            Err(UltrafineError::Io(_) | UltrafineError::StorePoisoned { .. })
        )));
    assert!(poisoned(s.get(rid("x"))));
}

/// `Batched { max_ms }` syncs at the next write once the oldest pending frame is that old;
/// without it, `max_ops` alone decides. Drop syncs a still-open writer.
#[test]
fn batched_max_ms_and_drop_sync() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let lazy = FsyncPolicy::Batched {
        max_ops: 1_000_000,
        max_ms: None,
    };
    let s = open(tmp.path(), StoreConfig::default().with_fsync_policy(lazy));
    s.upsert(vec![rec("x", 0)]).unwrap();
    inject_sync_failure(Some(0));
    s.upsert(vec![rec("y", 1)]).unwrap(); // no sync due
    assert_eq!(inject_sync_failure(Some(0)), Some(0), "still armed");
    drop(s); // Drop syncs: the armed failure fires (and is ignored)
    assert_eq!(inject_sync_failure(None), None, "drop synced");

    let aged = FsyncPolicy::Batched {
        max_ops: 1_000_000,
        max_ms: Some(0),
    };
    let s = open(tmp.path(), StoreConfig::default().with_fsync_policy(aged));
    assert_eq!(ids(&s).len(), 2);
    s.upsert(vec![rec("z", 2)]).unwrap(); // pending since now: age 0 >= 0, sync
    inject_sync_failure(Some(0));
    assert!(matches!(
        s.upsert(vec![rec("w", 3)]),
        Err(UltrafineError::Io(_))
    ));
    assert!(poisoned(s.flush()));
}

/// A due `Batched` sync runs after the writer releases the store lock: a search issued while it
/// is in flight sees the write and returns without waiting for it; the writer returns after it.
#[test]
fn batched_sync_runs_outside_the_store_lock() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let every = FsyncPolicy::Batched {
        max_ops: 1,
        max_ms: None,
    };
    let s = Arc::new(open(
        tmp.path(),
        StoreConfig::default().with_fsync_policy(every),
    ));
    s.upsert(vec![rec("x", 0)]).unwrap();
    const SYNC_MS: u64 = 400;
    inject_sync_delay_ms(SYNC_MS);
    let writer = {
        let s = Arc::clone(&s);
        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            s.upsert(vec![rec("y", 1)]).unwrap();
            t0.elapsed()
        })
    };
    // Wait until the write is visible, i.e. appended and the store lock released.
    while s.get(rid("y")).unwrap().is_none() {
        std::thread::yield_now();
    }
    let t0 = std::time::Instant::now();
    let res = s.search(&[1.0; DIM], &SearchOptions::default()).unwrap();
    let search_took = t0.elapsed();
    let write_took = writer.join().unwrap();
    inject_sync_delay_ms(0);
    assert_eq!(res.hits.len(), 2);
    assert!(
        search_took < std::time::Duration::from_millis(SYNC_MS / 2),
        "search waited for the sync: {search_took:?}"
    );
    assert!(
        write_took >= std::time::Duration::from_millis(SYNC_MS),
        "the write returned before its sync: {write_took:?}"
    );
}

/// `EveryOp` writes its frames and syncs them while readers keep running, and applies the
/// write only once it is durable: a search during the sync neither waits nor sees it.
#[test]
fn every_op_sync_runs_outside_the_store_lock_before_the_write_is_visible() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = Arc::new(open(tmp.path(), StoreConfig::default()));
    s.upsert(vec![rec("x", 0)]).unwrap();
    let wal = tmp.path().join(read_manifest(tmp.path()).unwrap().wal_file);
    let wal_len = || fs::metadata(&wal).unwrap().len();
    let len_before = wal_len();
    const SYNC_MS: u64 = 400;
    inject_sync_delay_ms(SYNC_MS);
    let writer = {
        let s = Arc::clone(&s);
        std::thread::spawn(move || {
            s.upsert(vec![rec("y", 1)]).unwrap();
            std::time::Instant::now()
        })
    };
    // The frames are written once the WAL grows; the sync follows.
    while wal_len() == len_before {
        std::thread::yield_now();
    }
    let t0 = std::time::Instant::now();
    let res = s.search(&[1.0; DIM], &SearchOptions::default()).unwrap();
    let search_took = t0.elapsed();
    let visible_during_sync = s.get(rid("y")).unwrap().is_some();
    let second = s
        .upsert(vec![rec("z", 2)])
        .map(|_| std::time::Instant::now());
    let first_done = writer.join().unwrap();
    inject_sync_delay_ms(0);
    assert!(
        search_took < std::time::Duration::from_millis(SYNC_MS / 2),
        "search waited for the sync: {search_took:?}"
    );
    assert_eq!(
        res.hits.len(),
        1,
        "a write was visible before it was durable"
    );
    assert!(!visible_during_sync);
    assert!(second.unwrap() >= first_done, "writes overlapped");
    assert_eq!(ids(&s).len(), 3);
}

/// `compact()` builds the new generation under a shared lock: a search during the build runs
/// against the old generation without waiting, and a write waits for the whole compaction.
#[test]
fn search_runs_during_compaction_and_writes_wait() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = Arc::new(open(tmp.path(), StoreConfig::default()));
    s.upsert((0..20).map(|i| rec(&format!("d{i}"), i)).collect())
        .unwrap();
    s.delete(&[rid("d0")]).unwrap();
    let dirs = || {
        fs::read_dir(tmp.path())
            .unwrap()
            .filter(|e| e.as_ref().unwrap().path().is_dir())
            .count()
    };
    let dirs_before = dirs();
    // Each sync of the build (index, exact codes, payloads, checksums, directory) takes this long.
    const SYNC_MS: u64 = 150;
    inject_sync_delay_ms(SYNC_MS);
    let compactor = {
        let s = Arc::clone(&s);
        std::thread::spawn(move || {
            s.compact().unwrap();
            std::time::Instant::now()
        })
    };
    while dirs() == dirs_before {
        std::thread::yield_now();
    }
    let t0 = std::time::Instant::now();
    let res = s.search(&[1.0; DIM], &SearchOptions::default()).unwrap();
    let search_took = t0.elapsed();
    let write_done = s
        .upsert(vec![rec("late", 3)])
        .map(|_| std::time::Instant::now());
    let compact_done = compactor.join().unwrap();
    inject_sync_delay_ms(0);
    assert_eq!(res.hits.len(), 10);
    assert!(
        search_took < std::time::Duration::from_millis(SYNC_MS / 2),
        "search waited for the compaction: {search_took:?}"
    );
    assert!(
        write_done.unwrap() >= compact_done,
        "a write landed during the compaction"
    );
    assert_eq!(s.len(), 20);
    assert!(s.get(rid("late")).unwrap().is_some() && s.get(rid("d0")).unwrap().is_none());
    drop(s);
    let reopened = open(tmp.path(), StoreConfig::default());
    assert_eq!(reopened.len(), 20);
}

/// Open syncs a replayed WAL tail before serving it (a crashed `None` run may have left the
/// frames only in the page cache).
#[test]
fn open_syncs_a_replayed_tail() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = open(
        tmp.path(),
        StoreConfig::default().with_fsync_policy(FsyncPolicy::None),
    );
    s.upsert(vec![rec("x", 0)]).unwrap();
    s.upsert(vec![rec("y", 1)]).unwrap();
    let crashed_tmp = TempDir::new().unwrap();
    let crashed = crashed_tmp.path().to_path_buf();
    copy_dir(tmp.path(), &crashed);
    inject_sync_failure(Some(0));
    let err = VerifiedStore::options()
        .name("g")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(&crashed)
        .err()
        .expect("open must sync the replayed tail");
    assert!(matches!(err, UltrafineError::Io(_)), "{err}");
    let re = open(&crashed, StoreConfig::default());
    assert_eq!(ids(&re).len(), 2);
    drop(s);
}

/// Mid-call `at_seq` is rejected; a call-ending seq works.
#[test]
fn at_seq_respects_call_boundaries() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path(), StoreConfig::default());
    s.upsert(vec![rec("x", 0)]).unwrap();
    s.upsert(vec![rec("a", 1), rec("b", 2)]).unwrap();
    let end = s.last_seq();
    s.close().unwrap();
    drop(s);
    let ro = VerifiedStore::options()
        .mmap(false)
        .open_readonly_at(tmp.path(), end)
        .unwrap();
    assert_eq!(ids(&ro).len(), 3);
    let err = VerifiedStore::options()
        .mmap(false)
        .open_readonly_at(tmp.path(), end - 1)
        .err()
        .unwrap();
    assert!(err.to_string().contains("multi-record call"), "{err}");
}

fn open_mmap(dir: &Path, mmap: bool) -> VerifiedStore {
    VerifiedStore::options()
        .name("g")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(mmap)
        .open_or_create(dir)
        .unwrap()
}

/// A Main of 1100 slots (above the delta-chunk minimum), checkpointed.
fn chunked_store(dir: &Path, mmap: bool) -> VerifiedStore {
    let s = open_mmap(dir, mmap);
    s.upsert((0..1100).map(|i| rec(&format!("b{i}"), i)).collect())
        .unwrap();
    s.checkpoint().unwrap();
    s
}

/// Upserts `n` new ids, patches and deletes some Main rows: rows and patches for a chunk.
fn change(s: &VerifiedStore, tag: &str, n: usize) {
    s.upsert((0..n).map(|i| rec(&format!("{tag}{i}"), i)).collect())
        .unwrap();
    for i in (0..n).step_by(9) {
        // `false` for ids an earlier call deleted.
        s.replace_payload(rid(format!("b{i}")), json!({ "p": tag }))
            .unwrap();
    }
    s.delete(&rids((0..n).step_by(13).map(|i| format!("b{}", i + 1))))
        .unwrap();
}

/// Reopen in both modes: the same state as before the failed call, and a clean verify.
fn assert_reopens_to(dir: &Path, hash: [u8; 32], what: &str) {
    for mmap in [false, true] {
        let re = open_mmap(dir, mmap);
        assert_eq!(re.state_hash(Some(0)).unwrap(), hash, "{what} mmap {mmap}");
        re.close().unwrap();
    }
    let rep = VerifiedStore::verify_dir(dir).unwrap();
    assert!(rep.is_ok(), "{what}: {rep:#?}");
}

/// A delta-chunk checkpoint that fails at any sync (chunk files, directory, manifest, WAL)
/// poisons the store; a reopen serves the state the WAL holds, from whichever layout the
/// manifest names.
#[test]
fn failed_delta_checkpoint_poisons() {
    let _serial = serial();
    for mmap in [false, true] {
        for ok_before in 0.. {
            let tmp = TempDir::new().unwrap();
            let s = chunked_store(tmp.path(), mmap);
            change(&s, "c", 200);
            s.checkpoint().unwrap();
            change(&s, "d", 40);
            let hash = s.state_hash(Some(0)).unwrap();
            inject_sync_failure(Some(ok_before));
            let res = s.checkpoint();
            if inject_sync_failure(None).is_some() {
                res.unwrap();
                assert!(ok_before > 2, "a chunk checkpoint syncs more than twice");
                break;
            }
            assert!(
                matches!(res, Err(UltrafineError::Io(_))),
                "{ok_before}: {res:?}"
            );
            assert_fully_poisoned(&s, &tmp.path().join("dest"));
            s.close().unwrap();
            drop(s);
            assert_reopens_to(tmp.path(), hash, &format!("chunk ok_before {ok_before}"));
        }
    }
}

/// A disk fold that fails at any sync (its checkpoint, the new Main, the manifest swap)
/// poisons the store; a reopen serves the same state, and the fold's work directory is gone.
#[test]
fn failed_disk_fold_poisons() {
    let _serial = serial();
    for mmap in [false, true] {
        for ok_before in 0.. {
            let tmp = TempDir::new().unwrap();
            let s = chunked_store(tmp.path(), mmap);
            change(&s, "c", 600);
            s.checkpoint().unwrap();
            assert!(read_manifest(tmp.path()).unwrap().chunks.len() == 1);
            change(&s, "d", 600);
            let hash = s.state_hash(Some(0)).unwrap();
            inject_sync_failure(Some(ok_before));
            let res = s.checkpoint();
            if inject_sync_failure(None).is_some() {
                res.unwrap();
                let m = read_manifest(tmp.path()).unwrap();
                assert!(m.chunks.is_empty() && m.main_gen == m.gen_id, "{m:?}");
                assert_eq!(s.state_hash(Some(0)).unwrap(), hash);
                s.close().unwrap();
                drop(s);
                assert_reopens_to(tmp.path(), hash, "fold");
                break;
            }
            assert!(
                matches!(res, Err(UltrafineError::Io(_))),
                "{ok_before}: {res:?}"
            );
            assert_fully_poisoned(&s, &tmp.path().join("dest"));
            s.close().unwrap();
            drop(s);
            assert_reopens_to(tmp.path(), hash, &format!("fold ok_before {ok_before}"));
            let work = fs::read_dir(tmp.path())
                .unwrap()
                .filter(|e| {
                    e.as_ref()
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .starts_with(".fold_")
                })
                .count();
            assert_eq!(work, 0, "open removes fold work directories");
        }
    }
}

/// A compaction that runs while a disk fold writes its Main (every sync slowed so the two
/// overlap): whichever lands, the store and a reopen hold the same records, and the
/// abandoned or installed fold leaves no work directory behind.
#[test]
fn compaction_during_disk_fold() {
    let _serial = serial();
    for mmap in [false, true] {
        let tmp = TempDir::new().unwrap();
        let s = chunked_store(tmp.path(), mmap);
        change(&s, "c", 600);
        s.checkpoint().unwrap();
        change(&s, "d", 600);
        let hash = s.state_hash(Some(0)).unwrap();
        inject_sync_delay_ms(15);
        std::thread::scope(|sc| {
            let folder = sc.spawn(|| s.checkpoint());
            std::thread::sleep(std::time::Duration::from_millis(40));
            s.compact().unwrap();
            folder.join().unwrap().unwrap();
        });
        inject_sync_delay_ms(0);
        assert_eq!(s.state_hash(Some(0)).unwrap(), hash);
        s.close().unwrap();
        drop(s);
        assert_reopens_to(tmp.path(), hash, "compaction during fold");
        let left: Vec<String> = fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".fold_") || n.starts_with("delta_"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }
}

/// A batch written while a disk fold runs merges into the last folded chunk's in-memory part;
/// the install cuts that part at the fold boundary and copies the rows past it into a part of
/// their own. Searches and the reopened store agree with the store before the fold.
#[test]
fn fold_cut_inside_a_vector_part() {
    let _serial = serial();
    for mmap in [false, true] {
        let tmp = TempDir::new().unwrap();
        let s = chunked_store(tmp.path(), mmap);
        s.upsert((0..1200).map(|i| rec(&format!("c{i}"), i)).collect())
            .unwrap();
        inject_sync_delay_ms(15);
        std::thread::scope(|sc| {
            let folder = sc.spawn(|| s.checkpoint());
            let t0 = std::time::Instant::now();
            while !fs::read_dir(tmp.path()).unwrap().any(|e| {
                e.unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".fold_")
            }) {
                assert!(t0.elapsed().as_secs() < 10, "no fold started");
                std::thread::yield_now();
            }
            s.upsert((0..6000).map(|i| rec(&format!("m{i}"), i)).collect())
                .unwrap();
            folder.join().unwrap().unwrap();
        });
        inject_sync_delay_ms(0);
        let m = read_manifest(tmp.path()).unwrap();
        assert!(
            m.main_gen != m.gen_id && m.main_gen > 1,
            "fold installed: {m:?}"
        );
        assert_eq!(s.info().count, 1100 + 1200 + 6000);
        let opts = SearchOptions::default().with_k(50);
        let q: Vec<f32> = (0..DIM).map(|d| d as f32 + 0.5).collect();
        let hits = |s: &VerifiedStore| {
            let r = s.search(&q, &opts).unwrap();
            r.hits.iter().map(|h| h.id.name()).collect::<Vec<_>>()
        };
        let before = hits(&s);
        let hash = s.state_hash(Some(0)).unwrap();
        s.close().unwrap();
        drop(s);
        let re = open_mmap(tmp.path(), mmap);
        assert_eq!(hits(&re), before);
        re.close().unwrap();
        drop(re);
        assert_reopens_to(tmp.path(), hash, "fold cut inside a part");
    }
}

/// A failed checkpoint behind `create_payload_index` poisons the handle; the reopened store
/// holds every acknowledged write.
#[test]
fn failed_index_checkpoint_poisons() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path(), StoreConfig::default());
    s.upsert(vec![rec("x", 0), rec("y", 1)]).unwrap();
    inject_sync_failure(Some(0));
    let err = s
        .create_payload_index("i", ultrafine_vec::FieldIndexType::Integer)
        .unwrap_err();
    assert!(matches!(err, UltrafineError::Io(_)), "{err}");
    assert_fully_poisoned(&s, &tmp.path().join("dest"));
    inject_sync_failure(None);
    s.close().unwrap();
    drop(s);
    let re = open(tmp.path(), StoreConfig::default());
    assert_eq!(ids(&re), ["x", "y"].iter().map(|s| s.to_string()).collect());
}

/// A `clear` while a disk fold builds its Main replaces the layout; the fold is dropped and
/// its directory removed at the next open.
#[test]
fn clear_during_disk_fold() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let s = chunked_store(tmp.path(), false);
    s.upsert((0..1200).map(|i| rec(&format!("c{i}"), i)).collect())
        .unwrap();
    inject_sync_delay_ms(15);
    std::thread::scope(|sc| {
        let folder = sc.spawn(|| s.checkpoint());
        let t0 = std::time::Instant::now();
        while !fs::read_dir(tmp.path()).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".fold_")
        }) {
            assert!(t0.elapsed().as_secs() < 10, "no fold started");
            std::thread::yield_now();
        }
        s.clear().unwrap();
        s.upsert(vec![rec("after", 3)]).unwrap();
        folder.join().unwrap().unwrap();
    });
    inject_sync_delay_ms(0);
    assert_eq!(ids(&s), ["after".to_string()].into_iter().collect());
    let hash = s.state_hash(Some(0)).unwrap();
    s.close().unwrap();
    drop(s);
    assert_reopens_to(tmp.path(), hash, "clear during fold");
}

/// A three-record call torn anywhere is dropped whole: cut at every byte inside it, or with one
/// frame damaged while the later frames, call-end flag included, survive on disk (a power loss
/// that persisted a non-prefix subset of its sectors). Recovery keeps exactly the calls before.
#[test]
fn torn_batch_is_dropped_whole_at_every_cut_and_damaged_frame() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let cfg = StoreConfig::default().with_fsync_policy(FsyncPolicy::EveryOp);
    let s = open(tmp.path(), cfg);
    s.upsert(vec![rec("first", 0)]).unwrap();
    s.upsert(vec![rec("solo", 1)]).unwrap();
    let gen_id = s.gen_id();
    let wal = tmp.path().join(wal_file_name(gen_id));
    let before = fs::metadata(&wal).unwrap().len() as usize;
    s.upsert(vec![rec("a", 2), rec("b", 3), rec("c", 4)])
        .unwrap();
    s.close().unwrap();
    drop(s);
    let pristine = fs::read(&wal).unwrap();
    let batch = &pristine[before..];
    // Frame boundaries inside the batch: `u32 body_len`, body, `u32 crc`.
    let mut frames = Vec::new();
    let mut at = 0;
    while at < batch.len() {
        let body = u32::from_le_bytes(batch[at..at + 4].try_into().unwrap()) as usize;
        frames.push(before + at..before + at + 8 + body);
        at += 8 + body;
    }
    assert_eq!(frames.len(), 3);
    let want: BTreeSet<String> = ["first", "solo"].iter().map(|s| s.to_string()).collect();
    let mut cases: Vec<(String, Vec<u8>)> = (before..pristine.len())
        .map(|cut| (format!("cut at {cut}"), pristine[..cut].to_vec()))
        .collect();
    for (i, f) in frames.iter().enumerate() {
        for pos in [f.start, f.start + 4, f.start + 12, f.end - 1] {
            let mut b = pristine.clone();
            b[pos] ^= 0x20;
            cases.push((format!("frame {i} byte {pos} damaged"), b));
        }
    }
    for (what, bytes) in cases {
        fs::write(&wal, &bytes).unwrap();
        let re = open(tmp.path(), StoreConfig::default());
        assert_eq!(ids(&re), want, "{what}");
        assert_eq!(re.gen_id(), gen_id, "{what}: replay stays on the same WAL");
        re.close().unwrap();
        drop(re);
    }
    // Control: the intact WAL recovers the batch.
    fs::write(&wal, &pristine).unwrap();
    let re = open(tmp.path(), StoreConfig::default());
    assert_eq!(ids(&re).len(), 5);
}
