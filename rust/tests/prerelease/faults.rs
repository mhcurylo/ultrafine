//! `EIO` and `ENOSPC` at every file system call of every kind of write and maintenance.
//!
//! The rules (D-103, D-134): a failed append to or sync of the log, or a failure at or after the
//! rename of `manifest.json`, poisons the handle, which then refuses reads and writes; a failure
//! of the staging before that rename leaves the store as it was; one of the cleanup after it is
//! ignored. In each case `close` releases the directory, and a store opened on it, or on what a loss
//! of power leaves of it, has every acknowledged call, and the failed one as a whole or not at all.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use libc::{EIO, ENOSPC};
use tempfile::TempDir;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::{
    FieldIndexType, FsyncPolicy, SearchOptions, StoreOptions, UltrafineError, VerifiedStore,
    payload, set_fsync_enabled,
};

use crate::Rng;
use crate::common::ids::rid;
use crate::common::model::{copy_dir, vector};
use crate::common::threads::serial;
use crate::crash::leftovers;
use crate::disk::Disk;
use crate::lazyfs::Device;
use crate::ops::{self, Op, State, options, print, run};
use crate::sys::{Call, Fault, How, Kind, Log, Recording};
use crate::worker::Victim;

fn poisoned<T>(r: ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::StorePoisoned { .. }))
}

/// Whether every read and write of `s` fails with `StorePoisoned`. Panics if only some do.
pub fn is_poisoned(s: &VerifiedStore) -> bool {
    let q = vector(1);
    let refused = || {
        [
            ("get", poisoned(s.get(rid("b1")))),
            ("search", poisoned(s.search(&q, &SearchOptions::default()))),
            ("view", poisoned(s.view())),
            ("count", poisoned(s.count(None))),
            ("state_hash", poisoned(s.state_hash(Some(0)))),
            ("list", poisoned(s.list(None, Some(1)))),
        ]
    };
    let any = refused().iter().any(|r| r.1);
    if any {
        // Another thread can poison the store between two reads: only a second round must refuse
        // all of them.
        let again = refused();
        assert!(again.iter().all(|r| r.1), "partly poisoned: {again:?}");
        let p = payload!({});
        assert!(poisoned(s.update_payload(rid("b1"), p)), "a write is taken");
        assert!(poisoned(s.delete(&[rid("b1")])), "a delete is taken");
        assert!(poisoned(s.checkpoint()), "a checkpoint is taken");
        assert!(poisoned(s.compact()), "a compaction is taken");
        assert!(poisoned(s.flush()), "a flush is taken");
    }
    any
}

/// A call made to fail, after `before` on a store with a Main, a chunk and logged writes.
struct Case {
    name: &'static str,
    options: fn() -> StoreOptions,
    before: Vec<Op>,
    op: Op,
    /// Any failure up to the commit poisons, since memory is ahead of the log.
    unlogged: bool,
}

fn put(id: &str, i: usize) -> Op {
    Op::Upsert([(id.to_string(), ops::filler(i))].into())
}

fn cases() -> Vec<Case> {
    let case = |name, before, op| Case {
        name,
        options,
        before,
        op,
        unlogged: false,
    };
    vec![
        case("upsert", vec![], put("new", 1)),
        case("batch", vec![], Op::Fill(5000, 40)),
        case("delete", vec![], Op::Delete(vec!["b3".into(), "f3".into()])),
        case(
            "patch",
            vec![],
            Op::Patch("b4".into(), payload!({"tag": "patched"})),
        ),
        case("flush", vec![put("new", 1)], Op::Flush),
        case("chunk checkpoint", vec![Op::Fill(5000, 40)], Op::Checkpoint),
        case("fold checkpoint", vec![Op::Fill(5000, 900)], Op::Checkpoint),
        case("compact", vec![Op::Delete(vec!["b5".into()])], Op::Compact),
        Case {
            unlogged: true,
            ..case(
                "index",
                vec![],
                Op::CreateIndex("tag".into(), FieldIndexType::Keyword),
            )
        },
        Case {
            // The log holds a few frames already, so this write makes a checkpoint due.
            options: || options().wal_max_ops(4),
            ..case("write with a checkpoint", vec![], put("new", 1))
        },
    ]
}

/// The store every case starts from, and its state.
fn fixture(dir: &Path) -> State {
    let mut m = State::default();
    let s = options().open_or_create(dir).unwrap();
    let mut go = |op: Op| {
        run(&s, &op).unwrap();
        m.apply(&op);
    };
    go(State::base().1);
    go(Op::Checkpoint);
    go(Op::Fill(0, 300));
    go(Op::Delete(vec!["b1000".into()]));
    go(Op::Checkpoint);
    go(put("tail", 3));
    go(Op::Delete(vec!["b1001".into()]));
    s.close().unwrap();
    m
}

/// What a failure of call `i` of `calls` must do to the handle.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Want {
    Poisoned,
    /// The call fails and the store stays usable.
    Unharmed,
    /// The failure is ignored.
    Ignored,
}

fn want(case: &Case, calls: &[Call], i: usize, wal: &str) -> Want {
    let commit = |c: &Call| c.kind == Kind::Rename && c.name == "manifest.json";
    let log = calls[i].name == wal && matches!(calls[i].kind, Kind::Write | Kind::SyncFile);
    // A commit is the rename and the sync of the directory after it. A checkpoint that folds
    // commits twice, and stages the second generation after the first commit.
    if log || commit(&calls[i]) || i > 0 && commit(&calls[i - 1]) {
        Want::Poisoned
    } else if calls[i].kind == Kind::Unlink && calls[..i].iter().any(commit) {
        Want::Ignored
    } else if case.unlogged {
        Want::Poisoned
    } else {
        Want::Unharmed
    }
}

fn load(case: &Case, policy: FsyncPolicy, dir: &Path) -> VerifiedStore {
    (case.options)().fsync_policy(policy).load(dir).unwrap()
}

/// The states a store may recover to, by name.
type Allowed = BTreeMap<&'static str, ops::Print>;

fn recovers(dir: &Path, allowed: &Allowed, what: &str) {
    let s = options()
        .load(dir)
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    let got = print(&s, 0).unwrap();
    assert!(
        allowed.values().any(|p| *p == got),
        "{what}: the store holds none of {:?}",
        allowed.keys()
    );
    let report = s.verify().unwrap();
    assert!(report.is_ok(), "{what}: {report:#?}");
    s.close().unwrap();
    leftovers(dir).unwrap_or_else(|e| panic!("{what}: {e}"));
}

/// Lose power at the end of `log`.
fn lose_power(log: &Log, allowed: &Allowed, rng: &mut Rng, what: &str) {
    let mut disk = Disk::new(log);
    for (at, e) in log.events.iter().enumerate() {
        disk.step(at, e);
    }
    let mut trees = disk.images(rng, 3, 2);
    for _ in 0..trees.len().min(3) {
        let img = trees.swap_remove(rng.below(trees.len()));
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("s");
        img.write_to(&dir);
        recovers(
            &dir,
            allowed,
            &format!("{what}, then power lost, keeping {:?}", img.kept),
        );
    }
}

fn every_call_fails(policy: FsyncPolicy) {
    let _serial = serial();
    let mut rng = Rng::new(crate::seed());
    let tmp = TempDir::new().unwrap();
    let base = tmp.path().join("base");
    let start = fixture(&base);
    let wal = read_manifest(&base).unwrap().wal_file;
    let mut n = 0;
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for case in cases() {
        let mut before = start.clone();
        for op in &case.before {
            before.apply(op);
        }
        let mut after = before.clone();
        after.apply(&case.op);
        let (old, new) = (before.print(), after.print());
        let trial = |fault: Option<Fault>| {
            let dir = tmp.path().join("t");
            copy_dir(&base, &dir);
            set_fsync_enabled(true);
            let s = load(&case, policy, &dir);
            let rec = Recording::start(&dir);
            for op in &case.before {
                run(&s, op).unwrap();
            }
            let first = rec.len().1;
            rec.fail(fault.map(|f| Fault {
                at: f.at + first,
                ..f
            }));
            let r = run(&s, &case.op);
            rec.fail(None);
            let last = rec.len().1;
            (s, rec, r, first..last)
        };
        let (s, rec, r, span) = trial(None);
        r.unwrap();
        s.close().unwrap();
        drop(s);
        let calls = rec.stop().calls[span].to_vec();
        std::fs::remove_dir_all(tmp.path().join("t")).unwrap();
        for (i, call) in calls.iter().enumerate() {
            let mut hows = vec![(EIO, How::Fail, false), (ENOSPC, How::Fail, true)];
            if call.kind != Kind::Mkdir {
                // `create_dir_all` takes an error for success if the directory is there.
                hows.push((EIO, How::AfterEffect, false));
            }
            if call.kind == Kind::Write {
                hows.push((ENOSPC, How::Short, true));
            }
            for (errno, how, sticky) in hows {
                let what = format!(
                    "{policy:?}, {}: call {i} of {} ({:?} {}), errno {errno} {how:?}, sticky {sticky}",
                    case.name,
                    calls.len(),
                    call.kind,
                    call.name
                );
                let (s, rec, r, span) = trial(Some(Fault {
                    at: i,
                    errno,
                    how,
                    sticky,
                }));
                assert!(span.len() > i, "{what}: the call was not made");
                n += 1;
                let want = want(&case, &calls, i, &wal);
                *seen.entry(format!("{want:?}")).or_default() += 1;
                let automatic = case.name == "write with a checkpoint";
                let mut allowed = Allowed::from([("before", old.clone()), ("after", new.clone())]);
                match want {
                    Want::Poisoned => {
                        assert!(is_poisoned(&s), "{what}: the store is still used: {r:?}");
                        assert!(automatic || r.is_err(), "{what}: the call returned Ok");
                    }
                    Want::Unharmed | Want::Ignored => {
                        assert!(!is_poisoned(&s), "{what}: poisoned: {r:?}");
                        let is_ok = automatic || want == Want::Ignored;
                        assert_eq!(r.is_ok(), is_ok, "{what}: {r:?}");
                        if automatic && want == Want::Unharmed {
                            assert!(s.stats().maintenance_error.is_some(), "{what}");
                        }
                        let now = if is_ok { &new } else { &old };
                        assert!(print(&s, 0).unwrap() == *now, "{what}: another state");
                        // The disk is back: the store goes on.
                        run(&s, &put("later", 9)).unwrap_or_else(|e| panic!("{what}: {e}"));
                        let state = print(&s, 0).unwrap();
                        s.checkpoint().unwrap_or_else(|e| panic!("{what}: {e}"));
                        allowed = Allowed::from([("later", state)]);
                    }
                }
                let _ = s.close();
                drop(s);
                let log = rec.stop();
                set_fsync_enabled(false);
                let dir = tmp.path().join("t");
                recovers(&dir, &allowed, &format!("{what}, reopened"));
                if policy != FsyncPolicy::None {
                    lose_power(&log, &allowed, &mut rng, &what);
                }
                std::fs::remove_dir_all(&dir).unwrap();
            }
        }
    }
    println!("{policy:?}: {n} failures, {seen:?}");
}

#[test]
fn every_op_survives_each_failed_call() {
    every_call_fails(FsyncPolicy::EveryOp);
}

#[test]
fn group_commit_survives_each_failed_call() {
    every_call_fails(FsyncPolicy::GroupCommit);
}

#[test]
fn unsynced_store_survives_each_failed_call() {
    every_call_fails(FsyncPolicy::None);
}

/// A writable open rewrites the log (`rewrite_wal`). Whichever call of it fails, the store holds the
/// same afterwards, and until the rename the old log is as it was.
#[test]
fn an_open_survives_each_failed_call() {
    let _serial = serial();
    let mut rng = Rng::new(crate::seed());
    let tmp = TempDir::new().unwrap();
    let (base, dir) = (tmp.path().join("base"), tmp.path().join("t"));
    let state = fixture(&base).print();
    let wal = read_manifest(&base).unwrap().wal_file;
    let mut bytes = std::fs::read(base.join(&wal)).unwrap();
    // A torn frame.
    bytes.extend([7; 100]);
    std::fs::write(base.join(&wal), &bytes).unwrap();
    let trial = |policy, fault| {
        copy_dir(&base, &dir);
        set_fsync_enabled(true);
        let rec = Recording::start(&dir);
        rec.fail(fault);
        let s = options().fsync_policy(policy).load(&dir);
        rec.fail(None);
        let last = rec.len().1;
        (s, rec, last)
    };
    let allowed = Allowed::from([("the state", state)]);
    let mut n = 0;
    for policy in [FsyncPolicy::EveryOp, FsyncPolicy::GroupCommit] {
        let (s, rec, last) = trial(policy, None);
        drop(s.unwrap());
        let calls = rec.stop().calls[..last].to_vec();
        std::fs::remove_dir_all(&dir).unwrap();
        let commit = |c: &Call| c.kind == Kind::Rename && c.name == wal;
        let commit = calls.iter().position(commit).expect("the log is rewritten");
        for (i, call) in calls.iter().enumerate() {
            for (errno, how, sticky) in [
                (EIO, How::Fail, false),
                (ENOSPC, How::Fail, true),
                (EIO, How::AfterEffect, false),
                (ENOSPC, How::Short, true),
            ] {
                if how == How::Short && call.kind != Kind::Write {
                    continue;
                }
                let what = format!(
                    "{policy:?}: call {i} of an open ({:?} {}), errno {errno} {how:?}",
                    call.kind, call.name
                );
                let fault = Fault {
                    at: i,
                    errno,
                    how,
                    sticky,
                };
                let (s, rec, _) = trial(policy, Some(fault));
                if i <= commit {
                    assert!(s.is_err(), "{what}: the store opened");
                }
                if i < commit {
                    let now = std::fs::read(dir.join(&wal)).unwrap();
                    assert!(now == bytes, "{what}: the log changed");
                }
                drop(s);
                let log = rec.stop();
                set_fsync_enabled(false);
                recovers(&dir, &allowed, &format!("{what}, reopened"));
                lose_power(&log, &allowed, &mut rng, &what);
                std::fs::remove_dir_all(&dir).unwrap();
                n += 1;
            }
        }
    }
    println!("{n} failures");
}

/// Whichever call of a store's first save fails, `open_or_create` takes the directory after it,
/// and the store holds the write or nothing.
#[test]
fn a_first_save_survives_each_failed_call() {
    let _serial = serial();
    let tmp = TempDir::new().unwrap();
    let trial = |fault| {
        let dir = tmp.path().join("t");
        std::fs::create_dir(&dir).unwrap();
        set_fsync_enabled(true);
        let rec = Recording::start(&dir);
        let s = options().create(rec.root()).unwrap();
        let first = rec.len().1;
        rec.fail(Option::map(fault, |f: Fault| Fault {
            at: f.at + first,
            ..f
        }));
        let r = run(&s, &Op::Fill(0, 2));
        rec.fail(None);
        let last = rec.len().1;
        drop(s);
        let calls = rec.stop().calls[first..last].to_vec();
        set_fsync_enabled(false);
        let s = options().open_or_create(&dir);
        (dir, r, s, calls)
    };
    let (dir, r, s, calls) = trial(None);
    r.unwrap();
    assert_eq!(s.unwrap().len(), 2);
    std::fs::remove_dir_all(dir).unwrap();
    let mut n = 0;
    for (i, call) in calls.iter().enumerate() {
        for (errno, how, sticky) in [
            (EIO, How::Fail, false),
            (ENOSPC, How::Fail, true),
            (EIO, How::AfterEffect, false),
            (ENOSPC, How::Short, true),
        ] {
            if how == How::Short && call.kind != Kind::Write {
                continue;
            }
            let what = format!(
                "call {i} of a first save ({:?} {}), errno {errno} {how:?}",
                call.kind, call.name
            );
            let (dir, r, s, _) = trial(Some(Fault {
                at: i,
                errno,
                how,
                sticky,
            }));
            let s = s.unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(s.len() == 2 || r.is_err() && s.is_empty(), "{what}");
            run(&s, &Op::Fill(5, 1)).unwrap();
            drop(s);
            leftovers(&dir).unwrap_or_else(|e| panic!("{what}: {e}"));
            std::fs::remove_dir_all(dir).unwrap();
            n += 1;
        }
    }
    println!("{n} failures");
}

/// A sync of the log fails. The kernel drops the pages it could not write but still shows them to
/// readers, and later syncs return `Ok`. The store is opened again without a reboot, takes a write,
/// and only then loses power. The acknowledged write must be there.
///
/// Here only the pages of the failed frame are lost, so a store that appends to the same file finds
/// a damaged frame before an intact one written after its sync: `CorruptWal`.
#[test]
fn writes_after_a_failed_sync_and_a_reopen_are_durable() {
    let _serial = serial();
    let mut rng = Rng::new(crate::seed());
    for policy in [FsyncPolicy::EveryOp, FsyncPolicy::GroupCommit] {
        let tmp = TempDir::new().unwrap();
        let mut m = fixture(&tmp.path().join("s"));
        set_fsync_enabled(true);
        let rec = Recording::start(tmp.path());
        let dir = rec.root().join("s");
        let open = || options().fsync_policy(policy).load(&dir).unwrap();
        let s = open();
        // Call 0 writes the frame, call 1 syncs it.
        rec.fail(Some(Fault {
            at: rec.len().1 + 1,
            errno: EIO,
            how: How::Fail,
            sticky: false,
        }));
        run(&s, &put("failed", 1)).unwrap_err();
        assert!(is_poisoned(&s));
        rec.fail(None);
        let _ = s.close();
        drop(s);
        let s = open();
        let kept = s.get(rid("failed")).unwrap().is_some();
        if kept {
            m.apply(&put("failed", 1));
        }
        run(&s, &put("acked", 2)).unwrap();
        m.apply(&put("acked", 2));
        assert!(print(&s, 0).unwrap() == m.print());
        // Closing syncs, and a power loss does not wait for it.
        let events = rec.len().0;
        s.close().unwrap();
        drop(s);
        let mut log = rec.stop();
        log.events.truncate(events);
        set_fsync_enabled(false);
        let allowed = Allowed::from([("the acknowledged write", m.print())]);
        let mut disk = Disk::new(&log);
        for (at, e) in log.events.iter().enumerate() {
            disk.step(at, e);
        }
        for img in disk.images(&mut rng, 6, 4) {
            let tmp = TempDir::new().unwrap();
            let dir = tmp.path().join("t");
            img.write_to(&dir);
            let what = format!("{policy:?}, keeping {:?}", img.kept);
            recovers(&dir.join("s"), &allowed, &what);
        }
    }
}

/// The same on ext4, where a store that appends to the same file loses the write silently. The
/// blocks of the failed frame stay marked as unwritten: later writes to them, and their syncs,
/// return `Ok`, and all of them read as zeros after a power loss. The acknowledged frame shares the
/// last of these pages, so no intact frame is left to prove the damage: it reads as a torn tail.
#[test]
fn writes_after_a_failed_sync_and_a_reopen_are_durable_on_ext4() {
    let Some(dev) = Device::get("PRERELEASE_FLAKEY") else {
        return;
    };
    let dir = dev.fresh("reopen");
    set_fsync_enabled(true);
    let mut m = fixture(&dir);
    let s = options().load(&dir).unwrap();
    dev.set("errors");
    let big = Op::Fill(5000, 400);
    run(&s, &big).unwrap_err();
    dev.set("ok");
    assert!(is_poisoned(&s));
    let _ = s.close();
    drop(s);
    let s = options().load(&dir).unwrap();
    println!("after the reopen: {} rows", s.count(None).unwrap());
    if s.get(rid("f5000")).unwrap().is_some() {
        m.apply(&big);
    }
    run(&s, &put("acked", 2)).unwrap();
    m.apply(&put("acked", 2));
    drop(s);
    dev.cut();
    let s = options().load(&dir).unwrap();
    assert!(
        s.get(rid("acked")).unwrap().is_some(),
        "an acknowledged write is lost"
    );
    s.close().unwrap();
    let allowed = Allowed::from([("the acknowledged write", m.print())]);
    recovers(&dir, &allowed, "ext4");
}

/// The device starts to fail all writes under a running process.
#[test]
fn a_failing_device_poisons_and_loses_nothing() {
    let Some(dev) = Device::get("PRERELEASE_FLAKEY") else {
        return;
    };
    let seed = crate::seed();
    let mut rng = Rng::new(seed);
    for policy in [0, 1] {
        let mut v = Victim::new(dev.fresh("errors"), policy, seed);
        for cycle in 1..=8 {
            let fail = || {
                dev.set("errors");
                Duration::from_secs(10)
            };
            let life = Duration::from_millis(100 + rng.below(400) as u64);
            v.live(&[], life, fail, || {
                dev.set("ok");
                dev.cut();
            });
            assert!(v.errors.len() >= cycle, "a failing disk goes unnoticed");
        }
        poisoned_by_all(&v);
    }
}

fn poisoned_by_all(v: &Victim) {
    for e in &v.errors {
        assert!(e.contains("poisoned=true"), "a write failed: {e}");
    }
    println!(
        "{} calls acknowledged, {} failed, {} of maintenance failed, {} opens refused",
        v.acked,
        v.errors.len(),
        v.maintenance.len(),
        v.refused.len()
    );
}

/// `strace` makes one sync or rename of each thread fail, below the C library.
#[test]
fn injected_system_call_errors_lose_nothing() {
    if Command::new("strace").arg("-V").output().is_err() {
        return crate::skip("strace");
    }
    let seed = crate::seed();
    let mut rng = Rng::new(seed);
    for (policy, calls) in [
        (0, "fdatasync"),
        (1, "fdatasync"),
        (0, "fsync"),
        (1, "/^rename"),
    ] {
        let tmp = TempDir::new().unwrap();
        let mut v = Victim::new(tmp.path().join("s"), policy, seed);
        for _ in 0..5 {
            let errno = ["EIO", "ENOSPC"][rng.below(2)];
            let inject = format!("inject={calls}:error={errno}:when={}", 1 + rng.below(30));
            // With -D the worker is our child, and strace its.
            let wrap = [
                "strace",
                "-D",
                "-f",
                "-qq",
                "-o",
                "/dev/null",
                "-e",
                &inject,
            ];
            v.live(&wrap, Duration::from_secs(2), || Duration::ZERO, || {});
        }
        print!("{calls}: ");
        poisoned_by_all(&v);
        let hit = v.errors.len() + v.maintenance.len() + v.refused.len();
        assert!(hit > 0, "nothing was injected");
    }
}
