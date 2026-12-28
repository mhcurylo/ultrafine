//! Power loss at every file system call of a run, on every tree the rules in [`disk`](super::disk)
//! allow there.
//!
//! One thread makes a sequence of calls on a store. After it, for each event of the log, the store
//! is opened on the trees a power loss at that event may leave. It must open, and hold the state
//! after `j` calls: `EveryOp` and `GroupCommit` have at least the calls that had returned, the other
//! policies at least those up to the last call that syncs. At most one call was under way, so
//! `j` is its number or the next: a call is there as a whole or not at all.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::ErrorKind;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use rayon::prelude::*;
use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::{
    Durability, FieldIndexType, FsyncPolicy, SearchOptions, StoreOptions, UltrafineError,
    VerifiedStore, set_fsync_enabled,
};

use crate::Rng;
use crate::common::model::{Row, copy_dir, files, vector};
use crate::common::threads::serial;
use crate::disk::{Disk, Image};
use crate::ops::{self, Answer, Op, Print, State, options, print, run};
use crate::sys::{Event, Log, Recording};
use crate::worker::Victim;

/// What opening a tree gave.
#[derive(Clone, Debug, PartialEq)]
enum Found {
    NoStore,
    State(Print),
    Error(String),
}

/// A recorded run. Call 0 opens the store, call `i` is `ops[i - 1]`.
struct Run {
    log: Log,
    ops: Vec<Op>,
    /// The state after each call.
    states: Vec<Print>,
    /// Whether each call logged frames.
    wrote: Vec<bool>,
    policy: FsyncPolicy,
    /// The store was there before call 0.
    existed: bool,
}

fn record_run(o: impl Fn() -> StoreOptions, policy: FsyncPolicy, ops: Vec<Op>) -> Run {
    let tmp = TempDir::new().unwrap();
    set_fsync_enabled(true);
    let rec = Recording::start(tmp.path());
    let dir = rec.root().join("s");
    rec.begin(0);
    let s = o().fsync_policy(policy).open_or_create(&dir).unwrap();
    rec.end(0);
    let mut model = State::default();
    let mut states = vec![model.print()];
    let mut wrote = vec![false];
    for (i, op) in ops.iter().enumerate() {
        rec.begin(i + 1);
        let got = run(&s, op).unwrap();
        wrote.push(!matches!(got, Answer::Count(0) | Answer::Found(false)));
        rec.end(i + 1);
        assert_eq!(got, model.apply(op), "call {i}: {op:?}");
        assert_eq!(s.stats().maintenance_error, None);
        states.push(model.print());
    }
    s.close().unwrap();
    let log = rec.stop();
    set_fsync_enabled(false);
    Run {
        log,
        ops,
        states,
        wrote,
        policy,
        existed: false,
    }
}

impl Run {
    /// The first call that must have survived once `acked` calls returned.
    fn floor(&self, acked: usize) -> usize {
        let syncs = |i: &usize| {
            *i == 0
                || matches!(
                    self.ops[i - 1],
                    Op::Checkpoint | Op::Compact | Op::Flush | Op::CreateIndex(..)
                )
        };
        let last = (0..=acked).rev().find(syncs).unwrap_or(0);
        match self.policy {
            FsyncPolicy::EveryOp | FsyncPolicy::GroupCommit => acked,
            // Fewer than `max_ops` frames wait for a sync, so fewer than that many calls.
            FsyncPolicy::Batched { max_ops, .. } => {
                let waiting = (1..=acked)
                    .rev()
                    .filter(|&i| self.wrote[i])
                    .take(max_ops - 1);
                last.max(waiting.last().map_or(acked, |i| i - 1))
            }
            _ => last,
        }
    }

    fn describe(&self, call: usize) -> String {
        let s = match call {
            0 => "open".to_string(),
            i => format!("{:?}", self.ops[i - 1]),
        };
        s.chars().take(160).collect()
    }
}

/// Open the store in `dir`. `deep`: also verify, write, checkpoint and open it again.
fn open(dir: &Path, deep: bool, mmap: bool) -> Found {
    let look = || -> Result<Found, String> {
        let load = || options().mmap(mmap).load(dir);
        let s = match load() {
            Err(UltrafineError::Io(e)) if e.kind() == ErrorKind::NotFound => {
                options()
                    .open_or_create(dir)
                    .map_err(|e| format!("no store, and none can be created: {e}"))?;
                return Ok(Found::NoStore);
            }
            r => r.map_err(|e| format!("load: {e}"))?,
        };
        let found = print(&s, 0).map_err(|e| format!("state_hash: {e}"))?;
        if deep {
            use_it(&s, load, dir).map_err(|e| format!("after recovery: {e}"))?;
        }
        Ok(Found::State(found))
    };
    match catch_unwind(AssertUnwindSafe(look)) {
        Ok(r) => r.unwrap_or_else(Found::Error),
        Err(p) => {
            let text = p.downcast_ref::<String>().cloned();
            Found::Error(format!("panic: {}", text.unwrap_or_default()))
        }
    }
}

fn use_it(
    s: &VerifiedStore,
    load: impl Fn() -> ultrafine_vec::Result<VerifiedStore>,
    dir: &Path,
) -> Result<(), String> {
    let e = |e: UltrafineError| e.to_string();
    let report = s.verify().map_err(e)?;
    if !report.is_ok() {
        return Err(format!("verify: {report:?}"));
    }
    let new = Row {
        doc: Some("after".into()),
        ..ops::filler(77)
    };
    run(s, &Op::Upsert([("after".to_string(), new)].into())).map_err(e)?;
    let written = print(s, 0).map_err(e)?;
    s.checkpoint().map_err(e)?;
    s.close().map_err(e)?;
    let s = load().map_err(e)?;
    if print(&s, 0).map_err(e)? != written {
        return Err("a write after recovery changed on reopen".into());
    }
    s.close().map_err(e)?;
    leftovers(dir)
}

/// An error if the directory holds a file its manifest does not name.
pub fn leftovers(dir: &Path) -> Result<(), String> {
    let m = read_manifest(dir).map_err(|e| e.to_string())?;
    let mut named: BTreeSet<String> = [".lock", "manifest.json"].map(String::from).into();
    named.insert(m.wal_file.clone());
    named.insert(format!("gen_{:06}", m.main_gen));
    named.extend(m.chunks.iter().map(|c| format!("delta_{c:06}")));
    for e in fs::read_dir(dir).unwrap() {
        let name = e.unwrap().file_name().into_string().unwrap();
        if !named.contains(&name) {
            return Err(format!("{name} is left over"));
        }
    }
    Ok(())
}

#[derive(Debug)]
struct Violation {
    event: usize,
    /// The first call that must be there; `None` while the first was under way.
    floor: Option<usize>,
    begun: usize,
    found: Found,
    image: Image,
}

/// An event, and the last call that had returned and had begun at it.
type Moment = (usize, Option<usize>, Option<usize>);

/// Every crash point of `run`, on all trees where up to `exhaustive` changes are not durable, and
/// on about `6 * density` where more are. Returns the distinct trees and the violations, first event
/// first.
fn check(run: &Run, seed: u64, exhaustive: usize, density: usize) -> (Vec<Image>, Vec<Violation>) {
    let mut rng = Rng::new(seed);
    let mut disk = Disk::new(&run.log);
    let (mut acked, mut begun) = (None, None);
    let mut at: HashMap<u64, usize> = HashMap::new();
    let mut trees: Vec<(Image, BTreeSet<Moment>)> = Vec::new();
    for (i, e) in run.log.events.iter().enumerate() {
        disk.step(i, e);
        match e {
            Event::Begin(c) => begun = Some(*c),
            Event::End(c) => acked = Some(*c),
            _ => {}
        }
        for img in disk.images(&mut rng, exhaustive, density) {
            let t = *at.entry(img.key).or_insert_with(|| {
                trees.push((img, BTreeSet::new()));
                trees.len() - 1
            });
            let seen = &mut trees[t].1;
            if !seen.iter().any(|s| (s.1, s.2) == (acked, begun)) {
                seen.insert((i, acked, begun));
            }
        }
    }
    let scratch = TempDir::new().unwrap();
    let next = AtomicUsize::new(0);
    let mut bad: Vec<Violation> = trees
        .par_iter()
        .flat_map_iter(|(img, seen)| {
            let n = next.fetch_add(1, Ordering::Relaxed);
            let dir = scratch.path().join(format!("i{n}"));
            img.write_to(&dir);
            let deep = img.key.is_multiple_of(8);
            let found = open(&dir.join("s"), deep, img.key.is_multiple_of(3));
            fs::remove_dir_all(&dir).unwrap();
            seen.iter().filter_map(move |&(event, acked, begun)| {
                let floor = acked.map(|a| run.floor(a));
                let ok = match &found {
                    Found::NoStore => floor.is_none() && !run.existed,
                    Found::Error(_) => false,
                    Found::State(p) => {
                        begun.is_some_and(|b| run.states[floor.unwrap_or(0)..=b].contains(p))
                    }
                };
                (!ok).then(|| Violation {
                    event,
                    floor,
                    begun: begun.unwrap_or(0),
                    found: found.clone(),
                    image: img.clone(),
                })
            })
        })
        .collect();
    bad.sort_by_key(|v| (v.event, v.image.kept.len()));
    (trees.into_iter().map(|t| t.0).collect(), bad)
}

/// Fail with the first violation and write what is needed to see it again.
fn assert_none(run: &Run, seed: u64, bad: &[Violation]) {
    let Some(v) = bad.first() else { return };
    let state = |v: &Violation| match &v.found {
        Found::State(p) => match run.states.iter().rposition(|s| s == p) {
            Some(j) => format!("the state after call {j}"),
            None => "a state that no prefix of the calls gives".into(),
        },
        f => format!("{f:?}"),
    };
    // One line per call under way.
    let mut calls = BTreeMap::new();
    for v in bad {
        calls.entry(v.begun).or_insert((0, v)).0 += 1;
    }
    for (call, (n, v)) in calls {
        println!(
            "call {call} ({}): {n} trees, one with {}; expected {:?}..={call}",
            run.describe(call),
            state(v),
            v.floor
        );
    }
    let state = state(v);
    let near = v.event.saturating_sub(12)..=v.event;
    let kept: Vec<String> = (v.image.kept.iter())
        .map(|(at, k)| format!("{k:?} of {}", brief(&run.log.events[*at])))
        .collect();
    let path = crate::save(
        "repro.crash",
        &json!({
            "seed": seed,
            "policy": run.policy,
            "calls": run.ops[..v.begun],
            "lost_power_after_event": v.event,
            "found": state,
            "last_events": run.log.events[near].iter().map(brief).collect::<Vec<_>>(),
            "not_yet_durable": kept,
        }),
    );
    panic!(
        "{} trees recover wrongly. The first, at event {} of {} ({:?}): expected the state after \
         call {:?}..={}, found {state}.\nunder way: {}\nnot yet durable: {kept:#?}\ntrace: {}",
        bad.len(),
        v.event,
        run.log.events.len(),
        run.policy,
        v.floor,
        v.begun,
        run.describe(v.begun),
        path.display()
    );
}

pub fn brief(e: &Event) -> String {
    match e {
        Event::Write { node, at, data } => {
            format!("write of {} bytes at {at} of file {node}", data.len())
        }
        e => format!("{e:?}"),
    }
}

/// Every kind of maintenance, with random writes between.
fn script(rng: &mut Rng) -> Vec<Op> {
    let (_, base) = State::base();
    let mut out = vec![base, Op::Checkpoint];
    let some = |rng: &mut Rng, out: &mut Vec<Op>, n: usize| {
        for _ in 0..n {
            out.push(match rng.below(4) {
                0 => ops::patch_main(rng),
                _ => ops::write(rng, 0),
            });
        }
    };
    some(rng, &mut out, 6);
    out.push(Op::CreateIndex("tag".into(), FieldIndexType::Keyword));
    some(rng, &mut out, 5);
    out.push(Op::Checkpoint);
    // More chunk rows than Main has: the last of these checkpoints folds them.
    for i in 0..3 {
        out.push(Op::Fill(i * 450, 450));
        some(rng, &mut out, 3);
        out.push(Op::Checkpoint);
    }
    some(rng, &mut out, 3);
    out.push(Op::Compact);
    some(rng, &mut out, 3);
    out.push(Op::Cluster(Some("tag".into())));
    out.push(Op::DropIndex("tag".into()));
    some(rng, &mut out, 2);
    out.push(Op::Clear);
    some(rng, &mut out, 3);
    out
}

fn small_script(rng: &mut Rng, n: usize) -> Vec<Op> {
    (0..n)
        .map(|_| match rng.below(12) {
            0 => Op::Checkpoint,
            1 => Op::Compact,
            2 => Op::Flush,
            3 => Op::CreateIndex("n".into(), FieldIndexType::Integer),
            _ => ops::write(rng, 0),
        })
        .collect()
}

fn renamed_to(log: &Log, prefix: &str) -> bool {
    log.events
        .iter()
        .any(|e| matches!(e, Event::Rename { to, .. } if to.1.starts_with(prefix)))
}

fn chunked(policy: FsyncPolicy) {
    let _serial = serial();
    let seed = crate::seed();
    let run = record_run(options, policy, script(&mut Rng::new(seed)));
    assert!(renamed_to(&run.log, "gen_"), "the run holds a disk fold");
    let (trees, bad) = check(&run, seed, 5, 5);
    println!(
        "{policy:?}: {} calls, {} events, {} trees",
        run.ops.len(),
        run.log.events.len(),
        trees.len()
    );
    assert_none(&run, seed, &bad);
    crash_again(&run, seed, &trees);
}

/// Power is lost a second time while the store recovers from the first loss, writes and
/// checkpoints.
fn crash_again(first: &Run, seed: u64, trees: &[Image]) {
    let mut rng = Rng::new(seed ^ 1);
    let mut n = 0;
    for _ in 0..24 {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("t");
        rng.pick(trees).write_to(&root);
        if !root.join("s/manifest.json").exists() {
            continue;
        }
        set_fsync_enabled(true);
        let rec = Recording::start(&root);
        rec.begin(0);
        let s = options()
            .fsync_policy(first.policy)
            .load(rec.root().join("s"))
            .unwrap();
        rec.end(0);
        let mut states = vec![print(&s, 0).unwrap()];
        let ops = vec![
            Op::Upsert([("again".to_string(), ops::filler(5))].into()),
            Op::Checkpoint,
            Op::Delete(vec!["again".into()]),
        ];
        for (i, op) in ops.iter().enumerate() {
            rec.begin(i + 1);
            run(&s, op).unwrap();
            rec.end(i + 1);
            states.push(print(&s, 0).unwrap());
        }
        drop(s);
        let log = rec.stop();
        set_fsync_enabled(false);
        let second = Run {
            log,
            ops,
            states,
            wrote: vec![false, true, false, true],
            policy: first.policy,
            existed: true,
        };
        let (trees, bad) = check(&second, rng.word(), 5, 2);
        assert_none(&second, seed, &bad);
        n += trees.len();
    }
    println!("a second loss during recovery: {n} trees");
}

#[test]
fn every_op_recovers_an_exact_prefix() {
    chunked(FsyncPolicy::EveryOp);
}

#[test]
fn group_commit_keeps_acknowledged_calls() {
    chunked(FsyncPolicy::GroupCommit);
}

#[test]
fn unsynced_policies_recover_a_prefix() {
    for policy in [
        FsyncPolicy::None,
        FsyncPolicy::Batched {
            max_ops: 3,
            max_ms: None,
        },
    ] {
        chunked(policy);
    }
}

/// Random calls on small stores, whose checkpoints are all full, with limits that make writes
/// checkpoint and compact on their own.
#[test]
fn small_stores_recover() {
    let _serial = serial();
    let seed = crate::seed();
    let mut rng = Rng::new(seed);
    let mut n = 0;
    for round in 0..12 {
        let policy = [
            FsyncPolicy::EveryOp,
            FsyncPolicy::GroupCommit,
            FsyncPolicy::None,
        ][round % 3];
        let o = move || match round % 4 {
            0 => options().wal_max_ops(7),
            1 => options().auto_compact_tombstone_ratio(0.3),
            _ => options(),
        };
        let run = record_run(o, policy, small_script(&mut rng, 24));
        let (trees, bad) = check(&run, rng.word(), 5, 3);
        assert_none(&run, seed, &bad);
        n += trees.len();
    }
    println!("{n} trees");
}

/// All trees of a store's creation and its first write, not a sample.
#[test]
fn creation_recovers() {
    let _serial = serial();
    let seed = crate::seed();
    let run = record_run(options, FsyncPolicy::EveryOp, vec![Op::Fill(0, 2)]);
    let (trees, bad) = check(&run, seed, 12, 40);
    println!("{} trees", trees.len());
    assert_none(&run, seed, &bad);
}

/// The ways a store gets its first generation.
#[derive(Clone, Copy, Debug)]
enum First {
    OpenOrCreate,
    Write,
    Checkpoint,
    Compact,
    Snapshot,
}

/// Make a store in `dir`, with the two rows of [`Op::Fill`]`(0, 2)` unless by `OpenOrCreate`.
fn first_save(how: First, dir: &Path) -> ultrafine_vec::Result<()> {
    let fill = |s: &VerifiedStore| run(s, &Op::Fill(0, 2)).map(drop);
    let manual = || options().durability(Durability::Manual).create(dir);
    match how {
        First::OpenOrCreate => options().open_or_create(dir).map(drop),
        First::Write => fill(&options().create(dir)?),
        First::Checkpoint => {
            let s = manual()?;
            fill(&s)?;
            s.checkpoint()
        }
        First::Compact => {
            let s = manual()?;
            fill(&s)?;
            run(&s, &Op::Delete(vec!["f0".into()]))?;
            s.compact()
        }
        First::Snapshot => {
            let s = options().in_memory()?;
            fill(&s)?;
            s.snapshot(dir)
        }
    }
}

/// The first save of a store is cut by a power loss or by the end of its process, and the first
/// save after it too. `open_or_create` takes every tree of both, the next save leaves only the files
/// of the store, and a file of someone else stays.
#[test]
fn an_interrupted_first_save_can_be_repeated() {
    const MARKER: &str = "s/.manifest.json.creating";
    let _serial = serial();
    let mut rng = Rng::new(crate::seed());
    for how in [
        First::OpenOrCreate,
        First::Write,
        First::Checkpoint,
        First::Compact,
        First::Snapshot,
    ] {
        let rows = match how {
            First::OpenOrCreate => 0,
            First::Compact => 1,
            _ => 2,
        };
        let mut trees = first_save_trees(how, None, &mut rng, (8, 12));
        let once = trees.len();
        let marked: Vec<Image> = (trees.iter().map(|t| &t.0))
            .filter(|t| t.has(MARKER))
            .cloned()
            .collect();
        for _ in 0..6 {
            trees.extend(first_save_trees(
                how,
                Some(rng.pick(&marked)),
                &mut rng,
                (4, 2),
            ));
        }
        let scratch = TempDir::new().unwrap();
        let needed: usize = (trees.par_iter().enumerate())
            .map(|(i, (tree, done))| {
                let what = format!("{how:?}: {:?}", tree.kept);
                let root = scratch.path().join(format!("t{i}"));
                let dir = root.join("s");
                tree.write_to(&root);
                let there = dir.join("manifest.json").exists();
                assert!(there || !done, "{what}: a finished save is lost");
                assert!(!(there && tree.has(MARKER)), "{what}: a stale marker");
                // What a store that lost its manifest would get.
                let needed = tree.has(MARKER) && {
                    let bare = scratch.path().join(format!("b{i}"));
                    tree.write_to(&bare);
                    fs::remove_file(bare.join(MARKER)).unwrap();
                    let refused = options().open_or_create(bare.join("s")).is_err();
                    fs::remove_dir_all(&bare).unwrap();
                    refused
                };
                fs::create_dir_all(&dir).unwrap();
                fs::write(dir.join("notes.txt"), "mine").unwrap();
                let s = (options().open_or_create(&dir)).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(s.len(), if there { rows } else { 0 }, "{what}");
                run(&s, &Op::Fill(5, 1)).unwrap();
                drop(s);
                let s = options().load(&dir).unwrap();
                assert_eq!(s.len(), if there { rows + 1 } else { 1 }, "{what}");
                assert!(s.verify().unwrap().is_ok(), "{what}");
                assert_eq!(fs::read(dir.join("notes.txt")).unwrap(), b"mine");
                fs::remove_file(dir.join("notes.txt")).unwrap();
                leftovers(&dir).unwrap_or_else(|e| panic!("{what}: {e}"));
                drop(s);
                fs::remove_dir_all(&root).unwrap();
                usize::from(needed)
            })
            .sum();
        println!(
            "{how:?}: {once} trees, {} after a second loss, {needed} refused without the marker",
            trees.len() - once
        );
        assert!(needed > 0);
    }
}

/// The trees that a power loss, or the end of the process, may leave at each event of a first save
/// that starts on `from`, and whether the save had returned.
fn first_save_trees(
    how: First,
    from: Option<&Image>,
    rng: &mut Rng,
    (exhaustive, density): (usize, usize),
) -> Vec<(Image, bool)> {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("t");
    match from {
        Some(tree) => tree.write_to(&root),
        None => fs::create_dir(&root).unwrap(),
    }
    set_fsync_enabled(true);
    let rec = Recording::start(&root);
    first_save(how, &rec.root().join("s")).unwrap();
    let log = rec.stop();
    set_fsync_enabled(false);
    let mut disk = Disk::new(&log);
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for (i, e) in log.events.iter().enumerate() {
        disk.step(i, e);
        let done = i + 1 == log.events.len();
        let killed = std::iter::once(disk.everything());
        for tree in killed.chain(disk.images(rng, exhaustive, density)) {
            if seen.insert((tree.key, done)) {
                out.push((tree, done));
            }
        }
    }
    out
}

/// The simulator sees a store that does not sync: with the syncs of files, or those of
/// directories, taken out of the log, some tree loses an acknowledged call.
#[test]
fn control_a_store_without_syncs_loses_calls() {
    let _serial = serial();
    let seed = crate::seed();
    let mut rng = Rng::new(seed);
    let mut ops = small_script(&mut rng, 10);
    ops.insert(0, Op::Fill(0, 3));
    ops.push(Op::Checkpoint);
    ops.push(Op::Fill(3, 3));
    let mut run = record_run(options, FsyncPolicy::EveryOp, ops);
    let log = run.log.clone();
    let mut disk = Disk::new(&log);
    for (i, e) in log.events.iter().enumerate() {
        disk.step(i, e);
    }
    let dirs: BTreeSet<_> = (log.events.iter())
        .filter_map(|e| match e {
            Event::Create {
                node, is_dir: true, ..
            } => Some(*node),
            _ => None,
        })
        .chain([0])
        .collect();
    for of_dirs in [false, true] {
        run.log = log.clone();
        for e in &mut run.log.events {
            if let Event::Sync { node, upto, .. } = e
                && dirs.contains(node) == of_dirs
            {
                *upto = 0;
            }
        }
        let (_, bad) = check(&run, seed, 5, 5);
        assert!(!bad.is_empty(), "directory syncs: {of_dirs}");
    }
}

/// Flip bytes in each file of a checkpointed store, open or closed, then run the maintenance
/// that rewrites it. Damage may be refused, reported or harmless, but the store must not verify clean
/// and answer differently.
#[test]
fn maintenance_does_not_launder_damage() {
    let _serial = serial();
    let seed = crate::seed();
    let mut rng = Rng::new(seed);
    let tmp = TempDir::new().unwrap();
    let base = tmp.path().join("base");
    let s = options().open_or_create(&base).unwrap();
    let mut model = State::default();
    let mut go = |s: &VerifiedStore, op: Op| {
        run(s, &op).unwrap();
        model.apply(&op);
    };
    go(&s, State::base().1);
    go(&s, Op::CreateIndex("n".into(), FieldIndexType::Integer));
    go(&s, Op::Fill(0, 300));
    go(&s, ops::patch_main(&mut rng));
    go(&s, Op::Checkpoint);
    s.close().unwrap();
    drop(s);
    assert_eq!(read_manifest(&base).unwrap().chunks.len(), 1);
    let answers = |s: &VerifiedStore| -> ultrafine_vec::Result<Vec<_>> {
        let o = SearchOptions::default().with_k(40);
        (0..12)
            .map(|q| Ok(s.search(&vector(q * 97), &o)?.hits))
            .collect()
    };
    let grown = |s: &VerifiedStore, kind: usize| -> ultrafine_vec::Result<()> {
        match kind {
            0 => s.compact(),
            1 => {
                // Fold the chunks into Main.
                run(s, &Op::Fill(1000, 1000))?;
                s.checkpoint()?;
                run(s, &Op::Fill(2000, 200))?;
                s.checkpoint()
            }
            _ => {
                run(s, &Op::Fill(1000, 40))?;
                s.checkpoint()
            }
        }
    };
    let mut want = Vec::new();
    for kind in 0..3 {
        let dir = tmp.path().join(format!("want{kind}"));
        copy_dir(&base, &dir);
        let s = options().load(&dir).unwrap();
        grown(&s, kind).unwrap();
        want.push((print(&s, 0).unwrap(), answers(&s).unwrap()));
    }
    let targets: Vec<_> = files(&base)
        .into_iter()
        .filter(|f| f.components().count() == 2)
        .collect();
    let cases: Vec<_> = (0..240)
        .map(|i| (i, targets[i % targets.len()].clone(), rng.word()))
        .collect();
    let caught = AtomicUsize::new(0);
    cases.par_iter().for_each(|(i, file, r)| {
        let mut rng = Rng::new(*r);
        let dir = tmp.path().join(format!("c{i}"));
        copy_dir(&base, &dir);
        let path = dir.join(file);
        let mut b = fs::read(&path).unwrap();
        let at = rng.below(b.len());
        b[at] ^= 1 << rng.below(8);
        let (kind, while_open) = (rng.below(3), rng.below(2) == 0);
        let o = || options().mmap(rng.0.is_multiple_of(2));
        let what = format!("{} byte {at}, maintenance {kind}", file.display());
        let damage = || {
            // In place: a rename would leave an open mapping on the old file.
            use std::os::unix::fs::FileExt;
            let f = fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.write_all_at(&b[at..=at], at as u64).unwrap();
        };
        if !while_open {
            damage();
        }
        let done = o().load(&dir).and_then(|s| {
            if while_open {
                damage();
            }
            let r = grown(&s, kind);
            let _ = s.close();
            r
        });
        let clean = VerifiedStore::verify_dir(&dir).is_ok_and(|r| r.is_ok());
        if done.is_ok() && clean {
            let s = o().load(&dir).unwrap();
            let got = (print(&s, 0).unwrap(), answers(&s).unwrap());
            assert!(
                got == want[kind],
                "{what}: damage was given valid checksums"
            );
        } else {
            caught.fetch_add(1, Ordering::Relaxed);
        }
        fs::remove_dir_all(&dir).unwrap();
    });
    let caught = caught.into_inner();
    println!("{} of {} damages refused or reported", caught, cases.len());
    assert!(caught > 0, "no damage was found: the flips miss the data");
}

/// A killed process loses nothing that the kernel has: under every policy.
#[test]
fn a_killed_process_loses_no_call() {
    let seed = crate::seed();
    let mut rng = Rng::new(seed);
    for policy in 0..3 {
        let tmp = TempDir::new().unwrap();
        let mut v = Victim::new(tmp.path().join("s"), policy, seed);
        for _ in 0..8 {
            let life = Duration::from_millis(20 + rng.below(500) as u64);
            v.live(&[], life, || Duration::ZERO, || {});
        }
        assert!(v.errors.is_empty(), "{:?}", v.errors);
        assert!(v.refused.is_empty(), "{:?}", v.refused);
        println!(
            "policy {policy}: {} calls, {} kept unacknowledged",
            v.acked, v.kept
        );
    }
}
