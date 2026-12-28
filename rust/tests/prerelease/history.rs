//! Concurrent histories of a store, and whether some order of their calls explains them.
//!
//! Writers, readers and a maintenance thread share a few keys. Each call is recorded with the log
//! position at which it began and returned. Power is lost at some position; the store is opened on
//! what is left, and the history up to there is checked together with the recovered state:
//!
//! - `EveryOp`, durable linearizability: an order of the calls that respects real time gives every
//!   response, holds each call that returned, any of those under way, and ends in the recovered
//!   state.
//! - `GroupCommit`: a write may be read before it is durable, and be lost with the power. The order
//!   has a point at which the state is the recovered one; every write that returned stands before
//!   it.
//!
//! Views also carry `last_seq`: two views of one seq hold the same state, seqs do not go back in
//! real time, and the store reopened at a seq holds what the view of that seq did.
//!
//! The next era goes on from the recovered store. The search is that of Wing and Gong with Lowe's
//! cache of visited configurations.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::Duration;

use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::{
    FilterExpr, FsyncPolicy, HybridSearchOptions, RecordId, SearchOptions, SparseSearchOptions,
    SparseVector, StoreView, UpsertRecord, payload, set_fsync_enabled,
};

use crate::Rng;
use crate::common::ids::rid;
use crate::common::model::{record, vector};
use crate::common::threads::{serial, within};
use crate::crash::brief;
use crate::disk::{Disk, Image};
use crate::ops::{BASE, filler, options};
use crate::sys::{Event, Log, Recording};

const KEYS: usize = 5;
/// The value of each key; `0` for none. Every write of a run writes another value.
type Keys = [u32; KEYS];

/// A call and what it returned.
#[derive(Clone, Debug, PartialEq, Serialize)]
enum Call {
    /// Upsert of these keys, in one call.
    Put(Vec<(usize, u32)>),
    /// `update` of a key, if it is there: whether it was.
    Update(usize, u32, bool),
    /// Delete of these keys in one call: how many were there.
    Delete(Vec<usize>, usize),
    Get(usize, u32),
    /// Every key at once.
    Read(Keys),
}

#[derive(Clone, Debug, Serialize)]
struct Entry {
    thread: usize,
    call: Call,
    begin: usize,
    /// `None`: under way when the power was lost.
    end: Option<usize>,
}

impl Call {
    /// The state after the call, or `None` if it does not return this in `s`.
    fn apply(&self, s: &Keys, returned: bool) -> Option<Keys> {
        let mut t = *s;
        let ok = match self {
            Call::Put(kv) => {
                kv.iter().for_each(|&(k, v)| t[k] = v);
                true
            }
            Call::Update(k, v, found) => {
                let there = s[*k] != 0;
                if there {
                    t[*k] = *v;
                }
                there == *found
            }
            Call::Delete(ks, n) => {
                ks.iter().for_each(|&k| t[k] = 0);
                s.iter().zip(&t).filter(|(a, b)| a != b).count() == *n
            }
            Call::Get(k, v) => s[*k] == *v,
            Call::Read(all) => s == all,
        };
        (ok || !returned).then_some(t)
    }

    /// Whether the call logged nothing, so that its return says nothing of durability.
    fn read_only(&self) -> bool {
        matches!(
            self,
            Call::Get(..) | Call::Read(_) | Call::Update(_, _, false) | Call::Delete(_, 0)
        )
    }
}

/// The calls of a set, as bits.
type Set = [u64; 8];

struct Search<'a> {
    calls: &'a [Entry],
    end: Keys,
    policy: FsyncPolicy,
    seen: HashSet<(Set, Keys, bool)>,
}

impl Search<'_> {
    /// Whether the calls not in `done` can follow state `s`. `lost`: the recovered state is behind.
    fn go(&mut self, done: Set, s: Keys, lost: bool) -> bool {
        let is_done = |i: usize| done[i / 64] >> (i % 64) & 1 == 1;
        let left = |i: &usize| !is_done(*i);
        let returned = |i: &usize| self.calls[*i].end.is_some();
        let must = (0..self.calls.len()).filter(left).any(|i| returned(&i));
        if !must && (lost || s == self.end) {
            return true;
        }
        if !self.seen.insert((done, s, lost)) {
            return false;
        }
        if self.policy != FsyncPolicy::EveryOp
            && !lost
            && s == self.end
            && (0..self.calls.len())
                .filter(left)
                .all(|i| !returned(&i) || self.calls[i].call.read_only())
            && self.go(done, s, true)
        {
            return true;
        }
        // A call can be next if no other one left returned before it began.
        let first_end = (0..self.calls.len())
            .filter(left)
            .filter_map(|i| self.calls[i].end)
            .min()
            .unwrap_or(usize::MAX);
        for i in (0..self.calls.len()).filter(left) {
            let c = &self.calls[i];
            if c.begin > first_end {
                continue;
            }
            if let Some(t) = c.call.apply(&s, c.end.is_some()) {
                let mut next = done;
                next[i / 64] |= 1 << (i % 64);
                if self.go(next, t, lost) {
                    return true;
                }
            }
        }
        false
    }
}

/// Whether some order explains `calls` from state `start` to the recovered state `end`.
fn explained(calls: &[Entry], start: Keys, end: Keys, policy: FsyncPolicy) -> bool {
    assert!(calls.len() <= 512, "a history of {} calls", calls.len());
    let mut s = Search {
        calls,
        end,
        policy,
        seen: HashSet::new(),
    };
    s.go(Set::default(), start, false)
}

/// A smaller history that no order explains either. Both steps keep a violation a violation of the
/// original: a read constrains the order only further, and a linearizable history is linearizable
/// key by key.
fn shrink(
    calls: &[Entry],
    start: Keys,
    end: Keys,
    policy: FsyncPolicy,
) -> (Vec<Entry>, Keys, Keys) {
    let mut best = (calls.to_vec(), start, end);
    for k in 0..KEYS {
        let clear = |s: &Keys| {
            let mut s = *s;
            s[k] = 0;
            s
        };
        let without: Option<Vec<Entry>> = (best.0.iter())
            .filter_map(|e| {
                let call = match &e.call {
                    Call::Put(kv) => Call::Put(kv.iter().filter(|x| x.0 != k).copied().collect()),
                    Call::Update(x, ..) | Call::Get(x, _) if *x == k => return None,
                    Call::Delete(ks, _) if *ks == [k] => return None,
                    // The count does not say which keys were there.
                    Call::Delete(ks, _) if ks.contains(&k) => return Some(None),
                    Call::Read(s) => Call::Read(clear(s)),
                    c => c.clone(),
                };
                Some(Some(Entry { call, ..e.clone() }))
            })
            .collect();
        let Some(mut without) = without else { continue };
        without.retain(|e| e.call != Call::Put(Vec::new()));
        let (s, t) = (clear(&best.1), clear(&best.2));
        if !explained(&without, s, t, policy) {
            best = (without, s, t);
        }
    }
    let mut i = 0;
    while i < best.0.len() {
        let mut without = best.0.clone();
        if matches!(without[i].call, Call::Get(..) | Call::Read(_)) {
            without.remove(i);
            if !explained(&without, best.1, best.2, policy) {
                best.0 = without;
                continue;
            }
        }
        i += 1;
    }
    best
}

fn key(k: usize) -> RecordId {
    rid(format!("k{k}"))
}

fn row(k: usize, v: u32) -> UpsertRecord {
    UpsertRecord::new(vector(v as usize))
        .with_id(key(k))
        .with_payload(payload!({"key": k, "v": v, "live": true}))
        .with_sparse(sparse_of(v))
}

/// Every row under test has the term 1000, which no other row has.
fn sparse_of(v: u32) -> SparseVector {
    SparseVector::new(vec![1000, 1001 + v], vec![1, 1 + (v % 1000) as u16]).unwrap()
}

/// The keys in `hits`, checked to hold the value that belongs to each.
fn keys_of<'a>(payloads: impl Iterator<Item = (RecordId, &'a Value, &'a Value)>) -> Keys {
    let mut out = Keys::default();
    for (id, k, v) in payloads {
        let k = k.as_u64().unwrap() as usize;
        assert_eq!(id, key(k), "a payload of another record");
        assert_eq!(out[k], 0, "key {k} is live twice in one version");
        out[k] = v.as_u64().unwrap() as u32;
    }
    out
}

/// All keys of one version, read in one of several ways.
fn read(v: &StoreView, how: usize) -> Keys {
    let live = FilterExpr::eq("live", true);
    let (q, sq) = (vector(1), SparseVector::new(vec![1000], vec![1]).unwrap());
    match how {
        0 => {
            let ids: Vec<_> = (0..KEYS).map(key).collect();
            let r = v.get_many(&ids).unwrap();
            keys_of(r.iter().map(|r| (r.id, &r.payload["key"], &r.payload["v"])))
        }
        1 => {
            let o = SearchOptions::default().with_k(50).with_filter(live);
            let r = v.search(&q, &o).unwrap().hits;
            let p = r.iter().map(|h| (h.id, h.payload.as_ref().unwrap()));
            keys_of(p.map(|(id, p)| (id, &p["key"], &p["v"])))
        }
        2 => {
            let o = SparseSearchOptions::default().with_k(50);
            let r = v.search_sparse(&sq, &o).unwrap().hits;
            let p = r.iter().map(|h| (h.id, h.payload.as_ref().unwrap()));
            keys_of(p.map(|(id, p)| (id, &p["key"], &p["v"])))
        }
        3 => {
            let o = HybridSearchOptions::default().with_k(50).with_filter(live);
            let r = v.search_hybrid(&q, &sq, &o).unwrap().hits;
            let p = r.iter().map(|h| (h.id, h.payload.as_ref().unwrap()));
            keys_of(p.map(|(id, p)| (id, &p["key"], &p["v"])))
        }
        _ => {
            // Vector, sparse part and payload of a record are of one write.
            let page = v.list_page(Some(&live), 50, None, true).unwrap();
            assert!(page.next.is_none() || page.records.len() < 50);
            let (vectors, sparse) = (page.vectors.unwrap(), page.sparse.unwrap());
            for ((r, x), s) in page.records.iter().zip(&vectors).zip(&sparse) {
                let v = r.payload["v"].as_u64().unwrap() as u32;
                // `update` keeps the sparse part of the write before it.
                if r.payload.get("updated").is_none() {
                    assert_eq!(s.as_ref(), Some(&sparse_of(v)), "torn record {:?}", r.id);
                }
                let want = vector(v as usize);
                let norm = want.iter().map(|x| x * x).sum::<f32>().sqrt();
                for (got, want) in x.to_f64().iter().zip(&want) {
                    assert!(
                        (*got as f32 - want).abs() <= norm * 1e-4,
                        "torn record {:?}",
                        r.id
                    );
                }
            }
            let r = page.records.iter();
            keys_of(r.map(|r| (r.id, &r.payload["key"], &r.payload["v"])))
        }
    }
}

/// One era: the calls, and what each view saw at its seq with the log positions around it.
struct Era {
    log: Log,
    calls: Vec<Entry>,
    views: Vec<(usize, usize, u64, Keys)>,
}

fn record_era(
    dir: &Path,
    policy: FsyncPolicy,
    seed: u64,
    values: &AtomicU32,
    writes: usize,
) -> Era {
    set_fsync_enabled(true);
    let rec = Recording::start(dir);
    let store = options()
        .fsync_policy(policy)
        .wal_max_ops(60)
        .load(rec.root().join("s"))
        .unwrap();
    // Long enough for calls of other threads to fall between a write and its sync.
    rec.sync_delay(Duration::from_micros(300));
    let calls = Mutex::new(Vec::new());
    let views = Mutex::new(Vec::new());
    let running = AtomicUsize::new(3);
    let stop = AtomicBool::new(false);
    let next = AtomicUsize::new(0);
    let timed = |thread: usize, f: &mut dyn FnMut() -> Call| {
        let id = next.fetch_add(1, Ordering::SeqCst);
        rec.begin(id);
        let call = f();
        rec.end(id);
        calls.lock().unwrap().push((id, thread, call));
        id
    };
    let mut rngs = (0..7)
        .map(|t| Rng::new(seed ^ (t + 1) << 32))
        .collect::<Vec<_>>();
    std::thread::scope(|scope| {
        let (store, stop, running, timed, views) = (&store, &stop, &running, &timed, &views);
        for (thread, mut rng) in rngs.drain(..).enumerate() {
            scope.spawn(move || {
                let value = || values.fetch_add(1, Ordering::Relaxed);
                let write = |rng: &mut Rng| {
                    let k = rng.below(KEYS);
                    let more = (k + 1 + rng.below(KEYS - 1)) % KEYS;
                    match rng.below(8) {
                        0..=2 => timed(thread, &mut || {
                            let v = value();
                            store.upsert(vec![row(k, v)]).unwrap();
                            Call::Put(vec![(k, v)])
                        }),
                        3 | 4 => timed(thread, &mut || {
                            let (a, b) = (value(), value());
                            store.upsert(vec![row(k, a), row(more, b)]).unwrap();
                            Call::Put(vec![(k, a), (more, b)])
                        }),
                        5 => timed(thread, &mut || {
                            let v = value();
                            let p = payload!({"key": k, "v": v, "live": true, "updated": true});
                            let found = store.update(key(k), &vector(v as usize), p).unwrap();
                            Call::Update(k, v, found)
                        }),
                        6 => timed(thread, &mut || {
                            let n = store.delete(&[key(k)]).unwrap();
                            Call::Delete(vec![k], n)
                        }),
                        _ => timed(thread, &mut || {
                            let n = store.delete(&[key(k), key(more)]).unwrap();
                            Call::Delete(vec![k, more], n)
                        }),
                    };
                };
                match thread {
                    0..=2 => {
                        for _ in 0..writes {
                            write(&mut rng);
                        }
                        running.fetch_sub(1, Ordering::SeqCst);
                        if running.load(Ordering::SeqCst) == 0 {
                            stop.store(true, Ordering::SeqCst);
                        }
                    }
                    3..=5 => {
                        for _ in 0..4 * writes {
                            if stop.load(Ordering::SeqCst) {
                                break;
                            }
                            if rng.below(4) == 0 {
                                let k = rng.below(KEYS);
                                timed(thread, &mut || {
                                    let r = store.get(key(k)).unwrap();
                                    Call::Get(
                                        k,
                                        r.map_or(0, |r| r.payload["v"].as_u64().unwrap() as u32),
                                    )
                                });
                            } else {
                                let how = rng.below(5);
                                let mut seen = (0, Keys::default());
                                let id = timed(thread, &mut || {
                                    let v = store.view().unwrap();
                                    seen = (v.last_seq(), read(&v, how));
                                    // The version does not change under a second read.
                                    assert_eq!(read(&v, 0), seen.1, "a view changed");
                                    Call::Read(seen.1)
                                });
                                views.lock().unwrap().push((id, seen.0, seen.1));
                            }
                            std::thread::sleep(Duration::from_micros(rng.below(900) as u64));
                        }
                    }
                    _ => {
                        let mut from = 0;
                        while !stop.load(Ordering::SeqCst) {
                            match rng.below(6) {
                                0 => store.compact().unwrap(),
                                1 | 2 => {
                                    // Rows for the chunks, so that a checkpoint folds now and then.
                                    let rows = (from..from + 250)
                                        .map(|i| record(&format!("f{}", i % 1000), &filler(i)));
                                    store.upsert(rows.collect()).unwrap();
                                    from += 250;
                                }
                                _ => store.checkpoint().unwrap(),
                            }
                            std::thread::sleep(Duration::from_micros(500));
                        }
                    }
                }
            });
        }
    });
    store.close().unwrap();
    drop(store);
    let log = rec.stop();
    set_fsync_enabled(false);
    let mut spans = HashMap::new();
    for (i, e) in log.events.iter().enumerate() {
        match e {
            Event::Begin(c) => spans.entry(*c).or_insert((i, i)).0 = i,
            Event::End(c) => spans.get_mut(c).unwrap().1 = i,
            _ => {}
        }
    }
    let mut calls: Vec<Entry> = (calls.into_inner().unwrap().into_iter())
        .map(|(id, thread, call)| Entry {
            thread,
            call,
            begin: spans[&id].0,
            end: Some(spans[&id].1),
        })
        .collect();
    calls.sort_by_key(|c| c.begin);
    let views = views.into_inner().unwrap().into_iter();
    Era {
        log,
        calls,
        views: views
            .map(|(id, seq, s)| (spans[&id].0, spans[&id].1, seq, s))
            .collect(),
    }
}

/// The history up to the loss of power at event `at`: later calls and reads under way are gone,
/// writes under way have no response.
fn until(calls: &[Entry], at: usize) -> Vec<Entry> {
    let begun = calls.iter().filter(|c| {
        let read = matches!(c.call, Call::Get(..) | Call::Read(_));
        c.begin <= at && (!read || c.end.is_some_and(|e| e <= at))
    });
    begun
        .map(|c| Entry {
            end: c.end.filter(|e| *e <= at),
            ..c.clone()
        })
        .collect()
}

/// The views of an era against each other.
fn check_views(era: &Era) {
    let mut at: BTreeMap<u64, Keys> = BTreeMap::new();
    let mut views = era.views.clone();
    views.sort_by_key(|v| v.1);
    for &(begin, _, seq, state) in &views {
        let first = *at.entry(seq).or_insert(state);
        assert_eq!(first, state, "two views of seq {seq} differ");
        let before = views.iter().take_while(|v| v.1 < begin);
        let newest = before.map(|v| v.2).max().unwrap_or(0);
        assert!(newest <= seq, "seq {seq} read after {newest}");
    }
}

/// Open the store on `img` and return its keys.
fn recover(img: &Image, dir: &Path, era: &Era, deep: bool) -> Result<Keys, String> {
    img.write_to(dir);
    let dir = dir.join("s");
    let e = |e: ultrafine_vec::UltrafineError| e.to_string();
    let s = options().load(&dir).map_err(e)?;
    let v = s.view().map_err(e)?;
    let state = read(&v, 4);
    for how in 0..4 {
        assert_eq!(read(&v, how), state, "two ways to read the recovered keys");
    }
    let last = s.last_seq();
    if deep {
        let report = s.verify().map_err(e)?;
        if !report.is_ok() {
            return Err(format!("{report:?}"));
        }
    }
    s.close().map_err(e)?;
    drop((v, s));
    let base = read_manifest(&dir).map_err(e)?.last_seq;
    let views = era.views.iter().filter(|v| (base..=last).contains(&v.2));
    for (_, _, seq, want) in views.take(if deep { 6 } else { 0 }) {
        let then = options().open_readonly_at(&dir, *seq).map_err(e)?;
        let got = read(&then.view().map_err(e)?, 4);
        if got != *want {
            return Err(format!("at seq {seq}: {got:?}, a view then saw {want:?}"));
        }
    }
    Ok(state)
}

/// A loss of power that no order of the calls explains.
struct Violation {
    at: usize,
    image: Image,
    found: Result<Keys, String>,
}

/// Lose power at `points` positions of `era`. Returns the trees with what each recovered to, and
/// the violations.
fn check_era(
    era: &Era,
    start: Keys,
    policy: FsyncPolicy,
    rng: &mut Rng,
    points: usize,
) -> (Vec<(Image, Keys)>, Vec<Violation>) {
    let n = era.log.events.len();
    let mut at: Vec<usize> = (0..points).map(|_| rng.below(n)).chain([n - 1]).collect();
    at.sort_unstable();
    at.dedup();
    let mut disk = Disk::new(&era.log);
    let mut trees = Vec::new();
    let mut at = at.into_iter().peekable();
    for (i, e) in era.log.events.iter().enumerate() {
        disk.step(i, e);
        if at.next_if_eq(&i).is_some() {
            let mut some = disk.images(rng, 2, 3);
            for _ in 0..some.len().min(4) {
                let img = some.swap_remove(rng.below(some.len()));
                trees.push((i, img));
            }
        }
    }
    let scratch = TempDir::new().unwrap();
    let found: Vec<_> = trees
        .into_par_iter()
        .enumerate()
        .map(|(j, (at, img))| {
            let dir = scratch.path().join(format!("i{j}"));
            // A read that panics on damage is a violation too.
            let look = || recover(&img, &dir, era, j % 4 == 0);
            let found = catch_unwind(AssertUnwindSafe(look)).unwrap_or_else(|p| {
                let text = p.downcast_ref::<String>().cloned();
                Err(format!("panic: {}", text.unwrap_or_default()))
            });
            fs::remove_dir_all(&dir).unwrap();
            let ok =
                matches!(&found, Ok(end) if explained(&until(&era.calls, at), start, *end, policy));
            (ok, at, img, found)
        })
        .collect();
    let (mut good, mut bad) = (Vec::new(), Vec::new());
    for (ok, at, image, found) in found {
        match (ok, found) {
            (true, Ok(end)) => good.push((image, end)),
            (_, found) => bad.push(Violation { at, image, found }),
        }
    }
    (good, bad)
}

fn fail(era: &Era, start: Keys, policy: FsyncPolicy, seed: u64, v: &Violation) -> ! {
    let calls = until(&era.calls, v.at);
    let kept =
        (v.image.kept.iter()).map(|(i, k)| format!("{k:?} of {}", brief(&era.log.events[*i])));
    let not_durable: Vec<_> = kept.collect();
    let (calls, start, found) = match &v.found {
        Ok(end) => {
            let (c, s, e) = shrink(&calls, start, *end, policy);
            (c, s, format!("{e:?}"))
        }
        Err(e) => (calls, start, e.clone()),
    };
    let path = crate::save(
        "repro.history",
        &json!({
            "seed": seed, "policy": policy, "lost_power_after_event": v.at,
            "keys_before": start, "calls": calls, "keys_recovered": found,
            "not_yet_durable": not_durable,
        }),
    );
    let lines: Vec<String> = (calls.iter())
        .map(|c| {
            format!(
                "  [{}..{:?}] thread {}: {:?}",
                c.begin, c.end, c.thread, c.call
            )
        })
        .collect();
    panic!(
        "{policy:?}: no order of these calls explains the recovered keys {found}, from {start:?}, \
         power lost at {}:\n{}\ntrace: {}",
        v.at,
        lines.join("\n"),
        path.display()
    );
}

/// A store with rows in Main, in `dir/s`.
fn base(dir: &Path) {
    fs::create_dir(dir).unwrap();
    let s = options().open_or_create(dir.join("s")).unwrap();
    s.upsert(
        (0..BASE)
            .map(|i| record(&format!("b{i}"), &filler(i)))
            .collect(),
    )
    .unwrap();
    s.checkpoint().unwrap();
    s.close().unwrap();
}

fn eras(policy: FsyncPolicy, n: usize) {
    let _serial = serial();
    let seed = crate::seed();
    within(600, move || {
        let mut rng = Rng::new(seed);
        let tmp = TempDir::new().unwrap();
        let mut dir = tmp.path().join("e0");
        base(&dir);
        let (mut start, values) = (Keys::default(), AtomicU32::new(1));
        let (mut calls, mut trees) = (0, 0);
        for i in 1..=n {
            let era = record_era(&dir, policy, rng.word(), &values, 12);
            check_views(&era);
            let (good, bad) = check_era(&era, start, policy, &mut rng, 30);
            if let Some(v) = bad.first() {
                fail(&era, start, policy, seed, v);
            }
            calls += era.calls.len();
            trees += good.len();
            fs::remove_dir_all(&dir).unwrap();
            dir = tmp.path().join(format!("e{i}"));
            let (img, state) = rng.pick(&good);
            img.write_to(&dir);
            start = *state;
        }
        println!("{policy:?}: {n} eras, {calls} calls, {trees} losses of power");
    });
}

#[test]
fn every_op_is_durably_linearizable() {
    eras(FsyncPolicy::EveryOp, 60);
}

#[test]
fn group_commit_is_strictly_serializable_with_durable_acks() {
    eras(FsyncPolicy::GroupCommit, 60);
}

/// With the syncs of files taken out of its log, a run is found wanting.
#[test]
fn control_missing_syncs_are_found() {
    let _serial = serial();
    let mut rng = Rng::new(crate::seed());
    for policy in [FsyncPolicy::EveryOp, FsyncPolicy::GroupCommit] {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("e");
        base(&dir);
        let mut era = record_era(&dir, policy, rng.word(), &AtomicU32::new(1), 12);
        for e in &mut era.log.events {
            if let Event::Sync { upto, .. } = e {
                *upto = 0;
            }
        }
        let (_, bad) = check_era(&era, Keys::default(), policy, &mut rng, 60);
        assert!(!bad.is_empty(), "{policy:?}");
    }
}

/// The checker against histories whose verdict is known.
#[test]
fn control_known_histories() {
    use FsyncPolicy::{EveryOp, GroupCommit};
    let c = |call: Call, begin: usize, end: usize| Entry {
        thread: 0,
        call,
        begin,
        end: (end > 0).then_some(end),
    };
    let put = |k: usize, v: u32| Call::Put(vec![(k, v)]);
    let none = Keys::default();
    let k = |a: u32, b: u32| {
        let mut s = none;
        (s[0], s[1]) = (a, b);
        s
    };
    let cases: Vec<(&str, Vec<Entry>, Keys, [bool; 2])> = vec![
        (
            "an acknowledged write",
            vec![c(put(0, 1), 1, 2)],
            k(1, 0),
            [true, true],
        ),
        (
            "a lost acknowledged write",
            vec![c(put(0, 1), 1, 2)],
            none,
            [false, false],
        ),
        (
            "a write under way, lost",
            vec![c(put(0, 1), 1, 0)],
            none,
            [true, true],
        ),
        (
            "a write under way, kept",
            vec![c(put(0, 1), 1, 0)],
            k(1, 0),
            [true, true],
        ),
        (
            "a read of a write that is lost",
            vec![c(put(0, 1), 1, 0), c(Call::Get(0, 1), 2, 3)],
            none,
            [false, true],
        ),
        (
            "a stale read",
            vec![c(put(0, 1), 1, 2), c(Call::Get(0, 0), 3, 4)],
            k(1, 0),
            [false, false],
        ),
        (
            "half of a call seen",
            vec![
                c(Call::Put(vec![(0, 1), (1, 2)]), 1, 4),
                c(Call::Read(k(1, 0)), 2, 3),
            ],
            k(1, 2),
            [false, false],
        ),
        (
            "half of a call recovered",
            vec![c(Call::Put(vec![(0, 1), (1, 2)]), 1, 0)],
            k(1, 0),
            [false, false],
        ),
        (
            "a delete undone",
            vec![c(put(0, 1), 1, 2), c(Call::Delete(vec![0], 1), 3, 4)],
            k(1, 0),
            [false, false],
        ),
        (
            "a later write kept, an earlier one lost",
            vec![
                c(put(0, 1), 1, 0),
                c(Call::Get(0, 1), 2, 3),
                c(put(1, 2), 4, 0),
            ],
            k(0, 2),
            [false, false],
        ),
        (
            "two readers that disagree on the order",
            vec![
                c(put(0, 1), 1, 20),
                c(put(1, 2), 1, 20),
                c(Call::Read(k(1, 0)), 2, 3),
                c(Call::Read(k(0, 2)), 2, 3),
            ],
            k(1, 2),
            [false, false],
        ),
        (
            "an update that missed because of a delete that is lost",
            vec![
                c(put(0, 1), 1, 2),
                c(Call::Delete(vec![0], 1), 3, 0),
                c(Call::Update(0, 9, false), 4, 5),
            ],
            k(1, 0),
            [false, true],
        ),
    ];
    for (what, calls, end, want) in cases {
        let got = [EveryOp, GroupCommit].map(|p| explained(&calls, none, end, p));
        assert_eq!(got, want, "{what}");
        if !got[0] {
            let (c, s, e) = shrink(&calls, none, end, EveryOp);
            assert!(!explained(&c, s, e, EveryOp), "{what}: the shrunk history");
        }
    }
}
