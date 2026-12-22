//! Concurrency stress over persisted stores, in a process of its own: it injects sync delays and
//! failures process-wide. Each writer owns its ids and models them; readers check every view
//! against itself.
//!
//! The short tests run by default. The long ones are ignored:
//! `cargo nextest run -p ultrafine-vec --test concurrency --run-ignored all`
//! (`cargo test -p ultrafine-vec --test concurrency -- --include-ignored`).
//!
//! `AUDIT_MS`: length of one mixed run (default 300; 5000 for a soak). `AUDIT_FSYNC=1`: real syncs.

#[path = "common/threads.rs"]
mod threads;
use threads::has_fold;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use tempfile::TempDir;
use ultrafine_vec::disk::manifest::{delta_dir_name, gen_dir_name, read_manifest};
use ultrafine_vec::{
    Durability, FieldIndexType, FilterExpr, FsyncPolicy, HybridSearchOptions, INLINE, Metric,
    MmrSearchOptions, RecordId, SearchOptions, SparseSearchOptions, SparseVector, StoreManager,
    StoreOptions, StoreView, ThreadBudget, UltrafineError, UpsertRecord, VerifiedStore,
    inject_sync_delay_ms, inject_sync_failure, payload,
};

const DIM: usize = 16;
const WRITERS: u64 = 4;
const PER: u64 = 400;
const CLOCK: u64 = 999;

/// [`threads::within`], one test at a time.
fn within(secs: u64, f: impl FnOnce() + Send + 'static) {
    let _serial = threads::serial();
    if std::env::var_os("AUDIT_FSYNC").is_some() {
        ultrafine_vec::set_fsync_enabled(true);
    }
    threads::within(secs, f);
}

fn run_ms() -> u64 {
    std::env::var("AUDIT_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(300)
}

struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Self {
        Self(s.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }
}

fn vector(seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed + 1);
    (0..DIM)
        .map(|_| r.next(2001) as f32 / 1000.0 - 1.0)
        .collect()
}

fn sparse(seed: u64) -> Option<SparseVector> {
    seed.is_multiple_of(3).then(|| {
        SparseVector::new(vec![(seed % 7) as u32, 20], vec![1 + (seed % 90) as u16, 4]).unwrap()
    })
}

fn key(w: u64, i: u64) -> u64 {
    w * 1000 + i
}

/// `i`: the writer's call number, `s`: the seed of the payload and sparse part.
fn row(k: u64, call: u64, s: u64) -> UpsertRecord {
    let mut p = payload!({"k": k, "i": call, "g": s % 5, "t": format!("t{}", s % 11)});
    if s.is_multiple_of(4) {
        p.insert("expires_at_ms".into(), (1u64 << 50).into());
    }
    UpsertRecord::new(vector(s))
        .with_id(k)
        .with_doc_id(format!("d{}", k / 4))
        .with_payload(p)
        .with_sparse(sparse(s))
}

/// Every invariant one version must satisfy, whatever was written before it.
fn check_view(v: &StoreView, q: u64) {
    let page = v.list_page(None, 1 << 20, None, true).unwrap();
    assert!(page.next.is_none());
    let n = page.records.len();
    assert_eq!(v.len(), n);
    let ids: BTreeSet<RecordId> = page.records.iter().map(|r| r.id).collect();
    assert_eq!(ids.len(), n, "an id is live twice");
    let mut clocks = BTreeMap::new();
    let mut max_call: BTreeMap<u64, u64> = BTreeMap::new();
    for r in &page.records {
        let (k, i) = (
            r.payload["k"].as_u64().unwrap(),
            r.payload["i"].as_u64().unwrap(),
        );
        assert_eq!(r.id, RecordId::from(k), "payload of another record");
        if k % 1000 == CLOCK {
            clocks.insert(k / 1000, i);
        } else {
            let m = max_call.entry(k / 1000).or_default();
            *m = (*m).max(i);
        }
    }
    for (w, m) in max_call {
        if w < 100 {
            assert!(
                clocks.get(&w).is_some_and(|c| *c >= m),
                "torn call of writer {w}"
            );
        }
    }
    let all: Vec<RecordId> = ids.iter().copied().collect();
    let got = v.get_many(&all).unwrap();
    assert_eq!(got.len(), n, "id index misses live records");
    let by_id: BTreeMap<_, _> = page.records.iter().map(|r| (r.id, r)).collect();
    for r in &got {
        assert_eq!(&r, &by_id[&r.id]);
    }
    let vq = vector(q);
    let k = n + 10;
    for f in [
        FilterExpr::eq("g", q % 5),
        FilterExpr::eq("t", format!("t{}", q % 11)),
    ] {
        let want: BTreeSet<RecordId> = page
            .records
            .iter()
            .filter(|r| f.matches(&r.payload))
            .map(|r| r.id)
            .collect();
        let o = SearchOptions::default().with_k(k).with_filter(f.clone());
        let hits = v.search(&vq, &o).unwrap().hits;
        let have: BTreeSet<RecordId> = hits.iter().map(|h| h.id).collect();
        assert_eq!(have, want, "filtered search");
        assert_eq!(v.count(Some(&f)).unwrap(), want.len());
    }
    let o = SearchOptions::default().with_k(20);
    let a = v.search(&vq, &o).unwrap();
    assert_eq!(a.hits.len(), n.min(20));
    let b = v.search(&vq, &o.clone().with_threads(INLINE)).unwrap();
    let c = v.search_batch(&vq, DIM, &o).unwrap().remove(0);
    let d = v.search(&vq, &o.clone().with_allowed_ids(all)).unwrap();
    let key = |r: &ultrafine_vec::StoreSearchResult| {
        r.hits
            .iter()
            .map(|h| (h.id, h.score.to_bits(), h.payload.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(key(&a), key(&b));
    assert_eq!(key(&a), key(&c));
    assert_eq!(key(&a), key(&d));
    let sv = SparseVector::new(vec![20], vec![1]).unwrap();
    let sh = v
        .search_sparse(&sv, &SparseSearchOptions::default().with_k(k))
        .unwrap();
    let rows = page.sparse.unwrap();
    assert_eq!(
        sh.hits.iter().map(|h| h.id).collect::<BTreeSet<_>>(),
        page.records
            .iter()
            .zip(&rows)
            .filter(|(_, s)| s.is_some())
            .map(|(r, _)| r.id)
            .collect(),
        "sparse search"
    );
    let hy = v.search_hybrid(&vq, &sv, &HybridSearchOptions::default().with_k(10));
    assert_eq!(hy.unwrap().hits.len(), n.min(10));
    let mm = v.search_mmr(&vq, &MmrSearchOptions::default().with_k(5).with_fetch_k(30));
    assert_eq!(mm.unwrap().hits.len(), n.min(5));
}

fn fingerprint(v: &StoreView, q: u64) -> String {
    let o = SearchOptions::default().with_k(12);
    format!(
        "{:?} {} {} {:?} {:?} {:?}",
        v.state_hash(None).unwrap(),
        v.len(),
        v.last_seq(),
        v.search(&vector(q), &o).unwrap(),
        v.search(
            &vector(q),
            &o.clone().with_filter(FilterExpr::eq("g", q % 5))
        )
        .unwrap()
        .hits,
        v.get(key(q % WRITERS, q % PER)).unwrap(),
    )
}

fn scrub_clean(s: &VerifiedStore) {
    let mut c = None;
    loop {
        let p = s.scrub(c, 1 << 18).unwrap();
        assert!(p.issues.is_empty(), "{:?}", p.issues);
        c = p.next;
        if c.is_none() {
            return;
        }
    }
}

/// Only what the manifest names, `.lock`, the manifest and an mmap store's empty `exact_i16.bin`.
fn assert_no_leftovers(dir: &Path) {
    let m = read_manifest(dir).unwrap();
    let mut ok: BTreeSet<String> = [".lock", "manifest.json", "exact_i16.bin"]
        .map(String::from)
        .into();
    ok.insert(gen_dir_name(m.main_gen));
    ok.insert(m.wal_file.clone());
    ok.extend(m.chunks.iter().map(|&c| delta_dir_name(c)));
    let left: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| !ok.contains(n))
        .collect();
    assert!(left.is_empty(), "not reclaimed: {left:?}");
}

#[derive(Clone, Copy, Debug)]
struct Cfg {
    mmap: bool,
    durability: Durability,
    fsync: FsyncPolicy,
    pool: usize,
    compact: Option<f64>,
    clear: bool,
    /// Slow syncs, large batches, rare compactions: a disk fold is nearly always running.
    folds: bool,
}

impl Cfg {
    fn options(&self, budget: &ThreadBudget) -> StoreOptions {
        VerifiedStore::options()
            .dim(DIM)
            .mmap(self.mmap)
            .durability(self.durability)
            .fsync_policy(self.fsync)
            .wal_max_ops(300)
            .auto_compact_tombstone_ratio(self.compact)
            .threads(budget.clone())
    }
}

type Model = BTreeMap<u64, (u64, u64, u64)>;

#[derive(Default, Debug)]
struct Counts {
    writes: AtomicUsize,
    maint: AtomicUsize,
    views: AtomicUsize,
    backups: AtomicUsize,
    mains: AtomicUsize,
}

fn writer(
    s: &VerifiedStore,
    w: u64,
    cfg: Cfg,
    stop: &AtomicBool,
    acked: &AtomicU64,
    c: &Counts,
) -> Model {
    let mut r = Rng::new(w * 77 + 5);
    let mut m: Model = BTreeMap::new();
    let mut call = 0;
    while !stop.load(SeqCst) {
        call += 1;
        c.writes.fetch_add(1, SeqCst);
        let k = key(w, r.next(PER));
        let seed = r.next(1 << 30);
        match r.next(20) {
            0..=8 => {
                let n = if cfg.folds {
                    250
                } else {
                    [1, 3, 16, 64][r.next(4) as usize]
                };
                let mut recs = vec![row(key(w, CLOCK), call, 1)];
                m.insert(key(w, CLOCK), (call, 1, 1));
                let start = r.next(PER);
                for j in 0..n {
                    let k = key(w, (start + j) % PER);
                    recs.push(row(k, call, seed + j));
                    m.insert(k, (call, seed + j, seed + j));
                }
                s.upsert(recs).unwrap();
                acked.store(call, SeqCst);
            }
            9..=11 => {
                let hit = s.update_vector(k, &vector(seed)).unwrap();
                if !cfg.clear {
                    assert_eq!(hit, m.contains_key(&k));
                }
                if let Some(e) = m.get_mut(&k) {
                    e.1 = seed;
                }
            }
            12..=14 => {
                if let Some(e) = m.get(&k).copied() {
                    // The payload of the call that wrote it, with another group.
                    let p = row(k, e.0, seed).payload;
                    let hit = s.update_payload(k, p).unwrap();
                    assert!(hit || cfg.clear);
                    m.insert(k, (e.0, e.1, seed));
                }
            }
            15..=17 => {
                let ks: Vec<u64> = (0..r.next(12)).map(|j| key(w, (k + j) % PER)).collect();
                let want = ks.iter().filter(|k| m.remove(k).is_some()).count();
                let ids: Vec<RecordId> = ks.iter().map(|&k| k.into()).collect();
                let n = s.delete(&ids).unwrap();
                assert!(n == want || cfg.clear, "deleted {n} of {want}");
            }
            18 => {
                let d = k / 4;
                for j in 0..4 {
                    m.remove(&(d * 4 + j));
                }
                let recs = vec![row(key(w, CLOCK), call, 1), row(d * 4, call, seed)];
                // The clock's document is replaced too, by itself.
                let docs = [format!("d{d}"), format!("d{}", key(w, CLOCK) / 4)];
                m.insert(key(w, CLOCK), (call, 1, 1));
                m.insert(d * 4, (call, seed, seed));
                s.replace_documents(&docs, recs).unwrap();
                acked.store(call, SeqCst);
            }
            _ if cfg.clear && r.next(8) == 0 => s.clear().unwrap(),
            _ => {
                let got = s.get(k).unwrap();
                if !cfg.clear {
                    let want = m.get(&k).map(|e| row(k, e.0, e.2).payload);
                    assert_eq!(got.map(|g| g.payload), want, "read your writes");
                }
            }
        }
    }
    m
}

fn mixed(cfg: Cfg) {
    let budget = ThreadBudget::new(NonZeroUsize::new(cfg.pool)).unwrap();
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let s = Arc::new(cfg.options(&budget).open_or_create(&dir).unwrap());
    // A Main past DELTA_MIN, of records no writer touches.
    s.upsert((0..1100).map(|i| row(200_000 + i, 0, i)).collect())
        .unwrap();
    s.checkpoint().unwrap();
    if cfg.folds {
        inject_sync_delay_ms(1);
    }
    let stop = AtomicBool::new(false);
    let counts = Counts::default();
    let acked: Vec<AtomicU64> = (0..WRITERS).map(|_| AtomicU64::new(0)).collect();
    let (stop, acked, counts) = (&stop, &acked, &counts);
    let model = std::thread::scope(|sc| {
        let ws: Vec<_> = (0..WRITERS)
            .map(|w| {
                let s = &s;
                sc.spawn(move || {
                    let _stop = StopOnPanic(stop);
                    writer(s, w, cfg, stop, &acked[w as usize], counts)
                })
            })
            .collect();
        let watch = sc.spawn(|| watch_folds(&dir, stop));
        for t in 0..2u64 {
            let (s, dir, tmp) = (&s, &dir, tmp.path());
            sc.spawn(move || {
                let _stop = StopOnPanic(stop);
                let mut r = Rng::new(900 + t);
                let mut n = 0;
                let mut main = 0;
                while !stop.load(SeqCst) {
                    n += 1;
                    counts.maint.fetch_add(1, SeqCst);
                    if cfg.folds {
                        std::thread::sleep(Duration::from_millis(15));
                    }
                    match r.next(16) {
                        0 if cfg.folds && r.next(4) > 0 => {}
                        0 => s.compact().unwrap(),
                        1..=3 => s.checkpoint().unwrap(),
                        4 | 5 if cfg.durability == Durability::Wal => {
                            let before: Vec<u64> = acked.iter().map(|a| a.load(SeqCst)).collect();
                            let to = tmp.join(format!("b{t}_{n}"));
                            let seq = s.backup(&to).unwrap();
                            assert_no_leftovers(&to);
                            let b = VerifiedStore::options().load(&to).unwrap();
                            assert_eq!(b.last_seq(), seq);
                            let v = b.view().unwrap();
                            check_view(&v, n);
                            if !cfg.clear {
                                for (w, &a) in before.iter().enumerate().filter(|(_, a)| **a > 0) {
                                    let c = v.get(key(w as u64, CLOCK)).unwrap().unwrap();
                                    assert!(
                                        c.payload["i"].as_u64().unwrap() >= a,
                                        "backup lost an acked write"
                                    );
                                }
                            }
                            drop((v, b));
                            fs::remove_dir_all(&to).unwrap();
                            counts.backups.fetch_add(1, SeqCst);
                        }
                        6 => scrub_clean(s),
                        7 => {
                            let rep = s.verify().unwrap();
                            assert!(rep.is_ok(), "{rep:#?}");
                        }
                        8 => s
                            .create_payload_index("g", FieldIndexType::Integer)
                            .unwrap(),
                        9 => drop(s.drop_payload_index("g").unwrap()),
                        10 => {
                            s.create_payload_index("t", FieldIndexType::Keyword)
                                .unwrap();
                            match s.cluster_by(Some("t")) {
                                Ok(()) | Err(UltrafineError::InvalidParameter(_)) => {}
                                Err(e) => panic!("{e}"),
                            }
                            s.cluster_by(None).unwrap();
                        }
                        11 => drop(s.drop_payload_index("t").unwrap()),
                        12 => {
                            let to = tmp.join(format!("snap{t}"));
                            s.snapshot(&to).unwrap();
                            let b = VerifiedStore::options().load(&to).unwrap();
                            check_view(&b.view().unwrap(), n);
                        }
                        13 => s
                            .set_metadata([("n".to_string(), n.to_string())].into())
                            .unwrap(),
                        14 => s.flush().unwrap(),
                        _ => {
                            let st = s.stats();
                            assert_eq!(st.maintenance_error, None);
                            let m = read_manifest(dir).map_or(main, |m| m.main_gen);
                            if m != main {
                                main = m;
                                counts.mains.fetch_add(1, SeqCst);
                            }
                        }
                    }
                }
            });
        }
        for t in 0..3u64 {
            let s = &s;
            sc.spawn(move || {
                let _stop = StopOnPanic(stop);
                let mut r = Rng::new(500 + t);
                let mut held: VecDeque<(StoreView, u64, String)> = VecDeque::new();
                while !stop.load(SeqCst) {
                    let q = r.next(1 << 20);
                    let v = s.view().unwrap();
                    check_view(&v, q);
                    let f = fingerprint(&v, q);
                    held.push_back((v, q, f));
                    if held.len() > 6 {
                        let i = r.next(6) as usize;
                        let (v, q, f) = held.remove(i).unwrap();
                        assert_eq!(fingerprint(&v, q), f, "a pinned view changed");
                    }
                    let _ = s
                        .search(
                            &vector(q),
                            &SearchOptions::default().with_filter(FilterExpr::eq("g", q % 5)),
                        )
                        .unwrap();
                    counts.views.fetch_add(1, SeqCst);
                }
                for (v, q, f) in &held {
                    assert_eq!(&fingerprint(v, *q), f, "a pinned view changed");
                    check_view(v, *q);
                }
            });
        }
        let end = Instant::now() + Duration::from_millis(run_ms());
        while Instant::now() < end && !stop.load(SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        stop.store(true, SeqCst);
        eprintln!("disk folds seen: {}", watch.join().unwrap());
        ws.into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect::<Model>()
    });
    inject_sync_delay_ms(0);
    if cfg.durability == Durability::Manual {
        s.checkpoint().unwrap();
    }
    eprintln!("{cfg:?} {counts:?} gen {}", s.gen_id());
    check_view(&s.view().unwrap(), 3);
    let rep = s.verify().unwrap();
    assert!(rep.is_ok(), "{rep:#?}");
    scrub_clean(&s);
    let hash = s.state_hash(Some(0)).unwrap();
    let pinned = s.view().unwrap();
    let print = fingerprint(&pinned, 9);
    s.close().unwrap();
    assert_eq!(s.state_hash(Some(0)).unwrap(), hash);
    drop(s);
    assert_no_leftovers(&dir);
    for mmap in [true, false] {
        let re = Cfg { mmap, ..cfg }.options(&budget).load(&dir).unwrap();
        assert_eq!(re.state_hash(Some(0)).unwrap(), hash, "reopen, mmap {mmap}");
        check_view(&re.view().unwrap(), 4);
        if !cfg.clear {
            for (&k, &(i, v, p)) in &model {
                let mut want = row(k, i, p);
                want.vector = vector(v);
                let got = re.get(k).unwrap().unwrap_or_else(|| panic!("{k} lost"));
                assert_eq!(got.payload, want.payload);
            }
            assert_eq!(re.len(), model.len() + 1100);
        }
        re.compact().unwrap();
        assert_eq!(re.state_hash(Some(0)).unwrap(), hash);
        assert_eq!(
            fingerprint(&pinned, 9),
            print,
            "view after reopen + compact"
        );
    }
}

/// Count the disk folds seen in `dir` until `stop`.
fn watch_folds(dir: &Path, stop: &AtomicBool) -> usize {
    let mut seen = BTreeSet::new();
    while !stop.load(SeqCst) {
        for e in fs::read_dir(dir).into_iter().flatten().flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n.starts_with(".fold_") {
                seen.insert(n);
            }
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    seen.len()
}

struct StopOnPanic<'a>(&'a AtomicBool);
impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, SeqCst);
        }
    }
}

const BASE: Cfg = Cfg {
    mmap: true,
    durability: Durability::Wal,
    fsync: FsyncPolicy::EveryOp,
    pool: 4,
    compact: None,
    clear: false,
    folds: false,
};

#[test]
fn mixed_every_op_mmap() {
    within(60, || mixed(BASE));
}

#[test]
fn mixed_group_commit_auto_compact() {
    within(60, || {
        mixed(Cfg {
            fsync: FsyncPolicy::GroupCommit,
            compact: Some(0.4),
            ..BASE
        });
    });
}

#[test]
fn mixed_batched_in_ram_inline() {
    within(60, || {
        mixed(Cfg {
            mmap: false,
            fsync: FsyncPolicy::Batched {
                max_ops: 40,
                max_ms: Some(5),
            },
            pool: 1,
            ..BASE
        });
    });
}

#[test]
fn mixed_manual() {
    within(60, || {
        mixed(Cfg {
            durability: Durability::Manual,
            ..BASE
        })
    });
}

#[test]
#[ignore = "long stress"]
fn mixed_with_clear() {
    within(60, || {
        mixed(Cfg {
            clear: true,
            compact: Some(0.5),
            ..BASE
        });
        mixed(Cfg {
            clear: true,
            mmap: false,
            fsync: FsyncPolicy::GroupCommit,
            ..BASE
        });
    });
}

#[test]
#[ignore = "long stress"]
fn mixed_fold_heavy() {
    within(110, || {
        for mmap in [true, false] {
            for fsync in [FsyncPolicy::EveryOp, FsyncPolicy::GroupCommit] {
                mixed(Cfg {
                    folds: true,
                    mmap,
                    fsync,
                    ..BASE
                });
            }
        }
        mixed(Cfg {
            folds: true,
            clear: true,
            compact: Some(0.7),
            ..BASE
        });
    });
}

/// `close()` while writers, folds, maintenance and searches run, and an immediate reopen.
#[test]
#[ignore = "long stress"]
fn close_races_everything() {
    within(60, || {
        let end = Instant::now() + Duration::from_millis(4 * run_ms());
        let mut round = 0u64;
        let mut folding = 0;
        let mut slowest = Duration::ZERO;
        while Instant::now() < end {
            round += 1;
            let tmp = TempDir::new().unwrap();
            let fsync = [
                FsyncPolicy::EveryOp,
                FsyncPolicy::GroupCommit,
                FsyncPolicy::None,
            ][round as usize % 3];
            let o = || {
                VerifiedStore::options()
                    .dim(DIM)
                    .wal_max_ops(100)
                    .fsync_policy(fsync)
                    .mmap(round.is_multiple_of(2))
            };
            let s = o().open_or_create(tmp.path().join("s")).unwrap();
            s.upsert((0..1100).map(|i| row(i, 0, i)).collect()).unwrap();
            s.checkpoint().unwrap();
            let acked: Mutex<BTreeSet<u64>> = Mutex::default();
            let closed = |e: &UltrafineError| matches!(e, UltrafineError::StoreClosed { .. });
            let start = Barrier::new(8);
            std::thread::scope(|sc| {
                let (s, acked, start) = (&s, &acked, &start);
                for w in 0..3u64 {
                    sc.spawn(move || {
                        start.wait();
                        for n in 0.. {
                            let ks: Vec<u64> =
                                (0..40).map(|j| 10_000 * (w + 1) + n * 40 + j).collect();
                            match s.upsert(ks.iter().map(|&k| row(k, n, k)).collect()) {
                                Ok(_) => acked.lock().unwrap().extend(ks),
                                Err(e) if closed(&e) => break,
                                Err(e) => panic!("{e}"),
                            }
                        }
                    });
                }
                sc.spawn(move || {
                    start.wait();
                    loop {
                        match s.checkpoint() {
                            Ok(()) => std::thread::sleep(Duration::from_millis(1)),
                            Err(e) if closed(&e) => break,
                            Err(e) => panic!("checkpoint: {e}"),
                        }
                    }
                });
                let to = tmp.path().to_path_buf();
                sc.spawn(move || {
                    start.wait();
                    for n in 0.. {
                        match s.backup(to.join(format!("b{n}"))) {
                            Ok(_) => std::thread::sleep(Duration::from_millis(5)),
                            Err(e) if closed(&e) => break,
                            Err(e) => panic!("backup: {e}"),
                        }
                    }
                });
                for _ in 0..2 {
                    sc.spawn(move || {
                        start.wait();
                        while !s.is_closed() {
                            let v = s.view().unwrap();
                            let h = v.state_hash(None).unwrap();
                            s.search(&vector(3), &SearchOptions::default()).unwrap();
                            assert_eq!(v.state_hash(None).unwrap(), h);
                        }
                    });
                }
                start.wait();
                let t0 = Instant::now();
                while !has_fold(&tmp.path().join("s")) && t0.elapsed() < Duration::from_millis(400)
                {
                    std::hint::spin_loop();
                }
                std::thread::sleep(Duration::from_micros(round * 370 % 3000));
                folding += usize::from(has_fold(&tmp.path().join("s")));
                let t0 = Instant::now();
                s.close().unwrap();
                slowest = slowest.max(t0.elapsed());
                assert!(!has_fold(&tmp.path().join("s")), "close() left a fold");
                // The lock is free although calls of the closed handle still run.
                let re = o().load(tmp.path().join("s")).unwrap();
                assert_eq!(
                    re.state_hash(Some(0)).unwrap(),
                    s.state_hash(Some(0)).unwrap()
                );
                re.compact().unwrap();
                re.upsert(vec![row(5, 1, 1)]).unwrap();
                re.checkpoint().unwrap();
                assert!(re.verify().unwrap().is_ok());
                for &k in acked.lock().unwrap().iter() {
                    assert!(re.get(k).unwrap().is_some(), "acked {k} lost");
                }
            });
        }
        eprintln!("close rounds {round}, with a fold running {folding}, slowest close {slowest:?}");
    });
}

#[test]
#[ignore = "long stress"]
fn racing_creates_have_one_winner() {
    within(60, || {
        for round in 0..150 {
            let tmp = TempDir::new().unwrap();
            let dir = tmp.path().join("a/b");
            let start = Barrier::new(8);
            let won = Mutex::new(Vec::new());
            std::thread::scope(|sc| {
                for t in 0..8 {
                    let (dir, start, won) = (&dir, &start, &won);
                    sc.spawn(move || {
                        start.wait();
                        let o = VerifiedStore::options().dim(DIM);
                        let r = if t % 2 == 0 {
                            o.create(dir)
                        } else {
                            o.open_or_create(dir)
                        };
                        match r {
                            Ok(s) => won.lock().unwrap().push(s),
                            Err(UltrafineError::StoreLocked { .. }) => {}
                            Err(e) => panic!("round {round}: {e}"),
                        }
                    });
                }
            });
            assert_eq!(won.lock().unwrap().len(), 1);
        }
    });
}

#[test]
fn racing_backups_have_one_winner() {
    within(60, || {
        let tmp = TempDir::new().unwrap();
        let stores: Vec<_> = (0..3u64)
            .map(|i| {
                let s = VerifiedStore::options()
                    .dim(DIM)
                    .open_or_create(tmp.path().join(format!("s{i}")))
                    .unwrap();
                s.upsert((0..50 + i).map(|k| row(k, 0, k)).collect())
                    .unwrap();
                s
            })
            .collect();
        for round in 0..150 {
            let dest = tmp.path().join(format!("d{round}"));
            let start = Barrier::new(3);
            let won = AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for s in &stores {
                    let (dest, start, won) = (&dest, &start, &won);
                    sc.spawn(move || {
                        start.wait();
                        match s.backup(dest) {
                            Ok(_) => drop(won.fetch_add(s.len(), SeqCst)),
                            Err(
                                UltrafineError::StoreLocked { .. }
                                | UltrafineError::InvalidParameter(_),
                            ) => {}
                            Err(e) => panic!("{e}"),
                        }
                    });
                }
            });
            let b = VerifiedStore::options().load(&dest).unwrap();
            assert_eq!(b.len(), won.load(SeqCst), "two winners or a mixed copy");
            assert!(b.verify().unwrap().is_ok());
        }
    });
}

/// Create, use, reset, delete and list collections of one manager from many threads.
#[test]
#[ignore = "long stress"]
fn manager_races() {
    within(60, || {
        let tmp = TempDir::new().unwrap();
        let opts = || {
            VerifiedStore::options()
                .wal_max_ops(200)
                .threads(ThreadBudget::new(NonZeroUsize::new(4)).unwrap())
        };
        let m = StoreManager::open(Some(tmp.path().to_path_buf()), opts()).unwrap();
        let end = Instant::now() + Duration::from_millis(2 * run_ms());
        let n = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for t in 0..8u64 {
                let (m, n) = (&m, &n);
                sc.spawn(move || {
                    let mut r = Rng::new(t + 40);
                    while Instant::now() < end {
                        n.fetch_add(1, SeqCst);
                        let name = format!("c{}", r.next(3));
                        let gone = |e: &UltrafineError| {
                            matches!(
                                e,
                                UltrafineError::StoreClosed { .. }
                                    | UltrafineError::CollectionError(_)
                            )
                        };
                        let res = match r.next(8) {
                            0 => m.delete_collection(&name),
                            1 => m.reset_collection(&name).map(drop),
                            2 => m.collection_info(&name).map(drop),
                            3 => {
                                let _ = m.list_collections();
                                Ok(())
                            }
                            _ => m
                                .create_collection(&name, Some(DIM), Metric::Cosine)
                                .and_then(|s| {
                                    let v = s.view()?;
                                    let h = v.state_hash(None)?;
                                    s.upsert(
                                        (0..60).map(|i| row(i + r.next(500), 0, i)).collect(),
                                    )?;
                                    s.search(&vector(1), &SearchOptions::default())?;
                                    assert_eq!(v.state_hash(None)?, h);
                                    Ok(())
                                }),
                        };
                        match res {
                            Ok(()) => {}
                            Err(e) if gone(&e) => {}
                            Err(e) => panic!("{name}: {e}"),
                        }
                    }
                });
            }
        });
        eprintln!("manager calls {}", n.load(SeqCst));
        let names = m.list_collections();
        drop(m);
        let on_disk: Vec<String> = {
            let mut v: Vec<_> = fs::read_dir(tmp.path())
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            v.sort();
            v
        };
        assert_eq!(on_disk, names);
        let re = StoreManager::open(Some(tmp.path().to_path_buf()), opts()).unwrap();
        assert_eq!(re.list_collections(), names);
    });
}

/// Every kind of call from tasks of the pool the store itself scans on.
#[test]
#[ignore = "long stress"]
fn every_call_from_rayon_tasks() {
    within(60, || {
        for round in 0..6u64 {
            let own = ThreadBudget::new(NonZeroUsize::new(3)).unwrap();
            let budget = [ThreadBudget::Global, own][round as usize % 2].clone();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            let tmp = TempDir::new().unwrap();
            let m = StoreManager::open(
                Some(tmp.path().join("m")),
                VerifiedStore::options()
                    .threads(budget.clone())
                    .wal_max_ops(1500),
            )
            .unwrap();
            let s = VerifiedStore::options()
                .dim(DIM)
                .threads(budget)
                .wal_max_ops(1500)
                .fsync_policy(
                    [FsyncPolicy::EveryOp, FsyncPolicy::GroupCommit][round as usize / 2 % 2],
                )
                .open_or_create(tmp.path().join("s"))
                .unwrap();
            // Past SCAN_PAR_MIN_DOCS, so that searches fan out.
            s.upsert((0..12_000).map(|i| row(i, 0, i)).collect())
                .unwrap();
            pool.install(|| {
                (0..96usize).into_par_iter().with_max_len(1).for_each(|t| {
                    let t = t as u64;
                    let f = SearchOptions::default().with_filter(FilterExpr::eq("g", t % 5));
                    match t % 12 {
                        0 => s.compact().unwrap(),
                        1 => s.checkpoint().unwrap(),
                        2 if t == 74 => s.clear().unwrap(),
                        2 | 3 => drop(
                            s.upsert((0..3000).map(|i| row(t * 3000 + i, 0, i)).collect())
                                .unwrap(),
                        ),
                        4 => drop(s.search(&vector(t), &f).unwrap()),
                        5 => {
                            let q: Vec<f32> = (0..16).flat_map(vector).collect();
                            let fs: Vec<_> = (0..16u64)
                                .map(|i| Some(FilterExpr::eq("g", i % 5)))
                                .collect();
                            s.search_batch_filters(&q, DIM, &fs, &SearchOptions::default())
                                .unwrap();
                            s.search_batch(&q, DIM, &SearchOptions::default()).unwrap();
                        }
                        6 => s
                            .create_payload_index("g", FieldIndexType::Integer)
                            .unwrap(),
                        7 => drop(s.drop_payload_index("g").unwrap()),
                        8 => drop(s.backup(tmp.path().join(format!("b{t}"))).unwrap()),
                        9 => {
                            let v = s.view().unwrap();
                            let h = v.state_hash(None).unwrap();
                            v.search(&vector(t), &f).unwrap();
                            assert_eq!(v.state_hash(None).unwrap(), h);
                        }
                        10 => {
                            let c = m.create_collection("c", Some(DIM), Metric::Cosine).unwrap();
                            match c.upsert((0..3000).map(|i| row(i, 0, i)).collect()) {
                                Ok(_) | Err(UltrafineError::StoreClosed { .. }) => {}
                                Err(e) => panic!("{e}"),
                            }
                            let _ = c.search(&vector(t), &f).unwrap();
                        }
                        _ => {
                            let _ = m.delete_collection("c");
                            s.delete(&[RecordId::from(t)]).unwrap();
                        }
                    }
                });
            });
            assert!(s.verify().unwrap().is_ok());
            let h = s.state_hash(Some(0)).unwrap();
            s.close().unwrap();
            let re = VerifiedStore::options().load(tmp.path().join("s")).unwrap();
            assert_eq!(re.state_hash(Some(0)).unwrap(), h);
        }
    });
}

/// One barrier fails at a random point under concurrent writers: acked calls survive a reopen, no
/// call is half there, and once a call saw the poison every later one does.
/// Process-global injection: run this test in a process of its own.
#[test]
#[ignore = "long stress"]
fn injected_failures_keep_acked_writes() {
    within(60, || {
        let policies = [
            FsyncPolicy::EveryOp,
            FsyncPolicy::GroupCommit,
            FsyncPolicy::Batched {
                max_ops: 5,
                max_ms: None,
            },
        ];
        let (mut poisoned, mut harmless) = (0, 0);
        let rounds = if std::env::var_os("AUDIT_FSYNC").is_some() {
            24
        } else {
            150
        };
        let t0 = Instant::now();
        for round in 0..rounds {
            let tmp = TempDir::new().unwrap();
            let o = || {
                VerifiedStore::options()
                    .dim(DIM)
                    .wal_max_ops(40)
                    .fsync_policy(policies[round as usize % 3])
            };
            let s = o().open_or_create(tmp.path()).unwrap();
            s.upsert((0..1100).map(|i| row(200_000 + i, 0, i)).collect())
                .unwrap();
            s.checkpoint().unwrap();
            let view = s.view().unwrap();
            inject_sync_failure(Some(round * 13 % 97));
            let acked: Mutex<Vec<u64>> = Mutex::default();
            std::thread::scope(|sc| {
                for w in 0..4u64 {
                    let (s, acked) = (&s, &acked);
                    sc.spawn(move || {
                        for n in 0..40u64 {
                            let b = w * 10_000 + n * 3;
                            match s.upsert((b..b + 3).map(|k| row(k, n, k)).collect()) {
                                Ok(_) => acked.lock().unwrap().push(b),
                                Err(
                                    UltrafineError::StorePoisoned { .. } | UltrafineError::Io(_),
                                ) => {
                                    assert!(matches!(
                                        s.delete(&[RecordId::from(1u64)]),
                                        Err(UltrafineError::StorePoisoned { .. })
                                    ));
                                    assert!(matches!(
                                        s.get(b),
                                        Err(UltrafineError::StorePoisoned { .. })
                                    ));
                                    assert!(matches!(
                                        s.checkpoint(),
                                        Err(UltrafineError::StorePoisoned { .. })
                                    ));
                                    break;
                                }
                                Err(e) => panic!("{e}"),
                            }
                        }
                    });
                }
            });
            inject_sync_failure(None);
            if s.get(1u64).is_err() {
                poisoned += 1;
                assert!(matches!(
                    view.get(200_000u64),
                    Err(UltrafineError::StorePoisoned { .. })
                ));
            } else {
                harmless += 1;
            }
            let _ = s.close();
            let re = o().load(tmp.path()).unwrap();
            assert!(re.verify().unwrap().is_ok());
            for b in acked.into_inner().unwrap() {
                assert_eq!(
                    re.get_many(&[b.into(), (b + 1).into(), (b + 2).into()])
                        .unwrap()
                        .len(),
                    3,
                    "acked call lost, round {round}"
                );
            }
            for w in 0..4u64 {
                for n in 0..40 {
                    let b = w * 10_000 + n * 3;
                    let c = re
                        .get_many(&[b.into(), (b + 1).into(), (b + 2).into()])
                        .unwrap()
                        .len();
                    assert!(c == 0 || c == 3, "half a call survived");
                }
            }
        }
        eprintln!(
            "poisoned {poisoned} harmless {harmless} in {:?}",
            t0.elapsed()
        );
        assert!(poisoned > rounds / 15);
    });
}

/// Deleted store files this process still maps, from `lsof`.
#[cfg(target_os = "macos")]
fn mapped_deleted(dir: &Path) -> Vec<String> {
    let out = std::process::Command::new("lsof")
        .args([
            "-w",
            "-n",
            "-P",
            "-Fn",
            "-p",
            &std::process::id().to_string(),
        ])
        .output()
        .unwrap();
    let base = fs::canonicalize(dir).unwrap();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.strip_prefix('n'))
        .filter(|p| p.starts_with(base.to_str().unwrap()) && !Path::new(p).exists())
        .map(String::from)
        .collect()
}

/// Views held across folds, compactions, a clear and a close keep their files; dropping them
/// releases every mapping of a deleted file.
#[cfg(target_os = "macos")]
#[test]
#[ignore = "long stress"]
fn dropped_views_release_their_files() {
    within(60, || {
        let tmp = TempDir::new().unwrap();
        let s = VerifiedStore::options()
            .dim(DIM)
            .open_or_create(tmp.path())
            .unwrap();
        s.upsert((0..1100).map(|i| row(i, 0, i)).collect()).unwrap();
        s.checkpoint().unwrap();
        let mut held = Vec::new();
        let mut mains = BTreeSet::new();
        for n in 0..8u64 {
            let v = s.view().unwrap();
            let f = fingerprint(&v, n);
            held.push((v, n, f));
            std::thread::scope(|sc| {
                for w in 0..3u64 {
                    let s = &s;
                    sc.spawn(move || {
                        s.upsert(
                            (0..1500)
                                .map(|i| row(10_000 * (1 + w) + n * 1500 + i, 0, i))
                                .collect(),
                        )
                        .unwrap();
                        s.checkpoint().unwrap();
                    });
                }
            });
            mains.insert(read_manifest(tmp.path()).unwrap().main_gen);
            match n {
                3 => s.compact().unwrap(),
                5 => s.clear().unwrap(),
                _ => {}
            }
        }
        s.checkpoint().unwrap();
        assert!(mains.len() > 3, "{mains:?}");
        let pinned = mapped_deleted(tmp.path());
        assert!(!pinned.is_empty(), "the probe sees no pinned files");
        s.close().unwrap();
        for (v, q, f) in &held {
            assert_eq!(&fingerprint(v, *q), f);
        }
        drop(held);
        let left = mapped_deleted(tmp.path());
        eprintln!("pinned {} -> {}, mains {mains:?}", pinned.len(), left.len());
        assert!(left.is_empty(), "{left:?}");
        assert_no_leftovers(tmp.path());
    });
}

/// `open_or_create` of a collection's directory while the manager deletes it.
#[test]
#[ignore = "long stress"]
fn open_or_create_during_delete_collection() {
    within(60, || {
        let end = Instant::now() + Duration::from_secs(15);
        let (mut rounds, mut bad) = (0, Vec::new());
        while Instant::now() < end {
            rounds += 1;
            let tmp = TempDir::new().unwrap();
            let m = StoreManager::open(Some(tmp.path().to_path_buf()), VerifiedStore::options())
                .unwrap();
            m.create_collection("c", Some(DIM), Metric::Cosine).unwrap();
            let dir = tmp.path().join("c");
            std::thread::scope(|sc| {
                let o: Vec<_> = (0..3)
                    .map(|_| sc.spawn(|| VerifiedStore::options().dim(DIM).open_or_create(&dir)))
                    .collect();
                let d = m.delete_collection("c");
                let opened: Vec<_> = o.into_iter().map(|h| h.join().unwrap()).collect();
                for r in opened
                    .iter()
                    .filter_map(|r| r.as_ref().err())
                    .chain(d.as_ref().err())
                {
                    if !matches!(r, UltrafineError::StoreLocked { .. }) {
                        bad.push(r.to_string());
                    }
                }
                let live: Vec<_> = opened.into_iter().flatten().collect();
                assert!(live.len() <= 1, "two writers");
                if let Some(s) = live.first() {
                    s.upsert((0..2).map(|i| row(i, 0, i)).collect()).unwrap();
                    assert!(s.verify().unwrap().is_ok());
                    assert!(dir.join("manifest.json").exists());
                }
            });
        }
        eprintln!(
            "{rounds} rounds, {} unexpected errors: {:?}",
            bad.len(),
            bad.first()
        );
        // The directory went between `create_dir` and the lock. macOS may also report `EINVAL`
        // for a file created in a directory that is being removed.
        let transient = ["os error 2)", "os error 17)", "os error 22)"];
        assert!(
            bad.iter().all(|e| transient.iter().any(|t| e.contains(t))),
            "{bad:?}"
        );
    });
}

/// `open_readonly` while the collection is reset never opens beside the new store's writer.
#[test]
#[ignore = "long stress"]
fn readonly_open_beside_a_live_writer_after_reset() {
    within(60, || {
        let end = Instant::now() + Duration::from_secs(20);
        let mut rounds = 0u64;
        let mut both = 0;
        while Instant::now() < end {
            rounds += 1;
            let tmp = TempDir::new().unwrap();
            let m = StoreManager::open(Some(tmp.path().to_path_buf()), VerifiedStore::options())
                .unwrap();
            m.create_collection("c", Some(DIM), Metric::Cosine)
                .unwrap()
                .upsert((0..5).map(|i| row(i, 0, i)).collect())
                .unwrap();
            let dir = tmp.path().join("c");
            std::thread::scope(|sc| {
                let r: Vec<_> = (0..16)
                    .map(|_| sc.spawn(|| VerifiedStore::options().open_readonly(&dir)))
                    .collect();
                std::thread::sleep(Duration::from_micros(rounds * 41 % 900));
                let w = m.reset_collection("c");
                for r in r {
                    if let (Ok(w), Ok(r)) = (&w, r.join().unwrap()) {
                        // `w` is open for writing: `r` must have been refused.
                        both += 1;
                        w.upsert((0..3).map(|i| row(i, 0, i)).collect()).unwrap();
                        w.compact().unwrap();
                        if both < 4 {
                            eprintln!(
                                "reader has {} rows, writer {}; reader.backup: {:?}",
                                r.len(),
                                w.len(),
                                r.backup(tmp.path().join("bk"))
                            );
                        }
                    }
                }
            });
        }
        eprintln!("{rounds} rounds, {both} readers beside a writer");
        assert_eq!(
            both, 0,
            "round {rounds}: a reader and a writer both hold the store"
        );
    });
}
