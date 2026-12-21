//! Delta-chunk checkpoints on a store whose Main is past `DELTA_MIN` slots: every checkpoint
//! writes only the changes since the last one; chunks merge, fold into a new Main, and every
//! reopen (mmap or not), backup and point-in-time open sees the state a sequential model says.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, ManualClock, Metric, SearchOptions, SparseVector, StoreConfig,
    UltrafineError, UpsertRecord, VerifiedStore,
};

const DIM: usize = 8;
const BASE: usize = 1500;

fn vector(seed: u64) -> Vec<f32> {
    (0..DIM as u64)
        .map(|d| (((seed * 131 + d * 17) % 41) as f32) - 20.0)
        .collect()
}

fn rec(id: &str, seed: u64, payload: Value) -> UpsertRecord {
    UpsertRecord {
        id: Some(id.to_string()),
        doc_id: Some(format!("d{}", seed % 7)),
        vector: vector(seed),
        payload,
        sparse: seed.is_multiple_of(3).then(|| {
            SparseVector::new(vec![seed as u32 % 50, 77], vec![1 + seed as u16 % 9, 2]).unwrap()
        }),
    }
}

fn open(dir: &Path, mmap: bool) -> VerifiedStore {
    let cfg = StoreConfig::default().with_wal_max_ops(37);
    let s = VerifiedStore::options()
        .name("c")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(mmap)
        .config(cfg)
        .open_or_create(dir)
        .unwrap();
    s.set_clock(Arc::new(ManualClock::new(1_000)));
    s
}

fn dirs(dir: &Path, prefix: &str) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with(prefix))
        .collect();
    v.sort();
    v
}

fn dir_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().metadata().unwrap().len())
        .sum()
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

fn tag_count(store: &VerifiedStore, tag: &str) -> usize {
    let opts = SearchOptions {
        k: 10_000,
        filter: Some(FilterExpr::Eq {
            key: "tag".into(),
            value: json!(tag),
        }),
        ..SearchOptions::default()
    };
    store.search(&vector(1), &opts).unwrap().hits.len()
}

fn check_model(store: &VerifiedStore, model: &BTreeMap<String, Value>) {
    assert_eq!(store.info().count, model.len());
    for (id, p) in model {
        assert_eq!(
            store.get(id).unwrap().map(|r| r.payload).as_ref(),
            Some(p),
            "{id}"
        );
    }
    for t in ["t0", "t1", "t2"] {
        let want = model.values().filter(|p| p["tag"] == json!(t)).count();
        assert_eq!(tag_count(store, t), want, "tag {t}");
    }
}

/// Writes, overwrites, payload updates (some with an expiry), deletes and sparse rows across
/// many small checkpoints. Chunks appear, merge and fold into a new Main; each reopen matches.
#[test]
fn chunks_merge_fold_and_reopen_to_the_model() {
    for mmap in [false, true] {
        let tmp = TempDir::new().unwrap();
        let store = open(tmp.path(), mmap);
        store
            .create_payload_index("tag", FieldIndexType::Keyword)
            .unwrap();
        let mut model = BTreeMap::new();
        let base: Vec<UpsertRecord> = (0..BASE)
            .map(|i| {
                let p = json!({ "i": i, "tag": format!("t{}", i % 3) });
                model.insert(format!("k{i}"), p.clone());
                rec(&format!("k{i}"), i as u64, p)
            })
            .collect();
        store.upsert(base).unwrap();
        store.checkpoint().unwrap();
        let main0 = dirs(tmp.path(), "gen_");
        assert_eq!(main0.len(), 1);
        let main_bytes = dir_bytes(&tmp.path().join(&main0[0]));

        let mut rng = Lcg(7);
        let mut next_id = BASE;
        let (mut max_chunks, mut merged, mut mains) = (0usize, false, vec![main0[0].clone()]);
        let mut snap_at = None;
        for step in 0..2500u64 {
            let ids: Vec<String> = model.keys().cloned().collect();
            let pick = |r: &mut Lcg| ids[r.next(ids.len() as u64) as usize].clone();
            match rng.next(10) {
                0..=3 => {
                    let id = format!("k{next_id}");
                    next_id += 1;
                    let p = json!({ "i": next_id, "tag": format!("t{}", step % 3) });
                    store.upsert(vec![rec(&id, step, p.clone())]).unwrap();
                    model.insert(id, p);
                }
                4 | 5 => {
                    let id = pick(&mut rng);
                    let p = json!({ "over": step, "tag": "t1" });
                    store.upsert(vec![rec(&id, step + 9, p.clone())]).unwrap();
                    model.insert(id, p);
                }
                6 | 7 => {
                    let id = pick(&mut rng);
                    let p = if step % 2 == 0 {
                        json!({ "upd": step, "tag": "t2", "expires_at_ms": 1u64 << 50 })
                    } else {
                        json!({ "upd": step, "tag": "t0" })
                    };
                    assert!(store.update(&id, None, Some(p.clone())).unwrap());
                    model.insert(id, p);
                }
                _ => {
                    let id = pick(&mut rng);
                    assert_eq!(store.delete(std::slice::from_ref(&id)).unwrap(), 1);
                    model.remove(&id);
                }
            }
            if step % 53 == 0 {
                store.checkpoint().unwrap();
            }
            if step == 1200 {
                snap_at = Some((store.last_seq(), model.clone()));
            }
            let chunks = dirs(tmp.path(), "delta_");
            merged |= chunks.len() < max_chunks && !chunks.is_empty();
            max_chunks = max_chunks.max(chunks.len());
            let main = dirs(tmp.path(), "gen_");
            assert_eq!(main.len(), 1, "one Main on disk");
            if mains.last() != Some(&main[0]) {
                mains.push(main[0].clone());
            }
            for c in &chunks {
                // A chunk holds changes since a checkpoint, never a Main-sized rewrite.
                assert!(dir_bytes(&tmp.path().join(c)) < main_bytes, "{c}");
            }
        }
        assert!(max_chunks >= 2, "chunks accumulate ({max_chunks})");
        assert!(merged, "chunks merge");
        assert!(mains.len() >= 2, "chunks fold into a new Main: {mains:?}");
        assert!(dirs(tmp.path(), "wal_").len() == 1);
        check_model(&store, &model);
        let hash = store.state_hash(Some(1_000)).unwrap();

        // Changes after the last checkpoint replay from the WAL on top of the chunks.
        store.close().unwrap();
        drop(store);
        let m = read_manifest(tmp.path()).unwrap();
        let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
        assert!(rep.is_ok(), "{rep:#?}");
        for reopen_mmap in [false, true] {
            let re = open(tmp.path(), reopen_mmap);
            check_model(&re, &model);
            assert_eq!(re.state_hash(Some(1_000)).unwrap(), hash);
            assert_eq!(
                re.stats().ttl_records,
                model
                    .values()
                    .filter(|p| p.get("expires_at_ms").is_some())
                    .count()
            );
            re.close().unwrap();
        }

        // A backup hard-links Main and every chunk and opens to the same state.
        let re = open(tmp.path(), mmap);
        let bak = TempDir::new().unwrap();
        let dest = bak.path().join("b");
        re.backup(&dest).unwrap();
        re.close().unwrap();
        drop(re);
        for c in &m.chunks {
            assert!(dest.join(format!("delta_{c:06}")).is_dir());
        }
        let b = VerifiedStore::options()
            .mmap(mmap)
            .open_readonly(&dest)
            .unwrap();
        assert_eq!(b.state_hash(Some(1_000)).unwrap(), hash);

        // A point-in-time open replays onto the chunks; seqs before the last checkpoint are gone.
        if let Some((seq, _)) = snap_at {
            match VerifiedStore::options()
                .mmap(mmap)
                .open_readonly_at(tmp.path(), seq)
            {
                Err(UltrafineError::InvalidParameter(_)) => {}
                other => panic!(
                    "at_seq before the checkpoint must be unreachable: {:?}",
                    other.err()
                ),
            }
        }
    }
}

/// A store whose WAL tail sits on top of chunks reopens after a crash (no `close`), and a
/// chunk directory a manifest does not name (a checkpoint cut short) is removed on open.
#[test]
fn crash_after_chunks_recovers_and_drops_orphans() {
    let tmp = TempDir::new().unwrap();
    let mut model = BTreeMap::new();
    {
        let store = open(tmp.path(), false);
        store
            .upsert(
                (0..BASE)
                    .map(|i| {
                        let p = json!({ "i": i, "tag": "t0" });
                        model.insert(format!("k{i}"), p.clone());
                        rec(&format!("k{i}"), i as u64, p)
                    })
                    .collect(),
            )
            .unwrap();
        store.checkpoint().unwrap();
        for i in 0..100u64 {
            let id = format!("k{}", i * 7);
            let p = json!({ "late": i, "tag": "t1" });
            store.update(&id, None, Some(p.clone())).unwrap();
            model.insert(id, p);
            if i % 10 == 9 {
                store.delete(&[format!("k{}", 1000 + i)]).unwrap();
                model.remove(&format!("k{}", 1000 + i));
            }
        }
        assert!(!dirs(tmp.path(), "delta_").is_empty());
        std::mem::forget(store);
    }
    fs::create_dir(tmp.path().join("delta_999999")).unwrap();
    fs::write(tmp.path().join("delta_999999").join("delta.bin"), b"half").unwrap();
    // The forgotten handle still holds the OS lock in this process; a read-only open sees it
    // as a writer, so reopen through a copy instead.
    let copy = TempDir::new().unwrap();
    for e in fs::read_dir(tmp.path()).unwrap() {
        let e = e.unwrap();
        let to = copy.path().join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            fs::create_dir(&to).unwrap();
            for f in fs::read_dir(e.path()).unwrap() {
                let f = f.unwrap();
                fs::copy(f.path(), to.join(f.file_name())).unwrap();
            }
        } else if e.file_name() != ".lock" {
            fs::copy(e.path(), &to).unwrap();
        }
    }
    let re = open(copy.path(), true);
    check_model(&re, &model);
    assert!(!copy.path().join("delta_999999").exists());
}

/// Damage to a chunk is reported by `verify_dir` and refuses the open.
#[test]
fn damaged_chunk_is_detected() {
    let tmp = TempDir::new().unwrap();
    {
        let store = open(tmp.path(), false);
        store
            .upsert(
                (0..BASE)
                    .map(|i| rec(&format!("k{i}"), i as u64, json!({ "i": i })))
                    .collect(),
            )
            .unwrap();
        store.checkpoint().unwrap();
        store
            .upsert(
                (0..10)
                    .map(|i| rec(&format!("n{i}"), i, json!({ "n": i })))
                    .collect(),
            )
            .unwrap();
        store.delete(&["k3".to_string()]).unwrap();
        store.checkpoint().unwrap();
        store.close().unwrap();
    }
    let chunk = tmp.path().join(&dirs(tmp.path(), "delta_")[0]);
    let path = chunk.join("delta.bin");
    let mut bytes = fs::read(&path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x40;
    fs::write(&path, &bytes).unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert!(!rep.is_ok());
    assert!(
        rep.checks
            .iter()
            .any(|c| c.file.ends_with("delta.bin") && c.detail.contains("checksum")),
        "{rep:#?}"
    );
    assert!(matches!(
        VerifiedStore::options().mmap(false).load(tmp.path()),
        Err(UltrafineError::CorruptIndex(_))
    ));
}

/// Writers on several threads: a disk fold runs on one writer's thread with the writer mutex
/// released, so the others keep writing and checkpointing chunks that the fold's install keeps.
/// Readers check every id they find against what was written for it.
#[test]
fn folds_keep_chunks_written_meanwhile() {
    for mmap in [false, true] {
        let tmp = TempDir::new().unwrap();
        let store = open(tmp.path(), mmap);
        store
            .upsert(
                (0..1100)
                    .map(|i| rec(&format!("k{i}"), i, json!({ "w": 9, "i": i })))
                    .collect(),
            )
            .unwrap();
        store.checkpoint().unwrap();
        let first_main = dirs(tmp.path(), "gen_");
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            for r in 0..2u64 {
                let (store, done) = (&store, &done);
                s.spawn(move || {
                    let mut i = r;
                    while !done.load(std::sync::atomic::Ordering::Acquire) {
                        i = (i * 7919 + 13) % 4000;
                        if let Some(hit) = store.get(&format!("w{}x{i}", i % 4)).unwrap() {
                            assert_eq!(hit.payload["i"], json!(i));
                        }
                    }
                });
            }
            let writers: Vec<_> = (0..4u64)
                .map(|w| {
                    let store = &store;
                    s.spawn(move || {
                        for i in (w..4000).step_by(4) {
                            let id = format!("w{w}x{i}");
                            store
                                .upsert(vec![rec(&id, i, json!({ "w": w, "i": i }))])
                                .unwrap();
                            if i % 5 == 0 {
                                store
                                    .update(&id, None, Some(json!({ "w": w, "i": i, "u": 1 })))
                                    .unwrap();
                            }
                            if i % 7 == 0 {
                                store.delete(&[format!("k{}", i % 1100)]).unwrap();
                            }
                        }
                    })
                })
                .collect();
            for h in writers {
                h.join().unwrap();
            }
            done.store(true, std::sync::atomic::Ordering::Release);
        });
        assert_ne!(
            dirs(tmp.path(), "gen_"),
            first_main,
            "a fold installed a new Main"
        );
        let mut model = BTreeMap::new();
        for i in 0..1100u64 {
            if !(0..4000u64).any(|j| j % 7 == 0 && j % 1100 == i) {
                model.insert(format!("k{i}"), json!({ "w": 9, "i": i }));
            }
        }
        for i in 0..4000u64 {
            let p = if i % 5 == 0 {
                json!({ "w": i % 4, "i": i, "u": 1 })
            } else {
                json!({ "w": i % 4, "i": i })
            };
            model.insert(format!("w{}x{i}", i % 4), p);
        }
        let opts = SearchOptions {
            k: 10_000,
            ..SearchOptions::default()
        };
        let live: BTreeMap<String, Value> = store
            .search(&vector(1), &opts)
            .unwrap()
            .hits
            .into_iter()
            .map(|h| (h.id, h.payload))
            .collect();
        assert_eq!(live, model);
        let hash = store.state_hash(Some(1_000)).unwrap();
        store.close().unwrap();
        drop(store);
        let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
        assert!(rep.is_ok(), "{rep:#?}");
        let re = open(tmp.path(), !mmap);
        assert_eq!(re.state_hash(Some(1_000)).unwrap(), hash);
    }
}
