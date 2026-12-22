//! Readers run on published snapshots while one writer changes the store. Every search must
//! see exactly the state after some prefix of the writer's calls (a sequential replay), never
//! a torn one, and a reader never sees an older prefix than one it saw before.

#[path = "common/ids.rs"]
mod ids;
use ids::{IdName, rid, rids};

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::{Metric, SearchOptions, StoreConfig, UpsertRecord, VerifiedStore};

const DIM: usize = 12;
const STEPS: usize = 400;
const IDS: usize = 60;

fn vector(seed: usize) -> Vec<f32> {
    (0..DIM)
        .map(|d| (((seed * 31 + d * 7) % 23) as f32) - 11.5)
        .collect()
}

fn rec(id: &str, seed: usize, payload: Value) -> UpsertRecord {
    UpsertRecord::new(vector(seed))
        .with_id(rid(id))
        .with_payload(payload)
}

#[derive(Clone)]
enum Op {
    /// The clock record and one data record, in one call.
    Upsert {
        step: usize,
        id: String,
    },
    Delete(String),
    Patch {
        id: String,
        step: usize,
    },
    Compact,
}

/// The writer's calls and the state after each prefix (`states[i]` after `ops[..i]`).
fn script() -> (Vec<Op>, Vec<BTreeMap<String, Value>>) {
    let mut ops = Vec::new();
    let mut state: BTreeMap<String, Value> = BTreeMap::new();
    let mut states = vec![state.clone()];
    for k in 0..STEPS {
        let id = format!("r{:02}", (k * 17) % IDS);
        let op = if k % 7 == 3 && state.contains_key(&id) {
            Op::Delete(id)
        } else if k % 5 == 1 && state.contains_key(&id) {
            Op::Patch { id, step: k }
        } else if k % 97 == 50 {
            Op::Compact
        } else {
            Op::Upsert { step: k, id }
        };
        match &op {
            Op::Upsert { step, id } => {
                state.insert("clock".into(), json!({ "step": step }));
                state.insert(id.clone(), json!({ "v": step }));
            }
            Op::Delete(id) => {
                state.remove(id);
            }
            Op::Patch { id, step } => {
                state.insert(id.clone(), json!({ "v": step, "patched": true }));
            }
            Op::Compact => {}
        }
        ops.push(op);
        states.push(state.clone());
    }
    (ops, states)
}

fn apply(store: &VerifiedStore, op: &Op) {
    match op {
        Op::Upsert { step, id } => {
            store
                .upsert(vec![
                    rec("clock", 0, json!({ "step": step })),
                    rec(id, *step, json!({ "v": step })),
                ])
                .unwrap();
        }
        Op::Delete(id) => assert_eq!(store.delete(&[rid(id)]).unwrap(), 1),
        Op::Patch { id, step } => {
            assert!(
                store
                    .replace_payload(rid(id), json!({ "v": step, "patched": true }))
                    .unwrap()
            );
        }
        Op::Compact => store.compact().unwrap(),
    }
}

fn observe(store: &VerifiedStore) -> BTreeMap<String, Value> {
    let mut allowed: Vec<String> = (0..IDS).map(|i| format!("r{i:02}")).collect();
    allowed.push("clock".into());
    let opts = SearchOptions::default()
        .with_k(4 * IDS)
        .with_allowed_ids(rids(allowed));
    let res = store.search(&vector(1), &opts).unwrap();
    res.hits
        .into_iter()
        .map(|h| (h.id.name(), h.payload))
        .collect()
}

fn clock(state: &BTreeMap<String, Value>) -> i64 {
    state
        .get("clock")
        .map_or(-1, |v| v["step"].as_i64().unwrap())
}

fn run(store: Arc<VerifiedStore>) -> Arc<VerifiedStore> {
    let (ops, states) = script();
    let done = AtomicBool::new(false);
    let mut seen = 0usize;
    std::thread::scope(|s| {
        let readers: Vec<_> = (0..3)
            .map(|_| {
                let (store, states, done) = (&store, &states, &done);
                s.spawn(move || {
                    let mut last = 0usize;
                    let mut n = 0usize;
                    while !done.load(Ordering::Acquire) || n == 0 {
                        let got = observe(store);
                        let c = clock(&got);
                        // The prefixes whose clock is `c`, from the last one this reader saw.
                        let at = (last..states.len())
                            .find(|&i| clock(&states[i]) == c && states[i] == got);
                        let at = at.unwrap_or_else(|| {
                            panic!("snapshot matches no prefix at or after {last}: {got:?}")
                        });
                        last = at;
                        n += 1;
                    }
                    n
                })
            })
            .collect();
        for op in &ops {
            apply(&store, op);
        }
        done.store(true, Ordering::Release);
        for r in readers {
            seen += r.join().unwrap();
        }
    });
    assert!(seen > 0);
    assert_eq!(observe(&store), *states.last().unwrap());
    store
}

#[test]
fn readers_see_whole_prefixes_in_memory() {
    let store = VerifiedStore::options()
        .name("c")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    run(Arc::new(store));
}

/// Rows outside the script, enough that checkpoints write delta chunks instead of a full
/// generation.
fn preload(store: &VerifiedStore, n: usize) {
    if n == 0 {
        return;
    }
    store
        .upsert(
            (0..n)
                .map(|i| rec(&format!("b{i}"), i + 1000, json!({ "b": i })))
                .collect(),
        )
        .unwrap();
    store.checkpoint().unwrap();
}

#[test]
fn readers_see_whole_prefixes_across_checkpoints() {
    for (use_mmap, base) in [(false, 0), (true, 0), (false, 1100), (true, 1100)] {
        let tmp = TempDir::new().unwrap();
        let cfg = StoreConfig::default().with_wal_max_ops(13);
        let store = VerifiedStore::options()
            .name("c")
            .dim(DIM)
            .metric(Metric::Cosine)
            .mmap(use_mmap)
            .config(cfg)
            .open_or_create(tmp.path())
            .unwrap();
        preload(&store, base);
        let store = run(Arc::new(store));
        if base > 0 {
            let chunks = std::fs::read_dir(tmp.path())
                .unwrap()
                .filter(|e| {
                    e.as_ref()
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .starts_with("delta_")
                })
                .count();
            assert!(chunks > 0, "checkpoints wrote delta chunks");
        }
        let live = observe(&store);
        let hash = store.state_hash(Some(0)).unwrap();
        store.close().unwrap();
        drop(store);
        let re = VerifiedStore::options()
            .name("c")
            .metric(Metric::Cosine)
            .mmap(use_mmap)
            .open_or_create(tmp.path())
            .unwrap();
        assert_eq!(observe(&re), live, "mmap {use_mmap}");
        assert_eq!(re.state_hash(Some(0)).unwrap(), hash);
    }
}

/// Enough distinct ids that the id Delta folds while readers hold snapshots: every lookup
/// returns the record written for that id or nothing, and afterwards every id, doc id and
/// deletion answers as a sequential model says.
#[test]
fn id_lookups_stay_exact_across_folds() {
    const N: usize = 6000;
    let store = VerifiedStore::options()
        .name("f")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let rec_of = |i: usize, v: usize| {
        UpsertRecord::new(vector(i))
            .with_id(rid(format!("k{i}")))
            .with_doc_id(format!("d{}", i % 50))
            .with_payload(json!({ "id": i, "v": v }))
    };
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        for r in 0..3usize {
            let (store, done) = (&store, &done);
            s.spawn(move || {
                let mut i = r;
                while !done.load(Ordering::Acquire) {
                    i = (i * 7919 + 13) % N;
                    if let Some(hit) = store.get(rid(format!("k{i}"))).unwrap() {
                        assert_eq!(hit.payload["id"], json!(i));
                    }
                    if i % 11 == 0 {
                        observe(store);
                    }
                }
            });
        }
        let mut i = 0;
        while i < N {
            let end = (i + 1 + i % 13).min(N);
            store
                .upsert((i..end).map(|j| rec_of(j, 0)).collect())
                .unwrap();
            if i > 0 && i % 3 == 0 {
                store.upsert(vec![rec_of(i / 2, 1)]).unwrap();
                store.delete(&[rid(format!("k{}", i / 3))]).unwrap();
            }
            i = end;
        }
        done.store(true, Ordering::Release);
    });
    let mut model: BTreeMap<usize, usize> = (0..N).map(|i| (i, 0)).collect();
    let mut i = 0;
    while i < N {
        let end = (i + 1 + i % 13).min(N);
        for j in i..end {
            model.insert(j, 0);
        }
        if i > 0 && i % 3 == 0 {
            model.insert(i / 2, 1);
            model.remove(&(i / 3));
        }
        i = end;
    }
    for j in 0..N {
        let got = store
            .get(rid(format!("k{j}")))
            .unwrap()
            .map(|h| h.payload["v"].clone());
        assert_eq!(got, model.get(&j).map(|&v| json!(v)), "k{j}");
    }
    let doc7 = model.keys().filter(|&&j| j % 50 == 7).count();
    assert_eq!(store.delete_by_doc_id("d7").unwrap(), doc7);
    assert!(store.get(rid("k7")).unwrap().is_none());
    assert_eq!(store.info().count, model.len() - doc7);
}

/// Writes while a version is pinned (as by a long search) go to the id Delta; once it reaches
/// the fold size the id fold runs, with the pinned version still answering from its Main.
/// Every id, doc id and deletion then answers as a sequential model says, pinned or not.
#[test]
fn id_fold_with_a_pinned_version() {
    for persisted in [false, true] {
        let tmp = TempDir::new().unwrap();
        let store = if persisted {
            VerifiedStore::options()
                .name("p")
                .dim(DIM)
                .metric(Metric::Cosine)
                .mmap(false)
                .open_or_create(tmp.path())
                .unwrap()
        } else {
            VerifiedStore::options()
                .name("p")
                .dim(DIM)
                .metric(Metric::Cosine)
                .in_memory()
                .unwrap()
        };
        let rec_of = |i: usize, v: usize| {
            UpsertRecord::new(vector(i))
                .with_id(rid(format!("k{i}")))
                .with_doc_id(format!("d{}", i % 50))
                .with_payload(json!({ "v": v }))
        };
        store
            .upsert((0..100).map(|i| rec_of(i, 0)).collect())
            .unwrap();
        let mut model: BTreeMap<usize, usize> = (0..100).map(|i| (i, 0)).collect();
        let mut pin = Some(store.pin_version());
        for i in 100..3000 {
            if i == 2000 {
                pin = None;
            }
            if i % 500 == 0 {
                pin = pin.or_else(|| Some(store.pin_version()));
            }
            store.upsert(vec![rec_of(i, 0)]).unwrap();
            model.insert(i, 0);
            if i % 7 == 0 {
                store.upsert(vec![rec_of(i / 2, 1)]).unwrap();
                model.insert(i / 2, 1);
                store.delete(&[rid(format!("k{}", i / 3))]).unwrap();
                model.remove(&(i / 3));
            }
            assert!(store.get(rid(format!("k{i}"))).unwrap().is_some());
        }
        drop(pin);
        for j in 0..3000 {
            let got = store
                .get(rid(format!("k{j}")))
                .unwrap()
                .map(|h| h.payload["v"].clone());
            assert_eq!(got, model.get(&j).map(|&v| json!(v)), "k{j}");
        }
        let doc7 = model.keys().filter(|&&j| j % 50 == 7).count();
        assert_eq!(store.delete_by_doc_id("d7").unwrap(), doc7);
        assert_eq!(store.info().count, model.len() - doc7);
    }
}
