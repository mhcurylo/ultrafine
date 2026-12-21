//! A store written by `ultrafine-vec 0.2.6` (`tests/fixtures/store_v0_2_6/`: one generation with a
//! keyword payload index, TTLs, sparse rows and doc ids, plus deletes, overwrites and inserts in
//! the WAL tail) opens without conversion, takes writes through a delta chunk, a Main fold and a
//! compaction, and reopens after each with the same state as a store that ran the same
//! operations from empty.

#[path = "upgrade_v0_2_6/workload.rs"]
mod workload;

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use ultrafine_vec::{FilterExpr, ManualClock, Metric, SearchOptions, SparseVector, VerifiedStore};
use workload::{DIM, MAIN, NOW_MS, TAIL, id, record};

mod common;
use common::{hybrid_of, sparse_of};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/store_v0_2_6");

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let dest = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &dest);
        } else {
            std::fs::copy(entry.path(), dest).unwrap();
        }
    }
}

fn open(dir: &Path, use_mmap: bool) -> VerifiedStore {
    let store = VerifiedStore::options()
        .name("v026")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(use_mmap)
        .open_or_create(dir)
        .unwrap();
    store.set_clock(Arc::new(ManualClock::new(NOW_MS)));
    store
}

fn manifest(dir: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap()
}

/// Everything a reader can observe: counts, state hash, records, and dense, filtered, deduped,
/// sparse and hybrid hits with exact score bits.
fn observe(store: &VerifiedStore) -> Vec<String> {
    let mut out = vec![
        format!("count {}", store.count(None).unwrap()),
        format!("hash {:?}", store.state_hash(Some(NOW_MS)).unwrap()),
    ];
    for i in [0, 1, 2, 15, 25, MAIN + 1, MAIN + 30, MAIN + 500] {
        out.push(format!("get {i} {:?}", store.get(&id(i)).unwrap()));
    }
    let sq = SparseVector::new(vec![3, 40], vec![2, 1]).unwrap();
    for q in [0usize, 7, MAIN + 33] {
        let query = record(q, 9).vector;
        for (filter, dedup) in [
            (None, false),
            (
                Some(FilterExpr::Eq {
                    key: "g".into(),
                    value: "k2".into(),
                }),
                false,
            ),
            (None, true),
        ] {
            let opts = SearchOptions {
                k: 12,
                filter,
                dedup_by_doc_id: dedup,
                ..SearchOptions::default()
            };
            let r = store.search(&query, &opts).unwrap();
            out.push(format!(
                "dense {q} {:?}",
                r.hits
                    .iter()
                    .map(|h| (h.id.clone(), h.score.to_bits()))
                    .collect::<Vec<_>>()
            ));
            if !dedup {
                let s = store.search_sparse(&sq, &sparse_of(&opts)).unwrap();
                out.push(format!(
                    "sparse {:?}",
                    s.hits
                        .iter()
                        .map(|h| (h.id.clone(), h.score))
                        .collect::<Vec<_>>()
                ));
                let h = store
                    .search_hybrid(&query, &sq, &hybrid_of(&opts, 3, 1))
                    .unwrap();
                out.push(format!(
                    "hybrid {:?}",
                    h.hits
                        .iter()
                        .map(|h| (h.id.clone(), h.score.to_bits()))
                        .collect::<Vec<_>>()
                ));
            }
        }
    }
    out
}

/// Live ids among `ids` that have not expired at `NOW_MS` (`i % 7 == 1` expires at 1 s).
fn unexpired(ids: impl Iterator<Item = usize>) -> usize {
    ids.filter(|i| i % 7 != 1).count()
}

fn assert_same(upgraded: &VerifiedStore, reference: &VerifiedStore, step: &str) {
    assert_eq!(observe(upgraded), observe(reference), "{step}");
}

#[test]
fn store_written_by_0_2_6_takes_writes_and_reopens() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("upgraded");
    copy_dir(Path::new(FIXTURE), &dir);
    let ref_dir = tmp.path().join("reference");
    let reference = open(&ref_dir, false);
    workload::written_by_v0_2_6(&reference);

    // Open: the 0.2.6 generation plus its WAL tail.
    let mut upgraded = open(&dir, false);
    assert_eq!(
        upgraded.count(None).unwrap(),
        unexpired((0..MAIN + TAIL).filter(|i| !(10..20).contains(i)))
    );
    assert_same(&upgraded, &reference, "open");

    // Writes, then a checkpoint into a delta chunk over the 0.2.6 Main.
    let writes = |s: &VerifiedStore| {
        s.upsert((MAIN + TAIL..MAIN + 60).map(|i| record(i, 0)).collect())
            .unwrap();
        s.upsert((0..5).map(|i| record(i, 2)).collect()).unwrap();
        s.delete(&[id(40), id(41), id(MAIN + 5)]).unwrap();
        s.checkpoint().unwrap();
    };
    writes(&upgraded);
    writes(&reference);
    let m = manifest(&dir);
    assert_eq!(m["main_gen"], 3, "{m}");
    assert!(!m["chunks"].as_array().unwrap().is_empty(), "{m}");
    assert_same(&upgraded, &reference, "delta chunk");
    upgraded.close().unwrap();
    upgraded = open(&dir, true);
    assert_same(&upgraded, &reference, "reopen after delta chunk (mmap)");

    // More rows than Main holds: the Main fold replaces the 0.2.6 generation.
    let fold = |s: &VerifiedStore| {
        s.upsert((MAIN + 60..2 * MAIN + 200).map(|i| record(i, 0)).collect())
            .unwrap();
        s.checkpoint().unwrap();
    };
    fold(&upgraded);
    fold(&reference);
    assert_ne!(manifest(&dir)["main_gen"], 3);
    assert!(!dir.join("gen_000003").exists());
    upgraded.close().unwrap();
    upgraded = open(&dir, false);
    assert_same(&upgraded, &reference, "reopen after fold");

    // Writes left in the WAL, then a compaction.
    upgraded.delete(&[id(500)]).unwrap();
    reference.delete(&[id(500)]).unwrap();
    upgraded.close().unwrap();
    upgraded = open(&dir, false);
    assert_same(&upgraded, &reference, "reopen with WAL tail");
    upgraded.compact().unwrap();
    reference.compact().unwrap();
    upgraded.close().unwrap();
    upgraded = open(&dir, true);
    assert_same(&upgraded, &reference, "reopen after compact (mmap)");
    assert_eq!(
        upgraded.count(None).unwrap(),
        unexpired(
            (0..2 * MAIN + 200)
                .filter(|i| !(10..20).contains(i) && ![40, 41, MAIN + 5, 500].contains(i))
        )
    );
}
