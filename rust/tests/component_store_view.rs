//! `StoreView`: several reads of one version while the store is written, compacted, cleared and
//! closed. `with_payload = false`: the same hits without a payload read.

use crate::common;
use common::mmr_of;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tempfile::TempDir;
use ultrafine_vec::{
    Durability, FilterExpr, HybridSearchOptions, ManualClock, RecordId, SearchOptions,
    SparseSearchOptions, SparseVector, StoreView, UltrafineError, UpsertRecord, VerifiedStore,
    payload,
};

const DIM: usize = 16;
const N: u64 = 200;

fn vector(seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIM)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn terms(seed: u64) -> SparseVector {
    SparseVector::new(
        vec![1, 2 + (seed % 5) as u32],
        vec![1 + (seed % 9) as u16, 3],
    )
    .unwrap()
}

/// Record `id` at revision `rev`: vector, sparse part and payload all name the revision.
fn rec(id: u64, rev: u64) -> UpsertRecord {
    UpsertRecord::new(vector(id + 1000 * rev))
        .with_id(id)
        .with_doc_id(format!("d{}", id % 40))
        .with_sparse(terms(id + rev))
        .with_payload(payload!({"id": id, "rev": rev, "g": id % 4}))
}

fn stores(tmp: &TempDir) -> Vec<VerifiedStore> {
    let options = || VerifiedStore::options().dim(DIM);
    let stores = vec![
        options().in_memory().unwrap(),
        options().create(tmp.path().join("wal")).unwrap(),
        options()
            .durability(Durability::Manual)
            .create(tmp.path().join("manual"))
            .unwrap(),
    ];
    for s in &stores {
        s.upsert((0..N).map(|i| rec(i, 0)).collect()).unwrap();
        s.compact().unwrap();
        // Rows in the Delta and tombstones, not only a compacted Main.
        s.upsert((0..20).map(|i| rec(i, 1)).collect()).unwrap();
        s.delete(&[RecordId::from(30u64), RecordId::from(31u64)])
            .unwrap();
    }
    stores
}

/// Everything a view can answer, as text.
fn answers(v: &StoreView) -> Vec<String> {
    let q = vector(7);
    let batch = [vector(8), vector(9)].concat();
    let g = |x: u64| FilterExpr::eq("g", x);
    let dense = SearchOptions::default().with_k(15);
    let ids = v
        .search(&q, &dense)
        .unwrap()
        .hits
        .iter()
        .map(|h| h.id)
        .collect::<Vec<_>>();
    vec![
        format!("{:?}", v.search(&q, &dense).unwrap()),
        format!(
            "{:?}",
            v.search(&q, &dense.clone().with_filter(g(1))).unwrap()
        ),
        format!("{:?}", v.search_batch(&batch, DIM, &dense).unwrap()),
        format!(
            "{:?}",
            v.search_batch_filters(&batch, DIM, &[Some(g(2)), None], &dense)
                .unwrap()
        ),
        format!("{:?}", v.search_mmr(&q, &mmr_of(&dense, 30, 0.5)).unwrap()),
        format!(
            "{:?}",
            v.search_sparse(&terms(3), &SparseSearchOptions::default())
                .unwrap()
        ),
        format!(
            "{:?}",
            v.search_hybrid(&q, &terms(3), &HybridSearchOptions::default())
                .unwrap()
        ),
        format!("{:?}", v.get_many(&ids).unwrap()),
        format!("{:?}", v.get(5u64).unwrap()),
        format!("{:?}", v.get_sparse(5u64).unwrap()),
        format!("{:?}", v.list(Some(&g(3)), Some(9)).unwrap()),
        format!("{:?}", v.list_page(None, 50, None, true).unwrap()),
        format!("{:?}", v.count(Some(&g(0))).unwrap()),
        format!("{:?}", v.state_hash(None).unwrap()),
        format!(
            "{} {:?} {:?} {} {} {:?}",
            v.len(),
            v.dim(),
            v.metric(),
            v.last_seq(),
            v.is_empty(),
            v.sparse_scale()
        ),
    ]
}

#[test]
fn a_view_never_changes() {
    let tmp = TempDir::new().unwrap();
    for s in stores(&tmp) {
        let hash = s.state_hash(None).unwrap();
        let view = s.view().unwrap();
        let before = answers(&view);
        assert_eq!(view.state_hash(None).unwrap(), hash);
        assert_eq!(view.last_seq(), s.last_seq());

        s.upsert((0..100).map(|i| rec(i, 2)).collect()).unwrap();
        s.patch_payload(150u64, payload!({"g": 9})).unwrap();
        s.delete(&[RecordId::from(5u64), RecordId::from(151u64)])
            .unwrap();
        assert_eq!(answers(&view), before, "after writes");
        s.compact().unwrap();
        assert_eq!(answers(&view), before, "after compact");
        let second = s.view().unwrap();
        let later = answers(&second);
        assert_ne!(later, before);
        s.clear().unwrap();
        s.upsert((0..N).map(|i| rec(i, 3)).collect()).unwrap();
        if s.persist_dir().is_some() {
            s.checkpoint().unwrap();
        }
        assert_eq!(answers(&view), before, "after clear");
        s.close().unwrap();
        drop(s);
        assert_eq!(answers(&view), before, "after close");
        assert_eq!(answers(&second), later);
    }
}

#[test]
fn a_view_answers_as_the_store_did() {
    let tmp = TempDir::new().unwrap();
    for s in stores(&tmp) {
        let opts = SearchOptions::default().with_filter(FilterExpr::eq("g", 1));
        let (view, q) = (s.view().unwrap(), vector(4));
        // The view indexes the key for itself only.
        let hits = view.search(&q, &opts).unwrap().hits;
        assert!(s.list_payload_indexes().is_empty());
        assert_eq!(hits, s.search(&q, &opts).unwrap().hits);
        assert_eq!(s.list_payload_indexes().len(), 1);
        assert_eq!(view.count(None).unwrap(), s.len());
    }
    let empty = VerifiedStore::options().in_memory().unwrap();
    let view = empty.view().unwrap();
    empty.upsert(vec![rec(1, 0)]).unwrap();
    assert!(view.is_empty() && view.dim().is_none());
    let res = view.search(&vector(1), &SearchOptions::default()).unwrap();
    assert!(res.hits.is_empty());
}

#[test]
fn a_view_keeps_its_time() {
    let s = VerifiedStore::options().dim(DIM).in_memory().unwrap();
    let clock = Arc::new(ManualClock::new(100));
    s.set_clock(clock.clone());
    s.upsert(vec![
        UpsertRecord::new(vector(1))
            .with_id(1)
            .with_payload(payload!({"expires_at_ms": 150})),
        UpsertRecord::new(vector(2)).with_id(2),
    ])
    .unwrap();
    let view = s.view().unwrap();
    clock.set(200);
    s.purge_expired().unwrap();
    let ids = |hits: Vec<ultrafine_vec::StoreSearchHit>| hits.len();
    let opts = SearchOptions::default();
    assert_eq!(ids(view.search(&vector(1), &opts).unwrap().hits), 2);
    assert_eq!(ids(s.search(&vector(1), &opts).unwrap().hits), 1);
    assert!(view.get(1).unwrap().is_some() && s.get(1).unwrap().is_none());
    assert_eq!((view.len(), s.len()), (2, 1));
    assert_eq!((view.now_ms(), s.now_ms()), (100, 200));
}

/// The race a view closes: a dense search, a sparse search and `get_many` while a writer replaces
/// every record in one call per revision. All three must report one revision.
#[test]
fn reads_of_one_view_agree_while_a_writer_runs() {
    const ROWS: u64 = 40;
    let s = VerifiedStore::options().dim(DIM).in_memory().unwrap();
    let write = |rev: u64| s.upsert((0..ROWS).map(|i| rec(i, rev)).collect()).unwrap();
    write(0);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        for t in 0..3u64 {
            let (s, done) = (&s, &done);
            scope.spawn(move || {
                let mut rounds = 0;
                while !done.load(Ordering::Relaxed) || rounds < 20 {
                    rounds += 1;
                    let view = s.view().unwrap();
                    let dense = view
                        .search(&vector(t), &SearchOptions::default())
                        .unwrap()
                        .hits;
                    let sparse = view
                        .search_sparse(&terms(t), &SparseSearchOptions::default())
                        .unwrap()
                        .hits;
                    let ids: Vec<_> = dense.iter().map(|h| h.id).collect();
                    let records = view.get_many(&ids).unwrap();
                    assert_eq!((dense.len(), sparse.len(), records.len()), (10, 10, 10));
                    let payloads: Vec<_> = dense
                        .iter()
                        .map(|h| h.payload.as_ref().unwrap())
                        .chain(sparse.iter().map(|h| h.payload.as_ref().unwrap()))
                        .chain(records.iter().map(|r| &r.payload))
                        .collect();
                    let rev = &payloads[0]["rev"];
                    assert!(payloads.iter().all(|p| &p["rev"] == rev));
                }
            });
        }
        for rev in 1..150 {
            write(rev);
            if rev % 40 == 0 {
                s.compact().unwrap();
            }
        }
        done.store(true, Ordering::Relaxed);
    });
}

#[test]
fn without_payload_everything_else_is_equal() {
    let tmp = TempDir::new().unwrap();
    for s in stores(&tmp) {
        let q = vector(11);
        let batch = [vector(12), vector(13), vector(14)].concat();
        let base = SearchOptions::default().with_k(12);
        let variants = [
            base.clone(),
            base.clone().with_dedup_by_doc_id(true),
            base.clone().with_score_threshold(0.55),
            base.clone().with_filter(FilterExpr::eq("g", 2)),
            base.clone().with_threads(ultrafine_vec::INLINE),
        ];
        let same = |with: ultrafine_vec::StoreSearchResult,
                    without: ultrafine_vec::StoreSearchResult| {
            assert!(!with.hits.is_empty());
            assert!(with.hits.iter().all(|h| h.payload.is_some()));
            assert!(without.hits.iter().all(|h| h.payload.is_none()));
            let mut stripped = with.hits;
            stripped.iter_mut().for_each(|h| h.payload = None);
            assert_eq!(stripped, without.hits);
            assert_eq!(format!("{:?}", with.cert), format!("{:?}", without.cert));
        };
        for with in variants {
            let without = with.clone().with_payload(false);
            same(
                s.search(&q, &with).unwrap(),
                s.search(&q, &without).unwrap(),
            );
            same(
                s.search_mmr(&q, &mmr_of(&with, 40, 0.4)).unwrap(),
                s.search_mmr(&q, &mmr_of(&without, 40, 0.4)).unwrap(),
            );
            let rows = s.search_batch(&batch, DIM, &with).unwrap();
            for (a, b) in rows
                .into_iter()
                .zip(s.search_batch(&batch, DIM, &without).unwrap())
            {
                same(a, b);
            }
        }
        let filters = [
            Some(FilterExpr::eq("g", 1)),
            None,
            Some(FilterExpr::eq("g", 3)),
        ];
        let run = |o: &SearchOptions| s.search_batch_filters(&batch, DIM, &filters, o).unwrap();
        for (a, b) in run(&base)
            .into_iter()
            .zip(run(&base.clone().with_payload(false)))
        {
            same(a, b);
        }

        let with = SparseSearchOptions::default();
        let mut a = s.search_sparse(&terms(2), &with).unwrap();
        let b = s
            .search_sparse(&terms(2), &with.with_payload(false))
            .unwrap();
        assert!(a.hits.iter().all(|h| h.payload.is_some()));
        a.hits.iter_mut().for_each(|h| h.payload = None);
        assert_eq!((a.hits, a.stats), (b.hits, b.stats));

        let with = HybridSearchOptions::default();
        let mut a = s.search_hybrid(&q, &terms(2), &with).unwrap();
        let b = s
            .search_hybrid(&q, &terms(2), &with.with_payload(false))
            .unwrap();
        assert!(a.hits.iter().all(|h| h.payload.is_some()));
        a.hits.iter_mut().for_each(|h| h.payload = None);
        assert_eq!(a.hits, b.hits);
        assert_eq!(format!("{:?}", a.cert), format!("{:?}", b.cert));
    }
}

/// Flip one byte inside the stored payload that contains `marker`.
fn damage_payload(dir: &Path, marker: &str) {
    let mut damaged = 0;
    for entry in fs::read_dir(dir).unwrap() {
        let file = entry.unwrap().path().join("payloads.bin");
        let Ok(mut bytes) = fs::read(&file) else {
            continue;
        };
        if let Some(at) = bytes
            .windows(marker.len())
            .position(|w| w == marker.as_bytes())
        {
            bytes[at] ^= 1;
            fs::write(&file, bytes).unwrap();
            damaged += 1;
        }
    }
    assert_eq!(damaged, 1);
}

/// A payload that is not asked for is not read, and one that cannot be read fails every filter
/// that needs it: an index build that stops halfway must not leave an index that hides records.
#[test]
fn a_damaged_payload() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let s = VerifiedStore::options().dim(DIM).create(&dir).unwrap();
    s.upsert(
        (0..10)
            .map(|i| {
                UpsertRecord::new(vector(i))
                    .with_id(i)
                    .with_payload(payload!({"name": format!("record-{i}"), "g": 1}))
            })
            .collect(),
    )
    .unwrap();
    s.compact().unwrap();
    s.close().unwrap();
    drop(s);
    damage_payload(&dir, "record-4");

    let s = VerifiedStore::options().load(&dir).unwrap();
    let corrupt = |e: UltrafineError| matches!(e, UltrafineError::CorruptIndex(_));
    let opts = SearchOptions::default();
    assert!(corrupt(s.search(&vector(1), &opts).unwrap_err()));
    let bare = opts.clone().with_payload(false);
    assert_eq!(s.search(&vector(1), &bare).unwrap().hits.len(), 10);

    let filtered = bare.with_filter(FilterExpr::eq("g", 1));
    let view = s.view().unwrap();
    for _ in 0..2 {
        assert!(corrupt(view.search(&vector(1), &filtered).unwrap_err()));
        assert!(corrupt(s.search(&vector(1), &filtered).unwrap_err()));
        assert!(s.list_payload_indexes().is_empty());
    }
}

#[cfg(feature = "test-nosync")]
#[test]
fn a_view_of_a_poisoned_store_is_refused() {
    let tmp = TempDir::new().unwrap();
    let s = VerifiedStore::options()
        .dim(DIM)
        .create(tmp.path().join("s"))
        .unwrap();
    s.upsert(vec![rec(1, 0)]).unwrap();
    let view = s.view().unwrap();
    ultrafine_vec::inject_apply_panic();
    let write = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = s.upsert(vec![rec(2, 0)]);
    }));
    assert!(write.is_err());
    let poisoned = |e: UltrafineError| matches!(e, UltrafineError::StorePoisoned { .. });
    let opts = SearchOptions::default();
    assert!(poisoned(view.get(1u64).unwrap_err()));
    assert!(poisoned(view.search(&vector(1), &opts).unwrap_err()));
    assert!(s.view().is_err());
}
