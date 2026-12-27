//! Component tests for `VerifiedStore` and `StoreManager` (`F3`–`F9`).

use std::sync::Arc;
use ultrafine_vec::Durability;
use ultrafine_vec::INLINE;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{
    FilterExpr, Metric, SearchOptions, StoreManager, TiePolicy, UltrafineError, UpsertRecord,
    VerifiedStore, payload,
};

use crate::common;
use common::ids::{IdName, rid, rids};
use common::mmr_of;
use common::{SearchRows, hybrid_of, sparse_of};

fn make_vec(dim: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
        v.push(u * scale);
    }
    v
}

#[test]
fn component_store_crud_strict_update_and_compact() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("store_mmap");

    let store = VerifiedStore::options()
        .name("docs")
        .metric(Metric::Cosine)
        .open_or_create(&dir)
        .unwrap();
    assert!(store.is_empty());
    assert_eq!(store.dim(), None);
    assert_eq!(store.metric(), Metric::Cosine);

    let empty_hit = store
        .search(&[1.0, 0.0, 0.0, 0.0], &SearchOptions::default())
        .unwrap();
    assert!(empty_hit.hits.is_empty());

    let ids = store
        .upsert(vec![
            UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .with_id(rid("a"))
                .with_doc_id("parent_1")
                .with_payload(payload!({"text": "alpha", "k": 1})),
            UpsertRecord::new(vec![0.9, 0.1, 0.0, 0.0, 0.0, 0.0])
                .with_id(rid("b"))
                .with_doc_id("parent_1")
                .with_payload(payload!({"text": "beta", "k": 2})),
            UpsertRecord::new(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
                .with_doc_id("parent_2")
                .with_payload(payload!({"text": "gamma", "k": 3})),
        ])
        .unwrap();
    assert_eq!(ids.len(), 3);
    assert_eq!(store.len(), 3);
    assert_eq!(store.dim(), Some(6));

    store
        .upsert(vec![
            UpsertRecord::new(vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
                .with_id(rid("a"))
                .with_doc_id("parent_1")
                .with_payload(payload!({"text": "alpha-updated", "k": 10})),
        ])
        .unwrap();
    assert_eq!(store.len(), 3);
    assert_eq!(
        store.get(rid("a")).unwrap().unwrap().payload["text"],
        "alpha-updated"
    );

    assert!(
        store
            .update_payload(rid("b"), payload!({"text": "beta-2", "k": 2}))
            .unwrap()
    );
    assert!(
        store
            .update_vector(rid("b"), &[0.0, 0.0, 0.9, 0.1, 0.0, 0.0])
            .unwrap()
    );
    assert!(
        !store
            .update_payload(rid("missing_id"), payload!({}))
            .unwrap()
    );
    assert!(store.get(rid("missing_id")).unwrap().is_none());

    let many = store
        .get_many(&[rid("a"), rid("missing"), rid("b")])
        .unwrap();
    assert_eq!(many.len(), 2);
    assert_eq!(store.list(None, Some(2)).unwrap().len(), 2);
    assert_eq!(store.list(None, Some(0)).unwrap().len(), 0);

    let dedup_res = store
        .search(
            &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            &SearchOptions::default()
                .with_k(5)
                .with_dedup_by_doc_id(true),
        )
        .unwrap();
    assert_eq!(dedup_res.hits.len(), 2);

    assert!(store.info().tombstones > 0);
    store.compact().unwrap();
    assert_eq!(store.info().tombstones, 0);
    assert!(store.info().is_mmap);
    drop(store);

    let reloaded = VerifiedStore::options()
        .name("docs")
        .metric(Metric::Cosine)
        .open_or_create(&dir)
        .unwrap();
    assert_eq!(reloaded.len(), 3);
    assert_eq!(
        reloaded.get(rid("a")).unwrap().unwrap().payload["text"],
        "alpha-updated"
    );

    assert_eq!(reloaded.delete_by_doc_id("parent_1").unwrap(), 2);
    assert!(
        !reloaded
            .update_payload(rid("a"), payload!({"x": 1}))
            .unwrap()
    );
    assert_eq!(reloaded.delete(&[rid("nonexistent")]).unwrap(), 0);
    assert_eq!(
        reloaded
            .delete_by_filter(&FilterExpr::eq("k", json!(3)))
            .unwrap(),
        1
    );
    assert!(reloaded.is_empty());

    reloaded
        .upsert(vec![
            UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).with_id(rid("x")),
        ])
        .unwrap();
    reloaded.clear().unwrap();
    assert!(reloaded.is_empty());
}

#[test]
fn component_store_metrics_dot_l2_f64_mmr_batch_and_threshold() {
    let dim = 48usize;
    let q = vec![2.0f32; dim];
    let close = vec![1.9f32; dim];
    let mid = vec![0.5f32; dim];
    let far = vec![-2.0f32; dim];
    let zero = vec![0.0f32; dim];

    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let store = VerifiedStore::options()
            .name("m")
            .dim(dim)
            .metric(metric)
            .in_memory()
            .unwrap();
        store
            .upsert(vec![
                UpsertRecord::new(close.clone())
                    .with_id(rid("close"))
                    .with_payload(payload!({"lbl": "close"})),
                UpsertRecord::new(mid.clone())
                    .with_id(rid("mid"))
                    .with_payload(payload!({"lbl": "mid"})),
                UpsertRecord::new(far.clone())
                    .with_id(rid("far"))
                    .with_payload(payload!({"lbl": "far"})),
                UpsertRecord::new(zero.clone())
                    .with_id(rid("zero"))
                    .with_payload(payload!({"lbl": "zero"})),
            ])
            .unwrap();

        let res = store
            .search(&q, &SearchOptions::default().with_k(4))
            .unwrap();
        assert_eq!(res.hits[0].id, rid("close"));
        assert_eq!(res.hits.last().unwrap().id, rid("far"));
        assert!(res.hits[0].score >= res.hits[1].score);
        if metric == Metric::L2 {
            assert!(res.hits.iter().all(|h| h.score > 0.0 && h.score <= 1.0));
            assert!(res.hits[0].raw_score < res.hits[1].raw_score);
        }

        let thresh = (res.hits[0].score + res.hits[2].score) * 0.5;
        let thr_res = store
            .search(
                &q,
                &SearchOptions::default()
                    .with_k(4)
                    .with_score_threshold(thresh),
            )
            .unwrap();
        assert!(thr_res.hits.len() < 4 && !thr_res.hits.is_empty());
        assert!(thr_res.hits.iter().all(|h| h.score >= thresh));
    }

    let f64_store = VerifiedStore::options()
        .name("f64")
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    f64_store
        .upsert(vec![
            UpsertRecord::<f64>::new(vec![1.0, 0.0, 0.0, 0.0])
                .with_id(rid("d1"))
                .with_doc_id("p1"),
            UpsertRecord::<f64>::new(vec![0.8, 0.6, 0.0, 0.0])
                .with_id(rid("d2"))
                .with_doc_id("p2"),
            UpsertRecord::<f64>::new(vec![0.0, 1.0, 0.0, 0.0])
                .with_id(rid("d3"))
                .with_doc_id("p3"),
        ])
        .unwrap();

    let r64 = f64_store
        .search(
            &[1.0, 0.0, 0.0, 0.0],
            &SearchOptions::default()
                .with_k(2)
                .with_allowed_ids(rids(["d2", "d3"])),
        )
        .unwrap();
    assert_eq!(r64.hits.len(), 2);
    assert_eq!(r64.hits[0].id, rid("d2"));

    let r_doc = f64_store
        .search(
            &[1.0, 0.0, 0.0, 0.0],
            &SearchOptions::default()
                .with_k(2)
                .with_allowed_doc_ids(vec!["p3"]),
        )
        .unwrap();
    assert_eq!(r_doc.hits[0].id, rid("d3"));

    let batch = f64_store
        .search_rows(
            &[vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
            &SearchOptions::default().with_k(1),
        )
        .unwrap();
    assert_eq!(batch[0].hits[0].id, rid("d1"));
    assert_eq!(batch[1].hits[0].id, rid("d3"));

    let mmr = f64_store
        .search_mmr(
            &[1.0, 0.0, 0.0, 0.0],
            &mmr_of(&SearchOptions::default().with_k(2), 3, 0.5),
        )
        .unwrap();
    assert_eq!(mmr.hits.len(), 2);

    assert!(matches!(
        "bogus".parse::<Metric>(),
        Err(UltrafineError::InvalidParameter(_))
    ));
    assert_eq!("COSINE".parse::<Metric>().unwrap().to_string(), "cosine");
    assert_eq!("ip".parse::<Metric>().unwrap().as_str(), "dot");
    assert_eq!(" euclidean ".parse::<Metric>().unwrap().to_string(), "l2");

    let empty = VerifiedStore::options()
        .name("empty")
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    empty.compact().unwrap();
    assert!(empty.upsert::<f32>(vec![]).unwrap().is_empty());
    assert!(empty.upsert::<f64>(vec![]).unwrap().is_empty());
    assert!(
        empty
            .search(&[1.0, 2.0], &SearchOptions::default())
            .unwrap()
            .hits
            .is_empty()
    );
    assert_eq!(
        empty
            .search_rows(&[vec![1.0, 2.0]], &SearchOptions::default())
            .unwrap()
            .len(),
        1
    );
    assert!(
        empty
            .search_mmr(&[1.0, 2.0], &mmr_of(&SearchOptions::default(), 4, 0.5))
            .unwrap()
            .hits
            .is_empty()
    );
    assert_eq!(empty.delete_by_doc_id("none").unwrap(), 0);
    assert_eq!(
        empty
            .delete_by_filter(&FilterExpr::Wildcard { key: "x".into() })
            .unwrap(),
        0
    );

    let dedup_expand = VerifiedStore::options()
        .name("de")
        .dim(4)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let mut expand_recs = Vec::new();
    for i in 0..6 {
        expand_recs.push(
            UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0])
                .with_id(rid(format!("c{i}")))
                .with_doc_id("same_parent"),
        );
    }
    expand_recs.push(
        UpsertRecord::new(vec![0.0, 1.0, 0.0, 0.0])
            .with_id(rid("other"))
            .with_doc_id("other_parent"),
    );
    dedup_expand.upsert(expand_recs).unwrap();
    let d_res = dedup_expand
        .search(
            &[1.0, 0.0, 0.0, 0.0],
            &SearchOptions::default()
                .with_k(2)
                .with_dedup_by_doc_id(true),
        )
        .unwrap();
    assert_eq!(d_res.hits.len(), 2);

    assert!(matches!(
        f64_store.search(&[1.0, 0.0], &SearchOptions::default()),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.search(&[1.0, 0.0], &SearchOptions::default()),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.search_rows(&[vec![1.0, 0.0]], &SearchOptions::default()),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.search_mmr(&[1.0, 0.0], &mmr_of(&SearchOptions::default(), 2, 0.5)),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.update_vector(rid("d1"), &[1.0, 0.0]),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.upsert(vec![UpsertRecord::new(vec![1.0, 0.0])]),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.upsert(vec![UpsertRecord::<f64>::new(vec![1.0, 0.0])]),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
}

#[test]
fn component_store_manager_and_concurrent_rw_stress() {
    let tmp = TempDir::new().unwrap();
    let mgr = StoreManager::open(
        Some(tmp.path().to_path_buf()),
        VerifiedStore::options().mmap(false),
    )
    .unwrap();

    let col = mgr
        .create_collection("col_a", Some(32), Metric::Cosine)
        .unwrap();
    mgr.create_collection("col_b", Some(16), Metric::L2)
        .unwrap();
    assert_eq!(mgr.list_collections(), vec!["col_a", "col_b"]);
    assert_eq!(mgr.collection_info("col_a").unwrap().dim, Some(32));

    col.upsert(
        (0..20)
            .map(|i| {
                UpsertRecord::new(make_vec(32, 100 + i, 1.0))
                    .with_id(rid(format!("id_{i}")))
                    .with_payload(payload!({"i": i}))
            })
            .collect(),
    )
    .unwrap();
    assert_eq!(col.len(), 20);

    let shared: Arc<VerifiedStore> = col;
    std::thread::scope(|s| {
        for t in 0..4 {
            let st = Arc::clone(&shared);
            s.spawn(move || {
                for r in 0..10 {
                    if t == 0 {
                        let _ = st
                            .upsert(vec![
                                UpsertRecord::new(make_vec(32, 900 + r as u64, 1.0))
                                    .with_id(rid(format!("w_{r}")))
                                    .with_payload(payload!({"w": r})),
                            ])
                            .unwrap();
                    } else {
                        let res = st
                            .search(
                                &make_vec(32, (t * 10 + r) as u64, 1.0),
                                &SearchOptions::default().with_k(5),
                            )
                            .unwrap();
                        assert!(!res.hits.is_empty());
                    }
                }
            });
        }
    });

    drop(shared);
    drop(mgr);
    let mgr2 = StoreManager::open(
        Some(tmp.path().to_path_buf()),
        VerifiedStore::options().mmap(false),
    )
    .unwrap();
    assert_eq!(mgr2.list_collections(), vec!["col_a", "col_b"]);
    assert_eq!(mgr2.get_collection("col_a").unwrap().len(), 30);

    let reset_col = mgr2.reset_collection("col_a").unwrap();
    assert_eq!(reset_col.len(), 0);
    mgr2.delete_collection("col_b").unwrap();
    assert_eq!(mgr2.list_collections(), vec!["col_a"]);
    assert!(matches!(
        mgr2.get_collection("missing"),
        Err(UltrafineError::CollectionError(_))
    ));

    let _ = std::fs::create_dir_all(tmp.path().join("stray_not_a_store"));
    drop(reset_col);
    drop(mgr2);
    let mgr3 = StoreManager::open(
        Some(tmp.path().to_path_buf()),
        VerifiedStore::options().mmap(false),
    )
    .unwrap();
    assert_eq!(mgr3.list_collections(), vec!["col_a"]);
    let same = mgr3
        .create_collection("col_a", Some(32), Metric::Cosine)
        .unwrap();
    assert_eq!(same.len(), 0);
    assert!(matches!(
        mgr3.delete_collection("missing"),
        Err(UltrafineError::CollectionError(_))
    ));
    std::fs::remove_dir_all(tmp.path().join("col_a")).unwrap();
    mgr3.delete_collection("col_a").unwrap();

    let mem_mgr = StoreManager::open(None, VerifiedStore::options()).unwrap();
    mem_mgr
        .create_collection("mem_col", Some(4), Metric::Cosine)
        .unwrap();
    assert_eq!(mem_mgr.list_collections(), vec!["mem_col"]);
    mem_mgr.delete_collection("mem_col").unwrap();
    assert!(mem_mgr.list_collections().is_empty());

    let missing_base = StoreManager::open(
        Some(tmp.path().join("nonexistent_mgr_dir")),
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual),
    )
    .unwrap();
    assert!(missing_base.list_collections().is_empty());
}

#[test]
fn component_store_edge_paths_zero_f64_dedup_retry_and_metric_boundary() {
    let s = VerifiedStore::options()
        .name("mem_flags")
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    s.clear().unwrap();
    s.compact().unwrap();

    s.upsert(vec![
        UpsertRecord::<f64>::new(vec![0.0, 0.0, 0.0, 0.0])
            .with_id(rid("z0"))
            .with_doc_id("shared")
            .with_payload(payload!({"k": 1})),
        UpsertRecord::<f64>::new(vec![1.0, 0.0, 0.0, 0.0])
            .with_id(rid("u1"))
            .with_doc_id("shared")
            .with_payload(payload!({"k": 2})),
        UpsertRecord::<f64>::new(vec![0.0, 1.0, 0.0, 0.0])
            .with_id(rid("no_doc"))
            .with_payload(payload!({"k": 3})),
    ])
    .unwrap();
    let zres = s
        .search(&[0.0, 0.0, 0.0, 0.0], &SearchOptions::default())
        .unwrap();
    assert_eq!(zres.hits.len(), 3);
    assert_eq!(s.delete(&[rid("z0")]).unwrap(), 1);
    let doc_filtered = s
        .search(
            &[1.0, 0.0, 0.0, 0.0],
            &SearchOptions::default().with_allowed_doc_ids(vec!["shared"]),
        )
        .unwrap();
    assert_eq!(doc_filtered.hits.len(), 1);
    assert_eq!(doc_filtered.hits[0].id, rid("u1"));
    let mmr0 = s
        .search_mmr(
            &[1.0, 0.0, 0.0, 0.0],
            &mmr_of(&SearchOptions::default().with_k(0), 4, 0.5),
        )
        .unwrap();
    assert!(mmr0.hits.is_empty());
    s.compact().unwrap();

    // dedup_by_doc_id retry loop (target_fetch starts at 4*k = 8, doubles to 12)
    let dedup_store = VerifiedStore::options()
        .name("dedup")
        .dim(4)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let mut batch = Vec::new();
    for i in 0..10 {
        batch.push(
            UpsertRecord::new(vec![1.0, 0.01 * (i as f32), 0.0, 0.0])
                .with_id(rid(format!("p1_{i}")))
                .with_doc_id("p1"),
        );
    }
    batch.push(
        UpsertRecord::new(vec![0.0, 1.0, 0.0, 0.0])
            .with_id(rid("p2_0"))
            .with_doc_id("p2"),
    );
    dedup_store.upsert(batch).unwrap();
    let d_res = dedup_store
        .search(
            &[1.0, 0.0, 0.0, 0.0],
            &SearchOptions::default()
                .with_k(2)
                .with_dedup_by_doc_id(true),
        )
        .unwrap();
    assert_eq!(d_res.hits.len(), 2);
    assert_eq!(d_res.hits[0].doc_id.as_deref(), Some("p1"));
    assert_eq!(d_res.hits[1].doc_id.as_deref(), Some("p2"));

    for metric in [Metric::Dot, Metric::L2] {
        let mstore = VerifiedStore::options()
            .name("tie")
            .dim(32)
            .metric(metric)
            .in_memory()
            .unwrap();
        let recs: Vec<UpsertRecord> = (0..16)
            .map(|i| {
                let mut v = make_vec(32, 42, 1.0);
                v[0] += (i as f32) * 1e-6;
                UpsertRecord::new(v).with_id(rid(format!("t_{i}")))
            })
            .collect();
        mstore.upsert(recs).unwrap();
        let q = make_vec(32, 42, 1.0);
        let r_ord = mstore
            .search(&q, &SearchOptions::default().with_k(4))
            .unwrap();
        assert_eq!(r_ord.hits.len(), 4);
    }

    // Parallel Dot & L2 path (>= 8192 candidates) parity with sequential
    for metric in [Metric::Dot, Metric::L2] {
        let pstore = VerifiedStore::options()
            .name("par")
            .dim(32)
            .metric(metric)
            .in_memory()
            .unwrap();
        let recs: Vec<UpsertRecord> = (0..8200)
            .map(|i| {
                UpsertRecord::new(make_vec(32, i as u64 + 1, 1.0 + (i % 7) as f32 * 0.1))
                    .with_id(rid(format!("p_{i}")))
            })
            .collect();
        pstore.upsert(recs).unwrap();
        let q = make_vec(32, 9999, 1.0);
        let r_par = pstore
            .search(&q, &SearchOptions::default().with_k(5))
            .unwrap();
        let r_seq = pstore
            .search(&q, &SearchOptions::default().with_k(5).with_threads(INLINE))
            .unwrap();
        assert_eq!(r_par.hits, r_seq.hits);
        assert_eq!(r_par.cert, r_seq.cert);
    }
}

#[test]
fn dedup_without_doc_id_keys_on_id_and_f64_upsert_assigns_ids() {
    // Records without a doc_id dedup on their own id (all distinct, none dropped).
    let store = VerifiedStore::options()
        .name("nodoc")
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    store
        .upsert(vec![
            UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0]).with_id(rid("a")),
            UpsertRecord::new(vec![0.9, 0.1, 0.0, 0.0]).with_id(rid("b")),
        ])
        .unwrap();
    let res = store
        .search(
            &[1.0, 0.0, 0.0, 0.0],
            &SearchOptions::default()
                .with_k(2)
                .with_dedup_by_doc_id(true),
        )
        .unwrap();
    let ids: Vec<String> = res.hits.iter().map(|h| h.id.name()).collect();
    assert_eq!(ids, ["a", "b"]);

    // An f64 upsert without an id assigns a fresh, distinct, retrievable id per record.
    let f64_store = VerifiedStore::options()
        .name("autoid")
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let assigned = f64_store
        .upsert(vec![
            UpsertRecord::<f64>::new(vec![1.0, 0.0, 0.0, 0.0]),
            UpsertRecord::<f64>::new(vec![0.0, 1.0, 0.0, 0.0]),
        ])
        .unwrap();
    assert_eq!(assigned.len(), 2);
    assert_ne!(assigned[0], assigned[1]);
    assert!(
        assigned
            .iter()
            .all(|id| f64_store.get(*id).unwrap().is_some())
    );
}

/// Step 7 (store level): `search_batch` must equal a loop of `search` (hits, payloads, scores
/// and certificates) for every metric and option mix, including tombstones and refetch loops.
#[test]
fn store_search_batch_matches_single_query_search() {
    let dim = 48;
    let n = 2500;
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let store = VerifiedStore::options()
            .name("batch")
            .dim(dim)
            .metric(metric)
            .in_memory()
            .unwrap();
        let records = (0..n)
            .map(|i| {
                UpsertRecord::new(make_vec(dim, i as u64 + 1, 1.0 + (i % 5) as f32))
                    .with_id(rid(format!("id{i}")))
                    .with_doc_id(format!("doc{}", i / 3))
                    .with_payload(payload!({"g": i % 4}))
            })
            .collect();
        store.upsert(records).unwrap();
        let dead: Vec<String> = (0..n).step_by(7).map(|i| format!("id{i}")).collect();
        store.delete(&rids(&dead)).unwrap();

        let queries: Vec<Vec<f32>> = (0..9).map(|i| make_vec(dim, 9000 + i, 1.0)).collect();
        let filter = FilterExpr::eq("g", json!(1));
        let option_sets = [
            SearchOptions::default().with_k(10),
            SearchOptions::default()
                .with_k(5)
                .with_filter(filter.clone()),
            SearchOptions::default()
                .with_k(8)
                .with_dedup_by_doc_id(true),
            SearchOptions::default()
                .with_k(20)
                .with_score_threshold(0.1),
            SearchOptions::default()
                .with_k(4)
                .with_allowed_ids(rids((0..200).map(|i| format!("id{i}")))),
            SearchOptions::default().with_k(0),
        ];
        for opts in &option_sets {
            for qs in [&queries[..1], &queries[..]] {
                let batch = store.search_rows(qs, opts).unwrap();
                assert_eq!(batch.len(), qs.len());
                for (q, got) in qs.iter().zip(&batch) {
                    let want = store.search(q, opts).unwrap();
                    assert_eq!(got.hits, want.hits, "{metric:?} {opts:?}");
                    assert_eq!(got.cert, want.cert, "{metric:?} {opts:?}");
                }
            }
        }
        // A bad query anywhere in the batch fails the whole batch.
        let mut bad = queries.clone();
        bad[3][1] = f32::NAN;
        assert!(store.search_rows(&bad, &option_sets[0]).is_err());
    }
}

/// `search_batch_filters`: queries grouped by filter (small groups side by side on one thread
/// each, large and unfiltered groups on the whole budget) return exactly what `search` returns
/// for each query with its own filter, in input order, on a pool and inline.
#[test]
fn search_batch_filters_equals_search_per_query() {
    use std::num::NonZeroUsize;
    use ultrafine_vec::{FieldIndexType, ThreadBudget};
    let dim = 32;
    let n = 30_000;
    for budget in [
        ThreadBudget::new(NonZeroUsize::new(4)).unwrap(),
        ThreadBudget::Inline,
    ] {
        let store = VerifiedStore::options()
            .name("f")
            .dim(dim)
            .metric(Metric::Cosine)
            .threads(budget)
            .in_memory()
            .unwrap();
        store
            .create_payload_index("g", FieldIndexType::Integer)
            .unwrap();
        store
            .create_payload_index("t", FieldIndexType::Integer)
            .unwrap();
        let recs: Vec<UpsertRecord> = (0..n)
            .map(|i| {
                UpsertRecord::new(make_vec(dim, i as u64 + 1, 1.0))
                    .with_id(rid(format!("r{i}")))
                    .with_payload(payload!({"g": i % 100, "t": i % 2}))
            })
            .collect();
        store.upsert(recs).unwrap();
        // 300 records per `g` value (small groups), 15,000 per `t` value (large), unfiltered.
        let filter = |i: usize| match i % 5 {
            0 => None,
            1 | 2 => Some(FilterExpr::eq("g", json!(i % 7))),
            3 => Some(FilterExpr::eq("t", json!(i % 2))),
            _ => Some(FilterExpr::eq("g", json!(50 + i % 3))),
        };
        for nq in [1, 7, 64, 256] {
            let queries: Vec<Vec<f32>> = (0..nq)
                .map(|i| make_vec(dim, 1_000_000 + i as u64, 1.0))
                .collect();
            let filters: Vec<Option<FilterExpr>> = (0..nq).map(filter).collect();
            let opts = SearchOptions::default().with_k(10);
            let got = store
                .search_rows_filters(&queries, &filters, &opts)
                .unwrap();
            assert_eq!(got.len(), nq);
            for (i, r) in got.iter().enumerate() {
                let want = store
                    .search(
                        &queries[i],
                        &opts
                            .clone()
                            .with_filter(filters[i].clone())
                            .with_threads(INLINE),
                    )
                    .unwrap();
                let key = |h: &[ultrafine_vec::StoreSearchHit]| -> Vec<(String, u64)> {
                    h.iter()
                        .map(|h| (h.id.name(), h.raw_score.to_bits()))
                        .collect()
                };
                assert_eq!(key(&r.hits), key(&want.hits), "nq {nq} query {i}");
                assert_eq!(r.hits.len(), 10, "nq {nq} query {i}");
            }
        }
        let q = vec![make_vec(dim, 9, 1.0)];
        assert!(
            store
                .search_rows_filters(&q, &[], &SearchOptions::default())
                .is_err()
        );
        let with_filter = SearchOptions::default().with_filter(filter(1));
        assert!(
            store
                .search_rows_filters(&q, &[None], &with_filter)
                .is_err()
        );
    }
}

#[test]
fn search_batch_filters_empty_unindexed_and_f64() {
    use ultrafine_vec::FieldIndexType;

    let empty = VerifiedStore::in_memory(None, Metric::Cosine).unwrap();
    let q_f64 = vec![vec![1.0f64, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
    let f_pair = vec![None, Some(FilterExpr::eq("tag", json!("a")))];
    let res_empty = empty
        .search_rows_filters(&q_f64, &f_pair, &SearchOptions::default())
        .unwrap();
    assert_eq!(res_empty.len(), 2);
    assert!(res_empty.iter().all(|r| r.hits.is_empty()));
    let q_f32 = vec![vec![1.0f32, 0.0, 0.0, 0.0]; 2];
    let res_f32 = empty
        .search_rows_filters(&q_f32, &f_pair, &SearchOptions::default())
        .unwrap();
    assert_eq!(res_f32.len(), 2);
    assert!(res_f32.iter().all(|r| r.hits.is_empty()));

    let store = VerifiedStore::in_memory(Some(8), Metric::Cosine).unwrap();
    assert!(
        store
            .search_batch_filters::<f64>(&[], 8, &[], &SearchOptions::default())
            .unwrap()
            .is_empty()
    );
    assert!(
        store
            .search_batch_filters::<f32>(&[], 8, &[], &SearchOptions::default())
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        store.search(&[1.0f32; 5], &SearchOptions::default()),
        Err(UltrafineError::DimMismatch {
            expected: 8,
            got: 5
        })
    ));

    let recs: Vec<UpsertRecord<f64>> = (0..60)
        .map(|i| {
            UpsertRecord::<f64>::new(
                make_vec(8, i as u64 + 10, 1.0)
                    .into_iter()
                    .map(f64::from)
                    .collect(),
            )
            .with_id(rid(format!("r{i}")))
            .with_payload(payload!({
                "tag": if i % 2 == 0 { "a" } else { "b" },
                "bucket": i % 5,
            }))
        })
        .collect();
    store.upsert(recs).unwrap();
    assert!(store.list_payload_indexes().is_empty());

    let queries: Vec<Vec<f64>> = (0..5)
        .map(|i| {
            make_vec(8, 500 + i, 1.0)
                .into_iter()
                .map(f64::from)
                .collect()
        })
        .collect();
    let filters = vec![
        None,
        Some(FilterExpr::eq("tag", json!("a"))),
        None,
        Some(FilterExpr::eq("tag", json!("a"))),
        Some(FilterExpr::eq("bucket", json!(3))),
    ];
    let opts = SearchOptions::default().with_k(5);
    let batch = store
        .search_rows_filters(&queries, &filters, &opts)
        .unwrap();
    assert_eq!(
        store.list_payload_indexes(),
        vec![
            ("bucket".to_string(), FieldIndexType::Integer),
            ("tag".to_string(), FieldIndexType::Keyword),
        ]
    );
    for (i, res) in batch.iter().enumerate() {
        let single = store
            .search(&queries[i], &opts.clone().with_filter(filters[i].clone()))
            .unwrap();
        let ids = |hits: &[ultrafine_vec::StoreSearchHit]| -> Vec<(String, u64)> {
            hits.iter()
                .map(|h| (h.id.name(), h.raw_score.to_bits()))
                .collect()
        };
        assert_eq!(ids(&res.hits), ids(&single.hits));
    }
}

#[test]
fn d089_masked_scan_matches_compacted_across_metrics_and_entrypoints() {
    use std::num::NonZeroUsize;
    use ultrafine_vec::{EXPIRES_AT_KEY, ManualClock, SparseVector, ThreadBudget};

    let tmp = TempDir::new().unwrap();
    let dim = 64;

    let hit_sig = |r: &ultrafine_vec::StoreSearchResult| {
        (
            r.hits
                .iter()
                .map(|h| (h.id.name(), h.score.to_bits(), h.raw_score.to_bits()))
                .collect::<Vec<_>>(),
            r.cert.clone(),
        )
    };

    let hy_sig = |r: &ultrafine_vec::HybridSearchResult| {
        (
            r.hits
                .iter()
                .map(|h| (h.id.name(), h.score.to_bits()))
                .collect::<Vec<_>>(),
            r.cert.clone(),
        )
    };

    let make_rec = |i: usize, ttl: Option<u64>, with_sparse: bool| {
        let mut payload = payload!({"grp": if i.is_multiple_of(5) { "g0" } else { "g1" }});
        if let Some(t) = ttl {
            payload[EXPIRES_AT_KEY] = json!(t);
        }
        let sparse = with_sparse.then(|| {
            SparseVector::new(
                vec![(i % 7) as u32, ((i * 3) % 11 + 10) as u32],
                vec![((i % 5) + 1) as u16, 3],
            )
            .unwrap()
        });
        UpsertRecord::new(make_vec(dim, i as u64 + 1, 1.0 + (i % 4) as f32 * 0.25))
            .with_id(rid(format!("id_{i:05}")))
            .with_doc_id(format!("doc_{:05}", i / 2))
            .with_payload(payload)
            .with_sparse(sparse)
    };

    // Exercise Cosine (with sparse), Dot, and L2 across:
    // - 5% tombstones (>= 50% live -> DeadMask, expired = None)
    // - 5% tombstones + 10% expired (>= 50% live -> DeadMask, expired = Some)
    // - exact 50% boundary (live + unexpired = n / 2 -> DeadMask)
    // - < 50% visible (60% deleted/expired -> Slots fallback)
    // - 0% visible (all expired -> empty result with total_docs = 0)
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let n = 120usize;
        let clock = Arc::new(ManualClock::new(50));
        let store_dir = tmp.path().join(format!("live_{metric:?}"));
        let store = VerifiedStore::options()
            .name(format!("live_{metric:?}"))
            .dim(dim)
            .metric(metric)
            .threads(ThreadBudget::new(NonZeroUsize::new(2)).unwrap())
            .open_or_create(&store_dir)
            .unwrap();
        store.set_clock(clock.clone());

        let with_sparse = metric == Metric::Cosine;
        let recs: Vec<_> = (0..n)
            .map(|i| {
                let ttl = if i % 10 == 3 {
                    Some(100)
                } else if i % 4 == 2 {
                    Some(200)
                } else {
                    Some(1000)
                };
                make_rec(i, ttl, with_sparse)
            })
            .collect();
        store.upsert(recs).unwrap();

        let queries: Vec<Vec<f32>> = (0..4).map(|q| make_vec(dim, 9000 + q, 1.0)).collect();
        let filters = vec![None, Some(FilterExpr::eq("grp", json!("g0"))), None, None];
        let opts = SearchOptions::default().with_k(6);

        let check_against_compacted = |tag: &str, snap_idx: usize| {
            let ref_dir = tmp.path().join(format!("ref_{metric:?}_{snap_idx}"));
            store.snapshot(&ref_dir).unwrap();
            let ref_store = VerifiedStore::options()
                .threads(ThreadBudget::Inline)
                .load(&ref_dir)
                .unwrap();
            ref_store.set_clock(clock.clone());
            ref_store.purge_expired().unwrap();
            ref_store.compact().unwrap();
            assert_eq!(store.len(), ref_store.len(), "{tag}");

            assert_eq!(
                hit_sig(&store.search(&queries[0], &opts).unwrap()),
                hit_sig(&ref_store.search(&queries[0], &opts).unwrap()),
                "single search {metric:?} {tag}"
            );
            let got_b: Vec<_> = store
                .search_rows(&queries, &opts)
                .unwrap()
                .iter()
                .map(hit_sig)
                .collect();
            let want_b: Vec<_> = ref_store
                .search_rows(&queries, &opts)
                .unwrap()
                .iter()
                .map(hit_sig)
                .collect();
            assert_eq!(got_b, want_b, "batch search {metric:?} {tag}");

            let got_bf: Vec<_> = store
                .search_rows_filters(&queries, &filters, &opts)
                .unwrap()
                .iter()
                .map(hit_sig)
                .collect();
            let want_bf: Vec<_> = ref_store
                .search_rows_filters(&queries, &filters, &opts)
                .unwrap()
                .iter()
                .map(hit_sig)
                .collect();
            assert_eq!(got_bf, want_bf, "batch filters {metric:?} {tag}");

            if metric == Metric::Cosine {
                let sp_q = SparseVector::new(vec![0, 3, 12], vec![2, 4, 1]).unwrap();
                let hy_got = store
                    .search_hybrid(&queries[0], &sp_q, &hybrid_of(&opts, 2, 1))
                    .unwrap();
                let hy_want = ref_store
                    .search_hybrid(&queries[0], &sp_q, &hybrid_of(&opts, 2, 1))
                    .unwrap();
                assert_eq!(hy_sig(&hy_got), hy_sig(&hy_want), "hybrid {tag}");

                let mmr_got = store
                    .search_mmr(&queries[0], &mmr_of(&opts, 15, 0.5))
                    .unwrap();
                let mmr_want = ref_store
                    .search_mmr(&queries[0], &mmr_of(&opts, 15, 0.5))
                    .unwrap();
                assert_eq!(hit_sig(&mmr_got), hit_sig(&mmr_want), "mmr {tag}");

                let sp_got = store.search_sparse(&sp_q, &sparse_of(&opts)).unwrap();
                let sp_want = ref_store.search_sparse(&sp_q, &sparse_of(&opts)).unwrap();
                assert_eq!(
                    sp_got
                        .hits
                        .iter()
                        .map(|h| (&h.id, h.score))
                        .collect::<Vec<_>>(),
                    sp_want
                        .hits
                        .iter()
                        .map(|h| (&h.id, h.score))
                        .collect::<Vec<_>>(),
                    "sparse {tag}"
                );
                assert_eq!(sp_got.stats.ties_beyond_k, sp_want.stats.ties_beyond_k);
            }
        };

        // 1) 5% tombstones, 0 expired
        let del1: Vec<String> = (0..6).map(|i| format!("id_{:05}", i * 17)).collect();
        store.delete(&rids(&del1)).unwrap();
        check_against_compacted("5pct_tombstones", 1);

        // 2) Add TTL expiry (~10% expired alongside tombstones -> ~85% visible)
        clock.set(150);
        check_against_compacted("tombstones_plus_ttl", 2);

        // 3) Exact 50% boundary (visible == 60 of 120)
        let extra_need = store.len() - 60;
        let del_exact: Vec<String> = (0..n)
            .map(|i| format!("id_{i:05}"))
            .filter(|id| store.get(rid(id)).unwrap().is_some())
            .take(extra_need)
            .collect();
        store.delete(&rids(&del_exact)).unwrap();
        assert_eq!(store.len(), 60);
        check_against_compacted("exact_50pct", 3);

        // 4) Below 50% visible via additional TTL expiration (~30 left -> Slots fallback)
        clock.set(250);
        assert!(store.len() * 2 < n);
        check_against_compacted("below_50pct_ttl_slots", 4);

        // 5) 0% visible when n > 0 (all remaining expired)
        clock.set(2000);
        assert_eq!(store.len(), 0);
        check_against_compacted("zero_visible", 5);
    }

    // Parallel scan (> SCAN_PAR_MIN_DOCS = 8192) with an entire leading chunk dead (0..2500
    // tombstoned plus sparse TTL expiry in the tail, > 50% visible overall).
    let n_par = 9000usize;
    let par_clock = Arc::new(ManualClock::new(10));
    let par_dir = tmp.path().join("par_dead_lead");
    let par_store = VerifiedStore::options()
        .name("par")
        .dim(dim)
        .metric(Metric::Cosine)
        .threads(ThreadBudget::new(NonZeroUsize::new(4)).unwrap())
        .open_or_create(&par_dir)
        .unwrap();
    par_store.set_clock(par_clock.clone());
    let par_recs: Vec<_> = (0..n_par)
        .map(|i| make_rec(i, i.is_multiple_of(9).then_some(50), true))
        .collect();
    par_store.upsert(par_recs).unwrap();
    let dead_lead: Vec<String> = (0..2500).map(|i| format!("id_{i:05}")).collect();
    par_store.delete(&rids(&dead_lead)).unwrap();
    par_clock.set(60); // ~5778 visible (>= 50% of 9000)

    let ref_par_dir = tmp.path().join("ref_par_dead_lead");
    par_store.snapshot(&ref_par_dir).unwrap();
    let ref_par = VerifiedStore::options()
        .threads(ThreadBudget::Inline)
        .load(&ref_par_dir)
        .unwrap();
    ref_par.set_clock(par_clock);
    ref_par.purge_expired().unwrap();
    ref_par.compact().unwrap();

    let par_opts = SearchOptions::default().with_k(10);
    let par_qs: Vec<Vec<f32>> = (0..3).map(|q| make_vec(dim, 4200 + q, 1.0)).collect();
    assert_eq!(
        hit_sig(&par_store.search(&par_qs[0], &par_opts).unwrap()),
        hit_sig(&ref_par.search(&par_qs[0], &par_opts).unwrap()),
        "parallel DeadMask single search"
    );
    let par_got: Vec<_> = par_store
        .search_rows(&par_qs, &par_opts)
        .unwrap()
        .iter()
        .map(hit_sig)
        .collect();
    let par_want: Vec<_> = ref_par
        .search_rows(&par_qs, &par_opts)
        .unwrap()
        .iter()
        .map(hit_sig)
        .collect();
    assert_eq!(par_got, par_want, "parallel DeadMask batch search");

    let sp_q = SparseVector::new(vec![1, 5, 11], vec![1, 1, 2]).unwrap();
    let hy_got = par_store
        .search_hybrid(&par_qs[0], &sp_q, &hybrid_of(&par_opts, 1, 1))
        .unwrap();
    let hy_want = ref_par
        .search_hybrid(&par_qs[0], &sp_q, &hybrid_of(&par_opts, 1, 1))
        .unwrap();
    assert_eq!(
        hy_sig(&hy_got),
        hy_sig(&hy_want),
        "parallel DeadMask hybrid"
    );
}

#[test]
fn d090_bulk_upsert_matches_serial_across_types_alignment_and_threads() {
    use std::num::NonZeroUsize;
    use ultrafine_vec::{ExactRecord, FieldIndexType, SparseVector, ThreadBudget};

    let tmp = TempDir::new().unwrap();
    let dim = 48usize;
    let init_n = 5usize; // non-tile-aligned start (5 % 16 != 0)
    let bulk_n = 520usize; // >= BULK_PAR_MIN_DOCS (256), covers lead + parallel aligned tiles

    let make_f32_rec = |idx: usize, id: &str, tag: usize| -> UpsertRecord {
        let vector = if idx == 17 {
            vec![0.0; dim]
        } else {
            make_vec(dim, 7000 + idx as u64, 1.0)
        };
        let sparse = idx
            .is_multiple_of(11)
            .then(|| SparseVector::new(vec![1, (idx % 17) as u32 + 2], vec![2, 5]).unwrap());
        UpsertRecord::new(vector)
            .with_id(rid(id))
            .with_doc_id(format!("doc_{}", idx % 40))
            .with_payload(payload!({"tag": tag, "grp": idx % 7}))
            .with_sparse(sparse)
    };

    let make_init: Vec<_> = (0..init_n)
        .map(|i| make_f32_rec(i, &format!("init_{i}"), i))
        .collect();
    let mut bulk_f32 = Vec::with_capacity(bulk_n);
    for i in 0..bulk_n {
        let id = match i {
            // Overwrite a pre-existing record and duplicate an ID within the same bulk batch.
            30 => "init_2".to_string(),
            290 => "bulk_0120".to_string(),
            _ => format!("bulk_{i:04}"),
        };
        bulk_f32.push(make_f32_rec(init_n + i, &id, init_n + i));
    }

    let serial_dir = tmp.path().join("serial");
    let bulk_inline_dir = tmp.path().join("bulk_inline");
    let bulk_pool_dir = tmp.path().join("bulk_pool");

    let serial = VerifiedStore::options()
        .name("d090")
        .dim(dim)
        .metric(Metric::Cosine)
        .threads(ThreadBudget::Inline)
        .open_or_create(&serial_dir)
        .unwrap();
    let bulk_inline = VerifiedStore::options()
        .name("d090")
        .dim(dim)
        .metric(Metric::Cosine)
        .threads(ThreadBudget::Inline)
        .open_or_create(&bulk_inline_dir)
        .unwrap();
    let bulk_pool = VerifiedStore::options()
        .name("d090")
        .dim(dim)
        .metric(Metric::Cosine)
        .threads(ThreadBudget::new(NonZeroUsize::new(4)).unwrap())
        .open_or_create(&bulk_pool_dir)
        .unwrap();

    for s in [&serial, &bulk_inline, &bulk_pool] {
        s.create_payload_index("tag", FieldIndexType::Integer)
            .unwrap();
        s.upsert(make_init.clone()).unwrap();
        // Force an initial persisted checkpoint (`Mmap`) + search to initialize `max_rd` before bulk push.
        s.checkpoint().unwrap();
        let _ = s
            .search(&make_vec(dim, 999, 1.0), &SearchOptions::default())
            .unwrap();
    }

    for rec in bulk_f32.iter().cloned() {
        serial.upsert(vec![rec]).unwrap();
    }
    let ids_inline = bulk_inline.upsert(bulk_f32.clone()).unwrap();
    let ids_pool = bulk_pool.upsert(bulk_f32.clone()).unwrap();
    assert_eq!(ids_inline.len(), bulk_n);
    assert_eq!(ids_pool, ids_inline);

    // Search + state_hash + WAL replay parity.
    let q = make_vec(dim, 8888, 1.0);
    let opts = SearchOptions::default().with_k(12);
    let want = serial.search(&q, &opts).unwrap();
    assert_eq!(
        bulk_inline.state_hash(None).unwrap(),
        serial.state_hash(None).unwrap()
    );
    assert_eq!(
        bulk_pool.state_hash(None).unwrap(),
        serial.state_hash(None).unwrap()
    );
    assert_eq!(bulk_pool.search(&q, &opts).unwrap().cert, want.cert);
    assert_eq!(
        bulk_inline
            .list_page(None, 600, None, true)
            .unwrap()
            .records
            .len(),
        serial
            .list_page(None, 600, None, true)
            .unwrap()
            .records
            .len()
    );

    // Drop and reopen `bulk_pool` from WAL to verify WAL order on disk reproduces identical state.
    let expected_hash = serial.state_hash(None).unwrap();
    drop(bulk_pool);
    let reopened = VerifiedStore::options()
        .name("d090")
        .metric(Metric::Cosine)
        .open_or_create(&bulk_pool_dir)
        .unwrap();
    assert_eq!(reopened.state_hash(None).unwrap(), expected_hash);

    // Also exercise auto-UUID ids + f64 bulk path (`UpsertRecord<f64>`) + exact bulk path (`upsert_exact`)
    // with `Pool(4)` against `Inline`.
    let bulk_f64: Vec<UpsertRecord<f64>> = (0..300)
        .map(|i| {
            let mut o = UpsertRecord::<f64>::new(
                make_vec(dim, 12_000 + i as u64, 1.0)
                    .into_iter()
                    .map(f64::from)
                    .collect(),
            )
            .with_payload(payload!({"f64": i}));
            o.id = (i % 3 != 0).then(|| rid(format!("f64_{i:04}")));
            o
        })
        .collect();
    let f64_pool = VerifiedStore::options()
        .dim(dim)
        .metric(Metric::Dot)
        .threads(ThreadBudget::new(NonZeroUsize::new(4)).unwrap())
        .in_memory()
        .unwrap();
    let f64_in = VerifiedStore::options()
        .dim(dim)
        .metric(Metric::Dot)
        .threads(ThreadBudget::Inline)
        .in_memory()
        .unwrap();
    // Assign deterministic IDs to both so state_hash matches.
    let mut f64_det = bulk_f64.clone();
    for (i, rec) in f64_det.iter_mut().enumerate() {
        if rec.id.is_none() {
            rec.id = Some(rid(format!("auto_{i}")));
        }
    }
    f64_pool.upsert(f64_det.clone()).unwrap();
    f64_in.upsert(f64_det).unwrap();
    assert_eq!(
        f64_pool.state_hash(None).unwrap(),
        f64_in.state_hash(None).unwrap()
    );

    // Unnamed ids of an f64 upsert get unique UUIDs.
    let rand_ids = f64_in.upsert(bulk_f64[..4].to_vec()).unwrap();
    assert_eq!(rand_ids.len(), 4);
    assert_ne!(rand_ids[0], rand_ids[3]);

    // Export page -> `upsert_exact` (300+ records >= 256) into fresh store preserves search results and cert.
    let page = serial.list_page(None, 600, None, true).unwrap();
    let exact_recs: Vec<ExactRecord> = page
        .records
        .into_iter()
        .zip(page.vectors.unwrap())
        .zip(page.sparse.unwrap())
        .map(|((r, v), sp)| {
            let mut o = ExactRecord::new(r.id, v)
                .with_payload(r.payload)
                .with_sparse(sp);
            o.doc_id = r.doc_id;
            o
        })
        .collect();
    let exact_pool = VerifiedStore::options()
        .dim(dim)
        .metric(Metric::Cosine)
        .threads(ThreadBudget::new(NonZeroUsize::new(4)).unwrap())
        .in_memory()
        .unwrap();
    exact_pool.upsert_exact(exact_recs).unwrap();
    let exact_hit = exact_pool.search(&q, &opts).unwrap();
    assert_eq!(exact_hit.cert, want.cert);
    let exact_ids: Vec<String> = exact_hit.hits.into_iter().map(|h| h.id.name()).collect();
    let want_ids: Vec<String> = want.hits.into_iter().map(|h| h.id.name()).collect();
    assert_eq!(exact_ids, want_ids);

    // Error atomicity on >= 256 batches: dim mismatch, non-finite vector, and invalid expiry late in batch.
    let pre_err_hash = bulk_inline.state_hash(None).unwrap();
    let pre_err_len = bulk_inline.len();

    let mut bad_dim = bulk_f32[..260].to_vec();
    bad_dim[255].vector.pop();
    assert!(matches!(
        bulk_inline.upsert(bad_dim),
        Err(UltrafineError::DimMismatch { .. })
    ));

    let mut bad_nan = bulk_f32[..260].to_vec();
    bad_nan[257].vector[0] = f32::NAN;
    assert!(matches!(
        bulk_inline.upsert(bad_nan),
        Err(UltrafineError::NonFiniteVector { .. })
    ));

    let mut bad_ttl = bulk_f32[..260].to_vec();
    bad_ttl[259].payload = payload!({"expires_at_ms": "bad"});
    assert!(matches!(
        bulk_inline.upsert(bad_ttl),
        Err(UltrafineError::InvalidParameter(_))
    ));

    assert_eq!(bulk_inline.len(), pre_err_len);
    assert_eq!(bulk_inline.state_hash(None).unwrap(), pre_err_hash);
}

#[test]
fn d090_tile_parallel_compact_matches_inline_and_aligned_fast_path() {
    use std::num::NonZeroUsize;
    use ultrafine_vec::ThreadBudget;
    use ultrafine_vec::engine::VerifiedIndex;

    let tmp = TempDir::new().unwrap();
    let dim = 48usize;
    let n = 600usize; // > BULK_PAR_MIN_DOCS (256)
    let recs: Vec<UpsertRecord> = (0..n)
        .map(|i| {
            UpsertRecord::new(make_vec(dim, 20_000 + i as u64, 1.0))
                .with_id(rid(format!("c_{i:04}")))
                .with_doc_id(format!("d_{}", i % 50))
                .with_payload(payload!({"i": i}))
        })
        .collect();

    // Case A: delete only from the tail (leading tiles stay aligned `[0..16], [16..32], ...` -> aligned fast path).
    // Case B: delete scattered middle slots too -> lane-copy path alongside aligned leading tiles.
    let mut del_tail: Vec<String> = (512..560).map(|i| format!("c_{i:04}")).collect();
    let mut del_scattered = vec![
        "c_0035".to_string(),
        "c_0111".to_string(),
        "c_0260".to_string(),
    ];
    del_scattered.append(&mut del_tail.clone());
    del_tail.sort();

    for (label, deletes) in [
        ("tail_aligned", del_tail),
        ("scattered_mixed", del_scattered),
    ] {
        let dir_in = tmp.path().join(format!("{label}_in"));
        let dir_par = tmp.path().join(format!("{label}_par"));
        let s_in = VerifiedStore::options()
            .name(label)
            .dim(dim)
            .metric(Metric::Cosine)
            .threads(ThreadBudget::Inline)
            .open_or_create(&dir_in)
            .unwrap();
        let s_par = VerifiedStore::options()
            .name(label)
            .dim(dim)
            .metric(Metric::Cosine)
            .threads(ThreadBudget::new(NonZeroUsize::new(4)).unwrap())
            .open_or_create(&dir_par)
            .unwrap();

        s_in.upsert(recs.clone()).unwrap();
        s_par.upsert(recs.clone()).unwrap();
        s_in.delete(&rids(&deletes)).unwrap();
        s_par.delete(&rids(&deletes)).unwrap();

        let q = make_vec(dim, 31_337, 1.0);
        let opts = SearchOptions::default().with_k(10);
        let before = s_in.search(&q, &opts).unwrap();

        s_in.compact().unwrap();
        s_par.compact().unwrap();

        assert_eq!(
            s_par.state_hash(None).unwrap(),
            s_in.state_hash(None).unwrap()
        );
        let after_in = s_in.search(&q, &opts).unwrap();
        let after_par = s_par.search(&q, &opts).unwrap();
        assert_eq!(after_in.cert.total_docs, before.cert.total_docs);
        assert_eq!(after_par.cert, after_in.cert);
        let ids_in: Vec<String> = after_in.hits.iter().map(|h| h.id.name()).collect();
        let ids_par: Vec<String> = after_par.hits.iter().map(|h| h.id.name()).collect();
        assert_eq!(ids_par, ids_in);

        // In-memory store compaction under `Inline` vs `Pool(4)`.
        let mem_in = VerifiedStore::options()
            .dim(dim)
            .metric(Metric::L2)
            .threads(ThreadBudget::Inline)
            .in_memory()
            .unwrap();
        let mem_par = VerifiedStore::options()
            .dim(dim)
            .metric(Metric::L2)
            .threads(ThreadBudget::new(NonZeroUsize::new(4)).unwrap())
            .in_memory()
            .unwrap();
        mem_in.upsert(recs.clone()).unwrap();
        mem_par.upsert(recs.clone()).unwrap();
        mem_in.delete(&rids(&deletes)).unwrap();
        mem_par.delete(&rids(&deletes)).unwrap();
        mem_in.compact().unwrap();
        mem_par.compact().unwrap();
        assert_eq!(
            mem_par.state_hash(None).unwrap(),
            mem_in.state_hash(None).unwrap()
        );
    }

    // Also exercise public `VerifiedIndex::compact_in_memory` and `compact_streaming_to_dir` directly.
    let flat_f32: Vec<f32> = (0..320)
        .flat_map(|i| make_vec(dim, 50_000 + i, 1.0))
        .collect();
    let idx = VerifiedIndex::from_f32_in_memory(dim, &flat_f32).unwrap();
    let live: Vec<usize> = (0..300).filter(|&i| i != 41 && i != 200).collect();
    let cmp_mem = idx.compact_in_memory(&live).unwrap();
    let cmp_dir = idx
        .compact_streaming_to_dir(&live, &tmp.path().join("idx_dir"), true)
        .unwrap();
    assert_eq!(cmp_mem.len(), live.len());
    assert_eq!(cmp_dir.len(), live.len());
    // Out-of-range and repeated slots are errors, not panics.
    let out_dir = tmp.path().join("bad_dir");
    for (bad, want_dup) in [(vec![0, 320], false), (vec![5, 2, 5], true)] {
        for err in [
            idx.compact_in_memory(&bad).err().expect("rejected"),
            idx.compact_streaming_to_dir(&bad, &out_dir, false)
                .err()
                .expect("rejected"),
        ] {
            assert!(
                if want_dup {
                    matches!(err, UltrafineError::DuplicateAllowedId { id: 5 })
                } else {
                    matches!(
                        err,
                        UltrafineError::OutOfBoundsId {
                            id: 320,
                            n_docs: 320
                        }
                    )
                },
                "{err:?}"
            );
        }
    }
    assert!(!out_dir.exists());
}

/// D-091: When every live record has a unique dedup key (`doc_id.unwrap_or(id)`),
/// `dedup_by_doc_id: true` skips `4*k` overfetch (`cert.k == opts.k`) and matches
/// `dedup_by_doc_id: false` bit-for-bit; duplicates, mixed `Some`/`None` collisions,
/// and legacy manifests remain exact across updates, deletes, WAL replay, and compaction.
#[test]
fn d091_unique_doc_id_dedup_fast_path_and_transitions() {
    use std::num::NonZeroUsize;
    use ultrafine_vec::ThreadBudget;

    let dim = 24;
    let q = make_vec(dim, 999, 1.0);
    let q2 = make_vec(dim, 1000, 1.0);

    // 1. All-None and all-unique-Some across Cosine, Dot, L2 and TiePolicy variants.
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        for all_some in [false, true] {
            let store = VerifiedStore::options()
                .dim(dim)
                .metric(metric)
                .threads(ThreadBudget::new(NonZeroUsize::new(2)).unwrap())
                .in_memory()
                .unwrap();
            let mut recs: Vec<UpsertRecord> = (0..32)
                .map(|i| {
                    // Create ties by repeating vectors on i = 0,1,2.
                    let seed = if i < 3 { 7 } else { 100 + i as u64 };
                    {
                        let mut o =
                            UpsertRecord::new(make_vec(dim, seed, 1.0 + ((i % 4) as f32) * 0.1))
                                .with_id(rid(format!("rec_{i:02}")))
                                .with_payload(payload!({"g": i % 2}));
                        o.doc_id = all_some.then(|| format!("doc_{i:02}"));
                        o
                    }
                })
                .collect();
            recs[1].vector = recs[0].vector.clone();
            recs[2].vector = recs[0].vector.clone();
            store.upsert(recs).unwrap();

            for ties in [
                TiePolicy::Cut,
                TiePolicy::IncludeAll,
                TiePolicy::IncludeUpTo(5),
            ] {
                let off = SearchOptions::default().with_k(3).with_ties(ties);
                let on = off.clone().with_dedup_by_doc_id(true);
                let r_off = store.search(&q, &off).unwrap();
                let r_on = store.search(&q, &on).unwrap();
                assert_eq!(r_on.cert.k, 3, "{metric:?} all_some={all_some} {ties:?}");
                assert_eq!(r_on.cert.ties_beyond_k, r_off.cert.ties_beyond_k);
                let ids_off: Vec<_> = r_off
                    .hits
                    .iter()
                    .map(|h| (&h.id, h.score.to_bits(), h.raw_score.to_bits()))
                    .collect();
                let ids_on: Vec<_> = r_on
                    .hits
                    .iter()
                    .map(|h| (&h.id, h.score.to_bits(), h.raw_score.to_bits()))
                    .collect();
                assert_eq!(ids_on, ids_off);

                // Batch & batch_filters parity.
                let b_off = store.search_rows(&[q.clone(), q2.clone()], &off).unwrap();
                let b_on = store.search_rows(&[q.clone(), q2.clone()], &on).unwrap();
                assert_eq!(b_on.len(), 2);
                for (a, b) in b_on.iter().zip(b_off.iter()) {
                    assert_eq!(a.cert.k, 3);
                    assert_eq!(a.cert.ties_beyond_k, b.cert.ties_beyond_k);
                    let ha: Vec<_> = a.hits.iter().map(|h| (&h.id, h.score.to_bits())).collect();
                    let hb: Vec<_> = b.hits.iter().map(|h| (&h.id, h.score.to_bits())).collect();
                    assert_eq!(ha, hb);
                }
            }

            let filter = FilterExpr::eq("g", json!(1));
            let bf_off = store
                .search_rows_filters(
                    &[q.clone(), q2.clone()],
                    &[Some(filter.clone()), None],
                    &SearchOptions::default().with_k(4),
                )
                .unwrap();
            let bf_on = store
                .search_rows_filters(
                    &[q.clone(), q2.clone()],
                    &[Some(filter), None],
                    &SearchOptions::default()
                        .with_k(4)
                        .with_dedup_by_doc_id(true),
                )
                .unwrap();
            for (a, b) in bf_on.iter().zip(bf_off.iter()) {
                assert_eq!(a.cert.k, 4);
                let ha: Vec<_> = a.hits.iter().map(|h| (&h.id, h.score.to_bits())).collect();
                let hb: Vec<_> = b.hits.iter().map(|h| (&h.id, h.score.to_bits())).collect();
                assert_eq!(ha, hb);
            }

            // score_threshold + dedup_by_doc_id still enforces threshold and ties accurately.
            let thresh = store.search(&q, &SearchOptions::default()).unwrap().hits[2].score;
            let t_off = store
                .search(
                    &q,
                    &SearchOptions::default()
                        .with_k(5)
                        .with_score_threshold(thresh),
                )
                .unwrap();
            let t_on = store
                .search(
                    &q,
                    &SearchOptions::default()
                        .with_k(5)
                        .with_score_threshold(thresh)
                        .with_dedup_by_doc_id(true),
                )
                .unwrap();
            assert_eq!(
                t_on.hits
                    .iter()
                    .map(|h| (&h.id, h.score.to_bits()))
                    .collect::<Vec<_>>(),
                t_off
                    .hits
                    .iter()
                    .map(|h| (&h.id, h.score.to_bits()))
                    .collect::<Vec<_>>()
            );
            assert_eq!(t_on.cert.ties_beyond_k, t_off.cert.ties_beyond_k);
        }
    }

    // 2. Dynamic transitions: unique -> duplicate -> deleted duplicate -> mixed Some/None -> clear.
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("transitions");
    let store = VerifiedStore::options()
        .name("trans")
        .dim(4)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(&dir)
        .unwrap();
    let recs: Vec<UpsertRecord> = (0..12)
        .map(|i| {
            UpsertRecord::new(if i == 0 {
                vec![1.0, 0.0, 0.0, 0.0]
            } else {
                vec![0.1, (i as f32) * 0.1, 1.0, 0.0]
            })
            .with_id(rid(format!("id_{i}")))
            .with_doc_id(format!("doc_{i}"))
        })
        .collect();
    store.upsert(recs).unwrap();

    let dd_opts = SearchOptions::default()
        .with_k(2)
        .with_dedup_by_doc_id(true);
    let q4 = [1.0f32, 0.0, 0.0, 0.0];
    let unique_res = store.search(&q4, &dd_opts).unwrap();
    assert_eq!(unique_res.cert.k, 2, "fast-path before duplicates");

    // Insert a second chunk for doc_0.
    store
        .upsert(vec![
            UpsertRecord::new(vec![0.99, 0.1, 0.0, 0.0])
                .with_id(rid("id_0_chunk2"))
                .with_doc_id("doc_0"),
        ])
        .unwrap();
    let dup_res = store.search(&q4, &dd_opts).unwrap();
    assert_eq!(
        dup_res.cert.k, 8,
        "duplicate disables fast-path (4 * k = 8)"
    );
    assert_eq!(dup_res.hits.len(), 2);
    assert_eq!(dup_res.hits[0].doc_id.as_deref(), Some("doc_0"));
    assert_ne!(dup_res.hits[1].doc_id.as_deref(), Some("doc_0"));

    // Overwrite-delete removes the extra chunk -> fast-path restores.
    store.delete(&[rid("id_0_chunk2")]).unwrap();
    let restored = store.search(&q4, &dd_opts).unwrap();
    assert_eq!(
        restored.cert.k, 2,
        "fast-path restores after removing duplicate"
    );

    // A record without a doc id is in no group: it is kept beside others and leaves the fast path
    // on, before and after a compaction.
    store
        .upsert(vec![
            UpsertRecord::new(vec![0.99, 0.1, 0.0, 0.0]).with_id(rid("doc_0")),
        ])
        .unwrap();
    for _ in 0..2 {
        let res = store.search(&q4, &dd_opts).unwrap();
        assert_eq!(res.cert.k, 2);
        let got: Vec<_> = res
            .hits
            .iter()
            .map(|h| (h.id.name(), h.doc_id.is_some()))
            .collect();
        assert_eq!(got, [("id_0".into(), true), ("doc_0".into(), false)]);
        store.compact().unwrap();
    }
    store.delete(&[rid("doc_0")]).unwrap();

    // 3. A persisted duplicate still disables the fast path after a read-only open.
    store
        .upsert(vec![
            UpsertRecord::new(vec![0.98, 0.1, 0.0, 0.0])
                .with_id(rid("id_0_chunk3"))
                .with_doc_id("doc_0"),
        ])
        .unwrap();
    store.checkpoint().unwrap();
    store.close().unwrap();
    drop(store);

    let ro = VerifiedStore::options()
        .mmap(false)
        .open_readonly(&dir)
        .unwrap();
    let ro_res = ro.search(&q4, &dd_opts).unwrap();
    assert_eq!(ro_res.cert.k, 8);
    assert_eq!(ro_res.hits[0].doc_id.as_deref(), Some("doc_0"));
    assert_ne!(ro_res.hits[1].doc_id.as_deref(), Some("doc_0"));
    drop(ro);

    // WAL replay restores mixed/duplicate state; clear() restores fast-path.
    let rw = VerifiedStore::options().mmap(false).load(&dir).unwrap();
    assert_eq!(rw.search(&q4, &dd_opts).unwrap().cert.k, 8);
    rw.clear().unwrap();
    rw.upsert(vec![
        UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0])
            .with_id(rid("x0"))
            .with_doc_id("dx0"),
        UpsertRecord::new(vec![0.0, 1.0, 0.0, 0.0])
            .with_id(rid("x1"))
            .with_doc_id("dx1"),
    ])
    .unwrap();
    assert_eq!(rw.search(&q4, &dd_opts).unwrap().cert.k, 2);
}

/// Deleting the last record of a doc id drops its doc key, for records in the id Main and for
/// records written while a snapshot is held (the id Delta); a doc id shared by two records
/// keeps its key until both are gone. Model: `doc -> live ids`.
#[test]
fn delete_last_record_of_a_doc_id_in_main_and_delta() {
    let dim = 8;
    let store = VerifiedStore::in_memory(Some(dim), Metric::Cosine).unwrap();
    let doc = |i: usize| format!("d{}", if i.is_multiple_of(4) { i + 1 } else { i });
    let rec = |i: usize| {
        UpsertRecord::new(make_vec(dim, i as u64, 1.0))
            .with_id(rid(format!("r{i}")))
            .with_doc_id(doc(i))
    };
    store.upsert((0..400).map(rec).collect()).unwrap();
    let mut model: std::collections::BTreeMap<String, std::collections::BTreeSet<String>> =
        std::collections::BTreeMap::new();
    for i in 0..400 {
        model.entry(doc(i)).or_default().insert(format!("r{i}"));
    }
    let check = |model: &std::collections::BTreeMap<String, std::collections::BTreeSet<String>>| {
        let opts = SearchOptions::default()
            .with_k(1000)
            .with_dedup_by_doc_id(true);
        let mut got: Vec<String> = store
            .search(&make_vec(dim, 7, 1.0), &opts)
            .unwrap()
            .hits
            .into_iter()
            .map(|h| h.doc_id.unwrap())
            .collect();
        got.sort();
        let want: Vec<String> = model
            .iter()
            .filter(|(_, ids)| !ids.is_empty())
            .map(|(d, _)| d.clone())
            .collect();
        assert_eq!(got, want);
    };
    check(&model);
    let delete =
        |i: usize,
         model: &mut std::collections::BTreeMap<_, std::collections::BTreeSet<String>>| {
            let id = format!("r{i}");
            assert_eq!(store.delete(&[rid(&id)]).unwrap(), 1);
            model.get_mut(&doc(i)).unwrap().remove(&id);
        };
    for i in (0..100).step_by(3) {
        delete(i, &mut model);
    }
    check(&model);
    let pin = store.pin_version();
    for i in 400..440 {
        store.upsert(vec![rec(i)]).unwrap();
        model.entry(doc(i)).or_default().insert(format!("r{i}"));
    }
    for i in (100..440).step_by(3) {
        delete(i, &mut model);
    }
    check(&model);
    let mut by_doc = 0;
    for d in ["d2", "d5", "d201", "d202"] {
        let n = model.get(d).map_or(0, std::collections::BTreeSet::len);
        assert_eq!(store.delete_by_doc_id(d).unwrap(), n, "{d}");
        model.remove(d);
        by_doc += n;
    }
    assert!(by_doc > 0);
    check(&model);
    drop(pin);
    store.upsert((440..460).map(rec).collect()).unwrap();
    for i in 440..460 {
        model.entry(doc(i)).or_default().insert(format!("r{i}"));
    }
    check(&model);
}

/// Cosine `raw_score` is `D / S_REF^2` rounded down from the exact dot `D`: dots `S_REF^2 - 1`
/// and `S_REF^2 - 2` differ by 1 part in 2^30, collide in `f32` (both `1.0`), and stay distinct
/// and ordered in `search`, `search_batch` and `search_mmr`.
#[test]
fn cosine_raw_score_separates_adjacent_dots() {
    use ultrafine_vec::S_REF;

    let store = VerifiedStore::in_memory(Some(2), Metric::Cosine).unwrap();
    let s = S_REF as f32;
    store
        .upsert(
            [("a", -1.0f32), ("b", -2.0)]
                .map(|(id, y)| UpsertRecord::new(vec![s, y]).with_id(rid(id)))
                .to_vec(),
        )
        .unwrap();
    // Both rows are fixed points of the quantizer: codes `(S_REF, -1)` and `(S_REF, -2)`.
    let page = store.list_page(None, 10, None, true).unwrap();
    let codes: Vec<Vec<i16>> = page.vectors.unwrap().into_iter().map(|v| v.codes).collect();
    assert_eq!(codes[0][..2], [S_REF as i16, -1]);
    assert_eq!(codes[1][..2], [S_REF as i16, -2]);

    // Query codes `(S_REF, 1)`: `D = S_REF^2 + y`.
    let q = vec![s, 1.0];
    // In [1/2, 1) an `f64` is `m / 2^53`; rounded down, `m = floor(D 2^53 / S_REF^2)`.
    let s2 = i128::from(S_REF * S_REF);
    let floor = |d: i128| ((d << 53) / s2) as f64 / (1u64 << 53) as f64;
    let want = [("a", floor(s2 - 1)), ("b", floor(s2 - 2))];
    assert_eq!(want[0].1 as f32, want[1].1 as f32);
    assert!(want[0].1 > want[1].1 && want[0].1 < 1.0);

    let opts = SearchOptions::default().with_k(2);
    let results = [
        store.search(&q, &opts).unwrap(),
        store
            .search_rows(std::slice::from_ref(&q), &opts)
            .unwrap()
            .remove(0),
        store.search_mmr(&q, &mmr_of(&opts, 2, 1.0)).unwrap(),
    ];
    for res in results {
        let got: Vec<(String, f64)> = res
            .hits
            .iter()
            .map(|h| (h.id.name(), h.raw_score))
            .collect();
        assert_eq!(got, want.map(|(id, s)| (id.to_string(), s)));
        for h in &res.hits {
            assert_eq!(h.score, h.raw_score);
        }
    }
}

#[test]
fn search_batch_takes_flat_rows() {
    let opts = SearchOptions::default();
    // On an empty store the row width alone splits the batch: one empty result per row.
    let empty = VerifiedStore::in_memory(None, Metric::Cosine).unwrap();
    let r = empty.search_batch(&[0.5f32; 6], 3, &opts).unwrap();
    assert_eq!(r.len(), 2);
    assert!(r.iter().all(|r| r.hits.is_empty()));
    assert!(empty.search_batch::<f32>(&[], 0, &opts).unwrap().is_empty());
    assert!(matches!(
        empty.search_batch(&[0.5f64, f64::NAN, 0.0, 0.0], 2, &opts),
        Err(UltrafineError::NonFiniteVector { index: 1 })
    ));

    let s = VerifiedStore::in_memory(Some(4), Metric::Cosine).unwrap();
    s.upsert(vec![
        UpsertRecord::new(vec![1.0f32, 0.0, 0.0, 0.0]).with_id(rid("a")),
    ])
    .unwrap();
    assert!(s.search_batch::<f32>(&[], 4, &opts).unwrap().is_empty());
    assert!(s.search_batch::<f32>(&[], 0, &opts).unwrap().is_empty());
    for (len, dim) in [(7, 4), (6, 4), (4, 0)] {
        assert!(
            matches!(
                s.search_batch(&vec![0.5f32; len], dim, &opts),
                Err(UltrafineError::InvalidParameter(_))
            ),
            "{len} values, dim {dim}"
        );
    }
    assert!(matches!(
        s.search_batch(&[0.5f32; 8], 2, &opts),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    let mut q = vec![0.5f32; 12];
    q[9] = f32::INFINITY;
    assert!(matches!(
        s.search_batch(&q, 4, &opts),
        Err(UltrafineError::NonFiniteVector { index: 9 })
    ));
    assert!(matches!(
        s.search_batch_filters(&q, 4, &[None, None, None], &opts),
        Err(UltrafineError::NonFiniteVector { index: 9 })
    ));
    assert!(matches!(
        s.search_batch_filters(&q[..8], 4, &[None], &opts),
        Err(UltrafineError::InvalidParameter(_))
    ));
    let rows = s
        .search_batch(&[1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 4, &opts)
        .unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].hits[0].id, rid("a"));
    assert_eq!(
        rows[1].cert,
        s.search(&[0.0f32, 1.0, 0.0, 0.0], &opts).unwrap().cert
    );
}

#[test]
fn record_constructors_round_trip_through_list_page() {
    let r = UpsertRecord::new(vec![0.6f32, 0.8, 0.0]);
    assert!(r.id.is_none() && r.doc_id.is_none() && r.sparse.is_none());
    assert_eq!(r.payload, payload!({}));

    let src = VerifiedStore::in_memory(Some(3), Metric::Cosine).unwrap();
    src.upsert(vec![
        r.with_id(rid("a")).with_doc_id("d"),
        UpsertRecord::new(vec![0.0f32, 1.0, 0.0])
            .with_id(rid("b"))
            .with_payload(payload!({"t": 1})),
    ])
    .unwrap();
    let page = src.list_page(None, 10, None, true).unwrap();
    let records: Vec<ultrafine_vec::ExactRecord> = page
        .records
        .into_iter()
        .zip(page.vectors.unwrap())
        .map(|(r, v)| {
            let e = ultrafine_vec::ExactRecord::new(r.id, v).with_payload(r.payload);
            match r.doc_id {
                Some(d) => e.with_doc_id(d),
                None => e,
            }
        })
        .collect();
    let dst = VerifiedStore::in_memory(Some(3), Metric::Cosine).unwrap();
    dst.upsert_exact(records).unwrap();
    assert_eq!(
        dst.state_hash(Some(0)).unwrap(),
        src.state_hash(Some(0)).unwrap()
    );
    assert_eq!(
        dst.get(rid("a")).unwrap().unwrap().doc_id.as_deref(),
        Some("d")
    );
}

/// `search_mmr` re-ranks the hits of `search` for `k = fetch_k` and the same options: it equals
/// a plain MMR over exactly those records, for every threshold, dedup, filter and lambda.
#[test]
fn mmr_candidates_are_the_hits_of_search() {
    let (dim, k, fetch_k) = (16, 5, 15);
    let store = VerifiedStore::in_memory(Some(dim), Metric::Cosine).unwrap();
    let recs = (0..90u64)
        .map(|i| {
            let mut rec = UpsertRecord::new(make_vec(dim, 1 + i, 1.0))
                .with_id(i)
                .with_payload(payload!({"g": i % 2}));
            rec.doc_id = (i % 5 != 0).then(|| format!("doc_{}", i % 12));
            rec
        })
        .collect();
    store.upsert(recs).unwrap();

    let key = |r: &ultrafine_vec::StoreSearchResult| -> Vec<_> {
        let bits = |h: &ultrafine_vec::StoreSearchHit| (h.id, h.raw_score.to_bits());
        r.hits.iter().map(bits).collect()
    };
    let mut narrowed = 0;
    for seed in 0..4 {
        let q = make_vec(dim, 500 + seed, 1.0);
        let plain = SearchOptions::default().with_k(fetch_k);
        let top = store.search(&q, &plain).unwrap().hits;
        for threshold in [
            None,
            Some((top[9].raw_score, true)),
            Some((top[9].score, false)),
        ] {
            for dedup in [false, true] {
                for filter in [None, Some(FilterExpr::eq("g", 1))] {
                    let mut opts = SearchOptions::default()
                        .with_filter(filter)
                        .with_dedup_by_doc_id(dedup);
                    if let Some((t, on_raw)) = threshold {
                        opts = opts.with_score_threshold(t).with_threshold_on_raw(on_raw);
                    }
                    let pool = store.search(&q, &opts.clone().with_k(fetch_k)).unwrap();
                    let ids: Vec<_> = pool.hits.iter().map(|h| h.id).collect();
                    narrowed += usize::from(ids != top.iter().map(|h| h.id).collect::<Vec<_>>());
                    for lambda in [0.0, 0.5, 1.0] {
                        let got = store
                            .search_mmr(&q, &mmr_of(&opts.clone().with_k(k), fetch_k, lambda))
                            .unwrap();
                        let only = SearchOptions::default()
                            .with_k(k)
                            .with_allowed_ids(ids.clone());
                        let want = store
                            .search_mmr(&q, &mmr_of(&only, fetch_k, lambda))
                            .unwrap();
                        assert_eq!(key(&got), key(&want), "{opts:?} lambda={lambda}");
                        assert_eq!(got.hits.len(), k.min(ids.len()));
                        assert_eq!((got.cert.k, got.cert.ties_beyond_k), (got.hits.len(), 0));
                    }
                }
            }
        }
        let none = SearchOptions::default().with_k(k).with_score_threshold(1.5);
        let r = store.search_mmr(&q, &mmr_of(&none, fetch_k, 0.5)).unwrap();
        assert!(r.hits.is_empty() && r.cert.k == 0);
    }
    assert_eq!(
        narrowed,
        4 * 11,
        "every option set but the plain one changes the candidates"
    );
}

/// An L2 threshold on the raw score keeps the records within that distance, and a smaller `k`
/// returns a prefix of a larger one. Record `i` lies at distance exactly `i` from the query.
#[test]
fn l2_raw_threshold_keeps_near_hits_for_every_k() {
    let store = VerifiedStore::in_memory(Some(2), Metric::L2).unwrap();
    let recs = (1..=40u64)
        .map(|i| UpsertRecord::new(vec![i as f32, 0.0]).with_id(i))
        .collect();
    store.upsert(recs).unwrap();
    let ids = |q: &[f32], k: usize, t: f64| -> Vec<u64> {
        let opts = SearchOptions::default()
            .with_k(k)
            .with_score_threshold(t)
            .with_threshold_on_raw(true);
        let res = store.search(q, &opts).unwrap();
        res.hits.iter().filter_map(|h| h.id.as_u64()).collect()
    };
    let q = [0.0f32, 0.0];
    for (t, within) in [
        (-1.0, 0u64),
        (0.0, 0),
        (0.5, 0),
        (5.0, 5),
        (5.5, 5),
        (30.0, 30),
        (1e9, 40),
        (f64::MAX, 40),
    ] {
        let all = ids(&q, 40, t);
        assert_eq!(all, (1..=within).collect::<Vec<_>>(), "t={t}");
        for k in [1, 2, 7, 39] {
            assert_eq!(ids(&q, k, t), all[..k.min(all.len())], "t={t} k={k}");
        }
    }
    // Distance 0: kept by a bound of either zero, refused by a negative one.
    let at_7 = [7.0f32, 0.0];
    assert_eq!(ids(&at_7, 2, 0.0), [7]);
    assert_eq!(ids(&at_7, 2, -0.0), [7]);
    assert!(ids(&at_7, 2, -5e-324).is_empty());
}

/// `score_threshold` keeps exactly the hits whose emitted value compares with it, thresholds
/// taken from the hits themselves and their `f64` neighbours included.
#[test]
fn thresholds_agree_with_the_emitted_scores() {
    let dim = 8;
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let store = VerifiedStore::in_memory(Some(dim), metric).unwrap();
        let recs = (0..60u64)
            .map(|i| UpsertRecord::new(make_vec(dim, 1 + i, 0.5 + i as f32 * 0.1)).with_id(i))
            .collect();
        store.upsert(recs).unwrap();
        for seed in 0..3 {
            let q = make_vec(dim, 900 + seed, 2.0);
            let all = SearchOptions::default().with_k(60);
            let hits = store.search(&q, &all).unwrap().hits;
            for on_raw in [false, true] {
                let value = |h: &ultrafine_vec::StoreSearchHit| {
                    if on_raw { h.raw_score } else { h.score }
                };
                let keeps = |v: f64, t: f64| {
                    if on_raw && metric == Metric::L2 {
                        v <= t
                    } else {
                        v >= t
                    }
                };
                for h in &hits {
                    let v = value(h);
                    for t in [v.next_down(), v, v.next_up()] {
                        let opts = all
                            .clone()
                            .with_score_threshold(t)
                            .with_threshold_on_raw(on_raw);
                        let got = store.search(&q, &opts).unwrap().hits;
                        let want = hits.iter().filter(|h| keeps(value(h), t));
                        assert!(got.iter().eq(want), "{metric:?} on_raw={on_raw} t={t:e}");
                    }
                }
            }
        }
    }
}

/// The codes of `(1, 1, 1, 1) / 2` have a squared norm above `S_REF^2`: the cosine of the vector
/// with itself is emitted as exactly 1, with its negative as -1, by `search` and `search_hybrid`.
#[test]
fn identical_vectors_score_one() {
    let store = VerifiedStore::in_memory(Some(4), Metric::Cosine).unwrap();
    let recs = [1.0f32, -1.0]
        .iter()
        .zip(1u64..)
        .map(|(&x, id)| UpsertRecord::new(vec![x; 4]).with_id(id))
        .collect();
    store.upsert(recs).unwrap();
    let codes = store
        .list_page(None, 1, None, true)
        .unwrap()
        .vectors
        .unwrap()[0]
        .codes
        .clone();
    let s2 = ultrafine_vec::S_REF * ultrafine_vec::S_REF;
    let sum: i64 = codes.iter().map(|&c| i64::from(c) * i64::from(c)).sum();
    assert!(sum > s2, "{sum}");

    let q = [1.0f32; 4];
    let raw = |t: Option<f64>| -> Vec<(f64, f64)> {
        let opts = SearchOptions::default()
            .with_score_threshold(t)
            .with_threshold_on_raw(true);
        let hits = store.search(&q, &opts).unwrap().hits;
        hits.iter().map(|h| (h.score, h.raw_score)).collect()
    };
    assert_eq!(raw(None), [(1.0, 1.0), (0.0, -1.0)]);
    assert_eq!(raw(Some(1.0)), [(1.0, 1.0)]);
    assert_eq!(raw(Some(-1.0)).len(), 2);
    assert!(raw(Some(1.0f64.next_up())).is_empty());

    let sparse = ultrafine_vec::SparseVector::new(vec![1], vec![1]).unwrap();
    let hybrid = ultrafine_vec::HybridSearchOptions::default().with_weights(1, 0);
    let hits = store.search_hybrid(&q, &sparse, &hybrid).unwrap().hits;
    let dense: Vec<f64> = hits.iter().map(|h| h.dense_score).collect();
    assert_eq!(dense, [1.0, -1.0]);
    // The key itself is not clamped.
    assert_eq!(hits[0].score, sum as f64 / s2 as f64);
}

#[test]
fn zero_copy_bitmap_filter_paths_match_inline_parallel_batch_and_segments() {
    use std::num::NonZeroUsize;
    use ultrafine_vec::{FieldIndexType, ThreadBudget};

    let dim = 32usize;
    let n = 8_600usize; // > SCAN_PAR_MIN_DOCS (8192) to exercise parallel ScanMask::Bitmap
    let store = VerifiedStore::options()
        .dim(dim)
        .metric(Metric::Cosine)
        .threads(ThreadBudget::new(NonZeroUsize::new(2)).unwrap())
        .in_memory()
        .unwrap();
    store
        .create_payload_index("tenant", FieldIndexType::Keyword)
        .unwrap();
    store
        .create_payload_index("active", FieldIndexType::Bool)
        .unwrap();
    store
        .create_payload_index("group", FieldIndexType::Integer)
        .unwrap();

    let recs: Vec<UpsertRecord> = (0..n)
        .map(|i| {
            let tenant = if i < 8_300 {
                "big"
            } else if i < 8_310 {
                "tiny"
            } else {
                "cluster"
            };
            UpsertRecord::new(make_vec(dim, 90_000 + i as u64, 1.0))
                .with_id((i + 1) as u64)
                .with_payload(payload!({
                    "tenant": tenant,
                    "active": i < 8_300,
                    "group": i as i64,
                }))
        })
        .collect();
    store.upsert(recs).unwrap();

    // Zero-copy exact_bitmap `count` on keyword + bool (hit and miss).
    let f_big = FilterExpr::eq("tenant", "big");
    let f_tiny = FilterExpr::eq("tenant", "tiny");
    let f_cluster = FilterExpr::eq("tenant", "cluster");
    let f_miss = FilterExpr::eq("tenant", "absent");
    let f_bool = FilterExpr::eq("active", true);
    let f_bool_miss = FilterExpr::eq("active", false);
    assert_eq!(store.count(Some(&f_big)).unwrap(), 8_300);
    assert_eq!(store.count(Some(&f_miss)).unwrap(), 0);
    assert_eq!(store.count(Some(&f_bool)).unwrap(), 8_300);
    assert_eq!(store.count(Some(&f_bool_miss)).unwrap(), 300);

    // Parallel (> 8192) vs inline (threads=1) parity on borrowed keyword & bool bitmaps.
    let q = make_vec(dim, 123_456, 1.0);
    for f in [&f_big, &f_bool, &f_tiny, &f_cluster, &f_miss] {
        let par_opts = SearchOptions::default().with_k(10).with_filter(f.clone());
        let ser_opts = par_opts.clone().with_threads(NonZeroUsize::new(1));
        let par = store.search(&q, &par_opts).unwrap();
        let ser = store.search(&q, &ser_opts).unwrap();
        assert_eq!(par.cert, ser.cert);
        let par_ids: Vec<_> = par.hits.iter().map(|h| h.id).collect();
        let ser_ids: Vec<_> = ser.hits.iter().map(|h| h.id).collect();
        assert_eq!(par_ids, ser_ids);
    }

    // Batch search with clustered (>= 16) and tiny (< 16) bitmap filters.
    let qs: Vec<Vec<f32>> = (0..24)
        .map(|i| make_vec(dim, 200_000 + i as u64, 1.0))
        .collect();
    for f in [&f_cluster, &f_tiny, &f_big] {
        let opts = SearchOptions::default().with_k(5).with_filter(f.clone());
        let batch = store.search_rows(&qs, &opts).unwrap();
        for (row, res) in qs.iter().zip(&batch) {
            let one = store.search(row, &opts).unwrap();
            assert_eq!(res.cert, one.cert);
            assert_eq!(
                res.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
                one.hits.iter().map(|h| h.id).collect::<Vec<_>>()
            );
        }
    }

    // Multi-segment (Main + Delta) where Delta holds no matches for `f_tiny` (count == 0 in Delta).
    let _held = store.view();
    store
        .upsert(vec![
            UpsertRecord::new(make_vec(dim, 999_999, 1.0))
                .with_id((n + 1) as u64)
                .with_payload(payload!({"tenant": "delta_only", "active": false, "group": 99_999})),
        ])
        .unwrap();
    let seg_res = store
        .search(
            &q,
            &SearchOptions::default()
                .with_k(5)
                .with_filter(f_tiny)
                .with_threads(NonZeroUsize::new(1)),
        )
        .unwrap();
    assert_eq!(seg_res.hits.len(), 5);
    let delta_res = store
        .search(
            &q,
            &SearchOptions::default()
                .with_k(5)
                .with_filter(FilterExpr::eq("tenant", "delta_only"))
                .with_threads(NonZeroUsize::new(1)),
        )
        .unwrap();
    assert_eq!(delta_res.hits.len(), 1);
}
