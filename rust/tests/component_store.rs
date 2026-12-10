//! Component tests for `VerifiedStore` and `StoreManager` (`F3`–`F9`).

use std::sync::Arc;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{
    FilterExpr, Metric, SearchOptions, StoreManager, UltrafineError, UpsertRecord, UpsertRecordF64,
    VerifiedStore,
};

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

    // Open with auto_persist + mmap + lazy dim inference
    let store =
        VerifiedStore::open_or_create("docs", &dir, None, Metric::Cosine, true, true).unwrap();
    assert!(store.is_empty());
    assert_eq!(store.dim(), None);
    assert_eq!(store.metric(), Metric::Cosine);

    // Search on empty store returns empty cleanly
    let empty_hit = store
        .search(&[1.0, 0.0, 0.0, 0.0], &SearchOptions::default())
        .unwrap();
    assert!(empty_hit.hits.is_empty());

    // Upsert 4 records (auto-UUID on one, explicit IDs on others, shared doc_id)
    let ids = store
        .upsert(vec![
            UpsertRecord {
                id: Some("a".into()),
                doc_id: Some("parent_1".into()),
                vector: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                payload: json!({"text": "alpha", "k": 1}),
            },
            UpsertRecord {
                id: Some("b".into()),
                doc_id: Some("parent_1".into()),
                vector: vec![0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
                payload: json!({"text": "beta", "k": 2}),
            },
            UpsertRecord {
                id: None,
                doc_id: Some("parent_2".into()),
                vector: vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                payload: json!({"text": "gamma", "k": 3}),
            },
        ])
        .unwrap();
    assert_eq!(ids.len(), 3);
    assert_eq!(store.len(), 3);
    assert_eq!(store.dim(), Some(6));

    // Idempotent upsert overwrite on "a"
    store
        .upsert(vec![UpsertRecord {
            id: Some("a".into()),
            doc_id: Some("parent_1".into()),
            vector: vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            payload: json!({"text": "alpha-updated", "k": 10}),
        }])
        .unwrap();
    assert_eq!(store.len(), 3);
    assert_eq!(store.get("a").unwrap().payload["text"], "alpha-updated");

    // Strict update -> true on existing (payload only, then vector+payload), false on missing
    assert!(store
        .update("b", None, Some(json!({"text": "beta-2", "k": 2})))
        .unwrap());
    assert!(store
        .update("b", Some(&[0.0, 0.0, 0.9, 0.1, 0.0, 0.0]), None)
        .unwrap());
    assert!(!store.update("missing_id", None, Some(json!({}))).unwrap());
    assert!(store.get("missing_id").is_none());

    // Get many & list
    let many = store.get_many(&["a".into(), "missing".into(), "b".into()]);
    assert_eq!(many.len(), 2);
    assert_eq!(store.list(None, Some(2)).len(), 2);
    assert_eq!(store.list(None, Some(0)).len(), 0);

    // Dedup by doc_id
    let dedup_res = store
        .search(
            &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            &SearchOptions {
                k: 5,
                dedup_by_doc_id: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(dedup_res.hits.len(), 2);

    // Compact reclaims tombstones & MmapPlusDelta, then reload from disk
    assert!(store.info().tombstones > 0);
    store.compact().unwrap();
    assert_eq!(store.info().tombstones, 0);
    assert!(store.info().is_mmap);

    let reloaded =
        VerifiedStore::open_or_create("docs", &dir, None, Metric::Cosine, true, true).unwrap();
    assert_eq!(reloaded.len(), 3);
    assert_eq!(reloaded.get("a").unwrap().payload["text"], "alpha-updated");

    // Delete by doc_id, delete by filter, delete missing (silent), strict update on deleted -> false
    assert_eq!(reloaded.delete_by_doc_id("parent_1").unwrap(), 2);
    assert!(!reloaded.update("a", None, Some(json!({"x": 1}))).unwrap());
    assert_eq!(reloaded.delete(&["nonexistent".into()]).unwrap(), 0);
    assert_eq!(
        reloaded
            .delete_by_filter(&FilterExpr::Eq {
                key: "k".into(),
                value: json!(3),
            })
            .unwrap(),
        1
    );
    assert!(reloaded.is_empty());

    // Clear on store with vectors
    reloaded
        .upsert(vec![UpsertRecord {
            id: Some("x".into()),
            doc_id: None,
            vector: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            payload: json!({}),
        }])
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
        let store = VerifiedStore::new("m", Some(dim), metric, None, false, false).unwrap();
        store
            .upsert(vec![
                UpsertRecord {
                    id: Some("close".into()),
                    doc_id: None,
                    vector: close.clone(),
                    payload: json!({"lbl": "close"}),
                },
                UpsertRecord {
                    id: Some("mid".into()),
                    doc_id: None,
                    vector: mid.clone(),
                    payload: json!({"lbl": "mid"}),
                },
                UpsertRecord {
                    id: Some("far".into()),
                    doc_id: None,
                    vector: far.clone(),
                    payload: json!({"lbl": "far"}),
                },
                UpsertRecord {
                    id: Some("zero".into()),
                    doc_id: None,
                    vector: zero.clone(),
                    payload: json!({"lbl": "zero"}),
                },
            ])
            .unwrap();

        let res = store
            .search(
                &q,
                &SearchOptions {
                    k: 4,
                    ordered: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(res.hits[0].id, "close");
        assert_eq!(res.hits.last().unwrap().id, "far");
        assert!(res.hits[0].score >= res.hits[1].score);
        if metric == Metric::L2 {
            assert!(res.hits.iter().all(|h| h.score > 0.0 && h.score <= 1.0));
            assert!(res.hits[0].raw_score < res.hits[1].raw_score);
        }

        // Unordered zero-read path also works for Dot/L2/Cosine
        let res_unord = store
            .search(
                &q,
                &SearchOptions {
                    k: 2,
                    ordered: false,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(res_unord.hits.len(), 2);

        // Threshold filtering
        let thresh = (res.hits[0].score + res.hits[2].score) * 0.5;
        let thr_res = store
            .search(
                &q,
                &SearchOptions {
                    k: 4,
                    score_threshold: Some(thresh),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(thr_res.hits.len() < 4 && !thr_res.hits.is_empty());
        assert!(thr_res.hits.iter().all(|h| h.score >= thresh));
    }

    // f64 upsert + search + search_batch + search_mmr + allowed_ids/allowed_doc_ids + errors
    let f64_store = VerifiedStore::new("f64", None, Metric::Cosine, None, false, false).unwrap();
    f64_store
        .upsert_f64(vec![
            UpsertRecordF64 {
                id: Some("d1".into()),
                doc_id: Some("p1".into()),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                payload: json!({}),
            },
            UpsertRecordF64 {
                id: Some("d2".into()),
                doc_id: Some("p2".into()),
                vector: vec![0.8, 0.6, 0.0, 0.0],
                payload: json!({}),
            },
            UpsertRecordF64 {
                id: Some("d3".into()),
                doc_id: Some("p3".into()),
                vector: vec![0.0, 1.0, 0.0, 0.0],
                payload: json!({}),
            },
        ])
        .unwrap();

    let r64 = f64_store
        .search_f64(
            &[1.0, 0.0, 0.0, 0.0],
            &SearchOptions {
                k: 2,
                allowed_ids: Some(vec!["d2".into(), "d3".into()]),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(r64.hits.len(), 2);
    assert_eq!(r64.hits[0].id, "d2");

    let r_doc = f64_store
        .search_f64(
            &[1.0, 0.0, 0.0, 0.0],
            &SearchOptions {
                k: 2,
                allowed_doc_ids: Some(vec!["p3".into()]),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(r_doc.hits[0].id, "d3");

    let batch = f64_store
        .search_batch(
            &[vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
            &SearchOptions {
                k: 1,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(batch[0].hits[0].id, "d1");
    assert_eq!(batch[1].hits[0].id, "d3");

    let mmr = f64_store
        .search_mmr(
            &[1.0, 0.0, 0.0, 0.0],
            3,
            0.5,
            &SearchOptions {
                k: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(mmr.hits.len(), 2);

    assert!(matches!(
        Metric::from_str_name("bogus"),
        Err(UltrafineError::InvalidParameter(_))
    ));
    assert_eq!(Metric::from_str_name("COSINE").unwrap().as_str(), "cosine");
    assert_eq!(Metric::from_str_name("ip").unwrap().as_str(), "dot");
    assert_eq!(Metric::from_str_name("euclidean").unwrap().as_str(), "l2");

    let empty = VerifiedStore::new("empty", None, Metric::Cosine, None, false, false).unwrap();
    empty.compact().unwrap();
    assert!(empty.upsert(vec![]).unwrap().is_empty());
    assert!(empty.upsert_f64(vec![]).unwrap().is_empty());
    assert!(empty
        .search_f64(&[1.0, 2.0], &SearchOptions::default())
        .unwrap()
        .hits
        .is_empty());
    assert_eq!(
        empty
            .search_batch(&[vec![1.0, 2.0]], &SearchOptions::default())
            .unwrap()
            .len(),
        1
    );
    assert!(empty
        .search_mmr(&[1.0, 2.0], 4, 0.5, &SearchOptions::default())
        .unwrap()
        .hits
        .is_empty());
    assert_eq!(empty.delete_by_doc_id("none").unwrap(), 0);
    assert_eq!(
        empty
            .delete_by_filter(&FilterExpr::Wildcard { key: "x".into() })
            .unwrap(),
        0
    );

    let dedup_expand =
        VerifiedStore::new("de", Some(4), Metric::Cosine, None, false, false).unwrap();
    let mut expand_recs = Vec::new();
    for i in 0..6 {
        expand_recs.push(UpsertRecord {
            id: Some(format!("c{i}")),
            doc_id: Some("same_parent".into()),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            payload: json!({}),
        });
    }
    expand_recs.push(UpsertRecord {
        id: Some("other".into()),
        doc_id: Some("other_parent".into()),
        vector: vec![0.0, 1.0, 0.0, 0.0],
        payload: json!({}),
    });
    dedup_expand.upsert(expand_recs).unwrap();
    let d_res = dedup_expand
        .search(
            &[1.0, 0.0, 0.0, 0.0],
            &SearchOptions {
                k: 2,
                dedup_by_doc_id: true,
                ..Default::default()
            },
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
        f64_store.search_f64(&[1.0, 0.0], &SearchOptions::default()),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.search_batch(&[vec![1.0, 0.0]], &SearchOptions::default()),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.search_mmr(&[1.0, 0.0], 2, 0.5, &SearchOptions::default()),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.update("d1", Some(&[1.0, 0.0]), None),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.upsert(vec![UpsertRecord {
            id: None,
            doc_id: None,
            vector: vec![1.0, 0.0],
            payload: json!({})
        }]),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        f64_store.upsert_f64(vec![UpsertRecordF64 {
            id: None,
            doc_id: None,
            vector: vec![1.0, 0.0],
            payload: json!({})
        }]),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 2
        })
    ));
}

#[test]
fn component_store_manager_and_concurrent_rw_stress() {
    let tmp = TempDir::new().unwrap();
    let mgr = StoreManager::open(Some(tmp.path().to_path_buf()), false, true).unwrap();

    let col = mgr
        .create_collection("col_a", Some(32), Metric::Cosine, true, false)
        .unwrap();
    mgr.create_collection("col_b", Some(16), Metric::L2, true, false)
        .unwrap();
    assert_eq!(mgr.list_collections(), vec!["col_a", "col_b"]);
    assert_eq!(mgr.collection_info("col_a").unwrap().dim, Some(32));

    col.upsert(
        (0..20)
            .map(|i| UpsertRecord {
                id: Some(format!("id_{i}")),
                doc_id: None,
                vector: make_vec(32, 100 + i, 1.0),
                payload: json!({"i": i}),
            })
            .collect(),
    )
    .unwrap();
    assert_eq!(col.len(), 20);

    // Concurrent RwLock reads + writes
    let shared: Arc<VerifiedStore> = col;
    std::thread::scope(|s| {
        for t in 0..4 {
            let st = Arc::clone(&shared);
            s.spawn(move || {
                for r in 0..10 {
                    if t == 0 {
                        let _ = st
                            .upsert(vec![UpsertRecord {
                                id: Some(format!("w_{r}")),
                                doc_id: None,
                                vector: make_vec(32, 900 + r as u64, 1.0),
                                payload: json!({"w": r}),
                            }])
                            .unwrap();
                    } else {
                        let res = st
                            .search(
                                &make_vec(32, (t * 10 + r) as u64, 1.0),
                                &SearchOptions {
                                    k: 5,
                                    ..Default::default()
                                },
                            )
                            .unwrap();
                        assert!(!res.hits.is_empty());
                    }
                }
            });
        }
    });

    // Reopen manager from disk & test reset/delete
    let mgr2 = StoreManager::open(Some(tmp.path().to_path_buf()), false, true).unwrap();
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
}
