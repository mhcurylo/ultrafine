//! Component, failure-injection, concurrency, and property tests for v0.3.0 PR 3:
//! - Opt-in `roaring::RoaringBitmap` + `BTreeMap` metadata indexes (`Keyword`, `Integer`, `Float`, `Bool`, `Datetime`)
//! - Strict `patch_payload`, fast `count(filter?)`, `stats()` observability, and concurrent hot `snapshot()`

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use proptest::prelude::*;
use serde_json::{Map, Value, json};
use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, Metric, SearchOptions, UltrafineError, UpsertRecord, VerifiedStore,
};

fn load_f32_fixture(filename: &str) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(filename);
    let bytes = fs::read(&path).expect("fixture binary must exist");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[derive(Debug, Clone)]
enum MutationOp {
    Upsert { doc_idx: usize, gen_tag: usize },
    Patch { doc_idx: usize, score_bump: i64 },
    UpdatePayload { doc_idx: usize, active: bool },
    Delete { doc_idx: usize },
}

fn gen_rich_payload(seed: u64) -> Value {
    let mut m = Map::new();
    match seed % 6 {
        0 => {
            m.insert(
                "tag".to_string(),
                json!(["ml", "rust", "lean"][(seed as usize / 6) % 3]),
            );
        }
        1 => {
            m.insert(
                "tag".to_string(),
                [json!(["ml", "rust"]), json!(["rust", "simd"]), json!([])]
                    [(seed as usize / 6) % 3]
                    .clone(),
            );
        }
        2 => {
            m.insert("tag".to_string(), json!("2025-05-01"));
        }
        3 => {
            m.insert("tag".to_string(), Value::Null);
        }
        4 => {
            m.insert("tag".to_string(), json!(["2025-05-01", "ml"]));
        }
        _ => {}
    }

    match (seed / 7) % 5 {
        0 => {
            m.insert("rank".to_string(), json!(((seed % 11) as i64) - 5));
        }
        1 => {
            m.insert("rank".to_string(), json!(3.0));
        }
        2 => {
            m.insert("rank".to_string(), json!("not_an_int"));
        }
        3 => {
            m.insert("rank".to_string(), Value::Null);
        }
        _ => {}
    }

    match (seed / 11) % 6 {
        0 => {
            m.insert("score".to_string(), json!(-0.0));
        }
        1 => {
            m.insert("score".to_string(), json!(1.5 + ((seed % 5) as f64) * 0.5));
        }
        2 => {
            m.insert("score".to_string(), json!(9_007_199_254_740_993_i64));
        }
        3 => {
            m.insert("score".to_string(), json!(-2.25));
        }
        4 => {
            m.insert("score".to_string(), json!([1.0, 2.0]));
        }
        _ => {}
    }

    match (seed / 13) % 4 {
        0 => {
            m.insert("active".to_string(), json!(seed.is_multiple_of(2)));
        }
        1 => {
            m.insert("active".to_string(), json!("true"));
        }
        2 => {
            m.insert("active".to_string(), Value::Null);
        }
        _ => {}
    }

    match (seed / 17) % 5 {
        0 => {
            m.insert("created".to_string(), json!("2025-03-10T12:00:00Z"));
        }
        1 => {
            m.insert("created".to_string(), json!("2025-03-10T14:00:00+02:00"));
        }
        2 => {
            m.insert("created".to_string(), json!("2025-04-01"));
        }
        3 => {
            m.insert("created".to_string(), json!("invalid-date"));
        }
        _ => {}
    }

    if !seed.is_multiple_of(3) {
        let tier = ["free", "pro", ""][(seed as usize / 19) % 3];
        m.insert("meta".to_string(), json!({ "tier": tier }));
    } else if seed.is_multiple_of(9) {
        m.insert("meta".to_string(), json!({ "tier": Value::Null }));
    }

    Value::Object(m)
}

fn leaf_filter_strategy() -> impl Strategy<Value = FilterExpr> {
    let tag_vals = prop_oneof![
        Just(json!("ml")),
        Just(json!("rust")),
        Just(json!("lean")),
        Just(json!("2025-05-01")),
        Just(Value::Null),
        Just(json!(42)),
    ];
    let rank_vals = prop_oneof![
        Just(json!(-3)),
        Just(json!(0)),
        Just(json!(3)),
        Just(json!(3.0)),
        Just(Value::Null),
    ];
    let score_vals = prop_oneof![
        Just(json!(0.0)),
        Just(json!(1.5)),
        Just(json!(-2.25)),
        Just(json!(9_007_199_254_740_993_i64)),
    ];
    let bool_vals = prop_oneof![Just(json!(true)), Just(json!(false)), Just(Value::Null)];
    let date_vals = prop_oneof![
        Just(json!("2025-03-10T12:00:00Z")),
        Just(json!("2025-03-15")),
        Just(json!("2025-04-01T00:00:00Z")),
    ];

    prop_oneof![
        tag_vals.clone().prop_map(|v| FilterExpr::Eq {
            key: "tag".into(),
            value: v
        }),
        tag_vals.clone().prop_map(|v| FilterExpr::Ne {
            key: "tag".into(),
            value: v
        }),
        prop::collection::vec(tag_vals.clone(), 0..=3).prop_map(|vs| FilterExpr::In {
            key: "tag".into(),
            values: vs
        }),
        prop::collection::vec(tag_vals.clone(), 0..=3).prop_map(|vs| FilterExpr::Nin {
            key: "tag".into(),
            values: vs
        }),
        prop::collection::vec(tag_vals.clone(), 0..=3).prop_map(|vs| FilterExpr::Any {
            key: "tag".into(),
            values: vs
        }),
        prop::collection::vec(tag_vals, 0..=2).prop_map(|vs| FilterExpr::All {
            key: "tag".into(),
            values: vs
        }),
        Just(FilterExpr::IsEmpty { key: "tag".into() }),
        Just(FilterExpr::Contains {
            key: "tag".into(),
            value: json!("ml")
        }),
        Just(FilterExpr::IContains {
            key: "tag".into(),
            value: "ML".into()
        }),
        rank_vals.clone().prop_map(|v| FilterExpr::Eq {
            key: "rank".into(),
            value: v
        }),
        rank_vals.clone().prop_map(|v| FilterExpr::Ne {
            key: "rank".into(),
            value: v
        }),
        rank_vals.clone().prop_map(|v| FilterExpr::Gt {
            key: "rank".into(),
            value: v
        }),
        rank_vals.clone().prop_map(|v| FilterExpr::Gte {
            key: "rank".into(),
            value: v
        }),
        rank_vals.clone().prop_map(|v| FilterExpr::Lt {
            key: "rank".into(),
            value: v
        }),
        rank_vals.clone().prop_map(|v| FilterExpr::Lte {
            key: "rank".into(),
            value: v
        }),
        prop::collection::vec(rank_vals.clone(), 0..=3).prop_map(|vs| FilterExpr::All {
            key: "rank".into(),
            values: vs
        }),
        score_vals.clone().prop_map(|v| FilterExpr::Gte {
            key: "score".into(),
            value: v
        }),
        score_vals.prop_map(|v| FilterExpr::Lt {
            key: "score".into(),
            value: v
        }),
        bool_vals.clone().prop_map(|v| FilterExpr::Eq {
            key: "active".into(),
            value: v
        }),
        bool_vals.prop_map(|v| FilterExpr::Gt {
            key: "active".into(),
            value: v
        }),
        date_vals.clone().prop_map(|v| FilterExpr::Eq {
            key: "created".into(),
            value: v
        }),
        date_vals.clone().prop_map(|v| FilterExpr::Gte {
            key: "created".into(),
            value: v
        }),
        date_vals.prop_map(|v| FilterExpr::Lte {
            key: "created".into(),
            value: v
        }),
        Just(FilterExpr::Eq {
            key: "meta.tier".into(),
            value: json!("pro")
        }),
        Just(FilterExpr::IsEmpty {
            key: "meta.tier".into()
        }),
        Just(FilterExpr::Eq {
            key: "unindexed_col".into(),
            value: json!(1)
        }),
        Just(FilterExpr::Wildcard { key: "*".into() }),
    ]
}

fn filter_ast_strategy() -> impl Strategy<Value = FilterExpr> {
    leaf_filter_strategy().prop_recursive(3, 12, 3, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..=3)
                .prop_map(|filters| FilterExpr::And { filters }),
            prop::collection::vec(inner.clone(), 0..=3)
                .prop_map(|filters| FilterExpr::Or { filters }),
            inner.prop_map(|filter| FilterExpr::Not {
                filter: Box::new(filter)
            }),
        ]
    })
}

fn mutation_strategy(n_docs: usize) -> impl Strategy<Value = MutationOp> {
    prop_oneof![
        (0..n_docs, 0usize..1000)
            .prop_map(|(doc_idx, gen_tag)| MutationOp::Upsert { doc_idx, gen_tag }),
        (0..n_docs, -5i64..10).prop_map(|(doc_idx, score_bump)| MutationOp::Patch {
            doc_idx,
            score_bump
        }),
        (0..n_docs, any::<bool>())
            .prop_map(|(doc_idx, active)| MutationOp::UpdatePayload { doc_idx, active }),
        (0..n_docs).prop_map(|doc_idx| MutationOp::Delete { doc_idx }),
    ]
}

fn register_all_indexes(store: &VerifiedStore) {
    store
        .create_payload_index("tag", FieldIndexType::Keyword)
        .unwrap();
    store
        .create_payload_index("rank", FieldIndexType::Integer)
        .unwrap();
    store
        .create_payload_index("score", FieldIndexType::Float)
        .unwrap();
    store
        .create_payload_index("active", FieldIndexType::Bool)
        .unwrap();
    store
        .create_payload_index("created", FieldIndexType::Datetime)
        .unwrap();
    store
        .create_payload_index("meta.tier", FieldIndexType::Keyword)
        .unwrap();
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_meta_index_parity_with_bruteforce(
        init_seeds in prop::collection::vec(0u64..1000, 16..=32),
        ops in prop::collection::vec(mutation_strategy(32), 0..20),
        do_compact in any::<bool>(),
        do_reload in any::<bool>(),
        filters in prop::collection::vec(filter_ast_strategy(), 8..=16),
        use_allowed in 0u8..3,
    ) {
        let tmp = TempDir::new().unwrap();
        let idx_dir = tmp.path().join("indexed");
        let n_init = init_seeds.len();
        let dim = 32usize;

        let oracle = VerifiedStore::options().name("oracle").dim(dim).metric(Metric::Cosine).in_memory().unwrap();
        let mut indexed = VerifiedStore::options().name("indexed").dim(dim).metric(Metric::Cosine).open_or_create(&idx_dir).unwrap();
        register_all_indexes(&indexed);

        let mut init_recs = Vec::with_capacity(n_init);
        for (i, &seed) in init_seeds.iter().enumerate() {
            let mut v = vec![0.0f32; dim];
            v[i % dim] = 1.0;
            v[(i + 1) % dim] = 0.25 * ((seed % 4) as f32);
            init_recs.push(UpsertRecord {
                id: Some(format!("id_{i:02}")),
                doc_id: Some(format!("doc_{}", i / 3)),
                vector: v,
                payload: gen_rich_payload(seed),
                sparse: None,
            });
        }
        oracle.upsert(init_recs.clone()).unwrap();
        indexed.upsert(init_recs).unwrap();

        for op in ops {
            match op {
                MutationOp::Upsert { doc_idx, gen_tag } => {
                    let i = doc_idx % n_init;
                    let mut v = vec![0.0f32; dim];
                    v[(i + gen_tag) % dim] = 1.0;
                    let rec = UpsertRecord {
                        id: Some(format!("id_{i:02}")),
                        doc_id: Some(format!("doc_{}", i / 3)),
                        vector: v,
                        payload: gen_rich_payload((doc_idx as u64) * 31 + gen_tag as u64),
                        sparse: None,
                    };
                    oracle.upsert(vec![rec.clone()]).unwrap();
                    indexed.upsert(vec![rec]).unwrap();
                }
                MutationOp::Patch { doc_idx, score_bump } => {
                    let id = format!("id_{:02}", doc_idx % n_init);
                    let patch = json!({
                        "rank": score_bump,
                        "meta": { "tier": if score_bump >= 0 { "pro" } else { "free" } }
                    });
                    let r1 = oracle.patch_payload(&id, patch.clone()).unwrap();
                    let r2 = indexed.patch_payload(&id, patch).unwrap();
                    prop_assert_eq!(r1, r2);
                }
                MutationOp::UpdatePayload { doc_idx, active } => {
                    let id = format!("id_{:02}", doc_idx % n_init);
                    let p = json!({
                        "tag": (["ml", "rust"][doc_idx % 2]),
                        "active": active,
                        "rank": doc_idx as i64,
                        "created": "2025-03-10T12:00:00Z",
                    });
                    let r1 = oracle.update(&id, None, Some(p.clone())).unwrap();
                    let r2 = indexed.update(&id, None, Some(p)).unwrap();
                    prop_assert_eq!(r1, r2);
                }
                MutationOp::Delete { doc_idx } => {
                    let id = format!("id_{:02}", doc_idx % n_init);
                    let d1 = oracle.delete(std::slice::from_ref(&id)).unwrap();
                    let d2 = indexed.delete(&[id]).unwrap();
                    prop_assert_eq!(d1, d2);
                }
            }
        }

        if do_compact {
            oracle.compact().unwrap();
            indexed.compact().unwrap();
        }
        if do_reload {
            indexed.close().unwrap();
            drop(indexed);
            indexed = VerifiedStore::options().load(&idx_dir).unwrap();
        }

        let mut q = vec![0.1f32; dim];
        q[0] = 1.0;

        for f in &filters {
            let cnt_oracle = oracle.count(Some(f)).unwrap();
            let cnt_indexed = indexed.count(Some(f)).unwrap();
            prop_assert_eq!(cnt_oracle, cnt_indexed, "count mismatch for filter {:?}", f);

            let list_oracle: HashSet<String> = oracle
                .list(Some(f), None).unwrap()
                .into_iter()
                .map(|r| r.id)
                .collect();
            let list_indexed: HashSet<String> = indexed
                .list(Some(f), None).unwrap()
                .into_iter()
                .map(|r| r.id)
                .collect();
            prop_assert_eq!(list_oracle, list_indexed, "list mismatch for filter {:?}", f);

            let allowed_ids = if use_allowed == 1 {
                Some((0..n_init).step_by(2).map(|i| format!("id_{i:02}")).collect())
            } else {
                None
            };
            let allowed_doc_ids = if use_allowed == 2 {
                Some((0..4).map(|d| format!("doc_{d}")).collect())
            } else {
                None
            };
            let opts = SearchOptions {
                k: 10,
                filter: Some(f.clone()),
                allowed_ids,
                allowed_doc_ids,
                ..Default::default()
            };
            let res_oracle = oracle.search(&q, &opts).unwrap();
            let res_indexed = indexed.search(&q, &opts).unwrap();
            prop_assert_eq!(res_oracle.cert.total_docs, res_indexed.cert.total_docs);
            let ids_o: Vec<String> = res_oracle.hits.iter().map(|h| h.id.clone()).collect();
            let ids_i: Vec<String> = res_indexed.hits.iter().map(|h| h.id.clone()).collect();
            prop_assert_eq!(ids_o, ids_i, "search hits mismatch for filter {:?}", f);
        }
    }
}

#[test]
fn component_meta_index_lifecycle_persistence_and_compact() {
    assert_eq!(
        FieldIndexType::from_str_name("keyword").unwrap().as_str(),
        "keyword"
    );
    assert_eq!(
        FieldIndexType::from_str_name("int").unwrap().as_str(),
        "integer"
    );
    assert_eq!(
        FieldIndexType::from_str_name("FLOAT").unwrap().as_str(),
        "float"
    );
    assert_eq!(
        FieldIndexType::from_str_name("boolean").unwrap().as_str(),
        "bool"
    );
    assert_eq!(
        FieldIndexType::from_str_name("date").unwrap().as_str(),
        "datetime"
    );
    assert!(matches!(
        FieldIndexType::from_str_name("geo"),
        Err(UltrafineError::InvalidParameter(_))
    ));

    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("meta_store");

    let mut store = VerifiedStore::options()
        .name("scifact_idx")
        .dim(384)
        .metric(Metric::Cosine)
        .open_or_create(&dir)
        .unwrap();
    assert!(matches!(
        store.create_payload_index("", FieldIndexType::Keyword),
        Err(UltrafineError::InvalidParameter(_))
    ));

    let recs: Vec<UpsertRecord> = (0..30)
        .map(|i| UpsertRecord {
            id: Some(format!("rec_{i:02}")),
            doc_id: Some(format!("doc_{}", i / 3)),
            vector: docs[i * 384..(i + 1) * 384].to_vec(),
            payload: json!({
                "tenant": if i % 3 == 0 { "acme" } else { "beta" },
                "year": 2020 + (i as i64 % 5),
                "weight": if i == 5 { json!(5) } else { json!((i as f64) * 0.25) },
                "active": i % 2 == 0,
                "published": format!("202{}-01-01T00:00:00Z", i % 5),
                "tags": match i {
                    2 => json!([1, "mixed"]),
                    4 => json!({}),
                    _ => json!([format!("t_{}", i % 4), "common"]),
                },
                "nested": { "tier": if i < 10 { "gold" } else { "silver" } },
            }),
            sparse: None,
        })
        .collect();
    store.upsert(recs).unwrap();

    store
        .create_payload_index("tenant", FieldIndexType::Keyword)
        .unwrap();
    store
        .create_payload_index("year", FieldIndexType::Integer)
        .unwrap();
    store
        .create_payload_index("weight", FieldIndexType::Float)
        .unwrap();
    store
        .create_payload_index("active", FieldIndexType::Bool)
        .unwrap();
    store
        .create_payload_index("published", FieldIndexType::Datetime)
        .unwrap();
    store
        .create_payload_index("nested.tier", FieldIndexType::Keyword)
        .unwrap();
    store
        .create_payload_index("tags", FieldIndexType::Keyword)
        .unwrap();

    assert_eq!(store.list_payload_indexes().len(), 7);

    let extra_filters = vec![
        FilterExpr::In {
            key: "weight".into(),
            values: vec![json!(0.25), json!(999.5)],
        },
        FilterExpr::In {
            key: "weight".into(),
            values: vec![json!("bad")],
        },
        FilterExpr::Nin {
            key: "weight".into(),
            values: vec![json!(0.25), json!(999.5), json!(9_007_199_254_740_993_i64)],
        },
        FilterExpr::Nin {
            key: "weight".into(),
            values: vec![json!(0.25), json!(999.5)],
        },
        FilterExpr::Gt {
            key: "tenant".into(),
            value: json!("a"),
        },
        FilterExpr::All {
            key: "tags".into(),
            values: vec![json!("t_0"), json!("common")],
        },
        FilterExpr::Nin {
            key: "year".into(),
            values: vec![json!(2020), json!(2024)],
        },
        FilterExpr::All {
            key: "year".into(),
            values: vec![json!(2020), json!(2021)],
        },
        FilterExpr::All {
            key: "tags".into(),
            values: vec![json!("missing_tag"), json!("common")],
        },
        FilterExpr::All {
            key: "tags".into(),
            values: vec![json!("t_0"), json!("missing_tag")],
        },
        FilterExpr::Nin {
            key: "tags".into(),
            values: vec![json!("t_0"), json!("missing_tag"), json!("common")],
        },
        FilterExpr::Ne {
            key: "weight".into(),
            value: json!(999.5),
        },
        FilterExpr::Ne {
            key: "year".into(),
            value: json!(9999),
        },
        FilterExpr::Ne {
            key: "published".into(),
            value: json!("2099-01-01T00:00:00Z"),
        },
        FilterExpr::Ne {
            key: "active".into(),
            value: json!(true),
        },
        FilterExpr::Contains {
            key: "year".into(),
            value: json!(2020),
        },
        FilterExpr::Contains {
            key: "tenant".into(),
            value: json!("ac"),
        },
        FilterExpr::Eq {
            key: "published".into(),
            value: json!(123),
        },
        FilterExpr::Lt {
            key: "published".into(),
            value: json!("2022-01-01T00:00:00Z"),
        },
        FilterExpr::Gt {
            key: "active".into(),
            value: json!(false),
        },
        FilterExpr::And { filters: vec![] },
        FilterExpr::Or { filters: vec![] },
    ];
    for ef in &extra_filters {
        let _ = store.count(Some(ef)).unwrap();
    }

    let f = FilterExpr::And {
        filters: vec![
            FilterExpr::Eq {
                key: "tenant".into(),
                value: json!("acme"),
            },
            FilterExpr::Gte {
                key: "year".into(),
                value: json!(2022),
            },
        ],
    };
    let expected_cnt = store.count(Some(&f)).unwrap();
    assert!(expected_cnt > 0);
    assert_eq!(
        store.list(Some(&f), Some(2)).unwrap().len(),
        expected_cnt.min(2)
    );
    assert_eq!(store.list(None, Some(0)).unwrap().len(), 0);
    assert_eq!(store.list(None, Some(5)).unwrap().len(), 5);

    let q = &queries[0..384];
    let mmr = store
        .search_mmr(
            q,
            10,
            0.5,
            &SearchOptions {
                k: 3,
                filter: Some(f.clone()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!mmr.hits.is_empty());

    // WAL mutations AFTER checkpoint (without another checkpoint yet) to test load() WAL replay with indexes!
    store
        .update(
            "rec_05",
            Some(&docs[0..384]),
            Some(json!({
                "tenant": "acme",
                "year": 2024,
                "weight": 9.5,
                "active": true,
                "published": "2024-01-01T00:00:00Z",
                "tags": ["t_1", "common"],
                "nested": { "tier": "gold" }
            })),
        )
        .unwrap();
    store
        .update(
            "rec_01",
            None,
            Some(json!({
                "tenant": "acme",
                "year": 2024,
                "weight": 9.5,
                "active": true,
                "published": "2024-01-01T00:00:00Z",
                "nested": { "tier": "gold" }
            })),
        )
        .unwrap();
    let del_old = FilterExpr::Lt {
        key: "weight".into(),
        value: json!(0.5),
    };
    let deleted = store.delete_by_filter(&del_old).unwrap();
    assert!(deleted >= 1);
    assert_eq!(
        store
            .delete(&["rec_02".to_string(), "rec_03".to_string()])
            .unwrap(),
        2
    );
    let pre_reload_cnt = store.count(Some(&f)).unwrap();
    let pre_reload_all = store.count(None).unwrap();
    store.close().unwrap();
    drop(store);

    store = VerifiedStore::options().load(&dir).unwrap();
    assert_eq!(store.list_payload_indexes().len(), 7);
    assert_eq!(store.count(None).unwrap(), pre_reload_all);
    assert_eq!(store.count(Some(&f)).unwrap(), pre_reload_cnt);

    store.compact().unwrap();
    assert_eq!(store.count(Some(&f)).unwrap(), pre_reload_cnt);
    assert_eq!(store.info().tombstones, 0);

    // Drop index (existing & missing) — keep Bool & Float active so clear_data() exercises all branches
    assert!(store.drop_payload_index("nested.tier").unwrap());
    assert!(!store.drop_payload_index("nested.tier").unwrap());
    assert_eq!(store.list_payload_indexes().len(), 6);

    store.clear().unwrap();
    assert_eq!(store.count(None).unwrap(), 0);
    assert_eq!(store.list_payload_indexes().len(), 6);

    let mem = VerifiedStore::options()
        .name("mem")
        .dim(4)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    mem.upsert(vec![UpsertRecord {
        id: Some("m1".into()),
        doc_id: None,
        vector: vec![1.0, 0.0, 0.0, 0.0],
        payload: json!({"k": "v"}),
        sparse: None,
    }])
    .unwrap();
    mem.create_payload_index("k", FieldIndexType::Keyword)
        .unwrap();
    assert!(mem.drop_payload_index("k").unwrap());
}

#[test]
fn component_patch_payload_count_stats_and_hot_snapshot() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let tmp = TempDir::new().unwrap();
    let live_dir = tmp.path().join("live");
    let snap_dir = tmp.path().join("snapshot");

    let store = Arc::new(
        VerifiedStore::options()
            .name("obs")
            .metric(Metric::Cosine)
            .open_or_create(&live_dir)
            .unwrap(),
    );

    let empty_stats = store.stats();
    assert_eq!(empty_stats.count, 0);
    assert_eq!(empty_stats.tombstone_ratio, 0.0);
    assert_eq!(empty_stats.overall_pruning_ratio, 0.0);
    assert_eq!(empty_stats.quantized_ram_bytes, 0);
    assert_eq!(empty_stats.exact_store_bytes, 0);
    assert!(
        store
            .search(&queries[0..384], &SearchOptions::default())
            .unwrap()
            .hits
            .is_empty()
    );

    let recs: Vec<UpsertRecord> = (0..16)
        .map(|i| UpsertRecord {
            id: Some(format!("p_{i:02}")),
            doc_id: None,
            vector: docs[i * 384..(i + 1) * 384].to_vec(),
            payload: if i == 15 {
                Value::String("scalar_payload".to_string())
            } else {
                json!({
                    "nested": { "a": 1, "b": "keep" },
                    "tag": if i % 2 == 0 { "even" } else { "odd" },
                })
            },
            sparse: None,
        })
        .collect();
    store.upsert(recs).unwrap();
    store
        .create_payload_index("tag", FieldIndexType::Keyword)
        .unwrap();

    assert!(matches!(
        store.patch_payload("p_00", json!([1, 2])),
        Err(UltrafineError::InvalidParameter(_))
    ));
    assert!(
        !store
            .patch_payload("does_not_exist", json!({"a": 1}))
            .unwrap()
    );
    assert!(
        store
            .patch_payload(
                "p_00",
                json!({"nested": {"a": 99, "c": true}, "tag": "odd"})
            )
            .unwrap()
    );
    assert!(
        store
            .patch_payload("p_15", json!({"tag": "converted"}))
            .unwrap()
    );
    let rec0 = store.get("p_00").unwrap().unwrap();
    assert_eq!(rec0.payload["nested"]["a"], 99);
    assert_eq!(rec0.payload["nested"]["b"], "keep");
    assert_eq!(rec0.payload["nested"]["c"], true);
    assert_eq!(
        store.get("p_15").unwrap().unwrap().payload["tag"],
        "converted"
    );

    let mem = VerifiedStore::options()
        .name("mem_patch")
        .dim(4)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    mem.upsert(vec![UpsertRecord {
        id: Some("x".into()),
        doc_id: None,
        vector: vec![1.0, 0.0, 0.0, 0.0],
        payload: json!({"a": 1}),
        sparse: None,
    }])
    .unwrap();
    assert!(mem.patch_payload("x", json!({"b": 2})).unwrap());
    assert_eq!(
        mem.get("x").unwrap().unwrap().payload,
        json!({"a": 1, "b": 2})
    );
    assert!(mem.update("x", Some(&[0.0, 1.0, 0.0, 0.0]), None).unwrap());
    assert_eq!(
        mem.delete_by_filter(&FilterExpr::Eq {
            key: "a".into(),
            value: json!(1)
        })
        .unwrap(),
        1
    );

    let q = &queries[0..384];
    let q64: Vec<f64> = q.iter().map(|&x| x as f64).collect();
    let _ = store.search(q, &SearchOptions::default()).unwrap();
    let _ = store.search_f64(&q64, &SearchOptions::default()).unwrap();
    let _ = store
        .search_batch(&[q.to_vec(), q.to_vec()], &SearchOptions::default())
        .unwrap();
    let st = store.stats();
    assert_eq!(st.count, 16);
    assert_eq!(st.total_queries, 5);
    assert!(st.total_candidates_scanned > 0);
    assert!(st.overall_pruning_ratio > 0.0);
    assert!(st.wal_bytes > 0);
    assert!(st.wal_ops >= 2);
    assert!(st.payload_disk_bytes > 0);
    assert!(st.quantized_ram_bytes > 0);
    assert!(st.exact_store_bytes > 0);
    assert_eq!(
        st.indexed_fields,
        vec![("tag".to_string(), FieldIndexType::Keyword)]
    );

    // Reject snapshotting onto active persist_dir (even via ".")
    assert!(matches!(
        store.snapshot(&live_dir),
        Err(UltrafineError::InvalidParameter(_))
    ));

    thread::scope(|s| {
        for _ in 0..3 {
            let st_ref = Arc::clone(&store);
            s.spawn(move || {
                for _ in 0..10 {
                    let res = st_ref.search(q, &SearchOptions::default()).unwrap();
                    assert!(!res.hits.is_empty());
                }
            });
        }
        store.snapshot(&snap_dir).unwrap();
        store.snapshot(&snap_dir).unwrap();
    });

    // The snapshot dir is independent: loadable while the live store is open.
    let snap_loaded = VerifiedStore::options()
        .durability(Durability::Manual)
        .load(&snap_dir)
        .unwrap();
    assert_eq!(snap_loaded.count(None).unwrap(), 16);
    assert_eq!(
        snap_loaded.get("p_00").unwrap().unwrap().payload["nested"]["a"],
        99
    );
    assert_eq!(
        snap_loaded.list_payload_indexes(),
        vec![("tag".to_string(), FieldIndexType::Keyword)]
    );
    snap_loaded.close().unwrap();

    Arc::try_unwrap(store).ok().unwrap().close().unwrap();
    let live_reloaded = VerifiedStore::options()
        .durability(Durability::Manual)
        .load(&live_dir)
        .unwrap();
    assert_eq!(
        live_reloaded.get("p_00").unwrap().unwrap().payload["nested"]["a"],
        99
    );
    assert_eq!(
        live_reloaded.get("p_15").unwrap().unwrap().payload["tag"],
        "converted"
    );
}

#[test]
fn eval_plan_and_uncertain_and_empty_combinations() {
    let store = VerifiedStore::in_memory(Some(8), Metric::Cosine).unwrap();
    store
        .create_payload_index("tenant", FieldIndexType::Keyword)
        .unwrap();
    store
        .create_payload_index("year", FieldIndexType::Integer)
        .unwrap();

    // Build 12 records: 2 with year==2022 (only one has tenant=="acme" and note="hit"),
    // 5 with tenant=="acme", so nested `And` plans exercise uncertain+definite,
    // definite+uncertain, uncertain+uncertain, empty short-circuit, and empty `And`.
    let recs: Vec<UpsertRecord> = (0..12)
        .map(|i| UpsertRecord {
            id: Some(format!("id_{i:02}")),
            doc_id: None,
            vector: vec![1.0, (i as f32) * 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            payload: json!({
                "tenant": if i < 5 { "acme" } else { "beta" },
                "year": if i == 4 || i == 9 { 2022 } else { 2020 },
                "note": if i % 2 == 0 { "hit" } else { "miss" },
            }),
            sparse: None,
        })
        .collect();
    store.upsert(recs).unwrap();

    let small_unc = FilterExpr::And {
        filters: vec![
            FilterExpr::Eq {
                key: "year".into(),
                value: json!(2022),
            },
            FilterExpr::Contains {
                key: "note".into(),
                value: json!("hit"),
            },
        ],
    };
    let med_def = FilterExpr::Eq {
        key: "tenant".into(),
        value: json!("acme"),
    };
    let med_unc = FilterExpr::And {
        filters: vec![
            med_def.clone(),
            FilterExpr::Contains {
                key: "note".into(),
                value: json!("hit"),
            },
        ],
    };

    // unc non-empty + p.uncertain empty
    assert_eq!(
        store
            .count(Some(&FilterExpr::And {
                filters: vec![med_def.clone(), small_unc.clone()],
            }))
            .unwrap(),
        1
    );
    // unc non-empty + p.uncertain non-empty
    assert_eq!(
        store
            .count(Some(&FilterExpr::And {
                filters: vec![small_unc.clone(), med_unc.clone()],
            }))
            .unwrap(),
        1
    );
    // unc empty + p.uncertain non-empty (indexed Eq sorted before uncovered Contains)
    assert_eq!(
        store
            .count(Some(&FilterExpr::And {
                filters: vec![
                    FilterExpr::Contains {
                        key: "note".into(),
                        value: json!("hit"),
                    },
                    FilterExpr::Eq {
                        key: "year".into(),
                        value: json!(2022),
                    },
                ],
            }))
            .unwrap(),
        1
    );
    // Early empty break after zero-cardinality first clause
    assert_eq!(
        store
            .count(Some(&FilterExpr::And {
                filters: vec![
                    FilterExpr::Eq {
                        key: "tenant".into(),
                        value: json!("nobody"),
                    },
                    med_def,
                    small_unc,
                ],
            }))
            .unwrap(),
        0
    );
}

#[derive(Debug, Clone)]
enum LayerOp {
    Mutate(MutationOp),
    /// Hold a snapshot, so later writes go to the payload-index Delta.
    Pin,
    Unpin,
    /// Single-row upserts of new ids past the fold size, under a pin.
    Burst(u64),
    Compact,
    ReindexTag,
}

fn layer_op_strategy(n_docs: usize) -> impl Strategy<Value = LayerOp> {
    prop_oneof![
        6 => mutation_strategy(n_docs).prop_map(LayerOp::Mutate),
        2 => Just(LayerOp::Pin),
        1 => Just(LayerOp::Unpin),
        1 => (0u64..1000).prop_map(LayerOp::Burst),
        1 => Just(LayerOp::Compact),
        1 => Just(LayerOp::ReindexTag),
    ]
}

fn layer_rec(id: String, seed: u64, dim: usize) -> UpsertRecord {
    let mut v = vec![0.0f32; dim];
    v[seed as usize % dim] = 1.0;
    v[(seed as usize + 1) % dim] = 0.5;
    UpsertRecord {
        id: Some(id),
        doc_id: None,
        vector: v,
        payload: gen_rich_payload(seed),
        sparse: None,
    }
}

/// Live payloads read back by id (not through any payload index).
fn refresh(store: &VerifiedStore, model: &mut std::collections::HashMap<String, Value>, id: &str) {
    match store.get(id).unwrap() {
        Some(r) => model.insert(id.to_string(), r.payload),
        None => model.remove(id),
    };
}

fn assert_filters_match(
    store: &VerifiedStore,
    model: &std::collections::HashMap<String, Value>,
    filters: &[FilterExpr],
) -> std::result::Result<(), TestCaseError> {
    for f in filters {
        let want: HashSet<String> = model
            .iter()
            .filter(|(_, p)| f.matches(p))
            .map(|(id, _)| id.clone())
            .collect();
        let got: HashSet<String> = store
            .list(Some(f), None)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        prop_assert_eq!(&got, &want, "list mismatch for filter {:?}", f);
        prop_assert_eq!(store.count(Some(f)).unwrap(), want.len());
    }
    let all: HashSet<String> = store
        .list(None, None)
        .unwrap()
        .into_iter()
        .map(|r| r.id)
        .collect();
    prop_assert_eq!(all, model.keys().cloned().collect::<HashSet<_>>());
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Payload indexes stay exact while snapshots are held (writes land in the Delta layers),
    /// across folds past the fold size, compaction, and an index rebuilt mid-way.
    #[test]
    fn prop_layered_meta_index_parity_under_pinned_snapshots(
        init_seeds in prop::collection::vec(0u64..1000, 16..=32),
        ops in prop::collection::vec(layer_op_strategy(32), 0..24),
        filters in prop::collection::vec(filter_ast_strategy(), 6..=10),
    ) {
        let dim = 16usize;
        let store = VerifiedStore::in_memory(Some(dim), Metric::Cosine).unwrap();
        register_all_indexes(&store);
        let mut model = std::collections::HashMap::new();
        let n_init = init_seeds.len();
        let recs: Vec<UpsertRecord> = init_seeds
            .iter()
            .enumerate()
            .map(|(i, &seed)| layer_rec(format!("id_{i:02}"), seed, dim))
            .collect();
        store.upsert(recs).unwrap();
        for i in 0..n_init {
            refresh(&store, &mut model, &format!("id_{i:02}"));
        }
        let mut pin = None;
        let mut bursts = 0usize;
        for op in ops {
            match op {
                LayerOp::Mutate(m) => {
                    let id = match m {
                        MutationOp::Upsert { doc_idx, gen_tag } => {
                            let id = format!("id_{:02}", doc_idx % n_init);
                            let seed = (doc_idx as u64) * 31 + gen_tag as u64;
                            store.upsert(vec![layer_rec(id.clone(), seed, dim)]).unwrap();
                            id
                        }
                        MutationOp::Patch { doc_idx, score_bump } => {
                            let id = format!("id_{:02}", doc_idx % n_init);
                            let patch = json!({ "rank": score_bump, "tag": ["ml", "simd"] });
                            store.patch_payload(&id, patch).unwrap();
                            id
                        }
                        MutationOp::UpdatePayload { doc_idx, active } => {
                            let id = format!("id_{:02}", doc_idx % n_init);
                            let p = json!({ "tag": "rust", "active": active, "score": 2.5 });
                            store.update(&id, None, Some(p)).unwrap();
                            id
                        }
                        MutationOp::Delete { doc_idx } => {
                            let id = format!("id_{:02}", doc_idx % n_init);
                            store.delete(std::slice::from_ref(&id)).unwrap();
                            id
                        }
                    };
                    refresh(&store, &mut model, &id);
                }
                LayerOp::Pin => pin = Some(store.pin_version()),
                LayerOp::Unpin => pin = None,
                LayerOp::Burst(seed) => {
                    let held = store.pin_version();
                    for k in 0..1100u64 {
                        let id = format!("b{bursts}_{k}");
                        store.upsert(vec![layer_rec(id.clone(), seed + k, dim)]).unwrap();
                        refresh(&store, &mut model, &id);
                    }
                    // Rewrite and delete rows the burst put in the Delta, then rows of Main.
                    for k in (0..1100u64).step_by(7) {
                        let id = format!("b{bursts}_{k}");
                        if k % 2 == 0 {
                            store.delete(std::slice::from_ref(&id)).unwrap();
                        } else {
                            store.update(&id, None, Some(gen_rich_payload(seed * 3 + k))).unwrap();
                        }
                        refresh(&store, &mut model, &id);
                    }
                    drop(held);
                    bursts += 1;
                }
                LayerOp::Compact => store.compact().unwrap(),
                LayerOp::ReindexTag => {
                    prop_assert!(store.drop_payload_index("tag").unwrap());
                    store.create_payload_index("tag", FieldIndexType::Keyword).unwrap();
                }
            }
            assert_filters_match(&store, &model, &filters[..2])?;
        }
        assert_filters_match(&store, &model, &filters)?;
        drop(pin);
    }
}

/// Folds race with writes, pinned readers, compaction and index rebuilds; the indexes match the
/// payloads afterwards.
#[test]
fn layered_meta_index_survives_concurrent_folds() {
    let dim = 16usize;
    let store = Arc::new(VerifiedStore::in_memory(Some(dim), Metric::Cosine).unwrap());
    register_all_indexes(&store);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reader = {
        let (store, stop) = (Arc::clone(&store), Arc::clone(&stop));
        thread::spawn(move || {
            let f = FilterExpr::from_json(r#"{"op":"eq","key":"tag","value":"rust"}"#).unwrap();
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let _pin = store.pin_version();
                let _ = store.count(Some(&f)).unwrap();
            }
        })
    };
    let churn = {
        let (store, stop) = (Arc::clone(&store), Arc::clone(&stop));
        thread::spawn(move || {
            let mut i = 0u32;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                match i % 3 {
                    0 => store.compact().unwrap(),
                    1 => {
                        store.drop_payload_index("rank").unwrap();
                        store
                            .create_payload_index("rank", FieldIndexType::Integer)
                            .unwrap();
                    }
                    _ => {}
                }
                thread::sleep(std::time::Duration::from_millis(15));
                i += 1;
            }
        })
    };
    // Payload rewrites of rows a fold may have frozen.
    let rewriter = {
        let (store, stop) = (Arc::clone(&store), Arc::clone(&stop));
        thread::spawn(move || {
            let mut k = 0u64;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let id = format!("w{}", (k * 13) % 4000);
                store
                    .update(&id, None, Some(gen_rich_payload(k * 5 + 1)))
                    .unwrap();
                k += 1;
            }
        })
    };
    let mut pin = store.pin_version();
    for k in 0..12_000u64 {
        if k % 1000 == 0 {
            pin = store.pin_version();
        }
        store
            .upsert(vec![layer_rec(format!("w{}", k % 4000), k, dim)])
            .unwrap();
        if k % 5 == 0 {
            store.delete(&[format!("w{}", (k * 7) % 4000)]).unwrap();
        }
    }
    drop(pin);
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    reader.join().unwrap();
    churn.join().unwrap();
    rewriter.join().unwrap();
    let mut model = std::collections::HashMap::new();
    for k in 0..4000 {
        refresh(&store, &mut model, &format!("w{k}"));
    }
    let filters: Vec<FilterExpr> = [
        r#"{"op":"eq","key":"tag","value":"rust"}"#,
        r#"{"op":"gte","key":"rank","value":0}"#,
        r#"{"op":"not","filter":{"op":"lt","key":"score","value":2.0}}"#,
        r#"{"op":"eq","key":"active","value":true}"#,
        r#"{"op":"gt","key":"created","value":"2025-03-10T11:00:00Z"}"#,
        r#"{"op":"in","key":"meta.tier","values":["pro",""]}"#,
    ]
    .iter()
    .map(|j| FilterExpr::from_json(j).unwrap())
    .collect();
    assert_filters_match(&store, &model, &filters).unwrap();
}
