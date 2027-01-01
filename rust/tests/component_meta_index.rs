//! Component, failure-injection, concurrency, and property tests for v0.3.0 PR 3:
//! - Opt-in `roaring::RoaringBitmap` + `BTreeMap` metadata indexes (`Keyword`, `Integer`, `Float`, `Bool`, `Datetime`)
//! - Strict `patch_payload`, fast `count(filter?)`, `stats()` observability, and concurrent hot `snapshot()`

use crate::common;
use common::SearchRows;
use common::ids::{IdName, rid};
use common::{cases, mmr_of};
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
    FieldIndexType, FilterExpr, Metric, Payload, SearchOptions, UltrafineError, UpsertRecord,
    VerifiedStore, payload,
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

fn gen_rich_payload(seed: u64) -> Payload {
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

    m.into()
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
        tag_vals.clone().prop_map(|v| FilterExpr::eq("tag", v)),
        tag_vals.clone().prop_map(|v| FilterExpr::ne("tag", v)),
        prop::collection::vec(tag_vals.clone(), 0..=3).prop_map(|vs| FilterExpr::is_in("tag", vs)),
        prop::collection::vec(tag_vals.clone(), 0..=3).prop_map(|vs| FilterExpr::not_in("tag", vs)),
        prop::collection::vec(tag_vals.clone(), 0..=3).prop_map(|vs| FilterExpr::any("tag", vs)),
        prop::collection::vec(tag_vals, 0..=2).prop_map(|vs| FilterExpr::all("tag", vs)),
        Just(FilterExpr::is_empty("tag")),
        Just(FilterExpr::contains("tag", json!("ml"))),
        Just(FilterExpr::icontains("tag", "ML")),
        rank_vals.clone().prop_map(|v| FilterExpr::eq("rank", v)),
        rank_vals.clone().prop_map(|v| FilterExpr::ne("rank", v)),
        rank_vals.clone().prop_map(|v| FilterExpr::gt("rank", v)),
        rank_vals.clone().prop_map(|v| FilterExpr::gte("rank", v)),
        rank_vals.clone().prop_map(|v| FilterExpr::lt("rank", v)),
        rank_vals.clone().prop_map(|v| FilterExpr::lte("rank", v)),
        prop::collection::vec(rank_vals.clone(), 0..=3).prop_map(|vs| FilterExpr::all("rank", vs)),
        score_vals.clone().prop_map(|v| FilterExpr::gte("score", v)),
        score_vals.prop_map(|v| FilterExpr::lt("score", v)),
        bool_vals.clone().prop_map(|v| FilterExpr::eq("active", v)),
        bool_vals.prop_map(|v| FilterExpr::gt("active", v)),
        date_vals.clone().prop_map(|v| FilterExpr::eq("created", v)),
        date_vals
            .clone()
            .prop_map(|v| FilterExpr::gte("created", v)),
        date_vals.prop_map(|v| FilterExpr::lte("created", v)),
        Just(FilterExpr::eq("meta.tier", json!("pro"))),
        Just(FilterExpr::is_empty("meta.tier")),
        Just(FilterExpr::eq("unindexed_col", json!(1))),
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
    #![proptest_config(cases(32))]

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
            init_recs.push(UpsertRecord::new(v).with_id(rid(format!("id_{i:02}"))).with_doc_id(format!("doc_{}", i / 3)).with_payload(gen_rich_payload(seed)));
        }
        oracle.upsert(init_recs.clone()).unwrap();
        indexed.upsert(init_recs).unwrap();

        for op in ops {
            match op {
                MutationOp::Upsert { doc_idx, gen_tag } => {
                    let i = doc_idx % n_init;
                    let mut v = vec![0.0f32; dim];
                    v[(i + gen_tag) % dim] = 1.0;
                    let rec = UpsertRecord::new(v).with_id(rid(format!("id_{i:02}"))).with_doc_id(format!("doc_{}", i / 3)).with_payload(gen_rich_payload((doc_idx as u64) * 31 + gen_tag as u64));
                    oracle.upsert(vec![rec.clone()]).unwrap();
                    indexed.upsert(vec![rec]).unwrap();
                }
                MutationOp::Patch { doc_idx, score_bump } => {
                    let id = format!("id_{:02}", doc_idx % n_init);
                    let patch = payload!({
                        "rank": score_bump,
                        "meta": { "tier": if score_bump >= 0 { "pro" } else { "free" } }
                    });
                    let r1 = oracle.patch_payload(rid(&id), patch.clone()).unwrap();
                    let r2 = indexed.patch_payload(rid(&id), patch).unwrap();
                    prop_assert_eq!(r1, r2);
                }
                MutationOp::UpdatePayload { doc_idx, active } => {
                    let id = format!("id_{:02}", doc_idx % n_init);
                    let p = payload!({
                        "tag": (["ml", "rust"][doc_idx % 2]),
                        "active": active,
                        "rank": doc_idx as i64,
                        "created": "2025-03-10T12:00:00Z",
                    });
                    let r1 = oracle.update_payload(rid(&id), p.clone()).unwrap();
                    let r2 = indexed.update_payload(rid(&id), p).unwrap();
                    prop_assert_eq!(r1, r2);
                }
                MutationOp::Delete { doc_idx } => {
                    let id = format!("id_{:02}", doc_idx % n_init);
                    let d1 = oracle.delete(&[rid(&id)]).unwrap();
                    let d2 = indexed.delete(&[rid(id)]).unwrap();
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
                .map(|r| r.id.name())
                .collect();
            let list_indexed: HashSet<String> = indexed
                .list(Some(f), None).unwrap()
                .into_iter()
                .map(|r| r.id.name())
                .collect();
            prop_assert_eq!(list_oracle, list_indexed, "list mismatch for filter {:?}", f);

            let allowed_ids = if use_allowed == 1 {
                Some((0..n_init).step_by(2).map(|i| rid(format!("id_{i:02}"))).collect())
            } else {
                None
            };
            let allowed_doc_ids = if use_allowed == 2 {
                Some((0..4).map(|d| format!("doc_{d}")).collect())
            } else {
                None
            };
            let mut opts = SearchOptions::default().with_k(10).with_filter(f.clone());
            opts.allowed_ids = allowed_ids;
            opts.allowed_doc_ids = allowed_doc_ids;
            let res_oracle = oracle.search(&q, &opts).unwrap();
            let res_indexed = indexed.search(&q, &opts).unwrap();
            prop_assert_eq!(res_oracle.cert.total_docs, res_indexed.cert.total_docs);
            let ids_o: Vec<String> = res_oracle.hits.iter().map(|h| h.id.name()).collect();
            let ids_i: Vec<String> = res_indexed.hits.iter().map(|h| h.id.name()).collect();
            prop_assert_eq!(ids_o, ids_i, "search hits mismatch for filter {:?}", f);
        }
    }
}

#[test]
fn component_meta_index_lifecycle_persistence_and_compact() {
    assert_eq!(
        "keyword".parse::<FieldIndexType>().unwrap().to_string(),
        "keyword"
    );
    assert_eq!(
        "int".parse::<FieldIndexType>().unwrap().to_string(),
        "integer"
    );
    assert_eq!(
        "FLOAT".parse::<FieldIndexType>().unwrap().to_string(),
        "float"
    );
    assert_eq!(
        "boolean".parse::<FieldIndexType>().unwrap().to_string(),
        "bool"
    );
    assert_eq!(
        "date".parse::<FieldIndexType>().unwrap().to_string(),
        "datetime"
    );
    assert!(matches!(
        "geo".parse::<FieldIndexType>(),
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
        .map(|i| {
            UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec())
                .with_id(rid(format!("rec_{i:02}")))
                .with_doc_id(format!("doc_{}", i / 3))
                .with_payload(payload!({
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
                }))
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
        FilterExpr::is_in("weight", vec![json!(0.25), json!(999.5)]),
        FilterExpr::is_in("weight", vec![json!("bad")]),
        FilterExpr::not_in(
            "weight",
            vec![json!(0.25), json!(999.5), json!(9_007_199_254_740_993_i64)],
        ),
        FilterExpr::not_in("weight", vec![json!(0.25), json!(999.5)]),
        FilterExpr::gt("tenant", json!("a")),
        FilterExpr::all("tags", vec![json!("t_0"), json!("common")]),
        FilterExpr::not_in("year", vec![json!(2020), json!(2024)]),
        FilterExpr::all("year", vec![json!(2020), json!(2021)]),
        FilterExpr::all("tags", vec![json!("missing_tag"), json!("common")]),
        FilterExpr::all("tags", vec![json!("t_0"), json!("missing_tag")]),
        FilterExpr::not_in(
            "tags",
            vec![json!("t_0"), json!("missing_tag"), json!("common")],
        ),
        FilterExpr::ne("weight", json!(999.5)),
        FilterExpr::ne("year", json!(9999)),
        FilterExpr::ne("published", json!("2099-01-01T00:00:00Z")),
        FilterExpr::ne("active", json!(true)),
        FilterExpr::contains("year", json!(2020)),
        FilterExpr::contains("tenant", json!("ac")),
        FilterExpr::eq("published", json!(123)),
        FilterExpr::lt("published", json!("2022-01-01T00:00:00Z")),
        FilterExpr::gt("active", json!(false)),
        FilterExpr::And { filters: vec![] },
        FilterExpr::Or { filters: vec![] },
    ];
    for ef in &extra_filters {
        let _ = store.count(Some(ef)).unwrap();
    }

    let f = FilterExpr::And {
        filters: vec![
            FilterExpr::eq("tenant", json!("acme")),
            FilterExpr::gte("year", json!(2022)),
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
            &mmr_of(
                &SearchOptions::default().with_k(3).with_filter(f.clone()),
                10,
                0.5,
            ),
        )
        .unwrap();
    assert!(!mmr.hits.is_empty());

    // WAL mutations AFTER checkpoint (without another checkpoint yet) to test load() WAL replay with indexes!
    store
        .update(
            rid("rec_05"),
            &docs[0..384],
            payload!({
                "tenant": "acme",
                "year": 2024,
                "weight": 9.5,
                "active": true,
                "published": "2024-01-01T00:00:00Z",
                "tags": ["t_1", "common"],
                "nested": { "tier": "gold" }
            }),
        )
        .unwrap();
    store
        .update_payload(
            rid("rec_01"),
            payload!({
                "tenant": "acme",
                "year": 2024,
                "weight": 9.5,
                "active": true,
                "published": "2024-01-01T00:00:00Z",
                "nested": { "tier": "gold" }
            }),
        )
        .unwrap();
    let del_old = FilterExpr::lt("weight", json!(0.5));
    let deleted = store.delete_by_filter(&del_old).unwrap();
    assert!(deleted >= 1);
    assert_eq!(store.delete(&[rid("rec_02"), rid("rec_03")]).unwrap(), 2);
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
    mem.upsert(vec![
        UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0])
            .with_id(rid("m1"))
            .with_payload(payload!({"k": "v"})),
    ])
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
        .map(|i| {
            UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec())
                .with_id(rid(format!("p_{i:02}")))
                .with_payload(if i == 15 {
                    payload!({ "nested": 1 })
                } else {
                    payload!({
                        "nested": { "a": 1, "b": "keep" },
                        "tag": if i % 2 == 0 { "even" } else { "odd" },
                    })
                })
        })
        .collect();
    store.upsert(recs).unwrap();
    store
        .create_payload_index("tag", FieldIndexType::Keyword)
        .unwrap();

    assert!(
        !store
            .patch_payload(rid("does_not_exist"), payload!({"a": 1}))
            .unwrap()
    );
    assert!(
        store
            .patch_payload(
                rid("p_00"),
                payload!({"nested": {"a": 99, "c": true}, "tag": "odd"})
            )
            .unwrap()
    );
    assert!(
        store
            .patch_payload(
                rid("p_15"),
                payload!({"tag": "converted", "nested": {"a": 2}})
            )
            .unwrap()
    );
    let rec0 = store.get(rid("p_00")).unwrap().unwrap();
    assert_eq!(rec0.payload["nested"]["a"], 99);
    assert_eq!(rec0.payload["nested"]["b"], "keep");
    assert_eq!(rec0.payload["nested"]["c"], true);
    assert_eq!(
        store.get(rid("p_15")).unwrap().unwrap().payload,
        payload!({"tag": "converted", "nested": {"a": 2}})
    );

    let mem = VerifiedStore::options()
        .name("mem_patch")
        .dim(4)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    mem.upsert(vec![
        UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0])
            .with_id(rid("x"))
            .with_payload(payload!({"a": 1})),
    ])
    .unwrap();
    assert!(mem.patch_payload(rid("x"), payload!({"b": 2})).unwrap());
    assert_eq!(
        mem.get(rid("x")).unwrap().unwrap().payload,
        payload!({"a": 1, "b": 2})
    );
    assert!(mem.update_vector(rid("x"), &[0.0, 1.0, 0.0, 0.0]).unwrap());
    assert_eq!(
        mem.delete_by_filter(&FilterExpr::eq("a", json!(1)))
            .unwrap(),
        1
    );

    let q = &queries[0..384];
    let q64: Vec<f64> = q.iter().map(|&x| x as f64).collect();
    let _ = store.search(q, &SearchOptions::default()).unwrap();
    let _ = store.search(&q64, &SearchOptions::default()).unwrap();
    let _ = store
        .search_rows(&[q.to_vec(), q.to_vec()], &SearchOptions::default())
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
        snap_loaded.get(rid("p_00")).unwrap().unwrap().payload["nested"]["a"],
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
        live_reloaded.get(rid("p_00")).unwrap().unwrap().payload["nested"]["a"],
        99
    );
    assert_eq!(
        live_reloaded.get(rid("p_15")).unwrap().unwrap().payload["tag"],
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
        .map(|i| {
            UpsertRecord::new(vec![1.0, (i as f32) * 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .with_id(rid(format!("id_{i:02}")))
                .with_payload(payload!({
                    "tenant": if i < 5 { "acme" } else { "beta" },
                    "year": if i == 4 || i == 9 { 2022 } else { 2020 },
                    "note": if i % 2 == 0 { "hit" } else { "miss" },
                }))
        })
        .collect();
    store.upsert(recs).unwrap();

    let small_unc = FilterExpr::And {
        filters: vec![
            FilterExpr::eq("year", json!(2022)),
            FilterExpr::contains("note", json!("hit")),
        ],
    };
    let med_def = FilterExpr::eq("tenant", json!("acme"));
    let med_unc = FilterExpr::And {
        filters: vec![med_def.clone(), FilterExpr::contains("note", json!("hit"))],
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
                    FilterExpr::contains("note", json!("hit")),
                    FilterExpr::eq("year", json!(2022)),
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
                    FilterExpr::eq("tenant", json!("nobody")),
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
    UpsertRecord::new(v)
        .with_id(rid(id))
        .with_payload(gen_rich_payload(seed))
}

/// Live payloads read back by id (not through any payload index).
fn refresh(
    store: &VerifiedStore,
    model: &mut std::collections::HashMap<String, Payload>,
    id: &str,
) {
    match store.get(rid(id)).unwrap() {
        Some(r) => model.insert(id.to_string(), r.payload),
        None => model.remove(id),
    };
}

fn assert_filters_match(
    store: &VerifiedStore,
    model: &std::collections::HashMap<String, Payload>,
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
            .map(|r| r.id.name())
            .collect();
        prop_assert_eq!(&got, &want, "list mismatch for filter {:?}", f);
        prop_assert_eq!(store.count(Some(f)).unwrap(), want.len());
    }
    let all: HashSet<String> = store
        .list(None, None)
        .unwrap()
        .into_iter()
        .map(|r| r.id.name())
        .collect();
    prop_assert_eq!(all, model.keys().cloned().collect::<HashSet<_>>());
    Ok(())
}

proptest! {
    #![proptest_config(cases(24))]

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
                            let patch = payload!({ "rank": score_bump, "tag": ["ml", "simd"] });
                            store.patch_payload(rid(&id), patch).unwrap();
                            id
                        }
                        MutationOp::UpdatePayload { doc_idx, active } => {
                            let id = format!("id_{:02}", doc_idx % n_init);
                            let p = payload!({ "tag": "rust", "active": active, "score": 2.5 });
                            store.update_payload(rid(&id), p).unwrap();
                            id
                        }
                        MutationOp::Delete { doc_idx } => {
                            let id = format!("id_{:02}", doc_idx % n_init);
                            store.delete(&[rid(&id)]).unwrap();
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
                            store.delete(&[rid(&id)]).unwrap();
                        } else {
                            store.update_payload(rid(&id), gen_rich_payload(seed * 3 + k)).unwrap();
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
                    .update_payload(rid(&id), gen_rich_payload(k * 5 + 1))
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
            store
                .delete(&[rid(format!("w{}", (k * 7) % 4000))])
                .unwrap();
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

/// `in`, `nin` and `any` with few and many values, alone and as the second term of an AND, over
/// overlapping sets (a tag array holds up to three values), missing and repeated values.
#[test]
fn set_filters_match_payloads_for_any_number_of_values() {
    let store = VerifiedStore::in_memory(Some(2), Metric::Cosine).unwrap();
    for (key, kind) in [
        ("group", FieldIndexType::Keyword),
        ("tags", FieldIndexType::Keyword),
        ("num", FieldIndexType::Integer),
        ("half", FieldIndexType::Bool),
    ] {
        store.create_payload_index(key, kind).unwrap();
    }
    let recs: Vec<UpsertRecord> = (0..1200usize)
        .map(|i| {
            let g = i * 7 % 60;
            UpsertRecord::new(vec![1.0, i as f32])
                .with_id(rid(format!("r{i}")))
                .with_payload(payload!({
                    "group": format!("g{g}"),
                    "tags": [format!("g{g}"), format!("g{}", (g + 1) % 60), format!("g{}", i % 5)],
                    "num": g,
                    "half": i % 2 == 0,
                }))
        })
        .collect();
    let mut model = std::collections::HashMap::new();
    store.upsert(recs).unwrap();
    for i in 0..1200 {
        refresh(&store, &mut model, &format!("r{i}"));
    }
    let mut filters = Vec::new();
    for n in [0usize, 1, 2, 15, 16, 17, 70] {
        // From 61 on: values that no row has, then repeated ones.
        let names: Vec<_> = (0..n).map(|v| format!("g{}", v * 11 % 65)).collect();
        let nums: Vec<_> = (0..n).map(|v| v * 11 % 65).collect();
        for op in ["in", "nin", "any"] {
            for f in [
                json!({"op": op, "key": "group", "values": names}),
                json!({"op": op, "key": "tags", "values": names}),
                json!({"op": op, "key": "num", "values": nums}),
            ] {
                let and = json!({"op": "and", "filters": [
                    {"op": "eq", "key": "half", "value": true},
                    {"op": "lt", "key": "num", "value": 9},
                    f.clone(),
                ]});
                filters.extend([f, and].map(|f| serde_json::from_value(f).unwrap()));
            }
        }
    }
    assert_filters_match(&store, &model, &filters).unwrap();
    store.compact().unwrap();
    assert_filters_match(&store, &model, &filters).unwrap();
}

/// Ordered `probe_slots` and `probe_keys` over `SortedKeys` and `Bool` in an `AND`
/// with a small running set: 1, 2, 8, 12 and 40 values (linear and branchless binary search),
/// adjacent merged spans, duplicate and absent keys, small vs large spans per key, and active
/// `removed` and `recent` entries (both before and after compaction, plus Delta layers).
#[test]
fn ordered_probes_handle_spans_removed_recent_and_deltas() {
    let store = VerifiedStore::in_memory(Some(2), Metric::Cosine).unwrap();
    for (key, kind) in [
        ("sel", FieldIndexType::Integer),
        ("cat", FieldIndexType::Integer),
        ("flag", FieldIndexType::Bool),
    ] {
        store.create_payload_index(key, kind).unwrap();
    }
    // 6,000 rows so the base rebuilds (threshold 4,096) with a populated `pos` array, then
    // follow-up updates/deletes/inserts populate `removed` and `recent` without rebuilding.
    let n = 6000usize;
    let recs: Vec<UpsertRecord> = (0..n)
        .map(|i| {
            // cat in 0..100: keys 0..20 hold 10 rows each, keys 20..100 hold ~72 rows each.
            let cat = if i < 200 { i / 10 } else { 20 + (i % 80) };
            UpsertRecord::new(vec![1.0, (i % 17) as f32])
                .with_id(rid(format!("r{i}")))
                .with_payload(payload!({
                    "sel": (i % 100) as i64,
                    "cat": cat as i64,
                    "flag": i % 3 == 0,
                }))
        })
        .collect();
    store.upsert(recs).unwrap();
    store.compact().unwrap();

    // Populate `removed` and `recent` in Main (fewer than 4,096 writes so base stays intact):
    // update 40 rows (removes old base entry, inserts into recent), delete 20, insert 30 new.
    for i in (0..400).step_by(10) {
        store
            .update_payload(
                rid(format!("r{i}")),
                payload!({
                    "sel": 0i64,
                    "cat": ((i / 10) % 50) as i64,
                    "flag": true,
                }),
            )
            .unwrap();
    }
    let del_ids: Vec<_> = (500..520).map(|i| rid(format!("r{i}"))).collect();
    store.delete(&del_ids).unwrap();
    let extra: Vec<UpsertRecord> = (n..n + 30)
        .map(|i| {
            UpsertRecord::new(vec![1.0, 0.5])
                .with_id(rid(format!("r{i}")))
                .with_payload(payload!({
                    "sel": 0i64,
                    "cat": (i % 25) as i64,
                    "flag": false,
                }))
        })
        .collect();
    store.upsert(extra).unwrap();

    // Also pin a snapshot and write a few rows into a sparse Delta layer (no `pos`).
    let _pin = store.pin_version();
    for i in 0..15usize {
        store
            .update_payload(
                rid(format!("r{}", 1000 + i)),
                payload!({
                    "sel": 0i64,
                    "cat": (30 + i) as i64,
                    "flag": i % 2 == 0,
                }),
            )
            .unwrap();
    }

    let mut model = std::collections::HashMap::new();
    for i in 0..n + 30 {
        refresh(&store, &mut model, &format!("r{i}"));
    }

    let small_sets: Vec<Vec<i64>> = vec![
        vec![],
        vec![5],                                  // single key, small span
        vec![5, 5],                               // duplicate collapsing to 1 key
        vec![25],                                 // single key, larger span
        vec![1, 2, 3],                            // adjacent merged spans, small total
        vec![0, 2, 4, 6, 8, 10, 12],              // 7 disjoint small spans
        vec![20, 22, 24, 26, 28, 30],             // 6 large spans (linear `in_spans` <= 8)
        (20..32).map(|x| x * 2 % 95).collect(),   // 12 large spans (branchless binary search)
        (0..40).map(|x| (x * 3) % 110).collect(), // 40 values incl. absent keys (>= 100)
        vec![999, 1000],                          // all absent
    ];
    let mut filters = Vec::new();
    // Running sets of ~1% (`sel == 0`, ~100 rows) and ~5% (`sel < 5`, ~350 rows) so `Ne`/`Nin`
    // and large `In`/`Any` always hit the `probe` path (`possible * 16 <= est`).
    for running in [
        json!({"op": "eq", "key": "sel", "value": 0}),
        json!({"op": "lt", "key": "sel", "value": 5}),
    ] {
        // Ne on small span (key 5: 10 rows) and large span (key 25: ~72 rows).
        for v in [5i64, 25, 999] {
            filters.push(
                serde_json::from_value(json!({
                    "op": "and",
                    "filters": [running.clone(), {"op": "ne", "key": "cat", "value": v}]
                }))
                .unwrap(),
            );
        }
        // Range probe on small span (`cat >= 1 AND cat <= 2`, 20 rows).
        filters.push(
            serde_json::from_value(json!({
                "op": "and",
                "filters": [
                    running.clone(),
                    {"op": "gte", "key": "cat", "value": 1},
                    {"op": "lte", "key": "cat", "value": 2},
                ]
            }))
            .unwrap(),
        );
        // Bool `probe_keys` via `in`/`nin`.
        for op in ["in", "nin"] {
            filters.push(
                serde_json::from_value(json!({
                    "op": "and",
                    "filters": [running.clone(), {"op": op, "key": "flag", "values": [true]}]
                }))
                .unwrap(),
            );
            filters.push(
                serde_json::from_value(json!({
                    "op": "and",
                    "filters": [running.clone(), {"op": op, "key": "flag", "values": [true, false]}]
                }))
                .unwrap(),
            );
        }
        for vals in &small_sets {
            for op in ["in", "nin", "any"] {
                filters.push(
                    serde_json::from_value(json!({
                        "op": "and",
                        "filters": [running.clone(), {"op": op, "key": "cat", "values": vals}]
                    }))
                    .unwrap(),
                );
            }
        }
    }
    assert_filters_match(&store, &model, &filters).unwrap();
    drop(_pin);
    store.compact().unwrap();
    assert_filters_match(&store, &model, &filters).unwrap();
}

/// Settled `SortedKeys` single-key `Eq` routes through `ScanMask::Slice` (parallel, batched,
/// clustered, contiguous, empty, sparse, hybrid, count) and matches an unindexed store bit-for-bit,
/// including across dirty overlays, fallback values, and `Float`/`Datetime` fields.
#[test]
fn ordered_eq_slice_fast_path_matches_unindexed_across_modes() {
    use ultrafine_vec::{HybridSearchOptions, INLINE, SparseSearchOptions, SparseVector};

    const N: usize = 9_000;
    const DIM: usize = 8;
    let indexed = VerifiedStore::in_memory(Some(DIM), Metric::Cosine).unwrap();
    let plain = VerifiedStore::in_memory(Some(DIM), Metric::Cosine).unwrap();

    let mut s = 0x51a7u64;
    let mut next_f = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 40) as f32) / ((1u64 << 24) as f32) - 0.5
    };
    let recs: Vec<UpsertRecord> = (0..N)
        .map(|i| {
            let v: Vec<f32> = (0..DIM).map(|_| next_f()).collect();
            let sp =
                SparseVector::new(vec![(i % 13) as u32, 100], vec![1 + (i % 5) as u16, 2]).unwrap();
            let pl = payload!({
                // Scattered > 8192 matches (`i % 10 != 9` -> 8100, plus `i % 2 == 0` -> 4500,
                // and `big == 0` -> 8400 scattered across all 9000 slots so parallel chunking runs).
                "big": if i % 15 == 0 { 1i64 } else { 0i64 },
                // Clustered (`20..60`, 40 slots with span < 4 * count) and contiguous (`100..200`).
                "clust": if (20..60).contains(&i) && i % 2 == 0 { 1i64 } else { 2i64 },
                "run": if (100..200).contains(&i) { 7i64 } else { 0i64 },
                "score": if i % 10 == 0 { 1.5f64 } else { 2.5f64 },
                "ts": if i % 10 == 0 { "2026-01-01T00:00:00Z" } else { "2026-06-01T00:00:00Z" },
            });
            UpsertRecord::new(v)
                .with_id(i as u64)
                .with_payload(pl)
                .with_sparse(sp)
        })
        .collect();
    indexed.upsert(recs.clone()).unwrap();
    plain.upsert(recs).unwrap();

    // Creating payload indexes after upsert runs `settle_field` on Integer, Float, and Datetime.
    indexed
        .create_payload_index("big", FieldIndexType::Integer)
        .unwrap();
    indexed
        .create_payload_index("clust", FieldIndexType::Integer)
        .unwrap();
    indexed
        .create_payload_index("run", FieldIndexType::Integer)
        .unwrap();
    indexed
        .create_payload_index("score", FieldIndexType::Float)
        .unwrap();
    indexed
        .create_payload_index("ts", FieldIndexType::Datetime)
        .unwrap();

    let q1: Vec<f32> = (0..DIM).map(|_| next_f()).collect();
    let q_batch: Vec<f32> = (0..4 * DIM).map(|_| next_f()).collect();
    let sp_q = SparseVector::new(vec![0, 3, 100], vec![3, 2, 1]).unwrap();

    let filters = [
        FilterExpr::eq("big", 0i64),
        FilterExpr::eq("big", 999i64), // empty slice
        FilterExpr::eq("clust", 1i64), // clustered slice
        FilterExpr::eq("run", 7i64),   // contiguous slice
        FilterExpr::eq("score", 1.5f64),
        FilterExpr::eq("ts", "2026-01-01T00:00:00Z"),
    ];
    for flt in &filters {
        assert_eq!(
            indexed.count(Some(flt)).unwrap(),
            plain.count(Some(flt)).unwrap()
        );
        for threads in [INLINE, None] {
            let opts = SearchOptions::default()
                .with_k(10)
                .with_filter(Some(flt.clone()))
                .with_threads(threads);
            let a = indexed.search(&q1, &opts).unwrap();
            let b = plain.search(&q1, &opts).unwrap();
            assert_eq!(a.hits, b.hits);
            assert_eq!(a.cert, b.cert);

            let ba = indexed.search_batch(&q_batch, DIM, &opts).unwrap();
            let bb = plain.search_batch(&q_batch, DIM, &opts).unwrap();
            for (ra, rb) in ba.iter().zip(&bb) {
                assert_eq!(ra.hits, rb.hits);
                assert_eq!(ra.cert, rb.cert);
            }
        }
        let sp_opts = SparseSearchOptions::default()
            .with_k(10)
            .with_filter(Some(flt.clone()));
        assert_eq!(
            indexed.search_sparse(&sp_q, &sp_opts).unwrap().hits,
            plain.search_sparse(&sp_q, &sp_opts).unwrap().hits
        );
        let hy_opts = HybridSearchOptions::default()
            .with_k(10)
            .with_filter(Some(flt.clone()));
        assert_eq!(
            indexed.search_hybrid(&q1, &sp_q, &hy_opts).unwrap().hits,
            plain.search_hybrid(&q1, &sp_q, &hy_opts).unwrap().hits
        );
    }

    // Dirty overlay (`recent` + `removed` non-empty) and fallback slot must fall back cleanly.
    let extra = UpsertRecord::new(vec![0.1f32; DIM])
        .with_id(N as u64)
        .with_payload(payload!({"big": "not-an-int", "score": 1.5f64}));
    indexed.delete(&[0u64.into()]).unwrap();
    plain.delete(&[0u64.into()]).unwrap();
    indexed.upsert(vec![extra.clone()]).unwrap();
    plain.upsert(vec![extra]).unwrap();
    for flt in [FilterExpr::eq("big", 0i64), FilterExpr::eq("score", 1.5f64)] {
        let opts = SearchOptions::default().with_k(10).with_filter(Some(flt));
        let a = indexed.search(&q1, &opts).unwrap();
        let b = plain.search(&q1, &opts).unwrap();
        assert_eq!(a.hits, b.hits);
        assert_eq!(a.cert, b.cert);
    }
}
