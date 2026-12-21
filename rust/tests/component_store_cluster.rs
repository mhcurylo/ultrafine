//! `cluster_by`: compaction lays slots out by a payload field's key. Every search kind, filter
//! count and `state_hash` must be unchanged, and `list_page` (slot order) must show the rows
//! grouped by key, with write order kept inside a key.

#![allow(clippy::disallowed_methods)] // workload math, outside the ingest boundary
use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, Metric, SearchOptions, SparseVector, StoreConfig, StoredRecord,
    UltrafineError, UpsertRecord, VerifiedStore,
};

mod common;
use common::{hybrid_of, sparse_of};

const DIM: usize = 40;

fn lcg(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
}

const TENANTS: [&str; 3] = ["c", "a", "b"];

/// Row `i`: tenants interleaved, every 11th row without a tenant, every 13th with an array,
/// every 17th a duplicate vector (equal scores, ordered by id).
fn record(i: usize, s: &mut u64) -> UpsertRecord {
    let mut vector: Vec<f32> = (0..DIM).map(|_| lcg(s)).collect();
    if i.is_multiple_of(17) {
        vector = (0..DIM).map(|d| d as f32 - 7.0).collect();
    }
    let tenant: Value = if i.is_multiple_of(11) {
        Value::Null
    } else if i.is_multiple_of(13) {
        json!(["a", "b"])
    } else {
        json!(TENANTS[i % 3])
    };
    UpsertRecord {
        id: Some(format!("r{i:05}")),
        doc_id: None,
        vector,
        payload: json!({"tenant": tenant, "year": 2000 + (i % 7), "i": i}),
        sparse: Some(
            SparseVector::new(vec![(i % 5) as u32, 9], vec![(i % 3 + 1) as u16, 2]).unwrap(),
        ),
    }
}

fn listed(store: &VerifiedStore) -> Vec<StoredRecord> {
    let page = store.list_page(None, 100_000, None, false).unwrap();
    assert!(page.next.is_none());
    page.records
}

fn eq(key: &str, value: Value) -> FilterExpr {
    FilterExpr::Eq {
        key: key.into(),
        value,
    }
}

/// Dense, filtered dense, sparse and hybrid answers as `(id, score bits)`, plus filter counts.
fn answers(store: &VerifiedStore, seed: u64) -> Vec<Vec<(String, u64)>> {
    let mut s = seed;
    let filters = [
        None,
        Some(eq("tenant", json!("a"))),
        Some(FilterExpr::Gte {
            key: "year".into(),
            value: json!(2004),
        }),
    ];
    let sparse = SparseVector::new(vec![1, 9], vec![3, 1]).unwrap();
    let mut out = Vec::new();
    for _ in 0..4 {
        let q: Vec<f32> = (0..DIM).map(|_| lcg(&mut s)).collect();
        for f in &filters {
            let opts = SearchOptions {
                k: 12,
                filter: f.clone(),
                with_ties: true,
                ..Default::default()
            };
            let r = store.search(&q, &opts).unwrap();
            out.push(
                r.hits
                    .iter()
                    .map(|h| (h.id.clone(), h.score.to_bits()))
                    .collect(),
            );
            let opts = SearchOptions {
                k: 12,
                filter: f.clone(),
                ..Default::default()
            };
            let r = store.search_sparse(&sparse, &sparse_of(&opts)).unwrap();
            out.push(r.hits.iter().map(|h| (h.id.clone(), h.score)).collect());
            let r = store
                .search_hybrid(&q, &sparse, &hybrid_of(&opts, 2, 1))
                .unwrap();
            out.push(
                r.hits
                    .iter()
                    .map(|h| (h.id.clone(), h.score.to_bits()))
                    .collect(),
            );
            let n = store.count(f.as_ref()).unwrap();
            out.push(vec![(String::new(), n as u64)]);
        }
    }
    out
}

/// Tenant key of a listed record: `Some` for a scalar string, `None` otherwise.
fn tenant(r: &StoredRecord) -> Option<String> {
    r.payload["tenant"].as_str().map(str::to_owned)
}

/// Listed records are grouped by tenant in key order, keyless records last, and each group
/// keeps id (write) order.
fn assert_clustered(records: &[StoredRecord]) {
    let keys: Vec<Option<String>> = records.iter().map(tenant).collect();
    let rank = |k: &Option<String>| k.as_deref().map_or(u8::MAX, |t| t.as_bytes()[0]);
    assert!(
        keys.windows(2).all(|w| rank(&w[0]) <= rank(&w[1])),
        "not grouped: {keys:?}"
    );
    for w in records.windows(2) {
        if tenant(&w[0]) == tenant(&w[1]) {
            assert!(
                w[0].id < w[1].id,
                "write order lost: {} {}",
                w[0].id,
                w[1].id
            );
        }
    }
}

fn populated(store: &VerifiedStore, n: usize) {
    store
        .create_payload_index("tenant", FieldIndexType::Keyword)
        .unwrap();
    store
        .create_payload_index("year", FieldIndexType::Integer)
        .unwrap();
    let mut s = 7;
    let recs: Vec<UpsertRecord> = (0..n).map(|i| record(i, &mut s)).collect();
    for chunk in recs.chunks(37) {
        store.upsert(chunk.to_vec()).unwrap();
    }
    let dead: Vec<String> = (0..n).step_by(9).map(|i| format!("r{i:05}")).collect();
    store.delete(&dead).unwrap();
}

#[test]
fn cluster_by_groups_slots_and_keeps_every_answer() {
    let store = VerifiedStore::options()
        .name("c")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    populated(&store, 600);
    let before = answers(&store, 3);
    let hash = store.state_hash(None).unwrap();
    assert_eq!(store.cluster_key(), None);

    store.cluster_by(Some("tenant")).unwrap();
    assert_eq!(store.cluster_key().as_deref(), Some("tenant"));
    assert_clustered(&listed(&store));
    assert_eq!(answers(&store, 3), before);
    assert_eq!(store.state_hash(None).unwrap(), hash);

    // Rows written after the compaction follow in write order; the next compaction regroups.
    let mut s = 99;
    let more: Vec<UpsertRecord> = (600..700).map(|i| record(i, &mut s)).collect();
    store.upsert(more).unwrap();
    store.delete(&["r00001".to_string()]).unwrap();
    let before = answers(&store, 5);
    let tail: Vec<String> = listed(&store)[..]
        .iter()
        .rev()
        .take(5)
        .map(|r| r.id.clone())
        .collect();
    assert!(tail.iter().all(|id| id.as_str() >= "r00695"), "{tail:?}");
    store.compact().unwrap();
    assert_clustered(&listed(&store));
    assert_eq!(answers(&store, 5), before);

    // Clearing the key keeps the current order through later compactions.
    store.cluster_by(None).unwrap();
    assert_eq!(store.cluster_key(), None);
    let order: Vec<String> = listed(&store).into_iter().map(|r| r.id).collect();
    store.compact().unwrap();
    let after: Vec<String> = listed(&store).into_iter().map(|r| r.id).collect();
    assert_eq!(after, order);
}

#[test]
fn cluster_by_over_delta_layers_held_by_a_reader() {
    let store = VerifiedStore::options()
        .name("c")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    populated(&store, 300);
    // A held version makes later index writes land in Delta layers, not in Main.
    let pin = store.pin_version();
    let mut s = 11;
    let more: Vec<UpsertRecord> = (300..360).map(|i| record(i, &mut s)).collect();
    store.upsert(more).unwrap();
    store
        .update("r00002", None, Some(json!({"tenant": "a", "year": 1999})))
        .unwrap();
    let before = answers(&store, 8);
    store.cluster_by(Some("tenant")).unwrap();
    drop(pin);
    assert_clustered(&listed(&store));
    assert_eq!(answers(&store, 8), before);
}

#[test]
fn cluster_by_orders_each_index_kind() {
    let cases: [(FieldIndexType, [Value; 5], [Value; 5]); 4] = [
        (
            FieldIndexType::Integer,
            [json!(3), json!(-2), json!(10), json!("x"), json!(0)],
            [json!(-2), json!(0), json!(3), json!(10), json!("x")],
        ),
        (
            FieldIndexType::Float,
            [json!(1.5), json!(-0.25), json!(7), json!(null), json!(0.5)],
            [json!(-0.25), json!(0.5), json!(1.5), json!(7), json!(null)],
        ),
        (
            FieldIndexType::Bool,
            [
                json!(true),
                json!(false),
                json!(true),
                json!(1),
                json!(false),
            ],
            [
                json!(false),
                json!(false),
                json!(true),
                json!(true),
                json!(1),
            ],
        ),
        (
            FieldIndexType::Datetime,
            [
                json!("2024-03-01T00:00:00Z"),
                json!("2023-01-01T00:00:00Z"),
                json!("2025-01-01T00:00:00Z"),
                json!("not a date"),
                json!("2024-01-01T00:00:00Z"),
            ],
            [
                json!("2023-01-01T00:00:00Z"),
                json!("2024-01-01T00:00:00Z"),
                json!("2024-03-01T00:00:00Z"),
                json!("2025-01-01T00:00:00Z"),
                json!("not a date"),
            ],
        ),
    ];
    for (kind, values, sorted) in cases {
        let store = VerifiedStore::options()
            .name("k")
            .dim(DIM)
            .metric(Metric::L2)
            .in_memory()
            .unwrap();
        store.create_payload_index("f", kind).unwrap();
        let mut s = 5;
        let recs: Vec<UpsertRecord> = values
            .iter()
            .enumerate()
            .map(|(i, v)| UpsertRecord {
                payload: json!({ "f": v }),
                ..record(i + 1, &mut s)
            })
            .collect();
        store.upsert(recs).unwrap();
        store.cluster_by(Some("f")).unwrap();
        let got: Vec<Value> = listed(&store)
            .into_iter()
            .map(|r| r.payload["f"].clone())
            .collect();
        assert_eq!(got, sorted, "{kind:?}");
    }
}

#[test]
fn cluster_by_rejects_an_unindexed_field_and_read_only_handles() {
    let store = VerifiedStore::options()
        .name("c")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    populated(&store, 50);
    let order: Vec<String> = listed(&store).into_iter().map(|r| r.id).collect();
    let err = store.cluster_by(Some("i")).unwrap_err();
    assert!(
        matches!(err, UltrafineError::InvalidParameter(_)),
        "{err:?}"
    );
    assert_eq!(store.cluster_key(), None);
    let after: Vec<String> = listed(&store).into_iter().map(|r| r.id).collect();
    assert_eq!(after, order);

    // Dropping the key's index: compactions keep slot order until it is created again.
    store.cluster_by(Some("year")).unwrap();
    assert!(store.drop_payload_index("year").unwrap());
    store.upsert(vec![record(9001, &mut 1)]).unwrap();
    let order: Vec<String> = listed(&store).into_iter().map(|r| r.id).collect();
    store.compact().unwrap();
    let after: Vec<String> = listed(&store).into_iter().map(|r| r.id).collect();
    assert_eq!(after, order);
    assert_eq!(store.cluster_key().as_deref(), Some("year"));

    store.close().unwrap();
    let err = store.cluster_by(None).unwrap_err();
    assert!(matches!(err, UltrafineError::StoreClosed { .. }), "{err:?}");
}

#[test]
fn cluster_key_persists_and_auto_compaction_keeps_clustering() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let config = StoreConfig::default().with_auto_compact(0.2);
    let (before, hash) = {
        let store = VerifiedStore::options()
            .name("p")
            .dim(DIM)
            .metric(Metric::Cosine)
            .config(config)
            .open_or_create(&dir)
            .unwrap();
        populated(&store, 400);
        store.cluster_by(Some("tenant")).unwrap();
        assert_clustered(&listed(&store));
        let manifest = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
        assert!(
            manifest.contains("\"cluster_key\":\"tenant\""),
            "{manifest}"
        );
        (answers(&store, 2), store.state_hash(None).unwrap())
    };

    let ro = VerifiedStore::options().open_readonly(&dir).unwrap();
    assert_eq!(ro.cluster_key().as_deref(), Some("tenant"));
    assert_clustered(&listed(&ro));
    assert_eq!(answers(&ro, 2), before);
    assert_eq!(ro.state_hash(None).unwrap(), hash);
    let err = ro.cluster_by(None).unwrap_err();
    assert!(
        matches!(err, UltrafineError::ReadOnlyStore { .. }),
        "{err:?}"
    );
    drop(ro);

    let store = VerifiedStore::options()
        .name("p")
        .dim(DIM)
        .metric(Metric::Cosine)
        .config(config)
        .open_or_create(&dir)
        .unwrap();
    assert_eq!(store.cluster_key().as_deref(), Some("tenant"));
    let mut s = 3;
    let more: Vec<UpsertRecord> = (400..480).map(|i| record(i, &mut s)).collect();
    store.upsert(more).unwrap();
    let gen_before = store.gen_id();
    // Deleting past the 0.2 tombstone ratio runs a compaction under the cluster key.
    let dead: Vec<String> = (1..480)
        .filter(|i| i % 9 != 0 && i % 3 == 1)
        .map(|i| format!("r{i:05}"))
        .collect();
    store.delete(&dead).unwrap();
    assert!(store.gen_id() > gen_before);
    assert_eq!(store.info().tombstones, 0);
    assert_clustered(&listed(&store));

    store.cluster_by(None).unwrap();
    let manifest = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
    assert!(!manifest.contains("cluster_key"), "{manifest}");
}
