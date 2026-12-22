//! Component & integration tests for `rig-ultrafine`.
//!
//! Uses the real checked-in `scifact_mini_bge` 384-dim BGE-small vectors via a local
//! `Transport<Local<Embedding>>` (zero mocks), plus one narrow fault-injecting `Transport`
//! strictly for `VectorStoreError::EmbeddingError`, and an optional `real-embed` test with
//! `rig-fastembed`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use futures::stream;
use rig_core::Embed;
use rig_core::driver::{DynModel, Exchange, Local, Model, Opened, Opening, Step, Transport};
use rig_core::effect::{Answered, EffectKind, RetrieveQuery, RetrievedDocuments};
use rig_core::embeddings::{Embedding, EmbeddingResponse};
use rig_core::error::ProviderError;
use rig_core::operation::Embedding as EmbeddingOp;
use rig_core::serve::adapters::RetrieveAdapter;
use rig_core::serve::{ErasedHandler, serve_inline};
use rig_core::tool::{Tool, ToolContext};
use rig_core::vector_store::request::{Filter, SearchFilter, VectorSearchRequest};
use rig_core::vector_store::{InsertDocuments, VectorStoreError, VectorStoreIndex};
use rig_ultrafine::{UltrafineVectorStore, rig_filter_to_expr};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::{Durability, Metric, ThreadBudget, VerifiedStore};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Embed)]
struct SciDoc {
    id: String,
    tenant: String,
    score_rank: i64,
    #[embed]
    text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Embed)]
struct NoIdDoc {
    label: String,
    #[embed]
    text: String,
}

#[derive(Debug, Deserialize)]
struct FixtureMeta {
    docs: Vec<FixtureDoc>,
    queries: Vec<FixtureQuery>,
}

#[derive(Debug, Deserialize)]
struct FixtureDoc {
    id: String,
    tenant: String,
    score_rank: i64,
    text: String,
}

#[derive(Debug, Deserialize)]
struct FixtureQuery {
    text: String,
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../rust/tests/fixtures")
}

fn load_f32_bin(name: &str) -> Vec<f32> {
    let bytes = std::fs::read(fixtures_dir().join(name)).expect("fixture f32 binary");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

struct FixtureData {
    docs: Vec<SciDoc>,
    doc_vecs: Vec<Vec<f64>>,
    queries: Vec<String>,
    query_vecs: Vec<Vec<f64>>,
}

fn load_fixture() -> FixtureData {
    let meta_str = std::fs::read_to_string(fixtures_dir().join("scifact_mini_bge.json"))
        .expect("fixture json");
    let meta: FixtureMeta = serde_json::from_str(&meta_str).expect("valid json");
    let docs_flat = load_f32_bin("scifact_mini_bge_docs.f32");
    let queries_flat = load_f32_bin("scifact_mini_bge_queries.f32");
    let dim = 384usize;

    let docs = meta
        .docs
        .into_iter()
        .map(|d| SciDoc {
            id: d.id,
            tenant: d.tenant,
            score_rank: d.score_rank,
            text: d.text,
        })
        .collect();
    let doc_vecs = docs_flat
        .chunks_exact(dim)
        .map(|c| c.iter().map(|&x| x as f64).collect())
        .collect();
    let queries = meta.queries.into_iter().map(|q| q.text).collect();
    let query_vecs = queries_flat
        .chunks_exact(dim)
        .map(|c| c.iter().map(|&x| x as f64).collect())
        .collect();

    FixtureData {
        docs,
        doc_vecs,
        queries,
        query_vecs,
    }
}

#[derive(Clone)]
struct FixtureTransport {
    vectors: Arc<HashMap<String, Vec<f64>>>,
}

impl FixtureTransport {
    fn from_fixture(data: &FixtureData) -> Self {
        let mut map = HashMap::new();
        for (doc, vec) in data.docs.iter().zip(&data.doc_vecs) {
            map.insert(doc.text.clone(), vec.clone());
        }
        for (q, vec) in data.queries.iter().zip(&data.query_vecs) {
            map.insert(q.clone(), vec.clone());
        }
        Self {
            vectors: Arc::new(map),
        }
    }

    fn into_model(self) -> DynModel<EmbeddingOp> {
        Model::new(Local::<EmbeddingOp>::new("fixture-bge"), self).erase()
    }
}

impl Transport<Local<EmbeddingOp>> for FixtureTransport {
    fn send(&self, texts: Vec<String>, _exchange: Exchange) -> Opening<Step<EmbeddingOp>> {
        let map = Arc::clone(&self.vectors);
        Opening::new(async move {
            let mut embeddings = Vec::with_capacity(texts.len());
            for text in texts {
                let vec = map.get(&text).cloned().ok_or_else(|| {
                    ProviderError::Provider(format!("unknown fixture text: {text}"))
                });
                match vec {
                    Ok(v) => embeddings.push(Embedding {
                        document: text,
                        vec: v,
                    }),
                    Err(e) => {
                        return Ok(Opened::new(stream::iter([Err(e)])));
                    }
                }
            }
            Ok(Opened::new(stream::iter([Ok(Step::End(
                EmbeddingResponse::new(embeddings),
            ))])))
        })
    }
}

#[derive(Clone)]
struct FailingTransport;

impl Transport<Local<EmbeddingOp>> for FailingTransport {
    fn send(&self, _texts: Vec<String>, _exchange: Exchange) -> Opening<Step<EmbeddingOp>> {
        Opening::new(async move {
            Ok(Opened::new(stream::iter([Err(ProviderError::Provider(
                "simulated embedding transport failure".into(),
            ))])))
        })
    }
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn brute_force_ids(
    data: &FixtureData,
    qi: usize,
    k: usize,
    keep: impl Fn(&SciDoc) -> bool,
) -> Vec<String> {
    let q = &data.query_vecs[qi];
    let mut scored: Vec<(usize, f64)> = data
        .docs
        .iter()
        .enumerate()
        .filter(|(_, d)| keep(d))
        .map(|(i, _)| (i, cosine(q, &data.doc_vecs[i])))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored
        .into_iter()
        .take(k)
        .map(|(i, _)| data.docs[i].id.clone())
        .collect()
}

#[tokio::test]
async fn component_insert_top_n_top_n_ids_and_filters() {
    let data = load_fixture();
    let model = FixtureTransport::from_fixture(&data).into_model();
    let store = UltrafineVectorStore::in_memory(
        VerifiedStore::options()
            .name("rig_scifact")
            .metric(Metric::Cosine),
        model,
    )
    .unwrap();

    // Empty insert is a clean no-op.
    store.insert_documents::<SciDoc>(Vec::new()).await.unwrap();
    assert!(store.store().is_empty());

    let batch: Vec<(SciDoc, Vec<Embedding>)> = data
        .docs
        .iter()
        .zip(&data.doc_vecs)
        .map(|(doc, vec)| {
            (
                doc.clone(),
                vec![Embedding {
                    document: doc.text.clone(),
                    vec: vec.clone(),
                }],
            )
        })
        .collect();
    store.insert_documents(batch).await.unwrap();
    assert_eq!(store.store().len(), data.docs.len());

    // Exact Top-10 parity on top_n and top_n_ids across multiple queries.
    for (qi, q_text) in data.queries.iter().enumerate().take(4) {
        let req = VectorSearchRequest::builder()
            .query(q_text)
            .samples(10)
            .build();
        let docs = store.top_n::<SciDoc>(req.clone()).await.unwrap();
        let ids = store.top_n_ids(req).await.unwrap();
        let expected = brute_force_ids(&data, qi, 10, |_| true);
        let got_docs: Vec<String> = docs.iter().map(|r| r.id.clone()).collect();
        let got_ids: Vec<String> = ids.iter().map(|r| r.id.clone()).collect();
        assert_eq!(got_docs, expected);
        assert_eq!(got_ids, expected);
        assert_eq!(docs[0].document.id, expected[0]);
        for (d, id_r) in docs.iter().zip(&ids) {
            assert!((d.score - id_r.score).abs() < 1e-12);
        }
    }

    // SearchFilter (eq, gt, lt, and, or) + threshold filtering.
    let filter = Filter::and(
        Filter::eq("tenant", json!("alpha")),
        Filter::or(
            Filter::gt("score_rank", json!(40)),
            Filter::lt("score_rank", json!(5)),
        ),
    );
    let _ = rig_filter_to_expr(&filter);
    let expected_filtered = brute_force_ids(&data, 0, 10, |d| {
        d.tenant == "alpha" && (d.score_rank > 40 || d.score_rank < 5)
    });
    let filtered_req = VectorSearchRequest::builder()
        .query(&data.queries[0])
        .samples(10)
        .filter(filter)
        .build();
    let filtered_res = store.top_n::<SciDoc>(filtered_req).await.unwrap();
    assert_eq!(
        filtered_res
            .iter()
            .map(|r| r.id.clone())
            .collect::<Vec<_>>(),
        expected_filtered
    );

    let threshold = filtered_res[0].score - 1e-6;
    let thresh_req = VectorSearchRequest::builder()
        .query(&data.queries[0])
        .samples(10)
        .threshold(threshold)
        .build();
    let thresh_res = store.top_n::<SciDoc>(thresh_req).await.unwrap();
    assert!(!thresh_res.is_empty());
    assert!(thresh_res.iter().all(|r| r.score >= threshold));
}

#[tokio::test]
async fn component_blanket_tool_and_dynamic_retrieve_adapter() {
    let data = load_fixture();
    let model = FixtureTransport::from_fixture(&data).into_model();
    let store = UltrafineVectorStore::in_memory(
        VerifiedStore::options()
            .name("rig_tool")
            .metric(Metric::Cosine),
        model,
    )
    .unwrap();

    let docs: Vec<(SciDoc, Vec<Embedding>)> = data
        .docs
        .iter()
        .zip(&data.doc_vecs)
        .take(16)
        .map(|(doc, vec)| {
            (
                doc.clone(),
                vec![Embedding {
                    document: doc.text.clone(),
                    vec: vec.clone(),
                }],
            )
        })
        .collect();
    store.insert_documents(docs).await.unwrap();

    // Blanket Tool impl: NAME == "search_vector_store".
    assert_eq!(<UltrafineVectorStore as Tool>::NAME, "search_vector_store");
    let tool_req = VectorSearchRequest::builder()
        .query(&data.queries[0])
        .samples(3)
        .build();
    let tool_out = Tool::call(&store, &mut ToolContext::default(), tool_req)
        .await
        .unwrap();
    assert_eq!(tool_out.len(), 3);
    assert!(tool_out[0].document.get("tenant").is_some());

    // DynamicSearchFilter & RetrieveAdapter via serve_inline.
    let dyn_req = VectorSearchRequest::builder()
        .query(&data.queries[1])
        .samples(5)
        .filter(Filter::eq("tenant", json!("beta")))
        .build();
    let handler = ErasedHandler::new(RetrieveAdapter::new(store));
    let outcome = serve_inline(
        &handler,
        EffectKind::Retrieve {
            query: RetrieveQuery::TopN { req: dyn_req },
        },
    )
    .await
    .unwrap();
    let Answered::Documents(RetrievedDocuments::Scored(results)) = outcome else {
        panic!("expected RetrievedDocuments::Scored");
    };
    assert!(!results.is_empty());
    assert!(
        results
            .iter()
            .all(|(_, _, doc)| doc.get("tenant") == Some(&json!("beta")))
    );
}

#[tokio::test]
async fn component_multi_embedding_dedup_no_id_and_samples_range() {
    let data = load_fixture();
    let model = FixtureTransport::from_fixture(&data).into_model();
    let store = UltrafineVectorStore::in_memory(
        VerifiedStore::options()
            .name("rig_dedup")
            .metric(Metric::Cosine),
        model,
    )
    .unwrap()
    .with_max_samples(10);

    // One document with 3 embeddings (one query-aligned, two orthogonal/far), plus a second doc.
    let close_doc = data.docs[0].clone();
    let far_vec_a = data.doc_vecs[1].clone();
    let far_vec_b = data.doc_vecs[2].clone();
    store
        .insert_documents(vec![
            (
                close_doc.clone(),
                vec![
                    Embedding {
                        document: "chunk-far-1".into(),
                        vec: far_vec_a,
                    },
                    Embedding {
                        document: "chunk-close".into(),
                        vec: data.query_vecs[0].clone(),
                    },
                    Embedding {
                        document: "chunk-far-2".into(),
                        vec: far_vec_b,
                    },
                ],
            ),
            (
                data.docs[3].clone(),
                vec![Embedding {
                    document: data.docs[3].text.clone(),
                    vec: data.doc_vecs[3].clone(),
                }],
            ),
        ])
        .await
        .unwrap();

    let req = VectorSearchRequest::builder()
        .query(&data.queries[0])
        .samples(5)
        .build();
    let hits = store.top_n::<SciDoc>(req).await.unwrap();
    // Should deduplicate to 2 documents, with close_doc taking its max embedding (~1.0).
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].id, close_doc.id);
    assert!(hits[0].score > 0.99);

    // Re-inserting close_doc replaces its previous embeddings cleanly.
    store
        .insert_documents(vec![(
            close_doc.clone(),
            vec![Embedding {
                document: "replaced".into(),
                vec: data.doc_vecs[4].clone(),
            }],
        )])
        .await
        .unwrap();
    assert_eq!(store.store().len(), 2);

    // Document without an `"id"` field gets an auto-UUID doc_id.
    let no_id_store = UltrafineVectorStore::in_memory(
        VerifiedStore::options()
            .name("no_id")
            .metric(Metric::Cosine)
            .threads(ThreadBudget::Inline),
        FixtureTransport::from_fixture(&data).into_model(),
    )
    .unwrap();
    no_id_store
        .insert_documents(vec![(
            NoIdDoc {
                label: "auto".into(),
                text: data.docs[0].text.clone(),
            },
            vec![Embedding {
                document: "d".into(),
                vec: data.doc_vecs[0].clone(),
            }],
        )])
        .await
        .unwrap();
    let no_id_hits = no_id_store
        .top_n::<NoIdDoc>(
            VectorSearchRequest::builder()
                .query(&data.queries[0])
                .samples(1)
                .build(),
        )
        .await
        .unwrap();
    assert_eq!(no_id_hits.len(), 1);
    assert_eq!(no_id_hits[0].document.label, "auto");
    assert!(uuid::Uuid::parse_str(&no_id_hits[0].id).is_ok());

    // SamplesOutOfRange error check on both top_n and top_n_ids.
    let bad_req = VectorSearchRequest::builder()
        .query(&data.queries[0])
        .samples(11)
        .build();
    assert!(matches!(
        store.top_n::<Value>(bad_req.clone()).await,
        Err(VectorStoreError::SamplesOutOfRange {
            requested: 11,
            max: 10
        })
    ));
    assert!(matches!(
        store.top_n_ids(bad_req).await,
        Err(VectorStoreError::SamplesOutOfRange {
            requested: 11,
            max: 10
        })
    ));
}

/// A document that is not a JSON object fails the whole call before anything is deleted or
/// written, also when an earlier document of the batch replaces a stored one.
#[tokio::test]
async fn component_non_object_documents_are_refused() {
    let data = load_fixture();
    let store = UltrafineVectorStore::in_memory(
        VerifiedStore::options().dim(384),
        FixtureTransport::from_fixture(&data).into_model(),
    )
    .unwrap();
    let embedding = || {
        vec![Embedding {
            document: "d".into(),
            vec: data.doc_vecs[0].clone(),
        }]
    };
    let doc = |text: &str| serde_json::json!({"id": "a", "text": text});
    store
        .insert_documents(vec![(doc("old"), embedding())])
        .await
        .unwrap();

    let refused = |res: Result<(), VectorStoreError>| {
        let err = res.unwrap_err();
        assert!(matches!(err, VectorStoreError::DatastoreError(_)), "{err}");
        assert!(err.to_string().contains("JSON object"), "{err}");
    };
    let text = "plain text".to_string();
    refused(store.insert_documents(vec![(text, embedding())]).await);
    refused(store.insert_documents(vec![(7i64, embedding())]).await);
    let batch = vec![
        (doc("new"), embedding()),
        (serde_json::json!(["not", "an", "object"]), embedding()),
    ];
    refused(store.insert_documents(batch).await);

    let req = VectorSearchRequest::builder()
        .query(&data.queries[0])
        .samples(5)
        .build();
    let hits = store.top_n::<serde_json::Value>(req).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document, doc("old"));
}

/// A failed replacement leaves the stored document, a successful one leaves none of its old
/// embeddings, and one without embeddings removes it.
#[tokio::test]
async fn component_failed_replacement_keeps_the_document() {
    let data = load_fixture();
    let store = UltrafineVectorStore::in_memory(
        VerifiedStore::options().dim(384),
        FixtureTransport::from_fixture(&data).into_model(),
    )
    .unwrap();
    let embeddings = |vecs: &[Vec<f64>]| -> Vec<Embedding> {
        let embedding = |vec: &Vec<f64>| Embedding {
            document: "d".into(),
            vec: vec.clone(),
        };
        vecs.iter().map(embedding).collect()
    };
    let doc = |id: &str, v: i32| serde_json::json!({"id": id, "v": v});
    let of = |v: &[(&str, i64)]| -> Vec<(String, i64)> {
        v.iter().map(|&(id, v)| (id.to_string(), v)).collect()
    };
    store
        .insert_documents(vec![
            (doc("a", 1), embeddings(&data.doc_vecs[..3])),
            (doc("b", 1), embeddings(&data.doc_vecs[3..4])),
        ])
        .await
        .unwrap();
    let before = of(&[("a", 1), ("a", 1), ("a", 1), ("b", 1)]);
    assert_eq!(stored_versions(&store), before);

    for bad in [vec![1.0; 3], vec![f64::NAN; 384]] {
        let batch = vec![
            (doc("a", 2), embeddings(&data.doc_vecs[..1])),
            (doc("b", 2), embeddings(&[bad])),
        ];
        store.insert_documents(batch).await.unwrap_err();
        assert_eq!(stored_versions(&store), before);
    }

    let one = vec![(doc("a", 2), embeddings(&data.doc_vecs[..1]))];
    store.insert_documents(one).await.unwrap();
    assert_eq!(stored_versions(&store), of(&[("a", 2), ("b", 1)]));
    let none = vec![(doc("a", 3), Vec::new())];
    store.insert_documents(none).await.unwrap();
    assert_eq!(stored_versions(&store), of(&[("b", 1)]));
}

/// `(doc_id, "v")` of every stored record, sorted.
fn stored_versions(store: &UltrafineVectorStore) -> Vec<(String, i64)> {
    let records = store.store().list(None, None).unwrap();
    let mut all: Vec<_> = records
        .iter()
        .map(|r| (r.doc_id.clone().unwrap(), r.payload["v"].as_i64().unwrap()))
        .collect();
    all.sort();
    all
}

/// The last of several documents with one id in a call is stored, and nothing of the others.
#[tokio::test]
async fn component_last_document_of_an_id_wins_within_a_call() {
    let data = load_fixture();
    let store = UltrafineVectorStore::in_memory(
        VerifiedStore::options().dim(384),
        FixtureTransport::from_fixture(&data).into_model(),
    )
    .unwrap();
    let doc = |v: i32, n: usize| {
        let embedding = |vec: &Vec<f64>| Embedding {
            document: "d".into(),
            vec: vec.clone(),
        };
        let embeddings: Vec<_> = data.doc_vecs[..n].iter().map(embedding).collect();
        (serde_json::json!({"id": "a", "v": v}), embeddings)
    };
    store
        .insert_documents(vec![doc(1, 3), doc(2, 1)])
        .await
        .unwrap();
    assert_eq!(stored_versions(&store), [("a".to_string(), 2)]);
    store
        .insert_documents(vec![doc(3, 1), doc(4, 0)])
        .await
        .unwrap();
    assert!(store.store().is_empty());
}

/// Integer ids identify a document like their decimal text, a missing or null id adds one, and
/// any other `id` refuses the whole call.
#[tokio::test]
async fn component_document_ids_are_strings_or_integers() {
    let data = load_fixture();
    let store = UltrafineVectorStore::in_memory(
        VerifiedStore::options().dim(384),
        FixtureTransport::from_fixture(&data).into_model(),
    )
    .unwrap();
    let with_vector = |doc: serde_json::Value| {
        let embedding = Embedding {
            document: "d".into(),
            vec: data.doc_vecs[0].clone(),
        };
        (doc, vec![embedding])
    };
    let insert = async |id: serde_json::Value, v: i32| {
        let doc = with_vector(serde_json::json!({"id": id, "v": v}));
        store.insert_documents(vec![doc]).await
    };
    let max = u64::MAX;
    for (id, v) in [
        (7.into(), 1),
        (7.into(), 2),
        ((-1).into(), 1),
        (max.into(), 1),
    ] {
        insert(id, v).await.unwrap();
    }
    let mut want = vec![
        ("-1".to_string(), 1),
        (max.to_string(), 1),
        ("7".to_string(), 2),
    ];
    assert_eq!(stored_versions(&store), want);
    let seven = ultrafine_vec::FilterExpr::eq("id", 7);
    let stored = store.store().list(Some(&seven), None).unwrap();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].payload, serde_json::json!({"id": 7, "v": 2}));
    insert("7".into(), 3).await.unwrap();
    want[2].1 = 3;
    assert_eq!(stored_versions(&store), want);

    for id in [
        serde_json::json!(7.5),
        serde_json::json!(true),
        serde_json::json!([7]),
        serde_json::json!({"n": 7}),
    ] {
        let good = with_vector(serde_json::json!({"id": 7, "v": 4}));
        let bad = with_vector(serde_json::json!({"id": id, "v": 4}));
        let err = store.insert_documents(vec![good, bad]).await.unwrap_err();
        assert!(err.to_string().contains(&format!("got {id}")), "{err}");
        assert_eq!(stored_versions(&store), want);
    }

    for doc in [
        serde_json::json!({"id": null, "v": 5}),
        serde_json::json!({"v": 5}),
    ] {
        for _ in 0..2 {
            let doc = with_vector(doc.clone());
            store.insert_documents(vec![doc]).await.unwrap();
        }
    }
    assert_eq!(store.store().len(), 7);
}

#[tokio::test]
async fn component_l2_metric_and_persistence_roundtrip() {
    let data = load_fixture();
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("rig_persist");

    let model = FixtureTransport::from_fixture(&data).into_model();
    let store = UltrafineVectorStore::open_or_create(
        VerifiedStore::options()
            .name("rig_l2")
            .metric(Metric::L2)
            .durability(Durability::Manual)
            .mmap(false)
            .threads(ThreadBudget::new(std::num::NonZeroUsize::new(2)).unwrap()),
        &dir,
        model.clone(),
    )
    .unwrap();

    let batch: Vec<(SciDoc, Vec<Embedding>)> = data
        .docs
        .iter()
        .zip(&data.doc_vecs)
        .take(12)
        .map(|(doc, vec)| {
            (
                doc.clone(),
                vec![Embedding {
                    document: doc.text.clone(),
                    vec: vec.clone(),
                }],
            )
        })
        .collect();
    store.insert_documents(batch).await.unwrap();
    store.save(&dir).unwrap();

    let req = VectorSearchRequest::builder()
        .query(&data.queries[0])
        .samples(5)
        .build();
    let orig_ids = store.top_n_ids(req.clone()).await.unwrap();
    drop(store);

    let reloaded = UltrafineVectorStore::load(
        VerifiedStore::options().durability(Durability::Manual),
        &dir,
        model,
    )
    .unwrap();
    let rel_ids = reloaded.top_n_ids(req).await.unwrap();
    assert_eq!(orig_ids, rel_ids);
    assert!(orig_ids.iter().all(|r| r.score > 0.0 && r.score <= 1.0));
}

#[tokio::test]
async fn component_embedding_transport_error_propagation() {
    let model = Model::new(Local::<EmbeddingOp>::new("failing"), FailingTransport).erase();
    let store = UltrafineVectorStore::new(
        Arc::new(
            VerifiedStore::options()
                .name("err")
                .metric(Metric::Cosine)
                .in_memory()
                .unwrap(),
        ),
        model,
    );
    let req = VectorSearchRequest::builder()
        .query("anything")
        .samples(3)
        .build();
    assert!(matches!(
        store.top_n::<Value>(req.clone()).await,
        Err(VectorStoreError::EmbeddingError(_))
    ));
    assert!(matches!(
        store.top_n_ids(req).await,
        Err(VectorStoreError::EmbeddingError(_))
    ));
}

#[cfg(feature = "real-embed")]
#[tokio::test]
async fn real_fastembed_rig_end_to_end() {
    use rig_core::embeddings::EmbeddingsBuilder;
    use rig_fastembed::{Fastembed, FastembedModel};

    #[derive(Debug, Clone, Serialize, Deserialize, Embed)]
    struct BioEntry {
        id: String,
        topic: String,
        #[embed]
        text: String,
    }

    let model = Fastembed::load(&FastembedModel::BGESmallENV15)
        .unwrap()
        .embedding(&FastembedModel::BGESmallENV15, None)
        .unwrap()
        .erase();

    let entries = vec![
        BioEntry {
            id: "b0".into(),
            topic: "immunology".into(),
            text: "mRNA vaccines elicit strong neutralizing antibody responses against viral spike proteins.".into(),
        },
        BioEntry {
            id: "b1".into(),
            topic: "cardio".into(),
            text: "Statins reduce LDL cholesterol synthesis by inhibiting HMG-CoA reductase.".into(),
        },
        BioEntry {
            id: "b2".into(),
            topic: "marine".into(),
            text: "Deep ocean hydrothermal vents support chemosynthetic archaeal ecosystems.".into(),
        },
    ];

    let embedded = EmbeddingsBuilder::new(model.clone())
        .documents(entries)
        .unwrap()
        .build()
        .await
        .unwrap();

    let store = UltrafineVectorStore::in_memory(
        VerifiedStore::options()
            .name("real_rig")
            .metric(Metric::Cosine),
        model,
    )
    .unwrap();
    store.insert_documents(embedded).await.unwrap();

    let req = VectorSearchRequest::builder()
        .query("How do statins lower cholesterol?")
        .samples(2)
        .filter(Filter::eq("topic", json!("cardio")))
        .build();
    let hits = store.top_n::<BioEntry>(req).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "b1");
    assert!(hits[0].document.text.contains("HMG-CoA reductase"));
}
