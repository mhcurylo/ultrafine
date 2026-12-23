//! D-050: concurrent `top_n` through the coalescer equals sequential `top_n`, bit for bit,
//! with filtered queries, mixed `k` and thresholds, cancelled callers, and writers running.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use futures::stream;
use rig_core::Embed;
use rig_core::driver::{DynModel, Exchange, Local, Model, Opened, Opening, Step, Transport};
use rig_core::embeddings::{Embedding, EmbeddingResponse};
use rig_core::error::ProviderError;
use rig_core::operation::Embedding as EmbeddingOp;
use rig_core::vector_store::request::{Filter, SearchFilter, VectorSearchRequest};
use rig_core::vector_store::{InsertDocuments, VectorStoreIndex};
use rig_ultrafine::UltrafineVectorStore;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::task::JoinSet;
use ultrafine_vec::{FilterExpr, INLINE};
use ultrafine_vec::{Metric, SearchOptions, ThreadBudget, VerifiedStore};

const DIM: usize = 96;
const N: usize = 20_000;

#[derive(Debug, Clone, Serialize, Deserialize, Embed)]
struct Doc {
    id: String,
    g: i64,
    #[embed]
    text: String,
}

struct Lcg(u64);
impl Lcg {
    fn vec(&mut self) -> Vec<f64> {
        (0..DIM)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((self.0 >> 33) % 7) as f64 - 3.0
            })
            .collect()
    }
}

/// Embeds a query text by lookup: `q{i}` → a fixed vector, `bad` → a wrong-dimension vector.
#[derive(Clone)]
struct MapTransport(Arc<HashMap<String, Vec<f64>>>);

impl Transport<Local<EmbeddingOp>> for MapTransport {
    fn send(&self, texts: Vec<String>, _exchange: Exchange) -> Opening<Step<EmbeddingOp>> {
        let map = Arc::clone(&self.0);
        Opening::new(async move {
            let mut out = Vec::new();
            for text in texts {
                let Some(vec) = map.get(&text).cloned() else {
                    let e = ProviderError::Provider(format!("unknown text {text}"));
                    return Ok(Opened::new(stream::iter([Err(e)])));
                };
                out.push(Embedding {
                    document: text,
                    vec,
                });
            }
            Ok(Opened::new(stream::iter([Ok(Step::End(
                EmbeddingResponse::new(out),
            ))])))
        })
    }
}

fn query_vectors() -> HashMap<String, Vec<f64>> {
    let mut rng = Lcg(11);
    let mut map: HashMap<String, Vec<f64>> =
        (0..64).map(|i| (format!("q{i}"), rng.vec())).collect();
    map.insert("bad".into(), vec![1.0; 7]);
    map
}

fn model() -> DynModel<EmbeddingOp> {
    Model::new(
        Local::<EmbeddingOp>::new("map"),
        MapTransport(Arc::new(query_vectors())),
    )
    .erase()
}

fn docs(range: std::ops::Range<usize>, seed: u64) -> Vec<(Doc, Vec<Embedding>)> {
    let mut rng = Lcg(seed);
    range
        .map(|i| {
            let doc = Doc {
                id: format!("d{i:06}"),
                g: (i % 100) as i64,
                text: String::new(),
            };
            let vec = rng.vec();
            (
                doc,
                vec![Embedding {
                    document: String::new(),
                    vec,
                }],
            )
        })
        .collect()
}

async fn filled() -> UltrafineVectorStore {
    let s = UltrafineVectorStore::in_memory(
        VerifiedStore::options()
            .name("c")
            .metric(Metric::Cosine)
            .threads(ThreadBudget::new(NonZeroUsize::new(4)).unwrap()),
        model(),
    )
    .unwrap();
    s.insert_documents(docs(0..N, 5)).await.unwrap();
    s
}

/// Query `i` of a mixed workload: unfiltered k=10 / k=3 / thresholded, and filtered.
fn request(i: usize) -> VectorSearchRequest<Filter<serde_json::Value>> {
    let b = VectorSearchRequest::builder().query(format!("q{}", i % 64));
    match i % 4 {
        0 => b.samples(10).build(),
        1 => b.samples(3).build(),
        2 => b.samples(10).threshold(0.2).build(),
        _ => b
            .samples(10)
            .filter(Filter::eq("g", json!((i % 100) as i64)))
            .build(),
    }
}

type Ranked = Vec<(String, u64)>;

/// What `request(i)` must return: one `search` on the store, one thread, no batching, with
/// the options the adapter sets (cosine: thresholds on raw scores, dedup by document).
fn reference(s: &UltrafineVectorStore, i: usize) -> Ranked {
    let q = &query_vectors()[&format!("q{}", i % 64)];
    let (k, threshold, filter) = match i % 4 {
        0 => (10, None, None),
        1 => (3, None, None),
        2 => (10, Some(0.2), None),
        _ => (10, None, Some(FilterExpr::eq("g", json!((i % 100) as i64)))),
    };
    let opts = SearchOptions::default()
        .with_k(k)
        .with_filter(filter)
        .with_score_threshold(threshold)
        .with_threshold_on_raw(true)
        .with_dedup_by_doc_id(true)
        .with_threads(INLINE);
    let r = s.store().search(q, &opts).unwrap();
    r.hits
        .into_iter()
        .map(|h| {
            (
                h.doc_id.unwrap_or_else(|| h.id.to_string()),
                h.raw_score.to_bits(),
            )
        })
        .collect()
}

async fn ranked(s: &UltrafineVectorStore, i: usize) -> Ranked {
    s.top_n_ids(request(i))
        .await
        .unwrap()
        .into_iter()
        .map(|r| (r.id, r.score.to_bits()))
        .collect()
}

#[test]
fn store_is_clone_send_sync() {
    fn check<T: Clone + Send + Sync + 'static>() {}
    check::<UltrafineVectorStore>();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_mixed_top_n_equals_sequential_and_survives_cancellation() {
    let s = filled().await;
    let want: Vec<Ranked> = (0..32).map(|i| reference(&s, i)).collect();
    for (i, w) in want.iter().enumerate() {
        assert_eq!(ranked(&s, i).await, *w, "sequential query {i}");
    }
    for round in 0..4 {
        let mut set = JoinSet::new();
        for i in 0..32 {
            let s = s.clone();
            set.spawn(async move { (i, ranked(&s, i).await) });
        }
        // Callers that give up: a zero timeout and an abort, mid-storm.
        let mut aborted = JoinSet::new();
        for i in 0..8 {
            let s0 = s.clone();
            let _ = tokio::time::timeout(Duration::ZERO, async move { ranked(&s0, i).await }).await;
            let s = s.clone();
            aborted
                .spawn(async move { (i, ranked(&s, i).await) })
                .abort();
        }
        let mut got = 0;
        while let Some(r) = set.join_next().await {
            let (i, hits) = r.unwrap();
            assert_eq!(hits, want[i], "round {round} query {i}");
            got += 1;
        }
        assert_eq!(got, 32);
        while let Some(r) = aborted.join_next().await {
            match r {
                Ok((i, hits)) => assert_eq!(hits, want[i], "round {round} aborted query {i}"),
                Err(e) => assert!(e.is_cancelled(), "aborted query panicked: {e}"),
            }
        }
    }
    // The storms shared scans: more queries answered than scans run.
    let st = s.batch_stats();
    assert!(st.queries > st.scans, "{st:?}");
    // Nothing wedged: a lone query still answers promptly.
    let one = tokio::time::timeout(Duration::from_secs(10), ranked(&s, 0)).await;
    assert_eq!(one.unwrap(), want[0]);
}

/// Concurrent calls with the same filter share scans (one queue per filter) and still equal a
/// lone single-thread search; calls with different filters never mix.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_filter_calls_coalesce_and_equal_sequential() {
    let s = filled().await;
    let req = |i: usize| {
        VectorSearchRequest::builder()
            .query(format!("q{}", i % 64))
            .samples(10)
            .filter(Filter::eq("g", json!((i % 2) as i64)))
            .build()
    };
    let want: Vec<Ranked> = (0..64)
        .map(|i| {
            let opts = SearchOptions::default()
                .with_k(10)
                .with_filter(FilterExpr::eq("g", json!((i % 2) as i64)))
                .with_threshold_on_raw(true)
                .with_dedup_by_doc_id(true)
                .with_threads(INLINE);
            let q = &query_vectors()[&format!("q{}", i % 64)];
            s.store()
                .search(q, &opts)
                .unwrap()
                .hits
                .into_iter()
                .map(|h| {
                    (
                        h.doc_id.unwrap_or_else(|| h.id.to_string()),
                        h.raw_score.to_bits(),
                    )
                })
                .collect()
        })
        .collect();
    for round in 0..4 {
        let mut set = JoinSet::new();
        for i in 0..64 {
            let (s, r) = (s.clone(), req(i));
            set.spawn(async move {
                let hits: Ranked = s
                    .top_n_ids(r)
                    .await
                    .unwrap()
                    .into_iter()
                    .map(|r| (r.id, r.score.to_bits()))
                    .collect();
                (i, hits)
            });
        }
        while let Some(r) = set.join_next().await {
            let (i, hits) = r.unwrap();
            assert_eq!(hits, want[i], "round {round} query {i}");
        }
    }
    let st = s.filtered_batch_stats();
    assert_eq!(st.queries, 4 * 64);
    assert!(st.queries > st.scans, "{st:?}");
    assert_eq!(
        s.batch_stats().queries,
        0,
        "filtered calls stay out of the unfiltered batcher"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clones_share_one_batcher() {
    let s = filled().await;
    let c = s.clone();
    for i in 0..4 {
        assert_eq!(ranked(&c, i * 4).await, reference(&s, i * 4));
    }
    assert_eq!(s.batch_stats(), c.batch_stats());
    assert_eq!(s.batch_stats().queries, 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wrong_dimension_query_fails_alone_under_concurrency() {
    let s = filled().await;
    let want = ranked(&s, 0).await;
    let mut set = JoinSet::new();
    for i in 0..24 {
        let s = s.clone();
        set.spawn(async move {
            let q = if i % 6 == 5 {
                "bad".to_string()
            } else {
                "q0".to_string()
            };
            let req = VectorSearchRequest::builder().query(q).samples(10).build();
            (i, s.top_n_ids(req).await)
        });
    }
    while let Some(r) = set.join_next().await {
        let (i, res) = r.unwrap();
        if i % 6 == 5 {
            assert!(res.is_err(), "query {i} should fail on its dimension");
        } else {
            let got: Ranked = res
                .unwrap()
                .into_iter()
                .map(|r| (r.id, r.score.to_bits()))
                .collect();
            assert_eq!(got, want);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn readers_and_writers_both_finish() {
    let s = filled().await;
    let mut set = JoinSet::new();
    for w in 0..4 {
        let s = s.clone();
        set.spawn(async move {
            for b in 0..10 {
                let start = N + (w * 10 + b) * 50;
                s.insert_documents(docs(start..start + 50, 77))
                    .await
                    .unwrap();
            }
        });
    }
    for r in 0..16 {
        let s = s.clone();
        set.spawn(async move {
            for i in 0..20 {
                let _ = ranked(&s, r * 20 + i).await;
            }
        });
    }
    let all = async { while set.join_next().await.transpose().unwrap().is_some() {} };
    tokio::time::timeout(Duration::from_secs(120), all)
        .await
        .expect("readers or writers starved");
    assert_eq!(s.store().len(), N + 4 * 10 * 50);
}

/// A coalescer goes idle just after it answers. With one blocking thread, an empty blocking task
/// ends only after the drain before it has returned, so every earlier coalescer is idle.
#[test]
fn idle_filter_coalescers_are_evicted_past_cap() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(evict_idle_filters());
}

async fn evict_idle_filters() {
    let s = UltrafineVectorStore::in_memory(
        VerifiedStore::options()
            .name("c")
            .metric(Metric::Cosine)
            .threads(ThreadBudget::new(NonZeroUsize::new(4)).unwrap()),
        model(),
    )
    .unwrap();
    s.insert_documents(docs(0..100, 5)).await.unwrap();
    for g in 0..70i64 {
        let req = VectorSearchRequest::builder()
            .query("q0")
            .samples(10)
            .filter(Filter::eq("g", json!(g)))
            .build();
        let hits = s.top_n_ids(req).await.unwrap();
        assert_eq!(hits.len(), 1, "filter g={g}");
        tokio::task::spawn_blocking(|| {}).await.unwrap();
    }
    // Past MAX_IDLE_FILTERS (64), g = 65 evicts the first 65 idle coalescers, leaving g = 65..70.
    assert_eq!(s.filtered_batch_stats().queries, 5);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_empty_queries_match_single_query() {
    let empty_model = Model::new(
        Local::<EmbeddingOp>::new("empty"),
        MapTransport(Arc::new(HashMap::from([("q".into(), Vec::new())]))),
    )
    .erase();

    // Empty store: lone empty query returns Ok([]), concurrent coalesced empty queries must match.
    let empty_store = UltrafineVectorStore::in_memory(
        VerifiedStore::options()
            .name("empty")
            .metric(Metric::Cosine),
        empty_model.clone(),
    )
    .unwrap();
    assert!(
        empty_store
            .top_n_ids(VectorSearchRequest::builder().query("q").samples(2).build())
            .await
            .unwrap()
            .is_empty()
    );
    for _ in 0..20 {
        let mut set = JoinSet::new();
        for _ in 0..8 {
            let s = empty_store.clone();
            set.spawn(async move {
                s.top_n_ids(VectorSearchRequest::builder().query("q").samples(2).build())
                    .await
            });
        }
        while let Some(res) = set.join_next().await {
            assert!(res.unwrap().unwrap().is_empty());
        }
    }

    // Populated store: concurrent empty queries must return DimMismatch, never drop senders.
    let pop_store = UltrafineVectorStore::in_memory(
        VerifiedStore::options()
            .name("pop")
            .dim(4)
            .metric(Metric::Cosine),
        empty_model,
    )
    .unwrap();
    pop_store
        .insert_documents(vec![(
            Doc {
                id: "d1".into(),
                g: 0,
                text: "a".into(),
            },
            vec![Embedding {
                document: "a".into(),
                vec: vec![1.0, 0.0, 0.0, 0.0],
            }],
        )])
        .await
        .unwrap();
    for _ in 0..20 {
        let mut set = JoinSet::new();
        for _ in 0..8 {
            let s = pop_store.clone();
            set.spawn(async move {
                s.top_n_ids(VectorSearchRequest::builder().query("q").samples(2).build())
                    .await
            });
        }
        while let Some(res) = set.join_next().await {
            let err = res.unwrap().unwrap_err().to_string();
            assert!(
                err.contains("dimension mismatch"),
                "expected DimMismatch, got: {err}"
            );
        }
    }
}
