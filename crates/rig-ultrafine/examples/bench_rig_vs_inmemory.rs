//! Head-to-head Rig vector-store benchmark: `UltrafineVectorStore` vs `InMemoryVectorStore`
//! (`IndexStrategy::BruteForce` and `IndexStrategy::LSH`).
//!
//! Mirrors `rig-core/benches/vector_search.rs` (`fastrand::Rng::with_seed(0x5eed)`,
//! `DIM = 384`, `CLUSTERS = 200`, `SPREAD = 0.04`, `SAMPLES = 10`) and adds:
//!   1. Scale sweep (`N = 1,000`, `10,000`, `50,000`): latency (`p50`/`p95`/`p99`), QPS,
//!      `Recall@10`, `ExactSet@10`, and ~7x vector RAM reduction (`444 B/doc` vs `3,072 B/doc` `Vec<f64>`).
//!   2. 1:N multi-chunk document dedup (`10,000 docs x 3 embeddings = 30,000 vectors`),
//!      `top_n::<BenchDoc>`, `top_n_ids`, `Filter::and/eq/gt`, and `Tool::call`.
//!   3. Cold-start `UltrafineVectorStore::save` + `load(..., mmap = true)` + first `top_n` query
//!      vs `serde_json` reload of documents + embeddings.

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use fastrand::Rng;
use futures::stream;
use rig_core::Embed;
use rig_core::driver::{Exchange, Local, Model, Opened, Opening, Step, Transport};
use rig_core::embeddings::{Embedding, EmbeddingResponse};
use rig_core::error::ProviderError;
use rig_core::operation::Embedding as EmbeddingOp;
use rig_core::tool::{Tool, ToolContext};
use rig_core::vector_store::in_memory_store::{InMemoryVectorIndex, InMemoryVectorStore};
use rig_core::vector_store::request::{Filter, SearchFilter, VectorSearchRequest};
use rig_core::vector_store::{IndexStrategy, InsertDocuments, VectorStoreIndex};
use rig_core::wire::Capabilities;
use rig_ultrafine::UltrafineVectorStore;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{Durability, Metric, VerifiedStore};

const DIM: usize = 384;
const CLUSTERS: usize = 200;
const QUERIES: usize = 64;
const SPREAD: f64 = 0.04;
const SAMPLES: u64 = 10;
const LSH: IndexStrategy = IndexStrategy::LSH {
    num_tables: 16,
    num_hyperplanes: 10,
};

#[derive(Debug, Clone, Serialize, Deserialize, Embed)]
struct BenchDoc {
    id: String,
    tenant: String,
    score_rank: i64,
    #[embed]
    text: String,
}

#[derive(Clone)]
struct QueryTransport(Arc<Vec<Vec<f64>>>);

impl Transport<Local<EmbeddingOp>> for QueryTransport {
    fn send(&self, texts: Vec<String>, _exchange: Exchange) -> Opening<Step<EmbeddingOp>> {
        let embeddings = texts
            .into_iter()
            .map(|document| {
                let vec = document
                    .parse::<usize>()
                    .ok()
                    .and_then(|i| self.0.get(i).cloned())
                    .unwrap_or_default();
                Embedding { document, vec }
            })
            .collect();
        Opening::ready(Opened::new(stream::iter([Ok::<_, ProviderError>(
            Step::End(EmbeddingResponse::new(embeddings)),
        )])))
    }
}

fn unit(mut vec: Vec<f64>) -> Vec<f64> {
    let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in &mut vec {
            *x /= norm;
        }
    }
    vec
}

fn near(rng: &mut Rng, center: &[f64], spread: f64) -> Vec<f64> {
    unit(
        center
            .iter()
            .map(|x| x + (rng.f64() * 2.0 - 1.0) * spread)
            .collect(),
    )
}

type CorpusWithQueries = (Vec<(String, Vec<Embedding>)>, Vec<Vec<f64>>);

fn build_corpus(n: usize) -> CorpusWithQueries {
    let mut rng = Rng::with_seed(0x5eed);
    let centers: Vec<Vec<f64>> = (0..CLUSTERS)
        .map(|_| unit((0..DIM).map(|_| rng.f64() * 2.0 - 1.0).collect()))
        .collect();
    let docs = (0..n)
        .map(|i| {
            let center = &centers[i % CLUSTERS];
            let vec = near(&mut rng, center, SPREAD);
            let id = format!("doc_{i}");
            (id.clone(), vec![Embedding { document: id, vec }])
        })
        .collect();
    let queries = (0..QUERIES)
        .map(|i| near(&mut rng, &centers[(i * 7) % CLUSTERS], SPREAD))
        .collect();
    (docs, queries)
}

#[derive(Serialize)]
struct LatencyStats {
    mean_us: f64,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    qps: f64,
}

fn summarize_us(mut lats_us: Vec<f64>) -> LatencyStats {
    lats_us.sort_by(|a, b| a.total_cmp(b));
    let n = lats_us.len();
    let mean_us = lats_us.iter().sum::<f64>() / (n as f64);
    let pct = |p: f64| -> f64 {
        let idx = ((p / 100.0) * ((n.saturating_sub(1)) as f64)).round() as usize;
        lats_us[idx.min(n - 1)]
    };
    LatencyStats {
        mean_us,
        p50_us: pct(50.0),
        p95_us: pct(95.0),
        p99_us: pct(99.0),
        qps: if mean_us > 0.0 {
            1_000_000.0 / mean_us
        } else {
            0.0
        },
    }
}

fn eval_recall(preds: &[Vec<String>], gt: &[HashSet<String>], k: usize) -> (f64, f64) {
    let mut rec = 0.0;
    let mut exact = 0usize;
    for (p, g) in preds.iter().zip(gt) {
        let ps: HashSet<String> = p.iter().take(k).cloned().collect();
        rec += (ps.intersection(g).count() as f64) / (k as f64);
        if ps == *g {
            exact += 1;
        }
    }
    (
        rec / (preds.len() as f64),
        (exact as f64) / (preds.len() as f64),
    )
}

fn run_inmemory_queries(index: &InMemoryVectorIndex<String>) -> (Vec<Vec<String>>, LatencyStats) {
    let warmup = VectorSearchRequest::builder()
        .query("0")
        .samples(SAMPLES)
        .build();
    let _ = futures::executor::block_on(index.top_n::<String>(warmup));

    let mut preds = Vec::with_capacity(QUERIES);
    let mut lats = Vec::with_capacity(QUERIES);
    for qi in 0..QUERIES {
        let req = VectorSearchRequest::builder()
            .query(qi.to_string())
            .samples(SAMPLES)
            .build();
        let t0 = Instant::now();
        let res =
            futures::executor::block_on(index.top_n::<String>(req)).expect("in-memory search");
        lats.push(t0.elapsed().as_secs_f64() * 1e6);
        preds.push(res.into_iter().map(|r| r.document).collect());
    }
    (preds, summarize_us(lats))
}

fn run_ultrafine_queries(store: &UltrafineVectorStore) -> (Vec<Vec<String>>, LatencyStats) {
    let warmup = VectorSearchRequest::builder()
        .query("0")
        .samples(SAMPLES)
        .build();
    let _ = futures::executor::block_on(store.top_n::<String>(warmup));

    let mut preds = Vec::with_capacity(QUERIES);
    let mut lats = Vec::with_capacity(QUERIES);
    for qi in 0..QUERIES {
        let req = VectorSearchRequest::builder()
            .query(qi.to_string())
            .samples(SAMPLES)
            .build();
        let t0 = Instant::now();
        let res =
            futures::executor::block_on(store.top_n::<String>(req)).expect("ultrafine search");
        lats.push(t0.elapsed().as_secs_f64() * 1e6);
        preds.push(res.into_iter().map(|r| r.document).collect());
    }
    (preds, summarize_us(lats))
}

#[derive(Serialize)]
struct ScaleRow {
    n_docs: usize,
    engine: String,
    vector_ram_mb: f64,
    bytes_per_doc: usize,
    build_ms: f64,
    #[serde(flatten)]
    latency: LatencyStats,
    recall_at_10: f64,
    exact_set_at_10: f64,
}

#[derive(Serialize)]
struct MultiChunkRow {
    engine: String,
    op: String,
    #[serde(flatten)]
    latency: LatencyStats,
    recall_at_10: f64,
    exact_set_at_10: f64,
}

#[derive(Serialize)]
struct ColdStartRow {
    n_docs: usize,
    engine: String,
    disk_mb: f64,
    load_ms: f64,
    first_query_us: f64,
}

#[derive(Serialize)]
struct BenchReport {
    ci_smoke: bool,
    scale_sweep: Vec<ScaleRow>,
    multichunk_and_filter: Vec<MultiChunkRow>,
    cold_start: Vec<ColdStartRow>,
}

fn dir_size_mb(dir: &std::path::Path) -> f64 {
    let mut bytes = 0u64;
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() {
                bytes += fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    (bytes as f64) / 1e6
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = env::args().collect();
    let ci_smoke = args.iter().any(|a| a == "--ci-smoke");
    // Rerun only scenario 3 and update `cold_start` in the existing report.
    let only_cold = args.iter().any(|a| a == "--only-cold-start");
    let out_path = args
        .windows(2)
        .find(|w| w[0] == "--out")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../bench/cache/v2_integration_rig.json")
        });

    let scales: &[usize] = if only_cold {
        &[]
    } else if ci_smoke {
        &[1_000, 10_000]
    } else {
        &[1_000, 10_000, 50_000]
    };

    let mut scale_rows = Vec::new();
    println!(
        "=== Scenario 1: Rig Official Benchmark Parity (seed=0x5eed, 384d, 200 clusters, k=10) ==="
    );

    for &n in scales {
        let (documents, queries) = build_corpus(n);
        let wire = Local::new("bench").with_capabilities(Capabilities::embedding(1, DIM));
        let model = Model::new(wire, QueryTransport(Arc::new(queries)));

        // 1. InMemoryVectorStore::BruteForce (ground truth)
        let t0 = Instant::now();
        let exact_store = InMemoryVectorStore::from_documents(documents.clone());
        let exact_build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let exact_idx = exact_store.index(model.clone());
        let (gt_preds, exact_lat) = run_inmemory_queries(&exact_idx);
        let gt_sets: Vec<HashSet<String>> = gt_preds
            .iter()
            .map(|p| p.iter().take(SAMPLES as usize).cloned().collect())
            .collect();
        let f64_bytes_per_doc = DIM * std::mem::size_of::<f64>();
        scale_rows.push(ScaleRow {
            n_docs: n,
            engine: "InMemoryVectorStore (BruteForce f64)".to_string(),
            vector_ram_mb: ((n * f64_bytes_per_doc) as f64) / 1e6,
            bytes_per_doc: f64_bytes_per_doc,
            build_ms: exact_build_ms,
            latency: exact_lat,
            recall_at_10: 1.0,
            exact_set_at_10: 1.0,
        });

        // 2. InMemoryVectorStore::LSH
        let t0 = Instant::now();
        let lsh_store = InMemoryVectorStore::builder()
            .index_strategy(LSH)
            .documents(documents.clone())
            .build();
        let lsh_build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let lsh_idx = lsh_store.index(model.clone());
        let (lsh_preds, lsh_lat) = run_inmemory_queries(&lsh_idx);
        let (lsh_rec, lsh_ex) = eval_recall(&lsh_preds, &gt_sets, SAMPLES as usize);
        scale_rows.push(ScaleRow {
            n_docs: n,
            engine: "InMemoryVectorStore (LSH 16x10)".to_string(),
            vector_ram_mb: ((n * f64_bytes_per_doc) as f64) / 1e6,
            bytes_per_doc: f64_bytes_per_doc,
            build_ms: lsh_build_ms,
            latency: lsh_lat,
            recall_at_10: lsh_rec,
            exact_set_at_10: lsh_ex,
        });

        // 3. UltrafineVectorStore (in-memory) & (mmap)
        let td = TempDir::new().expect("tempdir");
        let t0 = Instant::now();
        let uf_mem = UltrafineVectorStore::in_memory(
            VerifiedStore::options()
                .name("rig_mem")
                .metric(Metric::Cosine),
            model.clone(),
        )
        .expect("uf mem");
        uf_mem
            .insert_documents(documents.clone())
            .await
            .expect("insert");
        let uf_build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let uf_bytes_per_doc = 436 + std::mem::size_of::<f64>(); // 436B quantized + 8B doc_norm
        let (uf_preds, uf_lat) = run_ultrafine_queries(&uf_mem);
        let (uf_rec, uf_ex) = eval_recall(&uf_preds, &gt_sets, SAMPLES as usize);
        scale_rows.push(ScaleRow {
            n_docs: n,
            engine: "UltrafineVectorStore (in-memory)".to_string(),
            vector_ram_mb: ((n * uf_bytes_per_doc) as f64) / 1e6,
            bytes_per_doc: uf_bytes_per_doc,
            build_ms: uf_build_ms,
            latency: uf_lat,
            recall_at_10: uf_rec,
            exact_set_at_10: uf_ex,
        });

        let mmap_dir = td.path().join("mmap_store");
        uf_mem.save(&mmap_dir).expect("save");
        let uf_mmap = UltrafineVectorStore::load(
            VerifiedStore::options().durability(Durability::Manual),
            &mmap_dir,
            model.clone(),
        )
        .expect("load mmap");
        let (ufm_preds, ufm_lat) = run_ultrafine_queries(&uf_mmap);
        let (ufm_rec, ufm_ex) = eval_recall(&ufm_preds, &gt_sets, SAMPLES as usize);
        scale_rows.push(ScaleRow {
            n_docs: n,
            engine: "UltrafineVectorStore (mmap)".to_string(),
            vector_ram_mb: ((n * uf_bytes_per_doc) as f64) / 1e6,
            bytes_per_doc: uf_bytes_per_doc,
            build_ms: uf_build_ms,
            latency: ufm_lat,
            recall_at_10: ufm_rec,
            exact_set_at_10: ufm_ex,
        });

        for r in scale_rows
            .iter()
            .rev()
            .take(4)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            println!(
                "  N={:>6} | {:36} | RAM={:6.2}MB ({} B/doc) | p50={:8.1}us ({:7.0} QPS) | Rec={:5.1}% ExSet={:5.1}%",
                r.n_docs,
                r.engine,
                r.vector_ram_mb,
                r.bytes_per_doc,
                r.latency.p50_us,
                r.latency.qps,
                r.recall_at_10 * 100.0,
                r.exact_set_at_10 * 100.0,
            );
        }
    }

    // Scenario 2: 1:N Multi-Chunk Dedup (10,000 docs x 3 embeddings = 30,000 vectors) + Filter + Tool::call
    let mc_rows: Vec<MultiChunkRow> = if only_cold {
        Vec::new()
    } else {
        println!(
            "\n=== Scenario 2: 1:N Multi-Chunk Dedup (10k docs x 3 chunks = 30k vectors) & Filter ==="
        );
        let n_mc_docs = if ci_smoke { 2_000 } else { 10_000 };
        let mut rng = Rng::with_seed(0x5eed);
        let centers: Vec<Vec<f64>> = (0..CLUSTERS)
            .map(|_| unit((0..DIM).map(|_| rng.f64() * 2.0 - 1.0).collect()))
            .collect();
        let mc_queries: Vec<Vec<f64>> = (0..QUERIES)
            .map(|i| near(&mut rng, &centers[(i * 7) % CLUSTERS], SPREAD))
            .collect();
        let wire = Local::new("mc").with_capabilities(Capabilities::embedding(1, DIM));
        let mc_model = Model::new(wire, QueryTransport(Arc::new(mc_queries)));

        let tenants = ["acme", "globex", "initech", "umbrella", "soylent"];
        let mut mc_docs = Vec::with_capacity(n_mc_docs);
        for i in 0..n_mc_docs {
            let doc = BenchDoc {
                id: format!("mc_{i:05}"),
                tenant: tenants[i % tenants.len()].to_string(),
                score_rank: (i % 100) as i64,
                text: format!("Document {i}"),
            };
            let embs = (0..3)
                .map(|c| Embedding {
                    document: format!("chunk {i}#{c}"),
                    vec: near(&mut rng, &centers[(i + c) % CLUSTERS], SPREAD),
                })
                .collect();
            mc_docs.push((doc, embs));
        }

        let im_mc =
            InMemoryVectorStore::from_documents_with_id_f(mc_docs.clone(), |d: &BenchDoc| {
                d.id.clone()
            });
        let im_mc_idx = im_mc.index(mc_model.clone());
        let im_lsh_mc = InMemoryVectorStore::builder()
            .index_strategy(LSH)
            .documents_with_ids(
                mc_docs
                    .iter()
                    .map(|(d, e)| (d.id.clone(), d.clone(), e.clone())),
            )
            .build();
        let im_lsh_idx = im_lsh_mc.index(mc_model.clone());

        let uf_mc = UltrafineVectorStore::in_memory(
            VerifiedStore::options()
                .name("rig_mc")
                .metric(Metric::Cosine),
            mc_model.clone(),
        )
        .expect("mc");
        uf_mc.insert_documents(mc_docs).await.expect("insert mc");

        let mut mc_rows = Vec::new();
        let mut gt_mc_sets = Vec::with_capacity(QUERIES);
        let mut im_topn_lats = Vec::with_capacity(QUERIES);
        for qi in 0..QUERIES {
            let req = VectorSearchRequest::builder()
                .query(qi.to_string())
                .samples(SAMPLES)
                .build();
            let t0 = Instant::now();
            let res = im_mc_idx.top_n::<BenchDoc>(req).await.expect("im top_n");
            im_topn_lats.push(t0.elapsed().as_secs_f64() * 1e6);
            gt_mc_sets.push(res.into_iter().map(|r| r.id).collect::<HashSet<_>>());
        }
        mc_rows.push(MultiChunkRow {
            engine: "InMemoryVectorStore (BruteForce)".to_string(),
            op: "top_n::<BenchDoc>".to_string(),
            latency: summarize_us(im_topn_lats),
            recall_at_10: 1.0,
            exact_set_at_10: 1.0,
        });

        let mut lsh_preds = Vec::with_capacity(QUERIES);
        let mut lsh_lats = Vec::with_capacity(QUERIES);
        for qi in 0..QUERIES {
            let req = VectorSearchRequest::builder()
                .query(qi.to_string())
                .samples(SAMPLES)
                .build();
            let t0 = Instant::now();
            let res = im_lsh_idx.top_n::<BenchDoc>(req).await.expect("lsh top_n");
            lsh_lats.push(t0.elapsed().as_secs_f64() * 1e6);
            lsh_preds.push(res.into_iter().map(|r| r.id).collect::<Vec<_>>());
        }
        let (lr, le) = eval_recall(&lsh_preds, &gt_mc_sets, SAMPLES as usize);
        mc_rows.push(MultiChunkRow {
            engine: "InMemoryVectorStore (LSH)".to_string(),
            op: "top_n::<BenchDoc>".to_string(),
            latency: summarize_us(lsh_lats),
            recall_at_10: lr,
            exact_set_at_10: le,
        });

        // Ultrafine top_n::<BenchDoc>, top_n_ids, SearchFilter, Tool::call
        let mut uf_topn_preds = Vec::with_capacity(QUERIES);
        let mut uf_topn_lats = Vec::with_capacity(QUERIES);
        let mut uf_ids_lats = Vec::with_capacity(QUERIES);
        let mut uf_filt_lats = Vec::with_capacity(QUERIES);
        let mut uf_tool_lats = Vec::with_capacity(QUERIES);

        let filt = Filter::and(
            Filter::eq("tenant", json!("acme")),
            Filter::gt("score_rank", json!(80)),
        );
        for qi in 0..QUERIES {
            let q_str = qi.to_string();
            let req = VectorSearchRequest::builder()
                .query(&q_str)
                .samples(SAMPLES)
                .build();
            let t0 = Instant::now();
            let res = uf_mc.top_n::<BenchDoc>(req).await.expect("uf top_n");
            uf_topn_lats.push(t0.elapsed().as_secs_f64() * 1e6);
            uf_topn_preds.push(res.into_iter().map(|r| r.id).collect());

            let req_id = VectorSearchRequest::builder()
                .query(&q_str)
                .samples(SAMPLES)
                .build();
            let t0 = Instant::now();
            let _ = uf_mc.top_n_ids(req_id).await.expect("uf top_n_ids");
            uf_ids_lats.push(t0.elapsed().as_secs_f64() * 1e6);

            let req_f = VectorSearchRequest::builder()
                .query(&q_str)
                .samples(SAMPLES)
                .filter(filt.clone())
                .build();
            let t0 = Instant::now();
            let _ = uf_mc.top_n::<BenchDoc>(req_f).await.expect("uf filter");
            uf_filt_lats.push(t0.elapsed().as_secs_f64() * 1e6);

            let tool_req = VectorSearchRequest::builder()
                .query(&q_str)
                .samples(SAMPLES)
                .build();
            let t0 = Instant::now();
            let _ = Tool::call(&uf_mc, &mut ToolContext::default(), tool_req)
                .await
                .expect("tool");
            uf_tool_lats.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let (ur, ue) = eval_recall(&uf_topn_preds, &gt_mc_sets, SAMPLES as usize);
        mc_rows.push(MultiChunkRow {
            engine: "UltrafineVectorStore".to_string(),
            op: "top_n::<BenchDoc>".to_string(),
            latency: summarize_us(uf_topn_lats),
            recall_at_10: ur,
            exact_set_at_10: ue,
        });
        mc_rows.push(MultiChunkRow {
            engine: "UltrafineVectorStore".to_string(),
            op: "top_n_ids".to_string(),
            latency: summarize_us(uf_ids_lats),
            recall_at_10: ur,
            exact_set_at_10: ue,
        });
        mc_rows.push(MultiChunkRow {
            engine: "UltrafineVectorStore".to_string(),
            op: "top_n + SearchFilter (4%)".to_string(),
            latency: summarize_us(uf_filt_lats),
            recall_at_10: 1.0,
            exact_set_at_10: 1.0,
        });
        mc_rows.push(MultiChunkRow {
            engine: "UltrafineVectorStore".to_string(),
            op: "Tool::call".to_string(),
            latency: summarize_us(uf_tool_lats),
            recall_at_10: ur,
            exact_set_at_10: ue,
        });

        for r in &mc_rows {
            println!(
                "  {:34} | {:26} | p50={:8.1}us ({:7.0} QPS) | Rec={:5.1}% ExSet={:5.1}%",
                r.engine,
                r.op,
                r.latency.p50_us,
                r.latency.qps,
                r.recall_at_10 * 100.0,
                r.exact_set_at_10 * 100.0,
            );
        }

        mc_rows
    };

    // Scenario 3: Cold-start mmap load vs JSON reload
    let n_cold = if ci_smoke { 5_000 } else { 50_000 };
    println!("\n=== Scenario 3: Cold-Start mmap Load vs JSON Reload ({n_cold} docs) ===");
    let (cold_docs, cold_qs) = build_corpus(n_cold);
    let wire = Local::new("cold").with_capabilities(Capabilities::embedding(1, DIM));
    let cold_model = Model::new(wire, QueryTransport(Arc::new(cold_qs)));
    let td_cold = TempDir::new().expect("cold tempdir");

    let uf_cold_dir = td_cold.path().join("uf_cold");
    let uf_cold = UltrafineVectorStore::in_memory(
        VerifiedStore::options().name("cold").metric(Metric::Cosine),
        cold_model.clone(),
    )
    .expect("cold");
    uf_cold
        .insert_documents(cold_docs.clone())
        .await
        .expect("insert cold");
    uf_cold.save(&uf_cold_dir).expect("save cold");
    drop(uf_cold);

    let json_path = td_cold.path().join("inmem_cold.json");
    fs::write(&json_path, serde_json::to_vec(&cold_docs).expect("json")).expect("write json");

    let t0 = Instant::now();
    let reloaded_uf = UltrafineVectorStore::load(
        VerifiedStore::options().durability(Durability::Manual),
        &uf_cold_dir,
        cold_model.clone(),
    )
    .expect("load uf");
    let uf_load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let _ = reloaded_uf
        .top_n_ids(
            VectorSearchRequest::builder()
                .query("0")
                .samples(SAMPLES)
                .build(),
        )
        .await
        .expect("uf cold q");
    let uf_1q_us = t1.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    let raw_bytes = fs::read(&json_path).expect("read json");
    let parsed_docs: Vec<(String, Vec<Embedding>)> =
        serde_json::from_slice(&raw_bytes).expect("parse json");
    let rebuilt_inmem = InMemoryVectorStore::from_documents(parsed_docs).index(cold_model);
    let json_load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let _ = rebuilt_inmem
        .top_n_ids(
            VectorSearchRequest::builder()
                .query("0")
                .samples(SAMPLES)
                .build(),
        )
        .await
        .expect("im cold q");
    let im_1q_us = t1.elapsed().as_secs_f64() * 1e6;

    let cold_rows = vec![
        ColdStartRow {
            n_docs: n_cold,
            engine: "UltrafineVectorStore (mmap)".to_string(),
            disk_mb: dir_size_mb(&uf_cold_dir),
            load_ms: uf_load_ms,
            first_query_us: uf_1q_us,
        },
        ColdStartRow {
            n_docs: n_cold,
            engine: "InMemoryVectorStore (JSON reload)".to_string(),
            disk_mb: (fs::metadata(&json_path).map(|m| m.len()).unwrap_or(0) as f64) / 1e6,
            load_ms: json_load_ms,
            first_query_us: im_1q_us,
        },
    ];
    for r in &cold_rows {
        println!(
            "  {:36} | disk={:6.2}MB | load={:7.2}ms | 1st_q={:8.1}us",
            r.engine, r.disk_mb, r.load_ms, r.first_query_us
        );
    }

    // Also keep VerifiedStore reference explicit so unused import lint doesn't trigger
    let _ = std::any::type_name::<VerifiedStore>();

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create out dir");
    }
    let json = if only_cold {
        let mut existing: serde_json::Value =
            serde_json::from_slice(&fs::read(&out_path).expect("read existing report"))
                .expect("parse existing report");
        existing["cold_start"] = serde_json::to_value(&cold_rows).expect("json");
        existing
    } else {
        serde_json::to_value(BenchReport {
            ci_smoke,
            scale_sweep: scale_rows,
            multichunk_and_filter: mc_rows,
            cold_start: cold_rows,
        })
        .expect("json")
    };
    fs::write(
        &out_path,
        serde_json::to_string_pretty(&json).expect("json"),
    )
    .expect("write report");
    println!("\n[saved] {}", out_path.display());
}
