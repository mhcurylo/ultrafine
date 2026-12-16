//! Tokio-connected Rig `VectorStoreIndex::top_n_ids` benchmark across competitor backends:
//!   - `rig-ultrafine`: mmap-backed `VerifiedStore` with Tokio batch coalescer (`UltrafineVectorStore`)
//!   - `rig-lancedb`: LanceDB `Flat` and `IVF_HNSW_SQ` with BTree scalar index on `g` (`LanceDbVectorIndex`)
//!   - `rig-qdrant`: native Qdrant gRPC `HNSW+INT8 (rescore=3x)` and `exact=True (FP32)` with integer index on `g` (`QdrantVectorStore`)
//!   - `rig-core`: `InMemoryVectorIndex` (`BruteForce`, skipped for `N > 100_000` to bound RAM)
//!
//! `rig-sqlite` is intentionally omitted: `sqlite-vec` was already measured at 67-129 ms/query at
//! 100k x 768d in `bench/results.md` §3 and `rig-sqlite` serializes calls over a single
//! `tokio_rusqlite` connection thread.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::net::TcpListener;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use arrow_array::{ArrayRef, FixedSizeListArray, Int64Array, RecordBatch, StringArray, types::Float32Type};
use arrow_schema::{DataType, Field, Schema};
use fastrand::Rng;
use futures::stream;
use lancedb::DistanceType;
use lancedb::index::Index;
use lancedb::index::scalar::BTreeIndexBuilder;
use lancedb::index::vector::IvfHnswSqIndexBuilder;
use qdrant_client::qdrant::{
    CollectionStatus, CreateCollectionBuilder, CreateFieldIndexCollectionBuilder, Distance,
    FieldType, HnswConfigDiffBuilder, PointStruct, QuantizationSearchParamsBuilder,
    QuantizationType, QueryPointsBuilder, ScalarQuantizationBuilder, SearchParamsBuilder,
    UpsertPointsBuilder, VectorParamsBuilder,
};
use qdrant_client::{Payload, Qdrant};
use rig_core::driver::{DynModel, Exchange, Local, Model, Opened, Opening, Step, Transport};
use rig_core::embeddings::{Embedding, EmbeddingResponse};
use rig_core::error::ProviderError;
use rig_core::operation::Embedding as EmbeddingOp;
use rig_core::vector_store::in_memory_store::{InMemoryVectorIndex, InMemoryVectorStore};
use rig_core::vector_store::request::{SearchFilter, VectorSearchRequest};
use rig_core::vector_store::{IndexStrategy, VectorStoreIndex};
use rig_core::wire::Capabilities;
use rig_lancedb::{LanceDBFilter, LanceDbVectorIndex, SearchParams as LanceSearchParams, SearchType};
use rig_qdrant::{QdrantFilter, QdrantVectorStore};
use rig_ultrafine::UltrafineVectorStore;
use serde::Serialize;
use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{FieldIndexType, ThreadBudget};
use ultrafine_vec::store::{Metric, UpsertRecord, VerifiedStore};
use zip::ZipArchive;

const MOD_BUCKET: usize = 100;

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

fn query_model(queries: &[Vec<f64>], dim: usize) -> DynModel<EmbeddingOp> {
    Model::new(
        Local::<EmbeddingOp>::new("precomputed").with_capabilities(Capabilities::embedding(1, dim)),
        QueryTransport(Arc::new(queries.to_vec())),
    )
    .erase()
}

struct Cli {
    cores: usize,
    _store: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    npz: Option<PathBuf>,
    synthetic: Option<usize>,
    queries: usize,
    conc: Vec<usize>,
    k: usize,
    qdrant_url: Option<String>,
    qdrant_bin: Option<PathBuf>,
    out: Option<PathBuf>,
}

fn parse_cli() -> Result<Cli, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cores = 4usize;
    let mut store = None;
    let mut cache_dir = None;
    let mut npz = None;
    let mut synthetic = None;
    let mut queries = 100usize;
    let mut conc = vec![1usize, 8usize];
    let mut k = 10usize;
    let mut qdrant_url = None;
    let mut qdrant_bin = None;
    let mut out = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--cores" => cores = next(&mut i)?.parse().map_err(|e| format!("--cores: {e}"))?,
            "--store" => store = Some(PathBuf::from(next(&mut i)?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(next(&mut i)?)),
            "--npz" => npz = Some(PathBuf::from(next(&mut i)?)),
            "--synthetic" => {
                synthetic = Some(
                    next(&mut i)?
                        .parse()
                        .map_err(|e| format!("--synthetic: {e}"))?,
                )
            }
            "--queries" => queries = next(&mut i)?.parse().map_err(|e| format!("--queries: {e}"))?,
            "--conc" => {
                conc = next(&mut i)?
                    .split(',')
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("--conc: {e}"))?;
            }
            "--k" => k = next(&mut i)?.parse().map_err(|e| format!("--k: {e}"))?,
            "--qdrant-url" => qdrant_url = Some(next(&mut i)?),
            "--qdrant-bin" => qdrant_bin = Some(PathBuf::from(next(&mut i)?)),
            "--out" => out = Some(PathBuf::from(next(&mut i)?)),
            "-h" | "--help" => {
                return Err(
                    "Usage: bench_rig_competitors [--npz PATH | --synthetic N] [--store DIR] [--cache-dir DIR] [--cores N] [--queries N] [--conc 1,8] [--k N] [--qdrant-url URL | --qdrant-bin PATH] [--out FILE.json]".into(),
                );
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    if npz.is_none() && synthetic.is_none() {
        synthetic = Some(10_000);
    }
    Ok(Cli {
        cores: cores.max(1),
        _store: store,
        cache_dir,
        npz,
        synthetic,
        queries: queries.max(1),
        conc,
        k: k.max(1),
        qdrant_url,
        qdrant_bin,
        out,
    })
}

fn read_npy_f32(reader: &mut impl Read) -> Result<(Vec<f32>, usize, usize), String> {
    let mut preamble = [0u8; 8];
    reader
        .read_exact(&mut preamble)
        .map_err(|e| format!("read npy preamble: {e}"))?;
    if &preamble[..6] != b"\x93NUMPY" {
        return Err("invalid npy magic".into());
    }
    let major = preamble[6];
    let header_len = if major == 1 {
        let mut len_b = [0u8; 2];
        reader
            .read_exact(&mut len_b)
            .map_err(|e| format!("read npy v1 len: {e}"))?;
        u16::from_le_bytes(len_b) as usize
    } else {
        let mut len_b = [0u8; 4];
        reader
            .read_exact(&mut len_b)
            .map_err(|e| format!("read npy v2 len: {e}"))?;
        u32::from_le_bytes(len_b) as usize
    };
    let mut header_bytes = vec![0u8; header_len];
    reader
        .read_exact(&mut header_bytes)
        .map_err(|e| format!("read npy header: {e}"))?;
    let header = String::from_utf8_lossy(&header_bytes);
    if !header.contains("<f4") {
        return Err(format!("expected <f4 dtype in npy header, got: {header}"));
    }
    let shape_start = header
        .find("'shape':")
        .ok_or_else(|| format!("missing shape in header: {header}"))?;
    let open = header[shape_start..]
        .find('(')
        .map(|o| shape_start + o + 1)
        .ok_or_else(|| format!("missing shape '(' in header: {header}"))?;
    let close = header[open..]
        .find(')')
        .map(|c| open + c)
        .ok_or_else(|| format!("missing shape ')' in header: {header}"))?;
    let dims: Vec<usize> = header[open..close]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|e| format!("parse shape: {e}")))
        .collect::<Result<_, _>>()?;
    if dims.len() != 2 {
        return Err(format!("expected 2D array, got shape {dims:?}"));
    }
    let count = dims[0] * dims[1];
    let mut raw = vec![0u8; count * 4];
    reader
        .read_exact(&mut raw)
        .map_err(|e| format!("read npy body: {e}"))?;
    let floats: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((floats, dims[0], dims[1]))
}

fn load_npz(path: &Path) -> Result<(Vec<f32>, usize, usize, Vec<f32>, usize), String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut archive =
        ZipArchive::new(BufReader::new(file)).map_err(|e| format!("zip {}: {e}", path.display()))?;
    let (d_flat, n_docs, dim) = {
        let mut entry = archive
            .by_name("D_fp32.npy")
            .map_err(|e| format!("D_fp32.npy in {}: {e}", path.display()))?;
        read_npy_f32(&mut entry)?
    };
    let (q_flat, n_q, q_dim) = {
        let mut entry = archive
            .by_name("Q_fp32.npy")
            .map_err(|e| format!("Q_fp32.npy in {}: {e}", path.display()))?;
        read_npy_f32(&mut entry)?
    };
    if q_dim != dim {
        return Err(format!("dim mismatch: D={dim}, Q={q_dim}"));
    }
    Ok((d_flat, n_docs, dim, q_flat, n_q))
}

fn unit_f32(v: &mut [f32]) {
    let norm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in v {
            *x = ((*x as f64) / norm) as f32;
        }
    }
}

fn make_synthetic(n_docs: usize, dim: usize, n_q: usize) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng::with_seed(0x5eed);
    let clusters = 200usize;
    let mut centers = vec![0.0f32; clusters * dim];
    for c in centers.chunks_exact_mut(dim) {
        for x in c.iter_mut() {
            *x = rng.f32() * 2.0 - 1.0;
        }
        unit_f32(c);
    }
    let mut docs = vec![0.0f32; n_docs * dim];
    for (i, d) in docs.chunks_exact_mut(dim).enumerate() {
        let center = &centers[(i % clusters) * dim..((i % clusters) + 1) * dim];
        for (dst, &src) in d.iter_mut().zip(center) {
            *dst = src + (rng.f32() * 2.0 - 1.0) * 0.04;
        }
        unit_f32(d);
    }
    let mut queries = vec![0.0f32; n_q * dim];
    for (i, q) in queries.chunks_exact_mut(dim).enumerate() {
        let c = (i * 7) % clusters;
        let center = &centers[c * dim..(c + 1) * dim];
        for (dst, &src) in q.iter_mut().zip(center) {
            *dst = src + (rng.f32() * 2.0 - 1.0) * 0.04;
        }
        unit_f32(q);
    }
    (docs, queries)
}

fn topk_f64_threshold(
    docs_flat: &[f32],
    n_docs: usize,
    dim: usize,
    query: &[f64],
    k: usize,
    filter_mod: Option<usize>,
) -> f64 {
    let mut scores = Vec::with_capacity(if filter_mod.is_some() {
        n_docs / MOD_BUCKET + 1
    } else {
        n_docs
    });
    for i in 0..n_docs {
        if let Some(m) = filter_mod
            && i % m != 0
        {
            continue;
        }
        let row = &docs_flat[i * dim..(i + 1) * dim];
        let dot: f64 = row
            .iter()
            .zip(query.iter())
            .map(|(&d, &q)| (d as f64) * q)
            .sum();
        scores.push(dot);
    }
    scores.sort_by(|a, b| b.total_cmp(a));
    scores[k - 1]
}

fn tie_safe_exset(
    docs_flat: &[f32],
    dim: usize,
    query: &[f64],
    k: usize,
    kth_score: f64,
    filter_mod: Option<usize>,
    pred_ids: &[String],
) -> bool {
    let mut seen = HashSet::with_capacity(k);
    if pred_ids.len() != k {
        return false;
    }
    for id_s in pred_ids {
        let Ok(row_idx) = id_s.parse::<usize>() else {
            return false;
        };
        if !seen.insert(row_idx) {
            return false;
        }
        if let Some(m) = filter_mod
            && row_idx % m != 0
        {
            return false;
        }
        let row = &docs_flat[row_idx * dim..(row_idx + 1) * dim];
        let dot: f64 = row
            .iter()
            .zip(query.iter())
            .map(|(&d, &q)| (d as f64) * q)
            .sum();
        if dot < kth_score {
            return false;
        }
    }
    true
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

struct QdrantGuard {
    child: Child,
    _temp_dir: Option<TempDir>,
    grpc_url: String,
}

impl Drop for QdrantGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

async fn spawn_qdrant(
    bin: &Path,
    cores: usize,
    storage_dir: Option<&Path>,
) -> Result<QdrantGuard, String> {
    let (storage_path, temp_dir) = if let Some(d) = storage_dir {
        std::fs::create_dir_all(d).map_err(|e| format!("qdrant dir {}: {e}", d.display()))?;
        (d.to_path_buf(), None)
    } else {
        let td = TempDir::new().map_err(|e| format!("qdrant tempdir: {e}"))?;
        (td.path().to_path_buf(), Some(td))
    };
    let http_port = free_port();
    let grpc_port = free_port();
    let bg = cores.saturating_sub(1).max(1).to_string();
    let n_str = cores.to_string();
    let child = Command::new(bin)
        .env("QDRANT__STORAGE__STORAGE_PATH", &storage_path)
        .env("QDRANT__SERVICE__HTTP_PORT", http_port.to_string())
        .env("QDRANT__SERVICE__GRPC_PORT", grpc_port.to_string())
        .env("QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS", &n_str)
        .env("QDRANT__STORAGE__PERFORMANCE__MAX_OPTIMIZATION_THREADS", &bg)
        .env("QDRANT__STORAGE__PERFORMANCE__OPTIMIZER_CPU_BUDGET", &bg)
        .env("QDRANT__SERVICE__MAX_WORKERS", &n_str)
        .env("QDRANT__TELEMETRY_DISABLED", "true")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn qdrant {}: {e}", bin.display()))?;
    let grpc_url = format!("http://127.0.0.1:{grpc_port}");
    let guard = QdrantGuard {
        child,
        _temp_dir: temp_dir,
        grpc_url: grpc_url.clone(),
    };
    let client = Qdrant::from_url(&grpc_url)
        .build()
        .map_err(|e| format!("qdrant client: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if client.list_collections().await.is_ok() {
            break;
        }
        if Instant::now() > deadline {
            return Err("Qdrant did not become ready within 30s".into());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Ok(guard)
}

#[derive(Serialize)]
struct BenchRow {
    engine: String,
    filter: String,
    concurrency: usize,
    queries: usize,
    p50_ms: f64,
    p99_ms: f64,
    qps: f64,
    exset: f64,
    heartbeat_max_ms: f64,
}

#[derive(Serialize)]
struct BenchReport {
    cores: usize,
    n_docs: usize,
    dim: usize,
    n_queries: usize,
    k: usize,
    build_s: HashMap<String, f64>,
    build_threads: HashMap<String, usize>,
    rows: Vec<BenchRow>,
}

#[derive(Serialize, serde::Deserialize)]
struct LanceCacheMeta {
    flat_s: f64,
    ann_s: f64,
    build_threads: usize,
}

#[derive(Serialize, serde::Deserialize)]
struct QdrantCacheMeta {
    build_s: f64,
    build_threads: usize,
}

fn warn_if_1t_build(label: &str, cores: usize) {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if cores == 1 && avail > 1 {
        eprintln!(
            "[cache] warning: building {label} at 1T on a {avail}-CPU host; run widest cores first to build at max threads"
        );
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

async fn bench_index<I>(
    name: &str,
    index: Arc<I>,
    filter_label: &str,
    filter: Option<I::Filter>,
    filter_mod: Option<usize>,
    conc_list: &[usize],
    n_queries: usize,
    k: usize,
    docs_flat: &[f32],
    dim: usize,
    queries: &[Vec<f64>],
    kth_scores: &[f64],
    rows: &mut Vec<BenchRow>,
) -> Result<(), String>
where
    I: VectorStoreIndex + Send + Sync + 'static,
    I::Filter: Clone + Send + Sync + 'static,
{
    let q_count = n_queries.min(queries.len());
    // Warmup
    let mut warm_req = VectorSearchRequest::builder().query("0").samples(k as u64);
    if let Some(ref f) = filter {
        warm_req = warm_req.filter(f.clone());
    }
    let _ = index
        .top_n_ids(warm_req.build())
        .await
        .map_err(|e| format!("{name} warmup failed: {e}"))?;

    for &conc in conc_list {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_hb = Arc::clone(&stop);
        let hb = tokio::spawn(async move {
            let mut max_lag_ms = 0.0f64;
            let mut prev = Instant::now();
            while !stop_hb.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(1)).await;
                let now = Instant::now();
                let lag = (now - prev).as_secs_f64() * 1000.0 - 1.0;
                if lag > max_lag_ms {
                    max_lag_ms = lag;
                }
                prev = now;
            }
            max_lag_ms.max(0.0)
        });

        let total_calls = q_count.max(conc * 8);
        let t_all = Instant::now();
        let mut set = tokio::task::JoinSet::new();
        for tid in 0..conc {
            let idx = Arc::clone(&index);
            let flt = filter.clone();
            let task_name = name.to_string();
            set.spawn(async move {
                let mut local = Vec::new();
                for step in (tid..total_calls).step_by(conc) {
                    let qi = step % q_count;
                    let mut req = VectorSearchRequest::builder()
                        .query(qi.to_string())
                        .samples(k as u64);
                    if let Some(ref f) = flt {
                        req = req.filter(f.clone());
                    }
                    let t0 = Instant::now();
                    let res = idx
                        .top_n_ids(req.build())
                        .await
                        .map_err(|e| format!("{task_name} query {qi} failed: {e}"))?;
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let ids: Vec<String> = res.into_iter().map(|r| r.id).collect();
                    local.push((qi, ms, ids));
                }
                Ok::<_, String>(local)
            });
        }

        let mut lats = Vec::with_capacity(total_calls);
        let mut per_q: Vec<Option<Vec<String>>> = vec![None; q_count];
        while let Some(joined) = set.join_next().await {
            let entries = joined.map_err(|e| format!("{name} task join: {e}"))??;
            for (qi, ms, ids) in entries {
                lats.push(ms);
                if per_q[qi].is_none() {
                    per_q[qi] = Some(ids);
                }
            }
        }
        let elapsed_s = t_all.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        let hb_max = hb.await.unwrap_or(0.0);

        lats.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile(&lats, 50.0);
        let p99 = percentile(&lats, 99.0);
        let qps = total_calls as f64 / elapsed_s;
        let ok_cnt = (0..q_count)
            .filter(|&qi| {
                per_q[qi].as_deref().is_some_and(|ids| {
                    tie_safe_exset(docs_flat, dim, &queries[qi], k, kth_scores[qi], filter_mod, ids)
                })
            })
            .count();
        let exset = ok_cnt as f64 / q_count as f64;

        println!(
            "  {name:<30} | {filter_label:<4} | C={conc:<2} | p50={p50:7.3} p99={p99:7.3} ms | {qps:7.0} QPS | ExSet={exset:.3} | hb_max={hb_max:.2} ms"
        );
        rows.push(BenchRow {
            engine: name.to_string(),
            filter: filter_label.to_string(),
            concurrency: conc,
            queries: q_count,
            p50_ms: p50,
            p99_ms: p99,
            qps,
            exset,
            heartbeat_max_ms: hb_max,
        });
    }
    Ok(())
}

async fn run(cli: Cli) -> Result<(), String> {
    let (docs_flat, n_docs, dim, q_flat, avail_q) = if let Some(ref npz) = cli.npz {
        load_npz(npz)?
    } else {
        let n = cli.synthetic.unwrap_or(10_000);
        let d = 384usize;
        let q_n = cli.queries.min(64);
        let (df, qf) = make_synthetic(n, d, q_n);
        (df, n, d, qf, q_n)
    };
    let n_q = cli.queries.min(avail_q);
    let queries: Vec<Vec<f64>> = (0..n_q)
        .map(|qi| q_flat[qi * dim..(qi + 1) * dim].iter().map(|&x| x as f64).collect())
        .collect();
    let model = query_model(&queries, dim);

    println!(
        "== rig_competitors: N={n_docs} dim={dim} queries={n_q} k={} cores={} conc={:?}",
        cli.k, cli.cores, cli.conc
    );

    let kth_none: Vec<f64> = (0..n_q)
        .map(|qi| topk_f64_threshold(&docs_flat, n_docs, dim, &queries[qi], cli.k, None))
        .collect();
    let kth_1pct: Vec<f64> = (0..n_q)
        .map(|qi| topk_f64_threshold(&docs_flat, n_docs, dim, &queries[qi], cli.k, Some(MOD_BUCKET)))
        .collect();

    let mut build_s = HashMap::new();
    let mut build_threads = HashMap::new();
    let mut rows = Vec::new();
    let work_dir = TempDir::new().map_err(|e| format!("tempdir: {e}"))?;

    // --- 1. rig-ultrafine (mmap VerifiedStore + Tokio coalescer) ---
    {
        let t0 = Instant::now();
        let store = VerifiedStore::in_memory(Some(dim), Metric::Cosine)
            .map_err(|e| format!("uf create: {e}"))?;
        store
            .create_payload_index("g", FieldIndexType::Integer)
            .map_err(|e| format!("uf idx: {e}"))?;
        for start in (0..n_docs).step_by(25_000) {
            let end = (start + 25_000).min(n_docs);
            let recs: Vec<UpsertRecord> = (start..end)
                .map(|i| UpsertRecord {
                    id: Some(i.to_string()),
                    doc_id: None,
                    vector: docs_flat[i * dim..(i + 1) * dim].to_vec(),
                    payload: json!({ "g": (i % MOD_BUCKET) as i64 }),
                    sparse: None,
                })
                .collect();
            store.upsert(recs).map_err(|e| format!("uf upsert: {e}"))?;
        }
        let uf_path = work_dir.path().join("uf_store");
        store.save(&uf_path).map_err(|e| format!("uf save: {e}"))?;
        drop(store);
        let budget = ThreadBudget::new(NonZeroUsize::new(cli.cores))
            .map_err(|e| format!("uf budget: {e}"))?;
        let mmap_store = VerifiedStore::load(&uf_path, true, false)
            .map_err(|e| format!("uf load: {e}"))?
            .with_threads(budget);
        build_s.insert("rig-ultrafine".to_string(), t0.elapsed().as_secs_f64());
        build_threads.insert("rig-ultrafine".to_string(), cli.cores);

        let uf_idx = Arc::new(UltrafineVectorStore::new(Arc::new(mmap_store), model.clone()));
        bench_index(
            "rig-ultrafine (mmap, coal)",
            Arc::clone(&uf_idx),
            "none",
            None,
            None,
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_none,
            &mut rows,
        )
        .await?;
        bench_index(
            "rig-ultrafine (mmap, coal)",
            uf_idx,
            "1%",
            Some(rig_core::vector_store::request::Filter::eq("g", json!(0))),
            Some(MOD_BUCKET),
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_1pct,
            &mut rows,
        )
        .await?;
    }

    // --- 2. rig-lancedb (Flat + IVF_HNSW_SQ, scalar BTree index on g) ---
    {
        let lance_dir = if let Some(ref cache_dir) = cli.cache_dir {
            let d = cache_dir.join(format!("lancedb_{n_docs}_{dim}"));
            std::fs::create_dir_all(&d)
                .map_err(|e| format!("lancedb cache dir {}: {e}", d.display()))?;
            d
        } else {
            work_dir.path().join("lancedb")
        };
        let meta_path = lance_dir.join("ready.json");
        let cached_meta: Option<LanceCacheMeta> = if cli.cache_dir.is_some() && meta_path.exists() {
            let body = std::fs::read_to_string(&meta_path)
                .map_err(|e| format!("read {}: {e}", meta_path.display()))?;
            Some(serde_json::from_str(&body).map_err(|e| format!("parse lance meta: {e}"))?)
        } else {
            None
        };

        let db = lancedb::connect(lance_dir.to_str().unwrap_or_default())
            .execute()
            .await
            .map_err(|e| format!("lancedb connect: {e}"))?;

        let (table_flat, table_ann) = if let Some(meta) = cached_meta {
            build_s.insert("rig-lancedb Flat".to_string(), meta.flat_s);
            build_s.insert("rig-lancedb IVF_HNSW_SQ".to_string(), meta.ann_s);
            build_threads.insert("rig-lancedb Flat".to_string(), meta.build_threads);
            build_threads.insert("rig-lancedb IVF_HNSW_SQ".to_string(), meta.build_threads);
            let tf = db
                .open_table("docs_flat")
                .execute()
                .await
                .map_err(|e| format!("lancedb open docs_flat: {e}"))?;
            let ta = db
                .open_table("docs_ann")
                .execute()
                .await
                .map_err(|e| format!("lancedb open docs_ann: {e}"))?;
            (tf, ta)
        } else {
            warn_if_1t_build("rig-lancedb", cli.cores);
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Utf8, false),
                Field::new("g", DataType::Int64, false),
                Field::new(
                    "embedding",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        dim as i32,
                    ),
                    false,
                ),
            ]));
            let t0 = Instant::now();
            let mut batches = Vec::new();
            for start in (0..n_docs).step_by(25_000) {
                let end = (start + 25_000).min(n_docs);
                let ids = StringArray::from_iter_values((start..end).map(|i| i.to_string()));
                let gs =
                    Int64Array::from_iter_values((start..end).map(|i| (i % MOD_BUCKET) as i64));
                let vecs = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                    (start..end).map(|i| {
                        Some(
                            docs_flat[i * dim..(i + 1) * dim]
                                .iter()
                                .map(|&v| Some(v))
                                .collect::<Vec<_>>(),
                        )
                    }),
                    dim as i32,
                );
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(ids) as ArrayRef,
                        Arc::new(gs) as ArrayRef,
                        Arc::new(vecs) as ArrayRef,
                    ],
                )
                .map_err(|e| format!("record batch: {e}"))?;
                batches.push(batch);
            }
            let _ = db.drop_table("docs_flat", &[]).await;
            let tf = db
                .create_table("docs_flat", batches.clone())
                .execute()
                .await
                .map_err(|e| format!("lancedb create_table docs_flat: {e}"))?;
            tf.create_index(&["g"], Index::BTree(BTreeIndexBuilder::default()))
                .execute()
                .await
                .map_err(|e| format!("lancedb btree flat: {e}"))?;
            let flat_s = t0.elapsed().as_secs_f64();

            let t_ann = Instant::now();
            let _ = db.drop_table("docs_ann", &[]).await;
            let ta = db
                .create_table("docs_ann", batches)
                .execute()
                .await
                .map_err(|e| format!("lancedb create_table docs_ann: {e}"))?;
            ta.create_index(&["g"], Index::BTree(BTreeIndexBuilder::default()))
                .execute()
                .await
                .map_err(|e| format!("lancedb btree ann: {e}"))?;
            let n_parts = if n_docs >= 50_000 { 16 } else { 4 };
            let hnsw_sq = IvfHnswSqIndexBuilder::default()
                .distance_type(DistanceType::Cosine)
                .num_partitions(n_parts)
                .num_edges(32)
                .ef_construction(128);
            ta.create_index(&["embedding"], Index::IvfHnswSq(hnsw_sq))
                .execute()
                .await
                .map_err(|e| format!("lancedb ivf_hnsw_sq: {e}"))?;
            let ann_s = t_ann.elapsed().as_secs_f64();

            if cli.cache_dir.is_some() {
                let meta = LanceCacheMeta {
                    flat_s,
                    ann_s,
                    build_threads: cli.cores,
                };
                let body =
                    serde_json::to_string(&meta).map_err(|e| format!("serialize lance meta: {e}"))?;
                std::fs::write(&meta_path, body)
                    .map_err(|e| format!("write {}: {e}", meta_path.display()))?;
            }
            build_s.insert("rig-lancedb Flat".to_string(), flat_s);
            build_s.insert("rig-lancedb IVF_HNSW_SQ".to_string(), ann_s);
            build_threads.insert("rig-lancedb Flat".to_string(), cli.cores);
            build_threads.insert("rig-lancedb IVF_HNSW_SQ".to_string(), cli.cores);
            (tf, ta)
        };

        let flat_params = LanceSearchParams::default()
            .distance_type(DistanceType::Cosine)
            .search_type(SearchType::Flat);
        let lance_flat = Arc::new(
            LanceDbVectorIndex::new(table_flat, model.clone(), "id", flat_params)
                .await
                .map_err(|e| format!("rig-lancedb flat new: {e}"))?,
        );
        bench_index(
            "rig-lancedb Flat",
            Arc::clone(&lance_flat),
            "none",
            None,
            None,
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_none,
            &mut rows,
        )
        .await?;
        bench_index(
            "rig-lancedb Flat",
            lance_flat,
            "1%",
            Some(LanceDBFilter::eq("g", json!(0))),
            Some(MOD_BUCKET),
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_1pct,
            &mut rows,
        )
        .await?;

        let ann_params = LanceSearchParams::default()
            .distance_type(DistanceType::Cosine)
            .search_type(SearchType::Approximate)
            .nprobes(8)
            .refine_factor(3);
        let lance_ann = Arc::new(
            LanceDbVectorIndex::new(table_ann, model.clone(), "id", ann_params)
                .await
                .map_err(|e| format!("rig-lancedb ann new: {e}"))?,
        );
        bench_index(
            "rig-lancedb IVF_HNSW_SQ",
            Arc::clone(&lance_ann),
            "none",
            None,
            None,
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_none,
            &mut rows,
        )
        .await?;
        bench_index(
            "rig-lancedb IVF_HNSW_SQ",
            lance_ann,
            "1%",
            Some(LanceDBFilter::eq("g", json!(0))),
            Some(MOD_BUCKET),
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_1pct,
            &mut rows,
        )
        .await?;
    }

    // --- 3. rig-qdrant (HNSW+INT8 3x and exact=True FP32 over gRPC) ---
    let mut _qdrant_guard = None;
    let q_storage = cli.cache_dir.as_ref().map(|d| d.join("qdrant"));
    let qdrant_url = if let Some(ref u) = cli.qdrant_url {
        Some(u.clone())
    } else if let Some(ref bin) = cli.qdrant_bin {
        let g = spawn_qdrant(bin, cli.cores, q_storage.as_deref()).await?;
        let u = g.grpc_url.clone();
        _qdrant_guard = Some(g);
        Some(u)
    } else {
        None
    };

    if let Some(url) = qdrant_url {
        let client = Qdrant::from_url(&url)
            .build()
            .map_err(|e| format!("qdrant build: {e}"))?;
        let col = format!("rig_bench_{n_docs}");
        let q_meta_path = cli
            .cache_dir
            .as_ref()
            .map(|d| d.join(format!("qdrant_{col}.json")));
        let exists = client
            .collection_exists(&col)
            .await
            .map_err(|e| format!("qdrant exists: {e}"))?;
        let mut q_cached: Option<QdrantCacheMeta> = None;
        if exists
            && let Some(ref mp) = q_meta_path
            && mp.exists()
        {
            let info = client
                .collection_info(&col)
                .await
                .map_err(|e| format!("qdrant info: {e}"))?;
            if info
                .result
                .is_some_and(|r| {
                    r.points_count == Some(n_docs as u64)
                        && r.status == CollectionStatus::Green as i32
                })
            {
                let body = std::fs::read_to_string(mp)
                    .map_err(|e| format!("read {}: {e}", mp.display()))?;
                q_cached = Some(
                    serde_json::from_str(&body).map_err(|e| format!("parse qdrant meta: {e}"))?,
                );
            }
        }

        if let Some(meta) = q_cached {
            build_s.insert("rig-qdrant".to_string(), meta.build_s);
            build_threads.insert("rig-qdrant".to_string(), meta.build_threads);
        } else {
            warn_if_1t_build("rig-qdrant", cli.cores);
            if exists {
                client
                    .delete_collection(&col)
                    .await
                    .map_err(|e| format!("qdrant delete: {e}"))?;
            }
            let t0 = Instant::now();
            client
                .create_collection(
                    CreateCollectionBuilder::new(&col)
                        .vectors_config(
                            VectorParamsBuilder::new(dim as u64, Distance::Cosine).on_disk(false),
                        )
                        .hnsw_config(HnswConfigDiffBuilder::default().m(32).ef_construct(128))
                        .quantization_config(
                            ScalarQuantizationBuilder::default()
                                .r#type(QuantizationType::Int8 as i32)
                                .quantile(0.99)
                                .always_ram(true),
                        ),
                )
                .await
                .map_err(|e| format!("qdrant create_collection: {e}"))?;
            client
                .create_field_index(
                    CreateFieldIndexCollectionBuilder::new(&col, "g", FieldType::Integer)
                        .wait(true),
                )
                .await
                .map_err(|e| format!("qdrant create_field_index: {e}"))?;
            for start in (0..n_docs).step_by(2000) {
                let end = (start + 2000).min(n_docs);
                let pts: Vec<PointStruct> = (start..end)
                    .map(|i| {
                        let payload = Payload::try_from(json!({ "g": (i % MOD_BUCKET) as i64 }))
                            .expect("payload json");
                        PointStruct::new(i as u64, docs_flat[i * dim..(i + 1) * dim].to_vec(), payload)
                    })
                    .collect();
                client
                    .upsert_points(UpsertPointsBuilder::new(&col, pts).wait(true))
                    .await
                    .map_err(|e| format!("qdrant upsert: {e}"))?;
            }
            loop {
                let info = client
                    .collection_info(&col)
                    .await
                    .map_err(|e| format!("qdrant info: {e}"))?;
                if info
                    .result
                    .is_some_and(|r| r.status == CollectionStatus::Green as i32)
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            let bs = t0.elapsed().as_secs_f64();
            if let Some(ref mp) = q_meta_path {
                if let Some(parent) = mp.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
                }
                let meta = QdrantCacheMeta {
                    build_s: bs,
                    build_threads: cli.cores,
                };
                let body =
                    serde_json::to_string(&meta).map_err(|e| format!("serialize qdrant meta: {e}"))?;
                std::fs::write(mp, body).map_err(|e| format!("write {}: {e}", mp.display()))?;
            }
            build_s.insert("rig-qdrant".to_string(), bs);
            build_threads.insert("rig-qdrant".to_string(), cli.cores);
        }

        let q_hnsw_params = QueryPointsBuilder::new(&col).params(
            SearchParamsBuilder::default().hnsw_ef(128).quantization(
                QuantizationSearchParamsBuilder::default()
                    .rescore(true)
                    .oversampling(3.0),
            ),
        );
        let qd_hnsw = Arc::new(QdrantVectorStore::new(
            client.clone(),
            model.clone(),
            q_hnsw_params.build(),
        ));
        bench_index(
            "rig-qdrant HNSW+INT8 (3x)",
            Arc::clone(&qd_hnsw),
            "none",
            None,
            None,
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_none,
            &mut rows,
        )
        .await?;
        bench_index(
            "rig-qdrant HNSW+INT8 (3x)",
            qd_hnsw,
            "1%",
            Some(QdrantFilter::eq("g", json!(0))),
            Some(MOD_BUCKET),
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_1pct,
            &mut rows,
        )
        .await?;

        let q_exact_params = QueryPointsBuilder::new(&col).params(
            SearchParamsBuilder::default()
                .exact(true)
                .quantization(QuantizationSearchParamsBuilder::default().ignore(true)),
        );
        let qd_exact = Arc::new(QdrantVectorStore::new(
            client,
            model.clone(),
            q_exact_params.build(),
        ));
        bench_index(
            "rig-qdrant exact (FP32)",
            Arc::clone(&qd_exact),
            "none",
            None,
            None,
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_none,
            &mut rows,
        )
        .await?;
        bench_index(
            "rig-qdrant exact (FP32)",
            qd_exact,
            "1%",
            Some(QdrantFilter::eq("g", json!(0))),
            Some(MOD_BUCKET),
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_1pct,
            &mut rows,
        )
        .await?;
    }

    // --- 4. rig-core InMemoryVectorStore (BruteForce, N <= 100_000) ---
    if n_docs <= 100_000 {
        let t0 = Instant::now();
        let store = InMemoryVectorStore::builder()
            .index_strategy(IndexStrategy::BruteForce)
            .documents_with_ids((0..n_docs).map(|i| {
                let vec: Vec<f64> = docs_flat[i * dim..(i + 1) * dim]
                    .iter()
                    .map(|&x| x as f64)
                    .collect();
                (
                    i.to_string(),
                    json!({ "g": (i % MOD_BUCKET) as i64 }),
                    vec![Embedding {
                        document: i.to_string(),
                        vec,
                    }],
                )
            }))
            .build();
        build_s.insert("rig-core InMemory".to_string(), t0.elapsed().as_secs_f64());
        build_threads.insert("rig-core InMemory".to_string(), 1);

        let mem_idx = Arc::new(InMemoryVectorIndex::new(model, store));
        bench_index(
            "rig-core InMemory (BF)",
            Arc::clone(&mem_idx),
            "none",
            None,
            None,
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_none,
            &mut rows,
        )
        .await?;
        bench_index(
            "rig-core InMemory (BF)",
            mem_idx,
            "1%",
            Some(rig_core::vector_store::request::Filter::eq("g", json!(0))),
            Some(MOD_BUCKET),
            &cli.conc,
            n_q,
            cli.k,
            &docs_flat,
            dim,
            &queries,
            &kth_1pct,
            &mut rows,
        )
        .await?;
    }

    if let Some(ref out_path) = cli.out {
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let report = BenchReport {
            cores: cli.cores,
            n_docs,
            dim,
            n_queries: n_q,
            k: cli.k,
            build_s,
            build_threads,
            rows,
        };
        let body = serde_json::to_string_pretty(&report).map_err(|e| format!("json: {e}"))?;
        std::fs::write(out_path, body).map_err(|e| format!("write {}: {e}", out_path.display()))?;
        println!("[saved] {}", out_path.display());
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let cli = parse_cli()?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(cli.cores)
        .enable_all()
        .build()
        .map_err(|e| format!("tokio rt: {e}"))?;
    rt.block_on(run(cli))
}
