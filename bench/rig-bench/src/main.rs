//! Tokio-connected Rig `VectorStoreIndex::top_n_ids` benchmark across competitor backends:
//!   - `rig-ultrafine`: mmap-backed `VerifiedStore` with Tokio batch coalescer (`UltrafineVectorStore`)
//!   - `rig-lancedb`: LanceDB `Flat` and `IVF_HNSW_SQ` with BTree scalar index on `g` (`LanceDbVectorIndex`)
//!   - `rig-qdrant`: native Qdrant gRPC `HNSW+INT8 (rescore=3x)` and `exact=True (FP32)` with integer index on `g` (`QdrantVectorStore`)
//!   - `rig-core`: `InMemoryVectorIndex` (`BruteForce`, skipped for `N > 100_000` to bound RAM)
//!
//! `rig-sqlite` is intentionally omitted: `sqlite-vec` was already measured at 67-129 ms/query at
//! 100k x 768d in the 2026-12-15 runs and `rig-sqlite` serializes calls over a single
//! `tokio_rusqlite` connection thread.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read};
#[cfg(feature = "competitors")]
use std::net::TcpListener;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
#[cfg(feature = "competitors")]
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(feature = "competitors")]
use arrow_array::{ArrayRef, FixedSizeListArray, Int64Array, RecordBatch, StringArray, types::Float32Type};
#[cfg(feature = "competitors")]
use arrow_schema::{DataType, Field, Schema};
use fastrand::Rng;
use futures::stream;
#[cfg(feature = "competitors")]
use lancedb::DistanceType;
#[cfg(feature = "competitors")]
use lancedb::index::Index;
#[cfg(feature = "competitors")]
use lancedb::index::scalar::BTreeIndexBuilder;
#[cfg(feature = "competitors")]
use lancedb::index::vector::IvfHnswSqIndexBuilder;
#[cfg(feature = "competitors")]
use qdrant_client::qdrant::{
    CollectionStatus, CreateCollectionBuilder, CreateFieldIndexCollectionBuilder, Distance,
    FieldType, HnswConfigDiffBuilder, PointStruct, QuantizationSearchParamsBuilder,
    QuantizationType, QueryPointsBuilder, ScalarQuantizationBuilder, SearchParamsBuilder,
    UpsertPointsBuilder, VectorParamsBuilder,
};
#[cfg(feature = "competitors")]
use qdrant_client::{Payload, Qdrant};
use rig_core::driver::{DynModel, Exchange, Local, Model, Opened, Opening, Step, Transport};
use rig_core::embeddings::{Embedding, EmbeddingResponse};
use rig_core::error::ProviderError;
use rig_core::operation::Embedding as EmbeddingOp;
use rig_core::vector_store::in_memory_store::{InMemoryVectorIndex, InMemoryVectorStore};
use rig_core::vector_store::request::{SearchFilter, VectorSearchRequest};
use rig_core::vector_store::{IndexStrategy, VectorStoreIndex};
use rig_core::wire::Capabilities;
#[cfg(feature = "competitors")]
use rig_lancedb::{LanceDbVectorIndex, SearchParams as LanceSearchParams, SearchType};
#[cfg(feature = "competitors")]
use rig_qdrant::QdrantVectorStore;
use rig_ultrafine::UltrafineVectorStore;
use serde::Serialize;
use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{Durability, FieldIndexType, ThreadBudget};
use ultrafine_vec::{Metric, UpsertRecord, VerifiedStore, payload};
use zip::ZipArchive;

const MOD_BUCKET: usize = 100;
const SCHEDULE_LEN: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum FilterKind {
    None,
    Pct10,
    Pct1,
}

impl FilterKind {
    fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Pct10 => "10%",
            Self::Pct1 => "1%",
        }
    }

    fn num_tenants(self) -> usize {
        match self {
            Self::None => 1,
            Self::Pct10 => 10,
            Self::Pct1 => MOD_BUCKET,
        }
    }

    fn matches(self, doc_idx: usize, tenant: usize) -> bool {
        match self {
            Self::None => true,
            Self::Pct10 => {
                let b = doc_idx % MOD_BUCKET;
                b >= tenant * 10 && b < (tenant + 1) * 10
            }
            Self::Pct1 => doc_idx % MOD_BUCKET == tenant,
        }
    }

    fn capacity_hint(self, n_docs: usize) -> usize {
        match self {
            Self::None => n_docs,
            Self::Pct10 => n_docs / 10 + 10,
            Self::Pct1 => n_docs / MOD_BUCKET + 1,
        }
    }

    fn build_filter<F>(self, tenant: usize) -> Option<F>
    where
        F: SearchFilter<Value = serde_json::Value>,
    {
        match self {
            Self::None => None,
            Self::Pct10 => Some(F::and(
                F::gt("g", json!((tenant * 10) as i64 - 1)),
                F::lt("g", json!(((tenant + 1) * 10) as i64)),
            )),
            Self::Pct1 => Some(F::eq("g", json!(tenant as i64))),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TenantMode {
    Burst,
    Random,
    Fixed,
}

impl TenantMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Burst => "burst",
            Self::Random => "random",
            Self::Fixed => "fixed",
        }
    }
}

fn build_tenant_schedule(kind: FilterKind, mode: TenantMode) -> Vec<usize> {
    let n_t = kind.num_tenants();
    if n_t <= 1 || mode == TenantMode::Fixed {
        return vec![0; SCHEDULE_LEN];
    }
    let mut rng = Rng::with_seed(0x7e4a_4701 ^ (n_t as u64));
    match mode {
        TenantMode::Fixed => vec![0; SCHEDULE_LEN],
        TenantMode::Random => (0..SCHEDULE_LEN).map(|_| rng.usize(0..n_t)).collect(),
        TenantMode::Burst => {
            let mut out = Vec::with_capacity(SCHEDULE_LEN + 8);
            while out.len() < SCHEDULE_LEN {
                let t = rng.usize(0..n_t);
                let burst_len = rng.usize(5..=8);
                for _ in 0..burst_len {
                    out.push(t);
                }
            }
            out.truncate(SCHEDULE_LEN);
            out
        }
    }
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
    conc_explicit: bool,
    max_throughput: bool,
    stress_ramp: bool,
    rates: Vec<f64>,
    step_secs: f64,
    slo_ms: f64,
    timeout_ms: f64,
    max_inflight: usize,
    poisson: bool,
    engines: Option<HashSet<String>>,
    filters: Vec<String>,
    tenant_mode: TenantMode,
    k: usize,
    qdrant_url: Option<String>,
    qdrant_bin: Option<PathBuf>,
    out: Option<PathBuf>,
}

impl Cli {
    fn engine_enabled(&self, key: &str) -> bool {
        self.engines.as_ref().is_none_or(|s| s.contains(key))
    }

    fn filter_enabled(&self, label: &str) -> bool {
        self.filters.iter().any(|f| f == label)
    }

    fn max_throughput_conc(&self) -> Vec<usize> {
        if self.conc_explicit {
            self.conc.clone()
        } else {
            vec![1, 2, 4, 8, 16, 32, 64]
        }
    }
}

fn default_stress_rates() -> Vec<f64> {
    vec![
        10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, 12800.0, 25600.0,
    ]
}

fn parse_cores(raw: &str) -> Result<usize, String> {
    if raw.eq_ignore_ascii_case("max") || raw == "0" {
        Ok(std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4))
    } else {
        raw.parse::<usize>()
            .map(|n| n.max(1))
            .map_err(|e| format!("--cores: {e}"))
    }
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
    let mut conc_explicit = false;
    let mut max_throughput = false;
    let mut stress_ramp = false;
    let mut rates = default_stress_rates();
    let mut step_secs = 3.0f64;
    let mut slo_ms = 250.0f64;
    let mut timeout_ms = 2000.0f64;
    let mut max_inflight = 512usize;
    let mut poisson = false;
    let mut engines: Option<HashSet<String>> = None;
    let mut filters: Vec<String> = vec!["none".into(), "10%".into(), "1%".into()];
    let mut tenant_mode = TenantMode::Burst;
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
            "--cores" => cores = parse_cores(&next(&mut i)?)?,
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
                conc_explicit = true;
            }
            "--max-throughput" => max_throughput = true,
            "--stress-ramp" => stress_ramp = true,
            "--rates" => {
                let parsed: Vec<f64> = next(&mut i)?
                    .split(',')
                    .map(|s| s.trim().parse::<f64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("--rates: {e}"))?;
                if parsed.is_empty() || parsed.iter().any(|&r| !r.is_finite() || r <= 0.0) {
                    return Err("--rates values must be positive finite numbers".into());
                }
                rates = parsed;
            }
            "--step-secs" => {
                let v: f64 = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("--step-secs: {e}"))?;
                if !v.is_finite() {
                    return Err("--step-secs must be finite".into());
                }
                step_secs = v.max(0.5);
            }
            "--slo-ms" => {
                let v: f64 = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("--slo-ms: {e}"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--slo-ms must be positive".into());
                }
                slo_ms = v;
            }
            "--timeout-ms" => {
                let v: f64 = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("--timeout-ms: {e}"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--timeout-ms must be positive".into());
                }
                timeout_ms = v;
            }
            "--max-inflight" => {
                max_inflight = next(&mut i)?
                    .parse::<usize>()
                    .map_err(|e| format!("--max-inflight: {e}"))?
                    .max(1);
            }
            "--poisson" => poisson = true,
            "--engines" => {
                let valid = ["ultrafine", "lancedb", "qdrant", "inmemory"];
                let mut set = HashSet::new();
                for tok in next(&mut i)?.split(',') {
                    let t = tok.trim().to_ascii_lowercase();
                    if t.is_empty() {
                        continue;
                    }
                    if !valid.contains(&t.as_str()) {
                        return Err(format!(
                            "unknown engine '{t}' in --engines (expected subset of ultrafine,lancedb,qdrant,inmemory)"
                        ));
                    }
                    if cfg!(not(feature = "competitors")) && (t == "lancedb" || t == "qdrant") {
                        return Err(format!("engine '{t}' needs the `competitors` feature"));
                    }
                    set.insert(t);
                }
                if set.is_empty() {
                    return Err("--engines cannot be empty".into());
                }
                engines = Some(set);
            }
            "--filters" => {
                let valid = ["none", "10%", "1%"];
                let mut list = Vec::new();
                for tok in next(&mut i)?.split(',') {
                    let t = tok.trim().to_ascii_lowercase();
                    if t.is_empty() {
                        continue;
                    }
                    if !valid.contains(&t.as_str()) {
                        return Err(format!(
                            "unknown filter '{t}' in --filters (expected subset of none,10%,1%)"
                        ));
                    }
                    if !list.contains(&t) {
                        list.push(t);
                    }
                }
                if list.is_empty() {
                    return Err("--filters cannot be empty".into());
                }
                filters = list;
            }
            "--tenant-mode" => {
                let raw = next(&mut i)?.trim().to_ascii_lowercase();
                tenant_mode = match raw.as_str() {
                    "burst" => TenantMode::Burst,
                    "random" => TenantMode::Random,
                    "fixed" => TenantMode::Fixed,
                    _ => {
                        return Err(format!(
                            "unknown --tenant-mode '{raw}' (expected burst, random, or fixed)"
                        ));
                    }
                };
            }
            "--k" => k = next(&mut i)?.parse().map_err(|e| format!("--k: {e}"))?,
            "--qdrant-url" => qdrant_url = Some(next(&mut i)?),
            "--qdrant-bin" => qdrant_bin = Some(PathBuf::from(next(&mut i)?)),
            "--out" => out = Some(PathBuf::from(next(&mut i)?)),
            "-h" | "--help" => {
                return Err(
                    "Usage: bench_rig_competitors [--npz PATH | --synthetic N] [--store DIR] [--cache-dir DIR] [--cores N|max] [--queries N] [--conc 1,8] [--max-throughput] [--stress-ramp] [--rates R1,R2,...] [--step-secs S] [--slo-ms MS] [--timeout-ms MS] [--max-inflight N] [--poisson] [--engines LIST] [--filters none,10%,1%] [--tenant-mode burst|random|fixed] [--k N] [--qdrant-url URL | --qdrant-bin PATH] [--out FILE.json]".into(),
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
        conc_explicit,
        max_throughput,
        stress_ramp,
        rates,
        step_secs,
        slo_ms,
        timeout_ms,
        max_inflight,
        poisson,
        engines,
        filters,
        tenant_mode,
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

fn topk_f64_scores(
    docs_flat: &[f32],
    n_docs: usize,
    dim: usize,
    query: &[f64],
    k: usize,
    kind: FilterKind,
    tenant: usize,
) -> Vec<f64> {
    let mut scores = Vec::with_capacity(kind.capacity_hint(n_docs));
    for i in 0..n_docs {
        if !kind.matches(i, tenant) {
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
    scores.truncate(k);
    scores
}

fn tie_safe_exset(
    docs_flat: &[f32],
    n_docs: usize,
    dim: usize,
    query: &[f64],
    gt_scores: &[f64],
    kind: FilterKind,
    tenant: usize,
    pred_ids: &[String],
) -> bool {
    let k = gt_scores.len();
    let mut seen = HashSet::with_capacity(k);
    if pred_ids.len() != k {
        return false;
    }
    let mut pred_scores = Vec::with_capacity(k);
    for id_s in pred_ids {
        let Ok(row_idx) = id_s.parse::<usize>() else {
            return false;
        };
        if row_idx >= n_docs || !seen.insert(row_idx) {
            return false;
        }
        if !kind.matches(row_idx, tenant) {
            return false;
        }
        let row = &docs_flat[row_idx * dim..(row_idx + 1) * dim];
        let dot: f64 = row
            .iter()
            .zip(query.iter())
            .map(|(&d, &q)| (d as f64) * q)
            .sum();
        pred_scores.push(dot);
    }
    pred_scores.sort_by(|a, b| b.total_cmp(a));
    pred_scores == gt_scores
}

#[cfg(feature = "competitors")]
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

#[cfg(feature = "competitors")]
struct QdrantGuard {
    child: Child,
    _temp_dir: Option<TempDir>,
    grpc_url: String,
}

#[cfg(feature = "competitors")]
impl Drop for QdrantGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(feature = "competitors")]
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
    heartbeat_p99_ms: f64,
    heartbeat_max_ms: f64,
}

#[derive(Serialize)]
struct MaxThroughputRow {
    engine: String,
    filter: String,
    peak_qps: f64,
    peak_conc: usize,
    p50_at_peak_ms: f64,
    p99_at_peak_ms: f64,
    exset_at_peak: f64,
    heartbeat_max_at_peak_ms: f64,
    stop_reason: String,
}

#[derive(Serialize)]
struct StressStepRow {
    engine: String,
    filter: String,
    offered_qps: f64,
    achieved_qps: f64,
    offered: usize,
    completed: usize,
    dropped: usize,
    timeouts: usize,
    errors: usize,
    p50_ms: f64,
    p99_ms: f64,
    p999_ms: f64,
    max_ms: f64,
    send_lag_p99_ms: f64,
    exset: f64,
    heartbeat_max_ms: f64,
    status: String,
}

#[derive(Serialize)]
struct StressSummaryRow {
    engine: String,
    filter: String,
    max_clean_qps: f64,
    max_clean_achieved_qps: f64,
    p99_at_max_clean_ms: f64,
    first_mad_qps: Option<f64>,
    mad_reason: String,
    max_heartbeat_ms: f64,
    runtime_stalled: bool,
}

#[derive(Serialize)]
struct BenchReport {
    cores: usize,
    n_docs: usize,
    dim: usize,
    n_queries: usize,
    k: usize,
    tenant_mode: String,
    build_s: HashMap<String, f64>,
    build_threads: HashMap<String, usize>,
    rows: Vec<BenchRow>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    max_throughput: Vec<MaxThroughputRow>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    stress_ramp_steps: Vec<StressStepRow>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    stress_ramp_summary: Vec<StressSummaryRow>,
}

#[cfg(feature = "competitors")]
#[derive(Serialize, serde::Deserialize)]
struct LanceCacheMeta {
    flat_s: f64,
    ann_s: f64,
    build_threads: usize,
}

#[cfg(feature = "competitors")]
#[derive(Serialize, serde::Deserialize)]
struct QdrantCacheMeta {
    build_s: f64,
    build_threads: usize,
}

#[cfg(feature = "competitors")]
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

struct EvalData<'a> {
    n_queries: usize,
    k: usize,
    docs_flat: &'a [f32],
    dim: usize,
    queries: &'a [Vec<f64>],
}

#[derive(Default)]
struct GtCache {
    map: HashMap<(FilterKind, usize, usize), Vec<f64>>,
}

impl GtCache {
    fn get_or_compute(
        &mut self,
        eval: &EvalData<'_>,
        kind: FilterKind,
        qi: usize,
        tenant: usize,
    ) -> &[f64] {
        let key = (kind, qi, tenant);
        let n_docs = eval.docs_flat.len() / eval.dim;
        self.map.entry(key).or_insert_with(|| {
            topk_f64_scores(
                eval.docs_flat,
                n_docs,
                eval.dim,
                &eval.queries[qi],
                eval.k,
                kind,
                tenant,
            )
        })
    }
}

#[derive(Default)]
struct ReportAccum {
    rows: Vec<BenchRow>,
    max_throughput: Vec<MaxThroughputRow>,
    stress_ramp_steps: Vec<StressStepRow>,
    stress_ramp_summary: Vec<StressSummaryRow>,
    gt_cache: GtCache,
}

/// Shortest closed-loop cell: about 1,000 heartbeats when the runtime keeps up, so the p99 rests
/// on several samples.
const MIN_CELL: Duration = Duration::from_secs(2);

/// Lag of a task that sleeps 1 ms in a loop on the benchmarked runtime (time between wake-ups
/// minus 1 ms), over one cell.
#[derive(Clone, Copy, Default)]
struct Heartbeat {
    p99_ms: f64,
    max_ms: f64,
}

fn run_heartbeat() -> (Arc<AtomicBool>, tokio::task::JoinHandle<Heartbeat>) {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_hb = Arc::clone(&stop);
    let hb = tokio::spawn(async move {
        let mut lags = Vec::with_capacity(8192);
        let mut prev = Instant::now();
        while !stop_hb.load(Ordering::Relaxed) {
            tokio::time::sleep(Duration::from_millis(1)).await;
            let now = Instant::now();
            lags.push(((now - prev).as_secs_f64() * 1000.0 - 1.0).max(0.0));
            prev = now;
        }
        lags.sort_by(f64::total_cmp);
        Heartbeat {
            p99_ms: percentile(&lags, 99.0),
            max_ms: percentile(&lags, 100.0),
        }
    });
    (stop, hb)
}

fn compute_exset(
    eval: &EvalData<'_>,
    kind: FilterKind,
    per_pair: &HashMap<(usize, usize), Vec<String>>,
    gt_cache: &mut GtCache,
) -> f64 {
    if per_pair.is_empty() {
        return 0.0;
    }
    let n_docs = eval.docs_flat.len() / eval.dim;
    let mut tested = 0usize;
    let mut ok = 0usize;
    for (&(qi, tenant), ids) in per_pair {
        tested += 1;
        let gt = gt_cache.get_or_compute(eval, kind, qi, tenant);
        if tie_safe_exset(
            eval.docs_flat,
            n_docs,
            eval.dim,
            &eval.queries[qi],
            gt,
            kind,
            tenant,
            ids,
        ) {
            ok += 1;
        }
    }
    ok as f64 / tested as f64
}

async fn warmup_index<I>(
    name: &str,
    index: &I,
    filter: Option<&I::Filter>,
    k: usize,
) -> Result<(), String>
where
    I: VectorStoreIndex + Send + Sync,
    I::Filter: Clone + Send + Sync,
{
    let mut warm_req = VectorSearchRequest::builder().query("0").samples(k as u64);
    if let Some(f) = filter {
        warm_req = warm_req.filter(f.clone());
    }
    let _ = index
        .top_n_ids(warm_req.build())
        .await
        .map_err(|e| format!("{name} warmup failed: {e}"))?;
    Ok(())
}

struct InflightGuard(Arc<AtomicUsize>);

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Default)]
struct StepOutcomes {
    lats_ms: Vec<f64>,
    completed: usize,
    dropped: usize,
    timeouts: usize,
    errors: usize,
    per_pair: HashMap<(usize, usize), Vec<String>>,
}

async fn bench_index<I>(
    name: &str,
    index: Arc<I>,
    kind: FilterKind,
    filters: &Arc<Vec<Option<I::Filter>>>,
    schedule: &Arc<Vec<usize>>,
    conc_list: &[usize],
    eval: &EvalData<'_>,
    accum: &mut ReportAccum,
) -> Result<(), String>
where
    I: VectorStoreIndex + Send + Sync + 'static,
    I::Filter: Clone + Send + Sync + 'static,
{
    let q_count = eval.n_queries.min(eval.queries.len());
    let filter_label = kind.label();
    for &conc in conc_list {
        let (stop, hb) = run_heartbeat();

        let min_calls = q_count.max(conc * 8);
        let seq = Arc::new(AtomicUsize::new(0));
        let t_all = Instant::now();
        let deadline = t_all + MIN_CELL;
        let mut set = tokio::task::JoinSet::new();
        for _ in 0..conc {
            let idx = Arc::clone(&index);
            let flts = Arc::clone(filters);
            let sched = Arc::clone(schedule);
            let seq_ref = Arc::clone(&seq);
            let task_name = name.to_string();
            let k = eval.k;
            set.spawn(async move {
                let mut local = Vec::new();
                loop {
                    let s = seq_ref.fetch_add(1, Ordering::Relaxed);
                    if s >= min_calls && Instant::now() >= deadline {
                        break;
                    }
                    let qi = s % q_count;
                    let tenant = sched[s % sched.len()];
                    let mut req = VectorSearchRequest::builder()
                        .query(qi.to_string())
                        .samples(k as u64);
                    if let Some(ref f) = flts[tenant] {
                        req = req.filter(f.clone());
                    }
                    let t0 = Instant::now();
                    let res = idx
                        .top_n_ids(req.build())
                        .await
                        .map_err(|e| format!("{task_name} query {qi} tenant {tenant} failed: {e}"))?;
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let ids: Vec<String> = res.into_iter().map(|r| r.id).collect();
                    local.push((s, tenant, ms, ids));
                }
                Ok::<_, String>(local)
            });
        }

        let mut lats = Vec::with_capacity(min_calls);
        let mut per_pair: HashMap<(usize, usize), Vec<String>> = HashMap::with_capacity(q_count);
        while let Some(joined) = set.join_next().await {
            let entries = joined.map_err(|e| format!("{name} task join: {e}"))??;
            for (s, tenant, ms, ids) in entries {
                lats.push(ms);
                // One pass over the queries, so every cell and engine is graded on the same pairs.
                if s < q_count {
                    per_pair.insert((s, tenant), ids);
                }
            }
        }
        let elapsed_s = t_all.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        let beat = hb.await.unwrap_or_default();

        lats.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile(&lats, 50.0);
        let p99 = percentile(&lats, 99.0);
        let qps = lats.len() as f64 / elapsed_s;
        let exset = compute_exset(eval, kind, &per_pair, &mut accum.gt_cache);

        println!(
            "  {name:<30} | {filter_label:<4} | C={conc:<2} | p50={p50:7.3} p99={p99:7.3} ms | {qps:7.0} QPS | ExSet={exset:.3} | hb_p99={:.2} hb_max={:.2} ms",
            beat.p99_ms, beat.max_ms
        );
        accum.rows.push(BenchRow {
            engine: name.to_string(),
            filter: filter_label.to_string(),
            concurrency: conc,
            queries: q_count,
            p50_ms: p50,
            p99_ms: p99,
            qps,
            exset,
            heartbeat_p99_ms: beat.p99_ms,
            heartbeat_max_ms: beat.max_ms,
        });
    }
    Ok(())
}

async fn bench_max_throughput_index<I>(
    name: &str,
    index: Arc<I>,
    kind: FilterKind,
    filters: &Arc<Vec<Option<I::Filter>>>,
    schedule: &Arc<Vec<usize>>,
    cli: &Cli,
    eval: &EvalData<'_>,
    accum: &mut ReportAccum,
) -> Result<(), String>
where
    I: VectorStoreIndex + Send + Sync + 'static,
    I::Filter: Clone + Send + Sync + 'static,
{
    let q_count = eval.n_queries.min(eval.queries.len());
    let filter_label = kind.label();
    let conc_list = cli.max_throughput_conc();
    let step_dur = Duration::from_secs_f64(cli.step_secs);

    let mut peak_qps = 0.0f64;
    let mut peak_conc = 0usize;
    let mut peak_p50 = 0.0f64;
    let mut peak_p99 = 0.0f64;
    let mut peak_exset = 0.0f64;
    let mut peak_hb = 0.0f64;
    let mut stop_reason = "completed".to_string();

    let mut has_prev = false;
    let mut prev_best_qps = 0.0f64;
    let mut stalled_steps = 0usize;

    for &conc in &conc_list {
        let (stop, hb) = run_heartbeat();
        let seq = Arc::new(AtomicUsize::new(0));
        let t_all = Instant::now();
        let deadline = t_all + step_dur;
        let mut set = tokio::task::JoinSet::new();
        for _ in 0..conc {
            let idx = Arc::clone(&index);
            let flts = Arc::clone(filters);
            let sched = Arc::clone(schedule);
            let seq_ref = Arc::clone(&seq);
            let task_name = name.to_string();
            let k = eval.k;
            set.spawn(async move {
                let mut local = Vec::new();
                while Instant::now() < deadline || local.is_empty() {
                    let s = seq_ref.fetch_add(1, Ordering::Relaxed);
                    let qi = s % q_count;
                    let tenant = sched[s % sched.len()];
                    let mut req = VectorSearchRequest::builder()
                        .query(qi.to_string())
                        .samples(k as u64);
                    if let Some(ref f) = flts[tenant] {
                        req = req.filter(f.clone());
                    }
                    let t0 = Instant::now();
                    let res = idx
                        .top_n_ids(req.build())
                        .await
                        .map_err(|e| format!("{task_name} query {qi} tenant {tenant} failed: {e}"))?;
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let ids: Vec<String> = res.into_iter().map(|r| r.id).collect();
                    local.push((qi, tenant, ms, ids));
                }
                Ok::<_, String>(local)
            });
        }

        let mut lats = Vec::new();
        let mut per_pair: HashMap<(usize, usize), Vec<String>> = HashMap::with_capacity(q_count);
        while let Some(joined) = set.join_next().await {
            let entries = joined.map_err(|e| format!("{name} task join: {e}"))??;
            for (qi, tenant, ms, ids) in entries {
                lats.push(ms);
                if per_pair.len() < q_count && !per_pair.contains_key(&(qi, tenant)) {
                    per_pair.insert((qi, tenant), ids);
                }
            }
        }
        let elapsed_s = t_all.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        let beat = hb.await.unwrap_or_default();

        lats.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile(&lats, 50.0);
        let p99 = percentile(&lats, 99.0);
        let qps = lats.len() as f64 / elapsed_s.max(1e-9);
        let exset = compute_exset(eval, kind, &per_pair, &mut accum.gt_cache);

        println!(
            "  {name:<30} | {filter_label:<4} | C={conc:<2} | p50={p50:7.3} p99={p99:7.3} ms | {qps:7.0} QPS | ExSet={exset:.3} | hb_p99={:.2} hb_max={:.2} ms",
            beat.p99_ms, beat.max_ms
        );
        accum.rows.push(BenchRow {
            engine: name.to_string(),
            filter: filter_label.to_string(),
            concurrency: conc,
            queries: q_count,
            p50_ms: p50,
            p99_ms: p99,
            qps,
            exset,
            heartbeat_p99_ms: beat.p99_ms,
            heartbeat_max_ms: beat.max_ms,
        });

        if qps > peak_qps {
            peak_qps = qps;
            peak_conc = conc;
            peak_p50 = p50;
            peak_p99 = p99;
            peak_exset = exset;
            peak_hb = beat.max_ms;
        }

        if p99 > cli.timeout_ms {
            stop_reason = "p99_cap".to_string();
            break;
        }
        if has_prev && conc >= 4 && qps <= prev_best_qps * 1.05 {
            stalled_steps += 1;
        } else {
            stalled_steps = 0;
        }
        prev_best_qps = prev_best_qps.max(qps);
        has_prev = true;
        if stalled_steps >= 2 {
            stop_reason = "plateau".to_string();
            break;
        }
    }

    println!(
        "  => PEAK {name} ({filter_label}): {peak_qps:.0} QPS @ C={peak_conc} (p50={peak_p50:.2} p99={peak_p99:.2} ms, ExSet={peak_exset:.3}, hb={peak_hb:.2} ms, stop={stop_reason})"
    );
    accum.max_throughput.push(MaxThroughputRow {
        engine: name.to_string(),
        filter: filter_label.to_string(),
        peak_qps,
        peak_conc,
        p50_at_peak_ms: peak_p50,
        p99_at_peak_ms: peak_p99,
        exset_at_peak: peak_exset,
        heartbeat_max_at_peak_ms: peak_hb,
        stop_reason,
    });
    Ok(())
}

async fn bench_stress_ramp_index<I>(
    name: &str,
    index: Arc<I>,
    kind: FilterKind,
    filters: &Arc<Vec<Option<I::Filter>>>,
    schedule: &Arc<Vec<usize>>,
    cli: &Cli,
    eval: &EvalData<'_>,
    accum: &mut ReportAccum,
) -> Result<(), String>
where
    I: VectorStoreIndex + Send + Sync + 'static,
    I::Filter: Clone + Send + Sync + 'static,
{
    let q_count = eval.n_queries.min(eval.queries.len());
    let filter_label = kind.label();
    let timeout_dur = Duration::from_secs_f64(cli.timeout_ms / 1000.0);
    let max_inflight = cli.max_inflight;
    let step_secs = cli.step_secs;
    let poisson = cli.poisson;
    let k = eval.k;

    let mut max_clean_qps = 0.0f64;
    let mut max_clean_achieved_qps = 0.0f64;
    let mut p99_at_max_clean_ms = 0.0f64;
    let mut first_mad_qps: Option<f64> = None;
    let mut mad_reason = "none".to_string();
    let mut max_heartbeat_ms = 0.0f64;

    for &rate in &cli.rates {
        let (stop_hb, hb) = run_heartbeat();
        let inflight = Arc::new(AtomicUsize::new(0));
        let outcomes = Arc::new(Mutex::new(StepOutcomes {
            per_pair: HashMap::with_capacity(q_count),
            ..StepOutcomes::default()
        }));
        let rt_handle = tokio::runtime::Handle::current();

        let pacer_idx = Arc::clone(&index);
        let pacer_flts = Arc::clone(filters);
        let pacer_sched = Arc::clone(schedule);
        let pacer_inflight = Arc::clone(&inflight);
        let pacer_outcomes = Arc::clone(&outcomes);

        let t_start = Instant::now();
        let pacer = std::thread::spawn(move || {
            let mut rng = Rng::with_seed(0x57ce_5501);
            let mut offered = 0usize;
            let mut send_lags = Vec::new();
            let mut i = 0usize;
            let mut due_offset_s = 0.0f64;
            loop {
                if poisson {
                    if i > 0 {
                        let u = rng.f64().min(1.0 - 1e-12);
                        due_offset_s += -(1.0 - u).ln() / rate;
                    }
                } else {
                    due_offset_s = (i as f64) / rate;
                }
                if due_offset_s >= step_secs {
                    break;
                }
                let t_due = t_start + Duration::from_secs_f64(due_offset_s);
                while let Some(rem) = t_due.checked_duration_since(Instant::now()) {
                    if rem > Duration::from_millis(8) {
                        std::thread::sleep(rem - Duration::from_millis(6));
                    } else if rem > Duration::from_micros(250) {
                        std::thread::yield_now();
                    } else {
                        std::hint::spin_loop();
                    }
                }
                let send_lag_ms = Instant::now()
                    .saturating_duration_since(t_due)
                    .as_secs_f64()
                    * 1000.0;
                send_lags.push(send_lag_ms);
                let qi = i % q_count;
                let tenant = pacer_sched[i % pacer_sched.len()];
                i += 1;
                offered += 1;

                let mut cur = pacer_inflight.load(Ordering::Acquire);
                let acquired = loop {
                    if cur >= max_inflight {
                        break false;
                    }
                    match pacer_inflight.compare_exchange_weak(
                        cur,
                        cur + 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break true,
                        Err(actual) => cur = actual,
                    }
                };
                if !acquired {
                    let mut g = pacer_outcomes.lock().unwrap_or_else(|e| e.into_inner());
                    g.dropped += 1;
                    continue;
                }

                let guard = InflightGuard(Arc::clone(&pacer_inflight));
                let idx = Arc::clone(&pacer_idx);
                let flt = pacer_flts[tenant].clone();
                let out = Arc::clone(&pacer_outcomes);
                rt_handle.spawn(async move {
                    let _guard = guard;
                    let elapsed_since_due = t_due.elapsed();
                    if elapsed_since_due >= timeout_dur {
                        let mut g = out.lock().unwrap_or_else(|e| e.into_inner());
                        g.timeouts += 1;
                        return;
                    }
                    let remaining = timeout_dur.saturating_sub(elapsed_since_due);
                    let mut req = VectorSearchRequest::builder()
                        .query(qi.to_string())
                        .samples(k as u64);
                    if let Some(ref f) = flt {
                        req = req.filter(f.clone());
                    }
                    match tokio::time::timeout(remaining, idx.top_n_ids(req.build())).await {
                        Ok(Ok(res)) => {
                            let lat_ms = t_due.elapsed().as_secs_f64() * 1000.0;
                            let ids: Vec<String> = res.into_iter().map(|r| r.id).collect();
                            let mut g = out.lock().unwrap_or_else(|e| e.into_inner());
                            g.lats_ms.push(lat_ms);
                            g.completed += 1;
                            if g.per_pair.len() < q_count && !g.per_pair.contains_key(&(qi, tenant)) {
                                g.per_pair.insert((qi, tenant), ids);
                            }
                        }
                        Ok(Err(_)) => {
                            let mut g = out.lock().unwrap_or_else(|e| e.into_inner());
                            g.errors += 1;
                        }
                        Err(_) => {
                            let mut g = out.lock().unwrap_or_else(|e| e.into_inner());
                            g.timeouts += 1;
                        }
                    }
                });
            }
            (offered, send_lags)
        });

        let (offered, mut send_lags) = tokio::task::spawn_blocking(move || pacer.join())
            .await
            .map_err(|e| format!("{name} pacer join task: {e}"))?
            .map_err(|_| format!("{name} pacer thread panicked"))?;

        let drain_deadline = Instant::now() + timeout_dur + Duration::from_secs(2);
        while inflight.load(Ordering::Acquire) > 0 && Instant::now() < drain_deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let window_s = t_start.elapsed().as_secs_f64();
        stop_hb.store(true, Ordering::Relaxed);
        let hb_max = hb.await.unwrap_or_default().max_ms;
        if hb_max > max_heartbeat_ms {
            max_heartbeat_ms = hb_max;
        }

        let (mut lats, completed, dropped, timeouts, errors, per_pair) = {
            let g = outcomes.lock().unwrap_or_else(|e| e.into_inner());
            (
                g.lats_ms.clone(),
                g.completed,
                g.dropped,
                g.timeouts,
                g.errors,
                g.per_pair.clone(),
            )
        };

        lats.sort_by(|a, b| a.total_cmp(b));
        send_lags.sort_by(|a, b| a.total_cmp(b));
        let achieved_qps = completed as f64 / window_s.max(1e-9);
        let p50 = percentile(&lats, 50.0);
        let p99 = percentile(&lats, 99.0);
        let p999 = percentile(&lats, 99.9);
        let max_ms = lats.last().copied().unwrap_or(0.0);
        let send_lag_p99_ms = percentile(&send_lags, 99.0);
        let exset = compute_exset(eval, kind, &per_pair, &mut accum.gt_cache);

        let fail_frac = (dropped + timeouts + errors) as f64 / offered.max(1) as f64;
        let status = if fail_frac > 0.01 {
            "timeouts_or_drops"
        } else if completed == 0 || p99 > cli.slo_ms {
            "slo_breach"
        } else if offered >= 10 && achieved_qps < 0.90 * rate {
            "queue_diverged"
        } else {
            "ok"
        };

        let drop_pct = (dropped as f64 / offered.max(1) as f64) * 100.0;
        let to_pct = (timeouts as f64 / offered.max(1) as f64) * 100.0;
        let late_tag = if send_lag_p99_ms > 0.5 {
            " [sender_late]"
        } else {
            ""
        };
        println!(
            "  {name:<30} | {filter_label:<4} | R={rate:7.0} ach={achieved_qps:7.0} | p50={p50:6.2} p99={p99:7.2} p999={p999:7.2} ms | drop={drop_pct:4.1}% to={to_pct:4.1}% | hb={hb_max:6.2} send_p99={send_lag_p99_ms:5.2} | ExSet={exset:.3} | {status}{late_tag}"
        );

        accum.stress_ramp_steps.push(StressStepRow {
            engine: name.to_string(),
            filter: filter_label.to_string(),
            offered_qps: rate,
            achieved_qps,
            offered,
            completed,
            dropped,
            timeouts,
            errors,
            p50_ms: p50,
            p99_ms: p99,
            p999_ms: p999,
            max_ms,
            send_lag_p99_ms,
            exset,
            heartbeat_max_ms: hb_max,
            status: status.to_string(),
        });

        if status == "ok" {
            max_clean_qps = rate;
            max_clean_achieved_qps = achieved_qps;
            p99_at_max_clean_ms = p99;
        } else {
            first_mad_qps = Some(rate);
            mad_reason = status.to_string();
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let runtime_stalled = max_heartbeat_ms > 50.0;
    println!(
        "  => STRESS {name} ({filter_label}): clean<={max_clean_qps:.0} QPS (ach={max_clean_achieved_qps:.0}, p99={p99_at_max_clean_ms:.2} ms) | first_mad={first_mad_qps:?} ({mad_reason}) | hb_max={max_heartbeat_ms:.2} ms stalled={runtime_stalled}"
    );
    accum.stress_ramp_summary.push(StressSummaryRow {
        engine: name.to_string(),
        filter: filter_label.to_string(),
        max_clean_qps,
        max_clean_achieved_qps,
        p99_at_max_clean_ms,
        first_mad_qps,
        mad_reason,
        max_heartbeat_ms,
        runtime_stalled,
    });
    Ok(())
}

async fn run_all_filters_for_index<I>(
    name: &str,
    index: Arc<I>,
    cli: &Cli,
    eval: &EvalData<'_>,
    accum: &mut ReportAccum,
) -> Result<(), String>
where
    I: VectorStoreIndex + Send + Sync + 'static,
    I::Filter: SearchFilter<Value = serde_json::Value> + Clone + Send + Sync + 'static,
{
    for kind in [FilterKind::None, FilterKind::Pct10, FilterKind::Pct1] {
        if !cli.filter_enabled(kind.label()) {
            continue;
        }
        let filters: Arc<Vec<Option<I::Filter>>> = Arc::new(
            (0..kind.num_tenants())
                .map(|t| kind.build_filter(t))
                .collect(),
        );
        let schedule = Arc::new(build_tenant_schedule(kind, cli.tenant_mode));
        warmup_index(name, &*index, filters[0].as_ref(), eval.k).await?;

        if !cli.max_throughput && !cli.stress_ramp {
            bench_index(
                name,
                Arc::clone(&index),
                kind,
                &filters,
                &schedule,
                &cli.conc,
                eval,
                accum,
            )
            .await?;
            continue;
        }
        if cli.max_throughput {
            bench_max_throughput_index(
                name,
                Arc::clone(&index),
                kind,
                &filters,
                &schedule,
                cli,
                eval,
                accum,
            )
            .await?;
        }
        if cli.stress_ramp {
            bench_stress_ramp_index(
                name,
                Arc::clone(&index),
                kind,
                &filters,
                &schedule,
                cli,
                eval,
                accum,
            )
            .await?;
        }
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
        "== rig_competitors: N={n_docs} dim={dim} queries={n_q} k={} cores={} conc={:?} filters={:?} tenants={} max_tp={} stress={}",
        cli.k, cli.cores, cli.conc, cli.filters, cli.tenant_mode.as_str(), cli.max_throughput, cli.stress_ramp
    );

    let eval = EvalData {
        n_queries: n_q,
        k: cli.k,
        docs_flat: &docs_flat,
        dim,
        queries: &queries,
    };

    let mut build_s = HashMap::new();
    let mut build_threads = HashMap::new();
    let mut accum = ReportAccum::default();
    let work_dir = TempDir::new().map_err(|e| format!("tempdir: {e}"))?;

    // --- 1. rig-ultrafine (mmap VerifiedStore + Tokio coalescer) ---
    if cli.engine_enabled("ultrafine") {
        let t0 = Instant::now();
        let store = VerifiedStore::in_memory(Some(dim), Metric::Cosine)
            .map_err(|e| format!("uf create: {e}"))?;
        store
            .create_payload_index("g", FieldIndexType::Integer)
            .map_err(|e| format!("uf idx: {e}"))?;
        for start in (0..n_docs).step_by(25_000) {
            let end = (start + 25_000).min(n_docs);
            let recs: Vec<UpsertRecord> = (start..end)
                .map(|i| {
                    UpsertRecord::new(docs_flat[i * dim..(i + 1) * dim].to_vec())
                        .with_id(i as u64)
                        .with_payload(payload!({ "g": (i % MOD_BUCKET) as i64 }))
                })
                .collect();
            store.upsert(recs).map_err(|e| format!("uf upsert: {e}"))?;
        }
        let uf_path = work_dir.path().join("uf_store");
        store.save(&uf_path).map_err(|e| format!("uf save: {e}"))?;
        drop(store);
        let budget = ThreadBudget::new(NonZeroUsize::new(cli.cores))
            .map_err(|e| format!("uf budget: {e}"))?;
        let mmap_store = VerifiedStore::options()
            .durability(Durability::Manual)
            .threads(budget)
            .load(&uf_path)
            .map_err(|e| format!("uf load: {e}"))?;
        build_s.insert("rig-ultrafine".to_string(), t0.elapsed().as_secs_f64());
        build_threads.insert("rig-ultrafine".to_string(), cli.cores);

        let uf_idx = Arc::new(UltrafineVectorStore::new(Arc::new(mmap_store), model.clone()));
        run_all_filters_for_index("rig-ultrafine (mmap, coal)", uf_idx, &cli, &eval, &mut accum)
            .await?;
    }

    // --- 2. rig-lancedb (Flat + IVF_HNSW_SQ, scalar BTree index on g) ---
    #[cfg(feature = "competitors")]
    if cli.engine_enabled("lancedb") {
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
        run_all_filters_for_index("rig-lancedb Flat", lance_flat, &cli, &eval, &mut accum).await?;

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
        run_all_filters_for_index("rig-lancedb IVF_HNSW_SQ", lance_ann, &cli, &eval, &mut accum)
            .await?;
    }

    // --- 3. rig-qdrant (HNSW+INT8 3x and exact=True FP32 over gRPC) ---
    #[cfg(feature = "competitors")]
    let mut _qdrant_guard = None;
    #[cfg(feature = "competitors")]
    let q_storage = cli.cache_dir.as_ref().map(|d| d.join("qdrant"));
    #[cfg(feature = "competitors")]
    let qdrant_url = if !cli.engine_enabled("qdrant") {
        None
    } else if let Some(ref u) = cli.qdrant_url {
        Some(u.clone())
    } else if let Some(ref bin) = cli.qdrant_bin {
        let g = spawn_qdrant(bin, cli.cores, q_storage.as_deref()).await?;
        let u = g.grpc_url.clone();
        _qdrant_guard = Some(g);
        Some(u)
    } else {
        None
    };

    #[cfg(feature = "competitors")]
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
        run_all_filters_for_index("rig-qdrant HNSW+INT8 (3x)", qd_hnsw, &cli, &eval, &mut accum)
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
        run_all_filters_for_index("rig-qdrant exact (FP32)", qd_exact, &cli, &eval, &mut accum)
            .await?;
    }

    // --- 4. rig-core InMemoryVectorStore (BruteForce, N <= 100_000) ---
    if n_docs <= 100_000 && cli.engine_enabled("inmemory") {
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
        run_all_filters_for_index("rig-core InMemory (BF)", mem_idx, &cli, &eval, &mut accum)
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
            tenant_mode: cli.tenant_mode.as_str().to_string(),
            build_s,
            build_threads,
            rows: accum.rows,
            max_throughput: accum.max_throughput,
            stress_ramp_steps: accum.stress_ramp_steps,
            stress_ramp_summary: accum.stress_ramp_summary,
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
