//! Unified mutable `VerifiedStore` and `StoreManager` (`F3`–`F9`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::engine::{
    certify_topk_scores, padded_dim_for, validate_finite_f32, validate_finite_f64,
    SearchCertificate, VerifiedIndex, S_REF,
};
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::simd::SimdTier;
use crate::wal::{
    cleanup_legacy_root_files, cleanup_orphaned_files, gen_dir_name, read_manifest, replay_wal,
    sync_dir, wal_file_name, write_manifest_atomic, DirLock, Manifest, StoreConfig, WalOp,
    WalVector, WalWriter, MANIFEST_FORMAT_VERSION,
};

static STATE_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Distance/similarity metric supported by `VerifiedStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    Cosine,
    Dot,
    L2,
}

impl Metric {
    /// Parse a metric name (case-insensitive: `"cosine"`, `"dot"`/`"ip"`/`"inner_product"`, `"l2"`/`"euclidean"`).
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cosine" => Ok(Metric::Cosine),
            "dot" | "ip" | "inner_product" => Ok(Metric::Dot),
            "l2" | "euclidean" => Ok(Metric::L2),
            other => Err(UltrafineError::InvalidParameter(format!(
                "unsupported metric '{other}' (expected cosine, dot, or l2)"
            ))),
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Metric::Cosine => "cosine",
            Metric::Dot => "dot",
            Metric::L2 => "l2",
        }
    }
}

/// Input record for `VerifiedStore::upsert` (`f32`).
#[derive(Debug, Clone)]
pub struct UpsertRecord {
    pub id: Option<String>,
    pub doc_id: Option<String>,
    pub vector: Vec<f32>,
    pub payload: Value,
}

/// Input record for `VerifiedStore::upsert_f64` (`f64`).
#[derive(Debug, Clone)]
pub struct UpsertRecordF64 {
    pub id: Option<String>,
    pub doc_id: Option<String>,
    pub vector: Vec<f64>,
    pub payload: Value,
}

/// Stored metadata record returned by `get` / `list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredRecord {
    pub id: String,
    pub doc_id: Option<String>,
    pub payload: Value,
}

/// Search options for `VerifiedStore::search*`.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub k: usize,
    pub filter: Option<FilterExpr>,
    pub allowed_ids: Option<Vec<String>>,
    pub allowed_doc_ids: Option<Vec<String>>,
    pub score_threshold: Option<f64>,
    pub threshold_on_raw: bool,
    pub dedup_by_doc_id: bool,
    pub ordered: bool,
    pub parallel: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            k: 10,
            filter: None,
            allowed_ids: None,
            allowed_doc_ids: None,
            score_threshold: None,
            threshold_on_raw: false,
            dedup_by_doc_id: false,
            ordered: true,
            parallel: true,
        }
    }
}

/// Single ranked hit returned by `VerifiedStore::search*`.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreSearchHit {
    pub id: String,
    pub doc_id: Option<String>,
    /// Canonical higher-is-better score (`[0, 1]` for Cosine and L2; raw inner product for Dot).
    pub score: f64,
    /// Raw metric value (`cosine` in `[-1, 1]`, `dot` inner product, or `l2` Euclidean distance `>= 0`).
    pub raw_score: f64,
    pub payload: Value,
}

/// Search response from `VerifiedStore`.
#[derive(Debug, Clone)]
pub struct StoreSearchResult {
    pub hits: Vec<StoreSearchHit>,
    pub cert: SearchCertificate,
}

/// Summary information for a collection (`col_info`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectionInfo {
    pub name: String,
    pub count: usize,
    pub dim: Option<usize>,
    pub metric: Metric,
    pub tombstones: usize,
    pub is_mmap: bool,
}

#[derive(Serialize)]
struct PersistedStoreStateRef<'a> {
    name: &'a str,
    metric: Metric,
    dim: Option<usize>,
    slot_to_id: &'a [Option<String>],
    slot_to_doc_id: &'a [Option<String>],
    payloads: &'a [Value],
    doc_norms: &'a [f64],
    tombstones: &'a [bool],
}

#[derive(Deserialize)]
struct PersistedStoreState {
    name: String,
    metric: Metric,
    dim: Option<usize>,
    slot_to_id: Vec<Option<String>>,
    slot_to_doc_id: Vec<Option<String>>,
    payloads: Vec<Value>,
    doc_norms: Vec<f64>,
    tombstones: Vec<bool>,
}

struct StoreInner {
    name: String,
    metric: Metric,
    dim: Option<usize>,
    index: Option<VerifiedIndex>,
    slot_to_id: Vec<Option<String>>,
    slot_to_doc_id: Vec<Option<String>>,
    id_to_slot: HashMap<String, usize>,
    doc_id_to_slots: HashMap<String, Vec<usize>>,
    payloads: Vec<Value>,
    doc_norms: Vec<f64>,
    tombstones: Vec<bool>,
    live_count: usize,
    persist_dir: Option<PathBuf>,
    auto_persist: bool,
    use_mmap: bool,
    config: StoreConfig,
    gen_id: u64,
    last_seq: u64,
    wal: Option<WalWriter>,
    dir_lock: Option<DirLock>,
}

/// Thread-safe (`Send + Sync`) mutable vector store over `VerifiedIndex`.
pub struct VerifiedStore {
    inner: RwLock<StoreInner>,
}

fn prepare_unit_f32_padded(v: &[f32], padded_dim: usize) -> Result<(Vec<i16>, f64)> {
    validate_finite_f32(v)?;
    let mut sq = 0.0f64;
    for &x in v {
        let xd = x as f64;
        sq += xd * xd;
    }
    let norm = sq.sqrt();
    let mut padded_i16 = vec![0i16; padded_dim];
    if norm == 0.0 {
        return Ok((padded_i16, 0.0));
    }
    let scale = S_REF as f64;
    for (dst, &x) in padded_i16.iter_mut().zip(v.iter()) {
        let unit = ((x as f64) / norm) as f32;
        let scaled = (unit.clamp(-1.0, 1.0) as f64 * scale).round_ties_even() as i64;
        *dst = scaled.clamp(-S_REF, S_REF) as i16;
    }
    Ok((padded_i16, norm))
}

fn prepare_unit_f64_padded(v: &[f64], padded_dim: usize) -> Result<(Vec<i16>, f64)> {
    validate_finite_f64(v)?;
    let mut sq = 0.0f64;
    for &x in v {
        sq += x * x;
    }
    let norm = sq.sqrt();
    let mut padded_i16 = vec![0i16; padded_dim];
    if norm == 0.0 {
        return Ok((padded_i16, 0.0));
    }
    let scale = S_REF as f64;
    for (dst, &x) in padded_i16.iter_mut().zip(v.iter()) {
        let unit = (x / norm).clamp(-1.0, 1.0);
        let scaled = (unit * scale).round_ties_even() as i64;
        *dst = scaled.clamp(-S_REF, S_REF) as i16;
    }
    Ok((padded_i16, norm))
}

fn temp_state_path(target: &Path) -> PathBuf {
    let id = STATE_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    target.with_file_name(format!(".store_state.json.tmp.{pid}.{id}"))
}

impl StoreInner {
    fn ensure_dim_and_index(&mut self, dim: usize) -> Result<()> {
        if self.dim.is_some() {
            return Ok(());
        }
        let _ = padded_dim_for(dim)?;
        let idx = if self.use_mmap {
            if let Some(ref dir) = self.persist_dir {
                fs::create_dir_all(dir)?;
                VerifiedIndex::from_f32_mmap(dim, &[], &dir.join("exact_i16.bin"))?
            } else {
                VerifiedIndex::empty(dim)?
            }
        } else {
            VerifiedIndex::empty(dim)?
        };
        self.dim = Some(dim);
        self.index = Some(idx);
        Ok(())
    }

    fn tombstone_slot(&mut self, slot: usize) {
        debug_assert!(!self.tombstones[slot]);
        self.tombstones[slot] = true;
        self.live_count -= 1;
        let id = self.slot_to_id[slot]
            .take()
            .expect("live slot must have external id");
        self.id_to_slot.remove(&id);
        if let Some(doc_id) = self.slot_to_doc_id[slot].take() {
            let slots = self
                .doc_id_to_slots
                .get_mut(&doc_id)
                .expect("doc_id_to_slots out of sync");
            slots.retain(|&s| s != slot);
            if slots.is_empty() {
                self.doc_id_to_slots.remove(&doc_id);
            }
        }
    }

    fn insert_slot(
        &mut self,
        id: String,
        doc_id: Option<String>,
        padded_i16: &[i16],
        norm: f64,
        payload: Value,
    ) {
        if let Some(&old_slot) = self.id_to_slot.get(&id) {
            self.tombstone_slot(old_slot);
        }
        let slot = self
            .index
            .as_mut()
            .expect("index initialized")
            .push_i16_padded(padded_i16);
        self.slot_to_id.push(Some(id.clone()));
        self.slot_to_doc_id.push(doc_id.clone());
        self.id_to_slot.insert(id, slot);
        if let Some(did) = doc_id {
            self.doc_id_to_slots.entry(did).or_default().push(slot);
        }
        self.payloads.push(payload);
        self.doc_norms.push(norm);
        self.tombstones.push(false);
        self.live_count += 1;
    }

    fn save_gen_files(&self, gen_dir: &Path) -> Result<()> {
        fs::create_dir_all(gen_dir)?;
        if let Some(ref idx) = self.index {
            idx.save(gen_dir)?;
        }
        let state = PersistedStoreStateRef {
            name: &self.name,
            metric: self.metric,
            dim: self.dim,
            slot_to_id: &self.slot_to_id,
            slot_to_doc_id: &self.slot_to_doc_id,
            payloads: &self.payloads,
            doc_norms: &self.doc_norms,
            tombstones: &self.tombstones,
        };
        let state_path = gen_dir.join("store_state.json");
        let tmp_path = temp_state_path(&state_path);
        {
            let file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)?;
            let mut w = BufWriter::new(file);
            serde_json::to_writer(&mut w, &state).map_err(|e| {
                UltrafineError::CorruptIndex(format!("serialize state failed: {e}"))
            })?;
            w.flush()?;
            w.into_inner().expect("flushed BufWriter").sync_all()?;
        }
        fs::rename(&tmp_path, &state_path)?;
        sync_dir(gen_dir)?;
        Ok(())
    }

    fn checkpoint_to_dir(&mut self, dir: &Path, is_primary_dir: bool) -> Result<()> {
        fs::create_dir_all(dir)?;
        let old_gen = if is_primary_dir {
            self.gen_id
        } else if dir.join("manifest.json").exists() {
            read_manifest(dir)?.gen_id
        } else {
            0
        };
        let next_gen = old_gen + 1;
        let gen_dir = dir.join(gen_dir_name(next_gen));
        self.save_gen_files(&gen_dir)?;

        let wal_name = wal_file_name(next_gen);
        let new_wal = WalWriter::create_new(
            &dir.join(&wal_name),
            next_gen,
            self.last_seq,
            self.config.fsync_policy,
        )?;

        let manifest = Manifest {
            format_version: MANIFEST_FORMAT_VERSION,
            gen_id: next_gen,
            wal_file: wal_name,
            dim: self.dim,
            metric: self.metric,
            last_seq: self.last_seq,
        };
        write_manifest_atomic(dir, &manifest)?;

        if is_primary_dir {
            if self.use_mmap && self.index.is_some() {
                drop(self.index.take());
                self.index = Some(VerifiedIndex::load(&gen_dir, true)?);
            }
            self.gen_id = next_gen;
            self.wal = Some(new_wal);
        }

        if old_gen > 0 {
            let old_gen_dir = dir.join(gen_dir_name(old_gen));
            if old_gen_dir.exists() {
                let _ = fs::remove_dir_all(old_gen_dir);
            }
            let old_wal = dir.join(wal_file_name(old_gen));
            if old_wal.exists() {
                let _ = fs::remove_file(old_wal);
            }
        } else {
            cleanup_legacy_root_files(dir);
        }
        Ok(())
    }

    fn checkpoint_inner(&mut self) -> Result<()> {
        let Some(dir) = self.persist_dir.clone() else {
            return Ok(());
        };
        self.checkpoint_to_dir(&dir, true)
    }

    fn record_wal_ops(&mut self, ops: &[WalOp]) -> Result<()> {
        if !self.auto_persist || self.persist_dir.is_none() {
            return Ok(());
        }
        if self.wal.is_none() {
            return self.checkpoint_inner();
        }
        let mut last_seq = self.last_seq;
        let should_ckpt = {
            let wal = self.wal.as_mut().expect("wal checked above");
            for op in ops {
                last_seq = wal.append(op)?;
            }
            wal.should_checkpoint(&self.config)
        };
        self.last_seq = last_seq;
        if should_ckpt {
            self.checkpoint_inner()?;
        }
        Ok(())
    }

    fn apply_wal_op(&mut self, op: WalOp) -> Result<()> {
        match op {
            WalOp::Upsert {
                id,
                doc_id,
                vec,
                payload_json,
            } => {
                let payload: Value = serde_json::from_slice(&payload_json).map_err(|e| {
                    UltrafineError::CorruptWal(format!("invalid WAL payload JSON: {e}"))
                })?;
                let raw_dim = match &vec {
                    WalVector::F32(v) => v.len(),
                    WalVector::F64(v) => v.len(),
                };
                if let Some(d) = self.dim {
                    if raw_dim != d {
                        return Err(UltrafineError::CorruptWal(format!(
                            "WAL upsert dim mismatch: expected {d}, got {raw_dim}"
                        )));
                    }
                }
                let padded_dim = padded_dim_for(raw_dim)?;
                let (padded_i16, norm) = match &vec {
                    WalVector::F32(v) => prepare_unit_f32_padded(v, padded_dim)?,
                    WalVector::F64(v) => prepare_unit_f64_padded(v, padded_dim)?,
                };
                self.ensure_dim_and_index(raw_dim)?;
                self.insert_slot(id, doc_id, &padded_i16, norm, payload);
            }
            WalOp::Delete { id } => {
                if let Some(&slot) = self.id_to_slot.get(&id) {
                    self.tombstone_slot(slot);
                }
            }
            WalOp::UpdatePayload { id, payload_json } => {
                let payload: Value = serde_json::from_slice(&payload_json).map_err(|e| {
                    UltrafineError::CorruptWal(format!("invalid WAL payload JSON: {e}"))
                })?;
                if let Some(&slot) = self.id_to_slot.get(&id) {
                    self.payloads[slot] = payload;
                }
            }
            WalOp::Clear => {
                let dim = self.dim;
                self.index = None;
                self.slot_to_id.clear();
                self.slot_to_doc_id.clear();
                self.id_to_slot.clear();
                self.doc_id_to_slots.clear();
                self.payloads.clear();
                self.doc_norms.clear();
                self.tombstones.clear();
                self.live_count = 0;
                self.dim = None;
                if let Some(d) = dim {
                    self.ensure_dim_and_index(d)?;
                }
            }
        }
        Ok(())
    }

    fn compact_inner(&mut self) -> Result<()> {
        let (Some(dim), Some(old_idx)) = (self.dim, self.index.take()) else {
            return Ok(());
        };
        let padded_dim = old_idx.padded_dim();
        let mut scratch = vec![0i16; padded_dim];

        let mut new_exact = Vec::with_capacity(self.live_count * dim);
        let mut new_slot_to_id = Vec::with_capacity(self.live_count);
        let mut new_slot_to_doc_id = Vec::with_capacity(self.live_count);
        let mut new_id_to_slot = HashMap::with_capacity(self.live_count);
        let mut new_doc_id_to_slots: HashMap<String, Vec<usize>> = HashMap::new();
        let mut new_payloads = Vec::with_capacity(self.live_count);
        let mut new_norms = Vec::with_capacity(self.live_count);

        for old_slot in 0..old_idx.len() {
            if self.tombstones[old_slot] {
                continue;
            }
            let new_slot = new_slot_to_id.len();
            let id = self.slot_to_id[old_slot]
                .clone()
                .expect("live slot must have id");
            let doc_id = self.slot_to_doc_id[old_slot].clone();
            let slice = old_idx.exact_doc_slice(old_slot, &mut scratch);
            new_exact.extend_from_slice(&slice[..dim]);
            new_id_to_slot.insert(id.clone(), new_slot);
            if let Some(ref did) = doc_id {
                new_doc_id_to_slots
                    .entry(did.clone())
                    .or_default()
                    .push(new_slot);
            }
            new_slot_to_id.push(Some(id));
            new_slot_to_doc_id.push(doc_id);
            new_payloads.push(self.payloads[old_slot].clone());
            new_norms.push(self.doc_norms[old_slot]);
        }

        // Drop old mmap before overwriting on disk if mmap-backed.
        drop(old_idx);

        let new_idx = VerifiedIndex::from_i16_in_memory(dim, new_exact)?;
        self.slot_to_id = new_slot_to_id;
        self.slot_to_doc_id = new_slot_to_doc_id;
        self.id_to_slot = new_id_to_slot;
        self.doc_id_to_slots = new_doc_id_to_slots;
        self.payloads = new_payloads;
        self.doc_norms = new_norms;
        self.tombstones = vec![false; self.live_count];
        self.index = Some(new_idx);

        if self.persist_dir.is_some() && (self.use_mmap || self.auto_persist) {
            self.checkpoint_inner()?;
        }
        Ok(())
    }

    fn candidate_slots(&self, opts: &SearchOptions) -> Option<Vec<usize>> {
        let n = self.tombstones.len();
        if self.live_count == n
            && opts.filter.is_none()
            && opts.allowed_ids.is_none()
            && opts.allowed_doc_ids.is_none()
        {
            return None;
        }
        let allowed_id_set: Option<HashSet<&str>> = opts
            .allowed_ids
            .as_ref()
            .map(|ids| ids.iter().map(String::as_str).collect());
        let allowed_doc_set: Option<HashSet<&str>> = opts
            .allowed_doc_ids
            .as_ref()
            .map(|ids| ids.iter().map(String::as_str).collect());

        let mut slots = Vec::with_capacity(self.live_count);
        for slot in 0..n {
            if self.tombstones[slot] {
                continue;
            }
            if let Some(ref id_set) = allowed_id_set {
                if !self.slot_to_id[slot]
                    .as_deref()
                    .is_some_and(|id| id_set.contains(id))
                {
                    continue;
                }
            }
            if let Some(ref doc_set) = allowed_doc_set {
                if !self.slot_to_doc_id[slot]
                    .as_deref()
                    .is_some_and(|did| doc_set.contains(did))
                {
                    continue;
                }
            }
            if let Some(ref expr) = opts.filter {
                if !expr.matches(&self.payloads[slot]) {
                    continue;
                }
            }
            slots.push(slot);
        }
        Some(slots)
    }

    fn search_padded(
        &self,
        q_padded: &[i16],
        q_norm: f64,
        opts: &SearchOptions,
    ) -> StoreSearchResult {
        let index = self
            .index
            .as_ref()
            .expect("index initialized when dim is set");
        let slots = self.candidate_slots(opts);
        let total_candidates = slots.as_deref().map_or(index.len(), <[usize]>::len);
        if total_candidates == 0 || opts.k == 0 {
            return StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, total_candidates),
            };
        }

        // If deduplicating by doc_id or filtering by score_threshold, we may need > k raw slots.
        let mut target_fetch = if opts.dedup_by_doc_id || opts.score_threshold.is_some() {
            (opts.k.saturating_mul(4))
                .min(total_candidates)
                .max(opts.k.min(total_candidates))
        } else {
            opts.k.min(total_candidates)
        };

        loop {
            let (raw_hits, cert) = self.run_metric_topk(
                index,
                q_padded,
                q_norm,
                slots.as_deref(),
                target_fetch,
                opts.ordered,
                opts.parallel,
            );

            let lowest_below_thresh = opts.score_threshold.is_some_and(|t| {
                raw_hits.last().is_some_and(|h| {
                    let v = if opts.threshold_on_raw {
                        h.raw_score
                    } else {
                        h.score
                    };
                    v < t
                })
            });

            let mut hits = if opts.dedup_by_doc_id {
                dedup_hits_by_doc_id(raw_hits)
            } else {
                raw_hits
            };

            if let Some(thresh) = opts.score_threshold {
                hits.retain(|h| {
                    let v = if opts.threshold_on_raw {
                        h.raw_score
                    } else {
                        h.score
                    };
                    v >= thresh
                });
            }

            if hits.len() >= opts.k || target_fetch >= total_candidates || lowest_below_thresh {
                hits.truncate(opts.k);
                return StoreSearchResult { hits, cert };
            }
            target_fetch = (target_fetch * 2).min(total_candidates);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_metric_topk(
        &self,
        index: &VerifiedIndex,
        q_padded: &[i16],
        q_norm: f64,
        slots: Option<&[usize]>,
        k: usize,
        ordered: bool,
        parallel: bool,
    ) -> (Vec<StoreSearchHit>, SearchCertificate) {
        let inv_s_sq = 1.0f64 / ((S_REF as f64) * (S_REF as f64));
        if self.metric == Metric::Cosine {
            let res = index.search_padded_i16_unchecked(q_padded, slots, k, ordered, parallel);
            let mut hits = Vec::with_capacity(res.indices.len());
            for (slot, raw_sc) in res.indices.into_iter().zip(res.scores) {
                let cos = if q_norm == 0.0 || self.doc_norms[slot] == 0.0 {
                    0.0
                } else {
                    (raw_sc as f64).clamp(-1.0, 1.0)
                };
                hits.push(StoreSearchHit {
                    id: self.slot_to_id[slot].clone().unwrap_or_default(),
                    doc_id: self.slot_to_doc_id[slot].clone(),
                    score: cos.clamp(0.0, 1.0),
                    raw_score: cos,
                    payload: self.payloads[slot].clone(),
                });
            }
            return (hits, res.cert);
        }

        // Dot or L2: compute tracked intervals using VerifiedIndex + certify_topk_scores!
        let total_candidates = slots.map_or(index.len(), <[usize]>::len);
        let slot_at = |pos: usize| slots.map_or(pos, |s| s[pos]);
        let eff_k = k.min(total_candidates);
        let (q_sums, q_l2) = index.prepare_query(q_padded);
        let tier = SimdTier::detect();

        let mut max_scale = 1e-12f64;
        for pos in 0..total_candidates {
            let slot = slot_at(pos);
            let prod = q_norm * self.doc_norms[slot];
            if prod > max_scale {
                max_scale = prod;
            }
            if self.metric == Metric::L2 {
                let d2 = self.doc_norms[slot] * self.doc_norms[slot];
                if d2 > max_scale {
                    max_scale = d2;
                }
            }
        }
        let scale = (1e8 / max_scale).clamp(1.0, 1e6);

        let mut intervals: Vec<(i64, u64)> = vec![(0i64, 0u64); total_candidates];
        if parallel && total_candidates >= 8192 {
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_size = (total_candidates / (n_threads * 4)).clamp(1024, 4096);
            intervals
                .par_chunks_mut(chunk_size)
                .enumerate()
                .for_each(|(ci, out_chunk)| {
                    let base = ci * chunk_size;
                    index.score_docs_tracked_into(
                        tier,
                        base,
                        out_chunk.len(),
                        q_padded,
                        &q_sums,
                        q_l2,
                        &slot_at,
                        out_chunk,
                    );
                });
        } else {
            index.score_docs_tracked_into(
                tier,
                0,
                total_candidates,
                q_padded,
                &q_sums,
                q_l2,
                &slot_at,
                &mut intervals,
            );
        }

        for (pos, entry) in intervals.iter_mut().enumerate() {
            let (v, e) = *entry;
            let slot = slot_at(pos);
            let dn = self.doc_norms[slot];
            let (lo_f, hi_f) = if self.metric == Metric::Dot {
                let alpha = scale * q_norm * dn * inv_s_sq;
                ((v as f64 - e as f64) * alpha, (v as f64 + e as f64) * alpha)
            } else {
                let alpha = scale * 2.0 * q_norm * dn * inv_s_sq;
                let offset = scale * dn * dn;
                (
                    (v as f64 - e as f64) * alpha - offset,
                    (v as f64 + e as f64) * alpha - offset,
                )
            };
            let lo_int = lo_f.floor() as i64 - 1;
            let hi_int = hi_f.ceil() as i64 + 1;
            let err_int = ((hi_int - lo_int + 1) / 2) as u64;
            let v_int = lo_int + err_int as i64;
            *entry = (v_int, err_int);
        }

        let part = certify_topk_scores(eff_k, &intervals);
        let mut exact_reads = 0usize;

        let compute_exact = |pos: usize| -> (usize, f64, f64, f64) {
            let slot = slot_at(pos);
            let dn = self.doc_norms[slot];
            let dot_i = index.exact_dot_i16_direct(q_padded, slot);
            let dot = (dot_i as f64) * inv_s_sq * q_norm * dn;
            if self.metric == Metric::Dot {
                (slot, dot, dot, dot)
            } else {
                let dist_sq = (q_norm * q_norm + dn * dn - 2.0 * dot).max(0.0);
                let dist = dist_sq.sqrt();
                let sim = 1.0 / (1.0 + dist);
                (slot, -dist, sim, dist)
            }
        };

        let mut boundary_scored = Vec::with_capacity(part.boundary.len());
        for &pos in &part.boundary {
            boundary_scored.push(compute_exact(pos));
            exact_reads += 1;
        }
        boundary_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let need = eff_k.saturating_sub(part.sure_winners.len());
        let mut final_items = Vec::with_capacity(eff_k);
        if ordered {
            for &pos in &part.sure_winners {
                final_items.push(compute_exact(pos));
                exact_reads += 1;
            }
        } else {
            for &pos in &part.sure_winners {
                let slot = slot_at(pos);
                let approx = (intervals[pos].0 as f64) / scale;
                if self.metric == Metric::Dot {
                    final_items.push((slot, approx, approx, approx));
                } else {
                    let dist = (q_norm * q_norm - approx).max(0.0).sqrt();
                    final_items.push((slot, -dist, 1.0 / (1.0 + dist), dist));
                }
            }
        }
        final_items.extend(boundary_scored.into_iter().take(need));
        final_items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let hits = final_items
            .into_iter()
            .map(|(slot, _rank, score, raw_score)| StoreSearchHit {
                id: self.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: self.slot_to_doc_id[slot].clone(),
                score,
                raw_score,
                payload: self.payloads[slot].clone(),
            })
            .collect();

        let cert = SearchCertificate {
            k: eff_k,
            total_docs: total_candidates,
            sure_winners_count: part.sure_winners.len(),
            boundary_rescore_count: part.boundary.len(),
            exact_reads_performed: exact_reads,
            pruned_count: part.pruned_count,
            certified_zero_read: part.boundary.is_empty(),
            tau: part.tau,
            sigma: part.sigma,
        };
        (hits, cert)
    }
}

fn empty_cert(k: usize, total_docs: usize) -> SearchCertificate {
    SearchCertificate {
        k,
        total_docs,
        sure_winners_count: 0,
        boundary_rescore_count: 0,
        exact_reads_performed: 0,
        pruned_count: total_docs,
        certified_zero_read: true,
        tau: 0,
        sigma: 0,
    }
}

fn dedup_hits_by_doc_id(hits: Vec<StoreSearchHit>) -> Vec<StoreSearchHit> {
    let mut seen: HashSet<String> = HashSet::with_capacity(hits.len());
    let mut out = Vec::with_capacity(hits.len());
    for hit in hits {
        let key = hit.doc_id.clone().unwrap_or_else(|| hit.id.clone());
        if seen.insert(key) {
            out.push(hit);
        }
    }
    out
}

fn load_state_and_index(
    state_dir: &Path,
    use_mmap: bool,
) -> Result<(PersistedStoreState, Option<VerifiedIndex>)> {
    let state_file = File::open(state_dir.join("store_state.json"))?;
    let state: PersistedStoreState = serde_json::from_reader(BufReader::new(state_file))
        .map_err(|e| UltrafineError::CorruptIndex(format!("corrupt store_state.json: {e}")))?;

    let n_slots = state.slot_to_id.len();
    if state.slot_to_doc_id.len() != n_slots
        || state.payloads.len() != n_slots
        || state.doc_norms.len() != n_slots
        || state.tombstones.len() != n_slots
    {
        return Err(UltrafineError::CorruptIndex(
            "store_state.json array length mismatch".to_string(),
        ));
    }

    let index = if state.dim.is_some() && state_dir.join("index.ufv").exists() {
        let idx = VerifiedIndex::load(state_dir, use_mmap)?;
        if idx.len() != n_slots {
            return Err(UltrafineError::CorruptIndex(format!(
                "store_state slot count {n_slots} != index len {}",
                idx.len()
            )));
        }
        Some(idx)
    } else {
        if n_slots > 0 {
            return Err(UltrafineError::CorruptIndex(
                "store_state has slots without index.ufv".to_string(),
            ));
        }
        None
    };

    Ok((state, index))
}

fn encode_payload_json(payload: &Value) -> Vec<u8> {
    serde_json::to_vec(payload).expect("serde_json::Value serialization is infallible")
}

impl VerifiedStore {
    /// Create a new `VerifiedStore` (`dim` may be `None` to infer on first upsert).
    pub fn new(
        name: impl Into<String>,
        dim: Option<usize>,
        metric: Metric,
        persist_dir: Option<PathBuf>,
        auto_persist: bool,
        use_mmap: bool,
    ) -> Result<Self> {
        Self::new_with_config(
            name,
            dim,
            metric,
            persist_dir,
            auto_persist,
            use_mmap,
            StoreConfig::default(),
        )
    }

    /// Create a new `VerifiedStore` with explicit WAL & durability configuration.
    pub fn new_with_config(
        name: impl Into<String>,
        dim: Option<usize>,
        metric: Metric,
        persist_dir: Option<PathBuf>,
        auto_persist: bool,
        use_mmap: bool,
        config: StoreConfig,
    ) -> Result<Self> {
        let dir_lock = match persist_dir {
            Some(ref dir) => {
                fs::create_dir_all(dir)?;
                Some(DirLock::acquire(dir)?)
            }
            None => None,
        };
        let mut inner = StoreInner {
            name: name.into(),
            metric,
            dim: None,
            index: None,
            slot_to_id: Vec::new(),
            slot_to_doc_id: Vec::new(),
            id_to_slot: HashMap::new(),
            doc_id_to_slots: HashMap::new(),
            payloads: Vec::new(),
            doc_norms: Vec::new(),
            tombstones: Vec::new(),
            live_count: 0,
            persist_dir,
            auto_persist,
            use_mmap,
            config,
            gen_id: 0,
            last_seq: 0,
            wal: None,
            dir_lock,
        };
        if let Some(d) = dim {
            inner.ensure_dim_and_index(d)?;
        }
        Ok(Self {
            inner: RwLock::new(inner),
        })
    }

    /// Open an existing directory (`manifest.json` or legacy `store_state.json`), or create a new store there.
    pub fn open_or_create(
        name: impl Into<String>,
        dir: impl AsRef<Path>,
        dim: Option<usize>,
        metric: Metric,
        auto_persist: bool,
        use_mmap: bool,
    ) -> Result<Self> {
        Self::open_or_create_with_config(
            name,
            dir,
            dim,
            metric,
            auto_persist,
            use_mmap,
            StoreConfig::default(),
        )
    }

    /// Open or create a store with explicit WAL & durability configuration.
    pub fn open_or_create_with_config(
        name: impl Into<String>,
        dir: impl AsRef<Path>,
        dim: Option<usize>,
        metric: Metric,
        auto_persist: bool,
        use_mmap: bool,
        config: StoreConfig,
    ) -> Result<Self> {
        let dir_path = dir.as_ref();
        if dir_path.join("manifest.json").exists() || dir_path.join("store_state.json").exists() {
            Self::load_with_config(dir_path, use_mmap, auto_persist, config)
        } else {
            let store = Self::new_with_config(
                name,
                dim,
                metric,
                Some(dir_path.to_path_buf()),
                auto_persist,
                use_mmap,
                config,
            )?;
            if auto_persist {
                store.checkpoint()?;
            }
            Ok(store)
        }
    }

    /// Load a persisted `VerifiedStore` from `dir` (with WAL replay and crash-tail recovery).
    pub fn load(dir: impl AsRef<Path>, use_mmap: bool, auto_persist: bool) -> Result<Self> {
        Self::load_with_config(dir, use_mmap, auto_persist, StoreConfig::default())
    }

    /// Load a persisted `VerifiedStore` from `dir` with explicit WAL & durability configuration.
    pub fn load_with_config(
        dir: impl AsRef<Path>,
        use_mmap: bool,
        auto_persist: bool,
        config: StoreConfig,
    ) -> Result<Self> {
        let dir_path = dir.as_ref();
        if !dir_path.exists() {
            return Err(UltrafineError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!("store directory '{}' does not exist", dir_path.display()),
            )));
        }
        let dir_lock = DirLock::acquire(dir_path)?;
        let has_manifest = dir_path.join("manifest.json").exists();

        if has_manifest {
            let manifest = read_manifest(dir_path)?;
            cleanup_orphaned_files(dir_path, manifest.gen_id)?;
            let gen_dir = dir_path.join(gen_dir_name(manifest.gen_id));
            let (state, index) = load_state_and_index(&gen_dir, use_mmap)?;

            let mut id_to_slot = HashMap::new();
            let mut doc_id_to_slots: HashMap<String, Vec<usize>> = HashMap::new();
            let mut live_count = 0usize;
            for slot in 0..state.slot_to_id.len() {
                if state.tombstones[slot] {
                    continue;
                }
                live_count += 1;
                if let Some(ref id) = state.slot_to_id[slot] {
                    id_to_slot.insert(id.clone(), slot);
                }
                if let Some(ref did) = state.slot_to_doc_id[slot] {
                    doc_id_to_slots.entry(did.clone()).or_default().push(slot);
                }
            }

            let wal_path = dir_path.join(&manifest.wal_file);
            let replay = replay_wal(&wal_path, manifest.gen_id, manifest.last_seq)?;

            let mut inner = StoreInner {
                name: state.name,
                metric: state.metric,
                dim: state.dim,
                index,
                slot_to_id: state.slot_to_id,
                slot_to_doc_id: state.slot_to_doc_id,
                id_to_slot,
                doc_id_to_slots,
                payloads: state.payloads,
                doc_norms: state.doc_norms,
                tombstones: state.tombstones,
                live_count,
                persist_dir: Some(dir_path.to_path_buf()),
                auto_persist,
                use_mmap,
                config,
                gen_id: manifest.gen_id,
                last_seq: manifest.last_seq,
                wal: None,
                dir_lock: Some(dir_lock),
            };
            for op in replay.ops {
                inner.apply_wal_op(op)?;
            }
            inner.last_seq = replay.last_seq;
            inner.wal = Some(WalWriter::open_existing(
                &wal_path,
                replay.last_seq,
                config.fsync_policy,
            )?);
            Ok(Self {
                inner: RwLock::new(inner),
            })
        } else {
            // Legacy v0.2.0 root layout (upgrades to gen_000001 + manifest.json on next checkpoint)
            let (state, index) = load_state_and_index(dir_path, use_mmap)?;
            let mut id_to_slot = HashMap::new();
            let mut doc_id_to_slots: HashMap<String, Vec<usize>> = HashMap::new();
            let mut live_count = 0usize;
            for slot in 0..state.slot_to_id.len() {
                if state.tombstones[slot] {
                    continue;
                }
                live_count += 1;
                if let Some(ref id) = state.slot_to_id[slot] {
                    id_to_slot.insert(id.clone(), slot);
                }
                if let Some(ref did) = state.slot_to_doc_id[slot] {
                    doc_id_to_slots.entry(did.clone()).or_default().push(slot);
                }
            }
            Ok(Self {
                inner: RwLock::new(StoreInner {
                    name: state.name,
                    metric: state.metric,
                    dim: state.dim,
                    index,
                    slot_to_id: state.slot_to_id,
                    slot_to_doc_id: state.slot_to_doc_id,
                    id_to_slot,
                    doc_id_to_slots,
                    payloads: state.payloads,
                    doc_norms: state.doc_norms,
                    tombstones: state.tombstones,
                    live_count,
                    persist_dir: Some(dir_path.to_path_buf()),
                    auto_persist,
                    use_mmap,
                    config,
                    gen_id: 0,
                    last_seq: 0,
                    wal: None,
                    dir_lock: Some(dir_lock),
                }),
            })
        }
    }

    /// Checkpoint current state atomically into a new generation directory and reset the WAL.
    pub fn checkpoint(&self) -> Result<()> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        guard.checkpoint_inner()
    }

    /// Flush pending WAL writes to disk according to the underlying file descriptor (`sync_data()`).
    pub fn flush(&self) -> Result<()> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        if let Some(ref mut wal) = guard.wal {
            wal.flush()?;
        }
        Ok(())
    }

    /// Flush WAL and deterministically release the exclusive directory lock.
    pub fn close(&self) -> Result<()> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        if let Some(ref mut wal) = guard.wal {
            wal.flush()?;
        }
        guard.wal = None;
        guard.dir_lock = None;
        Ok(())
    }

    /// Save a crash-safe checkpointed snapshot to `dir` (reusing `checkpoint()` if `dir` is the
    /// active `persist_dir`).
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir_path = dir.as_ref();
        let mut guard = self.inner.write().expect("store lock poisoned");
        if guard.persist_dir.as_deref() == Some(dir_path) {
            guard.checkpoint_inner()
        } else {
            fs::create_dir_all(dir_path)?;
            let _temp_lock = DirLock::acquire(dir_path)?;
            guard.checkpoint_to_dir(dir_path, false)
        }
    }

    /// Idempotent upsert (`f32` vectors): creates new records (auto-UUID if `id` is `None`) and
    /// overwrites existing IDs.
    pub fn upsert(&self, records: Vec<UpsertRecord>) -> Result<Vec<String>> {
        if records.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self.inner.write().expect("store lock poisoned");
        let first_dim = guard.dim.unwrap_or(records[0].vector.len());
        let padded_dim = padded_dim_for(first_dim)?;
        let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();

        let mut prepared = Vec::with_capacity(records.len());
        let mut wal_ops = if need_wal {
            Vec::with_capacity(records.len())
        } else {
            Vec::new()
        };
        for rec in records {
            if rec.vector.len() != first_dim {
                return Err(UltrafineError::DimMismatch {
                    expected: first_dim,
                    got: rec.vector.len(),
                });
            }
            let (padded_i16, norm) = prepare_unit_f32_padded(&rec.vector, padded_dim)?;
            let id = rec.id.unwrap_or_else(|| Uuid::new_v4().to_string());
            if need_wal {
                wal_ops.push(WalOp::Upsert {
                    id: id.clone(),
                    doc_id: rec.doc_id.clone(),
                    vec: WalVector::F32(rec.vector),
                    payload_json: encode_payload_json(&rec.payload),
                });
            }
            prepared.push((id, rec.doc_id, padded_i16, norm, rec.payload));
        }

        guard.ensure_dim_and_index(first_dim)?;
        let mut ids = Vec::with_capacity(prepared.len());
        for (id, doc_id, padded_i16, norm, payload) in prepared {
            ids.push(id.clone());
            guard.insert_slot(id, doc_id, &padded_i16, norm, payload);
        }
        guard.record_wal_ops(&wal_ops)?;
        Ok(ids)
    }

    /// Idempotent upsert (`f64` vectors).
    pub fn upsert_f64(&self, records: Vec<UpsertRecordF64>) -> Result<Vec<String>> {
        if records.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self.inner.write().expect("store lock poisoned");
        let first_dim = guard.dim.unwrap_or(records[0].vector.len());
        let padded_dim = padded_dim_for(first_dim)?;
        let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();

        let mut prepared = Vec::with_capacity(records.len());
        let mut wal_ops = if need_wal {
            Vec::with_capacity(records.len())
        } else {
            Vec::new()
        };
        for rec in records {
            if rec.vector.len() != first_dim {
                return Err(UltrafineError::DimMismatch {
                    expected: first_dim,
                    got: rec.vector.len(),
                });
            }
            let (padded_i16, norm) = prepare_unit_f64_padded(&rec.vector, padded_dim)?;
            let id = rec.id.unwrap_or_else(|| Uuid::new_v4().to_string());
            if need_wal {
                wal_ops.push(WalOp::Upsert {
                    id: id.clone(),
                    doc_id: rec.doc_id.clone(),
                    vec: WalVector::F64(rec.vector),
                    payload_json: encode_payload_json(&rec.payload),
                });
            }
            prepared.push((id, rec.doc_id, padded_i16, norm, rec.payload));
        }

        guard.ensure_dim_and_index(first_dim)?;
        let mut ids = Vec::with_capacity(prepared.len());
        for (id, doc_id, padded_i16, norm, payload) in prepared {
            ids.push(id.clone());
            guard.insert_slot(id, doc_id, &padded_i16, norm, payload);
        }
        guard.record_wal_ops(&wal_ops)?;
        Ok(ids)
    }

    /// Strict update-only (`f32`): returns `Ok(false)` if `id` does not exist or was deleted.
    /// Never creates or resurrects a record.
    pub fn update(&self, id: &str, vector: Option<&[f32]>, payload: Option<Value>) -> Result<bool> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        let Some(&slot) = guard.id_to_slot.get(id) else {
            return Ok(false);
        };
        let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();
        let mut wal_ops = Vec::new();
        if let Some(vec) = vector {
            let dim = guard.dim.expect("dim set for existing record");
            if vec.len() != dim {
                return Err(UltrafineError::DimMismatch {
                    expected: dim,
                    got: vec.len(),
                });
            }
            let padded_dim = guard.index.as_ref().unwrap().padded_dim();
            let (padded_i16, norm) = prepare_unit_f32_padded(vec, padded_dim)?;
            let doc_id = guard.slot_to_doc_id[slot].clone();
            let new_payload = payload.unwrap_or_else(|| guard.payloads[slot].clone());
            if need_wal {
                wal_ops.push(WalOp::Upsert {
                    id: id.to_string(),
                    doc_id: doc_id.clone(),
                    vec: WalVector::F32(vec.to_vec()),
                    payload_json: encode_payload_json(&new_payload),
                });
            }
            guard.insert_slot(id.to_string(), doc_id, &padded_i16, norm, new_payload);
            guard.record_wal_ops(&wal_ops)?;
        } else if let Some(new_payload) = payload {
            if need_wal {
                wal_ops.push(WalOp::UpdatePayload {
                    id: id.to_string(),
                    payload_json: encode_payload_json(&new_payload),
                });
            }
            guard.payloads[slot] = new_payload;
            guard.record_wal_ops(&wal_ops)?;
        }
        Ok(true)
    }

    /// Delete records by external ID (silent on missing IDs). Returns count deleted.
    pub fn delete(&self, ids: &[String]) -> Result<usize> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();
        let mut wal_ops = Vec::new();
        let mut deleted = 0usize;
        for id in ids {
            if let Some(&slot) = guard.id_to_slot.get(id) {
                guard.tombstone_slot(slot);
                deleted += 1;
                if need_wal {
                    wal_ops.push(WalOp::Delete { id: id.clone() });
                }
            }
        }
        if deleted > 0 {
            guard.record_wal_ops(&wal_ops)?;
        }
        Ok(deleted)
    }

    /// Cascade delete all slots sharing `doc_id`. Returns count deleted.
    pub fn delete_by_doc_id(&self, doc_id: &str) -> Result<usize> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        let Some(slots) = guard.doc_id_to_slots.get(doc_id).cloned() else {
            return Ok(0);
        };
        let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();
        let mut wal_ops = if need_wal {
            Vec::with_capacity(slots.len())
        } else {
            Vec::new()
        };
        let count = slots.len();
        for slot in slots {
            if need_wal {
                let id = guard.slot_to_id[slot]
                    .clone()
                    .expect("live slot must have id");
                wal_ops.push(WalOp::Delete { id });
            }
            guard.tombstone_slot(slot);
        }
        guard.record_wal_ops(&wal_ops)?;
        Ok(count)
    }

    /// Delete all live records matching `filter`. Returns count deleted.
    pub fn delete_by_filter(&self, filter: &FilterExpr) -> Result<usize> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        let matching: Vec<usize> = (0..guard.tombstones.len())
            .filter(|&slot| !guard.tombstones[slot] && filter.matches(&guard.payloads[slot]))
            .collect();
        let count = matching.len();
        let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();
        let mut wal_ops = if need_wal {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };
        for slot in matching {
            if need_wal {
                let id = guard.slot_to_id[slot]
                    .clone()
                    .expect("live slot must have id");
                wal_ops.push(WalOp::Delete { id });
            }
            guard.tombstone_slot(slot);
        }
        if count > 0 {
            guard.record_wal_ops(&wal_ops)?;
        }
        Ok(count)
    }

    /// Fetch one record by ID (`None` if missing or deleted).
    #[must_use]
    pub fn get(&self, id: &str) -> Option<StoredRecord> {
        let guard = self.inner.read().expect("store lock poisoned");
        let &slot = guard.id_to_slot.get(id)?;
        Some(StoredRecord {
            id: id.to_string(),
            doc_id: guard.slot_to_doc_id[slot].clone(),
            payload: guard.payloads[slot].clone(),
        })
    }

    /// Fetch multiple records by ID (silent on missing IDs, preserves found input order).
    #[must_use]
    pub fn get_many(&self, ids: &[String]) -> Vec<StoredRecord> {
        let guard = self.inner.read().expect("store lock poisoned");
        let mut out = Vec::new();
        for id in ids {
            if let Some(&slot) = guard.id_to_slot.get(id) {
                out.push(StoredRecord {
                    id: id.clone(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    payload: guard.payloads[slot].clone(),
                });
            }
        }
        out
    }

    /// List live records matching optional `filter`, capped at optional `limit`.
    #[must_use]
    pub fn list(&self, filter: Option<&FilterExpr>, limit: Option<usize>) -> Vec<StoredRecord> {
        let guard = self.inner.read().expect("store lock poisoned");
        let mut out = Vec::new();
        let cap = limit.unwrap_or(usize::MAX);
        if cap == 0 {
            return out;
        }
        for slot in 0..guard.tombstones.len() {
            if guard.tombstones[slot] {
                continue;
            }
            if let Some(f) = filter {
                if !f.matches(&guard.payloads[slot]) {
                    continue;
                }
            }
            out.push(StoredRecord {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                payload: guard.payloads[slot].clone(),
            });
            if out.len() >= cap {
                break;
            }
        }
        out
    }

    /// Remove all records from the store (retaining configured `dim` and `metric`).
    pub fn clear(&self) -> Result<()> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        let dim = guard.dim;
        guard.index = None;
        guard.slot_to_id.clear();
        guard.slot_to_doc_id.clear();
        guard.id_to_slot.clear();
        guard.doc_id_to_slots.clear();
        guard.payloads.clear();
        guard.doc_norms.clear();
        guard.tombstones.clear();
        guard.live_count = 0;
        guard.dim = None;
        if let Some(d) = dim {
            guard.ensure_dim_and_index(d)?;
        }
        guard.record_wal_ops(&[WalOp::Clear])?;
        Ok(())
    }

    /// Compact tombstones and hybrid `MmapPlusDelta` into a dense contiguous index.
    pub fn compact(&self) -> Result<()> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        guard.compact_inner()
    }

    /// Single-query certified exact Top-k search (`f32`).
    pub fn search(&self, query: &[f32], opts: &SearchOptions) -> Result<StoreSearchResult> {
        let guard = self.inner.read().expect("store lock poisoned");
        let Some(dim) = guard.dim else {
            validate_finite_f32(query)?;
            return Ok(StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            });
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let padded_dim = guard.index.as_ref().unwrap().padded_dim();
        let (q_padded, q_norm) = prepare_unit_f32_padded(query, padded_dim)?;
        Ok(guard.search_padded(&q_padded, q_norm, opts))
    }

    /// Single-query certified exact Top-k search (`f64`).
    pub fn search_f64(&self, query: &[f64], opts: &SearchOptions) -> Result<StoreSearchResult> {
        let guard = self.inner.read().expect("store lock poisoned");
        let Some(dim) = guard.dim else {
            validate_finite_f64(query)?;
            return Ok(StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            });
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let padded_dim = guard.index.as_ref().unwrap().padded_dim();
        let (q_padded, q_norm) = prepare_unit_f64_padded(query, padded_dim)?;
        Ok(guard.search_padded(&q_padded, q_norm, opts))
    }

    /// Batch search across multiple `f32` queries.
    pub fn search_batch(
        &self,
        queries: &[Vec<f32>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        let guard = self.inner.read().expect("store lock poisoned");
        let Some(dim) = guard.dim else {
            for q in queries {
                validate_finite_f32(q)?;
            }
            return Ok(queries
                .iter()
                .map(|_| StoreSearchResult {
                    hits: Vec::new(),
                    cert: empty_cert(opts.k, 0),
                })
                .collect());
        };
        let padded_dim = guard.index.as_ref().unwrap().padded_dim();
        let mut results = Vec::with_capacity(queries.len());
        for q in queries {
            if q.len() != dim {
                return Err(UltrafineError::DimMismatch {
                    expected: dim,
                    got: q.len(),
                });
            }
            let (q_padded, q_norm) = prepare_unit_f32_padded(q, padded_dim)?;
            results.push(guard.search_padded(&q_padded, q_norm, opts));
        }
        Ok(results)
    }

    /// Exact `i16` Maximal Marginal Relevance (MMR) search.
    pub fn search_mmr(
        &self,
        query: &[f32],
        fetch_k: usize,
        lambda_mult: f32,
        opts: &SearchOptions,
    ) -> Result<StoreSearchResult> {
        let guard = self.inner.read().expect("store lock poisoned");
        let Some(dim) = guard.dim else {
            validate_finite_f32(query)?;
            return Ok(StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            });
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let index = guard.index.as_ref().unwrap();
        let (q_padded, _) = prepare_unit_f32_padded(query, index.padded_dim())?;
        let slots = guard.candidate_slots(opts);
        let total_candidates = slots.as_deref().map_or(index.len(), <[usize]>::len);
        if total_candidates == 0 || opts.k == 0 {
            return Ok(StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, total_candidates),
            });
        }
        let res = index.search_mmr_padded_i16(
            &q_padded,
            slots.as_deref(),
            opts.k,
            fetch_k,
            lambda_mult,
            opts.parallel,
        )?;
        let hits = res
            .indices
            .into_iter()
            .zip(res.scores)
            .map(|(slot, raw_sc)| {
                let cos = (raw_sc as f64).clamp(-1.0, 1.0);
                StoreSearchHit {
                    id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    score: cos.clamp(0.0, 1.0),
                    raw_score: cos,
                    payload: guard.payloads[slot].clone(),
                }
            })
            .collect();
        Ok(StoreSearchResult {
            hits,
            cert: res.cert,
        })
    }

    #[must_use]
    pub fn info(&self) -> CollectionInfo {
        let guard = self.inner.read().expect("store lock poisoned");
        CollectionInfo {
            name: guard.name.clone(),
            count: guard.live_count,
            dim: guard.dim,
            metric: guard.metric,
            tombstones: guard.tombstones.len().saturating_sub(guard.live_count),
            is_mmap: guard.index.as_ref().is_some_and(|i| i.is_mmap_backed()),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.read().expect("store lock poisoned").live_count
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn dim(&self) -> Option<usize> {
        self.inner.read().expect("store lock poisoned").dim
    }

    #[must_use]
    pub fn metric(&self) -> Metric {
        self.inner.read().expect("store lock poisoned").metric
    }

    #[must_use]
    pub fn gen_id(&self) -> u64 {
        self.inner.read().expect("store lock poisoned").gen_id
    }

    #[must_use]
    pub fn last_seq(&self) -> u64 {
        self.inner.read().expect("store lock poisoned").last_seq
    }
}

/// Multi-collection manager (`create`/`list`/`delete`/`info`/`reset`) over `VerifiedStore`.
pub struct StoreManager {
    base_dir: Option<PathBuf>,
    collections: RwLock<HashMap<String, Arc<VerifiedStore>>>,
}

impl StoreManager {
    /// Open a manager (loading existing persisted collections under `base_dir` if present).
    pub fn open(base_dir: Option<PathBuf>, use_mmap: bool, auto_persist: bool) -> Result<Self> {
        let mut collections = HashMap::new();
        if let Some(ref dir) = base_dir {
            if dir.exists() {
                for entry in fs::read_dir(dir)? {
                    let entry = entry?;
                    let path = entry.path();
                    if path.is_dir()
                        && (path.join("manifest.json").exists()
                            || path.join("store_state.json").exists())
                    {
                        let store = VerifiedStore::load(&path, use_mmap, auto_persist)?;
                        let name = store.info().name;
                        collections.insert(name, Arc::new(store));
                    }
                }
            }
        }
        Ok(Self {
            base_dir,
            collections: RwLock::new(collections),
        })
    }

    pub fn create_collection(
        &self,
        name: &str,
        dim: Option<usize>,
        metric: Metric,
        auto_persist: bool,
        use_mmap: bool,
    ) -> Result<Arc<VerifiedStore>> {
        let mut guard = self.collections.write().expect("manager lock poisoned");
        if let Some(existing) = guard.get(name) {
            return Ok(Arc::clone(existing));
        }
        let col_dir = self.base_dir.as_ref().map(|b| b.join(name));
        let store = Arc::new(match col_dir {
            Some(ref d) => {
                VerifiedStore::open_or_create(name, d, dim, metric, auto_persist, use_mmap)?
            }
            None => VerifiedStore::new(name, dim, metric, None, auto_persist, use_mmap)?,
        });
        guard.insert(name.to_string(), Arc::clone(&store));
        Ok(store)
    }

    pub fn get_collection(&self, name: &str) -> Result<Arc<VerifiedStore>> {
        self.collections
            .read()
            .expect("manager lock poisoned")
            .get(name)
            .cloned()
            .ok_or_else(|| {
                UltrafineError::CollectionError(format!("collection '{name}' not found"))
            })
    }

    #[must_use]
    pub fn list_collections(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .collections
            .read()
            .expect("manager lock poisoned")
            .keys()
            .cloned()
            .collect();
        names.sort();
        names
    }

    pub fn delete_collection(&self, name: &str) -> Result<()> {
        let mut guard = self.collections.write().expect("manager lock poisoned");
        let Some(store) = guard.remove(name) else {
            return Err(UltrafineError::CollectionError(format!(
                "collection '{name}' not found"
            )));
        };
        store.close()?;
        drop(store);
        if let Some(ref base) = self.base_dir {
            let col_dir = base.join(name);
            if col_dir.exists() {
                fs::remove_dir_all(col_dir)?;
            }
        }
        Ok(())
    }

    pub fn collection_info(&self, name: &str) -> Result<CollectionInfo> {
        Ok(self.get_collection(name)?.info())
    }

    pub fn reset_collection(&self, name: &str) -> Result<Arc<VerifiedStore>> {
        let old = self.get_collection(name)?;
        let info = old.info();
        let (auto_persist, use_mmap) = {
            let guard = old.inner.read().expect("store lock poisoned");
            (guard.auto_persist, guard.use_mmap)
        };
        drop(old);
        self.delete_collection(name)?;
        self.create_collection(name, info.dim, info.metric, auto_persist, use_mmap)
    }
}
