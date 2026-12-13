//! Unified mutable `VerifiedStore` and `StoreManager`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::checksum;
use crate::engine::{
    padded_dim_for, u_sq_bound, validate_finite_f32, validate_finite_f64, DocRec, IntMapSpec,
    SearchCertificate, TieOrder, TiePolicy, VerifiedIndex, S_REF,
};
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::meta_index::{EvalPlan, FieldIndexType, MetadataIndex};
use crate::payload::{PayloadSpan, PayloadStore};
use crate::sparse::{SparseIndex, SparseSearchStats, SparseVector, SPARSE_FILE};
use crate::state_hash::StateHasher;
use crate::threshold;
use crate::ttl::{expiry_of, validate_expiry, Clock, ExpiryIndex, SystemClock};
use crate::wal::{
    cleanup_legacy_root_files, cleanup_orphaned_files, gen_dir_name, read_manifest,
    replay_wal_with, sync_dir, wal_file_name, write_manifest_atomic, DirLock, FsyncPolicy,
    Manifest, StoreConfig, WalOp, WalSync, WalVector, WalWriter, MANIFEST_FORMAT_VERSION,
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
    /// Optional sparse part (integer weights; see [`VerifiedStore::quantize_sparse`]).
    pub sparse: Option<SparseVector>,
}

/// Input record for `VerifiedStore::upsert_f64` (`f64`).
#[derive(Debug, Clone)]
pub struct UpsertRecordF64 {
    pub id: Option<String>,
    pub doc_id: Option<String>,
    pub vector: Vec<f64>,
    pub payload: Value,
    pub sparse: Option<SparseVector>,
}

/// Stored metadata record returned by `get` / `list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredRecord {
    pub id: String,
    pub doc_id: Option<String>,
    pub payload: Value,
}

/// Exact stored form of a vector: the unpadded unit `INT16` codes the index scores with
/// (`round_ties_even(clamp(x / ‖x‖, -1, 1) · S_REF)`) plus the original `L2` norm in Q20.20
/// fixed point (`norm_q20 = max(1, round(‖x‖ · 2^20))` for a nonzero `x`, `0` for the zero
/// vector; `‖x‖ < 2^20`). The stored vector is `codes / S_REF · norm_q20 / 2^20`.
///
/// This is the store's integer truth, so [`VerifiedStore::upsert_exact`] of an exported
/// `ExactVector` reproduces the record bit-for-bit (re-quantizing a float reconstruction
/// would not, because renormalization perturbs the rounding).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExactVector {
    pub codes: Vec<i16>,
    pub norm_q20: u64,
}

impl ExactVector {
    /// Float reconstruction `codes[i] / S_REF · norm_q20 / 2^20` (within `0.5 / S_REF · ‖x‖`
    /// plus the `2^-21` norm rounding per coordinate of the original, before the unit clamp).
    #[must_use]
    pub fn to_f64(&self) -> Vec<f64> {
        let scale = q20_to_f64(self.norm_q20) / S_REF as f64;
        self.codes.iter().map(|&c| f64::from(c) * scale).collect()
    }
}

/// Record carrying an [`ExactVector`] for [`VerifiedStore::upsert_exact`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExactRecord {
    pub id: String,
    pub doc_id: Option<String>,
    pub vector: ExactVector,
    pub payload: Value,
    pub sparse: Option<SparseVector>,
}

/// Opaque resume point for [`VerifiedStore::list_page`]: `(layout epoch, next slot)`.
///
/// Valid for the open handle until `compact()` / `clear()` renumbers slots (or the store is
/// reopened); a stale cursor is rejected with `InvalidParameter` instead of silently skipping
/// or repeating records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListCursor {
    pub epoch: u64,
    pub slot: u64,
}

/// One page of [`VerifiedStore::list_page`].
#[derive(Debug, Clone, PartialEq)]
pub struct ListPage {
    pub records: Vec<StoredRecord>,
    /// Parallel to `records` when vectors were requested, else `None`.
    pub vectors: Option<Vec<ExactVector>>,
    /// Parallel to `records` when vectors were requested (each record's sparse part, if any).
    pub sparse: Option<Vec<Option<SparseVector>>>,
    /// `None` once the slot range is exhausted.
    pub next: Option<ListCursor>,
}

fn fresh_layout_epoch() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    h.finish()
}

/// Exclusive upper bound of a Q20.20 norm (`‖x‖ < 2^20`).
pub const NORM_Q20_LIMIT: u64 = 1 << 40;

/// `‖x‖` → Q20.20 at the ingest boundary: `0` only for the zero vector, else
/// `max(1, round_ties_even(‖x‖ · 2^20))`; `NormOutOfRange` unless `0 <= ‖x‖ < 2^20`.
fn norm_to_q20(norm: f64) -> Result<u64> {
    if !(0.0..(1u64 << 20) as f64).contains(&norm) {
        return Err(UltrafineError::NormOutOfRange { norm });
    }
    if norm == 0.0 {
        return Ok(0);
    }
    Ok(((norm * (1u64 << 20) as f64).round_ties_even() as u64).clamp(1, NORM_Q20_LIMIT - 1))
}

/// Exact `f64` value of a Q20.20 norm (`q < 2^40` fits the 53-bit mantissa).
#[inline]
fn q20_to_f64(q: u64) -> f64 {
    q as f64 / (1u64 << 20) as f64
}

fn validate_exact_vector(codes: &[i16], norm_q20: u64) -> Result<()> {
    if norm_q20 >= NORM_Q20_LIMIT {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector norm_q20 must be < 2^40, got {norm_q20}"
        )));
    }
    if let Some(&c) = codes.iter().find(|&&c| i64::from(c).abs() > S_REF) {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector code {c} outside [-{S_REF}, {S_REF}]"
        )));
    }
    // Ingest contract: the row is a quantized unit vector, so its squared norm obeys the same
    // bound as ingest (the integer Dot / L2 map sizes its shift and its 32-bit record field from it).
    let u_sq: u64 = codes
        .iter()
        .map(|&c| (i64::from(c) * i64::from(c)) as u64)
        .sum();
    if u_sq > u_sq_bound(codes.len()) {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector squared norm {u_sq} exceeds the unit-vector bound {} for dim {}",
            u_sq_bound(codes.len()),
            codes.len()
        )));
    }
    // Ingest contract: `norm_q20 == 0` exactly for the zero vector, whose codes are all zero
    // (a nonzero vector always has a code of magnitude >= S_REF / sqrt(dim) > 0.5).
    if (norm_q20 == 0) != codes.iter().all(|&c| c == 0) {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector norm_q20 must be 0 exactly when all codes are 0, got norm_q20 {norm_q20}"
        )));
    }
    Ok(())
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
    pub parallel: bool,
    /// Also return the rest of the `k`-th exact key's tie class.
    pub with_ties: bool,
    /// Total hit cap with `with_ties` (must be `> k`); rejected without it.
    pub max_results: Option<usize>,
}

impl SearchOptions {
    /// Parse `with_ties` / `max_results` into a [`TiePolicy`] (the only place it happens).
    ///
    /// # Errors
    /// `InvalidParameter` for `max_results` without `with_ties`, or `max_results <= k`.
    pub fn tie_policy(&self) -> Result<TiePolicy> {
        match (self.with_ties, self.max_results) {
            (false, None) => Ok(TiePolicy::Cut),
            (false, Some(_)) => Err(UltrafineError::InvalidParameter(
                "max_results requires with_ties=true (without ties the cap is k)".to_string(),
            )),
            (true, None) => Ok(TiePolicy::IncludeAll),
            (true, Some(m)) if m > self.k => Ok(TiePolicy::IncludeUpTo(m)),
            (true, Some(m)) => Err(UltrafineError::InvalidParameter(format!(
                "max_results ({m}) must be greater than k ({}) to include any tie",
                self.k
            ))),
        }
    }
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
            parallel: true,
            with_ties: false,
            max_results: None,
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

/// One hit of [`VerifiedStore::search_sparse`].
#[derive(Debug, Clone, PartialEq)]
pub struct SparseSearchHit {
    pub id: String,
    pub doc_id: Option<String>,
    /// Exact integer score `Σ q_j·w_j` (> 0).
    pub score: u64,
    pub payload: Value,
}

/// Response of [`VerifiedStore::search_sparse`]: hits ordered by (score desc, id asc).
#[derive(Debug, Clone)]
pub struct SparseSearchResult {
    pub hits: Vec<SparseSearchHit>,
    pub stats: SparseSearchStats,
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

/// Runtime observability metrics and storage footprint summary (`stats()`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoreStats {
    pub name: String,
    pub count: usize,
    pub total_slots: usize,
    pub tombstones: usize,
    pub tombstone_ratio: f64,
    pub dim: Option<usize>,
    pub metric: Metric,
    pub gen_id: u64,
    pub last_seq: u64,
    pub wal_bytes: u64,
    pub wal_ops: usize,
    pub is_mmap: bool,
    pub is_payload_disk_backed: bool,
    pub quantized_ram_bytes: usize,
    pub exact_store_bytes: usize,
    pub payload_disk_bytes: u64,
    pub indexed_fields: Vec<(String, FieldIndexType)>,
    pub total_queries: u64,
    pub total_candidates_scanned: u64,
    pub total_exact_reads: u64,
    pub total_pruned: u64,
    pub overall_pruning_ratio: f64,
    /// Live records carrying an `expires_at_ms` key.
    pub ttl_records: usize,
    /// Records expired at the store clock's `now` but not yet purged: hidden from every read
    /// and excluded from `count`, but still occupying slots (`count + tombstones +
    /// expired_unpurged == total_slots`).
    pub expired_unpurged: usize,
}

/// Outcome of one on-disk check in a [`VerifyReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    /// Checked and intact.
    Ok,
    /// Checked and found damaged (checksum, framing, structure or JSON).
    Corrupt,
    /// A file the store needs is absent.
    Missing,
    /// Not checked (nothing persisted yet, or an earlier failure made it impossible).
    Unchecked,
}

/// One file-level result of [`VerifiedStore::verify`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileCheck {
    /// Path relative to the store directory (e.g. `gen_000002/payloads.bin`).
    pub file: String,
    pub status: CheckStatus,
    /// Human-readable detail: what was checked, or the first errors found.
    pub detail: String,
}

/// Offline integrity report over a store directory (see [`VerifiedStore::verify`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyReport {
    /// Manifest `format_version` (`None` for legacy root layouts or an unreadable manifest).
    pub format_version: Option<u32>,
    /// Active generation (`None` for legacy root layouts or an unreadable manifest).
    pub gen_id: Option<u64>,
    pub checks: Vec<FileCheck>,
    /// Payload frames whose length, CRC32 and JSON were re-checked.
    pub payload_frames_checked: usize,
    /// 64 KiB blocks re-hashed against `checksums.bin`.
    pub blocks_checked: usize,
    /// Intact WAL frames after the checkpoint.
    pub wal_frames: usize,
    /// The WAL ends in a torn frame (a crash artifact; truncated on the next writable open).
    pub wal_torn_tail: bool,
}

impl VerifyReport {
    /// `true` when no check reported [`CheckStatus::Corrupt`] or [`CheckStatus::Missing`].
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.checks
            .iter()
            .all(|c| matches!(c.status, CheckStatus::Ok | CheckStatus::Unchecked))
    }
}

/// Error messages kept per file in a [`VerifyReport`] (the total count is always reported).
const VERIFY_MAX_ERRORS: usize = 8;

fn check_from_err(file: String, err: &UltrafineError) -> FileCheck {
    let status = match err {
        UltrafineError::Io(e) if e.kind() == io::ErrorKind::NotFound => CheckStatus::Missing,
        _ => CheckStatus::Corrupt,
    };
    FileCheck {
        file,
        status,
        detail: err.to_string(),
    }
}

fn verify_block_checksums(gen_dir: &Path, prefix: &str, report: &mut VerifyReport) {
    let sidecar = format!("{prefix}{}", checksum::CHECKSUMS_FILE);
    let table = match checksum::read_checksums(gen_dir) {
        Ok(Some(t)) => t,
        Ok(None) => {
            report.checks.push(FileCheck {
                file: sidecar,
                status: CheckStatus::Unchecked,
                detail: "generation predates block checksums; the next checkpoint writes them"
                    .to_string(),
            });
            return;
        }
        Err(e) => {
            report.checks.push(check_from_err(sidecar, &e));
            return;
        }
    };
    let total_blocks: usize = table.files.iter().map(|f| f.block_crcs.len()).sum();
    report.checks.push(FileCheck {
        file: sidecar,
        status: CheckStatus::Ok,
        detail: format!(
            "{} files, {total_blocks} blocks of {} bytes",
            table.files.len(),
            table.block_bytes
        ),
    });
    for name in checksum::COVERED_FILES {
        if gen_dir.join(name).exists() && !table.files.iter().any(|f| f.name == name) {
            report.checks.push(FileCheck {
                file: format!("{prefix}{name}#blocks"),
                status: CheckStatus::Corrupt,
                detail: "file present but not covered by checksums.bin".to_string(),
            });
        }
    }
    for f in &table.files {
        let file = format!("{prefix}{}#blocks", f.name);
        let path = gen_dir.join(&f.name);
        match checksum::check_blocks(&path, f, table.block_bytes, 0, usize::MAX) {
            Err(e) => report.checks.push(check_from_err(file, &e)),
            Ok(bc) => {
                report.blocks_checked += bc.blocks_checked;
                report.checks.push(if bc.bad_blocks.is_empty() {
                    FileCheck {
                        file,
                        status: CheckStatus::Ok,
                        detail: format!("{} blocks CRC32 verified", bc.blocks_checked),
                    }
                } else {
                    let shown: Vec<String> = bc
                        .bad_blocks
                        .iter()
                        .take(VERIFY_MAX_ERRORS)
                        .map(|b| format!("{b} (byte {})", *b as u64 * table.block_bytes as u64))
                        .collect();
                    FileCheck {
                        file,
                        status: CheckStatus::Corrupt,
                        detail: format!(
                            "{} of {} blocks differ: {}",
                            bc.bad_blocks.len(),
                            bc.blocks_checked,
                            shown.join(", ")
                        ),
                    }
                });
            }
        }
    }
}

/// Resume point for [`VerifiedStore::scrub`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubCursor {
    /// Generation the cursor belongs to; a different active generation restarts the scrub.
    pub gen_id: u64,
    /// Index into the generation's checksummed files.
    pub file: usize,
    /// Next block of that file.
    pub block: usize,
}

/// A damaged block or file found by [`VerifiedStore::scrub`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubIssue {
    /// Path relative to the store directory.
    pub file: String,
    /// Damaged block index (`None` when the whole file is unreadable or has the wrong length).
    pub block: Option<usize>,
    pub detail: String,
}

/// Result of one budgeted [`VerifiedStore::scrub`] step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubProgress {
    /// Generation scrubbed (`0` when nothing is checkpointed).
    pub gen_id: u64,
    /// `false` when the generation has no `checksums.bin` (nothing to scrub).
    pub has_checksums: bool,
    /// The passed cursor belonged to an older generation, so this step started over.
    pub restarted: bool,
    pub blocks_checked: usize,
    pub bytes_checked: u64,
    pub issues: Vec<ScrubIssue>,
    /// Where to resume; `None` once the whole generation has been scrubbed.
    pub next: Option<ScrubCursor>,
}

/// Read-only integrity scan of a store directory. Never writes, never repairs, and keeps
/// going past failures so every damaged file is reported. The caller provides exclusion
/// against concurrent checkpoints (a shared `.lock` or the store's own read guard).
fn verify_dir_unlocked(dir: &Path) -> Result<VerifyReport> {
    if !dir.is_dir() {
        return Err(UltrafineError::Io(io::Error::new(
            io::ErrorKind::NotFound,
            format!("store directory '{}' does not exist", dir.display()),
        )));
    }
    let mut report = VerifyReport {
        format_version: None,
        gen_id: None,
        checks: Vec::new(),
        payload_frames_checked: 0,
        blocks_checked: 0,
        wal_frames: 0,
        wal_torn_tail: false,
    };

    let has_manifest = dir.join("manifest.json").exists();
    let (state_dir, prefix, manifest) = if has_manifest {
        match read_manifest(dir) {
            Ok(m) => {
                report.format_version = Some(m.format_version);
                report.gen_id = Some(m.gen_id);
                report.checks.push(FileCheck {
                    file: "manifest.json".to_string(),
                    status: CheckStatus::Ok,
                    detail: format!(
                        "format_version {}, gen {}, last_seq {}",
                        m.format_version, m.gen_id, m.last_seq
                    ),
                });
                let gen = gen_dir_name(m.gen_id);
                (dir.join(&gen), format!("{gen}/"), Some(m))
            }
            Err(e) => {
                report
                    .checks
                    .push(check_from_err("manifest.json".to_string(), &e));
                return Ok(report);
            }
        }
    } else if dir.join("store_state.json").exists() {
        (dir.to_path_buf(), String::new(), None)
    } else {
        report.checks.push(FileCheck {
            file: "manifest.json".to_string(),
            status: CheckStatus::Unchecked,
            detail: "nothing persisted yet".to_string(),
        });
        return Ok(report);
    };

    let unchecked = |file: &str, why: &str| FileCheck {
        file: format!("{prefix}{file}"),
        status: CheckStatus::Unchecked,
        detail: why.to_string(),
    };

    match read_store_state(&state_dir) {
        Err(e) => {
            report
                .checks
                .push(check_from_err(format!("{prefix}store_state.json"), &e));
            let why = "store_state.json unreadable";
            report.checks.push(unchecked("payloads.bin", why));
            report.checks.push(unchecked("index.ufv", why));
        }
        Ok(state) => {
            let n_slots = state.slot_to_id.len();
            let live = state.tombstones.iter().filter(|t| !**t).count();
            report.checks.push(FileCheck {
                file: format!("{prefix}store_state.json"),
                status: CheckStatus::Ok,
                detail: format!("{n_slots} slots, {live} live"),
            });

            // Payload log: every frame's length prefix, CRC32 and JSON.
            let payload_file = format!("{prefix}payloads.bin");
            match state.payload_spans {
                None => report.checks.push(FileCheck {
                    file: format!("{prefix}store_state.json#payloads"),
                    status: CheckStatus::Ok,
                    detail: "payloads inline in store_state.json (legacy)".to_string(),
                }),
                Some(spans) => {
                    match PayloadStore::open_disk(&state_dir.join("payloads.bin"), spans) {
                        Err(e) => report.checks.push(check_from_err(payload_file, &e)),
                        Ok(store) => {
                            let (checked, errors, total) =
                                store.verify_disk_frames(VERIFY_MAX_ERRORS);
                            report.payload_frames_checked = checked;
                            report.checks.push(if total == 0 {
                                FileCheck {
                                    file: payload_file,
                                    status: CheckStatus::Ok,
                                    detail: format!("{checked} frames, CRC32 + JSON verified"),
                                }
                            } else {
                                FileCheck {
                                    file: payload_file,
                                    status: CheckStatus::Corrupt,
                                    detail: format!(
                                        "{total} of {checked} frames corrupt: {}",
                                        errors.join("; ")
                                    ),
                                }
                            });
                        }
                    }
                }
            }

            // Vector index: header, layout sizes and slot count (bytes are covered by checksums.bin).
            let index_file = format!("{prefix}index.ufv");
            if state.dim.is_some() && state_dir.join("index.ufv").exists() {
                match VerifiedIndex::load(&state_dir, true) {
                    Err(e) => report.checks.push(check_from_err(index_file, &e)),
                    Ok(idx) if idx.len() != n_slots => report.checks.push(FileCheck {
                        file: index_file,
                        status: CheckStatus::Corrupt,
                        detail: format!(
                            "index has {} docs, store_state.json has {n_slots} slots",
                            idx.len()
                        ),
                    }),
                    Ok(idx) => report.checks.push(FileCheck {
                        file: index_file,
                        status: CheckStatus::Ok,
                        detail: format!(
                            "{} docs; header and layout sizes verified (vector bytes: see #blocks)",
                            idx.len()
                        ),
                    }),
                }
            } else if n_slots > 0 {
                report.checks.push(FileCheck {
                    file: index_file,
                    status: CheckStatus::Missing,
                    detail: format!("store_state.json has {n_slots} slots but no index.ufv"),
                });
            }
        }
    }

    // Block checksums: every byte of every generation file, including UFV3 vector data.
    if manifest.is_some() {
        verify_block_checksums(&state_dir, &prefix, &mut report);
    }

    // WAL tail: header, every frame's CRC32, sequence monotonicity and op decoding.
    if let Some(m) = manifest {
        let wal_path = dir.join(&m.wal_file);
        match replay_wal_with(&wal_path, m.gen_id, m.last_seq, false) {
            Ok(r) => {
                report.wal_frames = r.ops.len();
                report.wal_torn_tail = r.truncated_tail;
                report.checks.push(FileCheck {
                    file: m.wal_file.clone(),
                    status: CheckStatus::Ok,
                    detail: if r.truncated_tail {
                        format!(
                            "{} frames, last_seq {}; torn tail (truncated on next writable open)",
                            r.ops.len(),
                            r.last_seq
                        )
                    } else {
                        format!("{} frames, last_seq {}", r.ops.len(), r.last_seq)
                    },
                });
            }
            Err(UltrafineError::CorruptWal(msg)) if !wal_path.exists() => {
                report.checks.push(FileCheck {
                    file: m.wal_file.clone(),
                    status: CheckStatus::Missing,
                    detail: msg,
                });
            }
            Err(e) => report.checks.push(check_from_err(m.wal_file.clone(), &e)),
        }
    }
    Ok(report)
}

#[derive(Default)]
struct SearchTelemetry {
    total_queries: AtomicU64,
    total_candidates_scanned: AtomicU64,
    total_exact_reads: AtomicU64,
    total_pruned: AtomicU64,
}

impl SearchTelemetry {
    fn record(&self, cert: &SearchCertificate) {
        self.total_queries.fetch_add(1, Ordering::Relaxed);
        self.total_candidates_scanned
            .fetch_add(cert.total_docs as u64, Ordering::Relaxed);
        self.total_exact_reads
            .fetch_add(cert.exact_reads_performed as u64, Ordering::Relaxed);
        self.total_pruned
            .fetch_add(cert.pruned_count as u64, Ordering::Relaxed);
    }
}

#[derive(Serialize)]
struct PersistedStoreStateRef<'a> {
    name: &'a str,
    metric: Metric,
    dim: Option<usize>,
    slot_to_id: &'a [Option<String>],
    slot_to_doc_id: &'a [Option<String>],
    payload_spans: &'a [Option<PayloadSpan>],
    doc_norms_q20: &'a [u64],
    tombstones: &'a [bool],
    indexed_fields: &'a [(String, FieldIndexType)],
    expiries: &'a [(u32, u64)],
    /// Terms in `sparse.bin` (absent file and field when 0).
    #[serde(skip_serializing_if = "is_zero_u64")]
    sparse_nnz: u64,
}

#[derive(Deserialize)]
struct PersistedStoreState {
    name: String,
    metric: Metric,
    dim: Option<usize>,
    slot_to_id: Vec<Option<String>>,
    slot_to_doc_id: Vec<Option<String>>,
    #[serde(default)]
    payload_spans: Option<Vec<Option<PayloadSpan>>>,
    #[serde(default)]
    payloads: Vec<Value>,
    doc_norms_q20: Vec<u64>,
    tombstones: Vec<bool>,
    #[serde(default)]
    indexed_fields: Vec<(String, FieldIndexType)>,
    /// `(slot, expires_at_ms)` for live slots; `None` in pre-TTL states (rebuilt by a scan).
    #[serde(default)]
    expiries: Option<Vec<(u32, u64)>>,
    #[serde(default)]
    sparse_nnz: u64,
}

/// The stored scale wins; a different requested one is an error (it would silently change the
/// meaning of every stored weight). A store without one adopts the requested scale.
fn resolve_sparse_scale(stored: Option<u32>, requested: Option<u32>) -> Result<Option<u32>> {
    match (stored, requested) {
        (Some(a), Some(b)) if a != b => Err(UltrafineError::InvalidParameter(format!(
            "sparse_scale {b} conflicts with the store's persisted scale {a}"
        ))),
        (Some(a), _) => Ok(Some(a)),
        (None, r) => Ok(r),
    }
}

fn is_zero_u64(x: &u64) -> bool {
    *x == 0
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
    payloads: PayloadStore,
    meta_index: MetadataIndex,
    /// Q20.20 norms: the persisted integer truth.
    doc_norms_q20: Vec<u64>,
    /// Runtime `{N_d, U_d}` stream of the integer Dot / L2 map (built from `doc_norms_q20` and
    /// the index's persisted `u_sq`; never persisted itself).
    doc_recs: Vec<DocRec>,
    /// Running maximum of `doc_norms_q20` (an upper bound after deletes; exact after reloads).
    max_norm_q20: u64,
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
    closed: bool,
    read_only: bool,
    metadata: BTreeMap<String, String>,
    /// Slot-layout identity for [`ListCursor`]: fresh at construction/open and re-drawn
    /// whenever slots are renumbered (`compact`, `clear`).
    layout_epoch: u64,
    /// Records carrying the reserved `expires_at_ms` payload key (TTL as data).
    expiry: ExpiryIndex,
    clock: Arc<dyn Clock>,
    /// Read-only handles: bytes of the generation WAL reflected in memory (header + applied
    /// frames), i.e. the prefix `backup` copies. `None` for writers (they flush and copy the
    /// whole file) and for the legacy layout.
    applied_wal_len: Option<u64>,
    /// Per-slot sparse rows (empty rows for slots without one) and their postings.
    sparse: SparseIndex,
    /// The collection's float → `u16` sparse weight scale, persisted in the manifest.
    sparse_scale: Option<u32>,
    /// WAL durability shared outside the lock: group-commit leader sync and poisoning.
    wal_sync: Arc<WalSync>,
    /// `GroupCommit`: the last seq this call appended, to be made durable after unlocking.
    pending_sync: Option<u64>,
}

struct RankedHit {
    slot: usize,
    id: String,
    doc_id: Option<String>,
    score: f64,
    raw_score: f64,
    /// The exact integer behind `score` / `raw_score` (`score_threshold` compares this).
    exact: ExactScore,
}

/// What a presented score is a rounding of. Equal values are an exact tie.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ExactScore {
    /// Cosine: the exact `INT16`-ref dot `D` (value `D / S_REF^2`; `0` for a zero vector).
    Cosine(i64),
    /// Dot: `P = N_q N_d D`, score `P / (S_REF^2 2^40)`.
    Dot(i128),
    /// L2: `num = S_REF^2 2^40 dist^2 >= 0`.
    L2(u128),
}

impl RankedHit {
    /// `score >= t` (or `raw_score >= t`), decided exactly for Dot / L2.
    fn passes(&self, t: f64, on_raw: bool) -> bool {
        match self.exact {
            ExactScore::Cosine(d) => {
                threshold::cosine_at_least(d, t, if on_raw { -1.0 } else { 0.0 })
            }
            ExactScore::Dot(p) => threshold::dot_at_least(p, t),
            ExactScore::L2(num) if on_raw => threshold::l2_dist_at_least(num, t),
            ExactScore::L2(num) => threshold::l2_score_at_least(num, t),
        }
    }
}

/// Thread-safe (`Send + Sync`) mutable vector store over `VerifiedIndex`.
pub struct VerifiedStore {
    inner: RwLock<StoreInner>,
    telemetry: SearchTelemetry,
    /// Process that opened the handle: a forked child never syncs an inherited WAL on drop.
    owner_pid: u32,
}

impl Drop for VerifiedStore {
    /// Best-effort sync of a still-open writer's WAL (`Batched` / `None` / `GroupCommit` tails),
    /// skipped in a forked child and on a poisoned store. Errors are ignored: call
    /// [`VerifiedStore::close`] to observe them.
    fn drop(&mut self) {
        if std::process::id() != self.owner_pid {
            return;
        }
        let inner = self.inner.get_mut().unwrap_or_else(PoisonError::into_inner);
        if inner.wal_sync.check().is_ok() {
            if let Some(wal) = inner.wal.as_mut() {
                let _ = wal.flush();
            }
        }
    }
}

/// `0` for a subnormal, else `x`. Decided on the bits, so a thread whose FPU flushes or ignores
/// subnormals (FTZ / DAZ, set by a `-ffast-math` library in the same process) computes the same
/// operands as a default thread. Every other value on the boundary path is normal or rounds to
/// code `0` in both modes (`tests/component_ftz.rs`).
#[inline]
fn flush_subnormal_f32(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0
    } else {
        x
    }
}

/// [`flush_subnormal_f32`] for `f64`.
#[inline]
fn flush_subnormal_f64(x: f64) -> f64 {
    if x.is_subnormal() {
        0.0
    } else {
        x
    }
}

fn prepare_unit_f32_padded(v: &[f32], padded_dim: usize) -> Result<(Vec<i16>, u64)> {
    validate_finite_f32(v)?;
    let mut sq = 0.0f64;
    for &x in v {
        // A normal f32 squared is a normal f64 (>= 2^-252): no flush needed after the product.
        let xd = flush_subnormal_f32(x) as f64;
        sq += xd * xd;
    }
    let norm = sq.sqrt();
    let norm_q20 = norm_to_q20(norm)?;
    let mut padded_i16 = vec![0i16; padded_dim];
    if norm == 0.0 {
        return Ok((padded_i16, 0));
    }
    let scale = S_REF as f64;
    for (dst, &x) in padded_i16.iter_mut().zip(v.iter()) {
        let unit = ((flush_subnormal_f32(x) as f64) / norm) as f32;
        let scaled = (unit.clamp(-1.0, 1.0) as f64 * scale).round_ties_even() as i64;
        *dst = scaled.clamp(-S_REF, S_REF) as i16;
    }
    Ok((padded_i16, norm_q20))
}

fn prepare_unit_f64_padded(v: &[f64], padded_dim: usize) -> Result<(Vec<i16>, u64)> {
    validate_finite_f64(v)?;
    let mut sq = 0.0f64;
    for &x in v {
        let x = flush_subnormal_f64(x);
        sq += flush_subnormal_f64(x * x);
    }
    let norm = sq.sqrt();
    let norm_q20 = norm_to_q20(norm)?;
    let mut padded_i16 = vec![0i16; padded_dim];
    if norm == 0.0 {
        return Ok((padded_i16, 0));
    }
    let scale = S_REF as f64;
    for (dst, &x) in padded_i16.iter_mut().zip(v.iter()) {
        let unit = (flush_subnormal_f64(x) / norm).clamp(-1.0, 1.0);
        let scaled = (unit * scale).round_ties_even() as i64;
        *dst = scaled.clamp(-S_REF, S_REF) as i16;
    }
    Ok((padded_i16, norm_q20))
}

/// One store slot's map record. Store rows are quantized unit vectors, so
/// `U_d <= u_sq_bound(dim) < 2^32` (ingest guarantees it, `upsert_exact` enforces it).
fn doc_rec(norm_q20: u64, u_sq: u64) -> DocRec {
    DocRec {
        norm_q20,
        u_sq: u32::try_from(u_sq).expect("store rows obey u_sq_bound(dim) < 2^32"),
    }
}

/// The runtime `DocRec` stream and norm maximum for persisted norms over `index`.
fn doc_recs(q20: &[u64], index: Option<&VerifiedIndex>) -> (Vec<DocRec>, u64) {
    let recs = match index {
        Some(idx) => q20
            .iter()
            .enumerate()
            .map(|(slot, &n)| doc_rec(n, idx.u_sq(slot)))
            .collect(),
        None => Vec::new(),
    };
    (recs, q20.iter().copied().max().unwrap_or(0))
}

fn temp_state_path(target: &Path) -> PathBuf {
    let id = STATE_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    target.with_file_name(format!(".store_state.json.tmp.{pid}.{id}"))
}

impl StoreInner {
    /// Install compacted norms; `self.index` must already be the matching index.
    fn set_norms(&mut self, q20: Vec<u64>) {
        (self.doc_recs, self.max_norm_q20) = doc_recs(&q20, self.index.as_ref());
        self.doc_norms_q20 = q20;
    }

    /// Exact stored vector of a live `slot` (unpadded codes + norm).
    fn exact_vector(&self, slot: usize, scratch: &mut Vec<i16>) -> ExactVector {
        let idx = self.index.as_ref().expect("live slot implies an index");
        let dim = self.dim.expect("live slot implies a dimension");
        scratch.resize(idx.padded_dim(), 0);
        let codes = idx.exact_doc_slice(slot, scratch)[..dim].to_vec();
        ExactVector {
            codes,
            norm_q20: self.doc_norms_q20[slot],
        }
    }

    /// Single choke point for every mutation: rejects writes once the store is closed.
    /// Also rejects writes on stores opened with [`VerifiedStore::open_readonly`].
    /// Slot of `id` if it is live and not expired at the store clock's `now`.
    fn visible_slot(&self, id: &str) -> Option<usize> {
        let &slot = self.id_to_slot.get(id)?;
        (!self.expiry.is_expired(slot, self.clock.now_ms())).then_some(slot)
    }

    fn visible_count(&self) -> usize {
        self.live_count - self.expiry.expired_count(self.clock.now_ms())
    }

    /// Expired-but-unpurged slots at `now`, or `None` when none (the fast path).
    fn expired_now(&self) -> Option<RoaringBitmap> {
        self.expiry.expired_bitmap(self.clock.now_ms())
    }

    fn ensure_writable(&self) -> Result<()> {
        self.wal_sync.check()?;
        if self.closed {
            return Err(UltrafineError::StoreClosed {
                name: self.name.clone(),
            });
        }
        if self.read_only {
            return Err(UltrafineError::ReadOnlyStore {
                name: self.name.clone(),
            });
        }
        Ok(())
    }

    fn ensure_dim_and_index(&mut self, dim: usize) -> Result<()> {
        if self.dim.is_some() {
            return Ok(());
        }
        let _ = padded_dim_for(dim)?;
        let idx = if self.use_mmap && !self.read_only {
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

    fn tombstone_slot(&mut self, slot: usize) -> Result<()> {
        debug_assert!(!self.tombstones[slot]);
        let old_payload = if self.meta_index.has_fields() {
            Some(self.payloads.read_value(slot)?)
        } else {
            None
        };
        self.meta_index.remove_slot(slot, old_payload.as_ref());
        self.expiry.remove(slot);
        self.tombstones[slot] = true;
        self.live_count -= 1;
        self.payloads.clear_slot(slot);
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
        Ok(())
    }

    fn insert_slot(
        &mut self,
        id: String,
        doc_id: Option<String>,
        padded_i16: &[i16],
        norm_q20: u64,
        payload: Value,
        sparse: Option<&SparseVector>,
    ) -> Result<()> {
        if let Some(&old_slot) = self.id_to_slot.get(&id) {
            self.tombstone_slot(old_slot)?;
        }
        let index = self.index.as_mut().expect("index initialized");
        let slot = index.push_i16_padded(padded_i16);
        let rec = doc_rec(norm_q20, index.u_sq(slot));
        self.slot_to_id.push(Some(id.clone()));
        self.slot_to_doc_id.push(doc_id.clone());
        self.id_to_slot.insert(id, slot);
        if let Some(did) = doc_id {
            self.doc_id_to_slots.entry(did).or_default().push(slot);
        }
        self.meta_index.insert_slot(slot, &payload);
        self.expiry.set(slot, expiry_of(&payload));
        self.payloads.push(payload);
        self.max_norm_q20 = self.max_norm_q20.max(norm_q20);
        self.doc_norms_q20.push(norm_q20);
        self.doc_recs.push(rec);
        self.tombstones.push(false);
        self.sparse.push_row(sparse);
        self.live_count += 1;
        Ok(())
    }

    fn save_gen_files(&self, gen_dir: &Path) -> Result<Vec<Option<PayloadSpan>>> {
        fs::create_dir_all(gen_dir)?;
        if let Some(ref idx) = self.index {
            idx.save(gen_dir)?;
        }
        let slots_to_write: Vec<Option<usize>> = (0..self.tombstones.len())
            .map(|s| (!self.tombstones[s]).then_some(s))
            .collect();
        let spans = self
            .payloads
            .write_generation(&slots_to_write, &gen_dir.join("payloads.bin"))?;
        let indexed_fields = self.meta_index.schema();
        write_store_state_json(
            gen_dir,
            &self.name,
            self.metric,
            self.dim,
            &self.slot_to_id,
            &self.slot_to_doc_id,
            &spans,
            &self.doc_norms_q20,
            &self.tombstones,
            &indexed_fields,
            &self.expiry.entries(),
            &self.sparse,
        )?;
        checksum::write_checksums(gen_dir)?;
        sync_dir(gen_dir)?;
        Ok(spans)
    }

    fn write_generation_snapshot(
        &self,
        dir: &Path,
        old_gen: u64,
    ) -> Result<(u64, Vec<Option<PayloadSpan>>, WalWriter)> {
        fs::create_dir_all(dir)?;
        let next_gen = old_gen + 1;
        let gen_dir = dir.join(gen_dir_name(next_gen));
        let spans = self.save_gen_files(&gen_dir)?;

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
            metadata: self.metadata.clone(),
            sparse_scale: self.sparse_scale,
        };
        write_manifest_atomic(dir, &manifest)?;
        Ok((next_gen, spans, new_wal))
    }

    fn checkpoint_to_dir(&mut self, dir: &Path, is_primary_dir: bool) -> Result<()> {
        let old_gen = if is_primary_dir {
            self.gen_id
        } else if dir.join("manifest.json").exists() {
            read_manifest(dir)?.gen_id
        } else {
            0
        };
        let (next_gen, spans, new_wal) = self.write_generation_snapshot(dir, old_gen)?;
        let gen_dir = dir.join(gen_dir_name(next_gen));

        if is_primary_dir {
            if self.use_mmap && self.index.is_some() {
                drop(self.index.take());
                self.index = Some(VerifiedIndex::load(&gen_dir, true)?);
            }
            self.payloads = PayloadStore::open_disk(&gen_dir.join("payloads.bin"), spans)?;
            self.gen_id = next_gen;
            self.install_wal(new_wal)?;
        }

        cleanup_previous_gen(dir, old_gen);
        Ok(())
    }

    fn checkpoint_inner(&mut self) -> Result<()> {
        self.ensure_writable()?;
        let Some(dir) = self.persist_dir.clone() else {
            return Ok(());
        };
        // A failed checkpoint may have switched the manifest but not the writer: poison.
        self.checkpoint_to_dir(&dir, true)
            .map_err(|e| self.wal_sync.poison(e))
    }

    /// Sync the WAL now (any policy), poisoning the store on failure.
    fn sync_wal(&mut self) -> Result<()> {
        let Some(wal) = self.wal.as_mut() else {
            return Ok(());
        };
        if let Err(e) = wal.flush() {
            return Err(self.wal_sync.poison(e));
        }
        self.wal_sync.mark_durable(self.last_seq);
        Ok(())
    }

    /// Start appending to `wal` (everything up to `last_seq` is durable: a fresh generation
    /// or a synced replay). `GroupCommit` keeps a second handle for syncing outside the lock.
    fn install_wal(&mut self, wal: WalWriter) -> Result<()> {
        let file = match self.config.fsync_policy {
            FsyncPolicy::GroupCommit => Some(wal.try_clone_file()?),
            _ => None,
        };
        self.wal_sync.reset(file, self.last_seq);
        self.wal = Some(wal);
        Ok(())
    }

    /// Persist `self.metadata` per the rule documented on `VerifiedStore::set_metadata`.
    fn persist_metadata(&mut self) -> Result<()> {
        let Some(dir) = self.persist_dir.clone() else {
            return Ok(());
        };
        if dir.join("manifest.json").exists() {
            let mut manifest = read_manifest(&dir)?;
            manifest.metadata = self.metadata.clone();
            return write_manifest_atomic(&dir, &manifest);
        }
        if self.auto_persist {
            self.checkpoint_inner()
        } else {
            Ok(())
        }
    }

    fn record_wal_ops(&mut self, ops: &[WalOp]) -> Result<()> {
        self.ensure_writable()?;
        if !self.auto_persist || self.persist_dir.is_none() {
            return Ok(());
        }
        if self.wal.is_none() {
            return self.checkpoint_inner();
        }
        let (appended, should_ckpt) = {
            let wal = self.wal.as_mut().expect("wal checked above");
            (wal.append_batch(ops), wal.should_checkpoint(&self.config))
        };
        // Memory is already mutated: a failed write or sync leaves it ahead of the disk.
        let last_seq = appended.map_err(|e| self.wal_sync.poison(e))?;
        self.last_seq = last_seq;
        if self.config.fsync_policy == FsyncPolicy::GroupCommit {
            self.wal_sync.note_appended(last_seq);
            self.pending_sync = Some(last_seq);
        }
        if should_ckpt {
            self.checkpoint_inner()?;
        }
        Ok(())
    }

    fn maybe_auto_compact(&mut self) -> Result<()> {
        let Some(ratio) = self.config.auto_compact_tombstone_ratio else {
            return Ok(());
        };
        let total = self.tombstones.len();
        let dead = total.saturating_sub(self.live_count);
        if total > 0 && (dead as f64 / total as f64) >= ratio {
            self.compact_inner()?;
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
                sparse,
            } => {
                let payload: Value = serde_json::from_slice(&payload_json).map_err(|e| {
                    UltrafineError::CorruptWal(format!("invalid WAL payload JSON: {e}"))
                })?;
                let raw_dim = vec.dim();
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
                    WalVector::ExactI16 { codes, norm_q20 } => {
                        validate_exact_vector(codes, *norm_q20)
                            .map_err(|e| UltrafineError::CorruptWal(e.to_string()))?;
                        let mut padded = vec![0i16; padded_dim];
                        padded[..codes.len()].copy_from_slice(codes);
                        (padded, *norm_q20)
                    }
                };
                self.ensure_dim_and_index(raw_dim)?;
                self.insert_slot(id, doc_id, &padded_i16, norm, payload, sparse.as_ref())?;
            }
            WalOp::Delete { id } => {
                if let Some(&slot) = self.id_to_slot.get(&id) {
                    self.tombstone_slot(slot)?;
                }
            }
            WalOp::UpdatePayload { id, payload_json } => {
                let payload: Value = serde_json::from_slice(&payload_json).map_err(|e| {
                    UltrafineError::CorruptWal(format!("invalid WAL payload JSON: {e}"))
                })?;
                if let Some(&slot) = self.id_to_slot.get(&id) {
                    if self.meta_index.has_fields() {
                        let old_payload = self.payloads.read_value(slot)?;
                        self.meta_index.update_slot(slot, &old_payload, &payload);
                    }
                    self.expiry.set(slot, expiry_of(&payload));
                    self.payloads.set(slot, payload);
                }
            }
            WalOp::Clear => self.clear_state()?,
        }
        Ok(())
    }

    /// Drop every record (keeping `dim`, metric, schema and metadata).
    fn clear_state(&mut self) -> Result<()> {
        let dim = self.dim;
        self.index = None;
        self.slot_to_id.clear();
        self.slot_to_doc_id.clear();
        self.id_to_slot.clear();
        self.doc_id_to_slots.clear();
        self.payloads.clear();
        self.meta_index.clear_data();
        self.expiry.clear();
        self.doc_recs.clear();
        self.doc_norms_q20.clear();
        self.max_norm_q20 = 0;
        self.tombstones.clear();
        self.sparse.clear();
        self.layout_epoch = fresh_layout_epoch();
        self.live_count = 0;
        self.dim = None;
        if let Some(d) = dim {
            self.ensure_dim_and_index(d)?;
        }
        Ok(())
    }

    fn compact_inner(&mut self) -> Result<()> {
        // A failure part-way leaves the slot maps half-rebuilt (and maybe a new manifest).
        self.compact_unpoisoned()
            .map_err(|e| self.wal_sync.poison(e))
    }

    fn compact_unpoisoned(&mut self) -> Result<()> {
        let Some(old_idx) = self.index.take() else {
            return Ok(());
        };
        self.layout_epoch = fresh_layout_epoch();
        let n_slots = old_idx.len();
        let mut live_slots = Vec::with_capacity(self.live_count);
        let mut new_slot_to_id = Vec::with_capacity(self.live_count);
        let mut new_slot_to_doc_id = Vec::with_capacity(self.live_count);
        let mut new_id_to_slot = HashMap::with_capacity(self.live_count);
        let mut new_doc_id_to_slots: HashMap<String, Vec<usize>> = HashMap::new();
        let mut new_norms = Vec::with_capacity(self.live_count);

        for old_slot in 0..n_slots {
            if self.tombstones[old_slot] {
                continue;
            }
            let new_slot = live_slots.len();
            live_slots.push(old_slot);
            let id = self.slot_to_id[old_slot]
                .clone()
                .expect("live slot must have id");
            let doc_id = self.slot_to_doc_id[old_slot].clone();
            new_id_to_slot.insert(id.clone(), new_slot);
            if let Some(ref did) = doc_id {
                new_doc_id_to_slots
                    .entry(did.clone())
                    .or_default()
                    .push(new_slot);
            }
            new_slot_to_id.push(Some(id));
            new_slot_to_doc_id.push(doc_id);
            new_norms.push(self.doc_norms_q20[old_slot]);
        }

        let new_tombstones = vec![false; self.live_count];
        let indexed_fields = self.meta_index.schema();
        let new_expiry = self.expiry.remapped(&live_slots);
        let new_sparse = self.sparse.compacted(&live_slots);
        if let Some(dir) = self
            .persist_dir
            .clone()
            .filter(|_| self.use_mmap || self.auto_persist)
        {
            let old_gen = self.gen_id;
            let next_gen = old_gen + 1;
            let gen_dir = dir.join(gen_dir_name(next_gen));

            let new_idx = old_idx.compact_streaming_to_dir(&live_slots, &gen_dir, self.use_mmap)?;
            let opt_slots: Vec<Option<usize>> = live_slots.iter().copied().map(Some).collect();
            let new_spans = self
                .payloads
                .write_generation(&opt_slots, &gen_dir.join("payloads.bin"))?;
            write_store_state_json(
                &gen_dir,
                &self.name,
                self.metric,
                self.dim,
                &new_slot_to_id,
                &new_slot_to_doc_id,
                &new_spans,
                &new_norms,
                &new_tombstones,
                &indexed_fields,
                &new_expiry.entries(),
                &new_sparse,
            )?;
            checksum::write_checksums(&gen_dir)?;
            sync_dir(&gen_dir)?;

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
                metadata: self.metadata.clone(),
                sparse_scale: self.sparse_scale,
            };
            write_manifest_atomic(&dir, &manifest)?;

            drop(old_idx);
            self.index = Some(new_idx);
            self.payloads = PayloadStore::open_disk(&gen_dir.join("payloads.bin"), new_spans)?;
            self.meta_index.remap(&live_slots, n_slots);
            self.slot_to_id = new_slot_to_id;
            self.slot_to_doc_id = new_slot_to_doc_id;
            self.id_to_slot = new_id_to_slot;
            self.doc_id_to_slots = new_doc_id_to_slots;
            self.set_norms(new_norms);
            self.tombstones = new_tombstones;
            self.expiry = new_expiry;
            self.sparse = new_sparse;
            self.gen_id = next_gen;
            self.install_wal(new_wal)?;

            cleanup_previous_gen(&dir, old_gen);
        } else {
            let new_idx = old_idx.compact_in_memory(&live_slots)?;
            let mut new_vals = Vec::with_capacity(self.live_count);
            for &old_slot in &live_slots {
                new_vals.push(Some(self.payloads.read_value(old_slot)?));
            }
            drop(old_idx);
            self.index = Some(new_idx);
            self.payloads = PayloadStore::from_memory_values(new_vals);
            self.meta_index.remap(&live_slots, n_slots);
            self.slot_to_id = new_slot_to_id;
            self.slot_to_doc_id = new_slot_to_doc_id;
            self.id_to_slot = new_id_to_slot;
            self.doc_id_to_slots = new_doc_id_to_slots;
            self.set_norms(new_norms);
            self.tombstones = new_tombstones;
            self.expiry = new_expiry;
            self.sparse = new_sparse;
        }
        Ok(())
    }

    fn eval_filter_bitmap(
        &self,
        expr: &FilterExpr,
        scope: Option<&RoaringBitmap>,
    ) -> Result<RoaringBitmap> {
        let EvalPlan {
            mut definite,
            mut uncertain,
        } = self.meta_index.evaluate(expr);
        if let Some(mask) = scope {
            definite &= mask;
            uncertain &= mask;
        }
        for slot_u32 in uncertain {
            if self
                .payloads
                .with_value(slot_u32 as usize, |p| expr.matches(p))?
            {
                definite.insert(slot_u32);
            }
        }
        Ok(definite)
    }

    /// Candidate slots for a search: the filter / id scopes, minus records expired at `now`
    /// (TTL hides them *before* top-k, so `k` hits are still returned when enough remain).
    fn candidate_slots(&self, opts: &SearchOptions) -> Result<Option<Vec<usize>>> {
        let Some(expired) = self.expired_now() else {
            return self.candidate_slots_unexpired(opts);
        };
        let slots = match self.candidate_slots_unexpired(opts)? {
            Some(slots) => slots,
            None => (0..self.tombstones.len()).collect(),
        };
        Ok(Some(
            slots
                .into_iter()
                .filter(|&s| !expired.contains(s as u32))
                .collect(),
        ))
    }

    fn candidate_slots_unexpired(&self, opts: &SearchOptions) -> Result<Option<Vec<usize>>> {
        let n = self.tombstones.len();
        if self.live_count == n
            && opts.filter.is_none()
            && opts.allowed_ids.is_none()
            && opts.allowed_doc_ids.is_none()
        {
            return Ok(None);
        }

        let mut scope: Option<RoaringBitmap> = None;
        if let Some(ref ids) = opts.allowed_ids {
            let mut bm = RoaringBitmap::new();
            for id in ids {
                if let Some(&slot) = self.id_to_slot.get(id) {
                    bm.insert(slot as u32);
                }
            }
            scope = Some(bm);
        }
        if let Some(ref doc_ids) = opts.allowed_doc_ids {
            let mut bm = RoaringBitmap::new();
            for doc_id in doc_ids {
                if let Some(doc_slots) = self.doc_id_to_slots.get(doc_id) {
                    for &slot in doc_slots {
                        bm.insert(slot as u32);
                    }
                }
            }
            scope = Some(match scope {
                Some(prev) => prev & bm,
                None => bm,
            });
        }

        if let Some(ref expr) = opts.filter {
            let matching = self.eval_filter_bitmap(expr, scope.as_ref())?;
            return Ok(Some(matching.iter().map(|s| s as usize).collect()));
        }
        if let Some(bm) = scope {
            return Ok(Some(bm.iter().map(|s| s as usize).collect()));
        }
        Ok(Some(self.meta_index.live_slots_vec()))
    }

    fn search_padded(
        &self,
        q_padded: &[i16],
        n_q: u64,
        opts: &SearchOptions,
    ) -> Result<StoreSearchResult> {
        let slots = self.candidate_slots(opts)?;
        self.search_padded_in(q_padded, n_q, opts, slots.as_deref(), None)
    }

    /// `dedup_by_doc_id` / `score_threshold`: hits are dropped after the engine fetch.
    fn post_filters(opts: &SearchOptions) -> bool {
        opts.dedup_by_doc_id || opts.score_threshold.is_some()
    }

    /// The engine's policy for a fetch. With post-filters it is `IncludeAll`: the fetch then
    /// holds every candidate whose key is `>=` its last key (key-closed), so dedup / threshold
    /// leave an exact prefix of the final ranking that contains the whole `k`-th tie class.
    /// A dedup representative is its doc's best `(key desc, id asc)` record, which a
    /// key-closed fetch contains whenever the representative's key is in range.
    fn fetch_policy(opts: &SearchOptions, policy: TiePolicy) -> TiePolicy {
        if Self::post_filters(opts) {
            TiePolicy::IncludeAll
        } else {
            policy
        }
    }

    /// First raw fetch size: with `dedup_by_doc_id` / `score_threshold` we may need > k slots.
    fn initial_fetch(opts: &SearchOptions, total_candidates: usize) -> usize {
        if Self::post_filters(opts) {
            (opts.k.saturating_mul(4))
                .min(total_candidates)
                .max(opts.k.min(total_candidates))
        } else {
            opts.k.min(total_candidates)
        }
    }

    /// [`Self::search_padded`] over pre-resolved candidate `slots`. `first`, when given, is the
    /// `run_metric_topk` result for [`Self::initial_fetch`] (computed by a shared batch scan).
    fn search_padded_in(
        &self,
        q_padded: &[i16],
        n_q: u64,
        opts: &SearchOptions,
        slots: Option<&[usize]>,
        mut first: Option<(Vec<RankedHit>, SearchCertificate)>,
    ) -> Result<StoreSearchResult> {
        let index = self
            .index
            .as_ref()
            .expect("index initialized when dim is set");
        let policy = opts.tie_policy()?;
        let total_candidates = slots.map_or(index.len(), <[usize]>::len);
        if total_candidates == 0 || opts.k == 0 {
            return Ok(StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, total_candidates),
            });
        }

        let post = Self::post_filters(opts);
        let fetch_policy = Self::fetch_policy(opts, policy);
        let mut target_fetch = Self::initial_fetch(opts, total_candidates);

        loop {
            let (raw_hits, mut cert) = first.take().unwrap_or_else(|| {
                self.run_metric_topk(
                    index,
                    q_padded,
                    n_q,
                    slots,
                    target_fetch,
                    opts.parallel,
                    fetch_policy,
                )
            });

            let lowest_below_thresh = opts.score_threshold.is_some_and(|t| {
                raw_hits
                    .last()
                    .is_some_and(|h| !h.passes(t, opts.threshold_on_raw))
            });

            let mut ranked = if opts.dedup_by_doc_id {
                dedup_ranked_by_doc_id(raw_hits)
            } else {
                raw_hits
            };

            if let Some(thresh) = opts.score_threshold {
                ranked.retain(|h| h.passes(thresh, opts.threshold_on_raw));
            }

            if ranked.len() >= opts.k || target_fetch >= total_candidates || lowest_below_thresh {
                // Without post-filters the engine already applied the policy. With them the
                // fetch is key-closed, so `ranked` is exact down to its last key and holds the
                // whole `k`-th tie class: cut it here.
                if post {
                    cert.ties_beyond_k = cut_tie_class(&mut ranked, opts.k, policy);
                }
                let mut hits = Vec::with_capacity(ranked.len());
                for r in ranked {
                    let payload = self.payloads.read_value(r.slot)?;
                    hits.push(StoreSearchHit {
                        id: r.id,
                        doc_id: r.doc_id,
                        score: r.score,
                        raw_score: r.raw_score,
                        payload,
                    });
                }
                return Ok(StoreSearchResult { hits, cert });
            }
            target_fetch = (target_fetch * 2).min(total_candidates);
        }
    }

    /// Map an engine cosine result onto store hits (ids, clamped scores).
    fn cosine_hits(
        &self,
        n_q: u64,
        res: crate::SearchResult,
    ) -> (Vec<RankedHit>, SearchCertificate) {
        let mut hits = Vec::with_capacity(res.indices.len());
        for ((slot, raw_sc), d) in res
            .indices
            .into_iter()
            .zip(res.scores)
            .zip(res.raw_scores_i64)
        {
            let zero = n_q == 0 || self.doc_norms_q20[slot] == 0;
            let (cos, d) = if zero {
                (0.0, 0)
            } else {
                ((raw_sc as f64).clamp(-1.0, 1.0), d)
            };
            hits.push(RankedHit {
                slot,
                id: self.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: self.slot_to_doc_id[slot].clone(),
                score: cos.clamp(0.0, 1.0),
                raw_score: cos,
                exact: ExactScore::Cosine(d),
            });
        }
        (hits, res.cert)
    }

    /// Batch [`Self::search_padded`]: candidate slots are resolved once (one filter / TTL
    /// snapshot for the whole batch) and, for cosine, the first fetch of every query comes from
    /// one shared engine batch scan. Each result is identical to `search_padded` on that query.
    fn search_batch_padded(
        &self,
        queries: &[Vec<i16>],
        q_norms: &[u64],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        debug_assert_eq!(queries.len(), q_norms.len());
        let index = self
            .index
            .as_ref()
            .expect("index initialized when dim is set");
        let fetch_policy = Self::fetch_policy(opts, opts.tie_policy()?);
        let slots = self.candidate_slots(opts)?;
        let slots = slots.as_deref();
        let total_candidates = slots.map_or(index.len(), <[usize]>::len);
        let tie = ById::new(&self.slot_to_id, fetch_policy);
        let mut firsts: Vec<Option<(Vec<RankedHit>, SearchCertificate)>> = if queries.len() > 1
            && total_candidates > 0
            && opts.k > 0
        {
            let fetch = Self::initial_fetch(opts, total_candidates);
            let results = if self.metric == Metric::Cosine {
                index.search_batch_padded_i16_unchecked(queries, slots, fetch, opts.parallel, &tie)
            } else if self.metric == Metric::L2 {
                let spec = self.int_spec::<true>();
                index.search_batch_mapped(
                    queries,
                    q_norms,
                    slots,
                    fetch,
                    opts.parallel,
                    &spec,
                    &tie,
                )
            } else {
                let spec = self.int_spec::<false>();
                index.search_batch_mapped(
                    queries,
                    q_norms,
                    slots,
                    fetch,
                    opts.parallel,
                    &spec,
                    &tie,
                )
            };
            results
                .into_iter()
                .zip(queries.iter().zip(q_norms))
                .map(|(res, (q, &n_q))| {
                    Some(if self.metric == Metric::Cosine {
                        self.cosine_hits(n_q, res)
                    } else {
                        self.metric_hits(q, n_q, res)
                    })
                })
                .collect()
        } else {
            std::iter::repeat_with(|| None)
                .take(queries.len())
                .collect()
        };
        queries
            .iter()
            .zip(q_norms)
            .zip(firsts.iter_mut())
            .map(|((q, &n_q), first)| self.search_padded_in(q, n_q, opts, slots, first.take()))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn run_metric_topk(
        &self,
        index: &VerifiedIndex,
        q_padded: &[i16],
        n_q: u64,
        slots: Option<&[usize]>,
        k: usize,
        parallel: bool,
        policy: TiePolicy,
    ) -> (Vec<RankedHit>, SearchCertificate) {
        let tie = ById::new(&self.slot_to_id, policy);
        if self.metric == Metric::Cosine {
            let res = index.search_padded_i16_unchecked(q_padded, slots, k, parallel, &tie);
            return self.cosine_hits(n_q, res);
        }
        let res = if self.metric == Metric::L2 {
            let spec = self.int_spec::<true>();
            index.search_padded_mapped(q_padded, n_q, slots, k, parallel, &spec, &tie)
        } else {
            let spec = self.int_spec::<false>();
            index.search_padded_mapped(q_padded, n_q, slots, k, parallel, &spec, &tie)
        };
        self.metric_hits(q_padded, n_q, res)
    }

    /// The integer Dot (`L2 = false`) / L2 map spec over this store's `DocRec` stream.
    fn int_spec<const L2: bool>(&self) -> IntMapSpec<'_, L2> {
        IntMapSpec {
            recs: &self.doc_recs,
            max_norm_q20: self.max_norm_q20,
        }
    }

    /// Map an engine Dot / L2 result (already ranked by the exact integer key) onto store hits.
    /// Scores are presentations of exact integers: with `x = N u / (2^20 S_REF)`,
    /// `<x_q, x_d> = N_q N_d D / (S_REF^2 2^40)` and
    /// `||x_q - x_d||^2 = (N_q^2 U_q + N_d^2 U_d - 2 N_q N_d D) / (S_REF^2 2^40)`.
    fn metric_hits(
        &self,
        q_padded: &[i16],
        n_q: u64,
        res: crate::SearchResult,
    ) -> (Vec<RankedHit>, SearchCertificate) {
        let denom = (S_REF as f64) * (S_REF as f64) * ((1u64 << 40) as f64);
        let nq = i128::from(n_q);
        let u_q: i128 = q_padded
            .iter()
            .map(|&x| i128::from(x) * i128::from(x))
            .sum();
        let mut hits = Vec::with_capacity(res.indices.len());
        for (slot, dot) in res.indices.into_iter().zip(res.raw_scores_i64) {
            let rec = self.doc_recs[slot];
            let nd = i128::from(rec.norm_q20);
            let cross = nq * nd * i128::from(dot);
            let (score, raw_score, exact) = if self.metric == Metric::Dot {
                let d = cross as f64 / denom;
                (d, d, ExactScore::Dot(cross))
            } else {
                // Exactly `||N_q u_q - N_d u_d||^2 >= 0`: every returned dot is exact.
                let num = (nq * nq * u_q + nd * nd * i128::from(rec.u_sq) - 2 * cross).max(0);
                let dist = (num as f64 / denom).sqrt();
                (1.0 / (1.0 + dist), dist, ExactScore::L2(num as u128))
            };
            hits.push(RankedHit {
                slot,
                id: self.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: self.slot_to_doc_id[slot].clone(),
                score,
                raw_score,
                exact,
            });
        }
        (hits, res.cert)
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
        ties_beyond_k: 0,
    }
}

/// Store tie order: equal exact keys rank by record id (`str` byte order), never by
/// slot, so results do not depend on insertion order, re-upserts or compaction. Candidates are
/// live slots, so both ids are present.
/// It also carries the search's [`TiePolicy`] into Pass 2.
struct ById<'a> {
    ids: &'a [Option<String>],
    policy: TiePolicy,
}

impl<'a> ById<'a> {
    fn new(ids: &'a [Option<String>], policy: TiePolicy) -> Self {
        Self { ids, policy }
    }
}

impl TieOrder for ById<'_> {
    #[inline]
    fn tie_cmp(&self, a: usize, b: usize) -> std::cmp::Ordering {
        self.ids[a].as_deref().cmp(&self.ids[b].as_deref())
    }

    #[inline]
    fn policy(&self) -> TiePolicy {
        self.policy
    }
}

/// Apply `policy` to an exact ranking that holds the whole `k`-th tie class: keep the
/// top `k`, then the class members the policy admits (already in id order). Returns
/// `ties_beyond_k`, the class members left out.
fn cut_tie_class(ranked: &mut Vec<RankedHit>, k: usize, policy: TiePolicy) -> usize {
    if k == 0 || ranked.len() <= k {
        return 0;
    }
    let key_k = ranked[k - 1].exact;
    let run = ranked[k..].iter().take_while(|h| h.exact == key_k).count();
    let take = match policy {
        TiePolicy::Cut => 0,
        TiePolicy::IncludeAll => run,
        TiePolicy::IncludeUpTo(cap) => run.min(cap.saturating_sub(k)),
    };
    ranked.truncate(k + take);
    run - take
}

fn dedup_ranked_by_doc_id(hits: Vec<RankedHit>) -> Vec<RankedHit> {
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

fn cleanup_previous_gen(dir: &Path, old_gen: u64) {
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
}

fn merge_json_patch(existing: &Value, patch: &Value) -> Value {
    match (existing, patch) {
        (Value::Object(dst), Value::Object(src)) => {
            let mut merged = dst.clone();
            for (k, v) in src {
                let next = match merged.get(k) {
                    Some(prev @ Value::Object(_)) if v.is_object() => merge_json_patch(prev, v),
                    _ => v.clone(),
                };
                merged.insert(k.clone(), next);
            }
            Value::Object(merged)
        }
        _ => patch.clone(),
    }
}

const METADATA_MAX_KEYS: usize = 64;
const METADATA_MAX_KEY_BYTES: usize = 128;
const METADATA_MAX_VALUE_BYTES: usize = 4096;

fn validate_metadata(map: &BTreeMap<String, String>) -> Result<()> {
    if map.len() > METADATA_MAX_KEYS {
        return Err(UltrafineError::InvalidParameter(format!(
            "metadata may have at most {METADATA_MAX_KEYS} keys (got {})",
            map.len()
        )));
    }
    for (k, v) in map {
        if k.is_empty() || k.len() > METADATA_MAX_KEY_BYTES {
            return Err(UltrafineError::InvalidParameter(format!(
                "metadata keys must be 1..={METADATA_MAX_KEY_BYTES} bytes (got {})",
                k.len()
            )));
        }
        if v.len() > METADATA_MAX_VALUE_BYTES {
            return Err(UltrafineError::InvalidParameter(format!(
                "metadata value for key '{k}' exceeds {METADATA_MAX_VALUE_BYTES} bytes (got {})",
                v.len()
            )));
        }
    }
    Ok(())
}

fn is_same_dir(persist_dir: Option<&Path>, dst: &Path) -> bool {
    let Some(p) = persist_dir else {
        return false;
    };
    if p == dst {
        return true;
    }
    matches!(
        (fs::canonicalize(p), fs::canonicalize(dst)),
        (Ok(a), Ok(b)) if a == b
    )
}

#[allow(clippy::too_many_arguments)]
fn write_store_state_json(
    gen_dir: &Path,
    name: &str,
    metric: Metric,
    dim: Option<usize>,
    slot_to_id: &[Option<String>],
    slot_to_doc_id: &[Option<String>],
    payload_spans: &[Option<PayloadSpan>],
    doc_norms_q20: &[u64],
    tombstones: &[bool],
    indexed_fields: &[(String, FieldIndexType)],
    expiries: &[(u32, u64)],
    sparse: &SparseIndex,
) -> Result<()> {
    let sparse_path = gen_dir.join(SPARSE_FILE);
    if sparse.nnz() > 0 {
        sparse.write(&sparse_path)?;
    } else if sparse_path.exists() {
        fs::remove_file(&sparse_path)?;
    }
    let state = PersistedStoreStateRef {
        name,
        metric,
        dim,
        slot_to_id,
        slot_to_doc_id,
        payload_spans,
        doc_norms_q20,
        tombstones,
        indexed_fields,
        expiries,
        sparse_nnz: sparse.nnz() as u64,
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
        // A serde_json error here can only come from the writer (I/O); keep it an I/O error.
        serde_json::to_writer(&mut w, &state).map_err(std::io::Error::from)?;
        w.flush()?;
        crate::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
    }
    fs::rename(&tmp_path, &state_path)?;
    Ok(())
}

/// Read one payload; `strict == false` maps a corrupt frame to `null` (legacy lenient reads).
fn read_payload(payloads: &PayloadStore, slot: usize, strict: bool) -> Result<Value> {
    match payloads.read_value(slot) {
        Ok(v) => Ok(v),
        Err(e) if strict => Err(e),
        Err(_) => Ok(Value::Null),
    }
}

/// Parse `store_state.json` and check that its per-slot arrays agree in length.
fn read_store_state(state_dir: &Path) -> Result<PersistedStoreState> {
    let state_file = File::open(state_dir.join("store_state.json"))?;
    let state: PersistedStoreState = serde_json::from_reader(BufReader::new(state_file))
        .map_err(|e| UltrafineError::CorruptIndex(format!("corrupt store_state.json: {e}")))?;

    let n_slots = state.slot_to_id.len();
    let payloads_len_ok = match state.payload_spans {
        Some(ref spans) => spans.len() == n_slots,
        None => state.payloads.len() == n_slots,
    };
    if state.slot_to_doc_id.len() != n_slots
        || state.doc_norms_q20.len() != n_slots
        || state.tombstones.len() != n_slots
        || !payloads_len_ok
    {
        return Err(UltrafineError::CorruptIndex(
            "store_state.json array length mismatch".to_string(),
        ));
    }
    if let Some(q) = state.doc_norms_q20.iter().find(|&&q| q >= NORM_Q20_LIMIT) {
        return Err(UltrafineError::CorruptIndex(format!(
            "store_state.json norm_q20 {q} is not below 2^40"
        )));
    }
    Ok(state)
}

fn load_state_and_index(
    state_dir: &Path,
    use_mmap: bool,
) -> Result<(
    PersistedStoreState,
    Option<VerifiedIndex>,
    PayloadStore,
    SparseIndex,
)> {
    let state = read_store_state(state_dir)?;
    let n_slots = state.slot_to_id.len();

    let payloads = if let Some(ref spans) = state.payload_spans {
        PayloadStore::open_disk(&state_dir.join("payloads.bin"), spans.clone())?
    } else {
        let vals: Vec<Option<Value>> = state
            .payloads
            .iter()
            .enumerate()
            .map(|(i, v)| (!state.tombstones[i]).then(|| v.clone()))
            .collect();
        PayloadStore::from_memory_values(vals)
    };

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

    let sparse = if state.sparse_nnz > 0 {
        let sp = SparseIndex::read(&state_dir.join(SPARSE_FILE), n_slots)?;
        if sp.nnz() as u64 != state.sparse_nnz {
            return Err(UltrafineError::CorruptIndex(format!(
                "store_state sparse_nnz {} != sparse.bin nnz {}",
                state.sparse_nnz,
                sp.nnz()
            )));
        }
        sp
    } else {
        SparseIndex::with_empty_rows(n_slots)
    };

    Ok((state, index, payloads, sparse))
}

fn encode_payload_json(payload: &Value) -> Vec<u8> {
    serde_json::to_vec(payload).expect("serde_json::Value serialization is infallible")
}

type LoadedSlotMaps = (
    HashMap<String, usize>,
    HashMap<String, Vec<usize>>,
    MetadataIndex,
    usize,
    ExpiryIndex,
);

fn build_loaded_slot_maps(
    state: &PersistedStoreState,
    payloads: &PayloadStore,
) -> Result<LoadedSlotMaps> {
    let mut id_to_slot = HashMap::new();
    let mut doc_id_to_slots: HashMap<String, Vec<usize>> = HashMap::new();
    let mut meta_index = MetadataIndex::new();
    for (field, kind) in &state.indexed_fields {
        meta_index.create_empty_field(field.clone(), *kind);
    }
    let has_indexed = meta_index.has_fields();
    let n_slots = state.slot_to_id.len();
    let mut expiry = match state.expiries {
        Some(ref entries) => {
            if entries
                .iter()
                .any(|&(slot, _)| slot as usize >= n_slots || state.tombstones[slot as usize])
            {
                return Err(UltrafineError::CorruptIndex(
                    "store_state.json expiries reference a dead slot".to_string(),
                ));
            }
            ExpiryIndex::from_entries(entries)
        }
        None => ExpiryIndex::default(),
    };
    let scan_expiry = state.expiries.is_none();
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
        if has_indexed || scan_expiry {
            payloads.with_value(slot, |payload| {
                if has_indexed {
                    meta_index.insert_slot(slot, payload);
                } else {
                    meta_index.mark_live_only(slot);
                }
                expiry.set(slot, expiry_of(payload));
            })?;
        } else {
            meta_index.mark_live_only(slot);
        }
    }
    Ok((id_to_slot, doc_id_to_slots, meta_index, live_count, expiry))
}

impl VerifiedStore {
    /// A purely in-memory store (no directory, no WAL); `dim` may be `None` to infer it on the
    /// first upsert. Shorthand for `new("memory", dim, metric, None, false, false)`.
    pub fn in_memory(dim: Option<usize>, metric: Metric) -> Result<Self> {
        Self::new("memory", dim, metric, None, false, false)
    }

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
        config.validate()?;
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
            payloads: PayloadStore::new_memory(),
            meta_index: MetadataIndex::new(),
            doc_norms_q20: Vec::new(),
            doc_recs: Vec::new(),
            max_norm_q20: 0,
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
            closed: false,
            read_only: false,
            metadata: BTreeMap::new(),
            layout_epoch: fresh_layout_epoch(),
            expiry: ExpiryIndex::default(),
            clock: Arc::new(SystemClock),
            applied_wal_len: None,
            sparse: SparseIndex::with_empty_rows(0),
            sparse_scale: config.sparse_scale,
            wal_sync: Arc::default(),
            pending_sync: None,
        };
        if let Some(d) = dim {
            inner.ensure_dim_and_index(d)?;
        }
        Ok(Self {
            inner: RwLock::new(inner),
            telemetry: SearchTelemetry::default(),
            owner_pid: std::process::id(),
        })
    }

    /// Open an existing directory (`manifest.json` or legacy `store_state.json`), or create a new store there.
    ///
    /// # Example
    ///
    /// ```
    /// use ultrafine_vec::{Metric, UpsertRecord, VerifiedStore};
    ///
    /// # fn main() -> ultrafine_vec::Result<()> {
    /// let dir = tempfile::tempdir().unwrap();
    /// let store = VerifiedStore::open_or_create("docs", dir.path(), Some(4), Metric::Cosine, true, false)?;
    /// store.upsert(vec![UpsertRecord {
    ///     id: Some("a".into()),
    ///     doc_id: None,
    ///     vector: vec![1.0, 0.0, 0.0, 0.0],
    ///     payload: serde_json::json!({}),
    ///     sparse: None,
    /// }])?;
    /// drop(store);
    ///
    /// // Reopening the same directory recovers the data.
    /// let store = VerifiedStore::open_or_create("docs", dir.path(), Some(4), Metric::Cosine, true, false)?;
    /// assert_eq!(store.len(), 1);
    /// # Ok(())
    /// # }
    /// ```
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
        config.validate()?;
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
        Self::open_dir(dir.as_ref(), use_mmap, auto_persist, config, false, None)
    }

    /// Open a persisted store strictly read-only (shared lock, no repair, no writes).
    ///
    /// Many read-only handles may coexist, but they exclude (and are excluded by) a writer:
    /// a writer's `load` fails with `StoreLocked` while any reader is open, and vice versa.
    /// Opening never modifies the directory: orphaned generations are not cleaned up, a torn
    /// WAL tail is skipped in memory rather than truncated, and `.lock` is neither created
    /// nor written. If `.lock` does not exist (no writer ever opened the directory) no lock is
    /// taken at all, which is best-effort: a writer may appear later, so the store is a
    /// point-in-time view. All mutators fail with `ReadOnlyStore`.
    pub fn open_readonly(dir: impl AsRef<Path>, use_mmap: bool) -> Result<Self> {
        Self::open_dir(
            dir.as_ref(),
            use_mmap,
            false,
            StoreConfig::default(),
            true,
            None,
        )
    }

    /// Point-in-time read: open read-only and replay only the WAL frames with `seq <= at_seq`
    /// on top of the current generation, i.e. the state right after op `at_seq` was applied
    /// (sound by the Lean `crash_prefix_split` theorem: a log prefix is a valid state).
    ///
    /// Reachable sequence numbers are `[base, last]`: `base` is the generation's checkpoint
    /// seq (history before the last checkpoint/compaction is not retained) and `last` the
    /// final intact WAL frame. `last_seq()` of the handle reports the applied seq.
    ///
    /// # Errors
    /// `InvalidParameter` if `at_seq` is outside `[base, last]` or the store uses the legacy
    /// (manifest-less) layout; plus every error of [`Self::open_readonly`].
    pub fn open_readonly_at(dir: impl AsRef<Path>, use_mmap: bool, at_seq: u64) -> Result<Self> {
        Self::open_dir(
            dir.as_ref(),
            use_mmap,
            false,
            StoreConfig::default(),
            true,
            Some(at_seq),
        )
    }

    fn open_dir(
        dir_path: &Path,
        use_mmap: bool,
        auto_persist: bool,
        config: StoreConfig,
        read_only: bool,
        at_seq: Option<u64>,
    ) -> Result<Self> {
        config.validate()?;
        if !dir_path.exists() {
            return Err(UltrafineError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!("store directory '{}' does not exist", dir_path.display()),
            )));
        }
        let dir_lock = if read_only {
            DirLock::acquire_shared(dir_path)?
        } else {
            Some(DirLock::acquire(dir_path)?)
        };
        let has_manifest = dir_path.join("manifest.json").exists();

        if has_manifest {
            let manifest = read_manifest(dir_path)?;
            if !read_only {
                cleanup_orphaned_files(dir_path, manifest.gen_id)?;
            }
            let sparse_scale = resolve_sparse_scale(manifest.sparse_scale, config.sparse_scale)?;
            let gen_dir = dir_path.join(gen_dir_name(manifest.gen_id));
            let (state, index, payloads, sparse) = load_state_and_index(&gen_dir, use_mmap)?;
            let (id_to_slot, doc_id_to_slots, meta_index, live_count, expiry) =
                build_loaded_slot_maps(&state, &payloads)?;

            let wal_path = dir_path.join(&manifest.wal_file);
            let mut replay =
                replay_wal_with(&wal_path, manifest.gen_id, manifest.last_seq, !read_only)?;
            if let Some(n) = at_seq {
                if n < manifest.last_seq || n > replay.last_seq {
                    return Err(UltrafineError::InvalidParameter(format!(
                        "at_seq {n} is not reachable: this generation covers seq {}..={} \
                         (history before the last checkpoint is not retained)",
                        manifest.last_seq, replay.last_seq
                    )));
                }
                let keep = replay.seqs.partition_point(|&s| s <= n);
                if keep > 0 && !replay.call_ends[keep - 1] {
                    return Err(UltrafineError::InvalidParameter(format!(
                        "at_seq {n} is inside a multi-record call; use a seq that ends a call \
                         (as returned by last_seq())"
                    )));
                }
                replay.ops.truncate(keep);
                replay.seqs.truncate(keep);
                replay.frame_ends.truncate(keep);
                replay.last_seq = n;
            }
            let replayed_ops = replay.ops.len();
            let applied_wal_len = read_only.then(|| {
                replay
                    .frame_ends
                    .last()
                    .copied()
                    .unwrap_or(crate::wal::WAL_HEADER_LEN as u64)
            });

            let (doc_recs, max_norm_q20) = doc_recs(&state.doc_norms_q20, index.as_ref());
            let mut inner = StoreInner {
                name: state.name,
                metric: state.metric,
                dim: state.dim,
                index,
                slot_to_id: state.slot_to_id,
                slot_to_doc_id: state.slot_to_doc_id,
                id_to_slot,
                doc_id_to_slots,
                payloads,
                meta_index,
                doc_norms_q20: state.doc_norms_q20,
                doc_recs,
                max_norm_q20,
                tombstones: state.tombstones,
                live_count,
                persist_dir: Some(dir_path.to_path_buf()),
                auto_persist,
                use_mmap,
                config,
                gen_id: manifest.gen_id,
                last_seq: manifest.last_seq,
                wal: None,
                dir_lock,
                closed: false,
                read_only,
                metadata: manifest.metadata.clone(),
                layout_epoch: fresh_layout_epoch(),
                expiry,
                clock: Arc::new(SystemClock),
                applied_wal_len,
                sparse,
                sparse_scale,
                wal_sync: Arc::default(),
                pending_sync: None,
            };
            if !read_only && manifest.sparse_scale != inner.sparse_scale {
                // Adopt a newly requested scale durably before any weight is quantized with it.
                let mut m = manifest.clone();
                m.sparse_scale = inner.sparse_scale;
                write_manifest_atomic(dir_path, &m)?;
            }
            for op in replay.ops {
                inner.apply_wal_op(op)?;
            }
            inner.last_seq = replay.last_seq;
            if !read_only {
                let mut wal = WalWriter::open_existing(
                    &wal_path,
                    replay.last_seq,
                    replayed_ops,
                    config.fsync_policy,
                )?;
                // Replayed frames are visible now: make them durable first (a previous
                // `Batched` / `None` / crashed run may have left them only in the page cache).
                if replayed_ops > 0 {
                    wal.flush()?;
                }
                inner.install_wal(wal)?;
            }
            Ok(Self {
                inner: RwLock::new(inner),
                telemetry: SearchTelemetry::default(),
                owner_pid: std::process::id(),
            })
        } else {
            // Legacy v0.2.0 root layout (upgrades to gen_000001 + manifest.json on next checkpoint)
            if at_seq.is_some() {
                return Err(UltrafineError::InvalidParameter(
                    "at_seq needs the manifest layout (open and checkpoint the store once)"
                        .to_string(),
                ));
            }
            let (state, index, payloads, sparse) = load_state_and_index(dir_path, use_mmap)?;
            let (id_to_slot, doc_id_to_slots, meta_index, live_count, expiry) =
                build_loaded_slot_maps(&state, &payloads)?;
            let (doc_recs, max_norm_q20) = doc_recs(&state.doc_norms_q20, index.as_ref());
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
                    payloads,
                    meta_index,
                    doc_norms_q20: state.doc_norms_q20,
                    doc_recs,
                    max_norm_q20,
                    tombstones: state.tombstones,
                    live_count,
                    persist_dir: Some(dir_path.to_path_buf()),
                    auto_persist,
                    use_mmap,
                    config,
                    gen_id: 0,
                    last_seq: 0,
                    wal: None,
                    dir_lock,
                    closed: false,
                    read_only,
                    metadata: BTreeMap::new(),
                    layout_epoch: fresh_layout_epoch(),
                    expiry,
                    clock: Arc::new(SystemClock),
                    applied_wal_len: None,
                    sparse,
                    sparse_scale: config.sparse_scale,
                    wal_sync: Arc::default(),
                    pending_sync: None,
                }),
                telemetry: SearchTelemetry::default(),
                owner_pid: std::process::id(),
            })
        }
    }

    /// Checkpoint current state atomically into a new generation directory and reset the WAL.
    pub fn checkpoint(&self) -> Result<()> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        guard.ensure_writable()?;
        guard.checkpoint_inner()
    }

    /// Flush pending WAL writes to disk according to the underlying file descriptor (`sync_data()`).
    pub fn flush(&self) -> Result<()> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        if guard.closed {
            return Ok(());
        }
        guard.wal_sync.check()?;
        guard.sync_wal()
    }

    /// The read lock, refused (`StorePoisoned`) once a WAL write / sync / checkpoint failed.
    fn read_healthy(&self) -> Result<std::sync::RwLockReadGuard<'_, StoreInner>> {
        let guard = self.inner.read().expect("store lock poisoned");
        guard.wal_sync.check()?;
        Ok(guard)
    }

    /// The durability barrier: run `f` under the write lock, then (`GroupCommit`) wait outside
    /// the lock until the frames it appended are durable. A sync failure poisons the store.
    fn mutate<T>(&self, f: impl FnOnce(&mut StoreInner) -> Result<T>) -> Result<T> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        let res = f(&mut guard);
        let Some(seq) = guard.pending_sync.take() else {
            return res;
        };
        let sync = Arc::clone(&guard.wal_sync);
        drop(guard);
        let synced = sync.wait_durable(seq);
        let out = res?;
        synced.map(|()| out)
    }

    /// Flush WAL, deterministically release the exclusive directory lock, and mark the store
    /// closed. Idempotent. If the final flush fails the error is returned and the store stays
    /// open so the caller can retry. After close, mutations fail with
    /// [`UltrafineError::StoreClosed`]; reads, `snapshot()` and `save()` to another directory
    /// keep working.
    pub fn close(&self) -> Result<()> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        if guard.closed {
            return Ok(());
        }
        // A poisoned store closes without syncing (so it can be reopened); a failing final
        // sync poisons it, and it is closed anyway with the error returned.
        let synced = match guard.wal_sync.check() {
            Ok(()) => guard.sync_wal(),
            Err(_) => Ok(()),
        };
        guard.wal_sync.reset(None, 0);
        guard.wal = None;
        guard.dir_lock = None;
        guard.closed = true;
        synced
    }

    /// Whether this store was opened with [`open_readonly`](Self::open_readonly).
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.inner.read().expect("store lock poisoned").read_only
    }

    /// Whether [`close`](Self::close) has completed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.inner.read().expect("store lock poisoned").closed
    }

    /// Directory this store persists to (`None` for an in-memory store).
    #[must_use]
    pub fn persist_dir(&self) -> Option<PathBuf> {
        self.inner
            .read()
            .expect("store lock poisoned")
            .persist_dir
            .clone()
    }

    /// User metadata stored in `manifest.json` (empty if none was set).
    #[must_use]
    pub fn metadata(&self) -> BTreeMap<String, String> {
        self.inner
            .read()
            .expect("store lock poisoned")
            .metadata
            .clone()
    }

    /// Replace the whole user metadata map (at most 64 keys; keys 1..=128 bytes; values at most
    /// 4096 bytes).
    ///
    /// Metadata is not a WAL operation; it lives in `manifest.json`. Persistence rule:
    /// * no `persist_dir`: in-memory only;
    /// * `persist_dir` with an existing `manifest.json`: the current on-disk manifest is
    ///   re-read, only its `metadata` field is replaced, and it is atomically rewritten
    ///   (regardless of `auto_persist`; `gen_id`, `wal_file` and `last_seq` are untouched so the
    ///   WAL tail stays valid);
    /// * `persist_dir` without a manifest yet (fresh store, or legacy v0.2.0 layout): with
    ///   `auto_persist` a checkpoint is written (which records the metadata); without
    ///   `auto_persist` the metadata stays in memory until the next explicit `checkpoint()`/`save()`.
    ///
    /// Fails with [`UltrafineError::StoreClosed`] after `close()`.
    pub fn set_metadata(&self, map: BTreeMap<String, String>) -> Result<()> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        guard.ensure_writable()?;
        validate_metadata(&map)?;
        let old = std::mem::replace(&mut guard.metadata, map);
        let res = guard.persist_metadata();
        if res.is_err() {
            guard.metadata = old;
        }
        res
    }

    /// Save a crash-safe checkpointed snapshot to `dir` (reusing `checkpoint()` if `dir` is the
    /// active `persist_dir`).
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir_path = dir.as_ref();
        let mut guard = self.inner.write().expect("store lock poisoned");
        guard.wal_sync.check()?;
        if is_same_dir(guard.persist_dir.as_deref(), dir_path) {
            guard.checkpoint_inner()
        } else {
            fs::create_dir_all(dir_path)?;
            let _temp_lock = DirLock::acquire(dir_path)?;
            guard.checkpoint_to_dir(dir_path, false)
        }
    }

    /// Export a hot, crash-safe read-only snapshot to `dst_dir` under a shared read lock
    /// (allowing concurrent searches without write-lock stalls).
    pub fn snapshot(&self, dst_dir: impl AsRef<Path>) -> Result<()> {
        let dst_path = dst_dir.as_ref();
        let guard = self.read_healthy()?;
        fs::create_dir_all(dst_path)?;
        if is_same_dir(guard.persist_dir.as_deref(), dst_path) {
            return Err(UltrafineError::InvalidParameter(
                "snapshot destination must differ from active persist_dir; use checkpoint() instead"
                    .to_string(),
            ));
        }
        let _snap_lock = DirLock::acquire(dst_path)?;
        let old_gen = if dst_path.join("manifest.json").exists() {
            read_manifest(dst_path)?.gen_id
        } else {
            0
        };
        guard.write_generation_snapshot(dst_path, old_gen)?;
        cleanup_previous_gen(dst_path, old_gen);
        Ok(())
    }

    /// Fast live backup into a new (or empty) directory `dest`: the immutable current
    /// generation is hard-linked (copied when linking fails, e.g. across filesystems) and the
    /// WAL is copied up to this handle's `last_seq`; `manifest.json` is written last, so a
    /// crash mid-backup leaves no openable half-store. Returns the backup's `last_seq`.
    ///
    /// Cost is `O(WAL tail)` bytes instead of a full rewrite ([`Self::snapshot`]). Writers are
    /// blocked for the duration (the WAL is synced first). On a read-only handle (including
    /// [`Self::open_readonly_at`]) exactly the replayed WAL prefix is copied, so
    /// `open_readonly_at(dir, at_seq=N).backup(dest)` restores the state at `N`.
    ///
    /// Hard links share inodes with the source: media rot then affects both copies — copy
    /// `dest` to other storage (or run `verify`/`scrub` on it) for an independent backup.
    ///
    /// # Errors
    /// `InvalidParameter` for an in-memory / non-WAL-persisted store (use `snapshot`), a
    /// non-empty `dest`, or `dest` inside / equal to the store directory; I/O errors.
    pub fn backup(&self, dest: impl AsRef<Path>) -> Result<u64> {
        let dest = dest.as_ref();
        let mut guard = self.inner.write().expect("store lock poisoned");
        guard.wal_sync.check()?;
        if guard.closed {
            return Err(UltrafineError::StoreClosed {
                name: guard.name.clone(),
            });
        }
        let authoritative = guard.read_only || (guard.auto_persist && guard.wal.is_some());
        let src = match guard.persist_dir.clone() {
            Some(dir) if authoritative && guard.gen_id > 0 => dir,
            _ => {
                return Err(UltrafineError::InvalidParameter(
                    "backup() needs a WAL-persisted store in the manifest layout; use \
                     snapshot() for in-memory or auto_persist=False stores"
                        .to_string(),
                ));
            }
        };
        if dest.exists() {
            if fs::read_dir(dest)?.next().is_some() {
                return Err(UltrafineError::InvalidParameter(format!(
                    "backup destination '{}' is not empty",
                    dest.display()
                )));
            }
        } else {
            fs::create_dir_all(dest)?;
        }
        let (src_abs, dest_abs) = (fs::canonicalize(&src)?, fs::canonicalize(dest)?);
        if dest_abs.starts_with(&src_abs) {
            return Err(UltrafineError::InvalidParameter(
                "backup destination must be outside the store directory".to_string(),
            ));
        }

        let manifest = read_manifest(&src)?;
        if manifest.gen_id != guard.gen_id {
            return Err(UltrafineError::CorruptIndex(format!(
                "manifest gen {} != open generation {}",
                manifest.gen_id, guard.gen_id
            )));
        }
        let wal_len = match guard.applied_wal_len {
            Some(len) => len,
            None => {
                let wal = guard.wal.as_mut().expect("authoritative writer has a WAL");
                wal.flush()?;
                fs::metadata(src.join(&manifest.wal_file))?.len()
            }
        };

        let gen_name = gen_dir_name(manifest.gen_id);
        let (src_gen, dest_gen) = (src.join(&gen_name), dest.join(&gen_name));
        fs::create_dir(&dest_gen)?;
        for entry in fs::read_dir(&src_gen)? {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let to = dest_gen.join(entry.file_name());
            if fs::hard_link(entry.path(), &to).is_err() {
                fs::copy(entry.path(), &to)?;
                crate::durable::sync_all(&File::open(&to)?)?;
            }
        }
        sync_dir(&dest_gen)?;

        let mut reader = File::open(src.join(&manifest.wal_file))?.take(wal_len);
        let wal_dest = dest.join(&manifest.wal_file);
        let mut out = File::create(&wal_dest)?;
        let copied = io::copy(&mut reader, &mut out)?;
        if copied != wal_len {
            return Err(UltrafineError::CorruptWal(format!(
                "WAL shorter than its replayed prefix ({copied} < {wal_len} bytes)"
            )));
        }
        crate::durable::sync_all(&out)?;
        drop(out);

        write_manifest_atomic(dest, &manifest)?;
        sync_dir(dest)?;
        Ok(guard.last_seq)
    }

    /// Idempotent upsert (`f32` vectors): creates new records (auto-UUID if `id` is `None`) and
    /// overwrites existing IDs.
    pub fn upsert(&self, records: Vec<UpsertRecord>) -> Result<Vec<String>> {
        self.mutate(|guard| {
            guard.ensure_writable()?;
            if records.is_empty() {
                return Ok(Vec::new());
            }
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
                validate_expiry(&rec.payload)?;
                let (padded_i16, norm) = prepare_unit_f32_padded(&rec.vector, padded_dim)?;
                let id = rec.id.unwrap_or_else(|| Uuid::new_v4().to_string());
                let sparse = rec.sparse.filter(|v| v.nnz() > 0);
                if need_wal {
                    wal_ops.push(WalOp::Upsert {
                        id: id.clone(),
                        doc_id: rec.doc_id.clone(),
                        vec: WalVector::F32(rec.vector),
                        payload_json: encode_payload_json(&rec.payload),
                        sparse: sparse.clone(),
                    });
                }
                prepared.push((id, rec.doc_id, padded_i16, norm, rec.payload, sparse));
            }

            guard.ensure_dim_and_index(first_dim)?;
            let mut ids = Vec::with_capacity(prepared.len());
            for (id, doc_id, padded_i16, norm, payload, sparse) in prepared {
                ids.push(id.clone());
                guard.insert_slot(id, doc_id, &padded_i16, norm, payload, sparse.as_ref())?;
            }
            guard.record_wal_ops(&wal_ops)?;
            guard.maybe_auto_compact()?;
            Ok(ids)
        })
    }

    /// Idempotent upsert of already-quantized [`ExactVector`]s (the lossless import side of
    /// [`Self::list_page`] with vectors): the codes and norm are stored as given, so an export →
    /// `upsert_exact` round trip is bit-identical, including search scores and certificates.
    ///
    /// # Errors
    /// `DimMismatch`; `InvalidParameter` for a code outside `[-S_REF, S_REF]` or a negative /
    /// non-finite norm (nothing is written then).
    pub fn upsert_exact(&self, records: Vec<ExactRecord>) -> Result<Vec<String>> {
        self.mutate(|guard| {
            guard.ensure_writable()?;
            if records.is_empty() {
                return Ok(Vec::new());
            }
            let first_dim = guard.dim.unwrap_or(records[0].vector.codes.len());
            let padded_dim = padded_dim_for(first_dim)?;
            let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();
            for rec in &records {
                if rec.vector.codes.len() != first_dim {
                    return Err(UltrafineError::DimMismatch {
                        expected: first_dim,
                        got: rec.vector.codes.len(),
                    });
                }
                validate_exact_vector(&rec.vector.codes, rec.vector.norm_q20)?;
                validate_expiry(&rec.payload)?;
            }
            let wal_ops: Vec<WalOp> = if need_wal {
                records
                    .iter()
                    .map(|rec| WalOp::Upsert {
                        id: rec.id.clone(),
                        doc_id: rec.doc_id.clone(),
                        vec: WalVector::ExactI16 {
                            codes: rec.vector.codes.clone(),
                            norm_q20: rec.vector.norm_q20,
                        },
                        payload_json: encode_payload_json(&rec.payload),
                        sparse: rec.sparse.clone().filter(|v| v.nnz() > 0),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            guard.ensure_dim_and_index(first_dim)?;
            let mut ids = Vec::with_capacity(records.len());
            let mut padded = vec![0i16; padded_dim];
            for rec in records {
                padded[..first_dim].copy_from_slice(&rec.vector.codes);
                ids.push(rec.id.clone());
                guard.insert_slot(
                    rec.id,
                    rec.doc_id,
                    &padded,
                    rec.vector.norm_q20,
                    rec.payload,
                    rec.sparse.as_ref().filter(|v| v.nnz() > 0),
                )?;
            }
            guard.record_wal_ops(&wal_ops)?;
            guard.maybe_auto_compact()?;
            Ok(ids)
        })
    }

    /// Idempotent upsert (`f64` vectors).
    pub fn upsert_f64(&self, records: Vec<UpsertRecordF64>) -> Result<Vec<String>> {
        self.mutate(|guard| {
            guard.ensure_writable()?;
            if records.is_empty() {
                return Ok(Vec::new());
            }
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
                validate_expiry(&rec.payload)?;
                let (padded_i16, norm) = prepare_unit_f64_padded(&rec.vector, padded_dim)?;
                let id = rec.id.unwrap_or_else(|| Uuid::new_v4().to_string());
                let sparse = rec.sparse.filter(|v| v.nnz() > 0);
                if need_wal {
                    wal_ops.push(WalOp::Upsert {
                        id: id.clone(),
                        doc_id: rec.doc_id.clone(),
                        vec: WalVector::F64(rec.vector),
                        payload_json: encode_payload_json(&rec.payload),
                        sparse: sparse.clone(),
                    });
                }
                prepared.push((id, rec.doc_id, padded_i16, norm, rec.payload, sparse));
            }

            guard.ensure_dim_and_index(first_dim)?;
            let mut ids = Vec::with_capacity(prepared.len());
            for (id, doc_id, padded_i16, norm, payload, sparse) in prepared {
                ids.push(id.clone());
                guard.insert_slot(id, doc_id, &padded_i16, norm, payload, sparse.as_ref())?;
            }
            guard.record_wal_ops(&wal_ops)?;
            guard.maybe_auto_compact()?;
            Ok(ids)
        })
    }

    /// Strict update-only (`f32`): returns `Ok(false)` if `id` does not exist or was deleted.
    /// Never creates or resurrects a record.
    pub fn update(&self, id: &str, vector: Option<&[f32]>, payload: Option<Value>) -> Result<bool> {
        self.mutate(|guard| {
            guard.ensure_writable()?;
            let Some(slot) = guard.visible_slot(id) else {
                return Ok(false);
            };
            if let Some(ref p) = payload {
                validate_expiry(p)?;
            }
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
                let new_payload = match payload {
                    Some(p) => p,
                    None => guard.payloads.read_value(slot)?,
                };
                let sparse = guard.sparse.row(slot);
                if need_wal {
                    wal_ops.push(WalOp::Upsert {
                        id: id.to_string(),
                        doc_id: doc_id.clone(),
                        vec: WalVector::F32(vec.to_vec()),
                        payload_json: encode_payload_json(&new_payload),
                        sparse: sparse.clone(),
                    });
                }
                guard.insert_slot(
                    id.to_string(),
                    doc_id,
                    &padded_i16,
                    norm,
                    new_payload,
                    sparse.as_ref(),
                )?;
                guard.record_wal_ops(&wal_ops)?;
                guard.maybe_auto_compact()?;
            } else if let Some(new_payload) = payload {
                if need_wal {
                    wal_ops.push(WalOp::UpdatePayload {
                        id: id.to_string(),
                        payload_json: encode_payload_json(&new_payload),
                    });
                }
                if guard.meta_index.has_fields() {
                    let old_payload = guard.payloads.read_value(slot)?;
                    guard
                        .meta_index
                        .update_slot(slot, &old_payload, &new_payload);
                }
                guard.expiry.set(slot, expiry_of(&new_payload));
                guard.payloads.set(slot, new_payload);
                guard.record_wal_ops(&wal_ops)?;
            }
            Ok(true)
        })
    }

    /// Strict partial payload merge (`patch` must be a JSON object): deep-merges keys into the
    /// existing payload for `id`. Returns `Ok(false)` if `id` is missing or deleted.
    pub fn patch_payload(&self, id: &str, patch: Value) -> Result<bool> {
        if !patch.is_object() {
            return Err(UltrafineError::InvalidParameter(
                "patch_payload requires a JSON object".to_string(),
            ));
        }
        self.mutate(|guard| {
            guard.ensure_writable()?;
            let Some(slot) = guard.visible_slot(id) else {
                return Ok(false);
            };
            let old_payload = guard.payloads.read_value(slot)?;
            let new_payload = merge_json_patch(&old_payload, &patch);
            validate_expiry(&new_payload)?;
            let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();
            let wal_ops = if need_wal {
                vec![WalOp::UpdatePayload {
                    id: id.to_string(),
                    payload_json: encode_payload_json(&new_payload),
                }]
            } else {
                Vec::new()
            };
            if guard.meta_index.has_fields() {
                guard
                    .meta_index
                    .update_slot(slot, &old_payload, &new_payload);
            }
            guard.expiry.set(slot, expiry_of(&new_payload));
            guard.payloads.set(slot, new_payload);
            guard.record_wal_ops(&wal_ops)?;
            Ok(true)
        })
    }

    /// Create (or rebuild) an opt-in metadata index on `field` (supports dotted nested keys).
    pub fn create_payload_index(&self, field: &str, kind: FieldIndexType) -> Result<()> {
        if field.is_empty() {
            return Err(UltrafineError::InvalidParameter(
                "indexed field name must be non-empty".to_string(),
            ));
        }
        let mut guard = self.inner.write().expect("store lock poisoned");
        guard.ensure_writable()?;
        guard.meta_index.create_empty_field(field.to_string(), kind);
        let live_slots = guard.meta_index.live_slots_vec();
        for slot in live_slots {
            let payload = guard.payloads.read_value(slot)?;
            guard.meta_index.index_slot_for_field(field, slot, &payload);
        }
        if guard.auto_persist && guard.persist_dir.is_some() {
            guard.checkpoint_inner()?;
        }
        Ok(())
    }

    /// Drop an opt-in metadata index by field name, returning `true` if it existed.
    pub fn drop_payload_index(&self, field: &str) -> Result<bool> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        guard.ensure_writable()?;
        let removed = guard.meta_index.drop_field(field);
        if removed && guard.auto_persist && guard.persist_dir.is_some() {
            guard.checkpoint_inner()?;
        }
        Ok(removed)
    }

    /// List configured opt-in metadata indexes (`(field, FieldIndexType)` sorted by field name).
    #[must_use]
    pub fn list_payload_indexes(&self) -> Vec<(String, FieldIndexType)> {
        self.inner
            .read()
            .expect("store lock poisoned")
            .meta_index
            .schema()
    }

    /// Delete records by external ID (silent on missing IDs). Returns count deleted.
    pub fn delete(&self, ids: &[String]) -> Result<usize> {
        self.mutate(|guard| {
            guard.ensure_writable()?;
            let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();
            let mut wal_ops = Vec::new();
            let mut deleted = 0usize;
            for id in ids {
                if let Some(&slot) = guard.id_to_slot.get(id) {
                    guard.tombstone_slot(slot)?;
                    deleted += 1;
                    if need_wal {
                        wal_ops.push(WalOp::Delete { id: id.clone() });
                    }
                }
            }
            if deleted > 0 {
                guard.record_wal_ops(&wal_ops)?;
                guard.maybe_auto_compact()?;
            }
            Ok(deleted)
        })
    }

    /// Cascade delete all slots sharing `doc_id`. Returns count deleted.
    pub fn delete_by_doc_id(&self, doc_id: &str) -> Result<usize> {
        self.mutate(|guard| {
            guard.ensure_writable()?;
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
                guard.tombstone_slot(slot)?;
            }
            guard.record_wal_ops(&wal_ops)?;
            guard.maybe_auto_compact()?;
            Ok(count)
        })
    }

    /// Delete all live records matching `filter`. Returns count deleted.
    pub fn delete_by_filter(&self, filter: &FilterExpr) -> Result<usize> {
        self.mutate(|guard| {
            guard.ensure_writable()?;
            let matching = guard.eval_filter_bitmap(filter, None)?;
            let count = matching.len() as usize;
            let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();
            let mut wal_ops = if need_wal {
                Vec::with_capacity(count)
            } else {
                Vec::new()
            };
            for slot_u32 in matching {
                let slot = slot_u32 as usize;
                if need_wal {
                    let id = guard.slot_to_id[slot]
                        .clone()
                        .expect("live slot must have id");
                    wal_ops.push(WalOp::Delete { id });
                }
                guard.tombstone_slot(slot)?;
            }
            if count > 0 {
                guard.record_wal_ops(&wal_ops)?;
                guard.maybe_auto_compact()?;
            }
            Ok(count)
        })
    }

    /// Fetch one record by ID (`None` if missing or deleted), propagating disk payload errors.
    pub fn try_get(&self, id: &str) -> Result<Option<StoredRecord>> {
        let guard = self.read_healthy()?;
        let Some(slot) = guard.visible_slot(id) else {
            return Ok(None);
        };
        let payload = guard.payloads.read_value(slot)?;
        Ok(Some(StoredRecord {
            id: id.to_string(),
            doc_id: guard.slot_to_doc_id[slot].clone(),
            payload,
        }))
    }

    /// Fetch one record by ID (`None` if missing or deleted). A corrupt on-disk payload also
    /// yields `None`; use [`Self::try_get`] to surface it.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<StoredRecord> {
        self.try_get(id).ok().flatten()
    }

    /// Fetch multiple records by ID (silent on missing IDs, preserves found input order).
    ///
    /// A payload that fails its on-disk CRC32/JSON check is returned as `null`; use
    /// [`Self::try_get_many`] to surface the corruption instead.
    #[must_use]
    pub fn get_many(&self, ids: &[String]) -> Vec<StoredRecord> {
        // Lenient: only a poisoned store errors here, and it yields nothing (see `try_get_many`).
        self.get_many_impl(ids, false).unwrap_or_default()
    }

    /// Like [`Self::get_many`], but a corrupt on-disk payload is an error, not `null`.
    pub fn try_get_many(&self, ids: &[String]) -> Result<Vec<StoredRecord>> {
        self.get_many_impl(ids, true)
    }

    fn get_many_impl(&self, ids: &[String], strict: bool) -> Result<Vec<StoredRecord>> {
        let guard = self.read_healthy()?;
        let mut out = Vec::new();
        for id in ids {
            if let Some(slot) = guard.visible_slot(id) {
                let payload = read_payload(&guard.payloads, slot, strict)?;
                out.push(StoredRecord {
                    id: id.clone(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    payload,
                });
            }
        }
        Ok(out)
    }

    /// List live records matching optional `filter`, capped at optional `limit`.
    ///
    /// A payload that fails its on-disk CRC32/JSON check is returned as `null` (and can then
    /// fail to match a filter); use [`Self::try_list`] to surface the corruption instead.
    #[must_use]
    pub fn list(&self, filter: Option<&FilterExpr>, limit: Option<usize>) -> Vec<StoredRecord> {
        // Lenient: only a poisoned store errors here, and it yields nothing (see `try_list`).
        self.list_impl(filter, limit, false).unwrap_or_default()
    }

    /// Like [`Self::list`], but a corrupt on-disk payload is an error, not `null`.
    pub fn try_list(
        &self,
        filter: Option<&FilterExpr>,
        limit: Option<usize>,
    ) -> Result<Vec<StoredRecord>> {
        self.list_impl(filter, limit, true)
    }

    /// Cursor-paginated listing in slot order, optionally with each record's [`ExactVector`].
    ///
    /// Pass `cursor = None` for the first page and the returned `next` for the following ones.
    /// Every page costs `O(limit)` work plus skipped tombstones/non-matches, not `O(n)`.
    /// Within one layout epoch, records alive and unmodified for the whole walk appear exactly
    /// once, in the same order as [`Self::list`]; a record re-upserted mid-walk moves to a
    /// new, later slot and may appear again. With a filter, `next` points at the next
    /// candidate slot, so the final page can be empty. Corrupt payloads are errors (strict).
    ///
    /// # Errors
    /// `InvalidParameter` for `limit == 0` or a stale cursor (see [`ListCursor`]); disk payload
    /// read errors.
    pub fn list_page(
        &self,
        filter: Option<&FilterExpr>,
        limit: usize,
        cursor: Option<ListCursor>,
        with_vectors: bool,
    ) -> Result<ListPage> {
        if limit == 0 {
            return Err(UltrafineError::InvalidParameter(
                "list_page limit must be > 0".to_string(),
            ));
        }
        let guard = self.read_healthy()?;
        let n_slots = guard.tombstones.len();
        let start = match cursor {
            None => 0,
            Some(c) if c.epoch == guard.layout_epoch => {
                usize::try_from(c.slot).unwrap_or(usize::MAX).min(n_slots)
            }
            Some(_) => {
                return Err(UltrafineError::InvalidParameter(
                    "stale list cursor: slots were renumbered by compact()/clear() or the store \
                     was reopened; restart from the first page"
                        .to_string(),
                ));
            }
        };
        let mut picked: Vec<(usize, Value)> = Vec::new();
        let expired = guard.expired_now().unwrap_or_default();
        let next_slot = if let Some(f) = filter {
            let plan = guard.meta_index.evaluate(f);
            let mut candidates = &plan.definite | &plan.uncertain;
            candidates -= &expired;
            candidates.remove_range(..u32::try_from(start).unwrap_or(u32::MAX));
            let mut it = candidates.iter();
            while picked.len() < limit {
                let Some(slot_u32) = it.next() else { break };
                let slot = slot_u32 as usize;
                let payload = guard.payloads.read_value(slot)?;
                if plan.definite.contains(slot_u32) || f.matches(&payload) {
                    picked.push((slot, payload));
                }
            }
            it.next().map(|s| s as usize)
        } else {
            let mut live = (start..n_slots)
                .filter(|&slot| !guard.tombstones[slot] && !expired.contains(slot as u32));
            while picked.len() < limit {
                let Some(slot) = live.next() else { break };
                picked.push((slot, guard.payloads.read_value(slot)?));
            }
            live.next()
        };
        let mut scratch = Vec::new();
        let vectors = with_vectors.then(|| {
            picked
                .iter()
                .map(|&(slot, _)| guard.exact_vector(slot, &mut scratch))
                .collect()
        });
        let sparse = with_vectors.then(|| {
            picked
                .iter()
                .map(|&(slot, _)| guard.sparse.row(slot))
                .collect()
        });
        let records = picked
            .into_iter()
            .map(|(slot, payload)| StoredRecord {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                payload,
            })
            .collect();
        Ok(ListPage {
            records,
            vectors,
            sparse,
            next: next_slot.map(|slot| ListCursor {
                epoch: guard.layout_epoch,
                slot: slot as u64,
            }),
        })
    }

    fn list_impl(
        &self,
        filter: Option<&FilterExpr>,
        limit: Option<usize>,
        strict: bool,
    ) -> Result<Vec<StoredRecord>> {
        let guard = self.read_healthy()?;
        let mut out = Vec::new();
        let cap = limit.unwrap_or(usize::MAX);
        if cap == 0 {
            return Ok(out);
        }
        let expired = guard.expired_now().unwrap_or_default();
        if let Some(f) = filter {
            let plan = guard.meta_index.evaluate(f);
            for slot_u32 in &(&plan.definite | &plan.uncertain) - &expired {
                let slot = slot_u32 as usize;
                let payload = read_payload(&guard.payloads, slot, strict)?;
                if !plan.definite.contains(slot_u32) && !f.matches(&payload) {
                    continue;
                }
                out.push(StoredRecord {
                    id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    payload,
                });
                if out.len() >= cap {
                    break;
                }
            }
        } else {
            for slot in guard.meta_index.live_slots_vec() {
                if expired.contains(slot as u32) {
                    continue;
                }
                let payload = read_payload(&guard.payloads, slot, strict)?;
                out.push(StoredRecord {
                    id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    payload,
                });
                if out.len() >= cap {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Count live, unexpired records, optionally matching `filter` (zero disk payload reads when
    /// covered by opt-in metadata indexes).
    pub fn count(&self, filter: Option<&FilterExpr>) -> Result<usize> {
        let guard = self.read_healthy()?;
        let expired = guard.expired_now();
        match filter {
            None => Ok(guard.visible_count()),
            Some(expr) => {
                let mut matching = guard.eval_filter_bitmap(expr, None)?;
                if let Some(e) = expired {
                    matching -= e;
                }
                Ok(matching.len() as usize)
            }
        }
    }

    /// BLAKE3 fingerprint of the logical live state: equal iff the stores hold
    /// the same visible records, independent of upsert order, tombstones, `compact()`,
    /// generations, WAL vs checkpoint and mmap vs memory. Records expired at `now_ms`
    /// (default: the store clock) are excluded, so replicas compare at one shared instant.
    ///
    /// Encoding (all integers LE, variable fields length-prefixed): domain tag, `metric`,
    /// tagged `dim`, record count, then per record sorted by `id`: `id`, tagged `doc_id`, the
    /// exact `i16` reference row at logical `dim`, the Q20.20 norm, and the canonical payload
    /// (see [`crate::state_hash`]). Payload indexes are access paths, not state, so excluded.
    pub fn state_hash(&self, now_ms: Option<u64>) -> Result<[u8; 32]> {
        let guard = self.read_healthy()?;
        let now = now_ms.unwrap_or_else(|| guard.clock.now_ms());
        let expired = guard.expiry.expired_bitmap(now).unwrap_or_default();
        let mut live: Vec<(&str, usize)> = guard
            .id_to_slot
            .iter()
            .filter(|&(_, &slot)| !expired.contains(slot as u32))
            .map(|(id, &slot)| (id.as_str(), slot))
            .collect();
        live.sort_unstable_by(|a, b| a.0.cmp(b.0));

        let mut h = StateHasher::new();
        h.bytes(guard.metric.as_str().as_bytes());
        match guard.dim {
            None => h.u8(0),
            Some(d) => {
                h.u8(1);
                h.u64(d as u64);
            }
        }
        h.u64(live.len() as u64);
        let mut scratch = Vec::new();
        for &(id, slot) in &live {
            h.bytes(id.as_bytes());
            h.opt_str(guard.slot_to_doc_id[slot].as_deref());
            let v = guard.exact_vector(slot, &mut scratch);
            h.i16s(&v.codes);
            h.u64(v.norm_q20);
            h.json(&guard.payloads.read_value(slot)?);
        }
        // Sparse section, appended (after the length-prefixed record section) only when a
        // visible record has a sparse part, so sparse-free states hash as before. Rows are
        // canonical, hence history-independent.
        if live.iter().any(|&(_, s)| guard.sparse.row_nnz(s) > 0) {
            h.u8(b'S');
            for &(_, slot) in &live {
                let (dims, ws) = guard.sparse.row_parts(slot);
                h.u64(dims.len() as u64);
                for (&d, &w) in dims.iter().zip(ws) {
                    h.u64((u64::from(d) << 16) | u64::from(w));
                }
            }
        }
        Ok(h.finalize())
    }

    /// Replace the clock used for TTL reads and [`Self::purge_expired`] (default:
    /// [`crate::ttl::SystemClock`]). Inject a [`crate::ttl::ManualClock`] in tests.
    pub fn set_clock(&self, clock: Arc<dyn Clock>) {
        self.inner.write().expect("store lock poisoned").clock = clock;
    }

    /// The store clock's current time (Unix ms).
    #[must_use]
    pub fn now_ms(&self) -> u64 {
        self.inner
            .read()
            .expect("store lock poisoned")
            .clock
            .now_ms()
    }

    /// Physically delete every record whose `expires_at_ms <= now` (store clock), as ordinary
    /// `Delete` WAL ops. Returns the number purged.
    ///
    /// Reads already hide expired records, so a purge at `t` is unobservable to any read at
    /// `t' >= t` (Lean `purge_sound` (`Wal/Model.lean`)); it only reclaims space. If the wall clock steps
    /// backwards past `t`, records purged at `t` stay gone although they would be visible again.
    pub fn purge_expired(&self) -> Result<usize> {
        self.mutate(|guard| {
            guard.ensure_writable()?;
            let Some(expired) = guard.expired_now() else {
                return Ok(0);
            };
            let need_wal = guard.auto_persist && guard.persist_dir.is_some() && guard.wal.is_some();
            let mut wal_ops = Vec::with_capacity(if need_wal { expired.len() as usize } else { 0 });
            for slot_u32 in &expired {
                let slot = slot_u32 as usize;
                if need_wal {
                    let id = guard.slot_to_id[slot]
                        .clone()
                        .expect("live slot must have id");
                    wal_ops.push(WalOp::Delete { id });
                }
                guard.tombstone_slot(slot)?;
            }
            guard.record_wal_ops(&wal_ops)?;
            guard.maybe_auto_compact()?;
            Ok(expired.len() as usize)
        })
    }

    /// Remove all records from the store (retaining configured `dim`, `metric`, and payload indexes).
    pub fn clear(&self) -> Result<()> {
        self.mutate(|guard| {
            guard.ensure_writable()?;
            guard.clear_state()?;
            guard.record_wal_ops(&[WalOp::Clear])?;
            Ok(())
        })
    }

    /// Compact tombstones and hybrid `MmapPlusDelta` into a dense contiguous index.
    pub fn compact(&self) -> Result<()> {
        let mut guard = self.inner.write().expect("store lock poisoned");
        guard.ensure_writable()?;
        guard.compact_inner()
    }

    /// Single-query certified exact Top-k search (`f32`).
    pub fn search(&self, query: &[f32], opts: &SearchOptions) -> Result<StoreSearchResult> {
        opts.tie_policy()?;
        let guard = self.read_healthy()?;
        let Some(dim) = guard.dim else {
            validate_finite_f32(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let padded_dim = guard.index.as_ref().unwrap().padded_dim();
        let (q_padded, q_norm) = prepare_unit_f32_padded(query, padded_dim)?;
        let res = guard.search_padded(&q_padded, q_norm, opts)?;
        self.telemetry.record(&res.cert);
        Ok(res)
    }

    /// Exact sparse top-`k`: `Σ q_j·w_j` over the records' sparse parts, only
    /// records scoring > 0 (so fewer than `k` may come back), ordered by (score desc, id asc)
    /// and equal to brute force. Honours `k`, `filter`, `allowed_ids`, `allowed_doc_ids` and
    /// TTL; the dense-only options `score_threshold` and `dedup_by_doc_id` are rejected.
    pub fn search_sparse(
        &self,
        query: &SparseVector,
        opts: &SearchOptions,
    ) -> Result<SparseSearchResult> {
        if opts.score_threshold.is_some() || opts.dedup_by_doc_id {
            return Err(UltrafineError::InvalidParameter(
                "search_sparse supports k, filter, allowed_ids and allowed_doc_ids only"
                    .to_string(),
            ));
        }
        let policy = opts.tie_policy()?;
        let guard = self.read_healthy()?;
        let slots = guard.candidate_slots(opts)?;
        let tombstones = &guard.tombstones;
        let ids = &guard.slot_to_id;
        let (top, stats) = guard.sparse.search_by(
            query,
            opts.k,
            |slot| {
                !tombstones[slot]
                    && slots
                        .as_ref()
                        .is_none_or(|allowed| allowed.binary_search(&slot).is_ok())
            },
            |slot| ids[slot].as_deref(),
            policy,
        );
        let mut hits = Vec::with_capacity(top.len());
        for (slot, score) in top {
            hits.push(SparseSearchHit {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                score,
                payload: guard.payloads.read_value(slot)?,
            });
        }
        Ok(SparseSearchResult { hits, stats })
    }

    /// The sparse part of a visible record (`None` if absent, expired or without one).
    #[must_use]
    pub fn get_sparse(&self, id: &str) -> Option<SparseVector> {
        let guard = self.inner.read().expect("store lock poisoned");
        let slot = guard.visible_slot(id)?;
        guard.sparse.row(slot)
    }

    /// The collection's sparse weight scale (set by [`StoreConfig::with_sparse_scale`]).
    #[must_use]
    pub fn sparse_scale(&self) -> Option<u32> {
        self.inner.read().expect("store lock poisoned").sparse_scale
    }

    /// Quantize float sparse weights with the collection's scale (documents and queries alike):
    /// `round_ties_even(w·scale)` → `u16`, rejecting non-finite, negative or overflowing weights.
    ///
    /// # Errors
    /// `InvalidParameter` when the store has no `sparse_scale`, or on a bad weight.
    pub fn quantize_sparse(&self, indices: Vec<u32>, weights: &[f64]) -> Result<SparseVector> {
        let scale = self.sparse_scale().ok_or_else(|| {
            UltrafineError::InvalidParameter(
                "the store has no sparse_scale (StoreConfig::with_sparse_scale)".to_string(),
            )
        })?;
        crate::sparse::quantize_weights(indices, weights, scale)
    }

    /// Single-query certified exact Top-k search (`f64`).
    pub fn search_f64(&self, query: &[f64], opts: &SearchOptions) -> Result<StoreSearchResult> {
        opts.tie_policy()?;
        let guard = self.read_healthy()?;
        let Some(dim) = guard.dim else {
            validate_finite_f64(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let padded_dim = guard.index.as_ref().unwrap().padded_dim();
        let (q_padded, q_norm) = prepare_unit_f64_padded(query, padded_dim)?;
        let res = guard.search_padded(&q_padded, q_norm, opts)?;
        self.telemetry.record(&res.cert);
        Ok(res)
    }

    /// Batch search across multiple `f32` queries.
    pub fn search_batch(
        &self,
        queries: &[Vec<f32>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        opts.tie_policy()?;
        let guard = self.read_healthy()?;
        let Some(dim) = guard.dim else {
            for q in queries {
                validate_finite_f32(q)?;
            }
            let out: Vec<StoreSearchResult> = queries
                .iter()
                .map(|_| {
                    let res = StoreSearchResult {
                        hits: Vec::new(),
                        cert: empty_cert(opts.k, 0),
                    };
                    self.telemetry.record(&res.cert);
                    res
                })
                .collect();
            return Ok(out);
        };
        let padded_dim = guard.index.as_ref().unwrap().padded_dim();
        let (padded, q_norms): (Vec<Vec<i16>>, Vec<u64>) = queries
            .iter()
            .map(|q| {
                if q.len() != dim {
                    return Err(UltrafineError::DimMismatch {
                        expected: dim,
                        got: q.len(),
                    });
                }
                prepare_unit_f32_padded(q, padded_dim)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let results = guard.search_batch_padded(&padded, &q_norms, opts)?;
        for res in &results {
            self.telemetry.record(&res.cert);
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
        if opts.with_ties || opts.max_results.is_some() {
            return Err(UltrafineError::InvalidParameter(
                "search_mmr re-ranks with its own k: with_ties / max_results are not supported"
                    .to_string(),
            ));
        }
        let guard = self.read_healthy()?;
        let Some(dim) = guard.dim else {
            validate_finite_f32(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let index = guard.index.as_ref().unwrap();
        let (q_padded, _) = prepare_unit_f32_padded(query, index.padded_dim())?;
        let slots = guard.candidate_slots(opts)?;
        let total_candidates = slots.as_deref().map_or(index.len(), <[usize]>::len);
        if total_candidates == 0 || opts.k == 0 {
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, total_candidates),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        }
        let res = index.search_mmr_padded_i16(
            &q_padded,
            slots.as_deref(),
            opts.k,
            fetch_k,
            lambda_mult,
            opts.parallel,
            &ById::new(&guard.slot_to_id, TiePolicy::Cut),
        )?;
        let mut hits = Vec::with_capacity(res.indices.len());
        for (slot, raw_sc) in res.indices.into_iter().zip(res.scores) {
            let cos = (raw_sc as f64).clamp(-1.0, 1.0);
            let payload = guard.payloads.read_value(slot)?;
            hits.push(StoreSearchHit {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                score: cos.clamp(0.0, 1.0),
                raw_score: cos,
                payload,
            });
        }
        self.telemetry.record(&res.cert);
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
            count: guard.visible_count(),
            dim: guard.dim,
            metric: guard.metric,
            tombstones: guard.tombstones.len().saturating_sub(guard.live_count),
            is_mmap: guard.index.as_ref().is_some_and(|i| i.is_mmap_backed()),
        }
    }

    /// Offline integrity scan of this store's persisted directory: manifest, `store_state.json`,
    /// every `payloads.bin` frame (length, CRC32, JSON), `index.ufv` / `exact_i16.bin` header
    /// and layout sizes, every 64 KiB block of every generation file against `checksums.bin`
    /// (see [`crate::checksum`]), and every WAL frame (CRC32, sequence, op decoding). Read-only: nothing
    /// is repaired. Holds the store's read lock for the duration, so writers wait.
    ///
    /// Only what is on disk is checked: WAL frames still buffered under
    /// [`FsyncPolicy::Batched`](crate::FsyncPolicy) / `None` are not seen until [`Self::flush`].
    ///
    /// # Errors
    /// [`UltrafineError::InvalidParameter`] for an in-memory store; I/O errors reaching the
    /// directory. Damage is reported in the [`VerifyReport`], not as an error.
    pub fn verify(&self) -> Result<VerifyReport> {
        let guard = self.read_healthy()?;
        let Some(dir) = guard.persist_dir.clone() else {
            return Err(UltrafineError::InvalidParameter(
                "verify() requires a persisted store".to_string(),
            ));
        };
        verify_dir_unlocked(&dir)
    }

    /// [`Self::verify`] a store directory without opening it, under a shared `.lock` (fails
    /// with [`UltrafineError::StoreLocked`] while a writer holds it). Works on stores too
    /// damaged to open.
    pub fn verify_dir(dir: impl AsRef<Path>) -> Result<VerifyReport> {
        let dir = dir.as_ref();
        let _lock = if dir.is_dir() {
            DirLock::acquire_shared(dir)?
        } else {
            None
        };
        verify_dir_unlocked(dir)
    }

    /// Re-hash up to `max_bytes` (at least one block) of the active generation against its
    /// `checksums.bin`, starting at `cursor` (`None` = from the beginning), and return where to
    /// resume. Call repeatedly until `next` is `None` to scrub a whole generation in small,
    /// bounded steps; each step holds the store's read lock only for its own budget. Works on
    /// writable and read-only stores. A cursor from an older generation restarts the scrub
    /// (`restarted = true`), since a checkpoint replaced every file.
    ///
    /// # Errors
    /// [`UltrafineError::InvalidParameter`] for an in-memory store; `CorruptIndex` when
    /// `checksums.bin` itself is damaged (see [`Self::verify`] for a full report).
    pub fn scrub(&self, cursor: Option<ScrubCursor>, max_bytes: u64) -> Result<ScrubProgress> {
        let guard = self.read_healthy()?;
        let Some(dir) = guard.persist_dir.clone() else {
            return Err(UltrafineError::InvalidParameter(
                "scrub() requires a persisted store".to_string(),
            ));
        };
        let gen_id = guard.gen_id;
        let mut progress = ScrubProgress {
            gen_id,
            has_checksums: false,
            restarted: false,
            blocks_checked: 0,
            bytes_checked: 0,
            issues: Vec::new(),
            next: None,
        };
        if gen_id == 0 {
            return Ok(progress);
        }
        let gen = gen_dir_name(gen_id);
        let gen_dir = dir.join(&gen);
        let Some(table) = checksum::read_checksums(&gen_dir)? else {
            return Ok(progress);
        };
        progress.has_checksums = true;
        let (mut file_idx, mut block) = match cursor {
            Some(c) if c.gen_id == gen_id => (c.file, c.block),
            Some(_) => {
                progress.restarted = true;
                (0, 0)
            }
            None => (0, 0),
        };
        let bs = table.block_bytes;
        let mut budget = usize::try_from(max_bytes / bs as u64)
            .unwrap_or(usize::MAX)
            .max(1);
        while let Some(f) = table.files.get(file_idx) {
            if budget == 0 {
                progress.next = Some(ScrubCursor {
                    gen_id,
                    file: file_idx,
                    block,
                });
                break;
            }
            let file = format!("{gen}/{}", f.name);
            match checksum::check_blocks(&gen_dir.join(&f.name), f, bs, block, budget) {
                Err(e) => {
                    progress.issues.push(ScrubIssue {
                        file,
                        block: None,
                        detail: e.to_string(),
                    });
                    file_idx += 1;
                    block = 0;
                }
                Ok(bc) => {
                    budget -= bc.blocks_checked;
                    progress.blocks_checked += bc.blocks_checked;
                    progress.bytes_checked += bc.bytes_checked;
                    for b in bc.bad_blocks {
                        progress.issues.push(ScrubIssue {
                            file: file.clone(),
                            block: Some(b),
                            detail: format!(
                                "CRC32 mismatch in block {b} (byte {})",
                                b as u64 * bs as u64
                            ),
                        });
                    }
                    block += bc.blocks_checked;
                    if block >= f.block_crcs.len() {
                        file_idx += 1;
                        block = 0;
                    }
                }
            }
        }
        Ok(progress)
    }

    /// Detailed runtime observability metrics, storage sizes, and cumulative search telemetry.
    #[must_use]
    pub fn stats(&self) -> StoreStats {
        let guard = self.inner.read().expect("store lock poisoned");
        let total_slots = guard.tombstones.len();
        let tombstones = total_slots.saturating_sub(guard.live_count);
        let expired_unpurged = guard.expiry.expired_count(guard.clock.now_ms());
        let tombstone_ratio = if total_slots == 0 {
            0.0
        } else {
            tombstones as f64 / total_slots as f64
        };
        let total_queries = self.telemetry.total_queries.load(Ordering::Relaxed);
        let total_candidates_scanned = self
            .telemetry
            .total_candidates_scanned
            .load(Ordering::Relaxed);
        let total_exact_reads = self.telemetry.total_exact_reads.load(Ordering::Relaxed);
        let total_pruned = self.telemetry.total_pruned.load(Ordering::Relaxed);
        let overall_pruning_ratio = if total_candidates_scanned == 0 {
            0.0
        } else {
            total_pruned as f64 / total_candidates_scanned as f64
        };
        StoreStats {
            name: guard.name.clone(),
            count: guard.live_count - expired_unpurged,
            total_slots,
            tombstones,
            tombstone_ratio,
            dim: guard.dim,
            metric: guard.metric,
            gen_id: guard.gen_id,
            last_seq: guard.last_seq,
            wal_bytes: guard.wal.as_ref().map_or(0, WalWriter::bytes_written),
            wal_ops: guard.wal.as_ref().map_or(0, WalWriter::ops_written),
            is_mmap: guard.index.as_ref().is_some_and(|i| i.is_mmap_backed()),
            is_payload_disk_backed: guard.payloads.is_disk_backed(),
            quantized_ram_bytes: guard
                .index
                .as_ref()
                .map_or(0, VerifiedIndex::quantized_ram_bytes),
            exact_store_bytes: guard
                .index
                .as_ref()
                .map_or(0, VerifiedIndex::exact_store_bytes),
            payload_disk_bytes: guard.payloads.disk_bytes(),
            indexed_fields: guard.meta_index.schema(),
            total_queries,
            total_candidates_scanned,
            total_exact_reads,
            total_pruned,
            overall_pruning_ratio,
            ttl_records: guard.expiry.len(),
            expired_unpurged,
        }
    }

    #[must_use]
    /// Number of live records visible now (expired-but-unpurged records excluded).
    pub fn len(&self) -> usize {
        self.inner
            .read()
            .expect("store lock poisoned")
            .visible_count()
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

    #[must_use]
    pub fn is_payload_disk_backed(&self) -> bool {
        self.inner
            .read()
            .expect("store lock poisoned")
            .payloads
            .is_disk_backed()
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
