//! Core verified index, quantization, `mmap` exact-fallback store, and Top-k engine.

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use memmap2::Mmap;
use rayon::prelude::*;

use crate::error::{Result, UltrafineError};
use crate::simd::{
    dot_i16_i16, dot_i16_le_bytes, score_doc_blocks, score_docs_tracked_with_tier, SimdTier,
};

/// Fixed block size for asymmetric blockwise INT8 quantization (`32` dims/block).
pub const BLOCK_SIZE: usize = 32;

/// Fixed-point integer scale for reference vectors (`i16::MAX = 32767`, guarantees
/// `[-1.0, 1.0]` fits strictly inside `[-32767, 32767]` with zero overflow).
pub const S_REF: i64 = 32767;

const Q_RANGE: i32 = 255; // u8::MAX for INT8 asymmetric quantization
const UFV1_MAGIC: &[u8; 8] = b"UFV1\0\0\0\0";
const UFV2_MAGIC: &[u8; 8] = b"UFV2\0\0\0\0";
const UFV1_VERSION: u32 = 1;
const UFV2_VERSION: u32 = 2;
const UFV1_HEADER_LEN: usize = 36;
const UFV2_HEADER_LEN: usize = 40;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Compute `padded_dim = logical_dim.next_multiple_of(BLOCK_SIZE)` with validation.
#[inline]
#[must_use = "returns the validated padded dimension"]
pub fn padded_dim_for(logical_dim: usize) -> Result<usize> {
    if logical_dim == 0 {
        return Err(UltrafineError::InvalidDim { dim: 0 });
    }
    Ok(logical_dim.next_multiple_of(BLOCK_SIZE))
}

/// Exact integer ceiling square root: `ceilsqrt_u64(n)` is the smallest `s` with `s * s >= n`.
#[inline]
#[must_use]
pub fn ceilsqrt_u64(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let m = n - 1;
    let s = m.isqrt() + 1;
    debug_assert!((s as u128) * (s as u128) >= n as u128);
    debug_assert!(((s - 1) as u128) * ((s - 1) as u128) < n as u128);
    s
}

/// Validate that all `f32` coordinates are finite.
#[inline]
pub fn validate_finite_f32(src: &[f32]) -> Result<()> {
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
    }
    Ok(())
}

/// Validate that all `f64` coordinates are finite.
#[inline]
pub fn validate_finite_f64(src: &[f64]) -> Result<()> {
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
    }
    Ok(())
}

/// Quantize `src` (`logical_dim`) into `dst` (`padded_dim >= logical_dim`), zero-padding trailing
/// elements. Rejects any `NaN`/`Inf` coordinate.
#[inline]
pub fn quantize_f32_to_i16_padded(src: &[f32], dst: &mut [i16]) -> Result<()> {
    if dst.len() < src.len() {
        return Err(UltrafineError::DimMismatch {
            expected: src.len(),
            got: dst.len(),
        });
    }
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
        let clamped = x.clamp(-1.0, 1.0);
        let scaled = (clamped as f64 * (S_REF as f64)).round_ties_even() as i64;
        dst[idx] = scaled.clamp(-S_REF, S_REF) as i16;
    }
    dst[src.len()..].fill(0);
    Ok(())
}

/// Quantize `f64` `src` (`logical_dim`) into `dst` (`padded_dim >= logical_dim`), zero-padding
/// trailing elements. Rejects any `NaN`/`Inf` coordinate.
#[inline]
pub fn quantize_f64_to_i16_padded(src: &[f64], dst: &mut [i16]) -> Result<()> {
    if dst.len() < src.len() {
        return Err(UltrafineError::DimMismatch {
            expected: src.len(),
            got: dst.len(),
        });
    }
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
        let clamped = x.clamp(-1.0, 1.0);
        let scaled = (clamped * (S_REF as f64)).round_ties_even() as i64;
        dst[idx] = scaled.clamp(-S_REF, S_REF) as i16;
    }
    dst[src.len()..].fill(0);
    Ok(())
}

/// Convert a single `f32` vector (typically L2-normalized in `[-1, 1]`) to exact `i16` reference.
/// Uses `round_ties_even` (`f32::round_ties_even` matches NumPy `np.rint`).
#[inline]
pub fn quantize_f32_to_i16(src: &[f32], dst: &mut [i16]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(UltrafineError::DimMismatch {
            expected: src.len(),
            got: dst.len(),
        });
    }
    quantize_f32_to_i16_padded(src, dst)
}

/// Exact reference vector backing store (in-memory, disk-backed `mmap`, or hybrid `mmap + delta`).
pub enum ExactStore {
    Memory(Vec<i16>),
    Mmap {
        mmap: Mmap,
        path: PathBuf,
    },
    MmapPlusDelta {
        base_mmap: Mmap,
        base_path: PathBuf,
        base_docs: usize,
        delta_i16: Vec<i16>,
    },
}

impl ExactStore {
    #[inline]
    pub fn doc_slice<'a>(
        &'a self,
        doc_idx: usize,
        padded_dim: usize,
        scratch: &'a mut [i16],
    ) -> &'a [i16] {
        match self {
            ExactStore::Memory(buf) => {
                let start = doc_idx * padded_dim;
                &buf[start..start + padded_dim]
            }
            ExactStore::Mmap { mmap, .. } => {
                let byte_start = doc_idx * padded_dim * 2;
                let bytes = &mmap[byte_start..byte_start + padded_dim * 2];
                for (dst, chunk) in scratch.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
                    *dst = i16::from_le_bytes(*chunk);
                }
                scratch
            }
            ExactStore::MmapPlusDelta {
                base_mmap,
                base_docs,
                delta_i16,
                ..
            } => {
                if doc_idx < *base_docs {
                    let byte_start = doc_idx * padded_dim * 2;
                    let bytes = &base_mmap[byte_start..byte_start + padded_dim * 2];
                    for (dst, chunk) in scratch.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
                        *dst = i16::from_le_bytes(*chunk);
                    }
                    scratch
                } else {
                    let start = (doc_idx - *base_docs) * padded_dim;
                    &delta_i16[start..start + padded_dim]
                }
            }
        }
    }

    #[inline]
    pub fn dot_i16(&self, doc_idx: usize, padded_dim: usize, q_padded: &[i16]) -> i64 {
        match self {
            ExactStore::Memory(buf) => {
                let start = doc_idx * padded_dim;
                dot_i16_i16(q_padded, &buf[start..start + padded_dim])
            }
            ExactStore::Mmap { mmap, .. } => {
                let byte_start = doc_idx * padded_dim * 2;
                dot_i16_le_bytes(q_padded, &mmap[byte_start..byte_start + padded_dim * 2])
            }
            ExactStore::MmapPlusDelta {
                base_mmap,
                base_docs,
                delta_i16,
                ..
            } => {
                if doc_idx < *base_docs {
                    let byte_start = doc_idx * padded_dim * 2;
                    dot_i16_le_bytes(
                        q_padded,
                        &base_mmap[byte_start..byte_start + padded_dim * 2],
                    )
                } else {
                    let start = (doc_idx - *base_docs) * padded_dim;
                    dot_i16_i16(q_padded, &delta_i16[start..start + padded_dim])
                }
            }
        }
    }

    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            ExactStore::Memory(buf) => buf.len() * 2,
            ExactStore::Mmap { mmap, .. } => mmap.len(),
            ExactStore::MmapPlusDelta {
                base_mmap,
                delta_i16,
                ..
            } => base_mmap.len() + delta_i16.len() * 2,
        }
    }

    #[must_use]
    pub fn is_mmap(&self) -> bool {
        matches!(
            self,
            ExactStore::Mmap { .. } | ExactStore::MmapPlusDelta { .. }
        )
    }
}

/// Low-level Top-k trichotomy partition mirroring `Ultrafine.TopKGuardrail.TopKResult`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopKPartition {
    pub sure_winners: Vec<usize>,
    pub boundary: Vec<usize>,
    pub tau: i64,
    pub sigma: i64,
    pub pruned_count: usize,
}

/// Per-query mathematical certificate emitted with every `search` call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchCertificate {
    pub k: usize,
    pub total_docs: usize,
    pub sure_winners_count: usize,
    pub boundary_rescore_count: usize,
    pub exact_reads_performed: usize,
    pub pruned_count: usize,
    pub certified_zero_read: bool,
    pub tau: i64,
    pub sigma: i64,
}

/// Search output: exact Top-k indices, exact (or lower-bound) scores, and mathematical certificate.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub indices: Vec<usize>,
    /// Exact `INT16`-ref cosine scores (`dot_i64 / S_REF^2`) when `ordered = true` (or for
    /// re-scored docs); quantized midpoint cosine for zero-read `W_sure` docs when `ordered = false`.
    pub scores: Vec<f32>,
    /// Raw exact integer dot products when available (for `ordered = true`, all exact!).
    pub raw_scores_i64: Vec<i64>,
    pub cert: SearchCertificate,
}

/// Certified `INT8-block32-asym` + 1-scalar `L2-whole` exact Top-k vector index.
pub struct VerifiedIndex {
    logical_dim: usize,
    padded_dim: usize,
    n_blocks: usize,
    n_docs: usize,
    /// Packed quantized codes `[n_docs * padded_dim]`, values in `0..=255`.
    codes: Vec<u8>,
    /// Block zero-points `[n_docs * n_blocks]`.
    zps: Vec<i16>,
    /// Block steps `[n_docs * n_blocks]`, positive integers (`>= 1`).
    steps: Vec<u16>,
    /// Whole-vector integer L2 residual norm `ceilsqrt(||d_ref - d_hat||_2^2)` per doc `[n_docs]`.
    r_l2: Vec<u32>,
    /// Exact reference `i16` vectors (`mmap`, `mmap+delta`, or in-memory).
    exact: ExactStore,
}

/// Maintain a small descending top-`cap` buffer of `i64` values (matches Lean `insertTopDesc`).
#[inline]
fn insert_top_desc(buf: &mut Vec<i64>, cap: usize, v: i64) {
    debug_assert!(cap > 0);
    if buf.len() == cap && v <= *buf.last().unwrap() {
        return;
    }
    let pos = buf.partition_point(|&x| x >= v);
    if buf.len() == cap {
        buf.pop();
    }
    buf.insert(pos, v);
}

#[inline]
fn merge_top_desc(dst: &mut Vec<i64>, src: &[i64], cap: usize) {
    for &v in src {
        insert_top_desc(dst, cap, v);
    }
}

/// Verified Top-k trichotomy matching `Ultrafine.TopKGuardrail.certifyTopK` bit-for-bit.
///
/// Validates `count(lo >= tau) >= k` and `count(hi > sigma) <= k` directly before classifying
/// any index as `sure_winners` (`W_sure`) or pruned (`L_sure`).
#[must_use]
pub fn certify_topk_scores(k: usize, scores: &[(i64, u64)]) -> TopKPartition {
    let n = scores.len();
    if n == 0 || k == 0 {
        return TopKPartition {
            sure_winners: Vec::new(),
            boundary: Vec::new(),
            tau: 0,
            sigma: 0,
            pruned_count: n,
        };
    }

    let mut top_lo: Vec<i64> = Vec::with_capacity(k);
    let mut top_hi: Vec<i64> = Vec::with_capacity(k + 1);
    let mut min_lo: i64 = i64::MAX;

    for &(v, e) in scores {
        let e_i = e as i64;
        let lo = v - e_i;
        let hi = v + e_i;
        if lo < min_lo {
            min_lo = lo;
        }
        insert_top_desc(&mut top_lo, k, lo);
        insert_top_desc(&mut top_hi, k + 1, hi);
    }

    let tau = *top_lo.last().unwrap_or(&0);
    let sigma = if n <= k {
        min_lo - 1
    } else {
        *top_hi.last().unwrap_or(&0)
    };

    partition_with_thresholds(k, tau, sigma, scores)
}

/// Threshold-validated partitioner matching `Ultrafine.TopKGuardrail.certifyTopKWithThresholds`.
#[must_use]
pub fn partition_with_thresholds(
    k: usize,
    tau: i64,
    sigma: i64,
    scores: &[(i64, u64)],
) -> TopKPartition {
    let mut count_lo_ge: usize = 0;
    let mut count_hi_gt: usize = 0;
    for &(v, e) in scores {
        let e_i = e as i64;
        if v - e_i >= tau {
            count_lo_ge += 1;
        }
        if v + e_i > sigma {
            count_hi_gt += 1;
        }
    }
    let use_tau = count_lo_ge >= k;
    let use_sigma = count_hi_gt <= k;

    let mut sure_winners = Vec::with_capacity(k);
    let mut boundary = Vec::new();
    let mut pruned_count = 0usize;

    for (idx, &(v, e)) in scores.iter().enumerate() {
        let e_i = e as i64;
        let lo = v - e_i;
        let hi = v + e_i;
        if use_sigma && lo > sigma {
            sure_winners.push(idx);
        } else if use_tau && hi < tau {
            pruned_count += 1;
        } else {
            boundary.push(idx);
        }
    }

    TopKPartition {
        sure_winners,
        boundary,
        tau,
        sigma,
        pruned_count,
    }
}

/// Quantize one exact `i16` document vector into `INT8-block32-asym` + 1-scalar `L2-whole`.
fn quantize_doc_i16(
    doc: &[i16],
    n_blocks: usize,
    codes_out: &mut [u8],
    zps_out: &mut [i16],
    steps_out: &mut [u16],
) -> u32 {
    let mut res_sq_sum: u64 = 0;
    for b in 0..n_blocks {
        let off = b * BLOCK_SIZE;
        let blk = &doc[off..off + BLOCK_SIZE];
        let mut mn = blk[0];
        let mut mx = blk[0];
        for &v in &blk[1..] {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let zp = mn as i32;
        let span = (mx as i32) - zp;
        let step = ((span + Q_RANGE - 1) / Q_RANGE).max(1);
        let half = step / 2;

        zps_out[b] = mn;
        steps_out[b] = step as u16;

        let c_out = &mut codes_out[off..off + BLOCK_SIZE];
        for j in 0..BLOCK_SIZE {
            let x = blk[j] as i32;
            let dq = (x - zp + half) / step;
            debug_assert!((0..=255).contains(&dq));
            c_out[j] = dq as u8;
            let recon = zp + dq * step;
            let r = (x - recon) as i64;
            res_sq_sum += (r * r) as u64;
        }
    }
    ceilsqrt_u64(res_sq_sum) as u32
}

fn create_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn temp_sibling_path(target: &Path) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = target
        .file_name()
        .expect("target path has file name")
        .to_string_lossy();
    target.with_file_name(format!(".{name}.tmp.{pid}.{id}"))
}

struct UfvLayout {
    n_docs: usize,
    n_blocks: usize,
    codes_bytes: usize,
    blk_elems: usize,
    zps_bytes: usize,
    r_bytes: usize,
    expected_ufv_len: u64,
    expected_exact_bytes: usize,
}

fn checked_ufv_layout(header_len: usize, n_docs_u64: u64, padded_dim: usize) -> Result<UfvLayout> {
    let n_blocks = padded_dim / BLOCK_SIZE;
    let max_docs = (usize::MAX / (padded_dim * 2)).min((u64::MAX as usize) / padded_dim.max(1));
    let Ok(n_docs) = usize::try_from(n_docs_u64) else {
        return Err(UltrafineError::CorruptIndex(
            "n_docs overflows usize".to_string(),
        ));
    };
    if n_docs > max_docs {
        return Err(UltrafineError::CorruptIndex(
            "index size overflow".to_string(),
        ));
    }
    let codes_bytes = n_docs * padded_dim;
    let blk_elems = n_docs * n_blocks;
    let zps_bytes = blk_elems * 2;
    let r_bytes = n_docs * 4;
    let expected_ufv_len = (header_len as u64)
        .checked_add(codes_bytes as u64 + (zps_bytes as u64) * 2 + r_bytes as u64)
        .ok_or_else(|| UltrafineError::CorruptIndex("ufv file size overflow".to_string()))?;
    let expected_exact_bytes = codes_bytes * 2;
    Ok(UfvLayout {
        n_docs,
        n_blocks,
        codes_bytes,
        blk_elems,
        zps_bytes,
        r_bytes,
        expected_ufv_len,
        expected_exact_bytes,
    })
}

impl VerifiedIndex {
    /// Create an empty index for `logical_dim >= 1`.
    pub fn empty(logical_dim: usize) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        let n_blocks = padded_dim / BLOCK_SIZE;
        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs: 0,
            codes: Vec::new(),
            zps: Vec::new(),
            steps: Vec::new(),
            r_l2: Vec::new(),
            exact: ExactStore::Memory(Vec::new()),
        })
    }

    /// Build an in-memory index directly from exact `i16` reference vectors (shape `[n_docs * logical_dim]`).
    ///
    /// Note: if `logical_dim` is not a multiple of `BLOCK_SIZE`, each vector is zero-padded to
    /// `padded_dim = logical_dim.next_multiple_of(BLOCK_SIZE)`.
    pub fn from_i16_in_memory(logical_dim: usize, exact_i16: Vec<i16>) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        if !exact_i16.len().is_multiple_of(logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: exact_i16.len(),
                dim: logical_dim,
            });
        }
        let n_docs = exact_i16.len() / logical_dim;
        let padded_exact = if padded_dim == logical_dim {
            exact_i16
        } else {
            let mut padded = vec![0i16; n_docs * padded_dim];
            for i in 0..n_docs {
                padded[i * padded_dim..i * padded_dim + logical_dim]
                    .copy_from_slice(&exact_i16[i * logical_dim..(i + 1) * logical_dim]);
            }
            padded
        };
        Self::from_padded_i16_in_memory(logical_dim, padded_dim, padded_exact)
    }

    fn from_padded_i16_in_memory(
        logical_dim: usize,
        padded_dim: usize,
        padded_exact: Vec<i16>,
    ) -> Result<Self> {
        let n_docs = padded_exact.len() / padded_dim;
        let n_blocks = padded_dim / BLOCK_SIZE;

        let mut codes = vec![0u8; n_docs * padded_dim];
        let mut zps = vec![0i16; n_docs * n_blocks];
        let mut steps = vec![0u16; n_docs * n_blocks];
        let mut r_l2 = vec![0u32; n_docs];

        codes
            .par_chunks_mut(padded_dim)
            .zip(zps.par_chunks_mut(n_blocks))
            .zip(steps.par_chunks_mut(n_blocks))
            .zip(r_l2.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((c_out, z_out), s_out), r_out))| {
                let doc = &padded_exact[i * padded_dim..(i + 1) * padded_dim];
                *r_out = quantize_doc_i16(doc, n_blocks, c_out, z_out, s_out);
            });

        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs,
            codes,
            zps,
            steps,
            r_l2,
            exact: ExactStore::Memory(padded_exact),
        })
    }

    /// Build an in-memory index from `f32` vectors (`[n_docs * logical_dim]`).
    pub fn from_f32_in_memory(logical_dim: usize, docs_f32: &[f32]) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        if !docs_f32.len().is_multiple_of(logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: docs_f32.len(),
                dim: logical_dim,
            });
        }
        validate_finite_f32(docs_f32)?;
        let n_docs = docs_f32.len() / logical_dim;
        let mut exact_i16 = vec![0i16; n_docs * padded_dim];
        exact_i16
            .par_chunks_mut(padded_dim)
            .zip(docs_f32.par_chunks(logical_dim))
            .for_each(|(dst, src)| {
                let _ = quantize_f32_to_i16_padded(src, dst);
            });
        Self::from_padded_i16_in_memory(logical_dim, padded_dim, exact_i16)
    }

    /// Build an in-memory index from `f64` vectors (`[n_docs * logical_dim]`).
    pub fn from_f64_in_memory(logical_dim: usize, docs_f64: &[f64]) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        if !docs_f64.len().is_multiple_of(logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: docs_f64.len(),
                dim: logical_dim,
            });
        }
        validate_finite_f64(docs_f64)?;
        let n_docs = docs_f64.len() / logical_dim;
        let mut exact_i16 = vec![0i16; n_docs * padded_dim];
        exact_i16
            .par_chunks_mut(padded_dim)
            .zip(docs_f64.par_chunks(logical_dim))
            .for_each(|(dst, src)| {
                let _ = quantize_f64_to_i16_padded(src, dst);
            });
        Self::from_padded_i16_in_memory(logical_dim, padded_dim, exact_i16)
    }

    /// Build an index from `f32` vectors, streaming exact `i16` vectors to `exact_path` on disk
    /// and opening them via read-only `mmap` (or `ExactStore::Memory([])` if `n_docs == 0`).
    pub fn from_f32_mmap(logical_dim: usize, docs_f32: &[f32], exact_path: &Path) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        if !docs_f32.len().is_multiple_of(logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: docs_f32.len(),
                dim: logical_dim,
            });
        }
        validate_finite_f32(docs_f32)?;
        let n_docs = docs_f32.len() / logical_dim;
        let n_blocks = padded_dim / BLOCK_SIZE;

        if n_docs == 0 {
            create_parent_dir(exact_path)?;
            let file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(exact_path)?;
            file.sync_all()?;
            return Self::empty(logical_dim);
        }

        let mut codes = vec![0u8; n_docs * padded_dim];
        let mut zps = vec![0i16; n_docs * n_blocks];
        let mut steps = vec![0u16; n_docs * n_blocks];
        let mut r_l2 = vec![0u32; n_docs];

        create_parent_dir(exact_path)?;
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(exact_path)?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);

        const CHUNK_DOCS: usize = 4096;
        let mut chunk_i16: Vec<i16> = vec![0i16; CHUNK_DOCS * padded_dim];
        let mut chunk_bytes: Vec<u8> = vec![0u8; CHUNK_DOCS * padded_dim * 2];

        let mut offset = 0usize;
        while offset < n_docs {
            let count = (n_docs - offset).min(CHUNK_DOCS);
            let f32_slice = &docs_f32[offset * logical_dim..(offset + count) * logical_dim];
            let i16_slice = &mut chunk_i16[..count * padded_dim];

            i16_slice
                .par_chunks_mut(padded_dim)
                .zip(f32_slice.par_chunks(logical_dim))
                .zip(
                    codes[offset * padded_dim..(offset + count) * padded_dim]
                        .par_chunks_mut(padded_dim),
                )
                .zip(zps[offset * n_blocks..(offset + count) * n_blocks].par_chunks_mut(n_blocks))
                .zip(steps[offset * n_blocks..(offset + count) * n_blocks].par_chunks_mut(n_blocks))
                .zip(r_l2[offset..offset + count].par_iter_mut())
                .for_each(|(((((doc_i16, doc_f32), c_out), z_out), s_out), r_out)| {
                    let _ = quantize_f32_to_i16_padded(doc_f32, doc_i16);
                    *r_out = quantize_doc_i16(doc_i16, n_blocks, c_out, z_out, s_out);
                });

            let bytes_out = &mut chunk_bytes[..count * padded_dim * 2];
            for (k, &v) in i16_slice.iter().enumerate() {
                let le = v.to_le_bytes();
                bytes_out[2 * k] = le[0];
                bytes_out[2 * k + 1] = le[1];
            }
            writer.write_all(bytes_out)?;
            offset += count;
        }
        writer.flush()?;
        writer.into_inner().expect("flushed BufWriter").sync_all()?;

        let ro_file = File::open(exact_path)?;
        // SAFETY: file is read-only and owned by this index for its lifetime.
        let mmap = unsafe { Mmap::map(&ro_file)? };
        debug_assert_eq!(mmap.len(), n_docs * padded_dim * 2);

        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs,
            codes,
            zps,
            steps,
            r_l2,
            exact: ExactStore::Mmap {
                mmap,
                path: exact_path.to_path_buf(),
            },
        })
    }

    /// Append one pre-padded `i16` vector (`len == padded_dim`) and return its slot index.
    pub(crate) fn push_i16_padded(&mut self, padded_doc: &[i16]) -> usize {
        debug_assert_eq!(padded_doc.len(), self.padded_dim);
        let slot = self.n_docs;
        let old_code_len = self.codes.len();
        self.codes.resize(old_code_len + self.padded_dim, 0);
        let old_blk_len = self.zps.len();
        self.zps.resize(old_blk_len + self.n_blocks, 0);
        self.steps.resize(old_blk_len + self.n_blocks, 0);

        let r = quantize_doc_i16(
            padded_doc,
            self.n_blocks,
            &mut self.codes[old_code_len..old_code_len + self.padded_dim],
            &mut self.zps[old_blk_len..old_blk_len + self.n_blocks],
            &mut self.steps[old_blk_len..old_blk_len + self.n_blocks],
        );
        self.r_l2.push(r);

        match &mut self.exact {
            ExactStore::Memory(buf) => {
                buf.extend_from_slice(padded_doc);
            }
            ExactStore::MmapPlusDelta { delta_i16, .. } => {
                delta_i16.extend_from_slice(padded_doc);
            }
            ExactStore::Mmap { .. } => {
                let old = std::mem::replace(&mut self.exact, ExactStore::Memory(Vec::new()));
                let ExactStore::Mmap { mmap, path } = old else {
                    unreachable!()
                };
                self.exact = ExactStore::MmapPlusDelta {
                    base_mmap: mmap,
                    base_path: path,
                    base_docs: slot,
                    delta_i16: padded_doc.to_vec(),
                };
            }
        }
        self.n_docs += 1;
        slot
    }

    /// Persist the compressed index (`index.ufv` in `UFV2` format) and exact fallback vectors
    /// (`exact_i16.bin`) to `dir` atomically via temp-file + `fs::rename`.
    pub fn save(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        write_ufv2_file(
            &dir.join("index.ufv"),
            self.logical_dim,
            self.padded_dim,
            self.n_docs,
            &self.codes,
            &self.zps,
            &self.steps,
            &self.r_l2,
        )?;
        let exact_path = dir.join("exact_i16.bin");

        // Check if exact_i16.bin is already identical (pure Mmap in same dir, no delta).
        let same_exact_file = match &self.exact {
            ExactStore::Mmap { path, .. } => {
                matches!(
                    (fs::canonicalize(&exact_path), fs::canonicalize(path)),
                    (Ok(a), Ok(b)) if a == b
                )
            }
            ExactStore::Memory(_) | ExactStore::MmapPlusDelta { .. } => false,
        };

        if !same_exact_file {
            let exact_tmp = temp_sibling_path(&exact_path);
            {
                let ef = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&exact_tmp)?;
                let mut ew = BufWriter::with_capacity(4 * 1024 * 1024, ef);
                let mut buf = Vec::with_capacity(65536);
                match &self.exact {
                    ExactStore::Mmap { mmap, .. } => {
                        ew.write_all(&mmap[..])?;
                    }
                    ExactStore::MmapPlusDelta {
                        base_mmap,
                        delta_i16,
                        ..
                    } => {
                        ew.write_all(&base_mmap[..])?;
                        for chunk in delta_i16.chunks(32768) {
                            buf.clear();
                            for &v in chunk {
                                buf.extend_from_slice(&v.to_le_bytes());
                            }
                            ew.write_all(&buf)?;
                        }
                    }
                    ExactStore::Memory(vec) => {
                        for chunk in vec.chunks(32768) {
                            buf.clear();
                            for &v in chunk {
                                buf.extend_from_slice(&v.to_le_bytes());
                            }
                            ew.write_all(&buf)?;
                        }
                    }
                }
                ew.flush()?;
                ew.into_inner().expect("flushed BufWriter").sync_all()?;
            }
            fs::rename(&exact_tmp, &exact_path)?;
        }

        Ok(())
    }

    fn compact_quantized_arrays(
        &self,
        live_slots: &[usize],
    ) -> (Vec<u8>, Vec<i16>, Vec<u16>, Vec<u32>) {
        let n_live = live_slots.len();
        let mut codes = Vec::with_capacity(n_live * self.padded_dim);
        let mut zps = Vec::with_capacity(n_live * self.n_blocks);
        let mut steps = Vec::with_capacity(n_live * self.n_blocks);
        let mut r_l2 = Vec::with_capacity(n_live);

        for &slot in live_slots {
            let c_start = slot * self.padded_dim;
            codes.extend_from_slice(&self.codes[c_start..c_start + self.padded_dim]);
            let b_start = slot * self.n_blocks;
            zps.extend_from_slice(&self.zps[b_start..b_start + self.n_blocks]);
            steps.extend_from_slice(&self.steps[b_start..b_start + self.n_blocks]);
            r_l2.push(self.r_l2[slot]);
        }
        (codes, zps, steps, r_l2)
    }

    /// Compact live slots into a new in-memory `VerifiedIndex` without re-quantizing.
    pub fn compact_in_memory(&self, live_slots: &[usize]) -> Result<Self> {
        let (codes, zps, steps, r_l2) = self.compact_quantized_arrays(live_slots);
        let mut exact_buf = Vec::with_capacity(live_slots.len() * self.padded_dim);
        let mut scratch = vec![0i16; self.padded_dim];
        for &slot in live_slots {
            let slice = self.exact_doc_slice(slot, &mut scratch);
            exact_buf.extend_from_slice(slice);
        }
        Ok(Self {
            logical_dim: self.logical_dim,
            padded_dim: self.padded_dim,
            n_blocks: self.n_blocks,
            n_docs: live_slots.len(),
            codes,
            zps,
            steps,
            r_l2,
            exact: ExactStore::Memory(exact_buf),
        })
    }

    /// Stream-compact live slots directly into `out_dir` (`index.ufv` + `exact_i16.bin`) using
    /// `O(padded_dim)` exact-vector scratch RAM and zero re-quantization.
    pub fn compact_streaming_to_dir(
        &self,
        live_slots: &[usize],
        out_dir: &Path,
        use_mmap: bool,
    ) -> Result<Self> {
        fs::create_dir_all(out_dir)?;
        let n_live = live_slots.len();
        let (codes, zps, steps, r_l2) = self.compact_quantized_arrays(live_slots);
        write_ufv2_file(
            &out_dir.join("index.ufv"),
            self.logical_dim,
            self.padded_dim,
            n_live,
            &codes,
            &zps,
            &steps,
            &r_l2,
        )?;

        let exact_path = out_dir.join("exact_i16.bin");
        let exact_tmp = temp_sibling_path(&exact_path);
        {
            let ef = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&exact_tmp)?;
            let mut ew = BufWriter::with_capacity(4 * 1024 * 1024, ef);
            let mut scratch = vec![0i16; self.padded_dim];
            let mut row_bytes = Vec::with_capacity(self.padded_dim * 2);
            for &slot in live_slots {
                let slice = self.exact_doc_slice(slot, &mut scratch);
                row_bytes.clear();
                for &v in slice {
                    row_bytes.extend_from_slice(&v.to_le_bytes());
                }
                ew.write_all(&row_bytes)?;
            }
            ew.flush()?;
            ew.into_inner().expect("flushed BufWriter").sync_all()?;
        }
        fs::rename(&exact_tmp, &exact_path)?;

        let expected_exact_bytes = n_live * self.padded_dim * 2;
        let exact = open_exact_file(exact_path, n_live, expected_exact_bytes, use_mmap)?;

        Ok(Self {
            logical_dim: self.logical_dim,
            padded_dim: self.padded_dim,
            n_blocks: self.n_blocks,
            n_docs: n_live,
            codes,
            zps,
            steps,
            r_l2,
            exact,
        })
    }

    /// Load a persisted index from `dir` (`index.ufv` + `exact_i16.bin`) supporting both `UFV1` and
    /// `UFV2` with strict header and body validation.
    pub fn load(dir: &Path, use_mmap: bool) -> Result<Self> {
        let ufv_path = dir.join("index.ufv");
        let exact_path = dir.join("exact_i16.bin");

        let ufv_file = File::open(&ufv_path)?;
        let ufv_len = ufv_file.metadata()?.len();
        if ufv_len < UFV1_HEADER_LEN as u64 {
            return Err(UltrafineError::CorruptIndex(
                "index.ufv truncated header".to_string(),
            ));
        }

        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, ufv_file);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;

        let (header_len, logical_dim, padded_dim, n_docs_u64, block_size, s_ref) =
            if &magic == UFV1_MAGIC {
                let mut rest = [0u8; UFV1_HEADER_LEN - 8];
                reader.read_exact(&mut rest)?;
                let version = u32::from_le_bytes(rest[0..4].try_into().unwrap());
                if version != UFV1_VERSION {
                    return Err(UltrafineError::CorruptIndex(format!(
                        "unsupported UFV1 version {version}"
                    )));
                }
                let dim = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
                let n_docs = u64::from_le_bytes(rest[8..16].try_into().unwrap());
                let blk = u32::from_le_bytes(rest[16..20].try_into().unwrap()) as usize;
                let s_ref = i64::from_le_bytes(rest[20..28].try_into().unwrap());
                if dim == 0 || !dim.is_multiple_of(BLOCK_SIZE) {
                    return Err(UltrafineError::CorruptIndex(format!(
                        "invalid UFV1 dim {dim}"
                    )));
                }
                (UFV1_HEADER_LEN, dim, dim, n_docs, blk, s_ref)
            } else if &magic == UFV2_MAGIC {
                if ufv_len < UFV2_HEADER_LEN as u64 {
                    return Err(UltrafineError::CorruptIndex(
                        "index.ufv truncated UFV2 header".to_string(),
                    ));
                }
                let mut rest = [0u8; UFV2_HEADER_LEN - 8];
                reader.read_exact(&mut rest)?;
                let version = u32::from_le_bytes(rest[0..4].try_into().unwrap());
                if version != UFV2_VERSION {
                    return Err(UltrafineError::CorruptIndex(format!(
                        "unsupported UFV2 version {version}"
                    )));
                }
                let logical_dim = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
                let padded_dim = u32::from_le_bytes(rest[8..12].try_into().unwrap()) as usize;
                let n_docs = u64::from_le_bytes(rest[12..20].try_into().unwrap());
                let blk = u32::from_le_bytes(rest[20..24].try_into().unwrap()) as usize;
                let s_ref = i64::from_le_bytes(rest[24..32].try_into().unwrap());
                if logical_dim == 0 || padded_dim != logical_dim.next_multiple_of(BLOCK_SIZE) {
                    return Err(UltrafineError::CorruptIndex(format!(
                        "invalid UFV2 dims logical={logical_dim}, padded={padded_dim}"
                    )));
                }
                (UFV2_HEADER_LEN, logical_dim, padded_dim, n_docs, blk, s_ref)
            } else {
                return Err(UltrafineError::CorruptIndex(
                    "invalid index.ufv magic".to_string(),
                ));
            };

        if block_size != BLOCK_SIZE {
            return Err(UltrafineError::CorruptIndex(format!(
                "block_size mismatch: got {block_size}, expected {BLOCK_SIZE}"
            )));
        }
        if s_ref != S_REF {
            return Err(UltrafineError::CorruptIndex(format!(
                "S_REF mismatch: got {s_ref}, expected {S_REF}"
            )));
        }

        let layout = checked_ufv_layout(header_len, n_docs_u64, padded_dim)?;
        if ufv_len != layout.expected_ufv_len {
            return Err(UltrafineError::CorruptIndex(format!(
                "index.ufv size mismatch: got {ufv_len}, expected {}",
                layout.expected_ufv_len
            )));
        }

        let mut codes = vec![0u8; layout.codes_bytes];
        reader.read_exact(&mut codes)?;

        let mut raw_zps = vec![0u8; layout.zps_bytes];
        reader.read_exact(&mut raw_zps)?;
        let zps: Vec<i16> = raw_zps
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();

        let mut raw_steps = vec![0u8; layout.zps_bytes];
        reader.read_exact(&mut raw_steps)?;
        let mut steps = Vec::with_capacity(layout.blk_elems);
        for c in raw_steps.as_chunks::<2>().0 {
            let s = u16::from_le_bytes(*c);
            if s == 0 {
                return Err(UltrafineError::CorruptIndex(
                    "invalid zero step in index.ufv".to_string(),
                ));
            }
            steps.push(s);
        }

        let mut raw_r = vec![0u8; layout.r_bytes];
        reader.read_exact(&mut raw_r)?;
        let r_l2: Vec<u32> = raw_r
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();

        let n_docs = layout.n_docs;
        let n_blocks = layout.n_blocks;
        let exact = open_exact_file(exact_path, n_docs, layout.expected_exact_bytes, use_mmap)?;

        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs,
            codes,
            zps,
            steps,
            r_l2,
            exact,
        })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.logical_dim
    }

    #[must_use]
    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.n_docs
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n_docs == 0
    }

    /// Resident RAM bytes used by the compressed quantized index (`codes + zps + steps + r_l2`).
    #[must_use]
    pub fn quantized_ram_bytes(&self) -> usize {
        self.codes.len() + self.zps.len() * 2 + self.steps.len() * 2 + self.r_l2.len() * 4
    }

    /// Size of the exact `i16` fallback store (on disk if `mmap`, in RAM if `Memory`).
    #[must_use]
    pub fn exact_store_bytes(&self) -> usize {
        self.exact.byte_len()
    }

    #[must_use]
    pub fn is_mmap_backed(&self) -> bool {
        self.exact.is_mmap()
    }

    #[inline]
    pub(crate) fn exact_doc_slice<'a>(
        &'a self,
        doc_idx: usize,
        scratch: &'a mut [i16],
    ) -> &'a [i16] {
        self.exact.doc_slice(doc_idx, self.padded_dim, scratch)
    }

    #[inline]
    pub(crate) fn exact_dot_i16_direct(&self, q_padded: &[i16], doc_idx: usize) -> i64 {
        self.exact.dot_i16(doc_idx, self.padded_dim, q_padded)
    }

    /// Exact `INT16`-ref dot products for a batch of document indices (used for exact rescoring).
    pub fn rescore_exact_i16(
        &self,
        q_i16: &[i16],
        doc_indices: &[usize],
    ) -> Result<Vec<(usize, i64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        let mut out = Vec::with_capacity(doc_indices.len());
        for &doc_idx in doc_indices {
            if doc_idx >= self.n_docs {
                return Err(UltrafineError::OutOfBoundsId {
                    id: doc_idx,
                    n_docs: self.n_docs,
                });
            }
            out.push((
                doc_idx,
                self.exact.dot_i16(doc_idx, self.padded_dim, &q_padded),
            ));
        }
        Ok(out)
    }

    /// Validate that every `id` in `allowed_ids` is `< self.n_docs` and appears at most once.
    fn validate_allowed_ids(&self, allowed_ids: &[usize]) -> Result<()> {
        let words = self.n_docs.div_ceil(64);
        let mut seen = vec![0u64; words];
        for &id in allowed_ids {
            if id >= self.n_docs {
                return Err(UltrafineError::OutOfBoundsId {
                    id,
                    n_docs: self.n_docs,
                });
            }
            let word = id >> 6;
            let bit = 1u64 << (id & 63);
            if (seen[word] & bit) != 0 {
                return Err(UltrafineError::DuplicateAllowedId { id });
            }
            seen[word] |= bit;
        }
        Ok(())
    }

    fn pad_i16_query(&self, q_i16: &[i16]) -> Result<Vec<i16>> {
        if q_i16.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: q_i16.len(),
            });
        }
        let mut padded = vec![0i16; self.padded_dim];
        padded[..self.logical_dim].copy_from_slice(q_i16);
        Ok(padded)
    }

    fn pad_f32_query(&self, query_f32: &[f32]) -> Result<Vec<i16>> {
        if query_f32.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: query_f32.len(),
            });
        }
        let mut q_i16 = vec![0i16; self.padded_dim];
        quantize_f32_to_i16_padded(query_f32, &mut q_i16)?;
        Ok(q_i16)
    }

    fn pad_f64_query(&self, query_f64: &[f64]) -> Result<Vec<i16>> {
        if query_f64.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: query_f64.len(),
            });
        }
        let mut q_i16 = vec![0i16; self.padded_dim];
        quantize_f64_to_i16_padded(query_f64, &mut q_i16)?;
        Ok(q_i16)
    }

    /// Compute the exact `(val, err)` tracked score for document `doc_idx` against a prepared padded query.
    #[inline(always)]
    pub(crate) fn score_doc_tracked(
        &self,
        doc_idx: usize,
        q_padded: &[i16],
        q_sums: &[i32],
        q_l2: u64,
    ) -> (i64, u64) {
        let code_base = doc_idx * self.padded_dim;
        let blk_base = doc_idx * self.n_blocks;
        let val = score_doc_blocks(
            q_padded,
            &self.codes[code_base..code_base + self.padded_dim],
            &self.zps[blk_base..blk_base + self.n_blocks],
            &self.steps[blk_base..blk_base + self.n_blocks],
            q_sums,
        );
        let err = q_l2 * (self.r_l2[doc_idx] as u64);
        (val, err)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn score_docs_tracked_into<F>(
        &self,
        tier: SimdTier,
        base: usize,
        count: usize,
        q_padded: &[i16],
        q_sums: &[i32],
        q_l2: u64,
        doc_at: &F,
        out: &mut [(i64, u64)],
    ) where
        F: Fn(usize) -> usize,
    {
        score_docs_tracked_with_tier(
            tier,
            base,
            count,
            self.padded_dim,
            self.n_blocks,
            &self.codes,
            &self.zps,
            &self.steps,
            &self.r_l2,
            q_padded,
            q_sums,
            q_l2,
            doc_at,
            out,
        );
    }

    /// Compute all tracked `(val, err)` scores for an exact `i16` query (used for Lean differential tests).
    pub fn tracked_scores_i16(&self, q_i16: &[i16]) -> Result<Vec<(i64, u64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        let (q_sums, q_l2) = self.prepare_query(&q_padded);
        Ok((0..self.n_docs)
            .map(|i| self.score_doc_tracked(i, &q_padded, &q_sums, q_l2))
            .collect())
    }

    /// Compute tracked `(val, err)` scores strictly on `allowed_ids` (used for Lean differential tests).
    pub fn tracked_scores_filtered_i16(
        &self,
        q_i16: &[i16],
        allowed_ids: &[usize],
    ) -> Result<Vec<(i64, u64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        self.validate_allowed_ids(allowed_ids)?;
        let (q_sums, q_l2) = self.prepare_query(&q_padded);
        Ok(allowed_ids
            .iter()
            .map(|&id| self.score_doc_tracked(id, &q_padded, &q_sums, q_l2))
            .collect())
    }

    #[inline]
    pub(crate) fn prepare_query(&self, q_padded: &[i16]) -> (Vec<i32>, u64) {
        let mut q_sums = vec![0i32; self.n_blocks];
        let mut q_sq: u64 = 0;
        for (b, slot) in q_sums.iter_mut().enumerate().take(self.n_blocks) {
            let off = b * BLOCK_SIZE;
            let mut s: i32 = 0;
            for j in 0..BLOCK_SIZE {
                let v = q_padded[off + j] as i64;
                s += v as i32;
                q_sq += (v * v) as u64;
            }
            *slot = s;
        }
        (q_sums, ceilsqrt_u64(q_sq))
    }

    /// Fast pre-padded search used by `VerifiedStore` when `allowed_ids` are pre-validated slots.
    pub(crate) fn search_padded_i16_unchecked(
        &self,
        q_padded: &[i16],
        allowed_ids: Option<&[usize]>,
        k: usize,
        ordered: bool,
        parallel: bool,
    ) -> SearchResult {
        debug_assert_eq!(q_padded.len(), self.padded_dim);
        match allowed_ids {
            Some(ids) => {
                self.search_indexed_i16(q_padded, ids.len(), k, ordered, parallel, |pos| ids[pos])
            }
            None => self.search_indexed_i16(q_padded, self.n_docs, k, ordered, parallel, |pos| pos),
        }
    }

    /// Certified 100%-exact Top-k search from an `f32` query vector.
    pub fn search_f32(
        &self,
        query_f32: &[f32],
        k: usize,
        ordered: bool,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f32_query(query_f32)?;
        Ok(self.search_indexed_i16(&q_padded, self.n_docs, k, ordered, parallel, |pos| pos))
    }

    /// Certified 100%-exact Top-k search from an `f64` query vector.
    pub fn search_f64(
        &self,
        query_f64: &[f64],
        k: usize,
        ordered: bool,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f64_query(query_f64)?;
        Ok(self.search_indexed_i16(&q_padded, self.n_docs, k, ordered, parallel, |pos| pos))
    }

    /// Core certified Top-k search shared across full-corpus and subset-filtered scans.
    fn search_indexed_i16<F>(
        &self,
        q_padded: &[i16],
        m: usize,
        k: usize,
        ordered: bool,
        parallel: bool,
        doc_at: F,
    ) -> SearchResult
    where
        F: Fn(usize) -> usize + Sync,
    {
        if m == 0 || k == 0 {
            return SearchResult {
                indices: Vec::new(),
                scores: Vec::new(),
                raw_scores_i64: Vec::new(),
                cert: SearchCertificate {
                    k,
                    total_docs: m,
                    sure_winners_count: 0,
                    boundary_rescore_count: 0,
                    exact_reads_performed: 0,
                    pruned_count: m,
                    certified_zero_read: true,
                    tau: 0,
                    sigma: 0,
                },
            };
        }

        let eff_k = k.min(m);
        let (q_sums, q_l2) = self.prepare_query(q_padded);
        let tier = SimdTier::detect();
        let mut intervals: Vec<(i64, u64)> = vec![(0i64, 0u64); m];

        let (tau, sigma): (i64, i64) = if parallel && m >= 8192 {
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_size = (m / (n_threads * 4)).clamp(1024, 4096);
            let chunk_tops: Vec<(Vec<i64>, Vec<i64>, i64)> = intervals
                .par_chunks_mut(chunk_size)
                .enumerate()
                .map(|(ci, out_chunk)| {
                    let base = ci * chunk_size;
                    self.score_docs_tracked_into(
                        tier,
                        base,
                        out_chunk.len(),
                        q_padded,
                        &q_sums,
                        q_l2,
                        &doc_at,
                        out_chunk,
                    );
                    let mut t_lo = Vec::with_capacity(eff_k);
                    let mut t_hi = Vec::with_capacity(eff_k + 1);
                    let mut m_lo = i64::MAX;
                    for &(v, e) in out_chunk.iter() {
                        let e_i = e as i64;
                        let lo = v - e_i;
                        let hi = v + e_i;
                        if lo < m_lo {
                            m_lo = lo;
                        }
                        insert_top_desc(&mut t_lo, eff_k, lo);
                        insert_top_desc(&mut t_hi, eff_k + 1, hi);
                    }
                    (t_lo, t_hi, m_lo)
                })
                .collect();

            let mut top_lo = Vec::with_capacity(eff_k);
            let mut top_hi = Vec::with_capacity(eff_k + 1);
            let mut min_lo = i64::MAX;
            for (t_lo, t_hi, m_lo) in &chunk_tops {
                merge_top_desc(&mut top_lo, t_lo, eff_k);
                merge_top_desc(&mut top_hi, t_hi, eff_k + 1);
                if *m_lo < min_lo {
                    min_lo = *m_lo;
                }
            }
            let tau = *top_lo.last().unwrap_or(&0);
            let sigma = if m <= eff_k {
                min_lo - 1
            } else {
                *top_hi.last().unwrap_or(&0)
            };
            (tau, sigma)
        } else {
            self.score_docs_tracked_into(
                tier,
                0,
                m,
                q_padded,
                &q_sums,
                q_l2,
                &doc_at,
                &mut intervals,
            );
            let mut top_lo = Vec::with_capacity(eff_k);
            let mut top_hi = Vec::with_capacity(eff_k + 1);
            let mut min_lo = i64::MAX;
            for &(v, e) in &intervals {
                let e_i = e as i64;
                let lo = v - e_i;
                let hi = v + e_i;
                if lo < min_lo {
                    min_lo = lo;
                }
                insert_top_desc(&mut top_lo, eff_k, lo);
                insert_top_desc(&mut top_hi, eff_k + 1, hi);
            }
            let tau = *top_lo.last().unwrap_or(&0);
            let sigma = if m <= eff_k {
                min_lo - 1
            } else {
                *top_hi.last().unwrap_or(&0)
            };
            (tau, sigma)
        };

        let mut count_lo_ge = 0usize;
        let mut count_hi_gt = 0usize;
        for &(v, e) in &intervals {
            let e_i = e as i64;
            if v - e_i >= tau {
                count_lo_ge += 1;
            }
            if v + e_i > sigma {
                count_hi_gt += 1;
            }
        }
        let use_tau = count_lo_ge >= eff_k;
        let use_sigma = count_hi_gt <= eff_k;

        let mut sure_winners_pos: Vec<usize> = Vec::with_capacity(eff_k);
        let mut boundary_pos: Vec<usize> = Vec::new();
        let mut pruned_count = 0usize;

        for (pos, &(v, e)) in intervals.iter().enumerate() {
            let e_i = e as i64;
            let lo = v - e_i;
            let hi = v + e_i;
            if use_sigma && lo > sigma {
                sure_winners_pos.push(pos);
            } else if use_tau && hi < tau {
                pruned_count += 1;
            } else {
                boundary_pos.push(pos);
            }
        }

        let mut exact_reads = 0usize;

        let mut boundary_scored: Vec<(usize, i64)> = Vec::with_capacity(boundary_pos.len());
        for &pos in &boundary_pos {
            let doc_idx = doc_at(pos);
            let exact_dot = self.exact.dot_i16(doc_idx, self.padded_dim, q_padded);
            boundary_scored.push((doc_idx, exact_dot));
            exact_reads += 1;
        }
        boundary_scored.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let need = eff_k.saturating_sub(sure_winners_pos.len());
        let mut final_pairs: Vec<(usize, i64)> = Vec::with_capacity(eff_k);

        if ordered {
            for &pos in &sure_winners_pos {
                let doc_idx = doc_at(pos);
                let exact_dot = self.exact.dot_i16(doc_idx, self.padded_dim, q_padded);
                final_pairs.push((doc_idx, exact_dot));
                exact_reads += 1;
            }
            for &(doc_idx, sc) in boundary_scored.iter().take(need) {
                final_pairs.push((doc_idx, sc));
            }
            final_pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        } else {
            for &pos in &sure_winners_pos {
                final_pairs.push((doc_at(pos), intervals[pos].0));
            }
            for &(doc_idx, sc) in boundary_scored.iter().take(need) {
                final_pairs.push((doc_idx, sc));
            }
            final_pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        let inv_scale_sq = 1.0f64 / ((S_REF as f64) * (S_REF as f64));
        let indices: Vec<usize> = final_pairs.iter().map(|&(i, _)| i).collect();
        let raw_scores_i64: Vec<i64> = final_pairs.iter().map(|&(_, s)| s).collect();
        let scores: Vec<f32> = raw_scores_i64
            .iter()
            .map(|&s| (s as f64 * inv_scale_sq) as f32)
            .collect();

        let cert = SearchCertificate {
            k: eff_k,
            total_docs: m,
            sure_winners_count: sure_winners_pos.len(),
            boundary_rescore_count: boundary_pos.len(),
            exact_reads_performed: exact_reads,
            pruned_count,
            certified_zero_read: boundary_pos.is_empty(),
            tau,
            sigma,
        };

        SearchResult {
            indices,
            scores,
            raw_scores_i64,
            cert,
        }
    }

    /// Certified 100%-exact Top-k search from an exact `i16` query vector (`len == logical_dim`).
    pub fn search_i16(
        &self,
        q_i16: &[i16],
        k: usize,
        ordered: bool,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_i16_query(q_i16)?;
        Ok(self.search_indexed_i16(&q_padded, self.n_docs, k, ordered, parallel, |pos| pos))
    }

    /// Certified 100%-exact Top-k search restricted to `allowed_ids` from an `f32` query vector.
    pub fn search_filtered_f32(
        &self,
        query_f32: &[f32],
        allowed_ids: &[usize],
        k: usize,
        ordered: bool,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f32_query(query_f32)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(
            self.search_indexed_i16(&q_padded, allowed_ids.len(), k, ordered, parallel, |pos| {
                allowed_ids[pos]
            }),
        )
    }

    /// Certified 100%-exact Top-k search restricted to `allowed_ids` from an `f64` query vector.
    pub fn search_filtered_f64(
        &self,
        query_f64: &[f64],
        allowed_ids: &[usize],
        k: usize,
        ordered: bool,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f64_query(query_f64)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(
            self.search_indexed_i16(&q_padded, allowed_ids.len(), k, ordered, parallel, |pos| {
                allowed_ids[pos]
            }),
        )
    }

    /// Certified 100%-exact Top-k search restricted to `allowed_ids` from an exact `i16` query.
    pub fn search_filtered_i16(
        &self,
        q_i16: &[i16],
        allowed_ids: &[usize],
        k: usize,
        ordered: bool,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_i16_query(q_i16)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(
            self.search_indexed_i16(&q_padded, allowed_ids.len(), k, ordered, parallel, |pos| {
                allowed_ids[pos]
            }),
        )
    }

    /// Certified 100%-exact Top-k search restricted to a boolean mask `[n_docs]`.
    pub fn search_filtered_mask_f32(
        &self,
        query_f32: &[f32],
        allowed_mask: &[bool],
        k: usize,
        ordered: bool,
        parallel: bool,
    ) -> Result<SearchResult> {
        if allowed_mask.len() != self.n_docs {
            return Err(UltrafineError::MaskLengthMismatch {
                expected: self.n_docs,
                got: allowed_mask.len(),
            });
        }
        let q_padded = self.pad_f32_query(query_f32)?;
        let allowed_ids: Vec<usize> = allowed_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &keep)| if keep { Some(i) } else { None })
            .collect();
        Ok(
            self.search_indexed_i16(&q_padded, allowed_ids.len(), k, ordered, parallel, |pos| {
                allowed_ids[pos]
            }),
        )
    }

    /// Maximal Marginal Relevance (MMR) search over `fetch_k` exact `i16`-rescored candidates.
    pub fn search_mmr_f32(
        &self,
        query_f32: &[f32],
        allowed_ids: Option<&[usize]>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f32_query(query_f32)?;
        self.search_mmr_padded_i16(&q_padded, allowed_ids, k, fetch_k, lambda_mult, parallel)
    }

    /// MMR search from `f64` query vector.
    pub fn search_mmr_f64(
        &self,
        query_f64: &[f64],
        allowed_ids: Option<&[usize]>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f64_query(query_f64)?;
        self.search_mmr_padded_i16(&q_padded, allowed_ids, k, fetch_k, lambda_mult, parallel)
    }

    pub(crate) fn search_mmr_padded_i16(
        &self,
        q_padded: &[i16],
        allowed_ids: Option<&[usize]>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        parallel: bool,
    ) -> Result<SearchResult> {
        if !lambda_mult.is_finite() || !(0.0..=1.0).contains(&lambda_mult) {
            return Err(UltrafineError::InvalidParameter(format!(
                "lambda_mult must be in [0.0, 1.0], got {lambda_mult}"
            )));
        }
        let eff_fetch = fetch_k.max(k);
        let base_res = match allowed_ids {
            Some(ids) => {
                self.validate_allowed_ids(ids)?;
                self.search_indexed_i16(q_padded, ids.len(), eff_fetch, true, parallel, |pos| {
                    ids[pos]
                })
            }
            None => {
                self.search_indexed_i16(q_padded, self.n_docs, eff_fetch, true, parallel, |pos| pos)
            }
        };
        if k == 0 || base_res.indices.is_empty() {
            return Ok(SearchResult {
                indices: Vec::new(),
                scores: Vec::new(),
                raw_scores_i64: Vec::new(),
                cert: SearchCertificate {
                    k: 0,
                    ..base_res.cert
                },
            });
        }

        let m = base_res.indices.len();
        let out_k = k.min(m);
        let mut cand_vecs: Vec<Vec<i16>> = Vec::with_capacity(m);
        let mut cand_norms: Vec<f64> = Vec::with_capacity(m);
        let mut scratch = vec![0i16; self.padded_dim];
        for &idx in &base_res.indices {
            let v = self
                .exact
                .doc_slice(idx, self.padded_dim, &mut scratch)
                .to_vec();
            let norm_sq = dot_i16_i16(&v, &v) as f64;
            cand_norms.push(norm_sq.sqrt());
            cand_vecs.push(v);
        }

        let lam = lambda_mult as f64;
        let mut selected: Vec<usize> = Vec::with_capacity(out_k);
        let mut used = vec![false; m];
        selected.push(0);
        used[0] = true;

        let mut max_sim_to_sel = vec![f64::NEG_INFINITY; m];
        while selected.len() < out_k {
            let last_sel = *selected.last().unwrap();
            let mut best_pos: Option<usize> = None;
            let mut best_mmr = f64::NEG_INFINITY;

            for pos in 0..m {
                if used[pos] {
                    continue;
                }
                let denom = cand_norms[pos] * cand_norms[last_sel];
                let sim_last = if denom == 0.0 {
                    0.0
                } else {
                    (dot_i16_i16(&cand_vecs[pos], &cand_vecs[last_sel]) as f64) / denom
                };
                if sim_last > max_sim_to_sel[pos] {
                    max_sim_to_sel[pos] = sim_last;
                }
                let q_sim = base_res.scores[pos] as f64;
                let mmr = lam * q_sim - (1.0 - lam) * max_sim_to_sel[pos];
                if best_pos.is_none() || mmr > best_mmr {
                    best_mmr = mmr;
                    best_pos = Some(pos);
                }
            }
            let p = best_pos.expect("unselected MMR candidate must exist");
            used[p] = true;
            selected.push(p);
        }

        let mut indices = Vec::with_capacity(out_k);
        let mut scores = Vec::with_capacity(out_k);
        let mut raw_scores_i64 = Vec::with_capacity(out_k);
        for &pos in &selected {
            indices.push(base_res.indices[pos]);
            scores.push(base_res.scores[pos]);
            raw_scores_i64.push(base_res.raw_scores_i64[pos]);
        }

        Ok(SearchResult {
            indices,
            scores,
            raw_scores_i64,
            cert: SearchCertificate {
                k: out_k,
                ..base_res.cert
            },
        })
    }

    /// Exact brute-force `INT16`-ref search (ground-truth oracle for verification/benchmarking).
    pub fn exact_brute_force_i16(&self, q_i16: &[i16], k: usize) -> Result<Vec<(usize, i64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        let mut all: Vec<(usize, i64)> = (0..self.n_docs)
            .map(|i| (i, self.exact.dot_i16(i, self.padded_dim, &q_padded)))
            .collect();
        all.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(k.min(self.n_docs));
        Ok(all)
    }

    /// Exact brute-force `INT16`-ref search restricted to `allowed_ids`.
    pub fn exact_brute_force_filtered_i16(
        &self,
        q_i16: &[i16],
        allowed_ids: &[usize],
        k: usize,
    ) -> Result<Vec<(usize, i64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        self.validate_allowed_ids(allowed_ids)?;
        let mut all: Vec<(usize, i64)> = allowed_ids
            .iter()
            .map(|&doc_idx| {
                (
                    doc_idx,
                    self.exact.dot_i16(doc_idx, self.padded_dim, &q_padded),
                )
            })
            .collect();
        all.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(k.min(allowed_ids.len()));
        Ok(all)
    }
}

#[allow(clippy::too_many_arguments)]
fn write_ufv2_file(
    ufv_path: &Path,
    logical_dim: usize,
    padded_dim: usize,
    n_docs: usize,
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    r_l2: &[u32],
) -> Result<()> {
    let ufv_tmp = temp_sibling_path(ufv_path);
    {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&ufv_tmp)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);

        w.write_all(UFV2_MAGIC)?;
        w.write_all(&UFV2_VERSION.to_le_bytes())?;
        w.write_all(&(logical_dim as u32).to_le_bytes())?;
        w.write_all(&(padded_dim as u32).to_le_bytes())?;
        w.write_all(&(n_docs as u64).to_le_bytes())?;
        w.write_all(&(BLOCK_SIZE as u32).to_le_bytes())?;
        w.write_all(&S_REF.to_le_bytes())?;

        w.write_all(codes)?;
        let mut buf = Vec::with_capacity(65536);
        for chunk in zps.chunks(16384) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        for chunk in steps.chunks(16384) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        for chunk in r_l2.chunks(16384) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        w.flush()?;
        w.into_inner().expect("flushed BufWriter").sync_all()?;
    }
    fs::rename(&ufv_tmp, ufv_path)?;
    Ok(())
}

fn open_exact_file(
    exact_path: PathBuf,
    n_docs: usize,
    expected_exact_bytes: usize,
    use_mmap: bool,
) -> Result<ExactStore> {
    let exact_file = File::open(&exact_path)?;
    let actual_exact_bytes = exact_file.metadata()?.len();
    if actual_exact_bytes != expected_exact_bytes as u64 {
        return Err(UltrafineError::CorruptIndex(format!(
            "exact_i16.bin size mismatch: got {actual_exact_bytes}, expected {expected_exact_bytes}"
        )));
    }

    if n_docs == 0 {
        Ok(ExactStore::Memory(Vec::new()))
    } else if use_mmap {
        // SAFETY: file is read-only and owned by this index for its lifetime.
        let mmap = unsafe { Mmap::map(&exact_file)? };
        Ok(ExactStore::Mmap {
            mmap,
            path: exact_path,
        })
    } else {
        let mut raw_exact = vec![0u8; expected_exact_bytes];
        let mut er = BufReader::with_capacity(4 * 1024 * 1024, exact_file);
        er.read_exact(&mut raw_exact)?;
        let vec: Vec<i16> = raw_exact
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        Ok(ExactStore::Memory(vec))
    }
}
