//! Exact sparse vectors (SPLADE / BGE-M3 / BM25 weights).
//!
//! A record may carry a [`SparseVector`] of `(u32 dim, u16 weight)` terms. Weights are integers:
//! either the caller's own, or floats quantized once at ingest with the collection's persisted
//! scale ([`quantize_weights`]; one scale per collection, since per-doc scales would make dot
//! products incomparable). Scores `Σ q_j·w_j` are exact `u64` integers.
//!
//! Storage: the per-slot rows are the integer truth (CSR, persisted as `sparse.bin` in each
//! generation and delta chunk directory). Column-oriented posting lists `dim → [(slot, w)]` are derived from them in RAM
//! and rebuilt at load. `SparseLayers` holds the rows as an immutable Main and append-only tail
//! chunks, so a write to a version a reader shares copies one chunk. Tombstones, TTL and filters
//! are applied at query time.
//!
//! Query, per layer: term-at-a-time (every posting of every query term added into one
//! accumulator per slot; `u32` when `Σ_j q_j·max_w_j` fits, `u64` otherwise), or, when a
//! candidate list makes it cheaper, a merge of the query with each candidate's row. Either way
//! each score is the exact dot product, and the result (score desc, tie key asc) equals brute
//! force.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use crate::engine::TiePolicy;
use crate::error::{Result, UltrafineError};

/// Generation file holding the per-slot rows.
pub const SPARSE_FILE: &str = "sparse.bin";
const MAGIC: &[u8; 4] = b"UFS1";
const VERSION: u32 = 1;

/// A canonical sparse vector: strictly increasing `indices`, nonzero `weights`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SparseVector {
    indices: Vec<u32>,
    weights: Vec<u16>,
}

impl SparseVector {
    /// Canonicalize `(indices, weights)`: sorted by index, zero weights dropped (they add
    /// nothing to any score). Errors on a length mismatch or a repeated index.
    pub fn new(indices: Vec<u32>, weights: Vec<u16>) -> Result<Self> {
        if indices.len() != weights.len() {
            return Err(UltrafineError::InvalidParameter(format!(
                "sparse vector: {} indices but {} weights",
                indices.len(),
                weights.len()
            )));
        }
        let mut terms: Vec<(u32, u16)> = indices.into_iter().zip(weights).collect();
        if !terms.windows(2).all(|w| w[0].0 < w[1].0) {
            terms.sort_unstable_by_key(|t| t.0);
            if let Some(w) = terms.windows(2).find(|w| w[0].0 == w[1].0) {
                return Err(UltrafineError::InvalidParameter(format!(
                    "sparse vector: index {} appears more than once",
                    w[0].0
                )));
            }
        }
        terms.retain(|t| t.1 != 0);
        Ok(Self {
            indices: terms.iter().map(|t| t.0).collect(),
            weights: terms.iter().map(|t| t.1).collect(),
        })
    }

    /// Strictly increasing term ids.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Nonzero weights, parallel to [`Self::indices`].
    #[must_use]
    pub fn weights(&self) -> &[u16] {
        &self.weights
    }

    /// Number of stored (nonzero) terms.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Exact dot product with another sparse vector (merge join).
    #[must_use]
    pub fn dot(&self, other: &SparseVector) -> u64 {
        let (mut i, mut j, mut acc) = (0, 0, 0u64);
        while i < self.indices.len() && j < other.indices.len() {
            match self.indices[i].cmp(&other.indices[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    acc += u64::from(self.weights[i]) * u64::from(other.weights[j]);
                    i += 1;
                    j += 1;
                }
            }
        }
        acc
    }

    /// Trusted constructor for already-canonical data (decoded and validated by the caller).
    pub(crate) fn from_canonical(indices: Vec<u32>, weights: Vec<u16>) -> Self {
        debug_assert!(indices.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(weights.iter().all(|&w| w != 0));
        Self { indices, weights }
    }

    /// Validate decoded data (WAL / file): canonical or a `CorruptWal` / `CorruptIndex` error.
    pub(crate) fn check_canonical(indices: &[u32], weights: &[u16]) -> bool {
        indices.len() == weights.len()
            && indices.windows(2).all(|w| w[0] < w[1])
            && weights.iter().all(|&w| w != 0)
    }
}

/// Quantize float weights at the ingest boundary: `round_ties_even(w · scale)`, one IEEE `f64`
/// multiply and round (deterministic on every platform; `f32` inputs widen losslessly).
/// Subnormal weights count as `0`. Non-finite, negative or overflowing (`> 65535` after rounding)
/// weights are rejected; terms that round to 0 are dropped by canonicalization.
pub fn quantize_weights(indices: Vec<u32>, weights: &[f64], scale: u32) -> Result<SparseVector> {
    let mut q = Vec::with_capacity(weights.len());
    for &w in weights {
        // A negative subnormal compares `< 0.0` only when DAZ is off.
        let w = crate::quant::flush_subnormal_f64(w);
        if !w.is_finite() || w < 0.0 {
            return Err(UltrafineError::InvalidParameter(format!(
                "sparse weight {w} must be finite and non-negative"
            )));
        }
        let r = (w * f64::from(scale)).round_ties_even();
        if r > f64::from(u16::MAX) {
            return Err(UltrafineError::InvalidParameter(format!(
                "sparse weight {w} x scale {scale} = {r} exceeds 65535"
            )));
        }
        q.push(r as u16);
    }
    SparseVector::new(indices, q)
}

/// One term's postings: slots ascending.
#[derive(Debug, Clone, Default)]
struct Postings {
    slots: Vec<u32>,
    weights: Vec<u16>,
    /// An upper bound on `weights` (exact until a compaction drops rows).
    max_w: u16,
}

impl Postings {
    fn push(&mut self, slot: u32, w: u16) {
        self.max_w = self.max_w.max(w);
        self.slots.push(slot);
        self.weights.push(w);
    }
}

/// Per-slot sparse scores, in the narrowest accumulator that holds every score.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotScores {
    U32(Vec<u32>),
    U64(Vec<u64>),
}

impl SlotScores {
    /// The score of `slot`.
    #[must_use]
    pub fn get(&self, slot: usize) -> u64 {
        match self {
            Self::U32(v) => u64::from(v[slot]),
            Self::U64(v) => v[slot],
        }
    }
}

/// Counters of one sparse query.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparseSearchStats {
    /// Postings read while scoring.
    pub postings_scored: usize,
    /// Records scoring exactly the `k`-th returned score that were not returned.
    pub ties_beyond_k: usize,
}

/// Per-slot sparse rows plus the derived posting lists.
#[derive(Debug, Clone, Default)]
pub struct SparseIndex {
    n_slots: usize,
    /// CSR row offsets of slots `0..row_off.len()`; every later offset is `nnz` (empty rows),
    /// so a store without sparse rows keeps none.
    row_off: Vec<u64>,
    dims: Vec<u32>,
    weights: Vec<u16>,
    postings: HashMap<u32, Postings>,
}

impl SparseIndex {
    /// An index of `n_slots` empty rows.
    #[must_use]
    pub fn with_empty_rows(n_slots: usize) -> Self {
        Self {
            n_slots,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn n_slots(&self) -> usize {
        self.n_slots
    }

    #[inline]
    fn off(&self, i: usize) -> usize {
        self.row_off.get(i).map_or(self.dims.len(), |&o| o as usize)
    }

    /// Total stored terms over all slots (dead ones included until `compact`).
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.dims.len()
    }

    /// Append the row of `slot` (`>= n_slots()`), with empty rows before it.
    fn push_row_at(&mut self, slot: usize, row: Option<&SparseVector>) {
        debug_assert!(slot >= self.n_slots);
        self.n_slots = slot;
        self.push_row(row);
    }

    /// Append the row of the next slot (`n_slots()`); `None` is an empty row.
    pub fn push_row(&mut self, row: Option<&SparseVector>) {
        let slot = self.n_slots;
        self.n_slots += 1;
        let Some(v) = row.filter(|v| !v.indices.is_empty()) else {
            return;
        };
        let nnz = self.dims.len() as u64;
        self.row_off.resize(slot + 1, nnz);
        for (&d, &w) in v.indices.iter().zip(&v.weights) {
            self.postings.entry(d).or_default().push(slot as u32, w);
        }
        self.dims.extend_from_slice(&v.indices);
        self.weights.extend_from_slice(&v.weights);
        self.row_off.push(self.dims.len() as u64);
    }

    /// Stored terms of `slot`.
    #[must_use]
    pub fn row_nnz(&self, slot: usize) -> usize {
        self.off(slot + 1) - self.off(slot)
    }

    /// The row of `slot` as borrowed `(dims, weights)` slices.
    #[must_use]
    pub fn row_parts(&self, slot: usize) -> (&[u32], &[u16]) {
        let (s, e) = (self.off(slot), self.off(slot + 1));
        (&self.dims[s..e], &self.weights[s..e])
    }

    /// The row of `slot` (`None` when empty).
    #[must_use]
    pub fn row(&self, slot: usize) -> Option<SparseVector> {
        let (dims, ws) = self.row_parts(slot);
        (!dims.is_empty()).then(|| SparseVector::from_canonical(dims.to_vec(), ws.to_vec()))
    }

    /// Rebuild keeping `live_slots` (ascending old slots), renumbered `0..`.
    #[must_use]
    #[cfg(feature = "__internals")]
    pub fn compacted(&self, live_slots: &[usize]) -> Self {
        let mut out = Self::with_empty_rows(0);
        for &s in live_slots {
            out.push_row(self.row(s).as_ref());
        }
        out
    }

    #[cfg(feature = "__internals")]
    pub fn clear(&mut self) {
        *self = Self::with_empty_rows(0);
    }

    /// Exact top-`k` `(slot, score)` with `score > 0`, best first (score desc, slot asc), over
    /// the slots `allowed` accepts. Equal to brute force over the allowed rows.
    #[cfg(feature = "__internals")]
    pub fn search(
        &self,
        query: &SparseVector,
        k: usize,
        allowed: impl Fn(usize) -> bool,
    ) -> (Vec<(usize, u64)>, SparseSearchStats) {
        self.search_by(query, k, None, allowed, |slot| slot, TiePolicy::Cut)
    }

    /// [`Self::search`] with equal scores ranked by `tie_key(slot)` ascending instead of the slot
    /// (the store passes the record id).
    ///
    /// `candidates` (ascending slots), when given, restricts the search to those slots; `allowed`
    /// may further filter them. `policy` decides what happens to the rest of the `k`-th score's
    /// tie class; the count left out is `stats.ties_beyond_k`.
    #[cfg(feature = "__internals")]
    pub fn search_by<K: Ord>(
        &self,
        query: &SparseVector,
        k: usize,
        candidates: Option<&[usize]>,
        allowed: impl Fn(usize) -> bool,
        tie_key: impl Fn(usize) -> K,
        policy: TiePolicy,
    ) -> (Vec<(usize, u64)>, SparseSearchStats) {
        let mut stats = SparseSearchStats::default();
        if k == 0 {
            return (Vec::new(), stats);
        }
        let (scored, postings) = self.scored(query, k, candidates, allowed);
        let (out, ties_beyond_k) = top_k_with_ties(scored, k, tie_key, policy);
        stats.postings_scored = postings;
        stats.ties_beyond_k = ties_beyond_k;
        (out, stats)
    }

    /// `(score, slot)` covering the top-`k` (`k > 0`) of [`Self::search_by`] and the `k`-th
    /// score's tie class, and the postings read.
    fn scored(
        &self,
        query: &SparseVector,
        k: usize,
        candidates: Option<&[usize]>,
        allowed: impl Fn(usize) -> bool,
    ) -> (Vec<(u64, usize)>, usize) {
        let terms: Vec<(u16, &Postings)> = query
            .indices
            .iter()
            .zip(&query.weights)
            .filter_map(|(d, &q)| self.postings.get(d).map(|p| (q, p)))
            .collect();
        let postings: usize = terms.iter().map(|(_, p)| p.slots.len()).sum();
        match candidates {
            Some(cands) if self.forward_is_cheaper(query, cands, postings) => (
                self.score_forward(query, cands, &allowed),
                cands.iter().map(|&s| self.row_nnz(s)).sum(),
            ),
            _ => (self.score_taat(&terms, candidates, k, &allowed), postings),
        }
    }

    /// The exact score `Σ q_j·w_j` of every slot (`0` without a shared term), its maximum, and
    /// the postings read. Scores are `u32` when `Σ q_j·max_w_j` fits, else `u64`.
    #[must_use]
    pub fn scores_all(&self, query: &SparseVector) -> (SlotScores, u64, usize) {
        let terms: Vec<(u16, &Postings)> = query
            .indices
            .iter()
            .zip(&query.weights)
            .filter_map(|(d, &q)| self.postings.get(d).map(|p| (q, p)))
            .collect();
        let postings = terms.iter().map(|(_, p)| p.slots.len()).sum();
        let bound: u64 = terms
            .iter()
            .map(|&(q, p)| u64::from(q) * u64::from(p.max_w))
            .sum();
        let n = self.n_slots();
        if u32::try_from(bound).is_ok() {
            let mut acc = vec![0u32; n];
            for &(q, p) in &terms {
                let q = u32::from(q);
                for (&s, &w) in p.slots.iter().zip(&p.weights) {
                    acc[s as usize] += q * u32::from(w);
                }
            }
            let max = acc.iter().copied().max().map_or(0, u64::from);
            (SlotScores::U32(acc), max, postings)
        } else {
            let mut acc = vec![0u64; n];
            for &(q, p) in &terms {
                let q = u64::from(q);
                for (&s, &w) in p.slots.iter().zip(&p.weights) {
                    acc[s as usize] += q * u64::from(w);
                }
            }
            let max = acc.iter().copied().max().unwrap_or(0);
            (SlotScores::U64(acc), max, postings)
        }
    }

    /// A merge step over a candidate's row costs about 3 accumulator adds (fiqa: 1.9 vs 0.7 ns).
    fn forward_is_cheaper(&self, query: &SparseVector, cands: &[usize], postings: usize) -> bool {
        let rows: usize = cands.iter().map(|&s| self.row_nnz(s)).sum();
        3 * (rows + cands.len() * query.nnz()) < postings
    }

    /// `(score, slot)` of every allowed candidate with a positive score, from its stored row.
    fn score_forward(
        &self,
        query: &SparseVector,
        cands: &[usize],
        allowed: &impl Fn(usize) -> bool,
    ) -> Vec<(u64, usize)> {
        cands
            .iter()
            .filter(|&&s| allowed(s))
            .filter_map(|&s| {
                let (d, w) = self.row_parts(s);
                let sc = dot_merge(&query.indices, &query.weights, d, w);
                (sc > 0).then_some((sc, s))
            })
            .collect()
    }

    /// `(score, slot)` of allowed positive-scoring candidates covering top-`k` and ties,
    /// term-at-a-time.
    fn score_taat(
        &self,
        terms: &[(u16, &Postings)],
        candidates: Option<&[usize]>,
        k: usize,
        allowed: &impl Fn(usize) -> bool,
    ) -> Vec<(u64, usize)> {
        let max_score: u64 = terms
            .iter()
            .map(|&(q, p)| u64::from(q) * u64::from(p.max_w))
            .sum();
        let n = self.n_slots();
        if u32::try_from(max_score).is_ok() {
            let mut acc = vec![0u32; n];
            for &(q, p) in terms {
                let q = u32::from(q);
                for (&s, &w) in p.slots.iter().zip(&p.weights) {
                    acc[s as usize] += q * u32::from(w);
                }
            }
            collect_top_k(&acc, candidates, k, allowed)
        } else {
            let mut acc = vec![0u64; n];
            for &(q, p) in terms {
                let q = u64::from(q);
                for (&s, &w) in p.slots.iter().zip(&p.weights) {
                    acc[s as usize] += q * u64::from(w);
                }
            }
            collect_top_k(&acc, candidates, k, allowed)
        }
    }

    /// Persist the rows (`UFS1`): magic, version, `n_slots`, `nnz` (u64 LE), the `n_slots + 1`
    /// row offsets (u64), the term ids (u32) and weights (u16).
    pub fn write(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("bin.tmp");
        {
            let mut w = BufWriter::new(fs::File::create(&tmp)?);
            w.write_all(MAGIC)?;
            w.write_all(&VERSION.to_le_bytes())?;
            w.write_all(&(self.n_slots() as u64).to_le_bytes())?;
            w.write_all(&(self.nnz() as u64).to_le_bytes())?;
            for i in 0..=self.n_slots {
                w.write_all(&(self.off(i) as u64).to_le_bytes())?;
            }
            for &d in &self.dims {
                w.write_all(&d.to_le_bytes())?;
            }
            for &x in &self.weights {
                w.write_all(&x.to_le_bytes())?;
            }
            crate::durable::sync_all(&w.into_inner().map_err(|e| e.into_error())?)?;
        }
        fs::rename(tmp, path)?;
        Ok(())
    }

    /// Load and validate `sparse.bin`; it must describe exactly `n_slots` rows.
    pub fn read(path: &Path, n_slots: usize) -> Result<Self> {
        let bytes = fs::read(path)?;
        let bad = |m: &str| UltrafineError::CorruptIndex(format!("sparse.bin: {m}"));
        if bytes.len() < 24 || &bytes[..4] != MAGIC {
            return Err(bad("invalid magic or truncated header"));
        }
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        if u32_at(4) != VERSION {
            return Err(bad(&format!("unsupported version {}", u32_at(4))));
        }
        let (n, nnz) = (u64_at(8), u64_at(16));
        if n != n_slots as u64 {
            return Err(bad(&format!("{n} rows, store has {n_slots} slots")));
        }
        let expected = 24u64
            .checked_add((n + 1).saturating_mul(8))
            .and_then(|x| x.checked_add(nnz.saturating_mul(6)));
        if expected != Some(bytes.len() as u64) {
            return Err(bad("size mismatch"));
        }
        let (n, nnz) = (n as usize, nnz as usize);
        let off0 = 24;
        let dims0 = off0 + (n + 1) * 8;
        let ws0 = dims0 + nnz * 4;
        let row_off: Vec<u64> = (0..=n).map(|i| u64_at(off0 + i * 8)).collect();
        let dims: Vec<u32> = (0..nnz).map(|i| u32_at(dims0 + i * 4)).collect();
        let weights: Vec<u16> = (0..nnz)
            .map(|i| u16::from_le_bytes([bytes[ws0 + 2 * i], bytes[ws0 + 2 * i + 1]]))
            .collect();
        if row_off[0] != 0 || row_off[n] != nnz as u64 || !row_off.windows(2).all(|w| w[0] <= w[1])
        {
            return Err(bad("row offsets not monotone"));
        }
        let mut out = Self::with_empty_rows(0);
        for s in 0..n {
            let (a, b) = (row_off[s] as usize, row_off[s + 1] as usize);
            if !SparseVector::check_canonical(&dims[a..b], &weights[a..b]) {
                return Err(bad(&format!("row {s} is not canonical")));
            }
            let v = SparseVector::from_canonical(dims[a..b].to_vec(), weights[a..b].to_vec());
            out.push_row((a < b).then_some(&v));
        }
        Ok(out)
    }
}

/// `Σ q_j·w_j` over the terms two sorted sparse vectors share, by a merge.
fn dot_merge(qi: &[u32], qw: &[u16], di: &[u32], dw: &[u16]) -> u64 {
    let (mut i, mut j, mut acc) = (0, 0, 0u64);
    while i < qi.len() && j < di.len() {
        match qi[i].cmp(&di[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                acc += u64::from(qw[i]) * u64::from(dw[j]);
                i += 1;
                j += 1;
            }
        }
    }
    acc
}

/// Streaming collector that retains at least the top-`k` positive scores plus the entire tie
/// class at the `k`-th score without keeping millions of lower-scoring entries.
struct TopKCollector {
    k: usize,
    thresh: u64,
    heap: BinaryHeap<Reverse<u64>>,
    kept: Vec<(u64, usize)>,
}

impl TopKCollector {
    fn new(k: usize) -> Self {
        let cap = k.min(64);
        Self {
            k,
            thresh: 1,
            heap: BinaryHeap::with_capacity(cap),
            kept: Vec::with_capacity(cap),
        }
    }

    fn push(&mut self, score: u64, slot: usize) {
        if self.heap.len() < self.k {
            self.heap.push(Reverse(score));
            self.kept.push((score, slot));
            if self.heap.len() == self.k {
                self.thresh = self.heap.peek().unwrap().0;
            }
        } else if score == self.thresh {
            self.kept.push((score, slot));
        } else {
            *self.heap.peek_mut().unwrap() = Reverse(score);
            self.thresh = self.heap.peek().unwrap().0;
            self.kept.push((score, slot));
            if self.kept.len() >= self.k.saturating_mul(8).max(64) {
                self.kept.retain(|x| x.0 >= self.thresh);
            }
        }
    }

    fn finish(mut self) -> Vec<(u64, usize)> {
        self.kept.retain(|x| x.0 >= self.thresh);
        self.kept
    }
}

/// `(score, slot)` covering top-`k` positive allowed candidates and the `k`-th score's tie class.
fn collect_top_k<T: Copy + Into<u64>>(
    acc: &[T],
    candidates: Option<&[usize]>,
    k: usize,
    allowed: &impl Fn(usize) -> bool,
) -> Vec<(u64, usize)> {
    if k == 0 {
        return Vec::new();
    }
    let mut top = TopKCollector::new(k);
    match candidates {
        Some(cands) => {
            for &slot in cands {
                let a: u64 = acc[slot].into();
                if a >= top.thresh && allowed(slot) {
                    top.push(a, slot);
                }
            }
        }
        None => {
            for (slot, &a) in acc.iter().enumerate() {
                let a: u64 = a.into();
                if a >= top.thresh && allowed(slot) {
                    top.push(a, slot);
                }
            }
        }
    }
    top.finish()
}

/// The top `k` of `scored` by (score desc, `tie_key` asc), plus the `k`-th score's tie class
/// as `policy` allows. Returns the hits and the count of that class left out.
fn top_k_with_ties<K: Ord>(
    mut scored: Vec<(u64, usize)>,
    k: usize,
    tie_key: impl Fn(usize) -> K,
    policy: TiePolicy,
) -> (Vec<(usize, u64)>, usize) {
    if scored.len() > k {
        scored.select_nth_unstable_by(k - 1, |a, b| b.0.cmp(&a.0));
        let kth = scored[k - 1].0;
        scored.retain(|x| x.0 >= kth);
    }
    let mut ranked: Vec<(u64, Reverse<K>, usize)> = scored
        .into_iter()
        .map(|(sc, slot)| (sc, Reverse(tie_key(slot)), slot))
        .collect();
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    let beyond = ranked.len().saturating_sub(k);
    let take = match policy {
        TiePolicy::Cut => 0,
        TiePolicy::IncludeAll => beyond,
        TiePolicy::IncludeUpTo(cap) => beyond.min(cap.saturating_sub(k)),
    };
    ranked.truncate(k + take);
    (
        ranked.into_iter().map(|(s, _, slot)| (slot, s)).collect(),
        beyond - take,
    )
}

/// Slots one tail chunk spans: a write to a shared tail copies at most this many rows.
const TAIL_CHUNK: usize = 1024;

/// Sparse rows as an immutable Main (slots `0..main.n_slots()`) and tail chunks of later
/// slots, so an append to a version a reader shares copies one chunk. Rows are append-only;
/// a slot past every layer has an empty row.
///
/// Each layer's [`SparseIndex::scored`] covers that layer's top-`k` and its `k`-th score's tie
/// class. A layer's `k`-th score is at most the global one, so the union covers the global
/// top-`k` and tie class, and one [`top_k_with_ties`] over it equals the search of one index.
#[derive(Debug, Clone, Default)]
pub(crate) struct SparseLayers {
    main: Arc<SparseIndex>,
    /// `(first slot, rows)` per chunk, ascending and disjoint.
    tail: Vec<(usize, Arc<SparseIndex>)>,
    /// Leading tail chunks a fold has taken; they take no appends.
    sealed: usize,
    n_slots: usize,
}

/// The next Main from [`SparseLayers::build_next_main`], with the layers it was built from.
pub(crate) struct FoldedSparse {
    from: Arc<SparseIndex>,
    chunks: Vec<Arc<SparseIndex>>,
    main: SparseIndex,
}

impl SparseLayers {
    pub(crate) fn from_main(main: SparseIndex) -> Self {
        Self {
            n_slots: main.n_slots,
            main: Arc::new(main),
            ..Self::default()
        }
    }

    fn layers(&self) -> impl Iterator<Item = (usize, &SparseIndex)> {
        std::iter::once((0, &*self.main)).chain(self.tail.iter().map(|(b, c)| (*b, &**c)))
    }

    /// The layer holding `slot` and the slot's number in it.
    fn locate(&self, slot: usize) -> Option<(&SparseIndex, usize)> {
        if slot < self.main.n_slots {
            return Some((&self.main, slot));
        }
        let i = self
            .tail
            .partition_point(|(b, _)| *b <= slot)
            .checked_sub(1)?;
        let (base, c) = &self.tail[i];
        (slot - base < c.n_slots).then(|| (&**c, slot - base))
    }

    #[must_use]
    pub(crate) fn nnz(&self) -> usize {
        self.layers().map(|(_, l)| l.nnz()).sum()
    }

    #[must_use]
    pub(crate) fn row_nnz(&self, slot: usize) -> usize {
        self.locate(slot).map_or(0, |(l, s)| l.row_nnz(s))
    }

    #[must_use]
    pub(crate) fn row_parts(&self, slot: usize) -> (&[u32], &[u16]) {
        self.locate(slot)
            .map_or((&[], &[]), |(l, s)| l.row_parts(s))
    }

    #[must_use]
    pub(crate) fn row(&self, slot: usize) -> Option<SparseVector> {
        self.locate(slot).and_then(|(l, s)| l.row(s))
    }

    /// Append the row of the next slot (`n_slots()`); `None` is an empty row.
    pub(crate) fn push_row(&mut self, row: Option<&SparseVector>) {
        let slot = self.n_slots;
        self.n_slots += 1;
        if self.tail.is_empty()
            && self.main.n_slots == slot
            && let Some(main) = Arc::get_mut(&mut self.main)
        {
            main.push_row(row);
            return;
        }
        let Some(row) = row.filter(|v| !v.indices.is_empty()) else {
            return;
        };
        let open = self.tail.len() > self.sealed
            && self.tail.last().is_some_and(|(b, _)| slot - b < TAIL_CHUNK);
        if !open {
            self.tail.push((slot, Arc::new(SparseIndex::default())));
        }
        let (base, c) = self.tail.last_mut().expect("a tail chunk is open");
        Arc::make_mut(c).push_row_at(slot - *base, Some(row));
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// One index of every row.
    fn flat(&self) -> SparseIndex {
        let mut out = (*self.main).clone();
        for (base, c) in &self.tail {
            for s in 0..c.n_slots {
                out.push_row_at(base + s, c.row(s).as_ref());
            }
        }
        out.n_slots = self.n_slots;
        out
    }

    /// Rebuild keeping `live_slots` (ascending old slots), renumbered `0..`.
    #[must_use]
    pub(crate) fn compacted(&self, live_slots: &[usize]) -> Self {
        let mut out = SparseIndex::with_empty_rows(0);
        for &s in live_slots {
            out.push_row(self.row(s).as_ref());
        }
        Self::from_main(out)
    }

    /// Persist the rows ([`SparseIndex::write`]).
    pub(crate) fn write(&self, path: &Path) -> Result<()> {
        if self.tail.is_empty() && self.main.n_slots == self.n_slots {
            return self.main.write(path);
        }
        self.flat().write(path)
    }

    /// [`SparseIndex::search_by`] over every layer.
    pub(crate) fn search_by<K: Ord>(
        &self,
        query: &SparseVector,
        k: usize,
        candidates: Option<&[usize]>,
        allowed: impl Fn(usize) -> bool,
        tie_key: impl Fn(usize) -> K,
        policy: TiePolicy,
    ) -> (Vec<(usize, u64)>, SparseSearchStats) {
        let mut stats = SparseSearchStats::default();
        if k == 0 {
            return (Vec::new(), stats);
        }
        let mut scored = Vec::new();
        for (base, l) in self.layers() {
            let end = base + l.n_slots;
            let (mut part, postings) = match candidates {
                Some(c) => {
                    let c = &c[c.partition_point(|&s| s < base)..c.partition_point(|&s| s < end)];
                    if c.is_empty() {
                        continue;
                    }
                    let local: Vec<usize>;
                    let c = if base == 0 {
                        c
                    } else {
                        local = c.iter().map(|&s| s - base).collect();
                        &local
                    };
                    l.scored(query, k, Some(c), |s| allowed(base + s))
                }
                None => l.scored(query, k, None, |s| allowed(base + s)),
            };
            if base > 0 {
                part.iter_mut().for_each(|x| x.1 += base);
            }
            scored.append(&mut part);
            stats.postings_scored += postings;
        }
        let (out, ties_beyond_k) = top_k_with_ties(scored, k, tie_key, policy);
        stats.ties_beyond_k = ties_beyond_k;
        (out, stats)
    }

    /// [`SparseIndex::scores_all`] over every slot.
    #[must_use]
    pub(crate) fn scores_all(&self, query: &SparseVector) -> (SlotScores, u64, usize) {
        let (main, mut max, mut postings) = self.main.scores_all(query);
        if self.tail.is_empty() && self.main.n_slots == self.n_slots {
            return (main, max, postings);
        }
        let mut parts = vec![(0, main)];
        for (base, c) in &self.tail {
            let (sc, m, p) = c.scores_all(query);
            max = max.max(m);
            postings += p;
            parts.push((*base, sc));
        }
        let wide = parts.iter().any(|(_, s)| matches!(s, SlotScores::U64(_)));
        let n = self.n_slots;
        let scores = if wide {
            let mut acc = vec![0u64; n];
            for (base, sc) in &parts {
                match sc {
                    SlotScores::U32(v) => acc[*base..base + v.len()]
                        .iter_mut()
                        .zip(v)
                        .for_each(|(a, &x)| *a = u64::from(x)),
                    SlotScores::U64(v) => acc[*base..base + v.len()].copy_from_slice(v),
                }
            }
            SlotScores::U64(acc)
        } else {
            let mut acc = vec![0u32; n];
            for (base, sc) in &parts {
                if let SlotScores::U32(v) = sc {
                    acc[*base..base + v.len()].copy_from_slice(v);
                }
            }
            SlotScores::U32(acc)
        };
        (scores, max, postings)
    }

    /// Tail slots past Main.
    pub(crate) fn delta_len(&self) -> usize {
        self.tail.first().map_or(0, |(b, _)| self.n_slots - b)
    }

    /// Start a fold: seal the tail chunks. False when there is nothing to fold. Chunks left
    /// sealed by a fold that gave up stay and are folded first.
    pub(crate) fn freeze(&mut self) -> bool {
        if self.sealed == 0 {
            self.sealed = self.tail.len();
        }
        self.sealed > 0
    }

    /// The Main a fold installs: Main with the sealed chunks appended. `O(Main)`.
    pub(crate) fn build_next_main(&self) -> FoldedSparse {
        let sealed = &self.tail[..self.sealed];
        let mut main = (*self.main).clone();
        for (base, c) in sealed {
            for s in 0..c.n_slots {
                main.push_row_at(base + s, c.row(s).as_ref());
            }
        }
        FoldedSparse {
            from: Arc::clone(&self.main),
            chunks: sealed.iter().map(|(_, c)| Arc::clone(c)).collect(),
            main,
        }
    }

    /// Replace Main and the sealed chunks with `next`, unless a reset or another fold came
    /// first.
    pub(crate) fn install_main(&mut self, next: FoldedSparse) -> bool {
        let same = Arc::ptr_eq(&self.main, &next.from)
            && self.sealed == next.chunks.len()
            && self
                .tail
                .iter()
                .zip(&next.chunks)
                .all(|((_, a), b)| Arc::ptr_eq(a, b));
        if !same {
            return false;
        }
        self.tail.drain(..self.sealed);
        self.sealed = 0;
        self.main = Arc::new(next.main);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sv(t: &[(u32, u16)]) -> SparseVector {
        SparseVector::new(
            t.iter().map(|x| x.0).collect(),
            t.iter().map(|x| x.1).collect(),
        )
        .unwrap()
    }

    /// One row per `(weight, id)` in slot (scan) order, all on dim 0; the query `(0, 1)` scores
    /// each row its weight. Returns `(ids, ties_beyond_k)` under `policy`.
    fn tie_case(rows: &[(u16, &str)], k: usize, policy: TiePolicy) -> (Vec<String>, usize) {
        let mut ix = SparseIndex::with_empty_rows(0);
        for &(w, _) in rows {
            ix.push_row(Some(&sv(&[(0, w)])));
        }
        let (got, st) = ix.search_by(
            &sv(&[(0, 1)]),
            k,
            None,
            |_| true,
            |slot| rows[slot].1,
            policy,
        );
        (
            got.iter()
                .map(|&(slot, _)| rows[slot].1.to_string())
                .collect(),
            st.ties_beyond_k,
        )
    }

    /// The `k`-th score's tie class under each policy, whatever the scan order.
    #[test]
    fn tie_class_policies() {
        let all = TiePolicy::IncludeAll;
        // Three equal scores: "d" is the tie beyond k.
        let rows = [(10, "c"), (10, "d"), (10, "a")];
        assert_eq!(
            tie_case(&rows, 2, TiePolicy::Cut),
            (vec!["a".into(), "c".into()], 1)
        );
        assert_eq!(tie_case(&rows, 2, all).0, ["a", "c", "d"]);
        // "c" ties the k-th score of "a".
        let rows = [(10, "a"), (10, "c"), (20, "x")];
        assert_eq!(
            tie_case(&rows, 2, TiePolicy::Cut),
            (vec!["x".into(), "a".into()], 1)
        );
        assert_eq!(tie_case(&rows, 2, all).0, ["x", "a", "c"]);
        assert_eq!(
            tie_case(&rows, 2, TiePolicy::IncludeUpTo(3)),
            (vec!["x".into(), "a".into(), "c".into()], 0)
        );
        // k-th score 20: the 10s are not tied.
        let rows = [(10, "a"), (10, "b"), (20, "x")];
        assert_eq!(tie_case(&rows, 1, all), (vec!["x".into()], 0));
        // Two ties beyond k, ranked by key.
        let rows = [(20, "x"), (10, "a"), (10, "z"), (10, "m")];
        assert_eq!(
            tie_case(&rows, 2, TiePolicy::Cut),
            (vec!["x".into(), "a".into()], 2)
        );
        assert_eq!(
            tie_case(&rows, 2, TiePolicy::IncludeUpTo(3)),
            (vec!["x".into(), "a".into(), "m".into()], 1)
        );
        assert_eq!(tie_case(&rows, 2, all).0, ["x", "a", "m", "z"]);
        // Fewer than k candidates: no k-th score, no ties.
        assert_eq!(tie_case(&rows, 9, TiePolicy::Cut).1, 0);
    }

    #[test]
    fn canonicalizes_and_rejects() {
        let v = sv(&[(9, 2), (3, 0), (1, 5)]);
        assert_eq!((v.indices(), v.weights()), (&[1u32, 9][..], &[5u16, 2][..]));
        assert_eq!(v.nnz(), 2);
        assert!(SparseVector::new(vec![1, 1], vec![1, 2]).is_err());
        assert!(SparseVector::new(vec![1], vec![]).is_err());
        assert_eq!(v.dot(&sv(&[(1, 3), (4, 7), (9, 10)])), 35);
        assert_eq!(v.dot(&sv(&[(0, 3), (2, 7)])), 0);
    }

    /// Rows of slot `s` for the layer tests: every third slot empty, small weights so ties
    /// are common.
    fn layer_row(s: usize) -> Option<SparseVector> {
        (s % 3 != 2).then(|| {
            sv(&[
                ((s % 5) as u32, 1 + (s % 4) as u16),
                (7, 1 + (s % 2) as u16),
            ])
        })
    }

    /// Layered search, scores and rows equal those of one index over the same rows.
    fn same_as_flat(l: &SparseLayers, n: usize) {
        let mut flat = SparseIndex::with_empty_rows(0);
        for s in 0..n {
            flat.push_row(layer_row(s).as_ref());
        }
        assert_eq!(l.nnz(), flat.nnz());
        for s in 0..n + 3 {
            assert_eq!(l.row(s), flat.row(s));
            assert_eq!(l.row_nnz(s), flat.row_nnz(s));
        }
        let cands: Vec<usize> = (0..n).filter(|s| s % 4 != 1).collect();
        for q in [sv(&[(0, 2), (7, 1)]), sv(&[(3, 1)]), sv(&[(9, 1)])] {
            let (sc, max, _) = l.scores_all(&q);
            let (fsc, fmax, _) = flat.scores_all(&q);
            assert_eq!(
                (0..n).map(|s| sc.get(s)).collect::<Vec<_>>(),
                (0..n).map(|s| fsc.get(s)).collect::<Vec<_>>()
            );
            assert_eq!(max, fmax);
            for k in [1, 3, 50] {
                for policy in [
                    TiePolicy::Cut,
                    TiePolicy::IncludeAll,
                    TiePolicy::IncludeUpTo(k + 2),
                ] {
                    for c in [None, Some(cands.as_slice())] {
                        let ok = |s: usize| s % 7 != 3;
                        let key = |s: usize| Reverse(s);
                        let (a, sa) = l.search_by(&q, k, c, ok, key, policy);
                        let (b, sb) = flat.search_by(&q, k, c, ok, key, policy);
                        assert_eq!((a, sa.ties_beyond_k), (b, sb.ties_beyond_k));
                    }
                }
            }
            assert!(
                l.search_by(&q, 0, None, |_| true, |s| s, TiePolicy::Cut)
                    .0
                    .is_empty()
            );
        }
    }

    /// Appends to a shared Main land in tail chunks, a fold seals and installs them while
    /// appends continue, and a reset makes it give up.
    #[test]
    fn layers_append_fold_and_give_up() {
        fn push(l: &mut SparseLayers, n: &mut usize, upto: usize) {
            while *n < upto {
                l.push_row(layer_row(*n).as_ref());
                *n += 1;
            }
        }
        let mut l = SparseLayers::default();
        let mut n = 0;
        push(&mut l, &mut n, 40);
        assert_eq!(l.delta_len(), 0);
        let reader = l.clone();
        push(&mut l, &mut n, 40 + TAIL_CHUNK + 300);
        assert!(l.tail.len() >= 2);
        same_as_flat(&l, n);
        same_as_flat(&reader, 40);
        assert!(l.freeze());
        let fold = l.build_next_main();
        // A second freeze keeps the sealed chunks of the fold in progress.
        let sealed = l.sealed;
        assert!(l.freeze() && l.sealed == sealed);
        let upto = n + 10;
        push(&mut l, &mut n, upto);
        let sealed_end = l.tail[l.sealed - 1].0 + l.tail[l.sealed - 1].1.n_slots;
        assert!(l.tail.last().unwrap().0 >= sealed_end);
        same_as_flat(&l, n);
        assert!(l.install_main(fold));
        assert_eq!(l.sealed, 0);
        same_as_flat(&l, n);
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("sparse.bin");
        l.write(&path).unwrap();
        let back = SparseLayers::from_main(SparseIndex::read(&path, n).unwrap());
        same_as_flat(&back, n);
        // Trailing empty rows past every layer still count as slots.
        let _shared = l.clone();
        let upto = n + (2 + 3 - n % 3) % 3;
        push(&mut l, &mut n, upto);
        assert!(layer_row(n).is_none());
        l.push_row(None);
        n += 1;
        same_as_flat(&l, n);
        l.write(&path).unwrap();
        assert_eq!(SparseIndex::read(&path, n).unwrap().n_slots(), n);
        assert!(l.freeze());
        let fold = l.build_next_main();
        l = l.compacted(&(0..n).collect::<Vec<_>>());
        assert!(!l.install_main(fold));
        same_as_flat(&l, n);
        l.clear();
        assert!(!l.freeze());
    }

    /// Scores past `u32` in one layer widen every layer's scores to `u64`.
    #[test]
    fn layers_widen_scores_to_u64() {
        let mut l = SparseLayers::default();
        l.push_row(Some(&sv(&[(0, 3), (1, 2)])));
        let _reader = l.clone();
        l.push_row(Some(&sv(&[(0, u16::MAX), (1, u16::MAX)])));
        l.push_row(None);
        let q = sv(&[(0, u16::MAX), (1, u16::MAX)]);
        let (sc, max, _) = l.scores_all(&q);
        let big = 2 * u64::from(u16::MAX) * u64::from(u16::MAX);
        assert!(matches!(sc, SlotScores::U64(_)));
        assert_eq!(
            (sc.get(0), sc.get(1), sc.get(2), max),
            (5 * u64::from(u16::MAX), big, 0, big)
        );
    }

    fn brute(
        ix: &SparseIndex,
        q: &SparseVector,
        k: usize,
        ok: &dyn Fn(usize) -> bool,
    ) -> Vec<(usize, u64)> {
        let mut all: Vec<(usize, u64)> = (0..ix.n_slots())
            .filter(|&s| ok(s))
            .filter_map(|s| ix.row(s).map(|r| (s, r.dot(q))))
            .filter(|&(_, x)| x > 0)
            .collect();
        all.sort_unstable_by_key(|&(s, x)| (Reverse(x), s));
        all.truncate(k);
        all
    }

    #[test]
    fn search_equals_brute_force() {
        let mut s = 99u64;
        let mut next = |m: u64| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) % m
        };
        let mut ix = SparseIndex::with_empty_rows(0);
        for slot in 0..3000usize {
            if slot % 17 == 0 {
                ix.push_row(None);
                continue;
            }
            let nnz = 1 + next(12) as usize;
            let t: Vec<(u32, u16)> = (0..nnz)
                .map(|_| {
                    (
                        next(400) as u32,
                        1 + next(if slot % 5 == 0 { 60000 } else { 30 }) as u16,
                    )
                })
                .collect::<HashMap<_, _>>()
                .into_iter()
                .collect();
            ix.push_row(Some(&sv(&t)));
        }
        for qi in 0..60 {
            let t: Vec<(u32, u16)> = (0..1 + qi % 6)
                .map(|_| (next(400) as u32, 1 + next(500) as u16))
                .collect::<HashMap<_, _>>()
                .into_iter()
                .collect();
            let q = sv(&t);
            for k in [1usize, 3, 10, 100] {
                let ok = |s: usize| s % 3 != 1 || qi % 2 == 0;
                let (got, _) = ix.search(&q, k, ok);
                assert_eq!(got, brute(&ix, &q, k, &ok), "q={qi} k={k}");
            }
        }
        // Ties: identical rows, the smaller slot wins.
        let mut tie = SparseIndex::with_empty_rows(0);
        for _ in 0..300 {
            tie.push_row(Some(&sv(&[(5, 2)])));
        }
        let (got, _) = tie.search(&sv(&[(5, 1)]), 2, |_| true);
        assert_eq!(got, vec![(0, 2), (1, 2)]);
        assert!(tie.search(&sv(&[(5, 1)]), 0, |_| true).0.is_empty());
    }

    /// The forward (row) and term-at-a-time paths score the same slots identically, so every
    /// tie policy cuts them the same way.
    #[test]
    fn forward_and_taat_agree() {
        let mut s = 7u64;
        let mut next = |m: u64| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) % m
        };
        let mut ix = SparseIndex::with_empty_rows(0);
        for slot in 0..2000usize {
            if slot % 13 == 0 {
                ix.push_row(None);
                continue;
            }
            let t: Vec<(u32, u16)> = (0..1 + next(20))
                .map(|_| {
                    (
                        next(300) as u32,
                        1 + next(if slot % 7 == 0 { 65535 } else { 4 }) as u16,
                    )
                })
                .collect::<HashMap<_, _>>()
                .into_iter()
                .collect();
            ix.push_row(Some(&sv(&t)));
        }
        let policies = [
            TiePolicy::Cut,
            TiePolicy::IncludeAll,
            TiePolicy::IncludeUpTo(12),
        ];
        for qi in 0..80 {
            let t: Vec<(u32, u16)> = (0..1 + qi % 9)
                .map(|_| {
                    (
                        next(300) as u32,
                        1 + next(if qi % 4 == 0 { 65535 } else { 3 }) as u16,
                    )
                })
                .collect::<HashMap<_, _>>()
                .into_iter()
                .collect();
            let q = sv(&t);
            let stride = 1 + next(40) as usize;
            let cands: Vec<usize> = (0..ix.n_slots())
                .filter(|s| s % stride == qi % stride)
                .collect();
            let dead = |s: usize| s % 11 == 3;
            let allowed = |s: usize| !dead(s) && cands.binary_search(&s).is_ok();
            let terms: Vec<(u16, &Postings)> = q
                .indices()
                .iter()
                .zip(q.weights())
                .filter_map(|(d, &w)| ix.postings.get(d).map(|p| (w, p)))
                .collect();
            let mut fwd = ix.score_forward(&q, &cands, &allowed);
            let mut taat = ix.score_taat(&terms, Some(&cands), ix.n_slots(), &allowed);
            fwd.sort_unstable();
            taat.sort_unstable();
            assert_eq!(fwd, taat, "q={qi}");
            for k in [1usize, 5, 10] {
                let taat_k = ix.score_taat(&terms, Some(&cands), k, &allowed);
                for &p in &policies {
                    let key = |slot: usize| (slot * 31) % 97;
                    assert_eq!(
                        top_k_with_ties(fwd.clone(), k, key, p),
                        top_k_with_ties(taat_k.clone(), k, key, p),
                        "q={qi} k={k}"
                    );
                    assert_eq!(
                        ix.search_by(&q, k, Some(&cands), allowed, key, p).0,
                        top_k_with_ties(fwd.clone(), k, key, p).0,
                        "q={qi} k={k}"
                    );
                }
            }
        }
        // `search_by` takes the forward path for a few candidates of a common term, scores a
        // candidate sharing no term as absent, and returns nothing for an empty candidate set.
        let mut tied = SparseIndex::with_empty_rows(0);
        for slot in 0..3000usize {
            tied.push_row(Some(&sv(&[(1, 2), (2 + (slot % 5) as u32, 1)])));
        }
        let q = sv(&[(1, 3), (9, 1)]);
        let cands = [4usize, 10, 11, 2999];
        assert!(tied.forward_is_cheaper(&q, &cands, 3000));
        let all = |_: usize| true;
        let (got, st) = tied.search_by(&q, 2, Some(&cands), all, Reverse, TiePolicy::Cut);
        assert_eq!((got, st.ties_beyond_k), (vec![(2999, 6), (11, 6)], 2));
        let (got, _) = tied.search_by(&sv(&[(9, 1)]), 2, Some(&cands), all, |s| s, TiePolicy::Cut);
        assert!(got.is_empty());
        let (got, st) = tied.search_by(&q, 2, Some(&[]), |_| false, |s| s, TiePolicy::IncludeAll);
        assert!(got.is_empty() && st.ties_beyond_k == 0);

        // Filtered TAAT (!forward_is_cheaper) with > 64 ascending scores and ties at kth threshold,
        // plus k=0 fast return on collect_top_k.
        let mut asc = SparseIndex::with_empty_rows(0);
        for slot in 0..160usize {
            let w = if slot >= 150 { 200 } else { (slot + 1) as u16 };
            asc.push_row(Some(&sv(&[(1, w)])));
        }
        let q_taat = sv(&[(1, 1)]);
        let cands_taat: Vec<usize> = (0..160usize).filter(|s| s % 2 == 0).collect();
        assert!(!asc.forward_is_cheaper(&q_taat, &cands_taat, asc.postings[&1].slots.len()));
        assert!(
            asc.score_taat(&[(1, &asc.postings[&1])], Some(&cands_taat), 0, &|_| true)
                .is_empty()
        );
        for p in policies {
            let taat_res = asc.search_by(&q_taat, 3, Some(&cands_taat), |s| s < 158, |s| s, p);
            let fwd_res = top_k_with_ties(
                asc.score_forward(&q_taat, &cands_taat, &|s| s < 158),
                3,
                |s| s,
                p,
            );
            assert_eq!(taat_res.0, fwd_res.0);
            assert_eq!(taat_res.1.ties_beyond_k, fwd_res.1);
        }
    }

    #[test]
    fn default_index_grows_from_no_rows() {
        let mut idx = SparseIndex::default();
        idx.push_row(None);
        idx.push_row(Some(&sv(&[(4, 2)])));
        assert_eq!(idx.n_slots(), 2);
        assert_eq!(
            idx.scores_all(&sv(&[(4, 3), (9, 1)])),
            (SlotScores::U32(vec![0, 6]), 6, 1)
        );
    }

    #[test]
    fn persist_compact_clear() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join(SPARSE_FILE);
        let mut ix = SparseIndex::with_empty_rows(0);
        ix.push_row(Some(&sv(&[(1, 2), (7, 3)])));
        ix.push_row(None);
        ix.push_row(Some(&sv(&[(7, 9)])));
        ix.write(&p).unwrap();
        let back = SparseIndex::read(&p, 3).unwrap();
        assert_eq!(back.row(0), ix.row(0));
        assert_eq!(back.row(1), None);
        assert_eq!(back.row(2), ix.row(2));
        assert!(SparseIndex::read(&p, 4).is_err());
        let c = back.compacted(&[0, 2]);
        assert_eq!((c.n_slots(), c.nnz()), (2, 3));
        assert_eq!(
            c.search(&sv(&[(7, 1)]), 5, |_| true).0,
            vec![(1, 9), (0, 3)]
        );
        let mut e = c.clone();
        e.clear();
        assert_eq!((e.n_slots(), e.nnz()), (0, 0));
        SparseIndex::default().write(&p).unwrap();
        assert_eq!(SparseIndex::read(&p, 0).unwrap().n_slots(), 0);
        let good = fs::read(&p).unwrap();
        for (i, bad) in [
            b"XXXX".to_vec(),
            [&good[..4], &2u32.to_le_bytes()[..], &good[8..]].concat(),
            good[..good.len() - 1].to_vec(),
        ]
        .into_iter()
        .enumerate()
        {
            let q = dir.path().join(format!("bad{i}.bin"));
            fs::write(&q, bad).unwrap();
            assert!(SparseIndex::read(&q, 0).is_err());
        }
        // Non-canonical row and non-monotone offsets.
        let mut ix2 = SparseIndex::with_empty_rows(0);
        ix2.push_row(Some(&sv(&[(1, 2), (7, 3)])));
        ix2.write(&p).unwrap();
        let mut raw = fs::read(&p).unwrap();
        let dims0 = 24 + 2 * 8;
        raw[dims0..dims0 + 4].copy_from_slice(&9u32.to_le_bytes());
        fs::write(&p, &raw).unwrap();
        assert!(SparseIndex::read(&p, 1).is_err());
        raw[24 + 8..24 + 16].copy_from_slice(&1u64.to_le_bytes());
        fs::write(&p, &raw).unwrap();
        assert!(SparseIndex::read(&p, 1).is_err());
    }
}
