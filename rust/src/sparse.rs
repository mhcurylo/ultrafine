//! Roadmap 12: exact sparse vectors (SPLADE / BGE-M3 / BM25 weights) with block-max pruning.
//!
//! A record may carry a [`SparseVector`] of `(u32 dim, u16 weight)` terms. Weights are integers:
//! either the caller's own, or floats quantized once at ingest with the collection's persisted
//! scale ([`quantize_weights`]; one scale per collection, since per-doc scales would make dot
//! products incomparable). Scores `Σ q_j·w_j` are exact `u64` integers.
//!
//! Storage: the per-slot rows are the integer truth (CSR, persisted as `sparse.bin` in each
//! generation). Column-oriented posting lists `dim → [(slot, w)]` are derived from them in RAM,
//! appended in slot order exactly like the dense index (so the WAL tail needs no separate
//! delta), cut into fixed [`WINDOW`]-slot blocks with a per-block `max_w`, and rebuilt at load
//! and `compact()`. Tombstones, TTL and filters are applied at query time.
//!
//! Query: block-max, block-at-a-time. Every window touched by a query term gets the integer
//! bound `Σ_j q_j·max_w[window, j]`; windows are scored exactly in descending-bound order and the
//! scan stops at the first window whose bound is strictly below the current k-th score. That
//! is sound because `w_dj ≤ max_w[window, j]` for every doc of the window (Lean
//! `block_bound_sound` (`Guard/Sparse.lean`)), and ties on the k-th score are still examined, so the
//! result (score desc, slot asc) equals brute force exactly.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::engine::TiePolicy;
use crate::error::{Result, UltrafineError};

/// Slots per posting block (one bound per window and term).
pub const WINDOW: usize = 128;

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

/// One term's postings: slots ascending, with a block table per touched window.
#[derive(Debug, Clone, Default)]
struct Postings {
    slots: Vec<u32>,
    weights: Vec<u16>,
    /// `(window, start, max_w)`: postings `start .. next start` lie in `window`.
    blocks: Vec<(u32, u32, u16)>,
}

impl Postings {
    fn push(&mut self, slot: u32, w: u16) {
        let window = slot / WINDOW as u32;
        match self.blocks.last_mut() {
            Some(b) if b.0 == window => b.2 = b.2.max(w),
            _ => self.blocks.push((window, self.slots.len() as u32, w)),
        }
        self.slots.push(slot);
        self.weights.push(w);
    }

    fn block_range(&self, b: usize) -> std::ops::Range<usize> {
        let start = self.blocks[b].1 as usize;
        let end = self
            .blocks
            .get(b + 1)
            .map_or(self.slots.len(), |n| n.1 as usize);
        start..end
    }
}

/// Counters of one sparse query (how much the block bounds pruned).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparseSearchStats {
    /// Windows holding at least one posting of a query term.
    pub windows_touched: usize,
    /// Windows scored exactly (the rest were pruned by their bound).
    pub windows_scored: usize,
    /// Postings read while scoring.
    pub postings_scored: usize,
    /// Records scoring exactly the `k`-th returned score that were not returned.
    pub ties_beyond_k: usize,
}

/// Per-slot sparse rows plus the derived posting lists.
#[derive(Debug, Clone, Default)]
pub struct SparseIndex {
    /// CSR row offsets (`n_slots + 1` entries).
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
            row_off: vec![0; n_slots + 1],
            ..Self::default()
        }
    }

    #[must_use]
    pub fn n_slots(&self) -> usize {
        self.row_off.len().saturating_sub(1)
    }

    /// Total stored terms over all slots (dead ones included until `compact`).
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.dims.len()
    }

    /// Append the row of the next slot (`n_slots()`); `None` is an empty row.
    pub fn push_row(&mut self, row: Option<&SparseVector>) {
        if self.row_off.is_empty() {
            self.row_off.push(0);
        }
        let slot = self.n_slots() as u32;
        if let Some(v) = row {
            for (&d, &w) in v.indices.iter().zip(&v.weights) {
                self.postings.entry(d).or_default().push(slot, w);
            }
            self.dims.extend_from_slice(&v.indices);
            self.weights.extend_from_slice(&v.weights);
        }
        self.row_off.push(self.dims.len() as u64);
    }

    /// Stored terms of `slot`.
    #[must_use]
    pub fn row_nnz(&self, slot: usize) -> usize {
        (self.row_off[slot + 1] - self.row_off[slot]) as usize
    }

    /// The row of `slot` as borrowed `(dims, weights)` slices.
    #[must_use]
    pub fn row_parts(&self, slot: usize) -> (&[u32], &[u16]) {
        let (s, e) = (self.row_off[slot] as usize, self.row_off[slot + 1] as usize);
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
    pub fn compacted(&self, live_slots: &[usize]) -> Self {
        let mut out = Self::with_empty_rows(0);
        for &s in live_slots {
            out.push_row(self.row(s).as_ref());
        }
        out
    }

    pub fn clear(&mut self) {
        *self = Self::with_empty_rows(0);
    }

    /// Exact top-`k` `(slot, score)` with `score > 0`, best first (score desc, slot asc), over
    /// the slots `allowed` accepts. Equal to brute force over the allowed rows.
    pub fn search(
        &self,
        query: &SparseVector,
        k: usize,
        allowed: impl Fn(usize) -> bool,
    ) -> (Vec<(usize, u64)>, SparseSearchStats) {
        self.search_by(query, k, allowed, |slot| slot, TiePolicy::Cut)
    }

    /// [`Self::search`] with equal scores ranked by `tie_key(slot)` ascending instead of the slot
    /// (the store passes the record id). Window stopping is strict, so a window
    /// bounded *at* the `k`-th score is still scored whatever the keys (`window_prune_sound`).
    ///
    /// `policy` decides what happens to the rest of the `k`-th score's tie class; the
    /// count left out is `stats.ties_beyond_k`.
    pub fn search_by<K: Ord>(
        &self,
        query: &SparseVector,
        k: usize,
        allowed: impl Fn(usize) -> bool,
        tie_key: impl Fn(usize) -> K,
        policy: TiePolicy,
    ) -> (Vec<(usize, u64)>, SparseSearchStats) {
        let mut stats = SparseSearchStats::default();
        if k == 0 {
            return (Vec::new(), stats);
        }
        let terms: Vec<(u64, &Postings)> = query
            .indices
            .iter()
            .zip(&query.weights)
            .filter_map(|(d, &q)| self.postings.get(d).map(|p| (u64::from(q), p)))
            .collect();
        // Window bounds `Σ_j q_j·max_w[window, j]`, accumulated per window (no global sort).
        let mut ub = vec![0u64; self.n_slots().div_ceil(WINDOW)];
        let mut touched_windows: Vec<u32> = Vec::new();
        for &(q, p) in &terms {
            for blk in &p.blocks {
                let w = blk.0 as usize;
                if ub[w] == 0 {
                    touched_windows.push(blk.0);
                }
                ub[w] += q * u64::from(blk.2);
            }
        }
        stats.windows_touched = touched_windows.len();
        // Max-heap by (bound, Reverse(window)): O(W) to build, `log W` per window popped, so
        // windows the k-th score prunes are never ordered.
        let mut order: BinaryHeap<(u64, Reverse<u32>)> = touched_windows
            .into_iter()
            .map(|w| (ub[w as usize], Reverse(w)))
            .collect();

        // Min-heap of the current top-k by (score, Reverse(key)): the root is the worst kept
        // (lowest score, then largest key), i.e. the k-th under (score desc, key asc). The slot
        // rides along last; keys are unique per slot, so it never decides an order.
        let mut heap: BinaryHeap<Reverse<(u64, Reverse<K>, usize)>> = BinaryHeap::with_capacity(k);
        // The scored candidates outside the heap whose score equals the root's (`kth`).
        // Under `Cut` only their count is needed, so no tie key is built for them.
        let keep_tied = policy != TiePolicy::Cut;
        let mut tied: Vec<(u64, Reverse<K>, usize)> = Vec::new();
        let mut tied_count = 0usize;
        let mut acc = [0u64; WINDOW];
        while let Some((bound, Reverse(w))) = order.pop() {
            // Strict: a window bounded *at* the k-th score may still hold an equal score with
            // a smaller key. Every window left in `order` is bounded by `bound` too.
            if heap.len() == k && bound < heap.peek().expect("k > 0").0 .0 {
                break;
            }
            stats.windows_scored += 1;
            let base = w as usize * WINDOW;
            let mut touched = [false; WINDOW];
            for &(q, p) in &terms {
                let b = p.blocks.partition_point(|blk| blk.0 < w);
                if b == p.blocks.len() || p.blocks[b].0 != w {
                    continue;
                }
                let r = p.block_range(b);
                stats.postings_scored += r.len();
                for (&s, &dw) in p.slots[r.clone()].iter().zip(&p.weights[r]) {
                    let l = s as usize - base;
                    acc[l] += q * u64::from(dw);
                    touched[l] = true;
                }
            }
            for l in 0..WINDOW {
                if !touched[l] {
                    continue;
                }
                let (slot, score) = (base + l, acc[l]);
                acc[l] = 0;
                if !allowed(slot) {
                    continue;
                }
                if heap.len() < k {
                    heap.push(Reverse((score, Reverse(tie_key(slot)), slot)));
                } else {
                    // Score first: the tie key is built only when the score could enter.
                    let kth = heap.peek().expect("k > 0").0 .0;
                    if score < kth {
                        continue;
                    }
                    let key = (score, Reverse(tie_key(slot)), slot);
                    if key > heap.peek().expect("k > 0").0 {
                        let Reverse(old_root) = heap.pop().expect("k > 0");
                        heap.push(Reverse(key));
                        // An eviction can keep `kth` (an equal score with a smaller key): the
                        // evicted root then joins the tie class outside the heap. If `kth`
                        // rose, every tied candidate (at the old `kth`) drops out.
                        if heap.peek().expect("k > 0").0 .0 > kth {
                            tied.clear();
                            tied_count = 0;
                        } else {
                            tied_count += 1;
                            if keep_tied {
                                tied.push(old_root);
                            }
                        }
                    } else {
                        // `score == kth` with a larger key: tied, outside the heap.
                        tied_count += 1;
                        if keep_tied {
                            tied.push(key);
                        }
                    }
                }
            }
        }
        let mut out: Vec<(u64, Reverse<K>, usize)> = heap.into_iter().map(|Reverse(e)| e).collect();
        out.sort_unstable_by(|a, b| b.cmp(a));
        let take = match policy {
            TiePolicy::Cut => 0,
            TiePolicy::IncludeAll => tied_count,
            TiePolicy::IncludeUpTo(cap) => tied_count.min(cap.saturating_sub(k)),
        };
        if take > 0 {
            tied.sort_unstable_by(|a, b| b.cmp(a));
            out.extend(tied.into_iter().take(take));
        }
        stats.ties_beyond_k = tied_count - take;
        (
            out.into_iter().map(|(s, _, slot)| (slot, s)).collect(),
            stats,
        )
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
            let row_off = if self.row_off.is_empty() {
                &[0u64][..]
            } else {
                &self.row_off[..]
            };
            for &o in row_off {
                w.write_all(&o.to_le_bytes())?;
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
    fn heap_case(rows: &[(u16, &str)], k: usize, policy: TiePolicy) -> (Vec<String>, usize) {
        let mut ix = SparseIndex::with_empty_rows(0);
        for &(w, _) in rows {
            ix.push_row(Some(&sv(&[(0, w)])));
        }
        let (got, st) = ix.search_by(&sv(&[(0, 1)]), k, |_| true, |slot| rows[slot].1, policy);
        (
            got.iter()
                .map(|&(slot, _)| rows[slot].1.to_string())
                .collect(),
            st.ties_beyond_k,
        )
    }

    /// Heap cases: an eviction that keeps `kth` moves the old root to the tie
    /// store; one that raises `kth` clears it.
    #[test]
    fn tie_store_follows_evictions() {
        let all = TiePolicy::IncludeAll;
        // (10, "a") evicts (10, "d"): kth stays 10, so "d" is a tie beyond k.
        let rows = [(10, "c"), (10, "d"), (10, "a")];
        assert_eq!(
            heap_case(&rows, 2, TiePolicy::Cut),
            (vec!["a".into(), "c".into()], 1)
        );
        assert_eq!(heap_case(&rows, 2, all).0, ["a", "c", "d"]);
        // (20, "x") evicts (10, "c") while (10, "a") stays root: "c" is still tied with kth.
        let rows = [(10, "a"), (10, "c"), (20, "x")];
        assert_eq!(
            heap_case(&rows, 2, TiePolicy::Cut),
            (vec!["x".into(), "a".into()], 1)
        );
        assert_eq!(heap_case(&rows, 2, all).0, ["x", "a", "c"]);
        assert_eq!(
            heap_case(&rows, 2, TiePolicy::IncludeUpTo(3)),
            (vec!["x".into(), "a".into(), "c".into()], 0)
        );
        // kth rises from 10 to 20: the tied (10, "b") and the evicted (10, "a") both drop out.
        let rows = [(10, "a"), (10, "b"), (20, "x")];
        assert_eq!(heap_case(&rows, 1, all), (vec!["x".into()], 0));
        // A late equal score with a larger key goes straight to the tie store.
        let rows = [(20, "x"), (10, "a"), (10, "z"), (10, "m")];
        assert_eq!(
            heap_case(&rows, 2, TiePolicy::Cut),
            (vec!["x".into(), "a".into()], 2)
        );
        assert_eq!(
            heap_case(&rows, 2, TiePolicy::IncludeUpTo(3)),
            (vec!["x".into(), "a".into(), "m".into()], 1)
        );
        assert_eq!(heap_case(&rows, 2, all).0, ["x", "a", "m", "z"]);
        // Fewer than k candidates: no k-th score, no ties.
        assert_eq!(heap_case(&rows, 9, TiePolicy::Cut).1, 0);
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
    fn search_equals_brute_force_and_prunes() {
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
        let mut pruned_any = false;
        for qi in 0..60 {
            let t: Vec<(u32, u16)> = (0..1 + qi % 6)
                .map(|_| (next(400) as u32, 1 + next(500) as u16))
                .collect::<HashMap<_, _>>()
                .into_iter()
                .collect();
            let q = sv(&t);
            for k in [1usize, 3, 10, 100] {
                let ok = |s: usize| s % 3 != 1 || qi % 2 == 0;
                let (got, st) = ix.search(&q, k, ok);
                assert_eq!(got, brute(&ix, &q, k, &ok), "q={qi} k={k}");
                pruned_any |= st.windows_scored < st.windows_touched;
            }
        }
        assert!(pruned_any, "block bounds never pruned");
        // Ties: identical rows, the smaller slot wins.
        let mut tie = SparseIndex::with_empty_rows(0);
        for _ in 0..300 {
            tie.push_row(Some(&sv(&[(5, 2)])));
        }
        let (got, _) = tie.search(&sv(&[(5, 1)]), 2, |_| true);
        assert_eq!(got, vec![(0, 2), (1, 2)]);
        assert!(tie.search(&sv(&[(5, 1)]), 0, |_| true).0.is_empty());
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
