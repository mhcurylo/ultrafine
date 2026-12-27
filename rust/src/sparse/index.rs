//! Per-slot sparse rows, posting lists and exact sparse search.

use roaring::RoaringBitmap;
use std::collections::HashMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::disk::checksum::{BlockCrcWriter, FileChecksums};
use crate::error::{Result, UltrafineError};
#[cfg(feature = "__internals")]
use crate::types::TiePolicy;

use super::topk::collect_top_k;
#[cfg(feature = "__internals")]
use super::topk::top_k_with_ties;
use super::vector::SparseVector;

const MAGIC: &[u8; 4] = b"UFS1";
const VERSION: u32 = 1;

/// One term's postings: slots ascending.
#[derive(Debug, Clone, Default)]
pub(super) struct Postings {
    pub(super) slots: Vec<u32>,
    pub(super) weights: Vec<u16>,
    /// An upper bound on `weights` (exact until a compaction drops rows).
    pub(super) max_w: u16,
}

impl Postings {
    fn push(&mut self, slot: u32, w: u16) {
        self.max_w = self.max_w.max(w);
        self.slots.push(slot);
        self.weights.push(w);
    }

    /// Postings with slot in `lo..=hi` (slots are strictly ascending).
    #[inline]
    pub(super) fn range(&self, lo: u32, hi: u32) -> (&[u32], &[u16]) {
        let a = self.slots.partition_point(|&s| s < lo);
        let b = a + self.slots[a..].partition_point(|&s| s <= hi);
        (&self.slots[a..b], &self.weights[a..b])
    }
}

/// Sorted candidate slots for a single sparse layer, either a borrowed slice or a roaring range
/// rebased by `base`.
#[derive(Clone, Copy)]
pub(super) enum SparseCands<'a> {
    #[cfg(any(test, feature = "__internals"))]
    Slice(&'a [usize]),
    Bitmap {
        bitmap: &'a RoaringBitmap,
        base: u32,
        end: u32,
    },
}

impl SparseCands<'_> {
    #[inline]
    pub(super) fn bounds(self) -> Option<(usize, usize)> {
        match self {
            #[cfg(any(test, feature = "__internals"))]
            Self::Slice(s) => Some((*s.first()?, *s.last()?)),
            Self::Bitmap { bitmap, base, end } => {
                let mut it = bitmap.range(base..end);
                let first = it.next()?;
                let last = it.next_back().unwrap_or(first);
                Some(((first - base) as usize, (last - base) as usize))
            }
        }
    }

    #[inline]
    pub(super) fn for_each(self, mut f: impl FnMut(usize)) {
        match self {
            #[cfg(any(test, feature = "__internals"))]
            Self::Slice(s) => {
                for &x in s {
                    f(x);
                }
            }
            Self::Bitmap { bitmap, base, end } => {
                for s in bitmap.range(base..end) {
                    f((s - base) as usize);
                }
            }
        }
    }
}

/// Per-slot sparse scores, in the narrowest accumulator that holds every score.
#[cfg(any(test, feature = "__internals"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotScores {
    U32(Vec<u32>),
    U64(Vec<u64>),
}

#[cfg(any(test, feature = "__internals"))]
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
#[non_exhaustive]
pub struct SparseSearchStats {
    /// Postings read while scoring.
    pub postings_scored: usize,
    /// Records scoring exactly the `k`-th returned score that were not returned.
    pub ties_beyond_k: usize,
}

/// Per-slot sparse rows plus the derived posting lists.
#[derive(Debug, Clone, Default)]
pub struct SparseIndex {
    pub(super) n_slots: usize,
    /// CSR row offsets of slots `0..row_off.len()`; every later offset is `nnz` (empty rows),
    /// so a store without sparse rows keeps none.
    row_off: Vec<u64>,
    dims: Vec<u32>,
    weights: Vec<u16>,
    pub(super) postings: HashMap<u32, Postings>,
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
    pub(super) fn push_row_at(&mut self, slot: usize, row: Option<&SparseVector>) {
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

    /// Rebuild keeping `live_slots` (distinct old slots, any order), renumbered `0..`.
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
        let (scored, postings) = self.scored(query, k, candidates.map(SparseCands::Slice), allowed);
        let (out, ties_beyond_k) = top_k_with_ties(scored, k, tie_key, policy);
        stats.postings_scored = postings;
        stats.ties_beyond_k = ties_beyond_k;
        (out, stats)
    }

    /// `(score, slot)` covering the top-`k` (`k > 0`) of [`Self::search_by`] and the `k`-th
    /// score's tie class, and the postings read.
    pub(super) fn scored(
        &self,
        query: &SparseVector,
        k: usize,
        candidates: Option<SparseCands<'_>>,
        allowed: impl Fn(usize) -> bool,
    ) -> (Vec<(u64, usize)>, usize) {
        let terms: Vec<(u16, &Postings)> = query
            .indices
            .iter()
            .zip(&query.weights)
            .filter_map(|(d, &q)| self.postings.get(d).map(|p| (q, p)))
            .collect();
        if terms.is_empty() {
            return (Vec::new(), 0);
        }
        match candidates {
            Some(cands) => {
                let Some((lo, hi)) = cands.bounds() else {
                    return (Vec::new(), 0);
                };
                let postings: usize = terms
                    .iter()
                    .map(|(_, p)| p.range(lo as u32, hi as u32).0.len())
                    .sum();
                if self.forward_is_cheaper_cands(query, cands, postings) {
                    let mut rows = 0usize;
                    cands.for_each(|s| rows += self.row_nnz(s));
                    (self.score_forward_cands(query, cands, &allowed), rows)
                } else {
                    (
                        self.score_taat_cands(&terms, Some((cands, lo, hi)), k, &allowed),
                        postings,
                    )
                }
            }
            None => {
                let postings: usize = terms.iter().map(|(_, p)| p.slots.len()).sum();
                (self.score_taat_cands(&terms, None, k, &allowed), postings)
            }
        }
    }

    /// The exact score `Σ q_j·w_j` of every slot (`0` without a shared term), its maximum, and
    /// the postings read. Scores are `u32` when `Σ q_j·max_w_j` fits, else `u64`.
    #[cfg(any(test, feature = "__internals"))]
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

    #[cfg(test)]
    pub(super) fn forward_is_cheaper(
        &self,
        query: &SparseVector,
        cands: &[usize],
        postings: usize,
    ) -> bool {
        self.forward_is_cheaper_cands(query, SparseCands::Slice(cands), postings)
    }

    /// Forward scoring probes a small L1-resident query table (or binary-searches the row for
    /// very short queries), so each candidate costs `O(min(row_nnz, 4 * query_nnz))` steps. A step
    /// costs about 5 to 20 TAAT accumulator adds on x86-64 and Arm servers, and is charged as 8.
    fn forward_is_cheaper_cands(
        &self,
        query: &SparseVector,
        cands: SparseCands<'_>,
        postings: usize,
    ) -> bool {
        let cap = query.nnz().saturating_mul(4);
        let mut work = 0usize;
        cands.for_each(|s| work += self.row_nnz(s).min(cap));
        8 * work < postings
    }

    /// `(score, slot)` of every allowed candidate with a positive score, from its stored row.
    #[cfg(test)]
    pub(super) fn score_forward(
        &self,
        query: &SparseVector,
        cands: &[usize],
        allowed: &impl Fn(usize) -> bool,
    ) -> Vec<(u64, usize)> {
        self.score_forward_cands(query, SparseCands::Slice(cands), allowed)
    }

    fn score_forward_cands(
        &self,
        query: &SparseVector,
        cands: SparseCands<'_>,
        allowed: &impl Fn(usize) -> bool,
    ) -> Vec<(u64, usize)> {
        if query.nnz() == 0 {
            return Vec::new();
        }
        let table = QueryTable::new(&query.indices, &query.weights);
        let mut out = Vec::new();
        cands.for_each(|s| {
            if allowed(s) {
                let (d, w) = self.row_parts(s);
                let sc = table.dot_row(&query.indices, &query.weights, d, w);
                if sc > 0 {
                    out.push((sc, s));
                }
            }
        });
        out
    }

    /// `(score, slot)` of allowed positive-scoring candidates covering top-`k` and ties,
    /// term-at-a-time.
    #[cfg(test)]
    pub(super) fn score_taat(
        &self,
        terms: &[(u16, &Postings)],
        candidates: Option<&[usize]>,
        k: usize,
        allowed: &impl Fn(usize) -> bool,
    ) -> Vec<(u64, usize)> {
        let cands = match candidates {
            Some(c) => {
                let Some((lo, hi)) = SparseCands::Slice(c).bounds() else {
                    return Vec::new();
                };
                Some((SparseCands::Slice(c), lo, hi))
            }
            None => None,
        };
        self.score_taat_cands(terms, cands, k, allowed)
    }

    fn score_taat_cands(
        &self,
        terms: &[(u16, &Postings)],
        candidates: Option<(SparseCands<'_>, usize, usize)>,
        k: usize,
        allowed: &impl Fn(usize) -> bool,
    ) -> Vec<(u64, usize)> {
        if k == 0 || terms.is_empty() {
            return Vec::new();
        }
        let (cands, lo, hi, span) = match candidates {
            Some((c, lo, hi)) => (Some(c), lo, hi, hi - lo + 1),
            None => (None, 0, self.n_slots().saturating_sub(1), self.n_slots()),
        };
        let max_score: u64 = terms
            .iter()
            .map(|&(q, p)| u64::from(q) * u64::from(p.max_w))
            .sum();
        if u32::try_from(max_score).is_ok() {
            let mut acc = vec![0u32; span];
            for &(q, p) in terms {
                let q = u32::from(q);
                let (slots, weights) = if cands.is_some() {
                    p.range(lo as u32, hi as u32)
                } else {
                    (p.slots.as_slice(), p.weights.as_slice())
                };
                for (&s, &w) in slots.iter().zip(weights) {
                    acc[s as usize - lo] += q * u32::from(w);
                }
            }
            collect_top_k(&acc, lo, cands, k, allowed)
        } else {
            let mut acc = vec![0u64; span];
            for &(q, p) in terms {
                let q = u64::from(q);
                let (slots, weights) = if cands.is_some() {
                    p.range(lo as u32, hi as u32)
                } else {
                    (p.slots.as_slice(), p.weights.as_slice())
                };
                for (&s, &w) in slots.iter().zip(weights) {
                    acc[s as usize - lo] += q * u64::from(w);
                }
            }
            collect_top_k(&acc, lo, cands, k, allowed)
        }
    }

    /// Persist the rows (`UFS1`) and return per-block CRC32s of the written file.
    pub(crate) fn write_hashed(&self, path: &Path) -> Result<FileChecksums> {
        let tmp = path.with_extension("bin.tmp");
        let crcs = {
            let mut w = BufWriter::new(BlockCrcWriter::new(
                fs::File::create(&tmp)?,
                super::SPARSE_FILE,
            ));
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
            let (file, crcs) = w.into_inner().map_err(|e| e.into_error())?.finish();
            crate::disk::durable::sync_all(&file)?;
            crcs
        };
        fs::rename(tmp, path)?;
        Ok(crcs)
    }

    /// Persist the rows (`UFS1`): magic, version, `n_slots`, `nnz` (u64 LE), the `n_slots + 1`
    /// row offsets (u64), the term ids (u32) and weights (u16).
    #[cfg(any(test, feature = "__internals"))]
    pub fn write(&self, path: &Path) -> Result<()> {
        self.write_hashed(path).map(drop)
    }

    /// Decode and validate the bytes of `sparse.bin`; it must describe exactly `n_slots` rows.
    pub fn decode(bytes: &[u8], n_slots: usize) -> Result<Self> {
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

/// Open-addressed query weight table (`vals[i] == 0` marks empty; canonical sparse weights are
/// strictly positive).
pub(super) struct QueryTable {
    keys: Vec<u32>,
    vals: Vec<u16>,
    mask: usize,
    min_dim: u32,
    max_dim: u32,
}

impl QueryTable {
    pub(super) fn new(indices: &[u32], weights: &[u16]) -> Self {
        // At most 1/8 full: most document terms are not in the query, and an empty first entry
        // ends their lookup without a mispredicted branch.
        let cap = (indices.len() * 8).next_power_of_two();
        let mut table = Self {
            keys: vec![0u32; cap],
            vals: vec![0u16; cap],
            mask: cap - 1,
            min_dim: indices[0],
            max_dim: indices[indices.len() - 1],
        };
        for (&d, &w) in indices.iter().zip(weights) {
            let mut i = table.home(d);
            while table.vals[i] != 0 {
                i = (i + 1) & table.mask;
            }
            table.keys[i] = d;
            table.vals[i] = w;
        }
        table
    }

    /// The position at which the probes for `dim` start: MurmurHash3's `fmix32`, a bijection.
    /// One multiplication is not enough. Its low bits collide for dims that are multiples of a
    /// power of two, and its high bits for some other strides (10,946 with the golden ratio).
    #[inline(always)]
    fn home(&self, dim: u32) -> usize {
        let mut h = dim;
        h ^= h >> 16;
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 13;
        h = h.wrapping_mul(0xc2b2_ae35);
        h ^= h >> 16;
        h as usize & self.mask
    }

    #[inline]
    fn get(&self, dim: u32) -> u16 {
        let mut i = self.home(dim);
        loop {
            let w = self.vals[i];
            if w == 0 || self.keys[i] == dim {
                return w;
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Exact dot product against canonical row `(di, dw)`: O(1) range reject, binary search for
    /// short queries against long rows, otherwise O(row_nnz) table probes.
    #[inline]
    pub(super) fn dot_row(
        &self,
        q_indices: &[u32],
        q_weights: &[u16],
        di: &[u32],
        dw: &[u16],
    ) -> u64 {
        if di.is_empty() || di[di.len() - 1] < self.min_dim || di[0] > self.max_dim {
            return 0;
        }
        let mut acc = 0u64;
        if q_indices.len() * 4 < di.len() {
            let mut lo = 0usize;
            for (&qd, &qw) in q_indices.iter().zip(q_weights) {
                lo += di[lo..].partition_point(|&x| x < qd);
                if lo == di.len() {
                    break;
                }
                if di[lo] == qd {
                    acc += u64::from(qw) * u64::from(dw[lo]);
                    lo += 1;
                }
            }
        } else {
            for (&d, &w) in di.iter().zip(dw) {
                let qw = self.get(d);
                if qw != 0 {
                    acc += u64::from(qw) * u64::from(w);
                }
            }
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Terms at regular distances stay near their home position: building the table and looking a
    /// term up read a few entries, not a share of the query.
    #[test]
    fn evenly_spaced_terms_do_not_cluster() {
        // Fibonacci numbers are the worst strides of a golden-ratio multiplier.
        let fibonacci = [987, 5473, 10_946, 17_711, 28_657, 196_418];
        let strides = (0..32)
            .map(|b| 1u32 << b)
            .chain(fibonacci)
            .chain([3, 1000, 65_535, 65_537]);
        for step in strides {
            for n in [64u32, 512, 4096] {
                let dims: Vec<u32> = (0..n).map_while(|i| i.checked_mul(step)).collect();
                let table = QueryTable::new(&dims, &vec![1; dims.len()]);
                let walked: usize = (0..table.keys.len())
                    .filter(|&i| table.vals[i] != 0)
                    .map(|i| i.wrapping_sub(table.home(table.keys[i])) & table.mask)
                    .sum();
                assert!(
                    walked <= 4 * dims.len(),
                    "{} terms {step} apart: {walked} extra probes",
                    dims.len()
                );
            }
        }
    }
}
