//! Store vectors: a Main part (the generation's index, `mmap` or in-memory) plus in-memory
//! Delta parts holding rows appended since Main was built. Slots are global: part `i` holds
//! slots `bases[i]..bases[i] + len_i`, parts in slot order. A search scans every part as one
//! segmented scan into one shared top-`k`.
//!
//! Parts are `Arc`s: a clone of `Vectors` shares every part. A write appends in place to the
//! last Delta part while no clone shares it and it stays within `PART_MAX` rows, so each row is
//! quantized once. A write onto a shared tail starts a part instead, and parts below `PART_MAX`
//! merge like a binary counter (a part absorbs the next when it is at most twice its size): a
//! row is then copied `O(log PART_MAX)` times and `O(log PART_MAX)` parts stay below
//! `PART_MAX`. Full parts are never copied again; [`Vectors::fold`] (compaction, checkpoint)
//! rewrites every part into one Main.

use std::ops::Range;
use std::sync::Arc;

use super::inner::doc_rec;
use crate::engine::{
    DocRec, MapSpec, ScanMask, SearchResult, Segment, TieOrder, VerifiedIndex, search_segments,
    search_segments_batch,
};
use crate::error::Result;
use crate::threads::Threads;

/// Rows at which a Delta part stops growing and merging.
const PART_MAX: usize = 65_536;

/// One part: its index and the integer Dot / L2 records of its rows.
#[derive(Clone)]
pub(super) struct VectorPart {
    pub(super) index: VerifiedIndex,
    pub(super) recs: Vec<DocRec>,
}

impl VectorPart {
    fn new(index: VerifiedIndex, norms: &[u64]) -> Result<Self> {
        let recs = norms
            .iter()
            .enumerate()
            .map(|(d, &n)| doc_rec(n, index.u_sq(d), index.dim()))
            .collect::<Result<_>>()?;
        Ok(Self { index, recs })
    }

    pub(super) fn len(&self) -> usize {
        self.index.len()
    }

    /// Append padded rows with their norms.
    fn push(&mut self, padded: &[i16], norms: &[u64], threads: Threads) -> Result<()> {
        let start = self.index.push_i16_batch(padded, threads);
        for (i, &n) in norms.iter().enumerate() {
            let rec = doc_rec(n, self.index.u_sq(start + i), self.index.dim())?;
            self.recs.push(rec);
        }
        Ok(())
    }

    /// Every padded exact row, in order.
    fn padded_rows(&self) -> Vec<i16> {
        let pd = self.index.padded_dim();
        let mut out = Vec::with_capacity(self.len() * pd);
        let mut scratch = vec![0i16; pd];
        for d in 0..self.len() {
            out.extend_from_slice(self.index.exact_doc_slice(d, &mut scratch));
        }
        out
    }

    fn norms(&self) -> Vec<u64> {
        self.recs.iter().map(|r| r.norm_q20).collect()
    }
}

#[derive(Clone)]
pub(super) struct Vectors {
    parts: Vec<Arc<VectorPart>>,
    bases: Vec<usize>,
    len: usize,
}

impl Vectors {
    /// `main` with the norms of its rows; no Delta.
    pub(super) fn new(main: VerifiedIndex, norms: &[u64]) -> Result<Self> {
        let len = main.len();
        Ok(Self {
            parts: vec![Arc::new(VectorPart::new(main, norms)?)],
            bases: vec![0],
            len,
        })
    }

    /// `main` followed by `parts` (each with the norms of its rows), all of one dimension.
    pub(super) fn from_parts(
        main: VerifiedIndex,
        main_norms: &[u64],
        parts: Vec<(VerifiedIndex, &[u64])>,
    ) -> Result<Self> {
        let mut v = Self::new(main, main_norms)?;
        for (index, norms) in parts {
            if index.padded_dim() != v.padded_dim() || index.dim() != v.dim() {
                return Err(crate::error::UltrafineError::CorruptIndex(format!(
                    "delta chunk dim {} != main dim {}",
                    index.dim(),
                    v.dim()
                )));
            }
            let n = index.len();
            if n == 0 {
                continue;
            }
            v.bases.push(v.len);
            v.parts.push(Arc::new(VectorPart::new(index, norms)?));
            v.len += n;
        }
        Ok(v)
    }

    /// One index holding the rows of `slots` (within `len`), copied.
    pub(super) fn range_index(
        &self,
        slots: Range<usize>,
        threads: Threads,
    ) -> Result<VerifiedIndex> {
        const BATCH: usize = 4096;
        let pd = self.padded_dim();
        let mut out = VerifiedIndex::empty(self.dim())?;
        let mut buf = Vec::with_capacity(BATCH.min(slots.len()) * pd);
        let mut scratch = vec![0i16; pd];
        for slot in slots {
            buf.extend_from_slice(self.exact_row(slot, &mut scratch));
            if buf.len() == BATCH * pd {
                out.push_i16_batch(&buf, threads);
                buf.clear();
            }
        }
        if !buf.is_empty() {
            out.push_i16_batch(&buf, threads);
        }
        Ok(out)
    }

    /// `index` (rows `0..slots` of this store) as a part, with the records of those slots.
    pub(super) fn part_of(&self, index: VerifiedIndex, slots: usize) -> Result<VectorPart> {
        if index.len() != slots || slots > self.len {
            return Err(crate::error::UltrafineError::CorruptIndex(format!(
                "folded index has {} rows, expected {slots}",
                index.len()
            )));
        }
        Ok(VectorPart {
            index,
            recs: (0..slots).map(|s| self.rec(s)).collect(),
        })
    }

    /// Replace the rows `0..main.len()` with `main`: parts below it are dropped and the rows
    /// past it of a part it cuts are copied into a part of their own.
    pub(super) fn rebase(&mut self, main: VectorPart, threads: Threads) -> Result<()> {
        let cut = main.len();
        let mut parts = vec![Arc::new(main)];
        let mut bases = vec![0];
        for (p, &b) in self.parts.iter().zip(&self.bases) {
            let end = b + p.len();
            if b >= cut {
                parts.push(Arc::clone(p));
                bases.push(b);
            } else if end > cut {
                parts.push(Arc::new(VectorPart {
                    index: self.range_index(cut..end, threads)?,
                    recs: p.recs[cut - b..].to_vec(),
                }));
                bases.push(cut);
            }
        }
        self.parts = parts;
        self.bases = bases;
        Ok(())
    }

    #[must_use]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub(super) fn dim(&self) -> usize {
        self.main().dim()
    }

    #[must_use]
    pub(super) fn padded_dim(&self) -> usize {
        self.main().padded_dim()
    }

    #[must_use]
    pub(super) fn main(&self) -> &VerifiedIndex {
        &self.parts[0].index
    }

    #[must_use]
    pub(super) fn is_mmap_backed(&self) -> bool {
        self.main().is_mmap_backed()
    }

    #[must_use]
    pub(super) fn quantized_ram_bytes(&self) -> usize {
        self.parts
            .iter()
            .map(|p| p.index.quantized_ram_bytes())
            .sum()
    }

    #[must_use]
    pub(super) fn exact_store_bytes(&self) -> usize {
        self.parts.iter().map(|p| p.index.exact_store_bytes()).sum()
    }

    /// `(part, local doc)` of a slot below `len`.
    fn locate(&self, slot: usize) -> (&VectorPart, usize) {
        let i = self.bases.partition_point(|&b| b <= slot) - 1;
        (&self.parts[i], slot - self.bases[i])
    }

    #[must_use]
    pub(super) fn rec(&self, slot: usize) -> DocRec {
        let (p, d) = self.locate(slot);
        p.recs[d]
    }

    /// Padded exact row of `slot`.
    pub(super) fn exact_row<'a>(&'a self, slot: usize, scratch: &'a mut [i16]) -> &'a [i16] {
        let (p, d) = self.locate(slot);
        p.index.exact_doc_slice(d, scratch)
    }

    /// Append `norms.len()` padded rows as new slots; returns the first.
    pub(super) fn push_batch(
        &mut self,
        padded: &[i16],
        norms: &[u64],
        threads: Threads,
    ) -> Result<usize> {
        let start = self.len;
        let n = norms.len();
        if n == 0 {
            return Ok(start);
        }
        let k = self.parts.len();
        // Append in place to a Delta tail that no clone shares; otherwise start a part.
        let tail = (k > 1)
            .then(|| &mut self.parts[k - 1])
            .filter(|t| t.len() + n <= PART_MAX)
            .and_then(Arc::get_mut);
        if let Some(tail) = tail {
            tail.push(padded, norms, threads)?;
            self.len += n;
        } else {
            let mut part = VectorPart {
                index: VerifiedIndex::empty(self.dim())?,
                recs: Vec::with_capacity(n),
            };
            part.push(padded, norms, threads)?;
            self.parts.push(Arc::new(part));
            self.bases.push(start);
            self.len += n;
            self.merge_tail(threads)?;
        }
        Ok(start)
    }

    /// Merge the last Delta part into the one before it while that one is at most twice its
    /// size and the merged part stays within `PART_MAX`.
    fn merge_tail(&mut self, threads: Threads) -> Result<()> {
        while self.parts.len() > 2 {
            let k = self.parts.len();
            let (a, b) = (self.parts[k - 2].len(), self.parts[k - 1].len());
            if a > 2 * b || a + b > PART_MAX {
                break;
            }
            let last = self.parts.pop().expect("k > 2");
            self.bases.pop();
            let prev = Arc::make_mut(&mut self.parts[k - 2]);
            prev.push(&last.padded_rows(), &last.norms(), threads)?;
        }
        Ok(())
    }

    /// Append every Delta row to Main (copying Main only if a clone shares it).
    pub(super) fn fold(&mut self, threads: Threads) -> Result<()> {
        if self.parts.len() == 1 {
            return Ok(());
        }
        let delta: Vec<Arc<VectorPart>> = self.parts.drain(1..).collect();
        self.bases.truncate(1);
        let main = Arc::make_mut(&mut self.parts[0]);
        for p in delta {
            main.push(&p.padded_rows(), &p.norms(), threads)?;
        }
        Ok(())
    }

    /// Recompute every record from `norms` (one per slot), e.g. after a compaction.
    pub(super) fn set_norms(&mut self, norms: &[u64]) -> Result<()> {
        debug_assert_eq!(norms.len(), self.len);
        for (p, &b) in self.parts.iter_mut().zip(&self.bases) {
            let p = Arc::make_mut(p);
            let n = p.len();
            p.recs = norms[b..b + n]
                .iter()
                .enumerate()
                .map(|(d, &q)| doc_rec(q, p.index.u_sq(d), p.index.dim()))
                .collect::<Result<_>>()?;
        }
        Ok(())
    }

    /// Per-part masks of a global `mask`, plus storage for rebased slot lists.
    fn split_masks<'m>(
        &self,
        mask: ScanMask<'m>,
        local: &'m mut Vec<Vec<usize>>,
    ) -> Vec<ScanMask<'m>> {
        let ranges: Vec<Range<usize>> = self
            .parts
            .iter()
            .zip(&self.bases)
            .map(|(p, &b)| b..b + p.len())
            .collect();
        match mask {
            ScanMask::All => vec![ScanMask::All; self.parts.len()],
            ScanMask::DeadMask {
                tombstones,
                base,
                expired,
                ..
            } => {
                debug_assert_eq!(base, 0);
                ranges
                    .into_iter()
                    .map(|r| {
                        let dead = tombstones.count_ones_range(r.clone());
                        let exp = expired.map_or(0, |e| {
                            e.range_cardinality(r.start as u32..r.end as u32) as usize
                        });
                        ScanMask::DeadMask {
                            tombstones,
                            base: r.start,
                            expired,
                            visible_count: r.len() - dead - exp,
                        }
                    })
                    .collect()
            }
            ScanMask::Slots(ids) => {
                let cuts: Vec<usize> = ranges
                    .iter()
                    .map(|r| ids.partition_point(|&s| s < r.start))
                    .chain(std::iter::once(ids.len()))
                    .collect();
                *local = ranges
                    .iter()
                    .enumerate()
                    .skip(1)
                    .map(|(i, r)| {
                        ids[cuts[i]..cuts[i + 1]]
                            .iter()
                            .map(|&s| s - r.start)
                            .collect()
                    })
                    .collect();
                let mut out = vec![ScanMask::Slots(&ids[cuts[0]..cuts[1]])];
                out.extend(local.iter().map(|v| ScanMask::Slots(v)));
                out
            }
        }
    }

    /// Exact top-`k` of `q_padded` over the slots `mask` admits; part `p` at slot base `b` scores
    /// under `spec_of(p, b)`. Hit indices are global slots.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn search<'a, S: MapSpec + 'a, T: TieOrder>(
        &'a self,
        mask: ScanMask<'_>,
        spec_of: impl Fn(&'a VectorPart, usize) -> S,
        q_padded: &[i16],
        n_q: u64,
        k: usize,
        threads: Threads,
        tie: &T,
    ) -> SearchResult {
        if self.parts.len() == 1 {
            let spec = spec_of(&self.parts[0], 0);
            return self.parts[0]
                .index
                .search_padded_mapped(q_padded, n_q, mask, k, threads, &spec, tie);
        }
        let mut local = Vec::new();
        let masks = self.split_masks(mask, &mut local);
        let specs: Vec<S> = self
            .parts
            .iter()
            .zip(&self.bases)
            .map(|(p, &b)| spec_of(p, b))
            .collect();
        let segs = self.segments(&masks, &specs);
        search_segments(&segs, q_padded, n_q, k, threads, tie)
    }

    /// Batched [`Self::search`]: each result equals `search` on that query.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn search_batch<'a, S: MapSpec + 'a, T: TieOrder>(
        &'a self,
        mask: ScanMask<'_>,
        spec_of: impl Fn(&'a VectorPart, usize) -> S,
        queries: &[Vec<i16>],
        n_q: &[u64],
        k: usize,
        threads: Threads,
        tie: &T,
    ) -> Vec<SearchResult> {
        if self.parts.len() == 1 {
            let spec = spec_of(&self.parts[0], 0);
            return self.parts[0]
                .index
                .search_batch_mapped(queries, n_q, mask, k, threads, &spec, tie);
        }
        let mut local = Vec::new();
        let masks = self.split_masks(mask, &mut local);
        let specs: Vec<S> = self
            .parts
            .iter()
            .zip(&self.bases)
            .map(|(p, &b)| spec_of(p, b))
            .collect();
        let segs = self.segments(&masks, &specs);
        search_segments_batch(&segs, queries, n_q, k, threads, tie)
    }

    fn segments<'s, S>(&'s self, masks: &[ScanMask<'s>], specs: &'s [S]) -> Vec<Segment<'s, S>> {
        self.parts
            .iter()
            .zip(&self.bases)
            .zip(masks.iter().zip(specs))
            .map(|((p, &b), (&mask, spec))| Segment {
                index: &p.index,
                mask,
                spec,
                doc_base: b,
            })
            .collect()
    }

    /// One index holding every row (Main itself when there is no Delta), for whole-store
    /// rewrites (save, compaction).
    pub(super) fn flattened(
        &self,
        threads: Threads,
    ) -> Result<std::borrow::Cow<'_, VerifiedIndex>> {
        if self.parts.len() == 1 {
            return Ok(std::borrow::Cow::Borrowed(self.main()));
        }
        let mut v = self.clone();
        v.fold(threads)?;
        Ok(std::borrow::Cow::Owned(
            Arc::try_unwrap(v.parts.swap_remove(0)).map_or_else(|p| p.index.clone(), |p| p.index),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitset::ChunkedBitset;
    use crate::engine::{BySlot, Identity};

    fn rows(n: usize, pd: usize, seed: u64) -> Vec<i16> {
        let mut s = seed;
        (0..n * pd)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((s >> 52) as i16) - 2048
            })
            .collect()
    }

    /// Writes under held clones (readers' snapshots) take the new-part and merge path; every
    /// layout must answer like one index over the same rows, and every clone keeps its rows.
    #[test]
    fn shared_tails_merge_and_search_like_one_index() {
        let dim = 24;
        let mut v = Vectors::new(VerifiedIndex::empty(dim).unwrap(), &[]).unwrap();
        let pd = v.padded_dim();
        let mut held: Vec<(Vectors, usize)> = Vec::new();
        let mut layouts = std::collections::BTreeSet::new();
        let mut step = 1usize;
        let mut seed = 3u64;
        while v.len() < 6000 {
            let n = step;
            let r = rows(n, pd, seed);
            seed += 1;
            v.push_batch(&r, &vec![1u64 << 20; n], None).unwrap();
            held.push((v.clone(), v.len()));
            if held.len() > 3 {
                held.remove(0);
            }
            layouts.insert(v.parts.len());
            step = step % 29 + 1;
        }
        assert!(layouts.iter().any(|&p| p >= 4), "{layouts:?}");
        for (h, len) in &held {
            assert_eq!(h.len(), *len);
        }
        let flat = v.flattened(None).unwrap().into_owned();
        assert_eq!(flat.len(), v.len());
        let q = rows(1, pd, 77);
        let n = v.len();
        let mut dead = ChunkedBitset::new();
        for i in 0..n {
            dead.push(i % 7 == 3);
        }
        let slots: Vec<usize> = (0..n).filter(|i| i % 3 != 1).collect();
        let masks = [
            ScanMask::All,
            ScanMask::DeadMask {
                tombstones: &dead,
                base: 0,
                expired: None,
                visible_count: n - dead.count_ones(),
            },
            ScanMask::Slots(&slots),
        ];
        for mask in masks {
            for k in [1, 10, 200] {
                let got = v.search(mask, |_, _| Identity, &q, 0, k, None, &BySlot);
                let want = flat.search_padded_mapped(&q, 0, mask, k, None, &Identity, &BySlot);
                assert_eq!(got.indices, want.indices, "k {k}");
                assert_eq!(got.raw_scores_i64, want.raw_scores_i64);
                let qs = vec![q.clone(), rows(1, pd, 78)];
                let got = v.search_batch(mask, |_, _| Identity, &qs, &[0, 0], k, None, &BySlot);
                let want =
                    flat.search_batch_mapped(&qs, &[0, 0], mask, k, None, &Identity, &BySlot);
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(g.indices, w.indices);
                }
            }
        }
        let mut scratch = vec![0i16; pd];
        let mut s2 = vec![0i16; pd];
        for slot in [0, 1, n / 2, n - 1] {
            assert_eq!(
                v.exact_row(slot, &mut scratch),
                flat.exact_doc_slice(slot, &mut s2)
            );
        }
    }
}
