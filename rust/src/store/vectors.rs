//! Store vectors: a Main part (the generation's index, `mmap` or in-memory) plus in-memory
//! Delta parts holding rows appended since Main was built. Slots are global: part `i` holds
//! slots `bases[i]..bases[i] + len_i`, parts in slot order. A search scans every part as one
//! segmented scan into one shared top-`k`.
//!
//! Parts are `Arc`s: a clone of `Vectors` shares every part. A write appends in place to the
//! last Delta part while no clone shares it and it stays within `PART_MAX` rows. A write onto a
//! shared tail starts a part instead, and parts below `PART_MAX` merge like a binary counter (a
//! part absorbs the next when it is at most twice its size): a row is then copied `O(log PART_MAX)` times and `O(log PART_MAX)` parts stay below
//! `PART_MAX`. Full parts are never copied again until a compaction or full checkpoint
//! gathers every part into one index. All of these copy quantized rows; none is re-quantized.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use super::inner::doc_rec;
use crate::engine::{
    BlockBound, DocRec, MapSpec, ScanMask, SearchResult, Segment, TieOrder, VerifiedIndex,
    search_segments, search_segments_batch,
};
use crate::error::Result;
use crate::threads::{INLINE, Threads};

/// Rows at which a Delta part stops growing and merging.
const PART_MAX: usize = 65_536;

/// One part: its index and the integer Dot / L2 records of its rows.
#[derive(Clone)]
pub(super) struct VectorPart {
    pub(super) index: VerifiedIndex,
    pub(super) recs: Vec<DocRec>,
    pub(super) bounds: Vec<BlockBound>,
    /// [`BlockBound::over`] `bounds`.
    pub(super) bound: BlockBound,
}

impl VectorPart {
    fn new(index: VerifiedIndex, norms: &[u64]) -> Result<Self> {
        let recs = norms
            .iter()
            .enumerate()
            .map(|(d, &n)| doc_rec(n, index.u_sq(d), index.dim()))
            .collect::<Result<_>>()?;
        Ok(Self::with_recs(index, recs))
    }

    fn with_recs(index: VerifiedIndex, recs: Vec<DocRec>) -> Self {
        let mut bounds = Vec::new();
        BlockBound::refresh(&mut bounds, &recs, 0);
        Self {
            index,
            recs,
            bound: BlockBound::over(&bounds),
            bounds,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.index.len()
    }

    /// The padded rows `padded` of dimension `dim`, quantized, with their norms.
    pub(super) fn quantize(
        dim: usize,
        padded: Vec<i16>,
        norms: &[u64],
        threads: Threads,
    ) -> Result<Self> {
        Self::new(VerifiedIndex::from_i16_batch(dim, padded, threads)?, norms)
    }

    /// Append the rows of `other`, copied.
    fn append(&mut self, other: &Self) {
        self.index.append_index(&other.index);
        let from = self.recs.len();
        self.recs.extend_from_slice(&other.recs);
        BlockBound::refresh(&mut self.bounds, &self.recs, from);
        self.bound = BlockBound::over(&self.bounds);
    }

    /// Append padded rows with their norms.
    fn push(&mut self, padded: &[i16], norms: &[u64], threads: Threads) -> Result<()> {
        let start = self.index.push_i16_batch(padded, threads);
        for (i, &n) in norms.iter().enumerate() {
            let rec = doc_rec(n, self.index.u_sq(start + i), self.index.dim())?;
            self.recs.push(rec);
        }
        BlockBound::refresh(&mut self.bounds, &self.recs, start);
        self.bound = BlockBound::over(&self.bounds);
        Ok(())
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

    /// `main` followed by `parts` (each with the norms of its rows). Pre: every part is
    /// non-empty and of `main`'s dimension (the loader checks both).
    pub(super) fn from_parts(
        main: VerifiedIndex,
        main_norms: &[u64],
        parts: Vec<(VerifiedIndex, &[u64])>,
    ) -> Result<Self> {
        let mut v = Self::new(main, main_norms)?;
        for (index, norms) in parts {
            debug_assert!(index.dim() == v.dim() && !index.is_empty());
            let n = index.len();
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
        Ok(VectorPart::with_recs(
            index,
            (0..slots).map(|s| self.rec(s)).collect(),
        ))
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
                parts.push(Arc::new(VectorPart::with_recs(
                    self.range_index(cut..end, threads)?,
                    p.recs[cut - b..].to_vec(),
                )));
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

    /// The last Delta part, if `n` more rows may be appended to it in place: no clone shares it and
    /// it stays within `PART_MAX`.
    fn open_tail(&mut self, n: usize) -> Option<&mut VectorPart> {
        let k = self.parts.len();
        (k > 1)
            .then(|| &mut self.parts[k - 1])
            .filter(|t| t.len() + n <= PART_MAX)
            .and_then(Arc::get_mut)
    }

    /// Append `norms.len()` padded rows as new slots, quantized on the calling thread (which
    /// holds the writer mutex); returns the first.
    pub(super) fn push_batch(&mut self, padded: &[i16], norms: &[u64]) -> Result<usize> {
        let (start, n) = (self.len, norms.len());
        if n == 0 {
            return Ok(start);
        }
        if let Some(tail) = self.open_tail(n) {
            tail.push(padded, norms, INLINE)?;
            self.len += n;
        } else {
            let part = VectorPart::quantize(self.dim(), padded.to_vec(), norms, INLINE)?;
            self.attach(part);
        }
        Ok(start)
    }

    /// Append the rows of non-empty `part` as new slots, copied or taken as they are; returns the
    /// first.
    pub(super) fn push_part(&mut self, part: VectorPart) -> usize {
        let (start, n) = (self.len, part.len());
        if let Some(tail) = self.open_tail(n) {
            tail.append(&part);
            self.len += n;
        } else {
            self.attach(part);
        }
        start
    }

    fn attach(&mut self, part: VectorPart) {
        self.bases.push(self.len);
        self.len += part.len();
        self.parts.push(Arc::new(part));
        self.merge_tail();
    }

    /// Merge the last Delta part into the one before it while that one is at most twice the
    /// merged size and the result stays within `PART_MAX`. Returns the rows copied.
    ///
    /// The target is found from the part lengths first, so each row is copied at most once
    /// however many parts merge: the caller holds the writer mutex.
    fn merge_tail(&mut self) -> usize {
        let mut at = self.parts.len() - 1;
        let mut merged = self.parts[at].len();
        while at > 1 {
            let a = self.parts[at - 1].len();
            if a > 2 * merged || a + merged > PART_MAX {
                break;
            }
            merged += a;
            at -= 1;
        }
        let copied = merged - self.parts[at].len();
        if copied == 0 {
            return 0;
        }
        let rest = self.parts.split_off(at + 1);
        self.bases.truncate(at + 1);
        let into = Arc::make_mut(&mut self.parts[at]);
        for p in &rest {
            into.append(p);
        }
        copied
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
            BlockBound::refresh(&mut p.bounds, &p.recs, 0);
            p.bound = BlockBound::over(&p.bounds);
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
            ScanMask::Bitmap { bitmap, base, .. } => {
                debug_assert_eq!(base, 0);
                ranges
                    .into_iter()
                    .map(|r| {
                        let count = bitmap.range_cardinality(r.start as u32..r.end as u32) as usize;
                        ScanMask::Bitmap {
                            bitmap,
                            base: r.start,
                            count,
                        }
                    })
                    .collect()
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
        queries: &[&[i16]],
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

    fn indexes(&self) -> Vec<&VerifiedIndex> {
        self.parts.iter().map(|p| &p.index).collect()
    }

    /// One in-memory index of the rows `live` (ascending slots), copied without
    /// re-quantizing.
    pub(super) fn gather_in_memory(
        &self,
        live: &[usize],
        threads: Threads,
    ) -> Result<VerifiedIndex> {
        VerifiedIndex::gather_in_memory(&self.indexes(), &self.bases, live, threads)
    }

    /// [`Self::gather_in_memory`] written to `dir` and reopened (exact rows mapped when
    /// `use_mmap`).
    pub(super) fn gather_to_dir(
        &self,
        live: &[usize],
        dir: &Path,
        use_mmap: bool,
        threads: Threads,
    ) -> Result<VerifiedIndex> {
        VerifiedIndex::gather_to_dir(&self.indexes(), &self.bases, live, dir, use_mmap, threads)
    }

    /// Write every row to `dir` (`index.ufv` + `exact_i16.bin`), as one index would save them.
    pub(super) fn save(&self, dir: &Path, threads: Threads) -> Result<()> {
        if self.parts.len() == 1 {
            return self.main().save(dir);
        }
        let all: Vec<usize> = (0..self.len).collect();
        VerifiedIndex::write_gathered(&self.indexes(), &self.bases, &all, dir, threads).map(drop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{BySlot, Identity};
    use crate::store::search::int_spec;
    use crate::types::S_REF;
    use crate::util::bitset::ChunkedBitset;
    use proptest::prelude::*;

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

    /// A folded index must hold exactly the slots it replaces, all of them slots of the store.
    #[test]
    fn a_folded_index_of_another_length_is_refused() {
        let v = |n: usize| {
            let mut v = Vectors::new(VerifiedIndex::empty(24).unwrap(), &[]).unwrap();
            let r = rows(n, v.padded_dim(), 9);
            v.push_batch(&r, &vec![1 << 20; n]).unwrap();
            v
        };
        let index = |n: usize| {
            let (r, pd) = (v(n), v(1).padded_dim());
            let mut scratch = vec![0; pd];
            let rows: Vec<i16> = (0..n)
                .flat_map(|s| r.exact_row(s, &mut scratch)[..24].to_vec())
                .collect();
            VerifiedIndex::from_i16_in_memory(24, rows).unwrap()
        };
        let mut store = v(5);
        assert_eq!(store.push_batch(&[], &[]).unwrap(), 5);
        assert!(store.part_of(index(3), 3).is_ok());
        for (rows, slots) in [(3, 4), (6, 6)] {
            assert!(matches!(
                store.part_of(index(rows), slots),
                Err(crate::error::UltrafineError::CorruptIndex(_))
            ));
        }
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
            let norms = vec![1u64 << 20; n];
            // Both ways to append write the same rows.
            if n.is_multiple_of(2) {
                v.push_batch(&r, &norms).unwrap();
            } else {
                v.push_part(VectorPart::quantize(dim, r, &norms, None).unwrap());
            }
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
        // Reference: every row re-quantized into one index. The gather copies the quantized
        // rows instead; both must write the same bytes.
        let mut scratch = vec![0i16; pd];
        let mut padded = Vec::with_capacity(v.len() * pd);
        for slot in 0..v.len() {
            padded.extend_from_slice(v.exact_row(slot, &mut scratch));
        }
        let mut flat = VerifiedIndex::empty(dim).unwrap();
        flat.push_i16_batch(&padded, None);
        assert_eq!(flat.len(), v.len());
        let all: Vec<usize> = (0..v.len()).collect();
        let tmp = tempfile::TempDir::new().unwrap();
        let (a, b, c) = (
            tmp.path().join("a"),
            tmp.path().join("b"),
            tmp.path().join("c"),
        );
        flat.save(&a).unwrap();
        v.save(&b, None).unwrap();
        v.gather_in_memory(&all, None).unwrap().save(&c).unwrap();
        for f in ["index.ufv", "exact_i16.bin"] {
            let want = std::fs::read(a.join(f)).unwrap();
            assert!(std::fs::read(b.join(f)).unwrap() == want, "{f}");
            assert!(std::fs::read(c.join(f)).unwrap() == want, "{f}");
        }
        let live: Vec<usize> = (0..v.len()).filter(|i| i % 5 != 2).collect();
        let d = tmp.path().join("d");
        let e = tmp.path().join("e");
        flat.compact_streaming_to_dir(&live, &d, false).unwrap();
        v.gather_to_dir(&live, &e, true, None).unwrap();
        for f in ["index.ufv", "exact_i16.bin"] {
            assert!(std::fs::read(d.join(f)).unwrap() == std::fs::read(e.join(f)).unwrap());
        }
        let q = rows(1, pd, 77);
        let n = v.len();
        let mut dead = ChunkedBitset::new();
        for i in 0..n {
            dead.push(i % 7 == 3);
        }
        let slots: Vec<usize> = (0..n).filter(|i| i % 3 != 1).collect();
        let bm: roaring::RoaringBitmap = slots.iter().map(|&s| s as u32).collect();
        let masks = [
            ScanMask::All,
            ScanMask::DeadMask {
                tombstones: &dead,
                base: 0,
                expired: None,
                visible_count: n - dead.count_ones(),
            },
            ScanMask::Slots(&slots),
            ScanMask::Bitmap {
                bitmap: &bm,
                base: 0,
                count: bm.len() as usize,
            },
        ];
        for mask in masks {
            for k in [1, 10, 200] {
                let got = v.search(mask, |_, _| Identity, &q, 0, k, None, &BySlot);
                let want = flat.search_padded_mapped(&q, 0, mask, k, None, &Identity, &BySlot);
                assert_eq!(got.indices, want.indices, "k {k}");
                assert_eq!(got.raw_scores_i64, want.raw_scores_i64);
                let q2 = rows(1, pd, 78);
                let qs = [q.as_slice(), q2.as_slice()];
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

    /// Quantized rows copied after an aligned and an unaligned end, from memory and from a mapped
    /// file, equal the same rows quantized there.
    #[test]
    fn appended_indexes_equal_requantized_rows() {
        let dim = 24;
        let tmp = tempfile::TempDir::new().unwrap();
        let bytes = |ix: &VerifiedIndex, name: &str| {
            let d = tmp.path().join(name);
            ix.save(&d).unwrap();
            ["index.ufv", "exact_i16.bin"].map(|f| std::fs::read(d.join(f)).unwrap())
        };
        for (head, tail) in [(16, 40), (5, 40), (31, 1), (0, 17)] {
            let pd = VerifiedIndex::empty(dim).unwrap().padded_dim();
            let all = rows(head + tail, pd, 9);
            let (a, b) = all.split_at(head * pd);
            let build = |r: &[i16]| match r {
                [] => VerifiedIndex::empty(dim).unwrap(),
                r => VerifiedIndex::from_i16_batch(dim, r.to_vec(), None).unwrap(),
            };
            let want = bytes(&build(&all), "want");
            let src = build(b);
            let _ = bytes(&src, "src");
            let mapped = VerifiedIndex::load(&tmp.path().join("src"), true).unwrap();
            assert!(mapped.is_mmap_backed());
            for src in [&src, &mapped] {
                let mut got = build(a);
                got.append_index(src);
                assert_eq!(got.len(), head + tail);
                assert!(bytes(&got, "got") == want, "{head} + {tail}");
            }
        }
    }

    /// Small parts pile up when every tail is shared after a few rows; the merge that takes them
    /// all copies each row once.
    #[test]
    fn a_long_chain_of_small_parts_merges_in_one_copy() {
        let mut v = Vectors::new(VerifiedIndex::empty(24).unwrap(), &[]).unwrap();
        let pd = v.padded_dim();
        let (chain, per_part) = (300, 4);
        let all = rows(chain * per_part + 2, pd, 5);
        let row = |i: usize| &all[i * pd..(i + 1) * pd];
        let norm = |i: usize| (1u64 << 20) + i as u64;
        for i in 0..chain * per_part {
            let _reader = (i % per_part == 0).then(|| v.clone());
            v.push_batch(row(i), &[norm(i)]).unwrap();
        }
        assert_eq!(v.parts.len(), 1 + chain);

        let n = chain * per_part;
        let part = VectorPart::quantize(24, all[n * pd..].to_vec(), &[norm(n), norm(n + 1)], None)
            .unwrap();
        v.parts.push(Arc::new(part));
        v.bases.push(n);
        v.len += 2;
        assert_eq!(v.merge_tail(), n + 2 - per_part);

        assert_eq!((v.parts.len(), v.bases.as_slice()), (2, &[0, 0][..]));
        let mut scratch = vec![0i16; pd];
        for i in 0..v.len() {
            assert_eq!(v.exact_row(i, &mut scratch), row(i));
            assert_eq!(v.rec(i).norm_q20, norm(i));
        }
    }

    /// Unit rows, most of them from few directions, so that exact keys tie across parts.
    fn unit_rows(n: usize, dim: usize, pd: usize, seed: u64) -> Vec<i16> {
        let mut out = Vec::with_capacity(n * pd);
        for i in 0..n as u64 {
            let s = seed.wrapping_add(i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let s = if s >> 62 == 0 { s } else { (s >> 40) % 5 };
            let r: Vec<f64> = rows(1, dim, s ^ 0x55)
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let norm = r.iter().map(|x| x * x).sum::<f64>().sqrt().max(1.0);
            out.extend(r.iter().map(|x| (x / norm * S_REF as f64).round() as i16));
            out.resize(out.len().next_multiple_of(pd), 0);
        }
        out
    }

    #[derive(Clone, Debug)]
    enum PartOp {
        Push(usize),
        PushPart(usize),
        /// A reader: the next write cannot extend the last part in place.
        Hold,
        Release,
        /// Fold the first `n` percent of the rows into a new main part.
        Rebase(usize),
        SetNorms,
    }

    fn part_ops() -> impl Strategy<Value = Vec<PartOp>> {
        let n = || prop_oneof![1usize..=40, Just(127), Just(128), Just(129), 200usize..=600];
        let op = prop_oneof![
            4 => n().prop_map(PartOp::Push),
            3 => n().prop_map(PartOp::PushPart),
            4 => Just(PartOp::Hold),
            1 => Just(PartOp::Release),
            1 => (0usize..=100).prop_map(PartOp::Rebase),
            1 => Just(PartOp::SetNorms),
        ];
        prop::collection::vec(op, 1..14)
    }

    proptest! {
        #![proptest_config(crate::util::proptest_cases(48))]

        /// After any writes, folds and norm changes, under held readers or not: the bounds of
        /// every part are those of its records, and every mask, metric, batch size and thread
        /// count gives the brute-force top-k over the exact rows.
        #[test]
        fn any_part_layout_searches_like_brute_force(
            ops in part_ops(),
            dim in prop_oneof![Just(3usize), Just(32), Just(40)],
            keep in prop_oneof![Just(0u64), Just(1), Just(10), Just(50), Just(99), Just(100)],
            ks in prop::collection::vec(1usize..60, 2),
            seed: u64,
        ) {
            let mut s = seed;
            let mut next = move |m: u64| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(0x1357_9BDF);
                (s >> 33) % m
            };
            let mut v = Vectors::new(VerifiedIndex::empty(dim).unwrap(), &[]).unwrap();
            let pd = v.padded_dim();
            let mut all_norms: Vec<u64> = Vec::new();
            let mut held = Vec::new();
            for op in &ops {
                let mut norms = |n: usize| -> Vec<u64> {
                    let near = 1 << next(38);
                    (0..n)
                        .map(|_| match next(12) {
                            0 => 0,
                            1 => (1 << 40) - 1,
                            2..=6 => near,
                            _ => near + next(near),
                        })
                        .collect()
                };
                match *op {
                    PartOp::Push(n) => {
                        let ns = norms(n);
                        v.push_batch(&unit_rows(n, dim, pd, seed ^ v.len() as u64), &ns).unwrap();
                        all_norms.extend(ns);
                    }
                    PartOp::PushPart(n) => {
                        let ns = norms(n);
                        let r = unit_rows(n, dim, pd, seed ^ v.len() as u64);
                        v.push_part(VectorPart::quantize(dim, r, &ns, None).unwrap());
                        all_norms.extend(ns);
                    }
                    PartOp::Hold => held.push(v.clone()),
                    PartOp::Release => held.clear(),
                    PartOp::Rebase(pct) => {
                        let cut = v.len() * pct / 100;
                        let main = v.part_of(v.range_index(0..cut, None).unwrap(), cut).unwrap();
                        v.rebase(main, None).unwrap();
                    }
                    PartOp::SetNorms => {
                        all_norms = norms(v.len());
                        v.set_norms(&all_norms).unwrap();
                    }
                }
                for p in held.iter().chain([&v]).flat_map(|v| &v.parts) {
                    let mut fresh = Vec::new();
                    BlockBound::refresh(&mut fresh, &p.recs, 0);
                    prop_assert_eq!(&p.bounds, &fresh);
                    prop_assert_eq!(p.bound, BlockBound::over(&fresh));
                }
            }
            let n = v.len();
            prop_assert_eq!(n, all_norms.len());
            let mut scratch = vec![0i16; pd];
            let exact: Vec<Vec<i16>> =
                (0..n).map(|i| v.exact_row(i, &mut scratch).to_vec()).collect();

            let slots: Vec<usize> = (0..n).filter(|_| next(100) < keep).collect();
            let bm: roaring::RoaringBitmap = slots.iter().map(|&s| s as u32).collect();
            let mut dead = ChunkedBitset::new();
            for i in 0..n {
                dead.push(!bm.contains(i as u32) && i % 2 == 0);
            }
            let expired: roaring::RoaringBitmap =
                (0..n as u32).filter(|i| !bm.contains(*i) && i % 2 == 1).collect();
            let some = |mask| (mask, slots.clone());
            let masks: [(ScanMask<'_>, Vec<usize>); 4] = [
                (ScanMask::All, (0..n).collect()),
                some(ScanMask::DeadMask {
                    tombstones: &dead,
                    base: 0,
                    expired: Some(&expired),
                    visible_count: slots.len(),
                }),
                some(ScanMask::Slots(&slots)),
                some(ScanMask::Bitmap { bitmap: &bm, base: 0, count: slots.len() }),
            ];
            let nq = [2usize, 3, 8, 9][next(4) as usize];
            let qs: Vec<Vec<i16>> = (0..nq)
                .map(|i| {
                    let q = unit_rows(1, dim, pd, seed ^ (n as u64 + i as u64 * 7));
                    if i % 2 == 0 { q } else { q.iter().map(|x| -x).collect() }
                })
                .collect();
            let n_q: Vec<u64> = (0..nq).map(|_| 1 << next(40)).collect();
            let max_norm = all_norms.iter().copied().max().unwrap_or(0);
            let dot = |a: &[i16], b: &[i16]| -> i128 {
                a.iter().zip(b).map(|(&x, &y)| i128::from(x) * i128::from(y)).sum()
            };
            let brute = |q: usize, among: &[usize], k: usize, metric: u8| {
                let mut r: Vec<(i128, usize)> = among
                    .iter()
                    .map(|&i| {
                        let (d, nd) = (dot(&qs[q], &exact[i]), i128::from(all_norms[i]));
                        let key = match metric {
                            0 => d,
                            1 => nd * d,
                            _ => {
                                2 * i128::from(n_q[q]) * nd * d
                                    - nd * nd * dot(&exact[i], &exact[i])
                            }
                        };
                        (key, i)
                    })
                    .collect();
                r.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                r.truncate(k);
                r.into_iter().map(|x| x.1).collect::<Vec<_>>()
            };
            for (mi, (mask, among)) in masks.iter().enumerate() {
                for &k in &ks {
                    for metric in 0..3u8 {
                        let want: Vec<Vec<usize>> =
                            (0..nq).map(|q| brute(q, among, k, metric)).collect();
                        for t in [None, INLINE] {
                            macro_rules! run {
                                ($spec:expr) => {{
                                    let one: Vec<SearchResult> = qs
                                        .iter()
                                        .zip(&n_q)
                                        .map(|(q, &m)| v.search(*mask, $spec, q, m, k, t, &BySlot))
                                        .collect();
                                    let q_slices: Vec<&[i16]> =
                                        qs.iter().map(Vec::as_slice).collect();
                                    (
                                        one,
                                        v.search_batch(*mask, $spec, &q_slices, &n_q, k, t, &BySlot),
                                    )
                                }};
                            }
                            let (one, batch) = match metric {
                                0 => run!(|_, _| Identity),
                                1 => run!(|p, _| int_spec::<false>(p, max_norm)),
                                _ => run!(|p, _| int_spec::<true>(p, max_norm)),
                            };
                            for q in 0..nq {
                                let what =
                                    format!("mask {mi} metric {metric} k {k} q {q}/{nq} {t:?}");
                                prop_assert_eq!(&one[q].indices, &want[q], "{}", what);
                                prop_assert_eq!(&batch[q].indices, &want[q], "batch {}", what);
                                prop_assert_eq!(&batch[q].cert, &one[q].cert, "{}", what);
                            }
                        }
                    }
                }
            }
        }
    }
}
