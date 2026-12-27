//! Main plus tail-chunk layering of sparse rows, and the fold that builds the next Main.

use std::path::Path;
use std::sync::Arc;

use crate::disk::checksum::FileChecksums;
use crate::error::Result;
use crate::simd::TILE_DOCS;
use crate::types::TiePolicy;

use roaring::RoaringBitmap;

#[cfg(test)]
use super::index::SlotScores;
use super::index::{Postings, QueryTable, SparseCands, SparseIndex, SparseSearchStats};
use super::topk::top_k_with_ties;
use super::vector::SparseVector;

/// Slots one tail chunk spans: a write to a shared tail copies at most this many rows.
pub(super) const TAIL_CHUNK: usize = 1024;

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
    pub(super) tail: Vec<(usize, Arc<SparseIndex>)>,
    /// Leading tail chunks a fold has taken; they take no appends.
    pub(super) sealed: usize,
    n_slots: usize,
}

/// Sparse scores for hybrid search: dense over `base..base + len` (with per-`TILE_DOCS` maxima
/// starting at global tile `base / TILE_DOCS`), or strictly ascending positive `(slot, score)`
/// pairs when forward scoring over a filtered bitmap was cheaper than TAAT.
pub(crate) enum HybridScores {
    DenseU32 {
        base: usize,
        scores: Vec<u32>,
        tile_max: Vec<u32>,
    },
    DenseU64 {
        base: usize,
        scores: Vec<u64>,
        tile_max: Vec<u64>,
    },
    Sparse(Vec<(u32, u64)>),
}

impl HybridScores {
    #[inline]
    #[must_use]
    pub(crate) fn get(&self, slot: usize) -> u64 {
        match self {
            Self::DenseU32 { base, scores, .. } => slot
                .checked_sub(*base)
                .and_then(|i| scores.get(i))
                .map_or(0, |&x| u64::from(x)),
            Self::DenseU64 { base, scores, .. } => slot
                .checked_sub(*base)
                .and_then(|i| scores.get(i))
                .copied()
                .unwrap_or(0),
            Self::Sparse(pairs) => pairs
                .binary_search_by_key(&(slot as u32), |&(s, _)| s)
                .map_or(0, |i| pairs[i].1),
        }
    }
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

    #[cfg(test)]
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

    /// Rebuild keeping `live_slots` (distinct old slots, any order), renumbered `0..`.
    #[must_use]
    pub(crate) fn compacted(&self, live_slots: &[usize]) -> Self {
        let mut out = SparseIndex::with_empty_rows(0);
        for &s in live_slots {
            out.push_row(self.row(s).as_ref());
        }
        Self::from_main(out)
    }

    /// Persist the rows ([`SparseIndex::write_hashed`]).
    pub(crate) fn write(&self, path: &Path) -> Result<FileChecksums> {
        if self.tail.is_empty() && self.main.n_slots == self.n_slots {
            return self.main.write_hashed(path);
        }
        self.flat().write_hashed(path)
    }

    /// [`SparseIndex::search_by`] over every layer, taking either a candidate slice (tests) or
    /// a roaring bitmap (`VerifiedStore`).
    #[cfg(test)]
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
                    l.scored(query, k, Some(SparseCands::Slice(c)), |s| allowed(base + s))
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

    /// [`SparseIndex::search_by`] over every layer, streaming candidates from a roaring bitmap
    /// without materializing a `Vec<usize>`.
    pub(crate) fn search_by_bitmap<K: Ord>(
        &self,
        query: &SparseVector,
        k: usize,
        candidates: Option<&RoaringBitmap>,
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
            let cands = candidates.map(|bitmap| SparseCands::Bitmap {
                bitmap,
                base: base as u32,
                end: end as u32,
            });
            let (mut part, postings) = l.scored(query, k, cands, |s| allowed(base + s));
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
    #[cfg(test)]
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

    /// Exact sparse scores over every slot with per-`TILE_DOCS` maxima updated inline during the
    /// posting sweep (`O(postings)`), its global maximum, and postings read.
    #[must_use]
    pub(crate) fn scores_all_hybrid(&self, query: &SparseVector) -> (HybridScores, u64, usize) {
        let mut active: Vec<(usize, Vec<(u16, &Postings)>)> = Vec::new();
        let (mut postings, mut max_bound) = (0usize, 0u64);
        for (base, l) in self.layers() {
            let terms: Vec<(u16, &Postings)> = query
                .indices
                .iter()
                .zip(&query.weights)
                .filter_map(|(d, &q)| l.postings.get(d).map(|p| (q, p)))
                .collect();
            if terms.is_empty() {
                continue;
            }
            postings += terms.iter().map(|(_, p)| p.slots.len()).sum::<usize>();
            let layer_bound: u64 = terms
                .iter()
                .map(|&(q, p)| u64::from(q) * u64::from(p.max_w))
                .sum();
            max_bound = max_bound.max(layer_bound);
            active.push((base, terms));
        }
        if postings == 0 {
            return (HybridScores::Sparse(Vec::new()), 0, 0);
        }
        let n = self.n_slots;
        let n_tiles = n.div_ceil(TILE_DOCS);
        if u32::try_from(max_bound).is_ok() {
            let mut acc = vec![0u32; n];
            let mut tile_max = vec![0u32; n_tiles];
            let mut max = 0u32;
            for (base, terms) in active {
                for (q, p) in terms {
                    let q = u32::from(q);
                    for (&s, &w) in p.slots.iter().zip(&p.weights) {
                        let slot = base + s as usize;
                        let v = acc[slot] + q * u32::from(w);
                        acc[slot] = v;
                        let tm = &mut tile_max[slot / TILE_DOCS];
                        if v > *tm {
                            *tm = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                }
            }
            (
                HybridScores::DenseU32 {
                    base: 0,
                    scores: acc,
                    tile_max,
                },
                u64::from(max),
                postings,
            )
        } else {
            let mut acc = vec![0u64; n];
            let mut tile_max = vec![0u64; n_tiles];
            let mut max = 0u64;
            for (base, terms) in active {
                for (q, p) in terms {
                    let q = u64::from(q);
                    for (&s, &w) in p.slots.iter().zip(&p.weights) {
                        let slot = base + s as usize;
                        let v = acc[slot] + q * u64::from(w);
                        acc[slot] = v;
                        let tm = &mut tile_max[slot / TILE_DOCS];
                        if v > *tm {
                            *tm = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                }
            }
            (
                HybridScores::DenseU64 {
                    base: 0,
                    scores: acc,
                    tile_max,
                },
                max,
                postings,
            )
        }
    }

    /// Exact sparse scores for candidates in `bm`, returning the scores, the max score across `bm`,
    /// and postings/row terms read. Uses forward scoring when cheaper than a bounded posting sweep,
    /// avoiding a full-store dense allocation on selective filters.
    #[must_use]
    pub(crate) fn scores_for_bitmap(
        &self,
        query: &SparseVector,
        bm: &RoaringBitmap,
    ) -> (HybridScores, u64, usize) {
        if query.nnz() == 0 || bm.is_empty() {
            return (HybridScores::Sparse(Vec::new()), 0, 0);
        }
        struct ActiveLayer<'a> {
            base: usize,
            index: &'a SparseIndex,
            cands: SparseCands<'a>,
            lo: u32,
            hi: u32,
            terms: Vec<(u16, &'a Postings)>,
        }
        let cap = query.nnz().saturating_mul(4);
        let mut active: Vec<ActiveLayer<'_>> = Vec::new();
        let (mut total_postings, mut forward_work, mut max_bound) = (0usize, 0usize, 0u64);
        let (mut global_lo, mut global_hi) = (usize::MAX, 0usize);
        for (base, l) in self.layers() {
            let cands = SparseCands::Bitmap {
                bitmap: bm,
                base: base as u32,
                end: (base + l.n_slots) as u32,
            };
            let Some((lo, hi)) = cands.bounds() else {
                continue;
            };
            let terms: Vec<(u16, &Postings)> = query
                .indices
                .iter()
                .zip(&query.weights)
                .filter_map(|(d, &q)| l.postings.get(d).map(|p| (q, p)))
                .collect();
            if terms.is_empty() {
                continue;
            }
            let (lo32, hi32) = (lo as u32, hi as u32);
            let layer_postings: usize =
                terms.iter().map(|(_, p)| p.range(lo32, hi32).0.len()).sum();
            if layer_postings == 0 {
                continue;
            }
            total_postings += layer_postings;
            let layer_bound: u64 = terms
                .iter()
                .map(|&(q, p)| u64::from(q) * u64::from(p.max_w))
                .sum();
            max_bound = max_bound.max(layer_bound);
            global_lo = global_lo.min(base + lo);
            global_hi = global_hi.max(base + hi);
            cands.for_each(|s| forward_work += l.row_nnz(s).min(cap));
            active.push(ActiveLayer {
                base,
                index: l,
                cands,
                lo: lo32,
                hi: hi32,
                terms,
            });
        }
        if total_postings == 0 {
            return (HybridScores::Sparse(Vec::new()), 0, 0);
        }
        if 8 * forward_work < total_postings {
            let table = QueryTable::new(&query.indices, &query.weights);
            let mut pairs = Vec::new();
            let (mut max, mut rows_read) = (0u64, 0usize);
            for layer in active {
                layer.cands.for_each(|s| {
                    rows_read += layer.index.row_nnz(s);
                    let (d, w) = layer.index.row_parts(s);
                    let sc = table.dot_row(&query.indices, &query.weights, d, w);
                    if sc > 0 {
                        max = max.max(sc);
                        pairs.push(((layer.base + s) as u32, sc));
                    }
                });
            }
            return (HybridScores::Sparse(pairs), max, rows_read);
        }
        let span = global_hi - global_lo + 1;
        let tile0 = global_lo / TILE_DOCS;
        let n_tiles = (global_hi / TILE_DOCS) - tile0 + 1;
        if u32::try_from(max_bound).is_ok() {
            let mut acc = vec![0u32; span];
            let mut tile_max = vec![0u32; n_tiles];
            for layer in active {
                for (q, p) in layer.terms {
                    let q = u32::from(q);
                    let (slots, weights) = p.range(layer.lo, layer.hi);
                    for (&s, &w) in slots.iter().zip(weights) {
                        let slot = layer.base + s as usize;
                        let v = acc[slot - global_lo] + q * u32::from(w);
                        acc[slot - global_lo] = v;
                        let tm = &mut tile_max[slot / TILE_DOCS - tile0];
                        if v > *tm {
                            *tm = v;
                        }
                    }
                }
            }
            let max = bm
                .range(global_lo as u32..=global_hi as u32)
                .map(|s| u64::from(acc[s as usize - global_lo]))
                .max()
                .unwrap_or(0);
            (
                HybridScores::DenseU32 {
                    base: global_lo,
                    scores: acc,
                    tile_max,
                },
                max,
                total_postings,
            )
        } else {
            let mut acc = vec![0u64; span];
            let mut tile_max = vec![0u64; n_tiles];
            for layer in active {
                for (q, p) in layer.terms {
                    let q = u64::from(q);
                    let (slots, weights) = p.range(layer.lo, layer.hi);
                    for (&s, &w) in slots.iter().zip(weights) {
                        let slot = layer.base + s as usize;
                        let v = acc[slot - global_lo] + q * u64::from(w);
                        acc[slot - global_lo] = v;
                        let tm = &mut tile_max[slot / TILE_DOCS - tile0];
                        if v > *tm {
                            *tm = v;
                        }
                    }
                }
            }
            let max = bm
                .range(global_lo as u32..=global_hi as u32)
                .map(|s| acc[s as usize - global_lo])
                .max()
                .unwrap_or(0);
            (
                HybridScores::DenseU64 {
                    base: global_lo,
                    scores: acc,
                    tile_max,
                },
                max,
                total_postings,
            )
        }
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
