//! Key-to-slots maps of the ordered payload indexes.
//!
//! An ordered index keys each slot at most once (arrays and mistyped values go to the field's
//! `fallback`), so a map is a set of `(key, slot)` entries with distinct slots.

use std::collections::BTreeMap;
use std::ops::{Bound, RangeBounds};
use std::sync::Arc;

use roaring::{MultiOps, RoaringBitmap};

use super::field::SlotMap;

/// The `(key, slot)` entries of one ordered field.
pub(super) trait OrderedKeys<K: Ord + Copy> {
    /// Slots keyed in `(lo, hi)`. `keyed` is every slot with an entry.
    fn range_slots(&self, keyed: &RoaringBitmap, lo: Bound<K>, hi: Bound<K>) -> RoaringBitmap;
    /// Slots keyed `k`.
    fn key_slots(&self, keyed: &RoaringBitmap, k: K) -> RoaringBitmap {
        self.range_slots(keyed, Bound::Included(k), Bound::Included(k))
    }
    /// Slots of `cand` keyed in `(lo, hi)`: `cand & range_slots(keyed, lo, hi)`.
    fn probe_slots(
        &self,
        keyed: &RoaringBitmap,
        cand: &RoaringBitmap,
        lo: Bound<K>,
        hi: Bound<K>,
    ) -> RoaringBitmap;
    /// An upper bound on the slots keyed in `(lo, hi)`.
    fn range_len(&self, lo: Bound<K>, hi: Bound<K>) -> u64;
    /// Add `(k, slot)`; `slot` has no entry.
    fn insert(&mut self, k: K, slot: u32);
    /// Remove `(k, slot)`, which is an entry.
    fn remove(&mut self, k: K, slot: u32);
    /// Add every entry of `d`, whose slots have no entry here.
    fn absorb(&mut self, d: &Self);
    /// Renumber slots by `map`, dropping entries of dropped slots.
    fn remap(&mut self, map: &SlotMap<'_>);
    /// `ranks[slot]` = the rank of the slot's key among the distinct keys, for slots below
    /// `ranks.len()`.
    fn fill_ranks(&self, ranks: &mut [u32]);
}

/// True when no key lies in `(lo, hi)`. `BTreeMap::range` panics on `lo > hi` and on
/// `(Excluded(k), Excluded(k))`.
pub(super) fn empty_range<K: Ord>(lo: &Bound<K>, hi: &Bound<K>) -> bool {
    match (lo, hi) {
        (Bound::Included(a), Bound::Included(b)) => a > b,
        (Bound::Included(a) | Bound::Excluded(a), Bound::Included(b) | Bound::Excluded(b)) => {
            a >= b
        }
        _ => false,
    }
}

pub(super) fn rank(r: usize) -> u32 {
    u32::try_from(r).unwrap_or(u32::MAX - 1)
}

impl<K: Ord + Copy> OrderedKeys<K> for BTreeMap<K, RoaringBitmap> {
    /// Walks the keys inside and the keys outside (below `lo`, then above `hi`) in lockstep and
    /// unions whichever set ends first: `O(min(keys inside, keys outside))` bitmap unions.
    fn range_slots(&self, keyed: &RoaringBitmap, lo: Bound<K>, hi: Bound<K>) -> RoaringBitmap {
        if empty_range(&lo, &hi) {
            return RoaringBitmap::new();
        }
        let below = match lo {
            Bound::Unbounded => None,
            Bound::Included(k) => Some((Bound::Unbounded, Bound::Excluded(k))),
            Bound::Excluded(k) => Some((Bound::Unbounded, Bound::Included(k))),
        };
        let above = match hi {
            Bound::Unbounded => None,
            Bound::Included(k) => Some((Bound::Excluded(k), Bound::Unbounded)),
            Bound::Excluded(k) => Some((Bound::Included(k), Bound::Unbounded)),
        };
        let mut inside_it = self.range((lo, hi)).map(|(_, bm)| bm);
        let mut outside_it = below
            .into_iter()
            .flat_map(|r| self.range(r))
            .chain(above.into_iter().flat_map(|r| self.range(r)))
            .map(|(_, bm)| bm);
        let mut inside = Vec::new();
        let mut out = Vec::new();
        loop {
            match inside_it.next() {
                None => return inside.union(),
                Some(bm) => inside.push(bm),
            }
            match outside_it.next() {
                None => return keyed - out.union(),
                Some(bm) => out.push(bm),
            }
        }
    }

    fn key_slots(&self, _keyed: &RoaringBitmap, k: K) -> RoaringBitmap {
        self.get(&k).cloned().unwrap_or_default()
    }

    /// One intersection per key inside: `O(keys inside)`, no copy of a key's bitmap.
    fn probe_slots(
        &self,
        _keyed: &RoaringBitmap,
        cand: &RoaringBitmap,
        lo: Bound<K>,
        hi: Bound<K>,
    ) -> RoaringBitmap {
        if empty_range(&lo, &hi) {
            return RoaringBitmap::new();
        }
        self.range((lo, hi)).map(|(_, bm)| cand & bm).union()
    }

    fn range_len(&self, lo: Bound<K>, hi: Bound<K>) -> u64 {
        if empty_range(&lo, &hi) {
            return 0;
        }
        self.range((lo, hi)).map(|(_, bm)| bm.len()).sum()
    }

    fn insert(&mut self, k: K, slot: u32) {
        self.entry(k).or_default().insert(slot);
    }

    fn remove(&mut self, k: K, slot: u32) {
        let bm = self
            .get_mut(&k)
            .expect("indexed slot key present in BTreeMap");
        bm.remove(slot);
        if bm.is_empty() {
            BTreeMap::remove(self, &k);
        }
    }

    fn absorb(&mut self, d: &Self) {
        for (k, b) in d {
            *self.entry(*k).or_default() |= b;
        }
    }

    fn remap(&mut self, map: &SlotMap<'_>) {
        for bm in self.values_mut() {
            *bm = map.bitmap(bm);
        }
        self.retain(|_, bm| !bm.is_empty());
    }

    fn fill_ranks(&self, ranks: &mut [u32]) {
        for (r, bm) in self.values().enumerate() {
            for s in bm {
                if let Some(x) = ranks.get_mut(s as usize) {
                    *x = rank(r);
                }
            }
        }
    }
}

/// Entries as parallel arrays sorted by `(key, slot)` (the base), plus the writes since the base
/// was built: `removed` (base slots whose entry is gone) and `recent` (entries added). Every
/// entry is in exactly one of `base - removed` and `recent`.
///
/// A range is two binary searches and one bitmap built from a contiguous slice of `slots`,
/// instead of one bitmap union per key. The base is rebuilt by a linear merge once the writes
/// since exceed `max(base / 8, 4096)` entries, or on `remap`.
///
/// `pos[slot]` is the slot's index in the base arrays (`NO_POS` for a slot without a base
/// entry), so a range restricted to a small candidate set reads one `u32` per candidate instead
/// of building the range. Kept only for a dense base (`4 * entries >= universe`): a sparse base
/// (a Delta layer over high slots) would pay `4 * universe` bytes for a few entries.
#[derive(Debug, Clone)]
pub(super) struct SortedKeys<K> {
    keys: Arc<[K]>,
    slots: Arc<[u32]>,
    pos: Arc<[u32]>,
    /// One past the largest slot in `slots`; 0 when empty.
    universe: u32,
    removed: RoaringBitmap,
    recent: BTreeMap<K, RoaringBitmap>,
    recent_keyed: RoaringBitmap,
    /// The key of each slot in `recent`: a probe reads one entry per candidate instead of
    /// walking every recent key in the range.
    recent_key: BTreeMap<u32, K>,
}

/// The slots of `cand` with `i <= pos[slot] < j`, `j <= NO_POS`. No branch on whether a slot is
/// kept: that is often close to random.
fn in_span(pos: &[u32], cand: &RoaringBitmap, i: u32, j: u32) -> RoaringBitmap {
    let mut out = RoaringBitmap::new();
    let mut slots = cand.iter();
    let mut buf = [0u32; 256];
    loop {
        let block = slots.next_many(&mut buf);
        if block.is_empty() || block[0] as usize >= pos.len() {
            return out;
        }
        let mut kept = 0;
        for r in 0..block.len() {
            let s = block[r];
            let p = pos.get(s as usize).copied().unwrap_or(NO_POS);
            // `kept <= r`.
            block[kept] = s;
            kept += usize::from(p.wrapping_sub(i) < j - i);
        }
        out.append(block[..kept].iter().copied())
            .expect("the kept slots ascend");
    }
}

impl<K> Default for SortedKeys<K> {
    fn default() -> Self {
        Self {
            keys: Vec::new().into(),
            slots: Vec::new().into(),
            pos: Vec::new().into(),
            universe: 0,
            removed: RoaringBitmap::new(),
            recent: BTreeMap::new(),
            recent_keyed: RoaringBitmap::new(),
            recent_key: BTreeMap::new(),
        }
    }
}

const NO_POS: u32 = u32::MAX;

/// A bitmap of `slots` (distinct, each below `universe`). Few slots: sort and bulk-load. Many:
/// set bits in a `universe / 8`-byte buffer and convert it, `O(universe / 8 + slots)`.
fn slots_bitmap(parts: &[&[u32]], universe: u32) -> RoaringBitmap {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    if total == 0 {
        return RoaringBitmap::new();
    }
    if (total as u64) * 256 < u64::from(universe) {
        let mut v: Vec<u32> = parts.iter().flat_map(|p| p.iter().copied()).collect();
        v.sort_unstable();
        return RoaringBitmap::from_sorted_iter(v).expect("distinct slots sort strictly");
    }
    let mut bytes = vec![0u8; universe.div_ceil(8) as usize];
    for p in parts {
        for &s in *p {
            bytes[(s >> 3) as usize] |= 1 << (s & 7);
        }
    }
    RoaringBitmap::from_lsb0_bytes(0, &bytes)
}

impl<K: Ord + Copy> SortedKeys<K> {
    fn from_sorted(entries: Vec<(K, u32)>) -> Self {
        let universe = entries.iter().map(|&(_, s)| s + 1).max().unwrap_or(0);
        let (keys, slots): (Vec<K>, Vec<u32>) = entries.into_iter().unzip();
        let mut pos = Vec::new();
        if slots.len() as u64 * 4 >= u64::from(universe) {
            pos = vec![NO_POS; universe as usize];
            for (i, &s) in slots.iter().enumerate() {
                pos[s as usize] = i as u32;
            }
        }
        Self {
            keys: keys.into(),
            slots: slots.into(),
            pos: pos.into(),
            universe,
            ..Self::default()
        }
    }

    /// Every entry in `(key, slot)` order: a merge of `base - removed` and `recent`.
    fn entries(&self) -> Vec<(K, u32)> {
        let n = self.keys.len() - self.removed.len() as usize + self.recent_keyed.len() as usize;
        let mut out = Vec::with_capacity(n);
        let mut base = self
            .keys
            .iter()
            .zip(self.slots.iter())
            .map(|(&k, &s)| (k, s))
            .filter(|&(_, s)| !self.removed.contains(s))
            .peekable();
        let mut recent = self
            .recent
            .iter()
            .flat_map(|(&k, bm)| bm.iter().map(move |s| (k, s)))
            .peekable();
        loop {
            let next = match (base.peek(), recent.peek()) {
                (Some(a), Some(b)) => {
                    if a <= b {
                        base.next()
                    } else {
                        recent.next()
                    }
                }
                (Some(_), None) => base.next(),
                (None, Some(_)) => recent.next(),
                (None, None) => return out,
            };
            out.extend(next);
        }
    }

    fn maybe_rebuild(&mut self) {
        let pending = self.recent_keyed.len() + self.removed.len();
        if pending > (self.keys.len() as u64 / 8).max(4096) {
            *self = Self::from_sorted(self.entries());
        }
    }

    /// `base[i..j]`: the base entries keyed in `(lo, hi)`, removed ones included.
    fn base_span(&self, lo: Bound<K>, hi: Bound<K>) -> (usize, usize) {
        let i = match lo {
            Bound::Unbounded => 0,
            Bound::Included(a) => self.keys.partition_point(|k| *k < a),
            Bound::Excluded(a) => self.keys.partition_point(|k| *k <= a),
        };
        let j = match hi {
            Bound::Unbounded => self.keys.len(),
            Bound::Included(b) => self.keys.partition_point(|k| *k <= b),
            Bound::Excluded(b) => self.keys.partition_point(|k| *k < b),
        };
        (i, j.max(i))
    }
}

impl<K: Ord + Copy> OrderedKeys<K> for SortedKeys<K> {
    /// Builds the base part from whichever of `base[i..j]` and its complement is shorter, then
    /// adds `recent` (see the `BTreeMap` implementation).
    fn range_slots(&self, keyed: &RoaringBitmap, lo: Bound<K>, hi: Bound<K>) -> RoaringBitmap {
        if empty_range(&lo, &hi) {
            return RoaringBitmap::new();
        }
        let (i, j) = self.base_span(lo, hi);
        let mut out = if j - i <= self.keys.len() - (j - i) {
            slots_bitmap(&[&self.slots[i..j]], self.universe) - &self.removed
        } else {
            // `keyed - recent_keyed` is exactly `base - removed`.
            let outside = slots_bitmap(&[&self.slots[..i], &self.slots[j..]], self.universe);
            (keyed - &self.recent_keyed) - outside
        };
        if !self.recent.is_empty() {
            out |= self.recent.range_slots(&self.recent_keyed, lo, hi);
        }
        out
    }

    /// Base candidates by `pos`, minus `removed`; candidates in `recent` by `recent_key`: one
    /// lookup each. Without `pos`, the range is built.
    fn probe_slots(
        &self,
        keyed: &RoaringBitmap,
        cand: &RoaringBitmap,
        lo: Bound<K>,
        hi: Bound<K>,
    ) -> RoaringBitmap {
        if empty_range(&lo, &hi) {
            return RoaringBitmap::new();
        }
        if self.pos.is_empty() && !self.keys.is_empty() {
            return cand & &self.range_slots(keyed, lo, hi);
        }
        let (i, j) = self.base_span(lo, hi);
        let (i, j) = (i as u32, j as u32);
        let mut out = if i < j {
            in_span(&self.pos, cand, i, j)
        } else {
            RoaringBitmap::new()
        };
        if !self.removed.is_empty() {
            out -= &self.removed;
        }
        if !self.recent.is_empty() {
            let in_recent = cand & &self.recent_keyed;
            if !in_recent.is_empty() {
                let range = (lo, hi);
                out |= RoaringBitmap::from_sorted_iter(
                    in_recent
                        .iter()
                        .filter(|s| self.recent_key.get(s).is_some_and(|k| range.contains(k))),
                )
                .expect("a filtered ascending iterator is strictly sorted");
            }
        }
        out
    }

    fn range_len(&self, lo: Bound<K>, hi: Bound<K>) -> u64 {
        if empty_range(&lo, &hi) {
            return 0;
        }
        let (i, j) = self.base_span(lo, hi);
        (j - i) as u64 + self.recent_keyed.len()
    }

    fn insert(&mut self, k: K, slot: u32) {
        OrderedKeys::insert(&mut self.recent, k, slot);
        self.recent_keyed.insert(slot);
        self.recent_key.insert(slot, k);
        self.maybe_rebuild();
    }

    fn remove(&mut self, k: K, slot: u32) {
        if self.recent_keyed.remove(slot) {
            OrderedKeys::remove(&mut self.recent, k, slot);
            self.recent_key.remove(&slot);
        } else {
            self.removed.insert(slot);
        }
        self.maybe_rebuild();
    }

    fn absorb(&mut self, d: &Self) {
        for (k, s) in d.entries() {
            OrderedKeys::insert(&mut self.recent, k, s);
            self.recent_keyed.insert(s);
            self.recent_key.insert(s, k);
        }
        self.maybe_rebuild();
    }

    fn remap(&mut self, map: &SlotMap<'_>) {
        let mut entries: Vec<(K, u32)> = self
            .entries()
            .into_iter()
            .filter_map(|(k, s)| map.slot(s).map(|s| (k, s)))
            .collect();
        if !map.ascending() {
            entries.sort_unstable();
        }
        *self = Self::from_sorted(entries);
    }

    fn fill_ranks(&self, ranks: &mut [u32]) {
        let mut r = 0usize;
        let mut prev = None;
        for (k, s) in self.entries() {
            if prev.is_some_and(|p| p != k) {
                r += 1;
            }
            prev = Some(k);
            if let Some(x) = ranks.get_mut(s as usize) {
                *x = rank(r);
            }
        }
    }
}
