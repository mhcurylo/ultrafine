//! Key-to-slots map of the keyword payload indexes.

use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;

use hashbrown::HashTable;
use hashbrown::hash_table::Entry;
use roaring::RoaringBitmap;

use super::field::SlotMap;

/// Pending changes below which no base is built.
const MIN_PENDING: usize = 4096;

/// The slots of one key. The key's slots are exactly `sure`, plus `maybe` if the value stored in
/// that slot is the key: `maybe` matched by hash alone.
#[derive(Clone, Copy)]
pub(super) struct KeySlots<'a> {
    pub sure: Option<&'a RoaringBitmap>,
    pub maybe: Option<u32>,
}

impl KeySlots<'_> {
    /// An upper bound on the key's slots.
    pub(super) fn len(&self) -> u64 {
        self.sure.map_or(0, RoaringBitmap::len) + u64::from(self.maybe.is_some())
    }
}

/// `(string, slot)` entries. Keys held by one slot go to a base of parallel arrays sorted by
/// hash, 12 bytes per key and without the string; every other key, and every entry added since
/// the base was built, is in `map` with its string.
///
/// Every entry is in exactly one of `base - removed` and `map`. The hashes in the base are
/// distinct, so a lookup yields at most one slot whose stored value must be compared to the key.
/// A key can have one slot in the base and others in `map`.
///
/// The base is rebuilt by a linear merge once the changes since exceed
/// `max((base + map keys) / 8, MIN_PENDING)`.
#[derive(Debug, Clone)]
pub(super) struct KeywordKeys {
    hasher: RandomState,
    hashes: Arc<[u64]>,
    slots: Arc<[u32]>,
    /// Slots whose base entries are gone.
    removed: RoaringBitmap,
    map: HashTable<(String, RoaringBitmap)>,
    /// Keys added to `map` since the base was built.
    fresh: usize,
    /// False in a Delta layer: absorbing one needs the string of every key.
    builds_base: bool,
}

/// The index of `h` in `hashes`, strictly ascending and close to uniform over `u64`: two
/// interpolation steps, then a gallop from there. Correct for any ascending input.
fn find(hashes: &[u64], h: u64) -> Option<usize> {
    let n = hashes.len();
    if n == 0 {
        return None;
    }
    let scale = |x: u64| ((u128::from(x) * n as u128) >> 64) as usize;
    let mut i = scale(h);
    let at = hashes[i];
    i = if at <= h {
        (i + scale(h - at)).min(n - 1)
    } else {
        i.saturating_sub(scale(at - h))
    };
    // Bracket: every index below `lo` holds a hash `< h`, every index from `hi` on one `> h`.
    let (mut lo, mut hi) = (0, n);
    let mut step = 4;
    if hashes[i] < h {
        lo = i + 1;
        while lo + step < n {
            if hashes[lo + step] > h {
                hi = lo + step;
                break;
            }
            lo += step;
            step *= 2;
        }
    } else {
        hi = i + 1;
        while hi > step {
            if hashes[hi - 1 - step] < h {
                lo = hi - step;
                break;
            }
            hi -= step;
            step *= 2;
        }
    }
    hashes[lo..hi].binary_search(&h).ok().map(|j| lo + j)
}

impl KeywordKeys {
    pub(super) fn new(builds_base: bool) -> Self {
        Self {
            hasher: RandomState::new(),
            hashes: Vec::new().into(),
            slots: Vec::new().into(),
            removed: RoaringBitmap::new(),
            map: HashTable::new(),
            fresh: 0,
            builds_base,
        }
    }

    pub(super) fn get(&self, key: &str) -> KeySlots<'_> {
        let h = self.hasher.hash_one(key);
        KeySlots {
            sure: self.map.find(h, |(k, _)| k == key).map(|(_, bm)| bm),
            maybe: find(&self.hashes, h)
                .map(|i| self.slots[i])
                .filter(|&s| !self.removed.contains(s)),
        }
    }

    /// Add `(key, slot)`, which is not an entry.
    pub(super) fn insert(&mut self, key: &str, slot: u32) {
        self.entry(key).insert(slot);
        self.maybe_rebuild();
    }

    fn entry(&mut self, key: &str) -> &mut RoaringBitmap {
        let hasher = &self.hasher;
        let entry = self.map.entry(
            hasher.hash_one(key),
            |(k, _)| k == key,
            |(k, _)| hasher.hash_one(k),
        );
        let e = match entry {
            Entry::Occupied(e) => e,
            Entry::Vacant(e) => {
                self.fresh += 1;
                e.insert((key.to_owned(), RoaringBitmap::new()))
            }
        };
        &mut e.into_mut().1
    }

    /// Remove `(key, slot)`. The caller removes every key of `slot` before it adds another: a
    /// base entry is dropped by slot.
    pub(super) fn remove(&mut self, key: &str, slot: u32) {
        let h = self.hasher.hash_one(key);
        if let Ok(mut e) = self.map.find_entry(h, |(k, _)| k == key)
            && e.get_mut().1.remove(slot)
        {
            if e.get().1.is_empty() {
                e.remove();
            }
            return;
        }
        if !self.hashes.is_empty() {
            self.removed.insert(slot);
            self.maybe_rebuild();
        }
    }

    /// Add every entry of the Delta map `d`, whose slots have no entry here.
    pub(super) fn absorb(&mut self, d: &Self) {
        debug_assert!(d.hashes.is_empty(), "a Delta layer builds no base");
        for (k, b) in &d.map {
            *self.entry(k) |= b;
        }
        self.maybe_rebuild();
    }

    pub(super) fn remap(&mut self, map: &SlotMap<'_>) {
        for (_, bm) in &mut self.map {
            *bm = map.bitmap(bm);
        }
        self.map.retain(|(_, bm)| !bm.is_empty());
        let (hashes, slots): (Vec<u64>, Vec<u32>) = self
            .base()
            .filter_map(|(h, s)| map.slot(s).map(|s| (h, s)))
            .unzip();
        self.set_base(hashes, slots);
    }

    /// Entries of the base that are not removed, by ascending hash.
    fn base(&self) -> impl Iterator<Item = (u64, u32)> + '_ {
        self.hashes
            .iter()
            .copied()
            .zip(self.slots.iter().copied())
            .filter(|(_, s)| !self.removed.contains(*s))
    }

    fn set_base(&mut self, hashes: Vec<u64>, slots: Vec<u32>) {
        self.hashes = hashes.into();
        self.slots = slots.into();
        self.removed.clear();
    }

    fn maybe_rebuild(&mut self) {
        let pending = self.fresh + self.removed.len() as usize;
        if pending > MIN_PENDING && pending > (self.hashes.len() + self.map.len()) / 8 {
            self.rebuild();
        }
    }

    /// Move the pending keys to the base after a bulk build.
    pub(super) fn settle(&mut self) {
        if self.fresh > MIN_PENDING {
            self.rebuild();
        }
    }

    /// Merge the one-slot keys of `map` into the base. A key whose hash the base or another such
    /// key has stays in `map`.
    fn rebuild(&mut self) {
        self.fresh = 0;
        if !self.builds_base {
            return;
        }
        let mut add: Vec<(u64, u32)> = self
            .map
            .iter()
            .filter(|(_, bm)| bm.len() == 1)
            .filter_map(|(k, bm)| Some((self.hasher.hash_one(k), bm.min()?)))
            .collect();
        add.sort_unstable();
        let n = self.hashes.len() + add.len();
        let (mut hashes, mut slots) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut kept: Vec<u64> = Vec::new();
        let mut base = self.base().peekable();
        for same in add.chunk_by(|a, b| a.0 == b.0) {
            let (h, slot) = same[0];
            while let Some((bh, bs)) = base.next_if(|b| b.0 < h) {
                hashes.push(bh);
                slots.push(bs);
            }
            if same.len() > 1 || base.peek().is_some_and(|b| b.0 == h) {
                kept.push(h);
            } else {
                hashes.push(h);
                slots.push(slot);
            }
        }
        for (bh, bs) in base {
            hashes.push(bh);
            slots.push(bs);
        }
        let hasher = &self.hasher;
        self.map.retain(|(k, bm)| {
            bm.len() != 1 || (!kept.is_empty() && kept.binary_search(&hasher.hash_one(k)).is_ok())
        });
        self.map.shrink_to_fit(|(k, _)| hasher.hash_one(k));
        self.set_base(hashes, slots);
    }

    /// Slots of the base entries, whose strings only the payloads hold.
    pub(super) fn base_slots(&self) -> impl Iterator<Item = u32> + '_ {
        self.base().map(|(_, s)| s)
    }

    /// The keys that have their string here, with their slots.
    pub(super) fn named(&self) -> impl Iterator<Item = (&str, &RoaringBitmap)> {
        self.map.iter().map(|(k, bm)| (k.as_str(), bm))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_is_exact_on_uniform_and_clustered_hashes() {
        let mut x = 5u64;
        let mut uniform: Vec<u64> = (0..5000)
            .map(|_| {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(11);
                x ^ (x >> 29)
            })
            .collect();
        uniform.sort_unstable();
        uniform.dedup();
        let clustered: Vec<u64> = (0..3000).map(|i| i * 3).chain([u64::MAX - 1]).collect();
        for hashes in [uniform, clustered, vec![7], vec![0, u64::MAX], vec![]] {
            for (i, &h) in hashes.iter().enumerate() {
                assert_eq!(find(&hashes, h), Some(i));
                for q in [h.wrapping_sub(1), h.wrapping_add(1)] {
                    assert_eq!(find(&hashes, q), hashes.binary_search(&q).ok());
                }
            }
            for q in [0, 1, u64::MAX / 2, u64::MAX] {
                assert_eq!(find(&hashes, q), hashes.binary_search(&q).ok());
            }
        }
    }

    /// Keys whose hashes collide (forced here by a base entry under another key's hash) are
    /// never merged: the lookup reports the slot as unverified, and the key keeps its string.
    #[test]
    fn a_colliding_key_stays_in_the_map() {
        let mut k = KeywordKeys::new(true);
        let h = k.hasher.hash_one("b");
        k.set_base(vec![h], vec![0]);
        k.insert("b", 1);
        k.rebuild();
        let got = k.get("b");
        assert_eq!(got.maybe, Some(0));
        assert_eq!(got.sure.map(|b| b.iter().collect()), Some(vec![1]));
        assert_eq!(got.len(), 2);
        k.remove("b", 0);
        k.rebuild();
        assert_eq!(k.get("b").maybe, Some(1));
        assert!(k.get("b").sure.is_none());
    }
}
