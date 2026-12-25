//! Key-to-slots map of the keyword payload indexes.

use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;

use hashbrown::HashTable;
use hashbrown::hash_table::Entry;
use roaring::RoaringBitmap;

use super::field::SlotMap;

/// Pending changes below which no base is built.
const MIN_PENDING: usize = 4096;

/// The slots of one key.
#[derive(Debug, Clone, Copy)]
pub(super) enum KeySlots<'a> {
    Absent,
    One(u32),
    /// Not empty.
    Many(&'a RoaringBitmap),
}

impl KeySlots<'_> {
    pub(super) fn len(self) -> u64 {
        match self {
            Self::Absent => 0,
            Self::One(_) => 1,
            Self::Many(bm) => bm.len(),
        }
    }
}

/// One-slot keys as parallel arrays sorted by hash, 16 bytes per key plus its UTF-8 bytes. The
/// hashes are distinct.
#[derive(Debug, Clone, Default)]
struct Base {
    hashes: Arc<[u64]>,
    slots: Arc<[u32]>,
    /// `text[ends[i - 1]..ends[i]]` is key `i` (from 0 for the first).
    ends: Arc<[u32]>,
    text: Arc<str>,
}

impl Base {
    fn key(&self, i: usize) -> &str {
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.text[start as usize..self.ends[i] as usize]
    }

    /// The index of `key`, whose hash is `h`.
    fn find(&self, h: u64, key: &str) -> Option<usize> {
        find(&self.hashes, h).filter(|&i| self.key(i) == key)
    }
}

/// A [`Base`] under construction, filled by ascending hash.
struct BaseBuilder {
    hashes: Vec<u64>,
    slots: Vec<u32>,
    ends: Vec<u32>,
    text: String,
}

impl BaseBuilder {
    fn with_capacity(keys: usize, text: usize) -> Self {
        Self {
            hashes: Vec::with_capacity(keys),
            slots: Vec::with_capacity(keys),
            ends: Vec::with_capacity(keys),
            text: String::with_capacity(text),
        }
    }

    fn push(&mut self, h: u64, slot: u32, key: &str) {
        self.text.push_str(key);
        self.hashes.push(h);
        self.slots.push(slot);
        self.ends.push(self.text.len() as u32);
    }

    fn build(self) -> Base {
        Base {
            hashes: self.hashes.into(),
            slots: self.slots.into(),
            ends: self.ends.into(),
            text: self.text.into(),
        }
    }
}

/// `(string, slot)` entries. A key is either in the [`Base`], if it has one slot, or in `map`.
/// A key enters through `map`, moves to the base when that is next built if it has one slot then,
/// and moves back when it gets a second one.
///
/// The base is rebuilt by a linear merge once the changes since exceed
/// `max((base + map keys) / 8, MIN_PENDING)`.
#[derive(Debug, Clone)]
pub(super) struct KeywordKeys {
    hasher: RandomState,
    base: Base,
    /// Indexes of the base entries that are gone.
    removed: RoaringBitmap,
    map: HashTable<(String, RoaringBitmap)>,
    /// Keys added to `map` since the base was built.
    fresh: usize,
    /// False in a Delta layer, which a fold absorbs key by key.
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
            base: Base::default(),
            removed: RoaringBitmap::new(),
            map: HashTable::new(),
            fresh: 0,
            builds_base,
        }
    }

    pub(super) fn get(&self, key: &str) -> KeySlots<'_> {
        let h = self.hasher.hash_one(key);
        if let Some((_, bm)) = self.map.find(h, |(k, _)| k == key) {
            return KeySlots::Many(bm);
        }
        self.base_index(h, key)
            .map_or(KeySlots::Absent, |i| KeySlots::One(self.base.slots[i]))
    }

    /// The index of `key` in the base, unless its entry is gone.
    fn base_index(&self, h: u64, key: &str) -> Option<usize> {
        self.base
            .find(h, key)
            .filter(|&i| !self.removed.contains(i as u32))
    }

    /// Add `(key, slot)`.
    pub(super) fn insert(&mut self, key: &str, slot: u32) {
        self.entry(key).insert(slot);
        self.maybe_rebuild();
    }

    /// The slots of `key` in `map`, taken from the base if they are there.
    fn entry(&mut self, key: &str) -> &mut RoaringBitmap {
        let h = self.hasher.hash_one(key);
        let hasher = &self.hasher;
        let (base, removed) = (&self.base, &mut self.removed);
        let entry = self
            .map
            .entry(h, |(k, _)| k == key, |(k, _)| hasher.hash_one(k));
        let e = match entry {
            Entry::Occupied(e) => e,
            Entry::Vacant(e) => {
                self.fresh += 1;
                // `insert` is true for an entry that was not gone yet.
                let moved = base.find(h, key).filter(|&i| removed.insert(i as u32));
                let slots = moved.map(|i| base.slots[i]).into_iter().collect();
                e.insert((key.to_owned(), slots))
            }
        };
        &mut e.into_mut().1
    }

    /// Remove `(key, slot)`; no effect if it is not an entry.
    pub(super) fn remove(&mut self, key: &str, slot: u32) {
        let h = self.hasher.hash_one(key);
        if let Ok(mut e) = self.map.find_entry(h, |(k, _)| k == key) {
            let bm = &mut e.get_mut().1;
            bm.remove(slot);
            if bm.is_empty() {
                e.remove();
            }
        } else if let Some(i) = self.base_index(h, key)
            && self.base.slots[i] == slot
        {
            self.removed.insert(i as u32);
            self.maybe_rebuild();
        }
    }

    /// Add every entry of the Delta map `d`, whose slots have no entry here.
    pub(super) fn absorb(&mut self, d: &Self) {
        debug_assert!(d.base.slots.is_empty(), "a Delta layer builds no base");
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
        let mut next = BaseBuilder::with_capacity(self.base.slots.len(), self.base.text.len());
        for (h, s, k) in self.base_entries() {
            if let Some(s) = map.slot(s) {
                next.push(h, s, k);
            }
        }
        self.set_base(next);
    }

    /// Entries of the base that are not removed, by ascending hash.
    fn base_entries(&self) -> impl Iterator<Item = (u64, u32, &str)> {
        let b = &self.base;
        (0..b.slots.len())
            .filter(|&i| !self.removed.contains(i as u32))
            .map(|i| (b.hashes[i], b.slots[i], b.key(i)))
    }

    fn set_base(&mut self, next: BaseBuilder) {
        self.base = next.build();
        self.removed.clear();
    }

    fn maybe_rebuild(&mut self) {
        let pending = self.fresh + self.removed.len() as usize;
        if pending > MIN_PENDING && pending > (self.base.slots.len() + self.map.len()) / 8 {
            self.rebuild();
        }
    }

    /// Move the pending keys to the base after a bulk build.
    pub(super) fn settle(&mut self) {
        if self.fresh > MIN_PENDING {
            self.rebuild();
        }
    }

    /// Drop the entries that are gone from the base and merge the one-slot keys of `map` into it. A
    /// key stays in `map` if another key has its hash, or if the text of the base could pass
    /// `u32::MAX` bytes.
    fn rebuild(&mut self) {
        self.fresh = 0;
        if !self.builds_base {
            return;
        }
        let one_slot = self.map.iter().filter(|(_, bm)| bm.len() == 1);
        let mut add: Vec<(u64, u32, &str)> = one_slot
            .filter_map(|(k, bm)| Some((self.hasher.hash_one(k), bm.min()?, k.as_str())))
            .collect();
        add.sort_unstable();
        let added: usize = add.iter().map(|e| e.2.len()).sum();
        let mut room = u32::MAX as usize - self.base.text.len();
        let mut next = BaseBuilder::with_capacity(
            self.base.slots.len() + add.len(),
            self.base.text.len() + added.min(room),
        );
        let mut kept: Vec<u64> = Vec::new();
        let mut base = self.base_entries().peekable();
        for same in add.chunk_by(|a, b| a.0 == b.0) {
            let (h, slot, key) = same[0];
            while let Some((bh, bs, bk)) = base.next_if(|b| b.0 < h) {
                next.push(bh, bs, bk);
            }
            let taken = same.len() > 1 || base.peek().is_some_and(|b| b.0 == h);
            if taken || key.len() > room {
                kept.push(h);
            } else {
                room -= key.len();
                next.push(h, slot, key);
            }
        }
        for (bh, bs, bk) in base {
            next.push(bh, bs, bk);
        }
        let hasher = &self.hasher;
        self.map.retain(|(k, bm)| {
            bm.len() != 1 || (!kept.is_empty() && kept.binary_search(&hasher.hash_one(k)).is_ok())
        });
        self.map.shrink_to_fit(|(k, _)| hasher.hash_one(k));
        self.set_base(next);
    }

    /// Entries of the base, gone ones included, and keys of `map`.
    #[cfg(test)]
    pub(super) fn held(&self) -> (usize, usize) {
        (self.base.slots.len(), self.map.len())
    }

    /// Every entry, in no order.
    pub(super) fn entries(&self) -> impl Iterator<Item = (&str, u32)> {
        let map = self.map.iter();
        map.flat_map(|(k, bm)| bm.iter().map(move |s| (k.as_str(), s)))
            .chain(self.base_entries().map(|(_, s, k)| (k, s)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::{BTreeMap, BTreeSet};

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

    fn slots(k: &KeywordKeys, key: &str) -> Vec<u32> {
        match k.get(key) {
            KeySlots::Absent => vec![],
            KeySlots::One(s) => vec![s],
            KeySlots::Many(bm) => bm.iter().collect(),
        }
    }

    /// A base entry under another key's hash (forced here) neither answers for that key nor takes
    /// its slot: the key stays in the map until the entry is gone.
    #[test]
    fn a_colliding_key_stays_in_the_map() {
        let mut k = KeywordKeys::new(true);
        let mut base = BaseBuilder::with_capacity(1, 1);
        base.push(k.hasher.hash_one("b"), 0, "a");
        k.set_base(base);
        assert!(slots(&k, "b").is_empty());
        k.insert("b", 1);
        k.rebuild();
        assert!(matches!(k.get("b"), KeySlots::Many(_)));
        assert_eq!(slots(&k, "b"), [1]);
        k.removed.insert(0);
        k.rebuild();
        assert!(matches!(k.get("b"), KeySlots::One(1)));
        assert_eq!(k.entries().collect::<Vec<_>>(), [("b", 1)]);
    }

    /// A key has all of its slots in one place, so a repeated key's bitmap can be borrowed.
    #[test]
    fn a_key_moves_between_base_and_map() {
        let mut k = KeywordKeys::new(true);
        k.insert("a", 3);
        k.insert("b", 4);
        k.rebuild();
        assert!(k.map.is_empty());
        k.remove("a", 9);
        assert!(matches!(k.get("a"), KeySlots::One(3)));
        k.insert("a", 5);
        assert!(matches!(k.get("a"), KeySlots::Many(_)));
        assert_eq!(slots(&k, "a"), [3, 5]);
        k.rebuild();
        assert_eq!((k.base.slots.len(), k.map.len()), (1, 1));
        k.remove("a", 3);
        k.rebuild();
        assert!(matches!(k.get("a"), KeySlots::One(5)));
        assert_eq!(slots(&k, "a"), [5]);
        k.remove("a", 5);
        k.remove("b", 4);
        k.insert("b", 6);
        assert!(slots(&k, "a").is_empty());
        assert_eq!(slots(&k, "b"), [6]);
    }

    #[derive(Clone, Debug)]
    enum KeyOp {
        Insert(usize, u32),
        Remove(usize, u32),
        /// Remove a slot the key has.
        RemoveOwn(usize),
        Rebuild,
        /// Compact: keep these slots, in this order.
        Remap(Vec<u32>),
        /// Fold a Delta of these keys, on slots past every slot in use.
        Absorb(Vec<(usize, u32)>),
    }

    const KEYS: [&str; 9] = [
        "",
        "a",
        "aa",
        "ab",
        "b",
        "\u{0}",
        "\u{e9}",
        "\u{1F980}",
        "long key",
    ];
    const SLOTS: u32 = 40;

    fn key_ops() -> impl Strategy<Value = Vec<KeyOp>> {
        let key = || 0..KEYS.len();
        let slots: Vec<u32> = (0..SLOTS).collect();
        let live = (
            prop::sample::subsequence(slots, 0..=SLOTS as usize),
            any::<bool>(),
        );
        let live = live.prop_flat_map(|(live, sorted)| {
            if sorted {
                Just(live).boxed()
            } else {
                Just(live).prop_shuffle().boxed()
            }
        });
        let op = prop_oneof![
            6 => (key(), 0..SLOTS).prop_map(|(k, s)| KeyOp::Insert(k, s)),
            2 => (key(), 0..SLOTS).prop_map(|(k, s)| KeyOp::Remove(k, s)),
            4 => key().prop_map(KeyOp::RemoveOwn),
            4 => Just(KeyOp::Rebuild),
            1 => live.prop_map(KeyOp::Remap),
            1 => prop::collection::vec((key(), 0u32..6), 0..8).prop_map(KeyOp::Absorb),
        ];
        prop::collection::vec(op, 0..60)
    }

    proptest! {
        #![proptest_config(crate::util::proptest_cases(512))]

        /// Any sequence of writes, base builds, compactions and folds holds the entries of a
        /// map of sets, each key in one place.
        #[test]
        fn keys_match_a_map_of_sets(ops in key_ops()) {
            let mut k = KeywordKeys::new(true);
            let mut model: BTreeMap<&str, BTreeSet<u32>> = BTreeMap::new();
            for op in ops {
                match op {
                    KeyOp::Insert(i, s) => {
                        k.insert(KEYS[i], s);
                        model.entry(KEYS[i]).or_default().insert(s);
                    }
                    KeyOp::Remove(i, s) => {
                        k.remove(KEYS[i], s);
                        model.entry(KEYS[i]).or_default().remove(&s);
                    }
                    KeyOp::RemoveOwn(i) => {
                        if let Some(s) = model.entry(KEYS[i]).or_default().pop_last() {
                            k.remove(KEYS[i], s);
                        }
                    }
                    KeyOp::Rebuild => k.rebuild(),
                    KeyOp::Remap(live) => {
                        let len = model.values().flatten().max().map_or(0, |m| m + 1).max(SLOTS);
                        let mut old_to_new = vec![u32::MAX; len as usize];
                        for (new, &old) in live.iter().enumerate() {
                            old_to_new[old as usize] = new as u32;
                        }
                        k.remap(&SlotMap {
                            old_to_new: &old_to_new,
                            ascending: live.is_sorted(),
                        });
                        for set in model.values_mut() {
                            *set = set
                                .iter()
                                .map(|&s| old_to_new[s as usize])
                                .filter(|&s| s != u32::MAX)
                                .collect();
                        }
                    }
                    KeyOp::Absorb(rows) => {
                        let from = model.values().flatten().max().map_or(0, |m| m + 1);
                        let mut d = KeywordKeys::new(false);
                        for (i, s) in rows {
                            d.insert(KEYS[i], from + s);
                            model.entry(KEYS[i]).or_default().insert(from + s);
                        }
                        d.settle();
                        k.absorb(&d);
                    }
                }
                model.retain(|_, set| !set.is_empty());
                for key in KEYS {
                    let want: Vec<u32> = model.get(key).into_iter().flatten().copied().collect();
                    prop_assert_eq!(k.get(key).len(), want.len() as u64);
                    prop_assert_eq!(slots(&k, key), want, "{:?}", key);
                }
                let mut got: Vec<_> = k.entries().collect();
                got.sort_unstable();
                let want: Vec<_> =
                    model.iter().flat_map(|(k, v)| v.iter().map(move |&s| (*k, s))).collect();
                prop_assert_eq!(got, want);
            }
        }

        /// `find` equals a binary search on any strictly ascending hashes.
        #[test]
        fn find_matches_binary_search(
            hashes in prop::collection::btree_set(
                prop_oneof![any::<u64>(), 0u64..64, (u64::MAX - 64)..=u64::MAX, (1u64 << 63)..(1 << 63) + 99],
                0..200,
            ),
            other: u64,
        ) {
            let v: Vec<u64> = hashes.into_iter().collect();
            let near = v.iter().flat_map(|&h| [h, h.wrapping_sub(1), h.wrapping_add(1)]);
            for q in near.chain([other]) {
                prop_assert_eq!(find(&v, q), v.binary_search(&q).ok());
            }
        }
    }
}
