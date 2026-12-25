//! The id index: id → slot and doc id → slots, as tables of slot numbers.
//!
//! The keys stay in `slot_to_id` / `slot_to_doc_id`; an entry stores only slots, and the key is
//! read back through them (hash on insert, compare on lookup). So the index holds no copies, and
//! building it hashes each live id once without allocating.
//!
//! A shared Main keeps the entries of slots deleted later. A deleted slot keeps its id, so an id
//! lookup in Main also checks the tombstone; a delete clears the doc id, so a doc lookup finds no
//! match there.
//!
//! [`LazyIds`] keeps a Main [`IdIndex`], built on first use (a store that only searches never
//! builds it), and two Delta tables (`frozen` while a fold builds the next Main, `active`).
//! A write changes Main in place while no other version shares it, and otherwise goes to
//! `active`, whose `SHARDS` copy-on-write shards make a write to a shared table copy one shard.
//! An id has at most one live slot, so a lookup may search the layers in any order.
//!
//! Hashing is std's `RandomState` (SipHash, seeded per process): ids are often user-controlled,
//! so the tables must stay HashDoS-resistant. All layers share one hasher, so a lookup hashes
//! once. Hashes live only in memory, never on disk.

use crate::record_id::RecordId;
use crate::util::bitset::ChunkedBitset;
use crate::util::cow_vec::ChunkedVec;
use std::hash::{BuildHasher, RandomState};
use std::sync::{Arc, OnceLock};

use hashbrown::HashTable;

/// `slot_to_id`; a deleted slot keeps its id.
type Ids = ChunkedVec<RecordId>;
/// `slot_to_doc_id`; `None` once deleted.
type Docs = ChunkedVec<Option<String>>;

fn doc_at(docs: &Docs, slot: u32) -> Option<&str> {
    docs.get(slot as usize).and_then(|s| s.as_deref())
}

/// The doc id of a slot in a doc entry that holds only live slots.
fn doc_key(docs: &Docs, slot: u32) -> &str {
    doc_at(docs, slot).expect("indexed slot has a doc id")
}

/// A bucket hash for an entry whose key is gone: a resize cannot rehash it, and any bucket
/// serves, as a probe only needs full buckets to continue past it.
fn spread(slot: u32) -> u64 {
    u64::from(slot).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn id_hash(hasher: &RandomState, ids: &Ids, s: u32) -> u64 {
    hasher.hash_one(ids[s as usize])
}

fn doc_hash(hasher: &RandomState, docs: &Docs, v: &[u32]) -> u64 {
    v.iter()
        .find_map(|&s| doc_at(docs, s))
        .map_or_else(|| spread(v[0]), |d| hasher.hash_one(d))
}

/// One table pair. Entries of deleted slots may remain (Main only); no lookup matches them.
#[derive(Clone, Default)]
pub(super) struct IdIndex {
    /// Slots below `len` were indexed when this table was built or folded.
    len: usize,
    ids: HashTable<u32>,
    /// Slots of each doc id, found through any of them still live.
    docs: HashTable<Vec<u32>>,
    /// Number of distinct `doc_id`s owning more than one slot at build time.
    multi_slot_docs: usize,
}

impl IdIndex {
    /// Index every live slot below `len`.
    fn build(
        hasher: &RandomState,
        len: usize,
        ids: &Ids,
        docs: &Docs,
        tombstones: &ChunkedBitset,
    ) -> Self {
        let mut ix = Self {
            len,
            ids: HashTable::with_capacity(len - tombstones.count_ones_range(0..len)),
            ..Self::default()
        };
        for slot in (0..len).filter(|&s| !tombstones.get(s)) {
            let doc_len = ix.insert(hasher, slot as u32, ids, docs);
            ix.multi_slot_docs += usize::from(doc_len == Some(2));
        }
        ix
    }

    fn slot(&self, h: u64, id: RecordId, ids: &Ids, tombstones: &ChunkedBitset) -> Option<u32> {
        self.ids
            .find(h, |&s| ids[s as usize] == id && !tombstones.get(s as usize))
            .copied()
    }

    /// The doc's entry; may hold deleted slots.
    fn doc_slots(&self, h: u64, doc: &str, docs: &Docs) -> &[u32] {
        self.docs
            .find(h, |v| v.iter().any(|&s| doc_at(docs, s) == Some(doc)))
            .map_or(&[], Vec::as_slice)
    }

    /// Index live `s`; returns the length of its doc's entry after, if it has a doc id.
    fn insert(&mut self, hasher: &RandomState, s: u32, ids: &Ids, docs: &Docs) -> Option<usize> {
        let h = id_hash(hasher, ids, s);
        self.ids.insert_unique(h, s, |&o| id_hash(hasher, ids, o));
        let doc = doc_at(docs, s)?;
        let h = hasher.hash_one(doc);
        match self
            .docs
            .find_mut(h, |v| v.iter().any(|&o| doc_at(docs, o) == Some(doc)))
        {
            Some(v) => {
                v.push(s);
                Some(v.len())
            }
            None => {
                self.docs
                    .insert_unique(h, vec![s], |v| doc_hash(hasher, docs, v));
                Some(1)
            }
        }
    }

    /// Unindex live `s` (doc id still in place); false if this table does not hold it.
    fn remove(&mut self, hasher: &RandomState, s: u32, ids: &Ids, docs: &Docs) -> bool {
        let h = id_hash(hasher, ids, s);
        let Ok(e) = self.ids.find_entry(h, |&o| o == s) else {
            return false;
        };
        e.remove();
        if let Some(doc) = doc_at(docs, s) {
            let h = hasher.hash_one(doc);
            if let Ok(mut e) = self.docs.find_entry(h, |v| v.contains(&s)) {
                e.get_mut().retain(|&o| o != s);
                if e.get().is_empty() {
                    e.remove();
                }
            }
        }
        true
    }

    /// This table plus `delta`'s entries, covering slots below `len`. Copies the tables and
    /// hashes only `delta`'s keys and the entries a resize moves.
    fn extended(
        &self,
        hasher: &RandomState,
        delta: &DeltaIds,
        len: usize,
        ids: &Ids,
        docs: &Docs,
    ) -> Self {
        let mut out = self.clone();
        out.len = len;
        out.ids.reserve(delta.len, |&o| id_hash(hasher, ids, o));
        for shard in delta.ids.0.iter() {
            for &s in shard.iter() {
                let h = id_hash(hasher, ids, s);
                out.ids.insert_unique(h, s, |&o| id_hash(hasher, ids, o));
            }
        }
        for shard in delta.docs.0.iter() {
            for v in shard.iter() {
                let doc = doc_key(docs, v[0]);
                let h = hasher.hash_one(doc);
                match out
                    .docs
                    .find_mut(h, |m| m.iter().any(|&s| doc_at(docs, s) == Some(doc)))
                {
                    Some(m) => m.extend_from_slice(v),
                    None => {
                        out.docs
                            .insert_unique(h, v.clone(), |m| doc_hash(hasher, docs, m));
                    }
                }
            }
        }
        out
    }
}

const SHARDS: usize = 64;

/// Bits 40..46 pick the shard: hashbrown takes bucket indices from the low bits and control
/// bytes from the top 7, so a shard's entries still spread over both.
fn shard(h: u64) -> usize {
    (h >> 40) as usize & (SHARDS - 1)
}

#[derive(Clone)]
struct Shards<T>(Arc<[Arc<HashTable<T>>; SHARDS]>);

impl<T> Default for Shards<T> {
    fn default() -> Self {
        Self(Arc::new(std::array::from_fn(
            |_| Arc::new(HashTable::new()),
        )))
    }
}

impl<T: Clone> Shards<T> {
    fn get(&self, h: u64) -> &HashTable<T> {
        &self.0[shard(h)]
    }

    fn get_mut(&mut self, h: u64) -> &mut HashTable<T> {
        Arc::make_mut(&mut Arc::make_mut(&mut self.0)[shard(h)])
    }
}

/// One Delta layer; every entry is live (deletes remove theirs).
#[derive(Clone, Default)]
struct DeltaIds {
    ids: Shards<u32>,
    /// Live slots of each doc id, found through the first.
    docs: Shards<Vec<u32>>,
    len: usize,
}

impl DeltaIds {
    fn slot(&self, h: u64, id: RecordId, ids: &Ids) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        self.ids.get(h).find(h, |&s| ids[s as usize] == id).copied()
    }

    fn doc_slots(&self, h: u64, doc: &str, docs: &Docs) -> &[u32] {
        if self.len == 0 {
            return &[];
        }
        self.docs
            .get(h)
            .find(h, |v| doc_at(docs, v[0]) == Some(doc))
            .map_or(&[], Vec::as_slice)
    }

    fn insert(&mut self, hasher: &RandomState, s: u32, ids: &Ids, docs: &Docs) {
        let h = id_hash(hasher, ids, s);
        self.ids
            .get_mut(h)
            .insert_unique(h, s, |&o| id_hash(hasher, ids, o));
        self.len += 1;
        if let Some(doc) = doc_at(docs, s) {
            let h = hasher.hash_one(doc);
            let t = self.docs.get_mut(h);
            match t.find_mut(h, |v| doc_key(docs, v[0]) == doc) {
                Some(v) => v.push(s),
                None => {
                    t.insert_unique(h, vec![s], |v| hasher.hash_one(doc_key(docs, v[0])));
                }
            }
        }
    }

    /// Remove live `s` (doc id still in place); false if this layer does not hold it.
    fn remove(&mut self, hasher: &RandomState, s: u32, ids: &Ids, docs: &Docs) -> bool {
        if self.len == 0 {
            return false;
        }
        let h = id_hash(hasher, ids, s);
        if self.ids.get(h).find(h, |&o| o == s).is_none() {
            return false;
        }
        if let Ok(e) = self.ids.get_mut(h).find_entry(h, |&o| o == s) {
            e.remove();
        }
        self.len -= 1;
        if let Some(doc) = doc_at(docs, s) {
            let h = hasher.hash_one(doc);
            if let Ok(mut e) = self
                .docs
                .get_mut(h)
                .find_entry(h, |v| doc_key(docs, v[0]) == doc)
            {
                // Dropping any one slot keeps the key: the rest carry the same doc id.
                e.get_mut().retain(|&o| o != s);
                if e.get().is_empty() {
                    e.remove();
                }
            }
        }
        true
    }
}

/// Main plus Delta id tables (see the module docs). Mutations reach it before changing a slot's
/// doc id or tombstone, and renumbering slots resets it.
#[derive(Clone)]
pub(super) struct LazyIds {
    hasher: RandomState,
    /// Replaced by a fold or a reset. While unbuilt it is shared only by versions with equal
    /// slot columns (a write builds it first).
    main: Arc<OnceLock<IdIndex>>,
    /// Entries frozen for the fold in progress (or one that gave up); else empty.
    frozen: DeltaIds,
    active: DeltaIds,
    /// The slot count when `active` was last frozen.
    active_base: usize,
    /// Doc ids with more than one live slot over every layer, counted from the first mutation.
    multi_slot_docs: Option<usize>,
    /// [`Self::doc_ids_unique`] until the first mutation.
    unique_doc_ids: bool,
}

impl LazyIds {
    /// Unbuilt tables over columns in which `unique_doc_ids` says whether no doc id has two live
    /// slots.
    pub(super) fn new(unique_doc_ids: bool) -> Self {
        Self {
            hasher: RandomState::new(),
            main: Arc::new(OnceLock::new()),
            frozen: DeltaIds::default(),
            active: DeltaIds::default(),
            active_base: 0,
            multi_slot_docs: None,
            unique_doc_ids,
        }
    }

    fn main(&self, ids: &Ids, docs: &Docs, tombstones: &ChunkedBitset) -> &IdIndex {
        self.main.get_or_init(|| {
            debug_assert_eq!(self.frozen.len + self.active.len, 0);
            IdIndex::build(&self.hasher, ids.len(), ids, docs, tombstones)
        })
    }

    /// Build Main if needed. Main is shared with the version a write derives from, so a writer
    /// calls this on its snapshot to keep the build outside the publish lock.
    pub(super) fn warm(&self, ids: &Ids, docs: &Docs, tombstones: &ChunkedBitset) {
        self.main(ids, docs, tombstones);
    }

    /// Build Main if needed and start counting; every mutation calls this first.
    fn ensure(&mut self, ids: &Ids, docs: &Docs, tombstones: &ChunkedBitset) {
        if self.multi_slot_docs.is_none() {
            let m = self.main(ids, docs, tombstones);
            self.multi_slot_docs = Some(m.multi_slot_docs);
        }
    }

    /// Main, if no other version shares it.
    fn main_mut(&mut self) -> Option<&mut IdIndex> {
        Arc::get_mut(&mut self.main).and_then(OnceLock::get_mut)
    }

    /// Live slot of `id`.
    pub(super) fn slot(
        &self,
        id: RecordId,
        ids: &Ids,
        docs: &Docs,
        tombstones: &ChunkedBitset,
    ) -> Option<usize> {
        let main = self.main(ids, docs, tombstones);
        let h = self.hasher.hash_one(id);
        main.slot(h, id, ids, tombstones)
            .or_else(|| self.active.slot(h, id, ids))
            .or_else(|| self.frozen.slot(h, id, ids))
            .map(|s| s as usize)
    }

    /// Live slots sharing `doc`, in no particular order.
    fn doc_slots_unordered<'a>(
        &'a self,
        doc: &'a str,
        ids: &Ids,
        docs: &'a Docs,
        tombstones: &ChunkedBitset,
    ) -> impl Iterator<Item = u32> + 'a {
        let main = self.main(ids, docs, tombstones);
        let h = self.hasher.hash_one(doc);
        main.doc_slots(h, doc, docs)
            .iter()
            .copied()
            .filter(move |&s| doc_at(docs, s) == Some(doc))
            .chain(self.frozen.doc_slots(h, doc, docs).iter().copied())
            .chain(self.active.doc_slots(h, doc, docs).iter().copied())
    }

    /// Live slots sharing `doc`, ascending.
    pub(super) fn doc_slots(
        &self,
        doc: &str,
        ids: &Ids,
        docs: &Docs,
        tombstones: &ChunkedBitset,
    ) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .doc_slots_unordered(doc, ids, docs, tombstones)
            .collect();
        v.sort_unstable();
        v
    }

    /// Index `slot`, whose id and doc id are in place; its id has no other live slot.
    pub(super) fn insert(
        &mut self,
        slot: usize,
        ids: &Ids,
        docs: &Docs,
        tombstones: &ChunkedBitset,
    ) {
        self.ensure(ids, docs, tombstones);
        if slot < self.main(ids, docs, tombstones).len {
            // The build `ensure` just ran already saw this slot.
            return;
        }
        let s = u32::try_from(slot).expect("insert_slot keeps slots below u32::MAX");
        let others = doc_at(docs, s).map(|doc| {
            self.doc_slots_unordered(doc, ids, docs, tombstones)
                .filter(|&o| o != s)
                .count()
        });
        let hasher = self.hasher.clone();
        match self.main_mut() {
            Some(main) => {
                main.insert(&hasher, s, ids, docs);
            }
            None => self.active.insert(&hasher, s, ids, docs),
        }
        *self.multi_slot_docs.as_mut().expect("ensured") += usize::from(others == Some(1));
    }

    /// Unindex live `slot`, whose doc id is still in place.
    pub(super) fn remove(
        &mut self,
        slot: usize,
        ids: &Ids,
        docs: &Docs,
        tombstones: &ChunkedBitset,
    ) {
        self.ensure(ids, docs, tombstones);
        let s = slot as u32;
        let n =
            doc_at(docs, s).map(|doc| self.doc_slots_unordered(doc, ids, docs, tombstones).count());
        let hasher = self.hasher.clone();
        if !self.active.remove(&hasher, s, ids, docs) && !self.frozen.remove(&hasher, s, ids, docs)
        {
            // A shared Main keeps the entry; it no longer matches.
            if let Some(main) = self.main_mut() {
                main.remove(&hasher, s, ids, docs);
            }
        }
        *self.multi_slot_docs.as_mut().expect("ensured") -= usize::from(n == Some(2));
    }

    /// Entries in the Delta layers.
    pub(super) fn delta_len(&self) -> usize {
        self.frozen.len + self.active.len
    }

    /// Start a fold: `active` becomes frozen, with `n_slots` the current slot count. False when
    /// there is nothing to fold. A frozen layer left by a fold that gave up stays and is folded
    /// with the rest.
    pub(super) fn freeze(&mut self, n_slots: usize) -> bool {
        if self.multi_slot_docs.is_none() || self.active.len == 0 {
            return self.frozen.len > 0;
        }
        if self.frozen.len == 0 {
            self.frozen = std::mem::take(&mut self.active);
            self.active_base = n_slots;
        }
        true
    }

    /// The Main a fold installs: Main plus the frozen layer, from a version taken after
    /// [`Self::freeze`].
    pub(super) fn build_next_main(
        &self,
        ids: &Ids,
        docs: &Docs,
        tombstones: &ChunkedBitset,
    ) -> FoldedIds {
        let main = self.main(ids, docs, tombstones);
        FoldedIds {
            from: Arc::clone(&self.main),
            base: self.active_base,
            main: main.extended(&self.hasher, &self.frozen, self.active_base, ids, docs),
        }
    }

    /// Replace Main and the frozen layer with `next`, unless a reset or another fold came first.
    /// While `next` exists it shares Main, so no write changed Main in place meanwhile.
    pub(super) fn install_main(&mut self, next: FoldedIds) -> bool {
        if !Arc::ptr_eq(&self.main, &next.from) || self.active_base != next.base {
            return false;
        }
        self.main = Arc::new(OnceLock::from(next.main));
        self.frozen = DeltaIds::default();
        true
    }

    /// No doc id has two live slots, so `dedup_by_doc_id` keeps every hit.
    pub(super) fn doc_ids_unique(&self) -> bool {
        self.multi_slot_docs.map_or(self.unique_doc_ids, |n| n == 0)
    }

    /// Drop every table (slots were renumbered or cleared); the next use rebuilds Main.
    pub(super) fn reset(&mut self, unique_doc_ids: bool) {
        *self = Self::new(unique_doc_ids);
    }

    #[cfg(test)]
    pub(super) fn is_built(&self) -> bool {
        self.main.get().is_some()
    }
}

/// A Main built by [`LazyIds::build_next_main`], waiting for [`LazyIds::install_main`].
pub(super) struct FoldedIds {
    from: Arc<OnceLock<IdIndex>>,
    base: usize,
    main: IdIndex,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use proptest::prelude::*;

    use super::*;

    /// The arrays a store keeps and the layered index over them.
    struct Model {
        ids: ChunkedVec<RecordId>,
        docs: ChunkedVec<Option<String>>,
        dead: ChunkedBitset,
        index: LazyIds,
        /// A fold in flight: built from the arrays as they were when it froze.
        fold: Option<FoldedIds>,
    }

    impl Default for Model {
        fn default() -> Self {
            Self {
                ids: ChunkedVec::new(),
                docs: ChunkedVec::new(),
                dead: ChunkedBitset::default(),
                index: LazyIds::new(true),
                fold: None,
            }
        }
    }

    /// The first use builds Main from arrays that hold the new slot already. A second freeze keeps
    /// a frozen layer whose fold gave up, and the writes since stay found.
    #[test]
    fn insert_as_the_first_use_and_freeze_over_a_frozen_layer() {
        let mut m = Model::default();
        m.ids.push(1.into());
        m.docs.push(Some("d1".into()));
        m.dead.push(false);
        m.index.insert(0, &m.ids, &m.docs, &m.dead);
        m.check();
        let reader = m.index.clone();
        m.upsert(2, Some("d1".into()));
        assert!(m.index.freeze(m.ids.len()));
        m.upsert(3, None);
        assert!(m.index.freeze(m.ids.len()));
        m.upsert(4, Some("d4".into()));
        m.check();
        drop(reader);
    }

    impl Model {
        fn slot_of(&self, id: u64) -> Option<usize> {
            self.index
                .slot(id.into(), &self.ids, &self.docs, &self.dead)
        }

        fn delete(&mut self, slot: usize) {
            self.index.remove(slot, &self.ids, &self.docs, &self.dead);
            self.dead.set(slot, true);
            self.docs.set(slot, None);
        }

        /// Upsert in `register_pushed_slot`'s order: lookup, columns, then insert.
        fn upsert(&mut self, id: u64, doc: Option<String>) {
            if let Some(old) = self.slot_of(id) {
                self.delete(old);
            }
            self.ids.push(id.into());
            self.docs.push(doc);
            self.dead.push(false);
            let slot = self.ids.len() - 1;
            self.index.insert(slot, &self.ids, &self.docs, &self.dead);
        }

        fn freeze(&mut self) {
            if self.fold.is_none() && self.index.freeze(self.ids.len()) {
                self.fold = Some(
                    self.index
                        .build_next_main(&self.ids, &self.docs, &self.dead),
                );
            }
        }

        /// What a scan of the arrays says: id → slot, doc → slots in order.
        fn truth(&self) -> (HashMap<RecordId, usize>, HashMap<&str, Vec<u32>>) {
            let mut ids = HashMap::new();
            let mut docs: HashMap<&str, Vec<u32>> = HashMap::new();
            for slot in (0..self.ids.len()).filter(|&s| !self.dead.get(s)) {
                assert_eq!(ids.insert(self.ids[slot], slot), None);
                if let Some(d) = self.docs[slot].as_deref() {
                    docs.entry(d).or_default().push(slot as u32);
                }
            }
            (ids, docs)
        }

        fn check(&self) {
            let (ids, docs) = self.truth();
            for id in 0..8 {
                let d = format!("d{id}");
                assert_eq!(self.slot_of(id), ids.get(&id.into()).copied(), "id {id}");
                let got = self.index.doc_slots(&d, &self.ids, &self.docs, &self.dead);
                assert_eq!(
                    got,
                    docs.get(d.as_str()).cloned().unwrap_or_default(),
                    "doc {d}"
                );
            }
            assert_eq!(self.index.doc_ids_unique(), self.unique());
        }

        fn unique(&self) -> bool {
            self.truth().1.values().all(|v| v.len() == 1)
        }
    }

    #[derive(Debug, Clone)]
    enum Op {
        Upsert(u8, Option<u8>),
        Delete(u8),
        /// Drop the index: the next operation rebuilds Main from the arrays.
        Forget,
        /// Freeze the active layer and build the next Main from the arrays as they are now.
        Freeze,
        /// Install the Main the last freeze built (a no-op after a reset).
        Install,
        /// Keep a snapshot and write through a copy of the index.
        Fork,
    }

    fn op() -> impl Strategy<Value = Op> {
        prop_oneof![
            6 => (0u8..8, proptest::option::of(0u8..3)).prop_map(|(i, d)| Op::Upsert(i, d)),
            3 => (0u8..8).prop_map(Op::Delete),
            1 => Just(Op::Forget),
            1 => Just(Op::Freeze),
            1 => Just(Op::Install),
            1 => Just(Op::Fork),
        ]
    }

    proptest! {
        /// Lookups through Main and Delta layers, across lazy builds, folds that land or are
        /// overtaken by a reset, and copies, match a scan of the arrays.
        #[test]
        fn index_matches_a_scan_of_the_arrays(ops in proptest::collection::vec(op(), 1..120)) {
            let mut m = Model::default();
            let mut snapshot: Option<(LazyIds, Vec<Option<usize>>)> = None;
            for op in ops {
                match op {
                    Op::Upsert(i, d) => m.upsert(u64::from(i), d.map(|d| format!("d{d}"))),
                    Op::Delete(i) => {
                        if let Some(slot) = m.slot_of(u64::from(i)) {
                            m.delete(slot);
                        }
                    }
                    Op::Forget => {
                        m.index.reset(m.unique());
                    }
                    Op::Freeze => m.freeze(),
                    Op::Install => {
                        if let Some(f) = m.fold.take() {
                            m.index.install_main(f);
                        }
                    }
                    Op::Fork => {
                        let lookups = (0..8).map(|k| m.slot_of(k)).collect();
                        snapshot = Some((m.index.clone(), lookups));
                    }
                }
                m.check();
            }
            // A copy taken earlier answers as it did then for ids still in their slots.
            if let Some((old, lookups)) = snapshot {
                for (k, want) in (0u64..).zip(lookups) {
                    let got = old.slot(k.into(), &m.ids, &m.docs, &m.dead);
                    if want.is_some_and(|s| !m.dead.get(s)) {
                        prop_assert_eq!(got, want);
                    }
                }
            }
        }
    }

    mod store {

        use crate::store::{Metric, SearchOptions, UpsertRecord, VerifiedStore};

        fn built(s: &VerifiedStore) -> bool {
            s.read_inner().ids.is_built()
        }

        fn recs(n: usize) -> Vec<UpsertRecord> {
            (0..n)
                .map(|i| UpsertRecord {
                    id: Some((i as u64).into()),
                    doc_id: Some(format!("d{}", i % 3)),
                    vector: vec![1.0, i as f32, 0.5],
                    payload: crate::payload!({"g": i % 2}),
                    sparse: None,
                })
                .collect()
        }

        #[test]
        fn searching_a_reopened_store_never_builds_the_id_index() {
            let dir = tempfile::tempdir().unwrap();
            let s = VerifiedStore::options()
                .name("t")
                .dim(3)
                .metric(Metric::Cosine)
                .mmap(false)
                .open_or_create(dir.path())
                .unwrap();
            s.upsert(recs(30)).unwrap();
            s.checkpoint().unwrap();
            s.close().unwrap();
            drop(s);

            let s = VerifiedStore::options().load(dir.path()).unwrap();
            assert!(!built(&s), "open built the id index");
            let opts = SearchOptions::default();
            let hits = s.search(&[1.0, 2.0, 0.5], &opts).unwrap().hits;
            assert!(!hits.is_empty());
            let filtered = SearchOptions {
                filter: Some(
                    crate::FilterExpr::from_json(r#"{"op":"eq","key":"g","value":1}"#).unwrap(),
                ),
                dedup_by_doc_id: true,
                ..SearchOptions::default()
            };
            let hits = s.search(&[1.0, 2.0, 0.5], &filtered).unwrap().hits;
            assert_eq!(hits.len(), 3, "one hit per doc id among g == 1");
            s.state_hash(None).unwrap();
            assert!(!built(&s), "search or state_hash built the id index");
            let scoped = SearchOptions {
                allowed_doc_ids: Some(vec!["d2".into()]),
                ..SearchOptions::default()
            };
            assert!(!s.search(&[1.0, 2.0, 0.5], &scoped).unwrap().hits.is_empty());
            assert!(built(&s), "an id-scoped search uses the index");
            drop(s);
            let s = VerifiedStore::options().load(dir.path()).unwrap();
            assert!(s.get(7).unwrap().is_some());
            assert!(built(&s));

            // Compaction renumbers slots and drops the index; the next lookup rebuilds it.
            s.delete(&[0.into()]).unwrap();
            s.compact().unwrap();
            assert!(!built(&s));
            assert_eq!(s.delete_by_doc_id("d1").unwrap(), 10);
            assert!(s.get(1).unwrap().is_none() && s.get(2).unwrap().is_some());
        }

        #[test]
        fn dedup_over_unique_doc_ids_never_builds_the_id_index() {
            let dir = tempfile::tempdir().unwrap();
            let s = VerifiedStore::options()
                .name("u")
                .dim(3)
                .metric(Metric::Cosine)
                .mmap(false)
                .open_or_create(dir.path())
                .unwrap();
            let recs: Vec<UpsertRecord> = (0..20)
                .map(|i| UpsertRecord {
                    id: Some((i as u64).into()),
                    doc_id: Some(format!("doc{i}")),
                    vector: vec![1.0, i as f32, 0.5],
                    payload: crate::payload!({}),
                    sparse: None,
                })
                .collect();
            s.upsert(recs).unwrap();
            s.checkpoint().unwrap();
            s.close().unwrap();
            drop(s);

            let s = VerifiedStore::options().load(dir.path()).unwrap();
            assert!(!built(&s));
            let res = s
                .search(
                    &[1.0, 2.0, 0.5],
                    &SearchOptions {
                        k: 3,
                        dedup_by_doc_id: true,
                        ..SearchOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(res.cert.k, 3, "fast-path active without overfetch");
            assert!(!built(&s), "manifest unique_doc_ids avoids IdIndex build");

            // After compact, reopened or in-session search still skips IdIndex build.
            s.delete(&[0.into()]).unwrap();
            s.compact().unwrap();
            assert!(!built(&s));
            let res2 = s
                .search(
                    &[1.0, 2.0, 0.5],
                    &SearchOptions {
                        k: 3,
                        dedup_by_doc_id: true,
                        ..SearchOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(res2.cert.k, 3);
            assert!(!built(&s), "compaction keeps unique_doc_ids");
        }
    }
}
