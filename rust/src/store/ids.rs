//! `IdIndex`: id → slot and doc id → slots, as tables of slot numbers.
//!
//! The strings stay in `slot_to_id` / `slot_to_doc_id`; an entry stores only slots, and the key
//! is read back through them (hash on insert, compare on lookup). So the index holds no copies
//! of ids, and building it hashes each live id once without allocating. Built lazily on the
//! first id lookup or write (see [`LazyIds`]): a store that only searches never builds it.
//!
//! Hashing is std's `RandomState` (SipHash, seeded per process), as with the `HashMap`s it
//! replaces: ids are often user-controlled, so the table must stay HashDoS-resistant.
//! Hashes live only in memory, never on disk.

use crate::bitset::ChunkedBitset;
use std::hash::{BuildHasher, RandomState};
use std::sync::OnceLock;

use hashbrown::HashTable;
use hashbrown::hash_table::Entry;

/// `slot_to_id` / `slot_to_doc_id`: the strings the tables are keyed by.
type Strs = [Option<String>];

fn key(strs: &Strs, slot: u32) -> &str {
    strs[slot as usize]
        .as_deref()
        .expect("indexed slot has a string")
}

/// The id index, built on first use. A store that only searches never builds it; once built,
/// every mutation keeps it current (each reaches it before changing a slot, so a build inside a
/// mutation always sees a consistent store), and renumbering slots resets it.
pub(super) struct LazyIds {
    index: OnceLock<IdIndex>,
    /// Cached `IdIndex::doc_ids_unique()` valid while `index` is unbuilt.
    cached_unique_doc_ids: Option<bool>,
}

impl LazyIds {
    pub(super) fn with_unique_hint(cached_unique_doc_ids: Option<bool>) -> Self {
        Self {
            index: OnceLock::new(),
            cached_unique_doc_ids,
        }
    }

    pub(super) fn get(
        &self,
        slot_to_id: &Strs,
        slot_to_doc_id: &Strs,
        tombstones: &ChunkedBitset,
    ) -> &IdIndex {
        self.index
            .get_or_init(|| IdIndex::build(slot_to_id, slot_to_doc_id, tombstones))
    }

    pub(super) fn get_mut(
        &mut self,
        slot_to_id: &Strs,
        slot_to_doc_id: &Strs,
        tombstones: &ChunkedBitset,
    ) -> &mut IdIndex {
        self.get(slot_to_id, slot_to_doc_id, tombstones);
        self.index.get_mut().expect("id index built")
    }

    /// True when every live slot has a distinct dedup key (`doc_id.unwrap_or(id)`),
    /// conservatively false if both `Some` and `None` `doc_id`s are live.
    pub(super) fn doc_ids_unique(
        &self,
        slot_to_id: &Strs,
        slot_to_doc_id: &Strs,
        tombstones: &ChunkedBitset,
    ) -> bool {
        if let Some(ix) = self.index.get() {
            return ix.doc_ids_unique();
        }
        if let Some(unique) = self.cached_unique_doc_ids {
            return unique;
        }
        self.get(slot_to_id, slot_to_doc_id, tombstones)
            .doc_ids_unique()
    }

    /// Cached uniqueness if already known without triggering a lazy `IdIndex::build`.
    pub(super) fn doc_ids_unique_if_known(&self) -> Option<bool> {
        self.index
            .get()
            .map(IdIndex::doc_ids_unique)
            .or(self.cached_unique_doc_ids)
    }

    /// Drop the index (slots were renumbered or cleared); the next use rebuilds it.
    pub(super) fn reset(&mut self, cached_unique_doc_ids: Option<bool>) {
        self.index = OnceLock::new();
        self.cached_unique_doc_ids = cached_unique_doc_ids;
    }

    #[cfg(test)]
    pub(super) fn is_built(&self) -> bool {
        self.index.get().is_some()
    }
}

pub(super) struct IdIndex {
    hasher: RandomState,
    /// Live slot of each id.
    ids: HashTable<u32>,
    /// Live slots of each doc id, in insertion order; keyed by the first slot's doc id.
    docs: HashTable<Vec<u32>>,
    /// Number of distinct `doc_id`s currently owning more than one live slot.
    multi_slot_docs: usize,
    /// Number of live slots with `slot_to_doc_id[slot].is_some()`.
    some_doc_id_count: usize,
}

impl IdIndex {
    /// Index every live slot.
    pub(super) fn build(
        slot_to_id: &Strs,
        slot_to_doc_id: &Strs,
        tombstones: &ChunkedBitset,
    ) -> Self {
        let live = tombstones.len() - tombstones.count_ones();
        let mut ix = Self {
            hasher: RandomState::new(),
            ids: HashTable::with_capacity(live),
            docs: HashTable::new(),
            multi_slot_docs: 0,
            some_doc_id_count: 0,
        };
        for (slot, dead) in tombstones.iter().enumerate() {
            if !dead {
                ix.insert(slot, slot_to_id, slot_to_doc_id);
            }
        }
        ix
    }

    /// True when every live slot has a distinct dedup key (`doc_id.unwrap_or(id)`),
    /// conservatively false when both `Some` and `None` `doc_id`s are live.
    pub(super) fn doc_ids_unique(&self) -> bool {
        self.multi_slot_docs == 0
            && (self.some_doc_id_count == 0 || self.some_doc_id_count == self.ids.len())
    }

    fn hash(&self, s: &str) -> u64 {
        self.hasher.hash_one(s)
    }

    pub(super) fn slot(&self, id: &str, slot_to_id: &Strs) -> Option<usize> {
        self.ids
            .find(self.hash(id), |&s| key(slot_to_id, s) == id)
            .map(|&s| s as usize)
    }

    pub(super) fn doc_slots(&self, doc_id: &str, slot_to_doc_id: &Strs) -> Option<&[u32]> {
        self.docs
            .find(self.hash(doc_id), |v| key(slot_to_doc_id, v[0]) == doc_id)
            .map(Vec::as_slice)
    }

    /// Index `slot`, whose strings are already in place. The id must not be indexed elsewhere.
    pub(super) fn insert(&mut self, slot: usize, slot_to_id: &Strs, slot_to_doc_id: &Strs) {
        let s = u32::try_from(slot).expect("insert_slot keeps slots below u32::MAX");
        let id = key(slot_to_id, s);
        let h = self.hash(id);
        match self.ids.entry(
            h,
            |&o| key(slot_to_id, o) == id,
            |&o| self.hasher.hash_one(key(slot_to_id, o)),
        ) {
            Entry::Occupied(e) => {
                // A lazy build inside the caller's insert may already hold `s`.
                debug_assert_eq!(*e.get(), s, "id indexed at another slot");
                return;
            }
            Entry::Vacant(e) => {
                e.insert(s);
            }
        }
        if let Some(doc_id) = slot_to_doc_id[slot].as_deref() {
            self.some_doc_id_count += 1;
            let h = self.hash(doc_id);
            match self.docs.entry(
                h,
                |v| key(slot_to_doc_id, v[0]) == doc_id,
                |v| self.hasher.hash_one(key(slot_to_doc_id, v[0])),
            ) {
                Entry::Occupied(mut e) => {
                    let v = e.get_mut();
                    if v.len() == 1 {
                        self.multi_slot_docs += 1;
                    }
                    v.push(s);
                }
                Entry::Vacant(e) => {
                    e.insert(vec![s]);
                }
            }
        }
    }

    /// Unindex `slot`, whose strings are still in place.
    pub(super) fn remove(&mut self, slot: usize, slot_to_id: &Strs, slot_to_doc_id: &Strs) {
        let s = slot as u32;
        let id = key(slot_to_id, s);
        if let Ok(e) = self.ids.find_entry(self.hash(id), |&o| o == s) {
            e.remove();
        }
        if let Some(doc_id) = slot_to_doc_id[slot].as_deref() {
            self.some_doc_id_count -= 1;
            let h = self.hash(doc_id);
            let e = self
                .docs
                .find_entry(h, |v| key(slot_to_doc_id, v[0]) == doc_id)
                .expect("doc id index out of sync");
            if e.get().len() == 1 {
                e.remove();
            } else {
                // A doc's key is read through its first slot, which must stay valid: the
                // remaining slots carry the same doc id, so dropping any one keeps the key.
                let mut e = e;
                let v = e.get_mut();
                v.retain(|&o| o != s);
                if v.len() == 1 {
                    self.multi_slot_docs -= 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use proptest::prelude::*;

    use super::*;

    /// The arrays a store keeps, plus an index that may or may not have been built yet.
    #[derive(Default)]
    struct Model {
        ids: Vec<Option<String>>,
        docs: Vec<Option<String>>,
        dead: Vec<bool>,
        index: Option<IdIndex>,
    }

    impl Model {
        fn index(&mut self) -> &mut IdIndex {
            self.index.get_or_insert_with(|| {
                IdIndex::build(
                    &self.ids,
                    &self.docs,
                    &ChunkedBitset::from_bools(&self.dead),
                )
            })
        }

        fn slot_of(&mut self, id: &str) -> Option<usize> {
            self.index();
            self.index.as_ref().unwrap().slot(id, &self.ids)
        }

        fn delete(&mut self, slot: usize) {
            self.index();
            let ix = self.index.as_mut().unwrap();
            ix.remove(slot, &self.ids, &self.docs);
            self.dead[slot] = true;
            self.ids[slot] = None;
            self.docs[slot] = None;
        }

        /// Upsert, in `insert_slot`'s order: index reached first, then the strings, then insert.
        fn upsert(&mut self, id: String, doc: Option<String>) {
            if let Some(old) = self.slot_of(&id) {
                self.delete(old);
            }
            self.index();
            self.ids.push(Some(id));
            self.docs.push(doc);
            self.dead.push(false);
            let slot = self.ids.len() - 1;
            let ix = self.index.as_mut().unwrap();
            ix.insert(slot, &self.ids, &self.docs);
        }

        /// What a scan of the arrays says: id → slot, doc → slots in order, some-doc count.
        fn truth(&self) -> (HashMap<&str, usize>, HashMap<&str, Vec<u32>>, usize) {
            let mut ids = HashMap::new();
            let mut docs: HashMap<&str, Vec<u32>> = HashMap::new();
            let mut some_doc_count = 0usize;
            for slot in (0..self.ids.len()).filter(|&s| !self.dead[s]) {
                ids.insert(self.ids[slot].as_deref().unwrap(), slot);
                if let Some(d) = self.docs[slot].as_deref() {
                    docs.entry(d).or_default().push(slot as u32);
                    some_doc_count += 1;
                }
            }
            (ids, docs, some_doc_count)
        }

        fn check(&mut self) {
            self.index();
            let ix = self.index.as_ref().unwrap();
            let (ids, docs, some_doc_count) = self.truth();
            for (id, &slot) in &ids {
                assert_eq!(ix.slot(id, &self.ids), Some(slot), "id {id}");
            }
            for (d, slots) in &docs {
                assert_eq!(
                    ix.doc_slots(d, &self.docs),
                    Some(slots.as_slice()),
                    "doc {d}"
                );
            }
            assert_eq!(ix.ids.len(), ids.len());
            assert_eq!(ix.docs.len(), docs.len());
            let want_unique = docs.values().all(|v| v.len() == 1)
                && (some_doc_count == 0 || some_doc_count == ids.len());
            assert_eq!(ix.doc_ids_unique(), want_unique);
            for k in 0..8 {
                let (id, d) = (format!("i{k}"), format!("d{k}"));
                assert_eq!(ix.slot(&id, &self.ids), ids.get(id.as_str()).copied());
                assert_eq!(
                    ix.doc_slots(&d, &self.docs).is_some(),
                    docs.contains_key(d.as_str())
                );
            }
        }
    }

    #[derive(Debug, Clone)]
    enum Op {
        Upsert(u8, Option<u8>),
        Delete(u8),
        /// Drop the index: the next operation rebuilds it from the arrays.
        Forget,
    }

    fn op() -> impl Strategy<Value = Op> {
        prop_oneof![
            4 => (0u8..8, proptest::option::of(0u8..3)).prop_map(|(i, d)| Op::Upsert(i, d)),
            2 => (0u8..8).prop_map(Op::Delete),
            1 => Just(Op::Forget),
        ]
    }

    proptest! {
        /// Incremental updates, and rebuilds at any point (lazy builds), match the arrays.
        #[test]
        fn index_matches_a_scan_of_the_arrays(ops in proptest::collection::vec(op(), 1..80)) {
            let mut m = Model::default();
            for op in ops {
                match op {
                    Op::Upsert(i, d) => m.upsert(format!("i{i}"), d.map(|d| format!("d{d}"))),
                    Op::Delete(i) => {
                        if let Some(slot) = m.slot_of(&format!("i{i}")) {
                            m.delete(slot);
                        }
                    }
                    Op::Forget => m.index = None,
                }
                m.check();
                // A fresh build agrees with the incrementally maintained index.
                let fresh = IdIndex::build(&m.ids, &m.docs, &ChunkedBitset::from_bools(&m.dead));
                let (ids, docs, some_doc_count) = m.truth();
                for (d, slots) in &docs {
                    prop_assert_eq!(fresh.doc_slots(d, &m.docs), Some(slots.as_slice()));
                }
                prop_assert_eq!(fresh.ids.len(), ids.len());
                let want_unique = docs.values().all(|v| v.len() == 1)
                    && (some_doc_count == 0 || some_doc_count == ids.len());
                prop_assert_eq!(fresh.doc_ids_unique(), want_unique);
            }
        }
    }

    #[test]
    fn an_insert_after_a_build_that_already_saw_the_slot_is_a_no_op() {
        let ids = vec![Some("a".to_string())];
        let docs = vec![Some("d".to_string())];
        let mut ix = IdIndex::build(&ids, &docs, &ChunkedBitset::from_bools(&[false]));
        ix.insert(0, &ids, &docs);
        assert_eq!(ix.slot("a", &ids), Some(0));
        assert_eq!(ix.doc_slots("d", &docs), Some(&[0u32][..]));
        assert!(ix.doc_ids_unique());
    }

    mod store {
        use serde_json::json;

        use crate::store::{Metric, SearchOptions, UpsertRecord, VerifiedStore};

        fn built(s: &VerifiedStore) -> bool {
            s.inner.read().unwrap().ids.is_built()
        }

        fn recs(n: usize) -> Vec<UpsertRecord> {
            (0..n)
                .map(|i| UpsertRecord {
                    id: Some(format!("r{i}")),
                    doc_id: Some(format!("d{}", i % 3)),
                    vector: vec![1.0, i as f32, 0.5],
                    payload: json!({"g": i % 2}),
                    sparse: None,
                })
                .collect()
        }

        #[test]
        fn searching_a_reopened_store_never_builds_the_id_index() {
            let dir = tempfile::tempdir().unwrap();
            let s = VerifiedStore::open_or_create(
                "t",
                dir.path(),
                Some(3),
                Metric::Cosine,
                true,
                false,
            )
            .unwrap();
            s.upsert(recs(30)).unwrap();
            s.checkpoint().unwrap();
            s.close().unwrap();
            drop(s);

            let s = VerifiedStore::load(dir.path(), true, true).unwrap();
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
            let s = VerifiedStore::load(dir.path(), true, true).unwrap();
            assert!(s.get("r7").is_some());
            assert!(built(&s));

            // Compaction renumbers slots and drops the index; the next lookup rebuilds it.
            s.delete(&["r0".to_string()]).unwrap();
            s.compact().unwrap();
            assert!(!built(&s));
            assert_eq!(s.delete_by_doc_id("d1").unwrap(), 10);
            assert!(s.get("r1").is_none() && s.get("r2").is_some());
        }

        #[test]
        fn persisted_unique_doc_id_fast_path_skips_id_index_build_until_legacy_manifest() {
            let dir = tempfile::tempdir().unwrap();
            let s = VerifiedStore::open_or_create(
                "u",
                dir.path(),
                Some(3),
                Metric::Cosine,
                true,
                false,
            )
            .unwrap();
            let recs: Vec<UpsertRecord> = (0..20)
                .map(|i| UpsertRecord {
                    id: Some(format!("r{i}")),
                    doc_id: Some(format!("doc{i}")),
                    vector: vec![1.0, i as f32, 0.5],
                    payload: json!({}),
                    sparse: None,
                })
                .collect();
            s.upsert(recs).unwrap();
            s.checkpoint().unwrap();
            s.close().unwrap();
            drop(s);

            let s = VerifiedStore::load(dir.path(), true, true).unwrap();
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
            s.delete(&["r0".to_string()]).unwrap();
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
            assert!(!built(&s), "compaction preserved unique_doc_ids hint");
            s.close().unwrap();
            drop(s);

            // Legacy manifest without `unique_doc_ids` triggers one lazy build on dedup search.
            let manifest_path = dir.path().join("manifest.json");
            let mut m: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
            m.as_object_mut().unwrap().remove("unique_doc_ids");
            std::fs::write(&manifest_path, serde_json::to_vec(&m).unwrap()).unwrap();

            let s = VerifiedStore::load(dir.path(), true, true).unwrap();
            assert!(!built(&s));
            let res3 = s
                .search(
                    &[1.0, 2.0, 0.5],
                    &SearchOptions {
                        k: 3,
                        dedup_by_doc_id: true,
                        ..SearchOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(res3.cert.k, 3);
            assert!(
                built(&s),
                "legacy all-Some manifest lazily builds IdIndex to prove uniqueness"
            );
        }
    }
}
