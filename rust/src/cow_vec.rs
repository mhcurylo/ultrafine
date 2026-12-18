//! Copy-on-write containers for store snapshots.
//!
//! [`ChunkedVec`] is a two-level tree of `Arc`ed full leaves (`LEAF` elements per leaf,
//! `BRANCH` leaves per branch) plus an owned tail of fewer than `LEAF` elements. A clone shares
//! every leaf, costing `O(len / (LEAF * BRANCH))` reference-count increments plus a copy of the
//! tail; a write to a shared leaf copies one branch (`BRANCH` pointers) and one leaf (`LEAF`
//! elements) via `Arc::make_mut`. A push touches only the tail, plus one branch update per
//! `LEAF` pushes.
//!
//! [`CowMap`] is a hash map split into `SHARDS` `Arc`ed shards: a clone costs `SHARDS`
//! increments, and a write to a shared map copies one shard (about `len / SHARDS` entries).

use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, RandomState};
use std::ops::Index;
use std::sync::Arc;

const LEAF_BITS: usize = 8;
const LEAF: usize = 1 << LEAF_BITS;
const BRANCH_BITS: usize = 8;
const BRANCH: usize = 1 << BRANCH_BITS;
const BRANCH_SPAN: usize = LEAF * BRANCH;

type Leaf<T> = Arc<Vec<T>>;
type Branch<T> = Arc<Vec<Leaf<T>>>;

#[derive(Clone, Debug)]
pub struct ChunkedVec<T> {
    /// Full leaves holding elements `[0, len - tail.len())`.
    branches: Vec<Branch<T>>,
    tail: Vec<T>,
    len: usize,
}

impl<T> Default for ChunkedVec<T> {
    fn default() -> Self {
        Self {
            branches: Vec::new(),
            tail: Vec::new(),
            len: 0,
        }
    }
}

impl<T: Clone> ChunkedVec<T> {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub(crate) fn from_vec(v: Vec<T>) -> Self {
        let mut s = Self::new();
        for x in v {
            s.push(x);
        }
        s
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    fn sealed(&self) -> usize {
        self.len - self.tail.len()
    }

    /// Element `i` (`i < len`).
    #[inline]
    #[must_use]
    pub(crate) fn get(&self, i: usize) -> Option<&T> {
        let sealed = self.sealed();
        if i >= sealed {
            return self.tail.get(i - sealed);
        }
        Some(&self.branches[i / BRANCH_SPAN][(i >> LEAF_BITS) & (BRANCH - 1)][i & (LEAF - 1)])
    }

    pub(crate) fn push(&mut self, v: T) {
        if self.tail.capacity() == 0 {
            self.tail.reserve_exact(LEAF);
        }
        self.tail.push(v);
        self.len += 1;
        if self.tail.len() == LEAF {
            let leaf = Arc::new(std::mem::replace(&mut self.tail, Vec::with_capacity(LEAF)));
            if (self.len - LEAF).is_multiple_of(BRANCH_SPAN) {
                self.branches.push(Arc::new(Vec::with_capacity(BRANCH)));
            }
            Arc::make_mut(self.branches.last_mut().expect("pushed above")).push(leaf);
        }
    }

    /// Replace element `i` (`i < len`), copying its branch and leaf if a clone shares them.
    pub(crate) fn set(&mut self, i: usize, v: T) {
        assert!(i < self.len, "index {i} out of bounds {}", self.len);
        let sealed = self.sealed();
        if i >= sealed {
            self.tail[i - sealed] = v;
            return;
        }
        let branch = Arc::make_mut(&mut self.branches[i / BRANCH_SPAN]);
        let leaf = Arc::make_mut(&mut branch[(i >> LEAF_BITS) & (BRANCH - 1)]);
        leaf[i & (LEAF - 1)] = v;
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::new();
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> + '_ {
        self.branches
            .iter()
            .flat_map(|b| b.iter())
            .flat_map(|l| l.iter())
            .chain(self.tail.iter())
    }

    #[must_use]
    pub(crate) fn to_vec(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len);
        out.extend(self.iter().cloned());
        out
    }
}

impl<T: Clone> Index<usize> for ChunkedVec<T> {
    type Output = T;
    #[inline]
    fn index(&self, i: usize) -> &T {
        self.get(i)
            .unwrap_or_else(|| panic!("index {i} out of bounds {}", self.len))
    }
}

impl<T: Clone + PartialEq> PartialEq for ChunkedVec<T> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().eq(other.iter())
    }
}

const SHARDS: usize = 64;

#[derive(Clone, Debug)]
pub struct CowMap<K, V> {
    hasher: RandomState,
    shards: Arc<[Arc<HashMap<K, V>>; SHARDS]>,
    len: usize,
}

impl<K: Hash + Eq + Clone, V: Clone> Default for CowMap<K, V> {
    fn default() -> Self {
        Self {
            hasher: RandomState::new(),
            shards: Arc::new(std::array::from_fn(|_| Arc::new(HashMap::new()))),
            len: 0,
        }
    }
}

impl<K: Hash + Eq + Clone, V: Clone> CowMap<K, V> {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn shard(&self, k: &K) -> usize {
        (self.hasher.hash_one(k) as usize) % SHARDS
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub(crate) fn get(&self, k: &K) -> Option<&V> {
        self.shards[self.shard(k)].get(k)
    }

    pub(crate) fn insert(&mut self, k: K, v: V) -> Option<V> {
        let i = self.shard(&k);
        let old = Arc::make_mut(&mut Arc::make_mut(&mut self.shards)[i]).insert(k, v);
        self.len += usize::from(old.is_none());
        old
    }

    pub(crate) fn remove(&mut self, k: &K) -> Option<V> {
        let i = self.shard(k);
        if !self.shards[i].contains_key(k) {
            return None;
        }
        let old = Arc::make_mut(&mut Arc::make_mut(&mut self.shards)[i]).remove(k);
        self.len -= usize::from(old.is_some());
        old
    }

    #[cfg(test)]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&K, &V)> + '_ {
        self.shards.iter().flat_map(|s| s.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_copy_one_path_and_clones_keep_their_values() {
        let n = 3 * BRANCH_SPAN + 5;
        let a = ChunkedVec::from_vec((0..n as u64).collect());
        assert_eq!(a.len(), n);
        assert_eq!(a.to_vec(), (0..n as u64).collect::<Vec<_>>());
        assert_eq!(a.get(n), None);
        let mut b = a.clone();
        b.set(BRANCH_SPAN + 7, 0);
        b.push(99);
        assert_eq!(a[BRANCH_SPAN + 7], (BRANCH_SPAN + 7) as u64);
        assert_eq!(b[BRANCH_SPAN + 7], 0);
        assert_eq!((a.len(), b.len()), (n, n + 1));
        assert!(Arc::ptr_eq(&a.branches[0], &b.branches[0]));
        assert!(Arc::ptr_eq(&a.branches[2], &b.branches[2]));
        assert!(!Arc::ptr_eq(&a.branches[1], &b.branches[1]));
        let (ab, bb) = (&a.branches[1], &b.branches[1]);
        assert!(!Arc::ptr_eq(&ab[0], &bb[0]));
        assert!(Arc::ptr_eq(&ab[1], &bb[1]));
        assert_ne!(a, b);
        let mut c = b.clone();
        c.clear();
        assert!(c.len() == 0 && c == ChunkedVec::new());
    }

    #[test]
    fn map_writes_copy_one_shard() {
        let mut a: CowMap<u32, u32> = CowMap::new();
        for i in 0..1000 {
            assert_eq!(a.insert(i, i), None);
        }
        assert_eq!(a.insert(5, 50), Some(5));
        let mut b = a.clone();
        assert_eq!(b.remove(&7), Some(7));
        assert_eq!(b.remove(&7), None);
        assert_eq!((a.len(), b.len()), (1000, 999));
        assert_eq!((a.get(&7), b.get(&7)), (Some(&7), None));
        assert_eq!(a.get(&5), Some(&50));
        let shared = a
            .shards
            .iter()
            .zip(b.shards.iter())
            .filter(|(x, y)| Arc::ptr_eq(x, y))
            .count();
        assert_eq!(shared, SHARDS - 1);
        assert_eq!(b.iter().count(), 999);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn index_past_len_panics() {
        let a: ChunkedVec<u8> = ChunkedVec::from_vec(vec![1]);
        let _ = a[1];
    }
}
