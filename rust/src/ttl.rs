//! TTL as data: the reserved top-level payload key [`EXPIRES_AT_KEY`] (`expires_at_ms`, Unix
//! milliseconds) plus an injectable [`Clock`].
//!
//! Expiry needs no new WAL op: a record is *expired at `now`* iff its payload holds an integer
//! `expires_at_ms <= now`; reads hide expired records inside the candidate filter (before
//! top-k), and `purge_expired` removes them with ordinary `Delete` ops. The Lean model
//! (`purge_sound` (`Wal/Model.lean`)) proves a purge at `t` is invisible to every read at
//! `t' >= t`.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Debug;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use roaring::RoaringBitmap;
use serde_json::{Map, Value};

use crate::error::{Result, UltrafineError};

/// Reserved top-level payload key holding a record's expiry instant (Unix epoch milliseconds).
pub const EXPIRES_AT_KEY: &str = "expires_at_ms";

/// Source of "now" for TTL reads and [`crate::VerifiedStore::purge_expired`].
pub trait Clock: Send + Sync + Debug {
    /// Current time in Unix epoch milliseconds.
    fn now_ms(&self) -> u64;
}

/// Wall clock (`SystemTime`); times before the epoch read as `0`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }
}

/// Manually driven clock for tests and simulations.
#[derive(Debug, Default)]
pub struct ManualClock(AtomicU64);

impl ManualClock {
    /// A clock reading `now_ms` (Unix ms).
    #[must_use]
    pub fn new(now_ms: u64) -> Self {
        Self(AtomicU64::new(now_ms))
    }

    /// Set the time to `now_ms`.
    pub fn set(&self, now_ms: u64) {
        self.0.store(now_ms, Ordering::SeqCst);
    }

    /// Add `delta_ms` to the time, wrapping at `u64::MAX`.
    pub fn advance(&self, delta_ms: u64) {
        self.0.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now_ms(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
}

/// The expiry instant of a payload, if it carries a valid one.
pub(crate) fn expiry_of(payload: &Map<String, Value>) -> Option<u64> {
    payload.get(EXPIRES_AT_KEY).and_then(Value::as_u64)
}

/// Reject a payload whose reserved key is neither absent, `null`, nor a non-negative integer.
pub(crate) fn validate_expiry(payload: &Map<String, Value>) -> Result<()> {
    match payload.get(EXPIRES_AT_KEY) {
        None | Some(Value::Null) => Ok(()),
        Some(v) if v.as_u64().is_some() => Ok(()),
        Some(v) => Err(UltrafineError::InvalidParameter(format!(
            "reserved payload key `{EXPIRES_AT_KEY}` must be a non-negative integer \
             (Unix ms) or null, got {v}"
        ))),
    }
}

/// Slot → expiry map plus an expiry-ordered set, so "anything expired?" is `O(log n)` and the
/// expired slots at `now` cost `O(expired)`.
#[derive(Debug, Default, Clone)]
pub(crate) struct ExpiryIndex {
    by_slot: HashMap<u32, u64>,
    order: BTreeSet<(u64, u32)>,
}

impl ExpiryIndex {
    pub(crate) fn from_entries(entries: &[(u32, u64)]) -> Self {
        let mut idx = Self::default();
        for &(slot, at) in entries {
            idx.set(slot as usize, Some(at));
        }
        idx
    }

    /// Persisted form, sorted by slot.
    pub(crate) fn entries(&self) -> Vec<(u32, u64)> {
        let mut v: Vec<(u32, u64)> = self.by_slot.iter().map(|(&s, &t)| (s, t)).collect();
        v.sort_unstable();
        v
    }

    pub(crate) fn set(&mut self, slot: usize, expiry: Option<u64>) {
        self.remove(slot);
        if let Some(at) = expiry {
            let slot = u32::try_from(slot).expect("slot fits u32");
            self.by_slot.insert(slot, at);
            self.order.insert((at, slot));
        }
    }

    #[must_use]
    pub(crate) fn get(&self, slot: usize) -> Option<u64> {
        u32::try_from(slot)
            .ok()
            .and_then(|s| self.by_slot.get(&s).copied())
    }

    pub(crate) fn remove(&mut self, slot: usize) {
        let Ok(slot) = u32::try_from(slot) else {
            return;
        };
        if let Some(at) = self.by_slot.remove(&slot) {
            self.order.remove(&(at, slot));
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.by_slot.len()
    }

    /// Renumber after compaction: `live_slots[new] = old`.
    pub(crate) fn remapped(&self, live_slots: &[usize]) -> Self {
        let mut out = Self::default();
        for (new_slot, &old_slot) in live_slots.iter().enumerate() {
            if let Some(&at) = u32::try_from(old_slot)
                .ok()
                .and_then(|s| self.by_slot.get(&s))
            {
                out.set(new_slot, Some(at));
            }
        }
        out
    }

    fn expired_iter(&self, now_ms: u64) -> impl Iterator<Item = u32> + '_ {
        self.order
            .range(..=(now_ms, u32::MAX))
            .map(|&(_, slot)| slot)
    }

    pub(crate) fn any_expired(&self, now_ms: u64) -> bool {
        self.order.first().is_some_and(|&(at, _)| at <= now_ms)
    }

    /// Expired slots at `now_ms`, or `None` when nothing has expired (the common fast path).
    pub(crate) fn expired_bitmap(&self, now_ms: u64) -> Option<RoaringBitmap> {
        if !self.any_expired(now_ms) {
            return None;
        }
        Some(self.expired_iter(now_ms).collect())
    }
}

/// Delta layer shards, by slot: a write to a shared layer copies one shard.
const EXPIRY_SHARDS: usize = 64;

/// One Delta shard: `touched` holds every slot written while its layer was on top, which hides
/// that slot's expiry in the layers below; `set` holds the expiries of those that have one.
#[derive(Debug, Clone, Default)]
struct ExpiryShard {
    set: ExpiryIndex,
    touched: RoaringBitmap,
}

/// One Delta layer as [`EXPIRY_SHARDS`] copy-on-write shards.
#[derive(Debug, Clone)]
struct ExpiryDelta {
    shards: Arc<[Arc<ExpiryShard>; EXPIRY_SHARDS]>,
    /// Slots the layer decides.
    len: usize,
}

impl Default for ExpiryDelta {
    fn default() -> Self {
        let empty = Arc::new(ExpiryShard::default());
        Self {
            shards: Arc::new(std::array::from_fn(|_| Arc::clone(&empty))),
            len: 0,
        }
    }
}

impl ExpiryDelta {
    fn get(&self, slot: u32) -> Option<&ExpiryShard> {
        let d = &self.shards[slot as usize % EXPIRY_SHARDS];
        (self.len > 0 && d.touched.contains(slot)).then_some(&**d)
    }

    fn get_mut(&mut self, slot: u32) -> &mut ExpiryShard {
        Arc::make_mut(&mut Arc::make_mut(&mut self.shards)[slot as usize % EXPIRY_SHARDS])
    }

    fn nonempty(&self) -> impl Iterator<Item = &ExpiryShard> {
        self.shards
            .iter()
            .map(|d| &**d)
            .filter(|d| self.len > 0 && !d.touched.is_empty())
    }

    /// `below` with this layer on top: a copy of `below` plus `O(layer)` changes.
    fn over(&self, below: &ExpiryIndex) -> ExpiryIndex {
        let mut next = below.clone();
        for d in self.nonempty() {
            for slot in &d.touched {
                next.set(slot as usize, d.set.get(slot as usize));
            }
        }
        next
    }

    /// `expired` (of the layers below, at `now_ms`) with this layer on top.
    fn mask(&self, expired: &mut RoaringBitmap, now_ms: u64) {
        for d in self.nonempty() {
            *expired -= &d.touched;
            expired.extend(d.set.expired_iter(now_ms));
        }
    }
}

/// Expiries as an immutable Main under two small Delta layers (`frozen` while a fold builds
/// the next Main, `active`), so a write to a version a reader shares copies one Delta shard.
/// A slot's expiry is the one in the top layer whose `touched` holds it, else Main's.
#[derive(Debug, Clone, Default)]
pub(crate) struct ExpiryLayers {
    main: Arc<ExpiryIndex>,
    frozen: ExpiryDelta,
    active: ExpiryDelta,
    /// Slots with an expiry.
    len: usize,
}

/// Per-layer expiry snapshot at one timestamp (`main`, each non-empty delta layer's
/// `(touched, expired)`, and `combined`) for Lean differential tests.
#[cfg(feature = "__internals")]
#[derive(Debug, Clone)]
pub struct ExpiryLayerSnapshot {
    pub main: Vec<u32>,
    pub layers: Vec<(Vec<u32>, Vec<u32>)>,
    pub combined: Vec<u32>,
}

/// Result of bounded expiry lookup up to a candidate-count limit.
enum ExpiredUpTo {
    None,
    Small(Vec<u32>),
    Bitmap(RoaringBitmap),
    Many,
}

/// The next Main from [`ExpiryLayers::build_next_main`], with the layers it was built from.
pub(crate) struct FoldedExpiry {
    from: Arc<ExpiryIndex>,
    frozen: Arc<[Arc<ExpiryShard>; EXPIRY_SHARDS]>,
    main: ExpiryIndex,
}

impl ExpiryLayers {
    /// Snapshot `main`, each non-empty delta layer, and the combined expired bitmap at `now_ms`.
    #[cfg(feature = "__internals")]
    #[must_use]
    pub(crate) fn layer_snapshot(&self, now_ms: u64) -> ExpiryLayerSnapshot {
        let bm = |b: Option<RoaringBitmap>| b.map_or_else(Vec::new, |m| m.iter().collect());
        let main = bm(self.main.expired_bitmap(now_ms));
        let mut layers = Vec::new();
        for layer in [&self.frozen, &self.active] {
            if layer.len > 0 {
                let mut touched = RoaringBitmap::new();
                let mut expired = RoaringBitmap::new();
                for d in layer.nonempty() {
                    touched |= &d.touched;
                    expired.extend(d.set.expired_iter(now_ms));
                }
                layers.push((touched.iter().collect(), expired.iter().collect()));
            }
        }
        let combined = bm(self.expired_bitmap(now_ms));
        ExpiryLayerSnapshot {
            main,
            layers,
            combined,
        }
    }

    pub(crate) fn from_entries(entries: &[(u32, u64)]) -> Self {
        Self::from_main(ExpiryIndex::from_entries(entries))
    }

    fn from_main(main: ExpiryIndex) -> Self {
        Self {
            len: main.len(),
            main: Arc::new(main),
            ..Self::default()
        }
    }

    fn flat(&self) -> ExpiryIndex {
        if self.delta_len() == 0 {
            return (*self.main).clone();
        }
        self.active.over(&self.frozen.over(&self.main))
    }

    /// Persisted form, sorted by slot.
    pub(crate) fn entries(&self) -> Vec<(u32, u64)> {
        if self.delta_len() == 0 {
            return self.main.entries();
        }
        self.flat().entries()
    }

    #[must_use]
    pub(crate) fn get(&self, slot: usize) -> Option<u64> {
        let s = u32::try_from(slot).ok()?;
        match self.active.get(s).or_else(|| self.frozen.get(s)) {
            Some(d) => d.set.get(slot),
            None => self.main.get(slot),
        }
    }

    #[must_use]
    pub(crate) fn contains(&self, slot: usize) -> bool {
        self.get(slot).is_some()
    }

    pub(crate) fn set(&mut self, slot: usize, expiry: Option<u64>) {
        let s = u32::try_from(slot).expect("slot fits u32");
        self.len = self.len + usize::from(expiry.is_some()) - usize::from(self.contains(slot));
        if self.active.get(s).is_none()
            && self.frozen.get(s).is_none()
            && let Some(main) = Arc::get_mut(&mut self.main)
        {
            main.set(slot, expiry);
            return;
        }
        if self.active.get(s).is_none() {
            self.active.len += 1;
        }
        let d = self.active.get_mut(s);
        d.touched.insert(s);
        d.set.set(slot, expiry);
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Renumber after compaction: `live_slots[new] = old`.
    pub(crate) fn remapped(&self, live_slots: &[usize]) -> Self {
        Self::from_main(self.flat().remapped(live_slots))
    }

    pub(crate) fn is_expired(&self, slot: usize, now_ms: u64) -> bool {
        self.get(slot).is_some_and(|at| at <= now_ms)
    }

    pub(crate) fn expired_count(&self, now_ms: u64) -> usize {
        self.expired_bitmap(now_ms).map_or(0, |b| b.len() as usize)
    }

    /// True if any slot may be expired at `now_ms` (exact when no Delta layers exist;
    /// conservative upper bound otherwise).
    pub(crate) fn may_have_expired(&self, now_ms: u64) -> bool {
        if self.len == 0 {
            return false;
        }
        if self.delta_len() == 0 {
            return self.main.any_expired(now_ms);
        }
        let any = |d: &ExpiryDelta| d.nonempty().any(|d| d.set.any_expired(now_ms));
        self.main.any_expired(now_ms) || any(&self.frozen) || any(&self.active)
    }

    /// Collect expired slots at `now_ms` if there are at most `limit`; otherwise report `Many`
    /// so the caller can test each candidate slot directly instead of building the full set.
    fn expired_up_to(&self, now_ms: u64, limit: usize) -> ExpiredUpTo {
        if !self.may_have_expired(now_ms) {
            return ExpiredUpTo::None;
        }
        if self.delta_len() == 0 {
            let mut it = self.main.expired_iter(now_ms);
            let mut slots = Vec::new();
            for s in it.by_ref().take(limit) {
                slots.push(s);
            }
            if it.next().is_some() {
                return ExpiredUpTo::Many;
            }
            return ExpiredUpTo::Small(slots);
        }
        if self
            .main
            .expired_iter(now_ms)
            .nth(limit.saturating_add(self.delta_len()))
            .is_some()
        {
            return ExpiredUpTo::Many;
        }
        match self.expired_bitmap(now_ms) {
            None => ExpiredUpTo::None,
            Some(bm) => ExpiredUpTo::Bitmap(bm),
        }
    }

    /// Remove every slot expired at `now_ms` from `matching`. Uses per-slot lookups when
    /// `matching` is smaller than the expired set; otherwise subtracts the expired set.
    pub(crate) fn remove_expired_from(&self, matching: &mut RoaringBitmap, now_ms: u64) {
        let limit = matching.len() as usize;
        if limit == 0 {
            return;
        }
        match self.expired_up_to(now_ms, limit) {
            ExpiredUpTo::None => {}
            ExpiredUpTo::Small(slots) => {
                for s in slots {
                    matching.remove(s);
                }
            }
            ExpiredUpTo::Bitmap(exp) => {
                *matching -= exp;
            }
            ExpiredUpTo::Many => {
                let mut drop_slots = Vec::new();
                for s in &*matching {
                    if self.is_expired(s as usize, now_ms) {
                        drop_slots.push(s);
                    }
                }
                if drop_slots.len() <= 256 {
                    for s in drop_slots {
                        matching.remove(s);
                    }
                } else {
                    *matching -= RoaringBitmap::from_sorted_iter(drop_slots)
                        .expect("expired subset of matching ascends strictly");
                }
            }
        }
    }

    /// Remove every slot expired at `now_ms` from `bm`, keeping `bm` borrowed when none of its
    /// slots has expired.
    pub(crate) fn filter_expired_cow<'a>(
        &self,
        bm: std::borrow::Cow<'a, RoaringBitmap>,
        now_ms: u64,
    ) -> std::borrow::Cow<'a, RoaringBitmap> {
        let limit = bm.len() as usize;
        if limit == 0 {
            return bm;
        }
        match self.expired_up_to(now_ms, limit) {
            ExpiredUpTo::None => bm,
            ExpiredUpTo::Small(slots) => {
                let mut out = bm;
                for s in slots {
                    if out.contains(s) {
                        out.to_mut().remove(s);
                    }
                }
                out
            }
            ExpiredUpTo::Bitmap(exp) => {
                if bm.is_disjoint(&exp) {
                    bm
                } else {
                    std::borrow::Cow::Owned(bm.as_ref() - &exp)
                }
            }
            ExpiredUpTo::Many => {
                let mut drop_slots = Vec::new();
                for s in bm.iter() {
                    if self.is_expired(s as usize, now_ms) {
                        drop_slots.push(s);
                    }
                }
                if drop_slots.is_empty() {
                    return bm;
                }
                let mut owned = bm.into_owned();
                if drop_slots.len() <= 256 {
                    for s in drop_slots {
                        owned.remove(s);
                    }
                } else {
                    owned -= RoaringBitmap::from_sorted_iter(drop_slots)
                        .expect("expired subset of bm ascends strictly");
                }
                std::borrow::Cow::Owned(owned)
            }
        }
    }

    /// Expired slots at `now_ms`, or `None` when nothing has expired (the common fast path).
    pub(crate) fn expired_bitmap(&self, now_ms: u64) -> Option<RoaringBitmap> {
        if !self.may_have_expired(now_ms) {
            return None;
        }
        if self.delta_len() == 0 {
            return self.main.expired_bitmap(now_ms);
        }
        let mut expired = self.main.expired_bitmap(now_ms).unwrap_or_default();
        self.frozen.mask(&mut expired, now_ms);
        self.active.mask(&mut expired, now_ms);
        (!expired.is_empty()).then_some(expired)
    }

    /// Slots the Delta layers decide.
    pub(crate) fn delta_len(&self) -> usize {
        self.frozen.len + self.active.len
    }

    /// Start a fold: `active` becomes frozen. False when there is nothing to fold. A frozen
    /// layer left by a fold that gave up stays and is folded first.
    pub(crate) fn freeze(&mut self) -> bool {
        if self.frozen.len == 0 {
            self.frozen = std::mem::take(&mut self.active);
        }
        self.frozen.len > 0
    }

    /// The Main a fold installs: Main with the frozen layer on top. `O(Main)`.
    pub(crate) fn build_next_main(&self) -> FoldedExpiry {
        FoldedExpiry {
            from: Arc::clone(&self.main),
            frozen: Arc::clone(&self.frozen.shards),
            main: self.frozen.over(&self.main),
        }
    }

    /// Replace Main and the frozen layer with `next`, unless a reset or another fold came first.
    /// While `next` exists it shares Main, so no write changed Main in place meanwhile.
    pub(crate) fn install_main(&mut self, next: FoldedExpiry) -> bool {
        if !Arc::ptr_eq(&self.main, &next.from) || !Arc::ptr_eq(&self.frozen.shards, &next.frozen) {
            return false;
        }
        self.main = Arc::new(next.main);
        self.frozen = ExpiryDelta::default();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn expiry_parsing_and_validation() {
        assert_eq!(expiry_of(&crate::payload!({"expires_at_ms": 5})), Some(5));
        assert_eq!(expiry_of(&crate::payload!({"expires_at_ms": null})), None);
        assert_eq!(
            expiry_of(&crate::payload!({"nested": {"expires_at_ms": 5}})),
            None
        );
        assert!(validate_expiry(&crate::payload!({})).is_ok());
        assert!(validate_expiry(&crate::payload!({"expires_at_ms": null})).is_ok());
        assert!(validate_expiry(&crate::payload!({"expires_at_ms": 0})).is_ok());
        for bad in [json!(-1), json!(1.5), json!("1"), json!(true), json!([1])] {
            assert!(validate_expiry(&crate::payload!({ "expires_at_ms": bad })).is_err());
        }
    }

    #[test]
    fn index_tracks_set_remove_remap() {
        let mut idx = ExpiryIndex::default();
        idx.set(0, Some(10));
        idx.set(2, Some(20));
        idx.set(3, Some(10));
        idx.set(3, None);
        assert_eq!(idx.len(), 2);
        assert!(idx.expired_bitmap(9).is_none());
        assert_eq!(idx.expired_bitmap(10).map(|b| b.len()), Some(1));
        assert_eq!(
            (idx.get(0), idx.get(1), idx.get(usize::MAX)),
            (Some(10), None, None)
        );
        assert_eq!(
            idx.expired_bitmap(u64::MAX)
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 2]
        );
        let r = idx.remapped(&[2, 1]);
        assert_eq!(r.entries(), vec![(0, 20)]);
        assert_eq!(
            ExpiryIndex::from_entries(&idx.entries()).entries(),
            idx.entries()
        );
        idx.remove(0);
        idx.remove(usize::MAX);
        assert_eq!(idx.entries(), vec![(2, 20)]);
        idx.remove(2);
        assert_eq!(idx.len(), 0);
    }

    /// Writes to a shared Main land in the Delta, a write during a fold hides the frozen layer,
    /// and a fold installs the same expiries (or gives up after a reset).
    #[test]
    fn layers_override_fold_and_give_up() {
        let mut l = ExpiryLayers::from_entries(&[(0, 10), (1, 20), (2, 30)]);
        l.set(3, Some(5));
        let reader = l.clone();
        l.set(0, None);
        l.set(1, Some(40));
        l.set(4, Some(15));
        assert_eq!(l.delta_len(), 3);
        assert!(l.freeze());
        let fold = l.build_next_main();
        // A second freeze keeps the frozen layer of the fold in progress.
        assert!(l.freeze() && l.frozen.len == 3);
        l.set(1, Some(8));
        l.set(4, None);
        l.set(5, Some(1));
        let want = [None, Some(8), Some(30), Some(5), None, Some(1)];
        let check = |l: &ExpiryLayers| {
            assert_eq!((0..6).map(|s| l.get(s)).collect::<Vec<_>>(), want);
            assert_eq!(l.len(), 4);
            let at = |now| l.expired_bitmap(now).map(|b| b.iter().collect::<Vec<_>>());
            assert_eq!(
                (at(0), at(5), at(8)),
                (None, Some(vec![3, 5]), Some(vec![1, 3, 5]))
            );
            assert_eq!(l.entries(), vec![(1, 8), (2, 30), (3, 5), (5, 1)]);
        };
        check(&l);
        assert!(l.install_main(fold));
        assert_eq!(l.delta_len(), 3);
        check(&l);
        assert_eq!(reader.get(0), Some(10));
        assert_eq!(reader.len(), 4);
        // A remap during a fold resets the layers; the fold gives up.
        let _shared = l.clone();
        l.set(2, None);
        assert!(l.freeze());
        let fold = l.build_next_main();
        l = l.remapped(&[1, 3]);
        assert!(!l.install_main(fold));
        assert_eq!(l.entries(), vec![(0, 8), (1, 5)]);
        l.clear();
        assert!(!l.freeze());
    }

    #[test]
    fn clocks() {
        let c = ManualClock::new(5);
        c.advance(3);
        assert_eq!(c.now_ms(), 8);
        c.set(1);
        assert_eq!(c.now_ms(), 1);
        assert!(SystemClock.now_ms() > 1_600_000_000_000);
    }
}
