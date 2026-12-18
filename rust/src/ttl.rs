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
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use roaring::RoaringBitmap;
use serde_json::Value;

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
    #[must_use]
    pub fn new(now_ms: u64) -> Self {
        Self(AtomicU64::new(now_ms))
    }

    pub fn set(&self, now_ms: u64) {
        self.0.store(now_ms, Ordering::SeqCst);
    }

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
pub(crate) fn expiry_of(payload: &Value) -> Option<u64> {
    payload.get(EXPIRES_AT_KEY).and_then(Value::as_u64)
}

/// Reject a payload whose reserved key is neither absent, `null`, nor a non-negative integer.
pub(crate) fn validate_expiry(payload: &Value) -> Result<()> {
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

    #[must_use]
    pub(crate) fn contains(&self, slot: usize) -> bool {
        u32::try_from(slot).is_ok_and(|s| self.by_slot.contains_key(&s))
    }

    pub(crate) fn remove(&mut self, slot: usize) {
        let Ok(slot) = u32::try_from(slot) else {
            return;
        };
        if let Some(at) = self.by_slot.remove(&slot) {
            self.order.remove(&(at, slot));
        }
    }

    pub(crate) fn clear(&mut self) {
        self.by_slot.clear();
        self.order.clear();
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

    pub(crate) fn is_expired(&self, slot: usize, now_ms: u64) -> bool {
        u32::try_from(slot)
            .ok()
            .and_then(|s| self.by_slot.get(&s))
            .is_some_and(|&at| at <= now_ms)
    }

    fn expired_iter(&self, now_ms: u64) -> impl Iterator<Item = u32> + '_ {
        self.order
            .range(..=(now_ms, u32::MAX))
            .map(|&(_, slot)| slot)
    }

    pub(crate) fn any_expired(&self, now_ms: u64) -> bool {
        self.expired_iter(now_ms).next().is_some()
    }

    pub(crate) fn expired_count(&self, now_ms: u64) -> usize {
        self.expired_iter(now_ms).count()
    }

    /// Expired slots at `now_ms`, or `None` when nothing has expired (the common fast path).
    pub(crate) fn expired_bitmap(&self, now_ms: u64) -> Option<RoaringBitmap> {
        if !self.any_expired(now_ms) {
            return None;
        }
        Some(self.expired_iter(now_ms).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn expiry_parsing_and_validation() {
        assert_eq!(expiry_of(&json!({"expires_at_ms": 5})), Some(5));
        assert_eq!(expiry_of(&json!({"expires_at_ms": null})), None);
        assert_eq!(expiry_of(&json!({"nested": {"expires_at_ms": 5}})), None);
        assert_eq!(expiry_of(&json!(7)), None);
        assert!(validate_expiry(&json!({})).is_ok());
        assert!(validate_expiry(&json!(null)).is_ok());
        assert!(validate_expiry(&json!({"expires_at_ms": null})).is_ok());
        assert!(validate_expiry(&json!({"expires_at_ms": 0})).is_ok());
        for bad in [json!(-1), json!(1.5), json!("1"), json!(true), json!([1])] {
            assert!(validate_expiry(&json!({ "expires_at_ms": bad })).is_err());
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
        assert_eq!(idx.expired_count(10), 1);
        assert!(idx.is_expired(0, 10) && !idx.is_expired(2, 19) && !idx.is_expired(1, 99));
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
        idx.clear();
        assert_eq!(idx.len(), 0);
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
