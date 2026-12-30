//! Three-valued filter evaluation over field indexes.

use std::borrow::Borrow;
use std::ops::{BitOrAssign, Bound};

use roaring::{MultiOps, RoaringBitmap};
use serde_json::Value;

use crate::filter::{FilterExpr, FilterValue};

use super::field::non_iso_keyword;
use super::keyword::{KeySlots, KeywordKeys};
use super::ordered::OrderedKeys;

/// Three-valued filter evaluation plan over live slot IDs (`slot as u32`).
///
/// Invariants: `definite` and `uncertain` are disjoint subsets of `live`.
/// Slots in `definite` satisfy the filter without reading `payloads.bin`; slots in `uncertain`
/// must be verified via `FilterExpr::matches`.
#[derive(Debug, Clone)]
pub(crate) struct EvalPlan {
    pub definite: RoaringBitmap,
    pub uncertain: RoaringBitmap,
}

impl EvalPlan {
    pub(super) fn uncovered(live: &RoaringBitmap) -> Self {
        Self {
            definite: RoaringBitmap::new(),
            uncertain: live.clone(),
        }
    }

    pub(super) fn all_live(live: &RoaringBitmap) -> Self {
        Self {
            definite: live.clone(),
            uncertain: RoaringBitmap::new(),
        }
    }

    pub(super) fn complement(&self, live: &RoaringBitmap) -> Self {
        let possible = &self.definite | &self.uncertain;
        Self {
            definite: live - &possible,
            uncertain: self.uncertain.clone(),
        }
    }

    pub(super) fn and(plans: impl IntoIterator<Item = Self>, live: &RoaringBitmap) -> Self {
        let mut items: Vec<Self> = plans.into_iter().collect();
        if items.is_empty() {
            return Self::all_live(live);
        }
        items.sort_unstable_by_key(|p| p.definite.len() + p.uncertain.len());
        let mut iter = items.into_iter();
        let first = iter.next().expect("non-empty");
        let (mut def, mut unc) = (first.definite, first.uncertain);
        for p in iter {
            if def.is_empty() && unc.is_empty() {
                break;
            }
            if unc.is_empty() && p.uncertain.is_empty() {
                def &= &p.definite;
            } else {
                let next_def = &def & &p.definite;
                if !unc.is_empty() {
                    def |= &unc;
                }
                if p.uncertain.is_empty() {
                    def &= &p.definite;
                } else {
                    def &= &p.definite | &p.uncertain;
                }
                def -= &next_def;
                unc = def;
                def = next_def;
            }
        }
        Self {
            definite: def,
            uncertain: unc,
        }
    }

    pub(super) fn or(plans: impl IntoIterator<Item = Self>, live: &RoaringBitmap) -> Self {
        let mut def = RoaringBitmap::new();
        let mut unc = RoaringBitmap::new();
        let live_len = live.len();
        for p in plans {
            def |= &p.definite;
            unc = (&unc | &p.uncertain) - &def;
            if def.len() == live_len {
                break;
            }
        }
        Self {
            definite: def,
            uncertain: unc,
        }
    }
}

pub(super) enum OrderedOp<'a> {
    Eq(&'a FilterValue),
    Ne(&'a FilterValue),
    Gt(&'a FilterValue),
    Gte(&'a FilterValue),
    Lt(&'a FilterValue),
    Lte(&'a FilterValue),
    In(&'a [FilterValue]),
    Nin(&'a [FilterValue]),
    Any(&'a [FilterValue]),
    All(&'a [FilterValue]),
}

/// Every slot of `sets`. Merging sets one by one costs time quadratic in their number;
/// [`MultiOps::union`] has a fixed cost per 65,536-slot container, so when many sets hold few
/// slots altogether or few per container, collecting and sorting avoids sweeping sparse
/// containers. Few sets are merged as they come: holding all of them first costs more than the
/// merge saves.
fn union<S: Borrow<RoaringBitmap>>(sets: impl ExactSizeIterator<Item = S>) -> RoaringBitmap
where
    RoaringBitmap: BitOrAssign<S>,
{
    const MANY: usize = 16;
    const SMALL_TOTAL: u64 = 2048;
    const SMALL_PER_CONTAINER: u64 = 48;
    if sets.len() < MANY {
        let mut out = RoaringBitmap::new();
        for s in sets {
            out |= s;
        }
        return out;
    }
    let sets: Vec<S> = sets.collect();
    let last = sets.iter().filter_map(|s| s.borrow().max()).max();
    let containers = last.map_or(0, |slot| u64::from(slot >> 16) + 1);
    let small = SMALL_TOTAL.max(SMALL_PER_CONTAINER * containers);
    let mut total = 0u64;
    for s in &sets {
        total += s.borrow().len();
        if total > small {
            return sets.iter().map(Borrow::borrow).union();
        }
    }
    let mut slots = Vec::with_capacity(total as usize);
    for s in &sets {
        slots.extend(s.borrow().iter());
    }
    slots.sort_unstable();
    slots.dedup();
    RoaringBitmap::from_sorted_iter(slots).expect("sorted and deduplicated slots ascend strictly")
}

/// The maps of a keyword field: `scalar` for string values, `elem` for the items of arrays of
/// strings, `arrays` the slots of those arrays.
#[derive(Clone, Copy)]
pub(super) struct KeywordMaps<'a> {
    pub scalar: &'a KeywordKeys,
    pub elem: &'a KeywordKeys,
    pub arrays: &'a RoaringBitmap,
}

impl<'a> KeywordMaps<'a> {
    /// The slots whose value is `s` or an array holding it, in two parts.
    fn holders(&self, s: &str) -> [KeySlots<'a>; 2] {
        [self.scalar.get(s), self.elem.get(s)]
    }

    /// The slots holding any of `keys`, within `cand` if given.
    fn any(&self, keys: &[&str], cand: Option<&RoaringBitmap>) -> RoaringBitmap {
        let (mut many, mut ones) = (Vec::new(), Vec::new());
        for hit in keys.iter().flat_map(|s| self.holders(s)) {
            match (hit, cand) {
                (KeySlots::Many(bm), _) => many.push(bm),
                (KeySlots::One(s), Some(c)) if !c.contains(s) => {}
                (KeySlots::One(s), _) => ones.push(s),
                (KeySlots::Absent, _) => {}
            }
        }
        let mut out = match cand {
            Some(c) => union(many.into_iter().map(|bm| c & bm)),
            None => union(many.into_iter()),
        };
        ones.sort_unstable();
        out.extend(ones);
        out
    }

    /// The slots holding every one of `keys` (not empty), within `cand` if given.
    fn all(&self, keys: &[&str], cand: Option<&RoaringBitmap>) -> RoaringBitmap {
        let mut out = self.any(&keys[..1], cand);
        for s in &keys[1..] {
            if out.is_empty() {
                break;
            }
            out = self.any(&[s], Some(&out));
        }
        out
    }
}

/// The plan of a keyword operator over `within`: every live slot, or with `probe` a subset of
/// them, to which both sets are then restricted.
fn plan_keyword(
    expr: &FilterExpr,
    within: &RoaringBitmap,
    probe: bool,
    fallback: &RoaringBitmap,
    maps: KeywordMaps<'_>,
) -> EvalPlan {
    let cand = probe.then_some(within);
    let restrict = |bm: &RoaringBitmap| cand.map_or_else(|| bm.clone(), |c| c & bm);
    let scalar = |s: &str| match maps.scalar.get(s) {
        KeySlots::Many(bm) => restrict(bm),
        KeySlots::One(s) if cand.is_none_or(|c| c.contains(s)) => RoaringBitmap::from([s]),
        _ => RoaringBitmap::new(),
    };
    let not = |m: RoaringBitmap| (within - fallback) - m;
    let definite = match expr {
        FilterExpr::Eq { value, .. } => keyword(value).map(scalar),
        FilterExpr::Ne { value, .. } => keyword(value).map(|s| not(scalar(s))),
        FilterExpr::In { values, .. } | FilterExpr::Any { values, .. } => {
            keywords(values).map(|k| maps.any(&k, cand))
        }
        FilterExpr::Nin { values, .. } => keywords(values).map(|k| not(maps.any(&k, cand))),
        FilterExpr::All { values, .. } => keywords(values).map(|k| {
            if k.is_empty() {
                restrict(maps.arrays)
            } else {
                maps.all(&k, cand)
            }
        }),
        _ => None,
    };
    match definite {
        Some(definite) => EvalPlan {
            definite,
            uncertain: restrict(fallback),
        },
        None => EvalPlan::uncovered(within),
    }
}

pub(super) fn evaluate_keyword(
    expr: &FilterExpr,
    live: &RoaringBitmap,
    fallback: &RoaringBitmap,
    maps: KeywordMaps<'_>,
) -> EvalPlan {
    plan_keyword(expr, live, false, fallback, maps)
}

/// [`evaluate_keyword`] restricted to `cand`, a subset of `live`.
pub(super) fn probe_keyword(
    expr: &FilterExpr,
    cand: &RoaringBitmap,
    fallback: &RoaringBitmap,
    maps: KeywordMaps<'_>,
) -> EvalPlan {
    plan_keyword(expr, cand, true, fallback, maps)
}

/// `a` and `b` both lower bounds: the tighter one (larger key; `Excluded` at an equal key).
fn tighter_lo<K: Ord>(a: Bound<K>, b: Bound<K>) -> Bound<K> {
    match (&a, &b) {
        (Bound::Unbounded, _) => b,
        (_, Bound::Unbounded) => a,
        (Bound::Included(x) | Bound::Excluded(x), Bound::Included(y) | Bound::Excluded(y)) => {
            if x > y || (x == y && matches!(a, Bound::Excluded(_))) {
                a
            } else {
                b
            }
        }
    }
}

/// `a` and `b` both upper bounds: the tighter one (smaller key; `Excluded` at an equal key).
fn tighter_hi<K: Ord>(a: Bound<K>, b: Bound<K>) -> Bound<K> {
    match (&a, &b) {
        (Bound::Unbounded, _) => b,
        (_, Bound::Unbounded) => a,
        (Bound::Included(x) | Bound::Excluded(x), Bound::Included(y) | Bound::Excluded(y)) => {
            if x < y || (x == y && matches!(a, Bound::Excluded(_))) {
                a
            } else {
                b
            }
        }
    }
}

/// The conjunction of the range leaves `leaves` (each `Gt`, `Gte`, `Lt` or `Lte` on this
/// field) as one two-sided range: the tightest lower and upper bound. `None` when a leaf is
/// not a range or its value has no key of this field's type (each leaf is then evaluated on
/// its own).
pub(super) fn evaluate_ordered_bounds<K: Ord + Copy, M: OrderedKeys<K>>(
    leaves: &[&FilterExpr],
    fallback: &RoaringBitmap,
    keyed: &RoaringBitmap,
    map: &M,
    extract: fn(&Value) -> Option<K>,
) -> Option<EvalPlan> {
    let (lo, hi) = range_bounds(leaves, extract)?;
    Some(EvalPlan {
        definite: map.range_slots(keyed, lo, hi),
        uncertain: fallback.clone(),
    })
}

/// The tightest `(lo, hi)` of the range leaves `leaves`, or `None` when a leaf is not a range
/// or its value has no key of this field's type.
pub(super) fn range_bounds<K: Ord + Copy>(
    leaves: &[&FilterExpr],
    extract: fn(&Value) -> Option<K>,
) -> Option<(Bound<K>, Bound<K>)> {
    let key_of = |v: &FilterValue| v.as_json().and_then(extract);
    let (mut lo, mut hi) = (Bound::Unbounded, Bound::Unbounded);
    for leaf in leaves {
        match leaf {
            FilterExpr::Gt { value, .. } => lo = tighter_lo(lo, Bound::Excluded(key_of(value)?)),
            FilterExpr::Gte { value, .. } => lo = tighter_lo(lo, Bound::Included(key_of(value)?)),
            FilterExpr::Lt { value, .. } => hi = tighter_hi(hi, Bound::Excluded(key_of(value)?)),
            FilterExpr::Lte { value, .. } => hi = tighter_hi(hi, Bound::Included(key_of(value)?)),
            _ => return None,
        }
    }
    Some((lo, hi))
}

/// [`evaluate_ordered_bounds`] restricted to `cand` (both sets intersected with it).
pub(super) fn probe_ordered_bounds<K: Ord + Copy, M: OrderedKeys<K>>(
    leaves: &[&FilterExpr],
    cand: &RoaringBitmap,
    fallback: &RoaringBitmap,
    keyed: &RoaringBitmap,
    map: &M,
    extract: fn(&Value) -> Option<K>,
) -> Option<EvalPlan> {
    let (lo, hi) = range_bounds(leaves, extract)?;
    Some(EvalPlan {
        definite: map.probe_slots(keyed, cand, lo, hi),
        uncertain: cand & fallback,
    })
}

/// The `(lo, hi)` an ordered operator selects keys by, for the operators that select one range.
fn op_range<K: Copy>(
    op: &OrderedOp<'_>,
    extract: fn(&Value) -> Option<K>,
) -> Option<Option<(Bound<K>, Bound<K>)>> {
    let key_of = |v: &FilterValue| v.as_json().and_then(extract);
    let one = |v: &FilterValue, f: fn(K) -> (Bound<K>, Bound<K>)| key_of(v).map(f);
    Some(match op {
        OrderedOp::Eq(v) | OrderedOp::Ne(v) => one(v, |k| (Bound::Included(k), Bound::Included(k))),
        OrderedOp::Gt(v) => one(v, |k| (Bound::Excluded(k), Bound::Unbounded)),
        OrderedOp::Gte(v) => one(v, |k| (Bound::Included(k), Bound::Unbounded)),
        OrderedOp::Lt(v) => one(v, |k| (Bound::Unbounded, Bound::Excluded(k))),
        OrderedOp::Lte(v) => one(v, |k| (Bound::Unbounded, Bound::Included(k))),
        _ => return None,
    })
}

/// [`evaluate_ordered_map`] restricted to `cand`, a subset of `live`: both sets intersected
/// with `cand`, without building a set over the other live slots.
pub(super) fn probe_ordered_map<K: Ord + Copy, M: OrderedKeys<K>>(
    op: OrderedOp<'_>,
    cand: &RoaringBitmap,
    fallback: &RoaringBitmap,
    keyed: &RoaringBitmap,
    map: &M,
    extract: fn(&Value) -> Option<K>,
) -> EvalPlan {
    let uncovered = || EvalPlan {
        definite: RoaringBitmap::new(),
        uncertain: cand.clone(),
    };
    let key_of = |v: &FilterValue| v.as_json().and_then(extract);
    let key = |k: K| map.probe_slots(keyed, cand, Bound::Included(k), Bound::Included(k));
    let keys_in = |values: &[FilterValue]| -> Option<RoaringBitmap> {
        let keys = values.iter().map(key_of).collect::<Option<Vec<_>>>()?;
        Some(map.probe_keys(keyed, cand, &keys))
    };
    let definite = match &op {
        OrderedOp::Ne(_) | OrderedOp::Nin(_) => {
            let hit = match &op {
                OrderedOp::Nin(values) => keys_in(values),
                _ => op_range(&op, extract)
                    .flatten()
                    .map(|(lo, hi)| map.probe_slots(keyed, cand, lo, hi)),
            };
            let Some(hit) = hit else {
                return uncovered();
            };
            (cand - fallback) - hit
        }
        OrderedOp::In(values) | OrderedOp::Any(values) => match keys_in(values) {
            Some(d) => d,
            None => return uncovered(),
        },
        OrderedOp::All(values) => {
            let Some(keys) = values.iter().map(key_of).collect::<Option<Vec<_>>>() else {
                return uncovered();
            };
            match keys.first() {
                Some(&first) if keys.iter().all(|&k| k == first) => key(first),
                _ => RoaringBitmap::new(),
            }
        }
        _ => match op_range(&op, extract).flatten() {
            Some((lo, hi)) => map.probe_slots(keyed, cand, lo, hi),
            None => return uncovered(),
        },
    };
    EvalPlan {
        definite,
        uncertain: cand & fallback,
    }
}

/// An upper bound on the slots [`evaluate_ordered_map`] returns (definite or uncertain);
/// `live` for the complement operators and values the field cannot key.
pub(super) fn estimate_ordered_map<K: Ord + Copy, M: OrderedKeys<K>>(
    op: OrderedOp<'_>,
    live: u64,
    fallback: u64,
    map: &M,
    extract: fn(&Value) -> Option<K>,
) -> u64 {
    let key_of = |v: &FilterValue| v.as_json().and_then(extract);
    let key = |k: K| map.range_len(Bound::Included(k), Bound::Included(k));
    let n = match &op {
        OrderedOp::Ne(_) | OrderedOp::Nin(_) => return live,
        OrderedOp::In(values) | OrderedOp::Any(values) => {
            match values.iter().map(key_of).collect::<Option<Vec<_>>>() {
                Some(keys) => keys.into_iter().map(key).sum(),
                None => return live,
            }
        }
        OrderedOp::All(values) => match values.iter().map(key_of).collect::<Option<Vec<_>>>() {
            Some(keys) => keys.first().map_or(0, |&k| key(k)),
            None => return live,
        },
        _ => match op_range(&op, extract).flatten() {
            Some((lo, hi)) => map.range_len(lo, hi),
            None => return live,
        },
    };
    (n + fallback).min(live)
}

/// The string of an operand a keyword index can look up.
fn keyword(v: &FilterValue) -> Option<&str> {
    non_iso_keyword(v.as_json()?)
}

fn keywords(values: &[FilterValue]) -> Option<Vec<&str>> {
    values.iter().map(keyword).collect()
}

/// An upper bound on the slots [`evaluate_keyword`] returns; `live` for the complement
/// operators and values no keyword matches.
pub(super) fn estimate_keyword(
    expr: &FilterExpr,
    live: u64,
    fallback: u64,
    maps: KeywordMaps<'_>,
) -> u64 {
    let held = |s: &str| maps.holders(s).into_iter().map(KeySlots::len).sum::<u64>();
    let n = match expr {
        FilterExpr::Eq { value, .. } => keyword(value).map(|s| maps.scalar.get(s).len()),
        FilterExpr::In { values, .. } | FilterExpr::Any { values, .. } => {
            keywords(values).map(|k| k.into_iter().map(held).sum())
        }
        FilterExpr::All { values, .. } => {
            keywords(values).map(|k| k.first().map_or(maps.arrays.len(), |s| held(s)))
        }
        _ => None,
    };
    n.map_or(live, |n: u64| (n + fallback).min(live))
}

/// The field key of a one-sided range leaf (`Gt`, `Gte`, `Lt`, `Lte`), else `None`.
pub(super) fn range_leaf_key(expr: &FilterExpr) -> Option<&str> {
    match expr {
        FilterExpr::Gt { key, .. }
        | FilterExpr::Gte { key, .. }
        | FilterExpr::Lt { key, .. }
        | FilterExpr::Lte { key, .. } => Some(key.as_str()),
        _ => None,
    }
}

pub(super) fn evaluate_ordered_map<K: Ord + Copy, M: OrderedKeys<K>>(
    op: OrderedOp<'_>,
    live: &RoaringBitmap,
    fallback: &RoaringBitmap,
    keyed: &RoaringBitmap,
    map: &M,
    extract: fn(&Value) -> Option<K>,
) -> EvalPlan {
    let key_of = |v: &FilterValue| v.as_json().and_then(extract);
    let union_of = |keys: Vec<K>| union(keys.into_iter().map(|k| map.key_slots(keyed, k)));
    let unc = fallback.clone();
    match op {
        OrderedOp::Eq(value) => {
            let Some(k) = key_of(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.key_slots(keyed, k),
                uncertain: unc,
            }
        }
        OrderedOp::Ne(value) => {
            let Some(k) = key_of(value) else {
                return EvalPlan::uncovered(live);
            };
            let mut def = live - fallback;
            def -= map.key_slots(keyed, k);
            EvalPlan {
                definite: def,
                uncertain: unc,
            }
        }
        OrderedOp::Gt(value) => {
            let Some(k) = key_of(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.range_slots(keyed, Bound::Excluded(k), Bound::Unbounded),
                uncertain: unc,
            }
        }
        OrderedOp::Gte(value) => {
            let Some(k) = key_of(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.range_slots(keyed, Bound::Included(k), Bound::Unbounded),
                uncertain: unc,
            }
        }
        OrderedOp::Lt(value) => {
            let Some(k) = key_of(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.range_slots(keyed, Bound::Unbounded, Bound::Excluded(k)),
                uncertain: unc,
            }
        }
        OrderedOp::Lte(value) => {
            let Some(k) = key_of(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.range_slots(keyed, Bound::Unbounded, Bound::Included(k)),
                uncertain: unc,
            }
        }
        OrderedOp::In(values) | OrderedOp::Any(values) => {
            let Some(keys) = values.iter().map(key_of).collect::<Option<Vec<_>>>() else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: union_of(keys),
                uncertain: unc,
            }
        }
        OrderedOp::Nin(values) => {
            let Some(keys) = values.iter().map(key_of).collect::<Option<Vec<_>>>() else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: (live - fallback) - union_of(keys),
                uncertain: unc,
            }
        }
        OrderedOp::All(values) => {
            let Some(keys) = values.iter().map(key_of).collect::<Option<Vec<_>>>() else {
                return EvalPlan::uncovered(live);
            };
            let def = if let Some(&first) = keys.first() {
                if keys.iter().all(|&k| k == first) {
                    map.key_slots(keyed, first)
                } else {
                    RoaringBitmap::new()
                }
            } else {
                RoaringBitmap::new()
            };
            EvalPlan {
                definite: def,
                uncertain: unc,
            }
        }
    }
}

/// A leaf a field index answers: `is_empty`, or an operator over the field's keys.
pub(super) enum FieldLeaf<'a> {
    IsEmpty,
    Op(OrderedOp<'a>),
}

/// The field key and [`FieldLeaf`] of `expr`; `None` for the expressions no field index answers.
pub(super) fn field_leaf(expr: &FilterExpr) -> Option<(&str, FieldLeaf<'_>)> {
    use FieldLeaf::Op;
    let (key, leaf) = match expr {
        FilterExpr::Eq { key, value } => (key, Op(OrderedOp::Eq(value))),
        FilterExpr::Ne { key, value } => (key, Op(OrderedOp::Ne(value))),
        FilterExpr::Gt { key, value } => (key, Op(OrderedOp::Gt(value))),
        FilterExpr::Gte { key, value } => (key, Op(OrderedOp::Gte(value))),
        FilterExpr::Lt { key, value } => (key, Op(OrderedOp::Lt(value))),
        FilterExpr::Lte { key, value } => (key, Op(OrderedOp::Lte(value))),
        FilterExpr::In { key, values } => (key, Op(OrderedOp::In(values))),
        FilterExpr::Nin { key, values } => (key, Op(OrderedOp::Nin(values))),
        FilterExpr::Any { key, values } => (key, Op(OrderedOp::Any(values))),
        FilterExpr::All { key, values } => (key, Op(OrderedOp::All(values))),
        FilterExpr::IsEmpty { key } => (key, FieldLeaf::IsEmpty),
        FilterExpr::Contains { .. }
        | FilterExpr::IContains { .. }
        | FilterExpr::Wildcard { .. }
        | FilterExpr::And { .. }
        | FilterExpr::Or { .. }
        | FilterExpr::Not { .. } => return None,
    };
    Some((key.as_str(), leaf))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_matches_pairwise_for_small_and_large_many_sets() {
        // >= 16 sparse sets with small total cardinality across high slot IDs (`<= SMALL_TOTAL`).
        let small: Vec<RoaringBitmap> = (0u32..20)
            .map(|i| RoaringBitmap::from_iter((0u32..25).map(|j| i * 100_000 + j * 3)))
            .collect();
        let want_small = small.iter().fold(RoaringBitmap::new(), |acc, b| acc | b);
        assert_eq!(union(small.iter()), want_small);
        assert_eq!(union(small.into_iter()), want_small);

        // More than `SMALL_TOTAL` slots, but fewer than `SMALL_PER_CONTAINER` of each container.
        let sparse: Vec<RoaringBitmap> = (0u32..20)
            .map(|i| RoaringBitmap::from_iter((0u32..200).map(|j| i + j * 50_000)))
            .collect();
        let want_sparse = sparse.iter().fold(RoaringBitmap::new(), |acc, b| acc | b);
        assert_eq!(union(sparse.iter()), want_sparse);
        assert_eq!(union(sparse.into_iter()), want_sparse);

        // >= 16 sets exceeding both limits (`MultiOps::union` path).
        let large: Vec<RoaringBitmap> = (0u32..20)
            .map(|i| RoaringBitmap::from_iter((0u32..200).map(|j| i * 150 + j)))
            .collect();
        let want_large = large.iter().fold(RoaringBitmap::new(), |acc, b| acc | b);
        assert_eq!(union(large.iter()), want_large);
        assert_eq!(union(large.into_iter()), want_large);
    }
}
