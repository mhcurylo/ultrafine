//! Three-valued filter evaluation over field indexes.

use std::collections::HashMap;
use std::ops::Bound;

use roaring::{MultiOps, RoaringBitmap};
use serde_json::Value;

use crate::filter::{FilterExpr, FilterValue};

use super::field::non_iso_keyword;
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

pub(super) fn evaluate_keyword(
    expr: &FilterExpr,
    live: &RoaringBitmap,
    fallback: &RoaringBitmap,
    scalar: &HashMap<String, RoaringBitmap>,
    elem: &HashMap<String, RoaringBitmap>,
    arrays: &RoaringBitmap,
) -> EvalPlan {
    let unc = fallback.clone();
    match expr {
        FilterExpr::Eq { value, .. } => {
            let Some(s) = keyword(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: scalar.get(s).cloned().unwrap_or_default(),
                uncertain: unc,
            }
        }
        FilterExpr::Ne { value, .. } => {
            let Some(s) = keyword(value) else {
                return EvalPlan::uncovered(live);
            };
            let mut def = live - fallback;
            if let Some(bm) = scalar.get(s) {
                def -= bm;
            }
            EvalPlan {
                definite: def,
                uncertain: unc,
            }
        }
        FilterExpr::In { values, .. } | FilterExpr::Any { values, .. } => {
            let Some(keys) = values.iter().map(keyword).collect::<Option<Vec<_>>>() else {
                return EvalPlan::uncovered(live);
            };
            let mut def = RoaringBitmap::new();
            for s in keys {
                if let Some(bm) = elem.get(s) {
                    def |= bm;
                }
            }
            EvalPlan {
                definite: def,
                uncertain: unc,
            }
        }
        FilterExpr::Nin { values, .. } => {
            let Some(keys) = values.iter().map(keyword).collect::<Option<Vec<_>>>() else {
                return EvalPlan::uncovered(live);
            };
            let mut excluded = RoaringBitmap::new();
            for s in keys {
                if let Some(bm) = elem.get(s) {
                    excluded |= bm;
                }
            }
            EvalPlan {
                definite: (live - fallback) - &excluded,
                uncertain: unc,
            }
        }
        FilterExpr::All { values, .. } => {
            let Some(keys) = values.iter().map(keyword).collect::<Option<Vec<_>>>() else {
                return EvalPlan::uncovered(live);
            };
            if keys.is_empty() {
                return EvalPlan {
                    definite: arrays.clone(),
                    uncertain: unc,
                };
            }
            let Some(mut def) = elem.get(keys[0]).cloned() else {
                return EvalPlan {
                    definite: RoaringBitmap::new(),
                    uncertain: unc,
                };
            };
            for s in &keys[1..] {
                match elem.get(*s) {
                    Some(bm) => def &= bm,
                    None => {
                        def.clear();
                        break;
                    }
                }
            }
            EvalPlan {
                definite: def,
                uncertain: unc,
            }
        }
        _ => EvalPlan::uncovered(live),
    }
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
        Some(keys.into_iter().map(key).union())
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

/// [`evaluate_keyword`] restricted to `cand`, a subset of `live`.
pub(super) fn probe_keyword(
    expr: &FilterExpr,
    cand: &RoaringBitmap,
    fallback: &RoaringBitmap,
    scalar: &HashMap<String, RoaringBitmap>,
    elem: &HashMap<String, RoaringBitmap>,
    arrays: &RoaringBitmap,
) -> EvalPlan {
    let uncovered = || EvalPlan {
        definite: RoaringBitmap::new(),
        uncertain: cand.clone(),
    };
    let any = |m: &HashMap<String, RoaringBitmap>, keys: Vec<&str>| {
        keys.into_iter()
            .filter_map(|s| m.get(s))
            .map(|bm| cand & bm)
            .union()
    };
    let definite = match expr {
        FilterExpr::Eq { value, .. } => match keyword(value) {
            Some(s) => scalar.get(s).map(|bm| cand & bm).unwrap_or_default(),
            None => return uncovered(),
        },
        FilterExpr::Ne { value, .. } => match keyword(value) {
            Some(s) => match scalar.get(s) {
                Some(bm) => (cand - fallback) - bm,
                None => cand - fallback,
            },
            None => return uncovered(),
        },
        FilterExpr::In { values, .. } | FilterExpr::Any { values, .. } => match keywords(values) {
            Some(k) => any(elem, k),
            None => return uncovered(),
        },
        FilterExpr::Nin { values, .. } => match keywords(values) {
            Some(k) => (cand - fallback) - any(elem, k),
            None => return uncovered(),
        },
        FilterExpr::All { values, .. } => match keywords(values) {
            None => return uncovered(),
            Some(k) if k.is_empty() => cand & arrays,
            Some(k) => {
                let mut def = cand.clone();
                for s in k {
                    match elem.get(s) {
                        Some(bm) => def &= bm,
                        None => {
                            def.clear();
                            break;
                        }
                    }
                }
                def
            }
        },
        _ => return uncovered(),
    };
    EvalPlan {
        definite,
        uncertain: cand & fallback,
    }
}

/// An upper bound on the slots [`evaluate_keyword`] returns; `live` for the complement
/// operators and values no keyword matches.
pub(super) fn estimate_keyword(
    expr: &FilterExpr,
    live: u64,
    fallback: u64,
    scalar: &HashMap<String, RoaringBitmap>,
    elem: &HashMap<String, RoaringBitmap>,
    arrays: &RoaringBitmap,
) -> u64 {
    let len = |m: &HashMap<String, RoaringBitmap>, s: &str| m.get(s).map_or(0, RoaringBitmap::len);
    let n = match expr {
        FilterExpr::Eq { value, .. } => match keyword(value) {
            Some(s) => len(scalar, s),
            None => return live,
        },
        FilterExpr::In { values, .. } | FilterExpr::Any { values, .. } => {
            match values.iter().map(keyword).collect::<Option<Vec<_>>>() {
                Some(k) => k.into_iter().map(|s| len(elem, s)).sum(),
                None => return live,
            }
        }
        FilterExpr::All { values, .. } => {
            match values.iter().map(keyword).collect::<Option<Vec<_>>>() {
                Some(k) => k.first().map_or(arrays.len(), |s| len(elem, s)),
                None => return live,
            }
        }
        _ => return live,
    };
    (n + fallback).min(live)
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
            let mut def = RoaringBitmap::new();
            for k in keys {
                def |= map.key_slots(keyed, k);
            }
            EvalPlan {
                definite: def,
                uncertain: unc,
            }
        }
        OrderedOp::Nin(values) => {
            let Some(keys) = values.iter().map(key_of).collect::<Option<Vec<_>>>() else {
                return EvalPlan::uncovered(live);
            };
            let mut excluded = RoaringBitmap::new();
            for k in keys {
                excluded |= map.key_slots(keyed, k);
            }
            EvalPlan {
                definite: (live - fallback) - &excluded,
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
