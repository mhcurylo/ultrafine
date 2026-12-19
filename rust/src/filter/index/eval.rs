//! Three-valued filter evaluation over field indexes.

use std::collections::HashMap;
use std::ops::Bound;

use roaring::RoaringBitmap;
use serde_json::Value;

use crate::filter::FilterExpr;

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
    Eq(&'a Value),
    Ne(&'a Value),
    Gt(&'a Value),
    Gte(&'a Value),
    Lt(&'a Value),
    Lte(&'a Value),
    In(&'a [Value]),
    Nin(&'a [Value]),
    Any(&'a [Value]),
    All(&'a [Value]),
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
            let Some(s) = non_iso_keyword(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: scalar.get(s).cloned().unwrap_or_default(),
                uncertain: unc,
            }
        }
        FilterExpr::Ne { value, .. } => {
            let Some(s) = non_iso_keyword(value) else {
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
            let Some(keys) = values
                .iter()
                .map(non_iso_keyword)
                .collect::<Option<Vec<_>>>()
            else {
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
            let Some(keys) = values
                .iter()
                .map(non_iso_keyword)
                .collect::<Option<Vec<_>>>()
            else {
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
            let Some(keys) = values
                .iter()
                .map(non_iso_keyword)
                .collect::<Option<Vec<_>>>()
            else {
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
    let (mut lo, mut hi) = (Bound::Unbounded, Bound::Unbounded);
    for leaf in leaves {
        match leaf {
            FilterExpr::Gt { value, .. } => lo = tighter_lo(lo, Bound::Excluded(extract(value)?)),
            FilterExpr::Gte { value, .. } => lo = tighter_lo(lo, Bound::Included(extract(value)?)),
            FilterExpr::Lt { value, .. } => hi = tighter_hi(hi, Bound::Excluded(extract(value)?)),
            FilterExpr::Lte { value, .. } => hi = tighter_hi(hi, Bound::Included(extract(value)?)),
            _ => return None,
        }
    }
    Some(EvalPlan {
        definite: map.range_slots(keyed, lo, hi),
        uncertain: fallback.clone(),
    })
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
    let unc = fallback.clone();
    match op {
        OrderedOp::Eq(value) => {
            let Some(k) = extract(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.key_slots(keyed, k),
                uncertain: unc,
            }
        }
        OrderedOp::Ne(value) => {
            let Some(k) = extract(value) else {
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
            let Some(k) = extract(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.range_slots(keyed, Bound::Excluded(k), Bound::Unbounded),
                uncertain: unc,
            }
        }
        OrderedOp::Gte(value) => {
            let Some(k) = extract(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.range_slots(keyed, Bound::Included(k), Bound::Unbounded),
                uncertain: unc,
            }
        }
        OrderedOp::Lt(value) => {
            let Some(k) = extract(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.range_slots(keyed, Bound::Unbounded, Bound::Excluded(k)),
                uncertain: unc,
            }
        }
        OrderedOp::Lte(value) => {
            let Some(k) = extract(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.range_slots(keyed, Bound::Unbounded, Bound::Included(k)),
                uncertain: unc,
            }
        }
        OrderedOp::In(values) | OrderedOp::Any(values) => {
            let Some(keys) = values.iter().map(extract).collect::<Option<Vec<_>>>() else {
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
            let Some(keys) = values.iter().map(extract).collect::<Option<Vec<_>>>() else {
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
            let Some(keys) = values.iter().map(extract).collect::<Option<Vec<_>>>() else {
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

pub(super) fn leaf_field_key(expr: &FilterExpr) -> Option<&str> {
    match expr {
        FilterExpr::Eq { key, .. }
        | FilterExpr::Ne { key, .. }
        | FilterExpr::Gt { key, .. }
        | FilterExpr::Gte { key, .. }
        | FilterExpr::Lt { key, .. }
        | FilterExpr::Lte { key, .. }
        | FilterExpr::In { key, .. }
        | FilterExpr::Nin { key, .. }
        | FilterExpr::Any { key, .. }
        | FilterExpr::All { key, .. }
        | FilterExpr::IsEmpty { key } => Some(key.as_str()),
        FilterExpr::Contains { .. }
        | FilterExpr::IContains { .. }
        | FilterExpr::Wildcard { .. }
        | FilterExpr::And { .. }
        | FilterExpr::Or { .. }
        | FilterExpr::Not { .. } => None,
    }
}
