//! Three-valued filter evaluation over field indexes.

use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;

use roaring::{MultiOps, RoaringBitmap};
use serde_json::Value;

use crate::filter::FilterExpr;

use super::field::non_iso_keyword;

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

pub(super) fn evaluate_ordered_map<K: Ord + Copy>(
    op: OrderedOp<'_>,
    live: &RoaringBitmap,
    fallback: &RoaringBitmap,
    keyed: &RoaringBitmap,
    map: &BTreeMap<K, RoaringBitmap>,
    extract: fn(&Value) -> Option<K>,
) -> EvalPlan {
    let unc = fallback.clone();
    // Slots keyed inside `(lo, hi)`; `outside` is the complementary key range. Walks both in
    // lockstep and unions the one that ends first: cost O(min(keys inside, keys outside)).
    let collect_range =
        |lo: Bound<K>, hi: Bound<K>, outside: (Bound<K>, Bound<K>)| -> RoaringBitmap {
            let mut inside_it = map.range((lo, hi)).map(|(_, bm)| bm);
            let mut outside_it = map.range(outside).map(|(_, bm)| bm);
            let mut inside = Vec::new();
            let mut out = Vec::new();
            loop {
                match inside_it.next() {
                    None => return inside.union(),
                    Some(bm) => inside.push(bm),
                }
                match outside_it.next() {
                    None => return keyed - out.union(),
                    Some(bm) => out.push(bm),
                }
            }
        };

    match op {
        OrderedOp::Eq(value) => {
            let Some(k) = extract(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: map.get(&k).cloned().unwrap_or_default(),
                uncertain: unc,
            }
        }
        OrderedOp::Ne(value) => {
            let Some(k) = extract(value) else {
                return EvalPlan::uncovered(live);
            };
            let mut def = live - fallback;
            if let Some(bm) = map.get(&k) {
                def -= bm;
            }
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
                definite: collect_range(
                    Bound::Excluded(k),
                    Bound::Unbounded,
                    (Bound::Unbounded, Bound::Included(k)),
                ),
                uncertain: unc,
            }
        }
        OrderedOp::Gte(value) => {
            let Some(k) = extract(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: collect_range(
                    Bound::Included(k),
                    Bound::Unbounded,
                    (Bound::Unbounded, Bound::Excluded(k)),
                ),
                uncertain: unc,
            }
        }
        OrderedOp::Lt(value) => {
            let Some(k) = extract(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: collect_range(
                    Bound::Unbounded,
                    Bound::Excluded(k),
                    (Bound::Included(k), Bound::Unbounded),
                ),
                uncertain: unc,
            }
        }
        OrderedOp::Lte(value) => {
            let Some(k) = extract(value) else {
                return EvalPlan::uncovered(live);
            };
            EvalPlan {
                definite: collect_range(
                    Bound::Unbounded,
                    Bound::Included(k),
                    (Bound::Excluded(k), Bound::Unbounded),
                ),
                uncertain: unc,
            }
        }
        OrderedOp::In(values) | OrderedOp::Any(values) => {
            let Some(keys) = values.iter().map(extract).collect::<Option<Vec<_>>>() else {
                return EvalPlan::uncovered(live);
            };
            let mut def = RoaringBitmap::new();
            for k in keys {
                if let Some(bm) = map.get(&k) {
                    def |= bm;
                }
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
                if let Some(bm) = map.get(&k) {
                    excluded |= bm;
                }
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
                    map.get(&first).cloned().unwrap_or_default()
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
