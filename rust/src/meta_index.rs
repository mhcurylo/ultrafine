//! Opt-in compressed metadata indexes (`roaring::RoaringBitmap` + sorted `BTreeMap` ranges)
//! with sound three-valued (`definite` / `uncertain`) evaluation against `FilterExpr`.

use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;
use std::sync::Arc;

use roaring::{MultiOps, RoaringBitmap};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, UltrafineError};
use crate::filter::{FilterExpr, lookup_field, number_as_i128, parse_iso_datetime_nanos};

/// Field index type for opt-in payload metadata indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldIndexType {
    Keyword,
    Integer,
    Float,
    Bool,
    Datetime,
}

impl FieldIndexType {
    /// Parse a field index type name (case-insensitive).
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "keyword" => Ok(Self::Keyword),
            "integer" | "int" => Ok(Self::Integer),
            "float" => Ok(Self::Float),
            "bool" | "boolean" => Ok(Self::Bool),
            "datetime" | "date" => Ok(Self::Datetime),
            other => Err(UltrafineError::InvalidParameter(format!(
                "unsupported payload index type '{other}' (expected keyword, integer, float, bool, or datetime)"
            ))),
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Keyword => "keyword",
            Self::Integer => "integer",
            Self::Float => "float",
            Self::Bool => "bool",
            Self::Datetime => "datetime",
        }
    }
}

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
    fn uncovered(live: &RoaringBitmap) -> Self {
        Self {
            definite: RoaringBitmap::new(),
            uncertain: live.clone(),
        }
    }

    fn all_live(live: &RoaringBitmap) -> Self {
        Self {
            definite: live.clone(),
            uncertain: RoaringBitmap::new(),
        }
    }

    fn complement(&self, live: &RoaringBitmap) -> Self {
        let possible = &self.definite | &self.uncertain;
        Self {
            definite: live - &possible,
            uncertain: self.uncertain.clone(),
        }
    }

    fn and(plans: impl IntoIterator<Item = Self>, live: &RoaringBitmap) -> Self {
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

    fn or(plans: impl IntoIterator<Item = Self>, live: &RoaringBitmap) -> Self {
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

fn is_empty_value(val: Option<&Value>) -> bool {
    match val {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(Value::Array(a)) => a.is_empty(),
        Some(Value::Object(m)) => m.is_empty(),
        Some(_) => false,
    }
}

fn non_iso_keyword(v: &Value) -> Option<&str> {
    match v {
        Value::String(s) if parse_iso_datetime_nanos(s).is_none() => Some(s.as_str()),
        _ => None,
    }
}

fn f64_to_ordered_u64(v: f64) -> u64 {
    let canon = if v == 0.0 { 0.0 } else { v };
    let bits = canon.to_bits();
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1u64 << 63)
    }
}

fn exact_f64_key(v: &Value) -> Option<u64> {
    let Value::Number(n) = v else {
        return None;
    };
    if let Some(i) = number_as_i128(n) {
        if i.unsigned_abs() > (1u128 << 53) {
            return None;
        }
        return Some(f64_to_ordered_u64(i as f64));
    }
    n.as_f64().filter(|f| f.is_finite()).map(f64_to_ordered_u64)
}

fn exact_i128_key(v: &Value) -> Option<i128> {
    let Value::Number(n) = v else {
        return None;
    };
    number_as_i128(n)
}

fn exact_datetime_key(v: &Value) -> Option<i128> {
    match v {
        Value::String(s) => parse_iso_datetime_nanos(s),
        _ => None,
    }
}

fn exact_bool_key(v: &Value) -> Option<bool> {
    v.as_bool()
}

fn remap_bitmap(bm: &RoaringBitmap, old_to_new: &[u32]) -> RoaringBitmap {
    RoaringBitmap::from_sorted_iter(bm.iter().filter_map(|s| {
        let mapped = old_to_new[s as usize];
        (mapped != u32::MAX).then_some(mapped)
    }))
    .expect("live_slots remapping preserves strictly sorted order")
}

fn remap_btree<K: Ord + Clone>(map: &mut BTreeMap<K, RoaringBitmap>, old_to_new: &[u32]) {
    let old = std::mem::take(map);
    for (k, bm) in old {
        let remapped = remap_bitmap(&bm, old_to_new);
        debug_assert!(!remapped.is_empty());
        map.insert(k, remapped);
    }
}

fn remap_hashmap<K: Eq + std::hash::Hash>(map: &mut HashMap<K, RoaringBitmap>, old_to_new: &[u32]) {
    let old = std::mem::take(map);
    for (k, bm) in old {
        let remapped = remap_bitmap(&bm, old_to_new);
        debug_assert!(!remapped.is_empty());
        map.insert(k, remapped);
    }
}

fn btree_remove_slot<K: Ord>(map: &mut BTreeMap<K, RoaringBitmap>, key: &K, slot: u32) {
    let bm = map
        .get_mut(key)
        .expect("indexed slot key present in BTreeMap");
    bm.remove(slot);
    if bm.is_empty() {
        map.remove(key);
    }
}

fn hash_remove_slot(map: &mut HashMap<String, RoaringBitmap>, key: &str, slot: u32) {
    let bm = map
        .get_mut(key)
        .expect("indexed slot key present in HashMap");
    bm.remove(slot);
    if bm.is_empty() {
        map.remove(key);
    }
}

#[derive(Debug, Clone)]
enum FieldIndexData {
    Keyword {
        scalar: HashMap<String, RoaringBitmap>,
        elem: HashMap<String, RoaringBitmap>,
        arrays: RoaringBitmap,
    },
    Integer(BTreeMap<i128, RoaringBitmap>),
    Float(BTreeMap<u64, RoaringBitmap>),
    Bool(BTreeMap<bool, RoaringBitmap>),
    Datetime(BTreeMap<i128, RoaringBitmap>),
}

#[derive(Debug, Clone)]
struct FieldIndex {
    kind: FieldIndexType,
    non_empty: RoaringBitmap,
    fallback: RoaringBitmap,
    /// Ordered kinds: slots holding a key in the map (each holds exactly one). Lets a range be
    /// evaluated as `keyed - (keys outside)` when the outside has fewer keys.
    keyed: RoaringBitmap,
    data: FieldIndexData,
}

impl FieldIndex {
    fn new(kind: FieldIndexType) -> Self {
        let data = match kind {
            FieldIndexType::Keyword => FieldIndexData::Keyword {
                scalar: HashMap::new(),
                elem: HashMap::new(),
                arrays: RoaringBitmap::new(),
            },
            FieldIndexType::Integer => FieldIndexData::Integer(BTreeMap::new()),
            FieldIndexType::Float => FieldIndexData::Float(BTreeMap::new()),
            FieldIndexType::Bool => FieldIndexData::Bool(BTreeMap::new()),
            FieldIndexType::Datetime => FieldIndexData::Datetime(BTreeMap::new()),
        };
        Self {
            kind,
            non_empty: RoaringBitmap::new(),
            fallback: RoaringBitmap::new(),
            keyed: RoaringBitmap::new(),
            data,
        }
    }

    fn insert(&mut self, slot: u32, raw_val: Option<&Value>) {
        if !is_empty_value(raw_val) {
            self.non_empty.insert(slot);
        }
        let Some(val) = raw_val else {
            return;
        };
        if val.is_null() {
            return;
        }
        match &mut self.data {
            FieldIndexData::Keyword {
                scalar,
                elem,
                arrays,
            } => {
                if let Some(s) = non_iso_keyword(val) {
                    scalar.entry(s.to_owned()).or_default().insert(slot);
                    elem.entry(s.to_owned()).or_default().insert(slot);
                } else if let Value::Array(arr) = val {
                    let mut items = Vec::with_capacity(arr.len());
                    for item in arr {
                        if let Some(s) = non_iso_keyword(item) {
                            items.push(s);
                        } else {
                            self.fallback.insert(slot);
                            return;
                        }
                    }
                    arrays.insert(slot);
                    for s in items {
                        elem.entry(s.to_owned()).or_default().insert(slot);
                    }
                } else {
                    self.fallback.insert(slot);
                }
            }
            FieldIndexData::Integer(map) => match exact_i128_key(val) {
                Some(k) => {
                    map.entry(k).or_default().insert(slot);
                    self.keyed.insert(slot);
                }
                None => {
                    self.fallback.insert(slot);
                }
            },
            FieldIndexData::Float(map) => match exact_f64_key(val) {
                Some(k) => {
                    map.entry(k).or_default().insert(slot);
                    self.keyed.insert(slot);
                }
                None => {
                    self.fallback.insert(slot);
                }
            },
            FieldIndexData::Bool(map) => match exact_bool_key(val) {
                Some(k) => {
                    map.entry(k).or_default().insert(slot);
                    self.keyed.insert(slot);
                }
                None => {
                    self.fallback.insert(slot);
                }
            },
            FieldIndexData::Datetime(map) => match exact_datetime_key(val) {
                Some(k) => {
                    map.entry(k).or_default().insert(slot);
                    self.keyed.insert(slot);
                }
                None => {
                    self.fallback.insert(slot);
                }
            },
        }
    }

    fn remove(&mut self, slot: u32, raw_val: Option<&Value>) {
        self.non_empty.remove(slot);
        let Some(val) = raw_val else {
            return;
        };
        if val.is_null() {
            return;
        }
        if self.fallback.remove(slot) {
            return;
        }
        self.keyed.remove(slot);
        match &mut self.data {
            FieldIndexData::Keyword {
                scalar,
                elem,
                arrays,
            } => {
                if let Some(s) = non_iso_keyword(val) {
                    hash_remove_slot(scalar, s, slot);
                    hash_remove_slot(elem, s, slot);
                } else {
                    let arr = val
                        .as_array()
                        .expect("non-fallback keyword is string or array");
                    arrays.remove(slot);
                    for item in arr {
                        let s =
                            non_iso_keyword(item).expect("non-fallback array contains keywords");
                        hash_remove_slot(elem, s, slot);
                    }
                }
            }
            FieldIndexData::Integer(map) => {
                btree_remove_slot(map, &exact_i128_key(val).expect("non-fallback i128"), slot);
            }
            FieldIndexData::Float(map) => {
                btree_remove_slot(map, &exact_f64_key(val).expect("non-fallback f64"), slot);
            }
            FieldIndexData::Bool(map) => {
                btree_remove_slot(map, &exact_bool_key(val).expect("non-fallback bool"), slot);
            }
            FieldIndexData::Datetime(map) => {
                btree_remove_slot(
                    map,
                    &exact_datetime_key(val).expect("non-fallback dt"),
                    slot,
                );
            }
        }
    }

    /// Add every entry of `d`, an index of the same kind over slots this one does not hold.
    fn absorb(&mut self, d: &Self) {
        fn union<K: Clone + Ord>(
            m: &mut BTreeMap<K, RoaringBitmap>,
            d: &BTreeMap<K, RoaringBitmap>,
        ) {
            for (k, b) in d {
                *m.entry(k.clone()).or_default() |= b;
            }
        }
        fn union_hash(m: &mut HashMap<String, RoaringBitmap>, d: &HashMap<String, RoaringBitmap>) {
            for (k, b) in d {
                *m.entry(k.clone()).or_default() |= b;
            }
        }
        self.non_empty |= &d.non_empty;
        self.fallback |= &d.fallback;
        self.keyed |= &d.keyed;
        match (&mut self.data, &d.data) {
            (
                FieldIndexData::Keyword {
                    scalar,
                    elem,
                    arrays,
                },
                FieldIndexData::Keyword {
                    scalar: ds,
                    elem: de,
                    arrays: da,
                },
            ) => {
                union_hash(scalar, ds);
                union_hash(elem, de);
                *arrays |= da;
            }
            (FieldIndexData::Integer(m), FieldIndexData::Integer(dm))
            | (FieldIndexData::Datetime(m), FieldIndexData::Datetime(dm)) => union(m, dm),
            (FieldIndexData::Float(m), FieldIndexData::Float(dm)) => union(m, dm),
            (FieldIndexData::Bool(m), FieldIndexData::Bool(dm)) => union(m, dm),
            _ => unreachable!("a Delta field has its Main field's kind"),
        }
    }

    fn remap(&mut self, old_to_new: &[u32]) {
        self.non_empty = remap_bitmap(&self.non_empty, old_to_new);
        self.fallback = remap_bitmap(&self.fallback, old_to_new);
        self.keyed = remap_bitmap(&self.keyed, old_to_new);
        match &mut self.data {
            FieldIndexData::Keyword {
                scalar,
                elem,
                arrays,
            } => {
                remap_hashmap(scalar, old_to_new);
                remap_hashmap(elem, old_to_new);
                *arrays = remap_bitmap(arrays, old_to_new);
            }
            FieldIndexData::Integer(m) => remap_btree(m, old_to_new),
            FieldIndexData::Float(m) => remap_btree(m, old_to_new),
            FieldIndexData::Bool(m) => remap_btree(m, old_to_new),
            FieldIndexData::Datetime(m) => remap_btree(m, old_to_new),
        }
    }

    fn evaluate_leaf(&self, expr: &FilterExpr, live: &RoaringBitmap) -> EvalPlan {
        if let FilterExpr::IsEmpty { .. } = expr {
            return EvalPlan {
                definite: live - &self.non_empty,
                uncertain: RoaringBitmap::new(),
            };
        }
        if let FieldIndexData::Keyword {
            scalar,
            elem,
            arrays,
        } = &self.data
        {
            return evaluate_keyword(expr, live, &self.fallback, scalar, elem, arrays);
        }
        let op = match expr {
            FilterExpr::Eq { value, .. } => OrderedOp::Eq(value),
            FilterExpr::Ne { value, .. } => OrderedOp::Ne(value),
            FilterExpr::Gt { value, .. } => OrderedOp::Gt(value),
            FilterExpr::Gte { value, .. } => OrderedOp::Gte(value),
            FilterExpr::Lt { value, .. } => OrderedOp::Lt(value),
            FilterExpr::Lte { value, .. } => OrderedOp::Lte(value),
            FilterExpr::In { values, .. } => OrderedOp::In(values),
            FilterExpr::Nin { values, .. } => OrderedOp::Nin(values),
            FilterExpr::Any { values, .. } => OrderedOp::Any(values),
            FilterExpr::All { values, .. } => OrderedOp::All(values),
            _ => return EvalPlan::uncovered(live),
        };
        match &self.data {
            FieldIndexData::Integer(m) => {
                evaluate_ordered_map(op, live, &self.fallback, &self.keyed, m, exact_i128_key)
            }
            FieldIndexData::Float(m) => {
                evaluate_ordered_map(op, live, &self.fallback, &self.keyed, m, exact_f64_key)
            }
            FieldIndexData::Bool(m) => {
                evaluate_ordered_map(op, live, &self.fallback, &self.keyed, m, exact_bool_key)
            }
            FieldIndexData::Datetime(m) => {
                evaluate_ordered_map(op, live, &self.fallback, &self.keyed, m, exact_datetime_key)
            }
            FieldIndexData::Keyword { .. } => unreachable!("handled above"),
        }
    }
}

enum OrderedOp<'a> {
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

fn evaluate_keyword(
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

fn evaluate_ordered_map<K: Ord + Copy>(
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

fn leaf_field_key(expr: &FilterExpr) -> Option<&str> {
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

/// Store-wide opt-in per-field metadata index manager paired with the live slot bitmap.
#[derive(Debug, Clone, Default)]
pub(crate) struct MetadataIndex {
    live: RoaringBitmap,
    fields: BTreeMap<String, FieldIndex>,
}

impl MetadataIndex {
    pub fn new() -> Self {
        Self {
            live: RoaringBitmap::new(),
            fields: BTreeMap::new(),
        }
    }

    pub fn has_fields(&self) -> bool {
        !self.fields.is_empty()
    }

    /// Unindex live `slot`, whose indexed values (in field order) are `vals`.
    fn remove_values(&mut self, slot: u32, vals: &[Option<Value>]) {
        self.live.remove(slot);
        for (idx, v) in self.fields.values_mut().zip(vals) {
            idx.remove(slot, v.as_ref());
        }
    }

    /// Add every entry of `d`, an index with the same fields over slots this one does not hold.
    fn absorb(&mut self, d: &Self) {
        if d.live.is_empty() {
            return;
        }
        self.live |= &d.live;
        for (f, idx) in &mut self.fields {
            if let Some(di) = d.fields.get(f) {
                idx.absorb(di);
            }
        }
    }

    /// An index with this one's fields and no slots.
    fn empty_like(&self) -> Self {
        Self {
            live: RoaringBitmap::new(),
            fields: self
                .fields
                .iter()
                .map(|(k, idx)| (k.clone(), FieldIndex::new(idx.kind)))
                .collect(),
        }
    }

    /// Leaf keys of `expr` without an index, each with the index kind its filter value implies
    /// (first occurrence wins). Leaves no index can serve (`contains`, `icontains`, `wildcard`,
    /// `is_empty`, a range over a non-datetime string, a null or composite value) imply none.
    pub fn missing_indexes(&self, expr: &FilterExpr) -> Vec<(String, FieldIndexType)> {
        let mut out: Vec<(String, FieldIndexType)> = Vec::new();
        self.collect_missing(expr, &mut out);
        out
    }

    fn collect_missing(&self, expr: &FilterExpr, out: &mut Vec<(String, FieldIndexType)>) {
        let (key, value, range) = match expr {
            FilterExpr::And { filters } | FilterExpr::Or { filters } => {
                for f in filters {
                    self.collect_missing(f, out);
                }
                return;
            }
            FilterExpr::Not { filter } => return self.collect_missing(filter, out),
            FilterExpr::Eq { key, value } | FilterExpr::Ne { key, value } => (key, value, false),
            FilterExpr::Gt { key, value }
            | FilterExpr::Gte { key, value }
            | FilterExpr::Lt { key, value }
            | FilterExpr::Lte { key, value } => (key, value, true),
            FilterExpr::In { key, values }
            | FilterExpr::Nin { key, values }
            | FilterExpr::Any { key, values }
            | FilterExpr::All { key, values } => match values.first() {
                Some(v) => (key, v, false),
                None => return,
            },
            FilterExpr::Contains { .. }
            | FilterExpr::IContains { .. }
            | FilterExpr::IsEmpty { .. }
            | FilterExpr::Wildcard { .. } => return,
        };
        if self.fields.contains_key(key) || out.iter().any(|(k, _)| k == key) {
            return;
        }
        let kind = match value {
            Value::Number(n) if number_as_i128(n).is_some() => FieldIndexType::Integer,
            Value::Number(_) => FieldIndexType::Float,
            Value::Bool(_) if !range => FieldIndexType::Bool,
            Value::String(s) if parse_iso_datetime_nanos(s).is_some() => FieldIndexType::Datetime,
            Value::String(_) if !range => FieldIndexType::Keyword,
            _ => return,
        };
        out.push((key.clone(), kind));
    }

    pub fn schema(&self) -> Vec<(String, FieldIndexType)> {
        self.fields
            .iter()
            .map(|(k, idx)| (k.clone(), idx.kind))
            .collect()
    }

    pub fn live_slots_vec(&self) -> Vec<usize> {
        self.live.iter().map(|s| s as usize).collect()
    }

    pub fn insert_slot(&mut self, slot: usize, payload: &Value) {
        let s = slot as u32;
        self.live.insert(s);
        for (field, idx) in &mut self.fields {
            idx.insert(s, lookup_field(payload, field));
        }
    }

    pub fn mark_live_only(&mut self, slot: usize) {
        self.live.insert(slot as u32);
    }

    pub fn remove_slot(&mut self, slot: usize, old_payload: Option<&Value>) {
        let s = slot as u32;
        self.live.remove(s);
        if let Some(payload) = old_payload {
            for (field, idx) in &mut self.fields {
                idx.remove(s, lookup_field(payload, field));
            }
        }
    }

    pub fn update_slot(&mut self, slot: usize, old_payload: &Value, new_payload: &Value) {
        let s = slot as u32;
        for (field, idx) in &mut self.fields {
            idx.remove(s, lookup_field(old_payload, field));
            idx.insert(s, lookup_field(new_payload, field));
        }
    }

    pub fn create_empty_field(&mut self, field: String, kind: FieldIndexType) {
        self.fields.insert(field, FieldIndex::new(kind));
    }

    pub fn index_slot_for_field(&mut self, field: &str, slot: usize, payload: &Value) {
        self.fields
            .get_mut(field)
            .expect("indexed field created before indexing slots")
            .insert(slot as u32, lookup_field(payload, field));
    }

    pub fn drop_field(&mut self, field: &str) -> bool {
        self.fields.remove(field).is_some()
    }

    pub fn remap(&mut self, live_slots: &[usize], old_n_slots: usize) {
        let mut old_to_new = vec![u32::MAX; old_n_slots];
        for (new_slot, &old_slot) in live_slots.iter().enumerate() {
            old_to_new[old_slot] = new_slot as u32;
        }
        self.live = remap_bitmap(&self.live, &old_to_new);
        for idx in self.fields.values_mut() {
            idx.remap(&old_to_new);
        }
    }

    pub fn evaluate(&self, expr: &FilterExpr) -> EvalPlan {
        match expr {
            FilterExpr::Wildcard { .. } => EvalPlan::all_live(&self.live),
            FilterExpr::And { filters } => {
                EvalPlan::and(filters.iter().map(|f| self.evaluate(f)), &self.live)
            }
            FilterExpr::Or { filters } => {
                EvalPlan::or(filters.iter().map(|f| self.evaluate(f)), &self.live)
            }
            FilterExpr::Not { filter } => self.evaluate(filter).complement(&self.live),
            other => {
                let Some(key) = leaf_field_key(other) else {
                    return EvalPlan::uncovered(&self.live);
                };
                match self.fields.get(key) {
                    Some(idx) => idx.evaluate_leaf(other, &self.live),
                    None => EvalPlan::uncovered(&self.live),
                }
            }
        }
    }
}

/// One Delta layer: `touched` holds every slot written while it was the top layer, which hides
/// that slot's entries in the layers below; `idx` holds the entries of those still live, and
/// `hidden` the values below of each live slot it hid, so a fold can unindex them.
#[derive(Debug, Clone, Default)]
struct MetaDelta {
    idx: MetadataIndex,
    touched: RoaringBitmap,
    hidden: Vec<(u32, Vec<Option<Value>>)>,
}

impl MetaDelta {
    fn of(main: &MetadataIndex) -> Self {
        Self {
            idx: main.empty_like(),
            ..Self::default()
        }
    }

    fn is_empty(&self) -> bool {
        self.touched.is_empty()
    }
}

/// Delta layer shards, by slot: a write to a shared layer copies one shard.
const META_SHARDS: usize = 64;

fn meta_shard(slot: u32) -> usize {
    slot as usize % META_SHARDS
}

/// One Delta layer as [`META_SHARDS`] copy-on-write shards.
#[derive(Debug, Clone)]
struct DeltaShards {
    shards: Arc<[Arc<MetaDelta>; META_SHARDS]>,
    /// Slots the layer decides (`touched` over all shards).
    len: usize,
}

impl DeltaShards {
    fn of(main: &MetadataIndex) -> Self {
        let empty = Arc::new(MetaDelta::of(main));
        Self {
            shards: Arc::new(std::array::from_fn(|_| Arc::clone(&empty))),
            len: 0,
        }
    }

    fn get(&self, slot: u32) -> &MetaDelta {
        &self.shards[meta_shard(slot)]
    }

    fn get_mut(&mut self, slot: u32) -> &mut MetaDelta {
        Arc::make_mut(&mut Arc::make_mut(&mut self.shards)[meta_shard(slot)])
    }

    fn decides(&self, slot: u32) -> bool {
        self.len > 0 && self.get(slot).touched.contains(slot)
    }

    fn nonempty(&self) -> impl Iterator<Item = &MetaDelta> {
        self.shards
            .iter()
            .map(|d| &**d)
            .filter(|d| self.len > 0 && !d.is_empty())
    }

    /// `plan` (of the layers below) with this layer on top. The shards hold disjoint slots, so
    /// the layer applies as one union of `touched` and one of matches.
    fn mask(&self, plan: &mut EvalPlan, expr: &FilterExpr) {
        if self.len == 0 {
            return;
        }
        let (mut definite, mut uncertain) = (Vec::new(), Vec::new());
        for d in self.nonempty() {
            let e = d.idx.evaluate(expr);
            definite.push(e.definite);
            uncertain.push(e.uncertain);
        }
        let touched = self.nonempty().map(|d| &d.touched).union();
        plan.definite -= &touched;
        plan.uncertain -= &touched;
        plan.definite |= definite.union();
        plan.uncertain |= uncertain.union();
    }

    /// `below` with this layer on top: a copy of `below` plus `O(layer)` changes.
    fn over(&self, below: &MetadataIndex) -> MetadataIndex {
        let mut next = below.clone();
        for d in self.nonempty() {
            for (slot, vals) in &d.hidden {
                next.remove_values(*slot, vals);
            }
        }
        for d in self.nonempty() {
            next.absorb(&d.idx);
        }
        next
    }
}

/// Payload indexes as an immutable Main under two small Delta layers (`frozen` while a fold
/// builds the next Main, `active`), so a write to a version a reader shares copies one Delta
/// shard.
///
/// A slot is decided by the top layer whose `touched` holds it, else by Main. A filter matches
/// a slot by that slot's payload alone, so masking each layer's matches by the slots the layers
/// above it decide equals evaluating one index over every slot.
#[derive(Debug, Clone)]
pub(crate) struct MetaLayers {
    main: Arc<MetadataIndex>,
    frozen: DeltaShards,
    active: DeltaShards,
}

/// The next Main from [`MetaLayers::build_next_main`], with the layers it was built from.
pub(crate) struct FoldedMeta {
    from: Arc<MetadataIndex>,
    frozen: Arc<[Arc<MetaDelta>; META_SHARDS]>,
    main: MetadataIndex,
}

impl MetaLayers {
    pub fn from_main(main: MetadataIndex) -> Self {
        let active = DeltaShards::of(&main);
        Self {
            frozen: active.clone(),
            active,
            main: Arc::new(main),
        }
    }

    pub fn new() -> Self {
        Self::from_main(MetadataIndex::new())
    }

    pub fn has_fields(&self) -> bool {
        self.main.has_fields()
    }

    pub fn missing_indexes(&self, expr: &FilterExpr) -> Vec<(String, FieldIndexType)> {
        self.main.missing_indexes(expr)
    }

    pub fn schema(&self) -> Vec<(String, FieldIndexType)> {
        self.main.schema()
    }

    pub fn live_slots_vec(&self) -> Vec<usize> {
        let mut live = self.main.live.clone();
        for layer in [&self.frozen, &self.active] {
            if layer.len > 0 {
                live -= layer.nonempty().map(|d| &d.touched).union();
                live |= layer.nonempty().map(|d| &d.idx.live).union();
            }
        }
        live.iter().map(|s| s as usize).collect()
    }

    pub fn evaluate(&self, expr: &FilterExpr) -> EvalPlan {
        let mut plan = self.main.evaluate(expr);
        for layer in [&self.frozen, &self.active] {
            layer.mask(&mut plan, expr);
        }
        plan
    }

    /// The layer that takes a write to live or new `slot` whose payload is `old`: Main while no
    /// other version shares it and no Delta layer decides the slot, else `active`.
    fn target(&mut self, slot: u32, old: Option<&Value>) -> Target<'_> {
        if self.active.decides(slot) {
            return Target::Active(&mut self.active.get_mut(slot).idx);
        }
        let in_frozen = self.frozen.decides(slot);
        if !in_frozen && Arc::get_mut(&mut self.main).is_some() {
            return Target::Main(Arc::get_mut(&mut self.main).expect("unshared"));
        }
        let below = if in_frozen {
            &self.frozen.get(slot).idx
        } else {
            &*self.main
        };
        let vals = below.live.contains(slot).then(|| {
            below
                .fields
                .keys()
                .map(|f| old.and_then(|p| lookup_field(p, f)).cloned())
                .collect()
        });
        self.active.len += 1;
        let d = self.active.get_mut(slot);
        d.touched.insert(slot);
        d.hidden.extend(vals.map(|v| (slot, v)));
        Target::Hidden(&mut d.idx)
    }

    pub fn insert_slot(&mut self, slot: usize, payload: &Value) {
        match self.target(slot as u32, None) {
            Target::Main(m) | Target::Active(m) | Target::Hidden(m) => m.insert_slot(slot, payload),
        }
    }

    pub fn remove_slot(&mut self, slot: usize, old_payload: Option<&Value>) {
        match self.target(slot as u32, old_payload) {
            Target::Main(m) | Target::Active(m) => m.remove_slot(slot, old_payload),
            Target::Hidden(_) => {}
        }
    }

    pub fn update_slot(&mut self, slot: usize, old_payload: &Value, new_payload: &Value) {
        match self.target(slot as u32, Some(old_payload)) {
            Target::Main(m) | Target::Active(m) => m.update_slot(slot, old_payload, new_payload),
            Target::Hidden(m) => m.insert_slot(slot, new_payload),
        }
    }

    /// Slots the Delta layers decide.
    pub fn delta_len(&self) -> usize {
        self.frozen.len + self.active.len
    }

    /// Fold the Delta layers into Main in place (copying Main if shared), for the `O(slots)`
    /// operations: building or dropping a field, compaction.
    fn flat_mut(&mut self) -> &mut MetadataIndex {
        if self.delta_len() > 0 {
            let next = self.active.over(&self.frozen.over(&self.main));
            self.reset(next);
        }
        Arc::make_mut(&mut self.main)
    }

    fn reset(&mut self, main: MetadataIndex) {
        self.active = DeltaShards::of(&main);
        self.frozen = self.active.clone();
        self.main = Arc::new(main);
    }

    /// Add the empty field `field`, then Main to fill it.
    pub fn create_empty_field(
        &mut self,
        field: String,
        kind: FieldIndexType,
    ) -> &mut MetadataIndex {
        self.flat_mut().create_empty_field(field, kind);
        let main = std::mem::take(Arc::make_mut(&mut self.main));
        self.reset(main);
        Arc::make_mut(&mut self.main)
    }

    pub fn drop_field(&mut self, field: &str) -> bool {
        let removed = self.flat_mut().drop_field(field);
        let main = std::mem::take(Arc::make_mut(&mut self.main));
        self.reset(main);
        removed
    }

    pub fn clear_data(&mut self) {
        self.reset(self.main.empty_like());
    }

    pub fn remap(&mut self, live_slots: &[usize], old_n_slots: usize) {
        self.flat_mut().remap(live_slots, old_n_slots);
    }

    /// Start a fold: `active` becomes frozen. False when there is nothing to fold. A frozen
    /// layer left by a fold that gave up stays and is folded first.
    pub fn freeze(&mut self) -> bool {
        if self.frozen.len == 0 {
            let empty = DeltaShards::of(&self.main);
            self.frozen = std::mem::replace(&mut self.active, empty);
        }
        self.frozen.len > 0
    }

    /// The Main a fold installs: Main with the frozen layer on top. `O(Main)`.
    pub fn build_next_main(&self) -> FoldedMeta {
        FoldedMeta {
            from: Arc::clone(&self.main),
            frozen: Arc::clone(&self.frozen.shards),
            main: self.frozen.over(&self.main),
        }
    }

    /// Replace Main and the frozen layer with `next`, unless a reset or another fold came first.
    /// While `next` exists it shares Main, so no write changed Main in place meanwhile.
    pub fn install_main(&mut self, next: FoldedMeta) -> bool {
        if !Arc::ptr_eq(&self.main, &next.from) || !Arc::ptr_eq(&self.frozen.shards, &next.frozen) {
            return false;
        }
        self.main = Arc::new(next.main);
        self.frozen = DeltaShards::of(&self.main);
        true
    }
}

enum Target<'a> {
    /// Main, changed in place.
    Main(&'a mut MetadataIndex),
    /// `active`, which holds the slot's entries.
    Active(&'a mut MetadataIndex),
    /// `active`, which now hides the slot's entries below; a new payload is indexed here.
    Hidden(&'a mut MetadataIndex),
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn flat(payloads: &[Option<Value>]) -> MetadataIndex {
        let mut m = MetadataIndex::new();
        m.create_empty_field("tag".into(), FieldIndexType::Keyword);
        m.create_empty_field("n".into(), FieldIndexType::Integer);
        for (s, p) in payloads.iter().enumerate() {
            if let Some(p) = p {
                m.insert_slot(s, p);
            }
        }
        m
    }

    /// Layered and flat indexes over the same payloads answer every filter alike.
    fn same(l: &MetaLayers, payloads: &[Option<Value>]) {
        let f = flat(payloads);
        assert_eq!(l.live_slots_vec(), f.live_slots_vec());
        for j in [
            r#"{"op":"eq","key":"tag","value":"a"}"#,
            r#"{"op":"ne","key":"tag","value":"a"}"#,
            r#"{"op":"gte","key":"n","value":2}"#,
            r#"{"op":"not","filter":{"op":"lt","key":"n","value":3}}"#,
        ] {
            let e = FilterExpr::from_json(j).unwrap();
            let (a, b) = (l.evaluate(&e), f.evaluate(&e));
            assert_eq!((a.definite, a.uncertain), (b.definite, b.uncertain), "{j}");
        }
    }

    /// Writes to a shared Main land in the Delta, a write during a fold hides the frozen layer,
    /// and a fold installs an index equal to the flat one (or gives up after a reset).
    #[test]
    fn layers_mask_fold_and_give_up() {
        let p = |t: &str, n: i64| Some(json!({"tag": t, "n": n}));
        let mut payloads = vec![p("a", 1), p("b", 2), p("a", 3)];
        let mut l = MetaLayers::from_main(flat(&payloads));
        let reader = l.clone();
        let write = |l: &mut MetaLayers, payloads: &mut Vec<Option<Value>>, s: usize, v| {
            match (payloads.get(s).cloned().flatten(), &v) {
                (Some(old), Some(new)) => l.update_slot(s, &old, new),
                (Some(old), None) => l.remove_slot(s, Some(&old)),
                (None, Some(new)) => l.insert_slot(s, new),
                (None, None) => {}
            }
            if s >= payloads.len() {
                payloads.resize(s + 1, None);
            }
            payloads[s] = v;
        };
        write(&mut l, &mut payloads, 0, p("b", 5));
        write(&mut l, &mut payloads, 1, None);
        write(&mut l, &mut payloads, 3, p("a", 2));
        same(&l, &payloads);
        assert!(l.freeze());
        let fold = l.build_next_main();
        // A second freeze keeps the frozen layer of the fold in progress.
        assert!(l.freeze() && l.frozen.len == 3);
        write(&mut l, &mut payloads, 0, p("a", 0));
        write(&mut l, &mut payloads, 3, None);
        write(&mut l, &mut payloads, 2, p("c", 9));
        write(&mut l, &mut payloads, 4, p("a", 4));
        write(&mut l, &mut payloads, 6, None);
        same(&l, &payloads);
        assert!(l.install_main(fold));
        same(&l, &payloads);
        same(&reader, &[p("a", 1), p("b", 2), p("a", 3)]);
        // A field change during a fold flattens the layers; the fold gives up.
        let _shared = l.clone();
        write(&mut l, &mut payloads, 4, p("d", 1));
        assert!(l.freeze());
        let fold = l.build_next_main();
        assert!(!l.drop_field("missing"));
        assert!(!l.install_main(fold));
        assert_eq!(l.delta_len(), 0);
        same(&l, &payloads);
        l.clear_data();
        assert!(!l.freeze());
        assert!(l.live_slots_vec().is_empty());
    }
}
