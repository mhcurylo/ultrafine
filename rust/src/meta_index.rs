//! Opt-in compressed metadata indexes (`roaring::RoaringBitmap` + sorted `BTreeMap` ranges)
//! with sound three-valued (`definite` / `uncertain`) evaluation against `FilterExpr`.

use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;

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

    fn clear_data(&mut self) {
        self.non_empty.clear();
        self.fallback.clear();
        self.keyed.clear();
        match &mut self.data {
            FieldIndexData::Keyword {
                scalar,
                elem,
                arrays,
            } => {
                scalar.clear();
                elem.clear();
                arrays.clear();
            }
            FieldIndexData::Integer(m) => m.clear(),
            FieldIndexData::Float(m) => m.clear(),
            FieldIndexData::Bool(m) => m.clear(),
            FieldIndexData::Datetime(m) => m.clear(),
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
#[derive(Debug, Clone)]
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

    pub fn clear_data(&mut self) {
        self.live.clear();
        for idx in self.fields.values_mut() {
            idx.clear_data();
        }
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
