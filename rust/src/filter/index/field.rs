//! Per-field index types, their builders and updates, and the store-wide `MetadataIndex`.

use std::collections::{BTreeMap, HashMap};

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, UltrafineError};
use crate::filter::{FilterExpr, lookup_field, number_as_i128, parse_iso_datetime_nanos};

use super::eval::{
    EvalPlan, OrderedOp, evaluate_keyword, evaluate_ordered_bounds, evaluate_ordered_map,
    leaf_field_key, range_leaf_key,
};
use super::ordered::{OrderedKeys, SortedKeys};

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

fn is_empty_value(val: Option<&Value>) -> bool {
    match val {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(Value::Array(a)) => a.is_empty(),
        Some(Value::Object(m)) => m.is_empty(),
        Some(_) => false,
    }
}

pub(super) fn non_iso_keyword(v: &Value) -> Option<&str> {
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

/// Slot renumbering after a compaction: `old_to_new[old]` is the new slot, `u32::MAX` for a
/// dropped one. `ascending` holds when the map preserves slot order, so each remapped bitmap
/// can be built from a sorted iterator.
pub(super) struct SlotMap<'a> {
    old_to_new: &'a [u32],
    ascending: bool,
}

impl SlotMap<'_> {
    pub(super) fn slot(&self, old: u32) -> Option<u32> {
        let m = self.old_to_new[old as usize];
        (m != u32::MAX).then_some(m)
    }

    pub(super) fn ascending(&self) -> bool {
        self.ascending
    }

    pub(super) fn bitmap(&self, bm: &RoaringBitmap) -> RoaringBitmap {
        let mapped = bm.iter().filter_map(|s| {
            let m = self.old_to_new[s as usize];
            (m != u32::MAX).then_some(m)
        });
        if self.ascending {
            RoaringBitmap::from_sorted_iter(mapped)
                .expect("an ascending slot map preserves strictly sorted order")
        } else {
            mapped.collect()
        }
    }

    fn hashmap<K: Eq + std::hash::Hash>(&self, map: &mut HashMap<K, RoaringBitmap>) {
        let old = std::mem::take(map);
        for (k, bm) in old {
            let remapped = self.bitmap(&bm);
            debug_assert!(!remapped.is_empty());
            map.insert(k, remapped);
        }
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
    Integer(SortedKeys<i128>),
    Float(SortedKeys<u64>),
    Bool(BTreeMap<bool, RoaringBitmap>),
    Datetime(SortedKeys<i128>),
}

#[derive(Debug, Clone)]
pub(super) struct FieldIndex {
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
            FieldIndexType::Integer => FieldIndexData::Integer(SortedKeys::default()),
            FieldIndexType::Float => FieldIndexData::Float(SortedKeys::default()),
            FieldIndexType::Bool => FieldIndexData::Bool(BTreeMap::new()),
            FieldIndexType::Datetime => FieldIndexData::Datetime(SortedKeys::default()),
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
                    OrderedKeys::insert(map, k, slot);
                    self.keyed.insert(slot);
                }
                None => {
                    self.fallback.insert(slot);
                }
            },
            FieldIndexData::Float(map) => match exact_f64_key(val) {
                Some(k) => {
                    OrderedKeys::insert(map, k, slot);
                    self.keyed.insert(slot);
                }
                None => {
                    self.fallback.insert(slot);
                }
            },
            FieldIndexData::Bool(map) => match exact_bool_key(val) {
                Some(k) => {
                    OrderedKeys::insert(map, k, slot);
                    self.keyed.insert(slot);
                }
                None => {
                    self.fallback.insert(slot);
                }
            },
            FieldIndexData::Datetime(map) => match exact_datetime_key(val) {
                Some(k) => {
                    OrderedKeys::insert(map, k, slot);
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
                OrderedKeys::remove(map, exact_i128_key(val).expect("non-fallback i128"), slot);
            }
            FieldIndexData::Float(map) => {
                OrderedKeys::remove(map, exact_f64_key(val).expect("non-fallback f64"), slot);
            }
            FieldIndexData::Bool(map) => {
                OrderedKeys::remove(map, exact_bool_key(val).expect("non-fallback bool"), slot);
            }
            FieldIndexData::Datetime(map) => {
                OrderedKeys::remove(map, exact_datetime_key(val).expect("non-fallback dt"), slot);
            }
        }
    }

    /// Add every entry of `d`, an index of the same kind over slots this one does not hold.
    pub(super) fn absorb(&mut self, d: &Self) {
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
            | (FieldIndexData::Datetime(m), FieldIndexData::Datetime(dm)) => m.absorb(dm),
            (FieldIndexData::Float(m), FieldIndexData::Float(dm)) => m.absorb(dm),
            (FieldIndexData::Bool(m), FieldIndexData::Bool(dm)) => m.absorb(dm),
            _ => unreachable!("a Delta field has its Main field's kind"),
        }
    }

    fn remap(&mut self, map: &SlotMap<'_>) {
        self.non_empty = map.bitmap(&self.non_empty);
        self.fallback = map.bitmap(&self.fallback);
        self.keyed = map.bitmap(&self.keyed);
        match &mut self.data {
            FieldIndexData::Keyword {
                scalar,
                elem,
                arrays,
            } => {
                map.hashmap(scalar);
                map.hashmap(elem);
                *arrays = map.bitmap(arrays);
            }
            FieldIndexData::Integer(m) | FieldIndexData::Datetime(m) => m.remap(map),
            FieldIndexData::Float(m) => m.remap(map),
            FieldIndexData::Bool(m) => OrderedKeys::remap(m, map),
        }
    }

    /// `ranks[slot]` = the position of the slot's scalar key in this field's key order, for
    /// every slot below `n_slots` holding one; `u32::MAX` for the rest (missing, `null`,
    /// arrays, values of another type). Key order: keywords by UTF-8 bytes, integers and
    /// datetimes numerically, floats numerically, `false < true`.
    fn key_ranks(&self, n_slots: usize) -> Vec<u32> {
        fn fill<'a>(ranks: &mut [u32], bitmaps: impl Iterator<Item = &'a RoaringBitmap>) {
            for (r, bm) in bitmaps.enumerate() {
                let r = u32::try_from(r).unwrap_or(u32::MAX - 1);
                for s in bm {
                    if let Some(x) = ranks.get_mut(s as usize) {
                        *x = r;
                    }
                }
            }
        }
        let mut ranks = vec![u32::MAX; n_slots];
        match &self.data {
            FieldIndexData::Keyword { scalar, .. } => {
                let mut keys: Vec<(&String, &RoaringBitmap)> = scalar.iter().collect();
                keys.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
                fill(&mut ranks, keys.into_iter().map(|(_, bm)| bm));
            }
            FieldIndexData::Integer(m) | FieldIndexData::Datetime(m) => m.fill_ranks(&mut ranks),
            FieldIndexData::Float(m) => m.fill_ranks(&mut ranks),
            FieldIndexData::Bool(m) => m.fill_ranks(&mut ranks),
        }
        ranks
    }

    /// The conjunction of range leaves on this field as one two-sided range; `None` for a
    /// keyword field or a leaf value with no key of this field's type.
    fn evaluate_ranges(&self, leaves: &[&FilterExpr]) -> Option<EvalPlan> {
        let (fb, keyed) = (&self.fallback, &self.keyed);
        match &self.data {
            FieldIndexData::Integer(m) => {
                evaluate_ordered_bounds(leaves, fb, keyed, m, exact_i128_key)
            }
            FieldIndexData::Float(m) => {
                evaluate_ordered_bounds(leaves, fb, keyed, m, exact_f64_key)
            }
            FieldIndexData::Bool(m) => {
                evaluate_ordered_bounds(leaves, fb, keyed, m, exact_bool_key)
            }
            FieldIndexData::Datetime(m) => {
                evaluate_ordered_bounds(leaves, fb, keyed, m, exact_datetime_key)
            }
            FieldIndexData::Keyword { .. } => None,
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

/// Store-wide opt-in per-field metadata index manager paired with the live slot bitmap.
#[derive(Debug, Clone, Default)]
pub(crate) struct MetadataIndex {
    pub(super) live: RoaringBitmap,
    pub(super) fields: BTreeMap<String, FieldIndex>,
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
    pub(super) fn remove_values(&mut self, slot: u32, vals: &[Option<Value>]) {
        self.live.remove(slot);
        for (idx, v) in self.fields.values_mut().zip(vals) {
            idx.remove(slot, v.as_ref());
        }
    }

    /// Add every entry of `d`, an index with the same fields over slots this one does not hold.
    pub(super) fn absorb(&mut self, d: &Self) {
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
    pub(super) fn empty_like(&self) -> Self {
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

    /// Renumber after a compaction: `live_slots[new] = old`, in any order.
    pub fn remap(&mut self, live_slots: &[usize], old_n_slots: usize) {
        let mut old_to_new = vec![u32::MAX; old_n_slots];
        for (new_slot, &old_slot) in live_slots.iter().enumerate() {
            old_to_new[old_slot] = new_slot as u32;
        }
        let map = SlotMap {
            old_to_new: &old_to_new,
            ascending: live_slots.is_sorted(),
        };
        self.live = map.bitmap(&self.live);
        for idx in self.fields.values_mut() {
            idx.remap(&map);
        }
    }

    /// [`FieldIndex::key_ranks`] of `field`, or `None` when `field` has no index.
    pub fn key_ranks(&self, field: &str, n_slots: usize) -> Option<Vec<u32>> {
        self.fields.get(field).map(|idx| idx.key_ranks(n_slots))
    }

    /// Plans of the children of an `And`. Two or more range leaves on one ordered field become
    /// one two-sided range (`gte a AND lt b` walks the keys in `[a, b)` once, instead of
    /// building `[a, +inf)` and `(-inf, b)` and intersecting them). Exact: an ordered index
    /// keys a slot at most once, and every other slot of the field is in its `fallback`.
    fn and_plans(&self, filters: &[FilterExpr]) -> Vec<EvalPlan> {
        let mut ranges: BTreeMap<&str, Vec<&FilterExpr>> = BTreeMap::new();
        let mut plans = Vec::with_capacity(filters.len());
        for f in filters {
            match range_leaf_key(f) {
                Some(key) if self.fields.contains_key(key) => {
                    ranges.entry(key).or_default().push(f);
                }
                _ => plans.push(self.evaluate(f)),
            }
        }
        for (key, leaves) in ranges {
            let merged = (leaves.len() > 1)
                .then(|| self.fields[key].evaluate_ranges(&leaves))
                .flatten();
            match merged {
                Some(plan) => plans.push(plan),
                None => plans.extend(leaves.into_iter().map(|f| self.evaluate(f))),
            }
        }
        plans
    }

    pub fn evaluate(&self, expr: &FilterExpr) -> EvalPlan {
        match expr {
            FilterExpr::Wildcard { .. } => EvalPlan::all_live(&self.live),
            FilterExpr::And { filters } => EvalPlan::and(self.and_plans(filters), &self.live),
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
