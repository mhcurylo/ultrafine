//! Per-field index types, their builders and updates, and the store-wide `MetadataIndex`.

use std::borrow::Cow;
use std::collections::BTreeMap;

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, UltrafineError};
use crate::filter::{FilterExpr, lookup_field, number_as_i128, parse_iso_datetime_nanos};
use crate::record_payload::Payload;

use super::eval::{
    EvalPlan, FieldLeaf, KeywordMaps, estimate_keyword, estimate_ordered_map, evaluate_keyword,
    evaluate_ordered_bounds, evaluate_ordered_map, field_leaf, probe_keyword, probe_ordered_bounds,
    probe_ordered_map, range_bounds, range_leaf_key,
};
use super::keyword::KeywordKeys;
use super::ordered::{OrderedKeys, SortedKeys, rank};

/// Field index type for opt-in payload metadata indexing. A value the index cannot key (a
/// different JSON type, or a float past the exact range) is checked against its payload
/// instead, so filter results do not depend on the index type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FieldIndexType {
    /// Strings, by exact value.
    Keyword,
    /// Integers, exactly.
    Integer,
    /// Numbers as `f64`; integers with magnitude `> 2^53` are not keyed.
    Float,
    /// Booleans.
    Bool,
    /// ISO-8601 datetime strings, by instant at nanosecond resolution.
    Datetime,
}

impl std::str::FromStr for FieldIndexType {
    type Err = UltrafineError;

    /// Case-insensitive, surrounding whitespace ignored: `"keyword"`, `"integer"` (also
    /// `"int"`), `"float"`, `"bool"` (also `"boolean"`), `"datetime"` (also `"date"`).
    ///
    /// # Errors
    /// `InvalidParameter` for any other name.
    fn from_str(s: &str) -> Result<Self> {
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
}

impl std::fmt::Display for FieldIndexType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FieldIndexType {
    /// `"keyword"`, `"integer"`, `"float"`, `"bool"` or `"datetime"`: the name `Display` writes.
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

/// `check(field, key, slot)`: whether the value of `field` stored in `slot` is `key` or an array
/// holding it; `None` if it cannot be read. A plan then has the slot in `uncertain`.
pub(crate) type CheckKeyword<'a> = &'a dyn Fn(&str, &str, u32) -> Option<bool>;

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
}

/// The distinct strings of `arr`, sorted; `None` if an item has no keyword key.
fn keyword_items(arr: &[Value]) -> Option<Vec<&str>> {
    let mut items = arr
        .iter()
        .map(non_iso_keyword)
        .collect::<Option<Vec<_>>>()?;
    items.sort_unstable();
    items.dedup();
    Some(items)
}

#[derive(Debug, Clone)]
enum FieldIndexData {
    Keyword {
        /// Slots by string value.
        scalar: KeywordKeys,
        /// Slots by item, for arrays of strings.
        elem: KeywordKeys,
        /// Slots of the arrays in `elem`.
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
        Self::with_layer(kind, false)
    }

    /// An empty index; `delta` for one that [`Self::absorb`] takes.
    fn with_layer(kind: FieldIndexType, delta: bool) -> Self {
        let data = match kind {
            FieldIndexType::Keyword => FieldIndexData::Keyword {
                scalar: KeywordKeys::new(!delta),
                elem: KeywordKeys::new(!delta),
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
                    scalar.insert(s, slot);
                } else if let Some(items) = val.as_array().and_then(|a| keyword_items(a)) {
                    arrays.insert(slot);
                    for s in items {
                        elem.insert(s, slot);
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

    /// Remove the entries of `slot`, whose value is `raw_val`. No effect on a slot without any.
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
        let keyed = self.keyed.remove(slot);
        match &mut self.data {
            FieldIndexData::Keyword {
                scalar,
                elem,
                arrays,
            } => {
                if let Some(s) = non_iso_keyword(val) {
                    scalar.remove(s, slot);
                } else if arrays.remove(slot) {
                    let items = val.as_array().and_then(|a| keyword_items(a));
                    for s in items.into_iter().flatten() {
                        elem.remove(s, slot);
                    }
                }
            }
            // An ordered kind holds an entry exactly for its `keyed` slots.
            _ if !keyed => {}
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

    /// Add every entry of `d`, a Delta index of the same kind over slots this one does not hold.
    pub(super) fn absorb(&mut self, d: &Self) {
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
                scalar.absorb(ds);
                elem.absorb(de);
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
                scalar.remap(map);
                elem.remap(map);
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
    ///
    /// `keyword_of(slot)` reads the slot's string from its payload: a keyword index does not
    /// keep the string of every key.
    fn key_ranks(
        &self,
        n_slots: usize,
        keyword_of: impl Fn(u32) -> Result<Option<String>>,
    ) -> Result<Vec<u32>> {
        let mut ranks = vec![u32::MAX; n_slots];
        match &self.data {
            FieldIndexData::Keyword { scalar, .. } => {
                let mut keys: Vec<(Cow<'_, str>, u32)> = Vec::new();
                for (k, bm) in scalar.named() {
                    keys.extend(bm.iter().map(|s| (Cow::Borrowed(k), s)));
                }
                for s in scalar.base_slots() {
                    keys.extend(keyword_of(s)?.map(|k| (Cow::Owned(k), s)));
                }
                keys.sort_unstable();
                for (r, same) in keys.chunk_by(|a, b| a.0 == b.0).enumerate() {
                    for &(_, s) in same {
                        if let Some(x) = ranks.get_mut(s as usize) {
                            *x = rank(r);
                        }
                    }
                }
            }
            FieldIndexData::Integer(m) | FieldIndexData::Datetime(m) => m.fill_ranks(&mut ranks),
            FieldIndexData::Float(m) => m.fill_ranks(&mut ranks),
            FieldIndexData::Bool(m) => m.fill_ranks(&mut ranks),
        }
        Ok(ranks)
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

    /// [`Self::evaluate_ranges`] restricted to `cand`.
    fn probe_ranges(&self, leaves: &[&FilterExpr], cand: &RoaringBitmap) -> Option<EvalPlan> {
        let (fb, keyed) = (&self.fallback, &self.keyed);
        match &self.data {
            FieldIndexData::Integer(m) => {
                probe_ordered_bounds(leaves, cand, fb, keyed, m, exact_i128_key)
            }
            FieldIndexData::Datetime(m) => {
                probe_ordered_bounds(leaves, cand, fb, keyed, m, exact_datetime_key)
            }
            FieldIndexData::Float(m) => {
                probe_ordered_bounds(leaves, cand, fb, keyed, m, exact_f64_key)
            }
            FieldIndexData::Bool(m) => {
                probe_ordered_bounds(leaves, cand, fb, keyed, m, exact_bool_key)
            }
            FieldIndexData::Keyword { .. } => None,
        }
    }

    /// An upper bound on the slots [`Self::evaluate_ranges`] returns, `None` where it does.
    fn estimate_ranges(&self, leaves: &[&FilterExpr]) -> Option<u64> {
        fn est<K: Ord + Copy, M: OrderedKeys<K>>(
            leaves: &[&FilterExpr],
            m: &M,
            extract: fn(&Value) -> Option<K>,
        ) -> Option<u64> {
            range_bounds(leaves, extract).map(|(lo, hi)| m.range_len(lo, hi))
        }
        let n = match &self.data {
            FieldIndexData::Integer(m) => est(leaves, m, exact_i128_key),
            FieldIndexData::Datetime(m) => est(leaves, m, exact_datetime_key),
            FieldIndexData::Float(m) => est(leaves, m, exact_f64_key),
            FieldIndexData::Bool(m) => est(leaves, m, exact_bool_key),
            FieldIndexData::Keyword { .. } => None,
        }?;
        Some(n + self.fallback.len())
    }

    /// [`Self::evaluate_leaf`] restricted to `cand`, a subset of the live slots.
    fn probe_leaf(
        &self,
        expr: &FilterExpr,
        (field, leaf): (&str, FieldLeaf<'_>),
        cand: &RoaringBitmap,
        check: CheckKeyword<'_>,
    ) -> EvalPlan {
        let (fb, keyed) = (&self.fallback, &self.keyed);
        match (&self.data, leaf) {
            (_, FieldLeaf::IsEmpty) => EvalPlan {
                definite: cand - &self.non_empty,
                uncertain: RoaringBitmap::new(),
            },
            (
                FieldIndexData::Keyword {
                    scalar,
                    elem,
                    arrays,
                },
                _,
            ) => probe_keyword(
                expr,
                cand,
                fb,
                KeywordMaps {
                    scalar,
                    elem,
                    arrays,
                },
                &|key, slot| check(field, key, slot),
            ),
            (FieldIndexData::Integer(m), FieldLeaf::Op(op)) => {
                probe_ordered_map(op, cand, fb, keyed, m, exact_i128_key)
            }
            (FieldIndexData::Float(m), FieldLeaf::Op(op)) => {
                probe_ordered_map(op, cand, fb, keyed, m, exact_f64_key)
            }
            (FieldIndexData::Bool(m), FieldLeaf::Op(op)) => {
                probe_ordered_map(op, cand, fb, keyed, m, exact_bool_key)
            }
            (FieldIndexData::Datetime(m), FieldLeaf::Op(op)) => {
                probe_ordered_map(op, cand, fb, keyed, m, exact_datetime_key)
            }
        }
    }

    /// An upper bound on the slots [`Self::evaluate_leaf`] returns, out of `live`.
    fn estimate_leaf(&self, expr: &FilterExpr, leaf: FieldLeaf<'_>, live: u64) -> u64 {
        let fb = self.fallback.len();
        match (&self.data, leaf) {
            (_, FieldLeaf::IsEmpty) => live.saturating_sub(self.non_empty.len()),
            (
                FieldIndexData::Keyword {
                    scalar,
                    elem,
                    arrays,
                },
                _,
            ) => estimate_keyword(
                expr,
                live,
                fb,
                KeywordMaps {
                    scalar,
                    elem,
                    arrays,
                },
            ),
            (FieldIndexData::Integer(m), FieldLeaf::Op(op)) => {
                estimate_ordered_map(op, live, fb, m, exact_i128_key)
            }
            (FieldIndexData::Float(m), FieldLeaf::Op(op)) => {
                estimate_ordered_map(op, live, fb, m, exact_f64_key)
            }
            (FieldIndexData::Bool(m), FieldLeaf::Op(op)) => {
                estimate_ordered_map(op, live, fb, m, exact_bool_key)
            }
            (FieldIndexData::Datetime(m), FieldLeaf::Op(op)) => {
                estimate_ordered_map(op, live, fb, m, exact_datetime_key)
            }
        }
    }

    fn evaluate_leaf(
        &self,
        expr: &FilterExpr,
        (field, leaf): (&str, FieldLeaf<'_>),
        live: &RoaringBitmap,
        check: CheckKeyword<'_>,
    ) -> EvalPlan {
        let (fb, keyed) = (&self.fallback, &self.keyed);
        match (&self.data, leaf) {
            (_, FieldLeaf::IsEmpty) => EvalPlan {
                definite: live - &self.non_empty,
                uncertain: RoaringBitmap::new(),
            },
            (
                FieldIndexData::Keyword {
                    scalar,
                    elem,
                    arrays,
                },
                _,
            ) => evaluate_keyword(
                expr,
                live,
                fb,
                KeywordMaps {
                    scalar,
                    elem,
                    arrays,
                },
                &|key, slot| check(field, key, slot),
            ),
            (FieldIndexData::Integer(m), FieldLeaf::Op(op)) => {
                evaluate_ordered_map(op, live, fb, keyed, m, exact_i128_key)
            }
            (FieldIndexData::Float(m), FieldLeaf::Op(op)) => {
                evaluate_ordered_map(op, live, fb, keyed, m, exact_f64_key)
            }
            (FieldIndexData::Bool(m), FieldLeaf::Op(op)) => {
                evaluate_ordered_map(op, live, fb, keyed, m, exact_bool_key)
            }
            (FieldIndexData::Datetime(m), FieldLeaf::Op(op)) => {
                evaluate_ordered_map(op, live, fb, keyed, m, exact_datetime_key)
            }
        }
    }
}

/// Probe a term over the running set of an `And` when that set is at most `1 / PROBE_RATIO` of
/// the term's estimate: a probe costs about one lookup per candidate, building the term about
/// one bit per slot it selects.
const PROBE_RATIO: u64 = 16;

/// One conjunct of an `And`: a merged range on one ordered field, or any other child.
enum Term<'a> {
    Range(&'a FieldIndex, Vec<&'a FilterExpr>),
    Expr(&'a FilterExpr),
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

    /// Add every entry of `d`, a Delta index with the same fields over slots this one does not hold.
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

    /// An index with this one's fields and no slots; `delta` for one that [`Self::absorb`] takes.
    pub(super) fn empty_like(&self, delta: bool) -> Self {
        Self {
            live: RoaringBitmap::new(),
            fields: self
                .fields
                .iter()
                .map(|(k, idx)| (k.clone(), FieldIndex::with_layer(idx.kind, delta)))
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
        let Some(value) = value.as_json() else {
            return;
        };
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

    /// The matches of an `eq` that one key lookup answers: no fallback slots, and a stored
    /// bitmap (borrowed), one slot or nothing.
    pub fn exact_bitmap(
        &self,
        expr: &FilterExpr,
        check: CheckKeyword<'_>,
    ) -> Option<Cow<'_, RoaringBitmap>> {
        let FilterExpr::Eq { key, value } = expr else {
            return None;
        };
        let field = self.fields.get(key)?;
        if !field.fallback.is_empty() {
            return None;
        }
        let json = value.as_json()?;
        match &field.data {
            FieldIndexData::Keyword { scalar, .. } => {
                let s = non_iso_keyword(json)?;
                let hit = scalar.get(s);
                match (hit.sure, hit.maybe) {
                    (sure, None) => Some(sure.map(Cow::Borrowed).unwrap_or_default()),
                    (None, Some(slot)) => {
                        let slot = check(key, s, slot)?.then_some(slot);
                        Some(Cow::Owned(slot.into_iter().collect()))
                    }
                    (Some(_), Some(_)) => None,
                }
            }
            FieldIndexData::Bool(map) => {
                let k = exact_bool_key(json)?;
                Some(map.get(&k).map(Cow::Borrowed).unwrap_or_default())
            }
            _ => None,
        }
    }

    pub fn insert_slot(&mut self, slot: usize, payload: &Payload) {
        let s = slot as u32;
        self.live.insert(s);
        for (field, idx) in &mut self.fields {
            idx.insert(s, lookup_field(payload, field));
        }
    }

    pub fn mark_live_only(&mut self, slot: usize) {
        self.live.insert(slot as u32);
    }

    pub fn remove_slot(&mut self, slot: usize, old_payload: Option<&Payload>) {
        let s = slot as u32;
        self.live.remove(s);
        if let Some(payload) = old_payload {
            for (field, idx) in &mut self.fields {
                idx.remove(s, lookup_field(payload, field));
            }
        }
    }

    pub fn update_slot(&mut self, slot: usize, old_payload: &Payload, new_payload: &Payload) {
        let s = slot as u32;
        for (field, idx) in &mut self.fields {
            idx.remove(s, lookup_field(old_payload, field));
            idx.insert(s, lookup_field(new_payload, field));
        }
    }

    pub fn create_empty_field(&mut self, field: String, kind: FieldIndexType) {
        self.fields.insert(field, FieldIndex::new(kind));
    }

    pub fn index_slot_for_field(&mut self, field: &str, slot: usize, payload: &Payload) {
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
    /// `payload_value(slot, field)` is the value of `field` in the slot's payload.
    pub fn key_ranks(
        &self,
        field: &str,
        n_slots: usize,
        payload_value: impl Fn(u32, &str) -> Result<Option<Value>>,
    ) -> Result<Option<Vec<u32>>> {
        let Some(idx) = self.fields.get(field) else {
            return Ok(None);
        };
        idx.key_ranks(n_slots, |slot| {
            Ok(payload_value(slot, field)?
                .as_ref()
                .and_then(non_iso_keyword)
                .map(str::to_owned))
        })
        .map(Some)
    }

    /// Call after filling `field` slot by slot: its keyword maps take their compact form.
    pub fn settle_field(&mut self, field: &str) {
        if let Some(FieldIndex {
            data: FieldIndexData::Keyword { scalar, elem, .. },
            ..
        }) = self.fields.get_mut(field)
        {
            scalar.settle();
            elem.settle();
        }
    }

    /// The children of an `And` as terms: two or more range leaves on one ordered field become
    /// one two-sided range (`gte a AND lt b` walks the keys in `[a, b)` once, instead of
    /// building `[a, +inf)` and `(-inf, b)` and intersecting them). Exact: an ordered index
    /// keys a slot at most once, and every other slot of the field is in its `fallback`.
    fn and_terms<'a>(&'a self, filters: &'a [FilterExpr]) -> Vec<Term<'a>> {
        let mut ranges: BTreeMap<&str, Vec<&FilterExpr>> = BTreeMap::new();
        let mut terms = Vec::with_capacity(filters.len());
        for f in filters {
            match range_leaf_key(f) {
                Some(key) if self.fields.contains_key(key) => {
                    ranges.entry(key).or_default().push(f);
                }
                _ => terms.push(Term::Expr(f)),
            }
        }
        for (key, leaves) in ranges {
            let idx = &self.fields[key];
            match (leaves.len() > 1)
                .then(|| idx.estimate_ranges(&leaves))
                .flatten()
            {
                Some(_) => terms.push(Term::Range(idx, leaves)),
                None => terms.extend(leaves.into_iter().map(Term::Expr)),
            }
        }
        terms
    }

    fn term_estimate(&self, t: &Term<'_>) -> u64 {
        match t {
            Term::Range(idx, leaves) => idx
                .estimate_ranges(leaves)
                .map_or(self.live.len(), |n| n.min(self.live.len())),
            Term::Expr(e) => self.estimate(e),
        }
    }

    fn term_evaluate(&self, t: &Term<'_>, check: CheckKeyword<'_>) -> EvalPlan {
        match t {
            Term::Range(idx, leaves) => idx
                .evaluate_ranges(leaves)
                .expect("a range term has bounds of its field's type"),
            Term::Expr(e) => self.evaluate(e, check),
        }
    }

    fn term_probe(&self, t: &Term<'_>, cand: &RoaringBitmap, check: CheckKeyword<'_>) -> EvalPlan {
        match t {
            Term::Range(idx, leaves) => idx
                .probe_ranges(leaves, cand)
                .expect("a range term has bounds of its field's type"),
            Term::Expr(e) => self.probe(e, cand, check),
        }
    }

    /// `And` of `filters`, restricted to `cand` when given. Terms run smallest estimate first;
    /// each later term is probed over the slots still possible when that set is at most
    /// `1 / PROBE_RATIO` of the term's estimate, else evaluated and intersected. Equal to
    /// `EvalPlan::and` of every child's plan (three-valued `and` is pointwise, and no slot
    /// outside the running set can match).
    fn evaluate_and(
        &self,
        filters: &[FilterExpr],
        cand: Option<&RoaringBitmap>,
        check: CheckKeyword<'_>,
    ) -> EvalPlan {
        let mut terms: Vec<(u64, Term<'_>)> = self
            .and_terms(filters)
            .into_iter()
            .map(|t| (self.term_estimate(&t), t))
            .collect();
        terms.sort_by_key(|(n, _)| *n);
        let mut terms = terms.into_iter();
        let mut plan = match cand {
            Some(c) => EvalPlan {
                definite: c.clone(),
                uncertain: RoaringBitmap::new(),
            },
            None => match terms.next() {
                Some((_, t)) => self.term_evaluate(&t, check),
                None => return EvalPlan::all_live(&self.live),
            },
        };
        for (est, t) in terms {
            let possible = &plan.definite | &plan.uncertain;
            if possible.is_empty() {
                break;
            }
            let next = if possible.len().saturating_mul(PROBE_RATIO) <= est {
                self.term_probe(&t, &possible, check)
            } else {
                self.term_evaluate(&t, check)
            };
            plan = EvalPlan::and([plan, next], &self.live);
        }
        plan
    }

    /// [`Self::evaluate`] restricted to `cand`, a subset of the live slots: both sets
    /// intersected with `cand`, computed without a set over the slots outside it where the
    /// index allows.
    pub(super) fn probe(
        &self,
        expr: &FilterExpr,
        cand: &RoaringBitmap,
        check: CheckKeyword<'_>,
    ) -> EvalPlan {
        match expr {
            FilterExpr::Wildcard { .. } => EvalPlan {
                definite: cand.clone(),
                uncertain: RoaringBitmap::new(),
            },
            FilterExpr::And { filters } => self.evaluate_and(filters, Some(cand), check),
            FilterExpr::Or { filters } => {
                EvalPlan::or(filters.iter().map(|f| self.probe(f, cand, check)), cand)
            }
            FilterExpr::Not { filter } => {
                let p = self.probe(filter, cand, check);
                EvalPlan {
                    definite: (cand - &p.definite) - &p.uncertain,
                    uncertain: p.uncertain,
                }
            }
            other => match field_leaf(other).and_then(|l| Some((self.fields.get(l.0)?, l))) {
                Some((idx, leaf)) => idx.probe_leaf(other, leaf, cand, check),
                None => EvalPlan {
                    definite: RoaringBitmap::new(),
                    uncertain: cand.clone(),
                },
            },
        }
    }

    /// An upper bound on the slots [`Self::evaluate`] returns (definite or uncertain).
    fn estimate(&self, expr: &FilterExpr) -> u64 {
        let live = self.live.len();
        match expr {
            FilterExpr::And { filters } => filters
                .iter()
                .map(|f| self.estimate(f))
                .min()
                .unwrap_or(live),
            FilterExpr::Or { filters } => filters
                .iter()
                .map(|f| self.estimate(f))
                .fold(0u64, u64::saturating_add)
                .min(live),
            other => match field_leaf(other).and_then(|(k, l)| Some((self.fields.get(k)?, l))) {
                Some((idx, leaf)) => idx.estimate_leaf(other, leaf, live),
                None => live,
            },
        }
    }

    pub fn evaluate(&self, expr: &FilterExpr, check: CheckKeyword<'_>) -> EvalPlan {
        match expr {
            FilterExpr::Wildcard { .. } => EvalPlan::all_live(&self.live),
            FilterExpr::And { filters } => self.evaluate_and(filters, None, check),
            FilterExpr::Or { filters } => {
                EvalPlan::or(filters.iter().map(|f| self.evaluate(f, check)), &self.live)
            }
            FilterExpr::Not { filter } => self.evaluate(filter, check).complement(&self.live),
            other => match field_leaf(other).and_then(|l| Some((self.fields.get(l.0)?, l))) {
                Some((idx, leaf)) => idx.evaluate_leaf(other, leaf, &self.live, check),
                None => EvalPlan::uncovered(&self.live),
            },
        }
    }
}
