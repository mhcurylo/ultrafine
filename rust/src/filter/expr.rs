//! Unified metadata filter AST (`FilterExpr`) shared across Rust and all Python consumers.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::value::FilterValue;
use crate::error::{Result, UltrafineError};

/// Recursive metadata filter expression over JSON payloads.
///
/// Build one with the constructors ([`Self::eq`], [`Self::is_in`], …) and combine with
/// [`Self::and`], [`Self::or`] and [`Self::not`], or parse its JSON form with
/// [`Self::from_json`]:
///
/// ```
/// use ultrafine_vec::FilterExpr;
///
/// let f = FilterExpr::eq("tenant", "acme").and(FilterExpr::lt("rank", 10).not());
/// let g = FilterExpr::from_json(
///     r#"{"op": "and", "filters": [
///         {"op": "eq", "key": "tenant", "value": "acme"},
///         {"op": "not", "filter": {"op": "lt", "key": "rank", "value": 10}}]}"#,
/// )?;
/// assert_eq!(f, g);
/// # Ok::<(), ultrafine_vec::UltrafineError>(())
/// ```
///
/// Values compare by JSON type: numbers by value (integers exactly, others as `f64`), two
/// strings that both parse as ISO-8601 dates as UTC instants and other strings in byte order,
/// booleans with `false < true`. Values of different types are unequal and unordered, so an
/// order comparison across types is false. A missing `key` matches only `Ne`, `Nin`, `IsEmpty`
/// and `Wildcard`. A dotted key `a.b` reads nested objects when the payload has no top-level
/// key `a.b`.
///
/// A float operand must be finite: every store call that takes a filter with `NaN` or `±Inf` fails
/// with `FilterError`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum FilterExpr {
    /// `key` equals `value` ([`Self::eq`]).
    Eq {
        /// Payload key.
        key: String,
        /// Operand compared with the field.
        value: FilterValue,
    },
    /// `key` is missing or differs from `value` ([`Self::ne`]).
    Ne {
        /// Payload key.
        key: String,
        /// Operand compared with the field.
        value: FilterValue,
    },
    /// `key` is greater than `value` ([`Self::gt`]).
    Gt {
        /// Payload key.
        key: String,
        /// Operand compared with the field.
        value: FilterValue,
    },
    /// `key` is greater than or equal to `value` ([`Self::gte`]).
    Gte {
        /// Payload key.
        key: String,
        /// Operand compared with the field.
        value: FilterValue,
    },
    /// `key` is less than `value` ([`Self::lt`]).
    Lt {
        /// Payload key.
        key: String,
        /// Operand compared with the field.
        value: FilterValue,
    },
    /// `key` is less than or equal to `value` ([`Self::lte`]).
    Lte {
        /// Payload key.
        key: String,
        /// Operand compared with the field.
        value: FilterValue,
    },
    /// An element of an array `key`, or a `key` that is no array, equals one of `values` ([`Self::is_in`]).
    In {
        /// Payload key.
        key: String,
        /// Operands compared with the field.
        values: Vec<FilterValue>,
    },
    /// [`Self::In`] does not match: also a missing `key` and an empty array ([`Self::not_in`]).
    Nin {
        /// Payload key.
        key: String,
        /// Operands compared with the field.
        values: Vec<FilterValue>,
    },
    /// An array `key` has an element equal to `value`, or a string `key` contains the string `value` ([`Self::contains`]).
    Contains {
        /// Payload key.
        key: String,
        /// Operand compared with the field.
        value: FilterValue,
    },
    /// A string `key`, or a string element of an array `key`, contains `value` ignoring case ([`Self::icontains`]).
    #[serde(rename = "icontains")]
    IContains {
        /// Payload key.
        key: String,
        /// Substring to find, compared after lowercasing both sides.
        value: String,
    },
    /// An array `key` holds one of `values`, or a scalar `key` equals one of them ([`Self::any`]).
    Any {
        /// Payload key.
        key: String,
        /// Operands compared with the field.
        values: Vec<FilterValue>,
    },
    /// An array `key` holds every one of `values`, or a scalar `key` equals each of a non-empty `values` ([`Self::all`]).
    All {
        /// Payload key.
        key: String,
        /// Operands compared with the field.
        values: Vec<FilterValue>,
    },
    /// `key` is missing, `null`, or an empty string, array or object ([`Self::is_empty`]).
    IsEmpty {
        /// Payload key.
        key: String,
    },
    /// Matches every payload; `key` is not read ([`Self::wildcard`]).
    Wildcard {
        /// Payload key.
        key: String,
    },
    /// Every one of `filters` matches (true for none) ([`Self::and`]).
    And {
        /// Operand filters.
        filters: Vec<FilterExpr>,
    },
    /// At least one of `filters` matches (false for none) ([`Self::or`]).
    Or {
        /// Operand filters.
        filters: Vec<FilterExpr>,
    },
    /// `filter` does not match ([`Self::not`]).
    Not {
        /// Negated filter.
        filter: Box<FilterExpr>,
    },
}

impl FilterExpr {
    /// Parse the JSON form: `{"op": <op>, ...}` with the variant's fields, `op` in snake case.
    ///
    /// # Errors
    /// `FilterError` for malformed JSON, an unknown `op`, or a field that is missing or that the
    /// variant does not have.
    pub fn from_json(json_str: &str) -> Result<Self> {
        serde_json::from_str(json_str).map_err(|e| UltrafineError::FilterError(e.to_string()))
    }

    /// `key` equals `value`.
    #[must_use]
    pub fn eq(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Eq {
            key: key.into(),
            value: value.into(),
        }
    }

    /// `key` is missing or differs from `value`.
    #[must_use]
    pub fn ne(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Ne {
            key: key.into(),
            value: value.into(),
        }
    }

    /// `key` is greater than `value`.
    #[must_use]
    pub fn gt(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Gt {
            key: key.into(),
            value: value.into(),
        }
    }

    /// `key` is greater than or equal to `value`.
    #[must_use]
    pub fn gte(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Gte {
            key: key.into(),
            value: value.into(),
        }
    }

    /// `key` is less than `value`.
    #[must_use]
    pub fn lt(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Lt {
            key: key.into(),
            value: value.into(),
        }
    }

    /// `key` is less than or equal to `value`.
    #[must_use]
    pub fn lte(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Lte {
            key: key.into(),
            value: value.into(),
        }
    }

    /// An element of an array `key`, or a `key` that is no array, equals one of `values` (JSON op
    /// `in`). To compare a whole array, use [`Self::eq`].
    #[must_use]
    pub fn is_in(
        key: impl Into<String>,
        values: impl IntoIterator<Item = impl Into<FilterValue>>,
    ) -> Self {
        Self::In {
            key: key.into(),
            values: values.into_iter().map(Into::into).collect(),
        }
    }

    /// [`Self::is_in`] does not match (JSON op `nin`): also where `key` is missing or an empty
    /// array.
    #[must_use]
    pub fn not_in(
        key: impl Into<String>,
        values: impl IntoIterator<Item = impl Into<FilterValue>>,
    ) -> Self {
        Self::Nin {
            key: key.into(),
            values: values.into_iter().map(Into::into).collect(),
        }
    }

    /// `key` is an array with an element equal to `value`, or a string containing the string
    /// `value`.
    #[must_use]
    pub fn contains(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Contains {
            key: key.into(),
            value: value.into(),
        }
    }

    /// `key` is a string, or an array with a string, containing `value` ignoring case.
    #[must_use]
    pub fn icontains(key: impl Into<String>, value: impl Into<String>) -> Self {
        Self::IContains {
            key: key.into(),
            value: value.into(),
        }
    }

    /// An array `key` holds one of `values`, or a scalar `key` equals one of them.
    #[must_use]
    pub fn any(
        key: impl Into<String>,
        values: impl IntoIterator<Item = impl Into<FilterValue>>,
    ) -> Self {
        Self::Any {
            key: key.into(),
            values: values.into_iter().map(Into::into).collect(),
        }
    }

    /// An array `key` holds every one of `values`, or a scalar `key` equals each of a non-empty
    /// `values`.
    #[must_use]
    pub fn all(
        key: impl Into<String>,
        values: impl IntoIterator<Item = impl Into<FilterValue>>,
    ) -> Self {
        Self::All {
            key: key.into(),
            values: values.into_iter().map(Into::into).collect(),
        }
    }

    /// `key` is missing, `null`, or an empty string, array or object.
    #[must_use]
    pub fn is_empty(key: impl Into<String>) -> Self {
        Self::IsEmpty { key: key.into() }
    }

    /// Matches every payload; `key` is not read.
    #[must_use]
    pub fn wildcard(key: impl Into<String>) -> Self {
        Self::Wildcard { key: key.into() }
    }

    /// Both `self` and `other` match. `And` operands are flattened into one `And`.
    #[must_use]
    pub fn and(self, other: Self) -> Self {
        let mut filters = match self {
            Self::And { filters } => filters,
            f => vec![f],
        };
        match other {
            Self::And { filters: more } => filters.extend(more),
            f => filters.push(f),
        }
        Self::And { filters }
    }

    /// `self` or `other` matches. `Or` operands are flattened into one `Or`.
    #[must_use]
    pub fn or(self, other: Self) -> Self {
        let mut filters = match self {
            Self::Or { filters } => filters,
            f => vec![f],
        };
        match other {
            Self::Or { filters: more } => filters.extend(more),
            f => filters.push(f),
        }
        Self::Or { filters }
    }

    /// `self` does not match. Also available as `!filter`.
    #[allow(
        clippy::should_implement_trait,
        reason = "`impl Not` exists too; the inherent method needs no import"
    )]
    #[must_use]
    pub fn not(self) -> Self {
        Self::Not {
            filter: Box::new(self),
        }
    }

    /// `FilterError` if a float operand is not finite.
    pub(crate) fn check_operands(&self) -> Result<()> {
        match self {
            Self::And { filters } | Self::Or { filters } => {
                filters.iter().try_for_each(Self::check_operands)
            }
            Self::Not { filter } => filter.check_operands(),
            Self::Eq { value, .. }
            | Self::Ne { value, .. }
            | Self::Gt { value, .. }
            | Self::Gte { value, .. }
            | Self::Lt { value, .. }
            | Self::Lte { value, .. }
            | Self::Contains { value, .. } => value.check().map(|_| ()),
            Self::In { values, .. }
            | Self::Nin { values, .. }
            | Self::Any { values, .. }
            | Self::All { values, .. } => values.iter().try_for_each(|v| v.check().map(|_| ())),
            Self::IContains { .. } | Self::IsEmpty { .. } | Self::Wildcard { .. } => Ok(()),
        }
    }

    /// Evaluate this filter against a JSON metadata object. A float operand that is
    /// not finite is unequal and unordered to every field.
    #[must_use]
    pub fn matches(&self, payload: &Map<String, Value>) -> bool {
        match self {
            FilterExpr::And { filters } => filters.iter().all(|f| f.matches(payload)),
            FilterExpr::Or { filters } => filters.iter().any(|f| f.matches(payload)),
            FilterExpr::Not { filter } => !filter.matches(payload),
            FilterExpr::Wildcard { .. } => true,
            FilterExpr::IsEmpty { key } => match lookup_field(payload, key) {
                None | Some(Value::Null) => true,
                Some(Value::String(s)) => s.is_empty(),
                Some(Value::Array(a)) => a.is_empty(),
                Some(Value::Object(m)) => m.is_empty(),
                Some(_) => false,
            },
            FilterExpr::Eq { key, value } => match lookup_field(payload, key) {
                None => false,
                Some(field) => operand_equals(field, value),
            },
            FilterExpr::Ne { key, value } => match lookup_field(payload, key) {
                None => true,
                Some(field) => !operand_equals(field, value),
            },
            FilterExpr::Gt { key, value } => {
                compare_field(payload, key, value) == Some(Ordering::Greater)
            }
            FilterExpr::Gte { key, value } => {
                matches!(
                    compare_field(payload, key, value),
                    Some(Ordering::Greater | Ordering::Equal)
                )
            }
            FilterExpr::Lt { key, value } => {
                compare_field(payload, key, value) == Some(Ordering::Less)
            }
            FilterExpr::Lte { key, value } => {
                matches!(
                    compare_field(payload, key, value),
                    Some(Ordering::Less | Ordering::Equal)
                )
            }
            FilterExpr::In { key, values } => match lookup_field(payload, key) {
                None => false,
                Some(Value::Array(arr)) => arr
                    .iter()
                    .any(|elem| values.iter().any(|v| operand_equals(elem, v))),
                Some(field) => values.iter().any(|v| operand_equals(field, v)),
            },
            FilterExpr::Nin { key, values } => match lookup_field(payload, key) {
                None => true,
                Some(Value::Array(arr)) => !arr
                    .iter()
                    .any(|elem| values.iter().any(|v| operand_equals(elem, v))),
                Some(field) => !values.iter().any(|v| operand_equals(field, v)),
            },
            FilterExpr::Contains { key, value } => match lookup_field(payload, key) {
                Some(Value::String(s)) => {
                    matches!(value.as_json(), Some(Value::String(sub)) if s.contains(sub.as_str()))
                }
                Some(Value::Array(arr)) => arr.iter().any(|elem| operand_equals(elem, value)),
                _ => false,
            },
            FilterExpr::IContains { key, value } => {
                let needle = value.to_lowercase();
                match lookup_field(payload, key) {
                    Some(Value::String(s)) => s.to_lowercase().contains(&needle),
                    Some(Value::Array(arr)) => arr.iter().any(|elem| {
                        matches!(elem, Value::String(s) if s.to_lowercase().contains(&needle))
                    }),
                    _ => false,
                }
            }
            FilterExpr::Any { key, values } => match lookup_field(payload, key) {
                Some(Value::Array(arr)) => values
                    .iter()
                    .any(|v| arr.iter().any(|elem| operand_equals(elem, v))),
                Some(Value::Null) | None => false,
                Some(field) => values.iter().any(|v| operand_equals(field, v)),
            },
            FilterExpr::All { key, values } => match lookup_field(payload, key) {
                Some(Value::Array(arr)) => values
                    .iter()
                    .all(|v| arr.iter().any(|elem| operand_equals(elem, v))),
                Some(Value::Null) | None => false,
                Some(field) => {
                    !values.is_empty() && values.iter().all(|v| operand_equals(field, v))
                }
            },
        }
    }
}

impl std::ops::Not for FilterExpr {
    type Output = Self;

    fn not(self) -> Self {
        FilterExpr::not(self)
    }
}

pub(crate) fn lookup_field<'a>(payload: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    if let Some(v) = payload.get(key) {
        return Some(v);
    }
    if key.contains('.') {
        let mut parts = key.split('.');
        let first = payload.get(parts.next()?)?;
        return parts.try_fold(first, |cur, part| cur.get(part));
    }
    None
}

fn compare_field(payload: &Map<String, Value>, key: &str, rhs: &FilterValue) -> Option<Ordering> {
    compare_values(lookup_field(payload, key)?, rhs.as_json()?)
}

fn operand_equals(field: &Value, operand: &FilterValue) -> bool {
    operand.as_json().is_some_and(|v| values_equal(field, v))
}

fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(_), Value::Number(_)) => compare_values(a, b) == Some(Ordering::Equal),
        (Value::String(x), Value::String(y)) => {
            if x == y {
                return true;
            }
            if let (Some(tx), Some(ty)) = (parse_iso_datetime_nanos(x), parse_iso_datetime_nanos(y))
            {
                return tx == ty;
            }
            false
        }
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys.iter()).all(|(x, y)| values_equal(x, y))
        }
        _ => a == b,
    }
}

fn compare_values(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => {
            if let (Some(ia), Some(ib)) = (number_as_i128(na), number_as_i128(nb)) {
                Some(ia.cmp(&ib))
            } else {
                na.as_f64()?.partial_cmp(&nb.as_f64()?)
            }
        }
        (Value::String(sa), Value::String(sb)) => {
            if let (Some(ta), Some(tb)) =
                (parse_iso_datetime_nanos(sa), parse_iso_datetime_nanos(sb))
            {
                Some(ta.cmp(&tb))
            } else {
                Some(sa.cmp(sb))
            }
        }
        (Value::Bool(ba), Value::Bool(bb)) => Some(ba.cmp(bb)),
        _ => None,
    }
}

pub(crate) fn number_as_i128(n: &serde_json::Number) -> Option<i128> {
    if let Some(i) = n.as_i64() {
        Some(i as i128)
    } else {
        n.as_u64().map(|u| u as i128)
    }
}

/// Parse ISO-8601 date or datetime (`YYYY-MM-DD[T| ][HH:MM[:SS[.frac]]][Z|±HH[:MM]]`) to UTC
/// nanoseconds since Unix epoch.
pub(crate) fn parse_iso_datetime_nanos(s: &str) -> Option<i128> {
    let b = s.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: u32 = s.get(5..7)?.parse().ok()?;
    let day: u32 = s.get(8..10)?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let max_day = days_in_month(year, month);
    if day > max_day {
        return None;
    }

    let mut hour: i64 = 0;
    let mut minute: i64 = 0;
    let mut second: i64 = 0;
    let mut nanos: i64 = 0;
    let mut offset_secs: i64 = 0;

    if b.len() > 10 {
        if b[10] != b'T' && b[10] != b' ' {
            return None;
        }
        let rest = &s[11..];
        let (time_part, tz_part) = split_tz(rest)?;
        let (hms, frac_str) = match time_part.find('.') {
            Some(dot) => (&time_part[..dot], Some(&time_part[dot + 1..])),
            None => (time_part, None),
        };
        let hb = hms.as_bytes();
        if hb.len() == 5 && hb[2] == b':' {
            hour = hms[0..2].parse().ok()?;
            minute = hms[3..5].parse().ok()?;
        } else if hb.len() == 8 && hb[2] == b':' && hb[5] == b':' {
            hour = hms[0..2].parse().ok()?;
            minute = hms[3..5].parse().ok()?;
            second = hms[6..8].parse().ok()?;
        } else {
            return None;
        }
        if !(0..=23).contains(&hour) || !(0..=59).contains(&minute) || !(0..=59).contains(&second) {
            return None;
        }
        if let Some(frac) = frac_str {
            if frac.is_empty() || !frac.bytes().all(|c| c.is_ascii_digit()) {
                return None;
            }
            let mut val: i64 = 0;
            for (i, ch) in frac.bytes().take(9).enumerate() {
                let _ = i;
                val = val * 10 + (ch - b'0') as i64;
            }
            let mut digits = frac.len().min(9);
            while digits < 9 {
                val *= 10;
                digits += 1;
            }
            nanos = val;
        }
        if let Some(tz) = tz_part {
            offset_secs = parse_tz_offset_secs(tz)?;
        }
    }

    let days = days_from_civil(year, month, day);
    let total_secs = days * 86_400 + hour * 3600 + minute * 60 + second - offset_secs;
    Some((total_secs as i128) * 1_000_000_000 + (nanos as i128))
}

fn split_tz(rest: &str) -> Option<(&str, Option<&str>)> {
    if let Some(stripped) = rest.strip_suffix('Z') {
        return Some((stripped, Some("Z")));
    }
    if let Some(pos) = rest.rfind(['+', '-']) {
        return Some((&rest[..pos], Some(&rest[pos..])));
    }
    Some((rest, None))
}

fn parse_tz_offset_secs(tz: &str) -> Option<i64> {
    // The fixed offsets below split a multi-byte character otherwise.
    if !tz.is_ascii() {
        return None;
    }
    if tz == "Z" {
        return Some(0);
    }
    let sign: i64 = if tz.starts_with('+') { 1 } else { -1 };
    let body = &tz[1..];
    let (oh, om): (i64, i64) = if body.len() == 5 && body.as_bytes()[2] == b':' {
        (body[0..2].parse().ok()?, body[3..5].parse().ok()?)
    } else if body.len() == 4 {
        (body[0..2].parse().ok()?, body[2..4].parse().ok()?)
    } else if body.len() == 2 {
        (body[0..2].parse().ok()?, 0)
    } else {
        return None;
    };
    if !(0..=23).contains(&oh) || !(0..=59).contains(&om) {
        return None;
    }
    Some(sign * (oh * 3600 + om * 60))
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 31,
    }
}

/// Howard Hinnant's civil-from-days algorithm (days since 1970-01-01).
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m_i = m as i64;
    let doy = (153 * (m_i + if m_i > 2 { -3 } else { 9 }) + 2) / 5 + (d as i64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}
