//! Operands of filter expressions.

use std::borrow::Cow;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Number, Value};

use crate::error::{Result, UltrafineError};
use crate::record_payload::Payload;

/// The operand of a [`FilterExpr`](crate::FilterExpr) leaf: a JSON value, or a float JSON cannot
/// represent (`NaN`, `±Inf`).
///
/// It converts from numbers, strings, booleans, `Option`s, `Vec`s and [`Value`]. JSON has no
/// `NaN`, and `Value::from(f64::NAN)` is `null`; a `FilterValue` keeps the float, so that every
/// call taking the filter fails with `FilterError` instead of matching null fields.
#[derive(Clone, PartialEq)]
pub struct FilterValue(Repr);

#[derive(Clone, PartialEq)]
enum Repr {
    Json(Value),
    NonFinite(f64),
}

impl FilterValue {
    /// The JSON value, or `None` for a float that is not finite.
    #[must_use]
    pub fn as_json(&self) -> Option<&Value> {
        match &self.0 {
            Repr::Json(v) => Some(v),
            Repr::NonFinite(_) => None,
        }
    }

    /// `FilterError` for a float that is not finite.
    pub(super) fn check(&self) -> Result<&Value> {
        match &self.0 {
            Repr::Json(v) => Ok(v),
            Repr::NonFinite(f) => Err(UltrafineError::FilterError(format!(
                "non-finite float ({f}) is not a JSON value"
            ))),
        }
    }
}

impl fmt::Debug for FilterValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Repr::Json(v) => v.fmt(f),
            Repr::NonFinite(x) => x.fmt(f),
        }
    }
}

impl From<f64> for FilterValue {
    fn from(f: f64) -> Self {
        Self(Number::from_f64(f).map_or(Repr::NonFinite(f), |n| Repr::Json(Value::Number(n))))
    }
}

impl From<f32> for FilterValue {
    fn from(f: f32) -> Self {
        f64::from(f).into()
    }
}

impl<T: Into<FilterValue>> From<Option<T>> for FilterValue {
    fn from(v: Option<T>) -> Self {
        v.map_or(Self(Repr::Json(Value::Null)), Into::into)
    }
}

impl<T: Into<FilterValue>> From<Vec<T>> for FilterValue {
    /// The array of the items; one that is not finite makes the whole operand so.
    fn from(items: Vec<T>) -> Self {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            match item.into().0 {
                Repr::Json(v) => out.push(v),
                bad @ Repr::NonFinite(_) => return Self(bad),
            }
        }
        Self(Repr::Json(Value::Array(out)))
    }
}

macro_rules! from_json {
    ($($ty:ty),* $(,)?) => {$(
        impl From<$ty> for FilterValue {
            fn from(v: $ty) -> Self {
                Self(Repr::Json(Value::from(v)))
            }
        }
    )*};
}
from_json!(
    i8,
    i16,
    i32,
    i64,
    isize,
    u8,
    u16,
    u32,
    u64,
    usize,
    bool,
    &str,
    String,
    Cow<'_, str>,
    Number,
    Map<String, Value>,
    Payload,
    Value
);

impl Serialize for FilterValue {
    /// Fails for a float that is not finite.
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        self.check()
            .map_err(serde::ser::Error::custom)?
            .serialize(s)
    }
}

impl<'de> Deserialize<'de> for FilterValue {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        Value::deserialize(d).map(|v| Self(Repr::Json(v)))
    }
}
