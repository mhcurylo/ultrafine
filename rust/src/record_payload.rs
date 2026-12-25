//! The payload of a record: a JSON object.

use std::fmt;
use std::ops::{Deref, DerefMut, Index, IndexMut};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::UltrafineError;
use crate::ttl::validate_expiry;

/// The most objects and arrays that may enclose one another in a payload, itself included. A
/// write of a deeper one fails with `InvalidParameter`. The JSON parser that reads payloads back
/// stops at 128.
pub const MAX_PAYLOAD_DEPTH: usize = 64;

fn is_container(v: &&Value) -> bool {
    matches!(v, Value::Array(_) | Value::Object(_))
}

/// Refuse a payload that a store cannot keep: nested past [`MAX_PAYLOAD_DEPTH`], or with a bad
/// expiry. Walks level by level, so the depth of `payload` does not grow the call stack.
pub(crate) fn validate_payload(payload: &Map<String, Value>) -> Result<(), UltrafineError> {
    let mut level: Vec<&Value> = payload.values().filter(is_container).collect();
    let mut depth = 1;
    while !level.is_empty() {
        depth += 1;
        if depth > MAX_PAYLOAD_DEPTH {
            return Err(UltrafineError::InvalidParameter(format!(
                "a payload may nest at most {MAX_PAYLOAD_DEPTH} objects and arrays, itself included"
            )));
        }
        let mut next = Vec::new();
        for v in level {
            if let Value::Array(a) = v {
                next.extend(a.iter().filter(is_container));
            } else if let Value::Object(m) = v {
                next.extend(m.values().filter(is_container));
            }
        }
        level = next;
    }
    // Second: its error prints the value.
    validate_expiry(payload)
}

/// Payload of a record: a JSON object, by construction.
///
/// Write a literal with [`payload!`](crate::payload!), or convert: `From<Map<String, Value>>`
/// always succeeds and `TryFrom<Value>` refuses a value that is not an object. It dereferences to
/// its [`Map`].
///
/// ```
/// use ultrafine_vec::{Payload, payload};
///
/// let mut p = payload!({"tenant": "acme", "tags": ["a", "b"]});
/// p["rank"] = 3.into();
/// assert_eq!(p["tenant"], "acme");
/// assert!(p["missing"].is_null());
/// assert!(Payload::try_from(serde_json::json!([1, 2])).is_err());
/// ```
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Payload(Map<String, Value>);

impl Payload {
    /// The empty object.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The object's map.
    #[must_use]
    pub fn into_map(self) -> Map<String, Value> {
        self.0
    }
}

impl fmt::Debug for Payload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl Deref for Payload {
    type Target = Map<String, Value>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Payload {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Index<&str> for Payload {
    type Output = Value;

    /// The value of `key`, `null` if it is missing (as [`Value`] indexes an object).
    fn index(&self, key: &str) -> &Value {
        self.0.get(key).unwrap_or(&Value::Null)
    }
}

impl IndexMut<&str> for Payload {
    /// The value of `key`, inserted as `null` if it is missing (as [`Value`] indexes an object).
    fn index_mut(&mut self, key: &str) -> &mut Value {
        self.0.entry(key).or_insert(Value::Null)
    }
}

impl From<Map<String, Value>> for Payload {
    fn from(map: Map<String, Value>) -> Self {
        Self(map)
    }
}

impl From<Payload> for Map<String, Value> {
    fn from(p: Payload) -> Self {
        p.0
    }
}

impl From<Payload> for Value {
    fn from(p: Payload) -> Self {
        Self::Object(p.0)
    }
}

impl TryFrom<Value> for Payload {
    type Error = UltrafineError;

    /// # Errors
    /// `InvalidParameter` for a value that is not an object.
    fn try_from(v: Value) -> Result<Self, Self::Error> {
        match v {
            Value::Object(map) => Ok(Self(map)),
            _ => Err(UltrafineError::InvalidParameter(
                "a payload must be a JSON object".to_string(),
            )),
        }
    }
}

impl<K: Into<String>, V: Into<Value>> FromIterator<(K, V)> for Payload {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        Self(
            iter.into_iter()
                .map(|(k, v)| (k.into(), v.into()))
                .collect(),
        )
    }
}

impl PartialEq<Value> for Payload {
    fn eq(&self, other: &Value) -> bool {
        other.as_object() == Some(&self.0)
    }
}

/// A [`Payload`](crate::Payload) from a JSON object literal, with the syntax of
/// [`serde_json::json!`]. Anything but an object does not compile:
///
/// ```compile_fail
/// let p = ultrafine_vec::payload!([1, 2]);
/// ```
///
/// As in `json!`, a float that is not finite becomes `null`.
#[macro_export]
macro_rules! payload {
    ({ $($body:tt)* }) => {
        $crate::Payload::from(match $crate::__serde_json::json!({ $($body)* }) {
            $crate::__serde_json::Value::Object(map) => map,
            _ => ::core::unreachable!(),
        })
    };
}
