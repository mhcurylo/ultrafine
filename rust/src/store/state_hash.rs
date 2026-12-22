//! `state_hash`: a BLAKE3 fingerprint of a store's *logical* live state.
//!
//! The encoding is integer-only and self-delimiting (every variable-length field is
//! length-prefixed, every optional or variant field is tagged), so two states hash equal
//! iff they hold the same records. Physical layout (slots, tombstones, generations, WAL vs
//! checkpoint, mmap vs memory, payload indexes) never enters the hash.

use crate::record_id::RecordId;
use serde_json::{Map, Value};

/// Format tag hashed first; change it whenever the encoding below changes.
pub(crate) const STATE_HASH_DOMAIN: &[u8] = b"ultrafine-vec/state_hash/v2";

/// A `blake3::Hasher` with the length-prefix / tag helpers the encoding uses.
pub(crate) struct StateHasher(blake3::Hasher);

impl StateHasher {
    pub(crate) fn new() -> Self {
        let mut h = Self(blake3::Hasher::new());
        h.bytes(STATE_HASH_DOMAIN);
        h
    }

    #[inline]
    pub(crate) fn u8(&mut self, v: u8) {
        self.0.update(&[v]);
    }

    #[inline]
    pub(crate) fn u64(&mut self, v: u64) {
        self.0.update(&v.to_le_bytes());
    }

    /// A record id: 16 bytes, no prefix.
    pub(crate) fn id(&mut self, id: RecordId) {
        self.0.update(&id.to_le_bytes());
    }

    /// Length-prefixed bytes.
    #[inline]
    pub(crate) fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.0.update(b);
    }

    /// Presence-tagged optional string.
    pub(crate) fn opt_str(&mut self, s: Option<&str>) {
        match s {
            None => self.u8(0),
            Some(s) => {
                self.u8(1);
                self.bytes(s.as_bytes());
            }
        }
    }

    /// Length-prefixed `i16` row as LE bytes.
    pub(crate) fn i16s(&mut self, row: &[i16]) {
        self.u64(row.len() as u64);
        let mut buf = [0u8; 256];
        for chunk in row.chunks(128) {
            for (dst, &v) in buf.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                *dst = v.to_le_bytes();
            }
            self.0.update(&buf[..chunk.len() * 2]);
        }
    }

    /// Canonical JSON: one tag byte per type, object keys sorted explicitly (independent of
    /// `serde_json`'s map type, which `preserve_order` feature unification can change),
    /// integers by value, floats by bits with `-0.0` folded into `+0.0`.
    pub(crate) fn json(&mut self, v: &Value) {
        match v {
            Value::Null => self.u8(0),
            Value::Bool(b) => {
                self.u8(1);
                self.u8(u8::from(*b));
            }
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    self.u8(2);
                    self.0.update(&i128::from(i).to_le_bytes());
                } else if let Some(u) = n.as_u64() {
                    self.u8(2);
                    self.0.update(&i128::from(u).to_le_bytes());
                } else {
                    // Without `arbitrary_precision` every other number is a finite `f64`.
                    let f = n.as_f64().expect("JSON number is i64, u64 or f64");
                    self.u8(3);
                    self.u64((f + 0.0).to_bits());
                }
            }
            Value::String(s) => {
                self.u8(4);
                self.bytes(s.as_bytes());
            }
            Value::Array(a) => {
                self.u8(5);
                self.u64(a.len() as u64);
                for x in a {
                    self.json(x);
                }
            }
            Value::Object(m) => self.object(m),
        }
    }

    /// The object arm of [`Self::json`].
    pub(crate) fn object(&mut self, m: &Map<String, Value>) {
        self.u8(6);
        self.u64(m.len() as u64);
        let mut entries: Vec<(&String, &Value)> = m.iter().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (k, x) in entries {
            self.bytes(k.as_bytes());
            self.json(x);
        }
    }

    pub(crate) fn finalize(&self) -> [u8; 32] {
        *self.0.finalize().as_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn h(v: &Value) -> [u8; 32] {
        let mut s = StateHasher::new();
        s.json(v);
        s.finalize()
    }

    #[test]
    fn json_canonical_encoding() {
        // Key order does not matter; -0.0 == +0.0; integers are by value.
        let a: Value = serde_json::from_str(r#"{"b":1,"a":[0.0,null]}"#).unwrap();
        let b: Value = serde_json::from_str(r#"{"a":[-0.0,null],"b":1}"#).unwrap();
        assert_eq!(h(&a), h(&b));
        assert_eq!(h(&json!(5u64)), h(&json!(5i64)));
        // Everything else is distinguished.
        for (x, y) in [
            (json!(1), json!(1.0)),
            (json!(1), json!("1")),
            (json!(true), json!(1)),
            (json!(null), json!(false)),
            (json!([]), json!({})),
            (json!(["ab"]), json!(["a", "b"])),
            (json!({"a": "b"}), json!({"ab": ""})),
            (json!(u64::MAX), json!(-1)),
            (json!(0.5), json!(0.25)),
        ] {
            assert_ne!(h(&x), h(&y), "{x} vs {y}");
        }
    }

    #[test]
    fn i16_rows_are_length_prefixed_and_chunk_independent() {
        let row: Vec<i16> = (0..300)
            .map(|i| (i * 977 % 65_536 - 32_768) as i16)
            .collect();
        let mut a = StateHasher::new();
        a.i16s(&row);
        let mut b = StateHasher::new();
        b.u64(row.len() as u64);
        for v in &row {
            b.0.update(&v.to_le_bytes());
        }
        assert_eq!(a.finalize(), b.finalize());
        let mut c = StateHasher::new();
        c.i16s(&row[..299]);
        c.i16s(&row[299..]);
        assert_ne!(a.finalize(), c.finalize());
    }
}
