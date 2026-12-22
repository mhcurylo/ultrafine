//! The 16-byte record id.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use uuid::Uuid;

use crate::error::UltrafineError;

/// Id of one record: a `u64` or a UUID, in 16 bytes.
///
/// The value is one `u128`: a number is stored as itself, a UUID as its big-endian integer.
/// Every versioned UUID has a nonzero upper half (the version bits are there), so a value below
/// `2^64` is a number and any other is a UUID. A UUID whose upper half is zero, such as the nil
/// UUID, equals the number in its lower half.
///
/// Ids order by that value. The text form ([`Display`](fmt::Display), [`FromStr`], serde) is a
/// decimal without leading zeros for a number and a hyphenated UUID otherwise.
///
/// ```
/// use ultrafine_vec::RecordId;
///
/// let a = RecordId::from(7);
/// assert_eq!((a.as_u64(), a.to_string().as_str()), (Some(7), "7"));
/// let b: RecordId = "550e8400-e29b-41d4-a716-446655440000".parse()?;
/// assert_eq!(b.as_u64(), None);
/// assert_eq!(RecordId::from_name("doc#3"), RecordId::from_name("doc#3"));
/// # Ok::<(), ultrafine_vec::UltrafineError>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecordId(u128);

impl RecordId {
    /// Namespace of [`Self::from_name`]: the UUIDv5 of `ultrafine-vec` in the DNS namespace.
    pub const NAMESPACE: Uuid = Uuid::from_u128(0xafcf_5dc3_32ea_5112_b6f3_c01d_a1ba_8f0a);

    /// The id of an arbitrary string: its UUIDv5 (SHA-1) in [`Self::NAMESPACE`]. Equal names
    /// give equal ids on every platform.
    ///
    /// 122 bits of the digest are kept, so two of `n` unrelated names collide with probability
    /// about `n^2 / 2^123` (`2e-25` for a million). SHA-1 collisions can be constructed: do not
    /// rely on distinct ids for names an attacker chooses.
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        Uuid::new_v5(&Self::NAMESPACE, name.as_bytes()).into()
    }

    /// A random UUID v4.
    pub(crate) fn random() -> Self {
        Uuid::new_v4().into()
    }

    /// The number, if this id is one.
    #[must_use]
    pub fn as_u64(self) -> Option<u64> {
        u64::try_from(self.0).ok()
    }

    /// The UUID, if this id is not a number.
    #[must_use]
    pub fn as_uuid(self) -> Option<Uuid> {
        self.as_u64().is_none().then(|| Uuid::from_u128(self.0))
    }

    /// The value as 16 little-endian bytes: the form in the WAL, segment files and `state_hash`.
    pub(crate) fn to_le_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    pub(crate) fn from_le_bytes(b: [u8; 16]) -> Self {
        Self(u128::from_le_bytes(b))
    }
}

impl From<u64> for RecordId {
    fn from(v: u64) -> Self {
        Self(u128::from(v))
    }
}

impl From<Uuid> for RecordId {
    fn from(v: Uuid) -> Self {
        Self(v.as_u128())
    }
}

impl fmt::Display for RecordId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.as_u64() {
            Some(n) => fmt::Display::fmt(&n, f),
            None => fmt::Display::fmt(&Uuid::from_u128(self.0), f),
        }
    }
}

impl fmt::Debug for RecordId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RecordId({self})")
    }
}

impl FromStr for RecordId {
    type Err = UltrafineError;

    /// Reads a decimal in `0..2^64` without sign or leading zeros, or a hyphenated UUID in
    /// either case.
    ///
    /// # Errors
    /// `InvalidParameter` for any other text; [`RecordId::from_name`] maps those.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let decimal = s.bytes().all(|b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0'));
        let id = if decimal {
            s.parse::<u64>().ok().map(Self::from)
        } else if s.len() == uuid::fmt::Hyphenated::LENGTH {
            Uuid::try_parse(s).ok().map(Self::from)
        } else {
            None
        };
        id.ok_or_else(|| {
            UltrafineError::InvalidParameter(format!(
                "record id {s:?} is neither a decimal below 2^64 nor a hyphenated UUID; map \
                 other strings with RecordId::from_name"
            ))
        })
    }
}

impl Serialize for RecordId {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for RecordId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn numbers_uuids_and_names() {
        for n in [0, 9, 10, u64::MAX] {
            let id = RecordId::from(n);
            assert_eq!((id.as_u64(), id.as_uuid()), (Some(n), None));
            assert_eq!(id.to_string(), n.to_string());
        }
        // Numeric order, not text order.
        assert!(RecordId::from(9) < RecordId::from(10));
        assert_eq!(RecordId::from(Uuid::nil()), RecordId::from(0));
        for version in 1..=8u128 {
            let lowest = Uuid::from_u128(version << 76);
            let id = RecordId::from(lowest);
            assert_eq!((id.as_u64(), id.as_uuid()), (None, Some(lowest)));
            assert!(id > RecordId::from(u64::MAX));
        }
        // Python: uuid.uuid5(uuid.uuid5(uuid.NAMESPACE_DNS, "ultrafine-vec"), name)
        assert_eq!(
            RecordId::NAMESPACE,
            Uuid::new_v5(&Uuid::NAMESPACE_DNS, b"ultrafine-vec")
        );
        assert_eq!(
            RecordId::from_name("doc#3").to_string(),
            "15b8a0b0-a69b-561a-8ef0-11f0b40290e9"
        );
        assert_eq!(
            RecordId::from_name("").to_string(),
            "357e6858-ad24-5c97-91e6-65911cd75444"
        );
        assert_eq!(std::mem::size_of::<RecordId>(), 16);
    }

    #[test]
    fn text_that_is_not_an_id_is_refused() {
        for bad in [
            "",
            "a",
            "doc#3",
            "-1",
            "+1",
            " 1",
            "007",
            "18446744073709551616",
            "550e8400e29b41d4a716446655440000",
            "{550e8400-e29b-41d4-a716-446655440000}",
            "urn:uuid:550e8400-e29b-41d4-a716-446655440000",
            "550e8400-e29b-41d4-a716-44665544000g",
            "550e8400-e29b-41d4-a716-4466554400000",
        ] {
            assert!(
                matches!(
                    bad.parse::<RecordId>(),
                    Err(UltrafineError::InvalidParameter(m)) if m.contains("from_name")
                ),
                "{bad:?}"
            );
        }
        assert!(serde_json::from_str::<RecordId>("7").is_err());
        assert!(serde_json::from_str::<RecordId>("\"x\"").is_err());
    }

    proptest! {
        #[test]
        fn text_json_and_bytes_round_trip(raw in prop_oneof![any::<u64>().prop_map(u128::from), any::<u128>()]) {
            let id = RecordId::from_le_bytes(raw.to_le_bytes());
            prop_assert_eq!(id.to_le_bytes(), raw.to_le_bytes());
            let text = id.to_string();
            prop_assert_eq!(text.parse::<RecordId>().unwrap(), id);
            if id.as_u64().is_none() {
                prop_assert_eq!(text.to_uppercase().parse::<RecordId>().unwrap(), id);
            }
            let json = serde_json::to_string(&id).unwrap();
            prop_assert_eq!(serde_json::from_str::<RecordId>(&json).unwrap(), id);
        }
    }
}
