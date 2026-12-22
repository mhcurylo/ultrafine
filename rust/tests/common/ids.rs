//! Readable record ids for tests: a short string packed into a [`RecordId`] in string order.

#![allow(dead_code)]

use ultrafine_vec::{RecordId, Uuid};

/// The id whose 16 big-endian bytes are `name` padded with zeros. Ids order as their names do.
pub fn rid(name: impl AsRef<str>) -> RecordId {
    let name = name.as_ref().as_bytes();
    assert!(
        !name.is_empty() && name.len() <= 16 && !name.contains(&0),
        "test id must be 1..=16 bytes"
    );
    let mut b = [0u8; 16];
    b[..name.len()].copy_from_slice(name);
    Uuid::from_bytes(b).into()
}

/// [`rid`] of each name.
pub fn rids<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> Vec<RecordId> {
    names.into_iter().map(rid).collect()
}

pub trait IdName {
    /// The name [`rid`] packed.
    fn name(&self) -> String;
}

impl IdName for RecordId {
    fn name(&self) -> String {
        let b = self.as_uuid().expect("an id made by rid").into_bytes();
        let len = b.iter().position(|&c| c == 0).unwrap_or(16);
        String::from_utf8(b[..len].to_vec()).expect("an id made by rid")
    }
}
