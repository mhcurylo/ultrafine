//! The operations that wrote `tests/fixtures/store_v0_2_6/`. Compiles against both `0.2.6` and
//! the current crate, so `component_store_upgrade.rs` can replay them into a reference store.

use serde_json::json;
use ultrafine_vec::{FieldIndexType, SparseVector, UpsertRecord, VerifiedStore};

pub const DIM: usize = 16;
/// Records with `expires_at_ms = 1_000` are expired at this time; `9e12` ones are not.
pub const NOW_MS: u64 = 2_000_000_000_000;

/// Rows in the checkpointed generation; at least `DELTA_MIN` (1024), so 0.3.0 checkpoints over it
/// as delta chunks.
pub const MAIN: usize = 2000;
/// Rows the WAL tail inserts after `MAIN`.
pub const TAIL: usize = 20;

pub fn id(i: usize) -> String {
    format!("r{i:05}")
}

pub fn record(i: usize, version: u32) -> UpsertRecord {
    let mut s = (i as u64) * 2_654_435_761 + u64::from(version) + 1;
    let vector = (0..DIM)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect();
    let mut payload = json!({"g": format!("k{}", i % 5), "i": i, "v": version});
    match i % 7 {
        1 => payload["expires_at_ms"] = json!(1_000u64),
        2 => payload["expires_at_ms"] = json!(9_000_000_000_000u64),
        _ => {}
    }
    let sparse = (!i.is_multiple_of(3)).then(|| {
        SparseVector::new(vec![(i % 11) as u32, 40], vec![(i % 4 + 1) as u16, 3]).unwrap()
    });
    UpsertRecord::new(vector)
        .with_id(id(i))
        .with_doc_id(format!("d{}", i / 2))
        .with_payload(payload)
        .with_sparse(sparse)
}

/// A checkpointed generation (payload index, TTLs, sparse rows), then deletes, overwrites and
/// inserts left in the WAL tail.
pub fn written_by_v0_2_6(store: &VerifiedStore) {
    store
        .create_payload_index("g", FieldIndexType::Keyword)
        .unwrap();
    store
        .upsert((0..MAIN).map(|i| record(i, 0)).collect())
        .unwrap();
    store.checkpoint().unwrap();
    store.delete(&(10..20).map(id).collect::<Vec<_>>()).unwrap();
    store
        .upsert((20..30).map(|i| record(i, 1)).collect())
        .unwrap();
    store
        .upsert((MAIN..MAIN + TAIL).map(|i| record(i, 0)).collect())
        .unwrap();
}
