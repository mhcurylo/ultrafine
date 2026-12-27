//! Component tests for the public API contract: auto-traits, error model, and config builders.

use std::error::Error as _;
use std::io;

use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::{
    Metric, StoreManager, StoreOptions, UltrafineError, UpsertRecord, VerifiedStore, payload,
};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn public_types_are_send_sync() {
    assert_send_sync::<VerifiedIndex>();
    assert_send_sync::<VerifiedStore>();
    assert_send_sync::<UltrafineError>();
    assert_send_sync::<StoreOptions>();
}

#[test]
fn io_error_preserves_source() {
    let io = io::Error::new(io::ErrorKind::NotFound, "gone");
    let err: UltrafineError = io.into();
    let src = err.source().expect("Io must expose its source");
    assert_eq!(
        src.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::NotFound
    );
}

#[test]
fn dim_mismatch_message_is_actionable() {
    let err = UltrafineError::DimMismatch {
        expected: 768,
        got: 384,
    };
    assert_eq!(
        err.to_string(),
        "dimension mismatch: index expects 768, got 384"
    );
}

#[test]
fn debug_of_a_store_describes_it_without_its_records() {
    let store = VerifiedStore::in_memory(Some(2), Metric::Dot).unwrap();
    store
        .upsert(vec![
            UpsertRecord::new(vec![1.0, 2.0]).with_payload(payload!({"secret": "hunter2"})),
        ])
        .unwrap();
    let view = store.view().unwrap();
    store.close().unwrap();
    let (store, view) = (format!("{store:?}"), format!("{view:?}"));
    for text in [&store, &view] {
        assert!(text.contains("len: 1, dim: Some(2), metric: Dot"), "{text}");
        assert!(!text.contains("hunter2"), "{text}");
    }
    assert!(store.starts_with("VerifiedStore {") && store.contains("closed: true"));
    assert!(view.starts_with("StoreView {"));

    let tmp = tempfile::TempDir::new().unwrap();
    let manager = format!(
        "{:?}",
        StoreManager::open(Some(tmp.path().to_path_buf()), VerifiedStore::options()).unwrap()
    );
    assert!(manager.starts_with("StoreManager {"), "{manager}");
}
