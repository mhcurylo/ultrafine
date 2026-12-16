//! Component tests for the public API contract: auto-traits, error model, and config builders.

use std::error::Error as _;
use std::io;

use ultrafine_vec::{FsyncPolicy, StoreConfig, UltrafineError, VerifiedIndex, VerifiedStore};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn public_types_are_send_sync() {
    assert_send_sync::<VerifiedIndex>();
    assert_send_sync::<VerifiedStore>();
    assert_send_sync::<UltrafineError>();
    assert_send_sync::<StoreConfig>();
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
fn store_config_builders_set_fields() {
    let cfg = StoreConfig::default()
        .with_fsync_policy(FsyncPolicy::None)
        .with_wal_max_bytes(1024)
        .with_wal_max_ops(7)
        .with_auto_compact(0.5);
    assert_eq!(cfg.fsync_policy, FsyncPolicy::None);
    assert_eq!(cfg.wal_max_bytes, 1024);
    assert_eq!(cfg.wal_max_ops, 7);
    assert_eq!(cfg.auto_compact_tombstone_ratio, Some(0.5));
    assert!(cfg.validate().is_ok());
    assert!(
        StoreConfig::default()
            .with_auto_compact(0.0)
            .validate()
            .is_err()
    );
}
