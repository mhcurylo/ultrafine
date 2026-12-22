//! `StoreManager`: collection names are single path components, collections are keyed by
//! directory name, and re-creating an existing collection checks `dim` and `metric`.

#[path = "common/ids.rs"]
mod ids;
use ids::rid;

use std::fs;
use std::path::Path;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{Metric, StoreManager, UltrafineError, UpsertRecord, VerifiedStore};

/// An outer tempdir holding `base/`; an escape from `base` stays inside the outer directory.
fn nested() -> (TempDir, std::path::PathBuf) {
    let outer = TempDir::new().unwrap();
    let base = outer.path().join("base");
    fs::create_dir(&base).unwrap();
    (outer, base)
}

fn manager(base: &Path) -> StoreManager {
    StoreManager::open(Some(base.to_path_buf()), VerifiedStore::options()).unwrap()
}

fn store_at(dir: &Path, internal_name: &str) {
    let s = VerifiedStore::options()
        .name(internal_name)
        .dim(4)
        .metric(Metric::Cosine)
        .open_or_create(dir)
        .unwrap();
    s.upsert(vec![
        UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0])
            .with_id(rid("r"))
            .with_payload(json!({})),
    ])
    .unwrap();
    s.close().unwrap();
}

fn invalid<T>(r: ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::InvalidParameter(_)))
}

#[test]
fn empty_name_cannot_target_the_base_directory() {
    let (_outer, base) = nested();
    let m = manager(&base);
    assert!(invalid(m.create_collection("", Some(4), Metric::Cosine)));
    assert!(m.list_collections().is_empty());
    assert!(!base.join("manifest.json").exists());
    assert!(base.exists());
}

#[test]
fn names_that_leave_or_reshape_the_base_directory_are_refused() {
    let (outer, base) = nested();
    let absolute = outer.path().join("absolute_target");
    let bad = [
        ".",
        "..",
        "../escape",
        "a/b",
        "a/",
        "./a",
        "a\\b",
        "a\0b",
        absolute.to_str().unwrap(),
    ];
    for dir_base in [Some(base.clone()), None] {
        let m = StoreManager::open(dir_base, VerifiedStore::options()).unwrap();
        for name in bad {
            assert!(
                invalid(m.create_collection(name, Some(4), Metric::Cosine)),
                "{name:?}"
            );
        }
        assert!(m.list_collections().is_empty());
    }
    assert!(!outer.path().join("escape").exists());
    assert!(!absolute.exists());
    assert!(!base.join("a").exists());
    assert_eq!(fs::read_dir(&base).unwrap().count(), 0);
    assert_eq!(fs::read_dir(outer.path()).unwrap().count(), 1);
}

#[test]
fn names_with_dots_spaces_and_unicode_are_accepted() {
    let (_outer, base) = nested();
    let m = manager(&base);
    for name in ["a.b", "..a", "a b", "名前", "-x"] {
        m.create_collection(name, Some(4), Metric::Cosine).unwrap();
        assert!(base.join(name).is_dir(), "{name}");
    }
    assert_eq!(m.list_collections().len(), 5);
}

#[test]
fn recreating_a_collection_checks_dim_and_metric() {
    let (_outer, base) = nested();
    for dir_base in [Some(base), None] {
        let m = StoreManager::open(dir_base, VerifiedStore::options()).unwrap();
        let first = m.create_collection("c", Some(4), Metric::L2).unwrap();
        let again = m.create_collection("c", Some(4), Metric::L2).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &again));
        assert!(matches!(
            m.create_collection("c", Some(8), Metric::L2),
            Err(UltrafineError::DimMismatch {
                expected: 4,
                got: 8
            })
        ));
        assert!(invalid(m.create_collection("c", Some(4), Metric::Cosine)));
        // A requested dim of None accepts the stored one.
        m.create_collection("c", None, Metric::L2).unwrap();
        assert_eq!(m.collection_info("c").unwrap().dim, Some(4));
    }
}

#[test]
fn reset_keeps_dim_and_metric_and_empties_the_collection() {
    let (_outer, base) = nested();
    let m = manager(&base);
    let c = m.create_collection("c", Some(4), Metric::L2).unwrap();
    c.upsert(vec![UpsertRecord::new(vec![1.0; 4])]).unwrap();
    drop(c);
    let fresh = m.reset_collection("c").unwrap();
    assert_eq!(fresh.len(), 0);
    let info = m.collection_info("c").unwrap();
    assert_eq!(
        (info.dim, info.metric, info.name.as_str()),
        (Some(4), Metric::L2, "c")
    );
}

/// Collections loaded from `base_dir` are keyed by directory name: stores that share an
/// internal name do not overwrite each other, `collection_info` reports the key, and deleting
/// removes the directory that was loaded.
#[test]
fn loaded_collections_are_keyed_by_directory_name() {
    let (_outer, base) = nested();
    store_at(&base.join("alpha"), "shared");
    store_at(&base.join("beta"), "shared");
    let m = manager(&base);
    assert_eq!(m.list_collections(), ["alpha", "beta"]);
    assert_eq!(m.collection_info("alpha").unwrap().name, "alpha");
    assert_eq!(m.collection_info("beta").unwrap().name, "beta");
    assert!(m.get_collection("shared").is_err());
    assert_eq!(m.get_collection("alpha").unwrap().len(), 1);
    assert_eq!(m.get_collection("beta").unwrap().len(), 1);
    m.delete_collection("beta").unwrap();
    assert!(!base.join("beta").exists());
    assert!(base.join("alpha").join("manifest.json").exists());
    assert_eq!(m.list_collections(), ["alpha"]);
}

/// A store directory whose name cannot be a collection name is an error at open, not a
/// collection that `delete_collection` could never address.
#[test]
fn a_store_directory_with_an_invalid_name_fails_the_open() {
    let (_outer, base) = nested();
    store_at(&base.join("a\\b"), "x");
    let r = StoreManager::open(Some(base), VerifiedStore::options());
    assert!(invalid(r));
}

#[test]
fn deleting_a_collection_leaves_other_directories_alone() {
    let (_outer, base) = nested();
    let m = manager(&base);
    m.create_collection("one", Some(4), Metric::Cosine).unwrap();
    m.create_collection("two", Some(4), Metric::Cosine).unwrap();
    fs::write(base.join("keep.txt"), b"x").unwrap();
    m.delete_collection("one").unwrap();
    assert!(!base.join("one").exists());
    assert!(base.join("two").is_dir() && base.join("keep.txt").is_file());
    assert!(matches!(
        m.delete_collection("../base"),
        Err(UltrafineError::CollectionError(_))
    ));
    assert!(base.exists());
}
