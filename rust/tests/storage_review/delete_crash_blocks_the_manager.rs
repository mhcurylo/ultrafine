//! A `delete_collection` that stops half-way leaves no store behind: the other collections open,
//! and the name can be used again.

use std::fs;
use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::{Metric, StoreManager, UpsertRecord, VerifiedStore, payload};

const DIM: usize = 4;

fn rec(id: u64) -> UpsertRecord {
    UpsertRecord::new(vec![1.0, id as f32, 0.5, -0.25])
        .with_id(id)
        .with_payload(payload!({ "n": id }))
}

fn open(dir: &Path) -> ultrafine_vec::Result<VerifiedStore> {
    VerifiedStore::options().dim(DIM).open_or_create(dir)
}

/// The generation directory cannot be emptied, so the delete fails after its first steps, as a
/// crash would leave it.
#[cfg(unix)]
#[test]
fn a_manager_opens_after_a_delete_that_stopped_half_way() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new().unwrap();
    for name in ["healthy", "doomed"] {
        let s = open(&tmp.path().join(name)).unwrap();
        s.upsert(vec![rec(1)]).unwrap();
        s.checkpoint().unwrap();
        s.upsert(vec![rec(2)]).unwrap();
        s.close().unwrap();
    }
    let doomed = tmp.path().join("doomed");
    let manager = || StoreManager::open(Some(tmp.path().into()), VerifiedStore::options()).unwrap();

    let m = manager();
    let generation = doomed.join(format!(
        "gen_{:06}",
        m.get_collection("doomed").unwrap().gen_id()
    ));
    let mode = |mode| fs::set_permissions(&generation, fs::Permissions::from_mode(mode)).unwrap();
    mode(0o555);
    let deleted = m.delete_collection("doomed");
    mode(0o755);
    if deleted.is_ok() {
        return; // root ignores the mode
    }
    drop(m);
    assert!(
        generation.join("segment.bin").exists(),
        "control: files are left"
    );
    assert!(!doomed.join("manifest.json").exists());

    let m = manager();
    assert_eq!(m.list_collections(), ["healthy"]);
    assert_eq!(m.get_collection("healthy").unwrap().len(), 2);
    let again = m
        .create_collection("doomed", Some(DIM), Metric::Cosine)
        .unwrap();
    assert!(again.is_empty());
    again.upsert(vec![rec(3)]).unwrap();
    drop((again, m));
    assert_eq!(manager().get_collection("doomed").unwrap().len(), 1);
}
