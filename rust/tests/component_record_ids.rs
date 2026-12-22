//! Record ids at the edges of [`RecordId`]'s range keep their identity and order through every
//! way a record is stored: WAL replay, checkpoint, fold, compaction, backup and point-in-time
//! open.

use std::path::Path;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{Metric, RecordId, SearchOptions, UpsertRecord, Uuid, VerifiedStore, payload};

fn v4() -> Uuid {
    Uuid::parse_str("6f2c1f6e-0a53-4c4e-9d0a-3f5b7c1d2e4f").unwrap()
}

/// In id order.
fn edge_ids() -> Vec<RecordId> {
    vec![
        0.into(),
        9.into(),
        10.into(),
        u64::MAX.into(),
        v4().into(),
        RecordId::from_name("doc#3"),
        Uuid::max().into(),
    ]
    .into_iter()
    .collect::<std::collections::BTreeSet<_>>()
    .into_iter()
    .collect()
}

fn rec(id: RecordId, v: u64) -> UpsertRecord {
    UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0])
        .with_id(id)
        .with_payload(payload!({ "id": id.to_string(), "v": v }))
}

fn open(dir: &Path) -> VerifiedStore {
    VerifiedStore::options()
        .name("ids")
        .dim(4)
        .metric(Metric::Cosine)
        .open_or_create(dir)
        .unwrap()
}

/// Every id reads back as itself, and equal scores rank in id order.
fn check(s: &VerifiedStore, want: &[RecordId], what: &str) {
    assert_eq!(s.len(), want.len(), "{what}");
    for &id in want {
        let r = s.get(id).unwrap().unwrap_or_else(|| panic!("{what}: {id}"));
        assert_eq!(r.id, id, "{what}");
        assert_eq!(r.payload["id"], json!(id.to_string()), "{what}");
    }
    for k in 1..=want.len() {
        let r = s
            .search(
                &[1.0f32, 0.0, 0.0, 0.0],
                &SearchOptions::default().with_k(k),
            )
            .unwrap();
        let got: Vec<RecordId> = r.hits.iter().map(|h| h.id).collect();
        assert_eq!(got, want[..k], "{what} k={k}");
    }
}

#[test]
fn edge_ids_survive_every_storage_path() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let ids = edge_ids();
    assert_eq!(ids.len(), 7);
    let s = open(&dir);
    s.upsert(ids.iter().rev().map(|&id| rec(id, 0)).collect())
        .unwrap();
    check(&s, &ids, "live");
    let hash = s.state_hash(Some(0)).unwrap();
    drop(s);

    let s = open(&dir);
    check(&s, &ids, "WAL replay");
    s.checkpoint().unwrap();
    drop(s);
    let s = open(&dir);
    check(&s, &ids, "checkpoint");
    assert_eq!(s.state_hash(Some(0)).unwrap(), hash);

    // Delete, then insert the same ids again: the ids of deleted slots name nothing.
    let gone = [ids[0], ids[4]];
    let seq = s.last_seq();
    assert_eq!(s.delete(&gone).unwrap(), 2);
    assert_eq!(s.delete(&gone).unwrap(), 0);
    let left: Vec<RecordId> = ids
        .iter()
        .copied()
        .filter(|id| !gone.contains(id))
        .collect();
    assert!(s.get(gone[0]).unwrap().is_none());
    assert!(s.get_many(&gone).unwrap().is_empty());
    check(&s, &left, "deleted");
    s.upsert(gone.iter().map(|&id| rec(id, 1)).collect())
        .unwrap();
    check(&s, &ids, "inserted again");
    drop(s);
    let s = open(&dir);
    check(&s, &ids, "replayed onto a checkpoint");
    drop(s);
    let at = VerifiedStore::options()
        .open_readonly_at(&dir, seq)
        .unwrap();
    check(&at, &ids, "point in time");
    assert_eq!(at.state_hash(Some(0)).unwrap(), hash);
    drop(at);

    let s = open(&dir);
    s.checkpoint().unwrap();
    let backup = tmp.path().join("b");
    s.backup(&backup).unwrap();
    check(&open(&backup), &ids, "backup");
    s.delete(&gone).unwrap();
    s.compact().unwrap();
    check(&s, &left, "compacted");
    drop(s);
    let s = open(&dir);
    check(&s, &left, "compacted, reopened");
    assert!(s.verify().unwrap().is_ok());
}

/// Rows of an id that moved between Main and delta chunks: the last write wins, deleted ids stay
/// deleted, before and after the chunks fold into a new Main.
#[test]
fn reused_ids_resolve_across_chunks_and_folds() {
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path());
    let n = 2000u64;
    s.upsert((0..n).map(|i| rec(i.into(), 0)).collect())
        .unwrap();
    s.checkpoint().unwrap();
    let version = |i: u64| match i {
        _ if i.is_multiple_of(7) => None,
        _ if i.is_multiple_of(5) => Some(3),
        _ if i.is_multiple_of(3) => Some(1),
        _ => Some(0),
    };
    let check = |s: &VerifiedStore, what: &str| {
        for i in 0..n {
            let got = s.get(i).unwrap().map(|r| r.payload["v"].as_u64().unwrap());
            assert_eq!(got, version(i), "{what}: {i}");
        }
        assert_eq!(s.len(), (0..n).filter(|&i| version(i).is_some()).count());
    };
    let step = |k: usize, v: u64| (0..n).step_by(k).map(|i| rec(i.into(), v)).collect();
    s.upsert(step(3, 1)).unwrap();
    s.checkpoint().unwrap();
    let sevens: Vec<RecordId> = (0..n).step_by(7).map(RecordId::from).collect();
    s.delete(&sevens).unwrap();
    s.upsert(step(5, 3)).unwrap();
    s.checkpoint().unwrap();
    s.delete(&sevens).unwrap();
    check(&s, "live");
    drop(s);
    let s = open(tmp.path());
    check(&s, "reopened");
    let hash = s.state_hash(Some(0)).unwrap();
    s.compact().unwrap();
    check(&s, "compacted");
    assert_eq!(s.state_hash(Some(0)).unwrap(), hash);
}
