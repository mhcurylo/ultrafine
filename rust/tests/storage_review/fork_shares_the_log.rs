//! A forked child cannot use the files of a store it inherited.
//!
//! `fork()` copies the handle: the child shares the lock and the WAL's file description, but has
//! its own copy of the next seq, the generation and the slots. Python forks this way under
//! `multiprocessing` with the `fork` start method and under pre-forking servers.
#![cfg(unix)]

use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::{
    FilterExpr, Metric, RecordId, SearchOptions, UltrafineError, UpsertRecord, VerifiedStore,
    payload, set_fsync_enabled,
};

const DIM: usize = 4;

fn rec(id: u64) -> UpsertRecord {
    UpsertRecord::new(vec![1.0, id as f32, 0.5, -0.25])
        .with_id(id)
        .with_payload(payload!({ "n": id }))
}

fn open(dir: &Path) -> ultrafine_vec::Result<VerifiedStore> {
    VerifiedStore::options().dim(DIM).open_or_create(dir)
}

/// Run `f` in a forked child and wait for it; its exit code, 0 when `f` returned true.
fn in_child(f: impl FnOnce() -> bool) -> i32 {
    // SAFETY: the child runs only `f` on this thread and leaves by `_exit`; SIGALRM ends it if
    // it stalls.
    unsafe {
        let pid = libc::fork();
        assert!(pid >= 0);
        if pid == 0 {
            libc::alarm(10);
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(false);
            libc::_exit(i32::from(!ok));
        }
        let mut status = 0;
        assert_eq!(libc::waitpid(pid, &mut status, 0), pid);
        assert!(
            libc::WIFEXITED(status),
            "child did not exit normally: status={status:#x}"
        );
        libc::WEXITSTATUS(status)
    }
}

/// A child that logged seq n would leave two frames with it, and no open accepts such a log.
#[test]
fn a_child_that_writes_does_not_make_the_store_unopenable() {
    set_fsync_enabled(true);
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path()).unwrap();
    s.upsert(vec![rec(1)]).unwrap();
    let refused = in_child(|| matches!(s.upsert(vec![rec(2)]), Err(UltrafineError::ForkedStore)));
    assert_eq!(refused, 0);
    s.upsert(vec![rec(3)]).unwrap();
    s.close().unwrap();
    drop(s);

    let s =
        open(tmp.path()).unwrap_or_else(|e| panic!("acknowledged writes are out of reach: {e}"));
    assert!(s.get(1u64).unwrap().is_some() && s.get(3u64).unwrap().is_some());
}

/// A child's checkpoint would unlink the WAL that the parent goes on appending to.
#[test]
fn a_child_that_checkpoints_does_not_drop_later_writes_of_the_parent() {
    set_fsync_enabled(true);
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path()).unwrap();
    s.upsert(vec![rec(1)]).unwrap();
    let refused = in_child(|| matches!(s.checkpoint(), Err(UltrafineError::ForkedStore)));
    assert_eq!(refused, 0);
    s.upsert(vec![rec(2)]).unwrap();
    s.close().unwrap();
    drop(s);

    let s = open(tmp.path()).unwrap();
    assert!(s.get(1u64).unwrap().is_some());
    assert!(
        s.get(2u64).unwrap().is_some(),
        "an acknowledged, synced write is gone and no error said so"
    );
}

#[test]
fn a_child_can_only_search() {
    let tmp = TempDir::new().unwrap();
    let dest = tmp.path().join("copy");
    let on_disk = open(&tmp.path().join("s")).unwrap();
    let in_memory = VerifiedStore::in_memory(Some(DIM), Metric::Cosine).unwrap();
    for s in [&on_disk, &in_memory] {
        s.upsert(vec![rec(1)]).unwrap();
        let id = RecordId::from(1u64);
        let child = in_child(|| {
            let refused = [
                s.upsert(vec![rec(2)]).map(drop),
                s.upsert_exact(vec![]).map(drop),
                s.update_vector(1u64, &[1.0; DIM]).map(drop),
                s.update_payload(1u64, payload!({})).map(drop),
                s.patch_payload(1u64, payload!({})).map(drop),
                s.delete(&[id]).map(drop),
                s.delete_by_doc_id("x").map(drop),
                s.purge_expired().map(drop),
                s.clear(),
                s.set_metadata(Default::default()),
                s.cluster_by(None),
                s.drop_payload_index("n").map(drop),
                s.compact(),
                s.flush(),
                s.verify().map(drop),
                s.save(&dest),
                s.snapshot(&dest),
                s.backup(&dest).map(drop),
                s.close(),
            ];
            let all = refused
                .iter()
                .all(|r| matches!(r, Err(UltrafineError::ForkedStore)));
            let eq = FilterExpr::eq("n", 1);
            let options = SearchOptions::default().with_filter(eq);
            all && s.search(&[1.0; DIM], &options).unwrap().hits.len() == 1
        });
        assert_eq!(child, 0);
        assert!(!dest.exists());
        s.upsert(vec![rec(2)]).unwrap();
        s.close().unwrap();
    }
}
