//! `close()`, `delete_collection()` and read-only opens against what other threads do in the
//! store's directory.

use crate::common::threads::{has_fold, within};

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::{Duration, Instant};

use tempfile::TempDir;
use ultrafine_vec::disk::wal::DirLock;
use ultrafine_vec::{
    Metric, StoreManager, StoreOptions, UltrafineError, UpsertRecord, VerifiedStore, payload,
};

const DIM: usize = 16;

fn rows(from: u64, n: u64) -> Vec<UpsertRecord> {
    (from..from + n)
        .map(|i| {
            UpsertRecord::new(
                (0..DIM as u64)
                    .map(|d| ((i * 31 + d * 7) % 101) as f32 - 50.0)
                    .collect(),
            )
            .with_id(i)
            .with_payload(payload!({"n": i}))
        })
        .collect()
}

fn options() -> StoreOptions {
    VerifiedStore::options().dim(DIM)
}

/// Wait until `call` writes a disk fold in `dir`, then `extra` longer.
fn wait_for_fold<T>(dir: &Path, call: &std::thread::ScopedJoinHandle<'_, T>, extra: Duration) {
    while !has_fold(dir) && !call.is_finished() {
        std::hint::spin_loop();
    }
    let t0 = Instant::now();
    while t0.elapsed() < extra {
        std::hint::spin_loop();
    }
}

/// The directory goes as a whole although an upsert's disk fold was writing in it, and the
/// manager opens its other collections again. The rounds vary how far the fold got.
#[test]
fn delete_collection_during_a_disk_fold() {
    within(60, || {
        let mut raced = 0;
        for round in 0..40u64 {
            let tmp = TempDir::new().unwrap();
            let base = Some(tmp.path().to_path_buf());
            let opts = || {
                VerifiedStore::options()
                    .wal_max_ops(1000)
                    .mmap(round % 4 < 2)
            };
            let m = StoreManager::open(base.clone(), opts()).unwrap();
            m.create_collection("other", Some(DIM), Metric::Cosine)
                .unwrap();
            let s = m.create_collection("c", Some(DIM), Metric::Cosine).unwrap();
            s.upsert(rows(0, 1100)).unwrap();
            s.checkpoint().unwrap();
            let dir = tmp.path().join("c");
            std::thread::scope(|sc| {
                // Makes a checkpoint and a fold due.
                let f = sc.spawn(|| s.upsert(rows(9000, 1300)));
                wait_for_fold(&dir, &f, Duration::from_micros(round * 50));
                raced += u32::from(!f.is_finished());
                m.delete_collection("c").unwrap();
                assert!(!dir.exists(), "round {round}");
                f.join().unwrap().unwrap();
            });
            assert!(
                !dir.exists(),
                "round {round}: the fold wrote after the delete"
            );
            drop((s, m));
            let m = StoreManager::open(base, opts()).unwrap();
            assert_eq!(m.list_collections(), ["other"]);
        }
        assert!(raced > 0, "no fold was running");
    });
}

/// Every `close()` that returns, also one that finds another in progress, leaves no fold in the
/// directory; the call that folded succeeds, as its checkpoint did.
#[test]
fn close_and_reopen_during_a_disk_fold() {
    within(60, || {
        let mut raced = 0;
        for round in 0..20u64 {
            let tmp = TempDir::new().unwrap();
            let s = options()
                .mmap(round % 4 < 2)
                .open_or_create(tmp.path())
                .unwrap();
            s.upsert(rows(0, 1100)).unwrap();
            s.checkpoint().unwrap();
            s.upsert(rows(5000, 1300)).unwrap();
            let close = || {
                s.close().unwrap();
                assert!(s.is_closed());
                assert!(!has_fold(tmp.path()), "round {round}");
            };
            std::thread::scope(|sc| {
                let f = sc.spawn(|| s.checkpoint());
                wait_for_fold(tmp.path(), &f, Duration::from_micros(round * 100));
                raced += u32::from(!f.is_finished());
                let other = sc.spawn(close);
                close();
                let next = options().load(tmp.path()).unwrap();
                other.join().unwrap();
                f.join().unwrap().unwrap();
                next.compact().unwrap();
                assert_eq!(next.len(), 2400);
                assert!(next.verify().unwrap().is_ok());
            });
        }
        assert!(raced > 0, "no fold was running");
    });
}

/// A closed handle does not judge a directory that another handle may own.
#[test]
fn verify_and_scrub_refuse_a_closed_handle() {
    let tmp = TempDir::new().unwrap();
    let s = options().open_or_create(tmp.path()).unwrap();
    s.upsert(rows(0, 200)).unwrap();
    s.checkpoint().unwrap();
    s.close().unwrap();
    let next = options().load(tmp.path()).unwrap();
    next.compact().unwrap();
    assert!(matches!(
        s.verify(),
        Err(UltrafineError::StoreClosed { .. })
    ));
    assert!(matches!(
        s.scrub(None, u64::MAX),
        Err(UltrafineError::StoreClosed { .. })
    ));
    assert!(next.verify().unwrap().is_ok());
    assert!(next.scrub(None, u64::MAX).unwrap().issues.is_empty());
}

/// A reader that waits on a `.lock` whose holder removes it needs the lock of the file there
/// next, held by the directory's new writer.
#[test]
fn a_shared_lock_waited_for_is_the_one_in_the_directory() {
    within(30, || {
        let tmp = TempDir::new().unwrap();
        let (dir, other) = (tmp.path().join("s"), tmp.path().join("other"));
        options().create(&dir).unwrap().upsert(rows(0, 3)).unwrap();
        fs::create_dir(&other).unwrap();
        let old = DirLock::acquire(&dir).unwrap();
        let writer = DirLock::acquire(&other).unwrap();
        std::thread::scope(|sc| {
            let reader = sc.spawn(|| VerifiedStore::options().open_readonly(&dir));
            std::thread::sleep(Duration::from_millis(5));
            // The new file arrives locked, so the reader finds no moment without a writer.
            fs::rename(other.join(".lock"), dir.join(".lock")).unwrap();
            drop(old);
            assert!(matches!(
                reader.join().unwrap().map(drop),
                Err(UltrafineError::StoreLocked { .. })
            ));
        });
        drop(writer);
        VerifiedStore::options().open_readonly(&dir).unwrap();
    });
}

/// A lock wait ends while others keep replacing `.lock`, and with `NotFound` once the directory
/// is gone.
#[test]
fn a_lock_wait_is_bounded() {
    within(30, || {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("s");
        fs::create_dir(&dir).unwrap();
        let held = DirLock::acquire(&dir).unwrap();
        let stop = AtomicBool::new(false);
        std::thread::scope(|sc| {
            sc.spawn(|| {
                let next = tmp.path().join("next");
                while !stop.load(SeqCst) {
                    fs::write(&next, "").unwrap();
                    fs::rename(&next, dir.join(".lock")).unwrap();
                }
            });
            let t0 = Instant::now();
            for _ in 0..5 {
                for r in [
                    DirLock::acquire_shared(&dir).map(drop),
                    DirLock::acquire(&dir).map(drop),
                ] {
                    assert!(matches!(
                        r,
                        Ok(()) | Err(UltrafineError::StoreLocked { .. })
                    ));
                }
            }
            assert!(t0.elapsed() < Duration::from_secs(10));
            stop.store(true, SeqCst);
        });
        drop(held);

        // A reader scheduled after the removal finds no `.lock`, and one kept waiting past the
        // grace period gives up: try again until one is waiting when the directory goes.
        loop {
            fs::create_dir_all(&dir).unwrap();
            let held = DirLock::acquire(&dir).unwrap();
            let waited = std::thread::scope(|sc| {
                let reader = sc.spawn(|| DirLock::acquire_shared(&dir));
                std::thread::sleep(Duration::from_millis(5));
                fs::remove_dir_all(&dir).unwrap();
                drop(held);
                reader.join().unwrap()
            });
            match waited {
                Err(UltrafineError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => break,
                Ok(None) | Err(UltrafineError::StoreLocked { .. }) => {}
                Ok(Some(_)) => panic!("locked a file that is not in the directory"),
                Err(e) => panic!("{e}"),
            }
        }
    });
}
