//! Point-in-time reads (`open_readonly_at`) and fast live backups (`backup`).

use crate::ids;
use ids::{IdName, rid};

use std::fs;
use std::path::Path;
use std::sync::Barrier;

use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::disk::manifest::{read_manifest, wal_file_name};
use ultrafine_vec::{
    ExactVector, Metric, SearchOptions, StoredRecord, UltrafineError, UpsertRecord, VerifiedStore,
    payload,
};

const DIM: usize = 16;

fn vec_for(seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(1);
    (0..DIM)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn rec(id: &str, seed: u64) -> UpsertRecord {
    UpsertRecord::new(vec_for(seed))
        .with_id(rid(id))
        .with_payload(payload!({"seed": seed}))
}

fn open(dir: &Path) -> VerifiedStore {
    VerifiedStore::options()
        .name("s")
        .dim(DIM)
        .metric(Metric::Dot)
        .open_or_create(dir)
        .unwrap()
}

/// Full observable state: records, exact vectors, and a search.
fn state(store: &VerifiedStore) -> (Vec<StoredRecord>, Vec<ExactVector>, Vec<(String, u64)>) {
    let page = store.list_page(None, 100_000, None, true).unwrap();
    let hits = store
        .search(&vec_for(4242), &SearchOptions::default().with_k(5))
        .unwrap()
        .hits
        .into_iter()
        .map(|h| (h.id.name(), h.score.to_bits()))
        .collect();
    (page.records, page.vectors.unwrap(), hits)
}

type Snapshot = (
    u64,
    (Vec<StoredRecord>, Vec<ExactVector>, Vec<(String, u64)>),
);

/// A store with a checkpointed base and a WAL tail of every op kind; returns the state
/// observed by the writer right after every op, keyed by its `last_seq`.
fn build_history(dir: &Path) -> Vec<Snapshot> {
    let store = open(dir);
    store
        .upsert((0..6).map(|i| rec(&format!("r{i}"), i)).collect())
        .unwrap();
    store.delete(&[rid("r5")]).unwrap();
    store.checkpoint().unwrap();
    let mut seen = vec![(store.last_seq(), state(&store))];
    let mut step = |f: &dyn Fn(&VerifiedStore)| {
        f(&store);
        seen.push((store.last_seq(), state(&store)));
    };
    step(&|s| {
        s.upsert(vec![rec("r6", 6)]).unwrap();
    });
    step(&|s| {
        s.upsert(vec![rec("r0", 100)]).unwrap();
    });
    step(&|s| {
        s.delete(&[rid("r1")]).unwrap();
    });
    step(&|s| {
        s.patch_payload(rid("r2"), payload!({"tag": "x"})).unwrap();
    });
    step(&|s| {
        s.update_vector(rid("r3"), &vec_for(33)).unwrap();
    });
    step(&|s| {
        s.upsert(vec![rec("r7", 7), rec("r8", 8)]).unwrap();
    });
    step(&|s| s.clear().unwrap());
    step(&|s| {
        s.upsert(vec![rec("r0", 200)]).unwrap();
    });
    store.close().unwrap();
    seen
}

#[test]
fn open_readonly_at_reproduces_every_prefix() {
    let tmp = TempDir::new().unwrap();
    let seen = build_history(tmp.path());
    let base = seen[0].0;
    let last = seen.last().unwrap().0;
    assert!(last > base + 8, "one frame per record op");
    // Every call-ending seq reproduces the state after that call.
    for (n, want) in &seen {
        let ro = VerifiedStore::options()
            .mmap(n % 2 == 0)
            .open_readonly_at(tmp.path(), *n)
            .unwrap();
        assert_eq!(ro.last_seq(), *n);
        assert_eq!(&state(&ro), want, "at_seq={n}");
        assert!(ro.is_read_only());
    }
    // Inside the two-record batch: calls are atomic, so a mid-call seq is rejected.
    let batch_end = seen[6].0;
    let err = VerifiedStore::options()
        .open_readonly_at(tmp.path(), batch_end - 1)
        .err()
        .expect("mid-call seq must fail");
    assert!(
        matches!(err, UltrafineError::InvalidParameter(ref m) if m.contains("multi-record call")),
        "{err}"
    );
    // Full replay == open_readonly.
    let full = VerifiedStore::options().open_readonly(tmp.path()).unwrap();
    assert_eq!(state(&full), seen.last().unwrap().1);

    for bad in [base - 1, last + 1, u64::MAX] {
        let err = VerifiedStore::options()
            .open_readonly_at(tmp.path(), bad)
            .err()
            .expect("unreachable seq must fail");
        assert!(
            matches!(err, UltrafineError::InvalidParameter(ref m) if m.contains("not reachable")),
            "{err}"
        );
    }
}

#[cfg(unix)]
fn inode(p: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(p).unwrap().ino()
}

#[test]
fn live_backup_links_generation_and_copies_wal_tail() {
    let tmp = TempDir::new().unwrap();
    let src = tmp.path().join("src");
    let store = open(&src);
    store
        .upsert((0..50).map(|i| rec(&format!("r{i}"), i)).collect())
        .unwrap();
    store.checkpoint().unwrap();
    store.upsert(vec![rec("tail", 999)]).unwrap();
    store.delete(&[rid("r3")]).unwrap();
    let at_backup = state(&store);

    // A stray sub-directory inside the generation is not part of the store and is skipped.
    let gen_now = format!("gen_{:06}", read_manifest(&src).unwrap().gen_id);
    fs::create_dir(src.join(&gen_now).join("stray")).unwrap();
    let dest = tmp.path().join("bak");
    let seq = store.backup(&dest).unwrap();
    assert!(!dest.join(&gen_now).join("stray").exists());
    assert_eq!(seq, store.last_seq());
    // The live store keeps working, rotates generations, and the backup is unaffected.
    store.upsert(vec![rec("after", 1)]).unwrap();
    let manifest = read_manifest(&dest).unwrap();
    let gen_name = format!("gen_{:06}", manifest.gen_id);
    #[cfg(unix)]
    assert_eq!(
        inode(&dest.join(&gen_name).join("exact_i16.bin")),
        inode(&src.join(&gen_name).join("exact_i16.bin")),
        "generation files are hard-linked"
    );
    store.checkpoint().unwrap();
    store.compact().unwrap();
    assert!(
        !src.join(&gen_name).exists(),
        "old generation cleaned up at the source"
    );

    assert!(VerifiedStore::verify_dir(&dest).unwrap().is_ok());
    {
        let bak = VerifiedStore::options().open_readonly(&dest).unwrap();
        assert_eq!(state(&bak), at_backup);
        assert_eq!(bak.last_seq(), seq);
    }
    // A backup is an ordinary store: open it as a writer and continue.
    let restored = open(&dest);
    assert_eq!(state(&restored), at_backup);
    restored.upsert(vec![rec("restored", 5)]).unwrap();
    assert!(restored.get(rid("after")).unwrap().is_none());
    drop(restored);
    assert!(open(&dest).get(rid("restored")).unwrap().is_some());

    // An existing empty directory is accepted.
    let empty = tmp.path().join("empty");
    fs::create_dir(&empty).unwrap();
    store.backup(&empty).unwrap();
    assert!(open(&empty).get(rid("after")).unwrap().is_some());
}

#[test]
fn backup_of_point_in_time_handle_restores_that_prefix() {
    let tmp = TempDir::new().unwrap();
    let src = tmp.path().join("src");
    let seen = build_history(&src);
    for (n, want) in [&seen[2], &seen[0], seen.last().unwrap()] {
        let ro = VerifiedStore::options().open_readonly_at(&src, *n).unwrap();
        let dest = tmp.path().join(format!("bak{n}"));
        assert_eq!(ro.backup(&dest).unwrap(), *n);
        drop(ro);
        let bak = VerifiedStore::options().open_readonly(&dest).unwrap();
        assert_eq!(&state(&bak), want, "backup at {n}");
        let wal = dest.join(wal_file_name(read_manifest(&dest).unwrap().gen_id));
        let full = src.join(wal_file_name(read_manifest(&src).unwrap().gen_id));
        assert!(fs::metadata(wal).unwrap().len() <= fs::metadata(full).unwrap().len());
    }
}

#[test]
fn backup_rejects_bad_sources_and_destinations() {
    let tmp = TempDir::new().unwrap();
    let mem = VerifiedStore::in_memory(Some(DIM), Metric::Dot).unwrap();
    assert!(mem.persist_dir().is_none() && mem.dim() == Some(DIM));
    assert!(matches!(
        mem.backup(tmp.path().join("a")),
        Err(UltrafineError::InvalidParameter(_))
    ));
    let no_wal = VerifiedStore::options()
        .name("n")
        .dim(DIM)
        .metric(Metric::Dot)
        .durability(Durability::Manual)
        .mmap(false)
        .open_or_create(tmp.path().join("nw"))
        .unwrap();
    no_wal.upsert(vec![rec("a", 1)]).unwrap();
    assert!(matches!(
        no_wal.backup(tmp.path().join("b")),
        Err(UltrafineError::InvalidParameter(_))
    ));

    let src = tmp.path().join("src");
    let store = open(&src);
    store.upsert(vec![rec("a", 1)]).unwrap();
    let full = tmp.path().join("full");
    fs::create_dir(&full).unwrap();
    fs::write(full.join("x"), b"x").unwrap();
    let err = store.backup(&full).unwrap_err();
    assert!(matches!(err, UltrafineError::InvalidParameter(ref m) if m.contains("not empty")));
    let err = store.backup(src.join("inner")).unwrap_err();
    assert!(matches!(err, UltrafineError::InvalidParameter(ref m) if m.contains("outside")));
    assert!(store.backup(&src).is_err());
    store.close().unwrap();
    assert!(matches!(
        store.backup(tmp.path().join("c")),
        Err(UltrafineError::StoreClosed { .. })
    ));

    // On-disk state that changed under a read-only handle is detected, not silently copied.
    let ro = VerifiedStore::options().open_readonly(&src).unwrap();
    let manifest = read_manifest(&src).unwrap();
    let wal = src.join(&manifest.wal_file);
    let wal_bytes = fs::read(&wal).unwrap();
    fs::write(&wal, &wal_bytes[..wal_bytes.len() - 1]).unwrap();
    assert!(matches!(
        ro.backup(tmp.path().join("d")),
        Err(UltrafineError::CorruptWal(_))
    ));
    fs::write(&wal, &wal_bytes).unwrap();
    let mut bumped = manifest.clone();
    bumped.gen_id += 1;
    bumped.wal_file = wal_file_name(bumped.gen_id);
    fs::write(
        src.join("manifest.json"),
        serde_json::to_vec(&bumped).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        ro.backup(tmp.path().join("e")),
        Err(UltrafineError::CorruptIndex(_))
    ));
}

/// A destination is refused before it is touched when it holds files, and while a handle that
/// has not written yet holds it; a `.lock` left behind does not count as content.
#[test]
fn a_refused_backup_destination_is_left_alone() {
    let tmp = TempDir::new().unwrap();
    let s = open(&tmp.path().join("src"));
    s.upsert(vec![rec("a", 1)]).unwrap();

    let other = tmp.path().join("other");
    fs::create_dir(&other).unwrap();
    fs::write(other.join("notes.txt"), b"mine").unwrap();
    assert!(matches!(
        s.backup(&other),
        Err(UltrafineError::InvalidParameter(m)) if m.contains("not empty")
    ));
    assert_eq!(fs::read_dir(&other).unwrap().count(), 1);

    let dest = tmp.path().join("dest");
    let held = VerifiedStore::options().create(&dest).unwrap();
    assert!(matches!(
        s.backup(&dest),
        Err(UltrafineError::StoreLocked { .. })
    ));
    drop(held);
    s.backup(&dest).unwrap();
    assert_eq!(state(&open(&dest)), state(&s));
}

/// Whoever comes first, a write acknowledged at the destination stays there.
#[test]
fn a_backup_racing_with_a_creator_keeps_its_writes() {
    let tmp = TempDir::new().unwrap();
    let s = open(&tmp.path().join("src"));
    s.upsert(vec![rec("a", 1)]).unwrap();
    for round in 0..100 {
        let dest = tmp.path().join(format!("dest{round}"));
        fs::create_dir(&dest).unwrap();
        let start = Barrier::new(2);
        let (backed_up, written) = std::thread::scope(|sc| {
            let creator = sc.spawn(|| {
                start.wait();
                let made = VerifiedStore::options()
                    .dim(DIM)
                    .metric(Metric::Dot)
                    .open_or_create(&dest)?;
                made.upsert(vec![rec("mine", 2)])
            });
            start.wait();
            (s.backup(&dest).is_ok(), creator.join().unwrap().is_ok())
        });
        assert!(backed_up || written, "round {round}: neither got the lock");
        let end = open(&dest);
        assert_eq!(
            end.get(rid("mine")).unwrap().is_some(),
            written,
            "round {round}"
        );
        assert_eq!(
            end.get(rid("a")).unwrap().is_some(),
            backed_up,
            "round {round}"
        );
    }
}
