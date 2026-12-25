//! `save`, `snapshot` and `backup` against destinations and sources the filesystem refuses:
//! each failure is a typed error and leaves the open store usable.

use crate::ids;
use ids::rid;

use std::fs;
use std::path::{Path, PathBuf};

use tempfile::TempDir;
use ultrafine_vec::disk::manifest::{read_manifest, wal_file_name, write_manifest_atomic};
use ultrafine_vec::{Metric, UltrafineError, UpsertRecord, VerifiedStore, payload};

const DIM: usize = 4;

fn rec(id: &str, x: f32) -> UpsertRecord {
    UpsertRecord::new(vec![x, 1.0, 0.0, 0.0])
        .with_id(rid(id))
        .with_payload(payload!({"id": id}))
}

fn open(dir: &Path) -> VerifiedStore {
    VerifiedStore::options()
        .name("s")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(dir)
        .unwrap()
}

/// A checkpointed store at `<tmp>/src` and a regular file at `<tmp>/file`.
fn fixture() -> (TempDir, PathBuf, PathBuf, VerifiedStore) {
    let tmp = TempDir::new().unwrap();
    let src = tmp.path().join("src");
    let file = tmp.path().join("file");
    fs::write(&file, b"x").unwrap();
    let s = open(&src);
    s.upsert(vec![rec("a", 0.0), rec("b", 1.0)]).unwrap();
    s.checkpoint().unwrap();
    (tmp, src, file, s)
}

fn is_io<T>(r: ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::Io(_)))
}

fn assert_usable(s: &VerifiedStore) {
    assert_eq!(s.len(), 2);
    assert!(s.get(rid("a")).unwrap().is_some());
}

#[test]
fn save_and_snapshot_refuse_a_destination_the_filesystem_rejects() {
    let (tmp, _src, file, s) = fixture();
    // A parent that is a file, and a destination that is a file.
    assert!(is_io(s.save(file.join("dst"))));
    assert!(is_io(s.save(&file)));
    assert!(is_io(s.snapshot(file.join("dst"))));
    assert!(is_io(s.snapshot(&file)));
    assert!(is_io(s.backup(file.join("dst"))));
    assert!(is_io(s.backup(&file)));

    // A destination another writer holds.
    let held = tmp.path().join("held");
    let other = open(&held);
    assert!(matches!(
        s.save(&held),
        Err(UltrafineError::StoreLocked { .. })
    ));
    assert!(matches!(
        s.snapshot(&held),
        Err(UltrafineError::StoreLocked { .. })
    ));
    drop(other);
    assert_usable(&s);
}

#[test]
fn snapshot_refuses_a_destination_with_an_unreadable_manifest() {
    let (tmp, _src, _file, s) = fixture();
    let dst = tmp.path().join("dst");
    s.snapshot(&dst).unwrap();
    fs::write(dst.join("manifest.json"), b"{ not json").unwrap();
    assert!(matches!(
        s.snapshot(&dst),
        Err(UltrafineError::CorruptIndex(_))
    ));
    assert_usable(&s);
}

#[test]
fn backup_reports_a_damaged_source_directory() {
    // Manifest unreadable.
    let (tmp, src, _file, s) = fixture();
    let good = fs::read(src.join("manifest.json")).unwrap();
    fs::write(src.join("manifest.json"), b"{ not json").unwrap();
    assert!(matches!(
        s.backup(tmp.path().join("b1")),
        Err(UltrafineError::CorruptIndex(_))
    ));
    fs::write(src.join("manifest.json"), &good).unwrap();

    // Manifest names another generation than the open one.
    let mut m = read_manifest(&src).unwrap();
    m.gen_id += 1;
    m.main_gen = m.gen_id;
    m.wal_file = wal_file_name(m.gen_id);
    write_manifest_atomic(&src, &m).unwrap();
    let err = s.backup(tmp.path().join("b2")).unwrap_err();
    assert!(matches!(err, UltrafineError::CorruptIndex(msg) if msg.contains("open generation")));
    fs::write(src.join("manifest.json"), &good).unwrap();

    let m = read_manifest(&src).unwrap();
    s.upsert(vec![rec("c", 2.0)]).unwrap();
    let wal = src.join(&m.wal_file);
    let full = fs::read(&wal).unwrap();

    // WAL file gone.
    fs::remove_file(&wal).unwrap();
    assert!(is_io(s.backup(tmp.path().join("b4"))));
    fs::write(&wal, &full).unwrap();

    // Generation directory gone.
    let gen_dir = src.join(format!("gen_{:06}", m.main_gen));
    let moved = tmp.path().join("moved_gen");
    fs::rename(&gen_dir, &moved).unwrap();
    assert!(is_io(s.backup(tmp.path().join("b5"))));
    fs::rename(&moved, &gen_dir).unwrap();

    // Repaired: the same call now succeeds.
    s.backup(tmp.path().join("b6")).unwrap();
    assert_eq!(s.len(), 3);
}

/// A read-only handle copies exactly the WAL prefix it replayed; a WAL cut shorter afterwards
/// is `CorruptWal`.
#[test]
fn backup_from_a_read_only_handle_detects_a_truncated_wal() {
    let (tmp, src, _file, s) = fixture();
    s.upsert(vec![rec("c", 2.0)]).unwrap();
    s.close().unwrap();
    drop(s);
    let ro = VerifiedStore::options()
        .mmap(false)
        .open_readonly(&src)
        .unwrap();
    assert_eq!(ro.len(), 3);
    let wal = src.join(read_manifest(&src).unwrap().wal_file);
    let full = fs::read(&wal).unwrap();
    fs::write(&wal, &full[..full.len() - 8]).unwrap();
    let r = ro.backup(tmp.path().join("short"));
    assert!(matches!(r, Err(UltrafineError::CorruptWal(_))), "{r:?}");
    fs::write(&wal, &full).unwrap();
    ro.backup(tmp.path().join("whole")).unwrap();
}

/// Directories made for a store are synced through their parents; a parent this process may write
/// but not read is skipped, and a relative path starts at the working directory. Any other sync
/// failure is an error.
#[cfg(unix)]
#[test]
fn new_directories_below_an_unreadable_parent_and_the_working_directory() {
    use std::os::unix::fs::PermissionsExt;
    use ultrafine_vec::disk::durable::{IoStep, inject_sync_failure, trace_io_steps};
    use ultrafine_vec::disk::manifest::create_dir_synced;

    trace_io_steps();
    let tmp = TempDir::new().unwrap();
    let parent = tmp.path().join("p");
    fs::create_dir(&parent).unwrap();
    fs::set_permissions(&parent, fs::Permissions::from_mode(0o300)).unwrap();
    let made = create_dir_synced(&parent.join("a/b"));
    fs::set_permissions(&parent, fs::Permissions::from_mode(0o700)).unwrap();
    made.unwrap();
    assert!(parent.join("a/b").is_dir());
    assert_eq!(
        trace_io_steps().last(),
        Some(&IoStep::SyncDir(parent.join("a")))
    );

    // A name free in the working directory, removed when `free` drops.
    let free = tempfile::Builder::new().tempdir_in(".").unwrap();
    let name = PathBuf::from(free.path().file_name().unwrap());
    fs::remove_dir(&name).unwrap();
    create_dir_synced(&name).unwrap();
    assert!(name.is_dir());
    assert_eq!(trace_io_steps(), [IoStep::SyncDir(PathBuf::from("."))]);

    inject_sync_failure(Some(0));
    assert!(is_io(create_dir_synced(&tmp.path().join("c"))));
}

/// A checksum file that exists and cannot be read is an `Io` error, not corruption.
#[test]
fn an_unreadable_checksum_file_is_an_io_error() {
    let (_tmp, src, _file, s) = fixture();
    s.close().unwrap();
    drop(s);
    let m = read_manifest(&src).unwrap();
    let sums = src.join(format!("gen_{:06}/checksums.bin", m.main_gen));
    fs::remove_file(&sums).unwrap();
    fs::create_dir(&sums).unwrap();
    assert!(is_io(VerifiedStore::options().mmap(false).load(&src)));
}

/// Files whose names are not UTF-8 are not the store's: opening leaves them alone.
#[cfg(target_os = "linux")]
#[test]
fn a_file_name_that_is_not_utf8_is_left_alone() {
    use std::os::unix::ffi::OsStrExt;
    let (_tmp, src, _file, s) = fixture();
    let odd = src.join(std::ffi::OsStr::from_bytes(b"gen_\xff"));
    fs::write(&odd, b"x").unwrap();
    s.close().unwrap();
    drop(s);
    assert_usable(&open(&src));
    assert!(odd.exists());
}

/// A backup onto another file system copies the files it cannot link.
#[cfg(target_os = "linux")]
#[test]
fn a_backup_to_another_file_system_copies() {
    use std::os::unix::fs::MetadataExt;
    let (_tmp, src, _file, s) = fixture();
    let other = tempfile::Builder::new().tempdir_in("/dev/shm").unwrap();
    let dev = |p: &Path| fs::metadata(p).unwrap().dev();
    assert_ne!(
        dev(other.path()),
        dev(&src),
        "the store is on /dev/shm: set TMPDIR to another file system"
    );
    let dst = other.path().join("b");
    s.backup(&dst).unwrap();
    let copy = open(&dst);
    assert_usable(&copy);
    assert_eq!(copy.state_hash(None).unwrap(), s.state_hash(None).unwrap());
}
