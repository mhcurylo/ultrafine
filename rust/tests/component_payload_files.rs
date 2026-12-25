//! A disk payload store over several files (Main plus delta chunks): spans that name a file
//! the store does not hold, or a frame the new file lacks, are refused; in-memory stores
//! refuse the file operations.

use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::payload::{FileSpan, PayloadFile, PayloadSpan, PayloadStore};
use ultrafine_vec::{UltrafineError, payload};

/// Write `n` values into a payload file at `path`; returns the frame of each.
fn file_of(path: &Path, n: usize, tag: &str) -> (PayloadFile, Vec<PayloadSpan>) {
    let mut mem = PayloadStore::new_memory();
    for i in 0..n {
        mem.push(payload!({ "tag": tag, "i": i }));
    }
    let write: Vec<Option<usize>> = (0..n).map(Some).collect();
    let spans = mem.write_generation(&write, path, |_| 0.into()).unwrap();
    let spans: Vec<PayloadSpan> = spans.into_iter().map(Option::unwrap).collect();
    (PayloadFile::open(path).unwrap(), spans)
}

fn corrupt<T>(r: ultrafine_vec::Result<T>) -> bool {
    matches!(r, Err(UltrafineError::CorruptIndex(_)))
}

#[test]
fn in_memory_store_refuses_file_operations() {
    let tmp = TempDir::new().unwrap();
    let (file, spans) = file_of(&tmp.path().join("a.bin"), 2, "a");
    let mut mem = PayloadStore::new_memory();
    mem.push(payload!({}));
    assert!(mem.dirty_slots().is_empty());
    assert!(matches!(
        mem.install_file(file.clone(), &[(0, spans[0])], &[]),
        Err(UltrafineError::InvalidParameter(_))
    ));
    assert!(matches!(
        mem.rebase_files(file, &[Some(spans[0])], &[]),
        Err(UltrafineError::InvalidParameter(_))
    ));
}

#[test]
fn spans_must_name_a_held_file_and_frame() {
    let tmp = TempDir::new().unwrap();
    let a = tmp.path().join("a.bin");
    let b = tmp.path().join("b.bin");
    let (_, sa) = file_of(&a, 3, "a");
    let (fb, sb) = file_of(&b, 3, "b");

    // A span naming a file past the table.
    let bad = vec![Some(FileSpan::new(0, sa[0])), Some(FileSpan::new(5, sa[1]))];
    assert!(corrupt(PayloadStore::open_disk_files(&[&a], bad)));

    // Slots 0..3 in file 0; install file 1 for slot 1 only and unmap file 0: slot 0 then
    // names an unmapped file and reads fail instead of returning another value.
    let spans = sa.iter().map(|&s| Some(FileSpan::new(0, s))).collect();
    let mut store = PayloadStore::open_disk_files(&[&a], spans).unwrap();
    store.set(1, payload!({ "tag": "dirty" }));
    assert_eq!(store.dirty_slots(), vec![1]);
    let idx = store.install_file(fb.clone(), &[(1, sb[1])], &[0]).unwrap();
    assert_eq!(idx, 1);
    assert!(store.dirty_slots().is_empty());
    assert_eq!(
        store.read_value(1).unwrap(),
        payload!({ "tag": "b", "i": 1 })
    );
    assert!(corrupt(store.read_value(0)));

    // Rebasing a file that slots still live in needs a frame for each of them.
    let spans = sa.iter().map(|&s| Some(FileSpan::new(0, s))).collect();
    let mut store = PayloadStore::open_disk_files(&[&a], spans).unwrap();
    let partial = vec![Some(sb[0]), None, Some(sb[2])];
    assert!(corrupt(store.rebase_files(fb.clone(), &partial, &[0])));
    let full: Vec<Option<PayloadSpan>> = sb.iter().copied().map(Some).collect();
    let mut store = PayloadStore::open_disk_files(
        &[&a],
        sa.iter().map(|&s| Some(FileSpan::new(0, s))).collect(),
    )
    .unwrap();
    assert_eq!(store.rebase_files(fb, &full, &[0, 7]).unwrap(), 1);
    for i in 0..3 {
        assert_eq!(
            store.read_value(i).unwrap(),
            payload!({ "tag": "b", "i": i })
        );
    }
}

/// Slots without a payload read as `{}` and are written as `{}`, from memory and from files. File
/// numbers a store does not hold are ignored by `install_file`.
#[test]
fn slots_without_a_payload_are_empty_objects() {
    let tmp = TempDir::new().unwrap();
    let a = tmp.path().join("a.bin");
    let (_, sa) = file_of(&a, 3, "a");
    let mem = PayloadStore::from_memory_values(vec![Some(payload!({"i": 0})), None, None]);
    let mut disk =
        PayloadStore::open_disk_files(&[&a], vec![Some(FileSpan::new(0, sa[0]))]).unwrap();
    disk.push(payload!({"i": 1}));
    disk.clear_slot(1);
    for (what, store) in [("memory", mem), ("disk", disk)] {
        assert!(store.with_value(1, |p| p.is_empty()).unwrap(), "{what}");
        let out = tmp.path().join(what);
        let spans = store
            .write_generation(&[Some(1), None, Some(0)], &out, |_| 0.into())
            .unwrap();
        assert!(spans[1].is_none());
        let mut re = PayloadStore::open_disk(&out, spans).unwrap();
        assert_eq!(re.read_value(0).unwrap(), payload!({}), "{what}");
        assert_eq!(re.read_value(2).unwrap()["i"], 0, "{what}");
        let (file, sb) = file_of(&tmp.path().join("b.bin"), 1, "b");
        assert_eq!(re.install_file(file, &[(0, sb[0])], &[9]).unwrap(), 1);
        assert_eq!(re.read_value(0).unwrap()["tag"], "b", "{what}");
        assert_eq!(re.read_value(2).unwrap()["i"], 0, "{what}");
    }
}
