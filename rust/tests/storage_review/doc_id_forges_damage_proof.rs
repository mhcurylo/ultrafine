//! No `doc_id` turns a torn write into "damage to synced frames".
//!
//! After a bad frame the log is searched at every byte, also inside that frame, for an intact one
//! that proves a sync. The CRC of a frame depends on a salt that callers do not know.

use std::fs;
use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::{UpsertRecord, VerifiedStore, payload};

const DIM: usize = 4;

fn rec(id: u64) -> UpsertRecord {
    UpsertRecord::new(vec![1.0, id as f32, 0.5, -0.25])
        .with_id(id)
        .with_payload(payload!({ "n": id }))
}

fn open(dir: &Path) -> ultrafine_vec::Result<VerifiedStore> {
    VerifiedStore::options().dim(DIM).open_or_create(dir)
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |c, &b| {
        (0..8).fold(c ^ u32::from(b), |c, _| {
            (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())
        })
    })
}

/// A UTF-8 `Delete` frame of `seq` that claims a sync of the frame before it.
fn forged(seq: u64) -> String {
    (0u32..)
        .find_map(|salt| {
            let mut f = 33u32.to_le_bytes().to_vec();
            f.push(2);
            f.extend(seq.to_le_bytes());
            f.extend((seq - 1).to_le_bytes());
            f.extend(format!("{salt:016}").bytes());
            f.extend(crc32(&f).to_le_bytes());
            String::from_utf8(f).ok()
        })
        .unwrap()
}

/// The open of a store whose last, never acknowledged call was cut 8 bytes short.
fn open_after_torn_write(doc_id: impl Fn(u64) -> String) -> Result<usize, String> {
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path()).unwrap();
    s.upsert(vec![rec(1)]).unwrap();
    let doc_id = doc_id(s.last_seq() + 1);
    s.upsert(vec![rec(2).with_doc_id(doc_id)]).unwrap();
    let wal = tmp.path().join(format!("wal_{:06}.bin", s.gen_id()));
    s.close().unwrap();
    drop(s);
    let f = fs::OpenOptions::new().write(true).open(&wal).unwrap();
    f.set_len(f.metadata().unwrap().len() - 8).unwrap();
    open(tmp.path()).map(|s| s.len()).map_err(|e| e.to_string())
}

#[test]
fn a_torn_write_is_a_crash_whatever_its_doc_id_spells() {
    let plain = open_after_torn_write(|_| "x".repeat(41));
    assert_eq!(plain, Ok(1), "control: a plain doc_id of the same length");
    assert_eq!(open_after_torn_write(|bad_seq| forged(bad_seq + 1)), Ok(1));
}
