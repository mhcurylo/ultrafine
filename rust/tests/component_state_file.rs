//! `store_state.bin`: every field round-trips, and every malformed byte is refused.

use ultrafine_vec::disk::state_file::{STATE_FILE, StoreState, decode, encode, read, write};
use ultrafine_vec::payload::PayloadSpan;
use ultrafine_vec::{FieldIndexType, Metric, UltrafineError};

fn sample(metric: Metric) -> StoreState {
    StoreState {
        name: "x".into(),
        metric,
        dim: Some(4),
        slot_to_id: vec![Some("a".into()), None, Some("ü".into())],
        slot_to_doc_id: vec![Some("d".into()), Some(String::new()), None],
        payload_spans: vec![Some(PayloadSpan { offset: 8, len: 3 }), None, None],
        doc_norms_q20: vec![1 << 20, 0, 7],
        tombstones: vec![false, true, false],
        indexed_fields: vec![("f".into(), FieldIndexType::Keyword)],
        expiries: vec![(2, 99)],
        sparse_nnz: 5,
    }
}

fn bytes(s: &StoreState) -> Vec<u8> {
    let mut out = Vec::new();
    encode(&s.as_ref(), &mut out).unwrap();
    out
}

/// Replace the trailing CRC so a mutated body reaches the field checks.
fn reseal(mut b: Vec<u8>) -> Vec<u8> {
    let n = b.len() - 4;
    let crc = crc32fast::hash(&b[..n]);
    b[n..].copy_from_slice(&crc.to_le_bytes());
    b
}

fn refused(b: &[u8], why: &str) {
    match decode(b) {
        Err(UltrafineError::CorruptIndex(m)) => assert!(m.contains(why), "{m} !~ {why}"),
        other => panic!("expected CorruptIndex({why}), got {other:?}"),
    }
}

#[test]
fn every_field_round_trips() {
    let kinds = [
        FieldIndexType::Keyword,
        FieldIndexType::Integer,
        FieldIndexType::Float,
        FieldIndexType::Bool,
        FieldIndexType::Datetime,
    ];
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let mut s = sample(metric);
        s.indexed_fields = kinds
            .iter()
            .enumerate()
            .map(|(i, &k)| (format!("f{i}"), k))
            .collect();
        assert_eq!(decode(&bytes(&s)).unwrap(), s);
    }
    let empty = StoreState {
        dim: None,
        slot_to_id: vec![],
        slot_to_doc_id: vec![],
        payload_spans: vec![],
        doc_norms_q20: vec![],
        tombstones: vec![],
        indexed_fields: vec![],
        expiries: vec![],
        sparse_nnz: 0,
        ..sample(Metric::Cosine)
    };
    assert_eq!(decode(&bytes(&empty)).unwrap(), empty);

    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &sample(Metric::L2).as_ref()).unwrap();
    assert_eq!(read(dir.path()).unwrap(), sample(Metric::L2));
    // Only the final file is left behind, no temp files.
    let names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, [STATE_FILE]);
}

#[test]
fn columns_of_different_lengths_are_not_written() {
    let mut s = sample(Metric::Cosine);
    s.tombstones.pop();
    assert!(encode(&s.as_ref(), &mut Vec::new()).is_err());
    let dir = tempfile::tempdir().unwrap();
    assert!(write(dir.path(), &s.as_ref()).is_err());
}

#[test]
fn malformed_bytes_are_refused() {
    let good = bytes(&sample(Metric::Cosine));
    // Header offsets: magic 0, version 4, name len 8, name 12, metric 13, dim 14, n_slots 22,
    // sparse_nnz 30, field count 38, field name len 42, field name 46, field kind 47, id lens 48.
    let set = |at: usize, v: &[u8]| {
        let mut b = good.clone();
        b[at..at + v.len()].copy_from_slice(v);
        reseal(b)
    };
    refused(&[1, 2], "truncated");
    refused(&good[..good.len() - 1], "checksum");
    let mut flipped = good.clone();
    flipped[20] ^= 1;
    refused(&flipped, "checksum");
    refused(&set(0, b"NOPE"), "bad magic");
    refused(&set(4, &9u32.to_le_bytes()), "unsupported version 9");
    refused(&set(13, &[7]), "unknown metric 7");
    refused(&set(47, &[9]), "unknown field index type 9");
    refused(&set(22, &u64::MAX.to_le_bytes()), "exceeds the file");
    refused(&set(22, &1000u64.to_le_bytes()), "exceeds the file");
    refused(&set(8, &1000u32.to_le_bytes()), "truncated");
    refused(&set(12, &[0xFF]), "not UTF-8");
    // The tombstone column sits right before the expiry count (8) + one expiry (12) + CRC (4).
    let tomb = good.len() - 4 - 12 - 8 - 3;
    refused(&set(tomb, &[2]), "tombstone byte 2");
    refused(
        &set(good.len() - 4 - 12 - 8, &u64::MAX.to_le_bytes()),
        "exceeds the file",
    );
    let mut trailing = good.clone();
    trailing.splice(good.len() - 4..good.len() - 4, [0u8; 3]);
    refused(&reseal(trailing), "3 trailing bytes");
    let mut dim = sample(Metric::Cosine);
    dim.dim = None;
    assert_eq!(decode(&bytes(&dim)).unwrap().dim, None);
}
