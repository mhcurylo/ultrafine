//! `segment.bin`: every field round-trips, and every malformed byte is refused.

use ultrafine_vec::disk::segment::{SEGMENT_FILE, Segment, decode, encode, read, write};
use ultrafine_vec::payload::PayloadSpan;
use ultrafine_vec::{FieldIndexType, RecordId, UltrafineError, Uuid};

fn span(offset: u64, len: u32) -> PayloadSpan {
    PayloadSpan { offset, len }
}

/// Slots 62..65: 62 live, 63 deleted, 64 live; slots 3 and 9 patched, slot 5 deleted earlier.
fn sample() -> Segment {
    Segment {
        from: 62,
        dim: Some(4),
        sparse_nnz: 5,
        indexed_fields: vec![("f".into(), FieldIndexType::Keyword)],
        ids: vec![Uuid::from_u128(u128::MAX).into(), 0.into(), u64::MAX.into()],
        doc_ids: vec![Some("dü".into()), None, Some(String::new())],
        payload_spans: vec![Some(span(8, 3)), None, Some(span(19, 0))],
        doc_norms_q20: vec![1 << 20, 0, (1 << 40) - 1],
        patches: vec![(3, span(27, 9)), (9, span(44, 1))],
        expiries: vec![(9, 1), (64, u64::MAX)],
        tombstone_words: vec![1 << 63 | 1 << 5, 0],
    }
}

fn bytes(s: &Segment) -> Vec<u8> {
    let mut out = Vec::new();
    encode(s, &mut out).unwrap();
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
    let mut s = sample();
    s.indexed_fields = [
        FieldIndexType::Keyword,
        FieldIndexType::Integer,
        FieldIndexType::Float,
        FieldIndexType::Bool,
        FieldIndexType::Datetime,
    ]
    .iter()
    .enumerate()
    .map(|(i, &k)| (format!("f{i}"), k))
    .collect();
    assert_eq!(decode(&bytes(&s)).unwrap(), s);
    assert_eq!(s.end(), 65);

    let empty = Segment::default();
    assert_eq!(decode(&bytes(&empty)).unwrap(), empty);

    // The id a deleted row had is not written.
    let mut dead = sample();
    dead.ids[1] = 7.into();
    let back = decode(&bytes(&dead)).unwrap();
    assert_eq!(back.ids[1], RecordId::from(0));
    assert_eq!(back, sample());

    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &s).unwrap();
    write(dir.path(), &sample()).unwrap();
    assert_eq!(read(dir.path()).unwrap(), sample());
    let names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, [SEGMENT_FILE]);
}

#[test]
fn columns_of_different_lengths_are_not_written() {
    let edits: [fn(&mut Segment); 4] = [
        |s| s.doc_ids.truncate(2),
        |s| s.payload_spans.truncate(2),
        |s| s.doc_norms_q20.truncate(2),
        |s| s.tombstone_words.truncate(1),
    ];
    for edit in edits {
        let mut s = sample();
        edit(&mut s);
        assert!(encode(&s, &mut Vec::new()).is_err());
        let dir = tempfile::tempdir().unwrap();
        assert!(write(dir.path(), &s).is_err());
    }
}

#[test]
fn malformed_bytes_are_refused() {
    let good = bytes(&sample());
    // Header offsets: magic 0, version 4, from 8, n 16, dim 24, sparse_nnz 32, field count 40,
    // field name len 44, field name 48, field kind 49, ids 50.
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
    refused(&set(8, &u64::MAX.to_le_bytes()), "slot range overflows");
    refused(&set(16, &u64::MAX.to_le_bytes()), "exceeds the file");
    refused(&set(16, &1000u64.to_le_bytes()), "exceeds the file");
    refused(&set(44, &1000u32.to_le_bytes()), "truncated");
    refused(&set(48, &[0xFF]), "not UTF-8");
    refused(&set(49, &[9]), "unknown field index type 9");
    // From the end: CRC (4), bitmap (2 × 8), expiries (2 × 12), their count (8).
    let expiry_count = good.len() - 4 - 16 - 24 - 8;
    refused(
        &set(expiry_count, &u64::MAX.to_le_bytes()),
        "exceeds the file",
    );
    let mut trailing = good.clone();
    trailing.splice(good.len() - 4..good.len() - 4, [0u8; 3]);
    refused(&reseal(trailing), "3 trailing bytes");
}

#[test]
fn inconsistent_segments_are_refused() {
    type Edit = fn(&mut Segment);
    let cases: [(&str, Edit); 10] = [
        ("not below 2^40", |s| s.doc_norms_q20[0] = 1 << 40),
        ("slot 62", |s| s.payload_spans[0] = None),
        ("slot 63", |s| s.payload_spans[1] = Some(span(8, 3))),
        ("slot 63", |s| s.doc_ids[1] = Some("d".into())),
        ("slot 64", |s| s.tombstone_words[1] = 1),
        ("patch slots", |s| s.patches.reverse()),
        ("patch slots", |s| s.patches[1].0 = 62),
        ("expiry", |s| s.expiries[0].0 = 5),
        ("expiry", |s| s.expiries[1].0 = 65),
        ("past its last slot", |s| s.tombstone_words[1] = 2),
    ];
    for (why, edit) in cases {
        let mut s = sample();
        edit(&mut s);
        refused(&bytes(&s), why);
    }
}
