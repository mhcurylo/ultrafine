//! `segment.bin`: the per-slot state of one checkpointed segment as flat little-endian columns.
//!
//! A store is its Main segment (`gen_NNNNNN/`, `from = 0`, no patches) followed by delta
//! segments (`delta_NNNNNN/`). A segment holds the rows of slots `from..from + n`, the payloads
//! of older live slots replaced since the segments before it, and the deletion bitmap of every
//! slot up to its end when it was written. Only the last segment's bitmap is authoritative.
//!
//! ```text
//! "UFG1" | version u32
//! from u64 | n u64 | dim u64 (u64::MAX = none) | sparse_nnz u64
//! indexed_fields: u32 count, then (str, kind u8) each
//! ids: n × 16 bytes (0 on a deleted row)
//! doc_ids: n × u32 byte length (u32::MAX = none), then the UTF-8 bytes
//! payload_spans: n × offset u64 (u64::MAX = none), n × len u32
//! doc_norms_q20: n × u64
//! patches: u64 count, then (slot u32, offset u64, len u32) each, slots ascending and below `from`
//! expiries: u64 count, then (slot u32, expires_at_ms u64) each, for rows and patched slots
//! tombstones: ceil((from + n) / 64) × u64 words, bit s of word s / 64
//! crc32 of everything before it: u32
//! ```
//!
//! `str` is a u32 byte length and UTF-8 bytes. Spans point into the segment's own
//! `payloads.bin`. A row or patched slot without an expiry entry has none.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::disk::checksum::{BlockCrcWriter, CrcWriter, FileChecksums};
use crate::error::{Result, UltrafineError};
use crate::filter::index::FieldIndexType;
use crate::payload::PayloadSpan;
use crate::quant::NORM_Q20_LIMIT;
use crate::record_id::RecordId;

/// File name inside a segment directory.
pub const SEGMENT_FILE: &str = "segment.bin";
const MAGIC: &[u8; 4] = b"UFG1";
const VERSION: u32 = 1;
const NONE_STR: u32 = u32::MAX;
const NONE_U64: u64 = u64::MAX;

/// One segment's state. The row columns have one entry per slot of `from..from + ids.len()`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Segment {
    pub from: u64,
    pub dim: Option<usize>,
    /// Terms in `sparse.bin` (no file when 0).
    pub sparse_nnz: u64,
    pub indexed_fields: Vec<(String, FieldIndexType)>,
    /// Written as 0 on a deleted row.
    pub ids: Vec<RecordId>,
    pub doc_ids: Vec<Option<String>>,
    pub payload_spans: Vec<Option<PayloadSpan>>,
    pub doc_norms_q20: Vec<u64>,
    pub patches: Vec<(u32, PayloadSpan)>,
    /// `(slot, expires_at_ms)` for live rows and patched slots.
    pub expiries: Vec<(u32, u64)>,
    /// One bit per slot `0..from + n`.
    pub tombstone_words: Vec<u64>,
}

impl Segment {
    /// The slot after the last row.
    #[must_use]
    pub fn end(&self) -> u64 {
        self.from + self.ids.len() as u64
    }

    /// Whether `slot` (below [`Self::end`]) is deleted.
    #[must_use]
    pub fn is_deleted(&self, slot: u64) -> bool {
        (self.tombstone_words[(slot / 64) as usize] >> (slot % 64)) & 1 == 1
    }

    /// What the store relies on beyond the encoding.
    fn check(&self) -> Result<()> {
        if let Some(q) = self.doc_norms_q20.iter().find(|&&q| q >= NORM_Q20_LIMIT) {
            return Err(corrupt(format!("norm_q20 {q} is not below 2^40")));
        }
        for (i, id) in self.ids.iter().enumerate() {
            let slot = self.from + i as u64;
            let (doc, span) = (&self.doc_ids[i], &self.payload_spans[i]);
            let ok = if self.is_deleted(slot) {
                *id == RecordId::from(0) && doc.is_none() && span.is_none()
            } else {
                span.is_some()
            };
            if !ok {
                return Err(corrupt(format!(
                    "slot {slot}: id, doc id or payload disagrees with its tombstone"
                )));
            }
        }
        if self.patches.windows(2).any(|w| w[0].0 >= w[1].0)
            || self
                .patches
                .last()
                .is_some_and(|&(s, _)| u64::from(s) >= self.from)
        {
            return Err(corrupt("patch slots not ascending below the segment"));
        }
        if self
            .expiries
            .iter()
            .any(|&(s, _)| u64::from(s) >= self.end() || self.is_deleted(u64::from(s)))
        {
            return Err(corrupt("an expiry names a deleted or missing slot"));
        }
        Ok(())
    }
}

fn field_code(k: FieldIndexType) -> u8 {
    match k {
        FieldIndexType::Keyword => 0,
        FieldIndexType::Integer => 1,
        FieldIndexType::Float => 2,
        FieldIndexType::Bool => 3,
        FieldIndexType::Datetime => 4,
    }
}

fn str_len(s: &str) -> std::io::Result<u32> {
    u32::try_from(s.len())
        .ok()
        .filter(|&n| n != NONE_STR)
        .ok_or_else(|| std::io::Error::other("string too long for segment.bin"))
}

/// Encode `s` into `w` (buffered by the caller). Ids of deleted rows are written as 0.
pub fn encode(s: &Segment, w: impl Write) -> std::io::Result<()> {
    let n = s.ids.len();
    let cols = [
        s.doc_ids.len(),
        s.payload_spans.len(),
        s.doc_norms_q20.len(),
    ];
    if cols.iter().any(|&c| c != n) || s.tombstone_words.len() as u64 != s.end().div_ceil(64) {
        return Err(std::io::Error::other("segment columns differ in length"));
    }
    let mut w = CrcWriter::new(w);
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&s.from.to_le_bytes())?;
    w.write_all(&(n as u64).to_le_bytes())?;
    w.write_all(&s.dim.map_or(NONE_U64, |d| d as u64).to_le_bytes())?;
    w.write_all(&s.sparse_nnz.to_le_bytes())?;
    w.write_all(&(s.indexed_fields.len() as u32).to_le_bytes())?;
    for (field, kind) in &s.indexed_fields {
        w.write_all(&str_len(field)?.to_le_bytes())?;
        w.write_all(field.as_bytes())?;
        w.write_all(&[field_code(*kind)])?;
    }
    for (slot, id) in (s.from..).zip(&s.ids) {
        let id = if s.is_deleted(slot) {
            RecordId::from(0)
        } else {
            *id
        };
        w.write_all(&id.to_le_bytes())?;
    }
    for d in &s.doc_ids {
        let len = d.as_deref().map_or(Ok(NONE_STR), str_len)?;
        w.write_all(&len.to_le_bytes())?;
    }
    for d in s.doc_ids.iter().flatten() {
        w.write_all(d.as_bytes())?;
    }
    for sp in &s.payload_spans {
        w.write_all(&sp.map_or(NONE_U64, |sp| sp.offset).to_le_bytes())?;
    }
    for sp in &s.payload_spans {
        w.write_all(&sp.map_or(0, |sp| sp.len).to_le_bytes())?;
    }
    for q in &s.doc_norms_q20 {
        w.write_all(&q.to_le_bytes())?;
    }
    w.write_all(&(s.patches.len() as u64).to_le_bytes())?;
    for (slot, sp) in &s.patches {
        w.write_all(&slot.to_le_bytes())?;
        w.write_all(&sp.offset.to_le_bytes())?;
        w.write_all(&sp.len.to_le_bytes())?;
    }
    w.write_all(&(s.expiries.len() as u64).to_le_bytes())?;
    for &(slot, at) in &s.expiries {
        w.write_all(&slot.to_le_bytes())?;
        w.write_all(&at.to_le_bytes())?;
    }
    for word in &s.tombstone_words {
        w.write_all(&word.to_le_bytes())?;
    }
    w.finish().map(drop)
}

/// Encode `s` into `dir/segment.bin`, fsync it, and return its block checksums. No reader sees
/// `dir` before a manifest names it, so the file is written in place; the caller syncs the
/// directory.
pub(crate) fn write_hashed(dir: &Path, s: &Segment) -> Result<FileChecksums> {
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(dir.join(SEGMENT_FILE))?;
    let mut w = BufWriter::with_capacity(1 << 20, BlockCrcWriter::new(file, SEGMENT_FILE));
    encode(s, &mut w)?;
    let (file, crcs) = w.into_inner().map_err(|e| e.into_error())?.finish();
    crate::disk::durable::sync_all(&file)?;
    Ok(crcs)
}

/// Encode `s` into `dir/segment.bin` and fsync it. No reader sees `dir` before a manifest names
/// it, so the file is written in place; the caller syncs the directory.
#[cfg(any(test, feature = "__internals"))]
pub fn write(dir: &Path, s: &Segment) -> Result<()> {
    write_hashed(dir, s).map(drop)
}

fn corrupt(why: impl std::fmt::Display) -> UltrafineError {
    UltrafineError::CorruptIndex(format!("corrupt {SEGMENT_FILE}: {why}"))
}

struct Reader<'a> {
    b: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.b.len() {
            return Err(corrupt("truncated"));
        }
        let (head, rest) = self.b.split_at(n);
        self.b = rest;
        Ok(head)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
    /// A count of `width`-byte items that must fit in the remaining bytes.
    fn count(&mut self, n: u64, width: usize) -> Result<usize> {
        usize::try_from(n)
            .ok()
            .filter(|&n| n.checked_mul(width).is_some_and(|b| b <= self.b.len()))
            .ok_or_else(|| corrupt(format!("count {n} exceeds the file")))
    }
    fn utf8(&mut self, len: u32) -> Result<String> {
        std::str::from_utf8(self.take(len as usize)?)
            .map(str::to_owned)
            .map_err(|_| corrupt("string is not UTF-8"))
    }
    fn u32s(&mut self, n: usize) -> Result<impl Iterator<Item = u32> + use<'a>> {
        let b = self.take(n * 4)?;
        Ok(b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)))
    }
    fn u64s(&mut self, n: usize) -> Result<impl Iterator<Item = u64> + use<'a>> {
        let b = self.take(n * 8)?;
        Ok(b.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)))
    }
}

/// Decode a segment's bytes, checking the CRC, the format and its internal consistency.
pub fn decode(bytes: &[u8]) -> Result<Segment> {
    let Some((body, crc)) = bytes.split_last_chunk::<4>() else {
        return Err(corrupt("truncated"));
    };
    if crc32fast::hash(body) != u32::from_le_bytes(*crc) {
        return Err(corrupt("checksum mismatch"));
    }
    let mut r = Reader { b: body };
    if r.take(4)? != MAGIC {
        return Err(corrupt("bad magic"));
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(corrupt(format!("unsupported version {version}")));
    }
    let from = r.u64()?;
    let n = r.u64()?;
    let dim = match r.u64()? {
        NONE_U64 => None,
        d => Some(usize::try_from(d).map_err(|_| corrupt("dim out of range"))?),
    };
    let sparse_nnz = r.u64()?;
    let mut indexed_fields = Vec::new();
    for _ in 0..r.u32()? {
        let len = r.u32()?;
        let field = r.utf8(len)?;
        let kind = match r.u8()? {
            0 => FieldIndexType::Keyword,
            1 => FieldIndexType::Integer,
            2 => FieldIndexType::Float,
            3 => FieldIndexType::Bool,
            4 => FieldIndexType::Datetime,
            k => return Err(corrupt(format!("unknown field index type {k}"))),
        };
        indexed_fields.push((field, kind));
    }
    // Every row costs at least 16 + 4 + 8 + 4 + 8 bytes.
    let n = r.count(n, 40)?;
    let end = from
        .checked_add(n as u64)
        .ok_or_else(|| corrupt("slot range overflows"))?;
    let ids = r
        .take(n * 16)?
        .as_chunks::<16>()
        .0
        .iter()
        .map(|b| RecordId::from_le_bytes(*b))
        .collect();
    let doc_lens = r.u32s(n)?;
    let doc_ids = doc_lens
        .map(|len| (len != NONE_STR).then(|| r.utf8(len)).transpose())
        .collect::<Result<_>>()?;
    let offsets = r.u64s(n)?;
    let payload_spans = offsets
        .zip(r.u32s(n)?)
        .map(|(offset, len)| (offset != NONE_U64).then_some(PayloadSpan { offset, len }))
        .collect();
    let doc_norms_q20 = r.u64s(n)?.collect();
    let n_patch = r.u64()?;
    let patches = (0..r.count(n_patch, 16)?)
        .map(|_| {
            let (slot, offset, len) = (r.u32()?, r.u64()?, r.u32()?);
            Ok((slot, PayloadSpan { offset, len }))
        })
        .collect::<Result<_>>()?;
    let n_exp = r.u64()?;
    let expiries = (0..r.count(n_exp, 12)?)
        .map(|_| Ok((r.u32()?, r.u64()?)))
        .collect::<Result<_>>()?;
    let n_words = r.count(end.div_ceil(64), 8)?;
    let tombstone_words: Vec<u64> = r.u64s(n_words)?.collect();
    if !end.is_multiple_of(64) && tombstone_words.last().is_some_and(|w| w >> (end % 64) != 0) {
        return Err(corrupt("bitmap has bits past its last slot"));
    }
    if !r.b.is_empty() {
        return Err(corrupt(format!("{} trailing bytes", r.b.len())));
    }
    let segment = Segment {
        from,
        dim,
        sparse_nnz,
        indexed_fields,
        ids,
        doc_ids,
        payload_spans,
        doc_norms_q20,
        patches,
        expiries,
        tombstone_words,
    };
    segment.check()?;
    Ok(segment)
}

/// Read and decode `dir/segment.bin`.
pub fn read(dir: &Path) -> Result<Segment> {
    let mut f = File::open(dir.join(SEGMENT_FILE))?;
    let len = f.metadata()?.len();
    let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    std::io::Read::read_to_end(&mut f, &mut bytes)?;
    decode(&bytes)
}
