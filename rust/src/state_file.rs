//! `store_state.bin`: a generation's per-slot state as flat little-endian columns.
//!
//! ```text
//! "UFT1" | version u32
//! name: str | metric u8 | dim u64 (u64::MAX = none) | n_slots u64 | sparse_nnz u64
//! indexed_fields: u32 count, then (str, kind u8) each
//! slot_to_id, slot_to_doc_id: n × u32 byte length (u32::MAX = none), then the bytes
//! payload_spans: n × offset u64 (u64::MAX = none), n × len u32
//! doc_norms_q20: n × u64 | tombstones: n × u8
//! expiries: u64 count, then (slot u32, expires_at_ms u64) each
//! crc32 of everything before it: u32
//! ```
//!
//! `str` is a u32 byte length and UTF-8 bytes. Columns replace the JSON state file: a 1M-slot
//! state decodes in a pass over the bytes, with one allocation per present id.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Result, UltrafineError};
use crate::meta_index::FieldIndexType;
use crate::payload::PayloadSpan;
use crate::store::Metric;

/// File name inside a generation directory.
pub const STATE_FILE: &str = "store_state.bin";
const MAGIC: &[u8; 4] = b"UFT1";
const VERSION: u32 = 1;
const NONE_STR: u32 = u32::MAX;
const NONE_U64: u64 = u64::MAX;

/// A decoded state file.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreState {
    pub name: String,
    pub metric: Metric,
    pub dim: Option<usize>,
    pub slot_to_id: Vec<Option<String>>,
    pub slot_to_doc_id: Vec<Option<String>>,
    pub payload_spans: Vec<Option<PayloadSpan>>,
    pub doc_norms_q20: Vec<u64>,
    pub tombstones: Vec<bool>,
    pub indexed_fields: Vec<(String, FieldIndexType)>,
    /// `(slot, expires_at_ms)` for live slots.
    pub expiries: Vec<(u32, u64)>,
    /// Terms in `sparse.bin` (no file when 0).
    pub sparse_nnz: u64,
}

/// The state to encode, borrowed from a live store.
#[derive(Debug, Clone, Copy)]
pub struct StoreStateRef<'a> {
    pub name: &'a str,
    pub metric: Metric,
    pub dim: Option<usize>,
    pub slot_to_id: &'a [Option<String>],
    pub slot_to_doc_id: &'a [Option<String>],
    pub payload_spans: &'a [Option<PayloadSpan>],
    pub doc_norms_q20: &'a [u64],
    pub tombstones: &'a [bool],
    pub indexed_fields: &'a [(String, FieldIndexType)],
    pub expiries: &'a [(u32, u64)],
    pub sparse_nnz: u64,
}

impl StoreState {
    pub fn as_ref(&self) -> StoreStateRef<'_> {
        StoreStateRef {
            name: &self.name,
            metric: self.metric,
            dim: self.dim,
            slot_to_id: &self.slot_to_id,
            slot_to_doc_id: &self.slot_to_doc_id,
            payload_spans: &self.payload_spans,
            doc_norms_q20: &self.doc_norms_q20,
            tombstones: &self.tombstones,
            indexed_fields: &self.indexed_fields,
            expiries: &self.expiries,
            sparse_nnz: self.sparse_nnz,
        }
    }
}

fn metric_code(m: Metric) -> u8 {
    match m {
        Metric::Cosine => 0,
        Metric::Dot => 1,
        Metric::L2 => 2,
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
        .ok_or_else(|| std::io::Error::other("string too long for store_state.bin"))
}

/// A writer that keeps a running CRC32 of what passed through it.
struct Crc<W> {
    w: W,
    h: crc32fast::Hasher,
}

impl<W: Write> Write for Crc<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.w.write(buf)?;
        self.h.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.w.flush()
    }
}

fn put_str(w: &mut impl Write, s: &str) -> std::io::Result<()> {
    w.write_all(&str_len(s)?.to_le_bytes())?;
    w.write_all(s.as_bytes())
}

fn put_strs(w: &mut impl Write, col: &[Option<String>]) -> std::io::Result<()> {
    for s in col {
        let n = match s {
            Some(s) => str_len(s)?,
            None => NONE_STR,
        };
        w.write_all(&n.to_le_bytes())?;
    }
    for s in col.iter().flatten() {
        w.write_all(s.as_bytes())?;
    }
    Ok(())
}

/// Encode `state` into `w` (buffered by the caller).
pub fn encode(state: &StoreStateRef<'_>, w: impl Write) -> std::io::Result<()> {
    let n = state.slot_to_id.len();
    let cols = [
        state.slot_to_doc_id.len(),
        state.payload_spans.len(),
        state.doc_norms_q20.len(),
        state.tombstones.len(),
    ];
    if cols.iter().any(|&c| c != n) {
        return Err(std::io::Error::other(
            "store state columns differ in length",
        ));
    }
    let mut w = Crc {
        w,
        h: crc32fast::Hasher::new(),
    };
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    put_str(&mut w, state.name)?;
    w.write_all(&[metric_code(state.metric)])?;
    w.write_all(&state.dim.map_or(NONE_U64, |d| d as u64).to_le_bytes())?;
    w.write_all(&(n as u64).to_le_bytes())?;
    w.write_all(&state.sparse_nnz.to_le_bytes())?;
    w.write_all(&(state.indexed_fields.len() as u32).to_le_bytes())?;
    for (field, kind) in state.indexed_fields {
        put_str(&mut w, field)?;
        w.write_all(&[field_code(*kind)])?;
    }
    put_strs(&mut w, state.slot_to_id)?;
    put_strs(&mut w, state.slot_to_doc_id)?;
    for s in state.payload_spans {
        w.write_all(&s.map_or(NONE_U64, |s| s.offset).to_le_bytes())?;
    }
    for s in state.payload_spans {
        w.write_all(&s.map_or(0, |s| s.len).to_le_bytes())?;
    }
    for q in state.doc_norms_q20 {
        w.write_all(&q.to_le_bytes())?;
    }
    for &t in state.tombstones {
        w.write_all(&[u8::from(t)])?;
    }
    w.write_all(&(state.expiries.len() as u64).to_le_bytes())?;
    for &(slot, at) in state.expiries {
        w.write_all(&slot.to_le_bytes())?;
        w.write_all(&at.to_le_bytes())?;
    }
    let crc = w.h.clone().finalize();
    w.w.write_all(&crc.to_le_bytes())
}

/// Encode `state` into `gen_dir/store_state.bin`: temp file, fsync, rename.
pub fn write(gen_dir: &Path, state: &StoreStateRef<'_>) -> Result<()> {
    static TMP: AtomicU64 = AtomicU64::new(0);
    let path = gen_dir.join(STATE_FILE);
    let tmp = gen_dir.join(format!(
        ".{STATE_FILE}.tmp.{}.{}",
        std::process::id(),
        TMP.fetch_add(1, Ordering::Relaxed)
    ));
    {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        encode(state, &mut w)?;
        w.flush()?;
        crate::durable::sync_all(&w.into_inner().map_err(|e| e.into_error())?)?;
    }
    fs::rename(&tmp, &path)?;
    Ok(())
}

fn corrupt(why: impl std::fmt::Display) -> UltrafineError {
    UltrafineError::CorruptIndex(format!("corrupt {STATE_FILE}: {why}"))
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
    fn utf8(bytes: &[u8]) -> Result<String> {
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| corrupt("string is not UTF-8"))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        Self::utf8(self.take(n)?)
    }
    fn strs(&mut self, n: usize) -> Result<Vec<Option<String>>> {
        let lens = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for len in lens.as_chunks::<4>().0 {
            let len = u32::from_le_bytes(*len);
            out.push(if len == NONE_STR {
                None
            } else {
                Some(Self::utf8(self.take(len as usize)?)?)
            });
        }
        Ok(out)
    }
    fn u64s(&mut self, n: usize) -> Result<impl Iterator<Item = u64> + 'a> {
        let b = self.take(n * 8)?;
        Ok(b.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)))
    }
}

/// Decode a state file's bytes, checking the CRC, the format and that columns agree.
pub fn decode(bytes: &[u8]) -> Result<StoreState> {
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
    let name = r.str()?;
    let metric = match r.u8()? {
        0 => Metric::Cosine,
        1 => Metric::Dot,
        2 => Metric::L2,
        m => return Err(corrupt(format!("unknown metric {m}"))),
    };
    let dim = match r.u64()? {
        NONE_U64 => None,
        d => Some(usize::try_from(d).map_err(|_| corrupt("dim out of range"))?),
    };
    let n_raw = r.u64()?;
    let sparse_nnz = r.u64()?;
    let n_fields = r.u32()?;
    let mut indexed_fields = Vec::new();
    for _ in 0..n_fields {
        let field = r.str()?;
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
    // Every slot costs at least 4 + 4 + 8 + 4 + 8 + 1 bytes.
    let n = r.count(n_raw, 29)?;
    let slot_to_id = r.strs(n)?;
    let slot_to_doc_id = r.strs(n)?;
    let offsets: Vec<u64> = r.u64s(n)?.collect();
    let lens = r.take(n * 4)?;
    let payload_spans = offsets
        .iter()
        .zip(lens.as_chunks::<4>().0)
        .map(|(&offset, len)| {
            (offset != NONE_U64).then(|| PayloadSpan {
                offset,
                len: u32::from_le_bytes(*len),
            })
        })
        .collect();
    let doc_norms_q20 = r.u64s(n)?.collect();
    let tombstones = r
        .take(n)?
        .iter()
        .map(|&t| match t {
            0 => Ok(false),
            1 => Ok(true),
            t => Err(corrupt(format!("tombstone byte {t}"))),
        })
        .collect::<Result<_>>()?;
    let n_exp_raw = r.u64()?;
    let n_exp = r.count(n_exp_raw, 12)?;
    let mut expiries = Vec::with_capacity(n_exp);
    for _ in 0..n_exp {
        expiries.push((r.u32()?, r.u64()?));
    }
    if !r.b.is_empty() {
        return Err(corrupt(format!("{} trailing bytes", r.b.len())));
    }
    Ok(StoreState {
        name,
        metric,
        dim,
        slot_to_id,
        slot_to_doc_id,
        payload_spans,
        doc_norms_q20,
        tombstones,
        indexed_fields,
        expiries,
        sparse_nnz,
    })
}

/// Read and decode `gen_dir/store_state.bin`.
pub fn read(gen_dir: &Path) -> Result<StoreState> {
    let mut f = File::open(gen_dir.join(STATE_FILE))?;
    let len = f.metadata()?.len();
    let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    std::io::Read::read_to_end(&mut f, &mut bytes)?;
    decode(&bytes)
}
