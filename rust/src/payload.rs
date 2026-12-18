//! Disk-backed, CRC32-framed payload log (`UFP1`) with in-RAM `(offset, len)` span index.
//!
//! Payloads are persisted in `gen_<N>/payloads.bin` and deserialized only for final Top-k
//! hits (or unindexed metadata predicates), never during SIMD scoring or interval pruning.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cow_vec::{ChunkedVec, CowMap};
use crate::error::{Result, UltrafineError};

pub const PAYLOAD_MAGIC: &[u8; 4] = b"UFP1";
pub const PAYLOAD_VERSION: u32 = 1;
pub const PAYLOAD_HEADER_LEN: u64 = 8;

static PAYLOAD_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Byte span of one CRC32-framed JSON payload inside `payloads.bin`.
/// `offset` points to the frame's 4-byte `len` prefix (`[len: u32][json: [u8; len]][crc32: u32]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PayloadSpan {
    pub offset: u64,
    pub len: u32,
}

/// Hybrid payload backing store: in-memory values for ephemeral stores, or immutable
/// `payloads.bin` + delta map for generation-persisted stores. Every part is copy-on-write, so a
/// clone costs `O(slots / 65536)` and shares the mapping.
#[derive(Clone)]
pub enum PayloadStore {
    Memory(ChunkedVec<Option<Arc<Value>>>),
    DiskBacked {
        base: Arc<memmap2::Mmap>,
        base_spans: ChunkedVec<Option<PayloadSpan>>,
        delta: CowMap<usize, Arc<Value>>,
        total_slots: usize,
    },
}

fn temp_payload_path(target: &Path) -> PathBufWrapper {
    let id = PAYLOAD_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    PathBufWrapper(target.with_file_name(format!(".payloads.bin.tmp.{pid}.{id}")))
}

struct PathBufWrapper(std::path::PathBuf);

/// Verified `[len][json][crc]` frame at `span`. Pre: `span` lies inside `base` (checked at open).
fn verify_full_frame(base: &[u8], span: PayloadSpan) -> Result<&[u8]> {
    let start = span.offset as usize;
    let frame = &base[start..start + 4 + span.len as usize + 4];

    let stored_len = u32::from_le_bytes(frame[0..4].try_into().unwrap());
    if stored_len != span.len {
        return Err(UltrafineError::CorruptIndex(format!(
            "payloads.bin frame length mismatch at offset {}: got {stored_len}, expected {}",
            span.offset, span.len
        )));
    }
    let crc_start = 4 + (span.len as usize);
    let expected_crc = crc32fast::hash(&frame[..crc_start]);
    let stored_crc = u32::from_le_bytes(frame[crc_start..crc_start + 4].try_into().unwrap());
    if expected_crc != stored_crc {
        return Err(UltrafineError::CorruptIndex(format!(
            "payloads.bin CRC32 mismatch at offset {}",
            span.offset
        )));
    }
    Ok(frame)
}

/// The JSON bytes of the frame at `span`. Pre: `span` lies inside `base` (checked at open).
fn read_raw_frame(base: &[u8], span: PayloadSpan) -> Result<&[u8]> {
    let frame = verify_full_frame(base, span)?;
    Ok(&frame[4..4 + span.len as usize])
}

fn write_frame<W: Write>(w: &mut W, json_bytes: &[u8]) -> Result<u32> {
    let len = json_bytes.len() as u32;
    let len_le = len.to_le_bytes();
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&len_le);
    hasher.update(json_bytes);
    let crc = hasher.finalize();
    w.write_all(&len_le)?;
    w.write_all(json_bytes)?;
    w.write_all(&crc.to_le_bytes())?;
    Ok(len)
}

impl PayloadStore {
    #[must_use]
    pub fn new_memory() -> Self {
        Self::Memory(ChunkedVec::new())
    }

    #[must_use]
    pub fn from_memory_values(values: Vec<Option<Value>>) -> Self {
        Self::Memory(ChunkedVec::from_vec(
            values.into_iter().map(|v| v.map(Arc::new)).collect(),
        ))
    }

    /// Open and validate a persisted `payloads.bin` against its `store_state.bin` spans.
    pub fn open_disk(path: &Path, spans: Vec<Option<PayloadSpan>>) -> Result<Self> {
        let mut base_file = File::open(path)?;
        let file_len = base_file.metadata()?.len();
        if file_len < PAYLOAD_HEADER_LEN {
            return Err(UltrafineError::CorruptIndex(
                "payloads.bin truncated header".to_string(),
            ));
        }
        let mut hdr = [0u8; PAYLOAD_HEADER_LEN as usize];
        base_file.read_exact(&mut hdr)?;
        if &hdr[0..4] != PAYLOAD_MAGIC {
            return Err(UltrafineError::CorruptIndex(
                "invalid payloads.bin magic".to_string(),
            ));
        }
        let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        if version != PAYLOAD_VERSION {
            return Err(UltrafineError::CorruptIndex(format!(
                "unsupported payloads.bin version {version}"
            )));
        }

        for (slot, span_opt) in spans.iter().enumerate() {
            if let Some(span) = span_opt {
                let end = span
                    .offset
                    .checked_add(4)
                    .and_then(|x| x.checked_add(span.len as u64))
                    .and_then(|x| x.checked_add(4));
                if span.offset < PAYLOAD_HEADER_LEN || end.is_none_or(|e| e > file_len) {
                    return Err(UltrafineError::CorruptIndex(format!(
                        "payloads.bin span out of bounds at slot {slot}"
                    )));
                }
            }
        }

        let total_slots = spans.len();
        // SAFETY: generation files are immutable once renamed into place; the store never
        // writes or truncates an open generation's `payloads.bin`.
        let base = unsafe { memmap2::Mmap::map(&base_file)? };
        Ok(Self::DiskBacked {
            base: Arc::new(base),
            base_spans: ChunkedVec::from_vec(spans),
            delta: CowMap::new(),
            total_slots,
        })
    }

    #[must_use]
    pub fn is_disk_backed(&self) -> bool {
        matches!(self, Self::DiskBacked { .. })
    }

    #[must_use]
    pub fn disk_bytes(&self) -> u64 {
        match self {
            Self::Memory(_) => 0,
            Self::DiskBacked { base, .. } => base.len() as u64,
        }
    }

    pub fn push(&mut self, val: Value) {
        match self {
            Self::Memory(vec) => vec.push(Some(Arc::new(val))),
            Self::DiskBacked {
                delta, total_slots, ..
            } => {
                let slot = *total_slots;
                delta.insert(slot, Arc::new(val));
                *total_slots += 1;
            }
        }
    }

    pub fn set(&mut self, slot: usize, val: Value) {
        match self {
            Self::Memory(vec) => vec.set(slot, Some(Arc::new(val))),
            Self::DiskBacked { delta, .. } => {
                delta.insert(slot, Arc::new(val));
            }
        }
    }

    /// Reclaim any in-RAM payload value immediately when a slot is tombstoned.
    pub fn clear_slot(&mut self, slot: usize) {
        match self {
            Self::Memory(vec) => vec.set(slot, None),
            Self::DiskBacked {
                base_spans, delta, ..
            } => {
                delta.remove(&slot);
                if slot < base_spans.len() && base_spans[slot].is_some() {
                    base_spans.set(slot, None);
                }
            }
        }
    }

    pub fn clear(&mut self) {
        *self = Self::Memory(ChunkedVec::new());
    }

    /// `pred(payload)` for a live `slot` without cloning in-memory payloads (missing = `Null`).
    pub fn with_value<R>(&self, slot: usize, pred: impl FnOnce(&Value) -> R) -> Result<R> {
        match self {
            Self::Memory(vec) => Ok(pred(vec[slot].as_deref().unwrap_or(&Value::Null))),
            Self::DiskBacked { delta, .. } => match delta.get(&slot) {
                Some(val) => Ok(pred(val)),
                None => Ok(pred(&self.read_value(slot)?)),
            },
        }
    }

    /// Read and deserialize the JSON payload for a live `slot`.
    pub fn read_value(&self, slot: usize) -> Result<Value> {
        match self {
            Self::Memory(vec) => Ok(vec[slot].as_deref().cloned().unwrap_or(Value::Null)),
            Self::DiskBacked {
                base,
                base_spans,
                delta,
                ..
            } => {
                if let Some(val) = delta.get(&slot) {
                    return Ok(Value::clone(val));
                }
                let Some(span) = base_spans.get(slot).copied().flatten() else {
                    return Ok(Value::Null);
                };
                let json_bytes = read_raw_frame(base, span)?;
                serde_json::from_slice(json_bytes).map_err(|e| {
                    UltrafineError::CorruptIndex(format!(
                        "corrupt JSON in payloads.bin at slot {slot}: {e}"
                    ))
                })
            }
        }
    }

    /// Re-read every on-disk base frame (length prefix, CRC32, JSON). Returns the number of
    /// frames checked and up to `max_errors` messages (`(frames_checked, errors, total_errors)`).
    /// In-memory stores and in-RAM deltas have nothing on disk to check.
    #[must_use]
    pub fn verify_disk_frames(&self, max_errors: usize) -> (usize, Vec<String>, usize) {
        let Self::DiskBacked {
            base, base_spans, ..
        } = self
        else {
            return (0, Vec::new(), 0);
        };
        let mut checked = 0usize;
        let mut errors = Vec::new();
        let mut total_errors = 0usize;
        for (slot, span) in base_spans.iter().enumerate() {
            let Some(span) = *span else { continue };
            checked += 1;
            let outcome = read_raw_frame(base, span).and_then(|bytes| {
                serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                    .map(|_| ())
                    .map_err(|e| UltrafineError::CorruptIndex(format!("corrupt JSON: {e}")))
            });
            if let Err(e) = outcome {
                total_errors += 1;
                if errors.len() < max_errors {
                    errors.push(format!("slot {slot}: {e}"));
                }
            }
        }
        (checked, errors, total_errors)
    }

    /// Stream payloads for `slots_to_write` (`None` = tombstone) into `out_path` atomically,
    /// copying untouched disk frames raw without JSON re-parse/re-serialize.
    pub fn write_generation(
        &self,
        slots_to_write: &[Option<usize>],
        out_path: &Path,
    ) -> Result<Vec<Option<PayloadSpan>>> {
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = temp_payload_path(out_path);
        let mut spans = Vec::with_capacity(slots_to_write.len());

        {
            let file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp.0)?;
            let mut w = BufWriter::with_capacity(1024 * 1024, file);
            w.write_all(PAYLOAD_MAGIC)?;
            w.write_all(&PAYLOAD_VERSION.to_le_bytes())?;
            let mut offset = PAYLOAD_HEADER_LEN;

            for &slot_opt in slots_to_write {
                let Some(old_slot) = slot_opt else {
                    spans.push(None);
                    continue;
                };
                match self {
                    Self::Memory(vec) => {
                        let val = vec[old_slot].as_deref().unwrap_or(&Value::Null);
                        let bytes = serde_json::to_vec(val)
                            .expect("serde_json::Value serialization is infallible");
                        let len = write_frame(&mut w, &bytes)?;
                        spans.push(Some(PayloadSpan { offset, len }));
                        offset += 4 + (len as u64) + 4;
                    }
                    Self::DiskBacked {
                        base,
                        base_spans,
                        delta,
                        ..
                    } => {
                        if let Some(val) = delta.get(&old_slot) {
                            let bytes = serde_json::to_vec(&**val)
                                .expect("serde_json::Value serialization is infallible");
                            let len = write_frame(&mut w, &bytes)?;
                            spans.push(Some(PayloadSpan { offset, len }));
                            offset += 4 + (len as u64) + 4;
                        } else if let Some(span) = base_spans.get(old_slot).copied().flatten() {
                            // Verify & stream untouched payload frame verbatim without re-hashing
                            let full_frame = verify_full_frame(base, span)?;
                            w.write_all(full_frame)?;
                            spans.push(Some(PayloadSpan {
                                offset,
                                len: span.len,
                            }));
                            offset += full_frame.len() as u64;
                        } else {
                            let bytes = b"null";
                            let len = write_frame(&mut w, bytes)?;
                            spans.push(Some(PayloadSpan { offset, len }));
                            offset += 4 + (len as u64) + 4;
                        }
                    }
                }
            }
            w.flush()?;
            crate::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
        }

        fs::rename(&tmp.0, out_path)?;
        Ok(spans)
    }
}
