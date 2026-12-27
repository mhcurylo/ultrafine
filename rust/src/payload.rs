//! Disk-backed, CRC32-framed payload log (`UFP1`) with in-RAM `(offset, len)` span index.
//!
//! Payloads are persisted as `payloads.bin` in each generation and delta chunk directory, and
//! deserialized only for final Top-k hits (or unindexed metadata predicates), never during SIMD
//! scoring or interval pruning.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::disk::checksum::{BlockCrcWriter, FileChecksums};
use crate::disk::durable::frame_len_u32;
use crate::error::{Result, UltrafineError};
use crate::record_id::RecordId;
use crate::record_payload::Payload;
use crate::util::cow_vec::{ChunkedVec, CowMap};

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

/// A frame in one of a disk store's payload files (`file` indexes its file table).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileSpan {
    pub offset: u64,
    pub len: u32,
    pub file: u32,
}

impl FileSpan {
    #[must_use]
    pub fn new(file: u32, span: PayloadSpan) -> Self {
        Self {
            offset: span.offset,
            len: span.len,
            file,
        }
    }

    fn span(self) -> PayloadSpan {
        PayloadSpan {
            offset: self.offset,
            len: self.len,
        }
    }
}

/// A mapped, header-checked payload file.
#[derive(Clone)]
pub struct PayloadFile(Arc<memmap2::Mmap>);

impl PayloadFile {
    /// Map `path` and check its `UFP1` header.
    pub fn open(path: &Path) -> Result<Self> {
        let mut f = File::open(path)?;
        let file_len = f.metadata()?.len();
        if file_len < PAYLOAD_HEADER_LEN {
            return Err(UltrafineError::CorruptIndex(
                "payloads.bin truncated header".to_string(),
            ));
        }
        let mut hdr = [0u8; PAYLOAD_HEADER_LEN as usize];
        f.read_exact(&mut hdr)?;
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
        // SAFETY: payload files are immutable once renamed into place; the store never writes
        // or truncates a payload file a manifest names.
        let map = unsafe { memmap2::Mmap::map(&f)? };
        Ok(Self(Arc::new(map)))
    }

    fn check(&self, slot: usize, span: PayloadSpan) -> Result<()> {
        let end = span
            .offset
            .checked_add(4)
            .and_then(|x| x.checked_add(span.len as u64))
            .and_then(|x| x.checked_add(4));
        if span.offset < PAYLOAD_HEADER_LEN || end.is_none_or(|e| e > self.0.len() as u64) {
            return Err(UltrafineError::CorruptIndex(format!(
                "payloads.bin span out of bounds at slot {slot}"
            )));
        }
        Ok(())
    }
}

/// Hybrid payload backing store: in-memory values for ephemeral stores, or immutable payload
/// files (Main's and each delta chunk's) + an in-RAM map of values written since they were
/// mapped. Every part is copy-on-write, so a clone costs `O(slots / 65536)` and shares the
/// mappings.
#[derive(Clone)]
pub enum PayloadStore {
    Memory(ChunkedVec<Option<Arc<Payload>>>),
    DiskBacked {
        /// `None` once no span refers to the file.
        files: Vec<Option<PayloadFile>>,
        base_spans: ChunkedVec<Option<FileSpan>>,
        delta: CowMap<usize, Arc<Payload>>,
        total_slots: usize,
    },
}

/// The bytes of the full frame at `fs`. Pre: `fs` lies inside a live file (checked at open).
fn frame_at(files: &[Option<PayloadFile>], fs: FileSpan) -> Result<&[u8]> {
    let file = files
        .get(fs.file as usize)
        .and_then(Option::as_ref)
        .ok_or_else(|| {
            UltrafineError::CorruptIndex(format!("payload span names unmapped file {}", fs.file))
        })?;
    verify_full_frame(&file.0, fs.span())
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

fn write_frame<W: Write>(w: &mut W, json_bytes: &[u8], id: RecordId) -> Result<u32> {
    let len = frame_len_u32(json_bytes.len(), id)?;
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

/// The JSON bytes of `p`.
pub(crate) fn encode_json(p: &Payload) -> Vec<u8> {
    serde_json::to_vec(p).expect("a map with string keys serializes")
}

impl PayloadStore {
    #[must_use]
    pub fn new_memory() -> Self {
        Self::Memory(ChunkedVec::new())
    }

    #[must_use]
    pub fn from_memory_values(values: Vec<Option<Payload>>) -> Self {
        Self::Memory(ChunkedVec::from_vec(
            values.into_iter().map(|v| v.map(Arc::new)).collect(),
        ))
    }

    /// Open and validate a persisted `payloads.bin` against the spans of its `segment.bin`.
    pub fn open_disk(path: &Path, spans: Vec<Option<PayloadSpan>>) -> Result<Self> {
        let spans = spans
            .into_iter()
            .map(|s| s.map(|s| FileSpan::new(0, s)))
            .collect();
        Self::open_disk_files(&[path], spans)
    }

    /// Open payload files `paths` (file `i` = `paths[i]`) and check every span against its file.
    pub fn open_disk_files(paths: &[&Path], spans: Vec<Option<FileSpan>>) -> Result<Self> {
        let files = paths
            .iter()
            .map(|p| PayloadFile::open(p))
            .collect::<Result<Vec<_>>>()?;
        for (slot, fs) in spans.iter().enumerate() {
            if let Some(fs) = *fs {
                let file = files.get(fs.file as usize).ok_or_else(|| {
                    UltrafineError::CorruptIndex(format!(
                        "payload span of slot {slot} names missing file {}",
                        fs.file
                    ))
                })?;
                file.check(slot, fs.span())?;
            }
        }
        let total_slots = spans.len();
        Ok(Self::DiskBacked {
            files: files.into_iter().map(Some).collect(),
            base_spans: ChunkedVec::from_vec(spans),
            delta: CowMap::new(),
            total_slots,
        })
    }

    /// Slots whose value was written since their file was mapped (disk stores), ascending.
    #[must_use]
    pub fn dirty_slots(&self) -> Vec<usize> {
        let Self::DiskBacked { delta, .. } = self else {
            return Vec::new();
        };
        let mut v: Vec<usize> = delta.iter().map(|(&s, _)| s).collect();
        v.sort_unstable();
        v
    }

    /// Make `file` hold the values of `spans` (every written value; the in-RAM map empties),
    /// and unmap the files in `unmapped`, to which no span may refer afterwards. Returns the
    /// new file's index. Pre: a disk store, and every dirty slot is in `spans` or tombstoned.
    pub fn install_file(
        &mut self,
        file: PayloadFile,
        spans: &[(usize, PayloadSpan)],
        unmapped: &[u32],
    ) -> Result<u32> {
        let Self::DiskBacked {
            files,
            base_spans,
            delta,
            total_slots,
        } = self
        else {
            return Err(UltrafineError::InvalidParameter(
                "install_file on an in-memory payload store".to_string(),
            ));
        };
        let idx = u32::try_from(files.len())
            .map_err(|_| UltrafineError::InvalidParameter("too many payload files".to_string()))?;
        for &(slot, span) in spans {
            file.check(slot, span)?;
        }
        while base_spans.len() < *total_slots {
            base_spans.push(None);
        }
        for &(slot, span) in spans {
            base_spans.set(slot, Some(FileSpan::new(idx, span)));
        }
        files.push(Some(file));
        for &f in unmapped {
            if let Some(slot) = files.get_mut(f as usize) {
                *slot = None;
            }
        }
        *delta = CowMap::new();
        Ok(idx)
    }

    /// Point every slot whose value lives in a file of `unmapped` at its frame in `file`
    /// (`spans[slot]`, covering slots `0..spans.len()`), and unmap those files. Returns the new
    /// file's index. Pre: a disk store; every such slot is below `spans.len()` with a span there.
    pub fn rebase_files(
        &mut self,
        file: PayloadFile,
        spans: &[Option<PayloadSpan>],
        unmapped: &[u32],
    ) -> Result<u32> {
        let Self::DiskBacked {
            files, base_spans, ..
        } = self
        else {
            return Err(UltrafineError::InvalidParameter(
                "rebase_files on an in-memory payload store".to_string(),
            ));
        };
        let idx = u32::try_from(files.len())
            .map_err(|_| UltrafineError::InvalidParameter("too many payload files".to_string()))?;
        let mut gone = vec![false; files.len()];
        for &f in unmapped {
            if let Some(g) = gone.get_mut(f as usize) {
                *g = true;
            }
        }
        for slot in 0..base_spans.len() {
            let Some(cur) = base_spans[slot] else {
                continue;
            };
            if !gone[cur.file as usize] {
                continue;
            }
            let span = spans.get(slot).copied().flatten().ok_or_else(|| {
                UltrafineError::CorruptIndex(format!(
                    "slot {slot} has no frame in the folded payload file"
                ))
            })?;
            file.check(slot, span)?;
            base_spans.set(slot, Some(FileSpan::new(idx, span)));
        }
        files.push(Some(file));
        for (f, g) in files.iter_mut().zip(gone) {
            if g {
                *f = None;
            }
        }
        Ok(idx)
    }

    #[must_use]
    pub fn is_disk_backed(&self) -> bool {
        matches!(self, Self::DiskBacked { .. })
    }

    #[must_use]
    pub fn disk_bytes(&self) -> u64 {
        match self {
            Self::Memory(_) => 0,
            Self::DiskBacked { files, .. } => {
                files.iter().flatten().map(|f| f.0.len() as u64).sum()
            }
        }
    }

    pub fn push(&mut self, val: Payload) {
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

    pub fn set(&mut self, slot: usize, val: Payload) {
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

    /// `pred(payload)` for a live `slot` without cloning in-memory payloads (missing = `{}`).
    pub fn with_value<R>(&self, slot: usize, pred: impl FnOnce(&Payload) -> R) -> Result<R> {
        match self {
            Self::Memory(vec) => match vec[slot].as_deref() {
                Some(val) => Ok(pred(val)),
                None => Ok(pred(&Payload::new())),
            },
            Self::DiskBacked { delta, .. } => match delta.get(&slot) {
                Some(val) => Ok(pred(val)),
                None => Ok(pred(&self.read_value(slot)?)),
            },
        }
    }

    /// Read and deserialize the JSON payload for a live `slot`.
    pub fn read_value(&self, slot: usize) -> Result<Payload> {
        match self {
            Self::Memory(vec) => Ok(vec[slot].as_deref().cloned().unwrap_or_default()),
            Self::DiskBacked {
                files,
                base_spans,
                delta,
                ..
            } => {
                if let Some(val) = delta.get(&slot) {
                    return Ok(Payload::clone(val));
                }
                let Some(fs) = base_spans.get(slot).copied().flatten() else {
                    return Ok(Payload::new());
                };
                let frame = frame_at(files, fs)?;
                let json_bytes = &frame[4..4 + fs.len as usize];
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
            files, base_spans, ..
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
            let outcome = frame_at(files, span).and_then(|frame| {
                let bytes = &frame[4..4 + span.len as usize];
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
    /// copying untouched disk frames raw without JSON re-parse/re-serialize, and return the spans
    /// with per-block CRC32s of the written file. `id_of(slot)` names the record in the error for
    /// a payload of 4 GiB or more.
    pub(crate) fn write_generation_hashed(
        &self,
        slots_to_write: &[Option<usize>],
        out_path: &Path,
        id_of: impl Fn(usize) -> RecordId,
    ) -> Result<(Vec<Option<PayloadSpan>>, FileChecksums)> {
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = temp_payload_path(out_path);
        let mut spans = Vec::with_capacity(slots_to_write.len());

        let crcs = {
            let file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp.0)?;
            let mut w =
                BufWriter::with_capacity(1024 * 1024, BlockCrcWriter::new(file, "payloads.bin"));
            w.write_all(PAYLOAD_MAGIC)?;
            w.write_all(&PAYLOAD_VERSION.to_le_bytes())?;
            let mut offset = PAYLOAD_HEADER_LEN;

            for &slot_opt in slots_to_write {
                let Some(old_slot) = slot_opt else {
                    spans.push(None);
                    continue;
                };
                let bytes = match self {
                    Self::Memory(vec) => vec[old_slot].as_deref().map(encode_json),
                    Self::DiskBacked {
                        files,
                        base_spans,
                        delta,
                        ..
                    } => {
                        let val = delta.get(&old_slot);
                        let span = base_spans.get(old_slot).copied().flatten();
                        if let (None, Some(span)) = (val, span) {
                            // Verify & stream untouched payload frame verbatim without re-hashing
                            let full_frame = frame_at(files, span)?;
                            w.write_all(full_frame)?;
                            spans.push(Some(PayloadSpan {
                                offset,
                                len: span.len,
                            }));
                            offset += full_frame.len() as u64;
                            continue;
                        }
                        val.map(|v| encode_json(v))
                    }
                };
                let bytes = bytes.as_deref().unwrap_or(b"{}");
                let len = write_frame(&mut w, bytes, id_of(old_slot))?;
                spans.push(Some(PayloadSpan { offset, len }));
                offset += 4 + u64::from(len) + 4;
            }
            w.flush()?;
            let (file, crcs) = w.into_inner().ok().expect("flushed BufWriter").finish();
            crate::disk::durable::sync_all(&file)?;
            crcs
        };

        fs::rename(&tmp.0, out_path)?;
        Ok((spans, crcs))
    }

    /// Stream payloads for `slots_to_write` (`None` = tombstone) into `out_path` atomically,
    /// copying untouched disk frames raw without JSON re-parse/re-serialize. `id_of(slot)` names
    /// the record in the error for a payload of 4 GiB or more.
    #[cfg(any(test, feature = "__internals"))]
    pub fn write_generation(
        &self,
        slots_to_write: &[Option<usize>],
        out_path: &Path,
        id_of: impl Fn(usize) -> RecordId,
    ) -> Result<Vec<Option<PayloadSpan>>> {
        self.write_generation_hashed(slots_to_write, out_path, id_of)
            .map(|(spans, _)| spans)
    }
}
