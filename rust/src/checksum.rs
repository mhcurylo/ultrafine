//! Per-generation block checksums (`checksums.bin`, `UFC1`).
//!
//! Every file of an immutable checkpoint generation is split into fixed 64 KiB blocks and each
//! block's CRC32 (hardware-accelerated via `crc32fast`) is recorded, so offline `verify()` and
//! incremental `scrub()` can detect bit rot anywhere — including inside `UFV3` vector data,
//! which has no inline checksum.
//!
//! Layout (little-endian):
//! ```text
//! magic "UFC1" | version u32 | block_bytes u32 | n_files u32
//! per file: name_len u16 | name utf-8 | file_len u64 | crc32 per block (ceil(file_len / block_bytes))
//! trailer: crc32 of every preceding byte
//! ```
//! The sidecar is written into the generation directory before `manifest.json` points at it,
//! so a committed generation either has a complete sidecar or (written by an older build)
//! none at all.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use crate::error::{Result, UltrafineError};

/// Sidecar file name inside a generation directory.
pub const CHECKSUMS_FILE: &str = "checksums.bin";
/// Checksummed block size in bytes.
pub const BLOCK_BYTES: usize = 64 * 1024;
/// Generation files covered by the sidecar, in scrub order (absent files are skipped).
pub const COVERED_FILES: [&str; 5] = [
    "store_state.bin",
    "index.ufv",
    "exact_i16.bin",
    "payloads.bin",
    "sparse.bin",
];
/// Delta chunk files covered by the sidecar, in scrub order (absent files are skipped).
pub const CHUNK_FILES: [&str; 5] = [
    "delta.bin",
    "index.ufv",
    "exact_i16.bin",
    "payloads.bin",
    "sparse.bin",
];

const MAGIC: &[u8; 4] = b"UFC1";
const VERSION: u32 = 1;

/// Block CRCs of one generation file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileChecksums {
    pub name: String,
    pub file_len: u64,
    pub block_crcs: Vec<u32>,
}

/// Parsed `checksums.bin`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChecksumTable {
    pub block_bytes: usize,
    pub files: Vec<FileChecksums>,
}

fn blocks_for(len: u64, block_bytes: usize) -> usize {
    len.div_ceil(block_bytes as u64) as usize
}

fn corrupt(msg: impl Into<String>) -> UltrafineError {
    UltrafineError::CorruptIndex(format!("checksums.bin: {}", msg.into()))
}

/// Read `path` sequentially and return the CRC32 of each `block_bytes` block.
fn hash_file_blocks(path: &Path, block_bytes: usize) -> Result<FileChecksums> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut block_crcs = Vec::with_capacity(blocks_for(file_len, block_bytes));
    let mut buf = vec![0u8; block_bytes];
    let mut remaining = file_len;
    while remaining > 0 {
        let n = remaining.min(block_bytes as u64) as usize;
        file.read_exact(&mut buf[..n])?;
        block_crcs.push(crc32fast::hash(&buf[..n]));
        remaining -= n as u64;
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();
    Ok(FileChecksums {
        name,
        file_len,
        block_crcs,
    })
}

/// Hash every present [`COVERED_FILES`] entry of `gen_dir` and durably write the sidecar
/// (temp file + `sync_all` + rename). The caller syncs the directory.
pub fn write_checksums(gen_dir: &Path) -> Result<()> {
    write_checksums_of(gen_dir, &COVERED_FILES)
}

/// [`write_checksums`] over the present entries of `names`.
pub fn write_checksums_of(gen_dir: &Path, names: &[&str]) -> Result<()> {
    let mut files = Vec::new();
    for &name in names {
        let path = gen_dir.join(name);
        if path.exists() {
            files.push(hash_file_blocks(&path, BLOCK_BYTES)?);
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(BLOCK_BYTES as u32).to_le_bytes());
    out.extend_from_slice(&(files.len() as u32).to_le_bytes());
    for f in &files {
        out.extend_from_slice(&(f.name.len() as u16).to_le_bytes());
        out.extend_from_slice(f.name.as_bytes());
        out.extend_from_slice(&f.file_len.to_le_bytes());
        for crc in &f.block_crcs {
            out.extend_from_slice(&crc.to_le_bytes());
        }
    }
    let trailer = crc32fast::hash(&out);
    out.extend_from_slice(&trailer.to_le_bytes());

    let target = gen_dir.join(CHECKSUMS_FILE);
    let tmp = gen_dir.join(format!(".{CHECKSUMS_FILE}.tmp.{}", std::process::id()));
    {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)?;
        let mut w = BufWriter::new(file);
        w.write_all(&out)?;
        w.flush()?;
        crate::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
    }
    fs::rename(&tmp, &target)?;
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| corrupt("truncated"))?;
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Parse the sidecar of `gen_dir`: `Ok(None)` when absent (generation written by an older
/// build), `Err(CorruptIndex)` when present but damaged.
pub fn read_checksums(gen_dir: &Path) -> Result<Option<ChecksumTable>> {
    let path = gen_dir.join(CHECKSUMS_FILE);
    if !path.exists() {
        return Ok(None);
    }
    let bytes = fs::read(&path)?;
    if bytes.len() < 4 {
        return Err(corrupt("truncated"));
    }
    let (body, trailer) = bytes.split_at(bytes.len() - 4);
    if crc32fast::hash(body) != u32::from_le_bytes(trailer.try_into().unwrap()) {
        return Err(corrupt("trailer CRC32 mismatch"));
    }
    let mut r = Reader {
        bytes: body,
        pos: 0,
    };
    if r.take(4)? != MAGIC {
        return Err(corrupt("invalid magic"));
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(corrupt(format!("unsupported version {version}")));
    }
    let block_bytes = r.u32()? as usize;
    if block_bytes == 0 {
        return Err(corrupt("zero block size"));
    }
    let n_files = r.u32()? as usize;
    let mut files = Vec::with_capacity(n_files.min(COVERED_FILES.len()));
    for _ in 0..n_files {
        let name_len = r.u16()? as usize;
        let name = std::str::from_utf8(r.take(name_len)?)
            .map_err(|_| corrupt("non-utf8 file name"))?
            .to_string();
        if !COVERED_FILES.contains(&name.as_str()) && !CHUNK_FILES.contains(&name.as_str()) {
            return Err(corrupt(format!("unexpected file name {name:?}")));
        }
        let file_len = r.u64()?;
        let n_blocks = blocks_for(file_len, block_bytes);
        let mut block_crcs = Vec::with_capacity(n_blocks.min(body.len() / 4));
        for _ in 0..n_blocks {
            block_crcs.push(r.u32()?);
        }
        files.push(FileChecksums {
            name,
            file_len,
            block_crcs,
        });
    }
    if r.pos != body.len() {
        return Err(corrupt("trailing bytes"));
    }
    Ok(Some(ChecksumTable { block_bytes, files }))
}

/// A reader that CRCs every byte it passes in `block_bytes` blocks and compares each block with
/// `expected`. A mismatch never interrupts reading; [`Self::finish`] reports it.
pub(crate) struct VerifyingReader<'a, R> {
    inner: R,
    expected: Option<&'a FileChecksums>,
    block_bytes: usize,
    block: usize,
    filled: usize,
    hasher: crc32fast::Hasher,
    first_bad: Option<usize>,
}

impl<'a, R: Read> VerifyingReader<'a, R> {
    /// `expected: None` passes bytes through unchecked.
    pub(crate) fn new(inner: R, expected: Option<&'a FileChecksums>, block_bytes: usize) -> Self {
        Self {
            inner,
            expected,
            block_bytes,
            block: 0,
            filled: 0,
            hasher: crc32fast::Hasher::new(),
            first_bad: None,
        }
    }

    fn end_block(&mut self, expected: &FileChecksums) {
        let crc = std::mem::take(&mut self.hasher).finalize();
        if expected.block_crcs.get(self.block) != Some(&crc) && self.first_bad.is_none() {
            self.first_bad = Some(self.block);
        }
        self.block += 1;
        self.filled = 0;
    }

    fn feed(&mut self, mut bytes: &[u8]) {
        let Some(expected) = self.expected else {
            return;
        };
        while !bytes.is_empty() {
            let take = (self.block_bytes - self.filled).min(bytes.len());
            self.hasher.update(&bytes[..take]);
            self.filled += take;
            bytes = &bytes[take..];
            if self.filled == self.block_bytes {
                self.end_block(expected);
            }
        }
    }

    /// Check the final partial block and that every recorded block was read.
    ///
    /// # Errors
    /// `CorruptIndex` naming the first block whose CRC32 differs, or a block count mismatch.
    pub(crate) fn finish(mut self) -> Result<()> {
        let Some(expected) = self.expected else {
            return Ok(());
        };
        if self.filled > 0 {
            self.end_block(expected);
        }
        if let Some(block) = self.first_bad {
            return Err(UltrafineError::CorruptIndex(format!(
                "{} block {block} fails its CRC32 in {CHECKSUMS_FILE}",
                expected.name
            )));
        }
        if self.block != expected.block_crcs.len() {
            return Err(UltrafineError::CorruptIndex(format!(
                "{} read {} blocks, {CHECKSUMS_FILE} records {}",
                expected.name,
                self.block,
                expected.block_crcs.len()
            )));
        }
        Ok(())
    }
}

impl<R: Read> Read for VerifyingReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.feed(&buf[..n]);
        Ok(n)
    }
}

/// Result of checking a range of blocks of one file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlockCheck {
    /// Blocks whose CRC32 was compared.
    pub blocks_checked: usize,
    /// Bytes read.
    pub bytes_checked: u64,
    /// Indices of blocks whose CRC32 differs.
    pub bad_blocks: Vec<usize>,
}

/// Re-hash blocks `[first, first + count)` (clamped) of `path` against `expected`.
///
/// # Errors
/// `CorruptIndex` when the file length differs from the recorded one; I/O errors (including
/// `NotFound`) reading it.
pub fn check_blocks(
    path: &Path,
    expected: &FileChecksums,
    block_bytes: usize,
    first: usize,
    count: usize,
) -> Result<BlockCheck> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    if len != expected.file_len {
        return Err(UltrafineError::CorruptIndex(format!(
            "{} is {len} bytes, checksums.bin recorded {}",
            expected.name, expected.file_len
        )));
    }
    let end = first.saturating_add(count).min(expected.block_crcs.len());
    let mut out = BlockCheck::default();
    if first >= end {
        return Ok(out);
    }
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(first as u64 * block_bytes as u64))?;
    let mut buf = vec![0u8; block_bytes];
    for (block, &crc) in expected.block_crcs[first..end].iter().enumerate() {
        let block = first + block;
        let start = block as u64 * block_bytes as u64;
        let n = (len - start).min(block_bytes as u64) as usize;
        file.read_exact(&mut buf[..n])?;
        if crc32fast::hash(&buf[..n]) != crc {
            out.bad_blocks.push(block);
        }
        out.blocks_checked += 1;
        out.bytes_checked += n as u64;
    }
    Ok(out)
}
