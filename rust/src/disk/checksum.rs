//! Per-generation block checksums (`checksums.bin`, `UFC1`).
//!
//! Every file of an immutable checkpoint generation is split into fixed 64 KiB blocks and each
//! block's CRC32 (hardware-accelerated via `crc32fast`) is recorded, so offline `verify()` and
//! incremental `scrub()` can detect bit rot anywhere and name the damaged block. `index.ufv` also
//! ends in a CRC32 of its own, which a store does not check: the blocks cover the whole file.
//!
//! Layout (little-endian):
//! ```text
//! magic "UFC1" | version u32 | block_bytes u32 | n_files u32
//! per file: name_len u16 | name utf-8 | file_len u64 | crc32 per block (ceil(file_len / block_bytes))
//! trailer: crc32 of every preceding byte
//! ```
//! The sidecar is written into the generation directory before `manifest.json` points at it,
//! so every committed generation has one.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use crate::error::{Result, UltrafineError};

/// A writer that keeps the CRC32 of the bytes `inner` accepted.
pub(crate) struct CrcWriter<W> {
    inner: W,
    hasher: crc32fast::Hasher,
}

impl<W: Write> CrcWriter<W> {
    pub(crate) fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: crc32fast::Hasher::new(),
        }
    }

    /// Append the CRC32 of everything written so far and return the inner writer, not flushed.
    pub(crate) fn finish(mut self) -> std::io::Result<W> {
        self.inner
            .write_all(&self.hasher.finalize().to_le_bytes())?;
        Ok(self.inner)
    }
}

impl<W: Write> Write for CrcWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// A writer that records the byte length and per-block CRC32s (`BLOCK_BYTES` each) of every byte
/// `inner` accepted.
pub(crate) struct BlockCrcWriter<W> {
    inner: W,
    name: String,
    block_bytes: usize,
    file_len: u64,
    filled: usize,
    hasher: crc32fast::Hasher,
    block_crcs: Vec<u32>,
}

impl<W: Write> BlockCrcWriter<W> {
    pub(crate) fn new(inner: W, name: impl Into<String>) -> Self {
        Self::with_block_bytes(inner, name, BLOCK_BYTES)
    }

    fn with_block_bytes(inner: W, name: impl Into<String>, block_bytes: usize) -> Self {
        Self {
            inner,
            name: name.into(),
            block_bytes,
            file_len: 0,
            filled: 0,
            hasher: crc32fast::Hasher::new(),
            block_crcs: Vec::new(),
        }
    }

    fn feed(&mut self, mut bytes: &[u8]) {
        self.file_len += bytes.len() as u64;
        while !bytes.is_empty() {
            let take = (self.block_bytes - self.filled).min(bytes.len());
            self.hasher.update(&bytes[..take]);
            self.filled += take;
            bytes = &bytes[take..];
            if self.filled == self.block_bytes {
                self.block_crcs
                    .push(std::mem::take(&mut self.hasher).finalize());
                self.filled = 0;
            }
        }
    }

    /// Finalize the trailing partial block (if any) and return `(inner, FileChecksums)`.
    pub(crate) fn finish(mut self) -> (W, FileChecksums) {
        if self.filled > 0 {
            self.block_crcs.push(self.hasher.finalize());
        }
        let crcs = FileChecksums {
            name: self.name,
            file_len: self.file_len,
            block_crcs: self.block_crcs,
        };
        (self.inner, crcs)
    }
}

impl<W: Write> Write for BlockCrcWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.feed(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Sidecar file name inside a generation directory.
pub const CHECKSUMS_FILE: &str = "checksums.bin";
/// Checksummed block size in bytes.
pub const BLOCK_BYTES: usize = 64 * 1024;
/// Files of a segment directory covered by the sidecar, in scrub order (absent files are skipped).
pub const COVERED_FILES: [&str; 5] = [
    "segment.bin",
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

impl FileChecksums {
    /// # Errors
    /// `CorruptIndex` when `len` is not the recorded file length.
    pub(crate) fn check_len(&self, len: u64) -> Result<()> {
        if len != self.file_len {
            return Err(UltrafineError::CorruptIndex(format!(
                "{} is {len} bytes, {CHECKSUMS_FILE} recorded {}",
                self.name, self.file_len
            )));
        }
        Ok(())
    }

    /// Compare block `block` of the file's bytes `file`, which have the recorded length.
    ///
    /// # Errors
    /// `CorruptIndex` naming the block when its CRC32 differs.
    pub(crate) fn check_block(&self, file: &[u8], block_bytes: usize, block: usize) -> Result<()> {
        let start = block * block_bytes;
        let bytes = &file[start..file.len().min(start + block_bytes)];
        if crc32fast::hash(bytes) != self.block_crcs[block] {
            return Err(self.bad_block(block));
        }
        Ok(())
    }

    fn bad_block(&self, block: usize) -> UltrafineError {
        UltrafineError::CorruptIndex(format!(
            "{} block {block} fails its CRC32 in {CHECKSUMS_FILE}",
            self.name
        ))
    }
}

/// Parsed `checksums.bin`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChecksumTable {
    pub block_bytes: usize,
    pub files: Vec<FileChecksums>,
}

impl ChecksumTable {
    /// The entry of file `name` and the block size.
    ///
    /// # Errors
    /// `CorruptIndex` when the table has no such file.
    pub(crate) fn file(&self, name: &str) -> Result<(&FileChecksums, usize)> {
        self.files
            .iter()
            .find(|f| f.name == name)
            .map(|f| (f, self.block_bytes))
            .ok_or_else(|| corrupt(format!("{name} is not covered")))
    }

    /// The bytes of file `name` of `gen_dir`, every block compared.
    ///
    /// # Errors
    /// `CorruptIndex` when the table has no such file or the bytes are not those it records; `Io`.
    pub(crate) fn read_file(&self, gen_dir: &Path, name: &str) -> Result<Vec<u8>> {
        let (expected, block_bytes) = self.file(name)?;
        let bytes = fs::read(gen_dir.join(name))?;
        expected.check_len(bytes.len() as u64)?;
        (0..expected.block_crcs.len())
            .try_for_each(|b| expected.check_block(&bytes, block_bytes, b))?;
        Ok(bytes)
    }
}

fn blocks_for(len: u64, block_bytes: usize) -> usize {
    len.div_ceil(block_bytes as u64) as usize
}

fn corrupt(msg: impl Into<String>) -> UltrafineError {
    UltrafineError::CorruptIndex(format!("checksums.bin: {}", msg.into()))
}

/// Read `path` sequentially and return the CRC32 of each `block_bytes` block.
#[cfg(any(test, feature = "__internals"))]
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

/// Durably write `checksums.bin` in `gen_dir` from precomputed per-file block CRCs (ordered to
/// match [`COVERED_FILES`]) and return the table. The caller syncs the directory.
pub(crate) fn write_checksums_table(
    gen_dir: &Path,
    mut files: Vec<FileChecksums>,
) -> Result<ChecksumTable> {
    files.sort_by_key(|f| {
        COVERED_FILES
            .iter()
            .position(|&c| c == f.name)
            .expect("covered file name")
    });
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
        crate::disk::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
    }
    fs::rename(&tmp, &target)?;
    Ok(ChecksumTable {
        block_bytes: BLOCK_BYTES,
        files,
    })
}

/// Hash every present [`COVERED_FILES`] entry of `gen_dir` and durably write the sidecar
/// (temp file + `sync_all` + rename). The caller syncs the directory.
#[cfg(any(test, feature = "__internals"))]
pub fn write_checksums(gen_dir: &Path) -> Result<()> {
    let mut files = Vec::new();
    for name in COVERED_FILES {
        let path = gen_dir.join(name);
        if path.exists() {
            files.push(hash_file_blocks(&path, BLOCK_BYTES)?);
        }
    }
    write_checksums_table(gen_dir, files).map(drop)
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

/// Parse the sidecar of `gen_dir`.
///
/// # Errors
/// `CorruptIndex` when it is missing or damaged; `Io` when it cannot be read.
pub fn read_checksums(gen_dir: &Path) -> Result<ChecksumTable> {
    let bytes = fs::read(gen_dir.join(CHECKSUMS_FILE)).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => corrupt("missing"),
        _ => e.into(),
    })?;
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
        if !COVERED_FILES.contains(&name.as_str()) {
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
    Ok(ChecksumTable { block_bytes, files })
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

    /// Check the final partial block. Pre: the caller read exactly `expected.file_len` bytes
    /// (it checks the file length against the table first), so every recorded block was read.
    ///
    /// # Errors
    /// `CorruptIndex` naming the first block whose CRC32 differs.
    pub(crate) fn finish(mut self) -> Result<()> {
        let Some(expected) = self.expected else {
            return Ok(());
        };
        if self.filled > 0 {
            self.end_block(expected);
        }
        if let Some(block) = self.first_bad {
            return Err(expected.bad_block(block));
        }
        debug_assert_eq!(self.block, expected.block_crcs.len(), "{}", expected.name);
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
/// `CorruptIndex` when the file length differs from the recorded one; `Io` (including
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
    expected.check_len(len)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Accepts at most 3 bytes a call.
    struct Short(Vec<u8>);

    impl Write for Short {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = buf.len().min(3);
            self.0.extend_from_slice(&buf[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Bytes that the inner writer refused are hashed once, when they are offered again, and all
    /// four CRC bytes follow the body.
    #[test]
    fn crc_writer_hashes_what_the_inner_writer_accepted() {
        let body = b"0123456789";
        let mut w = BufWriter::new(CrcWriter::new(Short(Vec::new())));
        w.write_all(body).unwrap();
        w.flush().unwrap();
        let got = w.into_inner().map_err(drop).unwrap().finish().unwrap().0;
        let crc = crc32fast::hash(body).to_le_bytes();
        assert_eq!(got, [&body[..], &crc].concat());
    }

    /// Streaming `BlockCrcWriter` agrees with `hash_file_blocks` and `write_checksums` across
    /// empty files, sub-block files, exact block multiples, multi-block tails, short writes, and
    /// out-of-order table registration.
    #[test]
    fn block_crc_writer_matches_disk_rehash_at_boundaries() {
        for &len in &[0usize, 1, 7, 16, 17, 32, 33, 65] {
            let body: Vec<u8> = (0..len).map(|i| (i * 37 + 13) as u8).collect();
            let mut w = BlockCrcWriter::with_block_bytes(Short(Vec::new()), "exact_i16.bin", 16);
            w.write_all(&body).unwrap();
            w.flush().unwrap();
            let (out, crcs) = w.finish();
            assert_eq!(out.0, body);
            assert_eq!(crcs.file_len, len as u64);
            let expected: Vec<u32> = body.chunks(16).map(crc32fast::hash).collect();
            assert_eq!(crcs.block_crcs, expected, "len {len}");
        }

        let tmp = tempfile::TempDir::new().unwrap();
        let mut streamed = Vec::new();
        for (name, len) in [
            ("sparse.bin", 123usize),
            ("exact_i16.bin", BLOCK_BYTES * 2),
            ("payloads.bin", BLOCK_BYTES + 17),
            ("index.ufv", 0),
            ("segment.bin", 42),
        ] {
            let data: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(29) ^ 0x5a) as u8)
                .collect();
            let path = tmp.path().join(name);
            let mut w = BufWriter::new(BlockCrcWriter::new(File::create(&path).unwrap(), name));
            w.write_all(&data).unwrap();
            w.flush().unwrap();
            let (_, crcs) = w.into_inner().ok().unwrap().finish();
            streamed.push(crcs);
        }
        let table = write_checksums_table(tmp.path(), streamed).unwrap();
        let streamed_bytes = fs::read(tmp.path().join(CHECKSUMS_FILE)).unwrap();
        write_checksums(tmp.path()).unwrap();
        let rehashed_bytes = fs::read(tmp.path().join(CHECKSUMS_FILE)).unwrap();
        assert_eq!(streamed_bytes, rehashed_bytes);
        assert_eq!(read_checksums(tmp.path()).unwrap(), table);
    }
}
