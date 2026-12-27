//! Reads a directory written by `VerifiedIndex::save` and copies it to a store.
//!
//! `index.ufv` is little-endian: a 44-byte header, the `INT8` columns, then one `u32`, one `u32`
//! and one `u64` per row. The `u64` is the squared norm of the row's `INT16` codes. Version 4
//! (0.4.x) ends with the CRC32 of everything before it; version 3 (0.2.x, 0.3.x) has no checksum.
//! `exact_i16.bin` holds the `INT16` codes, row by row, padded with zeros to a multiple of 32.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use ultrafine_vec::{
    Durability, ExactRecord, ExactVector, Metric, RecordId, S_REF, VerifiedStore, VerifyReport,
};

use crate::{PAGE, Result, at, ensure, refused};

const MAGIC: &[u8; 8] = b"UFV3\0\0\0\0";
const HEADER_LEN: usize = 44;
const BLOCK: usize = 32;
const TILE: usize = 16;
/// Files of a store's generation directory, which also has an `index.ufv`.
const STORE_FILES: [&str; 3] = ["store_state.bin", "checksums.bin", "payloads.bin"];
/// Norm 1 in Q20.20.
const UNIT_NORM_Q20: u64 = 1 << 20;

/// A saved index whose `index.ufv` was read and checked.
pub(crate) struct SavedIndex {
    exact: PathBuf,
    dim: usize,
    padded_dim: usize,
    /// Squared norm of the codes of each row.
    norms_sq: Vec<u64>,
}

impl SavedIndex {
    /// `None` if `src` holds a store or no index.
    pub(crate) fn open(src: &Path) -> Result<Option<Self>> {
        let path = src.join("index.ufv");
        if src.join("manifest.json").exists() || !path.exists() {
            return Ok(None);
        }
        if STORE_FILES.iter().any(|name| src.join(name).exists()) {
            return refused(format!(
                "'{}' is part of a store; give the store directory above it, which has a \
                 manifest.json",
                src.display()
            ));
        }
        let damaged = |what: &str| refused(format!("'{}' is damaged: {what}", path.display()));
        let file = File::open(&path).map_err(at(&path))?;
        let len = file.metadata().map_err(at(&path))?.len();
        let mut r = Hashed {
            inner: BufReader::with_capacity(1 << 20, file),
            hasher: crc32fast::Hasher::new(),
        };
        if len < HEADER_LEN as u64 {
            return damaged("it ends inside the header");
        }
        let mut header = [0; HEADER_LEN];
        r.read_exact(&mut header).map_err(at(&path))?;
        let u32_at = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().expect("4 bytes"));
        let u64_at = |i: usize| u64::from_le_bytes(header[i..i + 8].try_into().expect("8 bytes"));
        if &header[..8] != MAGIC {
            return damaged("it does not start as an index file does");
        }
        let trailer = match u32_at(8) {
            3 => 0,
            4 => 4,
            version => {
                return refused(format!(
                    "'{}' has version {version}; this tool converts indexes of version 3 (0.2.x, \
                     0.3.x) and 4 (0.4.x)",
                    path.display()
                ));
            }
        };
        let (dim, padded_dim, rows) = (u32_at(12) as usize, u32_at(16) as usize, u64_at(20));
        if dim == 0
            || padded_dim != dim.next_multiple_of(BLOCK)
            || (u32_at(28), u32_at(32)) != (BLOCK as u32, TILE as u32)
            || u64_at(36) != S_REF as u64
        {
            return damaged("the header has values that no release writes");
        }
        // Per tile and block: 32 codes, a zero point and a step for each of 16 rows.
        let blocks = (padded_dim / BLOCK) as u128;
        let cells = u128::from(rows).div_ceil(TILE as u128) * blocks * (TILE * (BLOCK + 4)) as u128;
        let before_norms = HEADER_LEN as u128 + cells + u128::from(rows) * 8;
        if before_norms + u128::from(rows) * 8 + trailer != u128::from(len) {
            return damaged(&format!(
                "{len} bytes do not fit {rows} rows of dimension {dim}"
            ));
        }
        // The file has 8 bytes per row, so `rows` is below its length.
        let mut skip = before_norms as u64 - HEADER_LEN as u64;
        let mut buf = vec![0; 1 << 20];
        while skip > 0 {
            let n = skip.min(buf.len() as u64) as usize;
            r.read_exact(&mut buf[..n]).map_err(at(&path))?;
            skip -= n as u64;
        }
        let mut norms = vec![0; rows as usize * 8];
        r.read_exact(&mut norms).map_err(at(&path))?;
        if trailer > 0 {
            let mut crc = [0; 4];
            r.inner.read_exact(&mut crc).map_err(at(&path))?;
            if u32::from_le_bytes(crc) != r.hasher.finalize() {
                return damaged("its checksum does not match");
            }
        }
        let (norms, _) = norms.as_chunks::<8>();
        Ok(Some(Self {
            exact: src.join("exact_i16.bin"),
            dim,
            padded_dim,
            norms_sq: norms.iter().map(|b| u64::from_le_bytes(*b)).collect(),
        }))
    }

    /// Calls `f` with the first row number and the vectors of every batch of rows, in order.
    fn for_each_batch(
        &self,
        mut f: impl FnMut(usize, Vec<ExactVector>) -> Result<()>,
    ) -> Result<()> {
        let path = &self.exact;
        let file = File::open(path).map_err(at(path))?;
        let len = file.metadata().map_err(at(path))?.len();
        let row_len = self.padded_dim * 2;
        if u128::from(len) != self.norms_sq.len() as u128 * row_len as u128 {
            return refused(format!(
                "'{}' is damaged: {len} bytes do not fit {} rows of dimension {}",
                path.display(),
                self.norms_sq.len(),
                self.dim
            ));
        }
        let mut r = BufReader::with_capacity(1 << 20, file);
        let mut bytes = vec![0; row_len];
        let mut first = 0;
        for norms_sq in self.norms_sq.chunks(PAGE) {
            let mut batch = Vec::with_capacity(norms_sq.len());
            for (i, &norm_sq) in norms_sq.iter().enumerate() {
                r.read_exact(&mut bytes).map_err(at(path))?;
                let (codes, _) = bytes.as_chunks::<2>();
                let mut codes: Vec<i16> = codes.iter().map(|b| i16::from_le_bytes(*b)).collect();
                batch.push(self.vector(first + i, &mut codes, norm_sq)?);
            }
            let n = batch.len();
            f(first, batch)?;
            first += n;
        }
        Ok(())
    }

    /// The vector of `row`, whose padded codes are `codes`.
    fn vector(&self, row: usize, codes: &mut Vec<i16>, norm_sq: u64) -> Result<ExactVector> {
        let sum: u64 = codes.iter().map(|&c| i64::from(c).pow(2) as u64).sum();
        if sum != norm_sq || codes[self.dim..].iter().any(|&c| c != 0) {
            return refused(format!(
                "'{}' is damaged: row {row} does not match index.ufv",
                self.exact.display()
            ));
        }
        // Rounding moves the norm of a unit vector by at most `sqrt(dim) / 2`.
        let slack = (self.dim as u64).isqrt() / 2 + 2;
        let unit = S_REF as u64;
        let range = unit.saturating_sub(slack).pow(2)..=(unit + slack - 1).pow(2);
        if sum != 0 && !range.contains(&sum) {
            return refused(format!(
                "row {row} is not a unit vector, so its scores are not cosines: an index of 0.3.0 \
                 or earlier, or one made from INT16 codes, holds vectors as they were given. \
                 Build a store from the original vectors"
            ));
        }
        codes.truncate(self.dim);
        Ok(ExactVector {
            codes: std::mem::take(codes),
            norm_q20: if sum == 0 { 0 } else { UNIT_NORM_Q20 },
        })
    }

    /// Writes a cosine store to `dir`, which must be empty, and compares it with the index.
    /// Returns the number of records.
    pub(crate) fn copy(&self, dir: &Path) -> Result<usize> {
        let store = VerifiedStore::options()
            .dim(Some(self.dim))
            .metric(Metric::Cosine)
            .durability(Durability::Manual)
            .create(dir)?;
        self.for_each_batch(|first, batch| {
            let records = (first as u64..).zip(batch);
            store.upsert_exact(records.map(|(id, v)| ExactRecord::new(id, v)).collect())?;
            Ok(())
        })?;
        store.checkpoint()?;
        store.close()?;
        self.check(dir)?;
        Ok(self.norms_sq.len())
    }

    fn check(&self, dir: &Path) -> Result<()> {
        let report: VerifyReport = VerifiedStore::verify_dir(dir)?;
        ensure(report.is_ok(), || format!("damaged files: {report:?}"))?;
        let store = VerifiedStore::options().open_readonly(dir)?;
        let (rows, stored) = (self.norms_sq.len(), store.len());
        ensure(rows == stored, || format!("{rows} rows, {stored} stored"))?;
        ensure(
            store.dim() == Some(self.dim) && store.metric() == Metric::Cosine,
            || "dimension or metric differs".to_owned(),
        )?;
        let mut cursor = None;
        self.for_each_batch(|first, batch| {
            let page = store.list_page(None, PAGE, cursor, true)?;
            cursor = page.next;
            let ids = page.records.iter().map(|r| r.id);
            let rows = first as u64..(first + batch.len()) as u64;
            ensure(ids.eq(rows.map(RecordId::from)), || {
                format!("the ids from row {first} on differ")
            })?;
            let vectors = page.vectors.expect("requested with vectors");
            ensure(vectors == batch, || {
                format!("the vectors from row {first} on differ")
            })
        })
    }
}

/// Hashes every byte read through it.
struct Hashed<R> {
    inner: R,
    hasher: crc32fast::Hasher,
}

impl<R: Read> Read for Hashed<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    #[test]
    fn the_check_finds_every_kind_of_difference() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("old");
        let docs: Vec<f32> = (1..=40).map(|i| (i * i % 17) as f32).collect();
        let saved = ultrafine_vec_v1::VerifiedIndex::from_f32_in_memory(4, &docs).unwrap();
        saved.save(&src).unwrap();
        let index = SavedIndex::open(&src).unwrap().unwrap();
        let checked = |name: &str, tamper: &dyn Fn(&VerifiedStore)| {
            let dir = tmp.path().join(name);
            index.copy(&dir).unwrap();
            let store = VerifiedStore::options().load(&dir).unwrap();
            tamper(&store);
            store.checkpoint().unwrap();
            store.close().unwrap();
            match index.check(&dir) {
                Err(Error::Check(message)) => message,
                other => panic!("expected a difference, got {other:?}"),
            }
        };
        let last = index.norms_sq.len() as u64 - 1;
        let vector = |store: &VerifiedStore, id: u64| {
            let page = store.list_page(None, PAGE, None, true).unwrap();
            page.vectors.unwrap()[id as usize].clone()
        };
        assert!(
            checked("deleted", &|s| {
                s.delete(&[RecordId::from(last)]).unwrap();
            })
            .contains("stored")
        );
        assert!(
            checked("renamed", &|s| {
                let v = vector(s, last);
                s.delete(&[RecordId::from(last)]).unwrap();
                s.upsert_exact(vec![ExactRecord::new(last + 1, v)]).unwrap();
            })
            .contains("ids")
        );
        assert!(
            checked("changed", &|s| {
                let v = vector(s, 0);
                s.upsert_exact(vec![ExactRecord::new(last, v)]).unwrap();
            })
            .contains("vectors")
        );
    }
}
