//! Compaction: gathering live slots into a fresh index.

use super::VerifiedIndex;
use super::exact::{ExactStore, open_exact_file};
use super::rows::QuantRows;
use super::ufv;
use super::ufv::{temp_sibling_path, write_ufv_file};
use crate::disk::checksum::{BlockCrcWriter, FileChecksums};
use crate::error::Result;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;

/// The number of the part holding global slot `slot` and its slot within that part (`bases` as in
/// [`VerifiedIndex::gather_in_memory`]).
#[inline]
fn locate(bases: &[usize], slot: usize) -> (usize, usize) {
    let p = bases.partition_point(|&b| b <= slot) - 1;
    (p, slot - bases[p])
}

impl VerifiedIndex {
    /// Append every row of `src`, an index of the same dimension, without re-quantizing: the
    /// result equals [`Self::push_i16_batch`] of its exact rows. Runs on the calling thread. Pre:
    /// the caller compared the mapped rows of `src` ([`Self::check_exact_blocks`]).
    pub(crate) fn append_index(&mut self, src: &Self) {
        debug_assert_eq!(self.logical_dim, src.logical_dim);
        let start = self.n_docs;
        self.rows.grow(src.n_docs);
        self.rows.tail_mut(start).copy(0, &src.rows, 0..src.n_docs);
        if let ExactStore::Memory(rows) = &src.exact {
            self.finish_append(rows);
            return;
        }
        let mut rows = Vec::with_capacity(src.n_docs * src.padded_dim);
        let mut scratch = vec![0i16; src.padded_dim];
        for slot in 0..src.n_docs {
            rows.extend_from_slice(src.exact_doc_slice(slot, &mut scratch));
        }
        self.finish_append(&rows);
    }

    /// The quantized rows `live_slots` of `parts` laid end to end (part `i` holds global slots
    /// `bases[i]..bases[i] + parts[i].len()`), copied: quantization parameters are per row, so
    /// no row is re-quantized. Pre: one `padded_dim`, `bases[0] == 0` and
    /// contiguous, `live_slots` distinct and below the total length, in any order.
    fn gather_quantized(parts: &[&Self], bases: &[usize], live_slots: &[usize]) -> QuantRows {
        let mut rows = QuantRows::zeroed(parts[0].n_blocks, live_slots.len())
            .expect("memory for the gathered rows");
        let mut out = rows.tail_mut(0);
        let mut i = 0;
        while i < live_slots.len() {
            let (p, from) = locate(bases, live_slots[i]);
            let src = parts[p];
            let most = (live_slots.len() - i).min(src.n_docs - from);
            let next = live_slots[i..i + most]
                .windows(2)
                .take_while(|w| w[1] == w[0] + 1);
            let run = 1 + next.count();
            out.copy(i, &src.rows, from..from + run);
            i += run;
        }
        rows
    }

    /// One in-memory index of the rows `live_slots` of `parts` (laid out as in
    /// [`Self::gather_quantized`]), without re-quantizing.
    pub(crate) fn gather_in_memory(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
    ) -> Result<Self> {
        let first = parts[0];
        let rows = Self::gather_quantized(parts, bases, live_slots);
        let mut exact_buf = Vec::with_capacity(live_slots.len() * first.padded_dim);
        let mut scratch = vec![0i16; first.padded_dim];
        let mut exact: Vec<_> = parts.iter().map(|p| p.row_copier()).collect();
        for &slot in live_slots {
            let (p, s) = locate(bases, slot);
            exact_buf.extend_from_slice(exact[p].row(s, &mut scratch)?);
        }
        Ok(Self {
            logical_dim: first.logical_dim,
            padded_dim: first.padded_dim,
            n_blocks: first.n_blocks,
            n_docs: live_slots.len(),
            rows,
            max_rd: OnceLock::new(),
            exact: ExactStore::Memory(exact_buf),
        })
    }

    /// Write the rows `live_slots` of `parts` (laid out as in [`Self::gather_quantized`]) to
    /// `out_dir` (`index.ufv` + `exact_i16.bin`, each by temp file + `sync_all` + rename) with
    /// `O(padded_dim)` exact-row scratch and no re-quantization, returning the gathered rows and
    /// per-block CRC32s of both files.
    pub(crate) fn write_gathered(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        out_dir: &Path,
    ) -> Result<(QuantRows, [FileChecksums; 2])> {
        let first = parts[0];
        fs::create_dir_all(out_dir)?;
        let rows = Self::gather_quantized(parts, bases, live_slots);
        let ufv_crcs = write_ufv_file(
            &out_dir.join("index.ufv"),
            first.logical_dim,
            first.padded_dim,
            &rows,
        )?;
        let exact_path = out_dir.join("exact_i16.bin");
        let exact_tmp = temp_sibling_path(&exact_path);
        let exact_crcs = {
            let ef = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&exact_tmp)?;
            let mut ew =
                BufWriter::with_capacity(4 * 1024 * 1024, BlockCrcWriter::new(ef, "exact_i16.bin"));
            let mut scratch = vec![0i16; first.padded_dim];
            let mut exact: Vec<_> = parts.iter().map(|p| p.row_copier()).collect();
            for &slot in live_slots {
                let (p, s) = locate(bases, slot);
                ufv::write_le_slice(&mut ew, exact[p].row(s, &mut scratch)?)?;
            }
            ew.flush()?;
            let (file, crcs) = ew.into_inner().ok().expect("flushed BufWriter").finish();
            crate::disk::durable::sync_all(&file)?;
            crcs
        };
        fs::rename(&exact_tmp, &exact_path)?;
        Ok((rows, [ufv_crcs, exact_crcs]))
    }

    /// [`Self::write_gathered`], then the written index, its exact rows mapped when `use_mmap`,
    /// along with per-block CRC32s of `index.ufv` and `exact_i16.bin`.
    pub(crate) fn gather_to_dir(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        out_dir: &Path,
        use_mmap: bool,
    ) -> Result<(Self, [FileChecksums; 2])> {
        let first = parts[0];
        let n_live = live_slots.len();
        let (rows, crcs) = Self::write_gathered(parts, bases, live_slots, out_dir)?;
        let expected_exact_bytes = n_live * first.padded_dim * 2;
        let exact = open_exact_file(
            out_dir.join("exact_i16.bin"),
            n_live,
            expected_exact_bytes,
            use_mmap,
            None,
        )?;
        Ok((
            Self {
                logical_dim: first.logical_dim,
                padded_dim: first.padded_dim,
                n_blocks: first.n_blocks,
                n_docs: n_live,
                rows,
                max_rd: OnceLock::new(),
                exact,
            },
            crcs,
        ))
    }
}
