//! Compaction: gathering live slots into a fresh index.

use super::VerifiedIndex;
use super::exact::{ExactStore, open_exact_file};
use super::rows::QuantRows;
use super::ufv;
use super::ufv::{temp_sibling_path, write_ufv_file};
use crate::error::Result;
use crate::threads::Threads;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;

/// The part holding global slot `slot` and its slot within that part (`bases` as in
/// [`VerifiedIndex::gather_in_memory`]).
#[inline]
fn locate<'a>(
    parts: &[&'a VerifiedIndex],
    bases: &[usize],
    slot: usize,
) -> (&'a VerifiedIndex, usize) {
    let p = bases.partition_point(|&b| b <= slot) - 1;
    (parts[p], slot - bases[p])
}

impl VerifiedIndex {
    /// Append every row of `src`, an index of the same dimension, without re-quantizing: the
    /// result equals [`Self::push_i16_batch`] of its exact rows. Runs on the calling thread.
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
    fn gather_quantized(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        threads: Threads,
    ) -> QuantRows {
        let mut rows = QuantRows::zeroed(parts[0].n_blocks, live_slots.len())
            .expect("no more rows than the parts hold");
        rows.tail_mut(0).for_each_piece(threads, |first, mut out| {
            let slots = &live_slots[first..first + out.len()];
            let mut i = 0;
            while i < slots.len() {
                let (src, from) = locate(parts, bases, slots[i]);
                let most = (slots.len() - i).min(src.n_docs - from);
                let next = slots[i..i + most]
                    .windows(2)
                    .take_while(|w| w[1] == w[0] + 1);
                let run = 1 + next.count();
                out.copy(i, &src.rows, from..from + run);
                i += run;
            }
        });
        rows
    }

    /// Compact live slots into a new in-memory `VerifiedIndex` without re-quantizing.
    ///
    /// # Errors
    /// `OutOfBoundsId` / `DuplicateAllowedId` for a slot `>= len()` or a repeated slot.
    pub fn compact_in_memory(&self, live_slots: &[usize]) -> Result<Self> {
        self.validate_allowed_ids(live_slots)?;
        Self::gather_in_memory(&[self], &[0], live_slots, None)
    }

    /// One in-memory index of the rows `live_slots` of `parts` (laid out as in
    /// [`Self::gather_quantized`]), without re-quantizing.
    pub(crate) fn gather_in_memory(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        threads: Threads,
    ) -> Result<Self> {
        let first = parts[0];
        let rows = Self::gather_quantized(parts, bases, live_slots, threads);
        let mut exact_buf = Vec::with_capacity(live_slots.len() * first.padded_dim);
        let mut scratch = vec![0i16; first.padded_dim];
        for &slot in live_slots {
            let (src, s) = locate(parts, bases, slot);
            exact_buf.extend_from_slice(src.exact_doc_slice(s, &mut scratch));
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

    /// Stream-compact live slots directly into `out_dir` (`index.ufv` + `exact_i16.bin`) using
    /// `O(padded_dim)` exact-vector scratch RAM and zero re-quantization.
    ///
    /// # Errors
    /// As [`Self::compact_in_memory`]; `Io` when a file cannot be written, synced or renamed.
    pub fn compact_streaming_to_dir(
        &self,
        live_slots: &[usize],
        out_dir: &Path,
        use_mmap: bool,
    ) -> Result<Self> {
        self.validate_allowed_ids(live_slots)?;
        Self::gather_to_dir(&[self], &[0], live_slots, out_dir, use_mmap, None)
    }

    /// Write the rows `live_slots` of `parts` (laid out as in [`Self::gather_quantized`]) to
    /// `out_dir` (`index.ufv` + `exact_i16.bin`, each by temp file + `sync_all` + rename) with
    /// `O(padded_dim)` exact-row scratch and no re-quantization.
    pub(crate) fn write_gathered(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        out_dir: &Path,
        threads: Threads,
    ) -> Result<QuantRows> {
        let first = parts[0];
        fs::create_dir_all(out_dir)?;
        let rows = Self::gather_quantized(parts, bases, live_slots, threads);
        write_ufv_file(
            &out_dir.join("index.ufv"),
            first.logical_dim,
            first.padded_dim,
            &rows,
        )?;
        let exact_path = out_dir.join("exact_i16.bin");
        let exact_tmp = temp_sibling_path(&exact_path);
        {
            let ef = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&exact_tmp)?;
            let mut ew = BufWriter::with_capacity(4 * 1024 * 1024, ef);
            let mut scratch = vec![0i16; first.padded_dim];
            for &slot in live_slots {
                let (src, s) = locate(parts, bases, slot);
                ufv::write_le_slice(&mut ew, src.exact_doc_slice(s, &mut scratch))?;
            }
            ew.flush()?;
            crate::disk::durable::sync_all(&ew.into_inner().expect("flushed BufWriter"))?;
        }
        fs::rename(&exact_tmp, &exact_path)?;
        Ok(rows)
    }

    /// [`Self::write_gathered`], then the written index, its exact rows mapped when `use_mmap`.
    pub(crate) fn gather_to_dir(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        out_dir: &Path,
        use_mmap: bool,
        threads: Threads,
    ) -> Result<Self> {
        let first = parts[0];
        let n_live = live_slots.len();
        let rows = Self::write_gathered(parts, bases, live_slots, out_dir, threads)?;
        let expected_exact_bytes = n_live * first.padded_dim * 2;
        let exact = open_exact_file(
            out_dir.join("exact_i16.bin"),
            n_live,
            expected_exact_bytes,
            use_mmap,
        )?;
        Ok(Self {
            logical_dim: first.logical_dim,
            padded_dim: first.padded_dim,
            n_blocks: first.n_blocks,
            n_docs: n_live,
            rows,
            max_rd: OnceLock::new(),
            exact,
        })
    }
}
