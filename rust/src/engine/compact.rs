//! Compaction: gathering live slots into a fresh index.

use super::VerifiedIndex;
use super::build::{BULK_PAR_MIN_DOCS, huge_vec};
use super::exact::{ExactStore, open_exact_file};
use super::ufv;
use super::ufv::{temp_sibling_path, write_ufv3_file};
use crate::error::Result;
use crate::simd::{QUADS_PER_BLOCK, TILE_BLOCK_BYTES, TILE_DOCS, tile_code_offset};
use crate::threads::{Threads, fan_out};
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;

pub(crate) struct CompactedTiles {
    n_tiles: usize,
    tile_codes: Vec<i8>,
    tile_zps: Vec<i16>,
    tile_steps: Vec<u16>,
    r_l2: Vec<u32>,
    d_hat_l2: Vec<u32>,
    u_sq: Vec<u64>,
}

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

/// Copy the quantized codes and block parameters of row `slot` of `src` into lane `lane` of one
/// tile.
#[inline]
fn copy_lane(
    src: &VerifiedIndex,
    slot: usize,
    lane: usize,
    dst_tc: &mut [i8],
    dst_tz: &mut [i16],
    dst_ts: &mut [u16],
) {
    let n_blocks = src.n_blocks;
    let (old_tile, old_lane) = (slot / TILE_DOCS, slot % TILE_DOCS);
    for b in 0..n_blocks {
        let old_meta = (old_tile * n_blocks + b) * TILE_DOCS + old_lane;
        let new_meta = b * TILE_DOCS + lane;
        dst_tz[new_meta] = src.tile_zps[old_meta];
        dst_ts[new_meta] = src.tile_steps[old_meta];
        for g in 0..QUADS_PER_BLOCK {
            let src_off = tile_code_offset(old_tile, n_blocks, b, old_lane, g);
            let dst_off = tile_code_offset(0, n_blocks, b, lane, g);
            dst_tc[dst_off..dst_off + 4].copy_from_slice(&src.tile_codes[src_off..src_off + 4]);
        }
    }
}

impl VerifiedIndex {
    /// Append every row of `src`, an index of the same dimension, without re-quantizing: the
    /// result equals [`Self::push_i16_batch`] of its exact rows. Runs on the calling thread.
    pub(crate) fn append_index(&mut self, src: &Self) {
        debug_assert_eq!(self.logical_dim, src.logical_dim);
        let start = self.n_docs;
        self.grow_quantized(start + src.n_docs);
        let code_stride = self.n_blocks * TILE_BLOCK_BYTES;
        let meta_stride = self.n_blocks * TILE_DOCS;
        if start.is_multiple_of(TILE_DOCS) {
            let tile = start / TILE_DOCS;
            self.tile_codes[tile * code_stride..].copy_from_slice(&src.tile_codes);
            self.tile_zps[tile * meta_stride..].copy_from_slice(&src.tile_zps);
            self.tile_steps[tile * meta_stride..].copy_from_slice(&src.tile_steps);
        } else {
            for slot in 0..src.n_docs {
                let (tile, lane) = ((start + slot) / TILE_DOCS, (start + slot) % TILE_DOCS);
                copy_lane(
                    src,
                    slot,
                    lane,
                    &mut self.tile_codes[tile * code_stride..(tile + 1) * code_stride],
                    &mut self.tile_zps[tile * meta_stride..(tile + 1) * meta_stride],
                    &mut self.tile_steps[tile * meta_stride..(tile + 1) * meta_stride],
                );
            }
        }
        self.r_l2[start..].copy_from_slice(&src.r_l2);
        self.d_hat_l2[start..].copy_from_slice(&src.d_hat_l2);
        self.u_sq[start..].copy_from_slice(&src.u_sq);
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
    /// `bases[i]..bases[i] + parts[i].len()`), copied lane by lane: quantization parameters
    /// are per row, so no row is re-quantized. Pre: one `padded_dim`, `bases[0] == 0` and
    /// contiguous, `live_slots` distinct and below the total length, in any order.
    fn gather_quantized(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        threads: Threads,
    ) -> CompactedTiles {
        let n_live = live_slots.len();
        let n_tiles = n_live.div_ceil(TILE_DOCS);
        let n_blocks = parts[0].n_blocks;
        let code_stride = n_blocks * TILE_BLOCK_BYTES;
        let meta_stride = n_blocks * TILE_DOCS;
        let mut tile_codes = huge_vec(n_tiles * code_stride, 0i8);
        let mut tile_zps = huge_vec(n_tiles * meta_stride, 0i16);
        let mut tile_steps = huge_vec(n_tiles * meta_stride, 1u16);
        let mut r_l2 = vec![0u32; n_live];
        let mut d_hat_l2 = vec![0u32; n_live];
        let mut u_sq = vec![0u64; n_live];

        let compact_tile = |old_chunk: &[usize],
                            dst_tc: &mut [i8],
                            dst_tz: &mut [i16],
                            dst_ts: &mut [u16],
                            dst_r: &mut [u32],
                            dst_dh: &mut [u32],
                            dst_u: &mut [u64]| {
            let (src, first) = locate(parts, bases, old_chunk[0]);
            let aligned_run = old_chunk.len() == TILE_DOCS
                && first.is_multiple_of(TILE_DOCS)
                && first + TILE_DOCS <= src.n_docs
                && old_chunk.windows(2).all(|w| w[1] == w[0] + 1);
            if aligned_run {
                let old_tile = first / TILE_DOCS;
                dst_tc.copy_from_slice(
                    &src.tile_codes[old_tile * code_stride..(old_tile + 1) * code_stride],
                );
                dst_tz.copy_from_slice(
                    &src.tile_zps[old_tile * meta_stride..(old_tile + 1) * meta_stride],
                );
                dst_ts.copy_from_slice(
                    &src.tile_steps[old_tile * meta_stride..(old_tile + 1) * meta_stride],
                );
                dst_r.copy_from_slice(&src.r_l2[first..first + TILE_DOCS]);
                dst_dh.copy_from_slice(&src.d_hat_l2[first..first + TILE_DOCS]);
                dst_u.copy_from_slice(&src.u_sq[first..first + TILE_DOCS]);
                return;
            }
            for (new_lane, &old) in old_chunk.iter().enumerate() {
                let (src, old_slot) = locate(parts, bases, old);
                copy_lane(src, old_slot, new_lane, dst_tc, dst_tz, dst_ts);
                dst_r[new_lane] = src.r_l2[old_slot];
                dst_dh[new_lane] = src.d_hat_l2[old_slot];
                dst_u[new_lane] = src.u_sq[old_slot];
            }
        };

        if n_live >= BULK_PAR_MIN_DOCS
            && let Some(nw) = fan_out(threads)
        {
            let min_len = n_tiles.div_ceil(nw * 4).max(1);
            live_slots
                .par_chunks(TILE_DOCS)
                .zip(tile_codes.par_chunks_mut(code_stride))
                .zip(tile_zps.par_chunks_mut(meta_stride))
                .zip(tile_steps.par_chunks_mut(meta_stride))
                .zip(r_l2.par_chunks_mut(TILE_DOCS))
                .zip(d_hat_l2.par_chunks_mut(TILE_DOCS))
                .zip(u_sq.par_chunks_mut(TILE_DOCS))
                .with_min_len(min_len)
                .for_each(|((((((oc, tc), tz), ts), r), dh), u)| {
                    compact_tile(oc, tc, tz, ts, r, dh, u);
                });
        } else {
            for ((((((oc, tc), tz), ts), r), dh), u) in live_slots
                .chunks(TILE_DOCS)
                .zip(tile_codes.chunks_mut(code_stride))
                .zip(tile_zps.chunks_mut(meta_stride))
                .zip(tile_steps.chunks_mut(meta_stride))
                .zip(r_l2.chunks_mut(TILE_DOCS))
                .zip(d_hat_l2.chunks_mut(TILE_DOCS))
                .zip(u_sq.chunks_mut(TILE_DOCS))
            {
                compact_tile(oc, tc, tz, ts, r, dh, u);
            }
        }

        CompactedTiles {
            n_tiles,
            tile_codes,
            tile_zps,
            tile_steps,
            r_l2,
            d_hat_l2,
            u_sq,
        }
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
        let c = Self::gather_quantized(parts, bases, live_slots, threads);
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
            n_tiles: c.n_tiles,
            tile_codes: c.tile_codes,
            tile_zps: c.tile_zps,
            tile_steps: c.tile_steps,
            r_l2: c.r_l2,
            d_hat_l2: c.d_hat_l2,
            u_sq: c.u_sq,
            max_rd: OnceLock::new(),
            row_meta: OnceLock::new(),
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
    ) -> Result<CompactedTiles> {
        let first = parts[0];
        fs::create_dir_all(out_dir)?;
        let c = Self::gather_quantized(parts, bases, live_slots, threads);
        write_ufv3_file(
            &out_dir.join("index.ufv"),
            first.logical_dim,
            first.padded_dim,
            live_slots.len(),
            &c.tile_codes,
            &c.tile_zps,
            &c.tile_steps,
            &c.r_l2,
            &c.d_hat_l2,
            &c.u_sq,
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
        Ok(c)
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
        let c = Self::write_gathered(parts, bases, live_slots, out_dir, threads)?;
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
            n_tiles: c.n_tiles,
            tile_codes: c.tile_codes,
            tile_zps: c.tile_zps,
            tile_steps: c.tile_steps,
            r_l2: c.r_l2,
            d_hat_l2: c.d_hat_l2,
            u_sq: c.u_sq,
            max_rd: OnceLock::new(),
            row_meta: OnceLock::new(),
            exact,
        })
    }
}
