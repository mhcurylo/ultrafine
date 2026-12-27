//! Building and searching one index directly, for this crate's own tests. A store reaches the engine
//! through [`super::search_segments`] and [`VerifiedIndex::search_padded_mapped`].

use super::certify::BySlot;
use super::metric::Identity;
use super::scan::ScanMask;
use super::ufv::UfvCheck;
use super::{SearchResult, Segment, VerifiedIndex, padded_dim_for, search_segments_batch};
use crate::error::{Result, UltrafineError};
use crate::quant::{in_row, quantize_f32_to_i16_padded};
use crate::simd::SimdTier;
use crate::threads::Threads;
use roaring::RoaringBitmap;
use std::path::Path;

fn refuse<T>(why: &str) -> Result<T> {
    Err(UltrafineError::InvalidParameter(why.to_string()))
}

/// `rows` of `dim` values, each converted to a row padded to the block size by `convert`.
fn padded_rows<T>(
    dim: usize,
    rows: &[T],
    convert: impl Fn(&[T], &mut [i16]) -> Result<()>,
) -> Result<Vec<i16>> {
    let padded_dim = padded_dim_for(dim)?;
    if !rows.len().is_multiple_of(dim) {
        return refuse("not a whole number of rows");
    }
    let mut out = vec![0i16; rows.len() / dim * padded_dim];
    let pairs = rows.chunks_exact(dim).zip(out.chunks_exact_mut(padded_dim));
    for (i, (row, out)) in pairs.enumerate() {
        convert(row, out).map_err(|e| in_row(e, i, dim))?;
    }
    Ok(out)
}

/// The mask of an evaluated filter that admits `ids`.
fn bitmap_mask(ids: &RoaringBitmap) -> ScanMask<'_> {
    ScanMask::Bitmap {
        bitmap: ids,
        base: 0,
        count: ids.len() as usize,
    }
}

fn copy_codes(row: &[i16], out: &mut [i16]) -> Result<()> {
    out[..row.len()].copy_from_slice(row);
    Ok(())
}

impl VerifiedIndex {
    /// In-memory index of `i16` rows, which need not be unit vectors.
    pub fn from_i16_in_memory(dim: usize, rows: Vec<i16>) -> Result<Self> {
        Self::from_i16_batch(dim, padded_rows(dim, &rows, copy_codes)?, None)
    }

    /// In-memory index of the unit codes of `f32` rows.
    pub fn from_f32_in_memory(dim: usize, rows: &[f32]) -> Result<Self> {
        Self::from_i16_batch(
            dim,
            padded_rows(dim, rows, quantize_f32_to_i16_padded)?,
            None,
        )
    }

    /// [`Self::from_f32_in_memory`] saved to `dir` and loaded with its exact rows mapped.
    pub fn from_f32_mapped(dim: usize, rows: &[f32], dir: &Path) -> Result<Self> {
        Self::from_f32_in_memory(dim, rows)?.save(dir)?;
        Self::load(dir, true)
    }

    /// The index that [`Self::save`] wrote to `dir`. Checksums are not compared.
    pub fn load(dir: &Path, use_mmap: bool) -> Result<Self> {
        Self::load_checked(dir, use_mmap, UfvCheck::Unchecked)
    }

    pub(super) fn pad_i16_query(&self, q: &[i16]) -> Result<Vec<i16>> {
        if q.len() != self.logical_dim {
            return refuse("the query has another dimension");
        }
        padded_rows(self.logical_dim, q, copy_codes)
    }

    fn id_set(&self, ids: &[usize]) -> Result<RoaringBitmap> {
        let set: RoaringBitmap = ids.iter().map(|&id| id as u32).collect();
        if set.len() as usize != ids.len() || ids.iter().any(|&id| id >= self.n_docs) {
            return refuse("row ids must be distinct and below the row count");
        }
        Ok(set)
    }

    /// Cosine top-`k` of row-major `f32` queries over all rows. Every search here is exact relative
    /// to [`Self::exact_brute_force_i16`], ordered by (score desc, row asc).
    pub fn search_batch_f32(
        &self,
        queries: &[f32],
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        search_segments_f32(&[self], None, queries, k, threads)
    }

    /// [`Self::search_batch_f32`] over `ids` only.
    pub fn search_batch_filtered_f32(
        &self,
        queries: &[f32],
        ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        search_segments_f32(&[self], Some(&[ids]), queries, k, threads)
    }

    /// Cosine top-`k` of one `f32` query.
    pub fn search_f32(&self, query: &[f32], k: usize, threads: Threads) -> Result<SearchResult> {
        let mut q = vec![0i16; query.len()];
        crate::quant::quantize_f32_to_i16(query, &mut q)?;
        self.search_i16(&q, k, threads)
    }

    /// [`Self::search_f32`] over `ids` only.
    pub fn search_filtered_f32(
        &self,
        query: &[f32],
        ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let mut q = vec![0i16; query.len()];
        crate::quant::quantize_f32_to_i16(query, &mut q)?;
        self.search_filtered_i16(&q, ids, k, threads)
    }

    /// Top-`k` by dot product with an `i16` query.
    pub fn search_i16(&self, query: &[i16], k: usize, threads: Threads) -> Result<SearchResult> {
        let q = self.pad_i16_query(query)?;
        Ok(self.search_padded_mapped(&q, 0, ScanMask::All, k, threads, &Identity, &BySlot))
    }

    /// [`Self::search_i16`] over `ids` only.
    pub fn search_filtered_i16(
        &self,
        query: &[i16],
        ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q = self.pad_i16_query(query)?;
        let ids = self.id_set(ids)?;
        Ok(self.search_padded_mapped(&q, 0, bitmap_mask(&ids), k, threads, &Identity, &BySlot))
    }

    /// The `k` best `(row, dot)` by scoring every exact row.
    pub fn exact_brute_force_i16(&self, query: &[i16], k: usize) -> Result<Vec<(usize, i64)>> {
        let all: Vec<usize> = (0..self.n_docs).collect();
        self.exact_brute_force_filtered_i16(query, &all, k)
    }

    /// [`Self::exact_brute_force_i16`] over `ids` only.
    pub fn exact_brute_force_filtered_i16(
        &self,
        query: &[i16],
        ids: &[usize],
        k: usize,
    ) -> Result<Vec<(usize, i64)>> {
        let q = self.pad_i16_query(query)?;
        self.id_set(ids)?;
        let mut scored: Vec<(usize, i64)> = ids
            .iter()
            .map(|&d| (d, self.exact.dot_i16(d, self.padded_dim, &q)))
            .collect();
        scored.sort_unstable_by_key(|&(d, dot)| (std::cmp::Reverse(dot), d));
        scored.truncate(k);
        Ok(scored)
    }

    /// Stage-1 `(centre, error bound)` of every row.
    pub fn tracked_scores_i16(&self, query: &[i16]) -> Result<Vec<(i64, u64)>> {
        let q = self.pad_i16_query(query)?;
        let prepared = self.prepare_query(&q);
        let mut out = vec![(0i64, 0u64); self.n_docs];
        self.rows
            .view()
            .score(SimdTier::detect(), &prepared.codes, u32::MAX, 0, &mut out);
        Ok(out)
    }

    /// [`Self::tracked_scores_i16`] of `ids` only.
    pub fn tracked_scores_filtered_i16(
        &self,
        query: &[i16],
        ids: &[usize],
    ) -> Result<Vec<(i64, u64)>> {
        let q = self.pad_i16_query(query)?;
        self.id_set(ids)?;
        let codes = self.prepare_query(&q).codes;
        let mut out = vec![(0i64, 0u64); ids.len()];
        let tier = SimdTier::detect();
        self.rows
            .view()
            .score_ids(tier, &codes, u32::MAX, i64::MIN, ids, &mut out);
        Ok(out)
    }
}

/// Cosine search of row-major `f32` queries over `indexes` laid end to end, each optionally
/// restricted to `allowed[i]`: equal in indices and scores to one index that holds every row in
/// that order.
pub fn search_segments_f32(
    indexes: &[&VerifiedIndex],
    allowed: Option<&[&[usize]]>,
    queries: &[f32],
    k: usize,
    threads: Threads,
) -> Result<Vec<SearchResult>> {
    let dim = match indexes {
        [first, rest @ ..] if rest.iter().all(|ix| ix.logical_dim == first.logical_dim) => {
            first.logical_dim
        }
        _ => return refuse("needs indexes of one dimension"),
    };
    if allowed.is_some_and(|a| a.len() != indexes.len()) {
        return refuse("needs one id list per index");
    }
    let padded = padded_rows(dim, queries, quantize_f32_to_i16_padded)?;
    let queries: Vec<&[i16]> = padded.chunks_exact(indexes[0].padded_dim).collect();
    let sets: Vec<RoaringBitmap> = allowed
        .unwrap_or_default()
        .iter()
        .zip(indexes)
        .map(|(ids, index)| index.id_set(ids))
        .collect::<Result<_>>()?;
    let mut parts = Vec::with_capacity(indexes.len());
    let mut doc_base = 0usize;
    for (i, &index) in indexes.iter().enumerate() {
        let mask = sets.get(i).map_or(ScanMask::All, bitmap_mask);
        parts.push(Segment {
            index,
            mask,
            spec: &Identity,
            doc_base,
        });
        doc_base += index.n_docs;
    }
    let n_q = vec![0u64; queries.len()];
    Ok(search_segments_batch(
        &parts, &queries, &n_q, k, threads, &BySlot,
    ))
}
