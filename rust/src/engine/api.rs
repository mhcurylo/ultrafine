//! Public search entry points on `VerifiedIndex`.

use super::certify::BySlot;
use super::metric::Identity;
use super::scan::ScanMask;
use super::{PassTimings, SearchResult, VerifiedIndex, elapsed_ns};
use crate::error::{Result, UltrafineError};
use crate::quant::FloatElem;
use crate::threads::Threads;
use std::time::Instant;

impl VerifiedIndex {
    /// Top-`k` for an `f32` query, exact relative to `i16` brute force ([`Self::exact_brute_force_i16`]).
    ///
    /// # Errors
    /// `DimMismatch` when `query.len() != dim()`; `NonFiniteVector`, `NormOutOfRange`.
    pub fn search_f32(
        &self,
        query_f32: &[f32],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_float_query(query_f32)?;
        Ok(self.search_indexed_i16(&q_padded, None, k, threads))
    }

    /// [`Self::search_f32`] for an `f64` query.
    ///
    /// # Errors
    /// As [`Self::search_f32`].
    pub fn search_f64(
        &self,
        query_f64: &[f64],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_float_query(query_f64)?;
        Ok(self.search_indexed_i16(&q_padded, None, k, threads))
    }

    /// [`Self::search_f32`] that also reports wall time per pass (benchmarking aid; the result
    /// is identical to `search_f32`).
    ///
    /// # Errors
    /// As [`Self::search_f32`].
    pub fn search_f32_timed(
        &self,
        query_f32: &[f32],
        k: usize,
        threads: Threads,
    ) -> Result<(SearchResult, PassTimings)> {
        self.search_float_timed(query_f32, k, threads)
    }

    /// [`Self::search_f32_timed`] for `f64` queries.
    ///
    /// # Errors
    /// As [`Self::search_f32_timed`].
    pub fn search_f64_timed(
        &self,
        query_f64: &[f64],
        k: usize,
        threads: Threads,
    ) -> Result<(SearchResult, PassTimings)> {
        self.search_float_timed(query_f64, k, threads)
    }

    fn search_float_timed<T: FloatElem>(
        &self,
        query: &[T],
        k: usize,
        threads: Threads,
    ) -> Result<(SearchResult, PassTimings)> {
        let t0 = Instant::now();
        let q_padded = self.pad_float_query(query)?;
        let mut t = PassTimings::default();
        let res = self.search_indexed_i16_timed(
            &q_padded,
            ScanMask::All,
            k,
            threads,
            Some((&mut t, t0)),
            &Identity,
            0,
            &BySlot,
        );
        t.total_ns = elapsed_ns(t0);
        Ok((res, t))
    }

    /// Batched search: `queries` holds `Q` row-major `f32` queries of `dim()` values.
    /// Pass 1 scores up to 8 queries per read of the codes; each
    /// result (ids, score bits, certificate) is identical to [`Self::search_f32`] on that query.
    ///
    /// # Errors
    /// `DimMismatch` when `queries.len()` is not a multiple of `dim()`; `NonFiniteVector`
    /// (`index` within the row), `NormOutOfRange`.
    pub fn search_batch_f32(
        &self,
        queries: &[f32],
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        self.search_batch_float(queries, k, threads)
    }

    /// [`Self::search_batch_f32`] for `f64` queries.
    ///
    /// # Errors
    /// As [`Self::search_batch_f32`].
    pub fn search_batch_f64(
        &self,
        queries: &[f64],
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        self.search_batch_float(queries, k, threads)
    }

    fn search_batch_float<T: FloatElem>(
        &self,
        queries: &[T],
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        let padded = self.pad_float_batch(queries)?;
        let q_slices: Vec<&[i16]> = padded.chunks_exact(self.padded_dim).collect();
        Ok(self.search_batch_indexed_i16(&q_slices, None, k, threads))
    }

    /// [`Self::search_batch_f32`] restricted to `allowed_ids` (shared by every query); identical to
    /// [`Self::search_filtered_f32`] per query.
    ///
    /// # Errors
    /// As [`Self::search_batch_f32`]; `OutOfBoundsId` / `DuplicateAllowedId` for an id `>= len()` or a repeated id.
    pub fn search_batch_filtered_f32(
        &self,
        queries: &[f32],
        allowed_ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        self.search_batch_filtered_float(queries, allowed_ids, k, threads)
    }

    /// [`Self::search_batch_filtered_f32`] for `f64` queries.
    ///
    /// # Errors
    /// As [`Self::search_batch_filtered_f32`].
    pub fn search_batch_filtered_f64(
        &self,
        queries: &[f64],
        allowed_ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        self.search_batch_filtered_float(queries, allowed_ids, k, threads)
    }

    fn search_batch_filtered_float<T: FloatElem>(
        &self,
        queries: &[T],
        allowed_ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        let padded = self.pad_float_batch(queries)?;
        self.validate_allowed_ids(allowed_ids)?;
        let q_slices: Vec<&[i16]> = padded.chunks_exact(self.padded_dim).collect();
        Ok(self.search_batch_indexed_i16(&q_slices, Some(allowed_ids), k, threads))
    }

    /// [`Self::search_f32`] for an `i16` query (`len == logical_dim`).
    ///
    /// # Errors
    /// `DimMismatch` when `q_i16.len() != dim()`.
    pub fn search_i16(&self, q_i16: &[i16], k: usize, threads: Threads) -> Result<SearchResult> {
        let q_padded = self.pad_i16_query(q_i16)?;
        Ok(self.search_indexed_i16(&q_padded, None, k, threads))
    }

    /// [`Self::search_f32`] over `allowed_ids` only.
    ///
    /// # Errors
    /// As [`Self::search_f32`]; `OutOfBoundsId` / `DuplicateAllowedId` for an id `>= len()` or a repeated id.
    pub fn search_filtered_f32(
        &self,
        query_f32: &[f32],
        allowed_ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_float_query(query_f32)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_indexed_i16(&q_padded, Some(allowed_ids), k, threads))
    }

    /// [`Self::search_f64`] over `allowed_ids` only.
    ///
    /// # Errors
    /// As [`Self::search_filtered_f32`].
    pub fn search_filtered_f64(
        &self,
        query_f64: &[f64],
        allowed_ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_float_query(query_f64)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_indexed_i16(&q_padded, Some(allowed_ids), k, threads))
    }

    /// [`Self::search_i16`] over `allowed_ids` only.
    ///
    /// # Errors
    /// As [`Self::search_i16`]; `OutOfBoundsId` / `DuplicateAllowedId` for an id `>= len()` or a repeated id.
    pub fn search_filtered_i16(
        &self,
        q_i16: &[i16],
        allowed_ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_i16_query(q_i16)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_indexed_i16(&q_padded, Some(allowed_ids), k, threads))
    }

    /// [`Self::search_f32`] over the docs where `allowed_mask` (`len == n_docs`) is `true`.
    ///
    /// # Errors
    /// `MaskLengthMismatch` when `allowed_mask.len() != len()`; as [`Self::search_f32`].
    pub fn search_filtered_mask_f32(
        &self,
        query_f32: &[f32],
        allowed_mask: &[bool],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        self.search_filtered_mask_float(query_f32, allowed_mask, k, threads)
    }

    /// [`Self::search_filtered_mask_f32`] for `f64` queries.
    ///
    /// # Errors
    /// As [`Self::search_filtered_mask_f32`].
    pub fn search_filtered_mask_f64(
        &self,
        query_f64: &[f64],
        allowed_mask: &[bool],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        self.search_filtered_mask_float(query_f64, allowed_mask, k, threads)
    }

    fn search_filtered_mask_float<T: FloatElem>(
        &self,
        query: &[T],
        allowed_mask: &[bool],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        if allowed_mask.len() != self.n_docs {
            return Err(UltrafineError::MaskLengthMismatch {
                expected: self.n_docs,
                got: allowed_mask.len(),
            });
        }
        let q_padded = self.pad_float_query(query)?;
        let allowed_ids: Vec<usize> = allowed_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &keep)| if keep { Some(i) } else { None })
            .collect();
        Ok(self.search_indexed_i16(&q_padded, Some(&allowed_ids), k, threads))
    }

    /// Exact brute-force `INT16`-ref search (ground-truth oracle for verification/benchmarking).
    ///
    /// # Errors
    /// As [`Self::search_i16`].
    pub fn exact_brute_force_i16(&self, q_i16: &[i16], k: usize) -> Result<Vec<(usize, i64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        let mut all: Vec<(usize, i64)> = (0..self.n_docs)
            .map(|i| (i, self.exact.dot_i16(i, self.padded_dim, &q_padded)))
            .collect();
        all.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(k.min(self.n_docs));
        Ok(all)
    }

    /// Exact brute-force `INT16`-ref search restricted to `allowed_ids`.
    ///
    /// # Errors
    /// As [`Self::search_filtered_i16`].
    pub fn exact_brute_force_filtered_i16(
        &self,
        q_i16: &[i16],
        allowed_ids: &[usize],
        k: usize,
    ) -> Result<Vec<(usize, i64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        self.validate_allowed_ids(allowed_ids)?;
        let mut all: Vec<(usize, i64)> = allowed_ids
            .iter()
            .map(|&doc_idx| {
                (
                    doc_idx,
                    self.exact.dot_i16(doc_idx, self.padded_dim, &q_padded),
                )
            })
            .collect();
        all.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(k.min(allowed_ids.len()));
        Ok(all)
    }
}
