//! Index construction: quantization and appending rows.

use super::exact::ExactStore;
use super::rows::{QuantRows, RowsMut};
use super::{VerifiedIndex, padded_dim_for};
use crate::error::Result;
use crate::threads::Threads;
use crate::types::BLOCK_SIZE;
use std::sync::{Arc, OnceLock};

/// Quantize the padded exact rows `docs` into `rows`.
fn quantize_rows(rows: RowsMut<'_>, padded_dim: usize, docs: &[i16], threads: Threads) {
    rows.for_each_piece(threads, |first, mut rows| {
        let docs = docs[first * padded_dim..].chunks_exact(padded_dim);
        for (i, doc) in (0..rows.len()).zip(docs) {
            rows.quantize(i, doc);
        }
    });
}

impl VerifiedIndex {
    /// Create an empty index for `logical_dim >= 1`.
    ///
    /// # Errors
    /// `InvalidDim` for `logical_dim == 0`.
    pub fn empty(logical_dim: usize) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        let n_blocks = padded_dim / BLOCK_SIZE;
        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs: 0,
            rows: QuantRows::zeroed(n_blocks, 0).expect("no rows"),
            max_rd: OnceLock::new(),
            exact: ExactStore::Memory(Vec::new()),
        })
    }

    /// Append a contiguous batch of pre-padded `i16` vectors (`len == n * padded_dim`) and return
    /// the starting slot index. Quantizes in parallel from `BULK_PAR_MIN_DOCS` rows on under
    /// `threads`.
    pub(crate) fn push_i16_batch(&mut self, padded_docs: &[i16], threads: Threads) -> usize {
        let start_slot = self.n_docs;
        self.quantize_batch(padded_docs, threads);
        self.finish_append(padded_docs);
        start_slot
    }

    /// [`Self::push_i16_batch`] into an empty in-memory index, which keeps `padded_docs` as its
    /// exact rows.
    pub(crate) fn from_i16_batch(
        logical_dim: usize,
        padded_docs: Vec<i16>,
        threads: Threads,
    ) -> Result<Self> {
        let mut index = Self::empty(logical_dim)?;
        index.quantize_batch(&padded_docs, threads);
        index.n_docs = padded_docs.len() / index.padded_dim;
        index.exact = ExactStore::Memory(padded_docs);
        Ok(index)
    }

    /// Write the quantized form of `padded_docs` after the last row; [`Self::finish_append`] then
    /// counts them.
    fn quantize_batch(&mut self, padded_docs: &[i16], threads: Threads) {
        debug_assert!(padded_docs.len().is_multiple_of(self.padded_dim));
        debug_assert_eq!(self.rows.len(), self.n_docs);
        self.rows.grow(padded_docs.len() / self.padded_dim);
        quantize_rows(
            self.rows.tail_mut(self.n_docs),
            self.padded_dim,
            padded_docs,
            threads,
        );
    }

    /// Count the rows after `n_docs`, whose quantized form is written, as documents with the exact
    /// rows `padded_docs`.
    pub(super) fn finish_append(&mut self, padded_docs: &[i16]) {
        let start_slot = self.n_docs;
        let new_n_docs = start_slot + padded_docs.len() / self.padded_dim;
        if let Some(m) = self.max_rd.get_mut() {
            for i in start_slot..new_n_docs {
                m.0 = m.0.max(self.rows.r_l2[i]);
                m.1 = m.1.max(self.rows.d_hat_l2[i]);
            }
        }

        match &mut self.exact {
            ExactStore::Memory(buf) => buf.extend_from_slice(padded_docs),
            ExactStore::MmapPlusDelta { delta_i16, .. } => delta_i16.extend_from_slice(padded_docs),
            ExactStore::Mmap { mmap, .. } => {
                self.exact = ExactStore::MmapPlusDelta {
                    base_mmap: Arc::clone(mmap),
                    base_docs: start_slot,
                    delta_i16: padded_docs.to_vec(),
                };
            }
        }
        self.n_docs = new_n_docs;
    }
}
