//! Sparse vector value type and ingest-time weight quantization.

use crate::error::{Result, UltrafineError};

/// A canonical sparse vector: strictly increasing `indices`, nonzero `weights`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SparseVector {
    pub(super) indices: Vec<u32>,
    pub(super) weights: Vec<u16>,
}

impl SparseVector {
    /// Canonicalize `(indices, weights)`: sorted by index, zero weights dropped (they add
    /// nothing to any score).
    ///
    /// # Errors
    /// `InvalidParameter` when the lengths differ or an index repeats.
    pub fn new(indices: Vec<u32>, weights: Vec<u16>) -> Result<Self> {
        if indices.len() != weights.len() {
            return Err(UltrafineError::InvalidParameter(format!(
                "sparse vector: {} indices but {} weights",
                indices.len(),
                weights.len()
            )));
        }
        let mut terms: Vec<(u32, u16)> = indices.into_iter().zip(weights).collect();
        if !terms.windows(2).all(|w| w[0].0 < w[1].0) {
            terms.sort_unstable_by_key(|t| t.0);
            if let Some(w) = terms.windows(2).find(|w| w[0].0 == w[1].0) {
                return Err(UltrafineError::InvalidParameter(format!(
                    "sparse vector: index {} appears more than once",
                    w[0].0
                )));
            }
        }
        terms.retain(|t| t.1 != 0);
        Ok(Self {
            indices: terms.iter().map(|t| t.0).collect(),
            weights: terms.iter().map(|t| t.1).collect(),
        })
    }

    /// Strictly increasing term ids.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Nonzero weights, parallel to [`Self::indices`].
    #[must_use]
    pub fn weights(&self) -> &[u16] {
        &self.weights
    }

    /// Number of stored (nonzero) terms.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Exact dot product with another sparse vector (merge join).
    #[must_use]
    pub fn dot(&self, other: &SparseVector) -> u64 {
        let (mut i, mut j, mut acc) = (0, 0, 0u64);
        while i < self.indices.len() && j < other.indices.len() {
            match self.indices[i].cmp(&other.indices[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    acc += u64::from(self.weights[i]) * u64::from(other.weights[j]);
                    i += 1;
                    j += 1;
                }
            }
        }
        acc
    }

    /// Trusted constructor for already-canonical data (decoded and validated by the caller).
    pub(crate) fn from_canonical(indices: Vec<u32>, weights: Vec<u16>) -> Self {
        debug_assert!(indices.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(weights.iter().all(|&w| w != 0));
        Self { indices, weights }
    }

    /// Validate decoded data (WAL / file): canonical or a `CorruptWal` / `CorruptIndex` error.
    pub(crate) fn check_canonical(indices: &[u32], weights: &[u16]) -> bool {
        indices.len() == weights.len()
            && indices.windows(2).all(|w| w[0] < w[1])
            && weights.iter().all(|&w| w != 0)
    }
}

/// Quantize float weights at the ingest boundary: `round_ties_even(w · scale)`, one IEEE `f64`
/// multiply and round (deterministic on every platform; `f32` inputs widen losslessly).
/// Subnormal weights count as `0`. Non-finite, negative or overflowing (`> 65535` after rounding)
/// weights are rejected; terms that round to 0 are dropped by canonicalization.
///
/// # Errors
/// `InvalidParameter` for such a weight; those of [`SparseVector::new`].
pub fn quantize_weights(indices: Vec<u32>, weights: &[f64], scale: u32) -> Result<SparseVector> {
    let mut q = Vec::with_capacity(weights.len());
    for &w in weights {
        // A negative subnormal compares `< 0.0` only when DAZ is off.
        let w = crate::quant::flush_subnormal_f64(w);
        if !w.is_finite() || w < 0.0 {
            return Err(UltrafineError::InvalidParameter(format!(
                "sparse weight {w} must be finite and non-negative"
            )));
        }
        let r = (w * f64::from(scale)).round_ties_even();
        if r > f64::from(u16::MAX) {
            return Err(UltrafineError::InvalidParameter(format!(
                "sparse weight {w} x scale {scale} = {r} exceeds 65535"
            )));
        }
        q.push(r as u16);
    }
    SparseVector::new(indices, q)
}
