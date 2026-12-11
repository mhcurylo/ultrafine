//! Typed error definitions for `ultrafine-vec`.

use std::io;

/// Unified error type returned by all fallible `ultrafine-vec` operations.
#[derive(Debug, thiserror::Error)]
pub enum UltrafineError {
    #[error("embedding dim must be >= 1, got {dim}")]
    InvalidDim { dim: usize },

    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimMismatch { expected: usize, got: usize },

    #[error("vector buffer length {len} is not a multiple of dim {dim}")]
    BufferLengthMismatch { len: usize, dim: usize },

    #[error("mask length {got} does not match document count {expected}")]
    MaskLengthMismatch { expected: usize, got: usize },

    #[error("allowed_id {id} out of range [0, {n_docs})")]
    OutOfBoundsId { id: usize, n_docs: usize },

    #[error("duplicate allowed_id {id} in filtered search")]
    DuplicateAllowedId { id: usize },

    #[error("non-finite value (NaN or Inf) in vector at element {index}")]
    NonFiniteVector { index: usize },

    #[error("corrupt or unsupported index data: {0}")]
    CorruptIndex(String),

    #[error("invalid filter expression: {0}")]
    FilterError(String),

    #[error("collection error: {0}")]
    CollectionError(String),

    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("store directory '{path}' is already locked by another writer")]
    StoreLocked { path: String },

    #[error("corrupt WAL: {0}")]
    CorruptWal(String),

    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

pub type StoreError = UltrafineError;
pub type Result<T> = std::result::Result<T, UltrafineError>;
