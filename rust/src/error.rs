//! Typed error definitions for `ultrafine-vec`.

use std::io;

/// Unified error type returned by all fallible `ultrafine-vec` operations.
///
/// Marked `#[non_exhaustive]`: new variants may be added in minor releases, so
/// downstream `match` blocks must include a wildcard arm. [`UltrafineError::Io`]
/// preserves the underlying [`std::io::Error`] via [`std::error::Error::source`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum UltrafineError {
    #[error("embedding dim must be >= 1, got {dim}")]
    InvalidDim { dim: usize },

    #[error("dimension mismatch: index expects {expected}, got {got}")]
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

    #[error("vector L2 norm {norm} is outside the supported range [0, 2^20)")]
    NormOutOfRange { norm: f64 },

    #[error("store directory '{path}' is already locked by another writer")]
    StoreLocked { path: String },

    #[error("store '{name}' is closed")]
    StoreClosed { name: String },

    #[error("store '{name}' was opened read-only")]
    ReadOnlyStore { name: String },

    /// A WAL write / sync or a checkpoint failed earlier: memory may be ahead of the disk, so
    /// the handle refuses reads and writes until the store is reopened.
    #[error(
        "store is poisoned by an earlier failed WAL write, sync or checkpoint ({reason}); reopen the store"
    )]
    StorePoisoned { reason: String },

    #[error("corrupt WAL: {0}")]
    CorruptWal(String),

    /// A panic (internal invariant violation) caught at the Python FFI boundary.
    #[error("internal error (caught panic): {0}")]
    Internal(String),

    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Alias kept for the store API.
pub type StoreError = UltrafineError;
/// Crate-level result alias.
pub type Result<T> = std::result::Result<T, UltrafineError>;
