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

    #[error("store directory '{path}' is already locked by another writer")]
    StoreLocked { path: String },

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    fn io_error_preserves_source() {
        let io = io::Error::new(io::ErrorKind::NotFound, "gone");
        let err: UltrafineError = io.into();
        let src = err.source().expect("Io must expose its source");
        assert_eq!(
            src.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::NotFound
        );
    }

    #[test]
    fn dim_mismatch_message_is_actionable() {
        let err = UltrafineError::DimMismatch {
            expected: 768,
            got: 384,
        };
        assert_eq!(
            err.to_string(),
            "dimension mismatch: index expects 768, got 384"
        );
    }
}
