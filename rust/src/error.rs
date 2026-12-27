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
    /// A vector dimension outside `1..=MAX_DIM`.
    #[error("embedding dim must be in 1..={max}, got {dim}", max = crate::engine::MAX_DIM)]
    InvalidDim {
        /// The rejected dimension.
        dim: usize,
    },

    /// A vector, query or batch row width differs from the store's or index's dimension.
    #[error("dimension mismatch: index expects {expected}, got {got}")]
    DimMismatch {
        /// The dimension in force.
        expected: usize,
        /// The dimension given.
        got: usize,
    },

    /// A flat buffer given to the engine is not a whole number of rows. No store call returns it.
    #[doc(hidden)]
    #[error("vector buffer length {len} is not a multiple of dim {dim}")]
    BufferLengthMismatch {
        /// Values in the buffer.
        len: usize,
        /// Row width.
        dim: usize,
    },

    /// An engine candidate mask whose length is not the document count. No store call returns it.
    #[doc(hidden)]
    #[error("mask length {got} does not match document count {expected}")]
    MaskLengthMismatch {
        /// Documents in the index.
        expected: usize,
        /// Mask length given.
        got: usize,
    },

    /// An engine row index at or past the document count. No store call returns it.
    #[doc(hidden)]
    #[error("allowed_id {id} out of range [0, {n_docs})")]
    OutOfBoundsId {
        /// The rejected index.
        id: usize,
        /// Documents in the index.
        n_docs: usize,
    },

    /// An engine allowed-row list names one row twice. No store call returns it.
    #[doc(hidden)]
    #[error("duplicate allowed_id {id} in filtered search")]
    DuplicateAllowedId {
        /// The repeated index.
        id: usize,
    },

    /// A `NaN` or infinite coordinate.
    #[error("non-finite value (NaN or Inf) in vector at element {index}")]
    NonFiniteVector {
        /// Position of the value in the vector, or in the whole flat batch.
        index: usize,
    },

    /// An index, manifest, segment, payload or checksum file failed its structural or checksum
    /// check.
    #[error("corrupt index data: {0}")]
    CorruptIndex(String),

    /// A store directory in a format this build does not read.
    #[error(
        "store format version {found} is not supported (this build reads versions {oldest} to {supported}); \
         stores written before 0.4.0 use version 1: convert them with `ultrafine-migrate`, or rebuild \
         them from their source data; a higher version needs a newer release",
        oldest = crate::disk::manifest::OLDEST_FORMAT_VERSION
    )]
    UnsupportedFormat {
        /// The directory's `format_version`.
        found: u32,
        /// The version this build writes, and the newest it reads.
        supported: u32,
    },

    /// Filter JSON that does not parse as a [`FilterExpr`](crate::FilterExpr).
    #[error("invalid filter expression: {0}")]
    FilterError(String),

    /// A [`StoreManager`](crate::StoreManager) collection that does not exist.
    #[error("collection error: {0}")]
    CollectionError(String),

    /// An argument outside its documented domain; the message names it.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// A vector whose `L2` norm is `>= 2^20`, the Q20.20 norm range.
    #[error("vector L2 norm {norm} is outside the supported range [0, 2^20)")]
    NormOutOfRange {
        /// The norm, as computed in `f64`.
        norm: f64,
    },

    /// Another writable handle holds the store directory's lock.
    #[error("store directory '{path}' is already locked by another writer")]
    StoreLocked {
        /// The locked directory.
        path: String,
    },

    /// A call on a handle after `close()`.
    #[error("store '{name}' is closed")]
    StoreClosed {
        /// Collection name.
        name: String,
    },

    /// A write on a read-only handle.
    #[error("store '{name}' was opened read-only")]
    ReadOnlyStore {
        /// Collection name.
        name: String,
    },

    /// An earlier failure may have left memory and disk different (a WAL write or sync, a write
    /// interrupted while it was applied, the switch to a new checkpoint), so the handle refuses
    /// reads and writes until the store is reopened.
    #[error(
        "store is poisoned by an earlier failed WAL write, sync or checkpoint ({reason}); reopen the store"
    )]
    StorePoisoned {
        /// The failure that poisoned the handle.
        reason: String,
    },

    /// The WAL lost writes that had been synced: a damaged frame is followed by an intact one
    /// written after its sync. The message names the last seq that can still be read, with
    /// `StoreOptions::open_readonly_at`. Also a missing WAL file, a header that does not match,
    /// and a frame that passes its CRC32 but cannot be decoded.
    #[error("corrupt WAL: {0}")]
    CorruptWal(String),

    /// A caught panic: an internal invariant was violated.
    #[error("internal error (caught panic): {0}")]
    Internal(String),

    /// An operating-system I/O failure, kept as the source.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Crate-level result alias.
pub type Result<T> = std::result::Result<T, UltrafineError>;
