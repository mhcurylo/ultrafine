//! `ultrafine-vec`: Certified INT16-reference exact Top-k quantized vector retrieval engine.
//!
//! Mirrors the zero-axiom Lean 4 kernel (`lean/Ultrafine/Guard/TopK.lean`):
//! - Reference fixed-point integer vectors: `S_REF = 32767` (`i16` coordinates in `[-32767, 32767]`).
//! - Compressed RAM index: `INT8-block32-asym` (`u8` codes stored XOR `0x80` as `i8` for SDOT,
//!   `i16` zero-point and `u16` step per 32-dim block) + 1 `u32` whole-vector integer `L2`
//!   residual norm `R_i = ceilsqrt(||r_i||_2^2)`.
//! - Exact fallback store: flat little-endian `i16` file accessed via `mmap` (or in-memory buffer).
//! - Verified Top-k trichotomy (`W_sure / B / L_sure`).
//!
//! The public API is the set of items re-exported at the crate root. The `__internals` feature
//! exposes the internal modules for this crate's own tests and benches; it is not covered by
//! semver.
//!
//! # Example
//!
//! ```
//! use ultrafine_vec::{Metric, SearchOptions, UpsertRecord, VerifiedStore};
//!
//! # fn main() -> ultrafine_vec::Result<()> {
//! let store = VerifiedStore::new("demo", None, Metric::Cosine, None, false, false)?;
//! store.upsert(vec![UpsertRecord {
//!     id: Some("a".into()),
//!     doc_id: None,
//!     vector: vec![1.0, 0.0, 0.0, 0.0],
//!     payload: serde_json::json!({}),
//!     sparse: None,
//! }])?;
//! let res = store.search(&[1.0, 0.0, 0.0, 0.0], &SearchOptions::default())?;
//! assert_eq!(res.hits.len(), 1);
//! # Ok(())
//! # }
//! ```

#![cfg_attr(not(feature = "__internals"), deny(unnameable_types))]

/// Declares modules that are `pub` and hidden from docs with `__internals`, crate-private otherwise.
macro_rules! internal_mod {
    ($($name:ident),* $(,)?) => {$(
        #[cfg(feature = "__internals")]
        #[doc(hidden)]
        pub mod $name;
        #[cfg(not(feature = "__internals"))]
        mod $name;
    )*};
}

mod bitset;
mod cow_vec;
mod state_hash;
mod threshold;
mod types;
internal_mod!(
    checksum, durable, engine, error, filter, payload, quant, rrf, simd, sparse, state_file, store,
    threads, ttl, wal,
);
// Old path, kept until the path sweep; `filter::index` is the module.
#[cfg(feature = "__internals")]
#[doc(hidden)]
pub use filter::index as meta_index;
#[cfg(not(feature = "__internals"))]
use filter::index as meta_index;

pub use durable::{fsync_enabled, set_fsync_enabled};
#[cfg(feature = "test-nosync")]
pub use durable::{inject_apply_panic, inject_sync_delay_ms, inject_sync_failure};
pub use engine::{
    BLOCK_SIZE, ExactStore, PassTimings, S_REF, SearchCertificate, SearchResult, TiePolicy,
    TopKPartition, VerifiedIndex, ceilsqrt_u64, search_segments_f32, u_sq_bound,
};
pub use error::{Result, StoreError, UltrafineError};
pub use filter::FilterExpr;
pub use meta_index::FieldIndexType;
pub use payload::PayloadSpan;
pub use quant::{
    quantize_f32_to_i16, quantize_f32_to_i16_padded, quantize_f64_to_i16_padded, widen_f32,
};
pub use rrf::{FusedHit, RankedList, rrf_fuse};
pub use sparse::{SparseSearchStats, SparseVector, quantize_weights};
pub use store::{
    CheckStatus, CollectionInfo, ExactRecord, ExactVector, FileCheck, HybridSearchHit,
    HybridSearchResult, ListCursor, ListPage, Metric, ScrubCursor, ScrubIssue, ScrubProgress,
    SearchOptions, SparseSearchHit, SparseSearchResult, StoreManager, StoreSearchHit,
    StoreSearchResult, StoreStats, StoredRecord, UpsertRecord, UpsertRecordF64, VerifiedStore,
    VerifyReport,
};
pub use threads::{INLINE, ThreadBudget, Threads, threads_from};
pub use ttl::{Clock, EXPIRES_AT_KEY, ManualClock, SystemClock};
pub use wal::{DEFAULT_WAL_MAX_BYTES, DEFAULT_WAL_MAX_OPS, FsyncPolicy, Manifest, StoreConfig};
