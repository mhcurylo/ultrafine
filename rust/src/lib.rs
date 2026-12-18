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

mod bitset;
pub mod checksum;
mod cow_vec;
pub mod durable;
pub mod engine;
pub mod error;
pub mod filter;
pub mod meta_index;
pub mod payload;
pub mod quant;
pub mod rrf;
pub mod simd;
pub mod sparse;
pub mod state_file;
pub(crate) mod state_hash;
pub mod store;
pub mod threads;
pub(crate) mod threshold;
pub mod ttl;
pub mod wal;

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
pub use quant::{quantize_f32_to_i16, quantize_f32_to_i16_padded, quantize_f64_to_i16_padded};
pub use rrf::{FusedHit, RankedList, rrf_fuse};
pub use sparse::{SparseSearchStats, SparseVector};
pub use store::{
    CheckStatus, CollectionInfo, ExactRecord, ExactVector, FileCheck, ListCursor, ListPage, Metric,
    ScrubCursor, ScrubIssue, ScrubProgress, SearchOptions, StoreManager, StoreSearchHit,
    StoreSearchResult, StoreStats, StoredRecord, UpsertRecord, UpsertRecordF64, VerifiedStore,
    VerifyReport,
};
pub use threads::{INLINE, ThreadBudget, Threads, threads_from};
pub use ttl::{Clock, EXPIRES_AT_KEY, ManualClock, SystemClock};
pub use wal::{FsyncPolicy, Manifest, StoreConfig};
