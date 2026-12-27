//! Exact sparse vectors (SPLADE / BGE-M3 / BM25 weights).
//!
//! A record may carry a [`SparseVector`] of `(u32 dim, u16 weight)` terms. Weights are integers:
//! either the caller's own, or floats quantized once at ingest with the collection's persisted
//! scale ([`quantize_weights`]; one scale per collection, since per-doc scales would make dot
//! products incomparable). Scores `Σ q_j·w_j` are exact `u64` integers.
//!
//! Storage: the per-slot rows are the integer truth (CSR, persisted as `sparse.bin` in each
//! generation and delta chunk directory). Column-oriented posting lists `dim → [(slot, w)]` are derived from them in RAM
//! and rebuilt at load. `SparseLayers` holds the rows as an immutable Main and append-only tail
//! chunks, so a write to a version a reader shares copies one chunk. Tombstones, TTL and filters
//! are applied at query time.
//!
//! Query, per layer: term-at-a-time (every posting of every query term added into one
//! accumulator per slot; `u32` when `Σ_j q_j·max_w_j` fits, `u64` otherwise), or, when a
//! candidate list makes it cheaper, a merge of the query with each candidate's row. Either way
//! each score is the exact dot product, and the result (score desc, tie key asc) equals brute
//! force.

mod index;
mod layers;
#[cfg(test)]
mod tests;
mod topk;
mod vector;

#[cfg(feature = "__internals")]
pub use index::SlotScores;
pub use index::{SparseIndex, SparseSearchStats};
pub(crate) use layers::{HybridScores, SparseLayers};
pub use vector::{SparseVector, quantize_weights};

/// Generation file holding the per-slot rows.
pub const SPARSE_FILE: &str = "sparse.bin";
