//! Shared scalar types and constants. Imports nothing from the crate but `error`, so every
//! layer can depend on it.

use serde::{Deserialize, Serialize};

use crate::error::{Result, UltrafineError};

/// Fixed block size for asymmetric blockwise INT8 quantization (`32` dims/block).
pub const BLOCK_SIZE: usize = 32;

/// Fixed-point integer scale for reference vectors (`i16::MAX = 32767`, guarantees
/// `[-1.0, 1.0]` fits strictly inside `[-32767, 32767]` with zero overflow).
pub const S_REF: i64 = 32767;

/// Distance/similarity metric supported by `VerifiedStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    Cosine,
    Dot,
    L2,
}

impl Metric {
    /// Parse a metric name (case-insensitive: `"cosine"`, `"dot"`/`"ip"`/`"inner_product"`, `"l2"`/`"euclidean"`).
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cosine" => Ok(Metric::Cosine),
            "dot" | "ip" | "inner_product" => Ok(Metric::Dot),
            "l2" | "euclidean" => Ok(Metric::L2),
            other => Err(UltrafineError::InvalidParameter(format!(
                "unsupported metric '{other}' (expected cosine, dot, or l2)"
            ))),
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Metric::Cosine => "cosine",
            Metric::Dot => "dot",
            Metric::L2 => "l2",
        }
    }
}

/// What a top-`k` search does with the tie class of the `k`-th exact key. Parsed
/// once at the boundary (`SearchOptions::tie_policy`); invalid combinations never get here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TiePolicy {
    /// Exactly `k` hits under `(key desc, tie order)`.
    #[default]
    Cut,
    /// Every candidate whose key is `>= key_k`, unbounded.
    IncludeAll,
    /// [`TiePolicy::IncludeAll`] cut to this many hits in total (invariant: `> k`).
    IncludeUpTo(usize),
}
