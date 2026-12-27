//! Opt-in compressed metadata indexes (`roaring::RoaringBitmap` per key; integer, float and
//! datetime keys as sorted `(key, slot)` arrays; keywords held by one slot as `(hash, slot)`
//! arrays sorted by hash, plus the key text) with sound three-valued (`definite` / `uncertain`)
//! evaluation against `FilterExpr`.

mod eval;
mod field;
mod keyword;
mod layers;
mod ordered;
#[cfg(test)]
mod tests;

pub(crate) use eval::EvalPlan;
pub use field::FieldIndexType;
pub(crate) use field::MetadataIndex;
#[cfg(feature = "__internals")]
pub use layers::MetaLayerEvalSnapshot;
pub(crate) use layers::MetaLayers;
