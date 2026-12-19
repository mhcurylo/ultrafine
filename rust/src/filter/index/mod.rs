//! Opt-in compressed metadata indexes (`roaring::RoaringBitmap` per key; integer, float and
//! datetime keys as sorted `(key, slot)` arrays)
//! with sound three-valued (`definite` / `uncertain`) evaluation against `FilterExpr`.

mod eval;
mod field;
mod layers;
mod ordered;
#[cfg(test)]
mod tests;

pub(crate) use eval::EvalPlan;
pub use field::FieldIndexType;
pub(crate) use field::MetadataIndex;
pub(crate) use layers::MetaLayers;
