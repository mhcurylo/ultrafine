//! Opt-in compressed metadata indexes (`roaring::RoaringBitmap` + sorted `BTreeMap` ranges)
//! with sound three-valued (`definite` / `uncertain`) evaluation against `FilterExpr`.

mod eval;
mod field;
mod layers;
#[cfg(test)]
mod tests;

pub(crate) use eval::EvalPlan;
pub use field::FieldIndexType;
pub(crate) use field::MetadataIndex;
pub(crate) use layers::MetaLayers;
