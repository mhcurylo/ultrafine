//! Main plus Delta layers of metadata indexes, and the fold that builds the next Main.

use std::borrow::Cow;
use std::sync::Arc;

use roaring::{MultiOps, RoaringBitmap};
use serde_json::Value;

use crate::filter::{FilterExpr, lookup_field};
use crate::record_payload::Payload;

use super::eval::EvalPlan;
use super::field::{FieldIndexType, MetadataIndex};

/// One Delta layer: `touched` holds every slot written while it was the top layer, which hides
/// that slot's entries in the layers below; `idx` holds the entries of those still live, and
/// `hidden` the values below of each live slot it hid, so a fold can unindex them.
#[derive(Debug, Clone, Default)]
struct MetaDelta {
    idx: MetadataIndex,
    touched: RoaringBitmap,
    hidden: Vec<(u32, Vec<Option<Value>>)>,
}

impl MetaDelta {
    fn of(main: &MetadataIndex) -> Self {
        Self {
            idx: main.empty_like(true),
            ..Self::default()
        }
    }

    fn is_empty(&self) -> bool {
        self.touched.is_empty()
    }
}

/// Delta layer shards, by slot: a write to a shared layer copies one shard.
pub(super) const META_SHARDS: usize = 64;

fn meta_shard(slot: u32) -> usize {
    slot as usize % META_SHARDS
}

/// One Delta layer as [`META_SHARDS`] copy-on-write shards.
#[derive(Debug, Clone)]
pub(super) struct DeltaShards {
    shards: Arc<[Arc<MetaDelta>; META_SHARDS]>,
    /// Slots the layer decides (`touched` over all shards).
    pub(super) len: usize,
}

impl DeltaShards {
    fn of(main: &MetadataIndex) -> Self {
        let empty = Arc::new(MetaDelta::of(main));
        Self {
            shards: Arc::new(std::array::from_fn(|_| Arc::clone(&empty))),
            len: 0,
        }
    }

    fn get(&self, slot: u32) -> &MetaDelta {
        &self.shards[meta_shard(slot)]
    }

    fn get_mut(&mut self, slot: u32) -> &mut MetaDelta {
        Arc::make_mut(&mut Arc::make_mut(&mut self.shards)[meta_shard(slot)])
    }

    fn decides(&self, slot: u32) -> bool {
        self.len > 0 && self.get(slot).touched.contains(slot)
    }

    fn nonempty(&self) -> impl Iterator<Item = &MetaDelta> {
        self.shards
            .iter()
            .map(|d| &**d)
            .filter(|d| self.len > 0 && !d.is_empty())
    }

    /// `plan` (of the layers below) with this layer on top. The shards hold disjoint slots, so
    /// the layer applies as one union of `touched` and one of matches.
    fn mask(&self, plan: &mut EvalPlan, expr: &FilterExpr) {
        if self.len == 0 {
            return;
        }
        let (mut definite, mut uncertain) = (Vec::new(), Vec::new());
        for d in self.nonempty() {
            let e = d.idx.evaluate(expr);
            definite.push(e.definite);
            uncertain.push(e.uncertain);
        }
        let touched = self.nonempty().map(|d| &d.touched).union();
        plan.definite -= &touched;
        plan.uncertain -= &touched;
        plan.definite |= definite.union();
        plan.uncertain |= uncertain.union();
    }

    /// `below` with this layer on top: a copy of `below` plus `O(layer)` changes.
    fn over(&self, below: &MetadataIndex) -> MetadataIndex {
        let mut next = below.clone();
        for d in self.nonempty() {
            for (slot, vals) in &d.hidden {
                next.remove_values(*slot, vals);
            }
        }
        for d in self.nonempty() {
            next.absorb(&d.idx);
        }
        next
    }
}

/// Payload indexes as an immutable Main under two small Delta layers (`frozen` while a fold
/// builds the next Main, `active`), so a write to a version a reader shares copies one Delta
/// shard.
///
/// A slot is decided by the top layer whose `touched` holds it, else by Main. A filter matches
/// a slot by that slot's payload alone, so masking each layer's matches by the slots the layers
/// above it decide equals evaluating one index over every slot.
#[derive(Debug, Clone)]
pub(crate) struct MetaLayers {
    main: Arc<MetadataIndex>,
    pub(super) frozen: DeltaShards,
    active: DeltaShards,
}

/// Per-layer 3-valued evaluation snapshot (`main`, each non-empty delta layer's
/// `(touched, definite, uncertain)`, and `combined`) for Lean differential tests.
#[cfg(feature = "__internals")]
#[derive(Debug, Clone)]
pub struct MetaLayerEvalSnapshot {
    pub main: (Vec<u32>, Vec<u32>),
    pub layers: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)>,
    pub combined: (Vec<u32>, Vec<u32>),
}

/// The next Main from [`MetaLayers::build_next_main`], with the layers it was built from.
pub(crate) struct FoldedMeta {
    from: Arc<MetadataIndex>,
    frozen: Arc<[Arc<MetaDelta>; META_SHARDS]>,
    main: MetadataIndex,
}

impl MetaLayers {
    /// Snapshot `main`, each non-empty delta layer, and the combined `evaluate(expr)` plan.
    #[cfg(feature = "__internals")]
    #[must_use]
    pub fn eval_layer_snapshot(&self, expr: &FilterExpr) -> MetaLayerEvalSnapshot {
        let bm = |b: &RoaringBitmap| b.iter().collect::<Vec<u32>>();
        let main_plan = self.main.evaluate(expr);
        let mut layers = Vec::new();
        for layer in [&self.frozen, &self.active] {
            if layer.len > 0 {
                let touched = layer.nonempty().map(|d| &d.touched).union();
                let mut definite = Vec::new();
                let mut uncertain = Vec::new();
                for d in layer.nonempty() {
                    let e = d.idx.evaluate(expr);
                    definite.push(e.definite);
                    uncertain.push(e.uncertain);
                }
                layers.push((bm(&touched), bm(&definite.union()), bm(&uncertain.union())));
            }
        }
        let comb = self.evaluate(expr);
        MetaLayerEvalSnapshot {
            main: (bm(&main_plan.definite), bm(&main_plan.uncertain)),
            layers,
            combined: (bm(&comb.definite), bm(&comb.uncertain)),
        }
    }
    pub fn from_main(main: MetadataIndex) -> Self {
        let active = DeltaShards::of(&main);
        Self {
            frozen: active.clone(),
            active,
            main: Arc::new(main),
        }
    }

    pub fn new() -> Self {
        Self::from_main(MetadataIndex::new())
    }

    /// The active Delta shard that holds `slot`.
    #[cfg(test)]
    pub(super) fn active_shard(&self, slot: u32) -> &MetadataIndex {
        &self.active.get(slot).idx
    }

    pub fn has_fields(&self) -> bool {
        self.main.has_fields()
    }

    pub fn missing_indexes(&self, expr: &FilterExpr) -> Vec<(String, FieldIndexType)> {
        self.main.missing_indexes(expr)
    }

    pub fn schema(&self) -> Vec<(String, FieldIndexType)> {
        self.main.schema()
    }

    pub fn live_bitmap(&self) -> RoaringBitmap {
        let mut live = self.main.live.clone();
        for layer in [&self.frozen, &self.active] {
            if layer.len > 0 {
                live -= layer.nonempty().map(|d| &d.touched).union();
                live |= layer.nonempty().map(|d| &d.idx.live).union();
            }
        }
        live
    }

    pub fn live_slots_vec(&self) -> Vec<usize> {
        self.live_bitmap().iter().map(|s| s as usize).collect()
    }

    /// [`MetadataIndex::exact_bitmap`] when both delta layers are empty.
    pub fn exact_bitmap(&self, expr: &FilterExpr) -> Option<Cow<'_, RoaringBitmap>> {
        (self.delta_len() == 0)
            .then(|| self.main.exact_bitmap(expr))
            .flatten()
    }

    /// [`MetadataIndex::exact_slice`] when both delta layers are empty.
    pub fn exact_slice(&self, expr: &FilterExpr) -> Option<&[u32]> {
        (self.delta_len() == 0)
            .then(|| self.main.exact_slice(expr))
            .flatten()
    }

    pub fn evaluate(&self, expr: &FilterExpr) -> EvalPlan {
        let mut plan = self.main.evaluate(expr);
        for layer in [&self.frozen, &self.active] {
            layer.mask(&mut plan, expr);
        }
        plan
    }

    /// [`MetadataIndex::probe`] on Main.
    #[cfg(test)]
    pub(super) fn probe_main(&self, expr: &FilterExpr, cand: &RoaringBitmap) -> EvalPlan {
        self.main.probe(expr, cand)
    }

    /// The layer that takes a write to live or new `slot` whose payload is `old`: Main while no
    /// other version shares it and no Delta layer decides the slot, else `active`.
    fn target(&mut self, slot: u32, old: Option<&Payload>) -> Target<'_> {
        if self.active.decides(slot) {
            return Target::Active(&mut self.active.get_mut(slot).idx);
        }
        let in_frozen = self.frozen.decides(slot);
        if !in_frozen && Arc::get_mut(&mut self.main).is_some() {
            return Target::Main(Arc::get_mut(&mut self.main).expect("unshared"));
        }
        let below = if in_frozen {
            &self.frozen.get(slot).idx
        } else {
            &*self.main
        };
        let vals = below.live.contains(slot).then(|| {
            below
                .fields
                .keys()
                .map(|f| old.and_then(|p| lookup_field(p, f)).cloned())
                .collect()
        });
        self.active.len += 1;
        let d = self.active.get_mut(slot);
        d.touched.insert(slot);
        d.hidden.extend(vals.map(|v| (slot, v)));
        Target::Hidden(&mut d.idx)
    }

    pub fn insert_slot(&mut self, slot: usize, payload: &Payload) {
        match self.target(slot as u32, None) {
            Target::Main(m) | Target::Active(m) | Target::Hidden(m) => m.insert_slot(slot, payload),
        }
    }

    pub fn remove_slot(&mut self, slot: usize, old_payload: Option<&Payload>) {
        match self.target(slot as u32, old_payload) {
            Target::Main(m) | Target::Active(m) => m.remove_slot(slot, old_payload),
            Target::Hidden(_) => {}
        }
    }

    pub fn update_slot(&mut self, slot: usize, old_payload: &Payload, new_payload: &Payload) {
        match self.target(slot as u32, Some(old_payload)) {
            Target::Main(m) | Target::Active(m) => m.update_slot(slot, old_payload, new_payload),
            Target::Hidden(m) => m.insert_slot(slot, new_payload),
        }
    }

    /// Slots the Delta layers decide.
    pub fn delta_len(&self) -> usize {
        self.frozen.len + self.active.len
    }

    /// Fold the Delta layers into Main in place (copying Main if shared), for the `O(slots)`
    /// operations: building or dropping a field, compaction.
    fn flat_mut(&mut self) -> &mut MetadataIndex {
        if self.delta_len() > 0 {
            let next = self.active.over(&self.frozen.over(&self.main));
            self.reset(next);
        }
        Arc::make_mut(&mut self.main)
    }

    fn reset(&mut self, main: MetadataIndex) {
        self.active = DeltaShards::of(&main);
        self.frozen = self.active.clone();
        self.main = Arc::new(main);
    }

    /// Add the empty field `field`, then Main to fill it.
    pub fn create_empty_field(
        &mut self,
        field: String,
        kind: FieldIndexType,
    ) -> &mut MetadataIndex {
        self.flat_mut().create_empty_field(field, kind);
        let main = std::mem::take(Arc::make_mut(&mut self.main));
        self.reset(main);
        Arc::make_mut(&mut self.main)
    }

    pub fn drop_field(&mut self, field: &str) -> bool {
        let removed = self.flat_mut().drop_field(field);
        let main = std::mem::take(Arc::make_mut(&mut self.main));
        self.reset(main);
        removed
    }

    pub fn clear_data(&mut self) {
        self.reset(self.main.empty_like(false));
    }

    pub fn remap(&mut self, live_slots: &[usize], old_n_slots: usize) {
        self.flat_mut().remap(live_slots, old_n_slots);
    }

    /// [`MetadataIndex::key_ranks`] over every layer. With Delta layers present this builds the
    /// folded index first, `O(Main)`.
    pub fn key_ranks(&self, field: &str, n_slots: usize) -> Option<Vec<u32>> {
        if self.delta_len() == 0 {
            return self.main.key_ranks(field, n_slots);
        }
        self.active
            .over(&self.frozen.over(&self.main))
            .key_ranks(field, n_slots)
    }

    /// Start a fold: `active` becomes frozen. False when there is nothing to fold. A frozen
    /// layer left by a fold that gave up stays and is folded first.
    pub fn freeze(&mut self) -> bool {
        if self.frozen.len == 0 {
            let empty = DeltaShards::of(&self.main);
            self.frozen = std::mem::replace(&mut self.active, empty);
        }
        self.frozen.len > 0
    }

    /// The Main a fold installs: Main with the frozen layer on top. `O(Main)`.
    pub fn build_next_main(&self) -> FoldedMeta {
        FoldedMeta {
            from: Arc::clone(&self.main),
            frozen: Arc::clone(&self.frozen.shards),
            main: self.frozen.over(&self.main),
        }
    }

    /// Replace Main and the frozen layer with `next`, unless a reset or another fold came first.
    /// While `next` exists it shares Main, so no write changed Main in place meanwhile.
    pub fn install_main(&mut self, next: FoldedMeta) -> bool {
        if !Arc::ptr_eq(&self.main, &next.from) || !Arc::ptr_eq(&self.frozen.shards, &next.frozen) {
            return false;
        }
        self.main = Arc::new(next.main);
        self.frozen = DeltaShards::of(&self.main);
        true
    }
}

enum Target<'a> {
    /// Main, changed in place.
    Main(&'a mut MetadataIndex),
    /// `active`, which holds the slot's entries.
    Active(&'a mut MetadataIndex),
    /// `active`, which now hides the slot's entries below; a new payload is indexed here.
    Hidden(&'a mut MetadataIndex),
}
