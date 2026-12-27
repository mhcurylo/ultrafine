import Ultrafine.Wal.Delta
import Ultrafine.Guard.Segments
import Ultrafine.Guard.Layers
import Ultrafine.Guard.Streaming

/-!
# Spec: Main + Delta layout

Reads go through an immutable Main and a Delta of the entries written since Main was built.
A Delta entry overrides Main for its id (`none` deletes); a Delta that starts with `Clear`
hides Main (`keep = false`). Delta chunks combine right-biased, so adjacent chunks may merge
in any grouping and a fold may replace Main by Main plus a prefix of chunks.

Searches scan Main and the Delta parts, each from its first slot, into one bounded top-k
accumulator under a deletion mask over all slots. The result is the top `k` of the masked
keys of the whole store. Swapping two adjacent parts does not change it (`layout_scan_order`), so
by repeated swaps no part order does.

Payload indexes and expiries are a Main under Delta layers that override the slots they
touched; a filter or TTL mask combines per layer as `(below − touched) ∪ layer` and equals the
predicate over what the stack reads as. Sparse rows are Main plus append-only tail chunks;
the top `k` with the `k`-th tie class over the union of each layer's candidates equals that
over all rows.

Rust: `rust/src/store/ids.rs`, `rust/src/store/chunks.rs`, `rust/src/store/vectors.rs`,
`StreamingTopK` in `rust/src/engine/`, `MetaLayers` (`rust/src/filter/index/layers.rs`), `ExpiryLayers`
(`rust/src/ttl.rs`), `SparseLayers` (`rust/src/sparse/layers.rs`). Compared against
`ultrafine-guard` by `--mode delta`, `--mode layers`, `--mode streaming` and
`--mode sparse-layers` (`rust/tests/differential_lean.rs`); `Spec.lean` says what each compares.
Model-based component tests: `rust/tests/component_store_chunks.rs`,
`rust/tests/component_store_concurrent.rs`, `rust/tests/component_meta_index.rs`,
`rust/tests/component_store_ttl.rs`, `rust/tests/component_sparse.rs`.
-/

namespace Ultrafine.Spec

/-! ## Delta

```
structure Delta (Id α : Type) where
  keep : Bool
  ent : Id → Option (Option α)
```
-/

section
variable {Id α : Type}

example (k : Bool) (e : Id → Option (Option α)) :
    (Delta.mk k e).keep = k ∧ (Delta.mk k e).ent = e := ⟨rfl, rfl⟩
example (d : Delta Id α) : d = ⟨d.keep, d.ent⟩ := rfl

example (d : Delta Id α) (m : Id → Option α) (q : Id) :
    d.get m q =
      (match d.ent q with
       | some e => e
       | none => match d.keep with
         | true => m q
         | false => none) := rfl

example : (Delta.empty : Delta Id α) = ⟨true, fun _ => none⟩ := rfl

example [DecidableEq Id] (d : Delta Id α) (id : Id) (e : Option α) :
    d.set id e = ⟨d.keep, fun q => if _ : id = q then some e else d.ent q⟩ := rfl

example (d1 d2 : Delta Id α) :
    Delta.seq d1 d2 =
      ⟨match d2.keep with
        | true => d1.keep
        | false => false,
       fun q => match d2.ent q with
        | some e => some e
        | none => match d2.keep with
          | true => d1.ent q
          | false => none⟩ := rfl
end

section
variable {Id Vec Pl : Type} [DecidableEq Id]

example (m : Id → Option (Vec × Pl)) (d : Delta Id (Vec × Pl)) (id : Id) (vec : Vec) (pl : Pl) :
    deltaStep m d (.upsert id vec pl) = d.set id (some (vec, pl)) := rfl
example (m : Id → Option (Vec × Pl)) (d : Delta Id (Vec × Pl)) (id : Id) :
    deltaStep m d (.delete id) = d.set id none := rfl
example (m : Id → Option (Vec × Pl)) (d : Delta Id (Vec × Pl)) (id : Id) (pl : Pl) :
    deltaStep m d (.updatePayload id pl) =
      (match d.get m id with
       | some r => d.set id (some (r.1, pl))
       | none => d) := rfl
example (m : Id → Option (Vec × Pl)) (d : Delta Id (Vec × Pl)) :
    deltaStep m d (WalOp.clear : WalOp Id Vec Pl) = ⟨false, fun _ => none⟩ := rfl
example (m : Id → Option (Vec × Pl)) (d : Delta Id (Vec × Pl)) (log : List (WalOp Id Vec Pl)) :
    deltaBuild m d log = log.foldl (deltaStep m) d := rfl
end

/-! ## Segmented scan

Over exact `Nat` keys, to state the masking and the segment layout alone. The scan over intervals is
in `Spec/Streaming`, and what a search returns in `Spec/Exact`.
-/

example (x : Nat) : insDesc x [] = [x] := rfl
example (x y : Nat) (ys : List Nat) :
    insDesc x (y :: ys) = if _ : y < x then x :: y :: ys else y :: insDesc x ys := rfl
example (l : List Nat) : insAll [] l = l := rfl
example (x : Nat) (xs l : List Nat) : insAll (x :: xs) l = insDesc x (insAll xs l) := rfl
example (k : Nat) (xs : List Nat) : topK k xs = (insAll xs []).take k := rfl
example (k : Nat) (acc : List Nat) : scanK k acc [] = acc := rfl
example (k x : Nat) (acc xs : List Nat) :
    scanK k acc (x :: xs) = scanK k ((insDesc x acc).take k) xs := rfl
example (dead : Nat → Bool) (i : Nat) : maskFrom dead i [] = [] := rfl
example (dead : Nat → Bool) (i x : Nat) (xs : List Nat) :
    maskFrom dead i (x :: xs) =
      (match dead i with
       | true => maskFrom dead (i + 1) xs
       | false => x :: maskFrom dead (i + 1) xs) := rfl
example (dead : Nat → Bool) : maskParts dead [] = [] := rfl
example (dead : Nat → Bool) (p : Nat × List Nat) (ps : List (Nat × List Nat)) :
    maskParts dead (p :: ps) = maskFrom dead p.1 p.2 ++ maskParts dead ps := rfl
example (k : Nat) (dead : Nat → Bool) (acc : List Nat) : scanParts k dead acc [] = acc := rfl
example (k : Nat) (dead : Nat → Bool) (acc : List Nat) (p : Nat × List Nat)
    (ps : List (Nat × List Nat)) :
    scanParts k dead acc (p :: ps) = scanParts k dead (scanK k acc (maskFrom dead p.1 p.2)) ps :=
  rfl
example (i : Nat) : layout i [] = [] := rfl
example (i : Nat) (s : List Nat) (ss : List (List Nat)) :
    layout i (s :: ss) = (i, s) :: layout (i + s.length) ss := rfl
example : concatAll [] = [] := rfl
example (s : List Nat) (ss : List (List Nat)) : concatAll (s :: ss) = s ++ concatAll ss := rfl

/-! ## Layered side structures -/

section
variable {α : Type}

example (t : Nat → Bool) (v : Nat → Option α) :
    (Layer.mk t v).touched = t ∧ (Layer.mk t v).val = v := ⟨rfl, rfl⟩
example (l : Layer α) : l = ⟨l.touched, l.val⟩ := rfl
example (d u : Nat → Bool) :
    (Plan3.mk d u).definite = d ∧ (Plan3.mk d u).uncertain = u := ⟨rfl, rfl⟩
example (p : Plan3) : p = ⟨p.definite, p.uncertain⟩ := rfl
example (p : Plan3) : p.Disjoint ↔ ∀ s, ¬ (p.definite s = true ∧ p.uncertain s = true) := Iff.rfl
example (f : α → Bool) (m : Nat → Option α) (p : Plan3) :
    p.Sound f m ↔
      ∀ s, (p.definite s = true → planOf f m s = true) ∧
        (p.definite s = false → p.uncertain s = false → planOf f m s = false) := Iff.rfl
example (below : Plan3) (touched : Nat → Bool) (layer : Plan3) :
    overlay3 below touched layer =
      ⟨overlay below.definite touched layer.definite,
       overlay below.uncertain touched layer.uncertain⟩ := rfl
example (eval : (Nat → Option α) → Plan3) (p : Plan3) : layeredPlan3 eval p [] = p := rfl
example (eval : (Nat → Option α) → Plan3) (p : Plan3) (l : Layer α) (ls : List (Layer α)) :
    layeredPlan3 eval p (l :: ls) =
      layeredPlan3 eval (overlay3 p l.touched (eval l.val)) ls := rfl
example (eval : (Nat → Option α) → Plan3) : Confined3 eval [] = True := rfl
example (eval : (Nat → Option α) → Plan3) (l : Layer α) (ls : List (Layer α)) :
    Confined3 eval (l :: ls) =
      ((∀ s, ((eval l.val).definite s = true → l.touched s = true) ∧
        ((eval l.val).uncertain s = true → l.touched s = true)) ∧ Confined3 eval ls) := rfl
example (l : Layer α) (m : Nat → Option α) (s : Nat) :
    overrideVal l m s = (match l.touched s with
      | true => l.val s
      | false => m s) := rfl
example (m : Nat → Option α) : readLayers m [] = m := rfl
example (m : Nat → Option α) (l : Layer α) (ls : List (Layer α)) :
    readLayers m (l :: ls) = readLayers (overrideVal l m) ls := rfl
example (f : α → Bool) (v : Nat → Option α) (s : Nat) :
    planOf f v s = (match v s with
      | some a => f a
      | none => false) := rfl
example (below touched layer : Nat → Bool) (s : Nat) :
    overlay below touched layer s = ((below s && !touched s) || layer s) := rfl
example (f : α → Bool) (p : Nat → Bool) : layeredPlan f p [] = p := rfl
example (f : α → Bool) (p : Nat → Bool) (l : Layer α) (ls : List (Layer α)) :
    layeredPlan f p (l :: ls) = layeredPlan f (overlay p l.touched (planOf f l.val)) ls := rfl
example (f : α → Bool) : Confined f [] = True := rfl
example (f : α → Bool) (l : Layer α) (ls : List (Layer α)) :
    Confined f (l :: ls) =
      ((∀ s, planOf f l.val s = true → l.touched s = true) ∧ Confined f ls) := rfl
end

section
variable (score : Nat → Nat)

example (t : Nat) : cntGe score t [] = 0 := rfl
example (t x : Nat) (xs : List Nat) :
    cntGe score t (x :: xs) = (match Nat.ble t (score x) with
      | true => cntGe score t xs + 1
      | false => cntGe score t xs) := rfl
example (p : Nat → Bool) : keepIf p [] = [] := rfl
example (p : Nat → Bool) (x : Nat) (xs : List Nat) :
    keepIf p (x :: xs) = (match p x with
      | true => x :: keepIf p xs
      | false => keepIf p xs) := rfl
example (k : Nat) (xs : List Nat) (s : Nat) :
    inTopTies score k xs s = Nat.blt (cntGe score (score s + 1) xs) k := rfl
example (k : Nat) (xs : List Nat) : topTies score k xs = keepIf (inTopTies score k xs) xs := rfl
example : layersAll [] = [] := rfl
example (p : List Nat) (keep : Nat → Bool) (ps : List (List Nat × (Nat → Bool))) :
    layersAll ((p, keep) :: ps) = p ++ layersAll ps := rfl
example : layersCands [] = [] := rfl
example (p : List Nat) (keep : Nat → Bool) (ps : List (List Nat × (Nat → Bool))) :
    layersCands ((p, keep) :: ps) = keepIf keep p ++ layersCands ps := rfl
example (k : Nat) : Covers score k [] = True := rfl
example (k : Nat) (p : List Nat) (keep : Nat → Bool) (ps : List (List Nat × (Nat → Bool))) :
    Covers score k ((p, keep) :: ps) =
      ((∀ x, x ∈ p → inTopTies score k p x = true → keep x = true) ∧ Covers score k ps) := rfl
example (k : Nat) : exactLayers score k [] = [] := rfl
example (k : Nat) (p : List Nat) (ps : List (List Nat)) :
    exactLayers score k (p :: ps) = (p, inTopTies score k p) :: exactLayers score k ps := rfl
example (xs : List Nat) : posSlots score xs = keepIf (fun s => Nat.blt 0 (score s)) xs := rfl
end

/-! ## Headline theorems -/

/-- Main plus the Delta built from the WAL ops since Main reads as replaying those ops. -/
theorem layout_delta_replay {Id Vec Pl : Type} [DecidableEq Id] (main : WalStore Id Vec Pl)
    (log : List (WalOp Id Vec Pl)) (q : Id) :
    lookup (replay main log) q =
      (deltaBuild (lookup main) Delta.empty log).get (lookup main) q :=
  delta_replay_sound main log q

/-- The Delta of `head ++ tail` reads as the Delta of `head` followed, right-biased, by the
    Delta of `tail` built over what Main plus `head` reads as: one chunk per checkpoint. -/
theorem layout_delta_chunks {Id Vec Pl : Type} [DecidableEq Id] (main : WalStore Id Vec Pl)
    (head tail : List (WalOp Id Vec Pl)) (q : Id) :
    let d1 := deltaBuild (lookup main) Delta.empty head
    (deltaBuild (lookup main) Delta.empty (head ++ tail)).get (lookup main) q =
      (Delta.seq d1 (deltaBuild (d1.get (lookup main)) Delta.empty tail)).get (lookup main) q :=
  delta_chunks_sound main head tail q

/-- Reading through `seq d1 d2` is reading through `d2` over (`d1` over Main). -/
theorem layout_seq_get {Id α : Type} (d1 d2 : Delta Id α) (m : Id → Option α) (q : Id) :
    (Delta.seq d1 d2).get m q = d2.get (d1.get m) q :=
  Delta.seq_get d1 d2 m q

/-- Chunk merges may group adjacent chunks either way. -/
theorem layout_seq_assoc {Id α : Type} (a b c : Delta Id α) (m : Id → Option α) (q : Id) :
    (Delta.seq (Delta.seq a b) c).get m q = (Delta.seq a (Delta.seq b c)).get m q :=
  Delta.seq_assoc a b c m q

/-- A fold replaces Main by any map that reads as Main plus the folded chunks `d1`; the
    chunks `d2` written meanwhile are kept unchanged, and no read changes. -/
theorem layout_fold {Id α : Type} (m m' : Id → Option α) (d1 d2 : Delta Id α)
    (hfold : ∀ x, m' x = d1.get m x) (q : Id) :
    d2.get m' q = (Delta.seq d1 d2).get m q :=
  fold_keeps_later_chunks m m' d1 d2 hfold q

/-- A masked scan of contiguous segments into one bounded accumulator returns the top `k`
    masked keys of the whole store. -/
theorem layout_segmented_topk (k : Nat) (dead : Nat → Bool) (segs : List (List Nat)) :
    scanParts k dead [] (layout 0 segs) = topK k (maskFrom dead 0 (concatAll segs)) :=
  segmented_topK k dead segs

/-- Scanning two adjacent parts in either order gives the same top `k`. -/
theorem layout_scan_order {k : Nat} (dead : Nat → Bool) (p q : Nat × List Nat)
    (ps : List (Nat × List Nat)) (acc : List Nat) (h : acc.take k = acc) :
    scanParts k dead acc (p :: q :: ps) = scanParts k dead acc (q :: p :: ps) :=
  scanParts_swap k dead p q ps acc h

/-- A filter (or TTL mask) combined layer by layer as `(below − touched) ∪ layer` is the
    predicate over what Main under the layers reads as, when each layer's result lies inside
    the slots it touched. -/
theorem layout_layered_plan {α : Type} (f : α → Bool) (m : Nat → Option α)
    (ls : List (Layer α)) (h : Confined f ls) (s : Nat) :
    layeredPlan f (planOf f m) ls s = planOf f (readLayers m ls) s :=
  layeredPlan_sound f ls (planOf f m) m h (fun _ => rfl) s

/-- A fold replaces Main by Main overridden with a layer; the overlay of the layer over a plan
    of Main is the plan of the folded Main. -/
theorem layout_fold_plan {α : Type} (f : α → Bool) (l : Layer α) (m : Nat → Option α)
    (hl : ∀ s, planOf f l.val s = true → l.touched s = true) (s : Nat) :
    overlay (planOf f m) l.touched (planOf f l.val) s = planOf f (overrideVal l m) s :=
  overlay_step f l (planOf f m) m hl (fun _ => rfl) s

/-- The top `k` with the `k`-th tie class over the union of the layers' candidates is that
    over all rows, as a list in layer order, when each layer's candidates include its own
    top `k` with ties. -/
theorem layout_layered_topTies (score : Nat → Nat) (k : Nat)
    (ps : List (List Nat × (Nat → Bool))) (h : Covers score k ps) :
    topTies score k (layersCands ps) = topTies score k (layersAll ps) :=
  topTies_cands score k ps h

/-- Layers that each return exactly their top `k` with ties. -/
theorem layout_layered_topTies_exact (score : Nat → Nat) (k : Nat) (ps : List (List Nat)) :
    topTies score k (layersCands (exactLayers score k ps)) = topTies score k (concatAll ps) := by
  rw [topTies_cands score k _ (exactLayers_covers score k ps), exactLayers_all]

/-- Sparse search drops zero-scoring slots (`score s > 0`): taking each layer's top `k` with
    ties over its positive-scoring slots and merging equals that over all positive-scoring
    slots. -/
theorem layout_layered_topTies_pos_exact (score : Nat → Nat) (k : Nat) (ps : List (List Nat)) :
    topTies score k (layersCands (exactLayers score k (ps.map (posSlots score)))) =
      topTies score k (posSlots score (concatAll ps)) :=
  layered_topTies_pos_exact score k ps

/-- Three-valued filter evaluation (`MetaLayers::evaluate`): layering disjoint, sound per-layer
    plans whose `definite` and `uncertain` sets lie inside `touched` preserves disjointness and
    three-valued soundness over `readLayers`. -/
theorem layout_layered_plan3_sound {α : Type} (f : α → Bool) (eval : (Nat → Option α) → Plan3)
    (heval : ∀ v, (eval v).Disjoint ∧ (eval v).Sound f v)
    (ls : List (Layer α)) (p : Plan3) (m : Nat → Option α)
    (hc : Confined3 eval ls) (hpd : p.Disjoint) (hps : p.Sound f m) :
    (layeredPlan3 eval p ls).Disjoint ∧ (layeredPlan3 eval p ls).Sound f (readLayers m ls) :=
  layeredPlan3_sound f eval heval ls p m hc hpd hps

/-- `streaming_segmented_certificate` and `streaming_segmented_rev_certificate`
    (`Spec/Streaming`) for Main + Delta parts: scanning each part over `TrackedVal` intervals and
    merging in forward or reverse part order finalizes to `certifyTopK k scores`. Other merge
    orders are covered by `streaming_certificate`. -/
theorem layout_segmented_streaming (k : Nat) (hk : 0 < k) (scores : List TrackedVal)
    (hn : k ≤ scores.length) (segs : List (List Doc))
    (hsegs : concatDocs segs = enumFrom 0 scores) :
    SameResult ((scanSegmented k segs).finalize k scores.length) (certifyTopK k scores) ∧
      SameResult ((scanSegmentedRev k segs).finalize k scores.length) (certifyTopK k scores) :=
  ⟨segmented_streaming_eq_certify k hk scores hn segs hsegs,
   segmented_streaming_rev_eq_certify k hk scores hn segs hsegs⟩

end Ultrafine.Spec
