import Ultrafine.Wal.Delta
import Ultrafine.Guard.Segments

/-!
# Spec: Main + Delta layout

Reads go through an immutable Main and a Delta of the entries written since Main was built.
A Delta entry overrides Main for its id (`none` deletes); a Delta that starts with `Clear`
hides Main (`keep = false`). Delta chunks combine right-biased, so adjacent chunks may merge
in any grouping and a fold may replace Main by Main plus a prefix of chunks.

Searches scan Main and the Delta parts, each from its first slot, into one bounded top-k
accumulator under a deletion mask over all slots. The result is the top `k` of the masked
keys of the whole store, in any part order.

Rust: `rust/src/store/ids.rs`, `rust/src/store/chunks.rs`, `rust/src/store/vectors.rs`,
`StreamingTopK` in `rust/src/engine/`. Not compared against Lean; the Rust side is covered by
the model-based component tests (`rust/tests/component_store_chunks.rs`,
`rust/tests/component_store_concurrent.rs`).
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

/-! ## Segmented scan -/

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

/-- Scanning two parts in either order gives the same top `k`. -/
theorem layout_scan_order {k : Nat} (dead : Nat → Bool) (p q : Nat × List Nat)
    (ps : List (Nat × List Nat)) (acc : List Nat) (h : acc.take k = acc) :
    scanParts k dead acc (p :: q :: ps) = scanParts k dead acc (q :: p :: ps) :=
  scanParts_swap k dead p q ps acc h

end Ultrafine.Spec
