import Ultrafine.Wal.Model

namespace Ultrafine

/-! ## Main + Delta: a right-biased overlay of WAL replay

The store reads through an immutable Main map and a Delta of entries written since Main was
built. A Delta entry `some e` overrides Main for its id (`e = none` is a deletion); an id
without an entry reads through to Main, unless the Delta comes from a `Clear` (`keep =
false`), which hides Main. Delta chunks combine right-biased (`Delta.seq`), so adjacent chunks
merge and a fold turns a prefix of chunks into a new Main without changing any read.

All statements are pointwise in the id: equality of functions would need `funext`, which
depends on `Quot.sound`.

Rust: `rust/src/store/ids.rs` (id map Main + Delta), `rust/src/store/chunks.rs` (delta
chunks, binary-counter merges, disk fold). The Rust deletion bitset is the `none` entries of
the Delta over Main's slots.
-/

structure Delta (Id α : Type) where
  keep : Bool
  ent : Id → Option (Option α)

namespace Delta

variable {Id α : Type}

/-- Read `q` through `d` over the Main map `m`. -/
def get (d : Delta Id α) (m : Id → Option α) (q : Id) : Option α :=
  match d.ent q with
  | some e => e
  | none =>
    match d.keep with
    | true => m q
    | false => none

def empty : Delta Id α := ⟨true, fun _ => none⟩

def set [DecidableEq Id] (d : Delta Id α) (id : Id) (e : Option α) : Delta Id α :=
  ⟨d.keep, fun q => if _ : id = q then some e else d.ent q⟩

/-- `d1` then `d2`: entries of `d2` win, and a `d2` that hides Main hides `d1` too. -/
def seq (d1 d2 : Delta Id α) : Delta Id α :=
  ⟨match d2.keep with
    | true => d1.keep
    | false => false,
   fun q =>
    match d2.ent q with
    | some e => some e
    | none =>
      match d2.keep with
      | true => d1.ent q
      | false => none⟩

theorem get_congr (d : Delta Id α) {f g : Id → Option α} (h : ∀ x, f x = g x) (q : Id) :
    d.get f q = d.get g q := by
  unfold get
  cases d.ent q with
  | some e => rfl
  | none =>
    cases d.keep with
    | true => exact h q
    | false => rfl

theorem empty_get (m : Id → Option α) (q : Id) : (empty : Delta Id α).get m q = m q := rfl

/-- Reading through `seq d1 d2` is reading through `d2` over (`d1` over Main). -/
theorem seq_get (d1 d2 : Delta Id α) (m : Id → Option α) (q : Id) :
    (seq d1 d2).get m q = d2.get (d1.get m) q := by
  dsimp only [seq, get]
  cases d2.ent q with
  | some e => rfl
  | none =>
    cases d2.keep with
    | false => rfl
    | true => rfl

/-- Chunk merges may group adjacent chunks either way. -/
theorem seq_assoc (a b c : Delta Id α) (m : Id → Option α) (q : Id) :
    (seq (seq a b) c).get m q = (seq a (seq b c)).get m q := by
  rw [seq_get, seq_get, seq_get]
  exact get_congr c (fun x => seq_get a b m x) q

end Delta

open Delta

/-- The Delta after one more WAL op, over Main `m`. `UpdatePayload` reads the current
    record through the Delta, as Rust reads it from the current version. -/
def deltaStep {Id Vec Pl : Type} [DecidableEq Id] (m : Id → Option (Vec × Pl))
    (d : Delta Id (Vec × Pl)) : WalOp Id Vec Pl → Delta Id (Vec × Pl)
  | .upsert id vec pl => d.set id (some (vec, pl))
  | .delete id => d.set id none
  | .updatePayload id pl =>
    match d.get m id with
    | some r => d.set id (some (r.1, pl))
    | none => d
  | .clear => ⟨false, fun _ => none⟩

def deltaBuild {Id Vec Pl : Type} [DecidableEq Id] (m : Id → Option (Vec × Pl))
    (d : Delta Id (Vec × Pl)) (log : List (WalOp Id Vec Pl)) : Delta Id (Vec × Pl) :=
  log.foldl (deltaStep m) d

theorem set_get_eq {Id α : Type} [DecidableEq Id] (d : Delta Id α) (id : Id) (e : Option α)
    (m : Id → Option α) : (d.set id e).get m id = e := by
  unfold Delta.set Delta.get
  change (match (if _ : id = id then some e else d.ent id) with
    | some e => e
    | none => match d.keep with | true => m id | false => none) = e
  rw [dite_eq_left rfl]

theorem set_get_ne {Id α : Type} [DecidableEq Id] (d : Delta Id α) (id q : Id) (e : Option α)
    (m : Id → Option α) (hne : ¬ id = q) : (d.set id e).get m q = d.get m q := by
  unfold Delta.set Delta.get
  change (match (if _ : id = q then some e else d.ent q) with
    | some e => e
    | none => match d.keep with | true => m q | false => none) = _
  rw [dite_eq_right hne]

theorem deltaStep_sound {Id Vec Pl : Type} [DecidableEq Id] (m : Id → Option (Vec × Pl))
    (s : WalStore Id Vec Pl) (d : Delta Id (Vec × Pl)) (hs : ∀ q, lookup s q = d.get m q)
    (op : WalOp Id Vec Pl) (q : Id) :
    lookup (applyOp s op) q = (deltaStep m d op).get m q := by
  cases op with
  | upsert id vec pl =>
    rw [lookup_applyOp_upsert]
    change _ = (d.set id (some (vec, pl))).get m q
    cases (inferInstance : Decidable (id = q)) with
    | isTrue h =>
      subst h
      rw [dite_eq_left rfl, set_get_eq]
    | isFalse h =>
      rw [dite_eq_right h, set_get_ne d id q _ m h]
      exact hs q
  | delete id =>
    rw [lookup_applyOp_delete]
    change _ = (d.set id none).get m q
    cases (inferInstance : Decidable (id = q)) with
    | isTrue h =>
      subst h
      rw [dite_eq_left rfl, set_get_eq]
    | isFalse h =>
      rw [dite_eq_right h, set_get_ne d id q _ m h]
      exact hs q
  | updatePayload id pl =>
    rw [lookup_applyOp_updatePayload]
    change _ = (match d.get m id with
      | some r => d.set id (some (r.1, pl))
      | none => d).get m q
    cases (inferInstance : Decidable (id = q)) with
    | isTrue h =>
      subst h
      rw [dite_eq_left rfl, hs id]
      cases hg : d.get m id with
      | some r =>
        change some (r.1, pl) = (d.set id (some (r.1, pl))).get m id
        rw [set_get_eq]
      | none =>
        change none = d.get m id
        rw [hg]
    | isFalse h =>
      rw [dite_eq_right h, hs q]
      cases d.get m id with
      | some r => rw [set_get_ne d id q _ m h]
      | none => rfl
  | clear => rfl

theorem deltaBuild_sound {Id Vec Pl : Type} [DecidableEq Id] (m : Id → Option (Vec × Pl))
    (log : List (WalOp Id Vec Pl)) :
    ∀ (s : WalStore Id Vec Pl) (d : Delta Id (Vec × Pl)), (∀ q, lookup s q = d.get m q) →
      ∀ q, lookup (replay s log) q = (deltaBuild m d log).get m q := by
  induction log with
  | nil => intro s d hs; exact hs
  | cons op rest ih =>
    intro s d hs
    exact ih (applyOp s op) (deltaStep m d op) (deltaStep_sound m s d hs op)

/-- Main plus the Delta built from the WAL ops since Main reads as replaying those ops. -/
theorem delta_replay_sound {Id Vec Pl : Type} [DecidableEq Id] (main : WalStore Id Vec Pl)
    (log : List (WalOp Id Vec Pl)) (q : Id) :
    lookup (replay main log) q =
      (deltaBuild (lookup main) Delta.empty log).get (lookup main) q :=
  deltaBuild_sound (lookup main) log main Delta.empty (fun _ => rfl) q

/-- The Delta of a log is the right-biased combine of the Deltas of its pieces, each built
    over what the pieces before it read as. -/
theorem delta_chunks_sound {Id Vec Pl : Type} [DecidableEq Id] (main : WalStore Id Vec Pl)
    (head tail : List (WalOp Id Vec Pl)) (q : Id) :
    let d1 := deltaBuild (lookup main) Delta.empty head
    (deltaBuild (lookup main) Delta.empty (head ++ tail)).get (lookup main) q =
      (Delta.seq d1 (deltaBuild (d1.get (lookup main)) Delta.empty tail)).get (lookup main) q := by
  intro d1
  rw [Delta.seq_get, ← delta_replay_sound main (head ++ tail) q, replay_append]
  exact deltaBuild_sound (d1.get (lookup main)) tail (replay main head) Delta.empty
    (fun x => delta_replay_sound main head x) q

/-- A disk fold: replacing Main by any map that reads as Main plus the folded chunk `d1`, and
    keeping the later chunk `d2` unchanged, changes no read. -/
theorem fold_keeps_later_chunks {Id α : Type} (m m' : Id → Option α) (d1 d2 : Delta Id α)
    (hfold : ∀ x, m' x = d1.get m x) (q : Id) :
    d2.get m' q = (Delta.seq d1 d2).get m q := by
  rw [Delta.seq_get]
  exact Delta.get_congr d2 hfold q

end Ultrafine
