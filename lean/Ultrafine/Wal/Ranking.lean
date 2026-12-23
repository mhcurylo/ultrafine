import Ultrafine.Wal.Live
import Ultrafine.Guard.Exact

/-!
# The ranking of a store by exact key, then id

`ById` (`rust/src/store/search.rs`) ranks equal exact keys by record id. A replayed store has one
live slot per id, so the ids are distinct and the ranking is a function of what the store reads
as: slot order, and so insertion order, re-upserts and compaction, cannot change it. Ids are
`Nat`, as Rust's 128-bit `RecordId` values.
-/

namespace Ultrafine

variable {Vec Pl : Type}

/-- The live records that a filter `keep` admits, in slot order: id and exact key. -/
def storeDocs (keep : Nat → Vec × Pl → Bool) (key : Vec → Int) : WalStore Nat Vec Pl → List Keyed
  | [] => []
  | .tombstone :: rest => storeDocs keep key rest
  | .live k v p :: rest =>
    match keep k (v, p) with
    | true => (k, key v) :: storeDocs keep key rest
    | false => storeDocs keep key rest

theorem storeDocs_cnt_live (keep : Nat → Vec × Pl → Bool) (key : Vec → Int) (k : Nat) (v : Vec)
    (p : Pl) (rest : WalStore Nat Vec Pl) (q : Keyed → Bool) :
    cnt q (storeDocs keep key (.live k v p :: rest)) ≤
      (q (k, key v)).toNat + cnt q (storeDocs keep key rest) := by
  change cnt q (match keep k (v, p) with
    | true => (k, key v) :: storeDocs keep key rest
    | false => storeDocs keep key rest) ≤ _
  cases keep k (v, p) with
  | true => exact Nat.le_refl _
  | false => exact Nat.le_add_left _ _

theorem storeDocs_absent (keep : Nat → Vec × Pl → Bool) (key : Vec → Int) (t : Nat) :
    ∀ s : WalStore Nat Vec Pl, lookup s t = none →
      cnt (fun x : Keyed => decide (x.1 = t)) (storeDocs keep key s) = 0
  | [], _ => rfl
  | .tombstone :: rest, h => storeDocs_absent keep key t rest h
  | .live k v p :: rest, h => by
    have h2 := lookup_live_none h
    have h3 := storeDocs_cnt_live keep key k v p rest (fun x : Keyed => decide (x.1 = t))
    have e : decide (k = t) = false := decide_eq_false h2.1
    change _ ≤ (decide (k = t)).toNat + _ at h3
    rw [e, storeDocs_absent keep key t rest h2.2] at h3
    exact Nat.le_antisymm h3 (Nat.zero_le _)

/-- One live slot per id: no two documents share an id. -/
theorem storeDocs_distinct (keep : Nat → Vec × Pl → Bool) (key : Vec → Int) :
    ∀ s : WalStore Nat Vec Pl, OneLive s → DistinctK (storeDocs keep key s)
  | [], _ => fun _ => Nat.zero_le _
  | .tombstone :: rest, h => storeDocs_distinct keep key rest h
  | .live k v p :: rest, h => fun t => by
    refine Nat.le_trans
      (storeDocs_cnt_live keep key k v p rest (fun x : Keyed => decide (x.1 = t))) ?_
    change (decide (k = t)).toNat + _ ≤ 1
    cases (inferInstance : Decidable (k = t)) with
    | isTrue e =>
      rw [storeDocs_absent keep key t rest (e ▸ h.1)]
      exact Bool.toNat_le _
    | isFalse e =>
      rw [decide_eq_false e]
      exact Nat.le_trans (Nat.le_of_eq (Nat.zero_add _)) (storeDocs_distinct keep key rest h.2 t)

/-- The documents are the admitted records that `lookup` returns. -/
theorem mem_storeDocs_iff (keep : Nat → Vec × Pl → Bool) (key : Vec → Int) (d : Keyed) :
    ∀ s : WalStore Nat Vec Pl, OneLive s →
      (Mem d (storeDocs keep key s) ↔
        ∃ r, lookup s d.1 = some r ∧ keep d.1 r = true ∧ d.2 = key r.1)
  | [], _ => ⟨fun h => (nomatch h), fun ⟨_, h, _⟩ => (nomatch h)⟩
  | .tombstone :: rest, h => mem_storeDocs_iff keep key d rest h
  | .live k v p :: rest, h => by
    have ih := mem_storeDocs_iff keep key d rest h.2
    have e : lookup (.live k v p :: rest) d.1 = (match lookup rest d.1 with
      | some r => some r
      | none => if _ : k = d.1 then some (v, p) else none) := rfl
    have up : Mem d (storeDocs keep key rest) →
        ∃ r, lookup (.live k v p :: rest) d.1 = some r ∧ keep d.1 r = true ∧ d.2 = key r.1 := by
      intro hm
      match ih.mp hm with
      | ⟨r, h1, h2⟩ => exact ⟨r, by rw [e, h1], h2⟩
    change Mem d (match keep k (v, p) with
      | true => (k, key v) :: storeDocs keep key rest
      | false => storeDocs keep key rest) ↔ _
    constructor
    · intro hm
      cases hk : keep k (v, p) with
      | false => rw [hk] at hm; exact up hm
      | true =>
        rw [hk] at hm
        cases mem_cons_elim (show Mem d ((k, key v) :: storeDocs keep key rest) from hm) with
        | inr h2 => exact up h2
        | inl h2 =>
          subst h2
          refine ⟨(v, p), ?_, hk, rfl⟩
          rw [e]
          change (match lookup rest k with
            | some r => some r
            | none => if _ : k = k then some (v, p) else none) = _
          rw [h.1]
          exact dite_eq_left rfl
    · intro ⟨r, h1, h2, h3⟩
      rw [e] at h1
      cases hr : lookup rest d.1 with
      | some r2 =>
        rw [hr] at h1
        have hm := ih.mpr ⟨r, hr.trans h1, h2, h3⟩
        cases keep k (v, p) with
        | true => exact Mem.tail hm
        | false => exact hm
      | none =>
        rw [hr] at h1
        have h4 : (if _ : k = d.1 then some (v, p) else none) = some r := h1
        cases (inferInstance : Decidable (k = d.1)) with
        | isFalse e2 => rw [dite_eq_right e2] at h4; exact nomatch h4
        | isTrue e2 =>
          rw [dite_eq_left e2] at h4
          cases h4
          have e3 : keep k (v, p) = true := by rw [e2]; exact h2
          have e4 : d = (k, key v) := by
            rw [e2]
            exact (show d = (d.1, d.2) from rfl).trans (congrArg (Prod.mk d.1) h3)
          rw [e3, e4]
          exact Mem.head

/-- Stores that read the same rank the same. -/
theorem ranking_of_equiv (keep : Nat → Vec × Pl → Bool) (key : Vec → Int)
    {s1 s2 : WalStore Nat Vec Pl} (h1 : OneLive s1) (h2 : OneLive s2) (h : StoreEquiv s1 s2) :
    sortK (storeDocs keep key s1) = sortK (storeDocs keep key s2) :=
  sortedK_ext _ _ (sortedK_sortK _ (storeDocs_distinct keep key s1 h1))
    (sortedK_sortK _ (storeDocs_distinct keep key s2 h2)) (fun d => by
      refine (mem_sortK _ d).trans (Iff.trans ?_ (mem_sortK _ d).symm)
      refine (mem_storeDocs_iff keep key d s1 h1).trans
        (Iff.trans ?_ (mem_storeDocs_iff keep key d s2 h2).symm)
      exact ⟨fun ⟨r, a, b⟩ => ⟨r, (h d.1).symm.trans a, b⟩, fun ⟨r, a, b⟩ => ⟨r, (h d.1).trans a, b⟩⟩)

end Ultrafine
