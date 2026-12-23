import Ultrafine.Wal.Model

/-!
# At most one live slot per id

Every op keeps at most one live slot per id, so the live slots of a replayed store are the graph
of `lookup`. `ultrafine-guard --mode wal-replay` prints `liveEntries`; this is what makes its
output a statement about reads.
-/

namespace Ultrafine

variable {Id Vec Pl : Type} [DecidableEq Id]

/-- No id has two live slots. -/
def OneLive : WalStore Id Vec Pl → Prop
  | [] => True
  | .tombstone :: rest => OneLive rest
  | .live k _ _ :: rest => lookup rest k = none ∧ OneLive rest

theorem oneLive_tombstoneId (t : Id) : ∀ s : WalStore Id Vec Pl, OneLive s →
    OneLive (tombstoneId t s)
  | [], _ => trivial
  | .tombstone :: rest, h => oneLive_tombstoneId t rest h
  | .live k v p :: rest, h => by
    change OneLive ((if _ : k = t then SlotEntry.tombstone else .live k v p) :: tombstoneId t rest)
    cases (inferInstance : Decidable (k = t)) with
    | isTrue e => rw [dite_eq_left e]; exact oneLive_tombstoneId t rest h.2
    | isFalse e =>
      rw [dite_eq_right e]
      exact ⟨(lookup_tombstoneId_ne t k e rest).trans h.1, oneLive_tombstoneId t rest h.2⟩

theorem lookup_setPayload_none (t : Id) (pl : Pl) (q : Id) {s : WalStore Id Vec Pl}
    (h : lookup s q = none) : lookup (setPayload t pl s) q = none := by
  cases (inferInstance : Decidable (q = t)) with
  | isTrue e => subst e; rw [lookup_setPayload_eq, h]; rfl
  | isFalse e => rw [lookup_setPayload_ne t q pl e]; exact h

theorem oneLive_setPayload (t : Id) (pl : Pl) : ∀ s : WalStore Id Vec Pl, OneLive s →
    OneLive (setPayload t pl s)
  | [], _ => trivial
  | .tombstone :: rest, h => oneLive_setPayload t pl rest h
  | .live k v p :: rest, h => by
    change OneLive ((if _ : k = t then SlotEntry.live k v pl else .live k v p) ::
      setPayload t pl rest)
    have h2 := lookup_setPayload_none t pl k h.1
    cases (inferInstance : Decidable (k = t)) with
    | isTrue e => rw [dite_eq_left e]; exact ⟨h2, oneLive_setPayload t pl rest h.2⟩
    | isFalse e => rw [dite_eq_right e]; exact ⟨h2, oneLive_setPayload t pl rest h.2⟩

theorem lookup_live_none {k q : Id} {v : Vec} {p : Pl} {rest : WalStore Id Vec Pl}
    (h : lookup (.live k v p :: rest) q = none) : k ≠ q ∧ lookup rest q = none := by
  have h2 : (match lookup rest q with
    | some r => some r
    | none => if _ : k = q then some (v, p) else none) = none := h
  cases hr : lookup rest q with
  | some r => rw [hr] at h2; exact nomatch h2
  | none =>
    rw [hr] at h2
    refine ⟨fun e => ?_, rfl⟩
    have h3 : (if _ : k = q then some (v, p) else none) = none := h2
    rw [dite_eq_left e] at h3
    exact nomatch h3

theorem oneLive_append (k : Id) (v : Vec) (p : Pl) : ∀ s : WalStore Id Vec Pl, OneLive s →
    lookup s k = none → OneLive (s ++ [.live k v p])
  | [], _, _ => ⟨rfl, trivial⟩
  | .tombstone :: rest, h, hk => oneLive_append k v p rest h hk
  | .live k' v' p' :: rest, h, hk => by
    have h2 := lookup_live_none hk
    refine ⟨(lookup_append rest [.live k v p] k').trans ?_, oneLive_append k v p rest h.2 h2.2⟩
    have h3 : lookup ([.live k v p] : WalStore Id Vec Pl) k' = none :=
      dite_eq_right (fun e => h2.1 e.symm)
    rw [h3]
    exact h.1

theorem oneLive_applyOp (s : WalStore Id Vec Pl) (h : OneLive s) :
    ∀ op : WalOp Id Vec Pl, OneLive (applyOp s op)
  | .upsert id vec pl =>
    oneLive_append id vec pl _ (oneLive_tombstoneId id s h) (lookup_tombstoneId_eq id s)
  | .delete id => oneLive_tombstoneId id s h
  | .updatePayload id pl => oneLive_setPayload id pl s h
  | .clear => trivial

/-- Replay keeps at most one live slot per id. -/
theorem oneLive_replay : ∀ (log : List (WalOp Id Vec Pl)) (s : WalStore Id Vec Pl), OneLive s →
    OneLive (replay s log)
  | [], _, h => h
  | op :: log, s, h => oneLive_replay log (applyOp s op) (oneLive_applyOp s h op)

theorem oneLive_compact : ∀ s : WalStore Id Vec Pl, OneLive s → OneLive (compact s)
  | [], _ => trivial
  | .tombstone :: rest, h => oneLive_compact rest h
  | .live k _ _ :: rest, h =>
    ⟨(compact_preserves_live rest k).trans h.1, oneLive_compact rest h.2⟩

/-- The live entries of a store with one live slot per id are exactly what `lookup` returns. -/
theorem mem_liveEntries_iff (k : Id) (v : Vec) (p : Pl) : ∀ s : WalStore Id Vec Pl, OneLive s →
    ((k, v, p) ∈ liveEntries s ↔ lookup s k = some (v, p))
  | [], _ => ⟨fun h => (nomatch h), fun h => (nomatch h)⟩
  | .tombstone :: rest, h => mem_liveEntries_iff k v p rest h
  | .live k' v' p' :: rest, h => by
    have ih := mem_liveEntries_iff k v p rest h.2
    have e : lookup (.live k' v' p' :: rest) k = (match lookup rest k with
      | some r => some r
      | none => if _ : k' = k then some (v', p') else none) := rfl
    constructor
    · intro hm
      have hm2 : (k, v, p) ∈ (k', v', p') :: liveEntries rest := hm
      cases hm2 with
      | head => rw [e, h.1]; exact dite_eq_left rfl
      | tail _ h2 => rw [e, ih.mp h2]
    · intro hl
      rw [e] at hl
      change (k, v, p) ∈ (k', v', p') :: liveEntries rest
      cases hr : lookup rest k with
      | some r =>
        rw [hr] at hl
        exact List.Mem.tail _ (ih.mpr (hr.trans hl))
      | none =>
        rw [hr] at hl
        have hl2 : (if _ : k' = k then some (v', p') else none) = some (v, p) := hl
        cases (inferInstance : Decidable (k' = k)) with
        | isFalse e2 => rw [dite_eq_right e2] at hl2; exact nomatch hl2
        | isTrue e2 =>
          rw [dite_eq_left e2] at hl2
          cases hl2
          subst e2
          exact List.Mem.head _

/-- Compaction keeps the live entries and their order. -/
theorem liveEntries_compact {Id Vec Pl : Type} : ∀ s : WalStore Id Vec Pl,
    liveEntries (compact s) = liveEntries s
  | [] => rfl
  | .tombstone :: rest => liveEntries_compact rest
  | .live k v p :: rest => congrArg ((k, v, p) :: ·) (liveEntries_compact rest)

end Ultrafine
