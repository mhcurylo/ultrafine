import Ultrafine.Guard.Metric

/-!
# Roadmap 16c: Pass 1 never decides a tie at the `k`-th key (zero axioms)

The store breaks exact-key ties by record id in Pass 2 (`rust/src/engine/certify.rs`, `TieOrder`;
`rust/src/store/search.rs`, `ById`). That is sound only if every member of a tie class that straddles
the `k / k+1` cut reaches Pass 2. Here: a doc whose true key `t` has at least `k + 1` keys
`≥ t` (the class reaches past `k`) and fewer than `k` keys `> t` (it reaches into the top `k`)
is neither a sure winner nor pruned, so it is a boundary doc, read exactly, and the tie order
alone decides it.

Both are corollaries of `certifyTopK_winners_sound` / `certifyTopK_pruned_sound` (cosine) and
`metric_winners_sound` / `metric_pruned_sound` (Dot / L2 on shifted intervals, exact `i128`
keys).
-/

namespace Ultrafine

/-- Membership in a `List Nat` is decided (zero axioms, by `Nat.decEq`). -/
theorem mem_or_not (a : Nat) : ∀ (l : List Nat), Mem a l ∨ ¬ Mem a l
  | [] => Or.inr (fun h => nomatch h)
  | x :: xs =>
    match Nat.decEq a x with
    | isTrue h => Or.inl (h ▸ Mem.head)
    | isFalse hne =>
      match mem_or_not a xs with
      | Or.inl hm => Or.inl (Mem.tail hm)
      | Or.inr hn => Or.inr (fun hm => by
          cases hm with
          | head => exact hne rfl
          | tail ht => exact hn ht)

/-- Cosine: a straddling tie-class member is a boundary doc. -/
theorem tie_class_survives (k : Nat) (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (i : Nat) (ti : Int) (hat : AtIdx trues i ti)
    (hge : k + 1 ≤ countTrueGe ti trues) (hgt : countTrueGt ti trues < k) :
    ¬ Mem i (certifyTopK k scores).sureWinners ∧ Mem i (certifyTopK k scores).boundary := by
  have hnw : ¬ Mem i (certifyTopK k scores).sureWinners := fun hmem =>
    Nat.not_succ_le_self k
      (Nat.le_trans hge (certifyTopK_winners_sound k scores trues hpw i ti hat hmem))
  refine ⟨hnw, ?_⟩
  cases mem_or_not i (certifyTopK k scores).boundary with
  | inl hb => exact hb
  | inr hnb =>
    exact absurd (Nat.lt_of_le_of_lt
      (certifyTopK_pruned_sound k scores trues hpw i ti hat hnw hnb) hgt) (Nat.lt_irrefl k)

/-- Dot / L2: the same for exact keys certified through floored shifted intervals. -/
theorem metric_tie_class_survives (P k : Nat) (scores : List TrackedVal) (keys floors : List Int)
    (hpw : PointwiseContains scores floors) (hf : FloorOf P keys floors)
    (i : Nat) (Ki : Int) (hat : AtIdx keys i Ki)
    (hge : k + 1 ≤ countTrueGe Ki keys) (hgt : countTrueGt Ki keys < k) :
    ¬ Mem i (certifyTopK k scores).sureWinners ∧ Mem i (certifyTopK k scores).boundary := by
  have hnw : ¬ Mem i (certifyTopK k scores).sureWinners := fun hmem =>
    Nat.not_succ_le_self k
      (Nat.le_trans hge (metric_winners_sound P k scores keys floors hpw hf i Ki hat hmem))
  refine ⟨hnw, ?_⟩
  cases mem_or_not i (certifyTopK k scores).boundary with
  | inl hb => exact hb
  | inr hnb =>
    exact absurd (Nat.lt_of_le_of_lt
      (metric_pruned_sound P k scores keys floors hpw hf i Ki hat hnw hnb) hgt) (Nat.lt_irrefl k)

/-- 16d, cosine: every doc whose true key is at least the `k`-th key (fewer than `k` keys
strictly above it) reaches Pass 2, as a sure winner or a boundary doc. So the whole `k`-th tie
class is exactly scored and `with_ties` / `ties_beyond_k` need no extra reads. -/
theorem tie_class_complete (k : Nat) (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (i : Nat) (ti : Int) (hat : AtIdx trues i ti) (hgt : countTrueGt ti trues < k) :
    Mem i (certifyTopK k scores).sureWinners ∨ Mem i (certifyTopK k scores).boundary := by
  cases mem_or_not i (certifyTopK k scores).sureWinners with
  | inl hw => exact Or.inl hw
  | inr hnw =>
    cases mem_or_not i (certifyTopK k scores).boundary with
    | inl hb => exact Or.inr hb
    | inr hnb =>
      exact absurd (Nat.lt_of_le_of_lt
        (certifyTopK_pruned_sound k scores trues hpw i ti hat hnw hnb) hgt) (Nat.lt_irrefl k)

/-- 16d, cosine: a sure winner's whole tie class fits inside the top `k` (`countTrueGe ≤ k`), so
when a sure winner holds the `k`-th key nothing ties beyond the cut. -/
theorem winner_class_fits (k : Nat) (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (i : Nat) (ti : Int) (hat : AtIdx trues i ti) (hw : Mem i (certifyTopK k scores).sureWinners) :
    countTrueGe ti trues ≤ k :=
  certifyTopK_winners_sound k scores trues hpw i ti hat hw

/-- 16d, Dot / L2: [`tie_class_complete`] for exact keys certified through floored intervals. -/
theorem metric_tie_class_complete (P k : Nat) (scores : List TrackedVal) (keys floors : List Int)
    (hpw : PointwiseContains scores floors) (hf : FloorOf P keys floors)
    (i : Nat) (Ki : Int) (hat : AtIdx keys i Ki) (hgt : countTrueGt Ki keys < k) :
    Mem i (certifyTopK k scores).sureWinners ∨ Mem i (certifyTopK k scores).boundary := by
  cases mem_or_not i (certifyTopK k scores).sureWinners with
  | inl hw => exact Or.inl hw
  | inr hnw =>
    cases mem_or_not i (certifyTopK k scores).boundary with
    | inl hb => exact Or.inr hb
    | inr hnb =>
      exact absurd (Nat.lt_of_le_of_lt
        (metric_pruned_sound P k scores keys floors hpw hf i Ki hat hnw hnb) hgt) (Nat.lt_irrefl k)

/-- 16d, Dot / L2: [`winner_class_fits`] for exact keys. -/
theorem metric_winner_class_fits (P k : Nat) (scores : List TrackedVal) (keys floors : List Int)
    (hpw : PointwiseContains scores floors) (hf : FloorOf P keys floors)
    (i : Nat) (Ki : Int) (hat : AtIdx keys i Ki) (hw : Mem i (certifyTopK k scores).sureWinners) :
    countTrueGe Ki keys ≤ k :=
  metric_winners_sound P k scores keys floors hpw hf i Ki hat hw

end Ultrafine
