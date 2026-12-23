import Ultrafine.Guard.Dot

/-!
# A strictly sorted list is determined by its members

For an asymmetric relation `R`. So "sort by a strict total order" names one list, whatever the
algorithm and the order of the input.
-/

namespace Ultrafine

/-- Every element is `R`-related to all later ones. -/
def SortedBy {α : Type} (R : α → α → Prop) : List α → Prop
  | [] => True
  | x :: xs => (∀ y, Mem y xs → R x y) ∧ SortedBy R xs

theorem sortedBy_ext {α : Type} {R : α → α → Prop} (asymm : ∀ a b, R a b → ¬ R b a) :
    ∀ (L M : List α), SortedBy R L → SortedBy R M → (∀ d, Mem d L ↔ Mem d M) → L = M
  | [], [], _, _, _ => rfl
  | [], y :: _, _, _, h => nomatch (h y).mpr Mem.head
  | x :: _, [], _, _, h => nomatch (h x).mp Mem.head
  | x :: xs, y :: ys, hL, hM, h => by
    have e : x = y := by
      cases mem_cons_elim ((h x).mp Mem.head) with
      | inl e => exact e
      | inr h1 =>
        cases mem_cons_elim ((h y).mpr Mem.head) with
        | inl e => exact e.symm
        | inr h2 => exact absurd (hM.1 x h1) (asymm x y (hL.1 y h2))
    subst e
    have ht : xs = ys := sortedBy_ext asymm xs ys hL.2 hM.2 (fun d => by
      constructor
      · intro hd
        cases mem_cons_elim ((h d).mp (Mem.tail hd)) with
        | inl e => rw [e] at hd; exact absurd (hL.1 x hd) (asymm x x (hL.1 x hd))
        | inr h2 => exact h2
      · intro hd
        cases mem_cons_elim ((h d).mpr (Mem.tail hd)) with
        | inl e => rw [e] at hd; exact absurd (hM.1 x hd) (asymm x x (hM.1 x hd))
        | inr h2 => exact h2)
    rw [ht]

end Ultrafine
