import Ultrafine.BlurCore

namespace Ultrafine

/-- A Luce semiorder bundles the five strict-order axioms over a relation `R`. -/
structure LuceSemiorder {α : Type} (R : α → α → Prop) where
  irrefl    : ∀ a, ¬ R a a
  asym      : ∀ a b, R a b → ¬ R b a
  trans     : ∀ a b c, R a b → R b c → R a c
  ferrers   : ∀ a b c d, R a b → R c d → R a d ∨ R c b
  semitrans : ∀ a b c d, R a b → R b c → R a d ∨ R d c

/-- Semitransitivity (`3 + 1`-free) holds for `blurLt k` for ALL `k : Nat`,
    including `k = 0` and `k = 1`, without any `k ≥ 2` hypothesis. -/
theorem blurLt_semitrans (k a b c d : Nat) (hab : blurLt k a b) (hbc : blurLt k b c) :
    blurLt k a d ∨ blurLt k d c := by
  cases Nat.lt_or_ge d b with
  | inl hlt =>
    have hdb : d ≤ b := Nat.le_of_lt hlt
    apply Or.inr
    have hdiv : d / k ≤ b / k := nat_div_le_div_right hdb k
    have hsum : d + d / k + c / k ≤ b + b / k + c / k :=
      Nat.add_le_add_right (Nat.add_le_add hdb hdiv) (c / k)
    exact Nat.lt_of_le_of_lt hsum hbc
  | inr hbd =>
    apply Or.inl
    have hgrowth : b + d / k ≤ d + b / k := nat_div_bounded_growth k b d hbd
    have h1 : a + a / k + d / k + b ≤ a + a / k + b / k + d := by
      have htmp : (a + a / k) + (b + d / k) ≤ (a + a / k) + (d + b / k) :=
        Nat.add_le_add_left hgrowth (a + a / k)
      have hl : (a + a / k) + (b + d / k) = a + a / k + d / k + b := by
        rw [Nat.add_comm b (d / k), ← Nat.add_assoc (a + a / k) (d / k) b]
      have hr : (a + a / k) + (d + b / k) = a + a / k + b / k + d := by
        rw [Nat.add_comm d (b / k), ← Nat.add_assoc (a + a / k) (b / k) d]
      rw [← hl, ← hr]
      exact htmp
    have h2 : a + a / k + b / k + d < b + d := Nat.add_lt_add_right hab d
    have h3 : a + a / k + d / k + b < d + b := by
      rw [Nat.add_comm d b]
      exact Nat.lt_of_le_of_lt h1 h2
    exact Nat.lt_of_add_lt_add_right h3

/-- Theorem A: For every `k : Nat`, `blurLt k` is a Luce semiorder. -/
theorem blurLt_semiorder (k : Nat) : LuceSemiorder (blurLt k) := {
  irrefl    := blurLt_irrefl k
  asym      := blurLt_asym k
  trans     := blurLt_trans k
  ferrers   := blurLt_ferrers k
  semitrans := blurLt_semitrans k
}

end Ultrafine
