import Ultrafine.Arith.Nat

namespace Blur

open Ultrafine

/-- Minimal interface for a resolution-parameterized degrading order.
    Irreflexivity is derived from asymmetry via `DegradingOrder.irrefl`. -/
structure DegradingOrder (α : Type) where
  lt   : Nat → α → α → Prop
  asym : ∀ k x y, lt k x y → ¬ lt k y x

theorem DegradingOrder.irrefl {α : Type} (D : DegradingOrder α) (k : Nat) (x : α) :
    ¬ D.lt k x x :=
  fun h => D.asym k x x h h

def DegradingOrder.indiff {α : Type} (D : DegradingOrder α) (k : Nat) (x y : α) : Prop :=
  ¬ D.lt k x y ∧ ¬ D.lt k y x

instance instDecidableIndiff {α : Type} (D : DegradingOrder α) (k : Nat) (x y : α)
    [Decidable (D.lt k x y)] [Decidable (D.lt k y x)] :
    Decidable (D.indiff k x y) :=
  inferInstanceAs (Decidable (¬ D.lt k x y ∧ ¬ D.lt k y x))

/-- Scale-blurred strict order: equivalent to `(a + a/k) < (b - b/k)`, without `Nat.sub`. -/
def blurLt (k a b : Nat) : Prop :=
  a + a / k + b / k < b

/-- Constructive decidability for executable `#eval` / Perceus without `Classical.dec`. -/
instance instDecidableBlurLt (k a b : Nat) : Decidable (blurLt k a b) :=
  inferInstanceAs (Decidable (a + a / k + b / k < b))

/-- Every blurred strict step implies crisp `<` on `Nat`. -/
theorem blurLt_imp_lt (k a b : Nat) (h : blurLt k a b) : a < b :=
  Nat.lt_of_le_of_lt
    (Nat.le_trans (Nat.le_add_right a (a / k)) (Nat.le_add_right (a + a / k) (b / k)))
    h

/-- Regime 0: Local Peano limit below horizon `k`. -/
theorem blurLt_iff_lt_below_horizon (k a b : Nat) (ha : a < k) (hb : b < k) :
    blurLt k a b ↔ a < b := by
  unfold blurLt
  rw [nat_div_eq_zero_of_lt ha, nat_div_eq_zero_of_lt hb]
  exact Iff.rfl

/-- Regime 1 core: irreflexivity, asymmetry, transitivity, Ferrers (no `omega`, no `propext`). -/
theorem blurLt_irrefl (k a : Nat) : ¬ blurLt k a a :=
  fun h => Nat.lt_irrefl a (blurLt_imp_lt k a a h)

theorem blurLt_asym (k a b : Nat) (hab : blurLt k a b) : ¬ blurLt k b a :=
  fun hba => Nat.lt_irrefl a (Nat.lt_trans (blurLt_imp_lt k a b hab) (blurLt_imp_lt k b a hba))

theorem blurLt_trans (k a b c : Nat) (hab : blurLt k a b) (hbc : blurLt k b c) :
    blurLt k a c := by
  have h1 : a + a / k < b :=
    Nat.lt_of_le_of_lt (Nat.le_add_right (a + a / k) (b / k)) hab
  have h2 : a + a / k + c / k < b + c / k :=
    Nat.add_lt_add_right h1 (c / k)
  have h3 : b + c / k ≤ b + b / k + c / k :=
    Nat.add_le_add_right (Nat.le_add_right b (b / k)) (c / k)
  exact Nat.lt_trans h2 (Nat.lt_of_le_of_lt h3 hbc)

theorem blurLt_ferrers (k a b c d : Nat) (hab : blurLt k a b) (hcd : blurLt k c d) :
    blurLt k a d ∨ blurLt k c b := by
  -- Note: `ac_rfl` pulls `propext` in Lean 4.36, so we rearrange explicitly.
  have hrearr :
      (a + a / k + d / k) + (c + c / k + b / k) =
      (a + a / k + b / k) + (c + c / k + d / k) := by
    rw [Nat.add_assoc (a + a / k), Nat.add_left_comm (d / k) (c + c / k),
        Nat.add_comm (d / k) (b / k), ← Nat.add_left_comm (b / k) (c + c / k),
        ← Nat.add_assoc (a + a / k)]
  have hlt : (a + a / k + d / k) + (c + c / k + b / k) < d + b := by
    rw [hrearr, Nat.add_comm d b]
    exact Nat.add_lt_add hab hcd
  cases Nat.lt_or_ge (a + a / k + d / k) d with
  | inl had => exact Or.inl had
  | inr hge =>
    apply Or.inr
    have h1 : d + (c + c / k + b / k) < d + b :=
      Nat.lt_of_le_of_lt (Nat.add_le_add_right hge (c + c / k + b / k)) hlt
    exact Nat.lt_of_add_lt_add_left h1

def blurOrder : DegradingOrder Nat := {
  lt   := blurLt
  asym := blurLt_asym
}

instance instDecidableBlurOrderLt (k a b : Nat) : Decidable (blurOrder.lt k a b) :=
  instDecidableBlurLt k a b

end Blur
