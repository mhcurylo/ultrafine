/-
Roadmap 13: the exact RRF order is a strict total order (zero axioms).

`rust/src/rrf.rs` keeps each fused score as a fraction `num / den` (`den > 0`) and ranks `a`
before `b` iff `b.num·a.den < a.num·b.den` (larger value first), ties broken by a smaller id.
Ids are modelled as `Nat` (Rust compares id strings lexicographically, also a strict total order).

* `before_irrefl`, `before_trans`, `before_total`: a strict total order on records with
  distinct ids, so sorting is deterministic and independent of input order.
* `gt_scale_left` / `gt_scale_right`, `eqv_scale_left`: the order depends only on the value
  `num / den` (reducing a fraction by its gcd, or not, changes nothing).

The accumulation of `num / den` itself is checked in Rust against an independent common-
denominator oracle (`rrf::tests::exact_order_matches_rational_brute_force`).
-/

import Ultrafine.Arith.Nat

namespace Ultrafine

structure Frac where
  num : Nat
  den : Nat
  id : Nat

/-- `a` is worth strictly more than `b` (cross-multiplied). -/
def Frac.gt (a b : Frac) : Prop := b.num * a.den < a.num * b.den

/-- `a` and `b` have equal values. -/
def Frac.eqv (a b : Frac) : Prop := a.num * b.den = b.num * a.den

/-- The fused ranking: larger value first, then smaller id. -/
def Frac.before (a b : Frac) : Prop := a.gt b ∨ (a.eqv b ∧ a.id < b.id)

-- `Nat.lt_of_mul_lt_mul_right` pulls in `Classical`; this one is axiom-free.
theorem nat_lt_of_mul_lt_mul_right {a b c : Nat} (h : b * a < c * a) : b < c := by
  cases Nat.lt_or_ge b c with
  | inl hlt => exact hlt
  | inr hge => exact absurd (Nat.lt_of_lt_of_le h (Nat.mul_le_mul_right a hge)) (Nat.lt_irrefl _)

theorem nat_mul_right_comm (a b c : Nat) : a * b * c = a * c * b := by
  rw [nat_mul_assoc, Nat.mul_comm b c, ← nat_mul_assoc]

theorem before_irrefl (a : Frac) : ¬ a.before a := by
  intro h
  cases h with
  | inl hg => exact Nat.lt_irrefl _ hg
  | inr he => exact Nat.lt_irrefl _ he.2

/-- Strict transitivity: line the three denominators up with `(p·q)·r = (p·r)·q`, then
cancel `b.den` (the strict `<` needs no positivity of `b.den`). -/
theorem gt_trans {a b c : Frac} (hc : 0 < c.den) (ha : 0 < a.den)
    (h1 : a.gt b) (h2 : b.gt c) : a.gt c := by
  unfold Frac.gt at *
  -- h1·c.den : b.num·a.den·c.den < a.num·b.den·c.den
  have e1 : b.num * a.den * c.den < a.num * b.den * c.den := Nat.mul_lt_mul_of_pos_right h1 hc
  -- h2·a.den : c.num·b.den·a.den < b.num·c.den·a.den
  have e2 : c.num * b.den * a.den < b.num * c.den * a.den := Nat.mul_lt_mul_of_pos_right h2 ha
  rw [nat_mul_right_comm b.num c.den a.den] at e2
  have e3 : c.num * b.den * a.den < a.num * b.den * c.den := Nat.lt_trans e2 e1
  rw [nat_mul_right_comm c.num b.den a.den, nat_mul_right_comm a.num b.den c.den] at e3
  exact nat_lt_of_mul_lt_mul_right e3

theorem eqv_trans {a b c : Frac} (hb : 0 < b.den) (h1 : a.eqv b) (h2 : b.eqv c) : a.eqv c := by
  unfold Frac.eqv at *
  apply Nat.eq_of_mul_eq_mul_right hb
  rw [nat_mul_right_comm a.num c.den b.den, h1, nat_mul_right_comm b.num a.den c.den, h2,
    nat_mul_right_comm c.num b.den a.den]

theorem gt_eqv_trans {a b c : Frac} (hc : 0 < c.den)
    (h1 : a.gt b) (h2 : b.eqv c) : a.gt c := by
  unfold Frac.gt Frac.eqv at *
  have e1 : b.num * a.den * c.den < a.num * b.den * c.den := Nat.mul_lt_mul_of_pos_right h1 hc
  rw [nat_mul_right_comm b.num a.den c.den, h2, nat_mul_right_comm c.num b.den a.den,
    nat_mul_right_comm a.num b.den c.den] at e1
  exact nat_lt_of_mul_lt_mul_right e1

theorem eqv_gt_trans {a b c : Frac} (ha : 0 < a.den)
    (h1 : a.eqv b) (h2 : b.gt c) : a.gt c := by
  unfold Frac.gt Frac.eqv at *
  have e2 : c.num * b.den * a.den < b.num * c.den * a.den := Nat.mul_lt_mul_of_pos_right h2 ha
  rw [nat_mul_right_comm b.num c.den a.den, ← h1, nat_mul_right_comm c.num b.den a.den,
    nat_mul_right_comm a.num b.den c.den] at e2
  exact nat_lt_of_mul_lt_mul_right e2

theorem before_trans {a b c : Frac} (ha : 0 < a.den) (hb : 0 < b.den) (hc : 0 < c.den)
    (h1 : a.before b) (h2 : b.before c) : a.before c := by
  cases h1 with
  | inl g1 =>
    cases h2 with
    | inl g2 => exact Or.inl (gt_trans hc ha g1 g2)
    | inr e2 => exact Or.inl (gt_eqv_trans hc g1 e2.1)
  | inr e1 =>
    cases h2 with
    | inl g2 => exact Or.inl (eqv_gt_trans ha e1.1 g2)
    | inr e2 => exact Or.inr ⟨eqv_trans hb e1.1 e2.1, Nat.lt_trans e1.2 e2.2⟩

theorem before_total (a b : Frac) (hid : a.id ≠ b.id) : a.before b ∨ b.before a := by
  cases Nat.lt_trichotomy (b.num * a.den) (a.num * b.den) with
  | inl hlt => exact Or.inl (Or.inl hlt)
  | inr hr =>
    cases hr with
    | inr hgt => exact Or.inr (Or.inl hgt)
    | inl heq =>
      cases Nat.lt_trichotomy a.id b.id with
      | inl hi => exact Or.inl (Or.inr ⟨heq.symm, hi⟩)
      | inr hr2 =>
        cases hr2 with
        | inl hi => exact absurd hi hid
        | inr hi => exact Or.inr (Or.inr ⟨heq, hi⟩)

/-- Scaling `a`'s fraction by `c > 0` does not change whether it beats `b`. -/
theorem gt_scale_left (a b : Frac) {c : Nat} (hc : 0 < c) :
    a.gt b ↔ (Frac.mk (a.num * c) (a.den * c) a.id).gt b := by
  unfold Frac.gt
  show b.num * a.den < a.num * b.den ↔ b.num * (a.den * c) < a.num * c * b.den
  rw [← nat_mul_assoc, nat_mul_right_comm a.num c b.den]
  exact ⟨fun h => Nat.mul_lt_mul_of_pos_right h hc, nat_lt_of_mul_lt_mul_right⟩

theorem gt_scale_right (a b : Frac) {c : Nat} (hc : 0 < c) :
    a.gt b ↔ a.gt (Frac.mk (b.num * c) (b.den * c) b.id) := by
  unfold Frac.gt
  show b.num * a.den < a.num * b.den ↔ b.num * c * a.den < a.num * (b.den * c)
  rw [← nat_mul_assoc, nat_mul_right_comm b.num c a.den]
  exact ⟨fun h => Nat.mul_lt_mul_of_pos_right h hc, nat_lt_of_mul_lt_mul_right⟩

theorem eqv_scale_left (a b : Frac) {c : Nat} (hc : 0 < c) :
    a.eqv b ↔ (Frac.mk (a.num * c) (a.den * c) a.id).eqv b := by
  unfold Frac.eqv
  show a.num * b.den = b.num * a.den ↔ a.num * c * b.den = b.num * (a.den * c)
  rw [← nat_mul_assoc, nat_mul_right_comm a.num c b.den]
  exact ⟨fun h => by rw [h], Nat.eq_of_mul_eq_mul_right hc⟩

end Ultrafine
