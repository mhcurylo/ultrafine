import Ultrafine.Guard.Rrf

/-!
# Spec: exact reciprocal-rank-fusion order

Each fused score is a fraction `num / den` plus a record id. Records sort by value, larger
first, compared by cross-multiplication; equal values sort by smaller id. Ids are `Nat` here.
Rust compares id strings lexicographically, which is also a strict total order.

Rust: `rust/src/rrf.rs`. The accumulation of `num / den` is checked in Rust against a
common-denominator oracle (`rrf::tests::exact_order_matches_rational_brute_force`). It is
outside Lean.
-/

namespace Ultrafine.Spec

/-! ## `Frac`

```
structure Frac where
  num : Nat
  den : Nat
  id  : Nat
```
-/

example (n d i : Nat) :
    (Frac.mk n d i).num = n ∧ (Frac.mk n d i).den = d ∧ (Frac.mk n d i).id = i :=
  ⟨rfl, rfl, rfl⟩
example (a : Frac) : a = ⟨a.num, a.den, a.id⟩ := rfl

/-! ## Order -/

/-- `a.num / a.den > b.num / b.den`, for positive denominators. -/
example (a b : Frac) : a.gt b ↔ b.num * a.den < a.num * b.den := Iff.rfl
/-- Equal values. -/
example (a b : Frac) : a.eqv b ↔ a.num * b.den = b.num * a.den := Iff.rfl
/-- Sort order: larger value first, then smaller id. -/
example (a b : Frac) : a.before b ↔ (a.gt b ∨ (a.eqv b ∧ a.id < b.id)) := Iff.rfl

/-! ## Headline theorems

Together: `before` is a strict total order on records with positive denominators and distinct
ids. Sorting by it gives one output for every input permutation.
-/

theorem rrf_before_irrefl (a : Frac) : ¬ a.before a :=
  before_irrefl a

/-- Requires positive denominators. With `den = 0`, `eqv` is not transitive:
    `1/1 ~ 0/0` and `0/0 ~ 2/1`, but not `1/1 ~ 2/1`. -/
theorem rrf_before_trans {a b c : Frac} (ha : 0 < a.den) (hb : 0 < b.den) (hc : 0 < c.den)
    (h1 : a.before b) (h2 : b.before c) : a.before c :=
  before_trans ha hb hc h1 h2

/-- Requires distinct ids. -/
theorem rrf_before_total (a b : Frac) (hid : a.id ≠ b.id) : a.before b ∨ b.before a :=
  before_total a b hid

/-- The order depends on the value only: scaling one fraction by `c > 0` changes nothing. -/
theorem rrf_gt_scale_invariant (a b : Frac) {c : Nat} (hc : 0 < c) :
    a.gt b ↔ (Frac.mk (a.num * c) (a.den * c) a.id).gt b :=
  gt_scale_left a b hc

end Ultrafine.Spec
