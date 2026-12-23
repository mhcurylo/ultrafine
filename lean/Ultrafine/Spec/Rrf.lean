import Ultrafine.Spec.Basic
import Ultrafine.Guard.Rrf

/-!
# Spec: exact reciprocal-rank-fusion order

Each fused score is a fraction `num / den` plus a record id. Records sort by value, larger
first, compared by cross-multiplication; equal values sort by smaller id. Ids are `Nat`, as Rust's
128-bit `RecordId` values.

Rust: `rust/src/rrf.rs`, whose overflow check is `rrf_no_overflow`. That `sumTerms` is the sum of
the `w / q` is checked in Rust against a common-denominator oracle
(`rrf::tests::exact_order_matches_rational_brute_force`), not in Lean.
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
ids, and a sorted list is determined by its members.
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

/-- The order depends on the values and the ids only: scaling either fraction by a positive factor
    changes nothing. The engine reduces by the gcd, which is such a scaling backwards. -/
theorem rrf_before_scale_invariant (a b : Frac) {c d : Nat} (hc : 0 < c) (hd : 0 < d) :
    a.before b ↔ (Frac.mk (a.num * c) (a.den * c) a.id).before
      (Frac.mk (b.num * d) (b.den * d) b.id) :=
  before_scale a b hc hd

/-- Two sorted lists of the same records are equal, so the output does not depend on the order of
    the input. -/
theorem rrf_sorted_unique (L M : List Frac) (hL : SortedBy Frac.before L)
    (hM : SortedBy Frac.before M) (h : ∀ d, Mem d L ↔ Mem d M) : L = M :=
  before_sorted_unique L M hL hM h

/-! ## Accumulation

A record's terms are `(w, q)`: the weight of a list that holds it, and `k` plus its rank there.
-/

example (a t : Nat × Nat) : addTerm a t = (a.1 * t.2 + t.1 * a.2, a.2 * t.2) := rfl
example (ts : List (Nat × Nat)) : sumTerms ts = ts.foldl addTerm (0, 1) := rfl

/-- Adjacent terms commute, so the order of the lists does not matter. -/
theorem rrf_terms_swap (a t u : Nat × Nat) : addTerm (addTerm a t) u = addTerm (addTerm a u) t :=
  addTerm_swap a t u

/-- `M·W·D^(2M−1)` with `M = m + 1` lists, weights at most `W` and `q ≤ D` bounds `num`, `den` and
    every cross product of two records. A prefix of a record's terms satisfies the same
    hypotheses, so it bounds every intermediate value too. -/
theorem rrf_no_overflow {m W D : Nat} (hW : 0 < W) (hD : 0 < D) {ta tb : List (Nat × Nat)}
    (ha : ∀ t, Mem t ta → t.1 ≤ W ∧ t.2 ≤ D) (hb : ∀ t, Mem t tb → t.1 ≤ W ∧ t.2 ≤ D)
    (hla : ta.length ≤ m + 1) (hlb : tb.length ≤ m + 1) :
    (sumTerms ta).1 ≤ (m + 1) * W * D ^ (2 * m + 1) ∧
      (sumTerms ta).2 ≤ (m + 1) * W * D ^ (2 * m + 1) ∧
      (sumTerms ta).1 * (sumTerms tb).2 ≤ (m + 1) * W * D ^ (2 * m + 1) :=
  rrf_fits hW hD ha hb hla hlb

end Ultrafine.Spec
