/-
The exact RRF order is a strict total order, and its accumulation fits the engine's bound.

`rust/src/rrf.rs` keeps each fused score as a fraction `num / den` (`den > 0`) and ranks `a`
before `b` iff `b.num·a.den < a.num·b.den` (larger value first), ties broken by a smaller id.
Ids are `Nat`, as Rust's 128-bit `RecordId` values.

* `before_irrefl`, `before_trans`, `before_total`: a strict total order on records with
  distinct ids. `before_sorted_unique`: a sorted list is determined by its members.
* `before_scale`: the order depends only on the value `num / den` (reducing a fraction by its gcd,
  or not, changes nothing).
* `rrf_fits`: `M·W·D^(2M−1)` bounds every value of the accumulation and every cross product.

That the accumulation is the sum of the `w / q` is checked in Rust against an independent common-
denominator oracle (`rrf::tests::exact_order_matches_rational_brute_force`).
-/

import Ultrafine.Guard.Sorted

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

theorem eqv_scale_right (a b : Frac) {c : Nat} (hc : 0 < c) :
    a.eqv b ↔ a.eqv (Frac.mk (b.num * c) (b.den * c) b.id) :=
  ⟨fun h => ((eqv_scale_left b a hc).mp h.symm).symm,
    fun h => ((eqv_scale_left b a hc).mpr h.symm).symm⟩

/-- The order depends only on the values `num / den` and the ids, on both sides. -/
theorem before_scale (a b : Frac) {c d : Nat} (hc : 0 < c) (hd : 0 < d) :
    a.before b ↔ (Frac.mk (a.num * c) (a.den * c) a.id).before
      (Frac.mk (b.num * d) (b.den * d) b.id) := by
  have g := (gt_scale_left a b hc).trans
    (gt_scale_right (Frac.mk (a.num * c) (a.den * c) a.id) b hd)
  have e := (eqv_scale_left a b hc).trans
    (eqv_scale_right (Frac.mk (a.num * c) (a.den * c) a.id) b hd)
  constructor
  · intro h
    cases h with
    | inl h1 => exact Or.inl (g.mp h1)
    | inr h1 => exact Or.inr ⟨e.mp h1.1, h1.2⟩
  · intro h
    cases h with
    | inl h1 => exact Or.inl (g.mpr h1)
    | inr h1 => exact Or.inr ⟨e.mpr h1.1, h1.2⟩

theorem before_asymm (a b : Frac) (h1 : a.before b) : ¬ b.before a := by
  intro h2
  unfold Frac.before Frac.gt Frac.eqv at h1 h2
  cases h1 with
  | inl g1 =>
    cases h2 with
    | inl g2 => exact Nat.lt_irrefl _ (Nat.lt_trans g1 g2)
    | inr e2 => rw [e2.1] at g1; exact Nat.lt_irrefl _ g1
  | inr e1 =>
    cases h2 with
    | inl g2 => rw [e1.1] at g2; exact Nat.lt_irrefl _ g2
    | inr e2 => exact Nat.lt_irrefl _ (Nat.lt_trans e1.2 e2.2)

/-- Two sorted lists of the same records are equal: the sort algorithm and the order of its input
    do not matter. -/
theorem before_sorted_unique (L M : List Frac) (hL : SortedBy Frac.before L)
    (hM : SortedBy Frac.before M) (h : ∀ d, Mem d L ↔ Mem d M) : L = M :=
  sortedBy_ext before_asymm L M hL hM h

/-! ## Accumulation and its range -/

/-- Add `w / q` to `num / den`, as the engine does for one list: `t = (w, q)`. -/
def addTerm (a t : Nat × Nat) : Nat × Nat := (a.1 * t.2 + t.1 * a.2, a.2 * t.2)

/-- `Σ w / q`, starting from `0 / 1`. -/
def sumTerms (ts : List (Nat × Nat)) : Nat × Nat := ts.foldl addTerm (0, 1)

/-- Two terms can be added in either order. -/
theorem addTerm_swap (a t u : Nat × Nat) :
    addTerm (addTerm a t) u = addTerm (addTerm a u) t := by
  have h1 : (a.1 * t.2 + t.1 * a.2) * u.2 + u.1 * (a.2 * t.2) =
      (a.1 * u.2 + u.1 * a.2) * t.2 + t.1 * (a.2 * u.2) := by
    rw [nat_add_mul, nat_add_mul, nat_mul_right_comm a.1 t.2 u.2, nat_mul_assoc t.1 a.2 u.2,
      nat_mul_assoc u.1 a.2 t.2, Nat.add_assoc, Nat.add_assoc,
      Nat.add_comm (t.1 * (a.2 * u.2))]
  have h2 : a.2 * t.2 * u.2 = a.2 * u.2 * t.2 := nat_mul_right_comm _ _ _
  change ((a.1 * t.2 + t.1 * a.2) * u.2 + u.1 * (a.2 * t.2), a.2 * t.2 * u.2) =
    ((a.1 * u.2 + u.1 * a.2) * t.2 + t.1 * (a.2 * u.2), a.2 * u.2 * t.2)
  rw [h1, h2]

/-- Adding a term before a fold equals adding it after the fold. -/
theorem foldl_addTerm_cons (t : Nat × Nat) :
    ∀ (ts : List (Nat × Nat)) (a : Nat × Nat),
      (t :: ts).foldl addTerm a = addTerm (ts.foldl addTerm a) t
  | [], _ => rfl
  | u :: us, a => by
    change us.foldl addTerm (addTerm (addTerm a t) u) =
      addTerm (us.foldl addTerm (addTerm a u)) t
    rw [addTerm_swap a t u]
    exact foldl_addTerm_cons t us (addTerm a u)

private theorem list_append_nil_rrf {α : Type} : ∀ xs : List α, xs ++ [] = xs
  | [] => rfl
  | x :: xs => congrArg (x :: ·) (list_append_nil_rrf xs)

private theorem nat_mul_pos' {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  cases a with
  | zero => exact absurd ha (Nat.lt_irrefl 0)
  | succ a =>
    cases b with
    | zero => exact absurd hb (Nat.lt_irrefl 0)
    | succ b => exact Nat.succ_pos _

/-- Appending terms in either order produces the same numerator and denominator. -/
theorem sumTerms_comm_append :
    ∀ (xs ys : List (Nat × Nat)), sumTerms (xs ++ ys) = sumTerms (ys ++ xs)
  | [], ys => by
    change sumTerms ys = sumTerms (ys ++ [])
    rw [list_append_nil_rrf]
  | x :: xs, ys => by
    have h1 : sumTerms ((x :: xs) ++ ys) = addTerm (sumTerms (xs ++ ys)) x :=
      foldl_addTerm_cons x (xs ++ ys) (0, 1)
    have h3 : ∀ (a : Nat × Nat) (l1 l2 : List (Nat × Nat)),
        (l1 ++ x :: l2).foldl addTerm a = addTerm ((l1 ++ l2).foldl addTerm a) x := by
      intro a l1
      induction l1 generalizing a with
      | nil => intro l2; exact foldl_addTerm_cons x l2 a
      | cons z zs ih => intro l2; exact ih (addTerm a z) l2
    rw [h1, sumTerms_comm_append xs ys]
    exact (h3 (0, 1) ys xs).symm

/-- Scaling the accumulator by `c` scales the result of `addTerm` by `c`, so a
    common factor of the accumulator can be divided out before or after a term. The engine reduces
    once, after the last term. -/
theorem addTerm_scale (a t : Nat × Nat) (c : Nat) :
    addTerm (a.1 * c, a.2 * c) t = ((addTerm a t).1 * c, (addTerm a t).2 * c) := by
  have h1 : a.1 * c * t.2 + t.1 * (a.2 * c) = (a.1 * t.2 + t.1 * a.2) * c := by
    rw [nat_add_mul, nat_mul_right_comm a.1 c t.2, nat_mul_assoc t.1 a.2 c]
  have h2 : a.2 * c * t.2 = a.2 * t.2 * c := nat_mul_right_comm a.2 c t.2
  change (a.1 * c * t.2 + t.1 * (a.2 * c), a.2 * c * t.2) =
    ((a.1 * t.2 + t.1 * a.2) * c, a.2 * t.2 * c)
  rw [h1, h2]

/-- Positive denominators stay positive across `addTerm` and `sumTerms`. -/
theorem sumTerms_pos_den :
    ∀ (ts : List (Nat × Nat)) (a : Nat × Nat),
      0 < a.2 → (∀ t, Mem t ts → 0 < t.2) → 0 < (ts.foldl addTerm a).2
  | [], _, ha, _ => ha
  | t :: ts, a, ha, ht =>
    sumTerms_pos_den ts (addTerm a t) (nat_mul_pos' ha (ht t Mem.head))
      (fun u hu => ht u (Mem.tail hu))

/-- Product of all denominators `∏ q_i`. -/
def commonDen : List (Nat × Nat) → Nat
  | [] => 1
  | (_, q) :: ts => q * commonDen ts

/-- Exact numerator `Σ w_i · ∏_{j ≠ i} q_j` over `commonDen`. -/
def commonNum : List (Nat × Nat) → Nat
  | [] => 0
  | (w, q) :: ts => w * commonDen ts + q * commonNum ts

/-- `sumTerms` computes the exact rational sum `commonNum / commonDen`. -/
theorem sumTerms_eq_common :
    ∀ ts : List (Nat × Nat), sumTerms ts = (commonNum ts, commonDen ts)
  | [] => rfl
  | (w, q) :: ts => by
    have h := foldl_addTerm_cons (w, q) ts (0, 1)
    change sumTerms ((w, q) :: ts) = _
    unfold sumTerms
    rw [h]
    change addTerm (sumTerms ts) (w, q) = _
    rw [sumTerms_eq_common ts]
    change (commonNum ts * q + w * commonDen ts, commonDen ts * q) =
      (w * commonDen ts + q * commonNum ts, q * commonDen ts)
    rw [Nat.mul_comm (commonNum ts) q, Nat.add_comm (q * commonNum ts),
      Nat.mul_comm (commonDen ts) q]

/-- Zero-weight terms keep `num = 0` and `den ≤ D^M` (`rrf.rs` floors `W` at `1` for this case). -/
theorem rrf_fits_zero_weight {m D : Nat} (hD : 0 < D) {ta : List (Nat × Nat)}
    (ha : ∀ t, Mem t ta → t.1 = 0 ∧ t.2 ≤ D) (hla : ta.length ≤ m + 1) :
    (sumTerms ta).1 = 0 ∧ (sumTerms ta).2 ≤ D ^ (m + 1) := by
  have aux : ∀ (ts : List (Nat × Nat)) (a : Nat × Nat) (n : Nat),
      (∀ t, Mem t ts → t.1 = 0 ∧ t.2 ≤ D) → a.1 = 0 → a.2 ≤ D ^ n →
      (ts.foldl addTerm a).1 = 0 ∧ (ts.foldl addTerm a).2 ≤ D ^ (n + ts.length) := by
    intro ts
    induction ts with
    | nil => intro a n _ h1 h2; exact ⟨h1, h2⟩
    | cons t ts ih =>
      intro a n ht h1 h2
      have hh := ht t Mem.head
      have hnum : (addTerm a t).1 = 0 := by
        change a.1 * t.2 + t.1 * a.2 = 0
        rw [h1, hh.1, Nat.zero_mul, Nat.zero_mul]
      have hden : (addTerm a t).2 ≤ D ^ (n + 1) := Nat.mul_le_mul h2 hh.2
      have hrec := ih (addTerm a t) (n + 1) (fun u hu => ht u (Mem.tail hu)) hnum hden
      have e : n + (t :: ts).length = n + 1 + ts.length := by
        change n + (ts.length + 1) = _
        rw [Nat.add_assoc, Nat.add_comm 1]
      rw [e]
      exact hrec
  have h := aux ta (0, 1) 0 ha rfl (Nat.le_refl 1)
  rw [Nat.zero_add] at h
  exact ⟨h.1, Nat.le_trans h.2 (Nat.pow_le_pow_right hD hla)⟩

/-- After `n` terms with `w ≤ W` and `q ≤ D`: `num·D ≤ n·W·D^n` and `den ≤ D^n`. -/
theorem foldl_addTerm_le {W D : Nat} : ∀ (ts : List (Nat × Nat)) (n : Nat) (a : Nat × Nat),
    (∀ t, Mem t ts → t.1 ≤ W ∧ t.2 ≤ D) → a.1 * D ≤ n * W * D ^ n → a.2 ≤ D ^ n →
    (ts.foldl addTerm a).1 * D ≤ (n + ts.length) * W * D ^ (n + ts.length) ∧
      (ts.foldl addTerm a).2 ≤ D ^ (n + ts.length)
  | [], _, _, _, h1, h2 => ⟨h1, h2⟩
  | t :: ts, n, a, ht, h1, h2 => by
    have hh := ht t Mem.head
    have h3 : (addTerm a t).1 * D ≤ (n + 1) * W * D ^ (n + 1) := by
      change (a.1 * t.2 + t.1 * a.2) * D ≤ (n + 1) * W * (D ^ n * D)
      rw [← nat_mul_assoc]
      refine Nat.mul_le_mul_right D ?_
      rw [nat_add_mul, nat_add_mul, Nat.one_mul]
      exact Nat.add_le_add (Nat.le_trans (Nat.mul_le_mul_left _ hh.2) h1)
        (Nat.mul_le_mul hh.1 h2)
    have h4 : (addTerm a t).2 ≤ D ^ (n + 1) := Nat.mul_le_mul h2 hh.2
    have ih := foldl_addTerm_le ts (n + 1) (addTerm a t) (fun u hu => ht u (Mem.tail hu)) h3 h4
    have e : n + (t :: ts).length = n + 1 + ts.length := by
      change n + (ts.length + 1) = _
      rw [Nat.add_assoc, Nat.add_comm 1]
    rw [e]
    exact ih

/-- The engine's overflow bound `M·W·D^(2M−1)`, here with `M = m + 1`: for two documents with at
    most `M` terms each, `w ≤ W` and `q ≤ D`, it covers `num`, `den` and the cross product that
    the comparison forms. A prefix of the terms is also such a list, so it covers every
    intermediate value of the accumulation. -/
theorem rrf_fits {m W D : Nat} (hW : 0 < W) (hD : 0 < D) {ta tb : List (Nat × Nat)}
    (ha : ∀ t, Mem t ta → t.1 ≤ W ∧ t.2 ≤ D) (hb : ∀ t, Mem t tb → t.1 ≤ W ∧ t.2 ≤ D)
    (hla : ta.length ≤ m + 1) (hlb : tb.length ≤ m + 1) :
    (sumTerms ta).1 ≤ (m + 1) * W * D ^ (2 * m + 1) ∧
      (sumTerms ta).2 ≤ (m + 1) * W * D ^ (2 * m + 1) ∧
      (sumTerms ta).1 * (sumTerms tb).2 ≤ (m + 1) * W * D ^ (2 * m + 1) := by
  have start : (0, 1).1 * D ≤ 0 * W * D ^ 0 := by
    change 0 * D ≤ 0 * W * D ^ 0
    rw [Nat.zero_mul]
    exact Nat.zero_le _
  have ea := foldl_addTerm_le ta 0 (0, 1) ha start (Nat.le_refl 1)
  have eb := foldl_addTerm_le tb 0 (0, 1) hb start (Nat.le_refl 1)
  rw [Nat.zero_add] at ea eb
  have pa : D ^ ta.length ≤ D ^ (m + 1) := Nat.pow_le_pow_right hD hla
  have pb : D ^ tb.length ≤ D ^ (m + 1) := Nat.pow_le_pow_right hD hlb
  have epow : D ^ (m + 1) * D ^ (m + 1) = D ^ (2 * m + 1) * D := by
    rw [← nat_pow_add]
    change _ = D ^ (2 * m + 1 + 1)
    rw [Nat.two_mul, Nat.add_assoc m 1, Nat.add_comm 1 (m + 1), ← Nat.add_assoc m,
      ← Nat.add_assoc m]
  have cross : ∀ x : Nat, x ≤ D ^ (m + 1) →
      (sumTerms ta).1 * x ≤ (m + 1) * W * D ^ (2 * m + 1) := by
    intro x hx
    refine Nat.le_of_mul_le_mul_left ?_ hD
    rw [Nat.mul_comm D, Nat.mul_comm D, nat_mul_right_comm, nat_mul_assoc ((m + 1) * W), ← epow,
      ← nat_mul_assoc ((m + 1) * W)]
    exact Nat.mul_le_mul (Nat.le_trans ea.1 (Nat.mul_le_mul (Nat.mul_le_mul_right W hla) pa)) hx
  refine ⟨?_, ?_, cross _ (Nat.le_trans eb.2 pb)⟩
  · have h := cross 1 (Nat.pow_pos hD)
    rw [Nat.mul_one] at h
    exact h
  · have h1 : (m + 1) ≤ 2 * m + 1 := by
      rw [Nat.two_mul]
      exact Nat.add_le_add_right (Nat.le_add_left m m) 1
    have h2 : 1 ≤ (m + 1) * W := Nat.mul_le_mul (Nat.succ_le_succ (Nat.zero_le m)) hW
    have h3 := Nat.mul_le_mul h2
      (Nat.le_trans (Nat.le_trans ea.2 pa) (Nat.pow_le_pow_right hD h1))
    rw [Nat.one_mul] at h3
    exact h3

end Ultrafine
