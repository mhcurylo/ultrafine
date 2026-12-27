import Ultrafine.Spec.Basic
import Ultrafine.Guard.Shift

/-!
# Spec: integer scores with an error bound

A `TrackedVal` `⟨v, e⟩` is the closed integer interval `[v − e, v + e]`. Stage 1 computes one
per document from quantized vectors; the interval contains the exact integer score
(`Spec/Dot.lean`). Every pruning decision is a comparison between such intervals.

Rust: `(i64, u64)` pairs, `rust/src/engine/certify.rs`.
-/

namespace Ultrafine.Spec

/-! ## `TrackedVal`

```
structure TrackedVal where
  val : Int
  err : Nat
```
-/

example (v : Int) (e : Nat) : (TrackedVal.mk v e).val = v ∧ (TrackedVal.mk v e).err = e :=
  ⟨rfl, rfl⟩
example (x : TrackedVal) : x = ⟨x.val, x.err⟩ := rfl

/-! ## Containment: `t ∈ [val − err, val + err]` -/

example (x : TrackedVal) (t : Int) :
    x.contains t ↔ (t ≤ x.val + Int.ofNat x.err ∧ x.val ≤ t + Int.ofNat x.err) := Iff.rfl

/-- `tvContains` (`Guard/Shift.lean`) is a second name for the same predicate. -/
example : tvContains = TrackedVal.contains := rfl

/-! ## Interval endpoints -/

example (x : TrackedVal) : x.lo = x.val - Int.ofNat x.err := rfl
example (x : TrackedVal) : x.hi = x.val + Int.ofNat x.err := rfl

/-! ## Strict interval order

`x` lies entirely below `y`: `x.hi < y.lo`, written without subtraction. Intervals that touch
(`x.hi = y.lo`) are not ordered.
-/

example (x y : TrackedVal) :
    intervalLt x y ↔ x.val + Int.ofNat x.err + Int.ofNat y.err < y.val := Iff.rfl
example (x y : TrackedVal) :
    intervalIndiff x y ↔ (¬ intervalLt x y ∧ ¬ intervalLt y x) := Iff.rfl

/-! ## Interval arithmetic primitives -/

example (c : Int) (w : TrackedVal) :
    TrackedVal.mulExactInput c w = ⟨c * w.val, c.natAbs * w.err⟩ := rfl
example (x y : TrackedVal) :
    TrackedVal.mulBoth x y =
      ⟨x.val * y.val, x.val.natAbs * y.err + y.val.natAbs * x.err + x.err * y.err⟩ := rfl
example (x : TrackedVal) (e : Nat) :
    TrackedVal.addError x e = ⟨x.val, x.err + e⟩ := rfl

/-! ## `FishburnIntervalOrder`

```
structure FishburnIntervalOrder {α : Type} (R : α → α → Prop) where
  irrefl  : ∀ a, ¬ R a a
  asym    : ∀ a b, R a b → ¬ R b a
  trans   : ∀ a b c, R a b → R b c → R a c
  ferrers : ∀ a b c d, R a b → R c d → R a d ∨ R c b
```
-/

example {α : Type} {R : α → α → Prop} (o : FishburnIntervalOrder R) :
    o = ⟨o.irrefl, o.asym, o.trans, o.ferrers⟩ := rfl

/-! ## `PointwiseContains scores trues`

Equal lengths, and `scores[i]` contains `trues[i]` for every `i`. This is the hypothesis every
certificate theorem takes: Stage 1 delivered sound intervals.

```
inductive PointwiseContains : List TrackedVal → List Int → Prop
  | nil  : PointwiseContains [] []
  | cons : x.contains t → PointwiseContains xs ts → PointwiseContains (x :: xs) (t :: ts)
```
-/

example : PointwiseContains [] [] := PointwiseContains.nil
example {x : TrackedVal} {t : Int} {xs : List TrackedVal} {ts : List Int}
    (h : x.contains t) (hs : PointwiseContains xs ts) :
    PointwiseContains (x :: xs) (t :: ts) := PointwiseContains.cons h hs
example {xs : List TrackedVal} {ts : List Int} : PointwiseContains xs ts → True
  | .nil => trivial
  | .cons _ _ => trivial

/-! ## Headline theorems -/

/-- If `x` and `y` contain the exact values `tx` and `ty`, and `x` lies strictly below `y`,
    then `tx < ty`. Only this direction holds: `¬ intervalLt x y` says nothing about
    `tx` and `ty`. -/
theorem interval_order_sound (x y : TrackedVal) (tx ty : Int)
    (hx : x.contains tx) (hy : y.contains ty) (hlt : intervalLt x y) :
    tx < ty :=
  intervalLt_sound x y tx ty hx hy hlt

/-- `intervalLt` satisfies the four Fishburn interval-order axioms. -/
theorem interval_order_fishburn : FishburnIntervalOrder intervalLt :=
  intervalLt_intervalOrder

/-- Heterogeneous error radii break semitransitivity (`3 + 1` witness). -/
theorem interval_order_not_semitrans :
    ¬ (∀ a b c d : TrackedVal,
        intervalLt a b → intervalLt b c → intervalLt a d ∨ intervalLt d c) :=
  intervalLt_not_semitrans

theorem tracked_exact_sound (v : Int) : (TrackedVal.exact v).contains v :=
  TrackedVal.contains_exact v

theorem tracked_add_sound (x y : TrackedVal) (tx ty : Int)
    (hx : x.contains tx) (hy : y.contains ty) :
    (TrackedVal.add x y).contains (tx + ty) :=
  TrackedVal.contains_add x y tx ty hx hy

theorem tracked_mul_exact_input_sound (c : Int) (w : TrackedVal) (tw : Int)
    (hw : w.contains tw) :
    (TrackedVal.mulExactInput c w).contains (c * tw) :=
  TrackedVal.contains_mulExactInput c w tw hw

theorem tracked_mul_both_sound (x y : TrackedVal) (tx ty : Int)
    (hx : x.contains tx) (hy : y.contains ty) :
    (TrackedVal.mulBoth x y).contains (tx * ty) :=
  TrackedVal.contains_mulBoth x y tx ty hx hy

theorem tracked_add_error_sound (x : TrackedVal) (t : Int) (eRound : Nat)
    (hx : x.contains t) :
    (TrackedVal.addError x eRound).contains t :=
  TrackedVal.contains_addError x t eRound hx

end Ultrafine.Spec
