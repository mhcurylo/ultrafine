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

/-! ## Headline theorem -/

/-- If `x` and `y` contain the exact values `tx` and `ty`, and `x` lies strictly below `y`,
    then `tx < ty`. Only this direction holds: `¬ intervalLt x y` says nothing about
    `tx` and `ty`. -/
theorem interval_order_sound (x y : TrackedVal) (tx ty : Int)
    (hx : x.contains tx) (hy : y.contains ty) (hlt : intervalLt x y) :
    tx < ty :=
  intervalLt_sound x y tx ty hx hy hlt

end Ultrafine.Spec
