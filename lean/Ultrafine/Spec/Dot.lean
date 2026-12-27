import Ultrafine.Spec.Interval
import Ultrafine.Guard.Vertical
import Ultrafine.Guard.Wrap

/-!
# Spec: exact and quantized dot products

The scan does not compute the exact score `⟨q, d⟩` of the stored vector `d`. It computes
`⟨q, d̂⟩` against a quantized `d̂` (and possibly a quantized `q̂`) and attaches an error bound.
The exact score is computed only for the documents the scan cannot rule out (`Spec/Exact`).
This file states which bounds enclose the exact integer dot product, and that the shifted
integer kernel computes the same integer as the reconstruction it stands for.

Vectors are `List Int`. Out of scope: SIMD lane layout and the float → integer quantization
step (`rust/src/simd/`, float ingest).
-/

namespace Ultrafine.Spec

/-! ## Integer vector operations

Every binary operation truncates to the shorter list. The theorems below take `SameLen`
hypotheses, so truncation never applies to them.
-/

example (ds : List Int) : exactDot [] ds = 0 := rfl
example (q : Int) (qs : List Int) : exactDot (q :: qs) [] = 0 := rfl
example (q d : Int) (qs ds : List Int) : exactDot (q :: qs) (d :: ds) = q * d + exactDot qs ds :=
  rfl

example : sumInt [] = 0 := rfl
example (t : Int) (ts : List Int) : sumInt (t :: ts) = t + sumInt ts := rfl

example (ys : List Int) : vecSub [] ys = [] := rfl
example (x : Int) (xs : List Int) : vecSub (x :: xs) [] = [] := rfl
example (x y : Int) (xs ys : List Int) : vecSub (x :: xs) (y :: ys) = (x - y) :: vecSub xs ys :=
  rfl

/-- Squared Euclidean norm, as a `Nat`. -/
example : normSqNat [] = 0 := rfl
example (x : Int) (xs : List Int) : normSqNat (x :: xs) = x.natAbs * x.natAbs + normSqNat xs :=
  rfl

example : l1Norm [] = 0 := rfl
example (q : Int) (qs : List Int) : l1Norm (q :: qs) = q.natAbs + l1Norm qs := rfl

example (s : Int) : scaleVec s [] = [] := rfl
example (s x : Int) (xs : List Int) : scaleVec s (x :: xs) = (s * x) :: scaleVec s xs := rfl

example (b : Int) : shiftVec b [] = [] := rfl
example (b x : Int) (xs : List Int) : shiftVec b (x :: xs) = (x + b) :: shiftVec b xs := rfl

/-! ## Interval arithmetic used by the blockwise path -/

example (v : Int) : TrackedVal.exact v = ⟨v, 0⟩ := rfl
example (x y : TrackedVal) : x.add y = ⟨x.val + y.val, x.err + y.err⟩ := rfl
example : sumTracked [] = TrackedVal.exact 0 := rfl
example (x : TrackedVal) (xs : List TrackedVal) :
    sumTracked (x :: xs) = TrackedVal.add x (sumTracked xs) := rfl
example (ds : List TrackedVal) : trackedDotExactInput [] ds = TrackedVal.exact 0 := rfl
example (q : Int) (qs : List Int) : trackedDotExactInput (q :: qs) [] = TrackedVal.exact 0 := rfl
example (q : Int) (qs : List Int) (d : TrackedVal) (ds : List TrackedVal) :
    trackedDotExactInput (q :: qs) (d :: ds) =
      TrackedVal.add (TrackedVal.mulExactInput q d) (trackedDotExactInput qs ds) := rfl
example (ds : List TrackedVal) : trackedDotBoth [] ds = TrackedVal.exact 0 := rfl
example (q : TrackedVal) (qs : List TrackedVal) :
    trackedDotBoth (q :: qs) [] = TrackedVal.exact 0 := rfl
example (q d : TrackedVal) (qs ds : List TrackedVal) :
    trackedDotBoth (q :: qs) (d :: ds) =
      TrackedVal.add (TrackedVal.mulBoth q d) (trackedDotBoth qs ds) := rfl

/-! ## Asymmetric (zero-point / step) block quantization

A stored code `c` reconstructs to `zp + step·c`. The kernel computes the block dot from integer
sums without materializing the reconstruction.
-/

example (zp step : Int) : reconstructAsym zp step [] = [] := rfl
example (zp step c : Int) (cs : List Int) :
    reconstructAsym zp step (c :: cs) = (zp + step * c) :: reconstructAsym zp step cs := rfl

example (q dq : List Int) (zp step : Int) :
    asymBlockDot q dq zp step = zp * sumInt q + step * exactDot q dq := rfl

/-- The signed-code kernel: `cs` are the stored `u8` codes less 128, as `i8 × i8` instructions
    need them, and the formula adds the 128 back; the query is integer-scaled by `qScale`. Kernels
    with `u8 × i8` instructions compute `asymBlockDot` on the stored codes. -/
example (qs cs : List Int) (qScale zp step : Int) :
    asymBlockDotShifted qs cs qScale zp step =
      (let qSum := qScale * sumInt qs
       zp * qSum + step * (qScale * (exactDot qs cs + 128 * sumInt qs))) := rfl

/-! ## Scaled per-coordinate error

`ScaledBounded scale e dq dTrue`: equal lengths, and every true coordinate is within `e` of
`scale·dq`.

```
inductive ScaledBounded (scale : Int) (eCoord : Nat) : List Int → List Int → Prop
  | nil  : ScaledBounded scale eCoord [] []
  | cons : (TrackedVal.mk (scale * dq) eCoord).contains dt →
           ScaledBounded scale eCoord dqs dts →
           ScaledBounded scale eCoord (dq :: dqs) (dt :: dts)
```
-/

example (s : Int) (e : Nat) : ScaledBounded s e [] [] := ScaledBounded.nil
example (s : Int) (e : Nat) {dq dt : Int} {dqs dts : List Int}
    (h : (TrackedVal.mk (s * dq) e).contains dt) (hs : ScaledBounded s e dqs dts) :
    ScaledBounded s e (dq :: dqs) (dt :: dts) := ScaledBounded.cons h hs
example {s : Int} {e : Nat} {a b : List Int} : ScaledBounded s e a b → True
  | .nil => trivial
  | .cons _ _ => trivial

example (q dq : List Int) (scale : Int) (eCoord : Nat) :
    trackedDotScaled q dq scale eCoord = ⟨scale * exactDot q dq, l1Norm q * eCoord⟩ := rfl

/-! ## Wrapping accumulation

`CongMod M a b`: `a` and `b` differ by a multiple of `M`. A wrapping `i32` operation returns an
integer congruent modulo `2^32` to the exact result on its operands.

`WrapAcc M acc ts r`: a scan that starts at `acc`, adds one wrapped block term per entry of `ts`
and wraps every sum ends at `r`.
-/

example (M a b : Int) : CongMod M a b = ∃ k : Int, a = k * M + b := rfl
example (M acc : Int) : WrapAcc M acc [] acc := WrapAcc.nil acc
example {M acc acc' t t' r : Int} {ts : List Int} (ht : CongMod M t' t)
    (ha : CongMod M acc' (acc + t')) (h : WrapAcc M acc' ts r) : WrapAcc M acc (t :: ts) r :=
  WrapAcc.cons ht ha h
example {M a r : Int} {ts : List Int} : WrapAcc M a ts r → True
  | .nil _ => trivial
  | .cons _ _ _ => trivial

/-! ## Headline theorems -/

/-- Tracked dot product with an exact query and tracked document coordinates. -/
theorem dot_exact_input_enclosure (q : List Int) (ds : List TrackedVal) (dTrue : List Int)
    (h : PointwiseContains ds dTrue) :
    (trackedDotExactInput q ds).contains (exactDot q dTrue) :=
  trackedDotExactInput_sound q ds dTrue h

/-- Tracked dot product when both query and document coordinates carry error bounds. -/
theorem dot_both_enclosure (qs ds : List TrackedVal) (qTrue dTrue : List Int)
    (hq : PointwiseContains qs qTrue) (hd : PointwiseContains ds dTrue) :
    (trackedDotBoth qs ds).contains (exactDot qTrue dTrue) :=
  trackedDotBoth_sound qs ds qTrue dTrue hq hd

/-- Blockwise bound: if every coordinate of the true vector is within `eCoord` of
    `scale·dq`, the exact dot lies within `‖q‖₁·eCoord` of `scale·⟨q, dq⟩`. -/
theorem dot_scaled_enclosure (q dq dTrue : List Int) (scale : Int) (eCoord : Nat)
    (h : ScaledBounded scale eCoord dq dTrue) :
    (trackedDotScaled q dq scale eCoord).contains (exactDot q dTrue) :=
  trackedDotScaled_sound q dq dTrue scale eCoord h

/-- Block intervals add: if each block interval contains its block's exact dot, the summed
    interval contains the summed dot. -/
theorem dot_blocks_sum (xs : List TrackedVal) (ts : List Int)
    (h : PointwiseContains xs ts) :
    (sumTracked xs).contains (sumInt ts) :=
  sumTracked_sound xs ts h

/-- Cauchy–Schwarz bound, exact query: with `‖q‖² ≤ qBound²` and
    `‖d − d̂‖² ≤ rBound²`, the exact `⟨q, d⟩` lies within `qBound·rBound` of `⟨q, d̂⟩`.
    The bounds are `Nat` squares, so `qBound`/`rBound` must be rounded up from the true norms. -/
theorem dot_l2_enclosure (q dTrue dHat : List Int) (qBound rBound : Nat)
    (hqd : SameLen q dTrue) (hdd : SameLen dTrue dHat)
    (hqb : normSqNat q ≤ qBound * qBound)
    (hrb : normSqNat (vecSub dTrue dHat) ≤ rBound * rBound) :
    (TrackedVal.mk (exactDot q dHat) (qBound * rBound)).contains (exactDot q dTrue) :=
  trackedDotL2_sound q dTrue dHat qBound rBound hqd hdd hqb hrb

/-- Cauchy–Schwarz bound, both sides quantized: the score is `⟨q̂, d̂⟩` and the error is
    `‖q − q̂‖·‖d̂‖ + ‖q‖·‖d − d̂‖`, each norm replaced by a `Nat` upper bound. -/
theorem dot_l2_enclosure_both (q qHat dTrue dHat : List Int)
    (qBound rBound qResBound dHatBound : Nat)
    (hqd : SameLen q dTrue) (hqq : SameLen q qHat) (hdd : SameLen dTrue dHat)
    (hqb : normSqNat q ≤ qBound * qBound)
    (hrb : normSqNat (vecSub dTrue dHat) ≤ rBound * rBound)
    (hqrb : normSqNat (vecSub q qHat) ≤ qResBound * qResBound)
    (hdhb : normSqNat dHat ≤ dHatBound * dHatBound) :
    (TrackedVal.mk (exactDot qHat dHat) (qResBound * dHatBound + qBound * rBound)).contains
      (exactDot q dTrue) :=
  trackedDotBothL2_sound q qHat dTrue dHat qBound rBound qResBound dHatBound
    hqd hqq hdd hqb hrb hqrb hdhb

/-- The zero-point/step kernel equals the dot product with the reconstructed vector. -/
theorem block_dot_exact (q dq : List Int) (zp step : Int) (h : SameLen q dq) :
    asymBlockDot q dq zp step = exactDot q (reconstructAsym zp step dq) :=
  asymBlockDot_eq q dq zp step h

/-- The signed-code kernel equals the dot product of the scaled query with the
    reconstruction of the unsigned codes `cs + 128`. The shift is the literal `128`. -/
theorem shifted_block_dot_exact (qs cs : List Int) (qScale zp step : Int) (h : SameLen qs cs) :
    asymBlockDotShifted qs cs qScale zp step =
      exactDot (scaleVec qScale qs) (reconstructAsym zp step (shiftVec 128 cs)) :=
  asymBlockDotShifted_eq qs cs qScale zp step h

/-- The block term with the query scale factored out is the signed-code kernel. -/
theorem factored_block_dot_exact (qs cs : List Int) (qScale zp step : Int) :
    qScale * (step * (exactDot qs cs + 128 * sumInt qs) + zp * sumInt qs) =
      asymBlockDotShifted qs cs qScale zp step :=
  asymBlockDotShifted_factored qs cs qScale zp step

/-- Wrapped sums of wrapped values stay congruent to the exact sum. -/
theorem wrap_add {M a b c d : Int} (hab : CongMod M a b) (hcd : CongMod M c d) :
    CongMod M (a + c) (b + d) :=
  CongMod.add hab hcd

/-- Wrapped products of wrapped values stay congruent to the exact product. -/
theorem wrap_mul {M a b c d : Int} (hab : CongMod M a b) (hcd : CongMod M c d) :
    CongMod M (a * c) (b * d) :=
  CongMod.mul hab hcd

/-- Two `i32` values that agree modulo `2^32` are equal. -/
theorem wrap32_exact {a b : Int} (h : CongMod 4294967296 a b)
    (ha : -2147483648 ≤ a) (ha' : a < 2147483648)
    (hb : -2147483648 ≤ b) (hb' : b < 2147483648) : a = b :=
  wrap_exact (H := 2147483648) h ha ha' hb hb'

/-- The `i32` epilogue, for one query and for batches. `ts` are the exact block terms, summing to
    `⟨q̂, d̂⟩`, and `r` is the wrapped scan's `i32` result. If `(‖q‖ + ‖q − q̂‖)·‖d̂‖ < 2^31`, each norm replaced by a
    `Nat` upper bound, then `r` is the exact score. The vectors need not be unit vectors and
    partial sums may wrap. -/
theorem i32_epilogue_exact (q qHat dHat : List Int) (ts : List Int) (r : Int)
    (qBound qResBound dHatBound : Nat)
    (hqd : SameLen q dHat) (hqq : SameLen q qHat)
    (hqb : normSqNat q ≤ qBound * qBound)
    (hqrb : normSqNat (vecSub q qHat) ≤ qResBound * qResBound)
    (hdhb : normSqNat dHat ≤ dHatBound * dHatBound)
    (hgate : (qBound + qResBound) * dHatBound < 2147483648)
    (hts : sumInt ts = exactDot qHat dHat)
    (hacc : WrapAcc 4294967296 0 ts r)
    (hr : -2147483648 ≤ r) (hr' : r < 2147483648) : r = exactDot qHat dHat :=
  hts ▸ wrapAcc_exact (H := 2147483648) hacc hr hr'
    (hts.symm ▸ score_natAbs_le q qHat dHat qBound qResBound dHatBound hqd hqq hqb hqrb hdhb)
    hgate

/-! ## Score check (`ultrafine-guard --mode wrap`) -/

example (x r k : Int) :
    WrapOk x r k ↔
      (r = x ∨ (-2147483648 ≤ r ∧ r < 2147483648 ∧ r = k * 4294967296 + x)) := Iff.rfl

/-- A checked score is exact whenever the exact score fits in `i32`. -/
theorem wrap_checked_exact {x r k : Int} (h : WrapOk x r k)
    (hx : -2147483648 ≤ x) (hx' : x < 2147483648) : r = x :=
  wrapOk_exact h hx hx'

end Ultrafine.Spec
