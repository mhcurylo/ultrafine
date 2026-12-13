import Ultrafine.Arith.Int

namespace Ultrafine

/-- A tracked-error integer value representing the closed integer interval
    `[val - err, val + err]`. -/
structure TrackedVal where
  val : Int
  err : Nat
  deriving DecidableEq

private def intFormat : Int → Std.Format
  | Int.ofNat n   => Std.Format.text (Nat.repr n)
  | Int.negSucc n => Std.Format.append (Std.Format.text "-") (Std.Format.text (Nat.repr (n + 1)))

/-- Constructive zero-axiom `Repr` instance (avoids `Int.instRepr`'s `propext`). -/
instance instReprTrackedVal : Repr TrackedVal where
  reprPrec x _ :=
    Std.Format.join [
      Std.Format.text "{ val := ",
      intFormat x.val,
      Std.Format.text ", err := ",
      Std.Format.text (Nat.repr x.err),
      Std.Format.text " }"
    ]

/-- Unmapped guarded strict comparison on tracked-error values:
    equivalent to `x.val + x.err < y.val - y.err`, formulated without subtraction. -/
def intervalLt (x y : TrackedVal) : Prop :=
  x.val + Int.ofNat x.err + Int.ofNat y.err < y.val

/-- Indifference induced by `intervalLt`: the two error intervals overlap. -/
def intervalIndiff (x y : TrackedVal) : Prop :=
  ¬ intervalLt x y ∧ ¬ intervalLt y x

instance instDecidableIntervalLt (x y : TrackedVal) : Decidable (intervalLt x y) :=
  inferInstanceAs (Decidable (x.val + Int.ofNat x.err + Int.ofNat y.err < y.val))

instance instDecidableIntervalIndiff (x y : TrackedVal) : Decidable (intervalIndiff x y) :=
  inferInstanceAs (Decidable (¬ intervalLt x y ∧ ¬ intervalLt y x))

/-! ## Fishburn Interval Order & `3 + 1` Counterexample -/

/-- A Fishburn interval order bundles the four strict-order axioms over a relation `R`:
    irreflexivity, asymmetry, transitivity, and the Ferrers (`2 + 2`-free) property. -/
structure FishburnIntervalOrder {α : Type} (R : α → α → Prop) where
  irrefl  : ∀ a, ¬ R a a
  asym    : ∀ a b, R a b → ¬ R b a
  trans   : ∀ a b c, R a b → R b c → R a c
  ferrers : ∀ a b c d, R a b → R c d → R a d ∨ R c b

theorem intervalLt_imp_lt (x y : TrackedVal) (h : intervalLt x y) : x.val < y.val := by
  have h1 : x.val ≤ x.val + Int.ofNat x.err :=
    int_le_add_ofNat_right x.val x.err
  have h2 : x.val + Int.ofNat x.err ≤ x.val + Int.ofNat x.err + Int.ofNat y.err :=
    int_le_add_ofNat_right (x.val + Int.ofNat x.err) y.err
  exact int_lt_of_le_of_lt (int_le_trans h1 h2) h

theorem intervalLt_irrefl (x : TrackedVal) : ¬ intervalLt x x :=
  fun h => int_lt_irrefl x.val (intervalLt_imp_lt x x h)

theorem intervalLt_asym (x y : TrackedVal) (hxy : intervalLt x y) : ¬ intervalLt y x :=
  fun hyx => int_lt_irrefl x.val (int_lt_trans (intervalLt_imp_lt x y hxy) (intervalLt_imp_lt y x hyx))

theorem intervalLt_trans (x y z : TrackedVal)
    (hxy : intervalLt x y) (hyz : intervalLt y z) : intervalLt x z := by
  have h1 : x.val + Int.ofNat x.err < y.val :=
    int_lt_of_le_of_lt (int_le_add_ofNat_right (x.val + Int.ofNat x.err) y.err) hxy
  have h2 : x.val + Int.ofNat x.err + Int.ofNat z.err < y.val + Int.ofNat z.err :=
    int_add_lt_add_right h1 (Int.ofNat z.err)
  have h3 : y.val + Int.ofNat z.err ≤ y.val + Int.ofNat y.err + Int.ofNat z.err :=
    int_add_le_add_right (int_le_add_ofNat_right y.val y.err) (Int.ofNat z.err)
  exact int_lt_trans h2 (int_lt_of_le_of_lt h3 hyz)

theorem intervalLt_ferrers (a b c d : TrackedVal)
    (hab : intervalLt a b) (hcd : intervalLt c d) :
    intervalLt a d ∨ intervalLt c b := by
  have hrearr :
      (a.val + Int.ofNat a.err + Int.ofNat d.err) + (c.val + Int.ofNat c.err + Int.ofNat b.err) =
      (a.val + Int.ofNat a.err + Int.ofNat b.err) + (c.val + Int.ofNat c.err + Int.ofNat d.err) := by
    rw [int_add_assoc (a.val + Int.ofNat a.err),
        int_add_left_comm (Int.ofNat d.err) (c.val + Int.ofNat c.err),
        int_add_comm (Int.ofNat d.err) (Int.ofNat b.err),
        ← int_add_left_comm (Int.ofNat b.err) (c.val + Int.ofNat c.err),
        ← int_add_assoc (a.val + Int.ofNat a.err)]
  have hlt :
      (a.val + Int.ofNat a.err + Int.ofNat d.err) + (c.val + Int.ofNat c.err + Int.ofNat b.err) <
      d.val + b.val := by
    rw [hrearr, int_add_comm d.val b.val]
    exact int_add_lt_add hab hcd
  cases int_lt_or_ge (a.val + Int.ofNat a.err + Int.ofNat d.err) d.val with
  | inl had => exact Or.inl had
  | inr hge =>
    apply Or.inr
    have h1 : d.val + (c.val + Int.ofNat c.err + Int.ofNat b.err) < d.val + b.val :=
      int_lt_of_le_of_lt (int_add_le_add_right hge (c.val + Int.ofNat c.err + Int.ofNat b.err)) hlt
    exact int_lt_of_add_lt_add_left h1

/-- Regime 2 (Interval Order): `intervalLt` on `TrackedVal` is a Fishburn interval order. -/
theorem intervalLt_intervalOrder : FishburnIntervalOrder intervalLt := {
  irrefl  := intervalLt_irrefl
  asym    := intervalLt_asym
  trans   := intervalLt_trans
  ferrers := intervalLt_ferrers
}

/-- Constructive `3 + 1` witness showing semitransitivity fails for `intervalLt`:
    `a = ⟨0, 0⟩`, `b = ⟨1, 0⟩`, `c = ⟨2, 0⟩`, `d = ⟨1, 1⟩`. -/
theorem intervalLt_not_semitrans :
    ¬ (∀ a b c d : TrackedVal,
        intervalLt a b → intervalLt b c → intervalLt a d ∨ intervalLt d c) := by
  intro hsemi
  let a : TrackedVal := ⟨0, 0⟩
  let b : TrackedVal := ⟨1, 0⟩
  let c : TrackedVal := ⟨2, 0⟩
  let d : TrackedVal := ⟨1, 1⟩
  have hab : intervalLt a b := Int.NonNeg.mk 0
  have hbc : intervalLt b c := Int.NonNeg.mk 0
  cases hsemi a b c d hab hbc with
  | inl had => exact int_lt_irrefl 1 had
  | inr hdc => exact int_lt_irrefl 2 hdc

/-! ## Tracked-Error Arithmetic & Soundness Invariant (Stage 1.5 Interface) -/

/-- Exact integer lifted to a zero-error `TrackedVal`. -/
def TrackedVal.exact (v : Int) : TrackedVal :=
  ⟨v, 0⟩

/-- Addition of two tracked-error values: error radii add linearly. -/
def TrackedVal.add (x y : TrackedVal) : TrackedVal :=
  ⟨x.val + y.val, x.err + y.err⟩

/-- Multiplication of an exact integer input `c` by a tracked-error weight `w`. -/
def TrackedVal.mulExactInput (c : Int) (w : TrackedVal) : TrackedVal :=
  ⟨c * w.val, c.natAbs * w.err⟩

/-- Multiplication of two tracked-error values. -/
def TrackedVal.mulBoth (x y : TrackedVal) : TrackedVal :=
  ⟨x.val * y.val, x.val.natAbs * y.err + y.val.natAbs * x.err + x.err * y.err⟩

/-- Add an explicit rounding error radius (e.g., after requantization). -/
def TrackedVal.addError (x : TrackedVal) (eRound : Nat) : TrackedVal :=
  ⟨x.val, x.err + eRound⟩

/-- Subtraction-free soundness invariant: true value `t` lies within `± x.err` of `x.val`. -/
def TrackedVal.contains (x : TrackedVal) (t : Int) : Prop :=
  t ≤ x.val + Int.ofNat x.err ∧ x.val ≤ t + Int.ofNat x.err

/-- Equivalent distance characterization: `x.contains t ↔ |t - x.val| ≤ x.err`. -/
theorem TrackedVal.contains_iff_natAbs (x : TrackedVal) (t : Int) :
    x.contains t ↔ (t - x.val).natAbs ≤ x.err := by
  constructor
  · intro h
    have hb1 : t - x.val ≤ Int.ofNat x.err := by
      have h1 := int_add_le_add_right h.1 (-x.val)
      have hr : (x.val + Int.ofNat x.err) + -x.val = Int.ofNat x.err := by
        rw [int_add_comm x.val (Int.ofNat x.err)]
        exact int_add_sub_cancel (Int.ofNat x.err) x.val
      rw [hr] at h1
      exact h1
    have hb2 : -Int.ofNat x.err ≤ t - x.val := by
      have h1 := int_add_le_add_right h.2 (-x.val)
      have hl : x.val + -x.val = 0 := int_sub_self x.val
      have hr : (t + Int.ofNat x.err) + -x.val = (t - x.val) + Int.ofNat x.err := by
        change (t + Int.ofNat x.err) + -x.val = (t + -x.val) + Int.ofNat x.err
        rw [int_add_assoc t (Int.ofNat x.err) (-x.val),
            int_add_comm (Int.ofNat x.err) (-x.val),
            ← int_add_assoc t (-x.val) (Int.ofNat x.err)]
      rw [hl, hr] at h1
      have h2 := int_add_le_add_right h1 (-Int.ofNat x.err)
      rw [int_zero_add] at h2
      have hr2 : ((t - x.val) + Int.ofNat x.err) + -Int.ofNat x.err = t - x.val :=
        int_add_sub_cancel (t - x.val) (Int.ofNat x.err)
      rw [hr2] at h2
      exact h2
    exact int_natAbs_le_of_bounds hb1 hb2
  · intro h
    have hb := int_le_of_natAbs_le (t - x.val) h
    constructor
    · have h1 := int_add_le_add_right hb.1 x.val
      rw [int_sub_add_cancel t x.val, int_add_comm (Int.ofNat x.err) x.val] at h1
      exact h1
    · have h1 := int_add_le_add_right hb.2 x.val
      rw [int_sub_add_cancel t x.val] at h1
      have h2 := int_add_le_add_right h1 (Int.ofNat x.err)
      have hl : (-Int.ofNat x.err + x.val) + Int.ofNat x.err = x.val := by
        rw [int_add_comm (-Int.ofNat x.err) x.val, int_add_assoc x.val (-Int.ofNat x.err) (Int.ofNat x.err),
            int_add_comm (-Int.ofNat x.err) (Int.ofNat x.err)]
        have h0 : Int.ofNat x.err + -Int.ofNat x.err = 0 := int_sub_self (Int.ofNat x.err)
        rw [h0, int_add_zero]
      rw [hl] at h2
      exact h2

theorem TrackedVal.contains_exact (v : Int) : (TrackedVal.exact v).contains v := by
  apply (TrackedVal.contains_iff_natAbs (TrackedVal.exact v) v).mpr
  change (v - v).natAbs ≤ 0
  rw [int_sub_self v]
  exact Nat.le_refl 0

theorem TrackedVal.contains_add (x y : TrackedVal) (tx ty : Int)
    (hx : x.contains tx) (hy : y.contains ty) :
    (TrackedVal.add x y).contains (tx + ty) := by
  have hx' : (tx - x.val).natAbs ≤ x.err := (TrackedVal.contains_iff_natAbs x tx).mp hx
  have hy' : (ty - y.val).natAbs ≤ y.err := (TrackedVal.contains_iff_natAbs y ty).mp hy
  apply (TrackedVal.contains_iff_natAbs (TrackedVal.add x y) (tx + ty)).mpr
  change ((tx + ty) - (x.val + y.val)).natAbs ≤ x.err + y.err
  have heq : (tx + ty) - (x.val + y.val) = (tx - x.val) + (ty - y.val) := by
    change (tx + ty) + -(x.val + y.val) = (tx + -x.val) + (ty + -y.val)
    rw [int_neg_add x.val y.val,
        int_add_assoc tx ty (-x.val + -y.val),
        int_add_left_comm ty (-x.val) (-y.val),
        ← int_add_assoc tx (-x.val) (ty + -y.val)]
  rw [heq]
  exact Nat.le_trans (int_natAbs_add_le (tx - x.val) (ty - y.val)) (Nat.add_le_add hx' hy')

theorem TrackedVal.contains_mulExactInput (c : Int) (w : TrackedVal) (tw : Int)
    (hw : w.contains tw) :
    (TrackedVal.mulExactInput c w).contains (c * tw) := by
  have hw' : (tw - w.val).natAbs ≤ w.err := (TrackedVal.contains_iff_natAbs w tw).mp hw
  apply (TrackedVal.contains_iff_natAbs (TrackedVal.mulExactInput c w) (c * tw)).mpr
  change (c * tw - c * w.val).natAbs ≤ c.natAbs * w.err
  rw [← int_mul_sub c tw w.val, int_natAbs_mul c (tw - w.val)]
  exact Nat.mul_le_mul_left c.natAbs hw'

theorem TrackedVal.contains_mulBoth (x y : TrackedVal) (tx ty : Int)
    (hx : x.contains tx) (hy : y.contains ty) :
    (TrackedVal.mulBoth x y).contains (tx * ty) := by
  have hx' : (tx - x.val).natAbs ≤ x.err := (TrackedVal.contains_iff_natAbs x tx).mp hx
  have hy' : (ty - y.val).natAbs ≤ y.err := (TrackedVal.contains_iff_natAbs y ty).mp hy
  apply (TrackedVal.contains_iff_natAbs (TrackedVal.mulBoth x y) (tx * ty)).mpr
  change (tx * ty - x.val * y.val).natAbs ≤
    x.val.natAbs * y.err + y.val.natAbs * x.err + x.err * y.err
  let dx : Int := tx - x.val
  let dy : Int := ty - y.val
  have htx : tx = x.val + dx := by
    rw [int_add_comm x.val dx]
    exact (int_sub_add_cancel tx x.val).symm
  have hty : ty = y.val + dy := by
    rw [int_add_comm y.val dy]
    exact (int_sub_add_cancel ty y.val).symm
  have hexpand : tx * ty - x.val * y.val = x.val * dy + y.val * dx + dx * dy := by
    have hprod : tx * ty = (x.val * dy + y.val * dx + dx * dy) + x.val * y.val := by
      conv => lhs; rw [htx, hty]
      rw [int_mul_add (x.val + dx) y.val dy,
          int_add_mul x.val dx y.val,
          int_add_mul x.val dx dy,
          int_mul_comm dx y.val,
          int_add_assoc (x.val * y.val) (y.val * dx) (x.val * dy + dx * dy),
          int_add_comm (x.val * y.val) (y.val * dx + (x.val * dy + dx * dy)),
          int_add_left_comm (y.val * dx) (x.val * dy) (dx * dy),
          ← int_add_assoc (x.val * dy) (y.val * dx) (dx * dy)]
    rw [hprod]
    exact int_add_sub_cancel (x.val * dy + y.val * dx + dx * dy) (x.val * y.val)
  rw [hexpand]
  have htri1 : (x.val * dy + y.val * dx + dx * dy).natAbs ≤
      (x.val * dy + y.val * dx).natAbs + (dx * dy).natAbs :=
    int_natAbs_add_le (x.val * dy + y.val * dx) (dx * dy)
  have htri2 : (x.val * dy + y.val * dx).natAbs ≤ (x.val * dy).natAbs + (y.val * dx).natAbs :=
    int_natAbs_add_le (x.val * dy) (y.val * dx)
  have htri : (x.val * dy + y.val * dx + dx * dy).natAbs ≤
      x.val.natAbs * dy.natAbs + y.val.natAbs * dx.natAbs + dx.natAbs * dy.natAbs := by
    have hsum := Nat.le_trans htri1 (Nat.add_le_add_right htri2 (dx * dy).natAbs)
    rw [int_natAbs_mul x.val dy, int_natAbs_mul y.val dx, int_natAbs_mul dx dy] at hsum
    exact hsum
  have hb1 : x.val.natAbs * dy.natAbs ≤ x.val.natAbs * y.err :=
    Nat.mul_le_mul_left x.val.natAbs hy'
  have hb2 : y.val.natAbs * dx.natAbs ≤ y.val.natAbs * x.err :=
    Nat.mul_le_mul_left y.val.natAbs hx'
  have hb3 : dx.natAbs * dy.natAbs ≤ x.err * y.err :=
    Nat.le_trans (Nat.mul_le_mul_right dy.natAbs hx') (Nat.mul_le_mul_left x.err hy')
  exact Nat.le_trans htri (Nat.add_le_add (Nat.add_le_add hb1 hb2) hb3)

theorem TrackedVal.contains_addError (x : TrackedVal) (t : Int) (eRound : Nat)
    (hx : x.contains t) :
    (TrackedVal.addError x eRound).contains t := by
  have hx' : (t - x.val).natAbs ≤ x.err := (TrackedVal.contains_iff_natAbs x t).mp hx
  apply (TrackedVal.contains_iff_natAbs (TrackedVal.addError x eRound) t).mpr
  exact Nat.le_trans hx' (Nat.le_add_right x.err eRound)

/-- Argmax / ranking soundness: whenever `intervalLt x y` holds between tracked values
    containing true exact integers `tx` and `ty`, strictly `tx < ty` is guaranteed. -/
theorem intervalLt_sound (x y : TrackedVal) (tx ty : Int)
    (hx : x.contains tx) (hy : y.contains ty) (hlt : intervalLt x y) :
    tx < ty := by
  have h1 : tx + Int.ofNat y.err ≤ x.val + Int.ofNat x.err + Int.ofNat y.err :=
    int_add_le_add_right hx.1 (Int.ofNat y.err)
  have h2 : tx + Int.ofNat y.err < y.val :=
    int_lt_of_le_of_lt h1 hlt
  have h3 : tx + Int.ofNat y.err < ty + Int.ofNat y.err :=
    int_lt_of_lt_of_le h2 hy.2
  exact int_lt_of_add_lt_add_right h3

end Ultrafine
