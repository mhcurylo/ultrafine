import Ultrafine.Guard.TopK

namespace Ultrafine

/-! ## Local Zero-Axiom Arithmetic Helpers -/

private theorem v_int_mul_zero (a : Int) : a * 0 = 0 := by
  apply (int_eq_iff _ _).mpr
  have hm := int_mul_spec a 0
  have hp0 : intPos 0 = 0 := rfl
  have hn0 : intNeg 0 = 0 := rfl
  rw [hp0, hn0, Nat.mul_zero, Nat.mul_zero, Nat.add_zero, Nat.add_zero, Nat.zero_add] at hm
  rw [hn0, hp0, Nat.add_zero, Nat.zero_add]
  exact hm

private theorem v_int_mul_one (a : Int) : a * 1 = a := by
  apply (int_eq_iff _ _).mpr
  have hm := int_mul_spec a 1
  have hp1 : intPos 1 = 1 := rfl
  have hn1 : intNeg 1 = 0 := rfl
  rw [hp1, hn1, Nat.mul_zero, Nat.mul_one, Nat.zero_add, Nat.mul_zero, Nat.add_zero, Nat.mul_one] at hm
  exact hm

private theorem v_int_mul_assoc_ofNat (a b : Int) (n : Nat) :
    (a * b) * Int.ofNat n = a * (b * Int.ofNat n) := by
  induction n with
  | zero =>
    change (a * b) * 0 = a * (b * 0)
    rw [v_int_mul_zero, v_int_mul_zero, v_int_mul_zero]
  | succ n ih =>
    have hs : Int.ofNat (n + 1) = Int.ofNat n + 1 := rfl
    rw [hs, int_mul_add (a * b), int_mul_add b, int_mul_add a, ih, v_int_mul_one, v_int_mul_one]

theorem v_int_mul_assoc (a b c : Int) : (a * b) * c = a * (b * c) := by
  cases c with
  | ofNat n => exact v_int_mul_assoc_ofNat a b n
  | negSucc n =>
    have hc : Int.negSucc n = -(Int.ofNat (n + 1)) := rfl
    rw [hc, ← int_mul_neg (a * b), ← int_mul_neg b, ← int_mul_neg a, v_int_mul_assoc_ofNat]

theorem v_int_mul_left_comm (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← v_int_mul_assoc, int_mul_comm a b, v_int_mul_assoc]

private theorem v_nat_le_of_sq_le_sq {a b : Nat} (h : a * a ≤ b * b) : a ≤ b := by
  cases Nat.lt_or_ge b a with
  | inr hle => exact hle
  | inl hba =>
    have h1 : b * b ≤ b * a := Nat.mul_le_mul_left b (Nat.le_of_lt hba)
    have ha_pos : 0 < a := Nat.lt_of_le_of_lt (Nat.zero_le b) hba
    have hstep : b + 1 ≤ a := Nat.succ_le_of_lt hba
    have h2 : (b + 1) * a ≤ a * a := Nat.mul_le_mul_right a hstep
    rw [nat_add_mul, Nat.one_mul] at h2
    have hlt : b * a < b * a + a := Nat.lt_add_of_pos_right ha_pos
    have hlt2 : b * b < a * a := Nat.lt_of_le_of_lt h1 (Nat.lt_of_lt_of_le hlt h2)
    exact absurd h (Nat.not_le_of_gt hlt2)

private theorem v_sq_bound_of_mul_sq {x na nb a b : Nat}
    (hx : x * x ≤ na * nb) (ha : na ≤ a * a) (hb : nb ≤ b * b) :
    x ≤ a * b := by
  apply v_nat_le_of_sq_le_sq
  have hmul : na * nb ≤ (a * a) * (b * b) :=
    Nat.le_trans (Nat.mul_le_mul_right _ ha) (Nat.mul_le_mul_left _ hb)
  have hsq : (a * a) * (b * b) = (a * b) * (a * b) := by
    rw [nat_mul_assoc a a (b * b),
        ← nat_mul_assoc a b b,
        Nat.mul_comm a b,
        nat_mul_assoc b a b,
        ← nat_mul_assoc a b (a * b),
        Nat.mul_comm b a]
  rw [hsq] at hmul
  exact Nat.le_trans hx hmul

private theorem SameLen.symm {α β : Type} {as : List α} {bs : List β}
    (h : SameLen as bs) : SameLen bs as := by
  induction h with
  | nil => exact SameLen.nil
  | cons _ ih => exact SameLen.cons ih

private theorem SameLen.trans {α β γ : Type} {as : List α} {bs : List β} {cs : List γ}
    (hab : SameLen as bs) (hbc : SameLen bs cs) : SameLen as cs := by
  induction hab generalizing cs with
  | nil =>
    cases hbc with
    | nil => exact SameLen.nil
  | cons _ ih =>
    cases hbc with
    | cons hbc' => exact SameLen.cons (ih hbc')

/-! ## Vector Scaling, Shifting, and Commutativity -/

/-- Scale every coordinate of an integer vector by `s`. -/
def scaleVec (s : Int) : List Int → List Int
  | [] => []
  | x :: xs => (s * x) :: scaleVec s xs

/-- Shift every coordinate of an integer vector by `bias`. -/
def shiftVec (bias : Int) : List Int → List Int
  | [] => []
  | x :: xs => (x + bias) :: shiftVec bias xs

/-- Asymmetric block dot product as an `i8 × i8` instruction (`SDOT`) computes it, for
    `qHat = scaleVec qScale qs` and stored `u8` codes `c = shiftVec 128 cs` (`c_j = cs_j + 128`). -/
def asymBlockDotShifted (qs cs : List Int) (qScale zp step : Int) : Int :=
  let qSum := qScale * sumInt qs
  zp * qSum + step * (qScale * (exactDot qs cs + 128 * sumInt qs))

theorem exactDot_comm {a b : List Int} (h : SameLen a b) : exactDot a b = exactDot b a := by
  induction h with
  | nil => rfl
  | @cons a0 b0 as bs _ ih =>
    change a0 * b0 + exactDot as bs = b0 * a0 + exactDot bs as
    rw [int_mul_comm a0 b0, ih]

private theorem exactDot_sub_left {q qHat d : List Int}
    (hqq : SameLen q qHat) (hqd : SameLen q d) :
    exactDot (vecSub q qHat) d = exactDot q d - exactDot qHat d := by
  have hqd' : SameLen qHat d := SameLen.trans (SameLen.symm hqq) hqd
  have hdv : SameLen d (vecSub q qHat) := SameLen.vecSub_left (SameLen.symm hqd) hqq
  rw [exactDot_comm (SameLen.symm hdv),
      exactDot_sub (SameLen.symm hqd) hqq,
      exactDot_comm (SameLen.symm hqd),
      exactDot_comm (SameLen.symm hqd')]

/-! ## Triangle-Inequality Two-Sided Cauchy-Schwarz Soundness -/

/-- Soundness of the two-sided integer `L2` Cauchy-Schwarz residual bound when both the query
    vector (`q ↦ qHat`) and the document vector (`dTrue ↦ dHat`) are quantized:
    `|⟨q, dTrue⟩ - ⟨qHat, dHat⟩| ≤ ‖q - qHat‖₂ · ‖dHat‖₂ + ‖q‖₂ · ‖dTrue - dHat‖₂`. -/
theorem trackedDotBothL2_sound (q qHat dTrue dHat : List Int)
    (qBound rBound qResBound dHatBound : Nat)
    (hqd : SameLen q dTrue) (hqq : SameLen q qHat) (hdd : SameLen dTrue dHat)
    (hqb : normSqNat q ≤ qBound * qBound)
    (hrb : normSqNat (vecSub dTrue dHat) ≤ rBound * rBound)
    (hqrb : normSqNat (vecSub q qHat) ≤ qResBound * qResBound)
    (hdhb : normSqNat dHat ≤ dHatBound * dHatBound) :
    (TrackedVal.mk (exactDot qHat dHat) (qResBound * dHatBound + qBound * rBound)).contains
      (exactDot q dTrue) := by
  apply (TrackedVal.contains_iff_natAbs _ _).mpr
  change (exactDot q dTrue - exactDot qHat dHat).natAbs ≤ qResBound * dHatBound + qBound * rBound
  have hqdHat : SameLen q dHat := SameLen.trans hqd hdd
  have hsplit : exactDot q dTrue - exactDot qHat dHat =
      exactDot q (vecSub dTrue dHat) + exactDot (vecSub q qHat) dHat := by
    rw [exactDot_sub hqd hdd, exactDot_sub_left hqq hqdHat]
    exact (int_sub_add_sub (exactDot q dTrue) (exactDot q dHat) (exactDot qHat dHat)).symm
  rw [hsplit]
  have h1 : (exactDot q (vecSub dTrue dHat)).natAbs ≤ qBound * rBound :=
    v_sq_bound_of_mul_sq (cauchy_schwarz_nat (SameLen.vecSub_left hqd hdd)) hqb hrb
  have h2 : (exactDot (vecSub q qHat) dHat).natAbs ≤ qResBound * dHatBound :=
    v_sq_bound_of_mul_sq
      (cauchy_schwarz_nat (SameLen.symm (SameLen.vecSub_left (SameLen.symm hqdHat) hqq)))
      hqrb hdhb
  have htri := int_natAbs_add_le (exactDot q (vecSub dTrue dHat)) (exactDot (vecSub q qHat) dHat)
  have hsum : (exactDot q (vecSub dTrue dHat)).natAbs + (exactDot (vecSub q qHat) dHat).natAbs ≤
      qResBound * dHatBound + qBound * rBound := by
    rw [Nat.add_comm (qResBound * dHatBound) (qBound * rBound)]
    exact Nat.add_le_add h1 h2
  exact Nat.le_trans htri hsum

/-- The score `⟨qHat, dHat⟩` is at most `(‖q‖ + ‖q - qHat‖) · ‖dHat‖`, each norm replaced by a
    `Nat` upper bound. -/
theorem score_natAbs_le (q qHat dHat : List Int) (qBound qResBound dHatBound : Nat)
    (hqd : SameLen q dHat) (hqq : SameLen q qHat)
    (hqb : normSqNat q ≤ qBound * qBound)
    (hqrb : normSqNat (vecSub q qHat) ≤ qResBound * qResBound)
    (hdhb : normSqNat dHat ≤ dHatBound * dHatBound) :
    (exactDot qHat dHat).natAbs ≤ (qBound + qResBound) * dHatBound := by
  have h1 : (exactDot q dHat).natAbs ≤ qBound * dHatBound :=
    v_sq_bound_of_mul_sq (cauchy_schwarz_nat hqd) hqb hdhb
  have h2 : (exactDot (vecSub q qHat) dHat).natAbs ≤ qResBound * dHatBound :=
    v_sq_bound_of_mul_sq
      (cauchy_schwarz_nat (SameLen.symm (SameLen.vecSub_left (SameLen.symm hqd) hqq)))
      hqrb hdhb
  have hsplit : exactDot qHat dHat = exactDot q dHat + -exactDot (vecSub q qHat) dHat := by
    have h := int_sub_add_cancel (exactDot q dHat) (exactDot qHat dHat)
    rw [← exactDot_sub_left hqq hqd] at h
    rw [← h, int_add_comm (exactDot (vecSub q qHat) dHat)]
    exact (int_add_sub_cancel _ _).symm
  have htri := int_natAbs_add_le (exactDot q dHat) (-exactDot (vecSub q qHat) dHat)
  rw [← hsplit, int_natAbs_neg] at htri
  rw [nat_add_mul]
  exact Nat.le_trans htri (Nat.add_le_add h1 h2)

/-! ## Exactness of the shifted-code block dot -/

private theorem sumInt_scaleVec (s : Int) (xs : List Int) :
    sumInt (scaleVec s xs) = s * sumInt xs := by
  induction xs with
  | nil =>
    change 0 = s * 0
    exact (v_int_mul_zero s).symm
  | cons x xs ih =>
    change s * x + sumInt (scaleVec s xs) = s * (x + sumInt xs)
    rw [ih, int_mul_add s x (sumInt xs)]

private theorem exactDot_scaleVec_left (s : Int) (qs ds : List Int) (h : SameLen qs ds) :
    exactDot (scaleVec s qs) ds = s * exactDot qs ds := by
  induction h with
  | nil =>
    change 0 = s * 0
    exact (v_int_mul_zero s).symm
  | @cons q0 d0 qs ds _ ih =>
    change (s * q0) * d0 + exactDot (scaleVec s qs) ds = s * (q0 * d0 + exactDot qs ds)
    rw [ih, v_int_mul_assoc s q0 d0, int_mul_add s (q0 * d0) (exactDot qs ds)]

private theorem exactDot_shiftVec_right (bias : Int) (qs cs : List Int) (h : SameLen qs cs) :
    exactDot qs (shiftVec bias cs) = exactDot qs cs + bias * sumInt qs := by
  induction h with
  | nil =>
    change 0 = 0 + bias * 0
    rw [v_int_mul_zero, int_add_zero]
  | @cons q0 c0 qs cs _ ih =>
    change q0 * (c0 + bias) + exactDot qs (shiftVec bias cs) =
      (q0 * c0 + exactDot qs cs) + bias * (q0 + sumInt qs)
    rw [ih, int_mul_add q0 c0 bias, int_mul_add bias q0 (sumInt qs), int_mul_comm q0 bias]
    rw [int_add_assoc (q0 * c0) (bias * q0) (exactDot qs cs + bias * sumInt qs),
        int_add_left_comm (bias * q0) (exactDot qs cs) (bias * sumInt qs),
        ← int_add_assoc (q0 * c0) (exactDot qs cs) (bias * q0 + bias * sumInt qs)]

private theorem SameLen.scaleVec_left {s : Int} {qs cs : List Int} (h : SameLen qs cs) :
    SameLen (scaleVec s qs) cs := by
  induction h with
  | nil => exact SameLen.nil
  | cons _ ih => exact SameLen.cons ih

private theorem SameLen.shiftVec_right {bias : Int} {qs cs : List Int} (h : SameLen qs cs) :
    SameLen qs (shiftVec bias cs) := by
  induction h with
  | nil => exact SameLen.nil
  | cons _ ih => exact SameLen.cons ih

/-- Exact algebraic equivalence between the `SDOT` shifted-code formula and
    `exactDot (scaleVec qScale qs) (reconstructAsym zp step (shiftVec 128 cs))`. -/
theorem asymBlockDotShifted_eq (qs cs : List Int) (qScale zp step : Int) (h : SameLen qs cs) :
    asymBlockDotShifted qs cs qScale zp step =
      exactDot (scaleVec qScale qs) (reconstructAsym zp step (shiftVec 128 cs)) := by
  have hss : SameLen (scaleVec qScale qs) (shiftVec 128 cs) :=
    SameLen.shiftVec_right (SameLen.scaleVec_left h)
  rw [← asymBlockDot_eq (scaleVec qScale qs) (shiftVec 128 cs) zp step hss]
  unfold asymBlockDot asymBlockDotShifted
  rw [sumInt_scaleVec qScale qs,
      exactDot_scaleVec_left qScale qs (shiftVec 128 cs) (SameLen.shiftVec_right h),
      exactDot_shiftVec_right 128 qs cs h]

end Ultrafine
