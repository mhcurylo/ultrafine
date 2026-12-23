import Ultrafine.Guard.Vertical

namespace Ultrafine

/-! ## Congruence modulo `M`

A wrapping `i32` operation returns some integer congruent modulo `2^32` to the exact result on
its operands. Sums and products of such results stay congruent, so only the last value has to be
in range.
-/

/-- `a` and `b` differ by a multiple of `M`. -/
def CongMod (M a b : Int) : Prop := ∃ k : Int, a = k * M + b

private theorem w_zero_mul (a : Int) : 0 * a = 0 := by
  have h := int_mul_sub a 0 0
  rw [int_sub_self, int_sub_self] at h
  rw [int_mul_comm]
  exact h

theorem CongMod.refl (M a : Int) : CongMod M a a :=
  ⟨0, by rw [w_zero_mul, int_zero_add]⟩

theorem CongMod.trans {M a b c : Int} (hab : CongMod M a b) (hbc : CongMod M b c) :
    CongMod M a c := by
  cases hab with
  | intro k hk =>
    cases hbc with
    | intro j hj =>
      exact ⟨k + j, by rw [hk, hj, int_add_mul, int_add_assoc]⟩

theorem CongMod.add {M a b c d : Int} (hab : CongMod M a b) (hcd : CongMod M c d) :
    CongMod M (a + c) (b + d) := by
  cases hab with
  | intro k hk =>
    cases hcd with
    | intro j hj =>
      exact ⟨k + j, by
        rw [hk, hj, int_add_mul, int_add_assoc (k * M) b, int_add_left_comm b (j * M) d,
          int_add_assoc (k * M) (j * M)]⟩

theorem CongMod.mul {M a b c d : Int} (hab : CongMod M a b) (hcd : CongMod M c d) :
    CongMod M (a * c) (b * d) := by
  cases hab with
  | intro k hk =>
    cases hcd with
    | intro j hj =>
      refine ⟨a * j + k * d, ?_⟩
      have h1 : a * c = (a * j) * M + a * d := by
        rw [hj, int_mul_add, v_int_mul_assoc]
      have h2 : a * d = (k * d) * M + b * d := by
        rw [hk, int_add_mul, v_int_mul_assoc, v_int_mul_assoc, int_mul_comm M d]
      rw [h1, h2, int_add_mul, int_add_assoc]

/-! ## A wrapped value that fits is exact -/

private theorem natAbs_sub_lt {a b : Int} {H : Nat}
    (ha : -Int.ofNat H ≤ a) (ha' : a < Int.ofNat H)
    (hb : -Int.ofNat H ≤ b) (hb' : b < Int.ofNat H) : (a - b).natAbs < H + H := by
  have pa : intPos a < H + intNeg a := (int_lt_iff _ _).mp ha'
  have pb : intPos b < H + intNeg b := (int_lt_iff _ _).mp hb'
  have na := (int_le_iff _ _).mp ha
  have nb := (int_le_iff _ _).mp hb
  rw [int_neg_pos, int_neg_neg] at na nb
  have na : 0 + intNeg a ≤ intPos a + H := na
  have nb : 0 + intNeg b ≤ intPos b + H := nb
  rw [Nat.zero_add] at na nb
  have hs := int_sub_spec a b
  rw [int_natAbs_eq]
  -- `pa + nb < (H + H) + (na + pb)` and the mirrored bound; one part of `a - b` is zero.
  cases intPos_or_intNeg_zero (a - b) with
  | inl h0 =>
    rw [h0, Nat.zero_add] at hs ⊢
    have h : intNeg a + intPos b < (intPos a + H) + (H + intNeg b) :=
      Nat.lt_of_le_of_lt (Nat.add_le_add_right na _) (Nat.add_lt_add_left pb _)
    have e : (intPos a + H) + (H + intNeg b) = (intPos a + intNeg b) + (H + H) := by
      rw [Nat.add_comm H (intNeg b), Nat.add_assoc, Nat.add_left_comm H, ← Nat.add_assoc]
    rw [e, hs] at h
    exact Nat.lt_of_add_lt_add_left h
  | inr h0 =>
    rw [h0, Nat.add_zero] at hs ⊢
    have h : intPos a + intNeg b < (H + intNeg a) + (intPos b + H) :=
      Nat.lt_of_lt_of_le (Nat.add_lt_add_right pa _) (Nat.add_le_add_left nb _)
    have e : (H + intNeg a) + (intPos b + H) = (H + H) + (intNeg a + intPos b) := by
      rw [← Nat.add_assoc, Nat.add_comm _ H, Nat.add_assoc H (intNeg a), ← Nat.add_assoc H H]
    rw [e, ← hs] at h
    exact Nat.lt_of_add_lt_add_right h

/-- Two integers in `[-H, H)` that agree modulo `2H` are equal. -/
theorem wrap_exact {a b : Int} {H : Nat} (h : CongMod (Int.ofNat (H + H)) a b)
    (ha : -Int.ofNat H ≤ a) (ha' : a < Int.ofNat H)
    (hb : -Int.ofNat H ≤ b) (hb' : b < Int.ofNat H) : a = b := by
  cases h with
  | intro k hk =>
    have hlt := natAbs_sub_lt ha ha' hb hb'
    have hd : a - b = k * Int.ofNat (H + H) := by rw [hk, int_add_sub_cancel]
    have hz : k = 0 := by
      rw [hd, int_natAbs_mul] at hlt
      have hlt : k.natAbs * (H + H) < H + H := hlt
      cases k with
      | ofNat n =>
        cases n with
        | zero => rfl
        | succ n =>
          have hlt : (n + 1) * (H + H) < H + H := hlt
          rw [nat_add_mul, Nat.one_mul] at hlt
          exact absurd (Nat.le_add_left (H + H) (n * (H + H))) (Nat.not_le_of_gt hlt)
      | negSucc n =>
        have hlt : (n + 1) * (H + H) < H + H := hlt
        rw [nat_add_mul, Nat.one_mul] at hlt
        exact absurd (Nat.le_add_left (H + H) (n * (H + H))) (Nat.not_le_of_gt hlt)
    rw [hk, hz, w_zero_mul, int_zero_add]

/-! ## The scan accumulator -/

/-- `WrapAcc M acc ts r`: starting from `acc`, a scan that adds one wrapped block term per entry
    of `ts`, wrapping every sum, ends at `r`. -/
inductive WrapAcc (M : Int) : Int → List Int → Int → Prop
  | nil (acc : Int) : WrapAcc M acc [] acc
  | cons {acc acc' t t' r : Int} {ts : List Int} :
      CongMod M t' t → CongMod M acc' (acc + t') → WrapAcc M acc' ts r →
      WrapAcc M acc (t :: ts) r

theorem WrapAcc.cong {M acc r : Int} {ts : List Int} (h : WrapAcc M acc ts r) :
    CongMod M r (acc + sumInt ts) := by
  induction h with
  | nil acc =>
    change CongMod M acc (acc + 0)
    rw [int_add_zero]
    exact CongMod.refl M acc
  | @cons acc acc' t t' r ts ht hacc _ ih =>
    change CongMod M r (acc + (t + sumInt ts))
    rw [← int_add_assoc]
    exact CongMod.trans ih (CongMod.add
      (CongMod.trans hacc (CongMod.add (CongMod.refl M acc) ht)) (CongMod.refl M _))

/-- A wrapped scan from zero ends at the exact sum when the result and `B`, a bound on the exact
    sum, fit in `[-H, H)`. No partial sum or product has to fit. -/
theorem wrapAcc_exact {H B : Nat} {ts : List Int} {r : Int}
    (h : WrapAcc (Int.ofNat (H + H)) 0 ts r)
    (hr : -Int.ofNat H ≤ r) (hr' : r < Int.ofNat H)
    (hB : (sumInt ts).natAbs ≤ B) (hBH : B < H) : r = sumInt ts := by
  have hc := h.cong
  rw [int_zero_add] at hc
  have hlt : Int.ofNat B < Int.ofNat H := (int_lt_iff _ _).mpr hBH
  exact wrap_exact hc hr hr'
    (int_le_of_natAbs_le _ (Nat.le_trans hB (Nat.le_of_lt hBH))).2
    (int_lt_of_le_of_lt (int_le_of_natAbs_le _ hB).1 hlt)

/-! ## The factored block term -/

/-- Taking the query scale out of the block term does not change it. -/
theorem asymBlockDotShifted_factored (qs cs : List Int) (qScale zp step : Int) :
    qScale * (step * (exactDot qs cs + 128 * sumInt qs) + zp * sumInt qs) =
      asymBlockDotShifted qs cs qScale zp step := by
  unfold asymBlockDotShifted
  rw [int_mul_add, v_int_mul_left_comm qScale step, v_int_mul_left_comm qScale zp, int_add_comm]

/-! ## Executable check of a kernel score (`ultrafine-guard --mode wrap`) -/

/-- What a kernel that may accumulate modulo `2^32` may return for the exact score `x`: `x`, or an
    `i32` congruent to it. The guard computes the quotient `k`; nothing relies on its value. -/
def WrapOk (x r k : Int) : Prop :=
  r = x ∨ (-2147483648 ≤ r ∧ r < 2147483648 ∧ r = k * 4294967296 + x)

instance instDecidableWrapOk (x r k : Int) : Decidable (WrapOk x r k) :=
  inferInstanceAs (Decidable (_ ∨ _))

/-- A checked score is exact whenever the exact score fits in `i32`. -/
theorem wrapOk_exact {x r k : Int} (h : WrapOk x r k)
    (hx : -2147483648 ≤ x) (hx' : x < 2147483648) : r = x :=
  match h with
  | .inl h => h
  | .inr ⟨h1, h2, h3⟩ => wrap_exact (H := 2147483648) ⟨k, h3⟩ h1 h2 hx hx'

end Ultrafine
