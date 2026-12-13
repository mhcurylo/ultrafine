import Ultrafine.Arith.Nat

namespace Blur

open Ultrafine

/-- Octave step size helper: doubles `bound` and `step` until `x < bound`,
    bounded structurally by `fuel`. -/
def snapStepAux (x : Nat) : Nat → Nat → Nat → Nat
  | 0, _, step => step
  | fuel + 1, bound, step =>
      if x < bound then step
      else snapStepAux x fuel (2 * bound) (2 * step)

/-- Resolution step size at exponent `p` for value `x`:
    `1` on `[0, 2^p)`, `2` on `[2^p, 2^(p+1))`, and `2^(e+1)` on `[2^(p+e), 2^(p+e+1))`. -/
def snapStep (p x : Nat) : Nat :=
  snapStepAux x (x + 1) (2 ^ p) 1

/-- Dyadic snapping: rounds `x` down to the nearest multiple of `snapStep p x`. -/
def snap (p x : Nat) : Nat :=
  let s := snapStep p x
  s * (x / s)

/-- Dyadic snapped addition `a ⊕_p b := snap p (a + b)`. -/
def dyadicAdd (p a b : Nat) : Nat :=
  snap p (a + b)

theorem snapStepAux_below (x fuel bound step : Nat) (hfuel : 1 ≤ fuel) (hx : x < bound) :
    snapStepAux x fuel bound step = step := by
  cases fuel with
  | zero => exact absurd hfuel (Nat.not_succ_le_zero 0)
  | succ f =>
    unfold snapStepAux
    exact ite_eq_left hx

theorem snapStep_below_pow (p x : Nat) (hx : x < 2 ^ p) : snapStep p x = 1 :=
  snapStepAux_below x (x + 1) (2 ^ p) 1 (Nat.succ_le_succ (Nat.zero_le x)) hx

theorem snap_below_pow (p x : Nat) (hx : x < 2 ^ p) : snap p x = x := by
  unfold snap
  rw [snapStep_below_pow p x hx, Nat.one_mul, nat_div_one]

private theorem mul_two_pow_succ (a k : Nat) : (2 * a) * 2 ^ k = a * 2 ^ (k + 1) := by
  rw [Nat.pow_succ, Nat.mul_comm (2 ^ k) 2, ← nat_mul_assoc, Nat.mul_comm a 2]

theorem snapStepAux_octave (x : Nat) :
    ∀ (e fuel bound step : Nat),
      e + 2 ≤ fuel →
      bound * 2 ^ e ≤ x →
      x < bound * 2 ^ (e + 1) →
      snapStepAux x fuel bound step = step * 2 ^ (e + 1) := by
  intro e
  induction e with
  | zero =>
    intro fuel bound step hfuel hlo hhi
    cases fuel with
    | zero => exact absurd hfuel (Nat.not_succ_le_zero 1)
    | succ f =>
      cases f with
      | zero => exact absurd (Nat.le_of_succ_le_succ hfuel) (Nat.not_succ_le_zero 0)
      | succ f' =>
        rw [Nat.pow_zero, Nat.mul_one] at hlo
        rw [Nat.pow_succ, Nat.pow_zero, Nat.one_mul] at hhi
        have hnot : ¬ x < bound := Nat.not_lt_of_ge hlo
        unfold snapStepAux
        rw [ite_eq_right hnot]
        have h2 : x < 2 * bound := by rw [Nat.mul_comm 2 bound]; exact hhi
        rw [snapStepAux_below x (f' + 1) (2 * bound) (2 * step)
          (Nat.succ_le_succ (Nat.zero_le f')) h2]
        rw [Nat.pow_succ, Nat.pow_zero, Nat.one_mul, Nat.mul_comm step 2]
  | succ e ih =>
    intro fuel bound step hfuel hlo hhi
    cases fuel with
    | zero => exact absurd hfuel (Nat.not_succ_le_zero (e + 2))
    | succ f =>
      have hpow_ge : 1 ≤ 2 ^ (e + 1) := Nat.two_pow_pos (e + 1)
      have hbound_le : bound ≤ bound * 2 ^ (e + 1) := by
        conv => lhs; rw [← Nat.mul_one bound]
        exact Nat.mul_le_mul_left bound hpow_ge
      have hnot : ¬ x < bound := Nat.not_lt_of_ge (Nat.le_trans hbound_le hlo)
      unfold snapStepAux
      rw [ite_eq_right hnot]
      have hf : e + 2 ≤ f := Nat.le_of_succ_le_succ hfuel
      have hlo' : (2 * bound) * 2 ^ e ≤ x := by
        rw [mul_two_pow_succ bound e]; exact hlo
      have hhi' : x < (2 * bound) * 2 ^ (e + 1) := by
        rw [mul_two_pow_succ bound (e + 1)]; exact hhi
      rw [ih f (2 * bound) (2 * step) hf hlo' hhi', mul_two_pow_succ step (e + 1)]

theorem snapStep_octave (p e x : Nat)
    (hlo : 2 ^ (p + e) ≤ x) (hhi : x < 2 ^ (p + e + 1)) :
    snapStep p x = 2 ^ (e + 1) := by
  have h1 : 2 ^ p * 2 ^ e ≤ x := by rw [← nat_pow_add]; exact hlo
  have h2 : x < 2 ^ p * 2 ^ (e + 1) := by
    rw [← nat_pow_add, ← Nat.add_assoc]; exact hhi
  have hpow_ge : 1 ≤ 2 ^ p := Nat.two_pow_pos p
  have he_le_pow : e + 1 ≤ 2 ^ e := nat_two_pow_ge_succ e
  have hle_mul : e + 1 ≤ 2 ^ p * 2 ^ e := by
    have hmul : 1 * 2 ^ e ≤ 2 ^ p * 2 ^ e := Nat.mul_le_mul_right (2 ^ e) hpow_ge
    rw [Nat.one_mul] at hmul
    exact Nat.le_trans he_le_pow hmul
  have hfuel : e + 2 ≤ x + 1 := Nat.succ_le_succ (Nat.le_trans hle_mul h1)
  unfold snapStep
  rw [snapStepAux_octave x e (x + 1) (2 ^ p) 1 hfuel h1 h2, Nat.one_mul]

theorem snap_octave (p e x : Nat)
    (hlo : 2 ^ (p + e) ≤ x) (hhi : x < 2 ^ (p + e + 1)) :
    snap p x = 2 ^ (e + 1) * (x / 2 ^ (e + 1)) := by
  unfold snap
  rw [snapStep_octave p e x hlo hhi]

theorem snap_first_octave (p x : Nat)
    (hlo : 2 ^ p ≤ x) (hhi : x < 2 ^ (p + 1)) :
    snap p x = 2 * (x / 2) := by
  have hlo' : 2 ^ (p + 0) ≤ x := by rw [Nat.add_zero]; exact hlo
  have hhi' : x < 2 ^ (p + 0 + 1) := by rw [Nat.add_zero]; exact hhi
  have h := snap_octave p 0 x hlo' hhi'
  rw [Nat.pow_succ, Nat.pow_zero, Nat.one_mul] at h
  exact h

/-- Regime 2 (Local Associativity): below `2^p`, `dyadicAdd p` is exact and associative. -/
theorem dyadicAdd_assoc_local (p a b c : Nat) (h : a + b + c < 2 ^ p) :
    dyadicAdd p (dyadicAdd p a b) c = dyadicAdd p a (dyadicAdd p b c) ∧
    dyadicAdd p (dyadicAdd p a b) c = a + b + c := by
  have hab : a + b < 2 ^ p :=
    Nat.lt_of_le_of_lt (Nat.le_add_right (a + b) c) h
  have hbc : b + c < 2 ^ p := by
    have hle : b + c ≤ a + (b + c) := Nat.le_add_left (b + c) a
    rw [← Nat.add_assoc a b c] at hle
    exact Nat.lt_of_le_of_lt hle h
  have hd_ab : dyadicAdd p a b = a + b := snap_below_pow p (a + b) hab
  have hd_bc : dyadicAdd p b c = b + c := snap_below_pow p (b + c) hbc
  have h1 : dyadicAdd p (dyadicAdd p a b) c = a + b + c := by
    change snap p (dyadicAdd p a b + c) = a + b + c
    rw [hd_ab]
    exact snap_below_pow p (a + b + c) h
  have h2 : dyadicAdd p a (dyadicAdd p b c) = a + b + c := by
    change snap p (a + dyadicAdd p b c) = a + b + c
    rw [hd_bc, ← Nat.add_assoc a b c]
    exact snap_below_pow p (a + b + c) h
  exact ⟨h1.trans h2.symm, h1⟩

/-- Helper: `2^p ⊕_p 1 = 2^p` for `p ≥ 1` (so in particular for `p ≥ 2`). -/
theorem dyadicAdd_pow_one (p : Nat) (hp : 1 ≤ p) :
    dyadicAdd p (2 ^ p) 1 = 2 ^ p := by
  have h2le : 2 ≤ 2 ^ p := by
    have hpow : 1 ≤ 2 ^ (p - 1) := Nat.two_pow_pos (p - 1)
    rw [nat_two_pow_split hp]
    conv => lhs; rw [← Nat.mul_one 2]
    exact Nat.mul_le_mul_left 2 hpow
  have hlo : 2 ^ p ≤ 2 ^ p + 1 := Nat.le_add_right (2 ^ p) 1
  have hhi : 2 ^ p + 1 < 2 ^ (p + 1) := by
    rw [Nat.pow_succ, Nat.mul_comm (2 ^ p) 2, Nat.two_mul]
    exact Nat.add_lt_add_left h2le (2 ^ p)
  unfold dyadicAdd
  rw [snap_first_octave p (2 ^ p + 1) hlo hhi]
  rw [nat_two_pow_split hp]
  have hadd : 2 * 2 ^ (p - 1) + 1 = 1 + 2 ^ (p - 1) * 2 := by
    rw [Nat.add_comm, Nat.mul_comm 2 (2 ^ (p - 1))]
  rw [hadd, nat_add_mul_div_right 1 (2 ^ (p - 1)) (Nat.zero_lt_succ 1)]
  rw [nat_div_eq_zero_of_lt (Nat.lt_succ_self 1), Nat.zero_add, Nat.mul_comm 2 (2 ^ (p - 1))]

/-- Helper: `2^p ⊕_p 2 = 2^p + 2` for `p ≥ 2`. -/
theorem dyadicAdd_pow_two (p : Nat) (hp : 2 ≤ p) :
    dyadicAdd p (2 ^ p) 2 = 2 ^ p + 2 := by
  have hp1 : 1 ≤ p := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le 1)) hp
  have h4le : 4 ≤ 2 ^ p := nat_two_pow_ge_four hp
  have hlo : 2 ^ p ≤ 2 ^ p + 2 := Nat.le_add_right (2 ^ p) 2
  have hhi : 2 ^ p + 2 < 2 ^ (p + 1) := by
    rw [Nat.pow_succ, Nat.mul_comm (2 ^ p) 2, Nat.two_mul]
    have h2lt : 2 < 2 ^ p := Nat.lt_of_lt_of_le (Nat.lt_succ_of_lt (Nat.lt_succ_self 2)) h4le
    exact Nat.add_lt_add_left h2lt (2 ^ p)
  unfold dyadicAdd
  rw [snap_first_octave p (2 ^ p + 2) hlo hhi]
  rw [nat_two_pow_split hp1]
  have hadd : 2 * 2 ^ (p - 1) + 2 = 0 + (2 ^ (p - 1) + 1) * 2 := by
    rw [Nat.zero_add, nat_add_mul, Nat.one_mul, Nat.mul_comm (2 ^ (p - 1)) 2]
  conv => lhs; rw [hadd]
  rw [nat_add_mul_div_right 0 (2 ^ (p - 1) + 1) (Nat.zero_lt_succ 1)]
  rw [nat_div_eq_zero_of_lt (Nat.zero_lt_succ 1), Nat.zero_add, Nat.mul_add, Nat.mul_one]

theorem dyadicAdd_not_assoc_lhs (p : Nat) (hp : 2 ≤ p) :
    dyadicAdd p (dyadicAdd p (2 ^ p) 1) 1 = 2 ^ p := by
  have hp1 : 1 ≤ p := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le 1)) hp
  rw [dyadicAdd_pow_one p hp1, dyadicAdd_pow_one p hp1]

theorem dyadicAdd_not_assoc_rhs (p : Nat) (hp : 2 ≤ p) :
    dyadicAdd p (2 ^ p) (dyadicAdd p 1 1) = 2 ^ p + 2 := by
  have h4le : 4 ≤ 2 ^ p := nat_two_pow_ge_four hp
  have h2lt : 1 + 1 < 2 ^ p := Nat.lt_of_lt_of_le (Nat.lt_succ_of_lt (Nat.lt_succ_self 2)) h4le
  have h11 : dyadicAdd p 1 1 = 2 := snap_below_pow p (1 + 1) h2lt
  rw [h11, dyadicAdd_pow_two p hp]

/-- Regime 2 (Exact Associativity Breakdown): for every `p ≥ 2`,
    `(2^p ⊕_p 1) ⊕_p 1 ≠ 2^p ⊕_p (1 ⊕_p 1)`. -/
theorem dyadicAdd_not_assoc (p : Nat) (hp : 2 ≤ p) :
    dyadicAdd p (dyadicAdd p (2 ^ p) 1) 1 ≠
    dyadicAdd p (2 ^ p) (dyadicAdd p 1 1) := by
  rw [dyadicAdd_not_assoc_lhs p hp, dyadicAdd_not_assoc_rhs p hp]
  intro h
  have hlt : 2 ^ p < 2 ^ p + 2 :=
    Nat.lt_of_lt_of_le (Nat.lt_succ_self (2 ^ p)) (Nat.le_succ (2 ^ p + 1))
  conv at hlt => rhs; rw [← h]
  exact Nat.lt_irrefl (2 ^ p) hlt

end Blur
