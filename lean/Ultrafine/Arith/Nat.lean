/-
Zero-axiom `Nat` arithmetic, division, and power helpers for Ultrafine Stage 1.
Every lemma here avoids `Init` theorems that pull in `propext` (e.g. `omega`,
`Nat.div_le_div_right`, `Nat.add_div_right`, `Nat.mul_assoc`, `Nat.sub_add_cancel`).
-/

namespace Ultrafine

theorem nat_add_mul (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm (a + b) c, Nat.mul_add c a b, Nat.mul_comm c a, Nat.mul_comm c b]

theorem nat_mul_assoc (a b c : Nat) : (a * b) * c = a * (b * c) := by
  induction a with
  | zero =>
    rw [Nat.zero_mul, Nat.zero_mul, Nat.zero_mul]
  | succ a ih =>
    rw [Nat.succ_mul, nat_add_mul, ih, Nat.succ_mul]

theorem nat_eq_of_add_eq_add_right {a b c : Nat} (h : a + c = b + c) : a = b := by
  induction c with
  | zero => exact h
  | succ c ih =>
    apply ih
    exact Nat.succ.inj h

theorem nat_eq_of_add_eq_add_left {a b c : Nat} (h : c + a = c + b) : a = b := by
  rw [Nat.add_comm c a, Nat.add_comm c b] at h
  exact nat_eq_of_add_eq_add_right h

theorem nat_le_of_add_le_add_right {a b c : Nat} (h : a + c ≤ b + c) : a ≤ b := by
  induction c with
  | zero => exact h
  | succ c ih =>
    apply ih
    exact Nat.le_of_succ_le_succ h

theorem nat_le_of_add_le_add_left {a b c : Nat} (h : c + a ≤ c + b) : a ≤ b := by
  rw [Nat.add_comm c a, Nat.add_comm c b] at h
  exact nat_le_of_add_le_add_right h

theorem nat_add_sub_cancel (a b : Nat) : (a + b) - b = a := by
  induction b with
  | zero => rfl
  | succ b ih =>
    change (a + b + 1) - (b + 1) = a
    rw [Nat.succ_sub_succ]
    exact ih

theorem nat_sub_add_cancel {a b : Nat} (h : b ≤ a) : a - b + b = a := by
  induction b generalizing a with
  | zero => rfl
  | succ b ih =>
    cases a with
    | zero => exact absurd h (Nat.not_succ_le_zero b)
    | succ a =>
      have hle : b ≤ a := Nat.le_of_succ_le_succ h
      change (a + 1 - (b + 1)) + (b + 1) = a + 1
      rw [Nat.succ_sub_succ]
      change (a - b + b) + 1 = a + 1
      rw [ih hle]

theorem nat_sub_le_sub_right {a b : Nat} (h : a ≤ b) (c : Nat) : a - c ≤ b - c :=
  Nat.sub_le_sub_right h c

theorem nat_le_antisymm {a b : Nat} (h1 : a ≤ b) (h2 : b ≤ a) : a = b :=
  Nat.le_antisymm h1 h2

/-! ## Zero-axiom `Nat.div` engine -/

private theorem div_go_fuel_indep (y : Nat) (hy : 0 < y) :
    ∀ (f1 f2 x : Nat) (h1 : x < f1) (h2 : x < f2),
      Nat.div.go y hy f1 x h1 = Nat.div.go y hy f2 x h2 := by
  intro f1
  induction f1 with
  | zero =>
    intro f2 x h1 _
    exact absurd h1 (Nat.not_lt_zero x)
  | succ f1 ih =>
    intro f2 x h1 h2
    cases f2 with
    | zero => exact absurd h2 (Nat.not_lt_zero x)
    | succ f2 =>
      rw [Nat.div.go.eq_1, Nat.div.go.eq_1]
      cases Nat.lt_or_ge x y with
      | inl hlt =>
        have hnotle : ¬ y ≤ x := Nat.not_le_of_gt hlt
        rw [dite_eq_right hnotle, dite_eq_right hnotle]
      | inr hge =>
        have hrec1 : x - y < f1 := Nat.lt_of_lt_of_le (Nat.div_rec_lemma ⟨hy, hge⟩) (Nat.le_of_lt_succ h1)
        have hrec2 : x - y < f2 := Nat.lt_of_lt_of_le (Nat.div_rec_lemma ⟨hy, hge⟩) (Nat.le_of_lt_succ h2)
        rw [dite_eq_left hge, dite_eq_left hge, ih f2 (x - y) hrec1 hrec2]

theorem nat_div_zero (a : Nat) : a / 0 = 0 := by
  change Nat.div a 0 = 0
  unfold Nat.div
  exact dite_eq_right (Nat.lt_irrefl 0)

theorem nat_div_eq_zero_of_lt {a k : Nat} (h : a < k) : a / k = 0 := by
  have hk : 0 < k := Nat.lt_of_le_of_lt (Nat.zero_le a) h
  have hnotle : ¬ k ≤ a := Nat.not_le_of_gt h
  change Nat.div a k = 0
  unfold Nat.div
  rw [dite_eq_left hk, Nat.div.go.eq_1, dite_eq_right hnotle]

theorem nat_div_step {a k : Nat} (hk : 0 < k) (hle : k ≤ a) :
    a / k = (a - k) / k + 1 := by
  change Nat.div a k = Nat.div (a - k) k + 1
  unfold Nat.div
  rw [dite_eq_left hk, dite_eq_left hk, Nat.div.go.eq_1, dite_eq_left hle]
  have hsub : a - k < (a - k).succ := Nat.lt_succ_self (a - k)
  have hlt : a - k < a := Nat.div_rec_lemma ⟨hk, hle⟩
  rw [div_go_fuel_indep k hk a (a - k).succ (a - k) hlt hsub]

theorem nat_add_div_right (a : Nat) {k : Nat} (hk : 0 < k) :
    (a + k) / k = a / k + 1 := by
  have hle : k ≤ a + k := Nat.le_add_left k a
  rw [nat_div_step hk hle, nat_add_sub_cancel]

theorem nat_div_le_div_right {a b : Nat} (h : a ≤ b) (k : Nat) : a / k ≤ b / k := by
  cases k with
  | zero =>
    rw [nat_div_zero, nat_div_zero]
    exact Nat.le_refl 0
  | succ k' =>
    have hk : 0 < k' + 1 := Nat.zero_lt_succ k'
    refine Nat.strongRecOn (motive := fun x => ∀ y, x ≤ y → x / (k' + 1) ≤ y / (k' + 1)) a ?_ b h
    intro x ih y hxy
    cases Nat.lt_or_ge x (k' + 1) with
    | inl hx =>
      rw [nat_div_eq_zero_of_lt hx]
      exact Nat.zero_le _
    | inr hkx =>
      have hky : k' + 1 ≤ y := Nat.le_trans hkx hxy
      rw [nat_div_step hk hkx, nat_div_step hk hky]
      have hlt : x - (k' + 1) < x := Nat.div_rec_lemma ⟨hk, hkx⟩
      have hsub : x - (k' + 1) ≤ y - (k' + 1) := nat_sub_le_sub_right hxy (k' + 1)
      exact Nat.succ_le_succ (ih (x - (k' + 1)) hlt (y - (k' + 1)) hsub)

theorem nat_div_succ_le (k m : Nat) : (m + 1) / k ≤ m / k + 1 := by
  cases k with
  | zero =>
    rw [nat_div_zero, nat_div_zero]
    exact Nat.zero_le 1
  | succ k' =>
    have hk : 0 < k' + 1 := Nat.zero_lt_succ k'
    have hle : m + 1 ≤ m + (k' + 1) :=
      Nat.add_le_add_left (Nat.succ_le_succ (Nat.zero_le k')) m
    have hdiv : (m + 1) / (k' + 1) ≤ (m + (k' + 1)) / (k' + 1) :=
      nat_div_le_div_right hle (k' + 1)
    rw [nat_add_div_right m hk] at hdiv
    exact hdiv

theorem nat_div_bounded_growth (k b d : Nat) (h : b ≤ d) :
    b + d / k ≤ d + b / k := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step m hbm ih =>
    have hstep : (m + 1) / k ≤ m / k + 1 := nat_div_succ_le k m
    have h1 : b + (m + 1) / k ≤ b + (m / k + 1) := Nat.add_le_add_left hstep b
    have h2 : b + (m / k + 1) = (b + m / k) + 1 := by rw [Nat.add_assoc]
    have h3 : (b + m / k) + 1 ≤ (m + b / k) + 1 := Nat.succ_le_succ ih
    have h4 : (m + b / k) + 1 = (m + 1) + b / k := by
      rw [Nat.add_assoc, Nat.add_comm (b / k) 1, ← Nat.add_assoc]
    rw [h2] at h1
    rw [h4] at h3
    exact Nat.le_trans h1 h3

theorem nat_div_self {k : Nat} (hk : 0 < k) : k / k = 1 := by
  have h : (0 + k) / k = 0 / k + 1 := nat_add_div_right 0 hk
  rw [Nat.zero_add, nat_div_eq_zero_of_lt hk, Nat.zero_add] at h
  exact h

theorem nat_div_succ_self {k : Nat} (hk : 2 ≤ k) : (k + 1) / k = 1 := by
  have hk0 : 0 < k := Nat.lt_of_lt_of_le (Nat.zero_lt_succ 1) hk
  have h1lt : 1 < k := Nat.lt_of_lt_of_le (Nat.lt_succ_self 1) hk
  have h : (1 + k) / k = 1 / k + 1 := nat_add_div_right 1 hk0
  rw [Nat.add_comm 1 k, nat_div_eq_zero_of_lt h1lt, Nat.zero_add] at h
  exact h

theorem nat_div_one (a : Nat) : a / 1 = a := by
  induction a with
  | zero => exact nat_div_eq_zero_of_lt (Nat.zero_lt_succ 0)
  | succ a ih =>
    rw [nat_add_div_right a (Nat.zero_lt_succ 0), ih]

theorem nat_add_mul_div_right (r q : Nat) {d : Nat} (hd : 0 < d) :
    (r + q * d) / d = r / d + q := by
  induction q with
  | zero =>
    rw [Nat.zero_mul, Nat.add_zero, Nat.add_zero]
  | succ q ih =>
    rw [Nat.succ_mul, ← Nat.add_assoc, nat_add_div_right (r + q * d) hd, ih, Nat.add_assoc]

/-! ## Zero-axiom `Nat.pow` helpers -/

theorem nat_pow_add (b m n : Nat) : b ^ (m + n) = b ^ m * b ^ n := by
  induction n with
  | zero =>
    rw [Nat.add_zero, Nat.pow_zero, Nat.mul_one]
  | succ n ih =>
    rw [← Nat.add_assoc, Nat.pow_succ, Nat.pow_succ, ih, nat_mul_assoc]

theorem nat_two_pow_ge_succ (e : Nat) : e + 1 ≤ 2 ^ e := by
  induction e with
  | zero => exact Nat.le_refl 1
  | succ e ih =>
    rw [Nat.pow_succ]
    have hmul : (e + 1) * 2 ≤ 2 ^ e * 2 := Nat.mul_le_mul_right 2 ih
    have hstep : e + 2 ≤ (e + 1) * 2 := by
      rw [nat_add_mul, Nat.one_mul, Nat.mul_comm e 2, Nat.two_mul]
      exact Nat.add_le_add_right (Nat.le_add_left e e) 2
    exact Nat.le_trans hstep hmul

theorem nat_two_pow_ge_four {p : Nat} (hp : 2 ≤ p) : 4 ≤ 2 ^ p := by
  induction hp with
  | refl => exact Nat.le_refl 4
  | @step m _ ih =>
    rw [Nat.pow_succ]
    have hmul : 4 * 2 ≤ 2 ^ m * 2 := Nat.mul_le_mul_right 2 ih
    exact Nat.le_trans (Nat.le_add_right 4 4) hmul

theorem nat_two_pow_split {p : Nat} (hp : 1 ≤ p) : 2 ^ p = 2 * 2 ^ (p - 1) := by
  have hsub : p - 1 + 1 = p := nat_sub_add_cancel hp
  conv => lhs; rw [← hsub, Nat.pow_succ, Nat.mul_comm]

end Ultrafine
