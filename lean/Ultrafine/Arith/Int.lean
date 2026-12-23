import Ultrafine.Arith.Nat

namespace Ultrafine

/-! ## Zero-axiom `Nat.sub` helpers -/

theorem nat_sub_eq_zero_of_le {a b : Nat} (h : a ≤ b) : a - b = 0 := by
  induction a generalizing b with
  | zero => exact Nat.zero_sub b
  | succ a ih =>
    cases b with
    | zero => exact absurd h (Nat.not_succ_le_zero a)
    | succ b =>
      change (a + 1) - (b + 1) = 0
      rw [Nat.succ_sub_succ]
      exact ih (Nat.le_of_succ_le_succ h)

theorem nat_sub_eq_succ_of_lt {m n : Nat} (h : m < n) :
    ∃ k, n - m = k + 1 ∧ m + (k + 1) = n := by
  induction m generalizing n with
  | zero =>
    cases n with
    | zero => exact absurd h (Nat.not_lt_zero 0)
    | succ k => exact ⟨k, rfl, Nat.zero_add (k + 1)⟩
  | succ m ih =>
    cases n with
    | zero => exact absurd h (Nat.not_lt_zero (m + 1))
    | succ n =>
      rcases ih (Nat.lt_of_succ_lt_succ h) with ⟨k, hsub, hadd⟩
      refine ⟨k, ?_, ?_⟩
      · change (n + 1) - (m + 1) = k + 1
        rw [Nat.succ_sub_succ]
        exact hsub
      · rw [Nat.add_comm m 1, Nat.add_assoc 1 m (k + 1), hadd, Nat.add_comm 1 n]

/-! ## Zero-axiom `Int` positive/negative decomposition -/

def intPos : Int → Nat
  | Int.ofNat n => n
  | Int.negSucc _ => 0

def intNeg : Int → Nat
  | Int.ofNat _ => 0
  | Int.negSucc n => n + 1

theorem intPos_or_intNeg_zero (z : Int) : intPos z = 0 ∨ intNeg z = 0 := by
  cases z with
  | ofNat _ => exact Or.inr rfl
  | negSucc _ => exact Or.inl rfl

theorem int_natAbs_eq (z : Int) : z.natAbs = intPos z + intNeg z := by
  cases z with
  | ofNat n =>
    change n = n + 0
    rw [Nat.add_zero]
  | negSucc n =>
    change n + 1 = 0 + (n + 1)
    rw [Nat.zero_add]

theorem int_eq_iff (a b : Int) : a = b ↔ intPos a + intNeg b = intPos b + intNeg a := by
  constructor
  · intro h; subst h; rfl
  · intro h
    cases a with
    | ofNat m =>
      cases b with
      | ofNat n =>
        change m + 0 = n + 0 at h
        rw [Nat.add_zero, Nat.add_zero] at h
        rw [h]
      | negSucc n =>
        change m + (n + 1) = 0 + 0 at h
        rw [Nat.add_zero] at h
        exact Nat.noConfusion h
    | negSucc m =>
      cases b with
      | ofNat n =>
        change 0 + 0 = n + (m + 1) at h
        rw [Nat.add_zero] at h
        exact Nat.noConfusion h.symm
      | negSucc n =>
        change 0 + (n + 1) = 0 + (m + 1) at h
        rw [Nat.zero_add, Nat.zero_add] at h
        rw [Nat.succ.inj h]

theorem int_subNatNat_spec (m n : Nat) :
    intPos (Int.subNatNat m n) + n = m + intNeg (Int.subNatNat m n) := by
  unfold Int.subNatNat
  cases Nat.lt_or_ge m n with
  | inl hmn =>
    rcases nat_sub_eq_succ_of_lt hmn with ⟨k, hsub, hadd⟩
    rw [hsub]
    change 0 + n = m + (k + 1)
    rw [Nat.zero_add, hadd]
  | inr hnm =>
    have hsub : n - m = 0 := nat_sub_eq_zero_of_le hnm
    rw [hsub]
    change (m - n) + n = m + 0
    rw [Nat.add_zero, nat_sub_add_cancel hnm]

theorem int_negOfNat_pos (n : Nat) : intPos (Int.negOfNat n) = 0 := by
  cases n <;> rfl

theorem int_negOfNat_neg (n : Nat) : intNeg (Int.negOfNat n) = n := by
  cases n <;> rfl

theorem int_neg_pos (a : Int) : intPos (-a) = intNeg a := by
  cases a with
  | ofNat n => exact int_negOfNat_pos n
  | negSucc n => rfl

theorem int_neg_neg (a : Int) : intNeg (-a) = intPos a := by
  cases a with
  | ofNat n => exact int_negOfNat_neg n
  | negSucc n => rfl

theorem int_add_spec (a b : Int) :
    intPos (a + b) + (intNeg a + intNeg b) = (intPos a + intPos b) + intNeg (a + b) := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n =>
      change (m + n) + (0 + 0) = (m + n) + 0
      rw [Nat.add_zero]
    | negSucc n =>
      change intPos (Int.subNatNat m (n + 1)) + (0 + (n + 1)) =
        (m + 0) + intNeg (Int.subNatNat m (n + 1))
      rw [Nat.zero_add, Nat.add_zero]
      exact int_subNatNat_spec m (n + 1)
  | negSucc m =>
    cases b with
    | ofNat n =>
      change intPos (Int.subNatNat n (m + 1)) + ((m + 1) + 0) =
        (0 + n) + intNeg (Int.subNatNat n (m + 1))
      rw [Nat.add_zero, Nat.zero_add]
      exact int_subNatNat_spec n (m + 1)
    | negSucc n =>
      change 0 + ((m + 1) + (n + 1)) = (0 + 0) + ((m + n + 1) + 1)
      rw [Nat.zero_add, Nat.zero_add, Nat.add_assoc m 1 (n + 1),
          Nat.add_comm 1 (n + 1), ← Nat.add_assoc m (n + 1) 1,
          ← Nat.add_assoc m n 1]

theorem int_sub_spec (a b : Int) :
    intPos (a - b) + (intNeg a + intPos b) = (intPos a + intNeg b) + intNeg (a - b) := by
  change intPos (a + -b) + (intNeg a + intPos b) = (intPos a + intNeg b) + intNeg (a + -b)
  have h := int_add_spec a (-b)
  rw [int_neg_pos, int_neg_neg] at h
  exact h

theorem int_mul_spec (a b : Int) :
    intPos (a * b) + (intPos a * intNeg b + intNeg a * intPos b) =
    (intPos a * intPos b + intNeg a * intNeg b) + intNeg (a * b) := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n =>
      change (m * n) + (m * 0 + 0 * n) = (m * n + 0 * 0) + 0
      rw [Nat.mul_zero m, Nat.zero_mul n, Nat.zero_mul 0, Nat.add_zero]
    | negSucc n =>
      change intPos (Int.negOfNat (m * (n + 1))) + (m * (n + 1) + 0 * 0) =
        (m * 0 + 0 * (n + 1)) + intNeg (Int.negOfNat (m * (n + 1)))
      rw [int_negOfNat_pos, int_negOfNat_neg, Nat.mul_zero m, Nat.zero_mul (n + 1),
          Nat.zero_mul 0, Nat.zero_add, Nat.add_zero, Nat.zero_add]
  | negSucc m =>
    cases b with
    | ofNat n =>
      change intPos (Int.negOfNat ((m + 1) * n)) + (0 * 0 + (m + 1) * n) =
        (0 * n + (m + 1) * 0) + intNeg (Int.negOfNat ((m + 1) * n))
      rw [int_negOfNat_pos, int_negOfNat_neg, Nat.zero_mul 0, Nat.zero_mul n,
          Nat.mul_zero (m + 1), Nat.zero_add, Nat.zero_add]
    | negSucc n =>
      change (m + 1) * (n + 1) + (0 * (n + 1) + (m + 1) * 0) =
        (0 * 0 + (m + 1) * (n + 1)) + 0
      rw [Nat.zero_mul (n + 1), Nat.mul_zero (m + 1), Nat.zero_mul 0,
          Nat.add_zero 0, Nat.add_zero ((m + 1) * (n + 1)),
          Nat.zero_add ((m + 1) * (n + 1)), Nat.add_zero ((m + 1) * (n + 1))]

/-! ## Zero-axiom `Int` order characterization -/

theorem int_nonneg_iff (z : Int) : z.NonNeg ↔ intNeg z = 0 := by
  constructor
  · intro h; cases h with | mk n => rfl
  · intro h
    cases z with
    | ofNat n => exact Int.NonNeg.mk n
    | negSucc n => exact Nat.noConfusion h

theorem int_le_iff (a b : Int) : a ≤ b ↔ intPos a + intNeg b ≤ intPos b + intNeg a := by
  change (b - a).NonNeg ↔ intPos a + intNeg b ≤ intPos b + intNeg a
  have hspec := int_sub_spec b a
  constructor
  · intro hnn
    have hzero : intNeg (b - a) = 0 := (int_nonneg_iff (b - a)).mp hnn
    rw [hzero, Nat.add_zero] at hspec
    have hle : intPos a + intNeg b ≤ intPos (b - a) + (intNeg b + intPos a) := by
      rw [Nat.add_comm (intNeg b) (intPos a)]
      exact Nat.le_add_left (intPos a + intNeg b) (intPos (b - a))
    rw [hspec] at hle
    exact hle
  · intro hle
    apply (int_nonneg_iff (b - a)).mpr
    cases intPos_or_intNeg_zero (b - a) with
    | inl hp =>
      rw [hp, Nat.zero_add] at hspec
      have h1 : (intPos b + intNeg a) + intNeg (b - a) ≤ intPos b + intNeg a := by
        rw [← hspec, Nat.add_comm (intNeg b) (intPos a)]
        exact hle
      have h2 : intNeg (b - a) ≤ 0 := by
        have h1' : (intPos b + intNeg a) + intNeg (b - a) ≤ (intPos b + intNeg a) + 0 := by
          rw [Nat.add_zero]; exact h1
        exact nat_le_of_add_le_add_left h1'
      exact Nat.le_antisymm h2 (Nat.zero_le _)
    | inr hn => exact hn

theorem int_lt_iff (a b : Int) : a < b ↔ intPos a + intNeg b < intPos b + intNeg a := by
  change a + 1 ≤ b ↔ intPos a + intNeg b < intPos b + intNeg a
  have hspec : intPos (a + 1) + intNeg a = intPos a + 1 + intNeg (a + 1) := by
    have h := int_add_spec a (Int.ofNat 1)
    have hp1 : intPos (Int.ofNat 1) = 1 := rfl
    have hn1 : intNeg (Int.ofNat 1) = 0 := rfl
    rw [hp1, hn1, Nat.add_zero] at h
    exact h
  constructor
  · intro hle0
    have hle := (int_le_iff (a + 1) b).mp hle0
    have hadd : (intPos (a + 1) + intNeg b) + intNeg a ≤ (intPos b + intNeg (a + 1)) + intNeg a :=
      Nat.add_le_add_right hle (intNeg a)
    have hleft : (intPos (a + 1) + intNeg b) + intNeg a =
        (intPos (a + 1) + intNeg a) + intNeg b := by
      rw [Nat.add_assoc, Nat.add_comm (intNeg b) (intNeg a), ← Nat.add_assoc]
    have hright : (intPos b + intNeg (a + 1)) + intNeg a =
        (intPos b + intNeg a) + intNeg (a + 1) := by
      rw [Nat.add_assoc, Nat.add_comm (intNeg (a + 1)) (intNeg a), ← Nat.add_assoc]
    rw [hleft, hspec, hright] at hadd
    have hrearr : (intPos a + 1 + intNeg (a + 1)) + intNeg b =
        ((intPos a + intNeg b) + 1) + intNeg (a + 1) := by
      rw [Nat.add_assoc (intPos a) 1 (intNeg (a + 1)),
          Nat.add_comm 1 (intNeg (a + 1)),
          ← Nat.add_assoc (intPos a) (intNeg (a + 1)) 1,
          Nat.add_assoc (intPos a + intNeg (a + 1)) 1 (intNeg b),
          Nat.add_comm 1 (intNeg b),
          ← Nat.add_assoc (intPos a + intNeg (a + 1)) (intNeg b) 1,
          Nat.add_assoc (intPos a) (intNeg (a + 1)) (intNeg b),
          Nat.add_comm (intNeg (a + 1)) (intNeg b),
          ← Nat.add_assoc (intPos a) (intNeg b) (intNeg (a + 1)),
          Nat.add_assoc (intPos a + intNeg b) (intNeg (a + 1)) 1,
          Nat.add_comm (intNeg (a + 1)) 1,
          ← Nat.add_assoc (intPos a + intNeg b) 1 (intNeg (a + 1))]
    rw [hrearr] at hadd
    exact nat_le_of_add_le_add_right hadd
  · intro hlt
    apply (int_le_iff (a + 1) b).mpr
    have hsucc : (intPos a + intNeg b) + 1 ≤ intPos b + intNeg a := Nat.succ_le_of_lt hlt
    have hadd : ((intPos a + intNeg b) + 1) + intNeg (a + 1) ≤ (intPos b + intNeg a) + intNeg (a + 1) :=
      Nat.add_le_add_right hsucc (intNeg (a + 1))
    have hrearr : ((intPos a + intNeg b) + 1) + intNeg (a + 1) =
        (intPos a + 1 + intNeg (a + 1)) + intNeg b := by
      rw [Nat.add_assoc (intPos a) (intNeg b) 1,
          Nat.add_comm (intNeg b) 1,
          ← Nat.add_assoc (intPos a) 1 (intNeg b),
          Nat.add_assoc (intPos a + 1) (intNeg b) (intNeg (a + 1)),
          Nat.add_comm (intNeg b) (intNeg (a + 1)),
          ← Nat.add_assoc (intPos a + 1) (intNeg (a + 1)) (intNeg b)]
    rw [hrearr, ← hspec] at hadd
    have hleft : (intPos (a + 1) + intNeg a) + intNeg b =
        (intPos (a + 1) + intNeg b) + intNeg a := by
      rw [Nat.add_assoc, Nat.add_comm (intNeg a) (intNeg b), ← Nat.add_assoc]
    have hright : (intPos b + intNeg a) + intNeg (a + 1) =
        (intPos b + intNeg (a + 1)) + intNeg a := by
      rw [Nat.add_assoc, Nat.add_comm (intNeg a) (intNeg (a + 1)), ← Nat.add_assoc]
    rw [hleft, hright] at hadd
    exact nat_le_of_add_le_add_right hadd

/-! ## Compact ring / order proofs via `Nat` cancellation -/

private theorem nat_swap4 (a b c d : Nat) : (a + b) + (c + d) = (a + d) + (c + b) := by
  rw [Nat.add_assoc a b (c + d), Nat.add_left_comm b c d,
      Nat.add_comm b d, ← Nat.add_left_comm d c b, ← Nat.add_assoc a d (c + b)]

private theorem nat_swap2 (a b c : Nat) : a + b + c = a + c + b := by
  rw [Nat.add_assoc a b c, Nat.add_comm b c, ← Nat.add_assoc a c b]

private theorem nat_pair_swap (a b c d : Nat) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [Nat.add_assoc a b (c + d), Nat.add_left_comm b c d, ← Nat.add_assoc a c (b + d)]

/-- Universal `Nat` cancellation helper for signed decompositions:
    from `pu + X = Y + nu` and `pv + X = Y + nv`, conclude `pu + nv = pv + nu`. -/
private theorem cancel_int_spec {pu nu pv nv X Y : Nat}
    (hu : pu + X = Y + nu) (hv : pv + X = Y + nv) : pu + nv = pv + nu := by
  have hsum : (pu + X) + (Y + nv) = (Y + nu) + (pv + X) := by rw [hu, hv]
  have hl : (pu + X) + (Y + nv) = (Y + X) + (pu + nv) := by
    rw [nat_swap4 pu X Y nv, Nat.add_comm (pu + nv) (Y + X)]
  have hr : (Y + nu) + (pv + X) = (Y + X) + (pv + nu) :=
    nat_swap4 Y nu pv X
  rw [hl, hr] at hsum
  exact nat_eq_of_add_eq_add_left hsum

private theorem int_add_pos_neg_eq (a b : Int) :
    ∃ k : Nat, intPos (a + b) + k = intPos a + intPos b ∧
             intNeg (a + b) + k = intNeg a + intNeg b := by
  have h := int_add_spec a b
  cases intPos_or_intNeg_zero (a + b) with
  | inl hp =>
    rw [hp, Nat.zero_add] at h
    refine ⟨intPos a + intPos b, ?_, ?_⟩
    · rw [hp, Nat.zero_add]
    · rw [Nat.add_comm (intNeg (a + b)) (intPos a + intPos b)]
      exact h.symm
  | inr hn =>
    rw [hn, Nat.add_zero] at h
    refine ⟨intNeg a + intNeg b, h, ?_⟩
    rw [hn, Nat.zero_add]

theorem int_add_comm (a b : Int) : a + b = b + a := by
  apply (int_eq_iff _ _).mpr
  have h1 := int_add_spec a b
  have h2 := int_add_spec b a
  rw [Nat.add_comm (intNeg b) (intNeg a), Nat.add_comm (intPos b) (intPos a)] at h2
  exact cancel_int_spec h1 h2

theorem int_add_assoc (a b c : Int) : (a + b) + c = a + (b + c) := by
  apply (int_eq_iff _ _).mpr
  rcases int_add_pos_neg_eq a b with ⟨k1, hp1, hn1⟩
  rcases int_add_pos_neg_eq (a + b) c with ⟨k2, hp2, hn2⟩
  rcases int_add_pos_neg_eq b c with ⟨k3, hp3, hn3⟩
  rcases int_add_pos_neg_eq a (b + c) with ⟨k4, hp4, hn4⟩
  have hL1 : intPos ((a + b) + c) + (k1 + k2) = intPos a + intPos b + intPos c := by
    rw [Nat.add_comm k1 k2, ← Nat.add_assoc, hp2,
        nat_swap2 (intPos (a + b)) (intPos c) k1, hp1]
  have hL2 : intNeg ((a + b) + c) + (k1 + k2) = intNeg a + intNeg b + intNeg c := by
    rw [Nat.add_comm k1 k2, ← Nat.add_assoc, hn2,
        nat_swap2 (intNeg (a + b)) (intNeg c) k1, hn1]
  have hR1 : intPos (a + (b + c)) + (k3 + k4) = intPos a + intPos b + intPos c := by
    rw [Nat.add_comm k3 k4, ← Nat.add_assoc, hp4, Nat.add_assoc (intPos a), hp3, ← Nat.add_assoc]
  have hR2 : intNeg (a + (b + c)) + (k3 + k4) = intNeg a + intNeg b + intNeg c := by
    rw [Nat.add_comm k3 k4, ← Nat.add_assoc, hn4, Nat.add_assoc (intNeg a), hn3, ← Nat.add_assoc]
  have hsum :
      (intPos ((a + b) + c) + (k1 + k2)) + (intNeg (a + (b + c)) + (k3 + k4)) =
      (intPos (a + (b + c)) + (k3 + k4)) + (intNeg ((a + b) + c) + (k1 + k2)) := by
    rw [hL1, hR1, hL2, hR2]
  have hL_p : (intPos ((a + b) + c) + (k1 + k2)) + (intNeg (a + (b + c)) + (k3 + k4)) =
      ((k1 + k2) + (k3 + k4)) + (intPos ((a + b) + c) + intNeg (a + (b + c))) := by
    rw [nat_pair_swap (intPos ((a + b) + c)) (k1 + k2) (intNeg (a + (b + c))) (k3 + k4),
        Nat.add_comm (intPos ((a + b) + c) + intNeg (a + (b + c))) ((k1 + k2) + (k3 + k4))]
  have hR_p : (intPos (a + (b + c)) + (k3 + k4)) + (intNeg ((a + b) + c) + (k1 + k2)) =
      ((k1 + k2) + (k3 + k4)) + (intPos (a + (b + c)) + intNeg ((a + b) + c)) := by
    rw [nat_pair_swap (intPos (a + (b + c))) (k3 + k4) (intNeg ((a + b) + c)) (k1 + k2),
        Nat.add_comm (intPos (a + (b + c)) + intNeg ((a + b) + c)) ((k3 + k4) + (k1 + k2)),
        Nat.add_comm (k3 + k4) (k1 + k2)]
  rw [hL_p, hR_p] at hsum
  exact nat_eq_of_add_eq_add_left hsum

theorem int_add_left_comm (a b c : Int) : a + (b + c) = b + (a + c) := by
  rw [← int_add_assoc, int_add_comm a b, int_add_assoc]

theorem int_ofNat_add (m n : Nat) : Int.ofNat m + Int.ofNat n = Int.ofNat (m + n) := rfl

theorem int_zero_add (a : Int) : (0 : Int) + a = a := by
  apply (int_eq_iff _ _).mpr
  have h := int_add_spec 0 a
  have hp0 : intPos 0 = 0 := rfl
  have hn0 : intNeg 0 = 0 := rfl
  rw [hp0, hn0, Nat.zero_add, Nat.zero_add] at h
  exact h

theorem int_add_zero (a : Int) : a + (0 : Int) = a := by
  rw [int_add_comm, int_zero_add]

theorem int_sub_self (a : Int) : a - a = 0 := by
  apply (int_eq_iff _ _).mpr
  have h := int_sub_spec a a
  have hp0 : intPos 0 = 0 := rfl
  have hn0 : intNeg 0 = 0 := rfl
  rw [hp0, hn0, Nat.add_zero, Nat.zero_add]
  rw [Nat.add_comm (intNeg a) (intPos a),
      Nat.add_comm (intPos a + intNeg a) (intNeg (a - a))] at h
  exact nat_eq_of_add_eq_add_right h

theorem int_add_sub_cancel (a b : Int) : (a + b) - b = a := by
  change (a + b) + -b = a
  rw [int_add_assoc]
  have hbb : b + -b = 0 := int_sub_self b
  rw [hbb, int_add_zero]

theorem int_sub_add_cancel (a b : Int) : (a - b) + b = a := by
  change (a + -b) + b = a
  rw [int_add_assoc, int_add_comm (-b) b]
  have hbb : b + -b = 0 := int_sub_self b
  rw [hbb, int_add_zero]

theorem int_sub_add_sub (a b c : Int) : (a - b) + (b - c) = a - c := by
  change (a + -b) + (b + -c) = a + -c
  rw [int_add_assoc, ← int_add_assoc (-b) b (-c), int_add_comm (-b) b]
  have hbb : b + -b = 0 := int_sub_self b
  rw [hbb, int_zero_add]

theorem int_neg_add (a b : Int) : -(a + b) = -a + -b := by
  apply (int_eq_iff _ _).mpr
  rw [int_neg_pos, int_neg_neg]
  have h1 := int_add_spec (-a) (-b)
  rw [int_neg_pos, int_neg_neg, int_neg_pos, int_neg_neg] at h1
  have h2 := int_add_spec a b
  have h2' : intNeg (a + b) + (intPos a + intPos b) = (intNeg a + intNeg b) + intPos (a + b) := by
    rw [Nat.add_comm (intNeg (a + b)), ← h2, Nat.add_comm (intPos (a + b))]
  exact cancel_int_spec h2' h1

theorem int_mul_comm (a b : Int) : a * b = b * a := by
  apply (int_eq_iff _ _).mpr
  have h1 := int_mul_spec a b
  have h2 := int_mul_spec b a
  rw [Nat.mul_comm (intPos b) (intNeg a), Nat.mul_comm (intNeg b) (intPos a),
      Nat.add_comm (intNeg a * intPos b) (intPos a * intNeg b),
      Nat.mul_comm (intPos b) (intPos a), Nat.mul_comm (intNeg b) (intNeg a)] at h2
  exact cancel_int_spec h1 h2

theorem int_neg_mul (a b : Int) : -(a * b) = (-a) * b := by
  apply (int_eq_iff _ _).mpr
  rw [int_neg_pos, int_neg_neg]
  have h1 := int_mul_spec a b
  have h2 := int_mul_spec (-a) b
  rw [int_neg_pos, int_neg_neg, Nat.add_comm (intNeg a * intNeg b) (intPos a * intPos b),
      Nat.add_comm (intNeg a * intPos b) (intPos a * intNeg b)] at h2
  have h1' : intNeg (a * b) + (intPos a * intPos b + intNeg a * intNeg b) =
      (intPos a * intNeg b + intNeg a * intPos b) + intPos (a * b) := by
    rw [Nat.add_comm (intNeg (a * b)), ← h1, Nat.add_comm (intPos (a * b))]
  exact cancel_int_spec h1' h2

theorem int_mul_neg (a b : Int) : -(a * b) = a * (-b) := by
  rw [int_mul_comm a b, int_neg_mul b a, int_mul_comm (-b) a]

theorem int_neg_neg_id (a : Int) : -(-a) = a := by
  apply (int_eq_iff _ _).mpr
  rw [int_neg_pos, int_neg_neg, int_neg_neg, int_neg_pos]

private theorem int_mul_add_one (a x : Int) : a * (x + Int.ofNat 1) = a * x + a := by
  apply (int_eq_iff _ _).mpr
  cases a with
  | ofNat m =>
    cases x with
    | ofNat k =>
      have hk : Int.ofNat k + Int.ofNat 1 = Int.ofNat (k + 1) := rfl
      rw [hk]
      change m * (k + 1) + 0 = (m * k + m) + 0
      rw [Nat.mul_add, Nat.mul_one]
    | negSucc k =>
      have hx_eq : Int.negSucc k + Int.ofNat 1 = Int.negOfNat k := by cases k <;> rfl
      rw [hx_eq]
      cases k with
      | zero =>
        have hz : Int.negOfNat 0 = Int.ofNat 0 := rfl
        rw [hz]
        have hm0 : Int.ofNat m * Int.ofNat 0 = Int.ofNat 0 := by
          change Int.ofNat (m * 0) = Int.ofNat 0; rw [Nat.mul_zero]
        have hms : Int.ofNat m * Int.negSucc 0 = Int.negOfNat m := by
          change Int.negOfNat (m * 1) = Int.negOfNat m; rw [Nat.mul_one]
        rw [hm0, hms]
        have hadd0 := int_add_spec (Int.negOfNat m) (Int.ofNat m)
        rw [int_negOfNat_pos, int_negOfNat_neg] at hadd0
        have h0p : intPos (Int.ofNat m) = m := rfl
        have h0n : intNeg (Int.ofNat m) = 0 := rfl
        rw [h0p, h0n, Nat.add_zero, Nat.zero_add] at hadd0
        change 0 + intNeg (Int.negOfNat m + Int.ofNat m) =
          intPos (Int.negOfNat m + Int.ofNat m) + 0
        rw [Nat.zero_add, Nat.add_zero]
        have hadd0' : intNeg (Int.negOfNat m + Int.ofNat m) + m =
            intPos (Int.negOfNat m + Int.ofNat m) + m := by
          rw [Nat.add_comm (intNeg (Int.negOfNat m + Int.ofNat m)) m]
          exact hadd0.symm
        exact nat_eq_of_add_eq_add_right hadd0'
      | succ k' =>
        have hs1 : Int.negOfNat (k' + 1) = Int.negSucc k' := rfl
        rw [hs1]
        have h1 : Int.ofNat m * Int.negSucc k' = Int.negOfNat (m * (k' + 1)) := rfl
        have h2 : Int.ofNat m * Int.negSucc (k' + 1) = Int.negOfNat (m * (k' + 2)) := rfl
        rw [h1, h2]
        have hadd2 := int_add_spec (Int.negOfNat (m * (k' + 2))) (Int.ofNat m)
        rw [int_negOfNat_pos, int_negOfNat_neg] at hadd2
        have h0p : intPos (Int.ofNat m) = m := rfl
        have h0n : intNeg (Int.ofNat m) = 0 := rfl
        rw [h0p, h0n, Nat.zero_add m, Nat.add_zero (m * (k' + 2))] at hadd2
        have hm_eq : m * (k' + 2) = m * (k' + 1) + m := by
          rw [Nat.mul_add m (k' + 1) 1, Nat.mul_one]
        rw [hm_eq] at hadd2
        rw [int_negOfNat_pos, int_negOfNat_neg, Nat.zero_add, hm_eq]
        have hadd3 : (intPos (Int.negOfNat (m * (k' + 1) + m) + Int.ofNat m) + m * (k' + 1)) + m =
            intNeg (Int.negOfNat (m * (k' + 1) + m) + Int.ofNat m) + m := by
          rw [Nat.add_assoc, hadd2, Nat.add_comm]
        exact (nat_eq_of_add_eq_add_right hadd3).symm
  | negSucc m =>
    cases x with
    | ofNat k =>
      have hk : Int.ofNat k + Int.ofNat 1 = Int.ofNat (k + 1) := rfl
      rw [hk]
      have h1 : Int.negSucc m * Int.ofNat (k + 1) = Int.negOfNat ((m + 1) * (k + 1)) := rfl
      have h2 : Int.negSucc m * Int.ofNat k = Int.negOfNat ((m + 1) * k) := rfl
      rw [h1, h2]
      have hadd := int_add_spec (Int.negOfNat ((m + 1) * k)) (Int.negSucc m)
      rw [int_negOfNat_pos, int_negOfNat_neg] at hadd
      have hp_m : intPos (Int.negSucc m) = 0 := rfl
      have hn_m : intNeg (Int.negSucc m) = m + 1 := rfl
      rw [hp_m, hn_m, Nat.add_zero, Nat.zero_add] at hadd
      rw [int_negOfNat_pos, int_negOfNat_neg, Nat.zero_add, Nat.mul_add, Nat.mul_one]
      exact hadd.symm
    | negSucc k =>
      have hx_eq : Int.negSucc k + Int.ofNat 1 = Int.negOfNat k := by cases k <;> rfl
      rw [hx_eq]
      cases k with
      | zero =>
        have hz : Int.negOfNat 0 = Int.ofNat 0 := rfl
        rw [hz]
        have hm0 : Int.negSucc m * Int.ofNat 0 = 0 := by
          change Int.negOfNat ((m + 1) * 0) = 0; rw [Nat.mul_zero]; rfl
        have hm1 : Int.negSucc m * Int.negSucc 0 = Int.ofNat (m + 1) := by
          change Int.ofNat ((m + 1) * 1) = Int.ofNat (m + 1); rw [Nat.mul_one]
        rw [hm0, hm1]
        have hadd := int_add_spec (Int.ofNat (m + 1)) (Int.negSucc m)
        have hp1 : intPos (Int.ofNat (m + 1)) = m + 1 := rfl
        have hn1 : intNeg (Int.ofNat (m + 1)) = 0 := rfl
        have hp2 : intPos (Int.negSucc m) = 0 := rfl
        have hn2 : intNeg (Int.negSucc m) = m + 1 := rfl
        rw [hp1, hn1, hp2, hn2, Nat.zero_add, Nat.add_zero] at hadd
        change 0 + intNeg (Int.ofNat (m + 1) + Int.negSucc m) =
          intPos (Int.ofNat (m + 1) + Int.negSucc m) + 0
        rw [Nat.zero_add, Nat.add_zero]
        have hadd' : intNeg (Int.ofNat (m + 1) + Int.negSucc m) + (m + 1) =
            intPos (Int.ofNat (m + 1) + Int.negSucc m) + (m + 1) := by
          rw [Nat.add_comm (intNeg (Int.ofNat (m + 1) + Int.negSucc m)) (m + 1)]
          exact hadd.symm
        exact nat_eq_of_add_eq_add_right hadd'
      | succ k' =>
        have hs1 : Int.negOfNat (k' + 1) = Int.negSucc k' := rfl
        rw [hs1]
        have h1 : Int.negSucc m * Int.negSucc k' = Int.ofNat ((m + 1) * (k' + 1)) := rfl
        have h2 : Int.negSucc m * Int.negSucc (k' + 1) = Int.ofNat ((m + 1) * (k' + 2)) := rfl
        rw [h1, h2]
        have hadd := int_add_spec (Int.ofNat ((m + 1) * (k' + 2))) (Int.negSucc m)
        have hp1 : intPos (Int.ofNat ((m + 1) * (k' + 2))) = (m + 1) * (k' + 2) := rfl
        have hn1 : intNeg (Int.ofNat ((m + 1) * (k' + 2))) = 0 := rfl
        have hp2 : intPos (Int.negSucc m) = 0 := rfl
        have hn2 : intNeg (Int.negSucc m) = m + 1 := rfl
        rw [hp1, hn1, hp2, hn2, Nat.zero_add, Nat.add_zero] at hadd
        have hm_eq : (m + 1) * (k' + 2) = (m + 1) * (k' + 1) + (m + 1) := by
          rw [Nat.mul_add (m + 1) (k' + 1) 1, Nat.mul_one]
        rw [hm_eq] at hadd
        change (m + 1) * (k' + 1) + intNeg (Int.ofNat ((m + 1) * (k' + 2)) + Int.negSucc m) =
          intPos (Int.ofNat ((m + 1) * (k' + 2)) + Int.negSucc m) + 0
        rw [Nat.add_zero, hm_eq]
        have hadd2 : ((m + 1) * (k' + 1) + intNeg (Int.ofNat ((m + 1) * (k' + 1) + (m + 1)) + Int.negSucc m)) + (m + 1) =
            intPos (Int.ofNat ((m + 1) * (k' + 1) + (m + 1)) + Int.negSucc m) + (m + 1) := by
          rw [nat_swap2 ((m + 1) * (k' + 1)) (intNeg (Int.ofNat ((m + 1) * (k' + 1) + (m + 1)) + Int.negSucc m)) (m + 1)]
          exact hadd.symm
        exact nat_eq_of_add_eq_add_right hadd2

private theorem int_mul_ofNat_dist (a b : Int) (n : Nat) :
    a * (b + Int.ofNat n) = a * b + a * Int.ofNat n := by
  induction n with
  | zero =>
    have h0 : Int.ofNat 0 = 0 := rfl
    have ha0 : a * (0 : Int) = 0 := by
      apply (int_eq_iff _ _).mpr
      have hm := int_mul_spec a 0
      have hp0 : intPos 0 = 0 := rfl
      have hn0 : intNeg 0 = 0 := rfl
      rw [hp0, hn0, Nat.mul_zero, Nat.mul_zero, Nat.add_zero, Nat.add_zero, Nat.zero_add] at hm
      rw [hn0, hp0, Nat.add_zero, Nat.zero_add]
      exact hm
    rw [h0, int_add_zero, ha0, int_add_zero]
  | succ n ih =>
    have hs : Int.ofNat (n + 1) = Int.ofNat n + Int.ofNat 1 := rfl
    rw [hs, ← int_add_assoc, int_mul_add_one, ih, int_mul_add_one, int_add_assoc]

theorem int_mul_add (a b c : Int) : a * (b + c) = a * b + a * c := by
  cases c with
  | ofNat n => exact int_mul_ofNat_dist a b n
  | negSucc n =>
    have hc : Int.negSucc n = -(Int.ofNat (n + 1)) := rfl
    have hsum : (b + Int.negSucc n) + Int.ofNat (n + 1) = b := by
      rw [hc]
      exact int_sub_add_cancel b (Int.ofNat (n + 1))
    have hmul : a * ((b + Int.negSucc n) + Int.ofNat (n + 1)) = a * b := by
      rw [hsum]
    rw [int_mul_ofNat_dist] at hmul
    have h1 : a * (b + Int.negSucc n) =
        (a * (b + Int.negSucc n) + a * Int.ofNat (n + 1)) - a * Int.ofNat (n + 1) :=
      (int_add_sub_cancel _ _).symm
    rw [hmul] at h1
    rw [h1]
    change a * b + -(a * Int.ofNat (n + 1)) = a * b + a * Int.negSucc n
    rw [int_mul_neg]
    rfl

theorem int_add_mul (a b c : Int) : (a + b) * c = a * c + b * c := by
  rw [int_mul_comm (a + b) c, int_mul_add, int_mul_comm c a, int_mul_comm c b]

theorem int_mul_sub (a b c : Int) : a * (b - c) = a * b - a * c := by
  change a * (b + -c) = a * b + -(a * c)
  rw [int_mul_add, int_mul_neg]

/-! ## Order lemmas via `int_le_iff`, `int_lt_iff`, and `int_add_pos_neg_eq` -/

theorem int_le_refl (a : Int) : a ≤ a :=
  (int_le_iff a a).mpr (Nat.le_refl _)

theorem int_le_of_eq {a b : Int} (h : a = b) : a ≤ b := by
  rw [h]
  exact int_le_refl b

theorem int_le_trans {a b c : Int} (hab : a ≤ b) (hbc : b ≤ c) : a ≤ c := by
  have hab := (int_le_iff a b).mp hab
  have hbc := (int_le_iff b c).mp hbc
  apply (int_le_iff a c).mpr
  have hsum : (intPos a + intNeg b) + (intPos b + intNeg c) ≤
      (intPos b + intNeg a) + (intPos c + intNeg b) :=
    Nat.add_le_add hab hbc
  have hl : (intPos a + intNeg b) + (intPos b + intNeg c) =
      (intPos b + intNeg b) + (intPos a + intNeg c) := by
    rw [nat_swap4 (intPos a) (intNeg b) (intPos b) (intNeg c),
        Nat.add_comm (intPos a + intNeg c) (intPos b + intNeg b)]
  have hr : (intPos b + intNeg a) + (intPos c + intNeg b) =
      (intPos b + intNeg b) + (intPos c + intNeg a) := by
    rw [nat_swap4 (intPos b) (intNeg a) (intPos c) (intNeg b)]
  rw [hl, hr] at hsum
  exact nat_le_of_add_le_add_left hsum

theorem int_lt_irrefl (a : Int) : ¬ a < a :=
  fun h => Nat.lt_irrefl _ ((int_lt_iff a a).mp h)

theorem int_lt_trans {a b c : Int} (hab : a < b) (hbc : b < c) : a < c := by
  have hab := (int_lt_iff a b).mp hab
  have hbc := (int_lt_iff b c).mp hbc
  apply (int_lt_iff a c).mpr
  have hsum : (intPos a + intNeg b) + (intPos b + intNeg c) <
      (intPos b + intNeg a) + (intPos c + intNeg b) :=
    Nat.add_lt_add hab hbc
  have hl : (intPos a + intNeg b) + (intPos b + intNeg c) =
      (intPos b + intNeg b) + (intPos a + intNeg c) := by
    rw [nat_swap4 (intPos a) (intNeg b) (intPos b) (intNeg c),
        Nat.add_comm (intPos a + intNeg c) (intPos b + intNeg b)]
  have hr : (intPos b + intNeg a) + (intPos c + intNeg b) =
      (intPos b + intNeg b) + (intPos c + intNeg a) := by
    rw [nat_swap4 (intPos b) (intNeg a) (intPos c) (intNeg b)]
  rw [hl, hr] at hsum
  exact Nat.lt_of_add_lt_add_left hsum

theorem int_lt_of_le_of_lt {a b c : Int} (hab : a ≤ b) (hbc : b < c) : a < c := by
  have hab := (int_le_iff a b).mp hab
  have hbc := (int_lt_iff b c).mp hbc
  apply (int_lt_iff a c).mpr
  have hsum : (intPos a + intNeg b) + (intPos b + intNeg c) <
      (intPos b + intNeg a) + (intPos c + intNeg b) :=
    Nat.lt_of_le_of_lt (Nat.add_le_add_right hab (intPos b + intNeg c))
      (Nat.add_lt_add_left hbc (intPos b + intNeg a))
  have hl : (intPos a + intNeg b) + (intPos b + intNeg c) =
      (intPos b + intNeg b) + (intPos a + intNeg c) := by
    rw [nat_swap4 (intPos a) (intNeg b) (intPos b) (intNeg c),
        Nat.add_comm (intPos a + intNeg c) (intPos b + intNeg b)]
  have hr : (intPos b + intNeg a) + (intPos c + intNeg b) =
      (intPos b + intNeg b) + (intPos c + intNeg a) := by
    rw [nat_swap4 (intPos b) (intNeg a) (intPos c) (intNeg b)]
  rw [hl, hr] at hsum
  exact Nat.lt_of_add_lt_add_left hsum

theorem int_lt_of_lt_of_le {a b c : Int} (hab : a < b) (hbc : b ≤ c) : a < c := by
  have hab := (int_lt_iff a b).mp hab
  have hbc := (int_le_iff b c).mp hbc
  apply (int_lt_iff a c).mpr
  have hsum : (intPos a + intNeg b) + (intPos b + intNeg c) <
      (intPos b + intNeg a) + (intPos c + intNeg b) :=
    Nat.lt_of_lt_of_le (Nat.add_lt_add_right hab (intPos b + intNeg c))
      (Nat.add_le_add_left hbc (intPos b + intNeg a))
  have hl : (intPos a + intNeg b) + (intPos b + intNeg c) =
      (intPos b + intNeg b) + (intPos a + intNeg c) := by
    rw [nat_swap4 (intPos a) (intNeg b) (intPos b) (intNeg c),
        Nat.add_comm (intPos a + intNeg c) (intPos b + intNeg b)]
  have hr : (intPos b + intNeg a) + (intPos c + intNeg b) =
      (intPos b + intNeg b) + (intPos c + intNeg a) := by
    rw [nat_swap4 (intPos b) (intNeg a) (intPos c) (intNeg b)]
  rw [hl, hr] at hsum
  exact Nat.lt_of_add_lt_add_left hsum

theorem int_lt_or_ge (a b : Int) : a < b ∨ b ≤ a := by
  cases Nat.lt_or_ge (intPos a + intNeg b) (intPos b + intNeg a) with
  | inl h => exact Or.inl ((int_lt_iff a b).mpr h)
  | inr h => exact Or.inr ((int_le_iff b a).mpr h)

theorem int_add_le_add_right {a b : Int} (h : a ≤ b) (c : Int) : a + c ≤ b + c := by
  have h := (int_le_iff a b).mp h
  apply (int_le_iff (a + c) (b + c)).mpr
  rcases int_add_pos_neg_eq a c with ⟨ka, hpa, hna⟩
  rcases int_add_pos_neg_eq b c with ⟨kb, hpb, hnb⟩
  have h1 : (intPos a + intNeg b) + (intPos c + intNeg c) ≤
      (intPos b + intNeg a) + (intPos c + intNeg c) :=
    Nat.add_le_add_right h (intPos c + intNeg c)
  have hL : (intPos a + intNeg b) + (intPos c + intNeg c) =
      (intPos a + intPos c) + (intNeg b + intNeg c) :=
    nat_pair_swap (intPos a) (intNeg b) (intPos c) (intNeg c)
  have hR : (intPos b + intNeg a) + (intPos c + intNeg c) =
      (intPos b + intPos c) + (intNeg a + intNeg c) :=
    nat_pair_swap (intPos b) (intNeg a) (intPos c) (intNeg c)
  rw [hL, hR, ← hpa, ← hna, ← hpb, ← hnb] at h1
  have hL2 : (intPos (a + c) + ka) + (intNeg (b + c) + kb) =
      (ka + kb) + (intPos (a + c) + intNeg (b + c)) := by
    rw [nat_pair_swap (intPos (a + c)) ka (intNeg (b + c)) kb,
        Nat.add_comm (intPos (a + c) + intNeg (b + c)) (ka + kb)]
  have hR2 : (intPos (b + c) + kb) + (intNeg (a + c) + ka) =
      (ka + kb) + (intPos (b + c) + intNeg (a + c)) := by
    rw [nat_pair_swap (intPos (b + c)) kb (intNeg (a + c)) ka,
        Nat.add_comm (intPos (b + c) + intNeg (a + c)) (kb + ka),
        Nat.add_comm kb ka]
  rw [hL2, hR2] at h1
  exact nat_le_of_add_le_add_left h1

theorem int_add_le_add_left {a b : Int} (h : a ≤ b) (c : Int) : c + a ≤ c + b := by
  rw [int_add_comm c a, int_add_comm c b]
  exact int_add_le_add_right h c

theorem int_add_le_add {a b c d : Int} (hab : a ≤ b) (hcd : c ≤ d) : a + c ≤ b + d :=
  int_le_trans (int_add_le_add_right hab c) (int_add_le_add_left hcd b)

theorem int_add_lt_add_right {a b : Int} (h : a < b) (c : Int) : a + c < b + c := by
  change (a + c) + 1 ≤ b + c
  change a + 1 ≤ b at h
  rw [int_add_assoc, int_add_comm c 1, ← int_add_assoc]
  exact int_add_le_add_right h c

theorem int_add_lt_add_left {a b : Int} (h : a < b) (c : Int) : c + a < c + b := by
  rw [int_add_comm c a, int_add_comm c b]
  exact int_add_lt_add_right h c

theorem int_add_lt_add {a b c d : Int} (hab : a < b) (hcd : c < d) : a + c < b + d :=
  int_lt_trans (int_add_lt_add_right hab c) (int_add_lt_add_left hcd b)

theorem int_lt_of_add_lt_add_left {a b c : Int} (h : c + a < c + b) : a < b := by
  have h1 := int_add_lt_add_left h (-c)
  rw [← int_add_assoc (-c) c a, ← int_add_assoc (-c) c b,
      int_add_comm (-c) c] at h1
  have hcc : c + -c = 0 := int_sub_self c
  rw [hcc, int_zero_add, int_zero_add] at h1
  exact h1

theorem int_lt_of_add_lt_add_right {a b c : Int} (h : a + c < b + c) : a < b := by
  rw [int_add_comm a c, int_add_comm b c] at h
  exact int_lt_of_add_lt_add_left h

theorem int_le_of_add_le_add_left {a b c : Int} (h : c + a ≤ c + b) : a ≤ b := by
  have h1 := int_add_le_add_left h (-c)
  rw [← int_add_assoc (-c) c a, ← int_add_assoc (-c) c b,
      int_add_comm (-c) c] at h1
  have hcc : c + -c = 0 := int_sub_self c
  rw [hcc, int_zero_add, int_zero_add] at h1
  exact h1

theorem int_le_add_ofNat_right (a : Int) (n : Nat) : a ≤ a + Int.ofNat n := by
  apply (int_le_iff _ _).mpr
  have h := int_add_spec a (Int.ofNat n)
  have hp : intPos (Int.ofNat n) = n := rfl
  have hn : intNeg (Int.ofNat n) = 0 := rfl
  rw [hp, hn, Nat.add_zero] at h
  have hle : (intPos a + intNeg (a + Int.ofNat n)) + intNeg a ≤
      ((intPos a + intNeg (a + Int.ofNat n)) + n) + intNeg a :=
    Nat.add_le_add_right (Nat.le_add_right _ n) (intNeg a)
  have hrearr : (intPos a + intNeg (a + Int.ofNat n)) + n =
      (intPos a + n) + intNeg (a + Int.ofNat n) := by
    rw [nat_swap2 (intPos a) (intNeg (a + Int.ofNat n)) n]
  rw [hrearr, ← h] at hle
  exact nat_le_of_add_le_add_right hle

/-! ## `natAbs` lemmas -/

theorem int_natAbs_neg (a : Int) : (-a).natAbs = a.natAbs := by
  rw [int_natAbs_eq, int_natAbs_eq, int_neg_pos, int_neg_neg, Nat.add_comm]

theorem int_natAbs_le_iff (z : Int) (e : Nat) :
    z.natAbs ≤ e ↔ intPos z ≤ e ∧ intNeg z ≤ e := by
  rw [int_natAbs_eq]
  cases intPos_or_intNeg_zero z with
  | inl hp =>
    rw [hp, Nat.zero_add]
    constructor
    · intro h; exact ⟨Nat.zero_le e, h⟩
    · intro h; exact h.2
  | inr hn =>
    rw [hn, Nat.add_zero]
    constructor
    · intro h; exact ⟨h, Nat.zero_le e⟩
    · intro h; exact h.1

theorem int_le_of_natAbs_le (z : Int) {e : Nat} (h : z.natAbs ≤ e) :
    z ≤ Int.ofNat e ∧ -Int.ofNat e ≤ z := by
  have hpn := (int_natAbs_le_iff z e).mp h
  constructor
  · apply (int_le_iff _ _).mpr
    have hp : intPos (Int.ofNat e) = e := rfl
    have hn : intNeg (Int.ofNat e) = 0 := rfl
    rw [hp, hn, Nat.add_zero]
    exact Nat.le_trans hpn.1 (Nat.le_add_right e (intNeg z))
  · apply (int_le_iff _ _).mpr
    rw [int_neg_pos, int_neg_neg]
    have hp : intPos (Int.ofNat e) = e := rfl
    have hn : intNeg (Int.ofNat e) = 0 := rfl
    rw [hp, hn, Nat.zero_add]
    exact Nat.le_trans hpn.2 (Nat.le_add_left e (intPos z))

theorem int_natAbs_le_of_bounds {z : Int} {e : Nat}
    (h1 : z ≤ Int.ofNat e) (h2 : -Int.ofNat e ≤ z) : z.natAbs ≤ e := by
  have h1 := (int_le_iff z (Int.ofNat e)).mp h1
  have h2 := (int_le_iff (-Int.ofNat e) z).mp h2
  have hp : intPos (Int.ofNat e) = e := rfl
  have hn : intNeg (Int.ofNat e) = 0 := rfl
  rw [hp, hn, Nat.add_zero] at h1
  rw [int_neg_pos, int_neg_neg, hp, hn, Nat.zero_add] at h2
  rw [int_natAbs_eq]
  cases intPos_or_intNeg_zero z with
  | inl hpz =>
    rw [hpz, Nat.zero_add] at h2 ⊢
    exact h2
  | inr hnz =>
    rw [hnz, Nat.add_zero] at h1 ⊢
    exact h1

theorem int_natAbs_add_le (a b : Int) : (a + b).natAbs ≤ a.natAbs + b.natAbs := by
  rw [int_natAbs_eq, int_natAbs_eq, int_natAbs_eq]
  have h := int_add_spec a b
  cases intPos_or_intNeg_zero (a + b) with
  | inl hp =>
    rw [hp, Nat.zero_add] at h ⊢
    have hle : intNeg (a + b) ≤ (intPos a + intPos b) + intNeg (a + b) :=
      Nat.le_add_left _ (intPos a + intPos b)
    rw [← h] at hle
    have hle2 : intNeg (a + b) ≤ (intNeg a + intNeg b) + (intPos a + intPos b) :=
      Nat.le_trans hle (Nat.le_add_right (intNeg a + intNeg b) (intPos a + intPos b))
    have hr : (intNeg a + intNeg b) + (intPos a + intPos b) =
        (intPos a + intNeg a) + (intPos b + intNeg b) := by
      rw [Nat.add_comm (intNeg a + intNeg b) (intPos a + intPos b),
          nat_pair_swap (intPos a) (intPos b) (intNeg a) (intNeg b)]
    rw [hr] at hle2
    exact hle2
  | inr hn =>
    rw [hn, Nat.add_zero] at h ⊢
    have hle : intPos (a + b) ≤ intPos (a + b) + (intNeg a + intNeg b) :=
      Nat.le_add_right _ (intNeg a + intNeg b)
    rw [h] at hle
    have hle2 : intPos (a + b) ≤ (intPos a + intPos b) + (intNeg a + intNeg b) :=
      Nat.le_trans hle (Nat.le_add_right (intPos a + intPos b) (intNeg a + intNeg b))
    have hr : (intPos a + intPos b) + (intNeg a + intNeg b) =
        (intPos a + intNeg a) + (intPos b + intNeg b) :=
      nat_pair_swap (intPos a) (intPos b) (intNeg a) (intNeg b)
    rw [hr] at hle2
    exact hle2

theorem int_natAbs_mul (a b : Int) : (a * b).natAbs = a.natAbs * b.natAbs := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n => rfl
    | negSucc n =>
      change (Int.negOfNat (m * (n + 1))).natAbs = m * (n + 1)
      cases h : m * (n + 1) with
      | zero => rfl
      | succ k => rfl
  | negSucc m =>
    cases b with
    | ofNat n =>
      change (Int.negOfNat ((m + 1) * n)).natAbs = (m + 1) * n
      cases h : (m + 1) * n with
      | zero => rfl
      | succ k => rfl
    | negSucc n => rfl

end Ultrafine
