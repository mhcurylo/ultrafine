import Ultrafine.Guard.Dot

namespace Ultrafine

/-! ## Zero-Axiom Integer & Natural Helpers for Cauchy-Schwarz and Top-k -/

private theorem int_mul_zero' (a : Int) : a * 0 = 0 := by
  apply (int_eq_iff _ _).mpr
  have hm := int_mul_spec a 0
  have hp0 : intPos 0 = 0 := rfl
  have hn0 : intNeg 0 = 0 := rfl
  rw [hp0, hn0, Nat.mul_zero, Nat.mul_zero, Nat.add_zero, Nat.add_zero, Nat.zero_add] at hm
  rw [hn0, hp0, Nat.add_zero, Nat.zero_add]
  exact hm

private theorem int_mul_one' (a : Int) : a * 1 = a := by
  apply (int_eq_iff _ _).mpr
  have hm := int_mul_spec a 1
  have hp1 : intPos 1 = 1 := rfl
  have hn1 : intNeg 1 = 0 := rfl
  rw [hp1, hn1, Nat.mul_zero, Nat.mul_one, Nat.zero_add, Nat.mul_zero, Nat.add_zero, Nat.mul_one] at hm
  exact hm

private theorem int_mul_assoc_ofNat' (a b : Int) (n : Nat) :
    (a * b) * Int.ofNat n = a * (b * Int.ofNat n) := by
  induction n with
  | zero =>
    change (a * b) * 0 = a * (b * 0)
    rw [int_mul_zero', int_mul_zero', int_mul_zero']
  | succ n ih =>
    have hs : Int.ofNat (n + 1) = Int.ofNat n + 1 := rfl
    rw [hs, int_mul_add (a * b), int_mul_add b, int_mul_add a, ih, int_mul_one', int_mul_one']

private theorem int_mul_assoc' (a b c : Int) : (a * b) * c = a * (b * c) := by
  cases c with
  | ofNat n => exact int_mul_assoc_ofNat' a b n
  | negSucc n =>
    have hc : Int.negSucc n = -(Int.ofNat (n + 1)) := rfl
    rw [hc, ← int_mul_neg (a * b), ← int_mul_neg b, ← int_mul_neg a, int_mul_assoc_ofNat']

private theorem int_mul_left_comm' (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← int_mul_assoc', int_mul_comm a b, int_mul_assoc']

private theorem int_mul_self_eq_ofNat (x : Int) :
    x * x = Int.ofNat (x.natAbs * x.natAbs) := by
  cases x with
  | ofNat _ => rfl
  | negSucc _ => rfl

private theorem int_sq_nonneg (x : Int) : (0 : Int) ≤ x * x := by
  rw [int_mul_self_eq_ofNat]
  apply (int_le_iff _ _).mpr
  have hp0 : intPos 0 = 0 := rfl
  have hn0 : intNeg 0 = 0 := rfl
  have hpn : intPos (Int.ofNat (x.natAbs * x.natAbs)) = x.natAbs * x.natAbs := rfl
  have hnn : intNeg (Int.ofNat (x.natAbs * x.natAbs)) = 0 := rfl
  rw [hp0, hn0, hpn, hnn, Nat.add_zero]
  exact Nat.zero_le _

private theorem int_ofNat_le_ofNat {m n : Nat} (h : Int.ofNat m ≤ Int.ofNat n) : m ≤ n := by
  have h1 := (int_le_iff (Int.ofNat m) (Int.ofNat n)).mp h
  have hpm : intPos (Int.ofNat m) = m := rfl
  have hnm : intNeg (Int.ofNat m) = 0 := rfl
  have hpn : intPos (Int.ofNat n) = n := rfl
  have hnn : intNeg (Int.ofNat n) = 0 := rfl
  rw [hpm, hnm, hpn, hnn, Nat.add_zero, Nat.add_zero] at h1
  exact h1

private theorem int_ofNat_mul (m n : Nat) : Int.ofNat m * Int.ofNat n = Int.ofNat (m * n) := rfl

theorem nat_le_of_sq_le_sq {a b : Nat} (h : a * a ≤ b * b) : a ≤ b := by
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

private theorem int_sub_mul_sub (x y : Int) :
    (x - y) * (x - y) + (x * y + x * y) = x * x + y * y := by
  have h1 : (x - y) * (x - y) = (x * x + y * y) - (x * y + x * y) := by
    change (x + -y) * (x + -y) = (x * x + y * y) + -(x * y + x * y)
    rw [int_add_mul x (-y) (x + -y),
        int_mul_add x x (-y),
        int_mul_add (-y) x (-y),
        ← int_mul_neg x y,
        ← int_neg_mul y x,
        int_mul_comm y x,
        ← int_neg_mul y (-y),
        ← int_mul_neg y y,
        int_neg_neg_id (y * y),
        int_neg_add (x * y) (x * y)]
    rw [int_add_assoc (x * x) (-(x * y)) (-(x * y) + y * y),
        ← int_add_assoc (-(x * y)) (-(x * y)) (y * y),
        int_add_comm (-(x * y) + -(x * y)) (y * y),
        ← int_add_assoc (x * x) (y * y) (-(x * y) + -(x * y))]
  rw [h1]
  exact int_sub_add_cancel (x * x + y * y) (x * y + x * y)

/-! ## Self-Contained Length-Equality Predicate & Vector Operations -/

/-- Zero-axiom equal-length relation on two lists. -/
inductive SameLen {α β : Type} : List α → List β → Prop
  | nil : SameLen [] []
  | cons {a : α} {b : β} {as : List α} {bs : List β} :
      SameLen as bs → SameLen (a :: as) (b :: bs)

/-- Coordinatewise difference of two integer vectors. -/
def vecSub : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x - y) :: vecSub xs ys

/-- Squared Euclidean norm over `Int`. -/
def normSqInt : List Int → Int
  | [] => 0
  | x :: xs => x * x + normSqInt xs

/-- Squared Euclidean norm over `Nat`. -/
def normSqNat : List Int → Nat
  | [] => 0
  | x :: xs => x.natAbs * x.natAbs + normSqNat xs

theorem normSqInt_eq_ofNat (xs : List Int) : normSqInt xs = Int.ofNat (normSqNat xs) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change x * x + normSqInt xs = Int.ofNat (x.natAbs * x.natAbs + normSqNat xs)
    rw [int_mul_self_eq_ofNat, ih]
    rfl

theorem SameLen.vecSub_left {as bs cs : List Int}
    (hab : SameLen as bs) (hbc : SameLen bs cs) :
    SameLen as (vecSub bs cs) := by
  induction hab generalizing cs with
  | nil =>
    cases hbc with
    | nil => exact SameLen.nil
  | cons _ ih =>
    cases hbc with
    | cons hbc' => exact SameLen.cons (ih hbc')

theorem exactDot_sub {q d dHat : List Int}
    (hqd : SameLen q d) (hdd : SameLen d dHat) :
    exactDot q (vecSub d dHat) = exactDot q d - exactDot q dHat := by
  induction hqd generalizing dHat with
  | nil =>
    cases hdd with
    | nil => rfl
  | @cons q0 d0 qs ds _ ih =>
    cases hdd with
    | @cons _ h0 _ hs hdd' =>
      change q0 * (d0 - h0) + exactDot qs (vecSub ds hs) =
        (q0 * d0 + exactDot qs ds) - (q0 * h0 + exactDot qs hs)
      rw [ih hdd', int_mul_sub q0 d0 h0]
      change (q0 * d0 + -(q0 * h0)) + (exactDot qs ds + -exactDot qs hs) =
        (q0 * d0 + exactDot qs ds) + -(q0 * h0 + exactDot qs hs)
      rw [int_neg_add (q0 * h0) (exactDot qs hs),
          int_add_assoc (q0 * d0) (-(q0 * h0)) (exactDot qs ds + -exactDot qs hs),
          int_add_left_comm (-(q0 * h0)) (exactDot qs ds) (-exactDot qs hs),
          ← int_add_assoc (q0 * d0) (exactDot qs ds) (-(q0 * h0) + -exactDot qs hs)]

/-! ## Integer Cauchy-Schwarz via Lagrange's Identity (Zero Axioms) -/

/-- Lagrange cross-term sum `∑ (a * r_i - b * q_i)^2`. -/
def crossSq (a b : Int) : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | q :: qs, r :: rs => (a * r - b * q) * (a * r - b * q) + crossSq a b qs rs

private theorem crossSq_nonneg (a b : Int) (qs rs : List Int) :
    (0 : Int) ≤ crossSq a b qs rs := by
  induction qs generalizing rs with
  | nil => exact int_le_refl 0
  | cons q0 qs ih =>
    cases rs with
    | nil => exact int_le_refl 0
    | cons r0 rs =>
      change (0 : Int) ≤ (a * r0 - b * q0) * (a * r0 - b * q0) + crossSq a b qs rs
      have h0 : (0 : Int) = 0 + 0 := rfl
      rw [h0]
      exact int_add_le_add (int_sq_nonneg (a * r0 - b * q0)) (ih rs)

theorem crossSq_expand (a b : Int) {qs rs : List Int} (h : SameLen qs rs) :
    crossSq a b qs rs + (a * b + a * b) * exactDot qs rs =
    a * a * normSqInt rs + b * b * normSqInt qs := by
  induction h with
  | nil =>
    change 0 + (a * b + a * b) * 0 = a * a * 0 + b * b * 0
    rw [int_mul_zero', int_mul_zero', int_mul_zero', int_add_zero]
  | @cons q0 r0 qs rs _ ih =>
    change ((a * r0 - b * q0) * (a * r0 - b * q0) + crossSq a b qs rs) +
        (a * b + a * b) * (q0 * r0 + exactDot qs rs) =
      a * a * (r0 * r0 + normSqInt rs) + b * b * (q0 * q0 + normSqInt qs)
    have hhead :
        (a * r0 - b * q0) * (a * r0 - b * q0) + (a * b + a * b) * (q0 * r0) =
        a * a * (r0 * r0) + b * b * (q0 * q0) := by
      have hprod : (a * r0) * (b * q0) = (a * b) * (q0 * r0) := by
        rw [int_mul_assoc' a r0 (b * q0), int_mul_left_comm' r0 b q0,
            int_mul_comm r0 q0, ← int_mul_assoc' a b (q0 * r0)]
      have htwo : (a * b + a * b) * (q0 * r0) = (a * r0) * (b * q0) + (a * r0) * (b * q0) := by
        rw [int_add_mul (a * b) (a * b) (q0 * r0), hprod]
      have hsq1 : (a * r0) * (a * r0) = a * a * (r0 * r0) := by
        rw [int_mul_assoc' a r0 (a * r0), int_mul_left_comm' r0 a r0, ← int_mul_assoc' a a (r0 * r0)]
      have hsq2 : (b * q0) * (b * q0) = b * b * (q0 * q0) := by
        rw [int_mul_assoc' b q0 (b * q0), int_mul_left_comm' q0 b q0, ← int_mul_assoc' b b (q0 * q0)]
      rw [htwo, int_sub_mul_sub (a * r0) (b * q0), hsq1, hsq2]
    rw [int_mul_add (a * b + a * b) (q0 * r0) (exactDot qs rs),
        int_mul_add (a * a) (r0 * r0) (normSqInt rs),
        int_mul_add (b * b) (q0 * q0) (normSqInt qs)]
    have hrearrL :
        ((a * r0 - b * q0) * (a * r0 - b * q0) + crossSq a b qs rs) +
          ((a * b + a * b) * (q0 * r0) + (a * b + a * b) * exactDot qs rs) =
        ((a * r0 - b * q0) * (a * r0 - b * q0) + (a * b + a * b) * (q0 * r0)) +
          (crossSq a b qs rs + (a * b + a * b) * exactDot qs rs) := by
      rw [int_add_assoc ((a * r0 - b * q0) * (a * r0 - b * q0)) (crossSq a b qs rs),
          int_add_left_comm (crossSq a b qs rs) ((a * b + a * b) * (q0 * r0)),
          ← int_add_assoc ((a * r0 - b * q0) * (a * r0 - b * q0))]
    have hrearrR :
        (a * a * (r0 * r0) + a * a * normSqInt rs) + (b * b * (q0 * q0) + b * b * normSqInt qs) =
        (a * a * (r0 * r0) + b * b * (q0 * q0)) + (a * a * normSqInt rs + b * b * normSqInt qs) := by
      rw [int_add_assoc (a * a * (r0 * r0)) (a * a * normSqInt rs),
          int_add_left_comm (a * a * normSqInt rs) (b * b * (q0 * q0)),
          ← int_add_assoc (a * a * (r0 * r0))]
    rw [hrearrL, hhead, ih, hrearrR]

/-- Integer Cauchy-Schwarz inequality over equal-length lists:
    `(q · r)^2 ≤ ||q||_2^2 * ||r||_2^2`. -/
theorem cauchy_schwarz_int {q r : List Int} (h : SameLen q r) :
    exactDot q r * exactDot q r ≤ normSqInt q * normSqInt r := by
  induction h with
  | nil => exact int_le_refl 0
  | @cons a b qs rs hrest ih =>
    change (a * b + exactDot qs rs) * (a * b + exactDot qs rs) ≤
      (a * a + normSqInt qs) * (b * b + normSqInt rs)
    let D := exactDot qs rs
    let Q := normSqInt qs
    let R := normSqInt rs
    have hcross : (a * b + a * b) * D ≤ a * a * R + b * b * Q := by
      have h0 := int_add_le_add_right (crossSq_nonneg a b qs rs) ((a * b + a * b) * D)
      rw [int_zero_add, crossSq_expand a b hrest] at h0
      exact h0
    have hL : (a * b + D) * (a * b + D) = (a * b) * (a * b) + ((a * b + a * b) * D + D * D) := by
      rw [int_add_mul (a * b) D (a * b + D),
          int_mul_add (a * b) (a * b) D,
          int_mul_add D (a * b) D,
          int_mul_comm D (a * b),
          int_add_assoc ((a * b) * (a * b)) ((a * b) * D) ((a * b) * D + D * D),
          ← int_add_assoc ((a * b) * D) ((a * b) * D) (D * D),
          ← int_add_mul (a * b) (a * b) D]
    have hR : (a * a + Q) * (b * b + R) = (a * b) * (a * b) + ((a * a * R + b * b * Q) + Q * R) := by
      have hab2 : (a * a) * (b * b) = (a * b) * (a * b) := by
        rw [int_mul_assoc' a a (b * b), int_mul_left_comm' a b b, ← int_mul_assoc' a b (a * b)]
      rw [int_add_mul (a * a) Q (b * b + R),
          int_mul_add (a * a) (b * b) R,
          int_mul_add Q (b * b) R,
          int_mul_comm Q (b * b),
          hab2,
          int_add_assoc ((a * b) * (a * b)) (a * a * R) (b * b * Q + Q * R),
          ← int_add_assoc (a * a * R) (b * b * Q) (Q * R)]
    rw [hL, hR]
    exact int_add_le_add_left (int_add_le_add hcross ih) ((a * b) * (a * b))

/-- Natural-number form of integer Cauchy-Schwarz: `|q · r|^2 ≤ normSqNat q * normSqNat r`. -/
theorem cauchy_schwarz_nat {q r : List Int} (h : SameLen q r) :
    (exactDot q r).natAbs * (exactDot q r).natAbs ≤ normSqNat q * normSqNat r := by
  have hi := cauchy_schwarz_int h
  rw [int_mul_self_eq_ofNat, normSqInt_eq_ofNat, normSqInt_eq_ofNat, int_ofNat_mul] at hi
  exact int_ofNat_le_ofNat hi

/-- Soundness of the integer `L2` Cauchy-Schwarz residual error bound:
    whenever `qBound^2 ≥ ||q||_2^2` and `rBound^2 ≥ ||dTrue - dHat||_2^2`,
    the tracked value `⟨exactDot q dHat, qBound * rBound⟩` contains `exactDot q dTrue`. -/
theorem trackedDotL2_sound (q dTrue dHat : List Int) (qBound rBound : Nat)
    (hqd : SameLen q dTrue) (hdd : SameLen dTrue dHat)
    (hqb : normSqNat q ≤ qBound * qBound)
    (hrb : normSqNat (vecSub dTrue dHat) ≤ rBound * rBound) :
    (TrackedVal.mk (exactDot q dHat) (qBound * rBound)).contains (exactDot q dTrue) := by
  apply (TrackedVal.contains_iff_natAbs _ _).mpr
  change (exactDot q dTrue - exactDot q dHat).natAbs ≤ qBound * rBound
  rw [← exactDot_sub hqd hdd]
  apply nat_le_of_sq_le_sq
  have hcs := cauchy_schwarz_nat (SameLen.vecSub_left hqd hdd)
  have hmul : normSqNat q * normSqNat (vecSub dTrue dHat) ≤
      (qBound * qBound) * (rBound * rBound) :=
    Nat.le_trans (Nat.mul_le_mul_right _ hqb) (Nat.mul_le_mul_left _ hrb)
  have hsq : (qBound * qBound) * (rBound * rBound) = (qBound * rBound) * (qBound * rBound) := by
    rw [nat_mul_assoc qBound qBound (rBound * rBound),
        ← nat_mul_assoc qBound rBound rBound,
        Nat.mul_comm qBound rBound,
        nat_mul_assoc rBound qBound rBound,
        ← nat_mul_assoc qBound rBound (qBound * rBound),
        Nat.mul_comm rBound qBound]
  rw [hsq] at hmul
  exact Nat.le_trans hcs hmul

/-! ## Asymmetric Quantized Block Dot Product Exactness -/

/-- Dequantized coordinates of an asymmetric block `dHat_j = zp + step * dq_j`. -/
def reconstructAsym (zp step : Int) : List Int → List Int
  | [] => []
  | c :: cs => (zp + step * c) :: reconstructAsym zp step cs

/-- Fast asymmetric block dot product: `zp * sum(q) + step * dot(q, dq)`. -/
def asymBlockDot (q dq : List Int) (zp step : Int) : Int :=
  zp * sumInt q + step * exactDot q dq

theorem asymBlockDot_eq (q dq : List Int) (zp step : Int) (h : SameLen q dq) :
    asymBlockDot q dq zp step = exactDot q (reconstructAsym zp step dq) := by
  induction h with
  | nil =>
    unfold asymBlockDot
    change zp * 0 + step * 0 = 0
    rw [int_mul_zero', int_mul_zero', int_add_zero]
  | @cons q0 c0 qs cs _ ih =>
    unfold asymBlockDot at ih ⊢
    change zp * (q0 + sumInt qs) + step * (q0 * c0 + exactDot qs cs) =
      q0 * (zp + step * c0) + exactDot qs (reconstructAsym zp step cs)
    rw [← ih,
        int_mul_add zp q0 (sumInt qs),
        int_mul_add step (q0 * c0) (exactDot qs cs),
        int_mul_add q0 zp (step * c0),
        int_mul_comm zp q0,
        int_mul_left_comm' step q0 c0,
        int_add_assoc (q0 * zp) (zp * sumInt qs) (q0 * (step * c0) + step * exactDot qs cs),
        int_add_left_comm (zp * sumInt qs) (q0 * (step * c0)) (step * exactDot qs cs),
        ← int_add_assoc (q0 * zp) (q0 * (step * c0)) (zp * sumInt qs + step * exactDot qs cs)]

/-! ## Verified Top-k Certification & Three-Way Trichotomy (`W_sure / B / L_sure`) -/

/-- Exact lower endpoint `val - err` of a `TrackedVal`. -/
def TrackedVal.lo (x : TrackedVal) : Int :=
  x.val - Int.ofNat x.err

/-- Exact upper endpoint `val + err` of a `TrackedVal`. -/
def TrackedVal.hi (x : TrackedVal) : Int :=
  x.val + Int.ofNat x.err

theorem TrackedVal.contains_lo_le {x : TrackedVal} {t : Int} (h : x.contains t) :
    x.lo ≤ t := by
  have h1 := int_add_le_add_right h.2 (-Int.ofNat x.err)
  have hr : (t + Int.ofNat x.err) + -Int.ofNat x.err = t :=
    int_add_sub_cancel t (Int.ofNat x.err)
  rw [hr] at h1
  exact h1

theorem TrackedVal.contains_le_hi {x : TrackedVal} {t : Int} (h : x.contains t) :
    t ≤ x.hi :=
  h.1

/-- Count tracked values with `tau ≤ x.lo`. -/
def countLoGe (tau : Int) : List TrackedVal → Nat
  | [] => 0
  | x :: xs =>
      if _ : tau ≤ x.lo then
        countLoGe tau xs + 1
      else
        countLoGe tau xs

/-- Count tracked values with `sigma < x.hi`. -/
def countHiGt (sigma : Int) : List TrackedVal → Nat
  | [] => 0
  | x :: xs =>
      if _ : sigma < x.hi then
        countHiGt sigma xs + 1
      else
        countHiGt sigma xs

/-- Count true scores strictly greater than `t`. -/
def countTrueGt (t : Int) : List Int → Nat
  | [] => 0
  | y :: ys =>
      if _ : t < y then
        countTrueGt t ys + 1
      else
        countTrueGt t ys

/-- Count true scores greater than or equal to `t`. -/
def countTrueGe (t : Int) : List Int → Nat
  | [] => 0
  | y :: ys =>
      if _ : t ≤ y then
        countTrueGe t ys + 1
      else
        countTrueGe t ys

private theorem countLoGe_le_countTrueGt {scores : List TrackedVal} {trues : List Int}
    (hpw : PointwiseContains scores trues) {tau t : Int} (ht : t < tau) :
    countLoGe tau scores ≤ countTrueGt t trues := by
  induction hpw with
  | nil => exact Nat.le_refl 0
  | @cons x y xs ys hx hrest ih =>
    unfold countLoGe countTrueGt
    cases (inferInstance : Decidable (tau ≤ x.lo)) with
    | isTrue hge =>
      rw [dite_eq_left hge]
      have hlt : t < y :=
        int_lt_of_lt_of_le (int_lt_of_lt_of_le ht hge) (TrackedVal.contains_lo_le hx)
      rw [dite_eq_left hlt]
      exact Nat.succ_le_succ ih
    | isFalse hnge =>
      rw [dite_eq_right hnge]
      cases (inferInstance : Decidable (t < y)) with
      | isTrue hlt =>
        rw [dite_eq_left hlt]
        exact Nat.le_trans ih (Nat.le_succ _)
      | isFalse hnlt =>
        rw [dite_eq_right hnlt]
        exact ih

private theorem countTrueGe_le_countHiGt {scores : List TrackedVal} {trues : List Int}
    (hpw : PointwiseContains scores trues) {sigma t : Int} (ht : sigma < t) :
    countTrueGe t trues ≤ countHiGt sigma scores := by
  induction hpw with
  | nil => exact Nat.le_refl 0
  | @cons x y xs ys hx hrest ih =>
    unfold countTrueGe countHiGt
    cases (inferInstance : Decidable (t ≤ y)) with
    | isTrue hge =>
      rw [dite_eq_left hge]
      have hlt : sigma < x.hi :=
        int_lt_of_lt_of_le (int_lt_of_lt_of_le ht hge) (TrackedVal.contains_le_hi hx)
      rw [dite_eq_left hlt]
      exact Nat.succ_le_succ ih
    | isFalse hnge =>
      rw [dite_eq_right hnge]
      cases (inferInstance : Decidable (sigma < x.hi)) with
      | isTrue hlt =>
        rw [dite_eq_left hlt]
        exact Nat.le_trans ih (Nat.le_succ _)
      | isFalse hnlt =>
        rw [dite_eq_right hnlt]
        exact ih

/-- Result of verified Top-k trichotomy:
    - `sureWinners` (`W_sure`): indices provably inside the true Top-k (0 exact reads needed)
    - `boundary` (`B`): straddling indices requiring exact re-scoring
    - every other index (`L_sure`) is provably outside the true Top-k and safely pruned. -/
structure TopKResult where
  sureWinners : List Nat
  boundary    : List Nat
  tau         : Int
  sigma       : Int
  deriving DecidableEq

/-- Collect all indices `idx + j` with `sigma < x.lo` (`W_sure`). -/
def winnersAux (sigma : Int) (idx : Nat) : List TrackedVal → List Nat
  | [] => []
  | x :: xs =>
      if _ : sigma < x.lo then
        idx :: winnersAux sigma (idx + 1) xs
      else
        winnersAux sigma (idx + 1) xs

/-- Collect all indices `idx + j` not in `W_sure` and not pruned (`B`). -/
def boundaryAux (tau sigma : Int) (useTau useSigma : Bool) (idx : Nat) :
    List TrackedVal → List Nat
  | [] => []
  | x :: xs =>
      let isWin : Bool :=
        match useSigma with
        | true => if _ : sigma < x.lo then true else false
        | false => false
      let isPruned : Bool :=
        match useTau with
        | true => if _ : x.hi < tau then true else false
        | false => false
      match isWin with
      | true => boundaryAux tau sigma useTau useSigma (idx + 1) xs
      | false =>
          match isPruned with
          | true => boundaryAux tau sigma useTau useSigma (idx + 1) xs
          | false => idx :: boundaryAux tau sigma useTau useSigma (idx + 1) xs

/-- Threshold-agnostic verified Top-k partitioner: checks `k ≤ countLoGe tau scores` and
    `countHiGt sigma scores ≤ k` directly so any external threshold finder (sorting,
    quickselect, SIMD top-k heap) inherits 100% machine-checked soundness. -/
def certifyTopKWithThresholds (k : Nat) (tau sigma : Int) (scores : List TrackedVal) :
    TopKResult :=
  let useTau : Bool := if _ : k ≤ countLoGe tau scores then true else false
  let useSigma : Bool := if _ : countHiGt sigma scores ≤ k then true else false
  let ws := match useSigma with
    | true => winnersAux sigma 0 scores
    | false => []
  let bs := boundaryAux tau sigma useTau useSigma 0 scores
  { sureWinners := ws, boundary := bs, tau := tau, sigma := sigma }

private theorem winnersAux_ge_base (sigma : Int) (base : Nat) (xs : List TrackedVal) (m : Nat)
    (hm : Mem m (winnersAux sigma base xs)) : base ≤ m := by
  induction xs generalizing base with
  | nil => cases hm
  | cons x xs ih =>
    unfold winnersAux at hm
    cases (inferInstance : Decidable (sigma < x.lo)) with
    | isTrue hgt =>
      rw [dite_eq_left hgt] at hm
      cases mem_cons_elim hm with
      | inl heq => rw [heq]; exact Nat.le_refl base
      | inr ht => exact Nat.le_trans (Nat.le_succ base) (ih (base + 1) ht)
    | isFalse hngt =>
      rw [dite_eq_right hngt] at hm
      exact Nat.le_trans (Nat.le_succ base) (ih (base + 1) hm)

private theorem winnersAux_spec (sigma : Int) (idx : Nat) (rem : List TrackedVal)
    (j : Nat) (x : TrackedVal)
    (hat : AtIdx rem j x)
    (hmem : Mem (idx + j) (winnersAux sigma idx rem)) :
    sigma < x.lo := by
  induction rem generalizing idx j with
  | nil => cases hat
  | cons hd tl ih =>
    cases hat with
    | zero =>
      rw [Nat.add_zero] at hmem
      unfold winnersAux at hmem
      cases (inferInstance : Decidable (sigma < x.lo)) with
      | isTrue hgt => exact hgt
      | isFalse hngt =>
        rw [dite_eq_right hngt] at hmem
        exact absurd (winnersAux_ge_base sigma (idx + 1) tl idx hmem)
          (Nat.not_le_of_gt (Nat.lt_succ_self idx))
    | @succ _ _ _ j' hat' =>
      have hidx : idx + (j' + 1) = (idx + 1) + j' := by
        rw [Nat.add_comm j' 1, ← Nat.add_assoc]
      rw [hidx] at hmem
      unfold winnersAux at hmem
      cases (inferInstance : Decidable (sigma < hd.lo)) with
      | isTrue hgt =>
        rw [dite_eq_left hgt] at hmem
        cases mem_cons_elim hmem with
        | inl heq =>
          have hle : idx + 1 ≤ idx := by
            have h1 : idx + 1 ≤ (idx + 1) + j' := Nat.le_add_right (idx + 1) j'
            rw [heq] at h1
            exact h1
          exact absurd hle (Nat.not_le_of_gt (Nat.lt_succ_self idx))
        | inr hm' => exact ih (idx + 1) j' hat' hm'
      | isFalse hngt =>
        rw [dite_eq_right hngt] at hmem
        exact ih (idx + 1) j' hat' hmem

private theorem boundaryAux_pruned (tau sigma : Int) (useTau useSigma : Bool)
    (idx : Nat) (rem : List TrackedVal) (j : Nat) (x : TrackedVal)
    (hat : AtIdx rem j x)
    (hnw : useSigma = true → ¬ Mem (idx + j) (winnersAux sigma idx rem))
    (hnb : ¬ Mem (idx + j) (boundaryAux tau sigma useTau useSigma idx rem)) :
    useTau = true ∧ x.hi < tau := by
  induction rem generalizing idx j with
  | nil => cases hat
  | cons hd tl ih =>
    cases hat with
    | zero =>
      rw [Nat.add_zero] at hnw hnb
      unfold boundaryAux at hnb
      cases useSigma with
      | true =>
        have hnw' := hnw rfl
        unfold winnersAux at hnw'
        cases (inferInstance : Decidable (sigma < x.lo)) with
        | isTrue hgt =>
          rw [dite_eq_left hgt] at hnw'
          exact absurd Mem.head hnw'
        | isFalse hngt =>
          change ¬ Mem idx (match (if _ : sigma < x.lo then true else false) with
            | true => boundaryAux tau sigma useTau true (idx + 1) tl
            | false =>
              match (match useTau with | true => if _ : x.hi < tau then true else false | false => false) with
              | true => boundaryAux tau sigma useTau true (idx + 1) tl
              | false => idx :: boundaryAux tau sigma useTau true (idx + 1) tl) at hnb
          rw [dite_eq_right hngt] at hnb
          cases useTau with
          | false => exact absurd Mem.head hnb
          | true =>
            change ¬ Mem idx (match (if _ : x.hi < tau then true else false) with
              | true => boundaryAux tau sigma true true (idx + 1) tl
              | false => idx :: boundaryAux tau sigma true true (idx + 1) tl) at hnb
            cases (inferInstance : Decidable (x.hi < tau)) with
            | isTrue hlt => exact ⟨rfl, hlt⟩
            | isFalse hnlt =>
              rw [dite_eq_right hnlt] at hnb
              exact absurd Mem.head hnb
      | false =>
        cases useTau with
        | false => exact absurd Mem.head hnb
        | true =>
          change ¬ Mem idx (match (if _ : x.hi < tau then true else false) with
            | true => boundaryAux tau sigma true false (idx + 1) tl
            | false => idx :: boundaryAux tau sigma true false (idx + 1) tl) at hnb
          cases (inferInstance : Decidable (x.hi < tau)) with
          | isTrue hlt => exact ⟨rfl, hlt⟩
          | isFalse hnlt =>
            rw [dite_eq_right hnlt] at hnb
            exact absurd Mem.head hnb
    | @succ _ _ _ j' hat' =>
      have hidx : idx + (j' + 1) = (idx + 1) + j' := by
        rw [Nat.add_comm j' 1, ← Nat.add_assoc]
      rw [hidx] at hnw hnb
      unfold boundaryAux at hnb
      have hnw' : useSigma = true → ¬ Mem ((idx + 1) + j') (winnersAux sigma (idx + 1) tl) := by
        intro hus
        have h0 := hnw hus
        unfold winnersAux at h0
        cases (inferInstance : Decidable (sigma < hd.lo)) with
        | isTrue hgt =>
          rw [dite_eq_left hgt] at h0
          exact fun h => h0 (Mem.tail h)
        | isFalse hngt =>
          rw [dite_eq_right hngt] at h0
          exact h0
      have hnb' : ¬ Mem ((idx + 1) + j') (boundaryAux tau sigma useTau useSigma (idx + 1) tl) := by
        intro hmem
        apply hnb
        cases useSigma with
        | true =>
          cases (inferInstance : Decidable (sigma < hd.lo)) with
          | isTrue hgt =>
            change Mem ((idx + 1) + j') (match (if _ : sigma < hd.lo then true else false) with
              | true => boundaryAux tau sigma useTau true (idx + 1) tl
              | false =>
                match (match useTau with | true => if _ : hd.hi < tau then true else false | false => false) with
                | true => boundaryAux tau sigma useTau true (idx + 1) tl
                | false => idx :: boundaryAux tau sigma useTau true (idx + 1) tl)
            rw [dite_eq_left hgt]
            exact hmem
          | isFalse hngt =>
            change Mem ((idx + 1) + j') (match (if _ : sigma < hd.lo then true else false) with
              | true => boundaryAux tau sigma useTau true (idx + 1) tl
              | false =>
                match (match useTau with | true => if _ : hd.hi < tau then true else false | false => false) with
                | true => boundaryAux tau sigma useTau true (idx + 1) tl
                | false => idx :: boundaryAux tau sigma useTau true (idx + 1) tl)
            rw [dite_eq_right hngt]
            cases useTau with
            | false => exact Mem.tail hmem
            | true =>
              change Mem ((idx + 1) + j') (match (if _ : hd.hi < tau then true else false) with
                | true => boundaryAux tau sigma true true (idx + 1) tl
                | false => idx :: boundaryAux tau sigma true true (idx + 1) tl)
              cases (inferInstance : Decidable (hd.hi < tau)) with
              | isTrue hlt => rw [dite_eq_left hlt]; exact hmem
              | isFalse hnlt => rw [dite_eq_right hnlt]; exact Mem.tail hmem
        | false =>
          cases useTau with
          | false => exact Mem.tail hmem
          | true =>
            change Mem ((idx + 1) + j') (match (if _ : hd.hi < tau then true else false) with
              | true => boundaryAux tau sigma true false (idx + 1) tl
              | false => idx :: boundaryAux tau sigma true false (idx + 1) tl)
            cases (inferInstance : Decidable (hd.hi < tau)) with
            | isTrue hlt => rw [dite_eq_left hlt]; exact hmem
            | isFalse hnlt => rw [dite_eq_right hnlt]; exact Mem.tail hmem
      exact ih (idx + 1) j' hat' hnw' hnb'

/-- Zero False-Winner Guarantee (`W_sure` soundness):
    Every index in `(certifyTopKWithThresholds k tau sigma scores).sureWinners` has at most `k`
    true scores `≥ ti` (i.e., at most `k - 1` other documents can tie or beat it), so it is
    mathematically guaranteed to belong to the true Top-k set without exact re-scoring. -/
theorem certifyTopKWithThresholds_winners_sound (k : Nat) (tau sigma : Int)
    (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (i : Nat) (ti : Int) (hat : AtIdx trues i ti)
    (hmem : Mem i (certifyTopKWithThresholds k tau sigma scores).sureWinners) :
    countTrueGe ti trues ≤ k := by
  rcases PointwiseContains.atIdx_right hpw hat with ⟨si, hatS, hcont⟩
  unfold certifyTopKWithThresholds at hmem
  cases (inferInstance : Decidable (countHiGt sigma scores ≤ k)) with
  | isFalse hnle =>
    change Mem i (match (if _ : countHiGt sigma scores ≤ k then true else false) with
      | true => winnersAux sigma 0 scores
      | false => []) at hmem
    rw [dite_eq_right hnle] at hmem
    cases hmem
  | isTrue hsig =>
    change Mem i (match (if _ : countHiGt sigma scores ≤ k then true else false) with
      | true => winnersAux sigma 0 scores
      | false => []) at hmem
    rw [dite_eq_left hsig] at hmem
    have hmem0 : Mem (0 + i) (winnersAux sigma 0 scores) := by
      rw [Nat.zero_add]; exact hmem
    have hgt : sigma < si.lo := winnersAux_spec sigma 0 scores i si hatS hmem0
    have hst : sigma < ti := int_lt_of_lt_of_le hgt (TrackedVal.contains_lo_le hcont)
    exact Nat.le_trans (countTrueGe_le_countHiGt hpw hst) hsig

/-- Zero False-Prune Guarantee (`L_sure` soundness):
    Every index NOT in `sureWinners` and NOT in `boundary` has at least `k` true documents
    strictly beating it (`k ≤ countTrueGt tj trues`), so it can NEVER belong to the true Top-k. -/
theorem certifyTopKWithThresholds_pruned_sound (k : Nat) (tau sigma : Int)
    (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (j : Nat) (tj : Int) (hat : AtIdx trues j tj)
    (hnw : ¬ Mem j (certifyTopKWithThresholds k tau sigma scores).sureWinners)
    (hnb : ¬ Mem j (certifyTopKWithThresholds k tau sigma scores).boundary) :
    k ≤ countTrueGt tj trues := by
  rcases PointwiseContains.atIdx_right hpw hat with ⟨sj, hatS, hcont⟩
  unfold certifyTopKWithThresholds at hnw hnb
  have hnw0 : (if _ : countHiGt sigma scores ≤ k then true else false) = true →
      ¬ Mem (0 + j) (winnersAux sigma 0 scores) := by
    intro hus
    cases (inferInstance : Decidable (countHiGt sigma scores ≤ k)) with
    | isTrue hsig =>
      change ¬ Mem j (match (if _ : countHiGt sigma scores ≤ k then true else false) with
        | true => winnersAux sigma 0 scores
        | false => []) at hnw
      rw [dite_eq_left hsig] at hnw
      rw [Nat.zero_add]
      exact hnw
    | isFalse hnsig =>
      rw [dite_eq_right hnsig] at hus
      exact Bool.noConfusion hus
  have hnb0 : ¬ Mem (0 + j) (boundaryAux tau sigma
      (if _ : k ≤ countLoGe tau scores then true else false)
      (if _ : countHiGt sigma scores ≤ k then true else false) 0 scores) := by
    rw [Nat.zero_add]; exact hnb
  rcases boundaryAux_pruned tau sigma _ _ 0 scores j sj hatS hnw0 hnb0 with ⟨htauTrue, hlt⟩
  have htau : k ≤ countLoGe tau scores := by
    cases (inferInstance : Decidable (k ≤ countLoGe tau scores)) with
    | isTrue hle => exact hle
    | isFalse hnle =>
      rw [dite_eq_right hnle] at htauTrue
      exact Bool.noConfusion htauTrue
  have htl : tj < tau := int_lt_of_le_of_lt (TrackedVal.contains_le_hi hcont) hlt
  exact Nat.le_trans htau (countLoGe_le_countTrueGt hpw htl)

/-! ## Constructive `O(N * k)` Top-k Threshold Selection (`certifyTopK`) -/

/-- Insert `v` into a descending-sorted top-`cap` buffer, discarding anything beyond `cap`. -/
def insertTopDesc (cap : Nat) (v : Int) : List Int → List Int
  | [] =>
      match cap with
      | 0 => []
      | _ + 1 => [v]
  | x :: xs =>
      match cap with
      | 0 => []
      | c + 1 =>
          if _ : x < v then
            v :: insertTopDesc c x xs
          else
            x :: insertTopDesc c v xs

/-- Tail-recursive scan maintaining the `cap` largest values in descending order. -/
def topDescAux (cap : Nat) (acc : List Int) : List Int → List Int
  | [] => acc
  | x :: xs => topDescAux cap (insertTopDesc cap x acc) xs

/-- Last element of a list (or `default` if empty). -/
def listLast (default : Int) : List Int → Int
  | [] => default
  | x :: xs =>
      match xs with
      | [] => x
      | y :: ys => listLast default (y :: ys)

/-- Minimum value in a list (or `0` if empty). -/
def minIntAux (acc : Int) : List Int → Int
  | [] => acc
  | x :: xs =>
      if _ : x < acc then
        minIntAux x xs
      else
        minIntAux acc xs

def minInt : List Int → Int
  | [] => 0
  | x :: xs => minIntAux x xs

/-- Compute `tau` (`k`-th largest `lo`) and `sigma` (`(k+1)`-th largest `hi`) in `O(N * k)`,
    then run the verified Top-k trichotomy `certifyTopKWithThresholds`. When `k = 0` or `scores`
    is empty, returns empty classes and zero thresholds, matching Rust `certify_topk_scores`. -/
def certifyTopK (k : Nat) (scores : List TrackedVal) : TopKResult :=
  match k, scores with
  | 0, _ => { sureWinners := [], boundary := [], tau := 0, sigma := 0 }
  | _, [] => { sureWinners := [], boundary := [], tau := 0, sigma := 0 }
  | _ + 1, _ :: _ =>
      let los := scores.map TrackedVal.lo
      let his := scores.map TrackedVal.hi
      let topLo := topDescAux k [] los
      let topHi := topDescAux (k + 1) [] his
      let tau := listLast 0 topLo
      let sigma :=
        if _ : scores.length ≤ k then
          minInt los - 1
        else
          listLast 0 topHi
      certifyTopKWithThresholds k tau sigma scores

theorem certifyTopK_zero (scores : List TrackedVal) :
    certifyTopK 0 scores = { sureWinners := [], boundary := [], tau := 0, sigma := 0 } := rfl

theorem certifyTopK_nil (k : Nat) :
    certifyTopK k [] = { sureWinners := [], boundary := [], tau := 0, sigma := 0 } := by
  cases k <;> rfl

theorem certifyTopK_winners_sound (k : Nat) (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (i : Nat) (ti : Int) (hat : AtIdx trues i ti)
    (hmem : Mem i (certifyTopK k scores).sureWinners) :
    countTrueGe ti trues ≤ k := by
  cases k with
  | zero => cases hmem
  | succ k' =>
    cases scores with
    | nil => cases hmem
    | cons s ss =>
      exact certifyTopKWithThresholds_winners_sound (k' + 1) _ _ (s :: ss) trues hpw i ti hat hmem

theorem certifyTopK_pruned_sound (k : Nat) (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (j : Nat) (tj : Int) (hat : AtIdx trues j tj)
    (hnw : ¬ Mem j (certifyTopK k scores).sureWinners)
    (hnb : ¬ Mem j (certifyTopK k scores).boundary) :
    k ≤ countTrueGt tj trues := by
  cases k with
  | zero => exact Nat.zero_le _
  | succ k' =>
    cases scores with
    | nil =>
      cases hpw
      cases hat
    | cons s ss =>
      exact certifyTopKWithThresholds_pruned_sound (k' + 1) _ _ (s :: ss) trues hpw j tj hat hnw hnb

end Ultrafine
