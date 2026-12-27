import Ultrafine.Guard.MetricCheck

/-!
# What the exact keys mean, and how large they get

* `l2_key_add_dist`: the L2 key plus the squared distance of the scaled vectors is a constant of
  the query, so a larger key is a smaller distance.
* `MetricKind.bound`: the engine's bound `M` on `|c| + r`. `MetricKind.key_range` proves it from
  `|v| + e ≤ B`, `stage1_range` proves that from `|D| ≤ U` and `e ≤ E` with `B = U + 2·E`, and
  `shift_choice` shows that the shift `bits(M) − 61` is large enough for `MetricKind.step_fits`.
-/

namespace Ultrafine

/-! ## The L2 key -/

theorem l2_key_split (a N U : Nat) (d : Int) :
    (MetricKind.l2 a N U).key d = Int.ofNat (a * N) * d + -Int.ofNat (N * N * U) := by
  have h : N * U * N = N * N * U := by rw [Nat.mul_comm (N * U) N, nat_mul_assoc]
  change (Int.ofNat a * d + -Int.ofNat (N * U)) * Int.ofNat N = _
  rw [int_add_mul, ← int_neg_mul, int_mul_assoc, int_mul_comm d, ← int_mul_assoc]
  change Int.ofNat (a * N) * d + -Int.ofNat (N * U * N) = _
  rw [h]

/-- `K + ‖N·u_d − N_q·u_q‖² = N_q²·‖u_q‖²`, where `qs = u_q`, `rs = u_d` and
    `crossSq a b qs rs = Σ (a·r − b·q)²`. -/
theorem l2_key_add_dist (N Nq : Nat) {qs rs : List Int} (h : SameLen qs rs) :
    (MetricKind.l2 (2 * Nq) N (normSqNat rs)).key (exactDot qs rs) +
      crossSq (Int.ofNat N) (Int.ofNat Nq) qs rs =
      Int.ofNat Nq * Int.ofNat Nq * normSqInt qs := by
  have e := crossSq_expand (Int.ofNat N) (Int.ofNat Nq) h
  have ht : Int.ofNat N * Int.ofNat Nq + Int.ofNat N * Int.ofNat Nq = Int.ofNat (2 * Nq * N) := by
    change Int.ofNat (N * Nq + N * Nq) = _
    rw [nat_mul_assoc, Nat.mul_comm Nq N, Nat.two_mul]
  rw [normSqInt_eq_ofNat rs, ht] at e
  change _ = Int.ofNat (N * N * normSqNat rs) + _ at e
  rw [l2_key_split]
  generalize Int.ofNat (2 * Nq * N) * exactDot qs rs = T at e ⊢
  generalize Int.ofNat (N * N * normSqNat rs) = A at e ⊢
  generalize crossSq (Int.ofNat N) (Int.ofNat Nq) qs rs = S at e ⊢
  generalize Int.ofNat Nq * Int.ofNat Nq * normSqInt qs = Q at e ⊢
  rw [int_add_comm T, int_add_assoc, int_add_comm T, e, ← int_add_assoc, int_add_comm (-A)]
  change A - A + Q = Q
  rw [int_sub_self, int_zero_add]

theorem int_lt_iff_of_add_eq {a b c d : Int} (h : a + b = c + d) : a < c ↔ d < b := by
  constructor
  · intro h1
    cases int_lt_or_ge d b with
    | inl h2 => exact h2
    | inr h2 =>
      have h3 := int_lt_of_lt_of_le (int_add_lt_add_right h1 b) (int_add_le_add_left h2 c)
      rw [h] at h3
      exact absurd h3 (int_lt_irrefl _)
  · intro h1
    cases int_lt_or_ge a c with
    | inl h2 => exact h2
    | inr h2 =>
      have h3 := int_lt_of_lt_of_le (int_add_lt_add_left h1 c) (int_add_le_add_right h2 b)
      rw [h] at h3
      exact absurd h3 (int_lt_irrefl _)

/-- For one query, a larger L2 key is a smaller distance. -/
theorem l2_key_order (N1 N2 Nq : Nat) {qs r1 r2 : List Int} (h1 : SameLen qs r1)
    (h2 : SameLen qs r2) :
    (MetricKind.l2 (2 * Nq) N1 (normSqNat r1)).key (exactDot qs r1) <
        (MetricKind.l2 (2 * Nq) N2 (normSqNat r2)).key (exactDot qs r2) ↔
      crossSq (Int.ofNat N2) (Int.ofNat Nq) qs r2 < crossSq (Int.ofNat N1) (Int.ofNat Nq) qs r1 :=
  int_lt_iff_of_add_eq ((l2_key_add_dist N1 Nq h1).trans (l2_key_add_dist N2 Nq h2).symm)

/-! ## Range -/

/-- The engine's bound `M` on `|c| + r` for a dot interval with `|v| + e ≤ B`. -/
def MetricKind.bound : MetricKind → Nat → Nat
  | .dot N, B => N * B
  | .l2 a N U, B => a * N * B + N * N * U
  | .hybrid W C S, B => W * B + C * S

theorem dot_bound_mono {N N' : Nat} (h : N ≤ N') (B : Nat) :
    (MetricKind.dot N).bound B ≤ (MetricKind.dot N').bound B :=
  Nat.mul_le_mul_right B h

theorem l2_bound_mono (a : Nat) {N N' U U' : Nat} (hN : N ≤ N') (hU : U ≤ U') (B : Nat) :
    (MetricKind.l2 a N U).bound B ≤ (MetricKind.l2 a N' U').bound B :=
  Nat.add_le_add (Nat.mul_le_mul_right B (Nat.mul_le_mul_left a hN))
    (Nat.mul_le_mul (Nat.mul_le_mul hN hN) hU)

theorem hybrid_bound_mono (W C : Nat) {S S' : Nat} (h : S ≤ S') (B : Nat) :
    (MetricKind.hybrid W C S).bound B ≤ (MetricKind.hybrid W C S').bound B :=
  Nat.add_le_add_left (Nat.mul_le_mul_left C h) _

theorem neg_ofNat_le_ofNat (q : Nat) : -Int.ofNat q ≤ Int.ofNat q :=
  int_le_trans (neg_ofNat_le_neg_ofNat (Nat.zero_le q)) (int_ofNat_le_ofNat (Nat.zero_le q))

theorem neg_add_self (z : Int) : -z + z = 0 := by
  rw [int_add_comm]
  exact int_sub_self z

/-- `|c| + r ≤ M`, stated as two bounds on the ends `c ± r`. -/
theorem MetricKind.key_range (m : MetricKind) {v : Int} {e B : Nat}
    (hhi : v + Int.ofNat e ≤ Int.ofNat B) (hlo : Int.ofNat e ≤ v + Int.ofNat B) :
    m.key v + Int.ofNat (m.radius e) ≤ Int.ofNat (m.bound B) ∧
      Int.ofNat (m.radius e) ≤ m.key v + Int.ofNat (m.bound B) := by
  cases m with
  | dot N =>
    constructor
    · change Int.ofNat N * v + Int.ofNat N * Int.ofNat e ≤ Int.ofNat N * Int.ofNat B
      rw [← int_mul_add]
      exact int_ofNat_mul_le_mul N hhi
    · change Int.ofNat N * Int.ofNat e ≤ Int.ofNat N * v + Int.ofNat N * Int.ofNat B
      rw [← int_mul_add]
      exact int_ofNat_mul_le_mul N hlo
  | l2 a N U =>
    have hr : (MetricKind.l2 a N U).radius e = a * N * e := by
      change a * e * N = a * N * e
      rw [nat_mul_assoc, Nat.mul_comm e N, ← nat_mul_assoc]
    rw [l2_key_split, hr]
    constructor
    · change Int.ofNat (a * N) * v + -Int.ofNat (N * N * U) + Int.ofNat (a * N) * Int.ofNat e ≤
        Int.ofNat (a * N) * Int.ofNat B + Int.ofNat (N * N * U)
      rw [int_add_assoc, int_add_comm (-Int.ofNat (N * N * U)), ← int_add_assoc, ← int_mul_add]
      exact int_add_le_add (int_ofNat_mul_le_mul _ hhi) (neg_ofNat_le_ofNat _)
    · have h2 : Int.ofNat (a * N) * v + -Int.ofNat (N * N * U) +
          (Int.ofNat (a * N) * Int.ofNat B + Int.ofNat (N * N * U)) =
          Int.ofNat (a * N) * (v + Int.ofNat B) := by
        rw [int_add_comm (Int.ofNat (a * N) * Int.ofNat B), int_add_assoc,
          ← int_add_assoc (-Int.ofNat (N * N * U)), neg_add_self, int_zero_add, int_mul_add]
      change Int.ofNat (a * N) * Int.ofNat e ≤ Int.ofNat (a * N) * v + -Int.ofNat (N * N * U) +
        (Int.ofNat (a * N) * Int.ofNat B + Int.ofNat (N * N * U))
      rw [h2]
      exact int_ofNat_mul_le_mul _ hlo
  | hybrid W C S =>
    constructor
    · change Int.ofNat W * v + Int.ofNat (C * S) + Int.ofNat W * Int.ofNat e ≤
        Int.ofNat W * Int.ofNat B + Int.ofNat (C * S)
      rw [int_add_assoc, int_add_comm (Int.ofNat (C * S)), ← int_add_assoc, ← int_mul_add]
      exact int_add_le_add_right (int_ofNat_mul_le_mul W hhi) _
    · change Int.ofNat W * Int.ofNat e ≤ Int.ofNat W * v + Int.ofNat (C * S) +
        (Int.ofNat W * Int.ofNat B + Int.ofNat (C * S))
      rw [int_add_assoc, int_add_left_comm (Int.ofNat (C * S)), ← int_add_assoc, ← int_mul_add]
      exact int_le_trans (int_ofNat_mul_le_mul W hlo)
        (int_le_add_ofNat_right _ (C * S + C * S))

/-- The exact key at a dot `|D| ≤ B` is at most `M` in absolute value. -/
theorem MetricKind.key_abs_le (m : MetricKind) {D : Int} {B : Nat} (h : D.natAbs ≤ B) :
    (m.key D).natAbs ≤ m.bound B := by
  have h1 := int_le_of_natAbs_le D h
  have h2 : Int.ofNat 0 ≤ D + Int.ofNat B := by
    have h3 := int_add_le_add_right h1.2 (Int.ofNat B)
    rw [neg_add_self] at h3
    exact h3
  have h3 := m.key_range (v := D) (e := 0) (B := B)
    (int_le_trans (int_le_of_eq (int_add_zero D)) h1.1) h2
  refine int_natAbs_le_of_bounds (int_le_trans (int_le_add_ofNat_right _ _) h3.1) ?_
  have h4 := int_le_trans (int_ofNat_le_ofNat (Nat.zero_le (m.radius 0))) h3.2
  have h5 := int_add_le_add_right h4 (-Int.ofNat (m.bound B))
  rw [int_add_assoc, int_add_comm (Int.ofNat (m.bound B)), neg_add_self, int_add_zero] at h5
  exact int_le_trans (int_le_of_eq (int_zero_add _).symm) h5

/-- `|⟨q, d⟩| ≤ U` when both squared norms are at most `U`. -/
theorem dot_abs_le {q d : List Int} {U : Nat} (h : SameLen q d) (hq : normSqNat q ≤ U)
    (hd : normSqNat d ≤ U) : (exactDot q d).natAbs ≤ U :=
  nat_le_of_sq_le_sq (Nat.le_trans (cauchy_schwarz_nat h) (Nat.mul_le_mul hq hd))

/-- A dot interval of radius `e ≤ E` that contains some `|D| ≤ U` lies within `U + 2·E`. -/
theorem stage1_range {v D : Int} {e E U : Nat} (hD : tvContains ⟨v, e⟩ D) (hU : D.natAbs ≤ U)
    (hE : e ≤ E) : v + Int.ofNat e ≤ Int.ofNat (U + 2 * E) ∧
      Int.ofNat e ≤ v + Int.ofNat (U + 2 * E) := by
  have h1 := int_le_of_natAbs_le D hU
  have hDhi : D ≤ v + Int.ofNat e := hD.1
  have hDlo : v ≤ D + Int.ofNat e := hD.2
  have he : e + e ≤ 2 * E := by rw [Nat.two_mul]; exact Nat.add_le_add hE hE
  constructor
  · have h2 := int_add_le_add_right (int_le_trans hDlo (int_add_le_add_right h1.1 _)) (Int.ofNat e)
    rw [int_add_assoc] at h2
    exact int_le_trans h2 (int_ofNat_le_ofNat (Nat.add_le_add_left he U))
  · have h2 := int_add_le_add_right (int_le_trans h1.2 hDhi) (Int.ofNat (U + e))
    have h3 : -Int.ofNat U + Int.ofNat (U + e) = Int.ofNat e := by
      change -Int.ofNat U + (Int.ofNat U + Int.ofNat e) = Int.ofNat e
      rw [← int_add_assoc, neg_add_self, int_zero_add]
    rw [h3, int_add_assoc] at h2
    refine int_le_trans h2 (int_add_le_add_left (int_ofNat_le_ofNat ?_) v)
    rw [← Nat.add_assoc, Nat.add_comm e U, Nat.add_assoc]
    exact Nat.add_le_add_left he U

/-- The engine's shift `bits(M) − 61` (`0` when `M` has at most 61 bits). -/
theorem shift_choice {M b : Nat} (h : M < 2 ^ b) : M < 2 ^ (b - 61) * 2 ^ 61 := by
  have hle : b ≤ b - 61 + 61 := by
    cases Nat.lt_or_ge b 61 with
    | inl h1 => exact Nat.le_trans (Nat.le_of_lt h1) (Nat.le_add_left 61 (b - 61))
    | inr h1 => rw [nat_sub_add_cancel h1]; exact Nat.le_refl b
  rw [← nat_pow_add]
  exact Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (Nat.succ_pos 1) hle)

/-- With `M < 2^s·R`, both ends `cq ± rq2` of a shifted interval lie in `(−R − 4, R + 2)`. -/
theorem MetricKind.step_fits (m : MetricKind) {s R B e rq2 : Nat} {v cq : Int}
    (hhi : v + Int.ofNat e ≤ Int.ofNat B) (hlo : Int.ofNat e ≤ v + Int.ofNat B)
    (hM : m.bound B < 2 ^ s * R) (hc : FloorCert (2 ^ s) (m.key v) cq)
    (hr : RadiusCert (2 ^ s) (m.radius e) rq2) :
    cq + Int.ofNat rq2 < Int.ofNat (R + 2) ∧ Int.ofNat rq2 < cq + Int.ofNat (R + 4) := by
  have hk := m.key_range hhi hlo
  match radiusCert_spec hr with
  | ⟨rq, rr, h2, hr', _⟩ =>
    have h := shift_range (2 ^ s) R (Nat.pow_pos (Nat.succ_pos 1)) (m.key v) cq _ (m.radius e) rq
      rr hc.1 hc.2 hr' (int_lt_of_le_of_lt hk.1 (int_ofNat_lt_ofNat hM))
      (int_le_trans hk.2 (int_add_le_add_left (int_ofNat_le_ofNat (Nat.le_of_lt hM)) _))
    subst h2
    constructor
    · have h3 := int_add_lt_add_right h.1 2
      rw [int_add_assoc] at h3
      exact h3
    · have h3 := int_add_lt_add_right h.2 2
      rw [int_add_assoc] at h3
      exact h3

/-- Cosine (identity map) `i64` range: for `dim ≤ 2^24` (`MAX_DIM`), `|D| ≤ dim · 2^30`, and
    `e ≤ 2^49`, both endpoints `v ± e` lie in `[-2^55, 2^55]`, well inside `i64`. -/
theorem cosine_interval_fits_i64 {v D : Int} {e dim : Nat}
    (hD : tvContains ⟨v, e⟩ D) (hDim : dim ≤ 2 ^ 24)
    (hDot : D.natAbs ≤ dim * 2 ^ 30) (hErr : e ≤ 2 ^ 49) :
    -Int.ofNat (2 ^ 55) ≤ v - Int.ofNat e ∧ v + Int.ofNat e ≤ Int.ofNat (2 ^ 55) := by
  have hU : D.natAbs ≤ 2 ^ 54 :=
    Nat.le_trans hDot (Nat.le_trans (Nat.mul_le_mul_right (2 ^ 30) hDim)
      (Nat.le_of_eq (nat_pow_add 2 24 30).symm))
  have h := stage1_range hD hU hErr
  have h50le54 : 50 ≤ 54 :=
    Nat.le_trans (Nat.le_succ 50) (Nat.le_trans (Nat.le_succ 51)
      (Nat.le_trans (Nat.le_succ 52) (Nat.le_succ 53)))
  have hbound : 2 ^ 54 + 2 * 2 ^ 49 ≤ 2 ^ 55 := by
    have h1 : 2 * 2 ^ 49 = 2 ^ 50 := by
      rw [Nat.mul_comm, ← Nat.pow_succ]
    have h2 : 2 ^ 50 ≤ 2 ^ 54 := Nat.pow_le_pow_right (Nat.succ_pos 1) h50le54
    have h3 : 2 ^ 54 + 2 ^ 54 = 2 ^ 55 := by
      rw [← Nat.two_mul, Nat.mul_comm, ← Nat.pow_succ]
    rw [h1, ← h3]
    exact Nat.add_le_add_left h2 (2 ^ 54)
  refine ⟨?_, int_le_trans h.1 (int_ofNat_le_ofNat hbound)⟩
  have hlo := int_le_trans h.2 (int_add_le_add_left (int_ofNat_le_ofNat hbound) v)
  have h1 := int_add_le_add_right hlo (-Int.ofNat e)
  rw [int_add_comm (Int.ofNat e), neg_add_self, int_add_assoc, int_add_comm (Int.ofNat (2 ^ 55)),
    ← int_add_assoc] at h1
  have h2 := int_add_le_add_right h1 (-Int.ofNat (2 ^ 55))
  rw [int_zero_add, int_add_assoc, int_add_comm (Int.ofNat (2 ^ 55)), neg_add_self, int_add_zero]
    at h2
  exact h2

end Ultrafine
