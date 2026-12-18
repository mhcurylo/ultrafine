import Ultrafine.Arith.Int
import Ultrafine.Guard.Interval

/-!
# Step 17.2: the per-query floor shift is an exact enclosure

Integer Dot / L2 map every Stage-1 dot interval `D ∈ [v − e, v + e]` to an exact `i128`
interval `K ∈ [c − r, c + r]` (Dot `K = N_d·D`; L2 `K = 2N_q·N_d·D − N_d²·U_d`). Because
`StreamingTopK` and the trichotomy stay `i64`, the engine keeps the shifted interval

  `⟨c >> s, (r >> s) + 2⟩`

(`rust/src/engine/metric.rs`, `IntMap::stage_rec`). An arithmetic right shift by `s` is floor division
by `P = 2^s`, so it gives `c = P·cq + cr` and `r = P·rq + rr` with `0 ≤ cr, rr < P`, and the
image of the exact key is `kq = ⌊K / P⌋`, i.e. `K = P·kq + kr` with `0 ≤ kr < P`. All statements
below are division-free over those decompositions.

* `shift_encloses`: the shifted interval contains `kq`. (The proof shows the strict
  `|kq − cq| < rq + 2`, so the engine's `+ 2` has a unit to spare.)
* `shift_floor_strict_mono`: `kq_b < kq_a → K_b < K_a`: floor is monotone, so every strict
  comparison certified in the shifted space holds between the exact keys.
* `shifted_intervalLt_sound`: end to end, `intervalLt` on two shifted intervals (what the
  `Guard/TopK.lean` trichotomy decides) implies the strict order of the exact `i128` keys.

Constructive and zero-axiom: no `omega`, `simp` or `decide`; core `Int` order lemmas depend on
`propext`, so only `Arith/Int.lean` helpers and axiom-free `Nat` lemmas are used.
-/

namespace Ultrafine

/-- `z` lies in the closed tracked interval `[x.val − x.err, x.val + x.err]`. -/
def tvContains (x : TrackedVal) (z : Int) : Prop :=
  z ≤ x.val + Int.ofNat x.err ∧ x.val ≤ z + Int.ofNat x.err

theorem int_ofNat_lt_ofNat {m n : Nat} (h : m < n) : Int.ofNat m < Int.ofNat n :=
  (int_lt_iff _ _).mpr h

theorem int_le_of_lt {a b : Int} (h : a < b) : a ≤ b :=
  int_le_trans (int_le_add_ofNat_right a 1) h

private theorem int_ofNat_zero_mul (a : Int) : Int.ofNat 0 * a = 0 := by
  cases a with
  | ofNat n =>
    show Int.ofNat (0 * n) = Int.ofNat 0
    rw [Nat.zero_mul]
  | negSucc n =>
    show Int.negOfNat (0 * Nat.succ n) = Int.ofNat 0
    rw [Nat.zero_mul]
    rfl

private theorem int_ofNat_succ_mul (n : Nat) (a : Int) :
    Int.ofNat (n + 1) * a = Int.ofNat n * a + a := by
  show (Int.ofNat n + Int.ofNat 1) * a = Int.ofNat n * a + a
  rw [int_add_mul, show Int.ofNat 1 * a = a from Int.one_mul a]

/-- Multiplication by a natural number is monotone. -/
theorem int_ofNat_mul_le_mul (P : Nat) {a b : Int} (h : a ≤ b) :
    Int.ofNat P * a ≤ Int.ofNat P * b := by
  induction P with
  | zero =>
    rw [int_ofNat_zero_mul a, int_ofNat_zero_mul b]
    exact int_le_refl 0
  | succ n ih =>
    rw [int_ofNat_succ_mul n a, int_ofNat_succ_mul n b]
    exact int_add_le_add ih h

/-- Cancellation: `P·a < P·b → a < b` (any `P : Nat`; `P = 0` makes the premise false). -/
theorem int_lt_of_ofNat_mul_lt_mul (P : Nat) {a b : Int}
    (h : Int.ofNat P * a < Int.ofNat P * b) : a < b := by
  cases int_lt_or_ge a b with
  | inl hab => exact hab
  | inr hba =>
    exact absurd (int_lt_of_lt_of_le h (int_ofNat_mul_le_mul P hba)) (int_lt_irrefl _)

/-- One side of the enclosure: if `P·x + xr ≤ P·y + yr + r` with `yr, rr < P` and
    `r = P·rq + rr`, then `x < y + (rq + 2)`. -/
theorem shift_side (P : Nat) (x y : Int) (xr yr rq rr : Nat) (hyr : yr < P) (hrr : rr < P)
    (h : Int.ofNat P * x + Int.ofNat xr ≤
      Int.ofNat P * y + Int.ofNat yr + Int.ofNat (P * rq + rr)) :
    x < y + Int.ofNat (rq + 2) := by
  rw [int_add_assoc, int_ofNat_add] at h
  have hn : yr + (P * rq + rr) < P * rq + P + P := by
    rw [Nat.add_comm yr (P * rq + rr)]
    exact Nat.add_lt_add (Nat.add_lt_add_left hrr (P * rq)) hyr
  have h2 : Int.ofNat P * y + Int.ofNat (yr + (P * rq + rr)) <
      Int.ofNat P * y + Int.ofNat (P * rq + P + P) :=
    int_add_lt_add_left (int_ofNat_lt_ofNat hn) _
  have h3 : Int.ofNat P * x < Int.ofNat P * y + Int.ofNat (P * rq + P + P) :=
    int_lt_of_le_of_lt (int_le_trans (int_le_add_ofNat_right _ xr) h) h2
  apply int_lt_of_ofNat_mul_lt_mul P
  rw [int_mul_add]
  exact h3

/-- **The 17.2 shift enclosure.** With floor decompositions `c = P·cq + cr`, `r = P·rq + rr`,
    `K = P·kq + kr` (remainders in `[0, P)`) and `K ∈ [c − r, c + r]`, the shifted tracked value
    `⟨cq, rq + 2⟩` contains `kq = ⌊K / P⌋`. -/
theorem shift_encloses (P : Nat) (c K cq kq : Int) (cr kr r rq rr : Nat)
    (hc : c = Int.ofNat P * cq + Int.ofNat cr) (hcr : cr < P)
    (hk : K = Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P)
    (hr : r = P * rq + rr) (hrr : rr < P)
    (hlo : c ≤ K + Int.ofNat r) (hhi : K ≤ c + Int.ofNat r) :
    tvContains ⟨cq, rq + 2⟩ kq := by
  subst hc hk hr
  exact ⟨int_le_of_lt (shift_side P kq cq kr cr rq rr hcr hrr hhi),
         int_le_of_lt (shift_side P cq kq cr kr rq rr hkr hrr hlo)⟩

/-- Floor by `P` reflects strict order: `⌊b/P⌋ < ⌊a/P⌋ → b < a`. -/
theorem shift_floor_strict_mono (P : Nat) (a b qa qb : Int) (ra rb : Nat)
    (ha : a = Int.ofNat P * qa + Int.ofNat ra)
    (hb : b = Int.ofNat P * qb + Int.ofNat rb) (hrb : rb < P) (h : qb < qa) : b < a := by
  subst ha hb
  have h1 : Int.ofNat P * qb + Int.ofNat rb < Int.ofNat P * qb + Int.ofNat P :=
    int_add_lt_add_left (int_ofNat_lt_ofNat hrb) _
  have hP : Int.ofNat P * qb + Int.ofNat P = Int.ofNat P * (qb + 1) := by
    rw [int_mul_add, int_mul_comm (Int.ofNat P) 1, Int.one_mul]
  rw [hP] at h1
  -- `qb < qa` is `qb + 1 ≤ qa` by definition.
  have h2 : Int.ofNat P * (qb + 1) ≤ Int.ofNat P * qa := int_ofNat_mul_le_mul P h
  exact int_lt_of_lt_of_le h1 (int_le_trans h2 (int_le_add_ofNat_right _ ra))

/-- Interval comparison is sound against any enclosed values. -/
theorem intervalLt_of_contains {x y : TrackedVal} {zx zy : Int}
    (hx : tvContains x zx) (hy : tvContains y zy) (h : intervalLt x y) : zx < zy := by
  -- `zx + y.err ≤ x.val + x.err + y.err < y.val ≤ zy + y.err`.
  have h1 : zx + Int.ofNat y.err ≤ x.val + Int.ofNat x.err + Int.ofNat y.err :=
    int_add_le_add_right hx.1 _
  exact int_lt_of_add_lt_add_right (int_lt_of_lt_of_le (int_lt_of_le_of_lt h1 h) hy.2)

/-- **End to end.** Two docs with exact keys `Ka`, `Kb` (each in its unshifted interval) whose
    shifted intervals compare strictly under `intervalLt` have strictly ordered exact keys:
    every prune / sure-winner decision the `i64` trichotomy makes on shifted intervals is
    sound for the exact `i128` ranking. -/
theorem shifted_intervalLt_sound (P : Nat)
    (ca Ka cqa kqa cb Kb cqb kqb : Int) (cra kra ra rqa rra crb krb rb rqb rrb : Nat)
    (hca : ca = Int.ofNat P * cqa + Int.ofNat cra) (hcra : cra < P)
    (hka : Ka = Int.ofNat P * kqa + Int.ofNat kra) (hkra : kra < P)
    (hra : ra = P * rqa + rra) (hrra : rra < P)
    (hloa : ca ≤ Ka + Int.ofNat ra) (hhia : Ka ≤ ca + Int.ofNat ra)
    (hcb : cb = Int.ofNat P * cqb + Int.ofNat crb) (hcrb : crb < P)
    (hkb : Kb = Int.ofNat P * kqb + Int.ofNat krb) (hkrb : krb < P)
    (hrb : rb = P * rqb + rrb) (hrrb : rrb < P)
    (hlob : cb ≤ Kb + Int.ofNat rb) (hhib : Kb ≤ cb + Int.ofNat rb)
    (h : intervalLt ⟨cqb, rqb + 2⟩ ⟨cqa, rqa + 2⟩) : Kb < Ka :=
  shift_floor_strict_mono P Ka Kb kqa kqb kra krb hka hkb hkrb
    (intervalLt_of_contains
      (shift_encloses P cb Kb cqb kqb crb krb rb rqb rrb hcb hcrb hkb hkrb hrb hrrb hlob hhib)
      (shift_encloses P ca Ka cqa kqa cra kra ra rqa rra hca hcra hka hkra hra hrra hloa hhia)
      h)

end Ultrafine
