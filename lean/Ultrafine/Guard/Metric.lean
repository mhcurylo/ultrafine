import Ultrafine.Arith.Int
import Ultrafine.Guard.Interval
import Ultrafine.Guard.Shift
import Ultrafine.Guard.TopK

/-!
# The integer Dot / L2 maps preserve containment

Stage 1 certifies the exact dot `D = ⟨u_q, u_d⟩` inside `⟨v, e⟩`. The engine
(`rust/src/engine/metric.rs`, `IntMap`) maps it to the exact ranking key:

* Dot: `K = N·D`, interval `⟨N·v, N·e⟩`;
* L2: `K = (a·D − N·U)·N` (`a = 2N_q`; the query term `N_q²U_q` is a per-query constant and is
  dropped), interval `⟨(a·v − N·U)·N, (a·e)·N⟩`. These are the Rust expressions verbatim.

Since `N, a ≥ 0` both maps are monotone in `D`, and:

* `dot_map_encloses` / `l2_map_encloses`: the mapped interval contains the mapped key, so with
  `shifted_intervalLt_sound` (`Guard/Shift.lean`) the `Guard/TopK.lean` trichotomy certifies Dot / L2
  exactly as it certifies cosine;
* `lazy_prune_sound`: for any `cut` at most the floored key of a held doc, the test
  `key(v + e) < cut·2^s` (lazy upper-bound pruning) only discards docs whose exact key is strictly
  below a key already held. The engine tests with `cut = cutoff − 2` (`skipSpec`,
  `Guard/MetricCheck.lean`), so that it skips only docs the accumulator would drop itself.

* `lazy_prune_floor_iff`: the test on the unshifted bound, `ub < cut·2^s`, is exactly the
  shifted test `⌊ub / 2^s⌋ < cut`.
* `metric_pruned_sound` / `metric_winners_sound`: end to end into `Guard/TopK.lean`. Run the
  trichotomy on the shifted intervals (`dot_shifted_contains` / `l2_shifted_contains` give the
  containment of the floored keys). Then a pruned doc has at least `k` docs with a strictly
  larger **exact** key, and a sure winner has at most `k` docs (itself included) with an exact
  key at least its own.

* `hybrid_map_encloses` / `hybrid_lazy_prune_sound` / `hybrid_shifted_contains`: the same for
  the exact linear hybrid key `W·D + C·S` (`HybridMap`), whose per-doc offset `C·S ≥ 0` is
  known before the scan.

* `shift_range`: with `|c| + r ≤ M < 2^s·2^61` (the engine's choice of `s`), the shifted
  interval `⟨c >> s, (r >> s) + 2⟩` has both endpoints in `(−2^61 − 4, 2^61 + 2)`, so the `i64`
  `StreamingTopK` never overflows.

Zero axioms; no `omega` / `simp`.
-/

namespace Ultrafine

/-- Scaling by a natural number maps tracked intervals to tracked intervals. -/
theorem tvContains_scale (N : Nat) {x : TrackedVal} {z : Int} (h : tvContains x z) :
    tvContains ⟨Int.ofNat N * x.val, N * x.err⟩ (Int.ofNat N * z) := by
  have h1 := int_ofNat_mul_le_mul N h.1
  have h2 := int_ofNat_mul_le_mul N h.2
  rw [int_mul_add] at h1 h2
  exact ⟨h1, h2⟩

/-- Adding a constant shifts the interval with the value. -/
theorem tvContains_add_const (k : Int) {x : TrackedVal} {z : Int} (h : tvContains x z) :
    tvContains ⟨x.val + k, x.err⟩ (z + k) := by
  have h1 := int_add_le_add_right h.1 k
  have h2 := int_add_le_add_right h.2 k
  rw [int_add_assoc, int_add_comm (Int.ofNat x.err) k, ← int_add_assoc] at h1 h2
  exact ⟨h1, h2⟩

/-- Dot: `⟨N·v, N·e⟩` contains `N·D`. -/
theorem dot_map_encloses (N : Nat) (v D : Int) (e : Nat) (h : tvContains ⟨v, e⟩ D) :
    tvContains ⟨Int.ofNat N * v, N * e⟩ (Int.ofNat N * D) :=
  tvContains_scale N h

/-- L2: `⟨(a·v − N·U)·N, (a·e)·N⟩` contains `(a·D − N·U)·N`. -/
theorem l2_map_encloses (a N U : Nat) (v D : Int) (e : Nat) (h : tvContains ⟨v, e⟩ D) :
    tvContains
      ⟨(Int.ofNat a * v - Int.ofNat N * Int.ofNat U) * Int.ofNat N, (a * e) * N⟩
      ((Int.ofNat a * D - Int.ofNat N * Int.ofNat U) * Int.ofNat N) := by
  have h3 := tvContains_scale N
    (tvContains_add_const (-(Int.ofNat N * Int.ofNat U)) (tvContains_scale a h))
  rw [int_mul_comm _ (Int.ofNat N), int_mul_comm _ (Int.ofNat N), Nat.mul_comm (a * e) N]
  exact h3

/-- The L2 key is monotone in the dot. -/
theorem l2_key_mono (a N U : Nat) {D D' : Int} (h : D ≤ D') :
    (Int.ofNat a * D - Int.ofNat N * Int.ofNat U) * Int.ofNat N ≤
      (Int.ofNat a * D' - Int.ofNat N * Int.ofNat U) * Int.ofNat N := by
  rw [int_mul_comm _ (Int.ofNat N), int_mul_comm _ (Int.ofNat N)]
  exact int_ofNat_mul_le_mul N
    (int_add_le_add_right (int_ofNat_mul_le_mul a h) (-(Int.ofNat N * Int.ofNat U)))

/-- Lazy pruning, generic form: if a doc's exact key is at most `ub`, `ub < P·cut`, and
    `cut ≤ ⌊K_held / P⌋` for some held key (the running cutoff is a shifted lower bound of a
    held doc, `shift_encloses` (`Guard/Shift.lean`)), the doc's key is strictly below `K_held`. -/
theorem lazy_prune_sound (P : Nat) (k ub cut kq : Int) (kr : Nat) (Kheld : Int)
    (hk : k ≤ ub) (hub : ub < Int.ofNat P * cut) (hcut : cut ≤ kq)
    (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) : k < Kheld := by
  subst hK
  exact int_lt_of_le_of_lt hk
    (int_lt_of_lt_of_le hub
      (int_le_trans (int_ofNat_mul_le_mul P hcut) (int_le_add_ofNat_right _ kr)))

/-- Lazy pruning for L2: `ub = key(v + e)`. The engine's `cut` is its running cutoff less 2. -/
theorem l2_lazy_prune_sound (P a N U : Nat) (v D : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int) (hD : tvContains ⟨v, e⟩ D)
    (hub : (Int.ofNat a * (v + Int.ofNat e) - Int.ofNat N * Int.ofNat U) * Int.ofNat N <
      Int.ofNat P * cut)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    (Int.ofNat a * D - Int.ofNat N * Int.ofNat U) * Int.ofNat N < Kheld :=
  lazy_prune_sound P _ _ cut kq kr Kheld (l2_key_mono a N U hD.1) hub hcut hK

/-- Lazy pruning for Dot: `ub = N·(v + e)`. The engine's `cut` is its running cutoff less 2. -/
theorem dot_lazy_prune_sound (P N : Nat) (v D : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int) (hD : tvContains ⟨v, e⟩ D)
    (hub : Int.ofNat N * (v + Int.ofNat e) < Int.ofNat P * cut)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    Int.ofNat N * D < Kheld :=
  lazy_prune_sound P _ _ cut kq kr Kheld (int_ofNat_mul_le_mul N hD.1) hub hcut hK

theorem int_ofNat_le_ofNat {m n : Nat} (h : m ≤ n) : Int.ofNat m ≤ Int.ofNat n :=
  (int_le_iff _ _).mpr h

/-- The shift fits `i64`. With floor decompositions `c = P·cq + cr`, `r = P·rq + rr`
    and the engine's bound `|c| + r ≤ M < P·B` (as `c + r < P·B` and `r ≤ c + P·B`), the
    shifted interval satisfies `cq + rq < B` and `rq < cq + (B + 2)`: its upper end
    `cq + (rq + 2)` is at most `B + 1` and its lower end `cq − (rq + 2)` above `−(B + 4)`.
    The engine takes `P = 2^s`, `B = 2^61` (`s = bitlen(M) − 61`), well inside `i64`. -/
theorem shift_range (P B : Nat) (hP : 0 < P) (c cq : Int) (cr r rq rr : Nat)
    (hc : c = Int.ofNat P * cq + Int.ofNat cr) (hcr : cr < P) (hr : r = P * rq + rr)
    (hhi : c + Int.ofNat r < Int.ofNat (P * B)) (hlo : Int.ofNat r ≤ c + Int.ofNat (P * B)) :
    cq + Int.ofNat rq < Int.ofNat B ∧ Int.ofNat rq < cq + Int.ofNat (B + 2) := by
  subst hc hr
  constructor
  · have h1 : Int.ofNat P * (cq + Int.ofNat rq) ≤
        Int.ofNat P * cq + Int.ofNat cr + Int.ofNat (P * rq + rr) := by
      rw [int_mul_add, int_add_assoc, int_ofNat_add]
      have hn : P * rq ≤ cr + (P * rq + rr) :=
        Nat.le_trans (Nat.le_add_right (P * rq) rr) (Nat.le_add_left _ cr)
      exact int_add_le_add_left (int_ofNat_le_ofNat hn) _
    have h2 : Int.ofNat P * (cq + Int.ofNat rq) < Int.ofNat P * Int.ofNat B :=
      int_lt_of_le_of_lt h1 hhi
    exact int_lt_of_ofNat_mul_lt_mul P h2
  · have h : Int.ofNat P * Int.ofNat rq + Int.ofNat rr ≤
        Int.ofNat P * cq + Int.ofNat cr + Int.ofNat (P * B + 0) := hlo
    exact shift_side P (Int.ofNat rq) cq rr cr B 0 hcr hP h

/-! ## Floor form of the lazy prune, and the end-to-end certificate -/

/-- With `ub = P·uq + ur` (`0 ≤ ur < P`, so `uq = ⌊ub / P⌋`), `ub < P·cut ↔ uq < cut`: a
    test `ub < cut << s` is exactly `⌊ub / 2^s⌋ < cut`. The engine's `cut` is its cutoff less 2. -/
theorem lazy_prune_floor_iff (P : Nat) (ub uq cut : Int) (ur : Nat)
    (hub : ub = Int.ofNat P * uq + Int.ofNat ur) (hur : ur < P) :
    ub < Int.ofNat P * cut ↔ uq < cut := by
  constructor
  · intro h
    cases int_lt_or_ge uq cut with
    | inl hlt => exact hlt
    | inr hge =>
      rw [hub] at h
      exact absurd (int_lt_of_le_of_lt (int_le_trans (int_ofNat_mul_le_mul P hge)
        (int_le_add_ofNat_right _ ur)) h) (int_lt_irrefl _)
  · intro h
    have h1 := shift_floor_strict_mono P (Int.ofNat P * cut + Int.ofNat 0) ub cut uq 0 ur rfl
      hub hur h
    have h0 : Int.ofNat P * cut + Int.ofNat 0 = Int.ofNat P * cut := int_add_zero _
    rw [h0] at h1
    exact h1

/-- Dot, shifted: `⟨⌊N·v / P⌋, ⌊N·e / P⌋ + 2⟩` contains `⌊N·D / P⌋`. -/
theorem dot_shifted_contains (P N : Nat) (v D : Int) (e : Nat) (hD : tvContains ⟨v, e⟩ D)
    (cq kq : Int) (cr kr rq rr : Nat)
    (hc : Int.ofNat N * v = Int.ofNat P * cq + Int.ofNat cr) (hcr : cr < P)
    (hk : Int.ofNat N * D = Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P)
    (hr : N * e = P * rq + rr) (hrr : rr < P) :
    TrackedVal.contains ⟨cq, rq + 2⟩ kq :=
  have h := dot_map_encloses N v D e hD
  shift_encloses P _ _ cq kq cr kr (N * e) rq rr hc hcr hk hkr hr hrr h.2 h.1

/-- L2, shifted: the same for `c = (a·v − N·U)·N`, `r = (a·e)·N`, `K = (a·D − N·U)·N`. -/
theorem l2_shifted_contains (P a N U : Nat) (v D : Int) (e : Nat) (hD : tvContains ⟨v, e⟩ D)
    (cq kq : Int) (cr kr rq rr : Nat)
    (hc : (Int.ofNat a * v - Int.ofNat N * Int.ofNat U) * Int.ofNat N =
      Int.ofNat P * cq + Int.ofNat cr) (hcr : cr < P)
    (hk : (Int.ofNat a * D - Int.ofNat N * Int.ofNat U) * Int.ofNat N =
      Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P)
    (hr : (a * e) * N = P * rq + rr) (hrr : rr < P) :
    TrackedVal.contains ⟨cq, rq + 2⟩ kq :=
  have h := l2_map_encloses a N U v D e hD
  shift_encloses P _ _ cq kq cr kr ((a * e) * N) rq rr hc hcr hk hkr hr hrr h.2 h.1

/-! ## The exact linear hybrid (`HybridMap`)

Key `K = W·D + C·S` (`W = w_d`, `C = w_s·S_REF²`, `S ≥ 0` the doc's exact sparse score, known
before the scan); interval `⟨W·v + C·S, W·e⟩`, the Rust expressions verbatim. -/

/-- Hybrid: `⟨W·v + C·S, W·e⟩` contains `W·D + C·S`. -/
theorem hybrid_map_encloses (W C S : Nat) (v D : Int) (e : Nat) (h : tvContains ⟨v, e⟩ D) :
    tvContains ⟨Int.ofNat W * v + Int.ofNat C * Int.ofNat S, W * e⟩
      (Int.ofNat W * D + Int.ofNat C * Int.ofNat S) :=
  tvContains_add_const (Int.ofNat C * Int.ofNat S) (tvContains_scale W h)

/-- The hybrid key is monotone in the dot. -/
theorem hybrid_key_mono (W C S : Nat) {D D' : Int} (h : D ≤ D') :
    Int.ofNat W * D + Int.ofNat C * Int.ofNat S ≤ Int.ofNat W * D' + Int.ofNat C * Int.ofNat S :=
  int_add_le_add_right (int_ofNat_mul_le_mul W h) _

/-- Lazy pruning for the hybrid as the engine runs it: `ub = W·(v + e) + C·S`. -/
theorem hybrid_lazy_prune_sound (P W C S : Nat) (v D : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int) (hD : tvContains ⟨v, e⟩ D)
    (hub : Int.ofNat W * (v + Int.ofNat e) + Int.ofNat C * Int.ofNat S < Int.ofNat P * cut)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    Int.ofNat W * D + Int.ofNat C * Int.ofNat S < Kheld :=
  lazy_prune_sound P _ _ cut kq kr Kheld (hybrid_key_mono W C S hD.1) hub hcut hK

/-- Hybrid, shifted: `⟨⌊(W·v + C·S) / P⌋, ⌊W·e / P⌋ + 2⟩` contains `⌊(W·D + C·S) / P⌋`. -/
theorem hybrid_shifted_contains (P W C S : Nat) (v D : Int) (e : Nat)
    (hD : tvContains ⟨v, e⟩ D) (cq kq : Int) (cr kr rq rr : Nat)
    (hc : Int.ofNat W * v + Int.ofNat C * Int.ofNat S = Int.ofNat P * cq + Int.ofNat cr)
    (hcr : cr < P)
    (hk : Int.ofNat W * D + Int.ofNat C * Int.ofNat S = Int.ofNat P * kq + Int.ofNat kr)
    (hkr : kr < P) (hr : W * e = P * rq + rr) (hrr : rr < P) :
    TrackedVal.contains ⟨cq, rq + 2⟩ kq :=
  have h := hybrid_map_encloses W C S v D e hD
  shift_encloses P _ _ cq kq cr kr (W * e) rq rr hc hcr hk hkr hr hrr h.2 h.1

/-- `floors` are the floor quotients of the exact `keys` by `P`: `K = P·kq + kr`, `kr < P`. -/
inductive FloorOf (P : Nat) : List Int → List Int → Prop
  | nil : FloorOf P [] []
  | cons {K kq : Int} {kr : Nat} {ks qs : List Int} :
      K = Int.ofNat P * kq + Int.ofNat kr → kr < P → FloorOf P ks qs →
      FloorOf P (K :: ks) (kq :: qs)

/-- The floor of the key at index `j` sits at index `j` of `floors`. -/
theorem floorOf_at (P : Nat) {keys floors : List Int} (hf : FloorOf P keys floors) :
    ∀ {j : Nat} {K : Int}, AtIdx keys j K →
      ∃ q r, AtIdx floors j q ∧ K = Int.ofNat P * q + Int.ofNat r ∧ r < P := by
  induction hf with
  | nil => intro j K h; cases h
  | @cons K0 kq kr ks qs hK hkr hrest ih =>
    intro j K h
    cases h with
    | zero => exact ⟨kq, kr, AtIdx.zero, hK, hkr⟩
    | succ h' =>
      cases ih h' with
      | intro q hq =>
        cases hq with
        | intro r hr => exact ⟨q, r, AtIdx.succ hr.1, hr.2⟩

/-- A floored key above `⌊Kj / P⌋` comes from an exact key above `Kj`. -/
theorem countTrueGt_floor_le (P : Nat) {keys floors : List Int} (hf : FloorOf P keys floors)
    {Kj qj : Int} {rj : Nat} (hj : Kj = Int.ofNat P * qj + Int.ofNat rj) (hrj : rj < P) :
    countTrueGt qj floors ≤ countTrueGt Kj keys := by
  induction hf with
  | nil => exact Nat.le_refl 0
  | @cons K kq kr ks qs hK hkr hrest ih =>
    unfold countTrueGt
    cases (inferInstance : Decidable (qj < kq)) with
    | isTrue hlt =>
      rw [dite_eq_left hlt, dite_eq_left (shift_floor_strict_mono P K Kj kq qj kr rj hK hj hrj hlt)]
      exact Nat.succ_le_succ ih
    | isFalse hn =>
      rw [dite_eq_right hn]
      cases (inferInstance : Decidable (Kj < K)) with
      | isTrue hlt =>
        rw [dite_eq_left hlt]
        exact Nat.le_trans ih (Nat.le_succ _)
      | isFalse hn2 =>
        rw [dite_eq_right hn2]
        exact ih

/-- An exact key at least `Ki` has a floor at least `⌊Ki / P⌋`. -/
theorem countTrueGe_le_floor (P : Nat) {keys floors : List Int} (hf : FloorOf P keys floors)
    {Ki qi : Int} {ri : Nat} (hi : Ki = Int.ofNat P * qi + Int.ofNat ri) :
    countTrueGe Ki keys ≤ countTrueGe qi floors := by
  induction hf with
  | nil => exact Nat.le_refl 0
  | @cons K kq kr ks qs hK hkr hrest ih =>
    unfold countTrueGe
    cases (inferInstance : Decidable (Ki ≤ K)) with
    | isTrue hge =>
      have hq : qi ≤ kq := by
        cases int_lt_or_ge kq qi with
        | inl hlt =>
          exact absurd (int_lt_of_lt_of_le
            (shift_floor_strict_mono P Ki K qi kq ri kr hi hK hkr hlt) hge) (int_lt_irrefl _)
        | inr h => exact h
      rw [dite_eq_left hge, dite_eq_left hq]
      exact Nat.succ_le_succ ih
    | isFalse hn =>
      rw [dite_eq_right hn]
      cases (inferInstance : Decidable (qi ≤ kq)) with
      | isTrue h =>
        rw [dite_eq_left h]
        exact Nat.le_trans ih (Nat.le_succ _)
      | isFalse h =>
        rw [dite_eq_right h]
        exact ih

/-- End to end, prune. The `i64` trichotomy runs on the shifted intervals `scores`,
    which contain the floored keys. A doc it prunes is beaten, strictly on the exact `i128`
    keys, by at least `k` docs. -/
theorem metric_pruned_sound (P k : Nat) (scores : List TrackedVal) (keys floors : List Int)
    (hpw : PointwiseContains scores floors) (hf : FloorOf P keys floors)
    (j : Nat) (Kj : Int) (hat : AtIdx keys j Kj)
    (hnw : ¬ Mem j (certifyTopK k scores).sureWinners)
    (hnb : ¬ Mem j (certifyTopK k scores).boundary) :
    k ≤ countTrueGt Kj keys :=
  match floorOf_at P hf hat with
  | ⟨q, _, hq, hK, hr⟩ =>
    Nat.le_trans (certifyTopK_pruned_sound k scores floors hpw j q hq hnw hnb)
      (countTrueGt_floor_le P hf hK hr)

/-- End to end, sure winner. At most `k` docs (itself included) have an exact key
    at least a sure winner's. -/
theorem metric_winners_sound (P k : Nat) (scores : List TrackedVal) (keys floors : List Int)
    (hpw : PointwiseContains scores floors) (hf : FloorOf P keys floors)
    (i : Nat) (Ki : Int) (hat : AtIdx keys i Ki)
    (hmem : Mem i (certifyTopK k scores).sureWinners) :
    countTrueGe Ki keys ≤ k :=
  match floorOf_at P hf hat with
  | ⟨q, _, hq, hK, _⟩ =>
    Nat.le_trans (countTrueGe_le_floor P hf hK)
      (certifyTopK_winners_sound k scores floors hpw i q hq hmem)

end Ultrafine
