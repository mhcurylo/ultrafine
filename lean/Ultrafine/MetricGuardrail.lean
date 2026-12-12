import Ultrafine.IntArith
import Ultrafine.IntervalOrder
import Ultrafine.ShiftEnclosure

/-!
# Step 17.4: the integer Dot / L2 maps preserve containment

Stage 1 certifies the exact dot `D = ⟨u_q, u_d⟩` inside `⟨v, e⟩`. The engine
(`rust/src/engine.rs`, `IntMap`) maps it to the exact ranking key:

* Dot: `K = N·D`, interval `⟨N·v, N·e⟩`;
* L2: `K = (a·D − N·U)·N` (`a = 2N_q`; the query term `N_q²U_q` is a per-query constant and is
  dropped), interval `⟨(a·v − N·U)·N, (a·e)·N⟩`. These are the Rust expressions verbatim.

Since `N, a ≥ 0` both maps are monotone in `D`, and:

* `dot_map_encloses` / `l2_map_encloses`: the mapped interval contains the mapped key, so with
  `ShiftEnclosure.shifted_intervalLt_sound` the `TopKGuardrail` trichotomy certifies Dot / L2
  exactly as it certifies cosine;
* `lazy_prune_sound`: the hot-path test `key(v + e) < cutoff·2^s` (lazy upper-bound pruning)
  only discards docs whose exact key is strictly below a key already held.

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
    held doc, `ShiftEnclosure.shift_encloses`), the doc's key is strictly below `K_held`. -/
theorem lazy_prune_sound (P : Nat) (k ub cut kq : Int) (kr : Nat) (Kheld : Int)
    (hk : k ≤ ub) (hub : ub < Int.ofNat P * cut) (hcut : cut ≤ kq)
    (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) : k < Kheld := by
  subst hK
  exact int_lt_of_le_of_lt hk
    (int_lt_of_lt_of_le hub
      (int_le_trans (int_ofNat_mul_le_mul P hcut) (int_le_add_ofNat_right _ kr)))

/-- Lazy pruning for L2 as the engine runs it: `ub = key(v + e)`. -/
theorem l2_lazy_prune_sound (P a N U : Nat) (v D : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int) (hD : tvContains ⟨v, e⟩ D)
    (hub : (Int.ofNat a * (v + Int.ofNat e) - Int.ofNat N * Int.ofNat U) * Int.ofNat N <
      Int.ofNat P * cut)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    (Int.ofNat a * D - Int.ofNat N * Int.ofNat U) * Int.ofNat N < Kheld :=
  lazy_prune_sound P _ _ cut kq kr Kheld (l2_key_mono a N U hD.1) hub hcut hK

/-- Lazy pruning for Dot as the engine runs it: `ub = N·(v + e)`. -/
theorem dot_lazy_prune_sound (P N : Nat) (v D : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int) (hD : tvContains ⟨v, e⟩ D)
    (hub : Int.ofNat N * (v + Int.ofNat e) < Int.ofNat P * cut)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    Int.ofNat N * D < Kheld :=
  lazy_prune_sound P _ _ cut kq kr Kheld (int_ofNat_mul_le_mul N hD.1) hub hcut hK

theorem int_ofNat_le_ofNat {m n : Nat} (h : m ≤ n) : Int.ofNat m ≤ Int.ofNat n :=
  (int_le_iff _ _).mpr h

/-- **The 17.2 shift fits `i64`.** With floor decompositions `c = P·cq + cr`, `r = P·rq + rr`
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

end Ultrafine
