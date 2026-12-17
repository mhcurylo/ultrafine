import Ultrafine.Spec.TopK

/-!
# Spec: Dot, L2 and hybrid keys, floor shift, lazy pruning

Stage 1 gives each document an interval `⟨v, e⟩` containing the exact dot `D`
(`Spec/Dot.lean`). The ranking key `K` is an exact `i128` function of `D` (larger is better):

* Dot:    `K = N·D`
* L2:     `K = (a·D − N·U)·N`, with `a = 2·N_q`. With the vectors scaled as `N_q·u_q` and
  `N·u_d`, `K = N_q²·U_q − ‖N_q·u_q − N·u_d‖²`, so larger is closer.
* Hybrid: `K = W·D + C·S`, with a per-document `S ≥ 0` known before the scan.

Here `N`, `U`, `a`, `W`, `C`, `S` are `Nat`. These are the Rust expressions in `IntMap::key`,
`IntMap::stage_rec` and `HybridMap` (`rust/src/engine/metric.rs`).

The key interval `[c − r, c + r]` does not fit `i64`, so the engine keeps the floor-shifted
interval `⟨c >> s, (r >> s) + 2⟩`. Floor division by `P = 2^s` is stated without division as
`c = P·cq + cr` with `0 ≤ cr < P`. The theorems below show:

1. the shifted interval contains the floored exact key,
2. the top-k certificate on the shifted intervals is sound for the exact keys,
3. the inner-loop lazy prune discards only documents strictly below a held key,
4. the shifted values fit `i64`.

None of these is differentially tested against `ultrafine-guard`; see `Spec.lean`.
-/

namespace Ultrafine.Spec

/-! ## `FloorOf P keys floors`: `floors[i] = ⌊keys[i] / P⌋`

```
inductive FloorOf (P : Nat) : List Int → List Int → Prop
  | nil  : FloorOf P [] []
  | cons : K = Int.ofNat P * kq + Int.ofNat kr → kr < P → FloorOf P ks qs →
           FloorOf P (K :: ks) (kq :: qs)
```

With `P = 0` only `nil` is inhabited (`kr < 0` is false), so every theorem below about a
non-empty list is vacuous for `P = 0`. The engine uses `P = 2^s ≥ 1`.
-/

example (P : Nat) : FloorOf P [] [] := FloorOf.nil
example (P : Nat) {K kq : Int} {kr : Nat} {ks qs : List Int}
    (hK : K = Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P) (h : FloorOf P ks qs) :
    FloorOf P (K :: ks) (kq :: qs) := FloorOf.cons hK hkr h
example {P : Nat} {ks qs : List Int} : FloorOf P ks qs → True
  | .nil => trivial
  | .cons _ _ _ => trivial

/-! ## Headline theorems: the shifted interval contains the floored key -/

/-- Dot: `⟨⌊N·v / P⌋, ⌊N·e / P⌋ + 2⟩` contains `⌊N·D / P⌋`. -/
theorem dot_shifted_encloses (P N : Nat) (v D : Int) (e : Nat) (hD : tvContains ⟨v, e⟩ D)
    (cq kq : Int) (cr kr rq rr : Nat)
    (hc : Int.ofNat N * v = Int.ofNat P * cq + Int.ofNat cr) (hcr : cr < P)
    (hk : Int.ofNat N * D = Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P)
    (hr : N * e = P * rq + rr) (hrr : rr < P) :
    TrackedVal.contains ⟨cq, rq + 2⟩ kq :=
  dot_shifted_contains P N v D e hD cq kq cr kr rq rr hc hcr hk hkr hr hrr

/-- L2: the same for `c = (a·v − N·U)·N`, `r = (a·e)·N`, `K = (a·D − N·U)·N`. -/
theorem l2_shifted_encloses (P a N U : Nat) (v D : Int) (e : Nat) (hD : tvContains ⟨v, e⟩ D)
    (cq kq : Int) (cr kr rq rr : Nat)
    (hc : (Int.ofNat a * v - Int.ofNat N * Int.ofNat U) * Int.ofNat N =
      Int.ofNat P * cq + Int.ofNat cr) (hcr : cr < P)
    (hk : (Int.ofNat a * D - Int.ofNat N * Int.ofNat U) * Int.ofNat N =
      Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P)
    (hr : (a * e) * N = P * rq + rr) (hrr : rr < P) :
    TrackedVal.contains ⟨cq, rq + 2⟩ kq :=
  l2_shifted_contains P a N U v D e hD cq kq cr kr rq rr hc hcr hk hkr hr hrr

/-- Hybrid: the same for `c = W·v + C·S`, `r = W·e`, `K = W·D + C·S`. -/
theorem hybrid_shifted_encloses (P W C S : Nat) (v D : Int) (e : Nat)
    (hD : tvContains ⟨v, e⟩ D) (cq kq : Int) (cr kr rq rr : Nat)
    (hc : Int.ofNat W * v + Int.ofNat C * Int.ofNat S = Int.ofNat P * cq + Int.ofNat cr)
    (hcr : cr < P)
    (hk : Int.ofNat W * D + Int.ofNat C * Int.ofNat S = Int.ofNat P * kq + Int.ofNat kr)
    (hkr : kr < P) (hr : W * e = P * rq + rr) (hrr : rr < P) :
    TrackedVal.contains ⟨cq, rq + 2⟩ kq :=
  hybrid_shifted_contains P W C S v D e hD cq kq cr kr rq rr hc hcr hk hkr hr hrr

/-! ## Headline theorems: certificate on shifted intervals, statement on exact keys

`scores` are the shifted intervals, `floors` the floored exact keys, `keys` the exact keys.
The conclusions count over `keys`, so they hold for the `i128` ranking, not the shifted one.
-/

/-- A pruned document has at least `k` documents with a strictly larger exact key. -/
theorem metric_topk_pruned_sound (P k : Nat) (scores : List TrackedVal) (keys floors : List Int)
    (hpw : PointwiseContains scores floors) (hf : FloorOf P keys floors)
    (j : Nat) (Kj : Int) (hat : AtIdx keys j Kj)
    (hnw : ¬ Mem j (certifyTopK k scores).sureWinners)
    (hnb : ¬ Mem j (certifyTopK k scores).boundary) :
    k ≤ countTrueGt Kj keys :=
  metric_pruned_sound P k scores keys floors hpw hf j Kj hat hnw hnb

/-- A sure winner has at most `k` documents, itself included, with an exact key `≥` its own. -/
theorem metric_topk_winners_sound (P k : Nat) (scores : List TrackedVal) (keys floors : List Int)
    (hpw : PointwiseContains scores floors) (hf : FloorOf P keys floors)
    (i : Nat) (Ki : Int) (hat : AtIdx keys i Ki)
    (hmem : Mem i (certifyTopK k scores).sureWinners) :
    countTrueGe Ki keys ≤ k :=
  metric_winners_sound P k scores keys floors hpw hf i Ki hat hmem

/-- No document in the exact-key top `k` is pruned. -/
theorem metric_topk_tie_class_complete (P k : Nat) (scores : List TrackedVal)
    (keys floors : List Int)
    (hpw : PointwiseContains scores floors) (hf : FloorOf P keys floors)
    (i : Nat) (Ki : Int) (hat : AtIdx keys i Ki) (hgt : countTrueGt Ki keys < k) :
    Mem i (certifyTopK k scores).sureWinners ∨ Mem i (certifyTopK k scores).boundary :=
  metric_tie_class_complete P k scores keys floors hpw hf i Ki hat hgt

/-- A member of an exact-key tie straddling position `k` is a boundary document. -/
theorem metric_topk_tie_class_survives (P k : Nat) (scores : List TrackedVal)
    (keys floors : List Int)
    (hpw : PointwiseContains scores floors) (hf : FloorOf P keys floors)
    (i : Nat) (Ki : Int) (hat : AtIdx keys i Ki)
    (hge : k + 1 ≤ countTrueGe Ki keys) (hgt : countTrueGt Ki keys < k) :
    ¬ Mem i (certifyTopK k scores).sureWinners ∧ Mem i (certifyTopK k scores).boundary :=
  metric_tie_class_survives P k scores keys floors hpw hf i Ki hat hge hgt

/-! ## Headline theorems: lazy pruning in the scan loop

The engine skips a document when `key(v + e) < cut·2^s`. Here `cut` is the running shifted
cutoff, and it is at most `⌊K_held / P⌋` for a document already held.
-/

/-- The unshifted test is the shifted test: `ub < P·cut ↔ ⌊ub / P⌋ < cut`. -/
theorem lazy_prune_is_floor_test (P : Nat) (ub uq cut : Int) (ur : Nat)
    (hub : ub = Int.ofNat P * uq + Int.ofNat ur) (hur : ur < P) :
    ub < Int.ofNat P * cut ↔ uq < cut :=
  lazy_prune_floor_iff P ub uq cut ur hub hur

/-- Dot: a skipped document's exact key is strictly below a held key. -/
theorem dot_lazy_prune (P N : Nat) (v D : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int) (hD : tvContains ⟨v, e⟩ D)
    (hub : Int.ofNat N * (v + Int.ofNat e) < Int.ofNat P * cut)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    Int.ofNat N * D < Kheld :=
  dot_lazy_prune_sound P N v D e cut kq kr Kheld hD hub hcut hK

/-- L2: a skipped document's exact key is strictly below a held key. -/
theorem l2_lazy_prune (P a N U : Nat) (v D : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int) (hD : tvContains ⟨v, e⟩ D)
    (hub : (Int.ofNat a * (v + Int.ofNat e) - Int.ofNat N * Int.ofNat U) * Int.ofNat N <
      Int.ofNat P * cut)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    (Int.ofNat a * D - Int.ofNat N * Int.ofNat U) * Int.ofNat N < Kheld :=
  l2_lazy_prune_sound P a N U v D e cut kq kr Kheld hD hub hcut hK

/-- Hybrid: a skipped document's exact key is strictly below a held key. -/
theorem hybrid_lazy_prune (P W C S : Nat) (v D : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int) (hD : tvContains ⟨v, e⟩ D)
    (hub : Int.ofNat W * (v + Int.ofNat e) + Int.ofNat C * Int.ofNat S < Int.ofNat P * cut)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    Int.ofNat W * D + Int.ofNat C * Int.ofNat S < Kheld :=
  hybrid_lazy_prune_sound P W C S v D e cut kq kr Kheld hD hub hcut hK

/-! ## Headline theorem: `i64` range -/

/-- With `c + r < P·B` and `r ≤ c + P·B`, the shifted interval's ends satisfy
    `cq + rq < B` and `rq < cq + (B + 2)`. The engine takes `B = 2^61`, so both
    ends `cq ± (rq + 2)` lie in `(−2^61 − 4, 2^61 + 2)`. -/
theorem shifted_fits_i64 (P B : Nat) (hP : 0 < P) (c cq : Int) (cr r rq rr : Nat)
    (hc : c = Int.ofNat P * cq + Int.ofNat cr) (hcr : cr < P) (hr : r = P * rq + rr)
    (hhi : c + Int.ofNat r < Int.ofNat (P * B)) (hlo : Int.ofNat r ≤ c + Int.ofNat (P * B)) :
    cq + Int.ofNat rq < Int.ofNat B ∧ Int.ofNat rq < cq + Int.ofNat (B + 2) :=
  shift_range P B hP c cq cr r rq rr hc hcr hr hhi hlo

end Ultrafine.Spec
