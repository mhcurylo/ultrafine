import Ultrafine.Spec.TopK
import Ultrafine.Guard.Keys

/-!
# Spec: Dot, L2 and hybrid keys, floor shift, lazy pruning

Stage 1 gives each document an interval `⟨v, e⟩` containing the exact dot `D`
(`Spec/Dot.lean`). The ranking key `K` is an exact `i128` function of `D` (larger is better):

* Dot:    `K = N·D`
* L2:     `K = (a·D − N·U)·N`, with `a = 2·N_q`. With the vectors scaled as `N_q·u_q` and
  `N·u_d`, `K = N_q²·U_q − ‖N_q·u_q − N·u_d‖²`, so larger is closer (`l2_key_is_distance`).
* Hybrid: `K = W·D + C·S`, with a per-document `S ≥ 0` known before the scan.

Here `N`, `U`, `a`, `W`, `C`, `S` are `Nat`. These are the Rust expressions in `IntMap::key`,
`IntMap::stage_rec` and `HybridMap` (`rust/src/engine/metric.rs`).

The key interval `[c − r, c + r]` does not fit `i64`, so the engine keeps the floor-shifted
interval `⟨c >> s, (r >> s) + 2⟩`. Floor division by `P = 2^s` is stated without division as
`c = P·cq + cr` with `0 ≤ cr < P`. The theorems below show:

1. the shifted interval contains the floored exact key,
2. the top-k certificate on the shifted intervals is sound for the exact keys,
3. the inner-loop lazy prune discards only documents strictly below a held key,
4. the shifted values fit `i64` with the engine's choice of shift.

The engine's per-document stage and skip are checked against `StepOk` (end of this file) by
`ultrafine-guard --mode metric` in `rust/tests/differential_lean.rs`.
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

A document may be skipped when `key(v + e) < cut·2^s`, where `cut` is at most `⌊K_held / P⌋` for
a document already held. The engine tests against `cut − 2`, the running shifted cutoff less the
slack of the radius `+ 2`: then it skips only documents that the accumulator would drop itself
(`Spec.lazy_skip_is_push`, `Spec/Streaming`), and the certificate does not depend on the skips.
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

/-! ## Engine step check (`ultrafine-guard --mode metric`)

`MetricKind` names the three keys. `StepOk` is what the engine must output for one document:
the floored centre, the floored radius plus `2`, and the strict skip decision. The checks use
no division (`toNat` of a difference stands in for the remainder), so they are exact on
unbounded `Int`.
-/

example (N : Nat) (d : Int) : (MetricKind.dot N).key d = Int.ofNat N * d := rfl
example (a N U : Nat) (d : Int) :
    (MetricKind.l2 a N U).key d = (Int.ofNat a * d - Int.ofNat N * Int.ofNat U) * Int.ofNat N :=
  rfl
example (W C S : Nat) (d : Int) :
    (MetricKind.hybrid W C S).key d = Int.ofNat W * d + Int.ofNat C * Int.ofNat S := rfl
example (N e : Nat) : (MetricKind.dot N).radius e = N * e := rfl
example (a N U e : Nat) : (MetricKind.l2 a N U).radius e = (a * e) * N := rfl
example (W C S e : Nat) : (MetricKind.hybrid W C S).radius e = W * e := rfl
example : MetricKind → Unit
  | .dot _ => ()
  | .l2 _ _ _ => ()
  | .hybrid _ _ _ => ()

example (P : Nat) (x q : Int) :
    FloorCert P x q ↔
      (x = Int.ofNat P * q + Int.ofNat (x - Int.ofNat P * q).toNat ∧
        (x - Int.ofNat P * q).toNat < P) := Iff.rfl
example (P r rq2 : Nat) :
    RadiusCert P r rq2 ↔
      (2 ≤ rq2 ∧ r = P * (rq2 - 2) + (r - P * (rq2 - 2)) ∧ r - P * (rq2 - 2) < P) := Iff.rfl

/-- `none` is the engine's empty-heap sentinel `i64::MIN`: nothing is skipped. -/
example (P : Nat) (ub : Int) : skipSpec P ub none = false := rfl
example (P : Nat) (ub cut : Int) :
    skipSpec P ub (some cut) = decide (ub < Int.ofNat P * (cut - 2)) := rfl

example (cq : Int) (rq2 : Nat) (skip : Bool) :
    (MetricStep.mk cq rq2 skip).cq = cq ∧ (MetricStep.mk cq rq2 skip).rq2 = rq2 ∧
      (MetricStep.mk cq rq2 skip).skip = skip := ⟨rfl, rfl, rfl⟩
example (st : MetricStep) : st = ⟨st.cq, st.rq2, st.skip⟩ := rfl

example (m : MetricKind) (s : Nat) (v : Int) (e : Nat) (cut : Option Int) (st : MetricStep) :
    StepOk m s v e cut st ↔
      (FloorCert (2 ^ s) (m.key v) st.cq ∧ RadiusCert (2 ^ s) (m.radius e) st.rq2 ∧
        st.skip = skipSpec (2 ^ s) (m.key (v + Int.ofNat e)) cut) := Iff.rfl

/-! ## Headline theorems: a checked step is sound

A step that passes `StepOk` meets the hypotheses of the enclosure and lazy-prune theorems
above. `P` here is `2 ^ s`.
-/

/-- A checked radius is `⌊r / P⌋ + 2`. -/
theorem radius_cert_spec {P r rq2 : Nat} (h : RadiusCert P r rq2) :
    ∃ rq rr : Nat, rq2 = rq + 2 ∧ r = P * rq + rr ∧ rr < P :=
  radiusCert_spec h

/-- Dot: a checked step's shifted interval contains `⌊N·D / P⌋`. -/
theorem dot_checked_step_encloses (P N : Nat) (v : Int) (e : Nat) (cq : Int) (rq2 : Nat)
    (hc : FloorCert P (Int.ofNat N * v) cq) (hr : RadiusCert P (N * e) rq2)
    (D : Int) (hD : tvContains ⟨v, e⟩ D) (kq : Int) (kr : Nat)
    (hk : Int.ofNat N * D = Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P) :
    TrackedVal.contains ⟨cq, rq2⟩ kq :=
  dot_step_encloses P N v e cq rq2 hc hr D hD kq kr hk hkr

/-- L2: a checked step's shifted interval contains `⌊(a·D − N·U)·N / P⌋`. -/
theorem l2_checked_step_encloses (P a N U : Nat) (v : Int) (e : Nat) (cq : Int) (rq2 : Nat)
    (hc : FloorCert P ((Int.ofNat a * v - Int.ofNat N * Int.ofNat U) * Int.ofNat N) cq)
    (hr : RadiusCert P ((a * e) * N) rq2)
    (D : Int) (hD : tvContains ⟨v, e⟩ D) (kq : Int) (kr : Nat)
    (hk : (Int.ofNat a * D - Int.ofNat N * Int.ofNat U) * Int.ofNat N =
      Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P) :
    TrackedVal.contains ⟨cq, rq2⟩ kq :=
  l2_step_encloses P a N U v e cq rq2 hc hr D hD kq kr hk hkr

/-- Hybrid: a checked step's shifted interval contains `⌊(W·D + C·S) / P⌋`. -/
theorem hybrid_checked_step_encloses (P W C S : Nat) (v : Int) (e : Nat) (cq : Int) (rq2 : Nat)
    (hc : FloorCert P (Int.ofNat W * v + Int.ofNat C * Int.ofNat S) cq)
    (hr : RadiusCert P (W * e) rq2)
    (D : Int) (hD : tvContains ⟨v, e⟩ D) (kq : Int) (kr : Nat)
    (hk : Int.ofNat W * D + Int.ofNat C * Int.ofNat S = Int.ofNat P * kq + Int.ofNat kr)
    (hkr : kr < P) :
    TrackedVal.contains ⟨cq, rq2⟩ kq :=
  hybrid_step_encloses P W C S v e cq rq2 hc hr D hD kq kr hk hkr

/-- Dot: a checked skip drops only a document strictly below a held key. -/
theorem dot_checked_skip (P N : Nat) (v : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int)
    (hs : skipSpec P ((MetricKind.dot N).key (v + Int.ofNat e)) (some cut) = true)
    (D : Int) (hD : tvContains ⟨v, e⟩ D)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    (MetricKind.dot N).key D < Kheld :=
  dot_skip_sound P N v e cut kq kr Kheld hs D hD hcut hK

/-- L2: a checked skip drops only a document strictly below a held key. -/
theorem l2_checked_skip (P a N U : Nat) (v : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int)
    (hs : skipSpec P ((MetricKind.l2 a N U).key (v + Int.ofNat e)) (some cut) = true)
    (D : Int) (hD : tvContains ⟨v, e⟩ D)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    (MetricKind.l2 a N U).key D < Kheld :=
  l2_skip_sound P a N U v e cut kq kr Kheld hs D hD hcut hK

/-- Hybrid: a checked skip drops only a document strictly below a held key. -/
theorem hybrid_checked_skip (P W C S : Nat) (v : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int)
    (hs : skipSpec P ((MetricKind.hybrid W C S).key (v + Int.ofNat e)) (some cut) = true)
    (D : Int) (hD : tvContains ⟨v, e⟩ D)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    (MetricKind.hybrid W C S).key D < Kheld :=
  hybrid_skip_sound P W C S v e cut kq kr Kheld hs D hD hcut hK

/-! ## Block test check (`ultrafine-guard --mode block`)

The scan drops a tile of documents on one key computed from bounds on the `(N, U)` of its block:
`lo ≤ N ≤ hi` and `N·U·N ≥ m`.
-/

example (lo hi : Nat) (k : Nat) :
    dotBlockKey lo hi (.ofNat k) = Int.ofNat hi * Int.ofNat k := rfl
example (lo hi : Nat) (k : Nat) :
    dotBlockKey lo hi (.negSucc k) = Int.ofNat lo * Int.negSucc k := rfl
example (a lo hi m : Nat) (d : Int) :
    l2BlockKey a lo hi m d = Int.ofNat a * dotBlockKey lo hi d - Int.ofNat m := rfl

example : BlockKind → Unit
  | .dot => ()
  | .l2 _ => ()
example (N U : Nat) : BlockKind.dot.doc N U = .dot N := rfl
example (a N U : Nat) : (BlockKind.l2 a).doc N U = .l2 a N U := rfl
example (lo hi m : Nat) (d : Int) : BlockKind.dot.key lo hi m d = dotBlockKey lo hi d := rfl
example (a lo hi m : Nat) (d : Int) : (BlockKind.l2 a).key lo hi m d = l2BlockKey a lo hi m d :=
  rfl

example (lo hi m : Nat) : BoundsCert lo hi m [] = True := rfl
example (lo hi m N U : Nat) (ds : List (Nat × Nat)) :
    BoundsCert lo hi m ((N, U) :: ds) =
      ((lo ≤ N ∧ N ≤ hi ∧ m ≤ N * U * N) ∧ BoundsCert lo hi m ds) := rfl
example (b : BlockKind) (s lo hi m : Nat) (d : Int) (cut : Option Int)
    (docs : List (Nat × Nat)) (skip : Bool) :
    BlockOk b s lo hi m d cut docs skip ↔
      (BoundsCert lo hi m docs ∧ skip = skipSpec (2 ^ s) (b.key lo hi m d) cut) := Iff.rfl

/-- A checked block drop skips each of its documents at every dot `x ≤ d`. -/
theorem block_checked_skip {b : BlockKind} {s lo hi m : Nat} {d cut : Int}
    {docs : List (Nat × Nat)} (h : BlockOk b s lo hi m d (some cut) docs true)
    {doc : Nat × Nat} (hd : Mem doc docs) {x : Int} (hx : x ≤ d) :
    skipSpec (2 ^ s) ((b.doc doc.1 doc.2).key x) (some cut) = true :=
  blockOk_skips h hd hx

/-- A checked step that skips has a shifted upper end strictly below `cut`. -/
theorem lazy_skip_drops_push (m : MetricKind) (s : Nat) (v : Int) (e : Nat) (cut : Int)
    (st : MetricStep) (h : StepOk m s v e (some cut) st) (hs : st.skip = true) :
    st.cq + Int.ofNat st.rq2 < cut :=
  lazy_skip_implies_push_drop m s v e cut st h hs

/-- Any bound `ub` at or above `k` that skips implies `k` skips too. -/
theorem block_skip_sound {P : Nat} {k ub cut : Int} (hk : k ≤ ub)
    (h : skipSpec P ub (some cut) = true) : skipSpec P k (some cut) = true :=
  block_skip_implies_skip hk h

/-- A skip at `c` remains a skip at every higher cutoff `c'`. -/
theorem skip_monotone_in_cutoff {P : Nat} {ub c c' : Int} (hcc : c ≤ c')
    (h : skipSpec P ub (some c) = true) : skipSpec P ub (some c') = true :=
  skipSpec_later hcc h

/-- A checked block drop at `c` remains valid at every higher cutoff `c'`. -/
theorem block_drop_monotone_in_cutoff {b : BlockKind} {s lo hi m : Nat} {d c c' : Int}
    {docs : List (Nat × Nat)} (hcc : c ≤ c') (h : BlockOk b s lo hi m d (some c) docs true) :
    BlockOk b s lo hi m d (some c') docs true :=
  blockOk_later hcc h

/-! ## Hybrid tile test check (`ultrafine-guard --mode hybrid-block`) -/

example (W C sMax : Nat) (d : Int) :
    hybridBlockKey W C sMax d = Int.ofNat W * d + Int.ofNat C * Int.ofNat sMax := rfl
example (sMax : Nat) : SparseBoundsCert sMax [] = True := rfl
example (sMax S : Nat) (ss : List Nat) :
    SparseBoundsCert sMax (S :: ss) = (S ≤ sMax ∧ SparseBoundsCert sMax ss) := rfl
example (W C s sMax : Nat) (d : Int) (cut : Option Int) (scores : List Nat) (skip : Bool) :
    HybridBlockOk W C s sMax d cut scores skip ↔
      (SparseBoundsCert sMax scores ∧
        skip = skipSpec (2 ^ s) (hybridBlockKey W C sMax d) cut) := Iff.rfl

/-- A checked hybrid tile drop skips each of its documents at every dot `x ≤ d`. -/
theorem hybrid_block_checked_skip {W C s sMax : Nat} {d cut : Int} {scores : List Nat}
    (h : HybridBlockOk W C s sMax d (some cut) scores true)
    {S : Nat} (hS : Mem S scores) {x : Int} (hx : x ≤ d) :
    skipSpec (2 ^ s) ((MetricKind.hybrid W C S).key x) (some cut) = true :=
  hybridBlockOk_skips h hS hx

/-- A checked hybrid tile drop at `c` remains valid at every higher cutoff `c'`. -/
theorem hybrid_block_drop_monotone_in_cutoff {W C s sMax : Nat} {d c c' : Int}
    {scores : List Nat} (hcc : c ≤ c') (h : HybridBlockOk W C s sMax d (some c) scores true) :
    HybridBlockOk W C s sMax d (some c') scores true :=
  hybridBlockOk_later hcc h

/-! ## Merged block bounds (`BlockBound::over`) and per-doc `e_max` pre-skip -/

example (a b : Nat) : natMin a b = (if _ : a ≤ b then a else b) := rfl
example (a b : Nat) : natMax a b = (if _ : a ≤ b then b else a) := rfl
example (a b : Nat × Nat × Nat) :
    mergeBounds a b = (natMin a.1 b.1, natMax a.2.1 b.2.1, natMin a.2.2 b.2.2) := rfl
example (acc : Nat × Nat × Nat) : boundsOverAux acc [] = acc := rfl
example (acc b : Nat × Nat × Nat) (bs : List (Nat × Nat × Nat)) :
    boundsOverAux acc (b :: bs) = boundsOverAux (mergeBounds acc b) bs := rfl
example : AllBlocksOk [] = True := rfl
example (b : Nat × Nat × Nat) (ds : List (Nat × Nat))
    (bs : List ((Nat × Nat × Nat) × List (Nat × Nat))) :
    AllBlocksOk ((b, ds) :: bs) = (BoundsCert b.1 b.2.1 b.2.2 ds ∧ AllBlocksOk bs) := rfl
example : blocksDocs [] = [] := rfl
example (b : Nat × Nat × Nat) (ds : List (Nat × Nat))
    (bs : List ((Nat × Nat × Nat) × List (Nat × Nat))) :
    blocksDocs ((b, ds) :: bs) = ds ++ blocksDocs bs := rfl

/-- `BlockBound::over`: merging valid per-block bounds yields valid bounds over the union of all
    blocks' documents (supporting filtered scans over arbitrary subsets). -/
theorem block_over_covers (b0 : Nat × Nat × Nat) (ds0 : List (Nat × Nat))
    (bs : List ((Nat × Nat × Nat) × List (Nat × Nat)))
    (h0 : BoundsCert b0.1 b0.2.1 b0.2.2 ds0) (hbs : AllBlocksOk bs) :
    let r := boundsOverAux b0 (bs.map Prod.fst)
    BoundsCert r.1 r.2.1 r.2.2 (ds0 ++ blocksDocs bs) :=
  boundsCert_over b0 ds0 bs h0 hbs

/-- Per-document `e_max` pre-skip (`IntMap::push_ids`): skipping with `eMax ≥ e` implies
    skipping with the document's own error `e`. -/
theorem skip_of_le_err (m : MetricKind) (P : Nat) (v cut : Int) {e eMax : Nat}
    (he : e ≤ eMax) (h : skipSpec P (m.key (v + Int.ofNat eMax)) (some cut) = true) :
    skipSpec P (m.key (v + Int.ofNat e)) (some cut) = true :=
  skipSpec_of_le_err m P v cut he h

/-! ## What the L2 key orders by

`crossSq a b qs rs = Σ (a·r − b·q)²`, the squared distance of `a·rs` and `b·qs`.
-/

example (a b : Int) (rs : List Int) : crossSq a b [] rs = 0 := rfl
example (a b q : Int) (qs : List Int) : crossSq a b (q :: qs) [] = 0 := rfl
example (a b q r : Int) (qs rs : List Int) :
    crossSq a b (q :: qs) (r :: rs) = (a * r - b * q) * (a * r - b * q) + crossSq a b qs rs := rfl
example : normSqInt [] = 0 := rfl
example (x : Int) (xs : List Int) : normSqInt (x :: xs) = x * x + normSqInt xs := rfl

/-- `K + ‖N·u_d − N_q·u_q‖² = N_q²·‖u_q‖²`, with `qs = u_q` and `rs = u_d`. The right side does not
    depend on the document. -/
theorem l2_key_is_distance (N Nq : Nat) {qs rs : List Int} (h : SameLen qs rs) :
    (MetricKind.l2 (2 * Nq) N (normSqNat rs)).key (exactDot qs rs) +
      crossSq (Int.ofNat N) (Int.ofNat Nq) qs rs =
      Int.ofNat Nq * Int.ofNat Nq * normSqInt qs :=
  l2_key_add_dist N Nq h

/-- For one query, a strictly larger L2 key is a strictly smaller distance, and equal keys are
    equal distances. -/
theorem l2_key_orders_by_distance (N1 N2 Nq : Nat) {qs r1 r2 : List Int} (h1 : SameLen qs r1)
    (h2 : SameLen qs r2) :
    (MetricKind.l2 (2 * Nq) N1 (normSqNat r1)).key (exactDot qs r1) <
        (MetricKind.l2 (2 * Nq) N2 (normSqNat r2)).key (exactDot qs r2) ↔
      crossSq (Int.ofNat N2) (Int.ofNat Nq) qs r2 < crossSq (Int.ofNat N1) (Int.ofNat Nq) qs r1 :=
  l2_key_order N1 N2 Nq h1 h2

/-! ## The engine's choice of shift

`IntMapSpec::build` and `HybridMapSpec::build` compute one `M` per query, `m.bound B` at the
largest `N`, `U` and `S` of the store, and shift by `bits(M) − 61`. In order: a Stage-1 interval
lies within `B = U + 2·e_max`; the key interval then lies within `M`; the shift takes `M` below
`2^s·2^61`; so both shifted ends lie in `(−2^61 − 4, 2^61 + 2)`.

That every squared norm is at most `U` (`u_sq_bound`), every error at most `e_max`, and
`M < 2^127` (`MapBounds::maps_fit`) are checked in Rust, not here.
-/

example (N B : Nat) : (MetricKind.dot N).bound B = N * B := rfl
example (a N U B : Nat) : (MetricKind.l2 a N U).bound B = a * N * B + N * N * U := rfl
example (W C S B : Nat) : (MetricKind.hybrid W C S).bound B = W * B + C * S := rfl

/-- The bound at the largest per-document values covers every document. -/
theorem dot_bound_covers {N N' : Nat} (h : N ≤ N') (B : Nat) :
    (MetricKind.dot N).bound B ≤ (MetricKind.dot N').bound B :=
  dot_bound_mono h B
theorem l2_bound_covers (a : Nat) {N N' U U' : Nat} (hN : N ≤ N') (hU : U ≤ U') (B : Nat) :
    (MetricKind.l2 a N U).bound B ≤ (MetricKind.l2 a N' U').bound B :=
  l2_bound_mono a hN hU B
theorem hybrid_bound_covers (W C : Nat) {S S' : Nat} (h : S ≤ S') (B : Nat) :
    (MetricKind.hybrid W C S).bound B ≤ (MetricKind.hybrid W C S').bound B :=
  hybrid_bound_mono W C h B

/-- `|⟨q, d⟩| ≤ U` when both squared norms are at most `U`. -/
theorem exact_dot_range {q d : List Int} {U : Nat} (h : SameLen q d) (hq : normSqNat q ≤ U)
    (hd : normSqNat d ≤ U) : (exactDot q d).natAbs ≤ U :=
  dot_abs_le h hq hd

/-- `|v| + e ≤ U + 2·E`, as two bounds, for an interval of radius `e ≤ E` that contains some
    `|D| ≤ U`. -/
theorem dot_interval_range {v D : Int} {e E U : Nat} (hD : tvContains ⟨v, e⟩ D)
    (hU : D.natAbs ≤ U) (hE : e ≤ E) : v + Int.ofNat e ≤ Int.ofNat (U + 2 * E) ∧
      Int.ofNat e ≤ v + Int.ofNat (U + 2 * E) :=
  stage1_range hD hU hE

/-- An exact key is at most `M` in absolute value, so it fits `i128` when `M < 2^127`. -/
theorem exact_key_range (m : MetricKind) {D : Int} {B : Nat} (h : D.natAbs ≤ B) :
    (m.key D).natAbs ≤ m.bound B :=
  m.key_abs_le h

/-- `b` is the bit length of `M`; the subtraction saturates at `0`, as in the engine. -/
theorem engine_shift_suffices {M b : Nat} (h : M < 2 ^ b) : M < 2 ^ (b - 61) * 2 ^ 61 :=
  shift_choice h

/-- Both ends of a checked step's shifted interval fit `i64`. -/
theorem checked_step_fits_i64 (m : MetricKind) {s B e rq2 : Nat} {v cq : Int}
    (hhi : v + Int.ofNat e ≤ Int.ofNat B) (hlo : Int.ofNat e ≤ v + Int.ofNat B)
    (hM : m.bound B < 2 ^ s * 2 ^ 61) (hc : FloorCert (2 ^ s) (m.key v) cq)
    (hr : RadiusCert (2 ^ s) (m.radius e) rq2) :
    cq + Int.ofNat rq2 < Int.ofNat (2 ^ 61 + 2) ∧ Int.ofNat rq2 < cq + Int.ofNat (2 ^ 61 + 4) :=
  m.step_fits hhi hlo hM hc hr

/-- Cosine (identity map): for `dim ≤ 2^24` (`MAX_DIM`), `|D| ≤ dim · 2^30`, and `e ≤ 2^49`,
    both endpoints `v ± e` lie in `[-2^55, 2^55]`, inside `i64`. -/
theorem cosine_fits_i64 {v D : Int} {e dim : Nat}
    (hD : tvContains ⟨v, e⟩ D) (hDim : dim ≤ 2 ^ 24)
    (hDot : D.natAbs ≤ dim * 2 ^ 30) (hErr : e ≤ 2 ^ 49) :
    -Int.ofNat (2 ^ 55) ≤ v - Int.ofNat e ∧ v + Int.ofNat e ≤ Int.ofNat (2 ^ 55) :=
  cosine_interval_fits_i64 hD hDim hDot hErr

end Ultrafine.Spec
