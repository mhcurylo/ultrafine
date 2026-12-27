import Ultrafine.Guard.Metric

/-!
# Executable check of the engine's per-document metric step

For one document the engine (`rust/src/engine/metric.rs`) takes a Stage-1 dot interval
`⟨v, e⟩`, a shift `s` and the running cutoff `cut`, and produces the shifted key interval
`⟨c >> s, (r >> s) + 2⟩` and a lazy-prune decision `key(v + e) < (cut − 2)·2^s`. `ultrafine-guard
--mode metric` receives those three outputs and checks them against `StepOk`:

* `FloorCert`: the centre is `⌊c / 2^s⌋`, stated as `c = 2^s·cq + rem`, `rem < 2^s`;
* `RadiusCert`: the radius is `⌊r / 2^s⌋ + 2`;
* the skip bit equals `skipSpec` (strict `<`; no skip at the empty-heap sentinel).

The checks use no division, and Lean `Int` is unbounded, so an `i64` / `i128` overflow in the
engine fails the check. `*_step_encloses` and `*_skip_sound` show that a passing step meets the
hypotheses of `*_shifted_contains` and `*_lazy_prune_sound` (`Guard/Metric.lean`).
`lazy_skip_implies_push_drop` shows that a passing step skips only what the accumulator's own
test `hi < cut` would drop, so the skip cannot change a certificate (`Guard/Streaming.lean`).
-/

namespace Ultrafine

/-- The three exact integer keys of a dot `D`, with their per-document constants. -/
inductive MetricKind where
  | dot (N : Nat)
  | l2 (a N U : Nat)
  | hybrid (W C S : Nat)

/-- Exact key at dot `d`: Dot `N·d`, L2 `(a·d − N·U)·N`, hybrid `W·d + C·S`. -/
def MetricKind.key : MetricKind → Int → Int
  | .dot N, d => Int.ofNat N * d
  | .l2 a N U, d => (Int.ofNat a * d - Int.ofNat N * Int.ofNat U) * Int.ofNat N
  | .hybrid W C S, d => Int.ofNat W * d + Int.ofNat C * Int.ofNat S

/-- Exact key radius for dot radius `e`: Dot `N·e`, L2 `(a·e)·N`, hybrid `W·e`. -/
def MetricKind.radius : MetricKind → Nat → Nat
  | .dot N, e => N * e
  | .l2 a N _, e => (a * e) * N
  | .hybrid W _ _, e => W * e

/-- `q = ⌊x / P⌋`, for `P > 0`. -/
def FloorCert (P : Nat) (x q : Int) : Prop :=
  x = Int.ofNat P * q + Int.ofNat (x - Int.ofNat P * q).toNat ∧
    (x - Int.ofNat P * q).toNat < P

instance instDecidableFloorCert (P : Nat) (x q : Int) : Decidable (FloorCert P x q) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- `rq2 = ⌊r / P⌋ + 2`, for `P > 0`. -/
def RadiusCert (P r rq2 : Nat) : Prop :=
  2 ≤ rq2 ∧ r = P * (rq2 - 2) + (r - P * (rq2 - 2)) ∧ r - P * (rq2 - 2) < P

instance instDecidableRadiusCert (P r rq2 : Nat) : Decidable (RadiusCert P r rq2) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _))

/-- The skip decision at upper-bound key `ub`: skip iff `ub < P·(cut − 2)`. The `2` is the slack
    of the shifted radius. `none` is the empty-heap sentinel (`i64::MIN` in the engine): never
    skip. -/
def skipSpec (P : Nat) (ub : Int) : Option Int → Bool
  | none => false
  | some cut => decide (ub < Int.ofNat P * (cut - 2))

/-- One engine step: shifted centre, shifted radius (including the `+ 2`), skip bit. -/
structure MetricStep where
  cq : Int
  rq2 : Nat
  skip : Bool

/-- The engine step for `⟨v, e⟩` at shift `s` and cutoff `cut` is the specified one. -/
def StepOk (m : MetricKind) (s : Nat) (v : Int) (e : Nat) (cut : Option Int)
    (st : MetricStep) : Prop :=
  FloorCert (2 ^ s) (m.key v) st.cq ∧ RadiusCert (2 ^ s) (m.radius e) st.rq2 ∧
    st.skip = skipSpec (2 ^ s) (m.key (v + Int.ofNat e)) cut

instance instDecidableStepOk (m : MetricKind) (s : Nat) (v : Int) (e : Nat) (cut : Option Int)
    (st : MetricStep) : Decidable (StepOk m s v e cut st) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _))

theorem radiusCert_spec {P r rq2 : Nat} (h : RadiusCert P r rq2) :
    ∃ rq rr : Nat, rq2 = rq + 2 ∧ r = P * rq + rr ∧ rr < P :=
  ⟨rq2 - 2, r - P * (rq2 - 2), (nat_sub_add_cancel h.1).symm, h.2.1, h.2.2⟩

/-- Dot: a checked step's shifted interval contains `⌊N·D / P⌋`. -/
theorem dot_step_encloses (P N : Nat) (v : Int) (e : Nat) (cq : Int) (rq2 : Nat)
    (hc : FloorCert P (Int.ofNat N * v) cq) (hr : RadiusCert P (N * e) rq2)
    (D : Int) (hD : tvContains ⟨v, e⟩ D) (kq : Int) (kr : Nat)
    (hk : Int.ofNat N * D = Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P) :
    TrackedVal.contains ⟨cq, rq2⟩ kq :=
  match radiusCert_spec hr with
  | ⟨rq, rr, h2, hr', hrr⟩ =>
    h2 ▸ dot_shifted_contains P N v D e hD cq kq _ kr rq rr hc.1 hc.2 hk hkr hr' hrr

/-- L2: a checked step's shifted interval contains `⌊(a·D − N·U)·N / P⌋`. -/
theorem l2_step_encloses (P a N U : Nat) (v : Int) (e : Nat) (cq : Int) (rq2 : Nat)
    (hc : FloorCert P ((Int.ofNat a * v - Int.ofNat N * Int.ofNat U) * Int.ofNat N) cq)
    (hr : RadiusCert P ((a * e) * N) rq2)
    (D : Int) (hD : tvContains ⟨v, e⟩ D) (kq : Int) (kr : Nat)
    (hk : (Int.ofNat a * D - Int.ofNat N * Int.ofNat U) * Int.ofNat N =
      Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P) :
    TrackedVal.contains ⟨cq, rq2⟩ kq :=
  match radiusCert_spec hr with
  | ⟨rq, rr, h2, hr', hrr⟩ =>
    h2 ▸ l2_shifted_contains P a N U v D e hD cq kq _ kr rq rr hc.1 hc.2 hk hkr hr' hrr

/-- Hybrid: a checked step's shifted interval contains `⌊(W·D + C·S) / P⌋`. -/
theorem hybrid_step_encloses (P W C S : Nat) (v : Int) (e : Nat) (cq : Int) (rq2 : Nat)
    (hc : FloorCert P (Int.ofNat W * v + Int.ofNat C * Int.ofNat S) cq)
    (hr : RadiusCert P (W * e) rq2)
    (D : Int) (hD : tvContains ⟨v, e⟩ D) (kq : Int) (kr : Nat)
    (hk : Int.ofNat W * D + Int.ofNat C * Int.ofNat S = Int.ofNat P * kq + Int.ofNat kr)
    (hkr : kr < P) :
    TrackedVal.contains ⟨cq, rq2⟩ kq :=
  match radiusCert_spec hr with
  | ⟨rq, rr, h2, hr', hrr⟩ =>
    h2 ▸ hybrid_shifted_contains P W C S v D e hD cq kq _ kr rq rr hc.1 hc.2 hk hkr hr' hrr

/-- `cut − 2 ≤ cut`. -/
theorem int_sub_two_le (cut : Int) : cut - 2 ≤ cut := by
  have h := int_le_add_ofNat_right (cut - 2) 2
  have h2 : cut - 2 + Int.ofNat 2 = cut := int_sub_add_cancel cut 2
  rw [h2] at h
  exact h

/-- A skip allowed by `skipSpec` drops only a document whose exact key is strictly below a held
    key `K_held` with `cut ≤ ⌊K_held / P⌋`. Generic in the key: it needs `key` monotone at the
    true dot, which `*_lazy_prune_sound` supply for the three kinds. -/
theorem skip_sound (P : Nat) (k ub cut kq : Int) (kr : Nat) (Kheld : Int)
    (hs : skipSpec P ub (some cut) = true) (hk : k ≤ ub) (hcut : cut ≤ kq)
    (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) : k < Kheld :=
  lazy_prune_sound P k ub (cut - 2) kq kr Kheld hk (of_decide_eq_true hs)
    (int_le_trans (int_sub_two_le cut) hcut) hK

/-- Dot: a checked skip drops only a document strictly below a held key. -/
theorem dot_skip_sound (P N : Nat) (v : Int) (e : Nat) (cut kq : Int) (kr : Nat) (Kheld : Int)
    (hs : skipSpec P ((MetricKind.dot N).key (v + Int.ofNat e)) (some cut) = true)
    (D : Int) (hD : tvContains ⟨v, e⟩ D)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    (MetricKind.dot N).key D < Kheld :=
  dot_lazy_prune_sound P N v D e (cut - 2) kq kr Kheld hD (of_decide_eq_true hs)
    (int_le_trans (int_sub_two_le cut) hcut) hK

/-- L2: a checked skip drops only a document strictly below a held key. -/
theorem l2_skip_sound (P a N U : Nat) (v : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int)
    (hs : skipSpec P ((MetricKind.l2 a N U).key (v + Int.ofNat e)) (some cut) = true)
    (D : Int) (hD : tvContains ⟨v, e⟩ D)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    (MetricKind.l2 a N U).key D < Kheld :=
  l2_lazy_prune_sound P a N U v D e (cut - 2) kq kr Kheld hD (of_decide_eq_true hs)
    (int_le_trans (int_sub_two_le cut) hcut) hK

/-- Hybrid: a checked skip drops only a document strictly below a held key. -/
theorem hybrid_skip_sound (P W C S : Nat) (v : Int) (e : Nat) (cut kq : Int) (kr : Nat)
    (Kheld : Int)
    (hs : skipSpec P ((MetricKind.hybrid W C S).key (v + Int.ofNat e)) (some cut) = true)
    (D : Int) (hD : tvContains ⟨v, e⟩ D)
    (hcut : cut ≤ kq) (hK : Kheld = Int.ofNat P * kq + Int.ofNat kr) :
    (MetricKind.hybrid W C S).key D < Kheld :=
  hybrid_lazy_prune_sound P W C S v D e (cut - 2) kq kr Kheld hD (of_decide_eq_true hs)
    (int_le_trans (int_sub_two_le cut) hcut) hK

/-- The key at the upper end of the dot interval is the key at its centre plus the key radius. -/
theorem MetricKind.key_upper (m : MetricKind) (v : Int) (e : Nat) :
    m.key (v + Int.ofNat e) = m.key v + Int.ofNat (m.radius e) := by
  cases m with
  | dot N => exact int_mul_add (Int.ofNat N) v (Int.ofNat e)
  | l2 a N U =>
    change (Int.ofNat a * (v + Int.ofNat e) + -(Int.ofNat N * Int.ofNat U)) * Int.ofNat N =
      (Int.ofNat a * v + -(Int.ofNat N * Int.ofNat U)) * Int.ofNat N +
        (Int.ofNat a * Int.ofNat e) * Int.ofNat N
    rw [int_mul_add, int_add_assoc, int_add_comm (Int.ofNat a * Int.ofNat e), ← int_add_assoc,
      int_add_mul]
  | hybrid W C S =>
    change Int.ofNat W * (v + Int.ofNat e) + Int.ofNat C * Int.ofNat S =
      (Int.ofNat W * v + Int.ofNat C * Int.ofNat S) + Int.ofNat W * Int.ofNat e
    rw [int_mul_add, int_add_assoc, int_add_comm (Int.ofNat W * Int.ofNat e), ← int_add_assoc]

/-- A checked step that skips has a shifted upper end below the cutoff: the accumulator's test
    `hi < cut` drops the document too. -/
theorem lazy_skip_implies_push_drop (m : MetricKind) (s : Nat) (v : Int) (e : Nat) (cut : Int)
    (st : MetricStep) (h : StepOk m s v e (some cut) st) (hs : st.skip = true) :
    st.cq + Int.ofNat st.rq2 < cut := by
  have hc := h.1
  have hskip : skipSpec (2 ^ s) (m.key (v + Int.ofNat e)) (some cut) = true := h.2.2 ▸ hs
  have hub : m.key (v + Int.ofNat e) < Int.ofNat (2 ^ s) * (cut - 2) := of_decide_eq_true hskip
  rw [m.key_upper v e] at hub
  match radiusCert_spec h.2.1 with
  | ⟨rq, rr, h2, hr, _⟩ =>
    have hle : Int.ofNat (2 ^ s) * (st.cq + Int.ofNat rq) ≤
        m.key v + Int.ofNat (m.radius e) := by
      rw [hc.1, hr, int_mul_add]
      exact int_add_le_add (int_le_add_ofNat_right _ _) (int_le_add_ofNat_right _ rr)
    have hq : st.cq + Int.ofNat rq < cut - 2 :=
      int_lt_of_ofNat_mul_lt_mul (2 ^ s) (int_lt_of_le_of_lt hle hub)
    have h3 := int_add_lt_add_right hq 2
    rw [int_sub_add_cancel, int_add_assoc] at h3
    rw [h2]
    exact h3

/-! ### Tile rejection: one test for every document of a block -/

/-- The norm in `[lo, hi]` that maximizes `N * d`. -/
def blockNorm (lo hi : Nat) : Int → Nat
  | .ofNat _ => hi
  | .negSucc _ => lo

/-- Block upper bound of the Dot key at dots `≤ d`, norms in `[lo, hi]`. -/
def dotBlockKey (lo hi : Nat) (d : Int) : Int := Int.ofNat (blockNorm lo hi d) * d

/-- Block upper bound of the L2 key at dots `≤ d`, norms in `[lo, hi]` and `N·U·N ≥ m`. -/
def l2BlockKey (a lo hi m : Nat) (d : Int) : Int :=
  Int.ofNat a * (Int.ofNat (blockNorm lo hi d) * d) - Int.ofNat m

theorem neg_ofNat_le_neg_ofNat {m p : Nat} (h : m ≤ p) : -Int.ofNat p ≤ -Int.ofNat m := by
  apply (int_le_iff _ _).mpr
  rw [int_neg_pos, int_neg_pos, int_neg_neg, int_neg_neg]
  exact Nat.add_le_add_left h 0

theorem norm_mul_le_blockNorm {lo hi N : Nat} (hlo : lo ≤ N) (hhi : N ≤ hi) (d : Int) :
    Int.ofNat N * d ≤ Int.ofNat (blockNorm lo hi d) * d := by
  cases d with
  | ofNat k => exact int_ofNat_le_ofNat (Nat.mul_le_mul_right k hhi)
  | negSucc k =>
    change Int.ofNat N * -Int.ofNat (k + 1) ≤ Int.ofNat lo * -Int.ofNat (k + 1)
    rw [← int_mul_neg, ← int_mul_neg]
    exact neg_ofNat_le_neg_ofNat (Nat.mul_le_mul_right (k + 1) hlo)

theorem dot_key_le_blockKey {lo hi N : Nat} (hlo : lo ≤ N) (hhi : N ≤ hi) {x d : Int}
    (hx : x ≤ d) : (MetricKind.dot N).key x ≤ dotBlockKey lo hi d :=
  int_le_trans (int_ofNat_mul_le_mul N hx) (norm_mul_le_blockNorm hlo hhi d)

theorem l2_key_le_blockKey (a : Nat) {lo hi m N U : Nat} (hlo : lo ≤ N) (hhi : N ≤ hi)
    (hm : m ≤ N * U * N) {x d : Int} (hx : x ≤ d) :
    (MetricKind.l2 a N U).key x ≤ l2BlockKey a lo hi m d := by
  change (Int.ofNat a * x + -Int.ofNat (N * U)) * Int.ofNat N ≤
    Int.ofNat a * (Int.ofNat (blockNorm lo hi d) * d) + -Int.ofNat m
  rw [int_add_mul, ← int_neg_mul, int_mul_assoc, int_mul_comm x]
  exact int_add_le_add
    (int_ofNat_mul_le_mul a (int_le_trans (int_ofNat_mul_le_mul N hx)
      (norm_mul_le_blockNorm hlo hhi d)))
    (neg_ofNat_le_neg_ofNat hm)

/-- A block bound below the skip threshold skips every document whose key it bounds, so
    `lazy_skip_implies_push_drop` applies to each of them. `d` is the largest centre of the tile
    plus the largest error bound. -/
theorem block_skip_implies_skip {P : Nat} {k ub cut : Int} (hk : k ≤ ub)
    (h : skipSpec P ub (some cut) = true) : skipSpec P k (some cut) = true :=
  decide_eq_true (int_lt_of_le_of_lt hk (of_decide_eq_true h))

/-! ### Executable check of a block test (`ultrafine-guard --mode block`) -/

/-- The block's documents `(N, U)` have norms in `[lo, hi]` and `N·U·N ≥ m`. -/
def BoundsCert (lo hi m : Nat) : List (Nat × Nat) → Prop
  | [] => True
  | d :: ds => (lo ≤ d.1 ∧ d.1 ≤ hi ∧ m ≤ d.1 * d.2 * d.1) ∧ BoundsCert lo hi m ds

instance instDecidableBoundsCert (lo hi m : Nat) :
    ∀ ds : List (Nat × Nat), Decidable (BoundsCert lo hi m ds)
  | [] => isTrue trivial
  | _ :: ds =>
    match instDecidableBoundsCert lo hi m ds with
    | isTrue h => decidable_of_decidable_of_iff ⟨fun h1 => ⟨h1, h⟩, fun h2 => h2.1⟩
    | isFalse h => isFalse fun h2 => h h2.2

/-- The two keys with a block bound. -/
inductive BlockKind where
  | dot
  | l2 (a : Nat)

/-- The document key that the block key bounds. -/
def BlockKind.doc : BlockKind → Nat → Nat → MetricKind
  | .dot, N, _ => .dot N
  | .l2 a, N, U => .l2 a N U

/-- The block key at dot `d` from the block's bounds. -/
def BlockKind.key : BlockKind → Nat → Nat → Nat → Int → Int
  | .dot, lo, hi, _, d => dotBlockKey lo hi d
  | .l2 a, lo, hi, m, d => l2BlockKey a lo hi m d

/-- The engine's bounds hold for every document of the block, and its decision is the skip test
    at the block key. -/
def BlockOk (b : BlockKind) (s lo hi m : Nat) (d : Int) (cut : Option Int)
    (docs : List (Nat × Nat)) (skip : Bool) : Prop :=
  BoundsCert lo hi m docs ∧ skip = skipSpec (2 ^ s) (b.key lo hi m d) cut

instance instDecidableBlockOk (b : BlockKind) (s lo hi m : Nat) (d : Int) (cut : Option Int)
    (docs : List (Nat × Nat)) (skip : Bool) : Decidable (BlockOk b s lo hi m d cut docs skip) :=
  inferInstanceAs (Decidable (_ ∧ _))

theorem boundsCert_mem {lo hi m : Nat} {ds : List (Nat × Nat)} {x : Nat × Nat}
    (h : BoundsCert lo hi m ds) (hx : Mem x ds) :
    lo ≤ x.1 ∧ x.1 ≤ hi ∧ m ≤ x.1 * x.2 * x.1 := by
  induction hx with
  | head => exact h.1
  | tail _ ih => exact ih h.2

/-- A checked block drop skips each of its documents at every dot `x ≤ d`: the document's own test
    would have skipped it, so `lazy_skip_implies_push_drop` applies. -/
theorem blockOk_skips {b : BlockKind} {s lo hi m : Nat} {d cut : Int}
    {docs : List (Nat × Nat)} (h : BlockOk b s lo hi m d (some cut) docs true)
    {doc : Nat × Nat} (hd : Mem doc docs) {x : Int} (hx : x ≤ d) :
    skipSpec (2 ^ s) ((b.doc doc.1 doc.2).key x) (some cut) = true := by
  have hb := boundsCert_mem h.1 hd
  cases b with
  | dot => exact block_skip_implies_skip (dot_key_le_blockKey hb.1 hb.2.1 hx) h.2.symm
  | l2 a => exact block_skip_implies_skip (l2_key_le_blockKey a hb.1 hb.2.1 hb.2.2 hx) h.2.symm

/-- A skip at a cutoff is a skip at every higher one. -/
theorem skipSpec_later {P : Nat} {ub c c' : Int} (hcc : c ≤ c')
    (h : skipSpec P ub (some c) = true) : skipSpec P ub (some c') = true :=
  decide_eq_true (int_lt_of_lt_of_le (of_decide_eq_true h)
    (int_ofNat_mul_le_mul P (int_add_le_add_right hcc (-2))))

/-- A block drop at a cutoff is one at every higher cutoff. -/
theorem blockOk_later {b : BlockKind} {s lo hi m : Nat} {d c c' : Int}
    {docs : List (Nat × Nat)} (hcc : c ≤ c') (h : BlockOk b s lo hi m d (some c) docs true) :
    BlockOk b s lo hi m d (some c') docs true :=
  ⟨h.1, (skipSpec_later hcc h.2.symm).symm⟩

/-! ### Hybrid tile rejection (`HybridMap::push_tiles`, `ultrafine-guard --mode hybrid-block`) -/

/-- Tile upper bound of the hybrid key `W·d + C·S` at dots `≤ d` and sparse scores `≤ sMax`. -/
def hybridBlockKey (W C sMax : Nat) (d : Int) : Int :=
  Int.ofNat W * d + Int.ofNat C * Int.ofNat sMax

theorem hybrid_key_le_blockKey (W C : Nat) {sMax S : Nat} (hS : S ≤ sMax)
    {x d : Int} (hx : x ≤ d) :
    (MetricKind.hybrid W C S).key x ≤ hybridBlockKey W C sMax d :=
  int_add_le_add (int_ofNat_mul_le_mul W hx)
    (int_ofNat_le_ofNat (Nat.mul_le_mul_left C hS))

/-- Every document of a tile has sparse score at most `sMax`. -/
def SparseBoundsCert (sMax : Nat) : List Nat → Prop
  | [] => True
  | s :: ss => s ≤ sMax ∧ SparseBoundsCert sMax ss

instance instDecidableSparseBoundsCert (sMax : Nat) :
    ∀ ss : List Nat, Decidable (SparseBoundsCert sMax ss)
  | [] => isTrue trivial
  | _ :: ss =>
    match instDecidableSparseBoundsCert sMax ss with
    | isTrue h => decidable_of_decidable_of_iff ⟨fun h1 => ⟨h1, h⟩, fun h2 => h2.1⟩
    | isFalse h => isFalse fun h2 => h h2.2

/-- The tile's sparse bound `sMax` holds for every document of the tile, and the decision is
    the skip test at `W·d + C·sMax`. -/
def HybridBlockOk (W C s sMax : Nat) (d : Int) (cut : Option Int)
    (scores : List Nat) (skip : Bool) : Prop :=
  SparseBoundsCert sMax scores ∧
    skip = skipSpec (2 ^ s) (hybridBlockKey W C sMax d) cut

instance instDecidableHybridBlockOk (W C s sMax : Nat) (d : Int) (cut : Option Int)
    (scores : List Nat) (skip : Bool) :
    Decidable (HybridBlockOk W C s sMax d cut scores skip) :=
  inferInstanceAs (Decidable (_ ∧ _))

theorem sparseBoundsCert_mem {sMax : Nat} {ss : List Nat} {S : Nat}
    (h : SparseBoundsCert sMax ss) (hS : Mem S ss) : S ≤ sMax := by
  induction hS with
  | head => exact h.1
  | tail _ ih => exact ih h.2

/-- A checked hybrid tile drop skips each of its documents at every dot `x ≤ d`. -/
theorem hybridBlockOk_skips {W C s sMax : Nat} {d cut : Int} {scores : List Nat}
    (h : HybridBlockOk W C s sMax d (some cut) scores true)
    {S : Nat} (hS : Mem S scores) {x : Int} (hx : x ≤ d) :
    skipSpec (2 ^ s) ((MetricKind.hybrid W C S).key x) (some cut) = true :=
  block_skip_implies_skip (hybrid_key_le_blockKey W C (sparseBoundsCert_mem h.1 hS) hx) h.2.symm

/-- A checked hybrid tile drop at `c` remains valid at every higher cutoff `c'`. -/
theorem hybridBlockOk_later {W C s sMax : Nat} {d c c' : Int} {scores : List Nat}
    (hcc : c ≤ c') (h : HybridBlockOk W C s sMax d (some c) scores true) :
    HybridBlockOk W C s sMax d (some c') scores true :=
  ⟨h.1, (skipSpec_later hcc h.2.symm).symm⟩

/-! ### Merged block bounds (`BlockBound::over`) and per-doc `e_max` pre-skip -/

/-- Minimum of two naturals without `propext`. -/
def natMin (a b : Nat) : Nat := if _ : a ≤ b then a else b

/-- Maximum of two naturals without `propext`. -/
def natMax (a b : Nat) : Nat := if _ : a ≤ b then b else a

theorem natMin_le_left (a b : Nat) : natMin a b ≤ a := by
  unfold natMin
  cases Nat.lt_or_ge b a with
  | inl hlt =>
    rw [dite_eq_right (Nat.not_le_of_gt hlt)]
    exact Nat.le_of_lt hlt
  | inr hle =>
    rw [dite_eq_left hle]
    exact Nat.le_refl a

theorem natMin_le_right (a b : Nat) : natMin a b ≤ b := by
  unfold natMin
  cases Nat.lt_or_ge b a with
  | inl hlt =>
    rw [dite_eq_right (Nat.not_le_of_gt hlt)]
    exact Nat.le_refl b
  | inr hle =>
    rw [dite_eq_left hle]
    exact hle

theorem le_natMax_left (a b : Nat) : a ≤ natMax a b := by
  unfold natMax
  cases Nat.lt_or_ge b a with
  | inl hlt =>
    rw [dite_eq_right (Nat.not_le_of_gt hlt)]
    exact Nat.le_refl a
  | inr hle =>
    rw [dite_eq_left hle]
    exact hle

theorem le_natMax_right (a b : Nat) : b ≤ natMax a b := by
  unfold natMax
  cases Nat.lt_or_ge b a with
  | inl hlt =>
    rw [dite_eq_right (Nat.not_le_of_gt hlt)]
    exact Nat.le_of_lt hlt
  | inr hle =>
    rw [dite_eq_left hle]
    exact Nat.le_refl b

/-- Combine two block bounds `(lo, hi, m)` into a bound covering both blocks (`BlockBound::over`). -/
def mergeBounds (a b : Nat × Nat × Nat) : Nat × Nat × Nat :=
  (natMin a.1 b.1, natMax a.2.1 b.2.1, natMin a.2.2 b.2.2)

/-- Fold `mergeBounds` over a non-empty list of block bounds. -/
def boundsOverAux (acc : Nat × Nat × Nat) : List (Nat × Nat × Nat) → Nat × Nat × Nat
  | [] => acc
  | b :: bs => boundsOverAux (mergeBounds acc b) bs

theorem boundsCert_mono {lo lo' hi hi' m m' : Nat} (hlo : lo' ≤ lo) (hhi : hi ≤ hi')
    (hm : m' ≤ m) : ∀ {ds : List (Nat × Nat)}, BoundsCert lo hi m ds → BoundsCert lo' hi' m' ds
  | [], _ => trivial
  | _ :: _, ⟨hd, hr⟩ =>
    ⟨⟨Nat.le_trans hlo hd.1, Nat.le_trans hd.2.1 hhi, Nat.le_trans hm hd.2.2⟩,
      boundsCert_mono hlo hhi hm hr⟩

theorem boundsCert_append {lo hi m : Nat} : ∀ {ds1 ds2 : List (Nat × Nat)},
    BoundsCert lo hi m ds1 → BoundsCert lo hi m ds2 → BoundsCert lo hi m (ds1 ++ ds2)
  | [], _, _, h2 => h2
  | _ :: _, _, ⟨hd, hr⟩, h2 => ⟨hd, boundsCert_append hr h2⟩

theorem boundsCert_merge {a b : Nat × Nat × Nat} {ds1 ds2 : List (Nat × Nat)}
    (h1 : BoundsCert a.1 a.2.1 a.2.2 ds1) (h2 : BoundsCert b.1 b.2.1 b.2.2 ds2) :
    BoundsCert (mergeBounds a b).1 (mergeBounds a b).2.1 (mergeBounds a b).2.2 (ds1 ++ ds2) :=
  boundsCert_append
    (boundsCert_mono (natMin_le_left _ _) (le_natMax_left _ _) (natMin_le_left _ _) h1)
    (boundsCert_mono (natMin_le_right _ _) (le_natMax_right _ _) (natMin_le_right _ _) h2)

/-- Every block in `bs` satisfies its own `(lo, hi, m)` certificate. -/
def AllBlocksOk : List ((Nat × Nat × Nat) × List (Nat × Nat)) → Prop
  | [] => True
  | (b, ds) :: bs => BoundsCert b.1 b.2.1 b.2.2 ds ∧ AllBlocksOk bs

/-- Concatenate the document lists of a list of blocks. -/
def blocksDocs : List ((Nat × Nat × Nat) × List (Nat × Nat)) → List (Nat × Nat)
  | [] => []
  | (_, ds) :: bs => ds ++ blocksDocs bs

private theorem list_append_nil_mc {α : Type} : ∀ xs : List α, xs ++ [] = xs
  | [] => rfl
  | x :: xs => congrArg (x :: ·) (list_append_nil_mc xs)

private theorem list_append_assoc_mc {α : Type} :
    ∀ (a b c : List α), (a ++ b) ++ c = a ++ (b ++ c)
  | [], _, _ => rfl
  | x :: xs, b, c => congrArg (x :: ·) (list_append_assoc_mc xs b c)

/-- `BlockBound::over`: merging valid bounds over a non-empty list of blocks certifies their
    concatenation, so a block test using the merged bound covers every document in any subset. -/
theorem boundsCert_over_aux :
    ∀ (bs : List ((Nat × Nat × Nat) × List (Nat × Nat)))
      (acc : Nat × Nat × Nat) (seen : List (Nat × Nat)),
      BoundsCert acc.1 acc.2.1 acc.2.2 seen → AllBlocksOk bs →
      let r := boundsOverAux acc (bs.map Prod.fst)
      BoundsCert r.1 r.2.1 r.2.2 (seen ++ blocksDocs bs)
  | [], acc, seen, hacc, _ => by
    change BoundsCert acc.1 acc.2.1 acc.2.2 (seen ++ [])
    rw [list_append_nil_mc]
    exact hacc
  | (b, ds) :: bs, acc, seen, hacc, ⟨hb, hrest⟩ => by
    have h1 := boundsCert_over_aux bs (mergeBounds acc b) (seen ++ ds)
      (boundsCert_merge hacc hb) hrest
    change BoundsCert _ _ _ (seen ++ (ds ++ blocksDocs bs))
    rw [← list_append_assoc_mc]
    exact h1

theorem boundsCert_over (b0 : Nat × Nat × Nat) (ds0 : List (Nat × Nat))
    (bs : List ((Nat × Nat × Nat) × List (Nat × Nat)))
    (h0 : BoundsCert b0.1 b0.2.1 b0.2.2 ds0) (hbs : AllBlocksOk bs) :
    let r := boundsOverAux b0 (bs.map Prod.fst)
    BoundsCert r.1 r.2.1 r.2.2 (ds0 ++ blocksDocs bs) :=
  boundsCert_over_aux bs b0 ds0 h0 hbs

/-- Every `MetricKind` key is monotone non-decreasing in the dot `d`. -/
theorem MetricKind.key_mono (m : MetricKind) {x y : Int} (h : x ≤ y) : m.key x ≤ m.key y := by
  cases m with
  | dot N => exact int_ofNat_mul_le_mul N h
  | l2 a N U => exact l2_key_mono a N U h
  | hybrid W C S => exact hybrid_key_mono W C S h

/-- Per-document `e_max` pre-skip (`IntMap::push_ids`): skipping with an error upper bound
    `eMax ≥ e` implies skipping with the document's own error `e`. -/
theorem skipSpec_of_le_err (m : MetricKind) (P : Nat) (v cut : Int) {e eMax : Nat}
    (he : e ≤ eMax) (h : skipSpec P (m.key (v + Int.ofNat eMax)) (some cut) = true) :
    skipSpec P (m.key (v + Int.ofNat e)) (some cut) = true :=
  block_skip_implies_skip (m.key_mono (int_add_le_add_left (int_ofNat_le_ofNat he) v)) h

end Ultrafine
