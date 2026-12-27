import Ultrafine.Guard.Segments

namespace Ultrafine

/-! ## Layered side structures

Payload indexes and expiries are an immutable Main under Delta layers. A layer decides the
slots it touched; the top layer that touched a slot decides it. A filter is evaluated per
layer and combined as `(below − touched) ∪ layer`, where each layer's result lies inside its
touched slots. Proved here: the combined result is the filter over what the stack reads as,
for any pointwise predicate (an index filter of any shape, including negation, or "expired
at `now`"). A fold replaces Main by Main overridden with a layer, and its plan is that layer's
overlay.

Sparse rows are append-only: Main and the tail chunks own disjoint slot ranges. Each layer
returns candidates that include its top `k` and its `k`-th tie class. Proved here: the top
`k` with the `k`-th tie class of the union of the candidates equals that of all rows, as a
list in layer order.

Rust: `MetaLayers` (`rust/src/filter/index/layers.rs`), `ExpiryLayers` (`rust/src/ttl.rs`),
`SparseLayers::search_by` (`rust/src/sparse/layers.rs`).
-/

/-! ### Overrides -/

/-- A Delta layer: `touched s` when the layer decides slot `s`; `val s` is the slot's value
    there (`none`: no value). -/
structure Layer (α : Type) where
  touched : Nat → Bool
  val : Nat → Option α

/-- `m` with the slots `l` touched read from `l`. -/
def overrideVal {α : Type} (l : Layer α) (m : Nat → Option α) (s : Nat) : Option α :=
  match l.touched s with
  | true => l.val s
  | false => m s

/-- What `main` under `ls` (bottom first) reads as. -/
def readLayers {α : Type} : (Nat → Option α) → List (Layer α) → Nat → Option α
  | m, [] => m
  | m, l :: ls => readLayers (overrideVal l m) ls

/-- The slots whose value satisfies `f`. -/
def planOf {α : Type} (f : α → Bool) (v : Nat → Option α) (s : Nat) : Bool :=
  match v s with
  | some a => f a
  | none => false

/-- `(below − touched) ∪ layer`. -/
def overlay (below touched layer : Nat → Bool) (s : Nat) : Bool :=
  (below s && !touched s) || layer s

/-- The plan combined layer by layer from Main's plan `p`. -/
def layeredPlan {α : Type} (f : α → Bool) : (Nat → Bool) → List (Layer α) → Nat → Bool
  | p, [] => p
  | p, l :: ls => layeredPlan f (overlay p l.touched (planOf f l.val)) ls

/-- Every layer's plan lies inside the slots it touched. -/
def Confined {α : Type} (f : α → Bool) : List (Layer α) → Prop
  | [] => True
  | l :: ls => (∀ s, planOf f l.val s = true → l.touched s = true) ∧ Confined f ls

theorem overrideVal_true {α : Type} {l : Layer α} {s : Nat} (m : Nat → Option α)
    (h : l.touched s = true) : overrideVal l m s = l.val s := by
  unfold overrideVal
  rw [h]

theorem overrideVal_false {α : Type} {l : Layer α} {s : Nat} (m : Nat → Option α)
    (h : l.touched s = false) : overrideVal l m s = m s := by
  unfold overrideVal
  rw [h]

/-- One layer: its overlay over a plan of `m` is the plan of `m` overridden by the layer. -/
theorem overlay_step {α : Type} (f : α → Bool) (l : Layer α) (p : Nat → Bool)
    (m : Nat → Option α) (hl : ∀ s, planOf f l.val s = true → l.touched s = true)
    (hp : ∀ s, p s = planOf f m s) (s : Nat) :
    overlay p l.touched (planOf f l.val) s = planOf f (overrideVal l m) s := by
  cases ht : l.touched s with
  | true =>
    have hv : planOf f (overrideVal l m) s = planOf f l.val s := by
      unfold planOf
      rw [overrideVal_true m ht]
    rw [hv]
    unfold overlay
    rw [ht]
    cases p s <;> rfl
  | false =>
    have hq : planOf f l.val s = false := by
      cases hq : planOf f l.val s with
      | false => rfl
      | true => exact Bool.noConfusion (ht.symm.trans (hl s hq))
    have hv : planOf f (overrideVal l m) s = planOf f m s := by
      unfold planOf
      rw [overrideVal_false m ht]
    rw [hv, ← hp s]
    unfold overlay
    rw [ht, hq]
    cases p s <;> rfl

/-- The layered plan is the filter over what the stack reads as. -/
theorem layeredPlan_sound {α : Type} (f : α → Bool) :
    ∀ (ls : List (Layer α)) (p : Nat → Bool) (m : Nat → Option α),
      Confined f ls → (∀ s, p s = planOf f m s) →
      ∀ s, layeredPlan f p ls s = planOf f (readLayers m ls) s
  | [], _, _, _, hp, s => hp s
  | l :: ls, p, m, ⟨hl, hrest⟩, hp, s =>
    layeredPlan_sound f ls (overlay p l.touched (planOf f l.val)) (overrideVal l m) hrest
      (overlay_step f l p m hl hp) s

/-! ### Three-valued plans (`MetaLayers::evaluate`) -/

/-- Three-valued filter plan (`EvalPlan`): `definite` slots match without payload reads;
    `uncertain` slots must be verified against the payload; slots in neither do not match. -/
structure Plan3 where
  definite : Nat → Bool
  uncertain : Nat → Bool

/-- `definite` and `uncertain` are disjoint. -/
def Plan3.Disjoint (p : Plan3) : Prop :=
  ∀ s, ¬ (p.definite s = true ∧ p.uncertain s = true)

/-- Three-valued soundness with respect to `planOf f m`. -/
def Plan3.Sound {α : Type} (f : α → Bool) (m : Nat → Option α) (p : Plan3) : Prop :=
  ∀ s, (p.definite s = true → planOf f m s = true) ∧
    (p.definite s = false → p.uncertain s = false → planOf f m s = false)

/-- Componentwise `(below − touched) ∪ layer` on both `definite` and `uncertain`. -/
def overlay3 (below : Plan3) (touched : Nat → Bool) (layer : Plan3) : Plan3 :=
  ⟨overlay below.definite touched layer.definite, overlay below.uncertain touched layer.uncertain⟩

/-- Fold `overlay3` over a stack of layers using per-layer evaluator `eval`. -/
def layeredPlan3 {α : Type} (eval : (Nat → Option α) → Plan3) :
    Plan3 → List (Layer α) → Plan3
  | p, [] => p
  | p, l :: ls => layeredPlan3 eval (overlay3 p l.touched (eval l.val)) ls

/-- Every layer's `definite` and `uncertain` sets lie inside its touched slots. -/
def Confined3 {α : Type} (eval : (Nat → Option α) → Plan3) : List (Layer α) → Prop
  | [] => True
  | l :: ls =>
      (∀ s, ((eval l.val).definite s = true → l.touched s = true) ∧
        ((eval l.val).uncertain s = true → l.touched s = true)) ∧
      Confined3 eval ls

theorem overlay3_step {α : Type} (f : α → Bool) (l : Layer α) (p lp : Plan3)
    (m : Nat → Option α)
    (hpd : p.Disjoint) (hps : p.Sound f m)
    (hld : lp.Disjoint) (hls : lp.Sound f l.val)
    (hc : ∀ s, (lp.definite s = true → l.touched s = true) ∧
      (lp.uncertain s = true → l.touched s = true)) :
    (overlay3 p l.touched lp).Disjoint ∧ (overlay3 p l.touched lp).Sound f (overrideVal l m) := by
  have evalAt : ∀ s,
      (l.touched s = true →
        (overlay3 p l.touched lp).definite s = lp.definite s ∧
        (overlay3 p l.touched lp).uncertain s = lp.uncertain s) ∧
      (l.touched s = false →
        (overlay3 p l.touched lp).definite s = p.definite s ∧
        (overlay3 p l.touched lp).uncertain s = p.uncertain s) := by
    intro s
    constructor
    · intro ht
      change overlay p.definite l.touched lp.definite s = _ ∧
        overlay p.uncertain l.touched lp.uncertain s = _
      unfold overlay
      rw [ht]
      constructor
      · cases p.definite s <;> rfl
      · cases p.uncertain s <;> rfl
    · intro ht
      have hd0 : lp.definite s = false := by
        cases h : lp.definite s with
        | false => rfl
        | true => exact Bool.noConfusion (ht.symm.trans ((hc s).1 h))
      have hu0 : lp.uncertain s = false := by
        cases h : lp.uncertain s with
        | false => rfl
        | true => exact Bool.noConfusion (ht.symm.trans ((hc s).2 h))
      change overlay p.definite l.touched lp.definite s = _ ∧
        overlay p.uncertain l.touched lp.uncertain s = _
      unfold overlay
      rw [ht, hd0, hu0]
      constructor
      · cases p.definite s <;> rfl
      · cases p.uncertain s <;> rfl
  constructor
  · intro s ⟨hd, hu⟩
    cases ht : l.touched s with
    | true =>
      have e := (evalAt s).1 ht
      rw [e.1] at hd; rw [e.2] at hu
      exact hld s ⟨hd, hu⟩
    | false =>
      have e := (evalAt s).2 ht
      rw [e.1] at hd; rw [e.2] at hu
      exact hpd s ⟨hd, hu⟩
  · intro s
    cases ht : l.touched s with
    | true =>
      have e := (evalAt s).1 ht
      have hv : planOf f (overrideVal l m) s = planOf f l.val s := by
        unfold planOf; rw [overrideVal_true m ht]
      rw [e.1, e.2, hv]
      exact hls s
    | false =>
      have e := (evalAt s).2 ht
      have hv : planOf f (overrideVal l m) s = planOf f m s := by
        unfold planOf; rw [overrideVal_false m ht]
      rw [e.1, e.2, hv]
      exact hps s

/-- Layered three-valued evaluation preserves disjointness and soundness over `readLayers`. -/
theorem layeredPlan3_sound {α : Type} (f : α → Bool) (eval : (Nat → Option α) → Plan3)
    (heval : ∀ v, (eval v).Disjoint ∧ (eval v).Sound f v) :
    ∀ (ls : List (Layer α)) (p : Plan3) (m : Nat → Option α),
      Confined3 eval ls → p.Disjoint → p.Sound f m →
      (layeredPlan3 eval p ls).Disjoint ∧ (layeredPlan3 eval p ls).Sound f (readLayers m ls)
  | [], _, _, _, hpd, hps => ⟨hpd, hps⟩
  | l :: ls, p, m, ⟨hc, hrest⟩, hpd, hps =>
    let ⟨hld, hls⟩ := heval l.val
    let ⟨hd', hs'⟩ := overlay3_step f l p (eval l.val) m hpd hps hld hls hc
    layeredPlan3_sound f eval heval ls (overlay3 p l.touched (eval l.val)) (overrideVal l m)
      hrest hd' hs'

/-! ### Top `k` with ties over disjoint layers -/

/-- The number of slots in `xs` scoring at least `t`. -/
def cntGe (score : Nat → Nat) (t : Nat) : List Nat → Nat
  | [] => 0
  | x :: xs =>
    match Nat.ble t (score x) with
    | true => cntGe score t xs + 1
    | false => cntGe score t xs

def keepIf (p : Nat → Bool) : List Nat → List Nat
  | [] => []
  | x :: xs =>
    match p x with
    | true => x :: keepIf p xs
    | false => keepIf p xs

/-- `s` is in the top `k` of `xs` with the `k`-th tie class: fewer than `k` slots of `xs`
    score above it. -/
def inTopTies (score : Nat → Nat) (k : Nat) (xs : List Nat) (s : Nat) : Bool :=
  Nat.blt (cntGe score (score s + 1) xs) k

/-- The top `k` of `xs` with the `k`-th tie class, in list order. -/
def topTies (score : Nat → Nat) (k : Nat) (xs : List Nat) : List Nat :=
  keepIf (inTopTies score k xs) xs

/-- Layers are `(slots, keep)`: `keep` picks the layer's candidates. -/
def layersAll : List (List Nat × (Nat → Bool)) → List Nat
  | [] => []
  | (p, _) :: ps => p ++ layersAll ps

def layersCands : List (List Nat × (Nat → Bool)) → List Nat
  | [] => []
  | (p, keep) :: ps => keepIf keep p ++ layersCands ps

/-- Each layer's candidates include its top `k` with the `k`-th tie class. -/
def Covers (score : Nat → Nat) (k : Nat) : List (List Nat × (Nat → Bool)) → Prop
  | [] => True
  | (p, keep) :: ps =>
    (∀ x, x ∈ p → inTopTies score k p x = true → keep x = true) ∧ Covers score k ps

theorem cntGe_cons_true (score : Nat → Nat) {t x : Nat} (xs : List Nat)
    (h : Nat.ble t (score x) = true) : cntGe score t (x :: xs) = cntGe score t xs + 1 := by
  show (match Nat.ble t (score x) with
    | true => cntGe score t xs + 1
    | false => cntGe score t xs) = _
  rw [h]

theorem cntGe_cons_false (score : Nat → Nat) {t x : Nat} (xs : List Nat)
    (h : Nat.ble t (score x) = false) : cntGe score t (x :: xs) = cntGe score t xs := by
  show (match Nat.ble t (score x) with
    | true => cntGe score t xs + 1
    | false => cntGe score t xs) = _
  rw [h]

theorem keepIf_cons_true {p : Nat → Bool} {x : Nat} (xs : List Nat) (h : p x = true) :
    keepIf p (x :: xs) = x :: keepIf p xs := by
  show (match p x with
    | true => x :: keepIf p xs
    | false => keepIf p xs) = _
  rw [h]

theorem keepIf_cons_false {p : Nat → Bool} {x : Nat} (xs : List Nat) (h : p x = false) :
    keepIf p (x :: xs) = keepIf p xs := by
  show (match p x with
    | true => x :: keepIf p xs
    | false => keepIf p xs) = _
  rw [h]

theorem cntGe_append (score : Nat → Nat) (t : Nat) :
    ∀ (a b : List Nat), cntGe score t (a ++ b) = cntGe score t a + cntGe score t b
  | [], b => (Nat.zero_add _).symm
  | x :: xs, b => by
    show cntGe score t (x :: (xs ++ b)) = cntGe score t (x :: xs) + cntGe score t b
    cases hb : Nat.ble t (score x) with
    | true =>
      rw [cntGe_cons_true score _ hb, cntGe_cons_true score _ hb, cntGe_append score t xs b,
        Nat.add_right_comm]
    | false =>
      rw [cntGe_cons_false score _ hb, cntGe_cons_false score _ hb, cntGe_append score t xs b]

/-- Bound the count of `x :: xs` by `c + 1` given a bound `c` on `xs`. -/
theorem cntGe_cons_le (score : Nat → Nat) (t x : Nat) (xs : List Nat) :
    cntGe score t xs ≤ cntGe score t (x :: xs) := by
  cases hb : Nat.ble t (score x) with
  | true => rw [cntGe_cons_true score _ hb]; exact Nat.le_succ _
  | false => rw [cntGe_cons_false score _ hb]; exact Nat.le_refl _

theorem cntGe_keepIf_le (score : Nat → Nat) (t : Nat) (p : Nat → Bool) :
    ∀ (xs : List Nat), cntGe score t (keepIf p xs) ≤ cntGe score t xs
  | [] => Nat.le_refl 0
  | x :: xs => by
    have ih := cntGe_keepIf_le score t p xs
    cases hp : p x with
    | true =>
      rw [keepIf_cons_true xs hp]
      cases hb : Nat.ble t (score x) with
      | true =>
        rw [cntGe_cons_true score _ hb, cntGe_cons_true score _ hb]
        exact Nat.succ_le_succ ih
      | false =>
        rw [cntGe_cons_false score _ hb, cntGe_cons_false score _ hb]
        exact ih
    | false =>
      rw [keepIf_cons_false xs hp]
      exact Nat.le_trans ih (cntGe_cons_le score t x xs)

/-- `keepIf p` keeps every slot scoring at least `t`, so it keeps the count. -/
theorem cntGe_keepIf_eq (score : Nat → Nat) (t : Nat) (p : Nat → Bool) :
    ∀ (xs : List Nat), (∀ x, x ∈ xs → t ≤ score x → p x = true) →
      cntGe score t (keepIf p xs) = cntGe score t xs
  | [], _ => rfl
  | x :: xs, h => by
    have ih := cntGe_keepIf_eq score t p xs (fun y hy => h y (List.Mem.tail x hy))
    cases hb : Nat.ble t (score x) with
    | true =>
      have hpx : p x = true := h x (List.Mem.head xs) (Nat.le_of_ble_eq_true hb)
      rw [keepIf_cons_true xs hpx, cntGe_cons_true score _ hb, cntGe_cons_true score _ hb, ih]
    | false =>
      rw [cntGe_cons_false score _ hb]
      cases hp : p x with
      | true => rw [keepIf_cons_true xs hp, cntGe_cons_false score _ hb, ih]
      | false => rw [keepIf_cons_false xs hp, ih]

/-- A higher threshold counts no more slots. -/
theorem cntGe_anti (score : Nat → Nat) {t t' : Nat} (h : t ≤ t') :
    ∀ (xs : List Nat), cntGe score t' xs ≤ cntGe score t xs
  | [] => Nat.le_refl 0
  | x :: xs => by
    have ih := cntGe_anti score h xs
    cases hb : Nat.ble t' (score x) with
    | true =>
      rw [cntGe_cons_true score _ hb,
        cntGe_cons_true score _ (Nat.ble_eq_true_of_le
          (Nat.le_trans h (Nat.le_of_ble_eq_true hb)))]
      exact Nat.succ_le_succ ih
    | false =>
      rw [cntGe_cons_false score _ hb]
      exact Nat.le_trans ih (cntGe_cons_le score t x xs)

def sumScores (score : Nat → Nat) : List Nat → Nat
  | [] => 0
  | x :: xs => score x + sumScores score xs

theorem score_le_sum (score : Nat → Nat) :
    ∀ (xs : List Nat) (x : Nat), x ∈ xs → score x ≤ sumScores score xs
  | [], _, hx => nomatch hx
  | y :: ys, x, hx => by
    cases hx with
    | head => exact Nat.le_add_right _ _
    | tail _ h => exact Nat.le_trans (score_le_sum score ys x h) (Nat.le_add_left _ _)

theorem cntGe_eq_zero (score : Nat → Nat) (t : Nat) :
    ∀ (xs : List Nat), (∀ x, x ∈ xs → score x < t) → cntGe score t xs = 0
  | [], _ => rfl
  | x :: xs, h => by
    cases hb : Nat.ble t (score x) with
    | true =>
      exact absurd (Nat.lt_of_lt_of_le (h x (List.Mem.head xs)) (Nat.le_of_ble_eq_true hb))
        (Nat.lt_irrefl _)
    | false =>
      rw [cntGe_cons_false score _ hb]
      exact cntGe_eq_zero score t xs (fun y hy => h y (List.Mem.tail x hy))

/-- From a threshold reaching `k`, walk up to the last threshold `t'` that still does. -/
theorem last_threshold (score : Nat → Nat) (k : Nat) (xs : List Nat) :
    ∀ (n t : Nat), k ≤ cntGe score t xs → cntGe score (t + n) xs < k →
      ∃ t', t ≤ t' ∧ k ≤ cntGe score t' xs ∧ cntGe score (t' + 1) xs < k
  | 0, _, hk, hlt => absurd (Nat.lt_of_lt_of_le hlt hk) (Nat.lt_irrefl _)
  | n + 1, t, hk, hlt => by
    cases Nat.lt_or_ge (cntGe score (t + 1) xs) k with
    | inl h => exact ⟨t, Nat.le_refl t, hk, h⟩
    | inr h =>
      have hlt' : cntGe score (t + 1 + n) xs < k := by
        rw [Nat.add_assoc, Nat.add_comm 1 n]
        exact hlt
      match last_threshold score k xs n (t + 1) h hlt' with
      | ⟨t', ht', hk', hlt''⟩ => exact ⟨t', Nat.le_trans (Nat.le_succ t) ht', hk', hlt''⟩

/-- A layer with at least `k` slots scoring `t` or more keeps at least `k` of them among
    candidates that include its top `k` with ties. -/
theorem cands_reach_k (score : Nat → Nat) (k t : Nat) (p : List Nat) (keep : Nat → Bool)
    (hc : ∀ x, x ∈ p → inTopTies score k p x = true → keep x = true)
    (hk : k ≤ cntGe score t p) : k ≤ cntGe score t (keepIf keep p) := by
  cases Nat.lt_or_ge 0 k with
  | inr h0 => exact Nat.le_trans h0 (Nat.zero_le _)
  | inl h0 =>
    have hz : cntGe score (t + (sumScores score p + 1)) p < k := by
      rw [cntGe_eq_zero score _ p (fun x hx =>
        Nat.lt_of_le_of_lt (score_le_sum score p x hx)
          (Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (Nat.le_add_left _ t)))]
      exact h0
    match last_threshold score k p _ t hk hz with
    | ⟨t', ht', hk', hlt'⟩ =>
      have hkeep : ∀ x, x ∈ p → t' ≤ score x → keep x = true := fun x hx hle =>
        hc x hx (Nat.ble_eq_true_of_le
          (Nat.lt_of_le_of_lt (cntGe_anti score (Nat.succ_le_succ hle) p) hlt'))
      rw [← cntGe_keepIf_eq score t' keep p hkeep] at hk'
      exact Nat.le_trans hk' (cntGe_anti score ht' _)

/-- `c'` is `c` capped from below at `k`: never above `c`, equal below `k`, at least `k`
    from `k` on. -/
def Capped (k c c' : Nat) : Prop := c' ≤ c ∧ (c < k → c' = c) ∧ (k ≤ c → k ≤ c')

theorem capped_add {k a a' b b' : Nat} (ha : Capped k a a') (hb : Capped k b b') :
    Capped k (a + b) (a' + b') := by
  refine ⟨Nat.add_le_add ha.1 hb.1, fun h => ?_, fun h => ?_⟩
  · rw [ha.2.1 (Nat.lt_of_le_of_lt (Nat.le_add_right a b) h),
      hb.2.1 (Nat.lt_of_le_of_lt (Nat.le_add_left b a) h)]
  · cases Nat.lt_or_ge a k with
    | inr hak => exact Nat.le_trans (ha.2.2 hak) (Nat.le_add_right _ _)
    | inl hak =>
      cases Nat.lt_or_ge b k with
      | inr hbk => exact Nat.le_trans (hb.2.2 hbk) (Nat.le_add_left _ _)
      | inl hbk =>
        rw [ha.2.1 hak, hb.2.1 hbk]
        exact h

/-- Per layer, the candidates' count at any threshold is the layer's count capped at `k`. -/
theorem cands_capped (score : Nat → Nat) (k t : Nat) (p : List Nat) (keep : Nat → Bool)
    (hc : ∀ x, x ∈ p → inTopTies score k p x = true → keep x = true) :
    Capped k (cntGe score t p) (cntGe score t (keepIf keep p)) := by
  refine ⟨cntGe_keepIf_le score t keep p, fun h => ?_, cands_reach_k score k t p keep hc⟩
  exact cntGe_keepIf_eq score t keep p (fun x hx hle =>
    hc x hx (Nat.ble_eq_true_of_le
      (Nat.lt_of_le_of_lt (cntGe_anti score (Nat.le_trans hle (Nat.le_succ _)) p) h)))

theorem layers_capped (score : Nat → Nat) (k t : Nat) :
    ∀ (ps : List (List Nat × (Nat → Bool))), Covers score k ps →
      Capped k (cntGe score t (layersAll ps)) (cntGe score t (layersCands ps))
  | [], _ => ⟨Nat.le_refl 0, fun _ => rfl, fun h => h⟩
  | (p, keep) :: ps, ⟨hc, hrest⟩ => by
    show Capped k (cntGe score t (p ++ layersAll ps))
      (cntGe score t (keepIf keep p ++ layersCands ps))
    rw [cntGe_append, cntGe_append]
    exact capped_add (cands_capped score k t p keep hc) (layers_capped score k t ps hrest)

theorem blt_false_of_le {c k : Nat} (h : k ≤ c) : Nat.blt c k = false := by
  cases hb : Nat.blt c k with
  | false => rfl
  | true =>
    exact absurd (Nat.lt_of_lt_of_le (Nat.le_of_ble_eq_true hb) h) (Nat.lt_irrefl _)

/-- Below `k`, counting over the candidates is counting over all rows. -/
theorem inTopTies_cands (score : Nat → Nat) (k : Nat) (ps : List (List Nat × (Nat → Bool)))
    (hc : Covers score k ps) (s : Nat) :
    inTopTies score k (layersCands ps) s = inTopTies score k (layersAll ps) s := by
  have hcap := layers_capped score k (score s + 1) ps hc
  unfold inTopTies
  cases Nat.lt_or_ge (cntGe score (score s + 1) (layersAll ps)) k with
  | inl h => rw [hcap.2.1 h]
  | inr h => rw [blt_false_of_le h, blt_false_of_le (hcap.2.2 h)]

theorem keepIf_congr {p q : Nat → Bool} (h : ∀ x, p x = q x) :
    ∀ (xs : List Nat), keepIf p xs = keepIf q xs
  | [] => rfl
  | x :: xs => by
    cases hq : q x with
    | true => rw [keepIf_cons_true xs ((h x).trans hq), keepIf_cons_true xs hq, keepIf_congr h xs]
    | false =>
      rw [keepIf_cons_false xs ((h x).trans hq), keepIf_cons_false xs hq, keepIf_congr h xs]

theorem keepIf_append (p : Nat → Bool) :
    ∀ (a b : List Nat), keepIf p (a ++ b) = keepIf p a ++ keepIf p b
  | [], _ => rfl
  | x :: xs, b => by
    show keepIf p (x :: (xs ++ b)) = keepIf p (x :: xs) ++ keepIf p b
    cases hp : p x with
    | true =>
      rw [keepIf_cons_true _ hp, keepIf_cons_true _ hp, keepIf_append p xs b]
      rfl
    | false => rw [keepIf_cons_false _ hp, keepIf_cons_false _ hp, keepIf_append p xs b]

/-- `keepIf q` after `keepIf keep` is `keepIf q` when `q` implies `keep` on `xs`. -/
theorem keepIf_keepIf (q keep : Nat → Bool) :
    ∀ (xs : List Nat), (∀ x, x ∈ xs → q x = true → keep x = true) →
      keepIf q (keepIf keep xs) = keepIf q xs
  | [], _ => rfl
  | x :: xs, h => by
    have ih := keepIf_keepIf q keep xs (fun y hy => h y (List.Mem.tail x hy))
    cases hq : q x with
    | true =>
      have hk : keep x = true := h x (List.Mem.head xs) hq
      rw [keepIf_cons_true xs hk, keepIf_cons_true _ hq, keepIf_cons_true _ hq, ih]
    | false =>
      cases hk : keep x with
      | true => rw [keepIf_cons_true xs hk, keepIf_cons_false _ hq, keepIf_cons_false _ hq, ih]
      | false => rw [keepIf_cons_false xs hk, keepIf_cons_false _ hq, ih]

/-- Selecting by `q` from the candidates is selecting from all rows, when `q` only admits
    slots with fewer than `k` slots of all rows above them. -/
theorem keepIf_cands (score : Nat → Nat) (k : Nat) (q : Nat → Bool) :
    ∀ (ps : List (List Nat × (Nat → Bool))), Covers score k ps →
      (∀ x, q x = true → cntGe score (score x + 1) (layersAll ps) < k) →
      keepIf q (layersCands ps) = keepIf q (layersAll ps)
  | [], _, _ => rfl
  | (p, keep) :: ps, ⟨hc, hrest⟩, hq => by
    show keepIf q (keepIf keep p ++ layersCands ps) = keepIf q (p ++ layersAll ps)
    have hq' : ∀ x, q x = true →
        cntGe score (score x + 1) p + cntGe score (score x + 1) (layersAll ps) < k :=
      fun x h => by
        have := hq x h
        show cntGe score (score x + 1) p + cntGe score (score x + 1) (layersAll ps) < k
        rw [← cntGe_append]
        exact this
    rw [keepIf_append, keepIf_append,
      keepIf_keepIf q keep p (fun x hx h =>
        hc x hx (Nat.ble_eq_true_of_le (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) (hq' x h)))),
      keepIf_cands score k q ps hrest (fun x h =>
        Nat.lt_of_le_of_lt (Nat.le_add_left _ _) (hq' x h))]

/-- The top `k` with ties of the union of the layers' candidates is that of all rows. -/
theorem topTies_cands (score : Nat → Nat) (k : Nat) (ps : List (List Nat × (Nat → Bool)))
    (hc : Covers score k ps) :
    topTies score k (layersCands ps) = topTies score k (layersAll ps) := by
  unfold topTies
  rw [keepIf_congr (inTopTies_cands score k ps hc)]
  exact keepIf_cands score k _ ps hc (fun x h => Nat.le_of_ble_eq_true h)

/-- Layers that each return exactly their top `k` with ties. -/
def exactLayers (score : Nat → Nat) (k : Nat) : List (List Nat) → List (List Nat × (Nat → Bool))
  | [] => []
  | p :: ps => (p, inTopTies score k p) :: exactLayers score k ps

theorem exactLayers_covers (score : Nat → Nat) (k : Nat) :
    ∀ (ps : List (List Nat)), Covers score k (exactLayers score k ps)
  | [] => True.intro
  | _ :: ps => ⟨fun _ _ h => h, exactLayers_covers score k ps⟩

theorem exactLayers_all (score : Nat → Nat) (k : Nat) :
    ∀ (ps : List (List Nat)), layersAll (exactLayers score k ps) = concatAll ps
  | [] => rfl
  | p :: ps => by
    show p ++ layersAll (exactLayers score k ps) = p ++ concatAll ps
    rw [exactLayers_all score k ps]

/-- Positive-scoring slots (`score s > 0`), matching `SparseIndex::scored`. -/
def posSlots (score : Nat → Nat) (xs : List Nat) : List Nat :=
  keepIf (fun s => Nat.blt 0 (score s)) xs

theorem concatAll_map_posSlots (score : Nat → Nat) :
    ∀ ps : List (List Nat), concatAll (ps.map (posSlots score)) = posSlots score (concatAll ps)
  | [] => rfl
  | p :: ps => by
    show posSlots score p ++ concatAll (ps.map (posSlots score)) =
      posSlots score (p ++ concatAll ps)
    rw [concatAll_map_posSlots score ps]
    exact (keepIf_append (fun s => Nat.blt 0 (score s)) p (concatAll ps)).symm

/-- Taking each layer's top `k` with ties over its positive-scoring slots and merging equals the
    top `k` with ties over all positive-scoring slots. -/
theorem layered_topTies_pos_exact (score : Nat → Nat) (k : Nat) (ps : List (List Nat)) :
    topTies score k (layersCands (exactLayers score k (ps.map (posSlots score)))) =
      topTies score k (posSlots score (concatAll ps)) := by
  rw [topTies_cands score k _ (exactLayers_covers score k _), exactLayers_all,
    concatAll_map_posSlots]

end Ultrafine
