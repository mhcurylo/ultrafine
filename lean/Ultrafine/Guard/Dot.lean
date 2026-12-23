import Ultrafine.Guard.Interval

namespace Ultrafine

/-! ## Zero-Axiom Integer & Natural Helpers for Dot Products -/

private theorem int_mul_zero (a : Int) : a * 0 = 0 := by
  apply (int_eq_iff _ _).mpr
  have hm := int_mul_spec a 0
  have hp0 : intPos 0 = 0 := rfl
  have hn0 : intNeg 0 = 0 := rfl
  rw [hp0, hn0, Nat.mul_zero, Nat.mul_zero, Nat.add_zero, Nat.add_zero, Nat.zero_add] at hm
  rw [hn0, hp0, Nat.add_zero, Nat.zero_add]
  exact hm

private theorem int_mul_one (a : Int) : a * 1 = a := by
  apply (int_eq_iff _ _).mpr
  have hm := int_mul_spec a 1
  have hp1 : intPos 1 = 1 := rfl
  have hn1 : intNeg 1 = 0 := rfl
  rw [hp1, hn1, Nat.mul_zero, Nat.mul_one, Nat.zero_add, Nat.mul_zero, Nat.add_zero, Nat.mul_one] at hm
  exact hm

private theorem int_mul_assoc_ofNat (a b : Int) (n : Nat) :
    (a * b) * Int.ofNat n = a * (b * Int.ofNat n) := by
  induction n with
  | zero =>
    change (a * b) * 0 = a * (b * 0)
    rw [int_mul_zero, int_mul_zero, int_mul_zero]
  | succ n ih =>
    have hs : Int.ofNat (n + 1) = Int.ofNat n + 1 := rfl
    rw [hs, int_mul_add (a * b), int_mul_add b, int_mul_add a, ih, int_mul_one, int_mul_one]

theorem int_mul_assoc (a b c : Int) : (a * b) * c = a * (b * c) := by
  cases c with
  | ofNat n => exact int_mul_assoc_ofNat a b n
  | negSucc n =>
    have hc : Int.negSucc n = -(Int.ofNat (n + 1)) := rfl
    rw [hc, ← int_mul_neg (a * b), ← int_mul_neg b, ← int_mul_neg a, int_mul_assoc_ofNat]

private theorem int_mul_left_comm (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← int_mul_assoc, int_mul_comm a b, int_mul_assoc]

/-- Widening a `TrackedVal`'s error radius preserves containment. -/
theorem TrackedVal.contains_mono {v : Int} {e1 e2 : Nat} {t : Int}
    (h : (TrackedVal.mk v e1).contains t) (hle : e1 ≤ e2) :
    (TrackedVal.mk v e2).contains t := by
  have h1 : (t - v).natAbs ≤ e1 := (TrackedVal.contains_iff_natAbs ⟨v, e1⟩ t).mp h
  exact (TrackedVal.contains_iff_natAbs ⟨v, e2⟩ t).mpr (Nat.le_trans h1 hle)

/-! ## Self-Contained Zero-Axiom List Predicates -/

/-- Pointwise containment: every tracked score contains its corresponding true integer score. -/
inductive PointwiseContains : List TrackedVal → List Int → Prop
  | nil : PointwiseContains [] []
  | cons {x : TrackedVal} {t : Int} {xs : List TrackedVal} {ts : List Int} :
      x.contains t → PointwiseContains xs ts → PointwiseContains (x :: xs) (t :: ts)

/-- Every quantized coordinate `dq` scaled by `scale` lies within `± eCoord` of its true value `dt`. -/
inductive ScaledBounded (scale : Int) (eCoord : Nat) : List Int → List Int → Prop
  | nil : ScaledBounded scale eCoord [] []
  | cons {dq dt : Int} {dqs dts : List Int} :
      (TrackedVal.mk (scale * dq) eCoord).contains dt →
      ScaledBounded scale eCoord dqs dts →
      ScaledBounded scale eCoord (dq :: dqs) (dt :: dts)

/-- Zero-axiom 0-based indexed lookup relation on lists. -/
inductive AtIdx {α : Type} : List α → Nat → α → Prop
  | zero {x : α} {xs : List α} : AtIdx (x :: xs) 0 x
  | succ {x y : α} {xs : List α} {n : Nat} : AtIdx xs n y → AtIdx (x :: xs) (n + 1) y

/-- Zero-axiom list membership relation. -/
inductive Mem {α : Type} (a : α) : List α → Prop
  | head {xs : List α} : Mem a (a :: xs)
  | tail {x : α} {xs : List α} : Mem a xs → Mem a (x :: xs)

theorem mem_cons_elim {α : Type} {a x : α} {xs : List α}
    (h : Mem a (x :: xs)) : a = x ∨ Mem a xs := by
  cases h with
  | head => exact Or.inl rfl
  | tail ht => exact Or.inr ht

theorem PointwiseContains.atIdx_left {xs : List TrackedVal} {ts : List Int} {i : Nat} {x : TrackedVal}
    (hpw : PointwiseContains xs ts) (hat : AtIdx xs i x) :
    ∃ t : Int, AtIdx ts i t ∧ x.contains t := by
  induction hpw generalizing i with
  | nil => cases hat
  | cons hx hrest ih =>
    cases hat with
    | zero => exact ⟨_, AtIdx.zero, hx⟩
    | succ hat' =>
      rcases ih hat' with ⟨t, ht, hct⟩
      exact ⟨t, AtIdx.succ ht, hct⟩

theorem PointwiseContains.atIdx_right {xs : List TrackedVal} {ts : List Int} {i : Nat} {t : Int}
    (hpw : PointwiseContains xs ts) (hat : AtIdx ts i t) :
    ∃ x : TrackedVal, AtIdx xs i x ∧ x.contains t := by
  induction hpw generalizing i with
  | nil => cases hat
  | cons hx hrest ih =>
    cases hat with
    | zero => exact ⟨_, AtIdx.zero, hx⟩
    | succ hat' =>
      rcases ih hat' with ⟨x, hx', hct⟩
      exact ⟨x, AtIdx.succ hx', hct⟩

/-! ## Exact & Tracked Dot Products (General + Fast Scaled/Blockwise) -/

/-- Exact integer inner product (truncates to the shorter list). -/
def exactDot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | q :: qs, d :: ds => q * d + exactDot qs ds

/-- Exact integer L1 norm of a vector. -/
def l1Norm : List Int → Nat
  | [] => 0
  | q :: qs => q.natAbs + l1Norm qs

/-- Tracked dot product between an exact query vector and a tracked document vector. -/
def trackedDotExactInput : List Int → List TrackedVal → TrackedVal
  | [], _ => TrackedVal.exact 0
  | _, [] => TrackedVal.exact 0
  | q :: qs, d :: ds =>
      TrackedVal.add (TrackedVal.mulExactInput q d) (trackedDotExactInput qs ds)

/-- Tracked dot product when both query and document vectors carry error bounds. -/
def trackedDotBoth : List TrackedVal → List TrackedVal → TrackedVal
  | [], _ => TrackedVal.exact 0
  | _, [] => TrackedVal.exact 0
  | q :: qs, d :: ds =>
      TrackedVal.add (TrackedVal.mulBoth q d) (trackedDotBoth qs ds)

/-- Fast scaled/blockwise dot product for a uniformly-scaled quantized block:
    value is `scale * exactDot q dq` and error radius is `l1Norm q * eCoord`. -/
def trackedDotScaled (q dq : List Int) (scale : Int) (eCoord : Nat) : TrackedVal :=
  ⟨scale * exactDot q dq, l1Norm q * eCoord⟩

/-- Sum a list of tracked-error values (e.g., combining blockwise dot-product results). -/
def sumTracked : List TrackedVal → TrackedVal
  | [] => TrackedVal.exact 0
  | x :: xs => TrackedVal.add x (sumTracked xs)

/-- Sum a list of exact integers. -/
def sumInt : List Int → Int
  | [] => 0
  | t :: ts => t + sumInt ts

theorem trackedDotExactInput_sound (q : List Int) (ds : List TrackedVal) (dTrue : List Int)
    (h : PointwiseContains ds dTrue) :
    (trackedDotExactInput q ds).contains (exactDot q dTrue) := by
  induction h generalizing q with
  | nil =>
    cases q with
    | nil => exact TrackedVal.contains_exact 0
    | cons _ _ => exact TrackedVal.contains_exact 0
  | cons hd hrest ih =>
    cases q with
    | nil => exact TrackedVal.contains_exact 0
    | cons q0 qs =>
      exact TrackedVal.contains_add _ _ _ _
        (TrackedVal.contains_mulExactInput q0 _ _ hd)
        (ih qs)

theorem trackedDotBoth_sound (qs ds : List TrackedVal) (qTrue dTrue : List Int)
    (hq : PointwiseContains qs qTrue) (hd : PointwiseContains ds dTrue) :
    (trackedDotBoth qs ds).contains (exactDot qTrue dTrue) := by
  induction hq generalizing ds dTrue with
  | nil =>
    cases hd with
    | nil => exact TrackedVal.contains_exact 0
    | cons _ _ => exact TrackedVal.contains_exact 0
  | cons hq0 hqrest ih =>
    cases hd with
    | nil => exact TrackedVal.contains_exact 0
    | cons hd0 hdrest =>
      exact TrackedVal.contains_add _ _ _ _
        (TrackedVal.contains_mulBoth _ _ _ _ hq0 hd0)
        (ih _ _ hdrest)

theorem trackedDotScaled_sound (q dq dTrue : List Int) (scale : Int) (eCoord : Nat)
    (h : ScaledBounded scale eCoord dq dTrue) :
    (trackedDotScaled q dq scale eCoord).contains (exactDot q dTrue) := by
  induction h generalizing q with
  | nil =>
    unfold trackedDotScaled
    cases q with
    | nil =>
      change (TrackedVal.mk (scale * 0) (0 * eCoord)).contains 0
      rw [int_mul_zero, Nat.zero_mul]
      exact TrackedVal.contains_exact 0
    | cons q0 qs =>
      change (TrackedVal.mk (scale * 0) ((q0.natAbs + l1Norm qs) * eCoord)).contains 0
      rw [int_mul_zero]
      exact TrackedVal.contains_mono (TrackedVal.contains_exact 0) (Nat.zero_le _)
  | @cons dq0 dt0 dqs dts h0 hrest ih =>
    cases q with
    | nil =>
      unfold trackedDotScaled
      change (TrackedVal.mk (scale * 0) (0 * eCoord)).contains 0
      rw [int_mul_zero, Nat.zero_mul]
      exact TrackedVal.contains_exact 0
    | cons q0 qs =>
      have hhead : (TrackedVal.mulExactInput q0 ⟨scale * dq0, eCoord⟩).contains (q0 * dt0) :=
        TrackedVal.contains_mulExactInput q0 ⟨scale * dq0, eCoord⟩ dt0 h0
      have htail : (trackedDotScaled qs dqs scale eCoord).contains (exactDot qs dts) :=
        ih qs
      have hcomb := TrackedVal.contains_add _ _ _ _ hhead htail
      have hval :
          q0 * (scale * dq0) + scale * exactDot qs dqs =
          scale * (q0 * dq0 + exactDot qs dqs) := by
        rw [int_mul_add scale (q0 * dq0) (exactDot qs dqs), int_mul_left_comm q0 scale dq0]
      have herr :
          q0.natAbs * eCoord + l1Norm qs * eCoord =
          (q0.natAbs + l1Norm qs) * eCoord :=
        (nat_add_mul q0.natAbs (l1Norm qs) eCoord).symm
      change (TrackedVal.mk
        (q0 * (scale * dq0) + scale * exactDot qs dqs)
        (q0.natAbs * eCoord + l1Norm qs * eCoord)).contains (q0 * dt0 + exactDot qs dts) at hcomb
      rw [hval, herr] at hcomb
      exact hcomb

theorem sumTracked_sound (xs : List TrackedVal) (ts : List Int)
    (h : PointwiseContains xs ts) :
    (sumTracked xs).contains (sumInt ts) := by
  induction h with
  | nil => exact TrackedVal.contains_exact 0
  | cons hx hrest ih =>
    exact TrackedVal.contains_add _ _ _ _ hx ih

/-! ## Top-1 Certification & Verified Candidate Pruning Engine -/

/-- Verdict of the verified top-1 guardrail over a list of tracked candidate scores. -/
inductive Top1Verdict where
  | empty
  | certifiedSafe (topIdx : Nat) (topScore : TrackedVal)
  | ambiguous (topIdx : Nat) (topScore : TrackedVal) (overlapping : List Nat)
  deriving DecidableEq

private def natListFormatTail : List Nat → Std.Format
  | [] => Std.Format.nil
  | n :: ns =>
      Std.Format.append (Std.Format.text ", ")
        (Std.Format.append (Std.Format.text (Nat.repr n)) (natListFormatTail ns))

private def natListFormatAux : List Nat → Std.Format
  | [] => Std.Format.nil
  | n :: ns =>
      Std.Format.append (Std.Format.text (Nat.repr n)) (natListFormatTail ns)

private def natListFormat (ns : List Nat) : Std.Format :=
  Std.Format.join [Std.Format.text "[", natListFormatAux ns, Std.Format.text "]"]

/-- Constructive zero-axiom `Repr` instance for `Top1Verdict`. -/
instance instReprTop1Verdict : Repr Top1Verdict where
  reprPrec v _ :=
    match v with
    | .empty => Std.Format.text "Top1Verdict.empty"
    | .certifiedSafe topIdx topScore =>
        Std.Format.join [
          Std.Format.text "Top1Verdict.certifiedSafe ",
          Std.Format.text (Nat.repr topIdx),
          Std.Format.text " ",
          Repr.reprPrec topScore 0
        ]
    | .ambiguous topIdx topScore ov =>
        Std.Format.join [
          Std.Format.text "Top1Verdict.ambiguous ",
          Std.Format.text (Nat.repr topIdx),
          Std.Format.text " ",
          Repr.reprPrec topScore 0,
          Std.Format.text " ",
          natListFormat ov
        ]

/-- Tail-recursive scan picking the candidate with maximum `.val`
    (deterministic tie-break: smallest index wins). -/
def argmaxValAux (idx bestIdx : Nat) (best : TrackedVal) : List TrackedVal → Nat × TrackedVal
  | [] => (bestIdx, best)
  | x :: xs =>
      if _ : best.val < x.val then
        argmaxValAux (idx + 1) idx x xs
      else
        argmaxValAux (idx + 1) bestIdx best xs

/-- Returns `some (topIdx, topScore)` for a non-empty score list, or `none` if empty. -/
def argmaxVal : List TrackedVal → Option (Nat × TrackedVal)
  | [] => none
  | x :: xs => some (argmaxValAux 1 0 x xs)

/-- Collects every candidate index `j ≠ topIdx` whose error interval is NOT strictly below
    `topScore` (i.e., `¬ intervalLt score_j topScore`).
    All other candidates are provably pruned. -/
def overlappingAux (idx topIdx : Nat) (topScore : TrackedVal) : List TrackedVal → List Nat
  | [] => []
  | x :: xs =>
      if _ : idx = topIdx then
        overlappingAux (idx + 1) topIdx topScore xs
      else if _ : intervalLt x topScore then
        overlappingAux (idx + 1) topIdx topScore xs
      else
        idx :: overlappingAux (idx + 1) topIdx topScore xs

/-- Certified top-1 decision & candidate pruning engine. -/
def certifyTop1 (scores : List TrackedVal) : Top1Verdict :=
  match argmaxVal scores with
  | none => .empty
  | some (topIdx, topScore) =>
      match overlappingAux 0 topIdx topScore scores with
      | [] => .certifiedSafe topIdx topScore
      | c :: cs => .ambiguous topIdx topScore (c :: cs)

private theorem argmaxValAux_atIdx (full : List TrackedVal)
    (idx bestIdx : Nat) (best : TrackedVal) (rem : List TrackedVal)
    (hbest : AtIdx full bestIdx best)
    (hsuf : ∀ k y, AtIdx rem k y → AtIdx full (idx + k) y) :
    AtIdx full (argmaxValAux idx bestIdx best rem).1 (argmaxValAux idx bestIdx best rem).2 := by
  induction rem generalizing idx bestIdx best with
  | nil => exact hbest
  | cons x xs ih =>
    have hx : AtIdx full idx x := by
      have h0 := hsuf 0 x AtIdx.zero
      rw [Nat.add_zero] at h0
      exact h0
    have hsuf' : ∀ k y, AtIdx xs k y → AtIdx full ((idx + 1) + k) y := by
      intro k y hk
      have h1 := hsuf (k + 1) y (AtIdx.succ hk)
      have heq : idx + (k + 1) = (idx + 1) + k := by
        rw [Nat.add_comm k 1, ← Nat.add_assoc]
      rw [heq] at h1
      exact h1
    unfold argmaxValAux
    cases (inferInstance : Decidable (best.val < x.val)) with
    | isTrue hlt =>
      rw [dite_eq_left hlt]
      exact ih (idx + 1) idx x hx hsuf'
    | isFalse hnlt =>
      rw [dite_eq_right hnlt]
      exact ih (idx + 1) bestIdx best hbest hsuf'

theorem argmaxVal_atIdx {scores : List TrackedVal} {topIdx : Nat} {topScore : TrackedVal}
    (h : argmaxVal scores = some (topIdx, topScore)) :
    AtIdx scores topIdx topScore := by
  cases scores with
  | nil =>
    change none = some (topIdx, topScore) at h
    cases h
  | cons x xs =>
    unfold argmaxVal at h
    have hpair : argmaxValAux 1 0 x xs = (topIdx, topScore) := Option.some.inj h
    have hsuf : ∀ k y, AtIdx xs k y → AtIdx (x :: xs) (1 + k) y := by
      intro k y hk
      rw [Nat.add_comm 1 k]
      exact AtIdx.succ hk
    have hat := argmaxValAux_atIdx (x :: xs) 1 0 x xs AtIdx.zero hsuf
    rw [hpair] at hat
    exact hat

private theorem overlappingAux_spec (idx topIdx : Nat) (topScore : TrackedVal)
    (rem : List TrackedVal) (k : Nat) (x : TrackedVal)
    (hat : AtIdx rem k x)
    (hne : idx + k ≠ topIdx)
    (hnotmem : ¬ Mem (idx + k) (overlappingAux idx topIdx topScore rem)) :
    intervalLt x topScore := by
  induction rem generalizing idx k with
  | nil => cases hat
  | cons hd tl ih =>
    cases hat with
    | zero =>
      rw [Nat.add_zero] at hne hnotmem
      unfold overlappingAux at hnotmem
      rw [dite_eq_right hne] at hnotmem
      cases (inferInstance : Decidable (intervalLt x topScore)) with
      | isTrue hlt => exact hlt
      | isFalse hnlt =>
        rw [dite_eq_right hnlt] at hnotmem
        exact absurd Mem.head hnotmem
    | @succ _ _ _ k' hat' =>
      have hidx : idx + (k' + 1) = (idx + 1) + k' := by
        rw [Nat.add_comm k' 1, ← Nat.add_assoc]
      rw [hidx] at hne hnotmem
      unfold overlappingAux at hnotmem
      cases (inferInstance : Decidable (idx = topIdx)) with
      | isTrue heq =>
        rw [dite_eq_left heq] at hnotmem
        exact ih (idx + 1) k' hat' hne hnotmem
      | isFalse hneq =>
        rw [dite_eq_right hneq] at hnotmem
        cases (inferInstance : Decidable (intervalLt hd topScore)) with
        | isTrue hlt =>
          rw [dite_eq_left hlt] at hnotmem
          exact ih (idx + 1) k' hat' hne hnotmem
        | isFalse hnlt =>
          rw [dite_eq_right hnlt] at hnotmem
          have hnotmem' : ¬ Mem ((idx + 1) + k') (overlappingAux (idx + 1) topIdx topScore tl) :=
            fun hm => hnotmem (Mem.tail hm)
          exact ih (idx + 1) k' hat' hne hnotmem'

/-- Zero False-Safe Guarantee:
    Whenever `certifyTop1 scores` returns `.certifiedSafe topIdx topScore` and every tracked score
    contains its true integer score, the true score at `topIdx` strictly beats every other
    candidate's true score. -/
theorem certifyTop1_sound (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (topIdx : Nat) (topScore : TrackedVal)
    (hcert : certifyTop1 scores = .certifiedSafe topIdx topScore) :
    ∃ tTop : Int, AtIdx trues topIdx tTop ∧
      ∀ j : Nat, ∀ tj : Int, AtIdx trues j tj → j ≠ topIdx → tj < tTop := by
  unfold certifyTop1 at hcert
  cases harg : argmaxVal scores with
  | none =>
    rw [harg] at hcert
    change Top1Verdict.empty = .certifiedSafe topIdx topScore at hcert
    exact Top1Verdict.noConfusion hcert
  | some pair =>
    cases pair with
    | mk idx score =>
      rw [harg] at hcert
      change (match overlappingAux 0 idx score scores with
        | [] => Top1Verdict.certifiedSafe idx score
        | c :: cs => Top1Verdict.ambiguous idx score (c :: cs)) = .certifiedSafe topIdx topScore at hcert
      cases hov : overlappingAux 0 idx score scores with
      | nil =>
        rw [hov] at hcert
        change Top1Verdict.certifiedSafe idx score = .certifiedSafe topIdx topScore at hcert
        cases hcert
        have hatTop : AtIdx scores topIdx topScore := argmaxVal_atIdx harg
        rcases PointwiseContains.atIdx_left hpw hatTop with ⟨tTop, hatTruesTop, hcontTop⟩
        refine ⟨tTop, hatTruesTop, ?_⟩
        intro j tj hatTruesJ hne
        rcases PointwiseContains.atIdx_right hpw hatTruesJ with ⟨sj, hatScoresJ, hcontJ⟩
        have hne0 : 0 + j ≠ topIdx := by rw [Nat.zero_add]; exact hne
        have hnotmem : ¬ Mem (0 + j) (overlappingAux 0 topIdx topScore scores) := by
          rw [hov]
          intro hm
          cases hm
        have hlt : intervalLt sj topScore :=
          overlappingAux_spec 0 topIdx topScore scores j sj hatScoresJ hne0 hnotmem
        exact intervalLt_sound sj topScore tj tTop hcontJ hcontTop hlt
      | cons c cs =>
        rw [hov] at hcert
        change Top1Verdict.ambiguous idx score (c :: cs) = .certifiedSafe topIdx topScore at hcert
        exact Top1Verdict.noConfusion hcert

/-- Verified Candidate Pruning Guarantee:
    Whenever `certifyTop1 scores` returns `.ambiguous topIdx topScore overlapping` and every tracked
    score contains its true integer score, every pruned candidate (`j ≠ topIdx` and
    `¬ Mem j overlapping`) strictly loses to the true score at `topIdx`.
    Hence exact re-scoring of `topIdx :: overlapping` is guaranteed to find the corpus-wide true
    argmax. -/
theorem certifyTop1_fallback_sound (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (topIdx : Nat) (topScore : TrackedVal) (overlapping : List Nat)
    (hcert : certifyTop1 scores = .ambiguous topIdx topScore overlapping) :
    ∃ tTop : Int, AtIdx trues topIdx tTop ∧
      ∀ j : Nat, ∀ tj : Int, AtIdx trues j tj → j ≠ topIdx → ¬ Mem j overlapping → tj < tTop := by
  unfold certifyTop1 at hcert
  cases harg : argmaxVal scores with
  | none =>
    rw [harg] at hcert
    change Top1Verdict.empty = .ambiguous topIdx topScore overlapping at hcert
    exact Top1Verdict.noConfusion hcert
  | some pair =>
    cases pair with
    | mk idx score =>
      rw [harg] at hcert
      change (match overlappingAux 0 idx score scores with
        | [] => Top1Verdict.certifiedSafe idx score
        | c :: cs => Top1Verdict.ambiguous idx score (c :: cs)) = .ambiguous topIdx topScore overlapping at hcert
      cases hov : overlappingAux 0 idx score scores with
      | nil =>
        rw [hov] at hcert
        change Top1Verdict.certifiedSafe idx score = .ambiguous topIdx topScore overlapping at hcert
        exact Top1Verdict.noConfusion hcert
      | cons c cs =>
        rw [hov] at hcert
        change Top1Verdict.ambiguous idx score (c :: cs) = .ambiguous topIdx topScore overlapping at hcert
        cases hcert
        have hatTop : AtIdx scores topIdx topScore := argmaxVal_atIdx harg
        rcases PointwiseContains.atIdx_left hpw hatTop with ⟨tTop, hatTruesTop, hcontTop⟩
        refine ⟨tTop, hatTruesTop, ?_⟩
        intro j tj hatTruesJ hne hnotmem
        rcases PointwiseContains.atIdx_right hpw hatTruesJ with ⟨sj, hatScoresJ, hcontJ⟩
        have hne0 : 0 + j ≠ topIdx := by rw [Nat.zero_add]; exact hne
        have hnotmem0 : ¬ Mem (0 + j) (overlappingAux 0 topIdx topScore scores) := by
          rw [Nat.zero_add, hov]
          exact hnotmem
        have hlt : intervalLt sj topScore :=
          overlappingAux_spec 0 topIdx topScore scores j sj hatScoresJ hne0 hnotmem0
        exact intervalLt_sound sj topScore tj tTop hcontJ hcontTop hlt

/-! ## Uniform Semiorder Baseline (Corpus-Wide Maximum Error Radius) -/

/-- Tail-recursive maximum error radius across a score list. -/
def maxErrAux (acc : Nat) : List TrackedVal → Nat
  | [] => acc
  | x :: xs =>
      if _ : acc < x.err then
        maxErrAux x.err xs
      else
        maxErrAux acc xs

/-- Maximum error radius across a score list (`0` if empty). -/
def maxErr (scores : List TrackedVal) : Nat :=
  maxErrAux 0 scores

/-- Replace every candidate's error radius with a uniform radius `e`. -/
def setErr (e : Nat) : List TrackedVal → List TrackedVal
  | [] => []
  | x :: xs => ⟨x.val, e⟩ :: setErr e xs

/-- Uniformize all candidate errors to the corpus-wide maximum `ε` for a query, reducing the
    heterogeneous Fishburn interval order to a uniform Luce semiorder baseline. -/
def uniformizeErr (scores : List TrackedVal) : List TrackedVal :=
  setErr (maxErr scores) scores

private theorem maxErrAux_ge_acc (acc : Nat) (xs : List TrackedVal) :
    acc ≤ maxErrAux acc xs := by
  induction xs generalizing acc with
  | nil => exact Nat.le_refl acc
  | cons x xs ih =>
    unfold maxErrAux
    cases (inferInstance : Decidable (acc < x.err)) with
    | isTrue hlt =>
      rw [dite_eq_left hlt]
      exact Nat.le_trans (Nat.le_of_lt hlt) (ih x.err)
    | isFalse hnlt =>
      rw [dite_eq_right hnlt]
      exact ih acc

private theorem maxErrAux_mono {a b : Nat} (hab : a ≤ b) (xs : List TrackedVal) :
    maxErrAux a xs ≤ maxErrAux b xs := by
  induction xs generalizing a b with
  | nil => exact hab
  | cons x xs ih =>
    unfold maxErrAux
    cases (inferInstance : Decidable (a < x.err)) with
    | isTrue ha =>
      rw [dite_eq_left ha]
      cases (inferInstance : Decidable (b < x.err)) with
      | isTrue hb =>
        rw [dite_eq_left hb]
        exact ih (Nat.le_refl x.err)
      | isFalse hnb =>
        rw [dite_eq_right hnb]
        have hxb : x.err ≤ b := Nat.le_of_not_lt hnb
        exact ih hxb
    | isFalse hna =>
      rw [dite_eq_right hna]
      have hxa : x.err ≤ a := Nat.le_of_not_lt hna
      have hnb : ¬ b < x.err := Nat.not_lt_of_ge (Nat.le_trans hxa hab)
      rw [dite_eq_right hnb]
      exact ih hab

private theorem setErr_sound {scores : List TrackedVal} {trues : List Int} {e : Nat}
    (hpw : PointwiseContains scores trues) (hle : maxErrAux 0 scores ≤ e) :
    PointwiseContains (setErr e scores) trues := by
  induction hpw with
  | nil => exact PointwiseContains.nil
  | @cons x t xs ts hx hrest ih =>
    unfold maxErrAux at hle
    have hxle : x.err ≤ e := by
      cases (inferInstance : Decidable (0 < x.err)) with
      | isTrue hpos =>
        rw [dite_eq_left hpos] at hle
        exact Nat.le_trans (maxErrAux_ge_acc x.err xs) hle
      | isFalse hnotpos =>
        have hx0 : x.err = 0 := Nat.le_antisymm (Nat.le_of_not_lt hnotpos) (Nat.zero_le _)
        rw [hx0]
        exact Nat.zero_le e
    have hrest_le : maxErrAux 0 xs ≤ e := by
      cases (inferInstance : Decidable (0 < x.err)) with
      | isTrue hpos =>
        rw [dite_eq_left hpos] at hle
        exact Nat.le_trans (maxErrAux_mono (Nat.zero_le x.err) xs) hle
      | isFalse hnotpos =>
        rw [dite_eq_right hnotpos] at hle
        exact hle
    exact PointwiseContains.cons (TrackedVal.contains_mono hx hxle) (ih hrest_le)

/-- Uniformizing errors to `maxErr scores` preserves pointwise containment (hence `certifyTop1`
    remains 100% sound on the uniform semiorder baseline as well). -/
theorem uniformizeErr_sound (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues) :
    PointwiseContains (uniformizeErr scores) trues :=
  setErr_sound hpw (Nat.le_refl (maxErr scores))

end Ultrafine
