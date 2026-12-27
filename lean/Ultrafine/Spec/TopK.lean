import Ultrafine.Spec.Interval
import Ultrafine.Guard.TieClass

/-!
# Spec: top-1 and top-k certificates

Input: one `TrackedVal` per document, in document order. Output: a partition of the indices
into sure winners, pruned documents, and a boundary set that must be rescored exactly. The
certificate is computed on intervals only; the theorems relate it to the unknown exact scores
`trues`, assuming only `PointwiseContains scores trues`.

The theorems of this file bound the certificate from one side: putting every document in
`boundary` would satisfy them too. `Spec/Exact` has the other side (the boundary holds only
documents that the intervals leave undecided) and what the search returns.

Rust: `certify_topk_scores` and `StreamingTopK`, `rust/src/engine/certify.rs`. Differentially
tested against `ultrafine-guard --mode topk` (`rust/tests/differential_lean.rs`).
-/

namespace Ultrafine.Spec

/-! ## Top-1

```
inductive Top1Verdict where
  | empty
  | certifiedSafe (topIdx : Nat) (topScore : TrackedVal)
  | ambiguous (topIdx : Nat) (topScore : TrackedVal) (overlapping : List Nat)
```
-/

example : Top1Verdict := .empty
example (i : Nat) (s : TrackedVal) : Top1Verdict := .certifiedSafe i s
example (i : Nat) (s : TrackedVal) (ov : List Nat) : Top1Verdict := .ambiguous i s ov
example : Top1Verdict → Unit
  | .empty => ()
  | .certifiedSafe _ _ => ()
  | .ambiguous _ _ _ => ()

/-- Argmax by midpoint `val`; the first index wins a tie. -/
example (idx bestIdx : Nat) (best : TrackedVal) :
    argmaxValAux idx bestIdx best [] = (bestIdx, best) := rfl
example (idx bestIdx : Nat) (best x : TrackedVal) (xs : List TrackedVal) :
    argmaxValAux idx bestIdx best (x :: xs) =
      (if _ : best.val < x.val then argmaxValAux (idx + 1) idx x xs
       else argmaxValAux (idx + 1) bestIdx best xs) := rfl
example : argmaxVal [] = none := rfl
example (x : TrackedVal) (xs : List TrackedVal) :
    argmaxVal (x :: xs) = some (argmaxValAux 1 0 x xs) := rfl

/-- Indices other than `topIdx` whose interval is not strictly below `topScore`. -/
example (idx topIdx : Nat) (topScore : TrackedVal) :
    overlappingAux idx topIdx topScore [] = [] := rfl
example (idx topIdx : Nat) (topScore x : TrackedVal) (xs : List TrackedVal) :
    overlappingAux idx topIdx topScore (x :: xs) =
      (if _ : idx = topIdx then overlappingAux (idx + 1) topIdx topScore xs
       else if _ : intervalLt x topScore then overlappingAux (idx + 1) topIdx topScore xs
       else idx :: overlappingAux (idx + 1) topIdx topScore xs) := rfl

example (scores : List TrackedVal) :
    certifyTop1 scores =
      (match argmaxVal scores with
       | none => .empty
       | some (topIdx, topScore) =>
           match overlappingAux 0 topIdx topScore scores with
           | [] => .certifiedSafe topIdx topScore
           | c :: cs => .ambiguous topIdx topScore (c :: cs)) := rfl

/-- `--uniform` mode: widen every interval to the largest error in the list. -/
example (scores : List TrackedVal) : uniformizeErr scores = setErr (maxErr scores) scores := rfl
example (scores : List TrackedVal) : maxErr scores = maxErrAux 0 scores := rfl
example (acc : Nat) : maxErrAux acc [] = acc := rfl
example (acc : Nat) (x : TrackedVal) (xs : List TrackedVal) :
    maxErrAux acc (x :: xs) =
      (if _ : acc < x.err then maxErrAux x.err xs else maxErrAux acc xs) := rfl
example (e : Nat) : setErr e [] = [] := rfl
example (e : Nat) (x : TrackedVal) (xs : List TrackedVal) :
    setErr e (x :: xs) = ⟨x.val, e⟩ :: setErr e xs := rfl

/-! ## Counting

`countTrueGt t ts` / `countTrueGe t ts`: how many exact scores are `> t` / `≥ t`. The rank
statements are phrased with these, so a document is compared against the whole list,
including itself in the `≥` count.
-/

example (t : Int) : countTrueGt t [] = 0 := rfl
example (t y : Int) (ys : List Int) :
    countTrueGt t (y :: ys) =
      (if _ : t < y then countTrueGt t ys + 1 else countTrueGt t ys) := rfl
example (t : Int) : countTrueGe t [] = 0 := rfl
example (t y : Int) (ys : List Int) :
    countTrueGe t (y :: ys) =
      (if _ : t ≤ y then countTrueGe t ys + 1 else countTrueGe t ys) := rfl

example (tau : Int) : countLoGe tau [] = 0 := rfl
example (tau : Int) (x : TrackedVal) (xs : List TrackedVal) :
    countLoGe tau (x :: xs) =
      (if _ : tau ≤ x.lo then countLoGe tau xs + 1 else countLoGe tau xs) := rfl
example (sigma : Int) : countHiGt sigma [] = 0 := rfl
example (sigma : Int) (x : TrackedVal) (xs : List TrackedVal) :
    countHiGt sigma (x :: xs) =
      (if _ : sigma < x.hi then countHiGt sigma xs + 1 else countHiGt sigma xs) := rfl

/-! ## Top-k result

```
structure TopKResult where
  sureWinners : List Nat
  boundary    : List Nat
  tau         : Int
  sigma       : Int
```

Indices in neither `sureWinners` nor `boundary` are pruned.
-/

example (w b : List Nat) (t s : Int) :
    (TopKResult.mk w b t s).sureWinners = w ∧ (TopKResult.mk w b t s).boundary = b ∧
      (TopKResult.mk w b t s).tau = t ∧ (TopKResult.mk w b t s).sigma = s :=
  ⟨rfl, rfl, rfl, rfl⟩
example (r : TopKResult) : r = ⟨r.sureWinners, r.boundary, r.tau, r.sigma⟩ := rfl

/-! ## Classification for given thresholds

* sure winner: `sigma < lo` (only if at most `k` intervals have `hi > sigma`);
* pruned: `hi < tau` (only if at least `k` intervals have `lo ≥ tau`);
* boundary: everything else.
-/

example (sigma : Int) (idx : Nat) : winnersAux sigma idx [] = [] := rfl
example (sigma : Int) (idx : Nat) (x : TrackedVal) (xs : List TrackedVal) :
    winnersAux sigma idx (x :: xs) =
      (if _ : sigma < x.lo then idx :: winnersAux sigma (idx + 1) xs
       else winnersAux sigma (idx + 1) xs) := rfl

example (tau sigma : Int) (useTau useSigma : Bool) (idx : Nat) :
    boundaryAux tau sigma useTau useSigma idx [] = [] := rfl
example (tau sigma : Int) (useTau useSigma : Bool) (idx : Nat) (x : TrackedVal)
    (xs : List TrackedVal) :
    boundaryAux tau sigma useTau useSigma idx (x :: xs) =
      (let isWin : Bool :=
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
           | false => idx :: boundaryAux tau sigma useTau useSigma (idx + 1) xs) := rfl

example (k : Nat) (tau sigma : Int) (scores : List TrackedVal) :
    certifyTopKWithThresholds k tau sigma scores =
      (let useTau : Bool := if _ : k ≤ countLoGe tau scores then true else false
       let useSigma : Bool := if _ : countHiGt sigma scores ≤ k then true else false
       let ws := match useSigma with
         | true => winnersAux sigma 0 scores
         | false => []
       let bs := boundaryAux tau sigma useTau useSigma 0 scores
       { sureWinners := ws, boundary := bs, tau := tau, sigma := sigma }) := rfl

/-! ## Threshold selection

`topDescAux cap [] xs`: the `cap` largest values of `xs`, descending. For `k > 0` and non-empty
`scores`, `tau` is the `k`-th largest lower bound and `sigma` is the `(k+1)`-th largest upper
bound, or `minInt los - 1` when `scores.length ≤ k`. When `k = 0` or `scores = []`, both classes
and both thresholds are empty / zero.
-/

example (v : Int) : insertTopDesc 0 v [] = [] := rfl
example (c : Nat) (v : Int) : insertTopDesc (c + 1) v [] = [v] := rfl
example (v x : Int) (xs : List Int) : insertTopDesc 0 v (x :: xs) = [] := rfl
example (c : Nat) (v x : Int) (xs : List Int) :
    insertTopDesc (c + 1) v (x :: xs) =
      (if _ : x < v then v :: insertTopDesc c x xs else x :: insertTopDesc c v xs) := rfl

example (cap : Nat) (acc : List Int) : topDescAux cap acc [] = acc := rfl
example (cap : Nat) (acc : List Int) (x : Int) (xs : List Int) :
    topDescAux cap acc (x :: xs) = topDescAux cap (insertTopDesc cap x acc) xs := rfl

example (d : Int) : listLast d [] = d := rfl
example (d x : Int) : listLast d [x] = x := rfl
example (d x y : Int) (ys : List Int) : listLast d (x :: y :: ys) = listLast d (y :: ys) := rfl

example (acc : Int) : minIntAux acc [] = acc := rfl
example (acc x : Int) (xs : List Int) :
    minIntAux acc (x :: xs) = (if _ : x < acc then minIntAux x xs else minIntAux acc xs) := rfl
example : minInt [] = 0 := rfl
example (x : Int) (xs : List Int) : minInt (x :: xs) = minIntAux x xs := rfl

example (scores : List TrackedVal) :
    certifyTopK 0 scores = { sureWinners := [], boundary := [], tau := 0, sigma := 0 } := rfl
example (k : Nat) :
    certifyTopK (k + 1) [] = { sureWinners := [], boundary := [], tau := 0, sigma := 0 } := rfl
example (k : Nat) (s : TrackedVal) (ss : List TrackedVal) :
    certifyTopK (k + 1) (s :: ss) =
      (let scores := s :: ss
       let los := scores.map TrackedVal.lo
       let his := scores.map TrackedVal.hi
       let topLo := topDescAux (k + 1) [] los
       let topHi := topDescAux (k + 2) [] his
       let tau := listLast 0 topLo
       let sigma :=
         if _ : scores.length ≤ k + 1 then minInt los - 1 else listLast 0 topHi
       certifyTopKWithThresholds (k + 1) tau sigma scores) := rfl

/-! ## Headline theorems: top-1 -/

/-- A `certifiedSafe` verdict names the strict exact argmax: every other document's exact
    score is strictly smaller. -/
theorem top1_sound (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (topIdx : Nat) (topScore : TrackedVal)
    (hcert : certifyTop1 scores = .certifiedSafe topIdx topScore) :
    ∃ tTop : Int, AtIdx trues topIdx tTop ∧
      ∀ j : Nat, ∀ tj : Int, AtIdx trues j tj → j ≠ topIdx → tj < tTop :=
  certifyTop1_sound scores trues hpw topIdx topScore hcert

/-- An `ambiguous` verdict: every document outside `topIdx :: overlapping` has an exact score
    strictly below `topIdx`'s, so rescoring that set exactly finds the exact argmax. -/
theorem top1_fallback_sound (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (topIdx : Nat) (topScore : TrackedVal) (overlapping : List Nat)
    (hcert : certifyTop1 scores = .ambiguous topIdx topScore overlapping) :
    ∃ tTop : Int, AtIdx trues topIdx tTop ∧
      ∀ j : Nat, ∀ tj : Int, AtIdx trues j tj → j ≠ topIdx → ¬ Mem j overlapping →
        tj < tTop :=
  certifyTop1_fallback_sound scores trues hpw topIdx topScore overlapping hcert

/-- Widening to the maximum error keeps containment. -/
theorem uniform_err_sound (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues) :
    PointwiseContains (uniformizeErr scores) trues :=
  uniformizeErr_sound scores trues hpw

/-! ## Headline theorems: top-k -/

/-- A sure winner has at most `k` documents, itself included, with exact score `≥` its own.
    It is in every exact top-k, whichever way ties are broken. -/
theorem topk_winners_sound (k : Nat) (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (i : Nat) (ti : Int) (hat : AtIdx trues i ti)
    (hmem : Mem i (certifyTopK k scores).sureWinners) :
    countTrueGe ti trues ≤ k :=
  certifyTopK_winners_sound k scores trues hpw i ti hat hmem

/-- A pruned document has at least `k` documents with a strictly larger exact score. It is in
    no exact top-k, whichever way ties are broken. -/
theorem topk_pruned_sound (k : Nat) (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (j : Nat) (tj : Int) (hat : AtIdx trues j tj)
    (hnw : ¬ Mem j (certifyTopK k scores).sureWinners)
    (hnb : ¬ Mem j (certifyTopK k scores).boundary) :
    k ≤ countTrueGt tj trues :=
  certifyTopK_pruned_sound k scores trues hpw j tj hat hnw hnb

/-- No document that belongs to the top `k` on exact score (fewer than `k` strictly better) is
    pruned. This is the completeness direction: exact rescoring of `sureWinners ++ boundary`
    sees every candidate. -/
theorem topk_tie_class_complete (k : Nat) (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (i : Nat) (ti : Int) (hat : AtIdx trues i ti) (hgt : countTrueGt ti trues < k) :
    Mem i (certifyTopK k scores).sureWinners ∨ Mem i (certifyTopK k scores).boundary :=
  tie_class_complete k scores trues hpw i ti hat hgt

/-- Threshold-agnostic sure-winner soundness: holds for any `(tau, sigma)`. -/
theorem topk_with_thresholds_winners_sound (k : Nat) (tau sigma : Int)
    (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (i : Nat) (ti : Int) (hat : AtIdx trues i ti)
    (hmem : Mem i (certifyTopKWithThresholds k tau sigma scores).sureWinners) :
    countTrueGe ti trues ≤ k :=
  certifyTopKWithThresholds_winners_sound k tau sigma scores trues hpw i ti hat hmem

/-- Threshold-agnostic pruned soundness: holds for any `(tau, sigma)`. -/
theorem topk_with_thresholds_pruned_sound (k : Nat) (tau sigma : Int)
    (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (j : Nat) (tj : Int) (hat : AtIdx trues j tj)
    (hnw : ¬ Mem j (certifyTopKWithThresholds k tau sigma scores).sureWinners)
    (hnb : ¬ Mem j (certifyTopKWithThresholds k tau sigma scores).boundary) :
    k ≤ countTrueGt tj trues :=
  certifyTopKWithThresholds_pruned_sound k tau sigma scores trues hpw j tj hat hnw hnb

/-- At `k = 0`, `certifyTopK` returns empty classes and zero thresholds. -/
theorem topk_zero (scores : List TrackedVal) :
    certifyTopK 0 scores = { sureWinners := [], boundary := [], tau := 0, sigma := 0 } :=
  certifyTopK_zero scores

/-- On an empty score list, `certifyTopK` returns empty classes and zero thresholds. -/
theorem topk_nil (k : Nat) :
    certifyTopK k [] = { sureWinners := [], boundary := [], tau := 0, sigma := 0 } :=
  certifyTopK_nil k

/-- A document in an exact tie that straddles position `k` (fewer than `k` strictly better,
    at least `k + 1` at least as good) is a boundary document, never a sure winner. The id
    tie-break is applied after exact rescoring, outside this certificate. -/
theorem topk_tie_class_survives (k : Nat) (scores : List TrackedVal) (trues : List Int)
    (hpw : PointwiseContains scores trues)
    (i : Nat) (ti : Int) (hat : AtIdx trues i ti)
    (hge : k + 1 ≤ countTrueGe ti trues) (hgt : countTrueGt ti trues < k) :
    ¬ Mem i (certifyTopK k scores).sureWinners ∧ Mem i (certifyTopK k scores).boundary :=
  tie_class_survives k scores trues hpw i ti hat hge hgt

/-- Dot / L2 / hybrid: a sure winner's whole tie class fits inside the top `k`. The statement of
    `metric_topk_winners_sound` (`Spec/Metric`), listed here with the other tie-class theorems. -/
theorem metric_winner_class_sound (P k : Nat) (scores : List TrackedVal) (keys floors : List Int)
    (hpw : PointwiseContains scores floors) (hf : FloorOf P keys floors)
    (i : Nat) (Ki : Int) (hat : AtIdx keys i Ki) (hw : Mem i (certifyTopK k scores).sureWinners) :
    countTrueGe Ki keys ≤ k :=
  metric_winner_class_fits P k scores keys floors hpw hf i Ki hat hw

end Ultrafine.Spec
