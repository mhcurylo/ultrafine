import Ultrafine.Spec.TopK
import Ultrafine.Spec.Metric
import Ultrafine.Guard.Streaming

/-!
# Spec: the scan in pieces

The engine scans in pieces on several threads. Each piece keeps the `k` largest lower ends, the
`k + 1` largest upper ends, a cutoff, and the documents not yet dropped; it drops a document
whose upper end is below the cutoff. Pieces raise their cutoff to that of others at any time and
are merged in any order. The theorem: the result is that of `certifyTopK` on all intervals, with
equal thresholds and, up to order, equal classes. The certificate therefore does not depend on
the number of threads or on timing.

Rust: `StreamingTopK`, `rust/src/engine/certify.rs`; the scan loop, `rust/src/engine/scan.rs`.
The scores are those of the documents that the scan visits (live, and passing the filter), and
`k` is already capped at their number.
-/

namespace Ultrafine.Spec

/-! ## Definitions -/

example : Doc = (Nat × TrackedVal) := rfl

example (s : Stream) : s = ⟨s.topLo, s.topHi, s.minLo, s.cut, s.survivors⟩ := rfl
example : Stream.init = ⟨[], [], none, none, []⟩ := rfl

example (hi : Int) : below hi none = false := rfl
example (hi c : Int) : below hi (some c) = decide (hi < c) := rfl

example (k : Nat) (lo hi : List Int) (cut : Option Int) :
    raiseCut k lo hi cut =
      if _ : lo.length = k ∧ hi.length = k + 1 then
        optMax cut (some (intMin (listLast 0 lo) (listLast 0 hi)))
      else cut := rfl

example (k : Nat) (st : Stream) (x : Doc) :
    st.push k x =
      (match below x.2.hi st.cut with
      | true => st
      | false =>
        ⟨insertTopDesc k x.2.lo st.topLo, insertTopDesc (k + 1) x.2.hi st.topHi,
          optMin st.minLo (some x.2.lo),
          raiseCut k (insertTopDesc k x.2.lo st.topLo) (insertTopDesc (k + 1) x.2.hi st.topHi)
            st.cut,
          x :: st.survivors⟩) := rfl

example (st : Stream) (c : Option Int) : st.sync c = { st with cut := optMax st.cut c } := rfl

example (k : Nat) (a b : Stream) :
    a.merge k b =
      (let lo := topDescAux k a.topLo b.topLo
       let hi := topDescAux (k + 1) a.topHi b.topHi
       let cut := raiseCut k lo hi a.cut
       ⟨lo, hi, optMin a.minLo b.minLo, cut,
         keepFrom cut a.survivors ++ keepFrom cut b.survivors⟩) := rfl

example (k n : Nat) (st : Stream) :
    st.finalize k n =
      (let tau := listLast 0 st.topLo
       let sigma := if _ : n ≤ k then st.minLo.getD 0 - 1 else listLast 0 st.topHi
       let useTau := decide (k ≤ cnt (loGe tau) st.survivors)
       let useSigma := decide (cnt (hiGt sigma) st.survivors ≤ k)
       ⟨pick (isWin useSigma sigma) st.survivors,
         pick (isBoundary useTau useSigma tau sigma) st.survivors, tau, sigma⟩) := rfl

example (a b : TopKResult) :
    SameResult a b ↔
      (a.tau = b.tau ∧ a.sigma = b.sigma ∧
        (∀ q : Nat → Bool, cnt q a.sureWinners = cnt q b.sureWinners) ∧
        (∀ q : Nat → Bool, cnt q a.boundary = cnt q b.boundary)) := Iff.rfl

/-! ## Schedules

```
inductive Part : List α → List α → List α → Prop      -- the third interleaves the first two
  | nil : Part [] [] []
  | left : Part xs ys zs → Part (x :: xs) ys (x :: zs)
  | right : Part xs ys zs → Part xs (y :: ys) (y :: zs)

inductive Reach (k : Nat) (all : List Doc) : List Doc → Stream → Prop
  | init : Reach k all [] Stream.init
  | push : Reach k all docs st → Part [x] docs docs' → Reach k all docs' (st.push k x)
  | sync : Reach k all docs st → Reach k all other st' → Part other rest all →
      Reach k all docs (st.sync st'.cut)
  | merge : Reach k all da a → Reach k all db b → Part da db docs →
      Reach k all docs (a.merge k b)
```
-/

/-! ## Headline theorems -/

/-- Every schedule that covers all documents ends in the certificate of `certifyTopK`. -/
theorem streaming_certificate (k : Nat) (hk : 0 < k) (scores : List TrackedVal)
    (hn : k ≤ scores.length) (st : Stream)
    (h : Reach k (enumFrom 0 scores) (enumFrom 0 scores) st) :
    SameResult (st.finalize k scores.length) (certifyTopK k scores) :=
  streaming_eq_certify k hk scores hn st h

/-- A document that a checked Dot, L2 or hybrid step skips would have left the accumulator
    unchanged, so skipping it is a `push`. -/
theorem lazy_skip_is_push (m : MetricKind) (s : Nat) (v : Int) (e : Nat) (k i : Nat)
    (st : Stream) (step : MetricStep) (h : StepOk m s v e st.cut step)
    (hs : step.skip = true) : st.push k (i, ⟨step.cq, step.rq2⟩) = st :=
  Ultrafine.lazy_skip_is_push m s v e k i st step h hs

/-- Cosine (identity map): when `e ≤ eMax` and `v + eMax < cut`, skipping the per-document error
    load leaves the accumulator identical to `push`. -/
theorem cosine_lazy_skip_is_push (v : Int) (e eMax k i : Nat) (st : Stream)
    (he : e ≤ eMax) (hc : below (v + Int.ofNat eMax) st.cut = true) :
    st.push k (i, ⟨v, e⟩) = st :=
  Ultrafine.cosine_lazy_skip_is_push v e eMax k i st he hc

/-- Cosine threshold form: `v < c - eMax` implies `v + eMax < c`. -/
theorem cosine_lazy_v_thresh_sound (v c : Int) (eMax : Nat)
    (h : v < c - Int.ofNat eMax) : v + Int.ofNat eMax < c :=
  Ultrafine.cosine_lazy_v_thresh_sound v c eMax h

example (eMax : Nat) : lazyVThresh none eMax = -9223372036854775808 := rfl
example (c : Int) (eMax : Nat) :
    lazyVThresh (some c) eMax =
      if _ : c - Int.ofNat eMax ≤ -9223372036854775808 then -9223372036854775808
      else c - Int.ofNat eMax := rfl

/-- Cosine: skipping an `i64` centre below the engine's threshold (`ultrafine-guard --mode
    cosine-skip`) is a `push`. -/
theorem cosine_checked_skip_is_push (v : Int) (e eMax k i : Nat) (st : Stream) (he : e ≤ eMax)
    (hv : -9223372036854775808 ≤ v) (h : v < lazyVThresh st.cut eMax) :
    st.push k (i, ⟨v, e⟩) = st :=
  lazyVThresh_skip_is_push v e eMax k i st he hv h

end Ultrafine.Spec
