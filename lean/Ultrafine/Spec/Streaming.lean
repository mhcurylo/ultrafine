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

/-! ## Definitions

`cnt p l`: how many elements of `l` satisfy `p`. Two lists with equal counts for every `p` hold
the same elements equally often.
-/

example {α : Type} (p : α → Bool) : cnt p [] = 0 := rfl
example {α : Type} (p : α → Bool) (x : α) (xs : List α) :
    cnt p (x :: xs) = (p x).toNat + cnt p xs := rfl

/-- A document: its position and its interval. -/
example : Doc = (Nat × TrackedVal) := rfl
example (i : Nat) : enumFrom i [] = [] := rfl
example (i : Nat) (x : TrackedVal) (xs : List TrackedVal) :
    enumFrom i (x :: xs) = (i, x) :: enumFrom (i + 1) xs := rfl

example (a b : Int) : intMin a b = if _ : b < a then b else a := rfl
example (a b : Int) : intMax a b = if _ : a < b then b else a := rfl
/-- `none` is `+∞` for `optMin` and `−∞` for `optMax`. -/
example (b : Option Int) : optMin none b = b := rfl
example (a : Int) : optMin (some a) none = some a := rfl
example (a b : Int) : optMin (some a) (some b) = some (intMin a b) := rfl
example (b : Option Int) : optMax none b = b := rfl
example (a : Int) : optMax (some a) none = some a := rfl
example (a b : Int) : optMax (some a) (some b) = some (intMax a b) := rfl

example (t y : Int) : geB t y = decide (t ≤ y) := rfl
example (t : Int) (x : Doc) : loGe t x = geB t x.2.lo := rfl
example (t : Int) (x : Doc) : hiGt t x = decide (t < x.2.hi) := rfl
example (useSigma : Bool) (sigma : Int) (x : Doc) :
    isWin useSigma sigma x = (useSigma && decide (sigma < x.2.lo)) := rfl
example (useTau useSigma : Bool) (tau sigma : Int) (x : Doc) :
    isBoundary useTau useSigma tau sigma x =
      (!isWin useSigma sigma x && !(useTau && decide (x.2.hi < tau))) := rfl

/-- Positions of the documents with `p`. -/
example (p : Doc → Bool) : pick p [] = [] := rfl
example (p : Doc → Bool) (x : Doc) (xs : List Doc) :
    pick p (x :: xs) =
      (match p x with
       | true => x.1 :: pick p xs
       | false => pick p xs) := rfl

/-- The documents not below the cutoff. -/
example (cut : Option Int) : keepFrom cut [] = [] := rfl
example (cut : Option Int) (x : Doc) (xs : List Doc) :
    keepFrom cut (x :: xs) =
      (match below x.2.hi cut with
       | true => keepFrom cut xs
       | false => x :: keepFrom cut xs) := rfl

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

`Reach k all docs st`: some schedule covers `docs`, a part of `all`, and ends in state `st`. The
cutoff that `sync` reads is one that an accumulator over a part of `all` had.
-/

example {α : Type} : Part ([] : List α) [] [] := Part.nil
example {α : Type} {x : α} {xs ys zs : List α} (h : Part xs ys zs) : Part (x :: xs) ys (x :: zs) :=
  Part.left h
example {α : Type} {y : α} {xs ys zs : List α} (h : Part xs ys zs) : Part xs (y :: ys) (y :: zs) :=
  Part.right h
example {α : Type} {xs ys zs : List α} : Part xs ys zs → True
  | .nil => trivial
  | .left _ => trivial
  | .right _ => trivial

example (k : Nat) (all : List Doc) : Reach k all [] Stream.init := Reach.init
example {k : Nat} {all docs docs' : List Doc} {st : Stream} {x : Doc} (h : Reach k all docs st)
    (hp : Part [x] docs docs') : Reach k all docs' (st.push k x) := Reach.push h hp
example {k : Nat} {all docs other rest : List Doc} {st st' : Stream} (h : Reach k all docs st)
    (h' : Reach k all other st') (hp : Part other rest all) : Reach k all docs (st.sync st'.cut) :=
  Reach.sync h h' hp
example {k : Nat} {all da db docs : List Doc} {a b : Stream} (ha : Reach k all da a)
    (hb : Reach k all db b) (hp : Part da db docs) : Reach k all docs (a.merge k b) :=
  Reach.merge ha hb hp
example {k : Nat} {all docs : List Doc} {st : Stream} : Reach k all docs st → True
  | .init => trivial
  | .push _ _ => trivial
  | .sync _ _ _ => trivial
  | .merge _ _ _ => trivial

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

/-- A document of a dropped tile would have left the accumulator unchanged: `BlockOk` is the
    checked tile test at dot `d`, and `v + e ≤ d` for the document's own centre and error. -/
theorem block_drop_is_push {b : BlockKind} {s lo hi mn : Nat} {d : Int} {docs : List (Nat × Nat)}
    (st : Stream) (h : BlockOk b s lo hi mn d st.cut docs true) {doc : Nat × Nat}
    (hd : Mem doc docs) {v : Int} {e : Nat} (hx : v + Int.ofNat e ≤ d) (k i : Nat) {cq : Int}
    {rq2 : Nat} (hc : FloorCert (2 ^ s) ((b.doc doc.1 doc.2).key v) cq)
    (hr : RadiusCert (2 ^ s) ((b.doc doc.1 doc.2).radius e) rq2) :
    st.push k (i, ⟨cq, rq2⟩) = st :=
  Ultrafine.block_drop_is_push st h hd hx k i hc hr

/-- Cosine (identity map): when `e ≤ eMax` and `v + eMax < cut`, skipping the per-document error
    load leaves the accumulator identical to `push`. -/
theorem cosine_lazy_skip_is_push (v : Int) (e eMax k i : Nat) (st : Stream)
    (he : e ≤ eMax) (hc : below (v + Int.ofNat eMax) st.cut = true) :
    st.push k (i, ⟨v, e⟩) = st :=
  Ultrafine.cosine_lazy_skip_is_push v e eMax k i st he hc

/-- A push never lowers the cutoff, so a test against an earlier cutoff stays valid. -/
theorem push_cut_ge {k : Nat} {st : Stream} {x : Doc} {c : Int} (h : st.cut = some c) :
    ∃ c', (st.push k x).cut = some c' ∧ c ≤ c' :=
  Ultrafine.push_cut_ge h

/-- Cosine: a tile dropped on its largest centre `m` at an earlier cutoff `c` holds only documents
    that would have left the accumulator unchanged. -/
theorem cosine_tile_drop_is_push {v m c c' : Int} {e eMax : Nat} (k i : Nat) (st : Stream)
    (hv : v ≤ m) (he : e ≤ eMax) (h : m + Int.ofNat eMax < c) (hcut : st.cut = some c')
    (hcc : c ≤ c') : st.push k (i, ⟨v, e⟩) = st :=
  Ultrafine.cosine_tile_drop_is_push k i st hv he h hcut hcc

/-- `block_drop_is_push` for a tile dropped at an earlier cutoff `c`. -/
theorem block_drop_is_push_later {b : BlockKind} {s lo hi mn : Nat} {d c c' : Int}
    {docs : List (Nat × Nat)} (st : Stream) (h : BlockOk b s lo hi mn d (some c) docs true)
    (hcut : st.cut = some c') (hcc : c ≤ c') {doc : Nat × Nat} (hd : Mem doc docs) {v : Int}
    {e : Nat} (hx : v + Int.ofNat e ≤ d) (k i : Nat) {cq : Int} {rq2 : Nat}
    (hc : FloorCert (2 ^ s) ((b.doc doc.1 doc.2).key v) cq)
    (hr : RadiusCert (2 ^ s) ((b.doc doc.1 doc.2).radius e) rq2) :
    st.push k (i, ⟨cq, rq2⟩) = st :=
  Ultrafine.block_drop_is_push_later st h hcut hcc hd hx k i hc hr

/-- Every document of a dropped hybrid tile whose upper end `v + e` is at most the tested dot `d`
    leaves the accumulator unchanged. -/
theorem hybrid_block_drop_is_push {W C s sMax : Nat} {d : Int} {scores : List Nat}
    (st : Stream) (h : HybridBlockOk W C s sMax d st.cut scores true) {S : Nat}
    (hS : Mem S scores) {v : Int} {e : Nat} (hx : v + Int.ofNat e ≤ d) (k i : Nat) {cq : Int}
    {rq2 : Nat} (hc : FloorCert (2 ^ s) ((MetricKind.hybrid W C S).key v) cq)
    (hr : RadiusCert (2 ^ s) ((MetricKind.hybrid W C S).radius e) rq2) :
    st.push k (i, ⟨cq, rq2⟩) = st :=
  Ultrafine.hybrid_block_drop_is_push st h hS hx k i hc hr

/-- `hybrid_block_drop_is_push` for a tile dropped at an earlier cutoff `c`. -/
theorem hybrid_block_drop_is_push_later {W C s sMax : Nat} {d c c' : Int}
    {scores : List Nat} (st : Stream) (h : HybridBlockOk W C s sMax d (some c) scores true)
    (hcut : st.cut = some c') (hcc : c ≤ c') {S : Nat} (hS : Mem S scores) {v : Int}
    {e : Nat} (hx : v + Int.ofNat e ≤ d) (k i : Nat) {cq : Int} {rq2 : Nat}
    (hc : FloorCert (2 ^ s) ((MetricKind.hybrid W C S).key v) cq)
    (hr : RadiusCert (2 ^ s) ((MetricKind.hybrid W C S).radius e) rq2) :
    st.push k (i, ⟨cq, rq2⟩) = st :=
  Ultrafine.hybrid_block_drop_is_push_later st h hcut hcc hS hx k i hc hr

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

/-- Per-document `e_max` pre-skip (`IntMap::push_ids`): skipping with `eMax ≥ e` leaves the
    streaming accumulator identical to `push`. -/
theorem streaming_lazy_skip_emax (m : MetricKind) (s : Nat) (v : Int) {e eMax : Nat} (k i : Nat)
    (st : Stream) {cq : Int} {rq2 : Nat} (he : e ≤ eMax)
    (hc : FloorCert (2 ^ s) (m.key v) cq) (hr : RadiusCert (2 ^ s) (m.radius e) rq2)
    (hskip : skipSpec (2 ^ s) (m.key (v + Int.ofNat eMax)) st.cut = true) :
    st.push k (i, ⟨cq, rq2⟩) = st :=
  lazy_skip_emax_is_push m s v k i st he hc hr hskip

/-! ## Segmented scans over `TrackedVal` intervals -/

example (k : Nat) (st : Stream) : pushList k st [] = st := rfl
example (k : Nat) (st : Stream) (x : Doc) (xs : List Doc) :
    pushList k st (x :: xs) = pushList k (st.push k x) xs := rfl
example (k : Nat) (seg : List Doc) : scanSegment k seg = pushList k Stream.init seg := rfl
example : concatDocs [] = [] := rfl
example (s : List Doc) (ss : List (List Doc)) : concatDocs (s :: ss) = s ++ concatDocs ss := rfl
example (k : Nat) : scanSegmented k [] = Stream.init := rfl
example (k : Nat) (s : List Doc) (ss : List (List Doc)) :
    scanSegmented k (s :: ss) = Stream.merge k (scanSegment k s) (scanSegmented k ss) := rfl
example (k : Nat) : scanSegmentedRev k [] = Stream.init := rfl
example (k : Nat) (s : List Doc) (ss : List (List Doc)) :
    scanSegmentedRev k (s :: ss) = Stream.merge k (scanSegmentedRev k ss) (scanSegment k s) := rfl

/-- Scanning `TrackedVal` intervals split across segments and merging left-to-right finalizes to
    `certifyTopK k scores`. -/
theorem streaming_segmented_certificate (k : Nat) (hk : 0 < k) (scores : List TrackedVal)
    (hn : k ≤ scores.length) (segs : List (List Doc))
    (hsegs : concatDocs segs = enumFrom 0 scores) :
    SameResult ((scanSegmented k segs).finalize k scores.length) (certifyTopK k scores) :=
  segmented_streaming_eq_certify k hk scores hn segs hsegs

/-- Scanning `TrackedVal` intervals split across segments and merging right-to-left (reversed
    segment order) also finalizes to `certifyTopK k scores`. -/
theorem streaming_segmented_rev_certificate (k : Nat) (hk : 0 < k) (scores : List TrackedVal)
    (hn : k ≤ scores.length) (segs : List (List Doc))
    (hsegs : concatDocs segs = enumFrom 0 scores) :
    SameResult ((scanSegmentedRev k segs).finalize k scores.length) (certifyTopK k scores) :=
  segmented_streaming_rev_eq_certify k hk scores hn segs hsegs

end Ultrafine.Spec
