import Ultrafine.Spec.Streaming
import Ultrafine.Spec.Wal
import Ultrafine.Guard.SearchCheck
import Ultrafine.Guard.Tight
import Ultrafine.Wal.Ranking

/-!
# Spec: what a dense search returns

`Spec/TopK` says what the certificate claims about single documents. This file states the result
of the whole search: the first `k` documents of the exact order, as a list, for every schedule of
the scan, with or without the refinement pass, and the ties that follow them.

The last pass (`finish_segments`, `rust/src/engine/finish.rs`) reads the exact key of every sure
winner and boundary document, sorts the boundary, takes its first `k − |sure winners|`, and sorts
them together with the sure winners.

The tie rank of a document is its id in a store (`ById`) and its position in a bare index
(`BySlot`). Ids are distinct in every replayed store (`store_ids_distinct`), so ties never leave the
order open, and the ranking does not depend on the write history (`ranking_history_independent`).

Assumed: the sort of the last pass is a sort by `beats`, and the intervals contain the exact
keys (`Spec/Dot`, `Spec/Metric`). Exact means relative to the stored `INT16` vectors.

Rust: `ultrafine-guard --mode search` runs `searchRun` on the intervals and exact keys of real
store searches and compares ids, ties and certificate (`rust/tests/differential_lean.rs`).
-/

namespace Ultrafine.Spec

/-! ## The exact order -/

/-- A document: its rank in the tie order, and its exact key. -/
example : Keyed = (Nat × Int) := rfl

/-- Larger key first, then smaller tie rank. -/
theorem exact_order (a b : Keyed) : beats a b = true ↔ (b.2 < a.2 ∨ (a.2 = b.2 ∧ a.1 < b.1)) :=
  beats_iff a b

/-- It is a strict total order on documents with distinct tie ranks. -/
theorem exact_order_strict_total :
    (∀ a, beats a a = false) ∧
      (∀ a b c, beats a b = true → beats b c = true → beats a c = true) ∧
      ∀ a b : Keyed, a.1 ≠ b.1 → beats a b = true ∨ beats b a = true := by
  refine ⟨beats_irrefl, fun _ _ _ => beats_trans, fun a b h => ?_⟩
  cases h2 : beats a b with
  | true => exact Or.inl rfl
  | false => exact Or.inr (beats_total h h2)

example (l : List Keyed) :
    DistinctK l ↔ ∀ t : Nat, cnt (fun x : Keyed => decide (x.1 = t)) l ≤ 1 := Iff.rfl

example (d : Keyed) : insertK d [] = [d] := rfl
example (d x : Keyed) (xs : List Keyed) :
    insertK d (x :: xs) =
      (match beats d x with
       | true => d :: x :: xs
       | false => x :: insertK d xs) := rfl
example : sortK [] = [] := rfl
example (d : Keyed) (ds : List Keyed) : sortK (d :: ds) = insertK d (sortK ds) := rfl

/-- `sortK docs` is `docs` in the exact order. -/
theorem brute_force_sorted (docs : List Keyed) (hd : DistinctK docs) :
    SortedBy (fun a b => beats a b = true) (sortK docs) ∧
      ∀ q : Keyed → Bool, cnt q (sortK docs) = cnt q docs :=
  ⟨sortedK_sortK docs hd, fun q => cnt_sortK q docs⟩

/-- Every sort of `docs` by the exact order returns `sortK docs`. -/
theorem brute_force_unique (docs L : List Keyed) (hd : DistinctK docs)
    (hs : SortedBy (fun a b => beats a b = true) L) (hm : ∀ d, Mem d L ↔ Mem d docs) :
    L = sortK docs :=
  sortedK_ext L (sortK docs) hs (sortedK_sortK docs hd) (fun d => (hm d).trans (mem_sortK docs d).symm)

/-- It is a well-order: every non-empty set of documents with distinct tie ranks has a first one. -/
theorem exact_order_has_first (x : Keyed) (xs : List Keyed) (hd : DistinctK (x :: xs)) :
    ∃ d, Mem d (x :: xs) ∧ ∀ y, Mem y (x :: xs) → y = d ∨ beats d y = true := by
  have hs := sortedK_sortK (x :: xs) hd
  have hm := mem_sortK (x :: xs)
  cases h : sortK (x :: xs) with
  | nil => rw [h] at hm; exact nomatch (hm x).mpr Mem.head
  | cons d ds =>
    rw [h] at hs hm
    refine ⟨d, (hm d).mp Mem.head, fun y hy => ?_⟩
    cases mem_cons_elim ((hm y).mpr hy) with
    | inl e => exact Or.inl e
    | inr h2 => exact Or.inr (hs.1 y h2)

/-! ## The ranking of a store -/

/-- The live records that a filter admits, in slot order, with their ids as tie ranks. -/
example {Vec Pl : Type} (keep : Nat → Vec × Pl → Bool) (key : Vec → Int) :
    storeDocs keep key [] = [] := rfl
example {Vec Pl : Type} (keep : Nat → Vec × Pl → Bool) (key : Vec → Int)
    (rest : WalStore Nat Vec Pl) :
    storeDocs keep key (.tombstone :: rest) = storeDocs keep key rest := rfl
example {Vec Pl : Type} (keep : Nat → Vec × Pl → Bool) (key : Vec → Int) (k : Nat) (v : Vec)
    (p : Pl) (rest : WalStore Nat Vec Pl) :
    storeDocs keep key (.live k v p :: rest) =
      (match keep k (v, p) with
       | true => (k, key v) :: storeDocs keep key rest
       | false => storeDocs keep key rest) := rfl

/-- The searched documents are the admitted records that `lookup` returns. -/
theorem store_docs_are_reads {Vec Pl : Type} (keep : Nat → Vec × Pl → Bool) (key : Vec → Int)
    (s : WalStore Nat Vec Pl) (h : OneLive s) (d : Keyed) :
    Mem d (storeDocs keep key s) ↔
      ∃ r, lookup s d.1 = some r ∧ keep d.1 r = true ∧ d.2 = key r.1 :=
  mem_storeDocs_iff keep key d s h

/-- `DistinctK`, the hypothesis of the search theorems, holds for every replayed store. -/
theorem store_ids_distinct {Vec Pl : Type} (keep : Nat → Vec × Pl → Bool) (key : Vec → Int)
    (log : List (WalOp Nat Vec Pl)) : DistinctK (storeDocs keep key (replay [] log)) :=
  storeDocs_distinct keep key _ (wal_one_live log [] trivial)

/-- Two write histories that read the same rank the same, whatever the order of their slots. -/
theorem ranking_history_independent {Vec Pl : Type} (keep : Nat → Vec × Pl → Bool)
    (key : Vec → Int) (log1 log2 : List (WalOp Nat Vec Pl))
    (h : StoreEquiv (replay [] log1) (replay [] log2)) :
    sortK (storeDocs keep key (replay [] log1)) = sortK (storeDocs keep key (replay [] log2)) :=
  ranking_of_equiv keep key (wal_one_live log1 [] trivial) (wal_one_live log2 [] trivial) h

/-- Compaction does not change the ranking. -/
theorem ranking_compact {Vec Pl : Type} (keep : Nat → Vec × Pl → Bool) (key : Vec → Int)
    (s : WalStore Nat Vec Pl) (h : OneLive s) :
    sortK (storeDocs keep key (compact s)) = sortK (storeDocs keep key s) :=
  ranking_of_equiv keep key (oneLive_compact s h) h (compact_preserves_live s)

/-! ## The certificate is a partition, and no smaller boundary is possible -/

/-- The positions `i, i + 1, …, i + n − 1`. -/
example (i : Nat) : allPos i 0 = [] := rfl
example (i n : Nat) : allPos i (n + 1) = i :: allPos (i + 1) n := rfl

/-- Every position is in exactly one of `sureWinners`, `boundary` and the rest, once. -/
theorem topk_partition (k : Nat) (tau sigma : Int) (scores : List TrackedVal) :
    ∃ pruned : List Nat, ∀ q : Nat → Bool,
      cnt q (certifyTopKWithThresholds k tau sigma scores).sureWinners +
        cnt q (certifyTopKWithThresholds k tau sigma scores).boundary + cnt q pruned =
      cnt q (allPos 0 scores.length) :=
  certify_partition k tau sigma scores

/-- A boundary document may be in the top `k`: some exact scores within the intervals leave fewer
    than `k` strictly above it. So it cannot be pruned. -/
theorem topk_boundary_may_win (k : Nat) (hk : 0 < k) (scores : List TrackedVal) (i : Nat)
    (x : TrackedVal) (hat : AtIdx scores i x) (hb : Mem i (certifyTopK k scores).boundary) :
    ∃ trues t, PointwiseContains scores trues ∧ AtIdx trues i t ∧ countTrueGt t trues < k :=
  boundary_may_win k hk scores i x hat hb

/-- A boundary document may miss the top `k`: other exact scores within the intervals leave at
    least `k + 1` documents, itself included, at or above it. So it cannot be a sure winner. -/
theorem topk_boundary_may_lose (k : Nat) (hk : 0 < k) (scores : List TrackedVal) (i : Nat)
    (x : TrackedVal) (hat : AtIdx scores i x) (hb : Mem i (certifyTopK k scores).boundary) :
    ∃ trues t, PointwiseContains scores trues ∧ AtIdx trues i t ∧
      k + 1 ≤ countTrueGe t trues :=
  boundary_may_lose k hk scores i x hat hb

/-! ## The last pass -/

/-- The document at a position, and the documents of a list of positions. -/
example {α : Type} (i : Nat) : docAt ([] : List α) i = none := rfl
example {α : Type} (d : α) (ds : List α) : docAt (d :: ds) 0 = some d := rfl
example {α : Type} (d : α) (ds : List α) (i : Nat) : docAt (d :: ds) (i + 1) = docAt ds i := rfl
example {α : Type} (docs : List α) : gather docs [] = [] := rfl
example {α : Type} (docs : List α) (i : Nat) (is : List Nat) :
    gather docs (i :: is) =
      (match docAt docs i with
       | some d => d :: gather docs is
       | none => gather docs is) := rfl

/-- `W`: the sure winners, `B`: the boundary, both with exact keys. -/
example (k : Nat) (W B : List Keyed) :
    finish k W B = sortK (W ++ (sortK B).take (k - W.length)) := rfl

/-! ## `Certifies k docs W B`

```
structure Certifies (k : Nat) (docs W B : List Keyed) : Prop where
  rest : ∃ P, (docs is W ++ B ++ P, as counts) ∧ every document of P has ≥ k larger keys
  win  : a document of W has ≤ k keys, its own included, at or above its own
```
-/

example (t : Int) (x : Keyed) : geKey t x = decide (t ≤ x.2) := rfl
example (t : Int) (x : Keyed) : gtKey t x = decide (t < x.2) := rfl
example (k : Nat) (docs W B : List Keyed) :
    Certifies k docs W B ↔
      ((∃ P : List Keyed, (∀ q : Keyed → Bool, cnt q docs = cnt q (W ++ B) + cnt q P) ∧
          ∀ d, Mem d P → k ≤ cnt (gtKey d.2) docs) ∧
        ∀ d, Mem d W → cnt (geKey d.2) docs ≤ k) :=
  ⟨fun h => ⟨h.rest, h.win⟩, fun h => ⟨h.1, h.2⟩⟩

/-- The last pass on certified classes returns the brute-force top `k`, in order. -/
theorem last_pass_exact {k : Nat} {docs W B : List Keyed} (h : Certifies k docs W B)
    (hd : DistinctK docs) : finish k W B = (sortK docs).take k :=
  h.finish_eq hd

/-- The refinement pass: a certificate over the survivors `W ++ B` of a certificate, on any new
    intervals, is a certificate over all documents. -/
theorem refined_certifies {k : Nat} {docs W B W2 B2 : List Keyed} (h : Certifies k docs W B)
    (h2 : Certifies k (W ++ B) W2 B2) : Certifies k docs W2 B2 :=
  h.trans h2

/-- The leading documents with key `t`. -/
example (t : Int) : tieRun t [] = [] := rfl
example (t : Int) (x : Keyed) (xs : List Keyed) :
    tieRun t (x :: xs) = if _ : x.2 = t then x :: tieRun t xs else [] := rfl

/-- `TiePolicy::IncludeAll`: with `z` the last returned document, the boundary after the cut starts
    with exactly the documents that follow the first `k` in the exact order and tie with `z`, in
    the same order. `IncludeUpTo` takes a prefix of them. -/
theorem ties_beyond_cut {k : Nat} {docs W B : List Keyed} (h : Certifies k docs W B)
    (hd : DistinctK docs) {z : Keyed} (hz : Mem z (finish k W B)) :
    tieRun z.2 ((sortK B).drop (k - W.length)) = tieRun z.2 ((sortK docs).drop k) :=
  h.ties_eq hd hz

/-! ## `Staged s docs scores`: the Dot, L2 and hybrid scan at shift `s`

```
inductive Staged (s : Nat) : List Keyed → List TrackedVal → Prop
  | nil  : Staged s [] []
  | cons : tvContains ⟨v, e⟩ D → FloorCert (2 ^ s) (m.key v) cq →
           RadiusCert (2 ^ s) (m.radius e) rq2 → Staged s docs scores →
           Staged s ((t, m.key D) :: docs) (⟨cq, rq2⟩ :: scores)
```

`D` is the exact dot, `⟨v, e⟩` its interval (`Spec/Dot`). The two certificates are the ones that
`StepOk` checks on the engine's output (`ultrafine-guard --mode metric`).
-/

example (s : Nat) : Staged s [] [] := Staged.nil
example {s t : Nat} {m : MetricKind} {v D cq : Int} {e rq2 : Nat} {docs : List Keyed}
    {scores : List TrackedVal} (hD : tvContains ⟨v, e⟩ D)
    (hc : FloorCert (2 ^ s) (m.key v) cq) (hr : RadiusCert (2 ^ s) (m.radius e) rq2)
    (h : Staged s docs scores) : Staged s ((t, m.key D) :: docs) (⟨cq, rq2⟩ :: scores) :=
  Staged.cons hD hc hr h
example {s : Nat} {docs : List Keyed} {scores : List TrackedVal} : Staged s docs scores → True
  | .nil => trivial
  | .cons _ _ _ _ => trivial

/-! ## Headline theorems: the scan certifies

`r` is any result equal to `certifyTopK` up to order. By `streaming_certificate` that is the result
of every schedule of the scan, and by `lazy_skip_is_push`, `block_drop_is_push` and
`cosine_checked_skip_is_push` a skipped document counts as pushed.
-/

/-- Cosine: the intervals contain the exact keys. -/
theorem cosine_scan_certifies {k : Nat} {scores : List TrackedVal} {docs : List Keyed}
    {r : TopKResult} (hpw : PointwiseContains scores (docs.map Prod.snd))
    (hr : SameResult r (certifyTopK k scores)) :
    Certifies k docs (gather docs r.sureWinners) (gather docs r.boundary) :=
  certifies_exact hpw hr

/-- Dot, L2 and hybrid: the intervals are the engine's shifted steps. -/
theorem metric_scan_certifies {s k : Nat} {docs : List Keyed} {scores : List TrackedVal}
    {r : TopKResult} (h : Staged s docs scores) (hr : SameResult r (certifyTopK k scores)) :
    Certifies k docs (gather docs r.sureWinners) (gather docs r.boundary) :=
  h.certifies hr

/-! ## Headline theorems: the search returns the brute-force top `k` -/

/-- Cosine. -/
theorem cosine_search_exact {k : Nat} (hk : 0 < k) {scores : List TrackedVal} {docs : List Keyed}
    (hn : k ≤ scores.length) (hpw : PointwiseContains scores (docs.map Prod.snd))
    (hd : DistinctK docs) {st : Stream}
    (h : Reach k (enumFrom 0 scores) (enumFrom 0 scores) st) :
    finish k (gather docs (st.finalize k scores.length).sureWinners)
        (gather docs (st.finalize k scores.length).boundary) = (sortK docs).take k :=
  last_pass_exact (cosine_scan_certifies hpw (streaming_certificate k hk scores hn st h)) hd

/-- Dot, L2 and hybrid. -/
theorem metric_search_exact {s k : Nat} (hk : 0 < k) {scores : List TrackedVal}
    {docs : List Keyed} (hn : k ≤ scores.length) (hs : Staged s docs scores)
    (hd : DistinctK docs) {st : Stream}
    (h : Reach k (enumFrom 0 scores) (enumFrom 0 scores) st) :
    finish k (gather docs (st.finalize k scores.length).sureWinners)
        (gather docs (st.finalize k scores.length).boundary) = (sortK docs).take k :=
  last_pass_exact (metric_scan_certifies hs (streaming_certificate k hk scores hn st h)) hd

/-- Dot, L2 and hybrid with the refinement pass: `W ++ B` are the survivors of the scan, and
    `scores2` their steps from the finer dot intervals. The cosine search is the same with
    `cosine_scan_certifies` for either pass. -/
theorem metric_refined_search_exact {s k : Nat} (hk : 0 < k) {scores scores2 : List TrackedVal}
    {docs W B : List Keyed} (hn : k ≤ scores.length) (hs : Staged s docs scores)
    (hd : DistinctK docs) {st : Stream}
    (h : Reach k (enumFrom 0 scores) (enumFrom 0 scores) st)
    (hW : W = gather docs (st.finalize k scores.length).sureWinners)
    (hB : B = gather docs (st.finalize k scores.length).boundary)
    (hs2 : Staged s (W ++ B) scores2) :
    finish k (gather (W ++ B) (certifyTopK k scores2).sureWinners)
        (gather (W ++ B) (certifyTopK k scores2).boundary) = (sortK docs).take k := by
  subst hW hB
  exact last_pass_exact (refined_certifies
    (metric_scan_certifies hs (streaming_certificate k hk scores hn st h))
    (metric_scan_certifies hs2 ⟨rfl, rfl, fun _ => rfl, fun _ => rfl⟩)) hd

/-! ## The search as one function (`ultrafine-guard --mode search`)

The theorems above assume that the intervals contain the keys. The guard checks that on the
engine's intervals: `SearchOk` is decidable, and it is all that `checked_search_exact` needs.
-/

/-- `floor` is the floor of the exact key by `P = 2^s`; `P = 1` for cosine. `first` and `second`
    are the intervals of the scan and of the refinement pass. -/
example (doc : Keyed) (floor : Int) (first second : TrackedVal) :
    (SearchDoc.mk doc floor first second).doc = doc ∧
      (SearchDoc.mk doc floor first second).floor = floor ∧
      (SearchDoc.mk doc floor first second).first = first ∧
      (SearchDoc.mk doc floor first second).second = second :=
  ⟨rfl, rfl, rfl, rfl⟩
example (d : SearchDoc) : d = ⟨d.doc, d.floor, d.first, d.second⟩ := rfl
example (refined : Bool) (tau sigma : Int) (winners boundary : Nat) (top ties : List Keyed) :
    (SearchOut.mk refined tau sigma winners boundary top ties).refined = refined ∧
      (SearchOut.mk refined tau sigma winners boundary top ties).tau = tau ∧
      (SearchOut.mk refined tau sigma winners boundary top ties).sigma = sigma ∧
      (SearchOut.mk refined tau sigma winners boundary top ties).winners = winners ∧
      (SearchOut.mk refined tau sigma winners boundary top ties).boundary = boundary ∧
      (SearchOut.mk refined tau sigma winners boundary top ties).top = top ∧
      (SearchOut.mk refined tau sigma winners boundary top ties).ties = ties :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
example (o : SearchOut) :
    o = ⟨o.refined, o.tau, o.sigma, o.winners, o.boundary, o.top, o.ties⟩ := rfl
example (P : Nat) (d : SearchDoc) :
    SearchDocOk P d ↔
      (FloorCert P d.doc.2 d.floor ∧ d.first.contains d.floor ∧ d.second.contains d.floor) :=
  Iff.rfl
example (P : Nat) : AllDocsOk P [] = True := rfl
example (P : Nat) (d : SearchDoc) (ds : List SearchDoc) :
    AllDocsOk P (d :: ds) = (SearchDocOk P d ∧ AllDocsOk P ds) := rfl
example : DistinctIds [] = True := rfl
example (d : Keyed) (ds : List Keyed) :
    DistinctIds (d :: ds) =
      (cnt (fun x : Keyed => decide (x.1 = d.1)) ds = 0 ∧ DistinctIds ds) := rfl
example (P : Nat) (ds : List SearchDoc) :
    SearchOk P ds ↔ (AllDocsOk P ds ∧ DistinctIds (ds.map SearchDoc.doc)) := Iff.rfl

/-- The documents of `rest` that tie with the last one of `top`. -/
example (rest : List Keyed) : tiesAfter [] rest = [] := rfl
example (z : Keyed) (zs rest : List Keyed) :
    tiesAfter (z :: zs) rest = tieRun (listLast z.2 (zs.map Prod.snd)) rest := rfl

example (k : Nat) (refined : Bool) (r : TopKResult) (W B : List Keyed) :
    lastPass k refined r W B =
      { refined := refined, tau := r.tau, sigma := r.sigma
        winners := W.length, boundary := B.length
        top := finish k W B
        ties := tiesAfter (finish k W B) ((sortK B).drop (k - W.length)) } := rfl

example (k limit : Nat) (ds : List SearchDoc) :
    searchRun k limit ds =
      (let r := certifyTopK k (ds.map SearchDoc.first)
       let W := gather ds r.sureWinners
       let B := gather ds r.boundary
       if _ : limit < B.length then
         let r2 := certifyTopK k ((W ++ B).map SearchDoc.second)
         lastPass k true r2 ((gather (W ++ B) r2.sureWinners).map SearchDoc.doc)
           ((gather (W ++ B) r2.boundary).map SearchDoc.doc)
       else lastPass k false r (W.map SearchDoc.doc) (B.map SearchDoc.doc)) := rfl

/-- On checked inputs the search returns the brute-force top `k`, in order, and then the documents
    that tie with its last one, for every refinement limit. -/
theorem checked_search_exact {P : Nat} (k limit : Nat) {ds : List SearchDoc} (h : SearchOk P ds) :
    (searchRun k limit ds).top = (sortK (ds.map SearchDoc.doc)).take k ∧
      (searchRun k limit ds).ties = tiesAfter ((sortK (ds.map SearchDoc.doc)).take k)
        ((sortK (ds.map SearchDoc.doc)).drop k) :=
  searchRun_exact k limit h

/-- Certificate class bounds on checked inputs: at most `k` sure winners, and winners plus
    boundary do not exceed the document count. -/
theorem checked_search_cert {P : Nat} (k limit : Nat) {ds : List SearchDoc} (h : SearchOk P ds) :
    (searchRun k limit ds).winners ≤ k ∧
      (searchRun k limit ds).winners + (searchRun k limit ds).boundary ≤ ds.length :=
  searchRun_cert k limit h

/-- `searchRun` at `k = 0` returns empty hits and zeroed certificate fields. -/
theorem checked_search_zero (limit : Nat) (ds : List SearchDoc) :
    searchRun 0 limit ds =
      { refined := false, tau := 0, sigma := 0, winners := 0, boundary := 0,
        top := [], ties := [] } :=
  searchRun_zero limit ds

/-- `searchRun` on an empty document list returns empty hits and zeroed certificate fields. -/
theorem checked_search_nil (k limit : Nat) :
    searchRun k limit [] =
      { refined := false, tau := 0, sigma := 0, winners := 0, boundary := 0,
        top := [], ties := [] } :=
  searchRun_nil k limit

end Ultrafine.Spec
