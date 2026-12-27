import Ultrafine.Guard.Search

/-!
# A whole dense search as one function, on checked inputs

`searchRun` is the engine from its Stage-1 intervals to its result (`finish_segments`,
`rust/src/engine/finish.rs`): the certificate, the refinement of a large boundary, the last pass
and the tie run. `SearchOk` is what the exactness proof needs from the inputs, and it is decidable,
so `ultrafine-guard --mode search` checks it on the engine's own intervals and exact keys.
-/

namespace Ultrafine

/-- A document as a search sees it: its id and exact key, the floor of the key by `2 ^ s`, and its
    intervals in the first and in the refinement pass. -/
structure SearchDoc where
  doc : Keyed
  floor : Int
  first : TrackedVal
  second : TrackedVal

instance instDecidableContains (x : TrackedVal) (t : Int) : Decidable (x.contains t) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- Both intervals contain the floored key. -/
def SearchDocOk (P : Nat) (d : SearchDoc) : Prop :=
  FloorCert P d.doc.2 d.floor ∧ d.first.contains d.floor ∧ d.second.contains d.floor

instance instDecidableSearchDocOk (P : Nat) (d : SearchDoc) : Decidable (SearchDocOk P d) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _))

def AllDocsOk (P : Nat) : List SearchDoc → Prop
  | [] => True
  | d :: ds => SearchDocOk P d ∧ AllDocsOk P ds

instance instDecidableAllDocsOk (P : Nat) : (ds : List SearchDoc) → Decidable (AllDocsOk P ds)
  | [] => .isTrue trivial
  | _ :: ds =>
    have := instDecidableAllDocsOk P ds
    inferInstanceAs (Decidable (_ ∧ _))

/-- No two documents share an id, as a check. -/
def DistinctIds : List Keyed → Prop
  | [] => True
  | d :: ds => cnt (fun x : Keyed => decide (x.1 = d.1)) ds = 0 ∧ DistinctIds ds

instance instDecidableDistinctIds : (ds : List Keyed) → Decidable (DistinctIds ds)
  | [] => .isTrue trivial
  | _ :: ds =>
    have := instDecidableDistinctIds ds
    inferInstanceAs (Decidable (_ ∧ _))

theorem distinctK_of_ids : ∀ {ds : List Keyed}, DistinctIds ds → DistinctK ds
  | [], _ => fun _ => Nat.zero_le _
  | d :: ds, h => fun t => by
    change (decide (d.1 = t)).toNat + cnt (fun x : Keyed => decide (x.1 = t)) ds ≤ 1
    cases (inferInstance : Decidable (d.1 = t)) with
    | isTrue e =>
      subst e
      rw [h.1]
      exact Bool.toNat_le _
    | isFalse e =>
      rw [decide_eq_false e]
      exact Nat.le_trans (Nat.le_of_eq (Nat.zero_add _)) (distinctK_of_ids h.2 t)

def SearchOk (P : Nat) (ds : List SearchDoc) : Prop :=
  AllDocsOk P ds ∧ DistinctIds (ds.map SearchDoc.doc)

instance instDecidableSearchOk (P : Nat) (ds : List SearchDoc) : Decidable (SearchOk P ds) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- What a search returns: `winners` and `boundary` count the classes that the last pass reads, and
    `ties` is the rest of the tie class of the last returned document. -/
structure SearchOut where
  refined : Bool
  tau : Int
  sigma : Int
  winners : Nat
  boundary : Nat
  top : List Keyed
  ties : List Keyed

/-- The leading documents of `rest` that tie with the last one of `top`. -/
def tiesAfter (top rest : List Keyed) : List Keyed :=
  match top with
  | [] => []
  | z :: zs => tieRun (listLast z.2 (zs.map Prod.snd)) rest

def lastPass (k : Nat) (refined : Bool) (r : TopKResult) (W B : List Keyed) : SearchOut :=
  { refined := refined
    tau := r.tau
    sigma := r.sigma
    winners := W.length
    boundary := B.length
    top := finish k W B
    ties := tiesAfter (finish k W B) ((sortK B).drop (k - W.length)) }

/-- The search for the top `k`, with a refinement pass when more than `limit` documents are in the
    boundary. -/
def searchRun (k limit : Nat) (ds : List SearchDoc) : SearchOut :=
  let r := certifyTopK k (ds.map SearchDoc.first)
  let W := gather ds r.sureWinners
  let B := gather ds r.boundary
  if _ : limit < B.length then
    let r2 := certifyTopK k ((W ++ B).map SearchDoc.second)
    lastPass k true r2 ((gather (W ++ B) r2.sureWinners).map SearchDoc.doc)
      ((gather (W ++ B) r2.boundary).map SearchDoc.doc)
  else lastPass k false r (W.map SearchDoc.doc) (B.map SearchDoc.doc)

/-! ## Exactness -/

theorem allDocsOk_mem {P : Nat} : ∀ {ds : List SearchDoc}, AllDocsOk P ds →
    ∀ d, Mem d ds → SearchDocOk P d
  | [], _, _, hm => nomatch hm
  | _ :: _, h, d, hm => by
    cases mem_cons_elim hm with
    | inl e => rw [e]; exact h.1
    | inr h2 => exact allDocsOk_mem h.2 d h2

theorem allDocsOk_of_mem {P : Nat} : ∀ {ds : List SearchDoc},
    (∀ d, Mem d ds → SearchDocOk P d) → AllDocsOk P ds
  | [], _ => trivial
  | d :: _, h => ⟨h d Mem.head, allDocsOk_of_mem (fun x hx => h x (Mem.tail hx))⟩

theorem docAt_mem {α : Type} : ∀ {l : List α} {i : Nat} {d : α}, docAt l i = some d → Mem d l
  | [], _, _, h => nomatch h
  | x :: _, 0, d, h => by
    have e : x = d := Option.some.inj h
    rw [e]
    exact Mem.head
  | _ :: xs, i + 1, _, h => Mem.tail (docAt_mem (l := xs) (i := i) h)

theorem allDocsOk_append {P : Nat} {ds es : List SearchDoc} (hd : AllDocsOk P ds)
    (he : AllDocsOk P es) : AllDocsOk P (ds ++ es) := by
  induction ds with
  | nil => exact he
  | cons d ds ih => exact ⟨hd.1, ih hd.2⟩

theorem allDocsOk_gather {P : Nat} {ds : List SearchDoc} (h : AllDocsOk P ds) (is : List Nat) :
    AllDocsOk P (gather ds is) :=
  allDocsOk_of_mem (fun d hd =>
    match mem_gather hd with
    | ⟨_, _, hi⟩ => allDocsOk_mem h d (docAt_mem hi))

theorem docAt_map {α β : Type} (f : α → β) : ∀ (l : List α) (i : Nat),
    docAt (l.map f) i = (docAt l i).map f
  | [], _ => rfl
  | _ :: _, 0 => rfl
  | _ :: xs, i + 1 => docAt_map f xs i

theorem gather_map {α β : Type} (f : α → β) (l : List α) : ∀ is : List Nat,
    (gather l is).map f = gather (l.map f) is
  | [] => rfl
  | i :: is => by
    have ih := gather_map f l is
    unfold gather
    rw [docAt_map f l i]
    cases docAt l i with
    | some d => exact congrArg (f d :: ·) ih
    | none => exact ih

theorem map_append' {α β : Type} (f : α → β) : ∀ l m : List α,
    (l ++ m).map f = l.map f ++ m.map f
  | [], _ => rfl
  | x :: xs, m => congrArg (f x :: ·) (map_append' f xs m)

theorem allDocsOk_floors {P : Nat} (sel : SearchDoc → TrackedVal)
    (hsel : ∀ d, SearchDocOk P d → (sel d).contains d.floor) : ∀ {ds : List SearchDoc},
    AllDocsOk P ds → PointwiseContains (ds.map sel) (ds.map SearchDoc.floor) ∧
      FloorOf P ((ds.map SearchDoc.doc).map Prod.snd) (ds.map SearchDoc.floor)
  | [], _ => ⟨.nil, .nil⟩
  | d :: _, h =>
    have ih := allDocsOk_floors sel hsel h.2
    ⟨.cons (hsel d h.1) ih.1, .cons h.1.1.1 h.1.1.2 ih.2⟩

/-- One pass over documents with checked intervals certifies its classes. -/
theorem pass_certifies {P : Nat} (k : Nat) (sel : SearchDoc → TrackedVal)
    (hsel : ∀ d, SearchDocOk P d → (sel d).contains d.floor) {ds : List SearchDoc}
    (h : AllDocsOk P ds) :
    Certifies k (ds.map SearchDoc.doc)
      ((gather ds (certifyTopK k (ds.map sel)).sureWinners).map SearchDoc.doc)
      ((gather ds (certifyTopK k (ds.map sel)).boundary).map SearchDoc.doc) := by
  have hf := allDocsOk_floors sel hsel h
  rw [gather_map, gather_map]
  exact certifies_floored hf.1 hf.2 ⟨rfl, rfl, fun _ => rfl, fun _ => rfl⟩

theorem listLast_key (d : Int) : ∀ zs : List Keyed,
    listLast d (zs.map Prod.snd) = d ∨ ∃ y, Mem y zs ∧ y.2 = listLast d (zs.map Prod.snd)
  | [] => Or.inl rfl
  | [z] => Or.inr ⟨z, Mem.head, rfl⟩
  | _ :: y :: ys => by
    cases listLast_key d (y :: ys) with
    | inl h => exact Or.inl h
    | inr h =>
      match h with
      | ⟨w, hw, e⟩ => exact Or.inr ⟨w, Mem.tail hw, e⟩

theorem lastPass_exact {k : Nat} {docs W B : List Keyed} (refined : Bool) (r : TopKResult)
    (h : Certifies k docs W B) (hd : DistinctK docs) :
    (lastPass k refined r W B).top = (sortK docs).take k ∧
      (lastPass k refined r W B).ties = tiesAfter ((sortK docs).take k) ((sortK docs).drop k) := by
  have ht := h.finish_eq hd
  refine ⟨ht, ?_⟩
  change tiesAfter (finish k W B) ((sortK B).drop (k - W.length)) = _
  have hz : ∀ z, Mem z (finish k W B) →
      tieRun z.2 ((sortK B).drop (k - W.length)) = tieRun z.2 ((sortK docs).drop k) :=
    fun _ hm => h.ties_eq hd hm
  rw [← ht]
  cases hf : finish k W B with
  | nil => rfl
  | cons z zs =>
    rw [hf] at hz
    change tieRun (listLast z.2 (zs.map Prod.snd)) _ = tieRun (listLast z.2 (zs.map Prod.snd)) _
    cases listLast_key z.2 zs with
    | inl e => rw [e]; exact hz z Mem.head
    | inr e =>
      match e with
      | ⟨y, hy, e2⟩ => rw [← e2]; exact hz y (Mem.tail hy)

/-- On checked inputs the search returns the brute-force top `k` and the ties that follow it, for
    every refinement limit. -/
theorem searchRun_exact {P : Nat} (k limit : Nat) {ds : List SearchDoc} (h : SearchOk P ds) :
    (searchRun k limit ds).top = (sortK (ds.map SearchDoc.doc)).take k ∧
      (searchRun k limit ds).ties = tiesAfter ((sortK (ds.map SearchDoc.doc)).take k)
        ((sortK (ds.map SearchDoc.doc)).drop k) := by
  have hd := distinctK_of_ids h.2
  have h1 := pass_certifies k SearchDoc.first (fun _ hx => hx.2.1) h.1
  have hs := allDocsOk_append
    (allDocsOk_gather h.1 (certifyTopK k (ds.map SearchDoc.first)).sureWinners)
    (allDocsOk_gather h.1 (certifyTopK k (ds.map SearchDoc.first)).boundary)
  have h2 := pass_certifies k SearchDoc.second (fun _ hx => hx.2.2) hs
  rw [map_append'] at h2
  unfold searchRun
  cases (inferInstance : Decidable
      (limit < (gather ds (certifyTopK k (ds.map SearchDoc.first)).boundary).length)) with
  | isTrue hl =>
    dsimp only
    rw [dite_eq_left hl]
    exact lastPass_exact true _ (h1.trans h2) hd
  | isFalse hl =>
    dsimp only
    rw [dite_eq_right hl]
    exact lastPass_exact false _ h1 hd

private theorem map_doc_length : ∀ ds : List SearchDoc, (ds.map SearchDoc.doc).length = ds.length
  | [] => rfl
  | _ :: ds => congrArg (· + 1) (map_doc_length ds)

/-- Certificate class bounds for `searchRun`: at most `k` sure winners, and winners plus boundary
    do not exceed the document count. -/
theorem searchRun_cert {P : Nat} (k limit : Nat) {ds : List SearchDoc} (h : SearchOk P ds) :
    (searchRun k limit ds).winners ≤ k ∧
      (searchRun k limit ds).winners + (searchRun k limit ds).boundary ≤ ds.length := by
  have h1 := pass_certifies k SearchDoc.first (fun _ hx => hx.2.1) h.1
  have hs := allDocsOk_append
    (allDocsOk_gather h.1 (certifyTopK k (ds.map SearchDoc.first)).sureWinners)
    (allDocsOk_gather h.1 (certifyTopK k (ds.map SearchDoc.first)).boundary)
  have h2 := pass_certifies k SearchDoc.second (fun _ hx => hx.2.2) hs
  rw [map_append'] at h2
  unfold searchRun
  cases (inferInstance : Decidable
      (limit < (gather ds (certifyTopK k (ds.map SearchDoc.first)).boundary).length)) with
  | isTrue hl =>
    dsimp only
    rw [dite_eq_left hl]
    have hc := (h1.trans h2).counts_bound
    exact ⟨hc.1, by rw [← map_doc_length ds]; exact hc.2⟩
  | isFalse hl =>
    dsimp only
    rw [dite_eq_right hl]
    have hc := h1.counts_bound
    exact ⟨hc.1, by rw [← map_doc_length ds]; exact hc.2⟩

theorem searchRun_zero (limit : Nat) (ds : List SearchDoc) :
    searchRun 0 limit ds =
      { refined := false, tau := 0, sigma := 0, winners := 0, boundary := 0,
        top := [], ties := [] } := by
  unfold searchRun
  have h0 : certifyTopK 0 (ds.map SearchDoc.first) =
      { sureWinners := [], boundary := [], tau := 0, sigma := 0 } := rfl
  rw [h0]
  have hn : ¬ limit < (gather ds []).length := Nat.not_lt_zero limit
  dsimp only
  rw [dite_eq_right hn]
  rfl

theorem searchRun_nil (k limit : Nat) :
    searchRun k limit [] =
      { refined := false, tau := 0, sigma := 0, winners := 0, boundary := 0,
        top := [], ties := [] } := by
  unfold searchRun
  have h0 : certifyTopK k ([] : List TrackedVal) =
      { sureWinners := [], boundary := [], tau := 0, sigma := 0 } := certifyTopK_nil k
  change (let r := certifyTopK k []
    let W := gather [] r.sureWinners
    let B := gather [] r.boundary
    if _ : limit < B.length then
      let r2 := certifyTopK k ((W ++ B).map SearchDoc.second)
      lastPass k true r2 ((gather (W ++ B) r2.sureWinners).map SearchDoc.doc)
        ((gather (W ++ B) r2.boundary).map SearchDoc.doc)
    else lastPass k false r (W.map SearchDoc.doc) (B.map SearchDoc.doc)) = _
  rw [h0]
  have hn : ¬ limit < (gather ([] : List SearchDoc) []).length := Nat.not_lt_zero limit
  dsimp only
  rw [dite_eq_right hn]
  cases k <;> rfl

end Ultrafine
