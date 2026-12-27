import Ultrafine.Guard.MetricCheck
import Ultrafine.Guard.TopK

/-!
# The streaming, multi-piece top-k scan gives the certificate of `certifyTopK`

The engine does not run `certifyTopK` on all intervals. It cuts the scan into pieces, each with a
`StreamingTopK` accumulator (`rust/src/engine/certify.rs`) that drops a document as soon as its
upper end is below a running cutoff, shares cutoffs between pieces through an atomic, and merges
the accumulators in some order.

`Reach k all docs st` says that some schedule leads one accumulator to state `st` after it has
covered `docs`. A schedule may split, push, merge and read other pieces' cutoffs in any order;
a cutoff that is read is one some accumulator had at some earlier point, however stale.
`streaming_eq_certify`: every state that has covered all documents finalizes to `certifyTopK`'s
`tau` and `sigma`, and to its sure winners and boundary up to order.

Documents are counted, not compared as lists: `cnt p l` is the number of elements of `l` with
`p`, and two lists with equal counts for every `p` hold the same elements equally often.

Zero axioms; no `omega` / `simp`.
-/

namespace Ultrafine

/-! ## Counting -/

def cnt {α : Type} (p : α → Bool) : List α → Nat
  | [] => 0
  | x :: xs => (p x).toNat + cnt p xs

theorem cnt_append {α : Type} (p : α → Bool) (xs ys : List α) :
    cnt p (xs ++ ys) = cnt p xs + cnt p ys := by
  induction xs with
  | nil => exact (Nat.zero_add _).symm
  | cons x xs ih =>
    change (p x).toNat + cnt p (xs ++ ys) = (p x).toNat + cnt p xs + cnt p ys
    rw [ih, Nat.add_assoc]

theorem bool_toNat_mono {a b : Bool} (h : a = true → b = true) : a.toNat ≤ b.toNat := by
  cases a with
  | false => exact Nat.zero_le _
  | true => rw [h rfl]; exact Nat.le_refl _

theorem cnt_mono {α : Type} {p q : α → Bool} (h : ∀ x, p x = true → q x = true) (xs : List α) :
    cnt p xs ≤ cnt q xs := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x xs ih => exact Nat.add_le_add (bool_toNat_mono (h x)) ih

theorem cnt_le_length {α : Type} (p : α → Bool) (xs : List α) : cnt p xs ≤ xs.length := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x xs ih =>
    change (p x).toNat + cnt p xs ≤ xs.length + 1
    rw [Nat.add_comm]
    exact Nat.add_le_add ih (by cases p x with
      | true => exact Nat.le_refl 1
      | false => exact Nat.zero_le 1)

/-- `zs` is an interleaving of `xs` and `ys`. -/
inductive Part {α : Type} : List α → List α → List α → Prop
  | nil : Part [] [] []
  | left {x : α} {xs ys zs : List α} : Part xs ys zs → Part (x :: xs) ys (x :: zs)
  | right {y : α} {xs ys zs : List α} : Part xs ys zs → Part xs (y :: ys) (y :: zs)

theorem Part.cnt_eq {α : Type} (p : α → Bool) {xs ys zs : List α} (h : Part xs ys zs) :
    cnt p zs = cnt p xs + cnt p ys := by
  induction h with
  | nil => rfl
  | @left x xs ys zs _ ih =>
    change (p x).toNat + cnt p zs = (p x).toNat + cnt p xs + cnt p ys
    rw [ih, Nat.add_assoc]
  | @right y xs ys zs _ ih =>
    change (p y).toNat + cnt p zs = cnt p xs + ((p y).toNat + cnt p ys)
    rw [ih, ← Nat.add_assoc, Nat.add_comm (p y).toNat, Nat.add_assoc]

/-! ## Capped counts -/

/-- `min c n`, by recursion on both. -/
def capMin : Nat → Nat → Nat
  | 0, _ => 0
  | _ + 1, 0 => 0
  | c + 1, n + 1 => capMin c n + 1

theorem capMin_zero (c : Nat) : capMin c 0 = 0 := by cases c <;> rfl

theorem capMin_le_right : ∀ c n : Nat, capMin c n ≤ n
  | 0, n => Nat.zero_le n
  | _ + 1, 0 => Nat.le_refl 0
  | c + 1, n + 1 => Nat.succ_le_succ (capMin_le_right c n)

theorem capMin_le_left : ∀ c n : Nat, capMin c n ≤ c
  | 0, _ => Nat.le_refl 0
  | c + 1, 0 => Nat.zero_le (c + 1)
  | c + 1, n + 1 => Nat.succ_le_succ (capMin_le_left c n)

theorem capMin_of_le : ∀ {c n : Nat}, c ≤ n → capMin c n = c
  | 0, _, _ => rfl
  | c + 1, 0, h => absurd h (Nat.not_succ_le_zero c)
  | _ + 1, _ + 1, h => congrArg (· + 1) (capMin_of_le (Nat.le_of_succ_le_succ h))

theorem capMin_eq_right : ∀ {c n : Nat}, n ≤ c → capMin c n = n
  | 0, 0, _ => rfl
  | 0, n + 1, h => absurd h (Nat.not_succ_le_zero n)
  | _ + 1, 0, _ => rfl
  | _ + 1, _ + 1, h => congrArg (· + 1) (capMin_eq_right (Nat.le_of_succ_le_succ h))

/-- Capping a summand first changes nothing. -/
theorem capMin_add : ∀ c n m : Nat, capMin c (m + capMin c n) = capMin c (m + n)
  | 0, _, _ => rfl
  | c + 1, n, m + 1 => by
    rw [Nat.succ_add, Nat.succ_add]
    change capMin c (m + capMin (c + 1) n) + 1 = capMin c (m + n) + 1
    cases n with
    | zero => rfl
    | succ n =>
      change capMin c (m + (capMin c n + 1)) + 1 = capMin c (m + (n + 1)) + 1
      have e : ∀ j, m + (j + 1) = m + 1 + j := fun j => by
        rw [Nat.add_assoc, Nat.add_comm 1]
      rw [e (capMin c n), e n, capMin_add c n (m + 1)]
  | c + 1, 0, 0 => rfl
  | c + 1, n + 1, 0 => by
    rw [Nat.zero_add, Nat.zero_add]
    change capMin c (capMin c n) + 1 = capMin c n + 1
    have h := capMin_add c n 0
    rw [Nat.zero_add, Nat.zero_add] at h
    rw [h]

/-! ## The bounded descending buffer -/

def geB (t : Int) (y : Int) : Bool := decide (t ≤ y)

theorem geB_true {t y : Int} (h : t ≤ y) : geB t y = true := decide_eq_true h
theorem geB_false {t y : Int} (h : y < t) : geB t y = false :=
  decide_eq_false (fun h2 => int_lt_irrefl _ (int_lt_of_lt_of_le h h2))

/-- Every element is at most `b`. -/
def AllLe (b : Int) : List Int → Prop
  | [] => True
  | x :: xs => x ≤ b ∧ AllLe b xs

/-- Descending. -/
def Desc : List Int → Prop
  | [] => True
  | x :: xs => AllLe x xs ∧ Desc xs

theorem AllLe.trans {a b : Int} (h : a ≤ b) : ∀ {xs : List Int}, AllLe a xs → AllLe b xs
  | [], _ => trivial
  | _ :: _, hx => ⟨int_le_trans hx.1 h, AllLe.trans h hx.2⟩

theorem cnt_geB_allLe {b t : Int} (h : b < t) : ∀ {xs : List Int}, AllLe b xs → cnt (geB t) xs = 0
  | [], _ => rfl
  | x :: xs, hx => by
    change (geB t x).toNat + cnt (geB t) xs = 0
    rw [geB_false (int_lt_of_le_of_lt hx.1 h), cnt_geB_allLe h hx.2]
    rfl

theorem insertTopDesc_zero (v : Int) (xs : List Int) : insertTopDesc 0 v xs = [] := by
  cases xs <;> rfl

theorem insertTopDesc_lt {c : Nat} {v x : Int} (xs : List Int) (h : x < v) :
    insertTopDesc (c + 1) v (x :: xs) = v :: insertTopDesc c x xs := dite_eq_left h

theorem insertTopDesc_ge {c : Nat} {v x : Int} (xs : List Int) (h : v ≤ x) :
    insertTopDesc (c + 1) v (x :: xs) = x :: insertTopDesc c v xs :=
  dite_eq_right (fun h2 => int_lt_irrefl _ (int_lt_of_lt_of_le h2 h))

theorem insertTopDesc_allLe {b : Int} : ∀ (c : Nat) (v : Int) (xs : List Int),
    v ≤ b → AllLe b xs → AllLe b (insertTopDesc c v xs)
  | 0, v, xs, _, _ => by rw [insertTopDesc_zero]; trivial
  | _ + 1, _, [], hv, _ => ⟨hv, trivial⟩
  | c + 1, v, x :: xs, hv, hx => by
    cases int_lt_or_ge x v with
    | inl h => rw [insertTopDesc_lt xs h]; exact ⟨hv, insertTopDesc_allLe c x xs hx.1 hx.2⟩
    | inr h => rw [insertTopDesc_ge xs h]; exact ⟨hx.1, insertTopDesc_allLe c v xs hv hx.2⟩

theorem insertTopDesc_desc : ∀ (c : Nat) (v : Int) (xs : List Int),
    Desc xs → Desc (insertTopDesc c v xs)
  | 0, v, xs, _ => by rw [insertTopDesc_zero]; trivial
  | _ + 1, _, [], _ => ⟨trivial, trivial⟩
  | c + 1, v, x :: xs, hd => by
    cases int_lt_or_ge x v with
    | inl h =>
      rw [insertTopDesc_lt xs h]
      exact ⟨insertTopDesc_allLe c x xs (int_le_of_lt h) (AllLe.trans (int_le_of_lt h) hd.1),
        insertTopDesc_desc c x xs hd.2⟩
    | inr h =>
      rw [insertTopDesc_ge xs h]
      exact ⟨insertTopDesc_allLe c v xs h hd.1, insertTopDesc_desc c v xs hd.2⟩

theorem insertTopDesc_length : ∀ (c : Nat) (v : Int) (xs : List Int),
    (insertTopDesc c v xs).length ≤ c
  | 0, v, xs => by rw [insertTopDesc_zero]; exact Nat.le_refl 0
  | c + 1, _, [] => Nat.succ_le_succ (Nat.zero_le c)
  | c + 1, v, x :: xs => by
    cases int_lt_or_ge x v with
    | inl h => rw [insertTopDesc_lt xs h]; exact Nat.succ_le_succ (insertTopDesc_length c x xs)
    | inr h => rw [insertTopDesc_ge xs h]; exact Nat.succ_le_succ (insertTopDesc_length c v xs)

/-- Counts at or above any threshold: inserting adds the new value, then caps. -/
theorem cnt_insertTopDesc (t : Int) : ∀ (c : Nat) (v : Int) (xs : List Int), Desc xs →
    cnt (geB t) (insertTopDesc c v xs) = capMin c ((geB t v).toNat + cnt (geB t) xs)
  | 0, v, xs, _ => by rw [insertTopDesc_zero]; rfl
  | c + 1, v, [], _ => by
    change (geB t v).toNat + 0 = capMin (c + 1) ((geB t v).toNat + 0)
    cases geB t v with
    | true => change 1 = capMin c 0 + 1; rw [capMin_zero]
    | false => rfl
  | c + 1, v, x :: xs, hd => by
    cases int_lt_or_ge x v with
    | inl h =>
      rw [insertTopDesc_lt xs h]
      change (geB t v).toNat + cnt (geB t) (insertTopDesc c x xs) =
        capMin (c + 1) ((geB t v).toNat + ((geB t x).toNat + cnt (geB t) xs))
      rw [cnt_insertTopDesc t c x xs hd.2]
      cases int_lt_or_ge v t with
      | inl hv =>
        have hx := int_lt_trans h hv
        rw [geB_false hv, geB_false hx, cnt_geB_allLe hx hd.1]
        change 0 + capMin c 0 = 0
        rw [capMin_zero]
      | inr hv =>
        rw [geB_true hv]
        change 1 + capMin c _ = capMin (c + 1) (1 + _)
        rw [Nat.add_comm 1, Nat.add_comm 1]
        rfl
    | inr h =>
      rw [insertTopDesc_ge xs h]
      change (geB t x).toNat + cnt (geB t) (insertTopDesc c v xs) =
        capMin (c + 1) ((geB t v).toNat + ((geB t x).toNat + cnt (geB t) xs))
      rw [cnt_insertTopDesc t c v xs hd.2]
      cases int_lt_or_ge x t with
      | inl hx =>
        have hv := int_lt_of_le_of_lt h hx
        rw [geB_false hv, geB_false hx, cnt_geB_allLe hx hd.1]
        change 0 + capMin c 0 = 0
        rw [capMin_zero]
      | inr hx =>
        rw [geB_true hx]
        change 1 + capMin c ((geB t v).toNat + cnt (geB t) xs) =
          capMin (c + 1) ((geB t v).toNat + (1 + cnt (geB t) xs))
        rw [Nat.add_comm 1, Nat.add_comm 1, ← Nat.add_assoc]
        rfl

theorem topDescAux_desc (c : Nat) : ∀ (xs acc : List Int), Desc acc → Desc (topDescAux c acc xs)
  | [], _, h => h
  | x :: xs, acc, h => topDescAux_desc c xs _ (insertTopDesc_desc c x acc h)

theorem topDescAux_length (c : Nat) : ∀ (xs acc : List Int), acc.length ≤ c →
    (topDescAux c acc xs).length ≤ c
  | [], _, h => h
  | x :: xs, acc, _ => topDescAux_length c xs _ (insertTopDesc_length c x acc)

theorem cnt_topDescAux (t : Int) (c : Nat) : ∀ (xs acc : List Int), Desc acc →
    cnt (geB t) acc = capMin c (cnt (geB t) acc) →
    cnt (geB t) (topDescAux c acc xs) = capMin c (cnt (geB t) xs + cnt (geB t) acc)
  | [], acc, _, h => by
    change cnt (geB t) acc = capMin c (0 + cnt (geB t) acc)
    rw [Nat.zero_add]; exact h
  | x :: xs, acc, hd, _ => by
    have hi := cnt_insertTopDesc t c x acc hd
    have hcap : cnt (geB t) (insertTopDesc c x acc) =
        capMin c (cnt (geB t) (insertTopDesc c x acc)) := by
      rw [hi]
      have h0 := capMin_add c ((geB t x).toNat + cnt (geB t) acc) 0
      rw [Nat.zero_add, Nat.zero_add] at h0
      exact h0.symm
    change cnt (geB t) (topDescAux c (insertTopDesc c x acc) xs) =
      capMin c ((geB t x).toNat + cnt (geB t) xs + cnt (geB t) acc)
    rw [cnt_topDescAux t c xs _ (insertTopDesc_desc c x acc hd) hcap, hi, capMin_add,
      ← Nat.add_assoc, Nat.add_comm (cnt (geB t) xs)]

/-! ## The last element of a full buffer is the `c`-th largest value -/

theorem int_le_antisymm {a b : Int} (h1 : a ≤ b) (h2 : b ≤ a) : a = b :=
  (int_eq_iff a b).mpr (nat_le_antisymm ((int_le_iff a b).mp h1) ((int_le_iff b a).mp h2))

/-- `t` is the `c`-th largest: at least `c` values are `≥ t`, and fewer than `c` are `≥ u` for
    any `u > t`. -/
def IsKth (c : Nat) (f : Int → Nat) (t : Int) : Prop :=
  c ≤ f t ∧ ∀ u, t < u → f u < c

theorem IsKth.unique {c : Nat} {f : Int → Nat} {t u : Int} (ht : IsKth c f t)
    (hu : IsKth c f u) : t = u := by
  cases int_lt_or_ge t u with
  | inl h => exact absurd hu.1 (Nat.not_le_of_gt (ht.2 u h))
  | inr h =>
    cases int_lt_or_ge u t with
    | inl h2 => exact absurd ht.1 (Nat.not_le_of_gt (hu.2 t h2))
    | inr h2 => exact int_le_antisymm h2 h

theorem listLast_cons2 (d x y : Int) (ys : List Int) :
    listLast d (x :: y :: ys) = listLast d (y :: ys) := rfl

theorem listLast_le_of_allLe (d b : Int) : ∀ (x : Int) (xs : List Int), AllLe b (x :: xs) →
    listLast d (x :: xs) ≤ b
  | _, [], h => h.1
  | _, y :: ys, h => listLast_le_of_allLe d b y ys h.2

/-- All values of a descending list are at least its last. -/
theorem cnt_listLast (d : Int) : ∀ xs : List Int, Desc xs →
    cnt (geB (listLast d xs)) xs = xs.length
  | [], _ => rfl
  | [x], _ => by
    change (geB x x).toNat + 0 = 1
    rw [geB_true (int_le_refl x)]
    rfl
  | x :: y :: ys, hd => by
    rw [listLast_cons2]
    change (geB (listLast d (y :: ys)) x).toNat + cnt (geB (listLast d (y :: ys))) (y :: ys) = _
    rw [cnt_listLast d (y :: ys) hd.2, geB_true (listLast_le_of_allLe d x y ys hd.1),
      Nat.add_comm]
    rfl

/-- Fewer than all values of a non-empty list are above its last. -/
theorem cnt_above_listLast (d : Int) {u : Int} : ∀ (x : Int) (xs : List Int),
    listLast d (x :: xs) < u → cnt (geB u) (x :: xs) < (x :: xs).length
  | x, [], h => by
    have h1 : x < u := h
    change (geB u x).toNat + 0 < 1
    rw [geB_false h1]
    exact Nat.lt_succ_self 0
  | x, y :: ys, h => by
    have h2 := cnt_above_listLast d y ys h
    change (geB u x).toNat + cnt (geB u) (y :: ys) < (y :: ys).length + 1
    rw [Nat.add_comm]
    exact Nat.lt_of_le_of_lt (Nat.add_le_add_left (by
      cases geB u x with
      | true => exact Nat.le_refl 1
      | false => exact Nat.zero_le 1) _) (Nat.succ_lt_succ h2)

/-- A full descending buffer whose counts from `lo` up are the capped counts `f`. -/
theorem kth_of_full {c : Nat} (hc : 0 < c) {buf : List Int} (hd : Desc buf)
    (hlen : buf.length = c) (d : Int) {f : Int → Nat}
    (hle : ∀ t, cnt (geB t) buf ≤ f t)
    (heq : ∀ t, listLast d buf < t → cnt (geB t) buf = capMin c (f t)) :
    IsKth c f (listLast d buf) := by
  refine ⟨?_, ?_⟩
  · have h := hle (listLast d buf)
    rw [cnt_listLast d buf hd, hlen] at h
    exact h
  · intro u hu
    have h1 : cnt (geB u) buf < c := by
      cases buf with
      | nil => exact hc
      | cons x xs => rw [← hlen]; exact cnt_above_listLast d x xs hu
    cases Nat.lt_or_ge (f u) c with
    | inl h => exact h
    | inr h =>
      rw [heq u hu, capMin_of_le h] at h1
      exact absurd h1 (Nat.lt_irrefl c)

/-! ## The accumulator -/

/-- A document: its position and Stage-1 interval. -/
abbrev Doc := Nat × TrackedVal

def loGe (t : Int) (x : Doc) : Bool := geB t x.2.lo
def hiGe (t : Int) (x : Doc) : Bool := geB t x.2.hi

theorem TrackedVal.lo_le_hi (x : TrackedVal) : x.lo ≤ x.hi := by
  have h1 := int_le_add_ofNat_right x.lo x.err
  have h2 : x.lo + Int.ofNat x.err = x.val := int_sub_add_cancel x.val (Int.ofNat x.err)
  rw [h2] at h1
  exact int_le_trans h1 (int_le_add_ofNat_right x.val x.err)

/-- `StreamingTopK`. `cut = none` is the sentinel `i64::MIN`; `minLo = none` is `i64::MAX`. -/
structure Stream where
  topLo : List Int
  topHi : List Int
  minLo : Option Int
  cut : Option Int
  survivors : List Doc

def Stream.init : Stream := ⟨[], [], none, none, []⟩

def intMin (a b : Int) : Int := if _ : b < a then b else a
def intMax (a b : Int) : Int := if _ : a < b then b else a

def optMin : Option Int → Option Int → Option Int
  | none, b => b
  | some a, none => some a
  | some a, some b => some (intMin a b)

/-- `max`, with `none` below every value. -/
def optMax : Option Int → Option Int → Option Int
  | none, b => b
  | some a, none => some a
  | some a, some b => some (intMax a b)

/-- Whether `hi` is below the cutoff. -/
def below (hi : Int) : Option Int → Bool
  | none => false
  | some c => decide (hi < c)

/-- The cutoff after the buffers changed: once both are full, at least
    `min(k-th lo, (k+1)-th hi)`. -/
def raiseCut (k : Nat) (lo hi : List Int) (cut : Option Int) : Option Int :=
  if _ : lo.length = k ∧ hi.length = k + 1 then
    optMax cut (some (intMin (listLast 0 lo) (listLast 0 hi)))
  else cut

/-- `StreamingTopK::push`. -/
def Stream.push (k : Nat) (st : Stream) (x : Doc) : Stream :=
  match below x.2.hi st.cut with
  | true => st
  | false =>
    let lo := insertTopDesc k x.2.lo st.topLo
    let hi := insertTopDesc (k + 1) x.2.hi st.topHi
    ⟨lo, hi, optMin st.minLo (some x.2.lo), raiseCut k lo hi st.cut, x :: st.survivors⟩

/-- `StreamingTopK::sync_cutoff` reading the value `c`. -/
def Stream.sync (st : Stream) (c : Option Int) : Stream :=
  { st with cut := optMax st.cut c }

def keepFrom (cut : Option Int) : List Doc → List Doc
  | [] => []
  | x :: xs =>
    match below x.2.hi cut with
    | true => keepFrom cut xs
    | false => x :: keepFrom cut xs

/-- `StreamingTopK::merge`. -/
def Stream.merge (k : Nat) (a b : Stream) : Stream :=
  let lo := topDescAux k a.topLo b.topLo
  let hi := topDescAux (k + 1) a.topHi b.topHi
  let cut := raiseCut k lo hi a.cut
  ⟨lo, hi, optMin a.minLo b.minLo, cut, keepFrom cut a.survivors ++ keepFrom cut b.survivors⟩

/-- Positions of the documents with `p`. -/
def pick (p : Doc → Bool) : List Doc → List Nat
  | [] => []
  | x :: xs =>
    match p x with
    | true => x.1 :: pick p xs
    | false => pick p xs

def hiGt (t : Int) (x : Doc) : Bool := decide (t < x.2.hi)

def isWin (useSigma : Bool) (sigma : Int) (x : Doc) : Bool :=
  useSigma && decide (sigma < x.2.lo)

def isBoundary (useTau useSigma : Bool) (tau sigma : Int) (x : Doc) : Bool :=
  !isWin useSigma sigma x && !(useTau && decide (x.2.hi < tau))

/-- `StreamingTopK::finalize` over `n` documents. -/
def Stream.finalize (k n : Nat) (st : Stream) : TopKResult :=
  let tau := listLast 0 st.topLo
  let sigma := if _ : n ≤ k then st.minLo.getD 0 - 1 else listLast 0 st.topHi
  let useTau := decide (k ≤ cnt (loGe tau) st.survivors)
  let useSigma := decide (cnt (hiGt sigma) st.survivors ≤ k)
  { sureWinners := pick (isWin useSigma sigma) st.survivors
    boundary := pick (isBoundary useTau useSigma tau sigma) st.survivors
    tau := tau
    sigma := sigma }

/-- States one accumulator can reach over some schedule of a scan of `all`, with the documents it
    has covered. `push`: the next document may come from anywhere. `sync`: the cutoff read is one
    that some accumulator over a part of `all` had. `merge`: the two pieces are disjoint. -/
inductive Reach (k : Nat) (all : List Doc) : List Doc → Stream → Prop
  | init : Reach k all [] Stream.init
  | push {docs docs' : List Doc} {st : Stream} {x : Doc} :
      Reach k all docs st → Part [x] docs docs' → Reach k all docs' (st.push k x)
  | sync {docs other rest : List Doc} {st st' : Stream} :
      Reach k all docs st → Reach k all other st' → Part other rest all →
      Reach k all docs (st.sync st'.cut)
  | merge {da db docs : List Doc} {a b : Stream} :
      Reach k all da a → Reach k all db b → Part da db docs → Reach k all docs (a.merge k b)

/-! ## The invariant

`Low v` marks upper ends that may be dropped: those below both final thresholds, or none when
there are at most `k` documents. -/

/-- `m` is the least lower end of `docs` (`none`: no documents). -/
def IsMinLo (docs : List Doc) : Option Int → Prop
  | none => docs.length = 0
  | some m => cnt (loGe m) docs = docs.length ∧ ∀ u, m < u → cnt (loGe u) docs < docs.length

structure Inv (k : Nat) (Low : Int → Prop) (docs : List Doc) (st : Stream) : Prop where
  loDesc : Desc st.topLo
  hiDesc : Desc st.topHi
  loLen : st.topLo.length ≤ k
  hiLen : st.topHi.length ≤ k + 1
  loLe : ∀ t, cnt (geB t) st.topLo ≤ cnt (loGe t) docs
  hiLe : ∀ t, cnt (geB t) st.topHi ≤ cnt (hiGe t) docs
  loEq : ∀ t, ¬ Low t → cnt (geB t) st.topLo = capMin k (cnt (loGe t) docs)
  hiEq : ∀ t, ¬ Low t → cnt (geB t) st.topHi = capMin (k + 1) (cnt (hiGe t) docs)
  cutLow : ∀ c, st.cut = some c → ∀ v, v < c → Low v
  surv : ∀ p : Doc → Bool, (∀ x, Low x.2.hi → p x = false) → cnt p st.survivors = cnt p docs
  minLo : (∀ v, ¬ Low v) → IsMinLo docs st.minLo

/-- What the final thresholds must give for the invariant to be kept: `Low` is closed downward,
    and a cutoff `min(k-th lo, (k+1)-th hi)` over any part of `all` lies at or below them. -/
structure LowOk (k : Nat) (all : List Doc) (Low : Int → Prop) : Prop where
  down : ∀ u v, u ≤ v → Low v → Low u
  cut : ∀ tl th v, k ≤ cnt (loGe tl) all → k + 1 ≤ cnt (hiGe th) all → v < tl → v < th → Low v

/-- `docs` is a part of `all`, as counts. -/
def Dom (docs all : List Doc) : Prop := ∀ p : Doc → Bool, cnt p docs ≤ cnt p all

theorem below_true {hi : Int} {cut : Option Int} (h : below hi cut = true) :
    ∃ c, cut = some c ∧ hi < c := by
  cases cut with
  | none => exact Bool.noConfusion h
  | some c => exact ⟨c, rfl, of_decide_eq_true h⟩

theorem lt_intMin {v a b : Int} (h : v < intMin a b) : v < a ∧ v < b := by
  unfold intMin at h
  cases (inferInstance : Decidable (b < a)) with
  | isTrue hba => rw [dite_eq_left hba] at h; exact ⟨int_lt_trans h hba, h⟩
  | isFalse hba =>
    rw [dite_eq_right hba] at h
    cases int_lt_or_ge b a with
    | inl h2 => exact absurd h2 hba
    | inr h2 => exact ⟨h, int_lt_of_lt_of_le h h2⟩

theorem optMax_cases {a b : Option Int} {c : Int} (h : optMax a b = some c) :
    a = some c ∨ b = some c := by
  cases a with
  | none => exact Or.inr h
  | some x =>
    cases b with
    | none => exact Or.inl h
    | some y =>
      change some (intMax x y) = some c at h
      unfold intMax at h
      cases (inferInstance : Decidable (x < y)) with
      | isTrue hxy => rw [dite_eq_left hxy] at h; exact Or.inr h
      | isFalse hxy => rw [dite_eq_right hxy] at h; exact Or.inl h

/-- Full buffers give a justified cutoff. -/
theorem raiseCut_low {k : Nat} {all docs : List Doc} {Low : Int → Prop} (hl : LowOk k all Low)
    (hdom : Dom docs all) {lo hi : List Int} {cut : Option Int} (hdl : Desc lo) (hdh : Desc hi)
    (hlo : ∀ t, cnt (geB t) lo ≤ cnt (loGe t) docs)
    (hhi : ∀ t, cnt (geB t) hi ≤ cnt (hiGe t) docs)
    (hcut : ∀ c, cut = some c → ∀ v, v < c → Low v) :
    ∀ c, raiseCut k lo hi cut = some c → ∀ v, v < c → Low v := by
  intro c hc v hv
  unfold raiseCut at hc
  cases (inferInstance : Decidable (lo.length = k ∧ hi.length = k + 1)) with
  | isFalse hf => rw [dite_eq_right hf] at hc; exact hcut c hc v hv
  | isTrue hf =>
    rw [dite_eq_left hf] at hc
    cases optMax_cases hc with
    | inl h => exact hcut c h v hv
    | inr h =>
      have hce : intMin (listLast 0 lo) (listLast 0 hi) = c := Option.some.inj h
      rw [← hce] at hv
      have h2 := lt_intMin hv
      have h3 := Nat.le_trans (hlo (listLast 0 lo)) (hdom _)
      have h4 := Nat.le_trans (hhi (listLast 0 hi)) (hdom _)
      rw [cnt_listLast 0 lo hdl, hf.1] at h3
      rw [cnt_listLast 0 hi hdh, hf.2] at h4
      exact hl.cut _ _ v h3 h4 h2.1 h2.2

theorem cnt_keepFrom {Low : Int → Prop} {cut : Option Int}
    (hcut : ∀ c, cut = some c → ∀ v, v < c → Low v) (p : Doc → Bool)
    (hp : ∀ x, Low x.2.hi → p x = false) :
    ∀ xs : List Doc, cnt p (keepFrom cut xs) = cnt p xs
  | [] => rfl
  | x :: xs => by
    have ih := cnt_keepFrom hcut p hp xs
    unfold keepFrom
    cases hb : below x.2.hi cut with
    | false => exact congrArg ((p x).toNat + ·) ih
    | true =>
      match below_true hb with
      | ⟨c, hc, hlt⟩ =>
        change cnt p (keepFrom cut xs) = (p x).toNat + cnt p xs
        rw [hp x (hcut c hc _ hlt), ih]
        exact (Nat.zero_add _).symm

theorem low_lo {k : Nat} {all : List Doc} {Low : Int → Prop} (hl : LowOk k all Low) {x : Doc}
    {t : Int} (hx : Low x.2.hi) (ht : ¬ Low t) : loGe t x = false ∧ hiGe t x = false := by
  have hlt : x.2.hi < t := by
    cases int_lt_or_ge x.2.hi t with
    | inl h => exact h
    | inr h => exact absurd (hl.down _ _ h hx) ht
  exact ⟨geB_false (int_lt_of_le_of_lt x.2.lo_le_hi hlt), geB_false hlt⟩

theorem cnt_single (p : Doc → Bool) (x : Doc) : cnt p [x] = (p x).toNat := rfl

/-! ### The minimum lower end -/

theorem isMinLo_merge {da db docs : List Doc} {a b : Option Int} (hp : Part da db docs)
    (hlen : docs.length = da.length + db.length) (ha : IsMinLo da a) (hb : IsMinLo db b) :
    IsMinLo docs (optMin a b) := by
  cases a with
  | none =>
    have h0 : da.length = 0 := ha
    have hda : ∀ p, cnt p da = 0 := fun p =>
      nat_le_antisymm (h0 ▸ cnt_le_length p da) (Nat.zero_le _)
    cases b with
    | none =>
      change docs.length = 0
      have h1 : db.length = 0 := hb
      rw [hlen, h0, h1]
    | some m =>
      refine ⟨?_, ?_⟩
      · rw [hp.cnt_eq, hda, hlen, h0, hb.1]
      · intro u hu
        rw [hp.cnt_eq, hda, hlen, h0, Nat.zero_add, Nat.zero_add]
        exact hb.2 u hu
  | some m =>
    cases b with
    | none =>
      have h0 : db.length = 0 := hb
      have hdb : ∀ p, cnt p db = 0 := fun p =>
        nat_le_antisymm (h0 ▸ cnt_le_length p db) (Nat.zero_le _)
      refine ⟨?_, ?_⟩
      · rw [hp.cnt_eq, hdb, hlen, h0, ha.1]
      · intro u hu
        rw [hp.cnt_eq, hdb, hlen, h0]
        exact ha.2 u hu
    | some m' =>
      have hmono : ∀ {u w : Int} (ds : List Doc), u ≤ w → cnt (loGe w) ds ≤ cnt (loGe u) ds :=
        fun ds huw => cnt_mono (fun x hx =>
          geB_true (int_le_trans huw (of_decide_eq_true hx))) ds
      change IsMinLo docs (some (intMin m m'))
      unfold intMin
      cases (inferInstance : Decidable (m' < m)) with
      | isTrue h =>
        rw [dite_eq_left h]
        refine ⟨?_, ?_⟩
        · have h1 : cnt (loGe m') da = da.length :=
            nat_le_antisymm (cnt_le_length _ _) (ha.1 ▸ hmono da (int_le_of_lt h))
          rw [hp.cnt_eq, hlen, h1, hb.1]
        · intro u hu
          rw [hp.cnt_eq, hlen]
          exact Nat.add_lt_add_of_le_of_lt (cnt_le_length _ _) (hb.2 u hu)
      | isFalse h =>
        rw [dite_eq_right h]
        have hle : m ≤ m' := by
          cases int_lt_or_ge m' m with
          | inl h2 => exact absurd h2 h
          | inr h2 => exact h2
        refine ⟨?_, ?_⟩
        · have h1 : cnt (loGe m) db = db.length :=
            nat_le_antisymm (cnt_le_length _ _) (hb.1 ▸ hmono db hle)
          rw [hp.cnt_eq, hlen, ha.1, h1]
        · intro u hu
          rw [hp.cnt_eq, hlen]
          exact Nat.add_lt_add_of_lt_of_le (ha.2 u hu) (cnt_le_length _ _)

theorem isMinLo_single (x : Doc) : IsMinLo [x] (some x.2.lo) := by
  refine ⟨?_, ?_⟩
  · change (geB x.2.lo x.2.lo).toNat + 0 = 1
    rw [geB_true (int_le_refl _)]
    rfl
  · intro u hu
    change (geB u x.2.lo).toNat + 0 < 1
    rw [geB_false hu]
    exact Nat.lt_succ_self 0

theorem Part.length_eq {α : Type} {xs ys zs : List α} (h : Part xs ys zs) :
    zs.length = xs.length + ys.length := by
  induction h with
  | nil => rfl
  | @left x xs ys zs _ ih =>
    change zs.length + 1 = xs.length + 1 + ys.length
    rw [ih, Nat.add_assoc, Nat.add_comm ys.length 1, ← Nat.add_assoc]
  | @right y xs ys zs _ ih =>
    change zs.length + 1 = xs.length + (ys.length + 1)
    rw [ih, Nat.add_assoc]

theorem optMin_comm_isMin {docs : List Doc} {a : Option Int} {v : Int}
    (h : IsMinLo docs (optMin (some v) a)) : IsMinLo docs (optMin a (some v)) := by
  cases a with
  | none => exact h
  | some w =>
    have he : intMin v w = intMin w v := by
      unfold intMin
      cases (inferInstance : Decidable (w < v)) with
      | isTrue h1 =>
        rw [dite_eq_left h1, dite_eq_right (fun h2 => int_lt_irrefl _ (int_lt_trans h1 h2))]
      | isFalse h1 =>
        rw [dite_eq_right h1]
        cases (inferInstance : Decidable (v < w)) with
        | isTrue h2 => rw [dite_eq_left h2]
        | isFalse h2 =>
          rw [dite_eq_right h2]
          cases int_lt_or_ge v w with
          | inl h3 => exact absurd h3 h2
          | inr h3 =>
            cases int_lt_or_ge w v with
            | inl h4 => exact absurd h4 h1
            | inr h4 => exact int_le_antisymm h4 h3
    change IsMinLo docs (some (intMin w v))
    rw [← he]
    exact h

/-! ### Preservation -/

theorem inv_init (k : Nat) (Low : Int → Prop) : Inv k Low [] Stream.init where
  loDesc := trivial
  hiDesc := trivial
  loLen := Nat.zero_le _
  hiLen := Nat.zero_le _
  loLe := fun _ => Nat.le_refl 0
  hiLe := fun _ => Nat.le_refl 0
  loEq := fun _ _ => (capMin_zero k).symm
  hiEq := fun _ _ => rfl
  cutLow := fun c h => absurd (show (none : Option Int) = some c from h) (by intro h; cases h)
  surv := fun _ _ => rfl
  minLo := fun _ => rfl

theorem inv_push {k : Nat} {all docs docs' : List Doc} {Low : Int → Prop} {st : Stream} {x : Doc}
    (hl : LowOk k all Low) (hdom : Dom docs' all) (hp : Part [x] docs docs')
    (h : Inv k Low docs st) : Inv k Low docs' (st.push k x) := by
  have hc : ∀ p : Doc → Bool, cnt p docs' = (p x).toNat + cnt p docs := fun p => hp.cnt_eq p
  unfold Stream.push
  cases hb : below x.2.hi st.cut with
  | true =>
    match below_true hb with
    | ⟨c, hcut, hlt⟩ =>
      have hlow : Low x.2.hi := h.cutLow c hcut _ hlt
      have hle : ∀ p : Doc → Bool, cnt p docs ≤ cnt p docs' := fun p => by
        rw [hc p]; exact Nat.le_add_left _ _
      exact {
        loDesc := h.loDesc, hiDesc := h.hiDesc, loLen := h.loLen, hiLen := h.hiLen
        loLe := fun t => Nat.le_trans (h.loLe t) (hle _)
        hiLe := fun t => Nat.le_trans (h.hiLe t) (hle _)
        loEq := fun t ht => by
          rw [hc, (low_lo hl hlow ht).1]
          change _ = capMin k (0 + _)
          rw [Nat.zero_add]; exact h.loEq t ht
        hiEq := fun t ht => by
          rw [hc, (low_lo hl hlow ht).2]
          change _ = capMin (k + 1) (0 + _)
          rw [Nat.zero_add]; exact h.hiEq t ht
        cutLow := h.cutLow
        surv := fun p hpl => by
          rw [hc, hpl x hlow]
          change _ = 0 + _
          rw [Nat.zero_add]; exact h.surv p hpl
        minLo := fun hn => absurd hlow (hn _) }
  | false =>
    have hloC := fun t => cnt_insertTopDesc t k x.2.lo st.topLo h.loDesc
    have hhiC := fun t => cnt_insertTopDesc t (k + 1) x.2.hi st.topHi h.hiDesc
    have hloLe : ∀ t, cnt (geB t) (insertTopDesc k x.2.lo st.topLo) ≤ cnt (loGe t) docs' :=
      fun t => by
        rw [hloC, hc]
        exact Nat.le_trans (capMin_le_right _ _) (Nat.add_le_add_left (h.loLe t) _)
    have hhiLe : ∀ t, cnt (geB t) (insertTopDesc (k + 1) x.2.hi st.topHi) ≤ cnt (hiGe t) docs' :=
      fun t => by
        rw [hhiC, hc]
        exact Nat.le_trans (capMin_le_right _ _) (Nat.add_le_add_left (h.hiLe t) _)
    exact {
      loDesc := insertTopDesc_desc _ _ _ h.loDesc
      hiDesc := insertTopDesc_desc _ _ _ h.hiDesc
      loLen := insertTopDesc_length _ _ _
      hiLen := insertTopDesc_length _ _ _
      loLe := hloLe
      hiLe := hhiLe
      loEq := fun t ht => by rw [hloC, hc, h.loEq t ht, capMin_add]; rfl
      hiEq := fun t ht => by rw [hhiC, hc, h.hiEq t ht, capMin_add]; rfl
      cutLow := raiseCut_low hl hdom (insertTopDesc_desc _ _ _ h.loDesc)
        (insertTopDesc_desc _ _ _ h.hiDesc) hloLe hhiLe h.cutLow
      surv := fun p hpl => by
        rw [hc]
        exact congrArg ((p x).toNat + ·) (h.surv p hpl)
      minLo := fun hn => optMin_comm_isMin
        (isMinLo_merge hp hp.length_eq (isMinLo_single x) (h.minLo hn)) }

theorem inv_sync {k : Nat} {docs : List Doc} {Low : Int → Prop} {st : Stream} {c : Option Int}
    (hc : ∀ v, c = some v → ∀ u, u < v → Low u) (h : Inv k Low docs st) :
    Inv k Low docs (st.sync c) :=
  { h with
    cutLow := fun v hv => by
      cases optMax_cases hv with
      | inl h1 => exact h.cutLow v h1
      | inr h1 => exact hc v h1 }

theorem inv_merge {k : Nat} {all da db docs : List Doc} {Low : Int → Prop} {a b : Stream}
    (hl : LowOk k all Low) (hdom : Dom docs all) (hp : Part da db docs)
    (ha : Inv k Low da a) (hb : Inv k Low db b) : Inv k Low docs (a.merge k b) := by
  have capped : ∀ {c : Nat} {l : List Int} (t : Int), l.length ≤ c →
      cnt (geB t) l = capMin c (cnt (geB t) l) := fun t hlen =>
    (capMin_eq_right (Nat.le_trans (cnt_le_length (geB t) _) hlen)).symm
  have hloC := fun t => cnt_topDescAux t k b.topLo a.topLo ha.loDesc (capped t ha.loLen)
  have hhiC := fun t =>
    cnt_topDescAux t (k + 1) b.topHi a.topHi ha.hiDesc (capped t ha.hiLen)
  have hloLe : ∀ t, cnt (geB t) (topDescAux k a.topLo b.topLo) ≤ cnt (loGe t) docs := fun t => by
    rw [hloC, hp.cnt_eq, Nat.add_comm (cnt (loGe t) da)]
    exact Nat.le_trans (capMin_le_right _ _) (Nat.add_le_add (hb.loLe t) (ha.loLe t))
  have hhiLe : ∀ t, cnt (geB t) (topDescAux (k + 1) a.topHi b.topHi) ≤ cnt (hiGe t) docs :=
    fun t => by
      rw [hhiC, hp.cnt_eq, Nat.add_comm (cnt (hiGe t) da)]
      exact Nat.le_trans (capMin_le_right _ _) (Nat.add_le_add (hb.hiLe t) (ha.hiLe t))
  have hcut := raiseCut_low hl hdom (topDescAux_desc k b.topLo _ ha.loDesc)
    (topDescAux_desc (k + 1) b.topHi _ ha.hiDesc) hloLe hhiLe ha.cutLow
  exact {
    loDesc := topDescAux_desc _ _ _ ha.loDesc
    hiDesc := topDescAux_desc _ _ _ ha.hiDesc
    loLen := topDescAux_length _ _ _ ha.loLen
    hiLen := topDescAux_length _ _ _ ha.hiLen
    loLe := hloLe
    hiLe := hhiLe
    loEq := fun t ht => by
      change cnt (geB t) (topDescAux k a.topLo b.topLo) = _
      rw [hloC, ha.loEq t ht, hb.loEq t ht, capMin_add, Nat.add_comm (capMin _ _), capMin_add,
        hp.cnt_eq]
    hiEq := fun t ht => by
      change cnt (geB t) (topDescAux (k + 1) a.topHi b.topHi) = _
      rw [hhiC, ha.hiEq t ht, hb.hiEq t ht, capMin_add, Nat.add_comm (capMin _ _), capMin_add,
        hp.cnt_eq]
    cutLow := hcut
    surv := fun p hpl => by
      change cnt p (keepFrom _ a.survivors ++ keepFrom _ b.survivors) = _
      rw [cnt_append, cnt_keepFrom hcut p hpl, cnt_keepFrom hcut p hpl, ha.surv p hpl,
        hb.surv p hpl, hp.cnt_eq]
    minLo := fun hn => isMinLo_merge hp hp.length_eq (ha.minLo hn) (hb.minLo hn) }

theorem reach_inv {k : Nat} {all : List Doc} {Low : Int → Prop} (hl : LowOk k all Low)
    {docs : List Doc} {st : Stream} (h : Reach k all docs st) :
    Dom docs all → Inv k Low docs st := by
  induction h with
  | init => exact fun _ => inv_init k Low
  | push _ hp ih =>
    intro hd
    exact inv_push hl hd hp (ih fun p => Nat.le_trans (by
      rw [hp.cnt_eq p]; exact Nat.le_add_left _ _) (hd p))
  | sync _ _ hp ih1 ih2 =>
    intro hd
    exact inv_sync (ih2 fun p => by rw [hp.cnt_eq p]; exact Nat.le_add_right _ _).cutLow (ih1 hd)
  | merge _ _ hp ih1 ih2 =>
    intro hd
    exact inv_merge hl hd hp
      (ih1 fun p => Nat.le_trans (by rw [hp.cnt_eq p]; exact Nat.le_add_right _ _) (hd p))
      (ih2 fun p => Nat.le_trans (by rw [hp.cnt_eq p]; exact Nat.le_add_left _ _) (hd p))

/-! ## The thresholds of `certifyTopK` -/

/-- `scores` with their positions from `i`. -/
def enumFrom : Nat → List TrackedVal → List Doc
  | _, [] => []
  | i, x :: xs => (i, x) :: enumFrom (i + 1) xs

theorem enumFrom_length : ∀ (i : Nat) (xs : List TrackedVal), (enumFrom i xs).length = xs.length
  | _, [] => rfl
  | i, _ :: xs => congrArg (· + 1) (enumFrom_length (i + 1) xs)

theorem cnt_los (t : Int) : ∀ (i : Nat) (xs : List TrackedVal),
    cnt (geB t) (xs.map TrackedVal.lo) = cnt (loGe t) (enumFrom i xs)
  | _, [] => rfl
  | i, x :: xs => congrArg ((geB t x.lo).toNat + ·) (cnt_los t (i + 1) xs)

theorem cnt_his (t : Int) : ∀ (i : Nat) (xs : List TrackedVal),
    cnt (geB t) (xs.map TrackedVal.hi) = cnt (hiGe t) (enumFrom i xs)
  | _, [] => rfl
  | i, x :: xs => congrArg ((geB t x.hi).toNat + ·) (cnt_his t (i + 1) xs)

theorem map_length (f : TrackedVal → Int) : ∀ xs : List TrackedVal, (xs.map f).length = xs.length
  | [] => rfl
  | _ :: xs => congrArg (· + 1) (map_length f xs)

theorem insertTopDesc_length_eq : ∀ (c : Nat) (v : Int) (xs : List Int),
    (insertTopDesc c v xs).length = capMin c (xs.length + 1)
  | 0, v, xs => by rw [insertTopDesc_zero]; rfl
  | c + 1, _, [] => by
    change 1 = capMin c 0 + 1
    rw [capMin_zero]
  | c + 1, v, x :: xs => by
    cases int_lt_or_ge x v with
    | inl h => rw [insertTopDesc_lt xs h]; exact congrArg (· + 1) (insertTopDesc_length_eq c x xs)
    | inr h => rw [insertTopDesc_ge xs h]; exact congrArg (· + 1) (insertTopDesc_length_eq c v xs)

theorem topDescAux_length_eq (c : Nat) : ∀ (xs acc : List Int), acc.length ≤ c →
    (topDescAux c acc xs).length = capMin c (xs.length + acc.length)
  | [], acc, h => by
    change acc.length = capMin c (0 + acc.length)
    rw [Nat.zero_add, capMin_eq_right h]
  | x :: xs, acc, _ => by
    change (topDescAux c (insertTopDesc c x acc) xs).length = capMin c (xs.length + 1 + acc.length)
    rw [topDescAux_length_eq c xs _ (insertTopDesc_length c x acc), insertTopDesc_length_eq,
      capMin_add, Nat.add_assoc, Nat.add_comm 1]

/-- The last of the `c` largest values is the `c`-th largest. -/
theorem topDesc_isKth {c : Nat} (hc : 0 < c) (xs : List Int) (h : c ≤ xs.length) :
    IsKth c (fun t => cnt (geB t) xs) (listLast 0 (topDescAux c [] xs)) := by
  have hcnt : ∀ t, cnt (geB t) (topDescAux c [] xs) = capMin c (cnt (geB t) xs) := fun t =>
    cnt_topDescAux t c xs [] trivial (capMin_zero c).symm
  have hlen : (topDescAux c [] xs).length = c := by
    rw [topDescAux_length_eq c xs [] (Nat.zero_le c)]
    exact capMin_of_le h
  exact kth_of_full hc (topDescAux_desc c xs [] trivial) hlen 0
    (fun t => by rw [hcnt]; exact capMin_le_right _ _) (fun t _ => hcnt t)

/-- A full buffer with `c` values at or above the `c`-th largest ends in it. -/
theorem listLast_eq_kth {c : Nat} (hc : 0 < c) {buf : List Int} (hd : Desc buf)
    (hlen : buf.length ≤ c) {f : Int → Nat} {t : Int} (ht : IsKth c f t)
    (hle : ∀ u, cnt (geB u) buf ≤ f u) (hful : cnt (geB t) buf = c) : listLast 0 buf = t := by
  have hl : buf.length = c := nat_le_antisymm hlen (hful ▸ cnt_le_length _ _)
  apply int_le_antisymm
  · cases int_lt_or_ge t (listLast 0 buf) with
    | inr h => exact h
    | inl h =>
      have h1 := hle (listLast 0 buf)
      rw [cnt_listLast 0 buf hd, hl] at h1
      exact absurd h1 (Nat.not_le_of_gt (ht.2 _ h))
  · cases int_lt_or_ge (listLast 0 buf) t with
    | inr h => exact h
    | inl h =>
      cases buf with
      | nil => exact absurd hc (hl ▸ Nat.lt_irrefl 0)
      | cons x xs =>
        have h1 := cnt_above_listLast 0 x xs h
        rw [hful, hl] at h1
        exact absurd h1 (Nat.lt_irrefl c)

theorem minIntAux_le : ∀ (acc : Int) (xs : List Int), minIntAux acc xs ≤ acc
  | acc, [] => int_le_refl acc
  | acc, x :: xs => by
    unfold minIntAux
    cases (inferInstance : Decidable (x < acc)) with
    | isTrue h => rw [dite_eq_left h]; exact int_le_trans (minIntAux_le x xs) (int_le_of_lt h)
    | isFalse h => rw [dite_eq_right h]; exact minIntAux_le acc xs

theorem minIntAux_isKth : ∀ (acc : Int) (xs : List Int),
    IsKth (xs.length + 1) (fun t => cnt (geB t) (acc :: xs)) (minIntAux acc xs)
  | acc, [] => by
    refine ⟨?_, ?_⟩
    · change 1 ≤ (geB acc acc).toNat + 0
      rw [geB_true (int_le_refl acc)]
      exact Nat.le_refl 1
    · intro u hu
      have hu1 : acc < u := hu
      change (geB u acc).toNat + 0 < 1
      rw [geB_false hu1]
      exact Nat.lt_succ_self 0
  | acc, x :: xs => by
    have one : ∀ b : Bool, b.toNat ≤ 1 := fun b => by
      cases b with
      | true => exact Nat.le_refl 1
      | false => exact Nat.zero_le 1
    unfold minIntAux
    cases (inferInstance : Decidable (x < acc)) with
    | isTrue h =>
      rw [dite_eq_left h]
      have ih := minIntAux_isKth x xs
      refine ⟨?_, ?_⟩
      · change xs.length + 1 + 1 ≤ (geB _ acc).toNat + cnt (geB _) (x :: xs)
        rw [geB_true (int_le_trans (minIntAux_le x xs) (int_le_of_lt h)), Nat.add_comm _ 1]
        exact Nat.add_le_add_left ih.1 1
      · intro u hu
        change (geB u acc).toNat + cnt (geB u) (x :: xs) < xs.length + 1 + 1
        rw [Nat.add_comm (xs.length + 1) 1]
        exact Nat.add_lt_add_of_le_of_lt (one _) (ih.2 u hu)
    | isFalse h =>
      rw [dite_eq_right h]
      have hle : acc ≤ x := by
        cases int_lt_or_ge x acc with
        | inl h2 => exact absurd h2 h
        | inr h2 => exact h2
      have ih := minIntAux_isKth acc xs
      have swap : ∀ u, cnt (geB u) (acc :: x :: xs) =
          (geB u x).toNat + cnt (geB u) (acc :: xs) := fun u => Nat.add_left_comm _ _ _
      refine ⟨?_, ?_⟩
      · change xs.length + 1 + 1 ≤ cnt (geB _) (acc :: x :: xs)
        rw [swap, geB_true (int_le_trans (minIntAux_le acc xs) hle), Nat.add_comm _ 1]
        exact Nat.add_le_add_left ih.1 1
      · intro u hu
        change cnt (geB u) (acc :: x :: xs) < xs.length + 1 + 1
        rw [swap, Nat.add_comm (xs.length + 1) 1]
        exact Nat.add_lt_add_of_le_of_lt (one _) (ih.2 u hu)

/-- The stream's least lower end is `minInt`. -/
theorem isMinLo_eq_minInt (scores : List TrackedVal) (h : 0 < scores.length) (m : Option Int)
    (hm : IsMinLo (enumFrom 0 scores) m) :
    m.getD 0 = minInt (scores.map TrackedVal.lo) := by
  cases scores with
  | nil => exact absurd h (Nat.lt_irrefl 0)
  | cons x xs =>
    cases m with
    | none => exact absurd (show (enumFrom 1 xs).length + 1 = 0 from hm) (fun h => Nat.noConfusion h)
    | some v =>
      have hk := minIntAux_isKth x.lo (xs.map TrackedVal.lo)
      have hlen : (enumFrom 0 (x :: xs)).length = (xs.map TrackedVal.lo).length + 1 := by
        rw [enumFrom_length, map_length]
        rfl
      apply IsKth.unique (c := (xs.map TrackedVal.lo).length + 1) (t := v) ?_ hk
      refine ⟨?_, ?_⟩
      · change _ ≤ cnt (geB v) ((x :: xs).map TrackedVal.lo)
        rw [cnt_los v 0 (x :: xs), hm.1, hlen]
        exact Nat.le_refl _
      · intro u hu
        change cnt (geB u) ((x :: xs).map TrackedVal.lo) < _
        rw [cnt_los u 0 (x :: xs), ← hlen]
        exact hm.2 u hu

/-! ## Classification -/

theorem cnt_pick (q : Nat → Bool) (p : Doc → Bool) : ∀ xs : List Doc,
    cnt q (pick p xs) = cnt (fun x => p x && q x.1) xs
  | [] => rfl
  | x :: xs => by
    have ih := cnt_pick q p xs
    unfold pick
    change cnt q (match p x with | true => x.1 :: pick p xs | false => pick p xs) =
      (p x && q x.1).toNat + cnt (fun x => p x && q x.1) xs
    cases p x with
    | true => exact congrArg ((q x.1).toNat + ·) ih
    | false => exact ih.trans (Nat.zero_add _).symm

theorem countLoGe_eq (t : Int) : ∀ (i : Nat) (xs : List TrackedVal),
    countLoGe t xs = cnt (loGe t) (enumFrom i xs)
  | _, [] => rfl
  | i, x :: xs => by
    have ih := countLoGe_eq t (i + 1) xs
    unfold countLoGe
    change _ = (decide (t ≤ x.lo)).toNat + cnt (loGe t) (enumFrom (i + 1) xs)
    cases (inferInstance : Decidable (t ≤ x.lo)) with
    | isTrue h => rw [dite_eq_left h, decide_eq_true h, ih]; exact Nat.add_comm _ 1
    | isFalse h => rw [dite_eq_right h, decide_eq_false h, ih]; exact (Nat.zero_add _).symm

theorem countHiGt_eq (t : Int) : ∀ (i : Nat) (xs : List TrackedVal),
    countHiGt t xs = cnt (hiGt t) (enumFrom i xs)
  | _, [] => rfl
  | i, x :: xs => by
    have ih := countHiGt_eq t (i + 1) xs
    unfold countHiGt
    change _ = (decide (t < x.hi)).toNat + cnt (hiGt t) (enumFrom (i + 1) xs)
    cases (inferInstance : Decidable (t < x.hi)) with
    | isTrue h => rw [dite_eq_left h, decide_eq_true h, ih]; exact Nat.add_comm _ 1
    | isFalse h => rw [dite_eq_right h, decide_eq_false h, ih]; exact (Nat.zero_add _).symm

theorem winnersAux_eq (sigma : Int) : ∀ (i : Nat) (xs : List TrackedVal),
    winnersAux sigma i xs = pick (isWin true sigma) (enumFrom i xs)
  | _, [] => rfl
  | i, x :: xs => by
    have ih := winnersAux_eq sigma (i + 1) xs
    unfold winnersAux
    change _ = (match decide (sigma < x.lo) with
      | true => i :: pick (isWin true sigma) (enumFrom (i + 1) xs)
      | false => pick (isWin true sigma) (enumFrom (i + 1) xs))
    cases (inferInstance : Decidable (sigma < x.lo)) with
    | isTrue h => rw [dite_eq_left h, decide_eq_true h, ih]
    | isFalse h => rw [dite_eq_right h, decide_eq_false h, ih]

theorem boundaryAux_eq (tau sigma : Int) : ∀ (i : Nat) (xs : List TrackedVal),
    boundaryAux tau sigma true true i xs = pick (isBoundary true true tau sigma) (enumFrom i xs)
  | _, [] => rfl
  | i, x :: xs => by
    have ih := boundaryAux_eq tau sigma (i + 1) xs
    unfold boundaryAux
    change (match (if _ : sigma < x.lo then true else false) with
      | true => boundaryAux tau sigma true true (i + 1) xs
      | false =>
        match (if _ : x.hi < tau then true else false) with
        | true => boundaryAux tau sigma true true (i + 1) xs
        | false => i :: boundaryAux tau sigma true true (i + 1) xs) =
      (match (!decide (sigma < x.lo) && !decide (x.hi < tau)) with
      | true => i :: pick (isBoundary true true tau sigma) (enumFrom (i + 1) xs)
      | false => pick (isBoundary true true tau sigma) (enumFrom (i + 1) xs))
    cases (inferInstance : Decidable (sigma < x.lo)) with
    | isTrue h => rw [dite_eq_left h, decide_eq_true h]; exact ih
    | isFalse h =>
      rw [dite_eq_right h, decide_eq_false h]
      cases (inferInstance : Decidable (x.hi < tau)) with
      | isTrue h2 => rw [dite_eq_left h2, decide_eq_true h2]; exact ih
      | isFalse h2 => rw [dite_eq_right h2, decide_eq_false h2]; exact congrArg (i :: ·) ih

/-- Two results with the same thresholds and, up to order, the same positions in each class. -/
def SameResult (a b : TopKResult) : Prop :=
  a.tau = b.tau ∧ a.sigma = b.sigma ∧
    (∀ q : Nat → Bool, cnt q a.sureWinners = cnt q b.sureWinners) ∧
    (∀ q : Nat → Bool, cnt q a.boundary = cnt q b.boundary)

/-- Classifying the survivors, given the final thresholds. -/
theorem finalize_same {k : Nat} {Low : Int → Prop} {scores : List TrackedVal} {st : Stream}
    (h : Inv k Low (enumFrom 0 scores) st) (tau sigma : Int)
    (hLt : ∀ v, Low v → v < tau) (hLs : ∀ v, Low v → v < sigma)
    (ht : listLast 0 st.topLo = tau)
    (hs : (if _ : scores.length ≤ k then st.minLo.getD 0 - 1 else listLast 0 st.topHi) = sigma)
    (hk : k ≤ cnt (loGe tau) (enumFrom 0 scores))
    (hk2 : cnt (hiGt sigma) (enumFrom 0 scores) ≤ k) :
    SameResult (st.finalize k scores.length) (certifyTopKWithThresholds k tau sigma scores) := by
  have loF : ∀ x : Doc, Low x.2.hi → loGe tau x = false := fun x hx =>
    geB_false (int_lt_of_le_of_lt x.2.lo_le_hi (hLt _ hx))
  have hiF : ∀ x : Doc, Low x.2.hi → hiGt sigma x = false := fun x hx =>
    decide_eq_false (fun h2 => int_lt_irrefl _ (int_lt_trans h2 (hLs _ hx)))
  have winF : ∀ x : Doc, Low x.2.hi → isWin true sigma x = false := fun x hx =>
    decide_eq_false (fun h2 => int_lt_irrefl _
      (int_lt_trans (int_lt_of_lt_of_le h2 x.2.lo_le_hi) (hLs _ hx)))
  have bndF : ∀ x : Doc, Low x.2.hi → isBoundary true true tau sigma x = false := fun x hx => by
    change (!isWin true sigma x && !decide (x.2.hi < tau)) = false
    rw [winF x hx, decide_eq_true (hLt _ hx)]
    rfl
  have ut : decide (k ≤ cnt (loGe tau) st.survivors) = true :=
    decide_eq_true (by rw [h.surv _ loF]; exact hk)
  have us : decide (cnt (hiGt sigma) st.survivors ≤ k) = true :=
    decide_eq_true (by rw [h.surv _ hiF]; exact hk2)
  have fin : st.finalize k scores.length =
      ⟨pick (isWin true sigma) st.survivors, pick (isBoundary true true tau sigma) st.survivors,
        tau, sigma⟩ := by
    unfold Stream.finalize
    rw [ht, hs]
    change TopKResult.mk
      (pick (isWin (decide (cnt (hiGt sigma) st.survivors ≤ k)) sigma) st.survivors)
      (pick (isBoundary (decide (k ≤ cnt (loGe tau) st.survivors))
        (decide (cnt (hiGt sigma) st.survivors ≤ k)) tau sigma) st.survivors) tau sigma = _
    rw [ut, us]
  have cert : certifyTopKWithThresholds k tau sigma scores =
      ⟨pick (isWin true sigma) (enumFrom 0 scores),
        pick (isBoundary true true tau sigma) (enumFrom 0 scores), tau, sigma⟩ := by
    unfold certifyTopKWithThresholds
    have c1 : k ≤ countLoGe tau scores := by rw [countLoGe_eq tau 0]; exact hk
    have c2 : countHiGt sigma scores ≤ k := by rw [countHiGt_eq sigma 0]; exact hk2
    rw [dite_eq_left c1, dite_eq_left c2]
    change TopKResult.mk (winnersAux sigma 0 scores) (boundaryAux tau sigma true true 0 scores)
      tau sigma = _
    rw [winnersAux_eq, boundaryAux_eq]
  rw [fin, cert]
  refine ⟨rfl, rfl, fun q => ?_, fun q => ?_⟩
  · change cnt q (pick _ _) = cnt q (pick _ _)
    rw [cnt_pick, cnt_pick]
    exact h.surv _ (fun x hx => by rw [winF x hx]; rfl)
  · change cnt q (pick _ _) = cnt q (pick _ _)
    rw [cnt_pick, cnt_pick]
    exact h.surv _ (fun x hx => by rw [bndF x hx]; rfl)

theorem int_lt_add_one (a : Int) : a < a + 1 := int_le_refl (a + 1)

/-- Whatever the split into pieces, the scan and merge order, and the staleness of the shared
    cutoffs, a scan of all documents finalizes to the thresholds and, up to order, the sure
    winners and boundary of `certifyTopK`. The engine caps `k` at the number of documents. -/
theorem streaming_eq_certify (k : Nat) (hk : 0 < k) (scores : List TrackedVal)
    (hn : k ≤ scores.length) (st : Stream)
    (h : Reach k (enumFrom 0 scores) (enumFrom 0 scores) st) :
    SameResult (st.finalize k scores.length) (certifyTopK k scores) := by
  cases k with
  | zero => exact absurd hk (Nat.lt_irrefl 0)
  | succ k' =>
    cases scores with
    | nil => exact absurd (Nat.lt_of_lt_of_le hk hn) (Nat.lt_irrefl 0)
    | cons s ss =>
      let k := k' + 1
      let scores := s :: ss
      change Reach k (enumFrom 0 scores) (enumFrom 0 scores) st at h
      have hself : Dom (enumFrom 0 scores) (enumFrom 0 scores) := fun _ => Nat.le_refl _
      have kt : IsKth k (fun t => cnt (loGe t) (enumFrom 0 scores))
          (listLast 0 (topDescAux k [] (scores.map TrackedVal.lo))) := by
        have h1 := topDesc_isKth hk (scores.map TrackedVal.lo) (by rw [map_length]; exact hn)
        exact ⟨Nat.le_trans h1.1 (Nat.le_of_eq (cnt_los _ 0 scores)),
          fun u hu => Nat.lt_of_le_of_lt (Nat.le_of_eq (cnt_los u 0 scores).symm) (h1.2 u hu)⟩
      change SameResult (st.finalize k scores.length) (certifyTopKWithThresholds k
        (listLast 0 (topDescAux k [] (scores.map TrackedVal.lo)))
        (if _ : scores.length ≤ k then minInt (scores.map TrackedVal.lo) - 1
          else listLast 0 (topDescAux (k + 1) [] (scores.map TrackedVal.hi))) scores)
      cases (inferInstance : Decidable (scores.length ≤ k)) with
      | isTrue hle =>
        have hl : LowOk k (enumFrom 0 scores) (fun _ => False) :=
          ⟨fun _ _ _ hf => hf, fun _ _ _ _ h2 _ _ => absurd
            (Nat.le_trans h2 (Nat.le_trans (cnt_le_length _ _) (by rw [enumFrom_length]; exact hle)))
            (Nat.not_succ_le_self k)⟩
        have inv := reach_inv hl h hself
        have hmin := isMinLo_eq_minInt scores (Nat.lt_of_lt_of_le hk hn) st.minLo
          (inv.minLo fun _ hf => hf)
        rw [dite_eq_left hle]
        refine finalize_same inv _ _ (fun _ hf => hf.elim) (fun _ hf => hf.elim) ?_ ?_ kt.1 ?_
        · exact listLast_eq_kth hk inv.loDesc inv.loLen kt inv.loLe
            (by rw [inv.loEq _ (fun hf => hf)]; exact capMin_of_le kt.1)
        · rw [dite_eq_left hle, hmin]
        · exact Nat.le_trans (cnt_le_length _ _) (by rw [enumFrom_length]; exact hle)
      | isFalse hle =>
        have hlt : k + 1 ≤ scores.length := Nat.lt_of_not_le hle
        have ks : IsKth (k + 1) (fun t => cnt (hiGe t) (enumFrom 0 scores))
            (listLast 0 (topDescAux (k + 1) [] (scores.map TrackedVal.hi))) := by
          have h1 := topDesc_isKth (Nat.succ_pos k) (scores.map TrackedVal.hi)
            (by rw [map_length]; exact hlt)
          exact ⟨Nat.le_trans h1.1 (Nat.le_of_eq (cnt_his _ 0 scores)),
            fun u hu => Nat.lt_of_le_of_lt (Nat.le_of_eq (cnt_his u 0 scores).symm) (h1.2 u hu)⟩
        rw [dite_eq_right hle]
        generalize listLast 0 (topDescAux k [] (scores.map TrackedVal.lo)) = tau at kt ⊢
        generalize listLast 0 (topDescAux (k + 1) [] (scores.map TrackedVal.hi)) = sigma at ks ⊢
        have atMost : ∀ {c : Nat} {f : Int → Nat} {t u : Int}, IsKth c f t → c ≤ f u → u ≤ t :=
          fun {_ _ t u} hkth hf => by
            cases int_lt_or_ge t u with
            | inl h2 => exact absurd hf (Nat.not_le_of_gt (hkth.2 u h2))
            | inr h2 => exact h2
        have hl : LowOk k (enumFrom 0 scores) (fun v => v < tau ∧ v < sigma) :=
          ⟨fun _ _ huv hv => ⟨int_lt_of_le_of_lt huv hv.1, int_lt_of_le_of_lt huv hv.2⟩,
            fun _ _ _ h1 h2 hv1 hv2 =>
              ⟨int_lt_of_lt_of_le hv1 (atMost kt h1), int_lt_of_lt_of_le hv2 (atMost ks h2)⟩⟩
        have inv := reach_inv hl h hself
        refine finalize_same inv tau sigma (fun _ hv => hv.1) (fun _ hv => hv.2) ?_ ?_ kt.1 ?_
        · exact listLast_eq_kth hk inv.loDesc inv.loLen kt inv.loLe
            (by rw [inv.loEq _ (fun hv => int_lt_irrefl _ hv.1)]; exact capMin_of_le kt.1)
        · rw [dite_eq_right hle]
          exact listLast_eq_kth (Nat.succ_pos k) inv.hiDesc inv.hiLen ks inv.hiLe
            (by rw [inv.hiEq _ (fun hv => int_lt_irrefl _ hv.2)]; exact capMin_of_le ks.1)
        · exact Nat.le_of_lt_succ (Nat.lt_of_le_of_lt
            (cnt_mono (fun x hx => geB_true (of_decide_eq_true hx : sigma < x.2.hi)) _)
            (ks.2 (sigma + 1) (int_lt_add_one sigma)))

/-! ## The lazy skip of the Dot, L2 and hybrid maps -/

/-- Skipping a document in the scan loop is pushing it: a checked step that skips leaves the
    accumulator as `push` would. -/
theorem lazy_skip_is_push (m : MetricKind) (s : Nat) (v : Int) (e : Nat) (k i : Nat)
    (st : Stream) (step : MetricStep) (h : StepOk m s v e st.cut step)
    (hs : step.skip = true) : st.push k (i, ⟨step.cq, step.rq2⟩) = st := by
  cases hc : st.cut with
  | none =>
    rw [hc] at h
    have h2 : step.skip = false := h.2.2
    rw [hs] at h2
    exact Bool.noConfusion h2
  | some c =>
    rw [hc] at h
    have hb : below (TrackedVal.hi ⟨step.cq, step.rq2⟩) st.cut = true := by
      rw [hc]
      exact decide_eq_true (lazy_skip_implies_push_drop m s v e c step h hs)
    unfold Stream.push
    rw [hb]

/-- Every document of a dropped tile whose upper end `v + e` is at most the tested dot `d` would
    have left the accumulator unchanged. -/
theorem block_drop_is_push {b : BlockKind} {s lo hi mn : Nat} {d : Int} {docs : List (Nat × Nat)}
    (st : Stream) (h : BlockOk b s lo hi mn d st.cut docs true) {doc : Nat × Nat}
    (hd : Mem doc docs) {v : Int} {e : Nat} (hx : v + Int.ofNat e ≤ d) (k i : Nat) {cq : Int}
    {rq2 : Nat} (hc : FloorCert (2 ^ s) ((b.doc doc.1 doc.2).key v) cq)
    (hr : RadiusCert (2 ^ s) ((b.doc doc.1 doc.2).radius e) rq2) :
    st.push k (i, ⟨cq, rq2⟩) = st := by
  refine lazy_skip_is_push (b.doc doc.1 doc.2) s v e k i st ⟨cq, rq2, true⟩ ⟨hc, hr, ?_⟩ rfl
  cases hcut : st.cut with
  | none => rw [hcut] at h; exact h.2
  | some c => rw [hcut] at h; exact (blockOk_skips h hd hx).symm

/-- Every document of a dropped hybrid tile whose upper end `v + e` is at most the tested dot `d`
    would have left the accumulator unchanged. -/
theorem hybrid_block_drop_is_push {W C s sMax : Nat} {d : Int} {scores : List Nat}
    (st : Stream) (h : HybridBlockOk W C s sMax d st.cut scores true) {S : Nat}
    (hS : Mem S scores) {v : Int} {e : Nat} (hx : v + Int.ofNat e ≤ d) (k i : Nat) {cq : Int}
    {rq2 : Nat} (hc : FloorCert (2 ^ s) ((MetricKind.hybrid W C S).key v) cq)
    (hr : RadiusCert (2 ^ s) ((MetricKind.hybrid W C S).radius e) rq2) :
    st.push k (i, ⟨cq, rq2⟩) = st := by
  refine lazy_skip_is_push (.hybrid W C S) s v e k i st ⟨cq, rq2, true⟩ ⟨hc, hr, ?_⟩ rfl
  cases hcut : st.cut with
  | none => rw [hcut] at h; exact h.2
  | some c => rw [hcut] at h; exact (hybridBlockOk_skips h hS hx).symm

/-- Cosine (identity map): when `v < c - eMax`, `v + eMax < c`. -/
theorem cosine_lazy_v_thresh_sound (v c : Int) (eMax : Nat)
    (h : v < c - Int.ofNat eMax) : v + Int.ofNat eMax < c := by
  have h1 := int_add_lt_add_right h (Int.ofNat eMax)
  rw [int_sub_add_cancel] at h1
  exact h1

/-- Cosine (identity map): skipping a document whose per-document error satisfies `e ≤ eMax`
    and `v + eMax < cut` leaves the streaming accumulator identical to `push`, so the certificate
    (`sure_winners`, `boundary`, `tau`, `sigma`, `pruned_count`) is unchanged. -/
theorem cosine_lazy_skip_is_push (v : Int) (e eMax k i : Nat) (st : Stream)
    (he : e ≤ eMax) (hc : below (v + Int.ofNat eMax) st.cut = true) :
    st.push k (i, ⟨v, e⟩) = st := by
  cases hcut : st.cut with
  | none =>
    rw [hcut] at hc
    exact Bool.noConfusion hc
  | some c =>
    rw [hcut] at hc
    have hlt : v + Int.ofNat eMax < c := of_decide_eq_true hc
    have hle : v + Int.ofNat e ≤ v + Int.ofNat eMax :=
      int_add_le_add_left (int_ofNat_le_ofNat he) v
    have hb : below (TrackedVal.hi ⟨v, e⟩) st.cut = true := by
      rw [hcut]
      exact decide_eq_true (int_lt_of_le_of_lt hle hlt)
    unfold Stream.push
    rw [hb]

/-! ## Tiles tested against an earlier cutoff

A batch scan tests all tiles of a window against the cutoff at the window's start, then pushes the
tiles it keeps. -/

theorem optMax_ge {a b : Option Int} {c : Int} (h : a = some c) :
    ∃ c', optMax a b = some c' ∧ c ≤ c' := by
  rw [h]
  cases b with
  | none => exact ⟨c, rfl, int_le_refl c⟩
  | some y =>
    change ∃ c', some (intMax c y) = some c' ∧ c ≤ c'
    unfold intMax
    cases (inferInstance : Decidable (c < y)) with
    | isTrue hy => rw [dite_eq_left hy]; exact ⟨y, rfl, int_le_of_lt hy⟩
    | isFalse hy => rw [dite_eq_right hy]; exact ⟨c, rfl, int_le_refl c⟩

/-- `push` never lowers the cutoff. -/
theorem push_cut_ge {k : Nat} {st : Stream} {x : Doc} {c : Int} (h : st.cut = some c) :
    ∃ c', (st.push k x).cut = some c' ∧ c ≤ c' := by
  unfold Stream.push
  cases below x.2.hi st.cut with
  | true => exact ⟨c, h, int_le_refl c⟩
  | false =>
    change ∃ c', raiseCut k (insertTopDesc k x.2.lo st.topLo)
      (insertTopDesc (k + 1) x.2.hi st.topHi) st.cut = some c' ∧ c ≤ c'
    unfold raiseCut
    cases (inferInstance : Decidable ((insertTopDesc k x.2.lo st.topLo).length = k ∧
      (insertTopDesc (k + 1) x.2.hi st.topHi).length = k + 1)) with
    | isTrue hf => rw [dite_eq_left hf]; exact optMax_ge h
    | isFalse hf => rw [dite_eq_right hf]; exact ⟨c, h, int_le_refl c⟩

/-- Cosine: every document of a tile whose largest centre `m` had `m + eMax` below an earlier
    cutoff `c` leaves the accumulator unchanged. With `m = v` and `eMax = e` it is the test of one
    document. -/
theorem cosine_tile_drop_is_push {v m c c' : Int} {e eMax : Nat} (k i : Nat) (st : Stream)
    (hv : v ≤ m) (he : e ≤ eMax) (h : m + Int.ofNat eMax < c) (hcut : st.cut = some c')
    (hcc : c ≤ c') : st.push k (i, ⟨v, e⟩) = st := by
  refine cosine_lazy_skip_is_push v e eMax k i st he ?_
  rw [hcut]
  exact decide_eq_true (int_lt_of_lt_of_le
    (int_lt_of_le_of_lt (int_add_le_add_right hv (Int.ofNat eMax)) h) hcc)

/-- [`block_drop_is_push`] for a tile dropped at an earlier cutoff `c`. -/
theorem block_drop_is_push_later {b : BlockKind} {s lo hi mn : Nat} {d c c' : Int}
    {docs : List (Nat × Nat)} (st : Stream) (h : BlockOk b s lo hi mn d (some c) docs true)
    (hcut : st.cut = some c') (hcc : c ≤ c') {doc : Nat × Nat} (hd : Mem doc docs) {v : Int}
    {e : Nat} (hx : v + Int.ofNat e ≤ d) (k i : Nat) {cq : Int} {rq2 : Nat}
    (hc : FloorCert (2 ^ s) ((b.doc doc.1 doc.2).key v) cq)
    (hr : RadiusCert (2 ^ s) ((b.doc doc.1 doc.2).radius e) rq2) :
    st.push k (i, ⟨cq, rq2⟩) = st :=
  block_drop_is_push st (by rw [hcut]; exact blockOk_later hcc h) hd hx k i hc hr

/-- [`hybrid_block_drop_is_push`] for a tile dropped at an earlier cutoff `c`. -/
theorem hybrid_block_drop_is_push_later {W C s sMax : Nat} {d c c' : Int}
    {scores : List Nat} (st : Stream) (h : HybridBlockOk W C s sMax d (some c) scores true)
    (hcut : st.cut = some c') (hcc : c ≤ c') {S : Nat} (hS : Mem S scores) {v : Int}
    {e : Nat} (hx : v + Int.ofNat e ≤ d) (k i : Nat) {cq : Int} {rq2 : Nat}
    (hc : FloorCert (2 ^ s) ((MetricKind.hybrid W C S).key v) cq)
    (hr : RadiusCert (2 ^ s) ((MetricKind.hybrid W C S).radius e) rq2) :
    st.push k (i, ⟨cq, rq2⟩) = st :=
  hybrid_block_drop_is_push st (by rw [hcut]; exact hybridBlockOk_later hcc h) hS hx k i hc hr

/-- `StreamingTopK::cosine_lazy_v_thresh`: the engine skips a document with `v` below it. `-2^63`,
    below which there is no `i64`, stands for "never", as when there is no cutoff yet. -/
def lazyVThresh (cut : Option Int) (eMax : Nat) : Int :=
  match cut with
  | none => -9223372036854775808
  | some c =>
    if _ : c - Int.ofNat eMax ≤ -9223372036854775808 then -9223372036854775808
    else c - Int.ofNat eMax

/-- Skipping an `i64` centre below the threshold is a `push`. -/
theorem lazyVThresh_skip_is_push (v : Int) (e eMax k i : Nat) (st : Stream) (he : e ≤ eMax)
    (hv : -9223372036854775808 ≤ v) (h : v < lazyVThresh st.cut eMax) :
    st.push k (i, ⟨v, e⟩) = st := by
  refine cosine_lazy_skip_is_push v e eMax k i st he ?_
  cases hcut : st.cut with
  | none =>
    rw [hcut] at h
    exact absurd (int_lt_of_le_of_lt hv h) (int_lt_irrefl _)
  | some c =>
    rw [hcut] at h
    unfold lazyVThresh at h
    if hc : c - Int.ofNat eMax ≤ -9223372036854775808 then
      have h : v < (if _ : c - Int.ofNat eMax ≤ -9223372036854775808 then
        -9223372036854775808 else c - Int.ofNat eMax) := h
      rw [dite_eq_left hc] at h
      exact absurd (int_lt_of_le_of_lt hv h) (int_lt_irrefl _)
    else
      have h : v < (if _ : c - Int.ofNat eMax ≤ -9223372036854775808 then
        -9223372036854775808 else c - Int.ofNat eMax) := h
      rw [dite_eq_right hc] at h
      exact decide_eq_true (cosine_lazy_v_thresh_sound v c eMax h)

/-- Per-document `e_max` pre-skip (`IntMap::push_ids`): if `e ≤ eMax` and the skip test passes
    at `eMax`, pushing the document leaves the accumulator unchanged. -/
theorem lazy_skip_emax_is_push (m : MetricKind) (s : Nat) (v : Int) {e eMax : Nat} (k i : Nat)
    (st : Stream) {cq : Int} {rq2 : Nat} (he : e ≤ eMax)
    (hc : FloorCert (2 ^ s) (m.key v) cq) (hr : RadiusCert (2 ^ s) (m.radius e) rq2)
    (hskip : skipSpec (2 ^ s) (m.key (v + Int.ofNat eMax)) st.cut = true) :
    st.push k (i, ⟨cq, rq2⟩) = st := by
  cases hcut : st.cut with
  | none =>
    rw [hcut] at hskip
    exact Bool.noConfusion hskip
  | some c =>
    rw [hcut] at hskip
    exact lazy_skip_is_push m s v e k i st ⟨cq, rq2, true⟩
      ⟨hc, hr, by rw [hcut]; exact (skipSpec_of_le_err m (2 ^ s) v c he hskip).symm⟩ rfl

/-! ## Segmented scans over `TrackedVal` intervals

Splitting `enumFrom 0 scores` into segments (Main + Delta parts, or any masked partition) and
scanning/merging those segments in forward or reverse order reaches `Stream` states that
finalize to `certifyTopK k scores`. -/

theorem part_nil_right {α : Type} : ∀ xs : List α, Part xs [] xs
  | [] => Part.nil
  | _ :: xs => Part.left (part_nil_right xs)

theorem part_nil_left {α : Type} : ∀ ys : List α, Part [] ys ys
  | [] => Part.nil
  | _ :: ys => Part.right (part_nil_left ys)

theorem part_append {α : Type} : ∀ (xs ys : List α), Part xs ys (xs ++ ys)
  | [], ys => part_nil_left ys
  | _ :: xs, ys => Part.left (part_append xs ys)

theorem part_symm {α : Type} {xs ys zs : List α} (h : Part xs ys zs) : Part ys xs zs := by
  induction h with
  | nil => exact Part.nil
  | left _ ih => exact Part.right ih
  | right _ ih => exact Part.left ih

/-- Push every document of `seg` into `st` in order. -/
def pushList (k : Nat) (st : Stream) : List Doc → Stream
  | [] => st
  | x :: xs => pushList k (st.push k x) xs

/-- Scan one segment into a fresh accumulator. -/
def scanSegment (k : Nat) (seg : List Doc) : Stream := pushList k Stream.init seg

/-- Concatenate a list of document segments. -/
def concatDocs : List (List Doc) → List Doc
  | [] => []
  | s :: ss => s ++ concatDocs ss

/-- Scan each segment and merge left-to-right. -/
def scanSegmented (k : Nat) : List (List Doc) → Stream
  | [] => Stream.init
  | s :: ss => Stream.merge k (scanSegment k s) (scanSegmented k ss)

/-- Scan each segment and merge in reversed order (last segment merged first). -/
def scanSegmentedRev (k : Nat) : List (List Doc) → Stream
  | [] => Stream.init
  | s :: ss => Stream.merge k (scanSegmentedRev k ss) (scanSegment k s)

theorem part_snoc {α : Type} (x : α) : ∀ xs : List α, Part [x] xs (xs ++ [x])
  | [] => Part.left Part.nil
  | _ :: xs => Part.right (part_snoc x xs)

private theorem list_append_nil' {α : Type} : ∀ xs : List α, xs ++ [] = xs
  | [] => rfl
  | x :: xs => congrArg (x :: ·) (list_append_nil' xs)

private theorem list_append_assoc' {α : Type} :
    ∀ (a b c : List α), (a ++ b) ++ c = a ++ (b ++ c)
  | [], _, _ => rfl
  | x :: xs, b, c => congrArg (x :: ·) (list_append_assoc' xs b c)

theorem reach_pushList (k : Nat) (all : List Doc) :
    ∀ (seg docs : List Doc) (st : Stream),
      Reach k all docs st → Reach k all (docs ++ seg) (pushList k st seg)
  | [], docs, st, h => by rw [list_append_nil']; exact h
  | x :: xs, docs, st, h => by
    have h1 : Reach k all (docs ++ [x]) (st.push k x) :=
      Reach.push h (part_snoc x docs)
    have h2 : Reach k all ((docs ++ [x]) ++ xs) (pushList k (st.push k x) xs) :=
      reach_pushList k all xs (docs ++ [x]) (st.push k x) h1
    rw [list_append_assoc'] at h2
    exact h2

theorem reach_scanSegment (k : Nat) (all seg : List Doc) :
    Reach k all seg (scanSegment k seg) :=
  reach_pushList k all seg [] Stream.init Reach.init

theorem reach_scanSegmented (k : Nat) (all : List Doc) :
    ∀ segs : List (List Doc), Reach k all (concatDocs segs) (scanSegmented k segs)
  | [] => Reach.init
  | s :: ss =>
    Reach.merge (reach_scanSegment k all s) (reach_scanSegmented k all ss)
      (part_append s (concatDocs ss))

theorem reach_scanSegmentedRev (k : Nat) (all : List Doc) :
    ∀ segs : List (List Doc), Reach k all (concatDocs segs) (scanSegmentedRev k segs)
  | [] => Reach.init
  | s :: ss =>
    Reach.merge (reach_scanSegmentedRev k all ss) (reach_scanSegment k all s)
      (part_symm (part_append s (concatDocs ss)))

/-- Scanning `TrackedVal` intervals split across segments (Main + Delta parts) and merging
    left-to-right finalizes to `certifyTopK k scores`. -/
theorem segmented_streaming_eq_certify (k : Nat) (hk : 0 < k) (scores : List TrackedVal)
    (hn : k ≤ scores.length) (segs : List (List Doc))
    (hsegs : concatDocs segs = enumFrom 0 scores) :
    SameResult ((scanSegmented k segs).finalize k scores.length) (certifyTopK k scores) :=
  streaming_eq_certify k hk scores hn (scanSegmented k segs)
    (hsegs ▸ reach_scanSegmented k (enumFrom 0 scores) segs)

/-- Scanning `TrackedVal` intervals split across segments and merging right-to-left (reverse
    segment order) also finalizes to `certifyTopK k scores`. -/
theorem segmented_streaming_rev_eq_certify (k : Nat) (hk : 0 < k) (scores : List TrackedVal)
    (hn : k ≤ scores.length) (segs : List (List Doc))
    (hsegs : concatDocs segs = enumFrom 0 scores) :
    SameResult ((scanSegmentedRev k segs).finalize k scores.length) (certifyTopK k scores) :=
  streaming_eq_certify k hk scores hn (scanSegmentedRev k segs)
    (hsegs ▸ reach_scanSegmentedRev k (enumFrom 0 scores) segs)

end Ultrafine
