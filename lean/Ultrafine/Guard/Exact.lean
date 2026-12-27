import Ultrafine.Guard.Sorted
import Ultrafine.Guard.Streaming

/-!
# The certificate and the exact rescoring return the brute-force top `k`

`Guard/TopK` and `Guard/Streaming` say what the interval scan may claim about each document. This
file composes those claims with the last pass (`finish_segments`, `rust/src/engine/finish.rs`):
the sure winners and the boundary are read exactly, the boundary is sorted, its first
`k - |sure winners|` documents join the sure winners, and the union is sorted. The result is the
first `k` documents of the full exact order, as a list.

* `take_drop_pruned`: leaving out documents that have `k` keys strictly above them does not change
  the first `k`.
* `finish_eq`: the cut that takes all sure winners unseen is the cut of the sorted union.
* `certify_partition`: every position is in exactly one class, once.
* `Certifies`: what a certificate gives on documents. `certifies_exact` and `certifies_floored`
  derive it for cosine and for the Dot, L2 and hybrid maps, `Certifies.trans` composes the scan
  with the optional refinement over its survivors, and `Certifies.finish_eq` turns it into the
  first `k` of the exact order.
* `Certifies.ties_eq`: the documents that `TiePolicy::IncludeAll` appends are the rest of the
  `k`-th document's tie class.

An order on documents is a strict total order when tie ranks are distinct. Lists sorted by it are
equal when they have the same members, so the proofs compare members and ranks.
-/

namespace Ultrafine

/-! ## The exact order -/

/-- A document of the exact ranking: its rank in the tie order and its exact key. -/
abbrev Keyed := Nat × Int

/-- `a` sorts before `b`: larger key, then smaller tie rank. -/
def beats (a b : Keyed) : Bool :=
  if _ : b.2 < a.2 then true else if _ : a.2 < b.2 then false else decide (a.1 < b.1)

theorem int_le_of_not_lt {a b : Int} (h : ¬ a < b) : b ≤ a := by
  cases int_lt_or_ge a b with
  | inl h2 => exact absurd h2 h
  | inr h2 => exact h2

theorem beats_iff (a b : Keyed) :
    beats a b = true ↔ (b.2 < a.2 ∨ (a.2 = b.2 ∧ a.1 < b.1)) := by
  unfold beats
  cases (inferInstance : Decidable (b.2 < a.2)) with
  | isTrue h => rw [dite_eq_left h]; exact ⟨fun _ => Or.inl h, fun _ => rfl⟩
  | isFalse h =>
    rw [dite_eq_right h]
    cases (inferInstance : Decidable (a.2 < b.2)) with
    | isTrue h2 =>
      rw [dite_eq_left h2]
      refine ⟨fun h3 => Bool.noConfusion h3, fun h3 => ?_⟩
      cases h3 with
      | inl h4 => exact absurd h4 h
      | inr h4 => rw [h4.1] at h2; exact absurd h2 (int_lt_irrefl _)
    | isFalse h2 =>
      rw [dite_eq_right h2]
      have e : a.2 = b.2 := int_le_antisymm (int_le_of_not_lt h) (int_le_of_not_lt h2)
      refine ⟨fun h3 => Or.inr ⟨e, of_decide_eq_true h3⟩, fun h3 => ?_⟩
      cases h3 with
      | inl h4 => exact absurd h4 h
      | inr h4 => exact decide_eq_true h4.2

theorem beats_of_key {a b : Keyed} (h : b.2 < a.2) : beats a b = true :=
  (beats_iff a b).mpr (Or.inl h)

theorem beats_key_le {a b : Keyed} (h : beats a b = true) : b.2 ≤ a.2 := by
  cases (beats_iff a b).mp h with
  | inl h2 => exact int_le_of_lt h2
  | inr h2 => rw [h2.1]; exact int_le_refl _

theorem beats_irrefl (a : Keyed) : beats a a = false := by
  cases h : beats a a with
  | false => rfl
  | true =>
    cases (beats_iff a a).mp h with
    | inl h2 => exact absurd h2 (int_lt_irrefl _)
    | inr h2 => exact absurd h2.2 (Nat.lt_irrefl _)

theorem beats_trans {a b c : Keyed} (h1 : beats a b = true) (h2 : beats b c = true) :
    beats a c = true := by
  cases (beats_iff a b).mp h1 with
  | inl h3 => exact beats_of_key (int_lt_of_le_of_lt (beats_key_le h2) h3)
  | inr h3 =>
    cases (beats_iff b c).mp h2 with
    | inl h4 => exact beats_of_key (by rw [h3.1]; exact h4)
    | inr h4 => exact (beats_iff a c).mpr (Or.inr ⟨h3.1.trans h4.1, Nat.lt_trans h3.2 h4.2⟩)

theorem beats_asymm {a b : Keyed} (h : beats a b = true) : beats b a = false := by
  cases h2 : beats b a with
  | false => rfl
  | true => exact Bool.noConfusion ((beats_irrefl a).symm.trans (beats_trans h h2))

theorem beats_total {a b : Keyed} (h : a.1 ≠ b.1) (h2 : beats a b = false) :
    beats b a = true := by
  cases int_lt_or_ge a.2 b.2 with
  | inl h3 => exact beats_of_key h3
  | inr h3 =>
    cases int_lt_or_ge b.2 a.2 with
    | inl h4 => exact Bool.noConfusion (h2.symm.trans (beats_of_key h4))
    | inr h4 =>
      have e := int_le_antisymm h4 h3
      cases Nat.lt_or_ge a.1 b.1 with
      | inl h5 => exact Bool.noConfusion (h2.symm.trans ((beats_iff a b).mpr (Or.inr ⟨e, h5⟩)))
      | inr h5 =>
        cases Nat.lt_or_ge b.1 a.1 with
        | inl h6 => exact (beats_iff b a).mpr (Or.inr ⟨e.symm, h6⟩)
        | inr h6 => exact absurd (nat_le_antisymm h6 h5) h

/-! ## Membership and counts -/

theorem mem_append_left {α : Type} {a : α} {xs : List α} (ys : List α) (h : Mem a xs) :
    Mem a (xs ++ ys) := by
  induction h with
  | head => exact Mem.head
  | tail _ ih => exact Mem.tail ih

theorem mem_append_right {α : Type} {a : α} : ∀ (xs : List α) {ys : List α}, Mem a ys →
    Mem a (xs ++ ys)
  | [], _, h => h
  | _ :: xs, _, h => Mem.tail (mem_append_right xs h)

theorem mem_append_elim {α : Type} {a : α} : ∀ (xs : List α) {ys : List α}, Mem a (xs ++ ys) →
    Mem a xs ∨ Mem a ys
  | [], _, h => Or.inr h
  | x :: xs, ys, h => by
    cases mem_cons_elim (show Mem a (x :: (xs ++ ys)) from h) with
    | inl e => exact Or.inl (e ▸ Mem.head)
    | inr h2 =>
      cases mem_append_elim xs h2 with
      | inl h3 => exact Or.inl (Mem.tail h3)
      | inr h3 => exact Or.inr h3

theorem cnt_pos_of_mem {α : Type} {p : α → Bool} {d : α} {l : List α} (h : Mem d l)
    (hp : p d = true) : 0 < cnt p l := by
  induction h with
  | @head xs =>
    change 0 < (p d).toNat + cnt p xs
    rw [hp]
    exact Nat.lt_of_lt_of_le (Nat.lt_succ_self 0) (Nat.le_add_right 1 _)
  | @tail x xs _ ih =>
    change 0 < (p x).toNat + cnt p xs
    exact Nat.lt_of_lt_of_le ih (Nat.le_add_left _ _)

theorem mem_of_cnt_pos {α : Type} {p : α → Bool} : ∀ {l : List α}, 0 < cnt p l →
    ∃ d, Mem d l ∧ p d = true
  | [], h => absurd h (Nat.lt_irrefl 0)
  | x :: xs, h => by
    cases hx : p x with
    | true => exact ⟨x, Mem.head, hx⟩
    | false =>
      have h2 : 0 < (p x).toNat + cnt p xs := h
      rw [hx] at h2
      have h3 : 0 < cnt p xs := Nat.lt_of_lt_of_le h2 (Nat.le_of_eq (Nat.zero_add _))
      match mem_of_cnt_pos h3 with
      | ⟨d, hd, hpd⟩ => exact ⟨d, Mem.tail hd, hpd⟩

theorem cnt_eq_zero {α : Type} {p : α → Bool} : ∀ {l : List α},
    (∀ y, Mem y l → p y = false) → cnt p l = 0
  | [], _ => rfl
  | x :: xs, h => by
    change (p x).toNat + cnt p xs = 0
    rw [h x Mem.head, cnt_eq_zero (fun y hy => h y (Mem.tail hy))]
    rfl

theorem cnt_eq_length {α : Type} {p : α → Bool} : ∀ {l : List α},
    (∀ y, Mem y l → p y = true) → cnt p l = l.length
  | [], _ => rfl
  | x :: xs, h => by
    change (p x).toNat + cnt p xs = xs.length + 1
    rw [h x Mem.head, cnt_eq_length (fun y hy => h y (Mem.tail hy))]
    exact Nat.add_comm 1 _

/-- A member with `q` but not `p` makes the count of the weaker `q` strictly larger. -/
theorem cnt_succ_le {α : Type} {p q : α → Bool} (h : ∀ x, p x = true → q x = true) {d : α}
    {l : List α} (hd : Mem d l) (hp : p d = false) (hq : q d = true) :
    cnt p l + 1 ≤ cnt q l := by
  induction hd with
  | @head xs =>
    change (p d).toNat + cnt p xs + 1 ≤ (q d).toNat + cnt q xs
    rw [hp, hq, Nat.add_comm _ 1]
    exact Nat.add_le_add_left (Nat.le_trans (Nat.le_of_eq (Nat.zero_add _)) (cnt_mono h xs)) 1
  | @tail x xs _ ih =>
    change (p x).toNat + cnt p xs + 1 ≤ (q x).toNat + cnt q xs
    rw [Nat.add_assoc]
    exact Nat.add_le_add (bool_toNat_mono (h x)) ih

/-- Same document, as a test. -/
def sameK (a b : Keyed) : Bool := !beats a b && !beats b a

theorem sameK_self (a : Keyed) : sameK a a = true := by
  unfold sameK
  rw [beats_irrefl]
  rfl

theorem sameK_eq {a b : Keyed} (h : sameK a b = true) : a = b := by
  unfold sameK at h
  cases h1 : beats a b with
  | true => rw [h1] at h; exact Bool.noConfusion h
  | false =>
    cases h2 : beats b a with
    | true => rw [h1, h2] at h; exact Bool.noConfusion h
    | false =>
      cases Nat.decEq a.1 b.1 with
      | isFalse hne => exact Bool.noConfusion (h2.symm.trans (beats_total hne h1))
      | isTrue e1 =>
        have k1 : ¬ b.2 < a.2 := fun hk => Bool.noConfusion (h1.symm.trans (beats_of_key hk))
        have k2 : ¬ a.2 < b.2 := fun hk => Bool.noConfusion (h2.symm.trans (beats_of_key hk))
        have e2 := int_le_antisymm (int_le_of_not_lt k1) (int_le_of_not_lt k2)
        match a, b, e1, e2 with
        | (_, _), (_, _), rfl, rfl => rfl

/-- Counts bound membership. -/
theorem mem_of_cnt_le {l m : List Keyed} (h : ∀ q : Keyed → Bool, cnt q l ≤ cnt q m) {d : Keyed}
    (hd : Mem d l) : Mem d m :=
  match mem_of_cnt_pos (Nat.lt_of_lt_of_le (cnt_pos_of_mem hd (sameK_self d)) (h (sameK d))) with
  | ⟨_, hx, he⟩ => sameK_eq he ▸ hx

theorem mem_iff_of_cnt_eq {l m : List Keyed} (h : ∀ q : Keyed → Bool, cnt q l = cnt q m)
    (d : Keyed) : Mem d l ↔ Mem d m :=
  ⟨mem_of_cnt_le (fun q => Nat.le_of_eq (h q)), mem_of_cnt_le (fun q => Nat.le_of_eq (h q).symm)⟩

/-! ## Sorting -/

/-- Strictly sorted by `beats`. -/
abbrev SortedK : List Keyed → Prop := SortedBy (fun a b => beats a b = true)

def insertK (d : Keyed) : List Keyed → List Keyed
  | [] => [d]
  | x :: xs =>
    match beats d x with
    | true => d :: x :: xs
    | false => x :: insertK d xs

/-- Insertion sort by `beats`. With distinct tie ranks every correct sort returns this list. -/
def sortK : List Keyed → List Keyed
  | [] => []
  | d :: ds => insertK d (sortK ds)

theorem cnt_insertK (q : Keyed → Bool) (d : Keyed) : ∀ l : List Keyed,
    cnt q (insertK d l) = (q d).toNat + cnt q l
  | [] => rfl
  | x :: xs => by
    unfold insertK
    cases beats d x with
    | true => rfl
    | false =>
      change (q x).toNat + cnt q (insertK d xs) = (q d).toNat + ((q x).toNat + cnt q xs)
      rw [cnt_insertK q d xs]
      exact Nat.add_left_comm _ _ _

theorem cnt_sortK (q : Keyed → Bool) : ∀ l : List Keyed, cnt q (sortK l) = cnt q l
  | [] => rfl
  | d :: ds => by
    change cnt q (insertK d (sortK ds)) = (q d).toNat + cnt q ds
    rw [cnt_insertK, cnt_sortK q ds]

theorem mem_sortK (l : List Keyed) (d : Keyed) : Mem d (sortK l) ↔ Mem d l :=
  mem_iff_of_cnt_eq (fun q => cnt_sortK q l) d

/-- No two documents share a tie rank. -/
def DistinctK (l : List Keyed) : Prop :=
  ∀ t : Nat, cnt (fun x : Keyed => decide (x.1 = t)) l ≤ 1

theorem DistinctK.of_cnt_le {l m : List Keyed} (hm : DistinctK m)
    (h : ∀ q : Keyed → Bool, cnt q l ≤ cnt q m) : DistinctK l :=
  fun t => Nat.le_trans (h _) (hm t)

theorem DistinctK.tail {d : Keyed} {ds : List Keyed} (h : DistinctK (d :: ds)) : DistinctK ds :=
  h.of_cnt_le (fun _ => Nat.le_add_left _ _)

theorem DistinctK.head_ne {d : Keyed} {ds : List Keyed} (h : DistinctK (d :: ds)) {y : Keyed}
    (hy : Mem y ds) : d.1 ≠ y.1 := fun e => by
  have h1 : (decide (d.1 = d.1)).toNat + cnt (fun x : Keyed => decide (x.1 = d.1)) ds ≤ 1 :=
    h d.1
  have h2 : 0 < cnt (fun x : Keyed => decide (x.1 = d.1)) ds :=
    cnt_pos_of_mem hy (decide_eq_true e.symm)
  have e1 : decide (d.1 = d.1) = true := decide_eq_true rfl
  rw [e1] at h1
  exact absurd (Nat.le_trans (Nat.add_le_add_left h2 1) h1) (Nat.not_succ_le_self 1)

theorem sortedK_insertK (d : Keyed) : ∀ l : List Keyed, SortedK l →
    (∀ y, Mem y l → d.1 ≠ y.1) → SortedK (insertK d l)
  | [], _, _ => ⟨fun _ hy => (nomatch hy), trivial⟩
  | x :: xs, hs, hne => by
    unfold insertK
    cases hb : beats d x with
    | true =>
      refine ⟨fun y hy => ?_, hs⟩
      cases mem_cons_elim hy with
      | inl e => rw [e]; exact hb
      | inr h => exact beats_trans hb (hs.1 y h)
    | false =>
      have hx := beats_total (hne x Mem.head) hb
      refine ⟨fun y hy => ?_, sortedK_insertK d xs hs.2 (fun y hy => hne y (Mem.tail hy))⟩
      have h2 : Mem y (d :: xs) :=
        (mem_iff_of_cnt_eq (fun q => cnt_insertK q d xs) y).mp hy
      cases mem_cons_elim h2 with
      | inl e => rw [e]; exact hx
      | inr h => exact hs.1 y h

theorem sortedK_sortK : ∀ l : List Keyed, DistinctK l → SortedK (sortK l)
  | [], _ => trivial
  | d :: ds, h => sortedK_insertK d (sortK ds) (sortedK_sortK ds h.tail)
      (fun y hy => h.head_ne ((mem_sortK ds y).mp hy))

theorem sortedK_ext (L M : List Keyed) (hL : SortedK L) (hM : SortedK M)
    (h : ∀ d, Mem d L ↔ Mem d M) : L = M :=
  sortedBy_ext (fun _ _ h1 h2 => Bool.noConfusion ((beats_asymm h1).symm.trans h2)) L M hL hM h

/-! ## The first `n` of a sorted list, by rank -/

/-- How many documents of `l` sort before `d`. -/
def rankIn (l : List Keyed) (d : Keyed) : Nat := cnt (fun x => beats x d) l

theorem mem_take_sorted (d : Keyed) : ∀ (n : Nat) (L : List Keyed), SortedK L →
    (Mem d (L.take n) ↔ (Mem d L ∧ rankIn L d < n))
  | 0, _, _ => ⟨fun h => (nomatch h), fun h => absurd h.2 (Nat.not_lt_zero _)⟩
  | _ + 1, [], _ => ⟨fun h => (nomatch h), fun h => (nomatch h.1)⟩
  | n + 1, x :: xs, hs => by
    have ih := mem_take_sorted d n xs hs.2
    constructor
    · intro h
      cases mem_cons_elim (show Mem d (x :: xs.take n) from h) with
      | inl e =>
        subst e
        refine ⟨Mem.head, ?_⟩
        change (beats d d).toNat + cnt (fun x => beats x d) xs < n + 1
        rw [beats_irrefl, cnt_eq_zero (fun y hy => beats_asymm (hs.1 y hy))]
        exact Nat.succ_pos n
      | inr h =>
        have h2 := ih.mp h
        refine ⟨Mem.tail h2.1, ?_⟩
        change (beats x d).toNat + cnt (fun x => beats x d) xs < n + 1
        rw [hs.1 d h2.1, Nat.add_comm]
        exact Nat.succ_lt_succ h2.2
    · intro h
      cases mem_cons_elim h.1 with
      | inl e => subst e; exact Mem.head
      | inr hm =>
        have hc : (beats x d).toNat + cnt (fun x => beats x d) xs < n + 1 := h.2
        rw [hs.1 d hm, Nat.add_comm] at hc
        exact Mem.tail (ih.mpr ⟨hm, Nat.lt_of_succ_lt_succ hc⟩)

theorem sortedK_take : ∀ (n : Nat) (L : List Keyed), SortedK L → SortedK (L.take n)
  | 0, _, _ => trivial
  | _ + 1, [], _ => trivial
  | n + 1, _ :: xs, hs =>
    ⟨fun y hy => hs.1 y ((mem_take_sorted y n xs hs.2).mp hy).1, sortedK_take n xs hs.2⟩

theorem mem_take_sortK {l : List Keyed} (hd : DistinctK l) (n : Nat) (d : Keyed) :
    Mem d ((sortK l).take n) ↔ (Mem d l ∧ rankIn l d < n) := by
  have h := mem_take_sorted d n (sortK l) (sortedK_sortK l hd)
  rw [show rankIn (sortK l) d = rankIn l d from cnt_sortK _ l] at h
  exact h.trans ⟨fun h2 => ⟨(mem_sortK l d).mp h2.1, h2.2⟩, fun h2 => ⟨(mem_sortK l d).mpr h2.1, h2.2⟩⟩

/-! ## Key extremes -/

def geKey (t : Int) (x : Keyed) : Bool := decide (t ≤ x.2)
def gtKey (t : Int) (x : Keyed) : Bool := decide (t < x.2)

theorem exists_min_key : ∀ (x : Keyed) (xs : List Keyed),
    ∃ m, Mem m (x :: xs) ∧ ∀ y, Mem y (x :: xs) → m.2 ≤ y.2
  | x, [] => ⟨x, Mem.head, fun y hy => by
      cases mem_cons_elim hy with
      | inl e => rw [e]; exact int_le_refl _
      | inr h => exact nomatch h⟩
  | x, z :: zs => by
    match exists_min_key z zs with
    | ⟨m, hm, hle⟩ =>
      cases int_lt_or_ge x.2 m.2 with
      | inl h =>
        refine ⟨x, Mem.head, fun y hy => ?_⟩
        cases mem_cons_elim hy with
        | inl e => rw [e]; exact int_le_refl _
        | inr h2 => exact int_le_trans (int_le_of_lt h) (hle y h2)
      | inr h =>
        refine ⟨m, Mem.tail hm, fun y hy => ?_⟩
        cases mem_cons_elim hy with
        | inl e => rw [e]; exact h
        | inr h2 => exact hle y h2

theorem exists_max_key : ∀ (x : Keyed) (xs : List Keyed),
    ∃ m, Mem m (x :: xs) ∧ ∀ y, Mem y (x :: xs) → y.2 ≤ m.2
  | x, [] => ⟨x, Mem.head, fun y hy => by
      cases mem_cons_elim hy with
      | inl e => rw [e]; exact int_le_refl _
      | inr h => exact nomatch h⟩
  | x, z :: zs => by
    match exists_max_key z zs with
    | ⟨m, hm, hle⟩ =>
      cases int_lt_or_ge m.2 x.2 with
      | inl h =>
        refine ⟨x, Mem.head, fun y hy => ?_⟩
        cases mem_cons_elim hy with
        | inl e => rw [e]; exact int_le_refl _
        | inr h2 => exact int_le_trans (hle y h2) (int_le_of_lt h)
      | inr h =>
        refine ⟨m, Mem.tail hm, fun y hy => ?_⟩
        cases mem_cons_elim hy with
        | inl e => rw [e]; exact h
        | inr h2 => exact hle y h2

/-! ## Leaving out pruned documents -/

/-- Documents with at least `k` keys strictly above them can be left out: the first `k` of the
    rest are the first `k` of all. -/
theorem take_drop_pruned (k : Nat) {docs S P : List Keyed} (hd : DistinctK docs)
    (hpart : ∀ q : Keyed → Bool, cnt q docs = cnt q S + cnt q P)
    (hp : ∀ d, Mem d P → k ≤ cnt (gtKey d.2) docs) :
    (sortK S).take k = (sortK docs).take k := by
  have hsub : ∀ q : Keyed → Bool, cnt q S ≤ cnt q docs := fun q => by
    rw [hpart q]; exact Nat.le_add_right _ _
  have hdS := hd.of_cnt_le hsub
  refine sortedK_ext _ _ (sortedK_take k _ (sortedK_sortK S hdS))
    (sortedK_take k _ (sortedK_sortK docs hd)) (fun d => ?_)
  refine (mem_take_sortK hdS k d).trans (Iff.trans ?_ (mem_take_sortK hd k d).symm)
  constructor
  · intro h
    refine ⟨mem_of_cnt_le hsub h.1, ?_⟩
    have e : rankIn docs d = rankIn S d + rankIn P d := hpart _
    cases Nat.eq_zero_or_pos (rankIn P d) with
    | inl h0 => rw [e, h0]; exact h.2
    | inr hpos =>
      match mem_of_cnt_pos hpos with
      | ⟨p, hpm, hpb⟩ =>
        cases P with
        | nil => exact nomatch hpm
        | cons x xs =>
          match exists_max_key x xs with
          | ⟨m, hm, hmax⟩ =>
            have h1 := hp m hm
            rw [hpart, cnt_eq_zero (p := gtKey m.2) (l := x :: xs) (fun y hy => decide_eq_false (fun hlt =>
              int_lt_irrefl _ (int_lt_of_lt_of_le hlt (hmax y hy))))] at h1
            have h2 : cnt (gtKey m.2) S ≤ rankIn S d := cnt_mono (fun y hy =>
              beats_of_key (int_lt_of_le_of_lt (int_le_trans (beats_key_le hpb) (hmax p hpm))
                (of_decide_eq_true hy))) S
            exact absurd (Nat.lt_of_le_of_lt (Nat.le_trans h1 h2) h.2) (Nat.lt_irrefl k)
  · intro h
    refine ⟨?_, Nat.lt_of_le_of_lt (hsub _) h.2⟩
    have h1 : Mem d (S ++ P) :=
      (mem_iff_of_cnt_eq (fun q => by rw [cnt_append]; exact hpart q) d).mp h.1
    cases mem_append_elim S h1 with
    | inl h2 => exact h2
    | inr h2 =>
      have h3 : cnt (gtKey d.2) docs ≤ rankIn docs d :=
        cnt_mono (fun y hy => beats_of_key (of_decide_eq_true hy)) docs
      exact absurd (Nat.lt_of_le_of_lt (Nat.le_trans (hp d h2) h3) h.2) (Nat.lt_irrefl k)

/-! ## The cut -/

/-- The last pass: all sure winners `W`, the first `k - |W|` of the sorted boundary `B`, sorted. -/
def finish (k : Nat) (W B : List Keyed) : List Keyed :=
  sortK (W ++ (sortK B).take (k - W.length))

theorem nat_lt_sub_iff (a w k : Nat) : a < k - w ↔ w + a < k := by
  cases Nat.lt_or_ge k w with
  | inl h =>
    rw [nat_sub_eq_zero_of_le (Nat.le_of_lt h)]
    exact ⟨fun h2 => absurd h2 (Nat.not_lt_zero a), fun h2 => absurd
      (Nat.lt_trans (Nat.lt_of_le_of_lt (Nat.le_add_right w a) h2) h) (Nat.lt_irrefl w)⟩
  | inr h =>
    have e : k - w + w = k := nat_sub_add_cancel h
    constructor
    · intro h2
      have h3 := Nat.add_lt_add_right h2 w
      rw [e, Nat.add_comm] at h3
      exact h3
    · intro h2
      rw [← e, Nat.add_comm w a] at h2
      exact Nat.lt_of_add_lt_add_right h2

/-- When every sure winner has at most `k` keys at or above its own, itself included, taking all
    of them and filling up from the boundary gives the first `k` of the union. -/
theorem finish_eq (k : Nat) {W B : List Keyed} (hd : DistinctK (W ++ B))
    (hw : ∀ d, Mem d W → cnt (geKey d.2) (W ++ B) ≤ k) :
    finish k W B = (sortK (W ++ B)).take k := by
  have hdB : DistinctK B := hd.of_cnt_le (fun q => by rw [cnt_append]; exact Nat.le_add_left _ _)
  have hcut : ∀ q : Keyed → Bool, cnt q ((sortK B).take (k - W.length)) ≤ cnt q B := fun q => by
    rw [← cnt_sortK q B]
    have aux : ∀ (n : Nat) (l : List Keyed), cnt q (l.take n) ≤ cnt q l := by
      intro n
      induction n with
      | zero => exact fun _ => Nat.zero_le _
      | succ n ih =>
        intro l
        cases l with
        | nil => exact Nat.le_refl _
        | cons x xs => exact Nat.add_le_add_left (ih xs) _
    exact aux _ _
  have hdF : DistinctK (W ++ (sortK B).take (k - W.length)) := hd.of_cnt_le (fun q => by
    rw [cnt_append, cnt_append]; exact Nat.add_le_add_left (hcut q) _)
  refine sortedK_ext _ _ (sortedK_sortK _ hdF) (sortedK_take k _ (sortedK_sortK _ hd))
    (fun d => ?_)
  have hr : rankIn (W ++ B) d = rankIn W d + rankIn B d := cnt_append _ W B
  refine (mem_sortK _ d).trans (Iff.trans ?_ (mem_take_sortK hd k d).symm)
  rw [hr]
  constructor
  · intro h
    cases mem_append_elim W h with
    | inl h1 =>
      refine ⟨mem_append_left B h1, ?_⟩
      rw [← hr]
      exact Nat.le_trans (cnt_succ_le (q := geKey d.2)
        (fun x hx => decide_eq_true (beats_key_le hx)) (mem_append_left B h1) (beats_irrefl d)
        (decide_eq_true (int_le_refl _))) (hw d h1)
    | inr h1 =>
      have h2 := (mem_take_sortK hdB _ d).mp h1
      exact ⟨mem_append_right W h2.1, Nat.lt_of_le_of_lt
        (Nat.add_le_add_right (cnt_le_length _ W) _) ((nat_lt_sub_iff _ _ _).mp h2.2)⟩
  · intro h
    cases mem_append_elim W h.1 with
    | inl h1 => exact mem_append_left _ h1
    | inr h1 =>
      refine mem_append_right W ((mem_take_sortK hdB _ d).mpr ⟨h1, (nat_lt_sub_iff _ _ _).mpr ?_⟩)
      cases W with
      | nil => exact h.2
      | cons x xs =>
        match exists_min_key x xs with
        | ⟨m, hm, hmin⟩ =>
          cases int_lt_or_ge d.2 m.2 with
          | inl hlt =>
            have e : rankIn (x :: xs) d = (x :: xs).length := cnt_eq_length (fun y hy =>
              beats_of_key (int_lt_of_lt_of_le hlt (hmin y hy)))
            rw [← e]
            exact h.2
          | inr hge =>
            have h2 := hw m hm
            rw [cnt_append, cnt_eq_length (p := geKey m.2) (l := x :: xs)
              (fun y hy => decide_eq_true (hmin y hy))] at h2
            have h3 : rankIn B d + 1 ≤ cnt (geKey m.2) B := cnt_succ_le
              (fun y hy => decide_eq_true (int_le_trans hge (beats_key_le hy))) h1
              (beats_irrefl d) (decide_eq_true hge)
            exact Nat.le_trans (Nat.add_le_add_left h3 _) h2

/-! ## Every position is in one class -/

/-- The positions `i, …, i + n - 1`. -/
def allPos : Nat → Nat → List Nat
  | _, 0 => []
  | i, n + 1 => i :: allPos (i + 1) n

theorem cnt_enumFrom (q : Nat → Bool) : ∀ (i : Nat) (xs : List TrackedVal),
    cnt (fun x : Doc => q x.1) (enumFrom i xs) = cnt q (allPos i xs.length)
  | _, [] => rfl
  | i, _ :: xs => congrArg ((q i).toNat + ·) (cnt_enumFrom q (i + 1) xs)

theorem cnt_allPos_below (t : Nat) : ∀ (n i : Nat), t < i →
    cnt (fun j => decide (j = t)) (allPos i n) = 0
  | 0, _, _ => rfl
  | n + 1, i, h => by
    change (decide (i = t)).toNat + cnt (fun j => decide (j = t)) (allPos (i + 1) n) = 0
    rw [decide_eq_false (fun e : i = t => Nat.lt_irrefl t (e ▸ h)),
      cnt_allPos_below t n (i + 1) (Nat.lt_trans h (Nat.lt_succ_self i))]
    rfl

theorem cnt_allPos_le_one (t : Nat) : ∀ (n i : Nat),
    cnt (fun j => decide (j = t)) (allPos i n) ≤ 1
  | 0, _ => Nat.zero_le 1
  | n + 1, i => by
    change (decide (i = t)).toNat + cnt (fun j => decide (j = t)) (allPos (i + 1) n) ≤ 1
    cases Nat.decEq i t with
    | isTrue e =>
      rw [cnt_allPos_below t n (i + 1) (e ▸ Nat.lt_succ_self i)]
      cases decide (i = t) with
      | true => exact Nat.le_refl 1
      | false => exact Nat.zero_le 1
    | isFalse e =>
      rw [decide_eq_false e]
      exact Nat.le_trans (Nat.le_of_eq (Nat.zero_add _)) (cnt_allPos_le_one t n (i + 1))

theorem winners_pick (sigma : Int) (us : Bool) (i : Nat) (xs : List TrackedVal) :
    (match us with | true => winnersAux sigma i xs | false => []) =
      pick (isWin us sigma) (enumFrom i xs) := by
  cases us with
  | true => exact winnersAux_eq sigma i xs
  | false =>
    have h : ∀ l : List Doc, pick (isWin false sigma) l = [] := by
      intro l
      induction l with
      | nil => rfl
      | cons _ _ ih => exact ih
    exact (h _).symm

theorem boundary_pick (tau sigma : Int) (ut us : Bool) : ∀ (i : Nat) (xs : List TrackedVal),
    boundaryAux tau sigma ut us i xs = pick (isBoundary ut us tau sigma) (enumFrom i xs)
  | _, [] => rfl
  | i, x :: xs => by
    have step : ∀ (w w2 p p2 : Bool) (A A2 : List Nat), w = w2 → p = p2 → A = A2 →
        (match w with
          | true => A
          | false => match p with | true => A | false => i :: A) =
        (match (!w2 && !p2) with | true => i :: A2 | false => A2) := by
      intro w w2 p p2 A A2 h1 h2 h3
      subst h1 h2 h3
      cases w with
      | true => rfl
      | false => cases p with
        | true => rfl
        | false => rfl
    have hw : (match us with
        | true => if _ : sigma < x.lo then true else false
        | false => false) = isWin us sigma (i, x) := by
      cases us with
      | false => rfl
      | true =>
        change (if _ : sigma < x.lo then true else false) = decide (sigma < x.lo)
        cases (inferInstance : Decidable (sigma < x.lo)) with
        | isTrue h => rw [dite_eq_left h, decide_eq_true h]
        | isFalse h => rw [dite_eq_right h, decide_eq_false h]
    have hp : (match ut with
        | true => if _ : x.hi < tau then true else false
        | false => false) = (ut && decide (x.hi < tau)) := by
      cases ut with
      | false => rfl
      | true =>
        change (if _ : x.hi < tau then true else false) = decide (x.hi < tau)
        cases (inferInstance : Decidable (x.hi < tau)) with
        | isTrue h => rw [dite_eq_left h, decide_eq_true h]
        | isFalse h => rw [dite_eq_right h, decide_eq_false h]
    unfold boundaryAux
    exact step _ _ _ _ _ _ hw hp (boundary_pick tau sigma ut us (i + 1) xs)

theorem nat_add3_swap (a A b B c C : Nat) :
    (a + A) + (b + B) + (c + C) = (a + b + c) + (A + B + C) := by
  have sw : ∀ p q r s : Nat, (p + q) + (r + s) = (p + r) + (q + s) := fun p q r s => by
    rw [Nat.add_assoc, Nat.add_left_comm q r s, ← Nat.add_assoc]
  rw [sw a A b B, sw (a + b) (A + B) c C]

theorem cnt_pick_split (q : Nat → Bool) (w p : Doc → Bool) : ∀ xs : List Doc,
    cnt q (pick w xs) + cnt q (pick (fun x => !w x && !p x) xs) +
      cnt q (pick (fun x => !w x && p x) xs) = cnt (fun x => q x.1) xs := by
  intro xs
  rw [cnt_pick, cnt_pick, cnt_pick]
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change (w x && q x.1).toNat + cnt _ xs + ((!w x && !p x && q x.1).toNat + cnt _ xs) +
      ((!w x && p x && q x.1).toNat + cnt _ xs) = (q x.1).toNat + cnt _ xs
    rw [nat_add3_swap, ih]
    refine congrArg (· + cnt (fun x : Doc => q x.1) xs) ?_
    cases w x with
    | true => rfl
    | false =>
      cases p x with
      | true => exact Nat.zero_add _
      | false => exact (Nat.add_zero _).trans (Nat.zero_add _)

/-- The classes and the pruned rest hold every position once. -/
theorem certify_partition (k : Nat) (tau sigma : Int) (scores : List TrackedVal) :
    ∃ pruned : List Nat, ∀ q : Nat → Bool,
      cnt q (certifyTopKWithThresholds k tau sigma scores).sureWinners +
        cnt q (certifyTopKWithThresholds k tau sigma scores).boundary + cnt q pruned =
      cnt q (allPos 0 scores.length) := by
  generalize hut : (if _ : k ≤ countLoGe tau scores then true else false) = ut
  generalize hus : (if _ : countHiGt sigma scores ≤ k then true else false) = us
  refine ⟨pick (fun x => !isWin us sigma x && (ut && decide (x.2.hi < tau)))
    (enumFrom 0 scores), fun q => ?_⟩
  change cnt q (match (if _ : countHiGt sigma scores ≤ k then true else false) with
      | true => winnersAux sigma 0 scores
      | false => []) +
    cnt q (boundaryAux tau sigma (if _ : k ≤ countLoGe tau scores then true else false)
      (if _ : countHiGt sigma scores ≤ k then true else false) 0 scores) + _ = _
  rw [hut, hus, winners_pick, boundary_pick, ← cnt_enumFrom q 0 scores]
  exact cnt_pick_split q (isWin us sigma) (fun x => ut && decide (x.2.hi < tau)) _

/-! ## From positions to documents -/

def docAt {α : Type} : List α → Nat → Option α
  | [], _ => none
  | d :: _, 0 => some d
  | _ :: ds, i + 1 => docAt ds i

/-- The documents at the given positions. -/
def gather {α : Type} (docs : List α) : List Nat → List α
  | [] => []
  | i :: is =>
    match docAt docs i with
    | some d => d :: gather docs is
    | none => gather docs is

def hit (q : Keyed → Bool) (docs : List Keyed) (i : Nat) : Bool :=
  match docAt docs i with
  | some d => q d
  | none => false

theorem cnt_gather (q : Keyed → Bool) (docs : List Keyed) : ∀ is : List Nat,
    cnt q (gather docs is) = cnt (hit q docs) is
  | [] => rfl
  | i :: is => by
    have ih := cnt_gather q docs is
    unfold gather
    change _ = (hit q docs i).toNat + cnt (hit q docs) is
    rw [← ih]
    unfold hit
    cases docAt docs i with
    | some d => rfl
    | none => exact (Nat.zero_add _).symm

theorem mem_gather {α : Type} {docs : List α} {d : α} : ∀ {is : List Nat}, Mem d (gather docs is) →
    ∃ i, Mem i is ∧ docAt docs i = some d
  | [], h => nomatch h
  | i :: is, h => by
    unfold gather at h
    cases hi : docAt docs i with
    | none =>
      rw [hi] at h
      match mem_gather h with
      | ⟨j, hj, hd⟩ => exact ⟨j, Mem.tail hj, hd⟩
    | some x =>
      rw [hi] at h
      cases mem_cons_elim h with
      | inl e => exact ⟨i, Mem.head, by rw [hi, e]⟩
      | inr h2 =>
        match mem_gather h2 with
        | ⟨j, hj, hd⟩ => exact ⟨j, Mem.tail hj, hd⟩

theorem docAt_atIdx : ∀ {docs : List Keyed} {i : Nat} {d : Keyed}, docAt docs i = some d →
    AtIdx (docs.map Prod.snd) i d.2
  | [], _, _, h => nomatch h
  | x :: _, 0, d, h => by
    have e : x = d := Option.some.inj h
    rw [e]
    exact AtIdx.zero
  | _ :: xs, i + 1, _, h => AtIdx.succ (docAt_atIdx (docs := xs) (i := i) h)

theorem cnt_hit_shift (q : Keyed → Bool) (d : Keyed) (ds : List Keyed) : ∀ (n i : Nat),
    cnt (hit q (d :: ds)) (allPos (i + 1) n) = cnt (hit q ds) (allPos i n)
  | 0, _ => rfl
  | n + 1, i => congrArg ((hit q ds i).toNat + ·) (cnt_hit_shift q d ds n (i + 1))

theorem cnt_hit_all (q : Keyed → Bool) : ∀ docs : List Keyed,
    cnt (hit q docs) (allPos 0 docs.length) = cnt q docs
  | [] => rfl
  | d :: ds => by
    change (q d).toNat + cnt (hit q (d :: ds)) (allPos 1 ds.length) = (q d).toNat + cnt q ds
    rw [cnt_hit_shift q d ds ds.length 0, cnt_hit_all q ds]

theorem countTrueGe_eq (t : Int) : ∀ docs : List Keyed,
    countTrueGe t (docs.map Prod.snd) = cnt (geKey t) docs
  | [] => rfl
  | d :: ds => by
    have ih := countTrueGe_eq t ds
    change (if _ : t ≤ d.2 then countTrueGe t (ds.map Prod.snd) + 1
      else countTrueGe t (ds.map Prod.snd)) = (decide (t ≤ d.2)).toNat + cnt (geKey t) ds
    cases (inferInstance : Decidable (t ≤ d.2)) with
    | isTrue h => rw [dite_eq_left h, decide_eq_true h, ih]; exact Nat.add_comm _ 1
    | isFalse h => rw [dite_eq_right h, decide_eq_false h, ih]; exact (Nat.zero_add _).symm

theorem countTrueGt_eq (t : Int) : ∀ docs : List Keyed,
    countTrueGt t (docs.map Prod.snd) = cnt (gtKey t) docs
  | [] => rfl
  | d :: ds => by
    have ih := countTrueGt_eq t ds
    change (if _ : t < d.2 then countTrueGt t (ds.map Prod.snd) + 1
      else countTrueGt t (ds.map Prod.snd)) = (decide (t < d.2)).toNat + cnt (gtKey t) ds
    cases (inferInstance : Decidable (t < d.2)) with
    | isTrue h => rw [dite_eq_left h, decide_eq_true h, ih]; exact Nat.add_comm _ 1
    | isFalse h => rw [dite_eq_right h, decide_eq_false h, ih]; exact (Nat.zero_add _).symm

theorem mem_nat_of_cnt_eq {l m : List Nat} (h : ∀ q : Nat → Bool, cnt q l = cnt q m) {i : Nat}
    (hi : Mem i l) : Mem i m := by
  have h1 : 0 < cnt (fun j => decide (j = i)) l := cnt_pos_of_mem hi (decide_eq_true rfl)
  rw [h] at h1
  match mem_of_cnt_pos h1 with
  | ⟨j, hj, he⟩ => exact (of_decide_eq_true he : j = i) ▸ hj

/-! ## What a certificate gives, on documents -/

/-- `W` (sure winners) and `B` (boundary) cover `docs` up to documents with `k` larger keys, and a
    sure winner has at most `k` keys at or above its own. -/
structure Certifies (k : Nat) (docs W B : List Keyed) : Prop where
  rest : ∃ P : List Keyed, (∀ q : Keyed → Bool, cnt q docs = cnt q (W ++ B) + cnt q P) ∧
    ∀ d, Mem d P → k ≤ cnt (gtKey d.2) docs
  win : ∀ d, Mem d W → cnt (geKey d.2) docs ≤ k

theorem certifies_of_sound {k : Nat} {tau sigma : Int} {scores : List TrackedVal}
    {docs : List Keyed} {r : TopKResult} (hlen : scores.length = docs.length)
    (hrw : ∀ q : Nat → Bool, cnt q r.sureWinners =
      cnt q (certifyTopKWithThresholds k tau sigma scores).sureWinners)
    (hrb : ∀ q : Nat → Bool, cnt q r.boundary =
      cnt q (certifyTopKWithThresholds k tau sigma scores).boundary)
    (hw : ∀ i t, AtIdx (docs.map Prod.snd) i t →
      Mem i (certifyTopKWithThresholds k tau sigma scores).sureWinners →
      countTrueGe t (docs.map Prod.snd) ≤ k)
    (hp : ∀ i t, AtIdx (docs.map Prod.snd) i t →
      ¬ Mem i (certifyTopKWithThresholds k tau sigma scores).sureWinners →
      ¬ Mem i (certifyTopKWithThresholds k tau sigma scores).boundary →
      k ≤ countTrueGt t (docs.map Prod.snd)) :
    Certifies k docs (gather docs r.sureWinners) (gather docs r.boundary) := by
  match certify_partition k tau sigma scores with
  | ⟨pr, hpr⟩ =>
    refine ⟨⟨gather docs pr, fun q => ?_, fun d hd => ?_⟩, fun d hd => ?_⟩
    · rw [cnt_append, cnt_gather, cnt_gather, cnt_gather, hrw, hrb, hpr, hlen]
      exact (cnt_hit_all q docs).symm
    · match mem_gather hd with
      | ⟨i, hi, hat⟩ =>
        have one := hpr (fun j => decide (j = i))
        have h3 : 0 < cnt (fun j => decide (j = i)) pr := cnt_pos_of_mem hi (decide_eq_true rfl)
        have h4 := cnt_allPos_le_one i scores.length 0
        rw [← one] at h4
        have no : ∀ a b c : Nat, 0 < a + b → 0 < c → ¬ a + b + c ≤ 1 := fun a b c h5 h6 h7 =>
          Nat.not_succ_le_self 1 (Nat.le_trans (Nat.add_le_add h5 h6) h7)
        rw [← countTrueGt_eq]
        refine hp i d.2 (docAt_atIdx hat) (fun hm => ?_) (fun hm => ?_)
        · exact no _ _ _ (Nat.lt_of_lt_of_le (cnt_pos_of_mem hm (decide_eq_true rfl))
            (Nat.le_add_right _ _)) h3 h4
        · exact no _ _ _ (Nat.lt_of_lt_of_le (cnt_pos_of_mem hm (decide_eq_true rfl))
            (Nat.le_add_left _ _)) h3 h4
    · match mem_gather hd with
      | ⟨i, hi, hat⟩ =>
        rw [← countTrueGe_eq]
        exact hw i d.2 (docAt_atIdx hat) (mem_nat_of_cnt_eq hrw hi)

theorem certifyTopK_partition (k : Nat) (scores : List TrackedVal) :
    ∃ pruned : List Nat, ∀ q : Nat → Bool,
      cnt q (certifyTopK k scores).sureWinners +
        cnt q (certifyTopK k scores).boundary + cnt q pruned =
      cnt q (allPos 0 scores.length) := by
  cases k with
  | zero =>
    exact ⟨allPos 0 scores.length, fun q => by
      change 0 + 0 + cnt q (allPos 0 scores.length) = cnt q (allPos 0 scores.length)
      exact Nat.zero_add _⟩
  | succ k' =>
    cases scores with
    | nil => exact ⟨[], fun _ => rfl⟩
    | cons s ss => exact certify_partition (k' + 1) _ _ (s :: ss)

theorem certifies_of_certifyTopK {k : Nat} {scores : List TrackedVal}
    {docs : List Keyed} {r : TopKResult} (hlen : scores.length = docs.length)
    (hrw : ∀ q : Nat → Bool, cnt q r.sureWinners = cnt q (certifyTopK k scores).sureWinners)
    (hrb : ∀ q : Nat → Bool, cnt q r.boundary = cnt q (certifyTopK k scores).boundary)
    (hw : ∀ i t, AtIdx (docs.map Prod.snd) i t →
      Mem i (certifyTopK k scores).sureWinners →
      countTrueGe t (docs.map Prod.snd) ≤ k)
    (hp : ∀ i t, AtIdx (docs.map Prod.snd) i t →
      ¬ Mem i (certifyTopK k scores).sureWinners →
      ¬ Mem i (certifyTopK k scores).boundary →
      k ≤ countTrueGt t (docs.map Prod.snd)) :
    Certifies k docs (gather docs r.sureWinners) (gather docs r.boundary) := by
  match certifyTopK_partition k scores with
  | ⟨pr, hpr⟩ =>
    refine ⟨⟨gather docs pr, fun q => ?_, fun d hd => ?_⟩, fun d hd => ?_⟩
    · rw [cnt_append, cnt_gather, cnt_gather, cnt_gather, hrw, hrb, hpr, hlen]
      exact (cnt_hit_all q docs).symm
    · match mem_gather hd with
      | ⟨i, hi, hat⟩ =>
        have one := hpr (fun j => decide (j = i))
        have h3 : 0 < cnt (fun j => decide (j = i)) pr := cnt_pos_of_mem hi (decide_eq_true rfl)
        have h4 := cnt_allPos_le_one i scores.length 0
        rw [← one] at h4
        have no : ∀ a b c : Nat, 0 < a + b → 0 < c → ¬ a + b + c ≤ 1 := fun a b c h5 h6 h7 =>
          Nat.not_succ_le_self 1 (Nat.le_trans (Nat.add_le_add h5 h6) h7)
        rw [← countTrueGt_eq]
        refine hp i d.2 (docAt_atIdx hat) (fun hm => ?_) (fun hm => ?_)
        · exact no _ _ _ (Nat.lt_of_lt_of_le (cnt_pos_of_mem hm (decide_eq_true rfl))
            (Nat.le_add_right _ _)) h3 h4
        · exact no _ _ _ (Nat.lt_of_lt_of_le (cnt_pos_of_mem hm (decide_eq_true rfl))
            (Nat.le_add_left _ _)) h3 h4
    · match mem_gather hd with
      | ⟨i, hi, hat⟩ =>
        rw [← countTrueGe_eq]
        exact hw i d.2 (docAt_atIdx hat) (mem_nat_of_cnt_eq hrw hi)

theorem pointwise_length {scores : List TrackedVal} {ts : List Int}
    (h : PointwiseContains scores ts) : scores.length = ts.length := by
  induction h with
  | nil => rfl
  | cons _ _ ih => exact congrArg (· + 1) ih

theorem floorOf_length {P : Nat} {keys floors : List Int} (h : FloorOf P keys floors) :
    keys.length = floors.length := by
  induction h with
  | nil => rfl
  | cons _ _ _ ih => exact congrArg (· + 1) ih

theorem keys_length : ∀ docs : List Keyed, (docs.map Prod.snd).length = docs.length
  | [] => rfl
  | _ :: ds => congrArg (· + 1) (keys_length ds)

/-- Intervals that contain the exact keys (cosine: the identity map). -/
theorem certifies_exact {k : Nat} {scores : List TrackedVal} {docs : List Keyed} {r : TopKResult}
    (hpw : PointwiseContains scores (docs.map Prod.snd))
    (hr : SameResult r (certifyTopK k scores)) :
    Certifies k docs (gather docs r.sureWinners) (gather docs r.boundary) :=
  certifies_of_certifyTopK ((pointwise_length hpw).trans (keys_length docs)) hr.2.2.1 hr.2.2.2
    (fun i t hat hm => certifyTopK_winners_sound k scores _ hpw i t hat hm)
    (fun i t hat hn hb => certifyTopK_pruned_sound k scores _ hpw i t hat hn hb)

/-- Intervals that contain the floors of the exact keys by `P` (Dot, L2 and hybrid maps). -/
theorem certifies_floored {P k : Nat} {scores : List TrackedVal} {docs : List Keyed}
    {floors : List Int} {r : TopKResult} (hpw : PointwiseContains scores floors)
    (hf : FloorOf P (docs.map Prod.snd) floors)
    (hr : SameResult r (certifyTopK k scores)) :
    Certifies k docs (gather docs r.sureWinners) (gather docs r.boundary) :=
  certifies_of_certifyTopK
    ((pointwise_length hpw).trans ((floorOf_length hf).symm.trans (keys_length docs)))
    hr.2.2.1 hr.2.2.2
    (fun i t hat hm => metric_winners_sound P k scores _ floors hpw hf i t hat hm)
    (fun i t hat hn hb => metric_pruned_sound P k scores _ floors hpw hf i t hat hn hb)

/-! ## End to end -/

theorem Certifies.survivors_le {k : Nat} {docs W B : List Keyed} (h : Certifies k docs W B)
    (q : Keyed → Bool) : cnt q (W ++ B) ≤ cnt q docs :=
  match h.rest with
  | ⟨_, hpart, _⟩ => by rw [hpart q]; exact Nat.le_add_right _ _

/-- Certificate counts: at most `k` sure winners, and winners plus boundary do not exceed `docs`. -/
theorem Certifies.counts_bound {k : Nat} {docs W B : List Keyed} (h : Certifies k docs W B) :
    W.length ≤ k ∧ W.length + B.length ≤ docs.length := by
  refine ⟨?_, ?_⟩
  · cases W with
    | nil => exact Nat.zero_le k
    | cons x xs =>
      match exists_min_key x xs with
      | ⟨m, hm, hmin⟩ =>
        have hlen : (x :: xs).length = cnt (geKey m.2) (x :: xs) :=
          (cnt_eq_length (fun y hy => decide_eq_true (hmin y hy))).symm
        have h1 : cnt (geKey m.2) (x :: xs) ≤ cnt (geKey m.2) ((x :: xs) ++ B) := by
          rw [cnt_append]; exact Nat.le_add_right _ _
        exact Nat.le_trans (hlen ▸ h1) (Nat.le_trans (h.survivors_le _) (h.win m hm))
  · have h1 := h.survivors_le (fun _ => true)
    rw [cnt_append, cnt_eq_length (fun _ _ => rfl), cnt_eq_length (fun _ _ => rfl),
      cnt_eq_length (fun _ _ => rfl)] at h1
    exact h1

/-- The last pass returns the first `k` documents of the exact order. -/
theorem Certifies.finish_eq {k : Nat} {docs W B : List Keyed} (h : Certifies k docs W B)
    (hd : DistinctK docs) : finish k W B = (sortK docs).take k :=
  (Ultrafine.finish_eq k (hd.of_cnt_le h.survivors_le)
    (fun d hm => Nat.le_trans (h.survivors_le _) (h.win d hm))).trans
    (match h.rest with
      | ⟨_, hpart, hp⟩ => take_drop_pruned k hd hpart hp)

/-- A second certificate over the survivors of the first, on any new intervals, is one over all
    documents. -/
theorem Certifies.trans {k : Nat} {docs W B W2 B2 : List Keyed} (h : Certifies k docs W B)
    (h2 : Certifies k (W ++ B) W2 B2) : Certifies k docs W2 B2 := by
  match h.rest, h2.rest with
  | ⟨P, hpart, hp⟩, ⟨P2, hpart2, hp2⟩ =>
    refine ⟨⟨P2 ++ P, fun q => ?_, fun d hm => ?_⟩, fun d hm => ?_⟩
    · rw [hpart q, hpart2 q, cnt_append q P2 P, Nat.add_assoc]
    · cases mem_append_elim P2 hm with
      | inl h3 => exact Nat.le_trans (hp2 d h3) (h.survivors_le _)
      | inr h3 => exact hp d h3
    · have h3 := h2.win d hm
      have hmS : Mem d (W ++ B) := mem_of_cnt_le h2.survivors_le (mem_append_left B2 hm)
      cases P with
      | nil => rw [hpart]; exact h3
      | cons x xs =>
        match exists_max_key x xs with
        | ⟨m, hmP, hmax⟩ =>
          have h4 := hp m hmP
          have h5 : cnt (gtKey m.2) (x :: xs) = 0 := cnt_eq_zero (p := gtKey m.2) (fun y hy =>
            decide_eq_false (fun h6 => int_lt_irrefl _ (int_lt_of_lt_of_le h6 (hmax y hy))))
          rw [hpart, h5, Nat.add_zero] at h4
          cases int_lt_or_ge m.2 d.2 with
          | inl h6 =>
            have h7 : cnt (geKey d.2) (x :: xs) = 0 := cnt_eq_zero (p := geKey d.2) (fun y hy =>
              decide_eq_false (fun h8 => int_lt_irrefl _
                (int_lt_of_lt_of_le h6 (int_le_trans h8 (hmax y hy)))))
            rw [hpart, h7]
            exact h3
          | inr h6 =>
            have h7 : cnt (gtKey m.2) (W ++ B) + 1 ≤ cnt (geKey d.2) (W ++ B) := cnt_succ_le
              (fun y hy => decide_eq_true
                (int_le_trans h6 (int_le_of_lt (of_decide_eq_true hy : m.2 < y.2)))) hmS
              (decide_eq_false (fun h8 => int_lt_irrefl _ (int_lt_of_lt_of_le h8 h6)))
              (decide_eq_true (int_le_refl _))
            exact absurd (Nat.le_trans (Nat.le_trans (Nat.add_le_add_right h4 1) h7) h3)
              (Nat.not_succ_le_self k)

/-! ## Ties beyond the cut -/

/-- The leading documents with key `t`. -/
def tieRun (t : Int) : List Keyed → List Keyed
  | [] => []
  | x :: xs => if _ : x.2 = t then x :: tieRun t xs else []

theorem mem_drop_sorted (d : Keyed) : ∀ (n : Nat) (L : List Keyed), SortedK L →
    (Mem d (L.drop n) ↔ (Mem d L ∧ n ≤ rankIn L d))
  | 0, _, _ => ⟨fun h => ⟨h, Nat.zero_le _⟩, fun h => h.1⟩
  | _ + 1, [], _ => ⟨fun h => (nomatch h), fun h => (nomatch h.1)⟩
  | n + 1, x :: xs, hs => by
    have ih := mem_drop_sorted d n xs hs.2
    constructor
    · intro h
      have h2 := ih.mp h
      refine ⟨Mem.tail h2.1, ?_⟩
      change n + 1 ≤ (beats x d).toNat + cnt (fun x => beats x d) xs
      rw [hs.1 d h2.1, Nat.add_comm n 1]
      exact Nat.add_le_add_left h2.2 1
    · intro h
      have hc : n + 1 ≤ (beats x d).toNat + cnt (fun x => beats x d) xs := h.2
      cases mem_cons_elim h.1 with
      | inl e =>
        subst e
        rw [beats_irrefl, cnt_eq_zero (fun y hy => beats_asymm (hs.1 y hy))] at hc
        exact absurd hc (Nat.not_succ_le_zero n)
      | inr hm =>
        rw [hs.1 d hm, Nat.add_comm true.toNat] at hc
        have hc2 : n + 1 ≤ cnt (fun x => beats x d) xs + 1 := hc
        exact ih.mpr ⟨hm, Nat.le_of_succ_le_succ hc2⟩

theorem sortedK_drop : ∀ (n : Nat) (L : List Keyed), SortedK L → SortedK (L.drop n)
  | 0, _, h => h
  | _ + 1, [], _ => trivial
  | n + 1, _ :: xs, h => sortedK_drop n xs h.2

theorem mem_of_mem_tieRun {t : Int} {d : Keyed} : ∀ {L : List Keyed}, Mem d (tieRun t L) →
    Mem d L ∧ d.2 = t
  | [], h => nomatch h
  | x :: xs, h => by
    unfold tieRun at h
    cases (inferInstance : Decidable (x.2 = t)) with
    | isFalse hx => rw [dite_eq_right hx] at h; exact nomatch h
    | isTrue hx =>
      rw [dite_eq_left hx] at h
      cases mem_cons_elim h with
      | inl e => rw [e]; exact ⟨Mem.head, hx⟩
      | inr h2 => exact ⟨Mem.tail (mem_of_mem_tieRun h2).1, (mem_of_mem_tieRun h2).2⟩

theorem mem_tieRun {t : Int} {d : Keyed} : ∀ {L : List Keyed}, SortedK L →
    (∀ y, Mem y L → y.2 ≤ t) → Mem d L → d.2 = t → Mem d (tieRun t L)
  | [], _, _, h, _ => nomatch h
  | x :: xs, hs, hle, h, e => by
    have hx : x.2 = t := by
      cases mem_cons_elim h with
      | inl e2 => rw [← e2]; exact e
      | inr h2 => exact int_le_antisymm (hle x Mem.head) (e ▸ beats_key_le (hs.1 d h2))
    unfold tieRun
    rw [dite_eq_left hx]
    cases mem_cons_elim h with
    | inl e2 => rw [e2]; exact Mem.head
    | inr h2 => exact Mem.tail (mem_tieRun hs.2 (fun y hy => hle y (Mem.tail hy)) h2 e)

theorem sortedK_tieRun (t : Int) : ∀ L : List Keyed, SortedK L → SortedK (tieRun t L)
  | [], _ => trivial
  | x :: xs, hs => by
    unfold tieRun
    cases (inferInstance : Decidable (x.2 = t)) with
    | isFalse hx => rw [dite_eq_right hx]; exact trivial
    | isTrue hx =>
      rw [dite_eq_left hx]
      exact ⟨fun y hy => hs.1 y (mem_of_mem_tieRun hy).1, sortedK_tieRun t xs hs.2⟩

/-- With `z` the last returned document: the boundary documents left after the cut start with
    exactly the documents that follow the first `k` in the full order and tie with `z`, in the
    same order. (It holds for every returned `z`.) -/
theorem Certifies.ties_eq {k : Nat} {docs W B : List Keyed} (h : Certifies k docs W B)
    (hd : DistinctK docs) {z : Keyed} (hz : Mem z (finish k W B)) :
    tieRun z.2 ((sortK B).drop (k - W.length)) = tieRun z.2 ((sortK docs).drop k) := by
  have hrs := h.finish_eq hd
  have hsv := h.survivors_le
  have hdS : DistinctK (W ++ B) := hd.of_cnt_le hsv
  have hwin := h.win
  match h.rest with
  | ⟨P, hpart, hp⟩ =>
    have hrs2 : sortK (W ++ (sortK B).take (k - W.length)) = (sortK docs).take k := hrs
    rw [hrs] at hz
    have hzr := ((mem_take_sortK hd k z).mp hz).2
    have hdB : DistinctK B := hdS.of_cnt_le (fun q => by
      rw [cnt_append]; exact Nat.le_add_left _ _)
    -- beyond the cut no key is above `z`'s
    have low : ∀ y, k ≤ rankIn docs y → y.2 ≤ z.2 := fun y hy => by
      cases int_lt_or_ge z.2 y.2 with
      | inr h2 => exact h2
      | inl h2 =>
        have h3 : rankIn docs y ≤ rankIn docs z :=
          cnt_mono (fun x hx => beats_trans hx (beats_of_key h2)) docs
        exact absurd (Nat.lt_of_le_of_lt (Nat.le_trans hy h3) hzr) (Nat.lt_irrefl k)
    have sub : ∀ {d}, Mem d B → Mem d docs := fun hm =>
      mem_of_cnt_le hsv (mem_append_right W hm)
    -- the cut of the boundary is the cut of all documents
    have cut : ∀ d, Mem d B → (rankIn B d < k - W.length ↔ rankIn docs d < k) := by
      intro d hm
      constructor
      · intro h2
        have h3 : Mem d ((sortK docs).take k) := by
          rw [← hrs2]
          exact (mem_sortK _ d).mpr (mem_append_right W ((mem_take_sortK hdB _ d).mpr ⟨hm, h2⟩))
        exact ((mem_take_sortK hd k d).mp h3).2
      · intro h2
        have h3 : Mem d ((sortK docs).take k) := (mem_take_sortK hd k d).mpr ⟨sub hm, h2⟩
        rw [← hrs2] at h3
        cases mem_append_elim W ((mem_sortK _ d).mp h3) with
        | inr h4 => exact ((mem_take_sortK hdB _ d).mp h4).2
        | inl h4 =>
          have h5 := hdS d.1
          rw [cnt_append] at h5
          exact absurd (Nat.le_trans (Nat.add_le_add
            (cnt_pos_of_mem (p := fun x : Keyed => decide (x.1 = d.1)) h4 (decide_eq_true rfl))
            (cnt_pos_of_mem (p := fun x : Keyed => decide (x.1 = d.1)) hm (decide_eq_true rfl)))
            h5) (Nat.not_succ_le_self 1)
    have inB : ∀ d, Mem d ((sortK B).drop (k - W.length)) → Mem d B ∧ k ≤ rankIn docs d := by
      intro d hm
      have h2 := (mem_drop_sorted d _ _ (sortedK_sortK B hdB)).mp hm
      have h3 := (mem_sortK B d).mp h2.1
      refine ⟨h3, ?_⟩
      cases Nat.lt_or_ge (rankIn docs d) k with
      | inr h4 => exact h4
      | inl h4 =>
        have h5 : k - W.length ≤ rankIn B d :=
          Nat.le_trans h2.2 (Nat.le_of_eq (cnt_sortK _ B))
        exact absurd (Nat.lt_of_lt_of_le ((cut d h3).mpr h4) h5) (Nat.lt_irrefl _)
    have inD : ∀ d, Mem d ((sortK docs).drop k) → Mem d docs ∧ k ≤ rankIn docs d := by
      intro d hm
      have h2 := (mem_drop_sorted d _ _ (sortedK_sortK docs hd)).mp hm
      exact ⟨(mem_sortK docs d).mp h2.1, Nat.le_trans h2.2 (Nat.le_of_eq (cnt_sortK _ docs))⟩
    refine sortedK_ext _ _ (sortedK_tieRun _ _ (sortedK_drop _ _ (sortedK_sortK B hdB)))
      (sortedK_tieRun _ _ (sortedK_drop _ _ (sortedK_sortK docs hd))) (fun d => ?_)
    constructor
    · intro hm
      have h2 := mem_of_mem_tieRun hm
      have h3 := inB d h2.1
      refine mem_tieRun (sortedK_drop _ _ (sortedK_sortK docs hd))
        (fun y hy => low y (inD y hy).2) ?_ h2.2
      exact (mem_drop_sorted d _ _ (sortedK_sortK docs hd)).mpr
        ⟨(mem_sortK docs d).mpr (sub h3.1), Nat.le_trans h3.2 (Nat.le_of_eq (cnt_sortK _ docs).symm)⟩
    · intro hm
      have h2 := mem_of_mem_tieRun hm
      have h3 := inD d h2.1
      have hB : Mem d B := by
        have h4 : Mem d ((W ++ B) ++ P) :=
          (mem_iff_of_cnt_eq (fun q => by rw [cnt_append]; exact hpart q) d).mp h3.1
        cases mem_append_elim (W ++ B) h4 with
        | inr h5 =>
          have h6 := hp d h5
          rw [h2.2] at h6
          have h7 : cnt (gtKey z.2) docs ≤ rankIn docs z :=
            cnt_mono (fun x hx => beats_of_key (of_decide_eq_true hx)) docs
          exact absurd (Nat.lt_of_le_of_lt (Nat.le_trans h6 h7) hzr) (Nat.lt_irrefl k)
        | inl h5 =>
          cases mem_append_elim W h5 with
          | inr h6 => exact h6
          | inl h6 =>
            have h7 : rankIn docs d + 1 ≤ cnt (geKey d.2) docs := cnt_succ_le
              (fun x hx => decide_eq_true (beats_key_le hx)) h3.1 (beats_irrefl d)
              (decide_eq_true (int_le_refl _))
            exact absurd (Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le (Nat.lt_succ_self _)
              (Nat.le_trans h7 (hwin d h6))) h3.2) (Nat.lt_irrefl _)
      refine mem_tieRun (sortedK_drop _ _ (sortedK_sortK B hdB))
        (fun y hy => low y (inB y hy).2) ?_ h2.2
      refine (mem_drop_sorted d _ _ (sortedK_sortK B hdB)).mpr ⟨(mem_sortK B d).mpr hB, ?_⟩
      rw [show rankIn (sortK B) d = rankIn B d from cnt_sortK _ B]
      cases Nat.lt_or_ge (rankIn B d) (k - W.length) with
      | inr h4 => exact h4
      | inl h4 => exact absurd (Nat.lt_of_lt_of_le ((cut d hB).mp h4) h3.2) (Nat.lt_irrefl _)

end Ultrafine
