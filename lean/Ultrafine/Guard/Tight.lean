import Ultrafine.Guard.Exact

/-!
# The boundary is as small as the intervals allow

Soundness alone would accept a certificate that puts every document in `boundary`. Here: for
`0 < k`, each boundary document of `certifyTopK` is undecided by the intervals. Some exact scores
within them put it in the top `k`, and others leave at least `k + 1` documents, itself included, at
or above it. So no certificate over the same intervals can rule out or confirm more documents.
-/

namespace Ultrafine

theorem TrackedVal.contains_hi (x : TrackedVal) : x.contains x.hi :=
  ⟨int_le_refl _, int_le_trans (int_le_add_ofNat_right x.val x.err)
    (int_le_add_ofNat_right _ x.err)⟩

theorem TrackedVal.contains_lo (x : TrackedVal) : x.contains x.lo := by
  refine ⟨x.lo_le_hi, ?_⟩
  change x.val ≤ x.val - Int.ofNat x.err + Int.ofNat x.err
  rw [int_sub_add_cancel]
  exact int_le_refl _

/-- `f` at index `i`, `g` elsewhere. -/
def mixAt (f g : TrackedVal → Int) : Nat → List TrackedVal → List Int
  | _, [] => []
  | 0, x :: xs => f x :: xs.map g
  | i + 1, x :: xs => g x :: mixAt f g i xs

theorem map_contains {g : TrackedVal → Int} (hg : ∀ x : TrackedVal, x.contains (g x)) :
    ∀ xs : List TrackedVal, PointwiseContains xs (xs.map g)
  | [] => .nil
  | x :: xs => .cons (hg x) (map_contains hg xs)

theorem mixAt_contains {f g : TrackedVal → Int} (hf : ∀ x : TrackedVal, x.contains (f x))
    (hg : ∀ x : TrackedVal, x.contains (g x)) :
    ∀ (i : Nat) (xs : List TrackedVal), PointwiseContains xs (mixAt f g i xs)
  | 0, [] => .nil
  | _ + 1, [] => .nil
  | 0, x :: xs => .cons (hf x) (map_contains hg xs)
  | i + 1, x :: xs => .cons (hg x) (mixAt_contains hf hg i xs)

theorem mixAt_at (f g : TrackedVal → Int) {i : Nat} {x : TrackedVal} {xs : List TrackedVal}
    (h : AtIdx xs i x) : AtIdx (mixAt f g i xs) i (f x) := by
  induction h with
  | zero => exact AtIdx.zero
  | succ _ ih => exact AtIdx.succ ih

theorem cnt_map (p : Int → Bool) (g : TrackedVal → Int) : ∀ xs : List TrackedVal,
    cnt p (xs.map g) = cnt (fun x => p (g x)) xs
  | [] => rfl
  | x :: xs => congrArg ((p (g x)).toNat + ·) (cnt_map p g xs)

theorem cnt_mixAt_le (p : Int → Bool) (f g : TrackedVal → Int) {i : Nat} {x : TrackedVal}
    {xs : List TrackedVal} (h : AtIdx xs i x) (hp : p (f x) = false) :
    cnt p (mixAt f g i xs) ≤ cnt (fun x => p (g x)) xs := by
  induction h with
  | @zero x xs =>
    change (p (f x)).toNat + cnt p (xs.map g) ≤ (p (g x)).toNat + cnt (fun x => p (g x)) xs
    rw [hp, cnt_map]
    exact Nat.add_le_add_right (Nat.zero_le _) _
  | succ _ ih => exact Nat.add_le_add_left (ih hp) _

theorem le_cnt_mixAt (p : Int → Bool) (f g : TrackedVal → Int) {i : Nat} {x : TrackedVal}
    {xs : List TrackedVal} (h : AtIdx xs i x) (hp : p (f x) = true) :
    cnt (fun x => p (g x)) xs ≤ cnt p (mixAt f g i xs) := by
  induction h with
  | @zero x xs =>
    change (p (g x)).toNat + cnt (fun x => p (g x)) xs ≤ (p (f x)).toNat + cnt p (xs.map g)
    rw [hp, cnt_map]
    exact Nat.add_le_add_right (bool_toNat_mono (fun _ => rfl)) _
  | succ _ ih => exact Nat.add_le_add_left (ih hp) _

theorem countTrueGt_cnt (t : Int) : ∀ ts : List Int,
    countTrueGt t ts = cnt (fun y => decide (t < y)) ts
  | [] => rfl
  | y :: ys => by
    have ih := countTrueGt_cnt t ys
    change (if _ : t < y then countTrueGt t ys + 1 else countTrueGt t ys) =
      (decide (t < y)).toNat + cnt (fun y => decide (t < y)) ys
    cases (inferInstance : Decidable (t < y)) with
    | isTrue h => rw [dite_eq_left h, decide_eq_true h, ih]; exact Nat.add_comm _ 1
    | isFalse h => rw [dite_eq_right h, decide_eq_false h, ih]; exact (Nat.zero_add _).symm

theorem countTrueGe_cnt (t : Int) : ∀ ts : List Int,
    countTrueGe t ts = cnt (fun y => decide (t ≤ y)) ts
  | [] => rfl
  | y :: ys => by
    have ih := countTrueGe_cnt t ys
    change (if _ : t ≤ y then countTrueGe t ys + 1 else countTrueGe t ys) =
      (decide (t ≤ y)).toNat + cnt (fun y => decide (t ≤ y)) ys
    cases (inferInstance : Decidable (t ≤ y)) with
    | isTrue h => rw [dite_eq_left h, decide_eq_true h, ih]; exact Nat.add_comm _ 1
    | isFalse h => rw [dite_eq_right h, decide_eq_false h, ih]; exact (Nat.zero_add _).symm

theorem cnt_enumFrom_snd (p : TrackedVal → Bool) : ∀ (i : Nat) (xs : List TrackedVal),
    cnt (fun d : Doc => p d.2) (enumFrom i xs) = cnt p xs
  | _, [] => rfl
  | i, x :: xs => congrArg ((p x).toNat + ·) (cnt_enumFrom_snd p (i + 1) xs)

theorem mem_pick_ge {p : Doc → Bool} {j : Nat} : ∀ {i : Nat} {xs : List TrackedVal},
    Mem j (pick p (enumFrom i xs)) → i ≤ j
  | _, [], h => nomatch h
  | i, x :: xs, h => by
    have h2 : Mem j (match p (i, x) with
        | true => i :: pick p (enumFrom (i + 1) xs)
        | false => pick p (enumFrom (i + 1) xs)) := h
    cases hp : p (i, x) with
    | false => rw [hp] at h2; exact Nat.le_trans (Nat.le_succ i) (mem_pick_ge h2)
    | true =>
      rw [hp] at h2
      cases mem_cons_elim h2 with
      | inl e => rw [e]; exact Nat.le_refl i
      | inr h3 => exact Nat.le_trans (Nat.le_succ i) (mem_pick_ge h3)

/-- A picked position satisfies the test. -/
theorem mem_pick {p : Doc → Bool} {j : Nat} {x : TrackedVal} {xs : List TrackedVal}
    (hat : AtIdx xs j x) : ∀ {i : Nat}, Mem (i + j) (pick p (enumFrom i xs)) →
    p (i + j, x) = true := by
  induction hat with
  | @zero x xs =>
    intro i h
    have h2 : Mem i (match p (i, x) with
        | true => i :: pick p (enumFrom (i + 1) xs)
        | false => pick p (enumFrom (i + 1) xs)) := h
    cases hp : p (i, x) with
    | true => rfl
    | false => rw [hp] at h2; exact absurd (mem_pick_ge h2) (Nat.not_succ_le_self i)
  | @succ y x xs n _ ih =>
    intro i h
    have e : i + (n + 1) = i + 1 + n := by rw [Nat.add_assoc, Nat.add_comm 1 n]
    have h2 : Mem (i + (n + 1)) (match p (i, y) with
        | true => i :: pick p (enumFrom (i + 1) xs)
        | false => pick p (enumFrom (i + 1) xs)) := h
    rw [e] at h2 ⊢
    cases hp : p (i, y) with
    | false => rw [hp] at h2; exact ih h2
    | true =>
      rw [hp] at h2
      cases mem_cons_elim h2 with
      | inr h3 => exact ih h3
      | inl e2 =>
        exact absurd (Nat.le_trans (Nat.le_add_right (i + 1) n) (Nat.le_of_eq e2))
          (Nat.not_succ_le_self i)

theorem minIntAux_le_mem : ∀ (acc : Int) (xs : List Int) {v : Int}, Mem v xs →
    minIntAux acc xs ≤ v
  | _, [], _, h => nomatch h
  | acc, x :: xs, v, h => by
    unfold minIntAux
    cases (inferInstance : Decidable (x < acc)) with
    | isTrue hlt =>
      rw [dite_eq_left hlt]
      cases mem_cons_elim h with
      | inl e => rw [e]; exact minIntAux_le x xs
      | inr h2 => exact minIntAux_le_mem x xs h2
    | isFalse hge =>
      rw [dite_eq_right hge]
      cases mem_cons_elim h with
      | inl e => rw [e]; exact int_le_trans (minIntAux_le acc xs) (int_le_of_not_lt hge)
      | inr h2 => exact minIntAux_le_mem acc xs h2

theorem minInt_le_mem {xs : List Int} {v : Int} (h : Mem v xs) : minInt xs ≤ v := by
  cases xs with
  | nil => exact nomatch h
  | cons x xs =>
    cases mem_cons_elim h with
    | inl e => rw [e]; exact minIntAux_le x xs
    | inr h2 => exact minIntAux_le_mem x xs h2

theorem mem_map_lo {i : Nat} {x : TrackedVal} {xs : List TrackedVal} (h : AtIdx xs i x) :
    Mem x.lo (xs.map TrackedVal.lo) := by
  induction h with
  | zero => exact Mem.head
  | succ _ ih => exact Mem.tail ih

/-- What a boundary document's ends satisfy: neither test decides it. -/
theorem boundary_ends {k : Nat} (hk : 0 < k) {scores : List TrackedVal} {i : Nat}
    {x : TrackedVal} (hat : AtIdx scores i x) (hb : Mem i (certifyTopK k scores).boundary) :
    cnt (fun y : TrackedVal => decide (x.hi < y.lo)) scores < k ∧
      k + 1 ≤ cnt (fun y : TrackedVal => decide (x.lo ≤ y.hi)) scores := by
  have hcert : certifyTopK k scores =
      certifyTopKWithThresholds k
        (listLast 0 (topDescAux k [] (scores.map TrackedVal.lo)))
        (if _ : scores.length ≤ k then minInt (scores.map TrackedVal.lo) - 1
          else listLast 0 (topDescAux (k + 1) [] (scores.map TrackedVal.hi)))
        scores := by
    cases k with
    | zero => exact absurd hk (Nat.lt_irrefl 0)
    | succ k' =>
      cases scores with
      | nil => cases hat
      | cons _ _ => rfl
  rw [hcert] at hb
  have hb2 : Mem (0 + i) (boundaryAux (listLast 0 (topDescAux k [] (scores.map TrackedVal.lo)))
      (if _ : scores.length ≤ k then minInt (scores.map TrackedVal.lo) - 1
        else listLast 0 (topDescAux (k + 1) [] (scores.map TrackedVal.hi)))
      (if _ : k ≤ countLoGe (listLast 0 (topDescAux k [] (scores.map TrackedVal.lo))) scores
        then true else false)
      (if _ : countHiGt (if _ : scores.length ≤ k then minInt (scores.map TrackedVal.lo) - 1
        else listLast 0 (topDescAux (k + 1) [] (scores.map TrackedVal.hi))) scores ≤ k
        then true else false) 0 scores) := by
    rw [Nat.zero_add]; exact hb
  rw [boundary_pick] at hb2
  have hp := mem_pick hat hb2
  cases (inferInstance : Decidable (scores.length ≤ k)) with
  | isTrue hle =>
    rw [dite_eq_left hle] at hp
    have hs : countHiGt (minInt (scores.map TrackedVal.lo) - 1) scores ≤ k := by
      rw [countHiGt_eq _ 0]
      exact Nat.le_trans (cnt_le_length _ _) (by rw [enumFrom_length]; exact hle)
    rw [dite_eq_left hs] at hp
    have hwin : isWin true (minInt (scores.map TrackedVal.lo) - 1) (0 + i, x) = true := by
      refine decide_eq_true (int_lt_of_lt_of_le ?_ (minInt_le_mem (mem_map_lo hat)))
      change minInt (scores.map TrackedVal.lo) - 1 + 1 ≤ minInt (scores.map TrackedVal.lo)
      rw [int_sub_add_cancel]
      exact int_le_refl _
    unfold isBoundary at hp
    rw [hwin] at hp
    exact Bool.noConfusion hp
  | isFalse hle =>
    rw [dite_eq_right hle] at hp
    have hlt : k + 1 ≤ scores.length := Nat.lt_of_not_le hle
    have kt := topDesc_isKth hk (scores.map TrackedVal.lo)
      (by rw [map_length]; exact Nat.le_trans (Nat.le_succ k) hlt)
    have ks := topDesc_isKth (Nat.succ_pos k) (scores.map TrackedVal.hi)
      (by rw [map_length]; exact hlt)
    generalize listLast 0 (topDescAux k [] (scores.map TrackedVal.lo)) = tau at kt hp
    generalize listLast 0 (topDescAux (k + 1) [] (scores.map TrackedVal.hi)) = sigma at ks hp
    have ht : k ≤ countLoGe tau scores := by
      rw [countLoGe_eq tau 0, ← cnt_los]; exact kt.1
    have hs : countHiGt sigma scores ≤ k := by
      rw [countHiGt_eq sigma 0]
      refine Nat.le_of_lt_succ (Nat.lt_of_le_of_lt ?_ (ks.2 (sigma + 1) (int_lt_add_one sigma)))
      change cnt (hiGt sigma) (enumFrom 0 scores) ≤ cnt (geB (sigma + 1)) (scores.map TrackedVal.hi)
      rw [cnt_his _ 0]
      exact cnt_mono (fun y hy => geB_true (of_decide_eq_true hy : sigma < y.2.hi)) _
    rw [dite_eq_left ht, dite_eq_left hs] at hp
    have h1 : ¬ sigma < x.lo := fun h => by
      have hw : isWin true sigma (0 + i, x) = true := decide_eq_true h
      unfold isBoundary at hp
      rw [hw] at hp
      exact Bool.noConfusion hp
    have h2 : ¬ x.hi < tau := fun h => by
      have hw : isWin true sigma (0 + i, x) = false := decide_eq_false h1
      have hq : (!isWin true sigma (0 + i, x) && !(true && decide (x.hi < tau))) = true := hp
      rw [hw, decide_eq_true h] at hq
      exact Bool.noConfusion hq
    constructor
    · have h3 := kt.2 (x.hi + 1) (int_lt_of_le_of_lt (int_le_of_not_lt h2) (int_lt_add_one x.hi))
      refine Nat.lt_of_le_of_lt ?_ h3
      change _ ≤ cnt (geB (x.hi + 1)) (scores.map TrackedVal.lo)
      rw [cnt_map]
      exact cnt_mono (fun y hy => geB_true (of_decide_eq_true hy : x.hi < y.lo)) _
    · refine Nat.le_trans ks.1 ?_
      change cnt (geB sigma) (scores.map TrackedVal.hi) ≤ _
      rw [cnt_map]
      exact cnt_mono (fun y hy =>
        decide_eq_true (int_le_trans (int_le_of_not_lt h1) (of_decide_eq_true hy))) _

/-- Exact scores within the intervals under which a boundary document is in the top `k`. -/
theorem boundary_may_win (k : Nat) (hk : 0 < k) (scores : List TrackedVal) (i : Nat)
    (x : TrackedVal) (hat : AtIdx scores i x) (hb : Mem i (certifyTopK k scores).boundary) :
    ∃ trues t, PointwiseContains scores trues ∧ AtIdx trues i t ∧ countTrueGt t trues < k := by
  refine ⟨mixAt TrackedVal.hi TrackedVal.lo i scores, x.hi,
    mixAt_contains TrackedVal.contains_hi TrackedVal.contains_lo i scores, mixAt_at _ _ hat, ?_⟩
  rw [countTrueGt_cnt]
  exact Nat.lt_of_le_of_lt (cnt_mixAt_le (fun y => decide (x.hi < y)) _ _ hat
    (decide_eq_false (int_lt_irrefl _))) (boundary_ends hk hat hb).1

/-- Exact scores within the intervals under which `k + 1` documents, itself included, are at or
    above a boundary document. -/
theorem boundary_may_lose (k : Nat) (hk : 0 < k) (scores : List TrackedVal) (i : Nat)
    (x : TrackedVal) (hat : AtIdx scores i x) (hb : Mem i (certifyTopK k scores).boundary) :
    ∃ trues t, PointwiseContains scores trues ∧ AtIdx trues i t ∧
      k + 1 ≤ countTrueGe t trues := by
  refine ⟨mixAt TrackedVal.lo TrackedVal.hi i scores, x.lo,
    mixAt_contains TrackedVal.contains_lo TrackedVal.contains_hi i scores, mixAt_at _ _ hat, ?_⟩
  rw [countTrueGe_cnt]
  exact Nat.le_trans (boundary_ends hk hat hb).2
    (le_cnt_mixAt (fun y => decide (x.lo ≤ y)) _ _ hat (decide_eq_true (int_le_refl _)))

end Ultrafine
