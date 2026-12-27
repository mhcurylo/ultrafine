namespace Ultrafine

/-! ## Segmented masked top-k

A search scans the store as parts (Main, Delta parts), each with the slot number of its first
row, into one bounded top-k accumulator, skipping slots the deletion mask marks dead. Proved
here: the result is the top `k` of the masked keys of all slots, whatever order the parts are
scanned in (the engine scans the largest part first).

Keys are `Nat` in descending order of preference. The engine's key is the integer score with
a tie-break, the record id in a store and the slot in a bare index, so keys are distinct and a
top-k list is the same set of slots.
`insDesc` keeps the first-inserted of equal keys first, which the theorems do not rely on.

Rust: `StreamingTopK` (`rust/src/engine/certify.rs`), the segmented scan in
`rust/src/engine/scan.rs` and `rust/src/engine/segments.rs`, `ScoreMap::push_range_masked` (`rust/src/engine/metric.rs`).
-/

/-- Insert `x` before the first element below it. -/
def insDesc (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if _ : y < x then x :: y :: ys else y :: insDesc x ys

def insAll : List Nat → List Nat → List Nat
  | [], l => l
  | x :: xs, l => insDesc x (insAll xs l)

/-- The `k` largest keys of `xs`, in descending order. -/
def topK (k : Nat) (xs : List Nat) : List Nat := (insAll xs []).take k

/-- Push `xs` in order into an accumulator that keeps its `k` largest keys. -/
def scanK (k : Nat) : List Nat → List Nat → List Nat
  | acc, [] => acc
  | acc, x :: xs => scanK k ((insDesc x acc).take k) xs

/-- The keys of the slots `i, i+1, …` holding `xs` that `dead` does not mark. -/
def maskFrom (dead : Nat → Bool) : Nat → List Nat → List Nat
  | _, [] => []
  | i, x :: xs =>
    match dead i with
    | true => maskFrom dead (i + 1) xs
    | false => x :: maskFrom dead (i + 1) xs

/-- Parts are `(first slot, keys)`. -/
def maskParts (dead : Nat → Bool) : List (Nat × List Nat) → List Nat
  | [] => []
  | p :: ps => maskFrom dead p.1 p.2 ++ maskParts dead ps

def scanParts (k : Nat) (dead : Nat → Bool) : List Nat → List (Nat × List Nat) → List Nat
  | acc, [] => acc
  | acc, p :: ps => scanParts k dead (scanK k acc (maskFrom dead p.1 p.2)) ps

/-- Segments stored one after the other from slot `i`. -/
def layout : Nat → List (List Nat) → List (Nat × List Nat)
  | _, [] => []
  | i, s :: ss => (i, s) :: layout (i + s.length) ss

def concatAll : List (List Nat) → List Nat
  | [] => []
  | s :: ss => s ++ concatAll ss

theorem insDesc_lt {x y : Nat} (t : List Nat) (h : y < x) :
    insDesc x (y :: t) = x :: y :: t := dite_eq_left h

theorem insDesc_ge {x y : Nat} (t : List Nat) (h : ¬ y < x) :
    insDesc x (y :: t) = y :: insDesc x t := dite_eq_right h

theorem insDesc_swap2 (x y : Nat) (t : List Nat) :
    (if _ : y < x then x :: y :: t else y :: x :: t) =
      (if _ : x < y then y :: x :: t else x :: y :: t) := by
  cases Nat.lt_or_ge y x with
  | inl hyx => rw [dite_eq_left hyx, dite_eq_right (Nat.lt_asymm hyx)]
  | inr hxy =>
    cases Nat.lt_or_ge x y with
    | inl hlt => rw [dite_eq_right (Nat.not_lt_of_le hxy), dite_eq_left hlt]
    | inr hge =>
      have heq : x = y := Nat.le_antisymm hxy hge
      subst heq
      rfl

theorem insDesc_comm (x y : Nat) (l : List Nat) :
    insDesc x (insDesc y l) = insDesc y (insDesc x l) := by
  induction l with
  | nil => exact insDesc_swap2 x y []
  | cons z zs ih =>
    cases Nat.lt_or_ge z y with
    | inl hzy =>
      cases Nat.lt_or_ge z x with
      | inl hzx =>
        rw [insDesc_lt zs hzy, insDesc_lt zs hzx]
        cases Nat.lt_or_ge y x with
        | inl hyx =>
          rw [insDesc_lt (z :: zs) hyx, insDesc_ge (z :: zs) (Nat.lt_asymm hyx),
            insDesc_lt zs hzy]
        | inr hxy =>
          cases Nat.lt_or_ge x y with
          | inl hlt =>
            rw [insDesc_ge (z :: zs) (Nat.not_lt_of_le hxy), insDesc_lt (z :: zs) hlt,
              insDesc_lt zs hzx]
          | inr hge =>
            have heq : x = y := Nat.le_antisymm hxy hge
            subst heq
            rfl
      | inr hxz =>
        have hnyx : ¬ y < x := Nat.lt_asymm (Nat.lt_of_le_of_lt hxz hzy)
        have hnzx : ¬ z < x := Nat.not_lt_of_le hxz
        rw [insDesc_lt zs hzy, insDesc_ge (z :: zs) hnyx, insDesc_ge zs hnzx,
          insDesc_lt (insDesc x zs) hzy]
    | inr hyz =>
      have hnzy : ¬ z < y := Nat.not_lt_of_le hyz
      cases Nat.lt_or_ge z x with
      | inl hzx =>
        have hnxy : ¬ x < y := Nat.lt_asymm (Nat.lt_of_le_of_lt hyz hzx)
        rw [insDesc_ge zs hnzy, insDesc_lt zs hzx, insDesc_ge (z :: zs) hnxy,
          insDesc_lt (insDesc y zs) hzx, insDesc_ge zs hnzy]
      | inr hxz =>
        have hnzx : ¬ z < x := Nat.not_lt_of_le hxz
        rw [insDesc_ge zs hnzy, insDesc_ge (insDesc y zs) hnzx, insDesc_ge zs hnzx,
          insDesc_ge (insDesc x zs) hnzy, ih]

theorem insDesc_insAll (x : Nat) (b l : List Nat) :
    insDesc x (insAll b l) = insAll b (insDesc x l) := by
  induction b with
  | nil => rfl
  | cons y b ih =>
    change insDesc x (insDesc y (insAll b l)) = insDesc y (insAll b (insDesc x l))
    rw [insDesc_comm, ih]

theorem insAll_comm (a b l : List Nat) :
    insAll a (insAll b l) = insAll b (insAll a l) := by
  induction a with
  | nil => rfl
  | cons x a ih =>
    change insDesc x (insAll a (insAll b l)) = insAll b (insDesc x (insAll a l))
    rw [ih, insDesc_insAll]

theorem insAll_append (a b l : List Nat) : insAll (a ++ b) l = insAll a (insAll b l) := by
  induction a with
  | nil => rfl
  | cons x a ih =>
    change insDesc x (insAll (a ++ b) l) = insDesc x (insAll a (insAll b l))
    rw [ih]

theorem take_take_self (k : Nat) (l : List Nat) : (l.take k).take k = l.take k := by
  induction k generalizing l with
  | zero => rfl
  | succ j ih =>
    cases l with
    | nil => rfl
    | cons a as =>
      change a :: (as.take j).take j = a :: as.take j
      rw [ih]

theorem take_take_succ (j : Nat) (l : List Nat) : (l.take (j + 1)).take j = l.take j := by
  induction j generalizing l with
  | zero => rfl
  | succ j ih =>
    cases l with
    | nil => rfl
    | cons a as =>
      change a :: (as.take (j + 1)).take j = a :: as.take j
      rw [ih]

/-- Keys past position `k` never move into the first `k` by an insertion. -/
theorem take_insDesc (k x : Nat) (l : List Nat) :
    (insDesc x l).take k = (insDesc x (l.take k)).take k := by
  induction k generalizing l with
  | zero => rfl
  | succ j ih =>
    cases l with
    | nil => rfl
    | cons y ys =>
      change (insDesc x (y :: ys)).take (j + 1) = (insDesc x (y :: ys.take j)).take (j + 1)
      cases Nat.lt_or_ge y x with
      | inl h =>
        rw [insDesc_lt ys h, insDesc_lt (ys.take j) h]
        change x :: (y :: ys).take j = x :: (y :: ys.take j).take j
        cases j with
        | zero => rfl
        | succ i =>
          change x :: y :: ys.take i = x :: y :: (ys.take (i + 1)).take i
          rw [take_take_succ]
      | inr h =>
        have hn : ¬ y < x := Nat.not_lt_of_le h
        rw [insDesc_ge ys hn, insDesc_ge (ys.take j) hn]
        change y :: (insDesc x ys).take j = y :: (insDesc x (ys.take j)).take j
        rw [ih]

theorem take_insAll (k : Nat) (a l : List Nat) :
    (insAll a l).take k = (insAll a (l.take k)).take k := by
  induction a with
  | nil => exact Eq.symm (take_take_self k l)
  | cons x a ih =>
    change (insDesc x (insAll a l)).take k = (insDesc x (insAll a (l.take k))).take k
    rw [take_insDesc, ih, ← take_insDesc]

/-- The bounded accumulator keeps the top `k` of everything pushed into it. -/
theorem scanK_eq (k : Nat) (xs : List Nat) :
    ∀ acc : List Nat, acc.take k = acc → scanK k acc xs = (insAll xs acc).take k := by
  induction xs with
  | nil => intro acc h; exact Eq.symm h
  | cons x xs ih =>
    intro acc _
    change scanK k ((insDesc x acc).take k) xs = (insDesc x (insAll xs acc)).take k
    rw [ih _ (take_take_self k _), ← take_insAll, insDesc_insAll]

theorem mask_append (dead : Nat → Bool) (xs ys : List Nat) :
    ∀ i, maskFrom dead i (xs ++ ys) =
      maskFrom dead i xs ++ maskFrom dead (i + xs.length) ys := by
  induction xs with
  | nil => intro i; rfl
  | cons x xs ih =>
    intro i
    have hlen : i + (x :: xs).length = i + 1 + xs.length := by
      change i + (xs.length + 1) = i + 1 + xs.length
      rw [Nat.add_assoc, Nat.add_comm 1]
    rw [hlen]
    change (match dead i with
      | true => maskFrom dead (i + 1) (xs ++ ys)
      | false => x :: maskFrom dead (i + 1) (xs ++ ys)) =
      (match dead i with
      | true => maskFrom dead (i + 1) xs
      | false => x :: maskFrom dead (i + 1) xs) ++ maskFrom dead (i + 1 + xs.length) ys
    cases dead i with
    | true => exact ih (i + 1)
    | false =>
      change x :: maskFrom dead (i + 1) (xs ++ ys) =
        x :: (maskFrom dead (i + 1) xs ++ maskFrom dead (i + 1 + xs.length) ys)
      rw [ih (i + 1)]

theorem scanParts_eq (k : Nat) (dead : Nat → Bool) (ps : List (Nat × List Nat)) :
    ∀ acc : List Nat, acc.take k = acc →
      scanParts k dead acc ps = (insAll (maskParts dead ps) acc).take k := by
  induction ps with
  | nil => intro acc h; exact Eq.symm h
  | cons p ps ih =>
    intro acc h
    change scanParts k dead (scanK k acc (maskFrom dead p.1 p.2)) ps =
      (insAll (maskFrom dead p.1 p.2 ++ maskParts dead ps) acc).take k
    rw [scanK_eq k _ acc h, ih _ (take_take_self k _), ← take_insAll, insAll_comm,
      insAll_append]

/-- Scanning two parts in either order gives the same top `k`. -/
theorem scanParts_swap (k : Nat) (dead : Nat → Bool) (p q : Nat × List Nat)
    (ps : List (Nat × List Nat)) (acc : List Nat) (h : acc.take k = acc) :
    scanParts k dead acc (p :: q :: ps) = scanParts k dead acc (q :: p :: ps) := by
  rw [scanParts_eq k dead _ acc h, scanParts_eq k dead _ acc h]
  change (insAll (maskFrom dead p.1 p.2 ++ (maskFrom dead q.1 q.2 ++ maskParts dead ps))
      acc).take k =
    (insAll (maskFrom dead q.1 q.2 ++ (maskFrom dead p.1 p.2 ++ maskParts dead ps)) acc).take k
  rw [insAll_append, insAll_append, insAll_append, insAll_append, insAll_comm]

theorem maskParts_layout (dead : Nat → Bool) (segs : List (List Nat)) :
    ∀ i, maskParts dead (layout i segs) = maskFrom dead i (concatAll segs) := by
  induction segs with
  | nil => intro i; rfl
  | cons s ss ih =>
    intro i
    change maskFrom dead i s ++ maskParts dead (layout (i + s.length) ss) =
      maskFrom dead i (s ++ concatAll ss)
    rw [ih, mask_append]

/-- A masked scan of contiguous segments, part by part into one bounded accumulator, returns
    the top `k` of the masked keys of the whole store. -/
theorem segmented_topK (k : Nat) (dead : Nat → Bool) (segs : List (List Nat)) :
    scanParts k dead [] (layout 0 segs) = topK k (maskFrom dead 0 (concatAll segs)) := by
  have h0 : ([] : List Nat).take k = [] := by cases k <;> rfl
  rw [scanParts_eq k dead _ [] h0, maskParts_layout]
  rfl

end Ultrafine
