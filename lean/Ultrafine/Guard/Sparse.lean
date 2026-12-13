/-
Roadmap 12: soundness of block-max pruning for exact sparse retrieval (zero axioms).

Model (mirrors `rust/src/sparse.rs`): a query is a list of integer term weights `q_j`; a doc's
row, aligned to the query's terms, is `w_j` (`0` for a term the doc lacks); a window's block
table gives, per term, `m_j = max_w[window, j]`, the maximum weight of that term over the
window's docs, built incrementally (`Postings::push`: `b.max_w = max(b.max_w, w)`).

* `le_blockMax`: every weight pushed into a block is `≤` the block's running maximum.
* `block_bound_sound`: `w ≤ m` pointwise ⇒ `Σ q_j·w_j ≤ Σ q_j·m_j` (the window bound).
* `window_prune_sound`: a window whose bound is strictly below the current k-th score holds
  no doc that can displace the k-th under (score desc, tie key asc), whatever its key (slot or
  record id); a tie on the bound is *not* pruned, because an equal score with a smaller key would
  win.
* `descending_prune_sound`: windows are visited in non-increasing bound order, so once one is
  pruned every later one is too (the scan may stop).
-/

namespace Ultrafine

/-- `max`, as `Postings::push` updates a block's `max_w`. -/
def natMax (a b : Nat) : Nat := if a ≤ b then b else a

-- Own proofs: core's `Nat.le_max_left` / `Nat.le_max_right` pull in `propext`.
theorem natMax_ge_left (a b : Nat) : a ≤ natMax a b := by
  unfold natMax
  cases Nat.decLe a b with
  | isTrue h => exact h
  | isFalse _ => exact Nat.le_refl a

theorem natMax_ge_right (a b : Nat) : b ≤ natMax a b := by
  unfold natMax
  cases Nat.decLe a b with
  | isTrue _ => exact Nat.le_refl b
  | isFalse h => exact Nat.le_of_lt (Nat.gt_of_not_le h)

/-- Running maximum of the weights pushed into one block (`Postings::push`). -/
def blockMax : List Nat → Nat
  | [] => 0
  | w :: ws => natMax w (blockMax ws)

theorem le_blockMax {x : Nat} : ∀ {l : List Nat}, x ∈ l → x ≤ blockMax l
  | _ :: _, .head _ => natMax_ge_left _ _
  | _ :: _, .tail _ h => Nat.le_trans (le_blockMax h) (natMax_ge_right _ _)

/-- Exact sparse score `Σ q_j · w_j` over aligned term lists. -/
def sparseDot : List Nat → List Nat → Nat
  | [], _ => 0
  | _ :: _, [] => 0
  | q :: qs, w :: ws => q * w + sparseDot qs ws

/-- Pointwise `≤` of two aligned lists of equal length. -/
def PointwiseLe : List Nat → List Nat → Prop
  | [], [] => True
  | [], _ :: _ => False
  | _ :: _, [] => False
  | a :: as, b :: bs => a ≤ b ∧ PointwiseLe as bs

theorem block_bound_sound :
    ∀ (q w m : List Nat), PointwiseLe w m → sparseDot q w ≤ sparseDot q m
  | [], _, _, _ => Nat.le_refl 0
  | _ :: _, [], [], _ => Nat.le_refl 0
  | q :: qs, _ :: ws, _ :: ms, ⟨h, hs⟩ =>
    Nat.add_le_add (Nat.mul_le_mul_left q h) (block_bound_sound qs ws ms hs)

/-- `(s, i)` ranks strictly before `(t, j)` under (score desc, tie key asc), for any strict
order `lt` on tie keys: the slot in `SparseIndex::search`, the record id in the store (16c). -/
def RanksBefore {κ : Type} (lt : κ → κ → Prop) (s : Nat) (i : κ) (t : Nat) (j : κ) : Prop :=
  t < s ∨ (s = t ∧ lt i j)

theorem window_prune_sound {κ : Type} {lt : κ → κ → Prop} {q w m : List Nat} {kth : Nat}
    {key kkey : κ} (h : PointwiseLe w m) (hb : sparseDot q m < kth) :
    ¬ RanksBefore lt (sparseDot q w) key kth kkey := by
  have hs : sparseDot q w < kth := Nat.lt_of_le_of_lt (block_bound_sound q w m h) hb
  intro hr
  cases hr with
  | inl hlt => exact Nat.lt_asymm hs hlt
  | inr heq => exact Nat.lt_irrefl kth (heq.1 ▸ hs)

/-- 16d: a window holding any score `≥ kth` (a member of the `k`-th score's tie class, or
better) has a bound `≥ kth`, so the strict stop rule (`bound < kth`) never skips it: the heap and
its tie store see the whole class. -/
theorem window_complete {q w m : List Nat} {kth : Nat} (h : PointwiseLe w m)
    (hs : kth ≤ sparseDot q w) : ¬ sparseDot q m < kth :=
  Nat.not_lt_of_le (Nat.le_trans hs (block_bound_sound q w m h))

/-- Bounds popped in non-increasing order: once `b < kth`, every later `b' ≤ b` prunes too. -/
theorem descending_prune_sound {b b' kth : Nat} (hle : b' ≤ b) (hb : b < kth) : b' < kth :=
  Nat.lt_of_le_of_lt hle hb

end Ultrafine
