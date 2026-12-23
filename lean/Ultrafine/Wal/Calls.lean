/-
Crash-atomic API calls in the WAL (zero axioms).

Model (mirrors `rust/src/disk/wal/`): one API call appends its ops as consecutive frames in one
write; only the last frame carries the call-end flag (`CALL_END`, the high bit of `op_tag`).
A crash keeps an arbitrary byte prefix of the file; at frame granularity that is
`(encode calls).take k` for some `k`. Replay keeps the frames up to the last call-end flag and
drops the rest (`scan_wal`: the `whole` cut).

* `recover_encode`: with no crash, recovery returns every op of every call, in order.
* `torn_call_dropped`: after any crash cut `k`, recovery returns exactly the ops of the first
  `n` whole calls for some `n`, never part of a call. With `replay_append` (`Wal/Model.lean`), the
  recovered state is the sequential application of those `n` calls.
* `torn_call_exact`: that `n` is `wholeCalls k`, the number of calls that lie within the cut.
* `whole_calls_survive`: calls whose frames lie within the cut are recovered. `GroupCommit`
  acknowledges a call only once `durable ≥` its last seq, and durable frames are a prefix of the
  file, so every acknowledged call is among them.
-/

import Ultrafine.Arith.Nat
import Ultrafine.Wal.Model

namespace Ultrafine

/-- Own `List.append_assoc` (keeps the proofs free of `propext`). -/
theorem list_append_assoc {α : Type} : ∀ (a b c : List α), (a ++ b) ++ c = a ++ (b ++ c)
  | [], _, _ => rfl
  | x :: xs, b, c => congrArg (List.cons x) (list_append_assoc xs b c)

/-- Frames of one call: every op unflagged except the last (`encode_frame_into(.., call_end)`). -/
def markCall {α : Type} : List α → List (α × Bool)
  | [] => []
  | [a] => [(a, true)]
  | a :: b :: t => (a, false) :: markCall (b :: t)

/-- The WAL frames of a sequence of calls (each call is one `append_batch`). -/
def encodeCalls {α : Type} : List (List α) → List (α × Bool)
  | [] => []
  | c :: cs => markCall c ++ encodeCalls cs

/-- All ops of the calls, in order. -/
def joinCalls {α : Type} : List (List α) → List α
  | [] => []
  | c :: cs => c ++ joinCalls cs

/-- Replay's whole-call cut: `pend` holds the ops of the call in progress; they are emitted
only when its call-end frame arrives, and dropped if the frames run out first. -/
def recoverWhole {α : Type} : List (α × Bool) → List α → List α
  | [], _ => []
  | (a, true) :: rest, pend => (pend ++ [a]) ++ recoverWhole rest []
  | (a, false) :: rest, pend => recoverWhole rest (pend ++ [a])

/-- Recovering past one whole call emits it (after the pending ops) and continues. -/
theorem recover_markCall {α : Type} :
    ∀ (c : List α), c ≠ [] → ∀ (rest : List (α × Bool)) (pend : List α),
      recoverWhole (markCall c ++ rest) pend = pend ++ (c ++ recoverWhole rest [])
  | [], h, _, _ => absurd rfl h
  | [a], _, rest, pend => list_append_assoc pend [a] (recoverWhole rest [])
  | a :: b :: t, _, rest, pend => by
    show recoverWhole (markCall (b :: t) ++ rest) (pend ++ [a]) = _
    rw [recover_markCall (b :: t) (fun h => nomatch h) rest (pend ++ [a]),
      list_append_assoc pend [a]]
    rfl

/-- No crash: recovery returns every op of every (non-empty) call. -/
theorem recover_encode {α : Type} :
    ∀ (cs : List (List α)), (∀ c ∈ cs, c ≠ []) → recoverWhole (encodeCalls cs) [] = joinCalls cs
  | [], _ => rfl
  | c :: cs, h => by
    show recoverWhole (markCall c ++ encodeCalls cs) [] = c ++ joinCalls cs
    rw [recover_markCall c (h c (.head _)) (encodeCalls cs) [],
      recover_encode cs (fun d hd => h d (.tail _ hd))]
    rfl

/-- A crash cut inside or after one call: either nothing of it is emitted, or all of it,
followed by the recovery of a cut of the rest. -/
theorem recover_cut_markCall {α : Type} :
    ∀ (c : List α), c ≠ [] → ∀ (rest : List (α × Bool)) (pend : List α) (k : Nat),
      recoverWhole ((markCall c ++ rest).take k) pend = [] ∨
      ∃ k', recoverWhole ((markCall c ++ rest).take k) pend =
        pend ++ (c ++ recoverWhole (rest.take k') [])
  | [], h, _, _, _ => absurd rfl h
  | [_], _, _, _, 0 => Or.inl rfl
  | [a], _, rest, pend, k + 1 =>
    Or.inr ⟨k, list_append_assoc pend [a] (recoverWhole (rest.take k) [])⟩
  | _ :: _ :: _, _, _, _, 0 => Or.inl rfl
  | a :: b :: t, _, rest, pend, k + 1 => by
    show recoverWhole ((markCall (b :: t) ++ rest).take k) (pend ++ [a]) = [] ∨
      ∃ k', recoverWhole ((markCall (b :: t) ++ rest).take k) (pend ++ [a]) =
        pend ++ (a :: b :: t ++ recoverWhole (rest.take k') [])
    cases recover_cut_markCall (b :: t) (fun h => nomatch h) rest (pend ++ [a]) k with
    | inl h0 => exact Or.inl h0
    | inr hk =>
      cases hk with
      | intro k' hk' =>
        refine Or.inr ⟨k', ?_⟩
        rw [hk', list_append_assoc pend [a]]
        rfl

/-- Any crash cut recovers exactly the first `n` whole calls, for some `n`. -/
theorem torn_call_dropped {α : Type} :
    ∀ (cs : List (List α)), (∀ c ∈ cs, c ≠ []) → ∀ (k : Nat),
      ∃ n, recoverWhole ((encodeCalls cs).take k) [] = joinCalls (cs.take n)
  | [], _, k => ⟨0, by cases k <;> rfl⟩
  | c :: cs, h, k => by
    cases recover_cut_markCall c (h c (.head _)) (encodeCalls cs) [] k with
    | inl h0 => exact ⟨0, h0⟩
    | inr hk =>
      cases hk with
      | intro k' hk' =>
        cases torn_call_dropped cs (fun d hd => h d (.tail _ hd)) k' with
        | intro n hn =>
          refine ⟨n + 1, ?_⟩
          show recoverWhole ((markCall c ++ encodeCalls cs).take k) [] = c ++ joinCalls (cs.take n)
          rw [hk', hn]
          rfl

/-- The recovered state after any crash cut is the sequential replay of whole calls. -/
theorem torn_call_replay {Id Vec Pl : Type} [DecidableEq Id] (s : WalStore Id Vec Pl)
    (cs : List (List (WalOp Id Vec Pl))) (h : ∀ c ∈ cs, c ≠ []) (k : Nat) :
    ∃ n, replay s (recoverWhole ((encodeCalls cs).take k) []) = replay s (joinCalls (cs.take n)) :=
  match torn_call_dropped cs h k with
  | ⟨n, hn⟩ => ⟨n, by rw [hn]⟩

/-! ## Which calls survive -/

/-- How many leading calls lie wholly within the first `k` frames. -/
def wholeCalls {α : Type} : Nat → List (List α) → Nat
  | _, [] => 0
  | k, c :: cs => if _ : c.length ≤ k then wholeCalls (k - c.length) cs + 1 else 0

/-- A cut inside a call drops it and everything after it. -/
theorem recover_cut_short {α : Type} : ∀ (c : List α) (rest : List (α × Bool)) (pend : List α)
    (k : Nat), k < c.length → recoverWhole ((markCall c ++ rest).take k) pend = []
  | [], _, _, _, h => absurd h (Nat.not_lt_zero _)
  | [_], _, _, 0, _ => rfl
  | [_], _, _, k + 1, h => absurd (Nat.lt_of_succ_lt_succ h) (Nat.not_lt_zero k)
  | _ :: _ :: _, _, _, 0, _ => rfl
  | a :: b :: t, rest, pend, k + 1, h =>
    recover_cut_short (b :: t) rest (pend ++ [a]) k (Nat.lt_of_succ_lt_succ h)

/-- A cut at or after the end of a call keeps the call and cuts the rest. -/
theorem recover_cut_long {α : Type} : ∀ (c : List α), c ≠ [] → ∀ (rest : List (α × Bool))
    (pend : List α) (k : Nat), c.length ≤ k →
    recoverWhole ((markCall c ++ rest).take k) pend =
      pend ++ (c ++ recoverWhole (rest.take (k - c.length)) [])
  | [], h, _, _, _, _ => absurd rfl h
  | [_], _, _, _, 0, h => absurd h (Nat.not_succ_le_zero 0)
  | [a], _, rest, pend, k + 1, _ => list_append_assoc pend [a] (recoverWhole (rest.take k) [])
  | _ :: _ :: _, _, _, _, 0, h => absurd h (Nat.not_succ_le_zero _)
  | a :: b :: t, _, rest, pend, k + 1, h => by
    have ih := recover_cut_long (b :: t) (fun h => nomatch h) rest (pend ++ [a]) k
      (Nat.le_of_succ_le_succ h)
    have e : k + 1 - (a :: b :: t).length = k - (b :: t).length := Nat.succ_sub_succ_eq_sub _ _
    rw [e]
    exact ih.trans (list_append_assoc pend [a] _)

/-- A crash after `k` frames recovers exactly the calls that lie wholly within them. -/
theorem torn_call_exact {α : Type} : ∀ (cs : List (List α)) (k : Nat),
    recoverWhole ((encodeCalls cs).take k) [] = joinCalls (cs.take (wholeCalls k cs))
  | [], k => by cases k <;> rfl
  | [] :: cs, k => by
    have e : wholeCalls k ([] :: cs) = wholeCalls k cs + 1 := dite_eq_left (Nat.zero_le k)
    rw [e]
    exact torn_call_exact cs k
  | (a :: t) :: cs, k => by
    cases Nat.lt_or_ge k (a :: t).length with
    | inl h =>
      have e : wholeCalls k ((a :: t) :: cs) = 0 := dite_eq_right (Nat.not_le_of_gt h)
      rw [e]
      exact recover_cut_short (a :: t) (encodeCalls cs) [] k h
    | inr h =>
      have e : wholeCalls k ((a :: t) :: cs) = wholeCalls (k - (a :: t).length) cs + 1 :=
        dite_eq_left h
      rw [e]
      refine (recover_cut_long (a :: t) (fun h => nomatch h) (encodeCalls cs) [] k h).trans ?_
      rw [torn_call_exact cs (k - (a :: t).length)]
      rfl

theorem markCall_length {α : Type} : ∀ c : List α, (markCall c).length = c.length
  | [] => rfl
  | [_] => rfl
  | _ :: b :: t => congrArg (· + 1) (markCall_length (b :: t))

theorem append_length {α : Type} : ∀ a b : List α, (a ++ b).length = a.length + b.length
  | [], b => (Nat.zero_add b.length).symm
  | _ :: a, b => by
    change (a ++ b).length + 1 = a.length + 1 + b.length
    rw [append_length a b, Nat.add_assoc, Nat.add_assoc, Nat.add_comm b.length 1]

/-- The first `n` calls survive every crash that keeps their frames, so an acknowledged call,
    whose frames are durable, is recovered. -/
theorem whole_calls_survive {α : Type} : ∀ (cs : List (List α)) (n k : Nat), n ≤ cs.length →
    (encodeCalls (cs.take n)).length ≤ k → n ≤ wholeCalls k cs
  | _, 0, _, _, _ => Nat.zero_le _
  | [], _ + 1, _, h, _ => absurd h (Nat.not_succ_le_zero _)
  | c :: cs, n + 1, k, h, hk => by
    have hk2 : (markCall c ++ encodeCalls (cs.take n)).length ≤ k := hk
    rw [append_length, markCall_length] at hk2
    have h1 : c.length ≤ k := Nat.le_trans (Nat.le_add_right _ _) hk2
    have e : wholeCalls k (c :: cs) = wholeCalls (k - c.length) cs + 1 := dite_eq_left h1
    rw [e]
    refine Nat.succ_le_succ (whole_calls_survive cs n (k - c.length) (Nat.le_of_succ_le_succ h) ?_)
    have h2 := Nat.sub_le_sub_right hk2 c.length
    rw [Nat.add_comm, nat_add_sub_cancel] at h2
    exact h2

end Ultrafine
