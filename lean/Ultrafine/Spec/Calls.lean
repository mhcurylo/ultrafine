import Ultrafine.Spec.Wal
import Ultrafine.Wal.Calls

/-!
# Spec: crash-atomic API calls

One API call writes its ops as consecutive WAL frames, and only the last frame carries the
call-end flag. A crash keeps a prefix of the frames. Recovery keeps everything up to the last
call-end flag and drops the rest. Frames are modelled as `(op, isCallEnd)`. A crash at frame
granularity is `take k`.

Rust: `CALL_END` (`rust/src/disk/wal/frame.rs`) and the `whole` cut in `scan_wal`
(`rust/src/disk/wal/replay.rs`). Out of scope: byte-level truncation inside a frame (caught by CRC
in `scan_wal`), and acknowledging a call only after its frames are durable (`GroupCommit`).
-/

namespace Ultrafine.Spec

/-! ## Encoding -/

/-- Flag the last op of one call. An empty call encodes to nothing. -/
example {α : Type} : markCall ([] : List α) = [] := rfl
example {α : Type} (a : α) : markCall [a] = [(a, true)] := rfl
example {α : Type} (a b : α) (t : List α) :
    markCall (a :: b :: t) = (a, false) :: markCall (b :: t) := rfl

example {α : Type} : encodeCalls ([] : List (List α)) = [] := rfl
example {α : Type} (c : List α) (cs : List (List α)) :
    encodeCalls (c :: cs) = markCall c ++ encodeCalls cs := rfl

example {α : Type} : joinCalls ([] : List (List α)) = [] := rfl
example {α : Type} (c : List α) (cs : List (List α)) :
    joinCalls (c :: cs) = c ++ joinCalls cs := rfl

/-! ## Recovery

`pend` buffers the ops of the call in progress. A flagged frame releases the buffer. If the
input ends without a flag, the buffer is dropped.
-/

example {α : Type} (pend : List α) : recoverWhole [] pend = [] := rfl
example {α : Type} (a : α) (rest : List (α × Bool)) (pend : List α) :
    recoverWhole ((a, true) :: rest) pend = (pend ++ [a]) ++ recoverWhole rest [] := rfl
example {α : Type} (a : α) (rest : List (α × Bool)) (pend : List α) :
    recoverWhole ((a, false) :: rest) pend = recoverWhole rest (pend ++ [a]) := rfl

/-! ## Whole calls: how many leading calls lie within the first `k` frames -/

example {α : Type} (k : Nat) : wholeCalls k ([] : List (List α)) = 0 := rfl
example {α : Type} (k : Nat) (c : List α) (cs : List (List α)) :
    wholeCalls k (c :: cs) =
      if _ : c.length ≤ k then wholeCalls (k - c.length) cs + 1 else 0 := rfl

/-! ## Headline theorems

`calls_recover_all`, `calls_torn_dropped` and `calls_torn_replay` require every call to be
non-empty. The last two say only that some number of whole calls is recovered; `calls_torn_exact`
says which.
-/

/-- No crash: recovery returns every op of every call, in order. -/
theorem calls_recover_all {α : Type} :
    ∀ (cs : List (List α)), (∀ c ∈ cs, c ≠ []) → recoverWhole (encodeCalls cs) [] = joinCalls cs :=
  recover_encode

/-- Crash after any frame `k`: recovery returns exactly the ops of the first `n` calls, for
    some `n`. It never returns part of a call. -/
theorem calls_torn_dropped {α : Type} :
    ∀ (cs : List (List α)), (∀ c ∈ cs, c ≠ []) → ∀ (k : Nat),
      ∃ n, recoverWhole ((encodeCalls cs).take k) [] = joinCalls (cs.take n) :=
  torn_call_dropped

/-- The recovered store is the store after applying the first `n` whole calls. -/
theorem calls_torn_replay {Id Vec Pl : Type} [DecidableEq Id] (s : WalStore Id Vec Pl)
    (cs : List (List (WalOp Id Vec Pl))) (h : ∀ c ∈ cs, c ≠ []) (k : Nat) :
    ∃ n, replay s (recoverWhole ((encodeCalls cs).take k) []) = replay s (joinCalls (cs.take n)) :=
  torn_call_replay s cs h k

/-- Crash after any frame `k`: recovery returns the ops of exactly the calls whose frames all lie
    within the first `k`. -/
theorem calls_torn_exact {α : Type} (cs : List (List α)) (k : Nat) :
    recoverWhole ((encodeCalls cs).take k) [] = joinCalls (cs.take (wholeCalls k cs)) :=
  torn_call_exact cs k

/-- If the frames of the first `n` calls lie within the `k` that a crash kept, those calls are
    recovered. So a call acknowledged after its frames are durable is never lost. -/
theorem calls_durable_survive {α : Type} (cs : List (List α)) (n k : Nat) (hn : n ≤ cs.length)
    (hk : (encodeCalls (cs.take n)).length ≤ k) : n ≤ wholeCalls k cs :=
  whole_calls_survive cs n k hn hk

end Ultrafine.Spec
