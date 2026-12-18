import Ultrafine.Spec.Wal
import Ultrafine.Wal.Calls

/-!
# Spec: crash-atomic API calls

One API call writes its ops as consecutive WAL frames, and only the last frame carries the
call-end flag. A crash keeps a prefix of the frames. Recovery keeps everything up to the last
call-end flag and drops the rest. Frames are modelled as `(op, isCallEnd)`. A crash at frame
granularity is `take k`.

Rust: `CALL_END` (`rust/src/disk/wal/frame.rs`) and the `whole` cut in `replay_wal_with`
(`rust/src/disk/wal/replay.rs`). Out of scope:
byte-level truncation inside a frame (caught by CRC, `rust/src/disk/wal/replay.rs`), and acknowledging a
call only after its frames are durable (`GroupCommit`).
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

/-! ## Headline theorems

All three require every call to be non-empty. An empty call writes no frame, so it cannot be
recovered as a call.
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

end Ultrafine.Spec
