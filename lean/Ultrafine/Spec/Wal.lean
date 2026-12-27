import Ultrafine.Wal.Live

/-!
# Spec: logical WAL store

The store is modelled as an append-only slot list. Upsert tombstones every slot holding the id
and appends a new live slot. Delete tombstones. Clear empties the store. Replay is a left fold
of ops over a starting store (an empty store, or a checkpoint). Vectors and payloads are
opaque types.

Two stores are interchangeable when `lookup` agrees on every id (`StoreEquiv`). The theorems
are stated per id, not as list equality, because compaction changes the slot layout.

Rust: `rust/src/disk/wal/` (ops, replay), `rust/src/store/` (checkpoint, `compact()`).
Differentially tested against `ultrafine-guard --mode wal-replay`
(`rust/tests/differential_lean.rs`). Out of scope: binary framing, CRCs, `fsync`, the
temp-file + rename protocol.
-/

namespace Ultrafine.Spec

/-! ## Ops and slots

```
inductive WalOp (Id Vec Pl : Type) where
  | upsert (id : Id) (vec : Vec) (pl : Pl)
  | delete (id : Id)
  | updatePayload (id : Id) (pl : Pl)
  | clear

inductive SlotEntry (Id Vec Pl : Type) where
  | live (id : Id) (vec : Vec) (pl : Pl)
  | tombstone

abbrev WalStore (Id Vec Pl : Type) := List (SlotEntry Id Vec Pl)
```
-/

example {Id Vec Pl : Type} : WalOp Id Vec Pl → Unit
  | .upsert (id : Id) (vec : Vec) (pl : Pl) => let _ := (id, vec, pl); ()
  | .delete (id : Id) => let _ := id; ()
  | .updatePayload (id : Id) (pl : Pl) => let _ := (id, pl); ()
  | .clear => ()

example {Id Vec Pl : Type} : SlotEntry Id Vec Pl → Unit
  | .live (id : Id) (vec : Vec) (pl : Pl) => let _ := (id, vec, pl); ()
  | .tombstone => ()

example (Id Vec Pl : Type) : WalStore Id Vec Pl = List (SlotEntry Id Vec Pl) := rfl

section
variable {Id Vec Pl : Type} [DecidableEq Id]

/-! ## Slot rewrites -/

/-- Tombstone every live slot holding `target`. -/
example (target : Id) : tombstoneId target ([] : WalStore Id Vec Pl) = [] := rfl
example (target k : Id) (v : Vec) (p : Pl) (rest : WalStore Id Vec Pl) :
    tombstoneId target (.live k v p :: rest) =
      (if _ : k = target then .tombstone else .live k v p) :: tombstoneId target rest := rfl
example (target : Id) (rest : WalStore Id Vec Pl) :
    tombstoneId target (.tombstone :: rest) = .tombstone :: tombstoneId target rest := rfl

/-- Replace the payload of every live slot holding `target`; the vector is kept. -/
example (target : Id) (pl : Pl) : setPayload target pl ([] : WalStore Id Vec Pl) = [] := rfl
example (target k : Id) (pl : Pl) (v : Vec) (p : Pl) (rest : WalStore Id Vec Pl) :
    setPayload target pl (.live k v p :: rest) =
      (if _ : k = target then .live k v pl else .live k v p) :: setPayload target pl rest := rfl
example (target : Id) (pl : Pl) (rest : WalStore Id Vec Pl) :
    setPayload target pl (.tombstone :: rest) = .tombstone :: setPayload target pl rest := rfl

/-! ## Applying ops -/

example (s : WalStore Id Vec Pl) (id : Id) (vec : Vec) (pl : Pl) :
    applyOp s (.upsert id vec pl) = tombstoneId id s ++ [.live id vec pl] := rfl
example (s : WalStore Id Vec Pl) (id : Id) :
    applyOp s (.delete id) = tombstoneId id s := rfl
/-- On an absent id this is a no-op (`updatePayload_absent_noop`). -/
example (s : WalStore Id Vec Pl) (id : Id) (pl : Pl) :
    applyOp s (.updatePayload id pl) = setPayload id pl s := rfl
example (s : WalStore Id Vec Pl) :
    applyOp s .clear = [] := rfl

example (s : WalStore Id Vec Pl) (log : List (WalOp Id Vec Pl)) :
    replay s log = log.foldl applyOp s := rfl

/-! ## Reading

`lookup` returns the last live slot holding the id. Replay keeps at most one (`wal_one_live`), so
"last" only matters for stores not built by `applyOp`.
-/

example (q : Id) : lookup ([] : WalStore Id Vec Pl) q = none := rfl
example (rest : WalStore Id Vec Pl) (q : Id) : lookup (.tombstone :: rest) q = lookup rest q :=
  rfl
example (k : Id) (v : Vec) (p : Pl) (rest : WalStore Id Vec Pl) (q : Id) :
    lookup (.live k v p :: rest) q =
      (match lookup rest q with
       | some r => some r
       | none => if _ : k = q then some (v, p) else none) := rfl

example (s1 s2 : WalStore Id Vec Pl) :
    StoreEquiv s1 s2 ↔ ∀ id : Id, lookup s1 id = lookup s2 id := Iff.rfl

/-- No id has two live slots. -/
example : OneLive ([] : WalStore Id Vec Pl) = True := rfl
example (rest : WalStore Id Vec Pl) : OneLive (.tombstone :: rest) = OneLive rest := rfl
example (k : Id) (v : Vec) (p : Pl) (rest : WalStore Id Vec Pl) :
    OneLive (.live k v p :: rest) = (lookup rest k = none ∧ OneLive rest) := rfl

end

/-! ## Live entries: what `ultrafine-guard --mode wal-replay` prints -/

example {Id Vec Pl : Type} : liveEntries ([] : WalStore Id Vec Pl) = [] := rfl
example {Id Vec Pl : Type} (rest : WalStore Id Vec Pl) :
    liveEntries (.tombstone :: rest) = liveEntries rest := rfl
example {Id Vec Pl : Type} (k : Id) (v : Vec) (p : Pl) (rest : WalStore Id Vec Pl) :
    liveEntries (.live k v p :: rest) = (k, v, p) :: liveEntries rest := rfl

/-! ## Compaction: drop tombstones, keep live slots in order -/

example {Id Vec Pl : Type} : compact ([] : WalStore Id Vec Pl) = [] := rfl
example {Id Vec Pl : Type} (rest : WalStore Id Vec Pl) :
    compact (.tombstone :: rest) = compact rest := rfl
example {Id Vec Pl : Type} (k : Id) (v : Vec) (p : Pl) (rest : WalStore Id Vec Pl) :
    compact (.live k v p :: rest) = .live k v p :: compact rest := rfl

example {Id Vec Pl : Type} : noTombstones ([] : WalStore Id Vec Pl) = true := rfl
example {Id Vec Pl : Type} (rest : WalStore Id Vec Pl) :
    noTombstones (.tombstone :: rest) = false := rfl
example {Id Vec Pl : Type} (k : Id) (v : Vec) (p : Pl) (rest : WalStore Id Vec Pl) :
    noTombstones (.live k v p :: rest) = noTombstones rest := rfl

/-! ## Headline theorems -/

/-- Replaying a concatenated log is replaying its parts in sequence. -/
theorem wal_replay_append {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (head tail : List (WalOp Id Vec Pl)) :
    replay s (head ++ tail) = replay (replay s head) tail :=
  replay_append s head tail

/-- Crash at any op boundary `n`, then resume from the state at `n`: every lookup matches the
    uninterrupted replay. -/
theorem wal_crash_prefix {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (log : List (WalOp Id Vec Pl)) (n : Nat) (id : Id) :
    lookup (replay (replay s (log.take n)) (log.drop n)) id =
      lookup (replay s log) id :=
  crash_prefix_sound s log n id

/-- Any checkpoint function that preserves every lookup can replace the state between `head`
    and `tail`. Whether the on-disk checkpoint satisfies `hckpt` is outside Lean. -/
theorem wal_checkpoint {Id Vec Pl : Type} [DecidableEq Id]
    (checkpoint : WalStore Id Vec Pl → WalStore Id Vec Pl)
    (hckpt : ∀ st : WalStore Id Vec Pl, StoreEquiv (checkpoint st) st)
    (s : WalStore Id Vec Pl) (head tail : List (WalOp Id Vec Pl)) (id : Id) :
    lookup (replay (checkpoint (replay s head)) tail) id =
      lookup (replay s (head ++ tail)) id :=
  checkpoint_sound checkpoint hckpt s head tail id

/-- Compaction preserves every lookup. -/
theorem wal_compact_preserves_lookup {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (id : Id) :
    lookup (compact s) id = lookup s id :=
  compact_preserves_live s id

/-- Compaction leaves no tombstones. -/
theorem wal_compact_no_tombstones {Id Vec Pl : Type} (s : WalStore Id Vec Pl) :
    noTombstones (compact s) = true :=
  compact_no_tombstones s

/-- Compacting mid-log and replaying the rest of the log gives the same lookups as the
    uninterrupted replay. -/
theorem wal_compact_replay {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (head tail : List (WalOp Id Vec Pl)) (id : Id) :
    lookup (replay (compact (replay s head)) tail) id =
      lookup (replay s (head ++ tail)) id :=
  compact_replay_sound s head tail id

/-- An update of an absent id changes nothing. -/
theorem wal_update_absent {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (id : Id) (pl : Pl) (h : lookup s id = none) (q : Id) :
    lookup (applyOp s (.updatePayload id pl)) q = lookup s q :=
  updatePayload_absent_noop s id pl h q

/-- Replay keeps at most one live slot per id. -/
theorem wal_one_live {Id Vec Pl : Type} [DecidableEq Id] (log : List (WalOp Id Vec Pl))
    (s : WalStore Id Vec Pl) (h : OneLive s) : OneLive (replay s log) :=
  oneLive_replay log s h

/-- Compaction keeps at most one live slot per id. -/
theorem wal_compact_one_live {Id Vec Pl : Type} [DecidableEq Id] (s : WalStore Id Vec Pl)
    (h : OneLive s) : OneLive (compact s) :=
  oneLive_compact s h

/-- The live entries of such a store are exactly what `lookup` returns. -/
theorem wal_live_entries {Id Vec Pl : Type} [DecidableEq Id] (s : WalStore Id Vec Pl)
    (h : OneLive s) (k : Id) (v : Vec) (p : Pl) :
    (k, v, p) ∈ liveEntries s ↔ lookup s k = some (v, p) :=
  mem_liveEntries_iff k v p s h

/-- Compaction keeps the live entries and their order. -/
theorem wal_compact_live_entries {Id Vec Pl : Type} (s : WalStore Id Vec Pl) :
    liveEntries (compact s) = liveEntries s :=
  liveEntries_compact s

/-- `WalOp.clear` drops every prior entry; replay after it depends only on `tail`. -/
theorem wal_clear_resets {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (head tail : List (WalOp Id Vec Pl)) (id : Id) :
    lookup (replay s (head ++ .clear :: tail)) id = lookup (replay [] tail) id :=
  congrArg (fun st => lookup st id) (clear_resets s head tail)

end Ultrafine.Spec
