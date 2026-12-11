namespace Ultrafine

/-! ## Zero-Axiom Logical State Machine for `VerifiedStore` WAL & Compaction

Models `VerifiedStore` as a slot list with tombstones (`SlotEntry`) driven by
append-only WAL operations (`WalOp`), proving:
1. `replay_append` & `checkpoint_sound` (log-split / checkpoint homomorphism)
2. `crash_prefix_split` & `crash_prefix_take_drop` (crash-truncation determinism)
3. `compact_preserves_live`, `compact_no_tombstones`, & `compact_replay_sound`
   (compaction observational equivalence & zero-tombstone invariant)
-/

inductive WalOp (Id Vec : Type) where
  | upsert (id : Id) (vec : Vec)
  | delete (id : Id)
  deriving Repr

inductive SlotEntry (Id Vec : Type) where
  | live (id : Id) (vec : Vec)
  | tombstone
  deriving Repr

abbrev WalStore (Id Vec : Type) := List (SlotEntry Id Vec)

def tombstoneId {Id Vec : Type} [DecidableEq Id] (target : Id) :
    WalStore Id Vec → WalStore Id Vec
  | [] => []
  | .live k v :: rest =>
      (if _ : k = target then .tombstone else .live k v) :: tombstoneId target rest
  | .tombstone :: rest => .tombstone :: tombstoneId target rest

def applyOp {Id Vec : Type} [DecidableEq Id] (s : WalStore Id Vec) :
    WalOp Id Vec → WalStore Id Vec
  | .upsert id vec => tombstoneId id s ++ [.live id vec]
  | .delete id => tombstoneId id s

def replay {Id Vec : Type} [DecidableEq Id] (s : WalStore Id Vec)
    (log : List (WalOp Id Vec)) : WalStore Id Vec :=
  log.foldl applyOp s

def lookup {Id Vec : Type} [DecidableEq Id] : WalStore Id Vec → Id → Option Vec
  | [], _ => none
  | .tombstone :: rest, q => lookup rest q
  | .live k v :: rest, q =>
      match lookup rest q with
      | some r => some r
      | none => if _ : k = q then some v else none

def compact {Id Vec : Type} : WalStore Id Vec → WalStore Id Vec
  | [] => []
  | .tombstone :: rest => compact rest
  | .live k v :: rest => .live k v :: compact rest

def noTombstones {Id Vec : Type} : WalStore Id Vec → Bool
  | [] => true
  | .tombstone :: _ => false
  | .live _ _ :: rest => noTombstones rest

def StoreEquiv {Id Vec : Type} [DecidableEq Id] (s1 s2 : WalStore Id Vec) : Prop :=
  ∀ id : Id, lookup s1 id = lookup s2 id

def liveEntries {Id Vec : Type} : WalStore Id Vec → List (Id × Vec)
  | [] => []
  | .tombstone :: rest => liveEntries rest
  | .live k v :: rest => (k, v) :: liveEntries rest

theorem lookup_tombstoneId_eq {Id Vec : Type} [DecidableEq Id]
    (target : Id) (s : WalStore Id Vec) :
    lookup (tombstoneId target s) target = none := by
  induction s with
  | nil => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone =>
      change lookup (tombstoneId target rest) target = none
      exact ih
    | live k v =>
      change lookup ((if _ : k = target then .tombstone else .live k v) :: tombstoneId target rest) target = none
      cases (inferInstance : Decidable (k = target)) with
      | isTrue heq =>
        rw [dite_eq_left heq]
        change lookup (tombstoneId target rest) target = none
        exact ih
      | isFalse hne =>
        rw [dite_eq_right hne]
        change (match lookup (tombstoneId target rest) target with
          | some r => some r
          | none => if _ : k = target then some v else none) = none
        rw [ih]
        exact dite_eq_right hne

theorem lookup_tombstoneId_ne {Id Vec : Type} [DecidableEq Id]
    (target q : Id) (hne : q ≠ target) (s : WalStore Id Vec) :
    lookup (tombstoneId target s) q = lookup s q := by
  induction s with
  | nil => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone =>
      change lookup (tombstoneId target rest) q = lookup rest q
      exact ih
    | live k v =>
      change lookup ((if _ : k = target then .tombstone else .live k v) :: tombstoneId target rest) q =
        lookup (.live k v :: rest) q
      cases (inferInstance : Decidable (k = target)) with
      | isTrue hkt =>
        rw [dite_eq_left hkt]
        change lookup (tombstoneId target rest) q =
          match lookup rest q with
          | some r => some r
          | none => if _ : k = q then some v else none
        rw [ih]
        cases lookup rest q with
        | some r => rfl
        | none =>
          have hkq : k ≠ q := fun hk => hne (Eq.trans (Eq.symm hk) hkt)
          exact Eq.symm (dite_eq_right hkq)
      | isFalse hkt =>
        rw [dite_eq_right hkt]
        change (match lookup (tombstoneId target rest) q with
          | some r => some r
          | none => if _ : k = q then some v else none) =
          match lookup rest q with
          | some r => some r
          | none => if _ : k = q then some v else none
        rw [ih]

theorem lookup_append {Id Vec : Type} [DecidableEq Id]
    (s1 s2 : WalStore Id Vec) (q : Id) :
    lookup (s1 ++ s2) q =
      match lookup s2 q with
      | some r => some r
      | none => lookup s1 q := by
  induction s1 with
  | nil =>
    change lookup s2 q = match lookup s2 q with | some r => some r | none => none
    cases lookup s2 q with
    | some _ => rfl
    | none => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone =>
      change lookup (rest ++ s2) q = match lookup s2 q with | some r => some r | none => lookup rest q
      exact ih
    | live k v =>
      change (match lookup (rest ++ s2) q with
        | some r => some r
        | none => if _ : k = q then some v else none) =
        match lookup s2 q with
        | some r => some r
        | none => lookup (.live k v :: rest) q
      rw [ih]
      cases lookup s2 q with
      | some _ => rfl
      | none => rfl

theorem lookup_applyOp_upsert {Id Vec : Type} [DecidableEq Id]
    (s : WalStore Id Vec) (id q : Id) (vec : Vec) :
    lookup (applyOp s (.upsert id vec)) q =
      if _ : id = q then some vec else lookup s q := by
  change lookup (tombstoneId id s ++ [.live id vec]) q = _
  rw [lookup_append]
  change (match (if _ : id = q then some vec else none) with
    | some r => some r
    | none => lookup (tombstoneId id s) q) = _
  cases (inferInstance : Decidable (id = q)) with
  | isTrue heq =>
    rw [dite_eq_left heq, dite_eq_left heq]
  | isFalse hne =>
    rw [dite_eq_right hne, dite_eq_right hne]
    have hqn : q ≠ id := fun h => hne (Eq.symm h)
    exact lookup_tombstoneId_ne id q hqn s

theorem lookup_applyOp_delete {Id Vec : Type} [DecidableEq Id]
    (s : WalStore Id Vec) (id q : Id) :
    lookup (applyOp s (.delete id)) q =
      if _ : id = q then none else lookup s q := by
  change lookup (tombstoneId id s) q = _
  cases (inferInstance : Decidable (id = q)) with
  | isTrue heq =>
    rw [dite_eq_left heq]
    subst heq
    exact lookup_tombstoneId_eq id s
  | isFalse hne =>
    rw [dite_eq_right hne]
    have hqn : q ≠ id := fun h => hne (Eq.symm h)
    exact lookup_tombstoneId_ne id q hqn s

theorem applyOp_respects_equiv {Id Vec : Type} [DecidableEq Id]
    {s1 s2 : WalStore Id Vec} (heq : StoreEquiv s1 s2) (op : WalOp Id Vec) :
    StoreEquiv (applyOp s1 op) (applyOp s2 op) := by
  intro q
  cases op with
  | upsert id vec =>
    rw [lookup_applyOp_upsert, lookup_applyOp_upsert]
    cases (inferInstance : Decidable (id = q)) with
    | isTrue h => rw [dite_eq_left h, dite_eq_left h]
    | isFalse h => rw [dite_eq_right h, dite_eq_right h]; exact heq q
  | delete id =>
    rw [lookup_applyOp_delete, lookup_applyOp_delete]
    cases (inferInstance : Decidable (id = q)) with
    | isTrue h => rw [dite_eq_left h, dite_eq_left h]
    | isFalse h => rw [dite_eq_right h, dite_eq_right h]; exact heq q

theorem replay_respects_equiv {Id Vec : Type} [DecidableEq Id]
    (log : List (WalOp Id Vec)) :
    ∀ {s1 s2 : WalStore Id Vec}, StoreEquiv s1 s2 →
      StoreEquiv (replay s1 log) (replay s2 log) := by
  induction log with
  | nil =>
    intro s1 s2 heq
    exact heq
  | cons op rest ih =>
    intro s1 s2 heq
    exact ih (applyOp_respects_equiv heq op)

theorem replay_append {Id Vec : Type} [DecidableEq Id]
    (s : WalStore Id Vec) (head tail : List (WalOp Id Vec)) :
    replay s (head ++ tail) = replay (replay s head) tail := by
  induction head generalizing s with
  | nil => rfl
  | cons op rest ih => exact ih (applyOp s op)

theorem checkpoint_sound {Id Vec : Type} [DecidableEq Id]
    (checkpoint : WalStore Id Vec → WalStore Id Vec)
    (hckpt : ∀ st : WalStore Id Vec, StoreEquiv (checkpoint st) st)
    (s : WalStore Id Vec) (head tail : List (WalOp Id Vec)) (id : Id) :
    lookup (replay (checkpoint (replay s head)) tail) id =
      lookup (replay s (head ++ tail)) id := by
  rw [replay_append]
  exact replay_respects_equiv tail (hckpt (replay s head)) id

theorem crash_prefix_split {Id Vec : Type} [DecidableEq Id]
    (s : WalStore Id Vec) (log : List (WalOp Id Vec)) (n : Nat) :
    replay (replay s (log.take n)) (log.drop n) = replay s log := by
  induction n generalizing s log with
  | zero => rfl
  | succ n ih =>
    cases log with
    | nil => rfl
    | cons op rest => exact ih (applyOp s op) rest

theorem crash_prefix_sound {Id Vec : Type} [DecidableEq Id]
    (s : WalStore Id Vec) (log : List (WalOp Id Vec)) (n : Nat) (id : Id) :
    lookup (replay (replay s (log.take n)) (log.drop n)) id =
      lookup (replay s log) id := by
  rw [crash_prefix_split]

theorem compact_preserves_live {Id Vec : Type} [DecidableEq Id]
    (s : WalStore Id Vec) (id : Id) :
    lookup (compact s) id = lookup s id := by
  induction s with
  | nil => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone =>
      change lookup (compact rest) id = lookup rest id
      exact ih
    | live k v =>
      change (match lookup (compact rest) id with
        | some r => some r
        | none => if _ : k = id then some v else none) =
        match lookup rest id with
        | some r => some r
        | none => if _ : k = id then some v else none
      rw [ih]

theorem compact_no_tombstones {Id Vec : Type} (s : WalStore Id Vec) :
    noTombstones (compact s) = true := by
  induction s with
  | nil => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone => exact ih
    | live _ _ => exact ih

theorem compact_replay_sound {Id Vec : Type} [DecidableEq Id]
    (s : WalStore Id Vec) (head tail : List (WalOp Id Vec)) (id : Id) :
    lookup (replay (compact (replay s head)) tail) id =
      lookup (replay s (head ++ tail)) id :=
  checkpoint_sound compact compact_preserves_live s head tail id

end Ultrafine
