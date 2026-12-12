namespace Ultrafine

/-! ## Zero-Axiom Logical State Machine for `VerifiedStore` WAL & Compaction

Models `VerifiedStore` as a slot list with tombstones (`SlotEntry`) driven by
append-only WAL operations (`WalOp`). The op set mirrors the Rust `wal::WalOp`
exactly: `Upsert`, `Delete`, `UpdatePayload` (full resolved payload, set in place,
no-op on a missing id) and `Clear`. Proves:
1. `replay_append` & `checkpoint_sound` (log-split / checkpoint homomorphism)
2. `crash_prefix_split` & `crash_prefix_take_drop` (crash-truncation determinism)
3. `compact_preserves_live`, `compact_no_tombstones`, & `compact_replay_sound`
   (compaction observational equivalence & zero-tombstone invariant)
4. `lookup_applyOp_updatePayload`, `updatePayload_absent_noop` (payload updates keep the
   vector, replace only the payload, and ignore missing ids)
5. `lookup_applyOp_clear` & `clear_resets` (a `Clear` makes all earlier history irrelevant)

Scope / assumptions: a single writer appends one linear log (enforced in Rust by the
exclusive `.lock`); persisted state = checkpoint base + WAL tail. `doc_id`, `dim`, payload
indexes, sequence numbers, and byte framing are not modelled.
-/

inductive WalOp (Id Vec Pl : Type) where
  | upsert (id : Id) (vec : Vec) (pl : Pl)
  | delete (id : Id)
  | updatePayload (id : Id) (pl : Pl)
  | clear
  deriving Repr

inductive SlotEntry (Id Vec Pl : Type) where
  | live (id : Id) (vec : Vec) (pl : Pl)
  | tombstone
  deriving Repr

abbrev WalStore (Id Vec Pl : Type) := List (SlotEntry Id Vec Pl)

def tombstoneId {Id Vec Pl : Type} [DecidableEq Id] (target : Id) :
    WalStore Id Vec Pl → WalStore Id Vec Pl
  | [] => []
  | .live k v p :: rest =>
      (if _ : k = target then .tombstone else .live k v p) :: tombstoneId target rest
  | .tombstone :: rest => .tombstone :: tombstoneId target rest

/-- In-place payload replacement on every live slot for `target` (the vector is kept). -/
def setPayload {Id Vec Pl : Type} [DecidableEq Id] (target : Id) (pl : Pl) :
    WalStore Id Vec Pl → WalStore Id Vec Pl
  | [] => []
  | .live k v p :: rest =>
      (if _ : k = target then .live k v pl else .live k v p) :: setPayload target pl rest
  | .tombstone :: rest => .tombstone :: setPayload target pl rest

def applyOp {Id Vec Pl : Type} [DecidableEq Id] (s : WalStore Id Vec Pl) :
    WalOp Id Vec Pl → WalStore Id Vec Pl
  | .upsert id vec pl => tombstoneId id s ++ [.live id vec pl]
  | .delete id => tombstoneId id s
  | .updatePayload id pl => setPayload id pl s
  | .clear => []

def replay {Id Vec Pl : Type} [DecidableEq Id] (s : WalStore Id Vec Pl)
    (log : List (WalOp Id Vec Pl)) : WalStore Id Vec Pl :=
  log.foldl applyOp s

def lookup {Id Vec Pl : Type} [DecidableEq Id] :
    WalStore Id Vec Pl → Id → Option (Vec × Pl)
  | [], _ => none
  | .tombstone :: rest, q => lookup rest q
  | .live k v p :: rest, q =>
      match lookup rest q with
      | some r => some r
      | none => if _ : k = q then some (v, p) else none

def compact {Id Vec Pl : Type} : WalStore Id Vec Pl → WalStore Id Vec Pl
  | [] => []
  | .tombstone :: rest => compact rest
  | .live k v p :: rest => .live k v p :: compact rest

def noTombstones {Id Vec Pl : Type} : WalStore Id Vec Pl → Bool
  | [] => true
  | .tombstone :: _ => false
  | .live _ _ _ :: rest => noTombstones rest

def StoreEquiv {Id Vec Pl : Type} [DecidableEq Id] (s1 s2 : WalStore Id Vec Pl) : Prop :=
  ∀ id : Id, lookup s1 id = lookup s2 id

def liveEntries {Id Vec Pl : Type} : WalStore Id Vec Pl → List (Id × Vec × Pl)
  | [] => []
  | .tombstone :: rest => liveEntries rest
  | .live k v p :: rest => (k, v, p) :: liveEntries rest

theorem lookup_tombstoneId_eq {Id Vec Pl : Type} [DecidableEq Id]
    (target : Id) (s : WalStore Id Vec Pl) :
    lookup (tombstoneId target s) target = none := by
  induction s with
  | nil => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone =>
      change lookup (tombstoneId target rest) target = none
      exact ih
    | live k v p =>
      change lookup ((if _ : k = target then .tombstone else .live k v p) :: tombstoneId target rest) target = none
      cases (inferInstance : Decidable (k = target)) with
      | isTrue heq =>
        rw [dite_eq_left heq]
        change lookup (tombstoneId target rest) target = none
        exact ih
      | isFalse hne =>
        rw [dite_eq_right hne]
        change (match lookup (tombstoneId target rest) target with
          | some r => some r
          | none => if _ : k = target then some (v, p) else none) = none
        rw [ih]
        exact dite_eq_right hne

theorem lookup_tombstoneId_ne {Id Vec Pl : Type} [DecidableEq Id]
    (target q : Id) (hne : q ≠ target) (s : WalStore Id Vec Pl) :
    lookup (tombstoneId target s) q = lookup s q := by
  induction s with
  | nil => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone =>
      change lookup (tombstoneId target rest) q = lookup rest q
      exact ih
    | live k v p =>
      change lookup ((if _ : k = target then .tombstone else .live k v p) :: tombstoneId target rest) q =
        lookup (.live k v p :: rest) q
      cases (inferInstance : Decidable (k = target)) with
      | isTrue hkt =>
        rw [dite_eq_left hkt]
        change lookup (tombstoneId target rest) q =
          match lookup rest q with
          | some r => some r
          | none => if _ : k = q then some (v, p) else none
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
          | none => if _ : k = q then some (v, p) else none) =
          match lookup rest q with
          | some r => some r
          | none => if _ : k = q then some (v, p) else none
        rw [ih]

theorem lookup_setPayload_ne {Id Vec Pl : Type} [DecidableEq Id]
    (target q : Id) (pl : Pl) (hne : q ≠ target) (s : WalStore Id Vec Pl) :
    lookup (setPayload target pl s) q = lookup s q := by
  induction s with
  | nil => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone =>
      change lookup (setPayload target pl rest) q = lookup rest q
      exact ih
    | live k v p =>
      change lookup ((if _ : k = target then .live k v pl else .live k v p) :: setPayload target pl rest) q =
        lookup (.live k v p :: rest) q
      cases (inferInstance : Decidable (k = target)) with
      | isTrue hkt =>
        rw [dite_eq_left hkt]
        change (match lookup (setPayload target pl rest) q with
          | some r => some r
          | none => if _ : k = q then some (v, pl) else none) =
          match lookup rest q with
          | some r => some r
          | none => if _ : k = q then some (v, p) else none
        rw [ih]
        cases lookup rest q with
        | some r => rfl
        | none =>
          have hkq : k ≠ q := fun hk => hne (Eq.trans (Eq.symm hk) hkt)
          change (if _ : k = q then some (v, pl) else none) =
            (if _ : k = q then some (v, p) else none)
          rw [dite_eq_right hkq, dite_eq_right hkq]
      | isFalse hkt =>
        rw [dite_eq_right hkt]
        change (match lookup (setPayload target pl rest) q with
          | some r => some r
          | none => if _ : k = q then some (v, p) else none) =
          match lookup rest q with
          | some r => some r
          | none => if _ : k = q then some (v, p) else none
        rw [ih]

theorem lookup_setPayload_eq {Id Vec Pl : Type} [DecidableEq Id]
    (target : Id) (pl : Pl) (s : WalStore Id Vec Pl) :
    lookup (setPayload target pl s) target =
      (lookup s target).map (fun r : Vec × Pl => (r.1, pl)) := by
  induction s with
  | nil => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone =>
      change lookup (setPayload target pl rest) target =
        (lookup rest target).map (fun r : Vec × Pl => (r.1, pl))
      exact ih
    | live k v p =>
      change lookup ((if _ : k = target then .live k v pl else .live k v p) :: setPayload target pl rest) target =
        (lookup (.live k v p :: rest) target).map (fun r : Vec × Pl => (r.1, pl))
      cases (inferInstance : Decidable (k = target)) with
      | isTrue hkt =>
        rw [dite_eq_left hkt]
        change (match lookup (setPayload target pl rest) target with
          | some r => some r
          | none => if _ : k = target then some (v, pl) else none) =
          (match lookup rest target with
          | some r => some r
          | none => if _ : k = target then some (v, p) else none).map (fun r : Vec × Pl => (r.1, pl))
        rw [ih]
        cases lookup rest target with
        | some r => rfl
        | none =>
          change (if _ : k = target then some (v, pl) else none) =
            (if _ : k = target then some (v, p) else none).map (fun r : Vec × Pl => (r.1, pl))
          rw [dite_eq_left hkt, dite_eq_left hkt]
          rfl
      | isFalse hkt =>
        rw [dite_eq_right hkt]
        change (match lookup (setPayload target pl rest) target with
          | some r => some r
          | none => if _ : k = target then some (v, p) else none) =
          (match lookup rest target with
          | some r => some r
          | none => if _ : k = target then some (v, p) else none).map (fun r : Vec × Pl => (r.1, pl))
        rw [ih]
        cases lookup rest target with
        | some r => rfl
        | none =>
          change (if _ : k = target then some (v, p) else none) =
            (if _ : k = target then some (v, p) else none).map (fun r : Vec × Pl => (r.1, pl))
          rw [dite_eq_right hkt]
          rfl

theorem lookup_append {Id Vec Pl : Type} [DecidableEq Id]
    (s1 s2 : WalStore Id Vec Pl) (q : Id) :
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
    | live k v p =>
      change (match lookup (rest ++ s2) q with
        | some r => some r
        | none => if _ : k = q then some (v, p) else none) =
        match lookup s2 q with
        | some r => some r
        | none => lookup (.live k v p :: rest) q
      rw [ih]
      cases lookup s2 q with
      | some _ => rfl
      | none => rfl

theorem lookup_applyOp_upsert {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (id q : Id) (vec : Vec) (pl : Pl) :
    lookup (applyOp s (.upsert id vec pl)) q =
      if _ : id = q then some (vec, pl) else lookup s q := by
  change lookup (tombstoneId id s ++ [.live id vec pl]) q = _
  rw [lookup_append]
  change (match (if _ : id = q then some (vec, pl) else none) with
    | some r => some r
    | none => lookup (tombstoneId id s) q) = _
  cases (inferInstance : Decidable (id = q)) with
  | isTrue heq =>
    rw [dite_eq_left heq, dite_eq_left heq]
  | isFalse hne =>
    rw [dite_eq_right hne, dite_eq_right hne]
    have hqn : q ≠ id := fun h => hne (Eq.symm h)
    exact lookup_tombstoneId_ne id q hqn s

theorem lookup_applyOp_delete {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (id q : Id) :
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

/-- `UpdatePayload` keeps the vector of `id`, replaces only its payload, and leaves every
other id untouched. -/
theorem lookup_applyOp_updatePayload {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (id q : Id) (pl : Pl) :
    lookup (applyOp s (.updatePayload id pl)) q =
      if _ : id = q then (lookup s q).map (fun r : Vec × Pl => (r.1, pl)) else lookup s q := by
  change lookup (setPayload id pl s) q = _
  cases (inferInstance : Decidable (id = q)) with
  | isTrue heq =>
    rw [dite_eq_left heq]
    subst heq
    exact lookup_setPayload_eq id pl s
  | isFalse hne =>
    rw [dite_eq_right hne]
    have hqn : q ≠ id := fun h => hne (Eq.symm h)
    exact lookup_setPayload_ne id q pl hqn s

/-- `UpdatePayload` on an absent (never inserted or deleted) id is observationally a no-op,
matching Rust `update`/`patch_payload` returning `false` without mutating. -/
theorem updatePayload_absent_noop {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (id : Id) (pl : Pl) (habs : lookup s id = none) :
    StoreEquiv (applyOp s (.updatePayload id pl)) s := by
  intro q
  rw [lookup_applyOp_updatePayload]
  cases (inferInstance : Decidable (id = q)) with
  | isTrue heq =>
    rw [dite_eq_left heq]
    subst heq
    rw [habs]
    rfl
  | isFalse hne =>
    rw [dite_eq_right hne]

theorem lookup_applyOp_clear {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (q : Id) :
    lookup (applyOp s .clear) q = none := rfl

theorem applyOp_respects_equiv {Id Vec Pl : Type} [DecidableEq Id]
    {s1 s2 : WalStore Id Vec Pl} (heq : StoreEquiv s1 s2) (op : WalOp Id Vec Pl) :
    StoreEquiv (applyOp s1 op) (applyOp s2 op) := by
  intro q
  cases op with
  | upsert id vec pl =>
    rw [lookup_applyOp_upsert, lookup_applyOp_upsert]
    cases (inferInstance : Decidable (id = q)) with
    | isTrue h => rw [dite_eq_left h, dite_eq_left h]
    | isFalse h => rw [dite_eq_right h, dite_eq_right h]; exact heq q
  | delete id =>
    rw [lookup_applyOp_delete, lookup_applyOp_delete]
    cases (inferInstance : Decidable (id = q)) with
    | isTrue h => rw [dite_eq_left h, dite_eq_left h]
    | isFalse h => rw [dite_eq_right h, dite_eq_right h]; exact heq q
  | updatePayload id pl =>
    rw [lookup_applyOp_updatePayload, lookup_applyOp_updatePayload]
    cases (inferInstance : Decidable (id = q)) with
    | isTrue h => rw [dite_eq_left h, dite_eq_left h, heq q]
    | isFalse h => rw [dite_eq_right h, dite_eq_right h]; exact heq q
  | clear => rfl

theorem replay_respects_equiv {Id Vec Pl : Type} [DecidableEq Id]
    (log : List (WalOp Id Vec Pl)) :
    ∀ {s1 s2 : WalStore Id Vec Pl}, StoreEquiv s1 s2 →
      StoreEquiv (replay s1 log) (replay s2 log) := by
  induction log with
  | nil =>
    intro s1 s2 heq
    exact heq
  | cons op rest ih =>
    intro s1 s2 heq
    exact ih (applyOp_respects_equiv heq op)

theorem replay_append {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (head tail : List (WalOp Id Vec Pl)) :
    replay s (head ++ tail) = replay (replay s head) tail := by
  induction head generalizing s with
  | nil => rfl
  | cons op rest ih => exact ih (applyOp s op)

/-- A `Clear` anywhere in the log discards all earlier history (and the base state):
the result depends only on the ops after the last `Clear`. -/
theorem clear_resets {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (head tail : List (WalOp Id Vec Pl)) :
    replay s (head ++ WalOp.clear :: tail) = replay [] tail := by
  rw [replay_append]
  rfl

theorem checkpoint_sound {Id Vec Pl : Type} [DecidableEq Id]
    (checkpoint : WalStore Id Vec Pl → WalStore Id Vec Pl)
    (hckpt : ∀ st : WalStore Id Vec Pl, StoreEquiv (checkpoint st) st)
    (s : WalStore Id Vec Pl) (head tail : List (WalOp Id Vec Pl)) (id : Id) :
    lookup (replay (checkpoint (replay s head)) tail) id =
      lookup (replay s (head ++ tail)) id := by
  rw [replay_append]
  exact replay_respects_equiv tail (hckpt (replay s head)) id

theorem crash_prefix_split {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (log : List (WalOp Id Vec Pl)) (n : Nat) :
    replay (replay s (log.take n)) (log.drop n) = replay s log := by
  induction n generalizing s log with
  | zero => rfl
  | succ n ih =>
    cases log with
    | nil => rfl
    | cons op rest => exact ih (applyOp s op) rest

theorem crash_prefix_sound {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (log : List (WalOp Id Vec Pl)) (n : Nat) (id : Id) :
    lookup (replay (replay s (log.take n)) (log.drop n)) id =
      lookup (replay s log) id := by
  rw [crash_prefix_split]

theorem compact_preserves_live {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (id : Id) :
    lookup (compact s) id = lookup s id := by
  induction s with
  | nil => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone =>
      change lookup (compact rest) id = lookup rest id
      exact ih
    | live k v p =>
      change (match lookup (compact rest) id with
        | some r => some r
        | none => if _ : k = id then some (v, p) else none) =
        match lookup rest id with
        | some r => some r
        | none => if _ : k = id then some (v, p) else none
      rw [ih]

theorem compact_no_tombstones {Id Vec Pl : Type} (s : WalStore Id Vec Pl) :
    noTombstones (compact s) = true := by
  induction s with
  | nil => rfl
  | cons hd rest ih =>
    cases hd with
    | tombstone => exact ih
    | live _ _ _ => exact ih

theorem compact_replay_sound {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (head tail : List (WalOp Id Vec Pl)) (id : Id) :
    lookup (replay (compact (replay s head)) tail) id =
      lookup (replay s (head ++ tail)) id :=
  checkpoint_sound compact compact_preserves_live s head tail id

end Ultrafine
