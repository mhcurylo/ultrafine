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
6. `purge_sound` & `purge_complete` (TTL as data: purging expired records with plain
   `delete`s is invisible to reads at any later time, and removes every expired record)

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

/-! ## TTL as data (`expires_at_ms`, `purge_expired`)

Expiry is a predicate on the payload, not a new op: `alive t pl` says whether a record with
payload `pl` is visible at time `t`, and reads go through `lookupAt`. `purge alive t s` replays
plain `delete`s for every live id whose current record is expired at `t` (Rust
`purge_expired`). For any `alive` that is antitone in time (once expired, always expired —
`expiresAlive` is the Rust rule), a purge at `t` is unobservable to every read at `t' ≥ t`
(`purge_sound`), and it physically removes every record expired at `t` (`purge_complete`).
-/

/-- Visibility at time `t`: the latest record for `q`, hidden once `alive t` rejects its payload. -/
def lookupAt {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool) (t : Nat)
    (s : WalStore Id Vec Pl) (q : Id) : Option (Vec × Pl) :=
  match lookup s q with
  | some r => match alive t r.2 with
    | true => some r
    | false => none
  | none => none

/-- Once expired, always expired. -/
def AliveAntitone {Pl : Type} (alive : Nat → Pl → Bool) : Prop :=
  ∀ (t t' : Nat) (p : Pl), t ≤ t' → alive t' p = true → alive t p = true

/-- The Rust rule: no `expires_at_ms` ⇒ always alive; otherwise alive iff `t < e`
(expired iff `e ≤ t`). -/
def expiresAlive {Pl : Type} (exp : Pl → Option Nat) (t : Nat) (p : Pl) : Bool :=
  match exp p with
  | none => true
  | some e => decide (t < e)

theorem expiresAlive_antitone {Pl : Type} (exp : Pl → Option Nat) :
    AliveAntitone (expiresAlive exp) := by
  intro t t' p hle h
  unfold expiresAlive at h ⊢
  cases hp : exp p with
  | none => rfl
  | some e =>
    rw [hp] at h
    exact decide_eq_true (Nat.lt_of_le_of_lt hle (of_decide_eq_true h))

/-- Ids of live slots in slot order (the candidates Rust walks). -/
def liveIds {Id Vec Pl : Type} : WalStore Id Vec Pl → List Id
  | [] => []
  | .tombstone :: rest => liveIds rest
  | .live k _ _ :: rest => k :: liveIds rest

/-- The candidates whose current record is expired at `t`. -/
def expiredIds {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool) (t : Nat)
    (s : WalStore Id Vec Pl) : List Id → List Id
  | [] => []
  | k :: ks => match lookup s k with
    | some r => match alive t r.2 with
      | true => expiredIds alive t s ks
      | false => k :: expiredIds alive t s ks
    | none => expiredIds alive t s ks

/-- `purge_expired` writes only ordinary `delete` ops. -/
def purgeLog {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool) (t : Nat)
    (s : WalStore Id Vec Pl) : List (WalOp Id Vec Pl) :=
  (expiredIds alive t s (liveIds s)).map WalOp.delete

def purge {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool) (t : Nat)
    (s : WalStore Id Vec Pl) : WalStore Id Vec Pl :=
  replay s (purgeLog alive t s)

theorem expiredIds_sound {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool)
    (t : Nat) (s : WalStore Id Vec Pl) (k : Id) :
    ∀ ks : List Id, k ∈ expiredIds alive t s ks →
      ∃ r : Vec × Pl, lookup s k = some r ∧ alive t r.2 = false := by
  intro ks
  induction ks with
  | nil => intro h; cases h
  | cons k' ks ih =>
    intro h
    change k ∈ (match lookup s k' with
      | some r => match alive t r.2 with
        | true => expiredIds alive t s ks
        | false => k' :: expiredIds alive t s ks
      | none => expiredIds alive t s ks) at h
    cases hl : lookup s k' with
    | none => rw [hl] at h; exact ih h
    | some r =>
      rw [hl] at h
      cases ha : alive t r.2 with
      | true =>
        change k ∈ (match alive t r.2 with | true => expiredIds alive t s ks | false => k' :: expiredIds alive t s ks) at h
        rw [ha] at h
        exact ih h
      | false =>
        change k ∈ (match alive t r.2 with | true => expiredIds alive t s ks | false => k' :: expiredIds alive t s ks) at h
        rw [ha] at h
        cases h with
        | head => exact ⟨r, hl, ha⟩
        | tail _ h' => exact ih h'

theorem expiredIds_complete {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool)
    (t : Nat) (s : WalStore Id Vec Pl) (k : Id) (r : Vec × Pl)
    (hl : lookup s k = some r) (ha : alive t r.2 = false) :
    ∀ ks : List Id, k ∈ ks → k ∈ expiredIds alive t s ks := by
  intro ks
  induction ks with
  | nil => intro h; cases h
  | cons k' ks ih =>
    intro h
    change k ∈ (match lookup s k' with
      | some r => match alive t r.2 with
        | true => expiredIds alive t s ks
        | false => k' :: expiredIds alive t s ks
      | none => expiredIds alive t s ks)
    cases h with
    | head =>
      rw [hl]
      change k ∈ (match alive t r.2 with | true => expiredIds alive t s ks | false => k :: expiredIds alive t s ks)
      rw [ha]
      exact List.Mem.head _
    | tail _ h' =>
      cases hl' : lookup s k' with
      | none => exact ih h'
      | some r' =>
        change k ∈ (match alive t r'.2 with | true => expiredIds alive t s ks | false => k' :: expiredIds alive t s ks)
        cases ha' : alive t r'.2 with
        | true => exact ih h'
        | false => exact List.Mem.tail _ (ih h')

theorem lookup_some_mem_liveIds {Id Vec Pl : Type} [DecidableEq Id]
    (s : WalStore Id Vec Pl) (q : Id) (r : Vec × Pl) :
    lookup s q = some r → q ∈ liveIds s := by
  induction s generalizing r with
  | nil => intro h; cases h
  | cons hd rest ih =>
    cases hd with
    | tombstone => intro h; exact ih r h
    | live k v p =>
      intro h
      change (match lookup rest q with
        | some r => some r
        | none => if _ : k = q then some (v, p) else none) = some r at h
      cases hr : lookup rest q with
      | some r' => exact List.Mem.tail _ (ih r' hr)
      | none =>
        rw [hr] at h
        cases (inferInstance : Decidable (k = q)) with
        | isTrue hkq => subst hkq; exact List.Mem.head _
        | isFalse hkq => rw [dite_eq_right hkq] at h; cases h

/-- Deleting an id that is already hidden at `t` changes no read at `t`. -/
theorem lookupAt_delete_hidden {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool)
    (t : Nat) (s : WalStore Id Vec Pl) (k : Id) (hk : lookupAt alive t s k = none) (q : Id) :
    lookupAt alive t (applyOp s (.delete k)) q = lookupAt alive t s q := by
  change (match lookup (applyOp s (.delete k)) q with
    | some r => match alive t r.2 with | true => some r | false => none
    | none => none) = lookupAt alive t s q
  rw [lookup_applyOp_delete]
  cases (inferInstance : Decidable (k = q)) with
  | isTrue hkq =>
    rw [dite_eq_left hkq]
    subst hkq
    exact Eq.symm hk
  | isFalse hkq =>
    rw [dite_eq_right hkq]
    rfl

theorem deletes_preserve_at {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool)
    (t : Nat) (ids : List Id) :
    ∀ s : WalStore Id Vec Pl, (∀ k : Id, k ∈ ids → lookupAt alive t s k = none) →
      ∀ q : Id, lookupAt alive t (replay s (ids.map WalOp.delete)) q = lookupAt alive t s q := by
  induction ids with
  | nil => intro s _ q; rfl
  | cons k ks ih =>
    intro s hids q
    have hk : lookupAt alive t s k = none := hids k (List.Mem.head _)
    have hstep := lookupAt_delete_hidden alive t s k hk
    have hrest : ∀ k' : Id, k' ∈ ks → lookupAt alive t (applyOp s (.delete k)) k' = none :=
      fun k' hm => Eq.trans (hstep k') (hids k' (List.Mem.tail _ hm))
    exact Eq.trans (ih (applyOp s (.delete k)) hrest q) (hstep q)

/-- Purging at `t` is invisible at `t'` whenever everything alive at `t'` was alive at `t`. -/
theorem purge_sound_at {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool)
    {t t' : Nat} (hback : ∀ p : Pl, alive t' p = true → alive t p = true)
    (s : WalStore Id Vec Pl) (q : Id) :
    lookupAt alive t' (purge alive t s) q = lookupAt alive t' s q := by
  apply deletes_preserve_at alive t' (expiredIds alive t s (liveIds s)) s
  intro k hk
  match expiredIds_sound alive t s k (liveIds s) hk with
  | ⟨r, hl, ha⟩ =>
    change (match lookup s k with
      | some r => match alive t' r.2 with | true => some r | false => none
      | none => none) = none
    rw [hl]
    change (match alive t' r.2 with | true => some r | false => none) = none
    cases ha' : alive t' r.2 with
    | false => rfl
    | true =>
      have := hback r.2 ha'
      rw [ha] at this
      cases this

/-- The roadmap form: `lookupAt t (purge t s) = lookupAt t s`. -/
theorem purge_sound_now {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool)
    (t : Nat) (s : WalStore Id Vec Pl) (q : Id) :
    lookupAt alive t (purge alive t s) q = lookupAt alive t s q :=
  purge_sound_at alive (fun _ h => h) s q

/-- **TTL soundness.** For an antitone `alive` (e.g. `expiresAlive`), purging at `t` is
invisible to every read at `t' ≥ t`. -/
theorem purge_sound {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool)
    (hanti : AliveAntitone alive) {t t' : Nat} (hle : t ≤ t') (s : WalStore Id Vec Pl)
    (q : Id) : lookupAt alive t' (purge alive t s) q = lookupAt alive t' s q :=
  purge_sound_at alive (fun p h => hanti t t' p hle h) s q

theorem lookup_deletes_absent {Id Vec Pl : Type} [DecidableEq Id] (q : Id) (ids : List Id) :
    ∀ s : WalStore Id Vec Pl, lookup s q = none →
      lookup (replay s (ids.map WalOp.delete)) q = none := by
  induction ids with
  | nil => intro s h; exact h
  | cons k ks ih =>
    intro s h
    apply ih
    change lookup (applyOp s (.delete k)) q = none
    rw [lookup_applyOp_delete]
    cases (inferInstance : Decidable (k = q)) with
    | isTrue hkq => rw [dite_eq_left hkq]
    | isFalse hkq => rw [dite_eq_right hkq]; exact h

theorem lookup_deletes_mem {Id Vec Pl : Type} [DecidableEq Id] (q : Id) (ids : List Id) :
    ∀ s : WalStore Id Vec Pl, q ∈ ids → lookup (replay s (ids.map WalOp.delete)) q = none := by
  induction ids with
  | nil => intro s h; cases h
  | cons k ks ih =>
    intro s h
    cases h with
    | head => exact lookup_deletes_absent q ks (applyOp s (.delete q)) (lookup_tombstoneId_eq q s)
    | tail _ h' => exact ih (applyOp s (.delete k)) h'

/-- **Purge is complete**: every record expired at `t` is physically gone afterwards. -/
theorem purge_complete {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool)
    (t : Nat) (s : WalStore Id Vec Pl) (k : Id) (r : Vec × Pl)
    (hl : lookup s k = some r) (ha : alive t r.2 = false) :
    lookup (purge alive t s) k = none :=
  lookup_deletes_mem k _ s
    (expiredIds_complete alive t s k r hl ha (liveIds s) (lookup_some_mem_liveIds s k r hl))

end Ultrafine
