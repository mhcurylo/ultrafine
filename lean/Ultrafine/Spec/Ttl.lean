import Ultrafine.Spec.Wal

/-!
# Spec: TTL as data

Expiry is a property of the payload, evaluated at a read time `t`. `alive t p` decides
visibility, and an expired record is hidden at read time. `purge` writes plain `delete` ops for
expired records, so it needs no new op kind and no new replay rule.

Rust: `rust/src/ttl.rs`, `purge_expired` in `rust/src/store/`. Out of scope: the clock, and
parsing `expires_at_ms` from the payload.
-/

namespace Ultrafine.Spec

section
variable {Id Vec Pl : Type} [DecidableEq Id]

/-! ## Reading at time `t` -/

example (alive : Nat → Pl → Bool) (t : Nat) (s : WalStore Id Vec Pl) (q : Id) :
    lookupAt alive t s q =
      (match lookup s q with
       | some r => match alive t r.2 with
         | true => some r
         | false => none
       | none => none) := rfl

/-- Once dead, always dead: a record alive at a later time is alive at every earlier time. -/
example (alive : Nat → Pl → Bool) :
    AliveAntitone alive ↔
      ∀ (t t' : Nat) (p : Pl), t ≤ t' → alive t' p = true → alive t p = true := Iff.rfl

/-- The engine's rule: a payload with expiry `e` is alive strictly before `e`. -/
example (exp : Pl → Option Nat) (t : Nat) (p : Pl) :
    expiresAlive exp t p =
      (match exp p with
       | none => true
       | some e => decide (t < e)) := rfl

/-! ## Purge -/

/-- Ids of live slots, in slot order. -/
example : liveIds ([] : WalStore Id Vec Pl) = [] := rfl
example (rest : WalStore Id Vec Pl) : liveIds (.tombstone :: rest) = liveIds rest := rfl
example (k : Id) (v : Vec) (p : Pl) (rest : WalStore Id Vec Pl) :
    liveIds (.live k v p :: rest) = k :: liveIds rest := rfl

/-- The ids in `ks` whose current record is dead at `t`. -/
example (alive : Nat → Pl → Bool) (t : Nat) (s : WalStore Id Vec Pl) :
    expiredIds alive t s [] = [] := rfl
example (alive : Nat → Pl → Bool) (t : Nat) (s : WalStore Id Vec Pl) (k : Id) (ks : List Id) :
    expiredIds alive t s (k :: ks) =
      (match lookup s k with
       | some r => match alive t r.2 with
         | true => expiredIds alive t s ks
         | false => k :: expiredIds alive t s ks
       | none => expiredIds alive t s ks) := rfl

example (alive : Nat → Pl → Bool) (t : Nat) (s : WalStore Id Vec Pl) :
    purgeLog alive t s = (expiredIds alive t s (liveIds s)).map WalOp.delete := rfl
example (alive : Nat → Pl → Bool) (t : Nat) (s : WalStore Id Vec Pl) :
    purge alive t s = replay s (purgeLog alive t s) := rfl

end

/-! ## Headline theorems -/

/-- `expiresAlive` satisfies the antitone hypothesis of `wal_purge_sound`. -/
theorem ttl_expires_antitone {Pl : Type} (exp : Pl → Option Nat) :
    AliveAntitone (expiresAlive exp) :=
  expiresAlive_antitone exp

/-- Purging at `t` changes no read at any time `t' ≥ t`. Reads at `t' < t` can change: a
    record purged at `t` is gone at every time. -/
theorem wal_purge_sound {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool)
    (hanti : AliveAntitone alive) {t t' : Nat} (hle : t ≤ t') (s : WalStore Id Vec Pl)
    (q : Id) : lookupAt alive t' (purge alive t s) q = lookupAt alive t' s q :=
  purge_sound alive hanti hle s q

/-- Purging at `t` removes every record that is dead at `t`. -/
theorem wal_purge_complete {Id Vec Pl : Type} [DecidableEq Id] (alive : Nat → Pl → Bool)
    (t : Nat) (s : WalStore Id Vec Pl) (k : Id) (r : Vec × Pl)
    (hl : lookup s k = some r) (ha : alive t r.2 = false) :
    lookup (purge alive t s) k = none :=
  purge_complete alive t s k r hl ha

end Ultrafine.Spec
