import Ultrafine.Guard.Exact

/-!
# The staged Dot, L2 and hybrid scan, end to end

`Staged s docs scores`: each interval of `scores` is the engine's shifted key interval of a
document whose exact dot lies in its dot interval. With `Guard/Streaming` and `Guard/Exact` this
gives the result of a whole search from facts about single documents.
-/

namespace Ultrafine

/-- Floor division: `x = P·q + r` with `r < P`. -/
theorem floor_succ {P : Nat} {x : Int}
    (h : ∃ (q : Int) (r : Nat), x = Int.ofNat P * q + Int.ofNat r ∧ r < P) :
    ∃ (q : Int) (r : Nat), x + 1 = Int.ofNat P * q + Int.ofNat r ∧ r < P := by
  match h with
  | ⟨q, r, hx, hr⟩ =>
    subst hx
    cases Nat.lt_or_ge (r + 1) P with
    | inl h2 => exact ⟨q, r + 1, int_add_assoc _ (Int.ofNat r) (Int.ofNat 1), h2⟩
    | inr h2 =>
      have e : r + 1 = P := nat_le_antisymm hr h2
      refine ⟨q + 1, 0, ?_, Nat.lt_of_le_of_lt (Nat.zero_le r) hr⟩
      rw [int_add_assoc, int_mul_add, int_mul_comm (Int.ofNat P) 1, Int.one_mul]
      change Int.ofNat P * q + Int.ofNat (r + 1) = Int.ofNat P * q + Int.ofNat P + 0
      rw [e, int_add_zero]

theorem floor_pred {P : Nat} {x : Int}
    (h : ∃ (q : Int) (r : Nat), x = Int.ofNat P * q + Int.ofNat r ∧ r < P) :
    ∃ (q : Int) (r : Nat), x - 1 = Int.ofNat P * q + Int.ofNat r ∧ r < P := by
  match h with
  | ⟨q, r + 1, hx, hr⟩ =>
    subst hx
    refine ⟨q, r, ?_, Nat.lt_of_succ_lt hr⟩
    change Int.ofNat P * q + (Int.ofNat r + 1) - 1 = _
    rw [← int_add_assoc, int_add_sub_cancel]
  | ⟨q, 0, hx, hr⟩ =>
    subst hx
    cases P with
    | zero => exact absurd hr (Nat.lt_irrefl 0)
    | succ p =>
      refine ⟨q - 1, p, ?_, Nat.lt_succ_self p⟩
      have e : Int.ofNat (p + 1) * q + Int.ofNat 0 =
          Int.ofNat (p + 1) * (q - 1) + Int.ofNat p + 1 := by
        rw [int_add_assoc]
        change _ = Int.ofNat (p + 1) * (q - 1) + Int.ofNat (p + 1)
        have e2 : Int.ofNat (p + 1) * q = Int.ofNat (p + 1) * (q - 1 + 1) := by
          rw [int_sub_add_cancel]
        rw [e2, int_mul_add, int_mul_comm (Int.ofNat (p + 1)) 1, Int.one_mul]
        exact int_add_zero _
      rw [e, int_add_sub_cancel]

theorem floor_exists {P : Nat} (hP : 0 < P) : ∀ x : Int,
    ∃ (q : Int) (r : Nat), x = Int.ofNat P * q + Int.ofNat r ∧ r < P
  | .ofNat n => by
    induction n with
    | zero => exact ⟨0, 0, rfl, hP⟩
    | succ n ih => exact floor_succ ih
  | .negSucc n => by
    induction n with
    | zero => exact floor_pred (x := 0) ⟨0, 0, rfl, hP⟩
    | succ n ih => exact floor_pred ih

/-- A checked step's shifted interval contains the floored exact key, for each kind. -/
theorem MetricKind.step_encloses (m : MetricKind) (P : Nat) (v : Int) (e : Nat) (cq : Int)
    (rq2 : Nat) (hc : FloorCert P (m.key v) cq) (hr : RadiusCert P (m.radius e) rq2)
    (D : Int) (hD : tvContains ⟨v, e⟩ D) (kq : Int) (kr : Nat)
    (hk : m.key D = Int.ofNat P * kq + Int.ofNat kr) (hkr : kr < P) :
    TrackedVal.contains ⟨cq, rq2⟩ kq := by
  cases m with
  | dot N => exact dot_step_encloses P N v e cq rq2 hc hr D hD kq kr hk hkr
  | l2 a N U => exact l2_step_encloses P a N U v e cq rq2 hc hr D hD kq kr hk hkr
  | hybrid W C S => exact hybrid_step_encloses P W C S v e cq rq2 hc hr D hD kq kr hk hkr

/-- The interval of each document `(rank, key)` is its engine step at shift `s`: a dot interval
    `⟨v, e⟩` contains the exact dot `D`, the exact key is `m.key D`, and `⟨cq, rq2⟩` is the shifted
    key interval. -/
inductive Staged (s : Nat) : List Keyed → List TrackedVal → Prop
  | nil : Staged s [] []
  | cons {t : Nat} {m : MetricKind} {v D cq : Int} {e rq2 : Nat} {docs : List Keyed}
      {scores : List TrackedVal} (hD : tvContains ⟨v, e⟩ D)
      (hc : FloorCert (2 ^ s) (m.key v) cq) (hr : RadiusCert (2 ^ s) (m.radius e) rq2)
      (h : Staged s docs scores) : Staged s ((t, m.key D) :: docs) (⟨cq, rq2⟩ :: scores)

theorem Staged.floors {s : Nat} {docs : List Keyed} {scores : List TrackedVal}
    (h : Staged s docs scores) :
    ∃ floors, PointwiseContains scores floors ∧ FloorOf (2 ^ s) (docs.map Prod.snd) floors := by
  induction h with
  | nil => exact ⟨[], .nil, .nil⟩
  | @cons t m v D cq e rq2 docs scores hD hc hr _ ih =>
    match ih, floor_exists (P := 2 ^ s) (Nat.pow_pos (Nat.succ_pos 1)) (m.key D) with
    | ⟨fs, h1, h2⟩, ⟨kq, kr, hk, hkr⟩ =>
      exact ⟨kq :: fs, .cons (m.step_encloses (2 ^ s) v e cq rq2 hc hr D hD kq kr hk hkr) h1,
        .cons hk hkr h2⟩

theorem Staged.certifies {s k : Nat} {docs : List Keyed} {scores : List TrackedVal}
    {r : TopKResult} (h : Staged s docs scores) (hr : SameResult r (certifyTopK k scores)) :
    Certifies k docs (gather docs r.sureWinners) (gather docs r.boundary) :=
  match h.floors with
  | ⟨_, h1, h2⟩ => certifies_floored h1 h2 hr

end Ultrafine
