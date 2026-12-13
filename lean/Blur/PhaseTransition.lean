import Blur.Semiorder

namespace Blur

open Ultrafine

theorem indiff_refl {α : Type} (D : DegradingOrder α) (k : Nat) (x : α) :
    D.indiff k x x :=
  ⟨D.irrefl k x, D.irrefl k x⟩

theorem indiff_symm {α : Type} (D : DegradingOrder α) (k : Nat) (x y : α)
    (h : D.indiff k x y) : D.indiff k y x :=
  ⟨h.2, h.1⟩

/-- Witness for Theorem B1: for every `k ≥ 2`, `(k - 1) ~_k k` while `k - 1 ≠ k`. -/
theorem indiff_crisp_witness (k : Nat) (hk : 2 ≤ k) :
    blurOrder.indiff k (k - 1) k ∧ k - 1 ≠ k := by
  have hk0 : 0 < k := Nat.lt_of_lt_of_le (Nat.zero_lt_succ 1) hk
  have hk1 : 1 ≤ k := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le 1)) hk
  have hlt1 : k - 1 < k := by
    have hsub : k - 1 + 1 = k := nat_sub_add_cancel hk1
    conv => rhs; rw [← hsub]
    exact Nat.lt_succ_self (k - 1)
  have hdiv1 : (k - 1) / k = 0 := nat_div_eq_zero_of_lt hlt1
  have hdivk : k / k = 1 := nat_div_self hk0
  have hn1 : ¬ blurLt k (k - 1) k := by
    intro h
    change (k - 1) + (k - 1) / k + k / k < k at h
    rw [hdiv1, hdivk, Nat.add_zero, nat_sub_add_cancel hk1] at h
    exact Nat.lt_irrefl k h
  have hn2 : ¬ blurLt k k (k - 1) := by
    intro h
    exact Nat.lt_irrefl k (Nat.lt_trans (blurLt_imp_lt k k (k - 1) h) hlt1)
  exact ⟨⟨hn1, hn2⟩, Nat.ne_of_lt hlt1⟩

/-- Theorem B1 (Crispness breaks at `n = k`):
    For every `k ≥ 2`, `blurOrder.indiff k` coincides with `=` on `[0, n]` iff `n < k`. -/
theorem indiff_crisp_threshold (k n : Nat) (hk : 2 ≤ k) :
    (∀ a b, a ≤ n → b ≤ n → (blurOrder.indiff k a b ↔ a = b)) ↔ n < k := by
  constructor
  · intro hall
    cases Nat.lt_or_ge n k with
    | inl hlt => exact hlt
    | inr hge =>
      have hk1 : 1 ≤ k := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le 1)) hk
      have hkm1_le : k - 1 ≤ n := by
        have hlt : k - 1 < k := by
          have hsub : k - 1 + 1 = k := nat_sub_add_cancel hk1
          conv => rhs; rw [← hsub]
          exact Nat.lt_succ_self (k - 1)
        exact Nat.le_trans (Nat.le_of_lt hlt) hge
      have hw := indiff_crisp_witness k hk
      have heq := (hall (k - 1) k hkm1_le hge).mp hw.1
      exact absurd heq hw.2
  · intro hnk a b ha hb
    have hak : a < k := Nat.lt_of_le_of_lt ha hnk
    have hbk : b < k := Nat.lt_of_le_of_lt hb hnk
    constructor
    · intro hind
      have hna : ¬ a < b := fun h => hind.1 ((blurLt_iff_lt_below_horizon k a b hak hbk).mpr h)
      have hnb : ¬ b < a := fun h => hind.2 ((blurLt_iff_lt_below_horizon k b a hbk hak).mpr h)
      have hba : b ≤ a := Nat.ge_of_not_lt hna
      have hab : a ≤ b := Nat.ge_of_not_lt hnb
      exact Nat.le_antisymm hab hba
    · intro heq
      subst heq
      exact indiff_refl blurOrder k a

/-- Classification of indifference pairs inside `[0, k]` for `k ≥ 2`:
    only `{k - 1, k}` can be indifferent without being equal. -/
theorem indiff_le_horizon (k a b : Nat) (hk : 2 ≤ k) (ha : a ≤ k) (hb : b ≤ k)
    (h : blurOrder.indiff k a b) :
    a = b ∨ (a = k - 1 ∧ b = k) ∨ (a = k ∧ b = k - 1) := by
  have hk0 : 0 < k := Nat.lt_of_lt_of_le (Nat.zero_lt_succ 1) hk
  have hk1 : 1 ≤ k := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le 1)) hk
  have hsub : k - 1 + 1 = k := nat_sub_add_cancel hk1
  cases Nat.lt_or_ge a k with
  | inl hak =>
    cases Nat.lt_or_ge b k with
    | inl hbk =>
      left
      have hna : ¬ a < b := fun hlt => h.1 ((blurLt_iff_lt_below_horizon k a b hak hbk).mpr hlt)
      have hnb : ¬ b < a := fun hlt => h.2 ((blurLt_iff_lt_below_horizon k b a hbk hak).mpr hlt)
      exact Nat.le_antisymm (Nat.ge_of_not_lt hnb) (Nat.ge_of_not_lt hna)
    | inr hbk =>
      have hbeq : b = k := Nat.le_antisymm hb hbk
      cases Nat.lt_or_ge a (k - 1) with
      | inl halt =>
        have hlt_ab : blurLt k a k := by
          change a + a / k + k / k < k
          rw [nat_div_eq_zero_of_lt hak, nat_div_self hk0, Nat.add_zero, ← hsub]
          exact Nat.succ_lt_succ halt
        exact absurd hlt_ab (hbeq ▸ h.1)
      | inr hage =>
        right; left
        have ha_le : a ≤ k - 1 := by
          rw [← hsub] at hak
          exact Nat.le_of_lt_succ hak
        exact ⟨Nat.le_antisymm ha_le hage, hbeq⟩
  | inr hak =>
    have haeq : a = k := Nat.le_antisymm ha hak
    cases Nat.lt_or_ge b k with
    | inl hbk =>
      cases Nat.lt_or_ge b (k - 1) with
      | inl hblt =>
        have hlt_ba : blurLt k b k := by
          change b + b / k + k / k < k
          rw [nat_div_eq_zero_of_lt hbk, nat_div_self hk0, Nat.add_zero, ← hsub]
          exact Nat.succ_lt_succ hblt
        exact absurd hlt_ba (haeq ▸ h.2)
      | inr hbge =>
        right; right
        have hb_le : b ≤ k - 1 := by
          rw [← hsub] at hbk
          exact Nat.le_of_lt_succ hbk
        exact ⟨haeq, Nat.le_antisymm hb_le hbge⟩
    | inr hbk =>
      left
      exact haeq.trans (Nat.le_antisymm hb hbk).symm

/-- Witness for Theorem B2: for `k ≥ 2`, `(k - 1) ~_k k`, `k ~_k (k + 1)`, and `(k - 1) <_k (k + 1)`. -/
theorem indiff_trans_witness (k : Nat) (hk : 2 ≤ k) :
    blurOrder.indiff k (k - 1) k ∧
    blurOrder.indiff k k (k + 1) ∧
    blurLt k (k - 1) (k + 1) := by
  have hk0 : 0 < k := Nat.lt_of_lt_of_le (Nat.zero_lt_succ 1) hk
  have hk1 : 1 ≤ k := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le 1)) hk
  have hsub : k - 1 + 1 = k := nat_sub_add_cancel hk1
  have hkm1_lt : k - 1 < k := by
    conv => rhs; rw [← hsub]
    exact Nat.lt_succ_self (k - 1)
  have hdiv_km1 : (k - 1) / k = 0 := nat_div_eq_zero_of_lt hkm1_lt
  have hdiv_k : k / k = 1 := nat_div_self hk0
  have hdiv_kp1 : (k + 1) / k = 1 := nat_div_succ_self hk
  have hind1 : blurOrder.indiff k (k - 1) k := (indiff_crisp_witness k hk).1
  have hn1 : ¬ blurLt k k (k + 1) := by
    intro h
    change k + k / k + (k + 1) / k < k + 1 at h
    rw [hdiv_k, hdiv_kp1, Nat.add_assoc k 1 1] at h
    exact Nat.lt_irrefl (k + 1) (Nat.lt_trans (Nat.lt_succ_self (k + 1)) h)
  have hn2 : ¬ blurLt k (k + 1) k := by
    intro h
    exact Nat.lt_irrefl k (Nat.lt_trans (Nat.lt_succ_self k) (blurLt_imp_lt k (k + 1) k h))
  have hlt : blurLt k (k - 1) (k + 1) := by
    change (k - 1) + (k - 1) / k + (k + 1) / k < k + 1
    rw [hdiv_km1, hdiv_kp1, Nat.add_zero, hsub]
    exact Nat.lt_succ_self k
  exact ⟨hind1, ⟨hn1, hn2⟩, hlt⟩

/-- Theorem B2 (Transitivity of indifference breaks at `n = k + 1`):
    For every `k ≥ 2`, `blurOrder.indiff k` is transitive on `[0, n]` iff `n ≤ k`. -/
theorem indiff_trans_threshold (k n : Nat) (hk : 2 ≤ k) :
    (∀ a b c, a ≤ n → b ≤ n → c ≤ n →
      blurOrder.indiff k a b → blurOrder.indiff k b c → blurOrder.indiff k a c) ↔ n ≤ k := by
  constructor
  · intro htrans
    cases Nat.lt_or_ge k n with
    | inl hkn =>
      have hkp1_le : k + 1 ≤ n := Nat.succ_le_of_lt hkn
      have hk_le : k ≤ n := Nat.le_trans (Nat.le_succ k) hkp1_le
      have hk1 : 1 ≤ k := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le 1)) hk
      have hkm1_le : k - 1 ≤ n := by
        have hsub : k - 1 + 1 = k := nat_sub_add_cancel hk1
        have hkm1_le_k : k - 1 ≤ k := by
          rw [← hsub]
          exact Nat.le_succ (k - 1)
        exact Nat.le_trans hkm1_le_k hk_le
      have hw := indiff_trans_witness k hk
      have hind_ac := htrans (k - 1) k (k + 1) hkm1_le hk_le hkp1_le hw.1 hw.2.1
      exact absurd hw.2.2 hind_ac.1
    | inr hnk => exact hnk
  · intro hnk a b c ha hb hc hab hbc
    have hak : a ≤ k := Nat.le_trans ha hnk
    have hbk : b ≤ k := Nat.le_trans hb hnk
    have hck : c ≤ k := Nat.le_trans hc hnk
    have hk1 : 1 ≤ k := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le 1)) hk
    have hsub : k - 1 + 1 = k := nat_sub_add_cancel hk1
    rcases indiff_le_horizon k a b hk hak hbk hab with heq1 | ⟨ha1, hb1⟩ | ⟨ha1, hb1⟩
    · rw [heq1]; exact hbc
    · have hb_eq : blurOrder.indiff k k c := hb1 ▸ hbc
      rcases indiff_le_horizon k k c hk (Nat.le_refl k) hck hb_eq with heq2 | ⟨hbad, _⟩ | ⟨_, hc2⟩
      · rw [← heq2]; exact hb1 ▸ hab
      · have hne : k ≠ k - 1 := by
          intro heq
          have hlt : k - 1 < k := by
            conv => rhs; rw [← hsub]
            exact Nat.lt_succ_self (k - 1)
          rw [← heq] at hlt
          exact Nat.lt_irrefl k hlt
        exact absurd hbad hne
      · rw [ha1, hc2]
        exact indiff_refl blurOrder k (k - 1)
    · have hb_eq : blurOrder.indiff k (k - 1) c := hb1 ▸ hbc
      have hkm1_le : k - 1 ≤ k := by
        rw [← hsub]
        exact Nat.le_succ (k - 1)
      rcases indiff_le_horizon k (k - 1) c hk hkm1_le hck hb_eq with heq2 | ⟨_, hc2⟩ | ⟨hbad, _⟩
      · rw [← heq2]; exact hb1 ▸ hab
      · rw [ha1, hc2]
        exact indiff_refl blurOrder k k
      · have hne : k - 1 ≠ k := by
          intro heq
          have hlt : k - 1 < k := by
            conv => rhs; rw [← hsub]
            exact Nat.lt_succ_self (k - 1)
          rw [heq] at hlt
          exact Nat.lt_irrefl k hlt
        exact absurd hbad hne

end Blur
