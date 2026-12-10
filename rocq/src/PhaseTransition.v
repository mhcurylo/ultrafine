From Stdlib Require Import Arith Lia.
From Ultrafine Require Import BlurCore Semiorder.

Lemma indiff_refl :
  forall {A : Type} (D : DegradingOrder A) (k : nat) (x : A),
    indiff D k x x.
Proof.
  intros A D k x.
  split; apply dlt_irrefl.
Qed.

Lemma indiff_symm :
  forall {A : Type} (D : DegradingOrder A) (k : nat) (x y : A),
    indiff D k x y -> indiff D k y x.
Proof.
  intros A D k x y [H1 H2].
  split; assumption.
Qed.

(** Witness for Theorem B1: for every [k >= 2], [(k - 1) ~_k k] and [k - 1 <> k]. *)
Lemma indiff_crisp_witness :
  forall k, 2 <= k -> indiff blurOrder k (k - 1) k /\ k - 1 <> k.
Proof.
  intros k Hk.
  assert (Hdiv1 : (k - 1) / k = 0) by (apply Nat.div_small; lia).
  assert (Hdivk : k / k = 1) by (apply Nat.div_same; lia).
  split.
  - split; unfold dlt, blurOrder, blurLt.
    + rewrite Hdiv1, Hdivk. lia.
    + lia.
  - lia.
Qed.

(** Theorem B1 (Crispness breaks at [n = k]):
    For every [k >= 2], [indiff blurOrder k] coincides with [=] on [[0, n]] iff [n < k]. *)
Theorem indiff_crisp_threshold :
  forall k n, 2 <= k ->
    ((forall a b, a <= n -> b <= n -> (indiff blurOrder k a b <-> a = b)) <-> n < k).
Proof.
  intros k n Hk.
  split.
  - intros Hall.
    destruct (le_lt_dec k n) as [Hge | Hlt].
    + exfalso.
      destruct (indiff_crisp_witness k Hk) as [Hind Hneq].
      assert (Heq : k - 1 = k).
      { apply (proj1 (Hall (k - 1) k ltac:(lia) Hge)). exact Hind. }
      exact (Hneq Heq).
    + exact Hlt.
  - intros Hnk a b Ha Hb.
    assert (Hak : a < k) by lia.
    assert (Hbk : b < k) by lia.
    split.
    + intros [H1 H2].
      unfold dlt, blurOrder in H1, H2.
      rewrite (blurLt_iff_lt_below_horizon k a b Hak Hbk) in H1.
      rewrite (blurLt_iff_lt_below_horizon k b a Hbk Hak) in H2.
      lia.
    + intros Heq. subst b. apply indiff_refl.
Qed.

(** Classification of indifference pairs inside [[0, k]] for [k >= 2]. *)
Lemma indiff_le_horizon :
  forall k a b, 2 <= k -> a <= k -> b <= k -> indiff blurOrder k a b ->
    a = b \/ (a = k - 1 /\ b = k) \/ (a = k /\ b = k - 1).
Proof.
  intros k a b Hk Ha Hb [H1 H2].
  unfold dlt, blurOrder in H1, H2.
  assert (Hdivk : k / k = 1) by (apply Nat.div_same; lia).
  destruct (le_lt_dec k a) as [Hak | Hak];
    destruct (le_lt_dec k b) as [Hbk | Hbk].
  - left. lia.
  - assert (Ha_eq : a = k) by lia. subst a.
    destruct (le_lt_dec (k - 1) b) as [Hbge | Hblt].
    + right; right. lia.
    + exfalso. apply H2. unfold blurLt.
      rewrite (Nat.div_small b k Hbk), Hdivk. lia.
  - assert (Hb_eq : b = k) by lia. subst b.
    destruct (le_lt_dec (k - 1) a) as [Hage | Halt].
    + right; left. lia.
    + exfalso. apply H1. unfold blurLt.
      rewrite (Nat.div_small a k Hak), Hdivk. lia.
  - left.
    rewrite (blurLt_iff_lt_below_horizon k a b Hak Hbk) in H1.
    rewrite (blurLt_iff_lt_below_horizon k b a Hbk Hak) in H2.
    lia.
Qed.

Lemma div_succ_self : forall k, 2 <= k -> (k + 1) / k = 1.
Proof.
  intros k Hk.
  replace (k + 1) with (1 + 1 * k) by lia.
  rewrite Nat.div_add by lia.
  rewrite Nat.div_small by lia.
  lia.
Qed.

(** Witness for Theorem B2: [(k - 1) ~_k k], [k ~_k (k + 1)], and [(k - 1) <_k (k + 1)]. *)
Lemma indiff_trans_witness :
  forall k, 2 <= k ->
    indiff blurOrder k (k - 1) k /\
    indiff blurOrder k k (k + 1) /\
    blurLt k (k - 1) (k + 1).
Proof.
  intros k Hk.
  assert (Hdiv_km1 : (k - 1) / k = 0) by (apply Nat.div_small; lia).
  assert (Hdiv_k : k / k = 1) by (apply Nat.div_same; lia).
  assert (Hdiv_kp1 : (k + 1) / k = 1) by (apply div_succ_self; lia).
  split.
  - exact (proj1 (indiff_crisp_witness k Hk)).
  - split.
    + split; unfold dlt, blurOrder, blurLt.
      * rewrite Hdiv_k, Hdiv_kp1. lia.
      * lia.
    + unfold blurLt. rewrite Hdiv_km1, Hdiv_kp1. lia.
Qed.

(** Theorem B2 (Transitivity of indifference breaks at [n = k + 1]):
    For every [k >= 2], [indiff blurOrder k] is transitive on [[0, n]] iff [n <= k]. *)
Theorem indiff_trans_threshold :
  forall k n, 2 <= k ->
    ((forall a b c, a <= n -> b <= n -> c <= n ->
        indiff blurOrder k a b -> indiff blurOrder k b c -> indiff blurOrder k a c) <-> n <= k).
Proof.
  intros k n Hk.
  split.
  - intros Htrans.
    destruct (le_lt_dec (k + 1) n) as [Hkp1 | Hle].
    + exfalso.
      destruct (indiff_trans_witness k Hk) as [Hab [Hbc Hlt]].
      assert (Hac : indiff blurOrder k (k - 1) (k + 1)).
      { apply (Htrans (k - 1) k (k + 1) ltac:(lia) ltac:(lia) Hkp1 Hab Hbc). }
      destruct Hac as [Hnlt _].
      exact (Hnlt Hlt).
    + lia.
  - intros Hnk a b c Ha Hb Hc Hab Hbc.
    assert (Hak : a <= k) by lia.
    assert (Hbk : b <= k) by lia.
    assert (Hck : c <= k) by lia.
    destruct (indiff_le_horizon k a b Hk Hak Hbk Hab) as [-> | [[-> ->] | [-> ->]]].
    + exact Hbc.
    + destruct (indiff_le_horizon k k c Hk Hbk Hck Hbc) as [<- | [[Hbad _] | [_ ->]]].
      * exact Hab.
      * exfalso. lia.
      * apply indiff_refl.
    + destruct (indiff_le_horizon k (k - 1) c Hk Hbk Hck Hbc) as [<- | [[_ ->] | [Hbad _]]].
      * exact Hab.
      * apply indiff_refl.
      * exfalso. lia.
Qed.
