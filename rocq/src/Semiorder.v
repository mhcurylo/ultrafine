From Stdlib Require Import Arith Lia.
From Ultrafine Require Import BlurCore.

(** A Luce semiorder bundles the five strict-order axioms over a relation [R]. *)
Record LuceSemiorder {A : Type} (R : A -> A -> Prop) := {
  semi_irrefl    : forall a, ~ R a a;
  semi_asym      : forall a b, R a b -> ~ R b a;
  semi_trans     : forall a b c, R a b -> R b c -> R a c;
  semi_ferrers   : forall a b c d, R a b -> R c d -> R a d \/ R c b;
  semi_semitrans : forall a b c d, R a b -> R b c -> R a d \/ R d c;
}.

Lemma div_succ_le : forall k m, S m / k <= m / k + 1.
Proof.
  intros k m.
  destruct k as [| k'].
  - simpl. lia.
  - assert (Hmono : S m / S k' <= (m + 1 * S k') / S k')
      by (apply Nat.Div0.div_le_mono; lia).
    rewrite Nat.div_add in Hmono by lia.
    exact Hmono.
Qed.

Lemma div_bounded_growth : forall k b d, b <= d -> b + d / k <= d + b / k.
Proof.
  intros k b d H.
  induction H as [| m Hbm IH].
  - apply le_n.
  - pose proof (div_succ_le k m) as Hstep.
    lia.
Qed.

(** Semitransitivity (3 + 1-free) holds for [blurLt k] for ALL [k : nat]. *)
Lemma blurLt_semitrans :
  forall k a b c d,
    blurLt k a b -> blurLt k b c -> blurLt k a d \/ blurLt k d c.
Proof.
  intros k a b c d Hab Hbc.
  unfold blurLt in *.
  assert (Hcmp : d <= b \/ b <= d) by lia.
  destruct Hcmp as [Hdb | Hbd].
  - right.
    pose proof (Nat.Div0.div_le_mono d b k Hdb).
    lia.
  - left.
    pose proof (div_bounded_growth k b d Hbd).
    lia.
Qed.

(** Theorem A: For every [k : nat], [blurLt k] is a Luce semiorder. *)
Definition blurLt_semiorder (k : nat) : LuceSemiorder (blurLt k) := {|
  semi_irrefl    := blurLt_irrefl k;
  semi_asym      := blurLt_asym k;
  semi_trans     := blurLt_trans k;
  semi_ferrers   := blurLt_ferrers k;
  semi_semitrans := blurLt_semitrans k;
|}.
