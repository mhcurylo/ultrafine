From Stdlib Require Import Arith Lia.

Record DegradingOrder (A : Type) := {
  dlt  : nat -> A -> A -> Prop;
  asym : forall k x y, dlt k x y -> ~ dlt k y x;
}.

Arguments dlt {A} _ _ _ _.
Arguments asym {A} _ _ _ _ _.

Definition dlt_irrefl {A : Type} (D : DegradingOrder A) (k : nat) (x : A) :
  ~ dlt D k x x :=
  fun H => asym D k x x H H.

Definition indiff {A : Type} (D : DegradingOrder A) (k : nat) (x y : A) : Prop :=
  ~ dlt D k x y /\ ~ dlt D k y x.

(** Scale-blurred strict order: equivalent to (a + a/k) < (b - b/k), without subtraction. *)
Definition blurLt (k a b : nat) : Prop :=
  a + a / k + b / k < b.

Lemma blurLt_imp_lt : forall k a b, blurLt k a b -> a < b.
Proof. unfold blurLt; lia. Qed.

(** Regime 0: Local Peano limit below horizon k. *)
Lemma blurLt_iff_lt_below_horizon :
  forall k a b, a < k -> b < k -> (blurLt k a b <-> a < b).
Proof.
  intros k a b Ha Hb.
  unfold blurLt.
  rewrite (Nat.div_small a k Ha), (Nat.div_small b k Hb).
  lia.
Qed.

(** Regime 1 core: irreflexivity, asymmetry, transitivity, Ferrers. *)
Lemma blurLt_irrefl : forall k a, ~ blurLt k a a.
Proof. unfold blurLt; lia. Qed.

Lemma blurLt_asym : forall k a b, blurLt k a b -> ~ blurLt k b a.
Proof. unfold blurLt; lia. Qed.

Lemma blurLt_trans : forall k a b c, blurLt k a b -> blurLt k b c -> blurLt k a c.
Proof. unfold blurLt; lia. Qed.

Lemma blurLt_ferrers :
  forall k a b c d, blurLt k a b -> blurLt k c d -> blurLt k a d \/ blurLt k c b.
Proof. unfold blurLt; lia. Qed.

Definition blurOrder : DegradingOrder nat := {|
  dlt  := blurLt;
  asym := blurLt_asym;
|}.
