From Ultrafine Require Import BlurCore Semiorder PhaseTransition.

(** Constructive axiom audit across Stage 1 (M1-M3):
    every symbol below must print "Closed under the global context". *)
Print Assumptions dlt_irrefl.
Print Assumptions blurLt.
Print Assumptions blurLt_imp_lt.
Print Assumptions blurLt_iff_lt_below_horizon.
Print Assumptions blurLt_irrefl.
Print Assumptions blurLt_asym.
Print Assumptions blurLt_trans.
Print Assumptions blurLt_ferrers.
Print Assumptions blurOrder.
Print Assumptions div_succ_le.
Print Assumptions div_bounded_growth.
Print Assumptions blurLt_semitrans.
Print Assumptions blurLt_semiorder.
Print Assumptions indiff_refl.
Print Assumptions indiff_symm.
Print Assumptions indiff_crisp_witness.
Print Assumptions indiff_crisp_threshold.
Print Assumptions indiff_le_horizon.
Print Assumptions indiff_trans_witness.
Print Assumptions indiff_trans_threshold.
