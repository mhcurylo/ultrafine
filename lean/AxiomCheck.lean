import Ultrafine.Arith
import Blur
import Ultrafine.Guard
import Ultrafine.Wal
import Ultrafine.Spec

open Ultrafine Blur

/-! ## Constructive Zero-Axiom Audit
    Every symbol below must print `does not depend on any axioms`. -/

-- Core & Regime 0 (`Blur/Core.lean`)
#print axioms DegradingOrder.irrefl
#print axioms blurLt
#print axioms instDecidableBlurLt
#print axioms instDecidableIndiff
#print axioms blurLt_imp_lt
#print axioms blurLt_iff_lt_below_horizon
#print axioms blurLt_irrefl
#print axioms blurLt_asym
#print axioms blurLt_trans
#print axioms blurLt_ferrers
#print axioms blurOrder
#print axioms instDecidableBlurOrderLt

-- Regime 1 (`Semiorder`, `PhaseTransition`)
#print axioms blurLt_semitrans
#print axioms blurLt_semiorder
#print axioms indiff_crisp_witness
#print axioms indiff_crisp_threshold
#print axioms indiff_trans_witness
#print axioms indiff_trans_threshold

-- Regime 2 Dyadic Snapped Addition (`DyadicAdd`)
#print axioms snapStep
#print axioms snap
#print axioms dyadicAdd
#print axioms snap_below_pow
#print axioms snap_octave
#print axioms dyadicAdd_assoc_local
#print axioms dyadicAdd_not_assoc

-- Regime 2 Tracked-Error Interval Order & Stage 1.5 Soundness (`Guard/Interval.lean`)
#print axioms instDecidableEqTrackedVal
#print axioms instReprTrackedVal
#print axioms intervalLt
#print axioms intervalIndiff
#print axioms instDecidableIntervalLt
#print axioms instDecidableIntervalIndiff
#print axioms intervalLt_intervalOrder
#print axioms intervalLt_not_semitrans
#print axioms TrackedVal.contains_exact
#print axioms TrackedVal.contains_add
#print axioms TrackedVal.contains_mulExactInput
#print axioms TrackedVal.contains_mulBoth
#print axioms TrackedVal.contains_addError
#print axioms intervalLt_sound

-- Verified Dot-Product & Top-1 Guardrail (`Guard/Dot.lean`)
#print axioms TrackedVal.contains_mono
#print axioms exactDot
#print axioms l1Norm
#print axioms trackedDotExactInput
#print axioms trackedDotBoth
#print axioms trackedDotScaled
#print axioms sumTracked
#print axioms sumInt
#print axioms instDecidableEqTop1Verdict
#print axioms instReprTop1Verdict
#print axioms argmaxVal
#print axioms overlappingAux
#print axioms certifyTop1
#print axioms maxErr
#print axioms uniformizeErr
#print axioms trackedDotExactInput_sound
#print axioms trackedDotBoth_sound
#print axioms trackedDotScaled_sound
#print axioms sumTracked_sound
#print axioms argmaxVal_atIdx
#print axioms certifyTop1_sound
#print axioms certifyTop1_fallback_sound
#print axioms uniformizeErr_sound

-- Integer Cauchy-Schwarz (`L2`), Asymmetric Block Dot, and Top-k Trichotomy (`Guard/TopK.lean`)
#print axioms vecSub
#print axioms normSqInt
#print axioms normSqNat
#print axioms crossSq
#print axioms cauchy_schwarz_int
#print axioms cauchy_schwarz_nat
#print axioms trackedDotL2_sound
#print axioms reconstructAsym
#print axioms asymBlockDot
#print axioms asymBlockDot_eq
#print axioms TrackedVal.lo
#print axioms TrackedVal.hi
#print axioms countLoGe
#print axioms countHiGt
#print axioms countTrueGt
#print axioms countTrueGe
#print axioms instDecidableEqTopKResult
#print axioms winnersAux
#print axioms boundaryAux
#print axioms certifyTopKWithThresholds
#print axioms certifyTopKWithThresholds_winners_sound
#print axioms certifyTopKWithThresholds_pruned_sound
#print axioms certifyTopK
#print axioms certifyTopK_winners_sound
#print axioms certifyTopK_pruned_sound

-- Logical WAL, Checkpoint & Compaction Algebra (`Wal/Model.lean`)
#print axioms tombstoneId
#print axioms setPayload
#print axioms applyOp
#print axioms replay
#print axioms lookup
#print axioms compact
#print axioms noTombstones
#print axioms StoreEquiv
#print axioms liveEntries
#print axioms lookup_tombstoneId_eq
#print axioms lookup_tombstoneId_ne
#print axioms lookup_setPayload_ne
#print axioms lookup_setPayload_eq
#print axioms lookup_append
#print axioms lookup_applyOp_upsert
#print axioms lookup_applyOp_delete
#print axioms lookup_applyOp_updatePayload
#print axioms updatePayload_absent_noop
#print axioms lookup_applyOp_clear
#print axioms applyOp_respects_equiv
#print axioms replay_respects_equiv
#print axioms replay_append
#print axioms clear_resets
#print axioms checkpoint_sound
#print axioms crash_prefix_split
#print axioms crash_prefix_sound
#print axioms compact_preserves_live
#print axioms compact_no_tombstones
#print axioms compact_replay_sound

-- TTL as data (`lookupAt`, `purge_expired` as plain deletes)
#print axioms lookupAt
#print axioms AliveAntitone
#print axioms expiresAlive
#print axioms expiresAlive_antitone
#print axioms liveIds
#print axioms expiredIds
#print axioms purgeLog
#print axioms purge
#print axioms expiredIds_sound
#print axioms expiredIds_complete
#print axioms lookup_some_mem_liveIds
#print axioms lookupAt_delete_hidden
#print axioms deletes_preserve_at
#print axioms purge_sound_at
#print axioms purge_sound_now
#print axioms purge_sound
#print axioms lookup_deletes_absent
#print axioms lookup_deletes_mem
#print axioms purge_complete

-- Shifted-code block dot & Two-Sided Cauchy-Schwarz (`Guard/Vertical.lean`)
#print axioms scaleVec
#print axioms shiftVec
#print axioms asymBlockDotShifted
#print axioms exactDot_comm
#print axioms trackedDotBothL2_sound
#print axioms asymBlockDotShifted_eq
#print axioms score_natAbs_le

-- `Guard/Wrap.lean`: accumulation modulo `2^32`
#print axioms CongMod
#print axioms CongMod.refl
#print axioms CongMod.trans
#print axioms CongMod.add
#print axioms CongMod.mul
#print axioms wrap_exact
#print axioms WrapAcc.cong
#print axioms wrapAcc_exact
#print axioms asymBlockDotShifted_factored
#print axioms WrapOk
#print axioms instDecidableWrapOk
#print axioms wrapOk_exact

-- `Guard/MetricCheck.lean`: executable check of the engine's metric step
#print axioms MetricKind.key
#print axioms MetricKind.radius
#print axioms FloorCert
#print axioms instDecidableFloorCert
#print axioms RadiusCert
#print axioms instDecidableRadiusCert
#print axioms skipSpec
#print axioms StepOk
#print axioms instDecidableStepOk
#print axioms radiusCert_spec
#print axioms dot_step_encloses
#print axioms l2_step_encloses
#print axioms hybrid_step_encloses
#print axioms skip_sound
#print axioms dot_skip_sound
#print axioms l2_skip_sound
#print axioms hybrid_skip_sound
#print axioms lazy_skip_implies_push_drop
#print axioms neg_ofNat_le_neg_ofNat
#print axioms norm_mul_le_blockNorm
#print axioms dot_key_le_blockKey
#print axioms l2_key_le_blockKey
#print axioms block_skip_implies_skip
#print axioms BoundsCert
#print axioms instDecidableBoundsCert
#print axioms BlockKind.key
#print axioms BlockOk
#print axioms instDecidableBlockOk
#print axioms boundsCert_mem
#print axioms blockOk_skips
#print axioms skipSpec_later
#print axioms blockOk_later
#print axioms hybridBlockKey
#print axioms hybrid_key_le_blockKey
#print axioms SparseBoundsCert
#print axioms instDecidableSparseBoundsCert
#print axioms HybridBlockOk
#print axioms instDecidableHybridBlockOk
#print axioms sparseBoundsCert_mem
#print axioms hybridBlockOk_skips
#print axioms hybridBlockOk_later

-- `Guard/Streaming.lean`: the scan in pieces against `certifyTopK`
#print axioms Stream.push
#print axioms Stream.sync
#print axioms Stream.merge
#print axioms Stream.finalize
#print axioms cnt_insertTopDesc
#print axioms reach_inv
#print axioms finalize_same
#print axioms streaming_eq_certify
#print axioms lazy_skip_is_push
#print axioms cosine_lazy_v_thresh_sound
#print axioms cosine_lazy_skip_is_push
#print axioms optMax_ge
#print axioms push_cut_ge
#print axioms cosine_tile_drop_is_push
#print axioms block_drop_is_push_later
#print axioms hybrid_block_drop_is_push
#print axioms hybrid_block_drop_is_push_later
#print axioms lazyVThresh
#print axioms lazyVThresh_skip_is_push

-- `Ultrafine/Spec/*.lean`: headline theorems of the checked specification
-- Spec/Interval
#print axioms Spec.interval_order_sound
-- Spec/Dot
#print axioms Spec.dot_scaled_enclosure
#print axioms Spec.dot_blocks_sum
#print axioms Spec.dot_l2_enclosure
#print axioms Spec.dot_l2_enclosure_both
#print axioms Spec.block_dot_exact
#print axioms Spec.shifted_block_dot_exact
#print axioms Spec.factored_block_dot_exact
#print axioms Spec.wrap_add
#print axioms Spec.wrap_mul
#print axioms Spec.wrap32_exact
#print axioms Spec.i32_epilogue_exact
#print axioms Spec.wrap_checked_exact
-- Spec/TopK
#print axioms Spec.top1_sound
#print axioms Spec.top1_fallback_sound
#print axioms Spec.uniform_err_sound
#print axioms Spec.topk_winners_sound
#print axioms Spec.topk_pruned_sound
#print axioms Spec.topk_tie_class_complete
#print axioms Spec.topk_tie_class_survives
-- Spec/Metric
#print axioms Spec.dot_shifted_encloses
#print axioms Spec.l2_shifted_encloses
#print axioms Spec.hybrid_shifted_encloses
#print axioms Spec.metric_topk_pruned_sound
#print axioms Spec.metric_topk_winners_sound
#print axioms Spec.metric_topk_tie_class_complete
#print axioms Spec.metric_topk_tie_class_survives
#print axioms Spec.lazy_prune_is_floor_test
#print axioms Spec.dot_lazy_prune
#print axioms Spec.l2_lazy_prune
#print axioms Spec.hybrid_lazy_prune
#print axioms Spec.shifted_fits_i64
#print axioms Spec.radius_cert_spec
#print axioms Spec.dot_checked_step_encloses
#print axioms Spec.l2_checked_step_encloses
#print axioms Spec.hybrid_checked_step_encloses
#print axioms Spec.dot_checked_skip
#print axioms Spec.l2_checked_skip
#print axioms Spec.hybrid_checked_skip
#print axioms Spec.block_checked_skip
-- Spec/Streaming
#print axioms Spec.streaming_certificate
#print axioms Spec.lazy_skip_is_push
#print axioms Spec.cosine_lazy_skip_is_push
#print axioms Spec.push_cut_ge
#print axioms Spec.cosine_tile_drop_is_push
#print axioms Spec.block_drop_is_push_later
#print axioms Spec.hybrid_block_drop_is_push
#print axioms Spec.hybrid_block_drop_is_push_later
#print axioms Spec.cosine_lazy_v_thresh_sound
#print axioms Spec.cosine_checked_skip_is_push
-- Spec/Rrf
#print axioms Spec.rrf_before_irrefl
#print axioms Spec.rrf_before_trans
#print axioms Spec.rrf_before_total
-- Spec/Wal
#print axioms Spec.wal_replay_append
#print axioms Spec.wal_crash_prefix
#print axioms Spec.wal_checkpoint
#print axioms Spec.wal_compact_preserves_lookup
#print axioms Spec.wal_compact_no_tombstones
#print axioms Spec.wal_compact_replay
-- Spec/Ttl
#print axioms Spec.ttl_expires_antitone
#print axioms Spec.wal_purge_sound
#print axioms Spec.wal_purge_complete
-- Spec/Calls
#print axioms Spec.calls_recover_all
#print axioms Spec.calls_torn_dropped
#print axioms Spec.calls_torn_replay
-- Spec/Layout
#print axioms Spec.layout_delta_replay
#print axioms Spec.layout_delta_chunks
#print axioms Spec.layout_seq_get
#print axioms Spec.layout_seq_assoc
#print axioms Spec.layout_fold
#print axioms Spec.layout_segmented_topk
#print axioms Spec.layout_scan_order
#print axioms Spec.layout_layered_plan
#print axioms Spec.layout_fold_plan
#print axioms Spec.layout_layered_topTies
#print axioms Spec.layout_layered_topTies_exact
-- `Wal/Delta.lean`, `Guard/Segments.lean`
#print axioms Delta.get_congr
#print axioms deltaStep_sound
#print axioms deltaBuild_sound
#print axioms insDesc_comm
#print axioms insAll_comm
#print axioms take_insDesc
#print axioms take_insAll
#print axioms scanK_eq
#print axioms mask_append
#print axioms scanParts_eq
-- `Guard/Layers.lean`
#print axioms overlay_step
#print axioms layeredPlan_sound
#print axioms cntGe_append
#print axioms cntGe_keepIf_eq
#print axioms cntGe_anti
#print axioms last_threshold
#print axioms cands_reach_k
#print axioms capped_add
#print axioms layers_capped
#print axioms inTopTies_cands
#print axioms keepIf_cands
#print axioms topTies_cands
#print axioms exactLayers_covers

/-! ## Concrete Boundary Smoke Tests -/

-- M2/M3 boundary at `k = 4`:
-- `Guard/Shift.lean` (per-query floor shift of the integer Dot / L2 map):
#print axioms tvContains
#print axioms int_ofNat_lt_ofNat
#print axioms int_le_of_lt
#print axioms int_ofNat_mul_le_mul
#print axioms int_lt_of_ofNat_mul_lt_mul
#print axioms shift_side
#print axioms shift_encloses
#print axioms shift_floor_strict_mono
#print axioms intervalLt_of_contains
#print axioms shifted_intervalLt_sound

-- `Guard/Metric.lean` (integer Dot / L2 / hybrid maps; lazy ub-only pruning):
#print axioms tvContains_scale
#print axioms tvContains_add_const
#print axioms dot_map_encloses
#print axioms l2_map_encloses
#print axioms l2_key_mono
#print axioms lazy_prune_sound
#print axioms l2_lazy_prune_sound
#print axioms dot_lazy_prune_sound
#print axioms int_ofNat_le_ofNat
#print axioms shift_range
#print axioms lazy_prune_floor_iff
#print axioms dot_shifted_contains
#print axioms l2_shifted_contains
#print axioms hybrid_map_encloses
#print axioms hybrid_key_mono
#print axioms hybrid_lazy_prune_sound
#print axioms hybrid_shifted_contains
#print axioms FloorOf
#print axioms floorOf_at
#print axioms countTrueGt_floor_le
#print axioms countTrueGe_le_floor
#print axioms metric_pruned_sound
#print axioms metric_winners_sound
#print axioms mem_or_not
#print axioms tie_class_survives
#print axioms metric_tie_class_survives
#print axioms tie_class_complete
#print axioms winner_class_fits
#print axioms metric_tie_class_complete
#print axioms metric_winner_class_fits

-- Exact RRF order (`Guard/Rrf.lean`)
#print axioms nat_lt_of_mul_lt_mul_right
#print axioms nat_mul_right_comm
#print axioms before_irrefl
#print axioms gt_trans
#print axioms eqv_trans
#print axioms gt_eqv_trans
#print axioms eqv_gt_trans
#print axioms before_trans
#print axioms before_total
#print axioms gt_scale_left
#print axioms gt_scale_right
#print axioms eqv_scale_left

-- `Wal/Calls.lean`: crash recovery keeps whole API calls only
#print axioms list_append_assoc
#print axioms recover_markCall
#print axioms recover_encode
#print axioms recover_cut_markCall
#print axioms torn_call_dropped
#print axioms torn_call_replay

-- `Guard/Sorted.lean`
#print axioms sortedBy_ext

-- `Guard/Exact.lean`
#print axioms int_le_of_not_lt
#print axioms beats_iff
#print axioms beats_of_key
#print axioms beats_key_le
#print axioms beats_irrefl
#print axioms beats_trans
#print axioms beats_asymm
#print axioms beats_total
#print axioms mem_append_left
#print axioms mem_append_right
#print axioms mem_append_elim
#print axioms cnt_pos_of_mem
#print axioms mem_of_cnt_pos
#print axioms cnt_eq_zero
#print axioms cnt_eq_length
#print axioms cnt_succ_le
#print axioms sameK_self
#print axioms sameK_eq
#print axioms mem_of_cnt_le
#print axioms mem_iff_of_cnt_eq
#print axioms cnt_insertK
#print axioms cnt_sortK
#print axioms mem_sortK
#print axioms DistinctK.of_cnt_le
#print axioms DistinctK.tail
#print axioms DistinctK.head_ne
#print axioms sortedK_insertK
#print axioms sortedK_sortK
#print axioms sortedK_ext
#print axioms mem_take_sorted
#print axioms sortedK_take
#print axioms mem_take_sortK
#print axioms exists_min_key
#print axioms exists_max_key
#print axioms take_drop_pruned
#print axioms nat_lt_sub_iff
#print axioms finish_eq
#print axioms cnt_enumFrom
#print axioms cnt_allPos_below
#print axioms cnt_allPos_le_one
#print axioms winners_pick
#print axioms boundary_pick
#print axioms nat_add3_swap
#print axioms cnt_pick_split
#print axioms certify_partition
#print axioms cnt_gather
#print axioms mem_gather
#print axioms docAt_atIdx
#print axioms cnt_hit_shift
#print axioms cnt_hit_all
#print axioms countTrueGe_eq
#print axioms countTrueGt_eq
#print axioms mem_nat_of_cnt_eq
#print axioms certifies_of_sound
#print axioms pointwise_length
#print axioms floorOf_length
#print axioms keys_length
#print axioms certifies_exact
#print axioms certifies_floored
#print axioms Certifies.survivors_le
#print axioms Certifies.finish_eq
#print axioms Certifies.trans
#print axioms mem_drop_sorted
#print axioms sortedK_drop
#print axioms mem_of_mem_tieRun
#print axioms mem_tieRun
#print axioms sortedK_tieRun
#print axioms Certifies.ties_eq

-- `Guard/Tight.lean`
#print axioms TrackedVal.contains_hi
#print axioms TrackedVal.contains_lo
#print axioms map_contains
#print axioms mixAt_contains
#print axioms mixAt_at
#print axioms cnt_map
#print axioms cnt_mixAt_le
#print axioms le_cnt_mixAt
#print axioms countTrueGt_cnt
#print axioms countTrueGe_cnt
#print axioms cnt_enumFrom_snd
#print axioms mem_pick_ge
#print axioms mem_pick
#print axioms minIntAux_le_mem
#print axioms minInt_le_mem
#print axioms mem_map_lo
#print axioms boundary_ends
#print axioms boundary_may_win
#print axioms boundary_may_lose

-- `Guard/Search.lean`
#print axioms floor_succ
#print axioms floor_pred
#print axioms floor_exists
#print axioms MetricKind.step_encloses
#print axioms Staged.floors
#print axioms Staged.certifies

-- `Guard/SearchCheck.lean`
#print axioms instDecidableSearchOk
#print axioms searchRun
#print axioms distinctK_of_ids
#print axioms allDocsOk_mem
#print axioms allDocsOk_of_mem
#print axioms docAt_mem
#print axioms allDocsOk_append
#print axioms allDocsOk_gather
#print axioms docAt_map
#print axioms gather_map
#print axioms map_append'
#print axioms allDocsOk_floors
#print axioms pass_certifies
#print axioms listLast_key
#print axioms lastPass_exact
#print axioms searchRun_exact

-- `Guard/Keys.lean`
#print axioms l2_key_split
#print axioms l2_key_add_dist
#print axioms int_lt_iff_of_add_eq
#print axioms l2_key_order
#print axioms dot_bound_mono
#print axioms l2_bound_mono
#print axioms hybrid_bound_mono
#print axioms neg_ofNat_le_ofNat
#print axioms neg_add_self
#print axioms MetricKind.key_range
#print axioms MetricKind.key_abs_le
#print axioms dot_abs_le
#print axioms stage1_range
#print axioms shift_choice
#print axioms MetricKind.step_fits

-- `Guard/Rrf.lean`
#print axioms eqv_scale_right
#print axioms before_scale
#print axioms before_asymm
#print axioms before_sorted_unique
#print axioms addTerm_swap
#print axioms foldl_addTerm_le
#print axioms rrf_fits

-- `Wal/Calls.lean`
#print axioms recover_cut_short
#print axioms recover_cut_long
#print axioms torn_call_exact
#print axioms markCall_length
#print axioms append_length
#print axioms whole_calls_survive

-- `Wal/Live.lean`
#print axioms oneLive_tombstoneId
#print axioms lookup_setPayload_none
#print axioms oneLive_setPayload
#print axioms lookup_live_none
#print axioms oneLive_append
#print axioms oneLive_applyOp
#print axioms oneLive_replay
#print axioms oneLive_compact
#print axioms mem_liveEntries_iff
#print axioms liveEntries_compact

-- `Wal/Ranking.lean`
#print axioms storeDocs_cnt_live
#print axioms storeDocs_absent
#print axioms storeDocs_distinct
#print axioms mem_storeDocs_iff
#print axioms ranking_of_equiv

-- `Guard/Streaming.lean`: a dropped tile as pushes
#print axioms block_drop_is_push

-- Spec/Basic
#print axioms Spec.sorted_unique

-- Spec/Calls
#print axioms Spec.calls_torn_exact
#print axioms Spec.calls_durable_survive

-- Spec/Exact
#print axioms Spec.exact_order
#print axioms Spec.exact_order_strict_total
#print axioms Spec.exact_order_has_first
#print axioms Spec.brute_force_sorted
#print axioms Spec.brute_force_unique
#print axioms Spec.store_docs_are_reads
#print axioms Spec.store_ids_distinct
#print axioms Spec.ranking_history_independent
#print axioms Spec.ranking_compact
#print axioms Spec.topk_partition
#print axioms Spec.topk_boundary_may_win
#print axioms Spec.topk_boundary_may_lose
#print axioms Spec.last_pass_exact
#print axioms Spec.refined_certifies
#print axioms Spec.ties_beyond_cut
#print axioms Spec.cosine_scan_certifies
#print axioms Spec.metric_scan_certifies
#print axioms Spec.cosine_search_exact
#print axioms Spec.metric_search_exact
#print axioms Spec.metric_refined_search_exact
#print axioms Spec.checked_search_exact

-- Spec/Metric
#print axioms Spec.l2_key_is_distance
#print axioms Spec.l2_key_orders_by_distance
#print axioms Spec.dot_bound_covers
#print axioms Spec.l2_bound_covers
#print axioms Spec.hybrid_bound_covers
#print axioms Spec.exact_dot_range
#print axioms Spec.dot_interval_range
#print axioms Spec.exact_key_range
#print axioms Spec.engine_shift_suffices
#print axioms Spec.checked_step_fits_i64

-- Spec/Rrf
#print axioms Spec.rrf_before_scale_invariant
#print axioms Spec.rrf_sorted_unique
#print axioms Spec.rrf_terms_swap
#print axioms Spec.rrf_no_overflow

-- Spec/Streaming
#print axioms Spec.block_drop_is_push

-- Spec/Wal
#print axioms Spec.wal_update_absent
#print axioms Spec.wal_one_live
#print axioms Spec.wal_compact_one_live
#print axioms Spec.wal_live_entries
#print axioms Spec.wal_compact_live_entries
#print axioms Spec.wal_clear_resets

-- Public helpers
#print axioms indiff_symm
#print axioms int_le_of_add_le_add_left
#print axioms cnt_single
#print axioms Delta.empty_get

-- Additional Guard proofs
#print axioms certifyTopK_zero
#print axioms certifyTopK_nil
#print axioms certifyTopK_partition
#print axioms certifies_of_certifyTopK
#print axioms Certifies.counts_bound
#print axioms searchRun_cert
#print axioms searchRun_zero
#print axioms searchRun_nil
#print axioms boundsCert_mono
#print axioms boundsCert_append
#print axioms boundsCert_merge
#print axioms boundsCert_over
#print axioms MetricKind.key_mono
#print axioms skipSpec_of_le_err
#print axioms cosine_interval_fits_i64
#print axioms overlay3_step
#print axioms layeredPlan3_sound
#print axioms layered_topTies_pos_exact
#print axioms lazy_skip_emax_is_push
#print axioms segmented_streaming_eq_certify
#print axioms segmented_streaming_rev_eq_certify
#print axioms foldl_addTerm_cons
#print axioms sumTerms_comm_append
#print axioms addTerm_scale
#print axioms sumTerms_pos_den
#print axioms sumTerms_eq_common
#print axioms rrf_fits_zero_weight

-- Additional Spec exports
#print axioms Spec.interval_order_fishburn
#print axioms Spec.interval_order_not_semitrans
#print axioms Spec.tracked_exact_sound
#print axioms Spec.tracked_add_sound
#print axioms Spec.tracked_mul_exact_input_sound
#print axioms Spec.tracked_mul_both_sound
#print axioms Spec.tracked_add_error_sound
#print axioms Spec.dot_exact_input_enclosure
#print axioms Spec.dot_both_enclosure
#print axioms Spec.topk_with_thresholds_winners_sound
#print axioms Spec.topk_with_thresholds_pruned_sound
#print axioms Spec.topk_zero
#print axioms Spec.topk_nil
#print axioms Spec.metric_winner_class_sound
#print axioms Spec.lazy_skip_drops_push
#print axioms Spec.block_skip_sound
#print axioms Spec.skip_monotone_in_cutoff
#print axioms Spec.block_drop_monotone_in_cutoff
#print axioms Spec.hybrid_block_checked_skip
#print axioms Spec.hybrid_block_drop_monotone_in_cutoff
#print axioms Spec.block_over_covers
#print axioms Spec.skip_of_le_err
#print axioms Spec.cosine_fits_i64
#print axioms Spec.streaming_lazy_skip_emax
#print axioms Spec.streaming_segmented_certificate
#print axioms Spec.streaming_segmented_rev_certificate
#print axioms Spec.checked_search_cert
#print axioms Spec.checked_search_zero
#print axioms Spec.checked_search_nil
#print axioms Spec.rrf_sum_comm_append
#print axioms Spec.rrf_add_scale_invariant
#print axioms Spec.rrf_sum_pos_den
#print axioms Spec.rrf_sum_is_rational_sum
#print axioms Spec.rrf_zero_weight_fits
#print axioms Spec.layout_layered_topTies_pos_exact
#print axioms Spec.layout_layered_plan3_sound
#print axioms Spec.layout_segmented_streaming

#eval decide (blurLt 4 2 3)             -- true
#eval decide (blurOrder.indiff 4 3 4)   -- true
#eval decide (blurOrder.indiff 4 4 5)   -- true
#eval decide (blurLt 4 3 5)             -- true

-- M4 dyadic non-associativity at `p = 2` (`4` vs `6`) and `p = 3` (`8` vs `10`):
#eval dyadicAdd 2 (2 ^ 2) 1                     -- 4
#eval dyadicAdd 2 (dyadicAdd 2 (2 ^ 2) 1) 1     -- 4
#eval dyadicAdd 2 (2 ^ 2) (dyadicAdd 2 1 1)     -- 6
#eval dyadicAdd 3 (2 ^ 3) 1                     -- 8
#eval dyadicAdd 3 (dyadicAdd 3 (2 ^ 3) 1) 1     -- 8
#eval dyadicAdd 3 (2 ^ 3) (dyadicAdd 3 1 1)     -- 10

-- M4 `3 + 1` Fishburn interval order witness:
-- a = ⟨0, 0⟩, b = ⟨1, 0⟩, c = ⟨2, 0⟩, d = ⟨1, 1⟩
#eval decide (intervalLt ⟨0, 0⟩ ⟨1, 0⟩)         -- true
#eval decide (intervalLt ⟨1, 0⟩ ⟨2, 0⟩)         -- true
#eval decide (intervalLt ⟨0, 0⟩ ⟨1, 1⟩)         -- false
#eval decide (intervalLt ⟨1, 1⟩ ⟨2, 0⟩)         -- false
#eval decide (intervalIndiff ⟨1, 0⟩ ⟨1, 1⟩)     -- true

-- `certifyTop1` boundary tests:
#eval certifyTop1 []                                                -- empty
#eval certifyTop1 [⟨10, 2⟩]                                         -- certifiedSafe 0 ⟨10, 2⟩
#eval certifyTop1 [⟨10, 1⟩, ⟨15, 1⟩, ⟨8, 2⟩]                        -- certifiedSafe 1 ⟨15, 1⟩
#eval certifyTop1 [⟨13, 1⟩, ⟨15, 1⟩]                                -- ambiguous 1 ⟨15, 1⟩ [0]
#eval certifyTop1 [⟨12, 1⟩, ⟨15, 1⟩]                                -- certifiedSafe 1 ⟨15, 1⟩
#eval certifyTop1 [⟨10, 0⟩, ⟨15, 1⟩, ⟨13, 2⟩, ⟨5, 1⟩]               -- ambiguous 1 ⟨15, 1⟩ [2]
#eval certifyTop1 [⟨0, 0⟩, ⟨10, 1⟩, ⟨6, 0⟩, ⟨0, 5⟩]                 -- certifiedSafe 1 ⟨10, 1⟩
#eval certifyTop1 (uniformizeErr [⟨0, 0⟩, ⟨10, 1⟩, ⟨6, 0⟩, ⟨0, 5⟩]) -- ambiguous 1 ⟨10, 5⟩ [0, 2, 3]

-- `certifyTopK` boundary tests (sureWinners, boundary):
#eval let r := certifyTopK 2 [⟨100, 2⟩, ⟨90, 2⟩, ⟨50, 2⟩, ⟨40, 2⟩]; (r.sureWinners, r.boundary)
-- ([0, 1], [])
#eval let r := certifyTopK 2 [⟨100, 2⟩, ⟨60, 5⟩, ⟨58, 5⟩, ⟨10, 2⟩]; (r.sureWinners, r.boundary)
-- ([0], [1, 2])
#eval let r := certifyTopK 2 [⟨100, 2⟩, ⟨60, 5⟩, ⟨50, 5⟩, ⟨10, 2⟩]; (r.sureWinners, r.boundary)
-- ([0], [1, 2]) exact boundary tie: 50+5 = 55 = 60-5
#eval let r := certifyTopK 2 [⟨100, 2⟩, ⟨60, 5⟩, ⟨49, 5⟩, ⟨10, 2⟩]; (r.sureWinners, r.boundary)
-- ([0, 1], []) 1-unit safe margin: 49+5 = 54 < 55 = 60-5

-- `Wal/Model.lean` concrete boundary tests:
#eval let s := replay ([] : WalStore String Nat String) [.upsert "a" 1 "p1", .upsert "b" 2 "p2", .upsert "a" 3 "p3", .delete "b"]; (lookup s "a", lookup s "b", noTombstones (compact s), liveEntries (compact s))
-- (some (3, "p3"), none, true, [("a", 3, "p3")])
#eval let s := replay ([] : WalStore String Nat String) [.upsert "a" 1 "p1", .updatePayload "a" "q1", .updatePayload "zz" "q2", .upsert "b" 2 "p2", .clear, .upsert "c" 4 "p4", .updatePayload "c" "q4"]; (lookup s "a", lookup s "zz", liveEntries s)
-- (none, none, [("c", 4, "q4")])
#eval let ex : String → Option Nat := fun p => if p = "t5" then some 5 else none; let s := replay ([] : WalStore String Nat String) [.upsert "a" 1 "t5", .upsert "b" 2 "p"]; (lookupAt (expiresAlive ex) 4 s "a", lookupAt (expiresAlive ex) 5 s "a", purgeLog (expiresAlive ex) 5 s, liveEntries (purge (expiresAlive ex) 5 s))
-- (some (1, "t5"), none, [WalOp.delete "a"], [("b", 2, "p")])

-- `Guard/Vertical.lean` concrete boundary tests:
#eval asymBlockDotShifted [2, -3, 5] [-128, 0, 127] 4 (-100) 3
#eval exactDot (scaleVec 4 [2, -3, 5]) (reconstructAsym (-100) 3 (shiftVec 128 [-128, 0, 127]))

-- `Wal/Calls.lean` concrete checks: whole calls only.
#eval recoverWhole (encodeCalls [[1], [2, 3, 4], [5]]) []               -- [1, 2, 3, 4, 5]
#eval recoverWhole ((encodeCalls [[1], [2, 3, 4], [5]]).take 3) []      -- [1]
#eval recoverWhole ((encodeCalls [[1], [2, 3, 4], [5]]).take 4) []      -- [1, 2, 3, 4]
