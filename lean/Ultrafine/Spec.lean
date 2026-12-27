import Ultrafine.Spec.Basic
import Ultrafine.Spec.Interval
import Ultrafine.Spec.Dot
import Ultrafine.Spec.TopK
import Ultrafine.Spec.Metric
import Ultrafine.Spec.Streaming
import Ultrafine.Spec.Exact
import Ultrafine.Spec.Rrf
import Ultrafine.Spec.Wal
import Ultrafine.Spec.Ttl
import Ultrafine.Spec.Calls
import Ultrafine.Spec.Layout

/-!
# Specification of the verified kernel

The `Spec/*.lean` files state what the proofs in `Guard/` and `Wal/` guarantee. Each file
restates the types and definitions its theorems mention, as pins the kernel checks against the
source, and then the headline theorems with their exact hypotheses. Each theorem is proved by
applying the original, so `lake build` fails if a definition or statement here differs from
the code. `AxiomCheck.lean` audits every theorem named here.

What the pins do not cover: lemmas in `Ultrafine/Arith` and intermediate lemmas in `Guard/`
and `Wal/` (proof plumbing), and the `Blur` library (a toy model, not used by the engine).

Reading order:

| File               | Models                                                  |
|--------------------|---------------------------------------------------------|
| `Spec/Basic`       | `AtIdx`, `Mem`, `SameLen`, `SortedBy` list predicates    |
| `Spec/Interval`    | `TrackedVal` score intervals, containment, strict order |
| `Spec/Dot`         | exact and quantized dot products, error bounds          |
| `Spec/TopK`        | top-1 / top-k certificates and tie classes              |
| `Spec/Metric`      | Dot / L2 / hybrid keys, floor shift and range, prune    |
| `Spec/Streaming`   | the scan in pieces: shared cutoffs, merges, skips       |
| `Spec/Exact`       | a dense search returns the brute-force top `k` and ties |
| `Spec/Rrf`         | exact RRF fraction order, accumulation, overflow bound  |
| `Spec/Wal`         | logical WAL replay, checkpoint, compaction              |
| `Spec/Ttl`         | read-time expiry and purge                              |
| `Spec/Calls`       | crash-atomic multi-op calls                             |
| `Spec/Layout`      | Main + Delta overlay, chunk merges, folds, masked scan, |
|                    | layered filters / TTL masks, layered sparse top-k       |

## Trust boundary

A theorem about a Lean function says something about Rust only where Rust computes the same
function.

Rust output compared against the `ultrafine-guard` executable (`Main.lean`):

* `--mode topk`: `certifyTopK` against `certify_topk_scores` on Rust-produced cosine
  intervals and edge cases including `k = 0` and empty score lists (`rust/tests/differential_lean.rs`).
* `--mode wal-replay`: `applyOp` / `compact` / prefix replay against a persisted and reopened
  Rust store, including `open_readonly_at` (`rust/tests/differential_lean.rs`).
* `--mode sparse-layers`: `topTies` over the union of per-layer candidates against
  `search_sparse` with ties on a store whose sparse rows span Main and tail chunks
  (`rust/tests/differential_lean.rs`).
* `--mode metric`: the per-document Dot / L2 / hybrid stage (floored centre, radius `+ 2`)
  and lazy-prune decision against `StepOk` (`Spec/Metric`), over the engine's input ranges and
  cutoffs at and up to 3 above the floored upper key (`rust/tests/differential_lean.rs`). It checks the `lean_bridge` entry
  points, which run the scan loop's `stage` / `skips`; the loop's arguments to them are covered
  by the brute-force component tests only.
* `--mode block`: the per-block bounds (`BlockBound::of`), merged all-block bounds
  (`BlockBound::over`, used by `IntMap::push_ids`), and the tile drop of the Dot and L2 scans
  against `BlockOk` (`Spec/Metric`), with cutoffs 1 to 3 above the floored block key and the
  empty-heap sentinel.
* `--mode cosine-skip`: the centre below which the cosine scan skips a document, against
  `lazyVThresh` (`Spec/Streaming`), including the ends of the `i64` range.
* `--mode wrap`: the scores of the single-query (`values`, `gather_values`, `score`, `score_ids`)
  and batched (`RowBatch::score` / `RowBatch::values` for `Q = 2, 3, 4`) kernels of the running
  CPU, accumulated modulo `2^32` where the kernel has such a form, against the exact sum of
  `asymBlockDotShifted` (`Spec/Dot`). Where the engine's norm test selects `i32`, they must be
  equal.
* `--mode search`: `searchRun` (`Spec/Exact`), from both passes' intervals and the exact keys to the
  ranking, the ties and the certificate, against `search`, `search_batch`, and `search_hybrid` of
  a store (including `k = 0`, empty filter results, `k > total`, `shift > 0` across Dot / L2 /
  hybrid, and tombstoned multi-segment stores), after checking that the engine's intervals contain
  the keys. `lean_bridge::search_rows` recomputes the intervals and keys on an index of the same
  rows with the engine's score maps.
* `--mode scores` and `--mode dot-blockwise`: `certifyTop1` and `trackedDotScaled` /
  `sumTracked`, driven by `bench/run_benchmark.py` only. They do not run in `cargo xtask verify`.
* `--mode rrf`: exact weighted RRF (`rrf_fuse`) against `sumTerms` and `Frac.before`
  (`Spec/Rrf`), checking hit order, id tie-breaks (including 128-bit UUIDs), reduced rational
  values `(num, den)`, zero weights, list-order permutations, and limits
  (`rust/tests/differential_lean.rs`).
* `--mode ttl`: `VerifiedStore` + `ManualClock` reads (`list`, `get`, `search`), exact
  `now == expires_at_ms` boundaries, clock rewind before and after `purge_expired`, `compact`,
  `clear`, and disk reopen against `lookupAt` and `purge` (`Spec/Ttl`, `rust/tests/differential_lean.rs`).
* `--mode calls`: persisted WAL truncated at every frame boundary, at the middle and the last byte
  of every frame, and at one offset inside the header, reopened via
  `VerifiedStore::options().load`, against `encodeCalls`, `recoverWhole`, and `replay` (`Spec/Calls`, `rust/tests/differential_lean.rs`).
* `--mode dot-l2`: `lean_bridge::dot_l2_rows` exact/quantized vectors (`q`, `q_hat`, `d`, `d_hat`),
  L2 norm bounds (`q_l2`, `r_l2`, `q_res_l2`, `d_hat_l2`), and Stage-1 / Stage-1.5 intervals
  against the enclosures of `Spec/Dot` (`trackedDotL2_sound` in `Guard/TopK.lean`,
  `trackedDotBothL2_sound` in `Guard/Vertical.lean`; `rust/tests/differential_lean.rs`).
* `--mode streaming`: the certificate of multi-segment `search_segments_f32` (thresholds and class
  sizes) against `scanSegmented`, `scanSegmentedRev`, and `certifyTopK` (`Spec/Streaming`,
  `rust/tests/differential_lean.rs`). Filtered and unfiltered cases run below
  `SCAN_PAR_MIN_DOCS`, so on one thread; the 4-thread scan with a shared cutoff is compared
  unfiltered only. Where the boundary exceeds 64 documents Rust refines it, and only an upper
  bound on the class sizes is checked.
* `--mode delta`: persisted delta chunks past `DELTA_MIN` (chunk creation, partial and full
  merges, disk fold into new Main, post-fold chunks, `clear`, and RAM/mmap reopen) against
  `Delta`, `deltaBuild`, `Delta.seq`, and `replay` (`Spec/Layout`, `rust/tests/differential_lean.rs`).
  The script takes its merges and folds from the directories Rust wrote: what a read returns is
  compared, when to merge or fold is not.
* `--mode layers`: `MetaLayers` 3-valued evaluation (`Plan3`, `overlay3`) and `ExpiryLayers`
  2-valued masks (`overlay`) across 0, 1, and 2 active delta layers (`main`, `frozen`, `active`),
  checking disjointness, confinement and overlay equality (`Spec/Layout`,
  `rust/tests/differential_lean.rs`). The test itself checks `Plan3.Sound` of the combined plan,
  slot by slot, against the live payloads.

Proved, but the Rust code is not compared against Lean:

* `Spec/Metric`: the choice of the shift (`IntMapSpec::build`, `HybridMapSpec::build`) and the
  Cosine `i64` interval bound. The inputs `u_sq_bound`, the largest error and `MapBounds::maps_fit`
  are Rust code without a Lean model.

Assumed, neither proved nor tested against Lean:

* `Spec/Streaming`: a relaxed atomic returns only cutoff values previously held by some
  accumulator.

Outside Lean: SIMD lane layout and the agreement of each ISA path with scalar code
(`rust/tests/simd_parity.rs`), float → integer quantization, mmap, binary WAL framing and
CRCs, `fsync` and rename ordering, threads.
-/
