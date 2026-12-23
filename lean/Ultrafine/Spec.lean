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
  intervals and fixed edge cases (`rust/tests/differential_lean.rs`).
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
* `--mode block`: the block bounds and the tile drop of the Dot and L2 scans against `BlockOk`
  (`Spec/Metric`), with cutoffs at and next to the block key.
* `--mode cosine-skip`: the centre below which the cosine scan skips a document, against
  `lazyVThresh` (`Spec/Streaming`), including the ends of the `i64` range.
* `--mode wrap`: the scores of the batch and filtered kernels of the running CPU, accumulated
  modulo `2^32` where the kernel has such a form, against the exact sum of
  `asymBlockDotShifted` (`Spec/Dot`). Where the engine's norm test selects `i32`, they must be
  equal.
* `--mode search`: `searchRun` (`Spec/Exact`), from both passes' intervals and the exact keys to the
  ranking, the ties and the certificate, against `search` and `search_hybrid` of a store, after
  checking that the engine's intervals contain the keys. `lean_bridge::search_rows` recomputes the
  intervals and keys on an index of the same rows with the engine's score maps.
* `--mode scores` and `--mode dot-blockwise`: `certifyTop1` and `trackedDotScaled` /
  `sumTracked`, driven by `bench/run_benchmark.py` only. They do not run in `cargo xtask verify`.

Proved, but the Rust code is not compared against Lean:

* `Spec/Dot`: the Cauchy–Schwarz error bounds (`rust/src/simd/`).
* `Spec/Streaming`: a scan split over threads returns the certificate of `certifyTopK`. The
  shared cutoff is any cutoff an accumulator had, however stale; that the relaxed atomic returns
  only such values is assumed. `rust/tests/component_threads.rs` compares the certificates of
  1 and 8 threads.
* `Spec/Metric`: the choice of the shift (`IntMapSpec::build`, `HybridMapSpec::build`). Its inputs,
  `u_sq_bound`, the largest error and `MapBounds::maps_fit`, are Rust code without a Lean model.
* `Spec/Rrf`: the fraction order and the overflow bound (`rust/src/rrf.rs`; the accumulation has a
  Rust-side rational oracle).
* `Spec/Ttl`: purge (`rust/src/ttl.rs`).
* `Spec/Calls`: whole-call recovery (`rust/src/disk/wal/`, `CALL_END`).
* `Spec/Layout`: the Main + Delta id overlay, chunk merges and folds
  (`rust/src/store/{ids,chunks}.rs`), the masked segmented scan (`rust/src/engine/`), and the
  layered payload-index and TTL overlay (`MetaLayers`, `ExpiryLayers`).

Outside Lean: SIMD lane layout and the agreement of each ISA path with scalar code
(`rust/tests/simd_parity.rs`), float → integer quantization, mmap, binary WAL framing and
CRCs, `fsync` and rename ordering, threads.
-/
