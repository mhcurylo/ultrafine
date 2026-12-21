# Standalone Invariance Suite — Architecture & Delegation Brief

**Audience:** Opus (Architect & Reviewer) overseeing Sonnet subagents (Implementers).
**Goal:** Build a small, standalone, local-only invariance test suite in `bench/` that measures **self-agreement** (`self_set@k` and `self_ord@k`) across controlled perturbations.
**Non-Goal:** This is **not** a performance benchmark, not a cloud sweep, and not an external-oracle accuracy benchmark. Report zero latency/QPS columns.

## 1. Core Thesis & Contract Boundaries

Keep the two distinct notions of determinism separate throughout the architecture and output:

1. **Replay / execution determinism:** Same logical corpus, same ingest order, same config, different execution regime (`1T` vs. `4T`, or `Q=1` vs. batched `Q=256`).
2. **History / algebraic invariance (extensionality & monoidality):** Same logical set of vectors under insertion-order permutation, delete/re-insert churn (pre- and post-compaction), or shard-then-merge (`build(A ⊔ B)` vs. merged shards).

### Four-Way Failure Taxonomy (Locked Roster)

| Target | Failure Class Tested | Expected Behavior / Honest Framing |
| :--- | :--- | :--- |
| **`ultrafine`** | Total integer fold (control) | `1.0` self-agreement (and `state_hash()` equality where applicable) strictly inside its committed `INT16` integer contract. Do not conflate `f32 -> i16` ingest quantization seams with engine drift. |
| **`FAISS Flat (FP32)`** | Non-associative arithmetic | Exact peer; expected to pass set-level permutation/churn, but may drift on strict order or near-ties across thread/batch reduction paths (`1T` vs. `4T`, `Q=1` vs. `Q=256`). |
| **`Qdrant Edge (HNSW)`** | Topological / history dependence | Embedded DB contrast peer (in-process Rust shard); failing permutation, delete/re-insert churn, and shard-merge is a **structural property** of mutable proximity graphs, not a bug. |
| **`PDX IVF-F32 (nprobe=ALL)`** | Probabilistic pruning + clustering | Exhaustive-probe IVF contrast peer; tests whether scanning *every* partition still drifts due to random orthogonal rotation (ADSampling), k-means centroid shifts, and tombstone slots. |

### Honest Framing & Engine-Specific Guardrails

* **Fixed `k` everywhere:** Run the exact same distinct queries with the exact same fixed `|R| = k` (e.g., `k = 10`) on every engine. Never enable `with_ties` or variable-length rescoring in competitor comparisons.
* **PDX variant cap:** Test **only** `PDX IVF-F32` with `nprobe=ALL` (do not pad the table with `nprobe=64` or `SQ8`/`SAQ4`).
* **PDX replay vs. structural drift:** Because PDX uses k-means clustering and a random orthogonal rotation matrix, separate **replay** (same order, pinned seed if exposed) from **permutation** and **shard-merge** so results distinguish unseeded PRNG variance from history-dependence.
* **PDX native churn:** Use PDX's native `append` and tombstone-based `delete` APIs for churn rather than contrived full rebuilds.
* **PDX thread-flip rule:** Mark `1T` vs. `4T` explicitly as `N/A` for PDX (`pdxearch`'s single-query Python interface executes single-threaded). Do not wrap PDX in a Python thread pool or report it as "passing" parallel invariance.

## 2. Scope & Environment Guardrails

### Hard Boundaries (Zero Exceptions)

* **Frozen paths:** Do **not** touch `rust/src/`, `lean/`, `crates/`, or existing performance benchmark scripts. All new work lives in `bench/`.
* **Environment:** Use `bench/.venv/bin/python` exclusively. Never `pip install` into the venv.
* **Typing:** All new code must pass `bench/.venv/bin/mypy --strict`.
* **Subprocess isolation:** Every thread-count configuration (`1T` vs. `4T`) and perturbation run must execute in a **separate subprocess** (using the repo's existing core-pinning conventions) so process-global thread pools cannot leak across runs.
* **Query hygiene:** Evaluate agreement strictly on **distinct** queries (never `np.resize`-tiled repeats).

### Minimal Data Slice (Mac-Friendly)

Keep the default run fast enough to finish locally in minutes:

* **Dataset:** One small-to-medium pinned slice (e.g., `scifact` ~5k and/or a fixed 25k–50k `arXiv` slice).

## 3. Architecture Responsibilities (For Opus to Finalize)

Before spawning Sonnet subagents, Opus should inspect the existing `bench/` adapters/fixtures and installed wheel signatures (`qdrant_edge`, `faiss`, `pdxearch`) and lock down:

1. **Module layout:** A clean, minimal structure (e.g., a small pure grader module, a perturbation/fixture generator, thin engine wrappers reusing existing `bench/` adapter patterns, and a single CLI entrypoint `bench/test_invariance.py`).
2. **Exact perturbation definitions:**
   * **P0 — Replay (same order):** Build twice on the identical input order (pinned seed where supported) to separate PRNG drift from structural drift (especially for PDX and HNSW).
   * **P1 — Execution regime:** `1T` vs. `4T` (and optionally `Q=1` vs. `Q=256`) on the same snapshot (`N/A` for PDX `1T` vs. `4T`).
   * **P2 — Permutation:** Same vector set ingested in two deterministic shuffled orders (at `1T`).
   * **P3 — Churn:** Ingest $S$, delete a fixed 10–20% subset, re-insert the exact same subset using native delete/insert APIs; compare against a clean build (noting pre- and post-compaction behavior per engine).
   * **P4 — Shard-merge:** `build(A ⊔ B)` vs. querying two disjoint shards `build(A)` and `build(B)` and merging top-$k$ by `(score desc, id asc)`.
3. **Pure grading contract:**
   * `self_set@k`: mean $|R_A \cap R_B| / k$ over distinct queries.
   * `self_ord@k`: fraction of distinct queries with exact sequence equality `R_A == R_B`.
   * Optional `state_hash_eq` boolean for `ultrafine`.
4. **Output format:** Clean JSON artifact + compact Markdown summary table (zero timing/QPS columns), with explicit metadata (dataset, `n_docs`, `n_distinct_queries`, `k`, engine versions, and explicit `N/A` cells where applicable).

## 4. Subagent Delegation Plan (For Sonnet Subagents)

Split implementation into small, non-overlapping tickets with clear file ownership:

* **Ticket A — Pure Grader & Perturbation Spec:** Deterministic fixture slicing, permutation/churn/shard splitters, and the pure `self_set@k` / `self_ord@k` comparator + unit tests.
* **Ticket B — Subprocess Runner & `ultrafine` Adapter:** Core-pinned subprocess orchestration, `ultrafine` execution across P0–P4, and `state_hash()` verification.
* **Ticket C — Competitor Adapters (`FAISS Flat`, `Qdrant Edge HNSW`, `PDX IVF-F32 nprobe=ALL`):** Thin wrappers matching the exact fixed-`k`, ID-and-score-only contract, native churn APIs, and PDX `N/A` / seed rules.
* **Ticket D — CLI & Markdown/JSON Reporter:** Single entrypoint (`bench/test_invariance.py`), clean summary table, and smoke run on `scifact`.

## 5. Monitoring & Review Checklist (Opus Referee Gate)

Opus must audit every Sonnet diff before merging and reject any PR that violates these checks:

* [ ] **No scope creep:** Zero edits to `rust/src/`, `lean/`, or existing performance harnesses.
* [ ] **No silent fairness bugs:** Same fixed `k`, same distinct queries, `with_payload=False` / `with_vector=False` (IDs + scores only), no `with_ties` in competitor cells.
* [ ] **Real isolation:** `1T` and `4T` run in separate subprocesses; core budgets are respected; PDX `1T` vs. `4T` is recorded as `N/A`.
* [ ] **Honest assertions:** HNSW/PDX drift is recorded as measured data (with P0 replay separated from P2–P4), not hacked around or treated as a test-runner crash; `ultrafine` asserts `1.0` self-agreement (and `state_hash` match) strictly within its integer contract.
* [ ] **Gates pass:** `bench/.venv/bin/mypy --strict` passes with 0 errors, unit tests for the grader pass, and a local smoke run completes cleanly on macOS.