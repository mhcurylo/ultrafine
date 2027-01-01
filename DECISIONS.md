# Decisions

Append-only decision log (MADR-lite). Statuses: IMPLEMENTED, ACCEPTED, PROPOSED, TABLED, KILLED, REJECTED. 
Format and rules: `.claude/skills/decisions/SKILL.md`. Grep before proposing; respect **Revive if**. 

## D-001 IMPLEMENTED: Start as an ultrafinitist toy: finite-resolution orders (`blurLt`) in Rocq and Lean (2026-12-08)
**Decision:** Formalize finite-resolution order theory: `blurLt k` (a Luce semiorder whose classical laws break at exact thresholds `k`, `k+1`), dyadic snapped addition, tracked-error `(val : Int, err : Nat)` pairs (a Fishburn interval order). Resolution lives in the operations, numbers stay plain `Nat`/`Int`. Dual Rocq 9 + Lean 4 through M3, to separate type theory from surface syntax.
**Why:** An ultrafinitist reading (numerals as finite inscriptions, no completed infinities) made concrete and machine-checked.
**Rejected:** `Fin N` capping (overflow obligations on every line); Mathlib / ℝ representation theory (already done classically, see D-004).
**Refs:** `ultrafine-learn` `eff1026`, `c9fb8ce`; `rocq/` (frozen), `lean/Ultrafine/{BlurCore,Semiorder,PhaseTransition,DyadicAdd,IntervalOrder}.lean`.

## D-002 IMPLEMENTED: Zero-axiom proof gate (2026-12-08)
**Decision:** No `propext`, `Quot.sound`, `Classical.choice`, `Real`, `Lean.ofReduceBool` or Mathlib anywhere in `lean/`. `AxiomCheck.lean` must show every symbol axiom-free; the minimum symbol count is enforced by `xtask` (204 as of 16d).
**Why:** The cleanest audit badge ("does not depend on any axioms", matching Rocq's "Closed under the global context"). Not because `propext`/`omega` break finitism: they add no non-computable objects.
**Rejected:** Allowing `[propext, Quot.sound]` in Lean. It would delete most of the ~1,050 lines of hand-written `NatArith`/`IntArith`, at the cost of the badge.
**Revive if:** proof boilerplate becomes prohibitive for a needed theorem (the original Stage 2 escape hatch).
**Refs:** `lean/Ultrafine/AxiomCheck.lean`, `xtask/src/main.rs`.

## D-003 IMPLEMENTED: Lean 4 is the primary prover after M3; Rocq frozen (2026-12-09)
**Decision:** Continue only in Lean 4; keep `rocq/` as a frozen M1–M3 archive (never modified).
**Why:** Proof and executable in one toolchain (`ultrafine-guard` binary used as a differential oracle, zero spec-to-code gap). Larger 2026 Lean community. Direct comparability with DeepMind's `FishburnSemiorder.lean`.
**Rejected:** Rocq + Rust/Python. `lia` is genuinely axiom-free, so the proofs would be ~5× shorter, but a separate mirror of the code would have to be audited.
**Refs:** `rocq/`, `lean/Main.lean` (`ultrafine-guard`).

## D-004 IMPLEMENTED: Application: certified exact top-k for quantized vector retrieval (RAG) (2026-12-09)
**Decision:** Retrieval is the showcase for integer Fishburn interval orders in real programs. A query is a depth-1 dot product over quantized embeddings. Each candidate's score is an integer interval; a top-k is certified when the intervals separate, and the boundary falls back to exact INT16.
**Why:** Precedent: Zhou et al. (arXiv:2609.24322) showed with a semiorder over ℝ that quantization flips top-1 retrieval. Their bound is empirical, FP-calibrated and probabilistic. Ours is deterministic, oracle-free and machine-checked over integers. Depth 1 avoids Moore's wrapping effect.
**Rejected:** Certifying deep networks / LLM layers (errors blow up through the layers). An academic workshop paper first (a runnable artifact first; a paper only if engineers engage).
**Claims policy:** Cite prior art. Never claim we found the quantization ↔ semiorder link, interval arithmetic (Moore), Galois connections (Cousot), or non-associative snapped addition (Burgin, Flocq). Never claim `Nat` was removed from the metatheory; it is our model, and still better than the reals.
**Refs:** `lean/Ultrafine/{DotGuardrail,TopKGuardrail}.lean`.

## D-005 IMPLEMENTED: Product in Rust with Python bindings; Lean stays the kernel and oracle (2026-12-09)
**Decision:** `ultrafine-vec` is a Rust crate (exact integer widths, SIMD) with PyO3/NumPy bindings that release the GIL. The core Python wheel depends only on `numpy`; framework adapters are optional extras. The Rust code matches Lean via bit-for-bit differential tests against `ultrafine-guard`.
**Why:** Performance and popularity: Rust for speed and safety, Python because that is where RAG users are.
**Rejected:** Building retrieval inside the proof assistant. Go (weaker fit for numeric code and Python bindings).
**Refs:** `rust/`, `rust/tests/differential_lean.rs`, `rust/pyproject.toml`.

## D-006 IMPLEMENTED: Consumers' own contracts define correctness: LangChain, LlamaIndex, Mem0, Rig (2026-12-10)
**Decision:** One core (`VerifiedStore` with a unified `FilterExpr`), thin adapters for 4 frameworks, each tested with the framework's own suites. LangChain `VectorStoreIntegrationTests` 24/24 and `RetrieversIntegrationTests` 4/4 with no overrides or xfails. Mem0's score-normalization and threshold suites. Full interface suites for LlamaIndex and Rig, which ship no shared suite. Core features came from their traps: any `dim ≥ 1` (LangChain tests use 6), `upsert` vs strict `update -> bool`, `[0, 1]` scores with no implicit threshold, LlamaIndex missing-key filter semantics, 1:N `doc_id`.
**Why:** Users test against what they already use; an upstream contract is an external definition of "works". One filter engine instead of four.
**Rejected:** The duck-typed shims in `rag.py` (untested); separate filter code per framework.
**Refs:** `rust/python/ultrafine_vec/integrations/`, `crates/rig-ultrafine/`, `rust/tests/test_*_contract.py`.

## D-007 IMPLEMENTED: Component and consumer tests, no unit tests, almost no mocks (2026-12-10)
**Decision:** Test real `VerifiedIndex`/`VerifiedStore`, real tempdirs and mmap, real wheels and real upstream classes, on a near-real fixture (64 real bge-small vectors, `scifact_mini_bge`). Unit tests only for integer-math boundaries and SIMD-vs-scalar parity. Stubs only for faults that cannot be triggered naturally (a failing embedder, corrupted files). High coverage gate (95%, later 99%, Rust lines and Python branches) reached through component tests. Property tests (`proptest`) were added for invariants.
**Why:** AI-written unit tests risk hallucinating the behaviour they test and have low leverage; real components catch real bugs.
**Rejected:** Mocked unit tests of internals.
**Refs:** `rust/tests/`, `rust/tests/fixtures/`, `xtask/src/main.rs` (coverage gate). See D-028 for coverage vs speed.

## D-008 IMPLEMENTED: Tooling: `cargo xtask verify` + nextest, repo-local tools only (2026-12-10)
**Decision:** One entry point, `cargo xtask verify [--coverage|--full]` (fmt, clippy `-D warnings`, the Lean gate, nextest, maturin, pytest). Tools live in `.tools/`, `.venv-test/` and `mise.toml`.
**Why:** User rejects Makefile/justfile; global installs and dotfile edits are off limits.
**Rejected:** Makefile, justfile, brew / global pip installs.
**Refs:** `xtask/`, `.config/nextest.toml`, `mise.toml`.

## D-009 IMPLEMENTED: Benchmark against quantized ANN and the frameworks' default stores (2026-12-10)
**Decision:** Compare against FAISS (Flat, SQ8 ± rescore), Qdrant (HNSW+INT8, exact), USearch, hnswlib, LanceDB, Chroma, cwida/PDX (from 2026-12-11), and the frameworks' built-ins (LangChain InMemory, LlamaIndex SimpleVectorStore, Mem0 FAISS, Rig InMemory). Metrics: ExactSet@10 vs INT16-ref, latency at 1T and NT, RSS, BEIR NDCG parity (scifact, nfcorpus) with 0 false-safe certificates.
**Why:** Show the corner nobody else holds: 100% exact top-k at ~3.5× less RAM than FP32, while raw INT8 ANN drops to 44–89% ExactSet@10.
**Refs:** `bench/`, `refs/competition/`.

## D-010 TABLED: GPU / Metal compute (2026-12-10)
**Decision:** No GPU.
**Why:** None of the 4 consumers expects one. NEON integer scans (0.56 ms/q at 100k) are already below GPU dispatch latency (0.1–0.3 ms per query) on unified memory.
**Revive if:** 10M+ batch or unfiltered scans are needed. Even then only Pass 1 on the GPU (Metal/wgpu, zero-copy shared buffers); certification and the exact fallback stay on the CPU.

## D-011 TABLED: Verifying the Rust code directly (Anneal / Aeneas) (2026-12-10)
**Decision:** We wanted Google's Anneal (Lean 4 / Aeneas verifier for Rust, incl. unsafe) instead of testing. We settled on differential testing: Rust vs the compiled Lean oracle `ultrafine-guard`, plus `proptest` invariants (SIMD parity, Cauchy–Schwarz bound soundness, top-k vs brute force, persistence round trip).
**Why:** Anneal did not support our architecture.
**Revive if:** Anneal supports our platform.
**Refs:** `19a995b`, `rust/tests/proptest_invariants.rs`.

## D-012 IMPLEMENTED: Crash-safe storage from standard patterns and crates (v0.3) (2026-12-11)
**Decision:** An append-only checksummed WAL (`UFW1`), immutable generations swapped by an atomic `manifest.json` rename, an exclusive `.lock` (`std::fs::File::try_lock`), a durability knob (`FsyncPolicy`), disk-backed payloads read only for final hits (`UFP1`), streaming compaction, opt-in roaring/BTreeMap payload indexes. Lean models only the logical algebra (replay, checkpoint, crash prefix, compaction). Rust `proptest` covers bytes, CRCs and torn writes. Recovery: a torn or bad-CRC *tail* frame is a crash, so truncate to the last valid frame and continue; a header mismatch or corruption before the tail is a hard `CorruptWal` error. A new generation is live only after the manifest rename and directory sync, and old files are deleted after that.
**Why:** Rewriting everything on each mutation was slow and had a crash window; two processes could corrupt one directory; JSON payloads in RAM ate the memory savings. All of these are solved problems.
**Rejected:** Hand-rolled checksums or lock FFI (use `crc32fast` and std). Modelling fsync or page caches in Lean. Background compaction threads. `redb` (embedded transactional key-value store) for payloads: keep it simple and inside our own commit domain (one WAL + manifest, covered by `WalModel`) instead of a second storage engine with its own transactions that our proofs do not cover.
**Refs:** `rust/src/{wal,payload,meta_index}.rs`, `lean/Ultrafine/WalModel.lean`, `a9ee3b9`, `27d0937`, `36c1aa3`.

## D-013 IMPLEMENTED: Positioning: own certified embedded search up to ~1–2M vectors (2026-12-11)
**Decision:** Do not chase 10M+ approximate HNSW. Be the best exact, certified, embedded engine up to ~1–2M vectors per collection; close the single-thread scan gap to PDX instead.
**Why:** Fighting HNSW on unfiltered 10M+ corpora is a losing battle against geometry; exactness plus low RAM is defensible.
**Rejected:** ANN graph indexes.

## D-014 KILLED: IVF cluster pruning (2026-12-11)
**Decision:** No exact IVF: k-means clusters where a whole cluster is skipped when `q·c + ‖q‖·r` (centroid score plus radius) cannot reach the k-th score. Killed by measuring intra-cluster radii before writing any proof or code.
**Why:** On high-dimensional embeddings the radii were too large for the bound to skip clusters (numbers not recorded; D-018 hit the same geometry: 0% of tile boxes skippable). This started the rule: every research item gets a cheap kill test first.
**Rejected:** Approximate IVF with `nprobe` (gives up exactness, see D-013).
**Revive if:** a corpus with tight clusters where a radius kill test shows real skipping.

## D-015 IMPLEMENTED: Vertical micro-block tiles (`UFV3`) with SDOT / VNNI `i8×u8` kernels (2026-12-11)
**Decision:** Transposed 16-doc tiles of shifted `i8` codes, scanned with `vdotq_s32` (NEON dotprod), `_mm512_dpbusd_epi32` (AVX-512 VNNI) and AVX2, with a quantized query and its own Lean bound. Results stream through a top-k structure with no allocation.
**Why:** About 2× faster single-thread scans at the same RAM and the same exactness.
**Rejected:** The horizontal `i16×u8` widening layout (half the multiply-adds per cycle, plus per-doc reductions).
**Refs:** `e363a77`, `rust/src/simd/`, `lean/Ultrafine/VerticalGuardrail.lean`.

## D-016 KILLED: Hadamard / randomized rotations before INT4 (2026-12-11)
**Decision:** Killed by measurement.
**Why:** At most 1.5× fewer survivors (≈1.0× on arxiv and dbpedia) against a gate of ≥10×. Block-32 scales already absorb the outliers, embedding outliers are mild (max/rms 5–10), and a rotation preserves the residual norm.
**Revive if:** an LLM KV-cache / activation product with real 100× channel outliers.
**Refs:** [`bench/kill_hadamard_centering.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_hadamard_centering.py).

## D-017 KILLED: INT4 tier: low-rank integer projection + certified residual (absorbs PCA prefix pruning, centering and the INT4→INT8→INT16 cascade) (2026-12-12)
**Decision:** Killed by its engine gate after a working prototype.
**Why:** The prototype was exact and certified (integer Gershgorin, i64): 16–31% faster warm at 5–10T with 36–40% less RAM. But it was 33–49% slower at 1T, and cold it had 9× INT8's survivors (377 vs 42), so it tied or lost (dbpedia 1.9× slower). Prefix-only pruning died outright (arxiv k=128: 47k survivors). Plain INT4: "93% pruned" still means ~6,750 exact reads per query at 100k.
**Revive if:** a kill test shows ~5× fewer survivors, or exact rows are RAM-resident.
**Refs:** branch `v0.4-int4-proto`, [`bench/kill_lowrank_projection.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_lowrank_projection.py), [`bench/bench_pass_split.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/bench_pass_split.py).

## D-018 KILLED: Tile bounding boxes / zone maps (2026-12-12)
**Decision:** Killed by measurement.
**Why:** 0% of tiles skippable even with an oracle τ (k-means-sorted 16-doc tiles on 768–1536d: box bounds ≥ 1.18 > any cosine). Filtered search already visits only candidates.
**Refs:** [`bench/kill_tile_boxes.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_tile_boxes.py).

## D-019 IMPLEMENTED: Batched multi-query scan (GEMM-style) on NEON (2026-12-12)
**Decision:** Score up to 8 queries per pass over each tile; masked batch tiles for dense sorted filters (≥30% of docs).
**Why:** 3.2–3.6× throughput at Q=8 multi-thread, bit-identical results. Capped at ~1.7× at 1T by the per-block i64 epilogue. An SMMLA (i8mm) batch tier: +3–5% on Neoverse V3, −10% on M5, so it is auto-selected only off Apple.
**Refs:** `rust/tests/batch_kernel.rs`, `bench/bench_batch.py`.

## D-020 KILLED: Further SIMD candidates (2026-12-12)
**Decision:** Closed by measurement or bound. x86 batch kernels (0.98–1.03×: the shared epilogue dominates, so no hoist can win). NEON without dotprod (ARMv8.0 cores are obsolete; dotprod is ~16×). A faster NEON `dot_i16_i16` (<0.3% of a query). Masked dense-tile crossover by tiles hit (≈3% in a narrow band, losses elsewhere).
**Revive if:** a new CPU model in CI shows a win on the microbench baselines.
**Refs:** [`bench/baselines/`](https://github.com/mhcurylo/ultrafine/tree/bench-archive/bench/baselines), `rust/benches/microbench.rs`.

## D-021 TABLED: SME2 / AMX-INT8 / SVE2 kernels (2026-12-12)
**Why:** Nightly-only Rust intrinsics and no CI hardware (SME2, AMX). SVE2 vector length is 128 on Neoverse V2/V3, the same as NEON.
**Revive if:** the intrinsics stabilize and CI has the hardware (SVE2: wider vector length).

## D-022 IMPLEMENTED: Integers are the truth: no floats inside the "stabilization boundary" (2026-12-12)
**Decision:** f32 is frozen once at ingest into an exact INT16 row and a Q20.20 integer norm. Cosine, Dot and L2 scoring, pruning, ranking, thresholds, persistence and the WAL are exact integer arithmetic (i64/i128, u256 for thresholds); floats appear only when results are presented. The one exception: MMR re-ranks in f64.
**Why:** Determinism (bit-identical across machines and replays) and a Lean proof that runs end to end into `TopKGuardrail`. The kill test showed integer Dot/L2 costs nothing (0.98–1.02×).
**Rejected:** The f64 score map (probably sound, but unproven and outside Lean). Parallel per-doc columns (+4.5% cost; one 16-byte record instead). Deriving norms per query (+13%).
**Refs:** `lean/Ultrafine/{MetricGuardrail,ShiftEnclosure}.lean`, `rust/src/threshold.rs`, README "Determinism".

## D-023 IMPLEMENTED: Determinism is tested across architectures (2026-12-12)
**Decision:** `state_hash()` (BLAKE3 of the logical live state), plus a golden search transcript hashed per metric (ids, score bits, every certificate field; serial == parallel), checked on x86_64 and aarch64 CI. Golden corpora use only integer or dyadic inputs (no libm).
**Refs:** `rust/src/state_hash.rs`, `rust/tests/component_cross_arch.rs`.

## D-024 IMPLEMENTED: Ties are history-independent, and returning them is a policy (2026-12-12)
**Decision:** Exact-score ties break by `id` ascending, never by slot (16c). `ordered` was removed everywhere. `with_ties` / `max_results` (`TiePolicy::{Cut, IncludeAll, IncludeUpTo}`) return the whole tied class at rank k, and `cert.ties_beyond_k` always reports what `Cut` dropped (16d).
**Why:** Results must not depend on insertion or compaction history. Unordered results had no consumer. Cost: within noise (0.996–1.005×).
**Rejected:** Slot tie-break; the `ordered` flag.
**Refs:** `0ceb8d7`, `35305d1`, `lean/Ultrafine/TieClass.lean`, `bench/ab_store.py`.

## D-025 IMPLEMENTED: Hybrid search without NLP: bring-your-own sparse vectors and exact RRF (2026-12-12)
**Decision:** Sparse `(u32 dim, u16 w)` with one fixed scale per collection, column-oriented posting lists with block-max pruning (exact scores). `rrf_fuse` compares exact fractions, ties by id. Fusing dense + sparse in one call is left to the caller.
**Why:** Keep the crate to exact math; tokenizing and BM25 are solved elsewhere.
**Rejected:** Hand-rolled BM25; wrapping tantivy; sparse weights in roaring + `UFP1` (random reads for common terms); per-doc sparse scales (scores incomparable across docs); f64 RRF (order-dependent ties).
**Revive if:** real SPLADE queries show block ordering dominating (then consider MaxScore / DAAT block-max WAND).
**Refs:** `rust/src/{sparse,rrf}.rs`, `lean/Ultrafine/{SparseGuardrail,RrfOrder}.lean`.

## D-026 IMPLEMENTED: Group-commit WAL is opt-in; `EveryOp` stays the default; no background threads (2026-12-12)
**Decision:** `FsyncPolicy::GroupCommit`: one leader syncs outside the store lock for a whole cohort of writers. Calls are crash-atomic. Any failed sync poisons the handle.
**Why:** `EveryOp` is flat at ~257 ops/s whatever the thread count; group commit scales to ~5.9× at 8T. The default stays "visible ⇒ durable".
**Rejected:** Background flush threads (fork hazard; the roadmap rule is no background threads until a benchmark demands them).
**Refs:** `lean/Ultrafine/WalCalls.lean`, `rust/tests/component_group_commit.rs`.

## D-027 TABLED: Log-shipping read replicas (2026-12-12)
**Decision:** Not building it; single-node embedded store with one writer per directory.
**Why:** Our biggest advantage for now is embedded use; we do not need to build a distributed system.
**Revive if:** user asks for it. Then do it, and do it well.

## D-028 IMPLEMENTED: Performance over coverage (2026-12-12)
**Decision:** Never trade runtime speed for coverage metrics. Hard-to-cover kernels are split into `#[inline]` wrappers rather than restructured.
**Amends:** D-007.

## D-029 IMPLEMENTED: CI is minimal and identical across architectures (2026-12-12)
**Decision:** One matrix job (x86_64, aarch64) with identical steps (`xtask verify --coverage`, microbench). GitHub minutes are limited: push only when a Linux x86/ARM confirmation is needed, otherwise commit without pushing. Heavy benches are manual workflows (`perf-ab.yml`, `linux-io-bench.yml`).
**Note (2026-12-27):** `linux-io-bench.yml` is deleted. It built `rust/examples/linux_io_bench.rs`, which c7f330a had removed on 2026-12-18, so it could no longer run.
**Refs:** `.github/workflows/`.

## D-030 IMPLEMENTED: Benchmark methodology (2026-12-12)
**Decision:** Local runs use 4 threads on P cores only. macOS has no affinity API, so threads get QoS `USER_INTERACTIVE`, which rayon workers inherit. Remote runners have 2 CPUs pinned with `sched_setaffinity`. A/Bs interleave base and head processes and fail if the hits differ.
**Why:** Mixing P and E cores (an E core ≈ 1/6 of a P core) makes runs not comparable.
**Refs:** `bench/_cores.py`, `bench/check_cores.py`, `bench/ab_store.py`.

## D-031 TABLED: WebAssembly target (2026-12-12)
**Decision:** `wasm32` + `simd128` behind a `native` feature gate, single-threaded, no relaxed-simd. Design done, not built.
**Why:** User: "no WASM for now".
**Revive if:** user asks.

## D-032 ACCEPTED: Every benchmark takes `--cores` and pins to real cores (2026-12-12)
Amends D-030
**Decision:** Every timing benchmark (Python scripts, Rust microbench and examples) takes
`--cores N`, pins before the engine loads (P cores via QoS on macOS, affinity on Linux) and
prints the core setup in its results. Dev runs use 4, CI uses 2. Placement is checked with
`bench/check_cores.py`, including competitor servers run as separate processes.
**Why:** Only 3 of 27 scripts pinned; the rest mixed P and E cores, so their numbers are
not comparable with each other or across runs.
**Refs:** `bench/_cores.py`, `bench/check_cores.py`.

## D-033 ACCEPTED: Add Qdrant Edge, pgvector and a real sparse baseline to the comparison (2026-12-12)
Amends D-009
**Decision:** Add three comparisons, each one query per call, inside the `--cores` budget and at
matched durability (D-032): Qdrant Edge (in-process, `qdrant-edge-py`) for dense, filtered and
sparse search; pgvector (exact sequential scan with parallel workers capped at the budget, plus
HNSW) on a local Postgres; and a real SPLADE slice of scifact/nfcorpus against Qdrant's exact
sparse search and its server-side RRF hybrid, next to our sparse + RRF (D-025). Drop hnswlib from
the suite.
**Why:** Qdrant Edge is the one competitor built for our embedded positioning (D-013), and it
removes the "you paid for gRPC" objection. "Why not just use Postgres?" is the first question
anyone asks, and Postgres is the precedent for our group commit (D-026) and `WITH TIES` (D-024).
The sparse/hybrid claim has so far been checked only against our own brute force on synthetic
Zipf data.
**Rejected:** Seismic (approximate learned-sparse search; our claim is exactness, so the peer is
an exact engine). Revive if: it gains an exact mode, or users compare us with it.
DuckDB vss (sqlite-vec already fills the embedded-SQL exact-scan slot, and HNSW persistence is
experimental). Revive if: HNSW persistence becomes stable, or users ask for DuckDB.
pgvectorscale (DiskANN is approximate, and the build is Linux-centric; plain pgvector answers the
Postgres question). Revive if: pgvector rows draw "but pgvectorscale" replies.
hnswlib (Chroma runs it underneath, and FAISS HNSW + USearch cover standalone HNSW, so it only
added runtime). Revive if: Chroma moves off hnswlib.
**Refs:** `bench/_competitors.py`, `bench/durability_probe.py`.

## D-034 IMPLEMENTED: Pinned 4-core benchmark round (2026-12-13)
Closes D-032. Closes D-033.
**Decision:** Every benchmark in `bench/results.md` comes from one round run with `--cores 4` and the CPU-budget sampler. Qdrant Edge, pgvector (exact and HNSW, only for corpora of 512 MB or less) and an exact SPLADE baseline (Qdrant server and Edge, with their RRF hybrid) are in the suite, and hnswlib is not. `results.md` was rewritten from that round alone. Three runs exceeded the budget in a few windows during competitor index builds (peak 4.89 cores). They are reported as measured, not rerun.
**Why:** Earlier tables mixed 10-thread and unpinned runs, which are not comparable. The round also corrected a claim: at k=10 every query rescores 18–38 boundary rows on average, so the INT8 certificate alone almost never decides the top-k. The README said the exact fallback was rare.
**Refs:** `bench/results.md`, `bench/cache/*.json` (2026-12-12/13), [`bench/plot_presentation.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/plot_presentation.py).

## D-035 PROPOSED: INT8 prefix/suffix split over a principal-component prefix (2026-12-13)
Amends D-017.
**Decision:** Pass 1a scans an INT8 prefix of the top principal components and bounds the tail by Cauchy–Schwarz. Pass 1b finishes the INT8 bound for the survivors from a separate RAM-resident suffix. Each collection turns the split on only when its prefix holds enough energy.
**Why:** D-017 cited only k=128 (47,189 survivors on arXiv 100k). The same kill test at k=256 leaves 2,587 survivors at 292 B/doc against 864 B/doc for full INT8. DBpedia 100k × 1536 stays dead (95,246 survivors, 75% of the energy in 256 dims).
**Open:** the rotation either changes the INT16 reference at compaction or needs the residual identity; arXiv 1M; gather cost at 1T. Gate: at least 2× at 1T on arXiv 1M and no loss on any other corpus.
**Refs:** [`bench/kill_lowrank_projection.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_lowrank_projection.py) (mode A), branch `v0.4-int4-proto`.

## D-036 PROPOSED: Score allowed rows directly in INT16 under tight filters (2026-12-13)
**Decision:** Below a small allowed-set size, skip the INT8 pass and compute the exact INT16 dot product for each allowed slot. This needs no new proof.
**Why:** at 0.1% of arXiv 100k (100 docs), ultrafine takes 0.033 ms p50 against 0.007 ms for FAISS IDSelector.
**Open:** profile first to find where the ~26 µs goes; cold storage needs a gate on the allowed-set size or residency.

## D-037 PROPOSED: Sparse search with windowed TAAT and compaction-time slot reordering (2026-12-13)
**Decision:** Accumulate exact integer scores term-at-a-time over wide windows, in u32 when the query's maximum score fits and u64 otherwise, without the block-max heap. At `compact()`, reorder slots so documents that share terms share windows.
**Why:** fiqa 58k takes 1.42 ms against 0.287 ms for Qdrant Edge, a 4.9× gap. D-025's revive condition assumed the cost is in block ordering; a profile decides which.
**Open:** reordering leaves results unchanged only if ties break by doc_id, not by slot.
**Refs:** `rust/src/sparse.rs`, D-025.

## D-038 PROPOSED: Norm-sorted early exit for dot and L2 (2026-12-13)
**Decision:** Order tiles by norm. For dot, stop once ‖q‖ · max tile norm < τ. For L2, walk outward from the query's norm bucket using the reverse triangle inequality. Cosine gains nothing.
**Open:** kill test first: on SIFT-1M and the dot corpora, at least 20% of tiles must be skippable. Related: the tile-box kill test found 0% skippable (`16d2acb`).

## D-039 KILLED: Norm-sorted early exit for dot and L2 (2026-12-13)
Closes D-038.
**Decision:** Killed by its kill test.
**Why:** even with the exact k-th threshold from an oracle, 0.00% of 16-doc tiles are skippable on SIFT-1M (L2), arXiv 100k, DBpedia 100k and scifact (dot). SIFT norms span 507–510 from p1 to p99, and the embedding corpora are unit-norm.
**Revive if:** a real dot-product corpus whose doc norms span at least 2× from p1 to p99.
**Refs:** [`bench/kill_norm_sorted.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_norm_sorted.py).

## D-040 KILLED: Direct INT16 scoring under tight filters (2026-12-13)
Closes D-036.
**Decision:** Killed by its profile.
**Why:** arXiv 100k at the bench's 0.1% filter (58 allowed docs, mmap store) takes 34.5 µs: 7.5 µs filter evaluation, about 10 µs engine call (8.4 µs at k=1), and about 15 µs building the hits (ids, doc_ids, payloads). Forcing exact INT16 over all 58 rows (k=58) takes 12.4 µs, more than the interval path at k=10. FAISS IDSelector's 7 µs returns ids only.
**Revive if:** an engine profile at under 1% selectivity shows the INT8 pass at over 30% of query time.

## D-041 IMPLEMENTED: Sparse search is term-at-a-time; block-max pruning removed (2026-12-13)
Closes D-037. Amends D-025.
**Decision:** `search_sparse` adds every posting of every query term into one accumulator per slot: `u32` when `Σ q_j·max_w_j` fits, `u64` otherwise. Each term keeps one `max_w`, which deletes never lower. The window tables, the window bound heap, the `windows_*` stats and `Guard/Sparse.lean` are gone. Slot reordering at `compact()` is dropped, because it only served block-max.
**Why:** block-max scored 448 of 451 windows on fiqa and 41 of 41 on scifact, so it pruned nothing and added a per-window binary search per term. TAAT returns identical results on all 948 queries. p50 went from 1.42 to 0.324 ms on fiqa (Qdrant server 0.319, Edge 0.256) and from 0.122 to 0.042 ms on scifact (Edge 0.058).
**Revive if:** a sparse corpus of 1M+ docs where TAAT's linear posting cost dominates. Then test block-max together with slot reordering.
**Refs:** `rust/src/sparse.rs`, `bench/cache/v4_sparse_hybrid.json`.

## D-042 PROPOSED: Exact linear hybrid `w_d·cos + w_s·sparse` in one search (2026-12-13)
**Decision:** A cosine-only search ranks by `w_d·cos + w_s·S` over the whole corpus. `w_d` and `w_s` are caller `u32` weights over the presented scores: `cos = D/S_ref²`, and `S` is the integer sparse score `search_sparse` returns. The exact key is `w_d·D + w_s·S_ref²·S` in i128, with overflow ruled out before the scan from the query's sparse upper bound `Σ q_j·max_w_j`. Term-at-a-time supplies `S` for every slot, and each dense INT8 interval is shifted by `w_s·S_ref²·S(d)`. Documents without a sparse part score `S = 0`. A small Lean lemma covers the shift: adding a known offset keeps the key inside the interval. It inherits `filter`, `allowed_ids`, `allowed_doc_ids`, TTL, tombstones and `with_ties` / `max_results`. Like `search_sparse`, it rejects `score_threshold` and `dedup_by_doc_id`. RRF stays the default that needs no tuning; this is opt-in for callers who have tuned weights for their encoder pair.
**Why:** `bench/kill_linear_hybrid.py` found that the sparse offset lowers exact reads at every weight (scifact 18.4 → 10.1–15.2, fiqa 20.5 → 10.2–16.3). At `w = 0.9` nDCG@10 beats RRF on both corpora: scifact 0.7300 vs 0.7216, fiqa 0.4175 vs 0.4060. The weights were picked on the test qrels, and the best weight differs by corpus. Engines that fuse prefetched top-L lists (Qdrant, Weaviate, Elasticsearch) miss documents that rank below L on both sides.
**Open:** the dense intervals in the kill test are a model, so measure exact reads in the engine. Dot and L2 are out of scope: the presented L2 score is not linear in the key.
**Refs:** [`bench/kill_linear_hybrid.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_linear_hybrid.py), D-025, D-041.

## D-043 IMPLEMENTED: Exact linear hybrid `search_hybrid` (2026-12-13)
Closes D-042.
**Decision:** `VerifiedStore::search_hybrid(query, sparse, w_dense, w_sparse, opts)` on cosine stores. Every record's sparse score is computed term-at-a-time first, then the dense scan carries it as a known per-document offset (`HybridMap` on the `MapSpec` hook). Any `u32` weight pair is valid: `w_d·D < 2^68` and `w_s·S_REF²·S < 2^126`, so the key stays below `2^127` and no overflow check is needed. Lean: `hybrid_map_encloses`, `hybrid_lazy_prune_sound`, `hybrid_shifted_contains` (`Guard/Metric.lean`).
**Why:** The gate passed in the engine. Exact reads were never above dense-only: scifact 35.1 → 28.1 / 17.2 / 13.3 and fiqa 37.2 → 31.2 / 18.1 / 13.7 at w = 0.9 / 0.7 / 0.5. p50 latency was at most dense plus sparse: scifact 0.073–0.078 ms vs 0.089 ms, fiqa 0.617–0.633 ms vs 0.677 ms. nDCG@10 at w = 0.9 is the kill test's (scifact 0.7300, fiqa 0.4175).
**Rejected:** an overflow precondition on the weights (unreachable, see above).
**Refs:** [`bench/gate_linear_hybrid.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/gate_linear_hybrid.py), `rust/tests/component_hybrid.rs`, `rust/src/engine/metric.rs`.

## D-044 IMPLEMENTED: A filter indexes the keys it uses (2026-12-13)
**Decision:** Before evaluating a filter, the store builds a payload index for every key the filter uses that has none. The index kind comes from the filter value: integer, float, bool (not for ranges), ISO datetime string, or other string as keyword (not for ranges). `contains`, `icontains`, `is_empty`, wildcards, null and empty `in` imply no index. Read-only stores build the index in memory only. Values of another type go to each index's fallback bitmap, so results equal a payload scan.
**Why:** Callers filter on whatever keys they like and adapters never call `create_payload_index`. On the LangChain bench at 50k, filters on unindexed keys took 3.4–3.7 ms, evaluating every JSON payload; indexed, they take 0.089 ms (1%) and 0.557 ms (20%).
**Rejected:** requiring `create_payload_index` up front, because frameworks have no hook for it and the slow path is silent; a scan with no index, because its cost grows with the corpus on every query.
**Revive if:** index memory for rarely used keys becomes a problem; then drop unused auto-built indexes rather than stop building them.
**Refs:** `8c9abd0`, `MetadataIndex::missing_indexes`, `rust/tests/component_auto_index.rs`.

## D-045 IMPLEMENTED: Adapters reject keyword options they do not honour (2026-12-13)
**Decision:** The LangChain and LlamaIndex adapters raise `TypeError` naming each keyword argument they do not support, instead of accepting and ignoring it.
**Why:** An ignored option is a silent behaviour change for the caller (for example a filter or threshold given under another framework's name). Failing early surfaces it. The frameworks' own test suites pass no such options.
**Rejected:** a warning, because it is easy to miss and the call still returns wrong results.
**Revive if:** a framework starts passing internal kwargs through `**kwargs`; then allow-list those names.
**Refs:** `971e5e3`, `ultrafine_vec/integrations/_kwargs.py`.

## D-046 PROPOSED: Progressive INT8 levels over a principal-component rotation, for v2 (2026-12-13)
Supersedes D-035.
**Decision:** v2 layout candidate. Rotate by the collection's PCA basis and store INT8 codes in levels of 64 dims, with a suffix norm at each level boundary. A doc is dropped at the first level where its upper bound falls below the running k-th lower bound. Level 1 stays in the 16-doc vertical tiles. Levels 2+ are per-doc horizontal slices: with arXiv 1M survival rates, 98.8% of 16-doc tiles hold an active doc at level 2 and 48.0% at level 3, so tiled storage would read nearly everything. The running threshold is seeded on a small start block (256 docs).
**Why:** Cutting dimensions in the PCA basis prunes far better than cutting bits (contrast D-017). Simulated bytes read per doc against flat INT8: arXiv 1M 100 vs 864 (24% of docs reach level 2, 4% level 3, 0.9% level 4); arXiv 100k 123 vs 864; DBpedia 100k 288 vs 1,728 (dead under D-035's single k=320 split); scifact 5k 241 vs 432. A single split prunes against prefix-only lower bounds; progressive levels prune against full-INT8 lower bounds of docs already finished.
**Open:** bytes, not latency (128 B cache lines on 76 B level-2 slices, per-level bound checks; 3–5× wall-clock is an unmeasured estimate); integer-exact bounds under the rotation (rotate the INT16 reference at compaction, or the residual identity); keeping the basis current under upserts.
**Prior art:** FEXIPRO (Li, Chan, Yiu, Mamoulis, SIGMOD 2017, 10.1145/3035918.3064009); PDX / PDX-BOND (Kuffo, Krippner, Boncz, SIGMOD 2025, arXiv:2503.04422); Panorama (Ramani et al., arXiv:2510.00566).
**Refs:** [`bench/kill_progressive_levels.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_progressive_levels.py), [`bench/kill_lowrank_projection.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_lowrank_projection.py) (mode A).

## D-047 IMPLEMENTED: Qdrant Edge, pgvector and a SPLADE sparse baseline in the comparison (2026-12-13)
Closes D-033.
**Decision:** Built as accepted: Qdrant Edge (dense, filtered, sparse, hybrid), pgvector (exact parallel scan and HNSW, corpora up to 512 MB) and Qdrant server and Edge exact sparse search plus server-side RRF hybrid against our sparse + `rrf_fuse`. The SPLADE slice is scifact and fiqa (58k docs) instead of nfcorpus, for a corpus where sparse search costs real time. hnswlib is gone.
**Refs:** `42f2049`, `bench/bench_sparse_hybrid.py`, `bench/results.md` §2, §4, §7.

## D-048 KILLED: Progressive INT8 levels over an integer PCA basis (2026-12-13)
Closes D-046.
**Decision:** No basis rotation or progressive-level scan in the engine. The prototype stays on branch `d-046-progressive-levels`, unmerged.
**Why:** Built opt-in in the engine (integer basis with exact defect γ, per-level bounds, windowed NEON level scan); results identical on and off. Dense 1T 1.3–1.8× only where the pruned work fraction W < ~0.45 (DBpedia 100k–500k, arXiv 1M); 0.54–0.92× on scifact, fiqa and arXiv 100k. On basis indexes batch got 8–22% slower and filtered 6% to 2× slower, and build went from ~1 s to 12–24 s at 500k–1M. Fast builds and uniform speed are worth more to the niche than a 1.5× gain at its upper edge.
**Rejected:** auto-enabling by corpus size (W depends on the data, not on n); a level-major code copy (+5–10% speed, 2× code RAM).
**Revive if:** users run 1M+ dense corpora with single-query latency as the bottleneck and accept an opt-in slow build.
**Refs:** branch `d-046-progressive-levels` (`19137f7`; prototype `aacd06f`, `1e4142c`), `bench/d046_proto/regress.py` on that branch.

## D-049 ACCEPTED: Two-level thread control: an optional store pool and a per-query cap (2026-12-13)
**Decision:** A store (and `StoreManager`, shared across its collections) takes `threads: Option<NonZeroUsize>`. `None` uses rayon's global pool as today; `1` runs every query inline and spawns no threads; `P > 1` builds one `rayon::ThreadPool` at open/create, the only place threads are spawned, and is documented as not fork-safe. `SearchOptions.threads: Option<NonZeroUsize>` replaces `parallel: bool`: `None` inherits the store, `Some(k)` runs on `min(k, store)` threads, clamped silently; `1` runs inline. `1 < k < pool` emits exactly `k` contiguous slices inside `pool.install`. Python takes `threads: int | None` and rejects 0 with `ValueError`. Gate: bit-identical ids, score bits, certificate and `state_hash` across every `(store, query)` pair in `{None, 1, 2, 4}` for all metrics, filtered and unfiltered.
**Why:** Today every scan with `m >= 8192` fans out over the global pool, and `RAYON_NUM_THREADS` is the only control: callers cannot budget cores per store or mix 1T inter-query calls with multi-threaded batches in one process.
**Rejected:** a pool built per query (spawn cost on the hot path); keeping `parallel` beside `threads` (two knobs for one thing); a background pool by default (D-026, fork safety).
**Refs:** `rust/src/engine/mod.rs` (Pass 1 fan-out), `crates/rig-ultrafine/src/lib.rs`.

## D-050 ACCEPTED: Non-blocking rig adapter, plus a self-clocked read coalescer behind a kill test (2026-12-13)
**Decision:** `rig-ultrafine` never runs store work on a Tokio worker: `top_n`, `top_n_ids` and `insert_documents` embed with `.await`, then run the store call in `spawn_blocking`. On top, a leader/follower coalescer, the read-side mirror of group commit: a caller that finds the store idle runs alone with no wait; callers arriving during a scan queue on a `oneshot`; when the scan ends, the same blocking closure pops up to `max_batch_size` (8) compatible queries and runs one `search_batch`, repeating until the queue is empty. Compatible = unfiltered with equal `(k, dedup, threshold)`. Filtered queries bypass it (1T while a scan is active). Closed senders are skipped; a drop guard clears `active` on panic. On by default with `.with_batching(false)`.
**Kill test:** `examples/bench_rig_concurrent.rs`, 100k×768d, `--cores 4`, C ∈ {1,4,8,16}: offloaded unbatched (B) against coalesced (C). Kill the coalescer, keep the offload, if C ≥ 4 is not ≥ 1.5× B in QPS, or C = 1 regresses. Run on NEON and x86 (D-020: the x86 batch kernels gain ~1.0×).
**Why:** A blocking scan stalls the async executor for milliseconds. Concurrent agents issue independent `top_n` calls that cannot reach `search_batch` (D-019: 3.2–3.6× at Q=8 multi-thread) on their own.
**Rejected:** a sleep/timer batching window (latency at low load); a permanent batcher thread (D-026); applying thresholds after the batch (exactness questions for no gain); late arrivals joining the scan in flight, cooperative-scan style (Blink, QPipe): it would cut follower latency from ~2 scans to ~1, but `search_batch` fixes Q before the scan, so it needs a new kernel and per-query wrap-around bounds.
**Revive if:** (joining in flight) the kill-test bench shows follower p99 (~2× scan time), not throughput, is the binding problem.
**Refs:** `crates/rig-ultrafine/src/lib.rs`, D-019, D-026.

## D-051 IMPLEMENTED: Two-level thread control (2026-12-13)
Closes D-049.
**Decision:** Built as accepted. `ThreadBudget::{Global, Inline, Pool}` is the store's budget (`VerifiedStore::with_threads`, `StoreManager::open_with_threads` shares one pool across collections; Python `threads=` on every constructor). `SearchOptions.threads` / Python `threads=` replaces `parallel` on every search; a cap `k` below the pool size scans exactly `k` contiguous chunks; `1` never touches rayon. Threads are spawned only in `ThreadBudget::new(n > 1)`.
**Why:** Gate held: bit-identical ids, score bits, certificates and `state_hash` across every `(store, query)` pair in `{None, 1, 2, 4}` for cosine, dot and L2 (search, batch, hybrid, MMR, dedup, filtered). Store A/B against the previous build, arXiv 100k on 4 P cores: 0.988–1.013×, hits identical.
**Refs:** `141dfe4`, `rust/src/threads.rs`, `rust/tests/component_threads.rs`.

## D-052 ACCEPTED: Binary store state with a fast id table, profiled first (2026-12-13)
**Decision:** Replace `store_state.json` with a flat binary state file. First split cold open at SIFT-1M into JSON parse, id-map rebuild (1M `String` inserts into `id_to_slot` / `doc_id_to_slots`) and the rest. If the rebuild is a large share, also replace the maps with a sorted id table searched in place (or maps built lazily on the first id lookup). Target: SIFT-1M open under ~80 ms.
**Why:** SIFT-1M opens in 292 ms against FAISS's 51–73 ms, and the gap is all state loading, not the index (`bench/results.md` §cold start).
**Refs:** `rust/src/store/persist.rs` (`PersistedStoreState`).

## D-053 ACCEPTED: Verifiable search receipts (2026-12-13)
**Decision:** A search can return a receipt `{seq, state_hash, query_hash, options and filter, certificate, top-k ids and score bits}`. It is verified by reopening the store at `seq` (`open_readonly_at`) and re-running the search bit for bit. `query_hash` is over the quantized `i16` query, not the floats. `state_hash` is cached per `seq`, never recomputed per query.
**Why:** Turns the determinism guarantees (D-023, D-024) into an artifact a third party can check, for regulated retrieval. Almost every piece exists: `state_hash`, `SearchCertificate`, point-in-time open.
**Prior art:** Valori (state-hash receipts); cite it, per D-004's claims policy.
**Refs:** `rust/src/state_hash.rs`, `VerifiedStore::open_readonly_at`.

## D-054 PROPOSED: Arrow / Parquet ingest and export (2026-12-13)
**Decision:** Bulk `upsert` from Arrow record batches (`FixedSizeList<f32>` vectors, id / doc_id / payload columns) and `list_page` export to Arrow, for Polars / DuckDB / Parquet pipelines.
**Kill test:** profile a 1M upsert with payloads through the current NumPy + dict API. Kill if building Python dicts and lists is under ~30% of wall time. Vectors are already zero-copy through NumPy and quantized on ingest anyway, and payloads become JSON in `UFP1` either way.

## D-055 PROPOSED: Named dense vectors per record (2026-12-13)
**Decision:** A small fixed map of named dense indexes (e.g. `title`, `body`) sharing one slot, payload, filter and TTL domain; `search(..., using=name)`.
**Open:** WAL record format, RAM accounting, hybrid across names, the D-050 batch key.
**Rejected:** multi-vector late interaction (ColBERT): RAM grows with tokens per doc.
**Revive if:** user asks for it; until then two stores sharing `doc_id`, fused with `rrf_fuse`, cover it.

## D-056 TABLED: Native Node / TypeScript bindings (napi-rs) (2026-12-13)
**Decision:** Not before release. A third binding surface (tests, coverage gate, typings, release matrix) before the first two ship.
**Rejected:** browser WASM as the JS route (D-031: no threads, mmap or durable WAL).
**Revive if:** user asks for in-process use from JS. Cheaper first: an `ultrafine-mcp` stdio server binary, which reaches TypeScript agents and MCP tooling with no bindings.

## D-057 IMPLEMENTED: Async rig search always batches; threads are set only on the store (2026-12-13)
Closes D-050, whose kill test this replaces.
**Decision:** Store work runs in `spawn_blocking`. Concurrent unfiltered `top_n` calls always share `search_batch_f64` scans of up to 8 queries, on the store's whole thread budget. Filtered queries bypass the batcher and take one thread while a batch holds the pool. The adapter constructors take `threads` for the store. The adapter offers no batching switch, batch size or per-query threads.
**Kill test, amended:** the goal is to stop exhausting memory bandwidth (the bus a local LLM shares on unified memory), not peak QPS. Pass: at C ≥ 4, at least 4× fewer bytes scanned per query than unbatched offloading, with QPS ≥ and p99 ≤ unbatched, and C = 1 within noise. D-050's 1.5×-QPS bar is unreachable where one scan is already at the bus limit: an M5 core reads 78 GB/s of the 90 GB/s all four can.
**Why:** On arXiv 100k on 4 M5 P cores, against unbatched offloading: C=4 gives 2224 vs 1982 QPS at 3.98 queries per scan. C=16 gives 2624 vs 2132 QPS, p99 6.5 vs 29.8 ms, at 1/8 of the bytes per query. Filtered p99 in the storm is 0.80 vs 14.3 ms. Tokio heartbeat lag is ~2 ms, vs ~650 ms for the old synchronous adapter. A batch of 8 on 4 threads costs 2.1 ms per scan vs 1.1 ms for one query, so 8 beats 4 at C ≥ 8. After a wave of w, the drain waits up to 1/4 of a scan for w callers, which breaks the 1/3/1/3 wave rhythm that cost 24% at C=4.
**Rejected:** a 4-thread single-query scan (it runs at 1T speed on M5: bandwidth-bound). One drain slot per core (1559 vs 2079 QPS at C=8 on M5; see D-058). User-set batch size or query threads (the adapter knows the right policy).
**Refs:** `bfd16b0`, `crates/rig-ultrafine/src/coalesce.rs`, `crates/rig-ultrafine/examples/bench_rig_concurrent.rs`, `tests/component_concurrent.rs`.

## D-058 ACCEPTED: Several concurrent batches when one batch stops scaling, gated on x86 results (2026-12-13)
**Decision:** Split a large store budget into drain slots, each running its own batch on budget/slots threads. Slots = budget / the thread count at which one batch of 8 stops getting faster. This is an adapter policy derived from measurement, not a user knob.
**Kill test:** in the Linux x86 and arm64 bench runs, measure a batch of 8's scan time over 1..N threads. Kill if it scales to the full budget on every target (one slot is then optimal, as on M5).
**Why:** Servers with many memory channels may plateau one batch at 4-8 threads; side-by-side batches could then multiply throughput.
**Refs:** D-057; `bench/cloud`.

## D-059 KILLED: Search receipts as built (2026-12-14)
Closes D-053.
**Decision:** No per-query receipts of the form `{seq, now_ms, state_hash, query_hash, options, hits, certificate, digest}`. The implementation (`48998ef`) is reverted (`d12d095`).
**Why:** Checking a receipt means re-running the search on the whole store at that `seq`. A checkpoint discards that history, so old receipts can't be checked unless the operator keeps a copy of the directory, and then a log line `(query, hit ids, seq)` gives the same evidence. The digest is unsigned, so anyone can forge a valid-looking receipt. TTL puts the wall clock into the hash. The first receipt after a write costs a full `state_hash` (140 ms at arXiv 100k).
**Rejected:** Merkle tree over records: it proves the hits exist, not that they are the top-k (that still needs every other score). Zero-knowledge proof of the scan: orders of magnitude too expensive.
**Revive if:** see D-060, the append-only design that answers these objections.
**Refs:** `48998ef` (implementation), `d12d095` (revert).

## D-060 TABLED: Append-only, hash-chained audit mode (2026-12-14)
**Decision:** If built, auditability is a store mode, not a per-query artifact:
- *Data chain:* `h_n = BLAKE3(h_{n-1} ‖ op_n)` over WAL ops; the store's identity is `(seq, h_seq)`, with no full rehash.
- *Append-only:* checkpoints keep old segments, so any `seq` replays. Expiry is a logged op, so visibility depends on `seq`, never on the wall clock. Deletes are soft (hidden from search, kept for replay).
- *Query log:* a separate chain of `(query hash, options, seq, h_seq, hit ids, score bits)`, appended in batches off the read path. Queries never enter the data hash, so reads don't write.
- *Engine version:* each open records "opened by engine vX" in both chains. The WAL holds floats and quantization happens on apply, so replay uses that segment's build or refuses; never silently re-quantize.
- *Signed heads:* the store periodically signs both heads with Ed25519 (key from the environment) and publishes `(seq, h_seq, signature)` somewhere the operator can't rewrite. Queries are covered by the next signed head.
- *Verify:* check the signature, replay to `seq` with the named engine, re-run the query. Needs the data, which fits an audit where the auditor gets access.
**Why tabled:** No user with an audit requirement yet. Erasure is not a blocker: audit records fall under GDPR Art. 17(3)(b), and soft delete is enough. Storage growth is a cost the operator chooses. Engine pinning needs releases first.
**Rejected:** Hashing queries into the data chain: every read becomes a durable write. A secret salt (keyed BLAKE3, a MAC): the operator holds the key, and every verifier given the key can forge, while a signature is checked with a public key.
**Revive if:** user asks to meet a compliance or audit requirement for provable retrieval, and releases exist so an engine version can be pinned.
**Refs:** `rust/src/state_hash.rs`, `rust/src/wal.rs`, `VerifiedStore::open_readonly_at`.

## D-061 IMPLEMENTED: Binary store state and a lazy id index of slot numbers (2026-12-14)
Closes D-052.
**Decision:** `store_state.json` is replaced by `store_state.bin`: flat little-endian columns with a CRC32 trailer, a hand-written codec (`state_file`), no serde. The id maps become one `IdIndex`: hashbrown tables of `u32` slots keyed through `slot_to_id` / `slot_to_doc_id`, SipHash (`std::hash::RandomState`), built on the first id lookup, write or id-scoped search. Plain and payload-filtered searches never build it.
**Why:** Profiled at SIFT-1M: 115 of 189 ms was JSON parsing and 58 ms rebuilding the maps from cloned `String`s. The fresh-process open went from 292 ms to 51 ms (FAISS 53 ms), with 71 MB less memory at 1M ids. The first id use builds the index (14 ms at 1M).
**Rejected:** A codec library (bincode, postcard): decoding is 14 ms, almost all of it allocating the ids, which any decoder does. Zero-copy formats (rkyv, Arrow IPC): pay off only if ids are never materialised. gzip on the strings: reading the file is 1.8 ms, and decompression would add about 20 ms. foldhash: twice as fast to build (7.8 ms), but ids are often user-controlled, and SipHash keeps the HashDoS resistance the old maps had. An eager index: 14 ms more on every open, for a single always-valid invariant that `LazyIds` already keeps in one place.
**Refs:** `3513ee9`, `9902b25`, `3ce93a7`; `rust/src/state_file.rs`, `rust/src/store/ids.rs`.

## D-062 PROPOSED: Finish a batch's queries in parallel (2026-12-14)
**Decision:** In `search_batch_padded` (`rust/src/store/search.rs`), run the per-query finish after the shared scan (exact rescoring, top-k merges, dedup, threshold, payload reads) in parallel over the batch's queries, on the batch's own thread budget. Today the 8 finishes run one after another on one thread while the rest of the pool waits. Results stay bit-identical: each query's finish is independent.
**Why:** Profile of the Rig-path batch of 8 on 4 M5 threads: the finish is ~12–15% of CPU samples at arXiv 100k and ~4% at 1M, all of it serial. Emulated slots (4 batches × 1 thread) beat one batch on 4 threads by 1.43× at 100k and 1.20× at 1M, and part of that gap is this serial finish. Rig's `dedup_by_doc_id` makes the finish longer (4×k fetch: 3.1 vs 2.4 ms per batch of 8 at 100k).
**Kill test:** Rig-path sweep (`bench_rig_concurrent --sweep 1,8`), arXiv 100k and 1M, 1/4/8 threads, M5 and the cloud VMs. Keep if a batch of 8 at ≥ 4 threads is ≥ 10% faster at 100k with no regression at 1M or at 1 thread; kill otherwise.
**Refs:** D-057, D-058; `crates/rig-ultrafine/examples/bench_rig_concurrent.rs`, `cloud_benchmark_tropical_roofline_specification.md`.

## D-063 KILLED: Finish a batch's queries in parallel (2026-12-14)
Closes D-062.
**Decision:** The store's per-query finish in `search_batch_padded` stays sequential.
**Why:** Built and measured, old and new binaries interleaved (Rig path, batch of 8, 4 M5 threads): arXiv 100k 3.25–3.51 vs 3.34–3.50 ms, 1M 25.9–26.3 vs 26.1–26.3 ms, within ±1%. The engine already finishes each query of a batch in parallel (`search_batch_mapped` fans out `finish_search`); the store-level part (hits, dedup, payload reads) is too small to matter. The batch's sub-linear 1 → 4 thread scaling sits in the scan kernel.
**Rejected:** Keeping it anyway: no measurable gain for more code on the hot path.
**Revive if:** a profile shows the store-level finish above ~10% of a batch (e.g. large payloads or a much larger dedup fetch).
**Refs:** `fe3554c` (open-loop harness used next), `crates/rig-ultrafine/examples/bench_rig_concurrent.rs`; D-058 slots stay open, now judged by open-loop p99 (spec Stage 3b).

## D-064 PROPOSED: Versioned slots with a retention cutoff; reads at a given `seq` (2026-12-14)
**Decision:** Replace `tombstones: Vec<bool>` with per-slot `born_seq` / `died_seq` (`u64::MAX` while live). A slot is visible at `s` when `born_seq ≤ s < died_seq`, applied as one more candidate mask beside TTL. Compaction keeps slots with `died_seq > cutoff` (retention window by seq count or time). A search may carry `at_seq`: answered if `cutoff ≤ s ≤ head`, waits if ahead of the applied log, `SnapshotTooOld` below the cutoff; TTL takes a pinned `now` from the query. At head the check equals today's tombstone test.
**Why:** Upsert already retires the old slot and appends a new one (`inner.rs`), so records are append-only versions. Gives stable snapshots across an agent's multi-step retrieval; consistent cross-shard reads at one global `s` without epochs or 2PC (if sharding ever happens, D-027); and re-runnable `(seq, now, query, options, hits)` within the window, answering D-059's "a checkpoint discards that history" (forgery still needs D-060's signed heads).
**Open:** id lookups and id-scoped searches at an old `s` (`IdIndex` maps live slots only); every in-place mutation path (e.g. strict `update`) must become retire-and-append; RAM and disk held by dead versions under churn.
**Kill test:** head-path search within noise of today (arXiv 100k and 1M, 1T/4T, filtered and unfiltered); report memory growth under Mem0-style churn for a 1 h window. Kill if the head path regresses or the window's growth is unbounded for realistic churn.
**Refs:** `rust/src/store/inner.rs` (`tombstone_slot`, upsert), `rust/src/store/search.rs` (`candidate_slots`), D-027, D-059, D-060.

## D-065 PROPOSED: int8 document mode: int8 vectors as the truth, queries of any type (2026-12-14)
**Decision:** A store's document type is fixed at creation: float (today) or int8. In int8 mode the stored int8 vectors are the truth: no INT16 copy and no disk reads. The first pass is unchanged (u8 query × the int8 tiles, existing Lean bound). The exact fallback rescores the ~36 boundary rows from the same tiles in RAM, with a scalar exact dot. An int8 query is scored in pure integers (the first pass is already exact). A float query is quantized to i16 by the fixed `S_REF` rule, and "exact" means exact for i16 query × int8 docs (D-022); it can differ from float arithmetic only on near-ties. Cosine and L2 rank by integer cross-multiplication. Floats are never stored alongside int8.
**Why:** int8 is becoming a stored format, not just a compression step: Cohere Embed v3 is trained for int8 and binary targets and its reference design stores no floats (binary in RAM, int8 rescoring); pplx-embed outputs int8 by default; Qwen3-VL-Embedding and Jina v4 use quantization-aware training; Elasticsearch and Milvus store int8 natively. Providers rescore with a *float query*, never float docs, and an i16 query is 256× finer than int8, so it should keep that gain while scoring stays in integers.
**Rejected:** storing provider floats beside int8 (doubles storage for a query-side gain); INT4 or binary tiers over int8 on disk (D-017: INT4 survivors 377–6,750 per query at 100k; certified binary bounds exclude almost nothing; Cohere-style binary rescoring is approximate).
**Kill test:** BEIR nDCG@10 for (float q, float d), (i16 q, int8 d) and (int8 q, int8 d), using real int8 vectors (Cohere or pplx-embed) or our INT8 codes as stand-ins; plus scans identical to a numpy int64 brute-force reference (dot, cosine, L2, ties), and latency/disk at arXiv 100k and 1M (1/4/8T, single, batched, filtered) against today's pipeline. Kill if (i16 q, int8 d) loses measurable quality against float q on the same int8 docs, or the int8 mode is slower than today. Table it if it passes but no user asks to bring int8 vectors.
**Refs:** `rust/src/quant.rs` (`S_REF` rule), `VerifiedStore::upsert_exact`, D-015, D-017, D-022.

## D-066 IMPLEMENTED: One float-to-integer rule for every input type (2026-12-14)
**Decision:** f32 input is widened exactly to f64 (subnormals rebuilt from their bits, so denormals-are-zero mode cannot zero them) and quantized by the f64 rule: `|x| < 2^-511` counts as 0, `unit = x / ‖x‖` in f64 clamped to [-1, 1], `code = round_ties_even(unit · 32767)`. The same values give the same codes through every entry point. Python keeps float64 input as f64 on every path (`update`, `search_batch` and `search_mmr` narrowed it to f32); the store gained `update_f64` and `search_mmr_f64`.
**Why:** The f32 path rounded the unit value to f32 before scaling and flushed f32 subnormals. About 1.25% of random 768-d vectors got one code off by 1 compared with the same values as f64, so one embedding stored or queried through Python (f32) and Rig (f64) gave different stores, `state_hash` values and occasionally different hits. That broke D-023's determinism across bindings, not just across architectures. D-065's "float query rounded to i16 by the fixed rule" needs one rule.
**Rejected:** making f64 follow the f32 rule (rounds through f32 for no reason and loses precision Rig already has); flushing values below f32's smallest normal in both paths (changes the f64 path's tested FTZ guarantee).
**Refs:** `12ed51e`; `rust/src/quant.rs` (`widen_f32`, `prepare_unit_padded`), `rust/tests/component_float_paths.rs`, `rust/tests/test_native_component.py::test_float64_inputs_are_not_narrowed_to_float32`; D-022, D-023, D-065.

## D-067 IMPLEMENTED: The WAL logs quantized i16 codes and the Q20.20 norm, never floats (2026-12-14)
Amends D-060. Amends D-022.
**Decision:** Every upsert and update writes the codes and norm it stores into its `UFW1` frame. Replay is integer-only and never runs the float-to-integer rule. The f32 / f64 frame kinds and the kind byte are gone.
**Why:** A quantizer change like D-066 can no longer make replay disagree with the run that wrote the WAL. The vector payload is 2 bytes per dim (from 4 for f32, 8 for f64). D-022's "the WAL is exact integer" now holds. D-060's "the WAL holds floats, so replay uses that segment's build" no longer applies: any build replays any WAL; pinning the engine still matters for re-running queries.
**Rejected:** keeping floats so a better rule could re-quantize later, because checkpoints already drop them and they only lived until the next checkpoint.
**Refs:** `4ec773a`; `rust/src/wal.rs` (`WalVector`), `rust/src/store/inner.rs` (`apply_wal_op`).

## D-068 IMPLEMENTED: `search_mmr` works only on cosine stores (2026-12-14)
Amends D-022. Amends D-023. Amends D-051.
**Decision:** Dot and L2 stores get `InvalidParameter` from `search_mmr`, as `search_hybrid` does (D-043). MMR's f64 re-rank stays D-022's one float exception, pinned by a cross-arch golden transcript (D-023): ids, score bits and certificates over several `lambda_mult` and `fetch_k` values, filtered and unfiltered, serial == parallel.
**Why:** MMR picked its pool, re-ranked and scored by cosine on the unit codes whatever the store's metric, so Dot and L2 stores silently got cosine results; three per-metric golden hashes came out identical. D-051's MMR parity "for cosine, dot and L2" only ever ran MMR on cosine.
**Rejected:** metric-aware relevance with cosine redundancy, because the two terms of `λ·rel − (1−λ)·red` would be on different scales and λ would mean nothing; integer MMR with a rational λ, because the f64 path is already bit-identical (no FMA contraction, correctly rounded sqrt and division) and a golden test checks it.
**Revive if:** user asks for L2 MMR; then use L2 for both terms over a metric-aware pool (OpenSearch-style).
**Refs:** `871c259`, `55c40c1`; `rust/tests/component_cross_arch.rs` (`golden_mmr_transcript`, `mmr_rejects_dot_and_l2_stores`).

## D-069 IMPLEMENTED: `DirLock` retries a busy `.lock` for 50 ms before `StoreLocked` (2026-12-14)
Amends D-012.
**Decision:** `DirLock::acquire` and `acquire_shared` retry a busy `flock` every 0.1 ms for up to 50 ms, then fail with `StoreLocked`.
**Why:** `flock` belongs to the open file description, and a child forked by any thread shares it until `exec`. A lock this process just released stayed held by such a child for up to ~0.2 ms (macOS, 8 threads spawning), so drop-then-reopen failed in 9 of 12 runs of the parallel `differential_lean` suite (0 of 10 serially). A lock held for real still fails, 50 ms later.
**Rejected:** `fcntl` locks with an in-process table (the RocksDB / LevelDB pattern): the lock FFI D-012 rejected, two stores in one process no longer conflict without the table, closing any fd on `.lock` drops the lock, forked children run unlocked, and Windows needs separate code anyway. Serializing the tests: users who spawn processes from another thread hit the same race.
**Revive if:** `StoreLocked` shows up in practice beyond the 50 ms grace.
**Refs:** `d032a47`; `rust/src/wal.rs` (`lock_with_grace`), `rust/tests/component_wal.rs::component_wal_relock_survives_concurrent_spawns`.

## D-070 TABLED: Read-only access to a store with a live writer (2026-12-14)
**Decision:** Not building it; a live writer's exclusive `.lock` keeps every other open out, `open_readonly` and `inspect` included (D-012). If built: a reader opens the generation named by the last `manifest.json` as a snapshot and ignores the active WAL; the writer then must not delete a generation a reader still uses.
**Why tabled:** Checkpointed generations never change and are swapped by an atomic rename, so snapshot reads are cheap to serve. Deleting old generations is the hard part: Windows cannot delete an open file, so the writer would have to know about readers or delay deletes. Nobody needs it yet; single-writer embedded use is the target (D-027). `inspect` on a live store failing with exit code 2 is the known cost.
**Rejected:** an `inspect` fallback that reads `manifest.json` alone, because counts and index stats need the WAL replayed, so it would print a partial view; better solved together with snapshot reads.
**Revive if:** user asks for a second process (a dashboard, a worker, a backup, `inspect`) to read a store while it is being written.
**Refs:** `rust/src/wal.rs` (`DirLock::acquire_shared`), `VerifiedStore::open_readonly`, `rust/python/ultrafine_vec/__main__.py` (`inspect`); D-012, D-027.

## D-071 TABLED: Compact auto-indexes for near-unique keys (2026-12-14)
**Decision:** Not changing D-044 yet. A filter on a key with a different value on almost every record (uuid, url, timestamp) builds a keyword index with one `HashMap<String, RoaringBitmap>` entry per record and keeps it for the store's lifetime. If that proves large: give such keys a compact form (a sorted `(hash64, slot)` array, about 12 bytes per record, with a bitmap only for repeated values) instead of refusing or evicting the index.
**Why tabled:** Not measured. Estimated at 100+ bytes per record, i.e. 100+ MB at 1M records, against compact i16 vectors. An `eq` on a uuid is the query the index helps most, so a cardinality cap or LRU eviction would bring back the per-query scan D-044 removed and hurt p99.
**Rejected:** a cardinality ceiling or memory budget that skips or evicts the index (the scan returns on every query).
**Revive if:** a measurement of index bytes for 1M distinct keys shows a large share of the store's RAM, or a user hits that memory.
**Refs:** `rust/src/meta_index.rs` (`Keyword`, `MetadataIndex::missing_indexes`); D-044.

## D-072 KILLED: Several concurrent batches (static drain slots) (2026-12-14)
Closes D-058.
**Decision:** The Rig adapter keeps one drain slot: one batch of up to 8 at a time on the whole store budget (D-057). No static multi-slot policy.
**Why:** Servers are assumed to run at ≤95% of capacity, with a load balancer scaling out above that, so 100–110% load is a brief transient. Open-loop p99 at 50/80/90% load (Stage 3b, arXiv 1M): arm64 8 cores, adapter 15.8/24.2/34.4 ms vs 2 slots 24.2/33.0/47.1; x86 4 cores, 38.6/41.7/44.4 vs 69/83/86. Slots are 1.4–3× worse on 1M and up to 3× on 100k. They add only ~10% capacity (arm 1M 355 → 390 QPS, x86 1M 327 → 362), visible only at sustained overload. One batch of 8 also scaled to the whole budget on both VMs (arm 1/2/4/8T 128.9/68.1/38.3/22.5 ms; x86 1/2/4T 76.8/41.5/24.2 ms).
**Caveat:** c4a-standard-8 and c4d-standard-8 (4 cores) only, because of the 12-vCPU quota; most 3b rows had sender p99 lag up to 3.7 ms, which is small against these gaps.
**Revive if:** a target has a sustained load near capacity that cannot scale out, or a ≥16-core machine where one batch of 8 stops scaling before the full budget.
**Refs:** [`bench/cloud/run_small.sh`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/cloud/run_small.sh), `crates/rig-ultrafine/examples/bench_rig_concurrent.rs` (`--slots`); results in `bench/cache/cloud/{arm-8,x86-4}/` (gitignored); D-057.

## D-073 TABLED: Load-adaptive slots (`auto`) as a burst absorber (2026-12-14)
**Decision:** Not adding them to the adapter. `auto` opens a second drain slot only when full waves queue up, and closes it when fewer than 8 queries are waiting.
**Why tabled:** At ≤90% load it opens no slots and matches the adapter (arm 1M p99 15.1/25.4/35.8 ms vs 15.8/24.2/34.4). Its only gain is draining a backlog ~10% faster during a burst past capacity (arm 1M at 110%: p99 186 vs 529 ms). Under the ≤95% operating assumption that is a transient, and on arXiv 1M at 100–110% it is 2–3× worse than 2 static slots, which misses D-058's 1.5× bar.
**Revive if:** user asks about p99 spikes during load bursts, or a clean 3b rerun (sender on a spare CPU) shows `auto` within 1.5× of the best static slot count at 100–110%.
**Refs:** `bench_rig_concurrent.rs` (`AutoServer`, `--auto-slots`); D-072.

## D-074 IMPLEMENTED: The Rig drain starts each wave at once, without a coalescing wait (2026-12-14)
Amends D-057.
**Decision:** After a wave, the adapter's drain takes whatever is queued and scans right away. Dropped: the wait of up to a quarter of the last scan for as many callers as the last wave had.
**Why:** Open loop with the sender on its own CPU ([`bench/cloud/run_diag.sh`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/cloud/run_diag.sh), each setting run twice). On x86 (c4d, 4 cores) at arXiv 100k, 80% load, p99 was 6.9–7.0 ms with the wait and 5.0–5.3 ms without it; at 90% it was 7.4 vs 6.8 ms. On arm64 (c4a, 7 cores) 100k and on both machines at 1M, the difference was within noise. The wait never helped p99 at any load we measured. The earlier arm p50 gap (adapter 1.70 vs `auto` 0.785 ms at 50% load) came from the sender sharing the server's CPUs, not from the wait.
**Rejected:** a shorter wait (not measured; zero was already at least as good everywhere).
**Revive if:** a load with bursty, synchronised callers shows waves of 1 followed by a short batch, and p99 gets worse without the wait.
**Refs:** `crates/rig-ultrafine/src/coalesce.rs` (`Coalescer::drain`), `bench_rig_concurrent --hold-frac`; results in `bench/cache/cloud/{x86-4,arm-8}/diag/` (gitignored); D-057, D-072.

## D-075 PROPOSED: Scan threads share each query's top-k cutoff (2026-12-14)
**Decision:** In `scan_partitions_batch` (and the single-query parallel scan), keep one atomic cutoff per query for the whole scan. Each Rayon fold piece raises it (`fetch_max`) when its own `StreamingTopK::running_cutoff` rises. Before each 128-doc window it raises its local cutoff to the shared one. Pruning stays `hi < cutoff`.
**Why:** A batch of 8 at arXiv 1M fits T(t) = 7.2 + 121.7/t ms on arm (6.2 + 70.6/t on x86): about 30% of a full-width batch does not shrink with threads. Cores stay busy (6.59 of 7), so it is extra work, not idle time. In the profile, the per-piece bookkeeping (`scan_partitions_batch::{closure#4}`) grows from 1.25% of samples at 1 thread to 9.2% at 7 (about 1.6 → 15 ms CPU per batch), plus about 2% in top-k merges. Every fold piece starts with its cutoff at minus infinity and keeps survivors until its own top 40 (4×k for the adapter's dedup) fills, so survivors and merge work grow with the piece count. Any piece's cutoff is a valid bound for the whole scan: `merge` would prune the same rows later, so results stay bit-identical.
**Kill test:** Rig-path batch of 8 (`bench_rig_concurrent --sweep 1,8`), arXiv 1M and 100k, 1 and 7–8 threads on c4a, plus 4 threads on c4d, old and new binaries interleaved. Keep if a batch of 8 at full width is ≥5% faster on either dataset, with no regression at 1 thread or for Q = 1; kill otherwise.
**Refs:** `rust/src/engine/mod.rs` (`scan_partitions_batch`, `scan_chunk_size`), `rust/src/engine/certify.rs` (`StreamingTopK::push`, `merge`); profile in `bench/cache/cloud/arm-8/diag/profile_batch.txt`; D-063.

## D-076 IMPLEMENTED: Scan threads share each query's top-k cutoff (2026-12-15)
Closes D-075.
**Decision:** As proposed in D-075. One `AtomicI64` cutoff per query is shared by the Rayon fold pieces in `scan_partitions_batch` and the single-query parallel scan, synced before each 128-doc window. `push` and `merge` never lower a cutoff that was raised from outside. The serial (1-thread) scan does not use it. Results are unchanged: ExSet@10 = 1.0 in every run, and all engine tests pass.
**Why:** Old and new binaries run in turn, 3 rounds, median batch p50 (`bench/cloud/run_ab.sh`). Batch of 8 on arm64 (c4a, 8 threads): 1M 21.97 → 18.88 ms (−14.0%), 100k 3.17 → 2.87 ms (−9.5%). The same at 4 threads: −7.8% and −8.6%. Q = 1 at 4–8 threads was 2–5% faster. On Mac at 4 threads a batch of 8 was 9% faster on both datasets. Intel (c4, Xeon 8581C, 4 threads): 100k −7.9%, 1M +0.5%. On Intel at 1M one batch already scales almost linearly (216 → 55.5 ms from 1 to 4 threads), so there is no shared term to remove there.
**Caveat:** At 1 thread the shared cutoff is not used, but some 1-thread rows moved anyway: arm Q = 1 +0.7% / +1.3% (ranges touch), and Intel 1M Q = 8 +4.8% (old 200.6–205.1 ms, new 214.4–215.0). The likely cause is code layout or the `max` in `push`, but neither was checked.
**Revive if:** an Intel 1-thread rerun confirms the +4.8%. Then drop the `max` from `push` (it is needed only in `merge`), so the serial path matches the old code exactly.
**Refs:** d778744; `rust/src/engine/certify.rs` (`StreamingTopK::sync_cutoff`), `rust/src/engine/mod.rs`; [`bench/cloud/run_ab.sh`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/cloud/run_ab.sh); results in `bench/cache/cloud/{arm-8,intel-4}/ab/` (gitignored); D-075.

## D-077 IMPLEMENTED: Sparse filtered batching via L1 scratch-tile packing, dense-run dispatch and balanced chunking (2026-12-15)
Amends D-019.
**Decision:** For filtered batches below `DENSE_BATCH_MIN_FRAC` (30%), `scan_partitions_batch` dispatches `run >= 4` dense-tile streaks directly to `score_tiles_batch_tracked_with_tier` (zero copy), and for `Q >= 3` gathers sparse docs (`run < 4`) once into a lazy L1-resident 16-doc `UFV3` scratch tile (`pack_doc_into_scratch_tile`) before running the `MAX_BATCH_Q = 8` batch kernel (`Q = 2` sparse keeps direct `score_candidates_into`). `scan_chunk_size` splits `SCAN_PAR_MIN_DOCS <= m < n * 4096` into `n` balanced chunks (eliminating 10-chunk imbalance at `m = 10k`); `scan_chunk_size_batch` splits medium strided batches (`512 <= m < 8192`, `m * Q >= 4096`) across `n` threads while small clustered filters keep `5cf5d8d`'s zero-merge query fan-out. Zero new Lean proofs; bit-identical results.
**Why:** Interleaved A/B (`bench/kill_sparse_batch.py`, 5 rounds, 4 M5 P cores, mmap readonly, identical hit IDs and score bits on all 40 cells): `arXiv 1M 1% strided` `1.56x` / `5.41x` at 1T (`Q = 8` / `256`: `0.843 -> 0.542`, `0.649 -> 0.120 ms/q`) and `1.62x` / `4.61x` at 4T (`0.419 -> 0.258`, `0.273 -> 0.062 ms/q`); `1M 10% strided` `1.84x`–`6.34x`; `1M 1% clustered` `1.14x`–`1.29x`; `100k 1% strided` `1.29x`–`2.48x`; unfiltered `none` `0.96x`–`1.03x`.
**Rejected:** Packing at `Q = 2` (`0.880x` on `1M 1% strided 1T`; copying 12 KB/tile costs more than one extra gather); eager scratch allocation (`0.93x` on `100k 1% clustered`); `m`-split on small clustered filters (`0.785x` on `100k 1% clustered 4T Q = 8` from merge overhead); 256-doc L2 packing (spills 32 KB L1d).
**Refs:** `rust/src/engine/mod.rs` (`scan_partitions_batch`, `scan_chunk_size`, `scan_chunk_size_batch`), `rust/src/simd/mod.rs` (`pack_doc_into_scratch_tile`), [`bench/kill_sparse_batch.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_sparse_batch.py).

## D-078 IMPLEMENTED: L1 software prefetch in sparse filtered gathers (2026-12-15)
Amends D-015. Amends D-077.
**Decision:** Prefetch 2 docs ahead (`prefetch_doc_in_tile`, leading 4 blocks of `tile_codes` plus `tile_zps`/`tile_steps` via `prfm pldl1keep` on aarch64 and `_mm_prefetch` on x86_64) in the singleton-doc branch of `score_filtered_tracked_{neon_dotprod,avx2,avx512vnni}` and in the sparse scratch-tile packer.
**Why:** Interleaved A/B on top of D-077 (`bench/kill_sparse_batch.py`, 5 rounds, 4 M5 P cores, identical digests): `arXiv 1M 1% strided` improved `1.161x` at 4T `Q = 1` (`1.725 -> 1.486 ms`), `1.096x` at 1T `Q = 1` (`2.661 -> 2.428 ms`), `1.111x` at 1T `Q = 8` (`4.338 -> 3.903 ms`), `1.070x` at 4T `Q = 8` (`0.241 ms/q`), and `1.028x` at 4T `Q = 256` (`0.060 ms/q`); `1% clustered` (`0.994x`–`1.035x`) and `100k 1%` (`1.01x`–`1.12x`) had no regression.
**Caveat:** `1M 10% strided 4T Q = 8` was `0.943x` vs D-077 (`11.48 -> 12.18 ms`, still `1.73x` over pre-D-077 base), where hardware prefetch already streams near-sequential tiles.
**Refs:** `rust/src/simd/mod.rs` (`prefetch_doc_in_tile`, `score_filtered_tracked_*`), `rust/src/simd/avx512.rs`, `rust/src/engine/mod.rs`, [`bench/kill_sparse_batch.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_sparse_batch.py).

## D-079 IMPLEMENTED: Hoist packed query tables out of x86 and i8mm batch kernels (2026-12-15)
Amends D-019. Amends D-077.
**Decision:** Build `BatchQueryPack` once per `MAX_BATCH_Q` group in `scan_partitions_batch` outside `scan_range` / the Rayon fold, passing pre-packed slices into `score_tiles_batch_avx512vnni` (`Avx512BatchTable`), `score_tiles_batch_avx2`, and `score_tiles_batch_neon_i8mm` instead of allocating a fresh `Vec` per tile-range call.
**Why:** Previously every batch kernel call allocated and rebuilt 10.75–49 KB (`250k` allocs on unfiltered 1M `Q=256`, and `20k` allocs on D-077's 1-tile sparse scratch path at `1M 1% strided Q=256`), violating the zero-allocation scoring hot-path rule on Intel, AMD, and Neoverse V2 (`NeonDotprod` on Apple M5 has no table). `CountingAlloc` in `rust/tests/batch_kernel.rs` asserts 0 allocations in `BatchQueryPack::score_tiles_tracked` with bit-identical output across all supported tiers (`Scalar`, `Neon`, `NeonDotprod`, `NeonI8mm`), and no Lean changes. In a 3-round interleaved A/B of `microbench` `6_scan_kernels::batch` on Apple Silicon (`N_DOCS = 4096`, `d = 768`, `SLICE = 128`), `neon_i8mm` improved `1.087x` at `Q = 4` (`119.9 -> 110.3 µs`) and `1.148x` at `Q = 8` (`239.0 -> 208.2 µs`, flipping `neon_i8mm` vs `neon_dotprod` from `0.908x` to `1.040x` while `neon_dotprod` stayed `1.001x`–`1.003x`).
**Refs:** `rust/src/simd/avx512.rs` (`Avx512BatchTable`, `score_tiles_batch_avx512vnni`), `rust/src/simd/mod.rs` (`BatchQueryPack`, `score_tiles_batch_avx2`, `score_tiles_batch_neon_i8mm`), `rust/src/engine/mod.rs` (`scan_partitions_batch`), `rust/tests/batch_kernel.rs`, `rust/benches/microbench.rs`.

## D-080 ACCEPTED: Filtered-batch quick fixes: strided fan-out utilization, prefetch stride gate, and 64 B line coverage (2026-12-15)
Amends D-077. Amends D-078.
**Decision:** Three small fixes in one pass: (1) for `!clustered_filter` in `search_batch_mapped`, fall through to `scan_chunk_size_batch` (`m`-split) unless `m < 512` or query fan-out actually uses all `n` workers, keeping `clustered_filter` on zero-merge query fan-out; (2) gate `prefetch_doc_in_tile` on `next_tile.abs_diff(tile) > 2` (using `abs_diff` for unsorted `allowed_ids`); (3) add a `+64` prefetch hint inside `prefetch_doc_in_tile` under `#[cfg(not(target_vendor = "apple"))]` to cover both 64 B halves of each 128 B subtile on x86 and Neoverse V2.
**Why:** Today `Q = 16` or `24` at `m = 1,000` spawns only 2–3 tasks on 4–8 cores (leaving cores idle and packing `m` per worker); `10% strided` hits consecutive tiles 1–2 apart, causing D-078's `-5.7%` dip (`0.943x`); non-Apple targets only prefetched the first 64 B of each 128 B block. ~15 LOC, bit-identical.
**Refs:** `rust/src/engine/mod.rs` (`search_batch_mapped`, `scan_partitions_batch`), `rust/src/simd/mod.rs` (`prefetch_doc_in_tile`, `score_filtered_tracked_*`), `rust/src/simd/avx512.rs`.

## D-081 PROPOSED: Profile serial `Q = 256` query prep and store finish before reviving D-063 (2026-12-15)
Amends D-063.
**Decision:** Run a 10-minute breakdown on `100k 1% strided` (`4.75 ms`) and `1M 1% strided` (`15.2 ms`) at `Q = 256`, splitting Rust query quantization (`search_batch_with`), engine `prepare_query`, Rust hit/payload assembly (`search_batch_padded` CRC32 + JSON parse), and GIL-bound Python `hit_to_py_dict`. Parallelize the Rust pre/post loops under a `Q >= 32` gate (inside `self.threads.run`) only if they exceed ~35% of wall time; otherwise table.
**Why:** D-040 measured ~15 µs/q for hit/payload building (`~3.8 ms` at `Q = 256`), which could exceed D-063's `Revive if: > 10%` trigger now that D-077 cut filtered scans to 4.75–15.2 ms, unless GIL Python marshaling dominates.
**Refs:** `rust/src/store/mod.rs` (`search_batch_with`), `rust/src/store/search.rs` (`search_batch_padded`), `rust/src/py/store.rs` (`search_batch`), D-040, D-063.

## D-082 TABLED: Post-release micro-tuning: in-loop prefetch depth, runtime cache/topology probing, and hybrid P/E-core chunking (2026-12-15)
**Decision:** Defer pre-release: (1) deeper in-loop prefetch (`b + 6`/`b + 8`) in `score_doc_in_tile_sdot_*` and `pack_doc_into_scratch_tile`; (2) runtime L1d/L2 topology probing, `STREAM_BATCH_DOCS` tuning, and `sync_cutoff` throttling; (3) hybrid P/E-core chunking or auto-cap for `threads = None` on Apple Silicon / SMT x86. Permanently **Rejected:** startup microbench auto-tuning (hurts D-061 51 ms cold start), in-library thread pinning (breaks host co-tenancy), and `hwloc`/NUMA partitioning (outside D-013 1–2M embedded scope).
**Why:** None clears the pre-release bar (`≥ 70%` win or 10-minute fix). On AMD 4T `1M 1% strided Q=1`, `UFV3` reads 47.4 MB per query (0.94 ms DRAM floor at 50.3 GB/s vs 1.19 ms actual), so deeper prefetch cannot beat Qdrant HNSW's 0.79 ms. `sync_cutoff` is `< 0.25%` of 1M `Q=256`, and bumping `STREAM_BATCH_DOCS` risks spilling Apple 128–192 KB L1d or 1536d L2.
**Revive if:** post-D-079 cloud profiles show >15% left on the table in batch windowing or 1T sparse latency, or users report E-core straggler latency on default `threads = None` hybrid machines.
**Refs:** `rust/src/engine/mod.rs` (`STREAM_BATCH_DOCS`, `scan_chunk_size`), `rust/src/simd/mod.rs`, `bench/results.md`, D-013, D-049, D-061.

## D-083 IMPLEMENTED: Filtered-batch quick fixes: strided fan-out utilization, prefetch stride gate, and 64 B line coverage (2026-12-16)
Closes D-080. Amends D-077. Amends D-078.
**Decision:** Implemented all three fixes, refining (1) from strict `strips >= n` to `strips * 2 > n` (`> 50%` worker utilization): (1) for `!clustered_filter` in `search_batch_mapped`, fall through to `scan_chunk_size_batch` (`m`-split) unless `m < BATCH_SPLIT_MIN_DOCS` (512) or query strips use more than half the `n` workers (`Q = 16` on 4 cores and `Q = 16, 24, 32` on 8 cores use `m`-split; `Q = 24` on 4 cores keeps 3 zero-merge strips), while `clustered_filter` stays on zero-merge query fan-out; (2) `prefetch_doc_in_tile` takes `cur_tile` and returns early on `tile.abs_diff(cur_tile) <= 2` (handles unsorted `allowed_ids`); (3) added `#[cfg(not(target_vendor = "apple"))] prefetch_read_l1(p.add(64))` inside `prefetch_doc_in_tile` to cover both 64 B halves of each 128 B subtile on x86 and Neoverse V2.
**Why:** Verified with `cargo xtask verify --coverage` (99.05% Rust line coverage, 100.00% Python branch coverage; Lean zero-axiom 199 symbols), `cargo check --lib --target x86_64-unknown-linux-gnu` + `x86_64-apple-darwin`, and balanced interleaved A/B on 4 P cores (fanless MacBook Air, mmap readonly, identical hit IDs and score bits on every cell): `arxiv768_100k` (6 rounds) `NT 1% Q=16` `0.427 -> 0.405 ms` (`1.055x`), `Q=24` `0.524 -> 0.517 ms` (`1.013x`), `Q=8` `0.233 -> 0.228 ms` (`1.019x`), `Q=1` `1.006x` (`1T` `0.997x`), `1% clustered` `0.995x`–`1.013x`; `arxiv768_1m` (4 rounds) `Q=1` `0.998x`–`1.004x` across all filtered cells (`NT none` `1.001x`, `1T none` `12.453 -> 12.453 ms/q` mean), `10% 1T Q=8` `1.002x`, `10% NT Q=8` `11.342 -> 11.351 ms` (`0.999x`, D-078's `-5.7%` dip already absent on `27ecdb8` base), `1%` `0.988x`–`1.004x`; `divan` `6_scan_kernels::filtered` (`neon_dotprod`, 3 interleaved rounds): `filtered_10pct` `19.79 -> 19.70 µs` (`1.005x`), `filtered_50pct` `35.74 -> 35.18 µs` (`1.016x`).
**Rejected:** Strict `strips >= n` (`0.917x` on `100k 1% NT Q=24`: 3 zero-merge query strips beat 4-way `m`-split); lowering `finish_search` parallel threshold below `FINISH_PAR_MIN_DOCS` (`0.972x` on `100k 1% NT Q=8`, still `0.927x` at `Q=24`).
**Refs:** `rust/src/engine/mod.rs` (`search_batch_mapped`, `scan_chunk_size_batch`, `scan_partitions_batch`), `rust/src/simd/mod.rs` (`prefetch_doc_in_tile`, `score_filtered_tracked_*`), `rust/src/simd/avx512.rs`, `rust/tests/component_engine.rs`, [`bench/kill_sparse_batch.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/kill_sparse_batch.py).

## D-084 TABLED: On-disk format migration path (`migrate_dir`) for breaking `0.x` changes (2026-12-16)
**Decision:** During `0.x`, on-disk formats (`manifest.json`, `UFW1` WAL, `UFV3` index, `UFP1` payloads, `store_state.bin`, `UFS1` sparse) may change between minor releases. Any release that bumps a format version will ship a documented, deterministic migration path—an explicit offline `migrate_dir(src, dst)` API (and CLI subcommand `ultrafine migrate`) that reads the previous format, writes a new directory via `upsert_exact` / rebuilt indexes, and checks `state_hash` parity—never silent in-place upgrades. Until a format version changes, `list_page` + `upsert_exact` is the supported logical export/import path.
**Why tabled:** All current format versions are `v1` (`UFW1`, `UFP1`, `manifest` v1) or `UFV3`, with no older published release on disk to migrate from. Writing migration machinery before a second format exists would speculate on what changes.
**Rejected:** In-place auto-migration on `open()` (risks corrupting a store if a crash or older binary hits mid-upgrade); maintaining multi-version read paths in the hot engine forever.
**Revive if:** A release after `0.2.5` changes any on-disk file format or header version.

## D-085 KILLED: Parallelize serial `Q = 256` query prep and store finish (2026-12-16)
Closes D-081. Amends D-063.
**Decision:** Keep query quantization (`search_batch_with`), engine `prepare_query`, and store post-processing (`search_batch_padded`) serial.
**Why:** Pinned 4 P-core profile (`1% strided`, `Q = 256`, `k = 10`, mmap readonly, 16-batch median) missed D-081's `> ~35%` wall-time gate on both datasets:
- `arxiv768_100k 4T`: wall `4.339 ms` (`rust_quant 0.279 ms`, `engine_prep_q64 0.186 ms` already parallelized across 4 strips, `engine_total 2.865 ms`, `rust_post 0.310 ms`, GIL `py_marshal 0.533 ms`). Serial Rust pre+post = `0.589 ms` (**13.6% wall** / **17.0% Rust**).
- `arxiv768_1m 4T`: wall `13.386 ms` (`rust_quant 0.299 ms`, `engine_prep_q256 1.087 ms`, `engine_total 11.393 ms`, `rust_post 0.725 ms`, GIL `py_marshal 0.568 ms`). Serial Rust pre+post = `2.111 ms` (**15.8% wall** / **16.9% Rust**).
**Revive if:** A Rust-native / `rig-ultrafine` `Q >= 64` workload with multi-KB payloads pushes `search_batch_padded` payload CRC32 + JSON parse above ~30% of Rust wall time, or `1M+` filtered batches on `>= 8–16` server cores shrink `engine_total` enough that serial `engine_prep` + `rust_post` exceeds ~30% of Rust wall time.
**Refs:** `rust/src/store/mod.rs` (`search_batch_with`), `rust/src/store/search.rs` (`search_batch_padded`), `rust/src/engine/mod.rs` (`search_batch_mapped`), `python/src/store.rs` (`search_batch`), D-063, D-081.

## D-086 TABLED: Opt-in physical clustering by payload field at compaction (`compact_by`) (2026-12-16)
**Decision:** Do not sort slots by a payload field during `compact()`. Keep insertion/compaction slot order as-is; users needing per-tenant locality can use one `VerifiedStore` per tenant via `StoreManager`. If implemented later, expose it strictly as an explicit opt-in (`compact_by(field)` / compound key, analogous to Postgres `CLUSTER`, ClickHouse `ORDER BY`, and Qdrant `is_tenant: true`), never automatic background reordering.
**Why tabled:** On `arXiv 1M × 768`, `1%` clustered filters are ~10× faster than `1%` strided at 1T (`0.341` vs `3.39 ms`, `Q=1`) and `4×` faster at wide `Q=256` (`0.070` vs `0.281 ms/q`, beating `Qdrant HNSW+INT8` `0.413 ms/q`), and reordering slots leaves search answers bit-identical because ties break by record `id` (`ById`, D-024). However, a store has only one physical sort order: clustering by `tenant_id` breaks natural insertion/time-range locality, leaves orthogonal filters strided, degrades on tail appends until the next full `O(N)` compaction rewrite, and is often beaten by per-tenant stores when cross-tenant unfiltered search is not needed.
**Rejected:** Automatic/heuristic background reordering during `compact()` (silently destroys time-order locality and adds compaction cost without user intent); multi-order duplicated vector copies (multiplies storage and write amplification).
**Revive if:** A user asks for fast single-store multi-tenant or repeated-key filtered search at `1M+` scale where cross-tenant unfiltered queries or high tenant counts (too many open files/mmaps for per-tenant stores) rule out `StoreManager` sharding.
**Refs:** `rust/src/store/mod.rs` (`compact`), `rust/src/store/manager.rs`, `bench/results.md` §2 (`1%` vs `1% clustered`), D-024, D-077.

## D-087 PROPOSED: Spill-free 512-bit epilogue for `score_tiles_batch_avx512vnni` (2026-12-16)
Amends D-019. Amends D-020. Amends D-079.
**Decision:** Refactor `score_tiles_batch_avx512vnni` (`rust/src/simd/avx512.rs`) to move the sub-stripe loop outside `b` (matching `subtile_batch_neon`) and pair two 4-doc sub-stripes (8 docs) into `8 × __m512i` (`i64x8`) accumulators so the per-block `steps`/`zps` multiply-adds execute at full 512-bit ZMM width with all query accumulators in registers. `UFV3` (`qb=32`), Lean proofs, `aarch64` binaries, and output bits remain unchanged.
**Why:** `score_tiles_batch_avx512vnni` currently holds `acc: [[__m256i; 4]; 8]` (32 YMM registers) across `b`, spilling to the stack alongside `c_lo`/`c_hi`/metadata, and executes its per-block `i64` epilogue at half width (`256`-bit, 4 docs) on 512-bit AVX-512 VNNI CPUs (Zen 5 `c4d`, Xeon `c4`). On `c4d` 4T `arxiv768_1m`, `Q=8` (`412 QPS`) is already at 91% of the `Q=100` compute ceiling (`454 QPS`), so removing spills and halving epilogue instruction count directly targets the x86 batch compute bottleneck without introducing the outlier-dimension regression measured for `qb=dim`.
**Kill test:** 3-round interleaved A/B on `c4d-standard-8` (Zen 5, 4T) and/or `c4-standard-8` (Xeon, 4T): `microbench` `6_scan_kernels::batch` and `bench/bench_batch.py --cores 4 arxiv768_100k arxiv768_1m` (`Q=1, 4, 8, 32, 100`), plus `batch_kernel` bit-identity and `CountingAlloc` zero-allocation checks. Keep if `Q >= 8` improves `>= 10%` with no `Q=1` regression; kill otherwise.
**Refs:** `rust/src/simd/avx512.rs` (`score_tiles_batch_avx512vnni`), `rust/src/simd/mod.rs` (`subtile_batch_neon`), `rust/tests/batch_kernel.rs`, `rust/benches/microbench.rs`, D-019, D-020, D-079.

## D-088 ACCEPTED: Batched performance bugs: Python `f32` triple conversion, `EvalPlan::and` live clone, `search_batch_filters` double eval, filtered sparse binary search, `UFV3` load double-alloc/THP, and duplicate payload CRC (2026-12-16)
**Decision:** Fix six batched performance bugs with zero format, API, or Lean changes (all outputs bit-identical):
1. Python `f32` `upsert` (`python/src/convert.rs`, `python/src/store.rs`): stop widening contiguous `f32` arrays to `Vec<Vec<f64>>` only to narrow back to `Vec<Vec<f32>>` before `VerifiedStore::upsert` widens to `f64` again.
2. `EvalPlan::and` (`rust/src/meta_index.rs`): start from the smallest child bitmap and intersect in place when `uncertain` is empty instead of cloning the full `live` bitmap and allocating ~10 intermediate bitmaps per `AND`.
3. `search_batch_filters` (`rust/src/store/mod.rs`): evaluate each unique filter bitmap once and reuse it (instead of calling `self.count(Some(f))` and re-evaluating inside `batch()`), and replace `O(G²)` linear filter grouping.
4. Filtered `search_sparse` (`rust/src/store/mod.rs`, `rust/src/sparse.rs`): when `candidates` is `Some(cands)` under TAAT, iterate `cands` directly (`O(m)`) instead of scanning `0..n` with `cands.binary_search(&slot)` on every positive slot (`O(n_pos log m)`), and filter `positive()` with a running top-`k` threshold instead of materializing/partitioning all `n_pos` tuples.
5. `VerifiedIndex::load` / `write_ufv3_file` (`rust/src/engine/ufv.rs`): on little-endian targets, read/write `tile_zps`, `tile_steps`, `r_l2`, `d_hat_l2`, and `u_sq` directly without temporary `Vec<u8>` copies (~112 MB extra peak RAM on `1M × 768d`), and allocate loaded `tile_zps`/`tile_steps` via `huge_vec` (`MADV_HUGEPAGE`), matching `from_f32_mmap` and `compact`.
6. `PayloadStore::write_generation` (`rust/src/payload.rs`): verify untouched disk frames once and write the framed `[len][json][crc]` bytes verbatim instead of hashing CRC32 twice.
**Why:** Every item is an accidental defect or redundant allocation/pass with no architectural trade-off.
**Refs:** `python/src/{convert,store}.rs`, `rust/src/meta_index.rs`, `rust/src/store/mod.rs`, `rust/src/sparse.rs`, `rust/src/engine/ufv.rs`, `rust/src/payload.rs`, D-041, D-061.

## D-089 ACCEPTED: Masked unfiltered scan for sparse tombstones and TTL expiry (2026-12-16)
**Decision:** When a search has no `filter`, `allowed_ids`, or `allowed_doc_ids` and at least half of slots are visible (`visible_count * 2 >= n`), keep `allowed_ids = None` so Pass 1 stays on the contiguous `score_tiles_tracked` / `score_tiles_batch_*` path with zero allocation, and pass a dead-slot mask (`&[bool]` tombstones / `Option<&RoaringBitmap>` expired, or a per-tile `u16` dead mask) to skip dead slots in `push_range`, passing `m = visible_count` to `StreamingTopK::finalize`. Below 50% live, keep the `live_slots_vec()` sparse path. Bit-identical hits, score bits, and certificates; no Lean or format changes.
**Why:** Today a single deleted, overwritten, or expired record makes `candidate_slots` allocate an `O(N)` `Vec<usize>` (`8 MB` per query at `1M`) and fall out of `score_tiles_tracked` into `score_filtered_tracked`. Measured in `v0.2.5` `churn_compact` (`50k × 384d`, 2% tombstones): AMD `4T` regressed `0.127 -> 0.348 ms` (`2.74×`) and ARM `8T` `0.189 -> 0.335 ms` (`1.77×`), snapping back to `0.130 ms` after `compact()`.
**Prior art:** Lucene `LiveDocs`, Tantivy `AliveBitset`, Qdrant deleted-point bitmask, DuckDB validity masks.
**Refs:** `rust/src/store/search.rs` (`candidate_slots`, `candidate_slots_unexpired`), `rust/src/engine/mod.rs` (`scan_partition`, `scan_partitions_batch`), `rust/src/engine/metric.rs` (`push_range`).

## D-090 ACCEPTED: Parallel bulk ingest (`push_i16_batch`) and tile-parallel compaction (2026-12-16)
Amends D-051.
**Decision:** Add a bulk `VerifiedIndex::push_i16_batch` path that pre-reserves tile arrays once, reuses scratch buffers instead of allocating `c_u8`/`z_loc`/`s_loc` per document, and runs `prepare_unit_*` + `quantize_doc_i16` in parallel inside `self.threads.run` for bulk `VerifiedStore::upsert` / `upsert_f64` batches (`>= 256` records). Parallelize `compact_quantized_arrays` across disjoint `new_tile` ranges under the store's `ThreadBudget` (`threads = 1` stays inline; D-026/D-051). Bit-identical `state_hash` and WAL order; no format or API changes.
**Why:** On AMD `4T` (`v0.2.5` `v2_standalone_pareto.json`), `VerifiedStore` build is `4.1×–4.3×` slower than `VerifiedIndex::from_f32_mmap` (`arxiv_100k_768d`: `1.62` vs `0.38 s`; `dbpedia_100k_1536d`: `3.46` vs `0.84 s`) because store ingest is single-threaded and allocates 3 heap `Vec`s per doc in `push_i16_padded`. `compact_quantized_arrays` copies 4 bytes at a time serially (`83 ms` at `50k × 384d`).
**Refs:** `rust/src/store/mod.rs` (`upsert`, `upsert_f64`), `rust/src/engine/mod.rs` (`push_i16_padded`, `compact_quantized_arrays`), D-026, D-051, D-054.

## D-091 PROPOSED: Unique-`doc_id` fast-path for `dedup_by_doc_id` (2026-12-16)
Amends D-057. Amends D-061.
**Decision:** Track `multi_slot_docs` (count of `doc_id`s owning `> 1` live slot) plus `has_some_doc_id` / `has_none_doc_id` in `IdIndex`. When `dedup_by_doc_id` is set without `score_threshold` and `multi_slot_docs == 0 && !(has_some_doc_id && has_none_doc_id)` (dedup is mathematically identity, accounting for `doc_id.unwrap_or(id)`), fetch `k` with the caller's `TiePolicy` instead of `4×k` with `TiePolicy::IncludeAll` and skip `dedup_ranked_by_doc_id`.
**Why:** `rig-ultrafine` unconditionally sets `dedup_by_doc_id = true`, paying a `4×k` fetch penalty (`3.1` vs `2.4 ms` per batch of 8 at `100k`, D-062) and `4×` more exact `INT16` reads on cold `mmap` even when every document has a single embedding.
**Open:** Cold-open trade-off: checking uniqueness via `LazyIds` triggers a one-time `IdIndex::build` (`1.4 ms` at `100k`, `14 ms` at `1M`) on the first `dedup_by_doc_id` search of a freshly opened store unless an optional cached bit is added to `manifest.json` (`#[serde(default)]`). Neutral on multi-chunk RAG (`>= 2` chunks per `doc_id`).
**Prior art:** SQL `DISTINCT` elimination under uniqueness constraints (Postgres, DuckDB, SQLite).
**Kill test:** `bench_rig_concurrent` + `rig-bench` on `100k` and `1M` (1-chunk docs, 5-chunk docs, and mixed `Some`/`None` `doc_id` collision tests). Keep if 1-chunk `100k` `C=1,8` improves `>= 15%` with `<= 1%` overhead on multi-chunk stores and bit-identical hits.
**Refs:** `crates/rig-ultrafine/src/lib.rs`, `rust/src/store/search.rs` (`initial_fetch`, `fetch_policy`), `rust/src/store/ids.rs`, D-057, D-061, D-062.

## D-092 PROPOSED: Sibling SIMD kernel fixes: ARM `i8mm` 1-pass `Q=8`, x86 AVX-512 `Q=1` pre-pack/512-bit epilogue, and spill-free AVX2 batch (2026-12-16)
Amends D-019. Amends D-020. Amends D-079.
**Decision:** Companion to D-087 (same `UFV3` layout, bit-identical outputs, zero Lean changes): (1) rewrite `subtile_batch_i8mm` to run `P = 4` (`Q = 8`) in one pass with `k` outer to `pp` (24 live NEON regs, halving code loads/`vzip`s and exposing 8 `SMMLA` chains), and re-evaluate `SimdTier::detect()`'s Apple Silicon exclusion for `NeonI8mm` (D-079 already flipped `i8mm` to `1.040×` over `dotprod` at `Q=8` on M5); (2) pre-pack the `3 KB` `m512_q_quads` table once per query and widen `score_tile_sdot_avx512vnni`'s epilogue from 4 × 256-bit to 2 × 512-bit ZMM; (3) make `score_tiles_batch_avx2` spill-free (moving `sub` outside `b` and blocking `Q = 4` in ~12 of 16 YMM regs instead of 40) and hoist `_mm256_cvtepi8_epi16` out of `subtile_dot_s_avx2`.
**Why:** On `c4a` (Neoverse V2), `1T Q=100` reaches ~36% of raw `SMMLA` peak (`70 GMAC/s`) and `8T Q=100` is compute-bound; `score_tile_sdot_avx512vnni` rebuilds `m512_q_quads` `1.5M` times on `1M × 768d`; and `score_tiles_batch_avx2`'s 40-YMM register pressure explains D-020's `0.98–1.03×` x86 batch result.
**Kill test:** 3-round interleaved A/B of `microbench 6_scan_kernels::batch` and `bench/bench_batch.py` (`128d`/`768d`/`1536d`, `100k`/`1M`, `Q=1,4,8,32,100`) on `c4a` + M5 (`i8mm`) and `c4d`/`c4` (`AVX-512` and forced `AVX2`), plus `batch_kernel` bit-identity and `CountingAlloc` zero-alloc tests. Keep each kernel independently only if it gains `>= 10%` on its target tier/batch with `<= 1%` regression elsewhere.
**Refs:** `rust/src/simd/mod.rs` (`SimdTier::detect`, `score_tiles_batch_neon_i8mm`, `score_tiles_batch_avx2`, `score_tile_sdot_avx2`), `rust/src/simd/avx512.rs` (`score_tile_sdot_avx512vnni`), D-019, D-020, D-079, D-087.

## D-093 IMPLEMENTED: Batched performance bugs (2026-12-16)
Closes D-088.
**Decision:** All six fixes from D-088 are implemented with bit-identical hits, score bits, payloads, and certificates, zero on-disk format, public API, or Lean changes.
**Why:** Verified with `cargo xtask verify --full --local-st` (Lean zero-axiom 199 clean symbols, 99.22% Rust line coverage, 100.00% Python statement and branch coverage, release wheel E2E, and `local_st`) and `run_beir_parity.py --datasets scifact nfcorpus` (`BEIR_PARITY_OK`). Local Apple M5 (`--cores 4`) benchmarks vs pre-D-088 baseline: [`bench_batch_filters.py`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/bench_batch_filters.py) (`arxiv768_100k`) `T=8` `12.13x` (`207.95 -> 17.14 ms` at `nq=256`, `T=100` `4.07x`, `T=1000` `2.16x`); `bench_sparse_hybrid.py` `scifact` sparse p50 `0.042 -> 0.029 ms` (`-30.2%`) and hybrid 4T `0.167 -> 0.132 ms` (`-21.0%`), `fiqa` sparse p50 `0.324 -> 0.201 ms` (`-37.8%`) and hybrid 4T `0.770 -> 0.592 ms` (`-23.0%`); `bench_standalone_systems.py` `filter_selectivity_cliff` `-7.2%` to `-16.4%`, `cold_start_mmap` load `29.02 -> 26.44 ms` (`100k x 1536d`) and `50.94 -> 48.23 ms` / RSS_1kq `607.0 -> 575.1 MB` (`1M x 128d`), `churn_compact` `compact_ms` `88.7 -> 58.1 ms` (`-34.5%` batched) and `90.1 -> 61.1 ms` (`-32.2%` every_op).
**Refs:** `python/src/convert.rs`, `python/src/store.rs`, `python/tests/test_native_component.py`, `rust/src/engine/mod.rs`, `rust/src/engine/ufv.rs`, `rust/src/meta_index.rs`, `rust/src/payload.rs`, `rust/src/sparse.rs`, `rust/src/store/mod.rs`, `rust/src/store/search.rs`, `rust/tests/component_meta_index.rs`, `rust/tests/component_store.rs`, D-088.

## D-094 IMPLEMENTED: Masked unfiltered scan for sparse tombstones and TTL expiry (2026-12-16)
Closes D-089.
**Decision:** Implemented `ScanMask::{All, DeadMask, Slots}` and `OwnedCandidates::{All, DeadMask, Slots}` across dense (`search`, `search_batch`, `search_batch_filters`, `search_mmr`), hybrid, and sparse search. Unfiltered scans with `visible_count * 2 >= n` keep `allowed_ids = None` on the contiguous `score_tiles_tracked` / `score_tiles_batch_*` path with zero candidate allocation, skip tombstoned/expired slots via `ScoreMap::push_range_masked` (zero-copy `&tombstones[pos..pos+count]` when no TTL expirations exist, or stack `[bool; STREAM_BATCH_DOCS]` + `RoaringBitmap::range(lo..hi)`), and pass `m = visible_count` to `StreamingTopK::finalize`. Below 50% visible, the sparse `Slots` path is kept. Bit-identical hits, score bits, and certificates; no Lean, format, or API changes.
**Why:** Verified with `cargo xtask verify --coverage` (Lean zero-axiom 199 clean symbols, 99.23% Rust line coverage, 100.00% Python statement and branch coverage). Local Apple M5 (`50k x 384d` `scifact` `bge-small-en-v1.5`, 200 queries, `k = 10`, bit-identical hits and certificates vs compacted 49k reference): `1T Q=1` 0% tombstones `0.276 ms`, 2% tombstones `0.288 ms` (`1.04x`), 2% TTL expired `0.320 ms`, compacted `0.271 ms`; `1T Q=8` `1.663 / 1.710 / 1.750 / 1.657 ms`; `4T Q=1` `0.201 / 0.204 (1.01x) / 0.218 / 0.192 ms`; `4T Q=8` `0.737 / 0.717 (0.97x) / 0.734 / 0.690 ms`.
**Refs:** `rust/src/engine/metric.rs`, `rust/src/engine/mod.rs`, `rust/src/store/search.rs`, `rust/src/store/mod.rs`, `rust/tests/component_store.rs`, D-089.

## D-095 IMPLEMENTED: Parallel bulk ingest and tile-parallel compaction (2026-12-16)
Closes D-090. Amends D-051.
**Decision:** Added `VerifiedIndex::push_i16_batch`, pre-reserving tile arrays once and quantizing aligned full tiles in parallel with reused per-worker scratch buffers when `rem >= BULK_PAR_MIN_DOCS` (256); unified bulk `VerifiedStore::upsert` / `upsert_f64` (and routed `upsert_exact`) through flat `prepare_unit_*_into`, pre-checked overwrite/capacity guards, order-preserving parallel WAL encoding, and `push_i16_batch` under `self.threads.run`. Parallelized `compact_quantized_arrays` across disjoint output tiles with an aligned-tile bulk `copy_from_slice` fast path, threaded `&self.threads` through `compact_inner` / `maybe_auto_compact` (`ThreadBudget::Inline` remains strictly inline), and preserved public `compact_in_memory` / `compact_streaming_to_dir` signatures. Bit-identical `state_hash`, WAL order, hits, and certificates; no format or API changes.
**Why:** Verified with `cargo xtask verify --coverage` (Lean zero-axiom 199 clean symbols, `ultrafine-guard` 31/31, 99.27% Rust line coverage, 100.00% Python statement and branch coverage). Local Apple M5 benchmarks: `arxiv768_100k` (`100k x 768d`) `VerifiedStore.upsert` in-memory 3-round median `0.251 s` (`1T`) -> `0.092 s` (`4T`, `2.73x`; `VerifiedIndex.from_numpy` `0.051 s` in-memory / `0.071 s` mmap default pool); `50k x 384d` (`2%` tombstones) `VerifiedStore.compact()` in-memory min `4.0 ms` (`1T`) -> `3.2 ms` (`4T`), persisted mmap `54.5 ms` (`1T`, range `53.3-57.9 ms`) vs `53.5 ms` (`4T`, range `53.4-55.3 ms`, APFS `sync_all` dominated; bit-identical search hits and certificates before and after compaction).
**Refs:** `rust/src/quant.rs`, `rust/src/threads.rs`, `rust/src/payload.rs`, `rust/src/engine/mod.rs`, `rust/src/store/inner.rs`, `rust/src/store/mod.rs`, `rust/tests/component_store.rs`, D-051, D-090.

## D-096 IMPLEMENTED: Unique-`doc_id` fast-path for `dedup_by_doc_id` (2026-12-16)
Closes D-091. Amends D-057. Amends D-061.
**Decision:** Track `multi_slot_docs` and `some_doc_id_count` in `IdIndex` plus an optional `unique_doc_ids: Option<bool>` (`#[serde(default)]`) hint in `Manifest` / `LazyIds` (so persisted stores without `doc_id`s or with persisted uniqueness avoid triggering a lazy `IdIndex::build` on first search). When `dedup_by_doc_id` is set and `score_threshold` is `None` and `doc_ids_unique()` holds, `StoreInner::fetch_plan` fetches `k` with the caller's `TiePolicy` instead of `4×k` with `TiePolicy::IncludeAll` and skips `dedup_ranked_by_doc_id`. Bit-identical hits, score bits, payloads, and certificates; backward-compatible manifest, zero Lean or public API changes.
**Why:** Verified with `cargo xtask verify --coverage` (Lean zero-axiom 199 clean symbols, `ultrafine-guard` 31/31, 99.28% Rust line coverage, 100.00% Python statement and branch coverage). Local Apple M5 (`--cores 4`, `k = 10`, `ExSet@10 = 1.000` on all unfiltered/concurrent rows, identical `ExSet` on fixed filtered rows): `bench_rig_concurrent` 1-chunk `arxiv768_100k` `--sweep` `Q=1` `804 -> 870 QPS` (`+8.2%`, `1.239 -> 1.148 ms`) and `Q=8` `2,702 -> 3,171 QPS` (`+17.4%`, `2.947 -> 2.504 ms`), 5-chunk `100k` within measurement noise (`conc C=1,8` `-0.1% / -0.5%`, `sweep Q=1` `-0.3%`, `sweep Q=8` `-2.1%`); `rig-bench` (`mmap`, `max = 8`) `100k_fixed 1%` `1.24x` (`C=1`) to `1.96x` (`C=16`, `18,869 -> 36,924 QPS`, p50 `0.84 -> 0.43 ms`), `100k_fixed 10%` `1.13x–1.29x`, `100k_burst 1%` `1.20x–1.34x`, `100k_burst none` `1.06x–1.13x`, `1m_fixed 1%` `1.14x–1.29x`, `1m_fixed/burst 10%` `1.09x` peak, `1m_burst none` neutral (`0.98x–1.02x`).
**Refs:** `rust/src/store/{ids,inner,mod,persist,search}.rs`, `rust/src/wal.rs`, `rust/tests/component_store.rs`, D-057, D-061, D-062, D-091.

## D-097 IMPLEMENTED: Filtered coalescer default batch cap of 64 in `rig-ultrafine` (2026-12-16)
Amends D-057.
**Decision:** Add `MAX_FILTERED_BATCH_SIZE = 64` in `rig-ultrafine` and construct per-filter coalescers with `MAX_FILTERED_BATCH_SIZE` while keeping `MAX_BATCH_SIZE = 8` for the unfiltered coalescer.
**Why:** Interleaved 4-way A/B on Apple M5 (`rig-bench`, `--cores 4`, `k = 10`, `C = 1..128`, with D-091 active) comparing unfiltered/filtered caps `8/8`, `16/64`, and `16/256`: raising filtered cap `8 -> 64` lifts peak QPS by `4.02x` on `1m_fixed 1%` (`3,308 -> 13,311 QPS`, p50 `9.43 ms`, p99 `11.75 ms`), `1.46x` on `1m_fixed 10%` (`934 -> 1,363 QPS`), `1.59x` on `100k_fixed 1%` (`36,924 -> 58,832 QPS`, p50 `2.16 ms`), `1.22x` on `100k_fixed 10%` (`9,610 -> 11,754 QPS`), and `1.04x–1.11x` on multi-tenant `burst` (`100k` and `1m`, `10%` and `1%`). Cap `256` lost to `64` on 7 of 8 filtered peaks (`0.97x–1.00x`) and increased `100k_fixed 10%` `C=128` p99 (`12.28 -> 20.16 ms`). Unfiltered `16` regressed `C=16` (`-5%` on `100k`, `-11%` on `1m`) for `+1.5% / +4.6%` peak gain on M5, so unfiltered stays at `8` pending Linux x86 AVX-512 A/B.
**Refs:** `crates/rig-ultrafine/src/lib.rs`, D-057, D-074, D-096.

## D-098 IMPLEMENTED: Tile-by-tile 1-pass AVX-512 VNNI batch kernel for Q=5..8 (2026-12-16)
Closes D-087. Amends D-019. Amends D-020. Amends D-079.
**Decision:** Keep `3250638` (`pack_group_avx512vnni`, `pack_batch_avx512vnni`, `dispatch_1pass_slice`, `score_tiles_batch_avx512vnni` in `rust/src/simd/avx512.rs`), running tile-by-tile 1-pass 512-bit ZMM sub-groups (`Q <= 4` directly; `Q = 5..8` as two L1-resident sub-groups per tile) with zero register spills. `score_tile_sdot_avx512vnni` (`Q=1`), `UFV3` layout, Lean proofs, and output bits remain unchanged.
**Why:** Measured unconfounded on GCP `c4d-standard-4` (AMD Zen 5, `1T`, after D-092(2) revert `2396d70`; `Avx512Vnni` never dispatches AVX2): `microbench` `6_scan_kernels::avx512vnni` medians vs `04374e7`: `batch_q4` `139.6–140.6 -> 82.39 µs` (`1.70x`), `batch_q8` `262.4–262.8 -> 162.3 µs` (`1.62x`), `tracked` (`Q=1`) `45.11–45.17 -> 45.73 µs`. `bench_rig_concurrent` (`1T`, `k=10`, `04374e7 -> 3250638`): `arxiv768_100k` `Q=1` `350.1 -> 352.5 QPS` (`1.007x`), `Q=4` `687.5 -> 963.9` (`1.402x`), `Q=8` `936.6 -> 1118.3` (`1.194x`), `Q=16` `987.9 -> 1289.2` (`1.305x`); `arxiv768_1m` `Q=1` `37.9 -> 37.4` (`0.987x`), `Q=4` `76.9 -> 110.0` (`1.430x`), `Q=8` `105.1 -> 125.4` (`1.194x`), `Q=16` `108.5 -> 144.6` (`1.333x`).
**Caveat:** `3250638` was measured `1T` in a single non-interleaved pass on Zen 5; `4T` and Intel Xeon (`c4`) verification is deferred to the next cloud sweep.
**Refs:** `rust/src/simd/avx512.rs`, `rust/tests/batch_kernel.rs`, D-019, D-020, D-079, D-087.

## D-099 IMPLEMENTED: Split D-092 disposition: keep ARM i8mm 1-pass Q=8, kill AVX-512 Q=1 pre-pack and AVX2 batch rewrite (2026-12-16)
Closes D-092. Amends D-019. Amends D-020. Amends D-079.
**Decision:** Split the three sibling kernels from D-092: (1) keep D-092(1) ARM `i8mm` 1-pass `Q=8` (`pack_batch_neon_i8mm`, `score_tiles_batch_neon_i8mm`, `subtile_batch_i8mm` in `rust/src/simd/mod.rs`), leaving `SimdTier::detect()`'s Apple Silicon `NeonI8mm` exclusion unchanged; (2) kill D-092(2) AVX-512 `Q=1` query pre-pack and 512-bit epilogue (reverted in `2396d70`); (3) kill D-092(3) AVX2 spill-free batch rewrite and `score_tile_sdot_avx2` hoist (reverted in `rust/src/simd/mod.rs`).
**Why:** On GCP `c4a-standard-4` (Neoverse V2, 3-round interleaved A/B `692435f` vs `04374e7`), D-092(1) improved `bench_rig_concurrent` `--sweep` at `Q=8` by `+8.2%` to `+13.4%` (`100k 1T` `607.2 -> 663.8 QPS`, `100k 4T` `2063.5 -> 2232.2`, `1m 1T` `68.7 -> 76.3`, `1m 4T` `259.9 -> 294.5`) and `Q=16` by `+8.4%` to `+8.8%` (`1m 4T` `304.1 -> 330.2`), with `Q=1` neutral (`0.968x–1.010x`), and lifted `bench_batch.py` 3-round medians `+5.0%` to `+9.9%` at `Q=8` (`1m 4T` `267.1 -> 293.6 QPS`), `+6.1%–7.8%` at `Q=32`, and `+4.8%–7.2%` at `Q=100` (`1m 4T` `350.0 -> 372.6 QPS`). D-092(2) regressed `Q=1` by `-20%` on Zen 5. D-092(3) regressed `microbench` `6_scan_kernels::batch_q8 / avx2` on Zen 5 from `463.7–465.8 µs` (`04374e7`) to `510.3–513.4 µs` (`937d6c4`) / `575.5 µs` (`3250638` build, `0.81x`).
**Refs:** `rust/src/simd/mod.rs`, `rust/src/simd/avx512.rs`, `rust/tests/batch_kernel.rs`, D-019, D-020, D-079, D-087, D-092.

## D-100 IMPLEMENTED: Keep unfiltered coalescer cap at MAX_BATCH_SIZE = 8 in rig-ultrafine (2026-12-16)
Amends D-097.
**Decision:** Keep `MAX_BATCH_SIZE = 8` alongside `MAX_FILTERED_BATCH_SIZE = 64` in `crates/rig-ultrafine/src/lib.rs`, closing the open unfiltered cap question from D-097.
**Why:** Cloud `cap8` vs `cap16` A/B (`bench_rig_concurrent` `coal_conc` and `coal_load`): on ARM `c4a-standard-4` (`4T`), `cap16` regressed `C=4, 8, 16` (`0.960x–0.992x`, `1m C=16` `-3.6%`) for `+12–16%` peak gain at `C=32, 64` (`100k` `2330 -> 2711 QPS`, `1m` `295 -> 332 QPS`). On AMD `c4d-standard-4` (`2T`, `692435f`), `cap16` regressed `1m C=16` (`-1.2%`) for `+15–17%` at `C=32, 64`. In open-loop `coal_load`, `cap16` increased `load=0.95` p99 by `1.67x–1.79x` near saturation (at `+10–16%` higher offered QPS). Combined with Apple M5 (`C=16` `-5%` on `100k`, `-11%` on `1m`, D-097), `MAX_BATCH_SIZE = 8` protects moderate concurrency (`C=4..16`) and tail latency across all targets.
**Refs:** `crates/rig-ultrafine/src/lib.rs`, D-057, D-097.

## D-101 IMPLEMENTED: `compact()` builds under a shared lock; only writers wait (2026-12-17)
**Decision:** A writer mutex (`VerifiedStore::writer`, taken before the `RwLock`) serializes every state change. `compact()` (and an auto-compaction, run by `mutate` after the triggering write releases the write lock) holds the writer mutex and a read lock while it builds the new generation (index, payloads, state, checksums, directory sync), then takes the write lock only to install it (WAL file, manifest rename, field swap, old-index drop, old-generation delete). Searches continue during the build; writes wait for the whole compaction. A failure in either step poisons, as before. Same thread, no background work (D-026).
**Why:** Reader-stall bench (Mac, 50k × 384, reader every 2 ms, open loop): reader p99 during `compact()` fell from 82 → 14.5 ms (`Batched`) and 79 → 16 ms (`GroupCommit`), p50 1.3 ms. The remaining ~15 ms is the install: three syncs under the write lock. Peak memory is two generations, unchanged.
**Rejected:** Build while writes continue, then replay the WAL suffix written meanwhile onto the new generation (writers never stall on compaction, but slot renumbering of the suffix, a second replay path and its proof; revisit with D-064's `born_seq`/`died_seq`). Background compaction thread (D-012, D-026).
**Revive if:** a workload needs writes to proceed during compaction (write p99 across `compact()` on a target deployment), or the install syncs show up in reader p99.
**Refs:** `rust/src/store/mod.rs` (`writer`, `mutate`, `compact_holding_writer`), `rust/src/store/inner.rs` (`compact_build`, `compact_install`), `rust/tests/component_group_commit.rs` (`search_runs_during_compaction_and_writes_wait`, `failed_compaction_poisons`), `bench/bench_standalone_systems.py --only-reader-stalls`, D-012, D-026, D-064.

## D-102 IMPLEMENTED: `EveryOp` logs and syncs before applying, without the store lock (2026-12-17)
Amends D-026.
**Decision:** Every write is split into a plan (validate, quantize, build the WAL frames; read lock) and an apply (write lock), under the writer mutex from D-101. With `EveryOp`, the frames are appended under the read lock and synced through `WalSync` with no store lock, and only then applied. "Visible ⇒ durable" holds: a write becomes visible when it is applied, after its sync. A failed append or sync poisons with nothing applied; a failed apply after the sync poisons (reopen replays it). Other policies apply and append under the write lock as before. The WAL sits behind a `Mutex` so it can be appended through a shared view.
**Why:** `EveryOp` synced under the write lock, and the `RwLock` lets a waiting writer block new readers, so streaming writes starved searches to about one per sync. Reader-stall bench (Mac, 50k × 384, write every 1 ms, search every 2 ms, open loop): reader p99 while writes stream 3,797 ms → 2.0 ms; 1,000 writes take 3.8 s, previously 5.8 s.
**Rejected:** Apply through the replay path (`apply_wal_op`) after the sync (one path for live and replay, but per-record inserts and a JSON re-parse lose the batched, parallel ingest). Making `GroupCommit` the default (writes are visible before durable). MVCC visibility by seq (D-064; more than this needs).
**Refs:** `rust/src/store/mod.rs` (`mutate`, `Planned`), `rust/src/store/inner.rs` (`append_unapplied`), `rust/src/wal.rs` (`defer_sync`), `rust/tests/component_group_commit.rs` (`every_op_sync_runs_outside_the_store_lock_before_the_write_is_visible`), D-026, D-064, D-101.

## D-103 IMPLEMENTED: Store write path as immutable Main plus a bounded Delta, published snapshots, delta-chunk checkpoints (2026-12-18)
Amends D-012 (WAL recovery rule). Amends D-101, D-102.
**Decision:** Readers clone a published `Arc<StoreInner>` and never take the write lock. Vectors are an immutable Main index plus in-memory Delta parts, scanned as one segmented, masked top-k. Deletions are CoW chunked bitsets, and only the Delta holds a CoW id map over the lazy Main IdIndex. A checkpoint writes one append-only `delta_NNNNNN/` chunk (chunks merge like a binary counter; the manifest names `main_gen` + `chunks`). Once the chunks pass `min(main slots, 64 Ki)` rows, a disk fold writes a new Main under `fold_mutex`, synchronously on the triggering writer, with the writer mutex released during the build. An fsync failure or an apply/publish panic poisons the whole handle. WAL replay ends the log at the first incomplete, impossibly long or CRC-failing frame (SQLite / PostgreSQL / RocksDB point-in-time rule), replacing D-012's non-tail `CorruptWal`. Open checks `index.ufv` against its block CRC32s.
**Why:** K2 (1M x 768, 4 P cores, open-loop Q1 every 50 ms, Q=8 every 60 ms, one EveryOp single-row write every 10 ms): Q1 p99 497.5 -> 41.5-42.1 ms (no-write baseline 39.9 ms), write p99 2797.8 -> 34.0 ms. Delta checkpoint 37 ms vs a full generation 1.2 s / 3.3 GB at 1.26M rows. K3: segmented scan with a 64 Ki Delta within -3.5..+0.8% p50 at 1M, +2.5% at 100k. D-094 masked scan (fiqa 50k x 384, 2% tombstones / TTL) and D-095 bulk ingest (100k x 768: 0.229 / 0.076 s 1T / 4T) unchanged within ±4%. In-memory compact 4.1 -> 5.3 ms (1T); persisted mmap compact 16 -> 18 ms. Cold open +5% (SIFT-1M 34.1 -> 35.9 ms) for the CRC check. Lean: right-biased Delta combine, chunk merges in any grouping, a fold keeps later chunks, masked segmented top-k equals one masked top-k (`Ultrafine/Spec/Layout.lean`, zero-axiom).
**Rejected:** `AtomicU64 died_seq` per row (mutable shared state; CoW bitsets suffice). HAMT / `im` over Main (pointer-chasing on every lookup; lazy IdIndex + small Delta map instead). Background fold thread (D-026). Full-rewrite checkpoints (O(N) per checkpoint, quadratic over a store's life). Delta doubling to Main size (O(1) amortized rewrites, but a Delta up to N rows raises scan p99 and RAM); the 64 Ki cap instead rewrites Main once per 64 Ki changes, about 19x write amplification at 1.26M rows, growing linearly with N.
**Revive if:** Main rewrite bandwidth dominates on write-heavy stores (raise or scale the cap). Still O(N) per contended write when payload indexes, sparse rows or TTLs exist (no Delta for `meta_index`, `sparse`, `expiry`). `DELTA_CAP` is a constant.
**Refs:** `ecff14f`, `c45e572`, `a09311e`, `950cc9a`, `d9c7efb`, `8afa2e2`, `e2285bf`, `2dc97b1`, `4093e64`, `92fdd29`; `rust/src/store/{chunks,vectors,ids,inner}.rs`, `lean/Ultrafine/{Wal/Delta,Guard/Segments,Spec/Layout}.lean`.

## D-104 IMPLEMENTED: Main + Delta layers for payload indexes, expiries and sparse rows (2026-12-18)
Amends D-103 (closes its Revive-if "O(N) per contended write when payload indexes, sparse rows or TTLs exist").
**Decision:** `MetadataIndex` and `ExpiryIndex` become an immutable Main under a frozen and an active Delta layer, each layer 64 CoW shards by `slot % 64`. The top layer that touched a slot decides it; a filter evaluates to `(below − touched) ∪ layer` per layer, which is exact because filters are pointwise. A Delta records the old values it hides, so a fold is clone + remove + absorb, never a rebuild. Sparse rows are append-only: Main plus tail chunks of 1024 slots. Each layer returns its top-k and its k-th tie class, and one tie-aware top-k over their union equals the search over one index. A write goes into Main in place when no reader shares it. The three fold with the id Delta in `fold_deltas` (freeze under the writer mutex, build off-lock, install unless a reset or remap happened meanwhile) once a Delta reaches `live.clamp(1 Ki, SIDE_DELTA_CAP = 16 Ki)` slots.
**Why:** 1M rows, 2 readers holding snapshots, single-row writes (M5, 1T), p50 / p99: unique-keyword index 52.7 / 65.1 → 0.025 / 0.051 ms, TTL 4.6 / 5.5 → 0.013 / 0.035 ms, sparse 5.3 / 6.1 → 0.034 / 0.063 ms (no side structure: 0.011 / 0.046 ms). At a full 16 Ki Delta: keyword `eq` unchanged, `ne` +2.7%, `count` +20–50 µs; TTL mask +0% (none expired) / +2% (2% expired); sparse +4%, hybrid +5%. fiqa50k search, ingest and compaction unchanged against `852c2f7`.
**Rejected:** Unsharded Delta (each shared write copies the whole Delta: 0.22 ms p50 at 10k). Folding by rebuilding Main's maps without the touched slots (rehashes 1M keys, 244 ms). The 64 Ki `DELTA_CAP` for these layers (`ne` +9% at 60k; `count` 22 µs vs 1 µs folded at 16 Ki). A k-way merge of per-layer sorted sparse lists (same result; the union reuses the existing tie-aware top-k). Background fold thread (D-026).
**Revive if:** Write p99.9 matters: the write that runs a fold pays for it (up to 200 ms for a unique-keyword index at 1M rows, mostly cloning Main's hash maps; 21 ms sparse; 10 ms TTL). A filter or sparse query regresses past the numbers above at the cap. `SIDE_DELTA_CAP` is a constant.
**Refs:** `25fe917`, `eb6de98`; `rust/src/{meta_index,ttl,sparse}.rs` (`MetaLayers`, `ExpiryLayers`, `SparseLayers`), `rust/src/store/{mod,inner}.rs` (`fold_deltas`, `side_fold_due`); tests `component_meta_index.rs`, `component_store_ttl.rs`, `component_sparse.rs`.

## D-105 KILLED: Keep the `RwLock` and shorten critical sections (Proposal A) (2026-12-18)
**Decision:** Readers never hold a lock that a writer waits on; D-103's published snapshots instead.
**Why:** K2 (1M x 768, 4 P cores, open-loop Q1 every 50 ms, Q=8 every 60 ms, one `EveryOp` single-row write every 10 ms): with readers under the `RwLock`, Q1 p99 was 497.5 ms against a 39.9 ms no-write baseline, 12x where the kill line was 2x. Shorter writer sections do not remove the convoy: every apply waits for the longest read in flight, and new readers queue behind it.
**Revive if:** never while long readers (batches, `snapshot()`, index builds) share a handle with writers.
**Refs:** D-101, D-102, D-103.

## D-106 TABLED: Several immutable segments with a tiered merge policy (Proposal B) (2026-12-18)
**Decision:** Keep one Main plus a capped Delta (D-103). Sealed segments are not kept apart and searched as several Mains.
**Why tabled:** D-103 met K2 with one Main and one Delta. K3 measured only Main plus one Delta (within -3.5..+0.8% p50 at 1M); the cost of scanning 4 or 8 segments is not measured.
**Revive if:** rewriting Main on a fold dominates write-heavy stores (19x write amplification at 1.26M rows, linear in N), a fold spike (D-104: up to 200 ms on one write) breaks a write p99.9 target, or D-064 / D-070 / D-027 come back (per-segment files make them cheap). Run K3 at 4 and 8 segments first.
**Refs:** D-103, D-104; prior art: RocksDB `SuperVersion`, Lucene `TieredMergePolicy`, Tantivy segments.

## D-107 REJECTED: One slot space over append-only arenas (Proposal C); left-right concurrency (2026-12-18)
**Decision:** Neither.
**Why:** C needs unsafe append-only arenas with a release/acquire watermark (Miri and loom to check), against D-103's safe-Rust store layer. Every aggregate structure (ids, payload indexes, sparse postings, expiries) still needs its own concurrency design, filter evaluation stays under a lock, and each compaction rewrites everything, O(N) per churn cycle. Left-right keeps two full copies of the store in RAM.
**Revive if:** the store layer may use `unsafe` and segmented scans (D-103) regress the hot path.
**Refs:** D-103.

## D-108 TABLED: Reads at a given `seq` from retained published versions (2026-12-18)
Amends D-064.
**Decision:** If reads at a past `seq` are built, they keep published `Arc<StoreInner>` versions, keyed by `last_seq`, for a retention window, instead of per-slot `born_seq` / `died_seq`. A search with `at_seq` runs against the retained version: answered within the window, `SnapshotTooOld` below it, as D-064 specified. Not built.
**Why:** D-103 made tombstones copy-on-write chunked bitsets and rejected per-row `died_seq`. A published version is already a consistent snapshot at its `seq`: Main, Delta parts, deletion bitsets, ids and the layered side structures (D-104). So it answers id lookups and filters at that `seq`, which D-064 left open, and it costs the head path nothing. Its cost is RAM: a retained version keeps the Delta chunks and bitset chunks that later writes copied, and across a fold or compaction it keeps the old Main alive. Not measured. On disk, `open_readonly_at` already replays a WAL prefix.
**Why tabled:** not needed yet (the user's call, 2026-12-18).
**Revive if:** a user needs consistent reads across writes within one multi-step retrieval, or cross-shard reads at one `seq` (D-027). First measure the RAM a retained version holds across a fold and a compaction.
**Refs:** D-064, D-103, D-104; `VerifiedStore::open_readonly_at`, `pin_version` (test hook).

## D-109 TABLED: No migration path for 0.3.0, although its format change meets D-084's revive condition (2026-12-18)
Amends D-084.
**Decision:** 0.3.0 ships without `migrate_dir`. D-084 stays tabled.
**Why:** The condition holds: 0.3.0 writes delta chunks (`delta_NNNNNN/`, `UFD1` state) and the manifest fields `main_gen` and `chunks`, with `format_version` still 1. No users have persisted stores to migrate (the user's call, 2026-12-18). Upgrades need no tool: 0.3.0 opens a store written by 0.2.6 (payload index, TTL, sparse rows, tombstones, WAL tail) with the same counts, hits and `state_hash`. Downgrades are not supported: 0.2.6 fails to open a store that 0.3.0 checkpointed into delta chunks (`Io` `NotFound` for `gen_<chunk id>`); it does not misread it.
**Revive if:** a known user has persisted stores and a release would not open them, or on-disk format stability is promised.
**Refs:** D-084, D-103; `Manifest::{main_gen, chunks}` (`rust/src/wal.rs`), `rust/src/store/chunks.rs`.

## D-110 IMPLEMENTED: The public Rust API is the crate-root re-export list; modules are private, internals behind `__internals` (2026-12-18)
**Decision:** Every module of `ultrafine-vec` is private; the public API is the `pub use` list in `rust/src/lib.rs`. The `__internals` feature compiles the internal modules as `pub` + `#[doc(hidden)]`. Only the crate's own dev-dependency (tests, benches, examples) and `terrarium/Cargo.toml` (bug specimens) enable it, and it is outside semver. Test-only items (non-tier and scalar SIMD entry points, `SimdTier::{scalar, try_new, supported}`, `lean_bridge`, `WalWriter::append`, `replay_wal`, `SparseIndex::search`, ...) are `#[cfg(feature = "__internals")]`, so they are not compiled into user builds. Without the feature, `deny(unnameable_types)` fails the build when a public signature names a type missing from the root list, and `xtask verify` lints the library without dev-dependency features.
**Why:** 16 `pub mod`s published every test and bench helper as API; with them public, moving any file would have been a semver break. Downstream crates needed 4 items that were not at the root (`widen_f32`, `quantize_weights`, `DEFAULT_WAL_MAX_BYTES`, `DEFAULT_WAL_MAX_OPS`), now re-exported. Prior art: serde `__private`, tokio `tokio_unstable`.
**Rejected:** `#[doc(hidden)]` on the items only: hidden from rustdoc and `cargo-semver-checks` but still callable, so it is a convention, not a boundary. A `--cfg ultrafine_internals` rustflag (tokio's approach): a dependent crate cannot set it, but every test command needs `RUSTFLAGS` and changing it discards the build cache.
**Revive if:** a downstream user needs an internal item (re-export it at the root as public API), or Cargo stabilizes non-public features.
**Refs:** commits 076a5aa (gate), 98e4c47 (terrarium), f9fcacd (module declarations written out so `cargo fmt` reaches them); `rust/src/lib.rs`; branch `refactor/layout`.

## D-111 IMPLEMENTED: Replace `UltrafineRAGStore`, `RetrievedDocument` and `UltrafineRetriever` with `store_from_texts` over `VerifiedStore` (2026-12-18)
Amends D-006.
**Decision:** The Python package drops `ultrafine_vec.rag` (`UltrafineRAGStore`, `RetrievedDocument`) and the LangChain `UltrafineRetriever` built on it. `ultrafine_vec.store_from_texts(texts, embed, ...)` embeds texts in chunks and upserts them into a `VerifiedStore` (payload = metadata plus the text). LangChain retrievers come from `UltrafineVectorStore.as_retriever()`, LangChain's own `VectorStoreRetriever`; `UltrafineVectorStore.client` exposes the backing `VerifiedStore` and so the `SearchCertificate`, as the LlamaIndex adapter's `client` does. The LangChain contract is `VectorStoreIntegrationTests` only; `RetrieversIntegrationTests` no longer runs.
**Why:** A second store beside `VerifiedStore`: texts and metadata in Python lists over a bare `VerifiedIndex`, no WAL, payload indexes or TTL, and a filter that called a Python predicate on every record per query. `store_from_texts` keeps its texts-plus-embedder convenience without a second store. Unpublished, no known users; the user's call, 2026-12-18.
**Rejected:** Re-implementing `UltrafineRAGStore` over `VerifiedStore`: a third store-shaped API with nothing the LangChain and LlamaIndex adapters lack. Killed: routing LangChain `retriever.batch` / `abatch` to one `search_batch`. Search alone is 1.8–3.1× faster batched (arxiv 50k×768, k=10, Q 4–200), but with an embedder that releases the GIL for 2 ms or 20 ms per query the batch runs at 0.80–1.16× of the stock retriever, and filtered batches regress: the stock path overlaps embedding with search, the prefetch serializes them.
**Revive if:** a user needs a retriever that returns the certificate with every LangChain call; for batching, LangChain gains a batched `embed_query`, or a workload batches precomputed query vectors through the retriever.
**Refs:** commits 12f175b (removal), 563911e (`store_from_texts`), 680f34f (batched retriever and `bench/kill_langchain_batch_*.py`, reverted in 30de411); `python/ultrafine_vec/texts.py`, `python/ultrafine_vec/integrations/langchain.py`.

## D-112 ACCEPTED: Single-query Pass 1 fans out by estimated single-thread time, not by candidate count (2026-12-19)
**Decision:** Replace the `m >= SCAN_PAR_MIN_DOCS` (8192) gate in `scan_chunk_size` with an estimate of Pass 1's single-thread time: contiguous runs at the dense per-doc cost, isolated candidates at the gather cost, from one allocation-free pass over the sorted candidate ids. The costs and the threshold (~40 µs x86, ~60 µs arm) are set per target from `fanout_sweep`. At or above the threshold, Pass 1 uses the whole budget; below it, Pass 1 runs inline. Batches (`scan_chunk_size_batch`) and finish (`FINISH_PAR_MIN_DOCS`) are unchanged.
**Why:** `fanout_sweep` on c4a-standard-8 (arm) and c4d-standard-8 (x86), arXiv 100k and 1M, 8 rotating allowed sets, 1,000 calls per cell. Single-thread cost per candidate: dense 21 / 15 ns (arm / x86), block 27–36 / 18 ns, random 235–440 / 230–320 ns. Fan-out breaks even at a 1T time of 50–75 µs on arm and 30–45 µs on x86 in every layout. That is m ≈ 1.5–2.5k for dense and block, and below 256 for random. Above break-even, 8T had the best p50 in every arm cell and in all but 3 x86 cells. The 8192 count keeps a 5% random filter (m = 4096–6144 of 100k) inline, though 8T is 3.5–3.9× faster on arm and 2.6–2.7× on x86.
**Rejected:** A lower count cutoff: no single m fits, since random gains from 512 but dense loses at 1024. Graduated widths (2T/4T): never best on idle arm, and x86 2T p99 is worse than 1T (SMT siblings). A masked dense scan of the generation for single queries: it beats the gather only from 25–33% selectivity (x86 1T: 12–15%), close to the batch path's 30% (`DENSE_BATCH_MIN_FRAC`).
**Kill test:** Both rules behind an `__internals` switch, on c4a-standard-8 and c4d-standard-8, arXiv 100k and 1M. (1) Idle: rerun `fanout_sweep` with the new rule; ids must be identical, and no cell may be more than 10% slower at p50 than the better of 1T and full width. (2) Load: open-loop single filtered queries from concurrent direct callers (random and block, m 512–16k) at 50/80/95% of capacity, with and without unfiltered Rig traffic (`bench_rig_concurrent --load`, extended with these callers). Kill if request p99 at 80% or 95% load is more than 10% worse than under the count rule on either VM in any mix; then test graduated widths under load before keeping any single-query change.
**Refs:** commits 5f8e1c3 ([`rust/examples/fanout_sweep.rs`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/rust/examples/fanout_sweep.rs), [`bench/cloud/run_fanout.sh`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/cloud/run_fanout.sh), `SCAN_PAR_MIN_DOCS_OVERRIDE`), 7209555 (`FANOUT_ONLY`); `rust/src/engine/scan.rs` (`scan_chunk_size`); results in `bench/cache/cloud/{arm-8-fanout,x86-c4d-fanout}/fanout/` (gitignored); D-049, D-072.

## D-113 KILLED: Single-query Pass 1 keeps the `m >= 8192` count gate, not an estimate of single-thread time (2026-12-19)
Closes D-112.
**Decision:** The cost-model gate is reverted, and the engine is back on `SCAN_PAR_MIN_DOCS`. Kill test 1 passed; kill test 2 failed on c4a-standard-8. x86 was not run because the arm result was conclusive (the user's call).
**Why:** c4a-standard-8, arXiv 100k (1M for random m = 512), 8 direct callers, open loop. Idle: the gate was within 1.01× of the better of inline and 8T in every sweep cell. Under load, each query that fans out pays the parallel overhead with no idle cores to gain from it. Filtered capacity under the gate was 51–80% of inline (block m = 4096: 26.8k vs 52.3k QPS; random m = 512: 20.5k vs 31.5k). At 80% load, filtered p99 was 156–1,680× the count rule in 5 of 6 filtered-only cells (random m = 2048: 285 vs 1.8 ms) and 2.7× in the sixth (random m = 6144). At 50% load it was already 1.05–12× worse in 5 of 6 (block m = 4096: 3.5 vs 0.29 ms).
**Rejected:** Graduated widths, D-112's fallback: by the same arithmetic, 2T at ~1.5× (75% efficiency) saturates below 80% load, and D-112 required that test only before keeping a single-query change. Not run.
**Revive if:** never as a gate that fans out regardless of load. A single-query fan-out must cost nothing when the pool is busy (D-114).
**Refs:** commit 44631d8 (cost model, `fanout_load`, `bench/cloud/run_d112.sh`), revert 50741c6; results in `bench/cache/cloud/arm-8-d112/d112/` (gitignored).

## D-114 PROPOSED: Caller-runs morsel scan for single-query Pass 1 (2026-12-19)
**Decision:** A single query scans Pass 1 on its calling thread in morsels: tile-aligned ranges of contiguous candidates worth ~10–20 µs each, claimed by `fetch_add` on a shared counter. It also posts up to `n - 1` helper jobs to the pool. Helpers claim morsels from the same counter and share the per-query pruning cutoff (D-075). A helper that starts after the morsels run out exits without touching the index, and the caller waits only for helpers holding a morsel. Results do not depend on who scans which morsel (ties break by slot). Pool jobs are `'static`, so the shared state is an `Arc` control block with an active count and a closed flag (SeqCst), plus one `unsafe` lifetime erasure with its ordering argument written next to it.
**Why:** D-113: when the pool is idle, fan-out gains 1.5–3.9× on arm (random m = 512–6144), but splitting up front costs 20–50% of capacity under load. With caller-runs, the width follows idle threads. When the pool is busy, helpers start late, and the query runs on its caller at single-thread efficiency. With the global budget, a direct caller also stops sleeping while the pool works. The count rule has its own tail: at 95% mixed load, unfiltered waves of 8 reached p99 35–402 ms on arm, against 7–9 ms at 80%, with 8 inline callers and the waves' fan-out sharing 8 cores. Prior art: morsel-driven parallelism (Leis et al., SIGMOD 2014; DuckDB, Umbra); Java's `CallerRunsPolicy`.
**Kill test:** First a local M5 check that the 80% collapse is gone. Then c4a-standard-8, then c4d-standard-8, arXiv 100k and 1M (`bench/cloud/run_fanout.sh`, `LOAD=1`). Idle `fanout_sweep`: within 1.10× of the better of inline and forced whole-pool p50 in every cell. `fanout_load` at 80% and 95% load: filtered and unfiltered p99 at most 1.10× the count rule in every mix. Kill if either fails.
**Open:** morsel size; the cost of no-op helpers under load (up to `n - 1` per query); helper wake-up latency at idle; whether batches should use the same scheme.
**Refs:** [`rust/examples/fanout_sweep.rs`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/rust/examples/fanout_sweep.rs), `rust/examples/fanout_load.rs`, [`bench/cloud/run_fanout.sh`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/cloud/run_fanout.sh); D-049, D-075, D-113.

## D-115 KILLED: Single-query Pass 1 keeps the fixed `m >= 8192` gate; no load-aware or caller-runs fan-out (2026-12-19)
Closes D-114.
**Decision:** D-114's morsel scan is not built, and single-query Pass 1 stays on `SCAN_PAR_MIN_DOCS = 8192`. A fixed size gate is the user's call; prior art does the same. DuckDB parallelises a scan by row group (122,880 rows), so k threads need k × 122,880 rows. PostgreSQL plans a parallel scan only above `min_parallel_table_scan_size` (8 MB).
**Why:** D-114 assumed fan-out could cost nothing on a busy machine. Two cheaper gates tested that assumption, and both failed:
- **Occupancy gate** (fan out onto cores no other request claims), M5, 4 callers, arXiv 100k, random m = 512: capacity fell from 44.3k to 30.9k QPS with only 17% of queries fanning out. At 80% load the queue never drained (p99 0.74–1 s against 0.15–36 ms).
- **Solo gate** (fan out only when no other request is running), c4a-standard-8, 8 callers, arXiv 100k and 1M. Filtered only, at 50% load, p50 equals the count rule in every cell, because a query is alone about 2% of the time; p99 is 1.0–1.4× worse. Mixed at 50% load, unfiltered p50 and p99 are 1.9–2.7× worse in all 10 cells (1M block m = 4096: p99 20.1 against 54.7 ms). The cause is not identified. Batches did hold a claim, and the gate did not change batch width.
D-114's helpers wake the same pool workers, so a morsel scan would pay the same costs.
**Rejected:** the occupancy gate and the solo gate (above).
**Revive if:** a target serves single queries with idle cores most of the time (load below about 30%) and needs lower latency there, or a pool can run a query without waking sleeping workers.
**Refs:** 4513c35 (both gates), revert 83b0e42; `rust/examples/fanout_load.rs`, [`bench/cloud/run_fanout.sh`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/cloud/run_fanout.sh) (`LOAD_GATES`); results in `bench/cache/cloud/arm-8-solo/fanout/load.md` and `bench/cache/mac-4/occ/` (gitignored); D-113.

## D-116 IMPLEMENTED: Opt-in store reorder by one indexed payload field (`cluster_by`) (2026-12-19)
Closes D-086.
**Decision:** `VerifiedStore::cluster_by(Some(field))` (Python `cluster_by` / `cluster_key`) persists one cluster key in `manifest.json` and compacts; every later compaction, explicit or automatic, stably sorts live slots by that field's key in its payload index (unkeyed slots last). `None` clears it. The field must have a payload index. One key per store, chosen by the user; never automatic.
**Why:** The user picks the store's single most important filter (a tenant) and gets contiguous rows for it, without a store per tenant. On `arXiv 1M × 768` (4 P cores, 1T, 2000 Zipf(1) tenants) tenant-filter p99: `0.045 → 0.013 ms` (256 rows), `0.454 → 0.077` (4k), `4.08 → 0.256` (17k), `10.9 → 1.01` (62k); unfiltered `0.99×`; a 64Ki unclustered tail costs `1.2–1.6×`; `cluster_by` `1.04 s` vs `1.11 s` plain compaction. Answers, scores, certificates and `state_hash` are unchanged (ties by id, D-024). Five scheduling attempts to cut filtered p99 at fixed layout were killed (D-113, D-115 and earlier); layout was the remaining lever.
**Rejected:** The proposal's SlotId/ScanPos split (a second slot space through every index for the same scan locality a full reorder gives); `StoreManager` per tenant (cross-tenant and time-sliced filters become fan-out over many stores, and filters change over time); automatic or heuristic clustering (silently trades away insertion-time locality).
**Revive if:** A second filter must be contiguous in the same store (compound or space-filling key), or the unclustered tail between compactions dominates p99.
**Refs:** 76bff01; `rust/src/store/lifecycle.rs` (`cluster_by`), `rust/src/store/inner.rs` (`compact_build`), `rust/tests/component_store_cluster.rs`, `rust/examples/cluster_bench.rs`.

## D-117 IMPLEMENTED: Integer, float and datetime payload indexes are sorted `(key, slot)` arrays with a write overlay (2026-12-19)
**Decision:** Ordered payload indexes (integer, float, datetime) store a base of parallel `Arc<[K]>` / `Arc<[u32]>` arrays sorted by `(key, slot)`, a `removed` bitmap and a `BTreeMap<K, RoaringBitmap>` overlay of writes since the base was built; the base is rebuilt by a linear merge on remap and once pending writes exceed `max(base / 8, 4096)`. A range is two binary searches plus one bitmap built from the shorter of the slice and its complement (sort-and-load when small, `n / 8`-byte buffer and `from_lsb0_bytes` when large). Range leaves on one ordered field inside an `and` merge into one two-sided range. Bool keeps a `BTreeMap`.
**Why:** At 1M unique integer keys a range filter cost more than an unfiltered 1M scan: one heap bitmap per key, and `gte a AND lt b` built two half-infinite sets. Kill test (`t >= n/2`, 500k matches): `BTreeMap` walk `2.5–4.5 ms` however the result is built; sorted arrays `0.17–0.79 ms`. In the store, filter-only p50: `[a, a+256)` `3.6 → 0.003 ms`, 62k range `12.9 → 0.10`, `t >= n/2` `8.9 → 0.77`; index memory about −30%; bulk upsert `+14%`, compaction `0.26 → 0.19 s`; one ~13 ms write per ~64k single-row updates (rebuild under the writer lock).
**Rejected:** Bit-sliced / range-encoded bitmaps (O'Neil & Quass; more write work, no gain over flat arrays at ≤1M rows); 256-bucket bitmaps plus edge slices (`0.37–0.80 ms`, slower than the dense build); plain sorted arrays without an overlay (O(n) memmove per in-place Main write).
**Revive if:** The rebuild write shows in open-loop request p99 (move it to `fold_deltas`, off the writer lock), or a compound `tenant AND range` filter needs a forward column to avoid building the range set.
**Refs:** 76bff01; `rust/src/filter/index/ordered.rs` (`SortedKeys`), `rust/src/filter/index/field.rs` (`and_plans`), `rust/src/filter/index/tests.rs` (`sorted_keys_match_brute_force`, `and_merges_same_field_ranges`).

## D-118 KILLED: Single-query Pass 1 has no in-flight solo gate counted in tiles (2026-12-19)
Amends D-115.
**Decision:** The `__internals` solo gate is not shipped. Under it, a single query touching fewer than 512 distinct 16-doc tiles scans inline, one touching 8,192 or more fans out, and one in between fans out only when no other Pass-1 scan is in flight.
**Why:** The kill criterion was no band more than 1.10x worse than the release rule (dbaff6c). On c4d-standard-8 (4 cores, arXiv 1M, `fanout_load`) the gate fixes the clustered 65,536-row collapse under mixed load: filtered p50 at 80 / 95% is 8.3 / 7.2 ms against 413 / 689 ms. Unfiltered p99 at 95% rises to 229 against 144 ms (1.59x), and to 1.25x on block 16,384. On the M5 (4 P cores, arXiv 1M), block 131,072 still collapses at 80-95% mixed (p50 152 / 462 ms). Scattered 8,192 loses 8% capacity and collapses at 95% filtered only (p50 74 against 9 ms). Mixed p99 is 2.1-4.4x worse at 10-50%, because a fanned-out query waits behind a wave that starts after the check.
**Revive if:** unfiltered waves no longer share a pool with single filtered queries, so a fan-out decided at query start cannot queue behind a wave.
**Refs:** f588202 (`SCAN_SOLO_TILES` in `rust/src/engine/scan.rs`, `fanout_load --min-docs soloLO-HI`), a360eaa; runs `bench/runs/2026-12-19T1414Z-x86-c4d-f89ab2b888`, `bench/runs/2026-12-19T1733Z-x86-c4d-d7a1d6e7a4` (local, not committed); D-113.

## D-119 KILLED: Single-query Pass 1 posts no pool helpers (caller-runs, morsel scan, token-bound morsels) (2026-12-19)
Amends D-115.
**Decision:** D-114's caller-runs morsel scan stays unbuilt, and so does the morsel variant that bounds helpers by store-wide core tokens. A single query never posts helper jobs to the pool.
**Why:** The scan was not built: empty helpers alone failed the kill test, and real helpers add scan work on top of that posting cost. The test ran on c4d-standard-8 (4 cores, arXiv 1M, `fanout_load`).
- H = 3 empty pool jobs per filtered request, filtered only at 80-95% load: p50 1.08-1.37x worse, p99 1.14-3.81x. Wake-up took 70-850 us, because with 4 callers and 4 pool threads on 4 CPUs a woken helper preempts a caller.
- Helpers posted only onto cores no request occupies, filtered p50: block 16,384 at 80 / 95% 1.15 / 1.11x; block 65,536 at 95% 1.36x (p99 1.66x); block 131,072 at 95% 3.26x; block 65,536 mixed at 95% 1.11x. Helpers started 160-440 us after posting, against 0.7-4 ms scans.
**Rejected:** helper count bounded by free cores (the second test above).
**Revive if:** a helper starts within a small fraction of a 0.7 ms scan under 80-95% load, e.g. a pool that hands work to a spinning worker without waking a sleeping one (D-115's condition).
**Refs:** 2e09677 (`+idleH`), `+noopH` in `rust/examples/fanout_load.rs`; runs `bench/runs/2026-12-19T1653Z-x86-c4d-d16ae4e988`, `bench/runs/2026-12-19T1800Z-x86-c4d-e1407bb5f7` (local, not committed); D-114.

## D-120 IMPLEMENTED: An `and` filter checks a much larger later term per candidate instead of building its set (2026-12-19)
Amends D-117.
**Decision:** The terms of an `and` are sorted by estimated size. A term estimated at 16x the running set or more is checked per candidate instead of being materialized and intersected. Ordered fields check through a slot-to-base-position column (`u32` per slot, kept only when `4 * entries >= universe`) and a slot-to-key map for the write overlay. This is D-117's revive condition: `tenant AND range` needed a forward column.
**Why:** `tenants` suite, one caller, Q = 1, against a4bd5d5, p50 new / old for `tenant AND cat < 10`. c4d-standard-8 (4 threads): 256-row tenants 0.33-0.38, 1,024-row 0.43-0.51, clustered 4,096-row 0.68, tenants of 16k rows and up within 4%. c4a-standard-8 (8 threads): 0.31-0.38, 0.43-0.58, 0.65, and 0.96-1.13. `cat < 10` alone is within 4% on c4d. 0 contract misses (exact relative to INT16 brute force).
**Rejected:** building every term and intersecting (the prior path). On the M5, `tenant AND t >= n/2` on a 256-row tenant evaluates in 0.003 ms with the check, against 0.79 ms building the set.
**Costs:** The column takes 4 bytes per slot per dense ordered field, by construction. Not measured: upsert, open and compaction cost, and a same-VM A/B (both comparisons span dbaff6c). The 16x ratio has not been swept.
**Revive if:** the column's memory or build cost shows in upsert, open or compaction benchmarks, or a ratio sweep moves the threshold.
**Refs:** e760c8d; `rust/src/filter/index/eval.rs`, `rust/src/filter/index/field.rs`, `rust/src/filter/index/ordered.rs` (`pos`, `recent_key`), differential test in `rust/src/filter/index/tests.rs`; runs `bench/runs/2026-12-19T0623Z-x86-c4d-a4bd5d5929`, `bench/runs/2026-12-19T1412Z-arm64-c4a-f89ab2b888` (local, not committed); D-117.

## D-121 TABLED: Single filtered queries keep the release fan-out rule in the engine and Python; Rig keeps one thread while an unfiltered batch scans (2026-12-19)
**Decision:** Engine and Python keep dbaff6c's gate (it counts 16-doc tiles, amending D-115; one worker assumed, a multi-worker Python caller passes `threads=1`) and the Rig adapter keeps `INLINE` while its batcher scans. Known trade-off: never fanning out costs 1.5x (c4d 4T) / 4-4.8x (c4a 8T) idle p50 on clustered 65k-131k tenants, while the Rig rule leaves filtered p99 up to 1.76x `inline` at 50-95% mixed load on c4d (6 cells, not rerun). **Revive if:** that tail reproduces on a rerun (then test counting queued unfiltered calls as in flight), or multi-worker Python needs the rule in the engine. **Refs:** dbaff6c, `crates/rig-ultrafine/src/lib.rs`, runs `bench/runs/2026-12-19T1917Z-x86-c4d-a360eaad13`, `bench/runs/2026-12-19T1915Z-arm64-c4a-a360eaad13` (local, not committed); D-118, D-119.

## D-122 IMPLEMENTED: Single-query Pass 1 keeps 0.3.1's `m >= 8192` candidate count; the tile-work count is reverted (2026-12-19)
Amends D-121.
**Decision:** The engine and Python keep the rule released in 0.3.1: Pass 1 of a single query fans out from 8,192 candidates. dbaff6c's count of 16-doc tile work (a clustered run of `m` ids counting about `m / 8`) is reverted before any release. The Rig adapter keeps its own rule (D-121).
**Why:** Python assumes one worker (the user's call). For one caller the tile count is slower: `tenants` suite, Q = 1, clustered tenants of ~16k / ~65k rows 1.55x / 2.11x on c4d (4T) and 2.80x / 4.55x on c4a (8T). Its gain was for concurrent callers only: arm c4a 80% mixed load, block 16,384 filtered p50 1,262 -> 1.8 ms.
**Revive if:** D-121's condition (multi-worker Python needs a load-aware rule in the engine).
**Refs:** 6c884d7 (revert), dbaff6c; `rust/src/engine/scan.rs` (`scan_chunk_size`, `__internals` `SCAN_FILTERED_INLINE`); D-115, D-121.

## D-123 IMPLEMENTED: Record ids are 16 bytes, a `u64` or a UUID; no string ids in the store (2026-12-22)
**Decision:** The store, WAL, segment files and `state_hash` use one `Copy` type, `RecordId` (`u128`). A value below 2^64 is a number, any other a UUID, without a tag. Strings map only through an explicit `RecordId::from_name` (UUIDv5). `doc_id` stays a string. The LangChain, LlamaIndex and mem0 adapters map string ids and return them as given.
**Why:** One id type needs no generics or id kinds in the API or the format. 1M UUID ids, dim 32, Apple M5 (smoke only), against 89e84ab: memory after load 356 -> 247 MB, load 45.5 -> 33.4 ms, bulk upsert 0.34 -> 0.26 s.
**Rejected:** `VerifiedStore<Id>` (an id parameter on hits, records and options; default type parameters do not infer in expressions); a per-store id kind (branches in the format); hashing strings implicitly (hides the mapping from the caller).
**Costs:** `get` from Python 0.46 -> 0.79 us, from building a `uuid.UUID`; 0.20 us with integer ids. The nil UUID equals 0. `from_name` is not collision-proof for names an attacker chooses.
**Revive if:** users need arbitrary string ids back from the core store, not only from the adapters.
**Refs:** a32d584; `rust/src/record_id.rs`, `python/src/ids.rs`.

## D-124 IMPLEMENTED: Emitted scores are rounded toward the side that passes their own threshold; an L2 raw threshold is `distance <= t` (2026-12-22)
Amends D-022.
**Decision:** Thresholds stay exact integer predicates. `score` and `raw_score` are the last `f64` that passes them: Cosine, Dot, the L2 `score` and the hybrid `dense_score` round down, the L2 distance rounds up. So a hit is kept exactly when its emitted value compares with `t`. With `threshold_on_raw`, an L2 store keeps `raw_score <= t`; `t < 0` keeps nothing. The hybrid `score` (no threshold) stays the plain `f64` conversion of its key. `VerifiedIndex` `f32` scores, which MMR ranks by, are unchanged.
**Why:** Scores took one (Cosine) to five (L2 `score`) nearest roundings, so 46% of hits failed a threshold equal to their own score (2,740 of 6,000 checks, 200 records, dim 8); with directed rounding none do. The L2 raw threshold kept `raw_score >= t`, the far records, and the fetch loop's stop rule assumes that lower-ranked hits fail once one fails: `t = 30` on distances 1 to 40 gave 11 hits for `k = 40` and none for `k = 2`. LangChain's FAISS store also uses `<=` for L2.
**Rejected:** comparing thresholds in `f64` (gives up the exact predicate); documenting the mismatch with a `nextafter` workaround (every caller has to know it); a fixed correction of one or two steps (the L2 `score` was up to three off).
**Costs:** About 15 to 30 ns per returned hit. Python, 20k x 384, 1 thread, Apple M5 (smoke only): `k = 10` within 1%, `k = 100` over a 400-record filter up to 5% (L2, 62.7 -> 65.8 us). The L2 `score` no longer equals `1 / (1 + raw_score)` to the last bit.
**Revive if:** never for the exact predicate (D-022); the rounding, if scores are ever emitted in a type other than `f64`.
**Refs:** 9649959 (L2 threshold); `rust/src/store/search.rs` (`ExactScore::emitted`), `rust/src/threshold.rs`, golden transcripts in `rust/tests/component_cross_arch.rs`; D-022, D-068.

## D-125 IMPLEMENTED: A Rig insert replaces the whole document, as one write (2026-12-22)
Amends D-006.
**Decision:** `rig-ultrafine` `insert_documents` stores a document as one record per embedding, sharing its `doc_id`, and replaces every stored record of that `doc_id` in one write (`VerifiedStore::replace_documents`, `doc(hidden)`): on an error or a crash the old version stays whole. A document must serialize to a JSON object. Its `id` is a string or an integer, kept as a string `doc_id` (`7` and `"7"` are one document); a missing or null `id` gets a random UUID; any other `id` is an error. Of several documents with one id in a call, the last is stored. `doc_id` is not unique in the core store, and `upsert` replaces by record id only.
**Why:** Rig hands over whole documents and no record ids, so after a plain `upsert` the leftover embeddings of a longer old version would stay searchable. Replacement dates from 4df5eb4 (reason not recorded), but as a delete followed by an upsert, which lost the document when the upsert was refused. Rig's trait does not define re-insertion: its in-memory store replaces, its Qdrant and LanceDB stores add copies.
**Rejected:** `upsert` replacing by `doc_id` (updating one chunk would delete the others); a unique `doc_id` (breaks chunked documents in Rig and LlamaIndex); a `number | string` `doc_id` (Rig and LlamaIndex ids are strings, and the payload already returns the number as given); random ids for values such as `7.5` (each insert adds a copy).
**Revive if:** Rig's trait defines re-insertion or gains an update method; for a public `replace_documents`, a user of the core store or Python replaces chunked documents.
**Refs:** c4fc904, 47e7a32, a74392b, 3bc4bda; `crates/rig-ultrafine/src/lib.rs`, `rust/src/store/write.rs`; D-096, D-123.

## D-126 IMPLEMENTED: `replace_documents` is public in Rust and Python (2026-12-22)
Amends D-125.
**Decision:** `VerifiedStore::replace_documents` upserts records and deletes every other record of the named documents, as one write: on an error or a crash the old version stays whole. A record whose `doc_id` is not one of the named documents, or is missing, is an error. Rust takes the document names apart from the records, so a document named without records is deleted. Python takes `doc_ids` as a required column, one per vector; deleting a document there is `delete_by_doc_id`. `upsert` still replaces by record id only.
**Why:** The user's call; D-125's condition (a core or Python user who replaces chunked documents) had not been observed. A caller who stores a document as several records otherwise needs a delete and an upsert, and a refused upsert or a crash in between loses the document (the bug fixed in the Rig adapter, 47e7a32).
**Rejected:** keeping it `doc(hidden)` for the Rig adapter only (D-125); accepting records of other documents (a mistyped `doc_id` would add records and still delete the old version).
**Refs:** 7b20a7c; `rust/src/store/write.rs`, `python/src/store.rs`, `rust/tests/component_wal.rs` (`replace_documents_is_atomic_across_a_crash`); D-125.

## D-127 IMPLEMENTED: One strict, typed API: keyword-only options, no config object, four type checkers (2026-12-22)
**Decision:** Python: the subject of a call is positional-only, every option is keyword-only, choices are `Literal` strings, filters are `TypedDict`s, and a filter key its `op` does not define is an error. Rust: `VerifiedStore::options()` is the only store builder and `StoreConfig` is private. mypy, basedpyright, ty and Pyrefly must accept every line of `python/typing_tests/accepted.py` and refuse every statement of `rejected.py`.
**Why:** Positional flags and ignored keys hide mistakes: a mistyped filter key matched too much. Users choose their own checker ("respect our clients", the user's call), and checkers differ: ty alone lost the result types of `upsert`, `get_many` and `search_batch`, which the mypy and basedpyright gates did not show. The four take about 1 s together.
**Rejected:** a Python `StoreConfig` (typed keywords are already checked in full); enums for choices (strings are checked equally and are shorter to call); overloads for options that depend on each other, such as `max_results` with `with_ties` (many signatures; the call already raises); one or two checkers only.
**Revive if:** a checker's releases break the gate without a fault in our types.
**Refs:** 36ca26d, a32d584, 13148cd, 064349f, 4baa1dd; `python/ultrafine_vec/_native.pyi`, `python/tests/test_typing_packaging.py`, `rust/src/store/options.rs`.

## D-128 IMPLEMENTED: Safe data defaults: writes are logged, payloads are JSON objects (2026-12-22)
Amends D-026.
**Decision:** A writable store in a directory logs every write to the WAL unless the caller asks for `durability="manual"` (Rust `Durability::Manual`), and D-026's `EveryOp` sync applies by default. A payload is a JSON object; every write refuses anything else.
**Why:** `load()` and the Python constructor defaulted to `auto_persist=false`, so writes after the last checkpoint were lost on close or crash without an error. Filters and `patch_payload` address the keys of an object, and Python types payloads as `dict[str, JsonValue]`.
**Rejected:** the `auto_persist` flag (a bare bool whose unsafe value was the default); wrapping other payloads under a reserved key (built for Rig in 13148cd, removed in c4fc904: it hides the stored shape).
**Costs:** Each write call waits for a sync by default. Bulk writers use `durability="manual"` with `checkpoint()`, or a batched `fsync_policy`.
**Refs:** 8af9c5b, 13148cd, c4fc904; `rust/src/store/options.rs`; D-026, D-125.

## D-129 IMPLEMENTED: From 0.4.0, a public item is deprecated for one minor release before it is removed (2026-12-22)
**Decision:** A public Rust or Python item is removed or changed incompatibly only after one minor release in which it is deprecated (`#[deprecated]`, `DeprecationWarning`) with its replacement named there and in the CHANGELOG. `cargo xtask verify --full` runs `cargo-semver-checks` on both crates against their newest crates.io release. `__internals` and `#[doc(hidden)]` items are not covered. 0.4.0 itself breaks without deprecations.
**Why:** One breaking release collects the API changes, so that later upgrades come with a warning first.
**Open:** no tool compares the Python API with the last release; the rule covers APIs, not on-disk formats.
**Refs:** ceecf9a; `CONTRIBUTING.md`, `xtask/src/main.rs`; D-110.

## D-130 IMPLEMENTED: `store.view()` for reads that must agree, and `with_payload` on every search (2026-12-22)
Supersedes D-108.
**Decision:** `VerifiedStore::view()` returns a `StoreView`: one published version with the TTL clock fixed, offering every read of the store. The caller holds the version and releases it; the store keeps no old versions and no search takes `at_seq`. Every search takes `with_payload` (default true); false returns the same hits without reading payloads, and a hit's `payload` is optional in the types.
**Why:** D-108's condition holds: a dense search, a sparse search and `get_many` around a write could read different versions. Measured at 200k x 384 (M-series Mac, smoke): keeping even the last version for every write raises single-row write p50 from 1.5 to 4.5 µs and p99 from about 3 to 21 µs. A held version costs about 1 MB after 1,000 writes, but after a compaction it keeps the old index: about 550 MB in memory, 305 MB with mmap. So only callers who need a version pay for one. `with_payload` is a standard option of vector databases (the user's call) and lets an over-fetch read only the winners' payloads.
**Rejected:** D-108's automatic retention window (the costs above, paid by every store); a `search_rrf` call (covers only RRF, not `search` plus `get_many`); choosing payload fields (one JSON blob per record, so the read and parse remain); separate hit types or overloads for `with_payload=False` (D-127).
**Costs:** typed callers must handle `payload` being `None`. The Python bindings use pyo3's `multiple-pymethods`, which adds the `inventory` crate, so that the store and the view share one set of read methods.
**Revive if:** a caller needs a past `seq` it did not hold a view of (`open_readonly_at` replays a WAL prefix on disk).
**Refs:** `rust/src/store/view.rs`, `python/src/reads.rs`, `rust/tests/component_store_view.rs`; b095aa9 (index build fix found on the way); D-103, D-108, D-127.

## D-131 IMPLEMENTED: `ultrafine-migrate` converts stores of the previous on-disk format (2026-12-22)
Closes D-084. Supersedes D-109.
**Decision:** A release that changes the store format ships a tool that converts stores of the previous format into a new directory. `ultrafine-migrate` (crate and Python wheel, outside the workspace) reads 0.2.x and 0.3.x stores with the published 0.3.2 and writes with the current crate, both through public API. The new store appears only after every record was compared with the source; the source is never modified. The engine keeps no old readers.
**Why:** People who stored data with a release are to be taken seriously (the user's call). D-109's reason, that no users have stores to migrate, was an excuse and should not have been a decision.
**Rejected:** a `migrate_dir` in `ultrafine-vec` (the crate would depend on its own old release, and `cargo -p ultrafine-vec` becomes ambiguous); `state_hash` parity as the check (D-084; the hash covers the ids, which changed from strings to 16 bytes); numbering string ids 0, 1, 2 (the adapters could not find their records).
**Costs:** The new store is built in memory: 300k x 768 (854 MB on disk) peaks at 2.4 GB. Stores more than one format behind go through each tool in turn.
**Refs:** 23aec73; `crates/ultrafine-migrate`, `cargo xtask verify-migrate`.

## D-132 IMPLEMENTED: `index.ufv` ends in a CRC32, checked once per load (2026-12-22)
Amends D-131.
**Decision:** The `UFV3` file is version 4: a CRC32 of everything before it is the last field. `VerifiedIndex::load` checks it and the range of every error bound. A store checks the same file against `checksums.bin` instead, so no load hashes it twice. Files of other versions are refused, and a saved `VerifiedIndex` is rebuilt from its vectors. `exact_i16.bin` has no checksum outside a store.
**Why:** The error bounds decide what is pruned. With the bounds of a saved index zeroed, it loaded and gave wrong top-10 results for 6 of 50 queries. The store format changes in the same release, so users rebuild once.
**Rejected:** deferring it to a later format change (the user's call: one break); checking the trailer in stores too (a second pass over the same bytes); requiring unit-norm rows on load (`from_i16_in_memory` accepts other rows; the store checks its own); a reader for version 3 (D-131: the engine keeps no old readers).
**Costs:** A CRC finds damage, not an edit that recomputes it. Files from others must be trusted. `ultrafine-migrate` does not convert standalone index directories.
**Refs:** `rust/src/engine/ufv.rs`, `rust/tests/component_persistence.rs`, `rust/tests/component_store_checksums.rs`.

## D-133 IMPLEMENTED: Every WAL frame records what was synced before it; damage to synced frames is refused (2026-12-22)
Amends D-012, D-103 (WAL recovery rule).
**Decision:** WAL version 3 adds `durable_seq` to every frame: the highest seq a completed sync covered when the frame was written. The log still ends at the first incomplete, impossible or CRC-failing frame. The bytes after it are then searched for an intact frame whose `durable_seq` reaches the bad one. If there is one, synced writes were damaged: a writable or read-only open fails with `CorruptWal` before any file is changed, and `verify` reports the log as corrupt. If there is none, it is a torn tail as before. Recovery is `open_readonly_at(dir, n)` plus `backup(new_dir)`, where the error names `n`, the end of the last complete call.
**Why:** D-103's rule dropped synced writes without an error. Flipping one byte in the middle of a log of 100 records kept 49 and cut the file from 6416 to 3152 bytes on open.
**Rejected:** refusing whenever any intact frame follows a bad one, without a format change: a power loss can keep later frames and lose earlier ones of the same unsynced write, under `EveryOp` too (a call of several records is one write), so ordinary crashes would be refused. Deciding by `FsyncPolicy`: the policy of the writer is not on disk. A lossy open mode or an in-place repair function: `backup` recovers without touching the original.
**Costs:** 8 bytes per frame. Damage to the last synced frames is not detected when nothing was written after their sync. With `set_fsync_enabled(false)` nothing counts as synced.
**Refs:** `rust/src/disk/wal/{frame,replay}.rs`, `rust/tests/component_wal_damage.rs`; D-026.

## D-134 IMPLEMENTED: A store is poisoned only when memory and disk may differ; failed maintenance before its commit is retried (2026-12-22)
Amends D-101, D-103.
**Decision:** Compactions, logged checkpoints and disk folds write their files, WAL and manifest unnamed (`Staging`), sync the store directory, then commit by renaming the manifest. A failure before the rename removes the new files and leaves the store usable. These poison: a failed WAL write or sync, a failure or panic while a write is applied, any error from the rename on, and a failed checkpoint of changes no WAL frame records (payload indexes, first metadata, a store without a WAL yet). A write whose automatic compaction, checkpoint or fold fails before its commit returns `Ok`; `StoreStats::maintenance_error` keeps the error until that kind of task, or a compaction, succeeds. The next automatic try comes after 64 more operations, doubling to 4,096, or after `wal_max_bytes` more WAL bytes. Explicit `compact()` and `checkpoint()` return the error.
**Why:** A compaction that failed while writing files nobody had read yet blocked `get`. The triggering write was already durable, so a caller who retried its error with generated ids stored duplicates. The sync before the rename keeps a crash from persisting a manifest without the entries it names.
**Rejected:** treating a failed rename as harmless (whether it reached the disk is unknown); retrying on every write (on a full disk each delete would pay for a failed rebuild); compaction alone (checkpoints and folds run more often).
**Costs:** One more directory sync per checkpoint, compaction and fold. On a completely full disk the next WAL append fails and poisons as before. While folds fail, the chunks grow past `DELTA_CAP` and each checkpoint may rewrite more of them. A payload of 4 GiB or more in a `Durability::Manual` store is refused at the checkpoint, not at the write, because only logged writes serialize it.
**Refs:** `rust/src/disk/manifest.rs` (`Staging`), `rust/src/store/{maintenance,lifecycle,version}.rs`, `rust/tests/component_store_maintenance.rs`; D-026, D-133.

## D-135 TABLED: Named dense vectors per record (2026-12-22)
Closes D-055.
**Decision:** A record keeps one dense vector. Two stores sharing `doc_id`, fused with `rrf_fuse`, cover several vectors per document.
**Why:** No user has asked for it, and it reaches into the WAL record format, RAM accounting, hybrid search and Rig's batching.
**Revive if:** a user asks for it and two stores do not serve their case.
**Refs:** D-055.

## D-136 IMPLEMENTED: Invalid API calls fail in the types first, then loudly; Python takes exact names only (2026-12-22)
Amends D-127, D-128.
**Decision:** Rust: a payload is a `Payload` (a JSON object by type, with a `payload!` macro); filter operands are `FilterValue`, which keeps a non-finite float so that the read can refuse it; options take a `TiePolicy`; `search_mmr` has `MmrSearchOptions`; `update` is split into `update`, `update_vector` and `update_payload`; `ThreadPool` hides rayon. Python: option names match exactly (Rust `FromStr` stays lenient), a `bool` is not a number, bytes are not JSON, vectors are float32 or float64, and file options without `path` are errors. `JsonInput` types filter values only; payload arguments stay `Mapping[str, object]`.
**Why:** The user's call after an API review. Each case was accepted and did something else: a NaN filter matched null fields, `b"ab"` was stored as `[97, 98]`, and fsync settings were ignored without a directory.
**Rejected:** `JsonInput` for payloads: mypy infers `dict[str, object]` for `{"tenant": "a", "n": 1}` held in a variable and refuses it, while basedpyright, ty and Pyrefly accept it, and all four refuse a `TypedDict`; `serde_json::Map` as the payload type (no `json!`-like literal, and `serde_json` types in every signature); a second name for `fsync_batch_size`.
**Costs:** A `datetime` or a set in a payload is found when the call runs, not by the type checker. All checkers accept `bytes` as a `JsonInput`, because it is a sequence of `int`.
**Revive if:** mypy infers a union for mixed dict literals (`JsonInput` for payloads).
**Refs:** `rust/src/record_payload.rs`, `rust/src/filter/value.rs`, `python/src/convert.rs`, `python/typing_tests`; D-127, D-128.

## D-137 IMPLEMENTED: CI jobs run in parallel, integration tests link as one binary per package, aarch64 links with lld (2026-12-22)
Amends D-029.
**Decision:** The wheel, sdist, migrate and microbenchmark jobs start with `verify` instead of after or inside it; publishing still needs all of them. `rust/tests` and `crates/rig-ultrafine/tests` are each one `[[test]]` target, `it`, with a module per file. A file is its own target only if it changes the process or needs an outside tool (`batch_kernel`: global allocator; `differential_lean`: the Lean guard). The aarch64 `verify` job links with the lld in the Rust toolchain. The dev profile keeps line tables only. Coverage badges are static; the 99% gates are unchanged. CI minutes no longer limit pushes: the repository is public.
**Why:** CI took 8m04s, a chain of 302 s verify, 115 s wheel build and 35 s wheel tests in which the wheels used nothing from `verify`. Every edit relinked 47 test binaries. After an edit in `store`, rebuilding the tests fell from 8–9 s to 3 s (M5). The coverage test build on arm64 Linux (VM, 4 cores) took 31 s with 47 binaries and GNU ld, 16 s with lld, and 8–9 s with lld and merged tests.
**Rejected:** `opt-level = 1` for tests: they ran in 14 s instead of 35 s, but compiled in 55–61 s instead of 15 s, and line coverage fell to 97.92%. mold, for now: it is a separate install, lld ships with the toolchain, and the comparison is unsettled (47 binaries, noisy VM: 19–34 s against 15–16 s for lld with full debug info, 13 s against 17–27 s with line tables; not measured with merged tests). `tests/main.rs` as the entry file: proptest would look for its regression files in another directory. Splitting `ultrafine-vec` into packages, for now: each one must be published to crates.io, and small functions may stop inlining across them.
**Costs:** Wheels are built even when `verify` fails. A new test file needs a `mod` line in `tests/it.rs`; a test fails if it is missing. Debuggers do not show local variables without `CARGO_PROFILE_DEV_DEBUG=full`.
**Measured:** 4m27s with warm Rust caches and 5m18s with mostly cold ones (one run each); the ten green runs before the change took 6m43s–9m17s. The `verify` jobs set the total: warm, x86_64 took 4m19s and aarch64 4m18s (cold: 4m59s and 4m07s). The tested wheels were ready at 3m13s (cold: 2m56s).
**Revive if:** linking is again a large part of the CI test build (mold); rebuilding the library itself dominates the edit loop (packages).
**Refs:** 9131737; `.github/workflows/_pipeline.yml`, `rust/tests/it.rs`, `.config/nextest.toml`; D-008, D-029.

## D-138 IMPLEMENTED: `VerifiedIndex` copies borrowed NumPy buffers under the GIL; `from_numpy` streams in 12 MiB tile-aligned chunks (2026-12-22)
**Decision:** No borrowed `PyReadonlyArray` slice (`&[f32]`, `&[f64]`, `&[bool]`) is dereferenced after `py.detach_checked` releases the GIL. The six `VerifiedIndex` search methods copy query and mask slices into owned `Vec`s under the GIL before releasing it. `VerifiedIndex.from_numpy` (both in-memory and `mmap_path`) streams through `VerifiedIndexBuilder` using one reused 12 MiB tile-aligned scratch buffer: copy whole rows under the GIL, release the GIL to quantize and pack into pre-allocated buffers in parallel, repeat.
**Why:** Dereferencing a borrowed NumPy slice outside the GIL is Rust UB if another Python thread mutates the array concurrently, and produced torn rows and inconsistent filter certificates in testing. A full-array upfront copy fixed the race but doubled peak extra RAM on `from_numpy` (+307 MB on 100k × 768d, ~3 GB on 1M × 768d).
**Rejected:** checking `arr.flags.writeable` (another view can write or flip the flag once the GIL drops); holding the GIL for the entire build (freezes other Python threads); full-array upfront copy in `from_numpy` (2.3× peak extra RAM and page-fault latency); 1-tile (16-row) chunks (excessive GIL hops and Rayon dispatch overhead).
**Costs:** `search_filtered_mask` copies the boolean mask per call (~13 µs at 1M docs). Unsynchronized concurrent mutation of the input array during `from_numpy` yields untorn individual rows per chunk rather than a whole-matrix snapshot.
**Measured:** arXiv 100k × 768d (`f32`, 307.2 MB, Mac smoke): full-copy vs 12 MiB chunked `from_numpy` dropped peak `ru_maxrss` delta from +549.9 MB to +255.0 MB (in-memory, 60.0 → 54.3 ms) and from +405.3 MB to +110.8 MB (mmap, 74.0 → 67.0 ms).
**Refs:** `2063752`; `rust/src/engine/build.rs`, `python/src/index.rs`, `python/tests/test_native_component.py`.

## D-139 IMPLEMENTED: `close()` drains disk folds via `fold_io` before releasing `.lock`; `open_readonly` stays lockless when no `.lock` exists (2026-12-22)
**Decision:** Disk folds take `fold_io` strictly before `writer_mutex` and poll `cancel_fold` between files. `close()` sets `cancel_fold` and acquires `fold_io` before taking `writer_mutex` and dropping `DirLock`, so no closed handle can write to the store directory after releasing `.lock` (the in-memory fold lock stays separate so `close()` never waits for RAM-only folds; a cancelled fold's `checkpoint()` returns `Ok`). `DirLock::acquire_shared` re-checks the `.lock` inode (`still_at`) under the same 50 ms deadline as `acquire`. `open_readonly` still proceeds without locking if no `.lock` file exists.
**Why:** `fold_write` ran without `writer_mutex`, so `delete_collection` during a disk fold left a half-deleted directory that prevented `StoreManager::open` from reopening healthy collections; `acquire_shared` without `still_at` could lock an unlinked `.lock` across `reset_collection` and open beside a live writer.
**Rejected:** waiting for `fold_write` while holding `writer_mutex` (deadlocks when the fold finishes); creating `.lock` on `open_readonly` when absent (breaks read-only mounts); holding `DirLock` continuously from `close()` into `remove_store_dir` in `0.4.0` (the existing re-lock returns `StoreLocked` safely without deleting live files; defer closing that narrow window to `0.4.1`).
**Costs:** `close()` can wait for one file write in a large disk fold to reach its cancellation check (max 58 ms in stress runs). An uncoordinated `open_readonly` during the instant between a delete and recreate with no `.lock` remains best-effort.
**Refs:** `b4a34a7`; `rust/src/store/lifecycle.rs`, `rust/src/store/manager.rs`, `rust/src/disk/wal/lock.rs`.

## D-140 PROPOSED: Batch kernels accumulate the per-block epilogue in wrapping `i32`, and Apple uses `i8mm` (2026-12-23)
Amends D-019. Amends D-099.
**Decision:** For 0.4.1. The SDOT, SMMLA and x86 batch kernels replace the widening `i64` multiply-adds with `i32` ones modulo `2^32`. Partial sums may wrap; the final score is exact whenever `|v| < 2^31`. An integer check per search, from `MapBounds` (`|v| <= U + e_max`), selects the `i32` kernel, and the `i64` kernel stays for every other input. A Lean lemma covers it: equal modulo `2^32` and both in `[-2^31, 2^31)` implies equal. If the gate passes, `SimdTier::detect()` stops excluding `NeonI8mm` on Apple. No format change.
**Why:** Prototype on M5 (smoke only), arXiv 100k × 768, 3 interleaved rounds, ms/query today → `i32` + `i8mm`: 1T `Q = 8` 0.83 → 0.62, `Q = 32` 0.75 → 0.58; 4T `Q = 8` 0.29 → 0.24, `Q = 32` 0.27 → 0.22. `i8mm` with the `i64` epilogue gains nothing there, and `i32` on SDOT alone gains 4–9% at 1T `Q >= 4` and about nothing at 4T. `Q = 1` is unchanged. Ids, raw scores and certificates are identical over 64 queries; the largest `|v| + e` was `2^29.9`. `differential_lean` passes 9/9.
**Open:** The prototype has no range check, so `batch_kernel` and `fuzz_engine::kernels_match_scalar_on_extreme_inputs` fail on codes and steps no unit row has (true sums near `2^37`). x86 is not built; `vpmulld` may cost more than it saves on Intel.
**Kill test:** Interleaved A/B on c4a, c4d and c4, arXiv 100k and 1M, 1T and full width, `Q = 1, 4, 8, 32`. Keep each kernel on its own only if it gains `>= 10%` at `Q = 8` with no `Q = 1` regression and bit-identical output. Before Apple selects `i8mm`, check every `Q = 1..8` on Apple: D-092(1)'s kernel scores queries in pairs, so an odd `Q` pairs the last query with itself and wastes half a pair. Keep SDOT for any `Q` where it is faster.
**Refs:** branch `perf-audit` (base `3024575`; prototype uncommitted in `.claude/worktrees/perf-audit`, not to be merged before 0.4.0); `rust/src/simd/batch/`, `rust/src/engine/metric.rs` (`MapBounds`), D-092.

## D-141 PROPOSED: Compact keyword index for near-unique keys, reopened with a measurement (2026-12-23)
Supersedes D-071.
**Decision:** Reopen D-071's design: near-unique keyword keys go to a sorted `(hash64, slot)` array (about 12 bytes per record), with a bitmap only for repeated values. Not decided.
**Why:** D-071's revive condition holds. `HashMap<String, RoaringBitmap>`, the container of `FieldIndexData::Keyword`, takes 335 MB of requested heap for 1M unique 36-byte keys (335 bytes per key), against about 880 MB of codes and metadata for 1M × 768. Cloning it takes 84 ms on M5, which a side fold pays (D-104: up to 200 ms on one write for a unique-keyword index at 1M rows).
**Caveat:** The map was measured alone, outside a store, for scalar values only.
**Open:** a hash match must be verified against the stored string; how writes overlay the array (D-117's `SortedKeys` is the precedent); when an index switches form.
**Kill test:** 1M unique keys in a store: index bytes, `eq` p50 and p99, bulk upsert, and the write that runs a fold. Kill if `eq` or upsert is more than 10% slower.
**Refs:** `rust/src/filter/index/field.rs` (`FieldIndexData::Keyword`), D-044, D-104, D-117; `rust/examples/kw_mem.rs` on `perf-audit` (uncommitted).

## D-142 TABLED: 64-dim quantization blocks (2026-12-23)
**Decision:** Keep 32-dim blocks. Reconsider 64 only as part of the next major format break, never as a reason for one.
**Why:** A 64-dim block halves the zero points and steps (880 → 832 bytes per doc at 768 dims, about 5%) and the epilogues. With D-140's `i32` epilogue, the M5 kernel at `Q = 8` gains another 12% with `i8mm` and 28% with SDOT (timing only). The coarser steps leave more Stage-1 survivors, mean per query at `k = 10`: DBpedia 100k × 1536 18.0 → 19.4 (+8%), arXiv 100k × 768 98.9 → 126.1 (+28%), scifact × 384 41.7 → 63.4 (+52%), fiqa × 384 55.3 → 87.6 (+58%). These are simulated counts before Stage 1.5; exact reads after it were not measured.
**Rejected:** 128-dim and whole-vector blocks (1.2–2.9× and 1.6–6.9× the survivors). Symmetric document codes (5–37% more survivors at 32 dims).
**Revive if:** a major format break is planned anyway. Then measure engine latency on 384-dim corpora and cold exact reads first.
**Refs:** `rust/src/types.rs` (`BLOCK_SIZE`), `rust/src/engine/build.rs` (`quantize_doc_i16`), D-015, D-140.

## D-143 TABLED: SME2 / AMX-INT8 kernels wait on CI hardware and a kill test, not on stable intrinsics (2026-12-23)
Amends D-021.
**Decision:** D-021 stays tabled, but unstable Rust intrinsics no longer count as a blocker. The SVE2 part is unchanged.
**Why:** `smmla` in `rust/src/simd/batch/neon.rs` is already inline `asm!` on stable Rust because `vmmlaq_s32` is unstable, and the same route is open for SME2 and AMX. The M5 dev machine reports `FEAT_SME2` and `SME_I8I32`, so a local kill test is possible. No speed has been measured.
**Revive if:** CI has the hardware, or a local SME2 kill test at `Q >= 8` shows a gain large enough to justify a tier CI cannot run. Run it after D-140, because the `i64` epilogue would cap the gain.
**Refs:** `rust/src/simd/batch/neon.rs` (`smmla`), D-021, D-140.

## D-144 PROPOSED: Sparse gathers prefetch every code block of the next doc, not the first 4 (2026-12-23)
Amends D-078. Amends D-082.
**Decision:** `prefetch_doc_in_tile` hints all `n_blocks` code blocks of the doc two candidates ahead (24 at 768 dims). The more-than-2-tiles gate (D-083) stays. No format, result or certificate change.
**Why:** An isolated 768-dim candidate spans 4.6 KB of cache lines for 864 useful bytes, and only the first 4 of its 24 code blocks are hinted. Prototype on M5 (smoke only, warm), one query at 1T, p50 today → whole doc: arXiv 1M m = 1,024 268 → 239 µs, m = 10,000 2,433 → 2,114 µs; arXiv 100k m = 1,024 209 → 154 µs, m = 5,000 892 → 781 µs. At 10% and 25% selectivity it is within 3%. Four callers at 1M: +22% QPS at m = 1,024, +25% at m = 10,000. At 100k, four-caller QPS is 3–4% lower at m = 64, m = 256 and 25%; one run each, so this may be noise.
**Open:** 48 code hints per doc on 64-byte-line CPUs may exceed the line-fill buffers. Zero points and steps are still hinted only at their first line. The batch packer (`Q >= 3`) calls the same function and was not measured.
**Kill test:** Interleaved A/B on c4a and c4d, arXiv 100k and 1M, random m from 64 to 25%, `Q = 1` and `Q = 8`, one caller and one caller per core. Keep if `Q = 1` p50 gains `>= 10%` at 1M for m = 1,024 and 10,000, with no cell more than 2% slower.
**Refs:** `rust/src/simd/tile.rs` (`prefetch_doc_in_tile`); switch `PF_BLOCKS` and `rust/examples/sparse_gather.rs` on branch `sparse-gather` (uncommitted in `.claude/worktrees/sparse-gather`).

## D-145 TABLED: Scattered filtered candidates scored from their INT16 rows, without the INT8 pass (2026-12-23)
Amends D-040.
**Decision:** Not built. Kept as an idea to test: below roughly 10% selectivity, a single query computes the exact dot product of each scattered candidate from its contiguous INT16 row (1.5 KB at 768 dims, against 4.6 KB of cache lines through the tiles).
**Why tabled:** The INT16 rows are mmap'd, so on a cold store a 1% filter at 1M docs is up to 10,000 random row reads, against about 40 today. The user expects cold disks to kill it, as they did other ideas (D-017 lost cold). Cold was not measured. Warm on M5 (smoke only), 1T p50 today → INT16 rows: arXiv 1M m = 1,024 268 → 76 µs, m = 10,000 2,433 → 715 µs, m = 100,000 11.4 → 7.0 ms; at 100k and 25% it loses, 1.19 → 1.65 ms. Ids and raw scores were identical. This meets D-040's revive condition: the INT8 pass is over 30% of the query.
**Rejected:** Choosing the path by page residency: certificates would then depend on the cache, and they are promised identical across machines.
**Open:** A contiguous INT8 copy has no cold reads and was as fast or faster (634 µs at 1M, m = 10,000), but adds 864 bytes per doc, about 2× code RAM.
**Revive if:** a cold test at 1M, on a VM whose page cache cannot hold `exact_i16.bin`, shows m = 1,000–10,000 no slower than the INT8 gather at p50 and p99. Run that test before any warm tuning.
**Refs:** `rust/src/engine/direct.rs`, `rust/examples/sparse_gather.rs` on branch `sparse-gather` (uncommitted in `.claude/worktrees/sparse-gather`); D-036, D-040.

## D-146 PROPOSED: Concurrent unfiltered Python searches share batched scans, as in the Rig adapter (2026-12-23)
Amends D-122.
**Decision:** Concurrent unfiltered single-query `search` calls on one store group into `search_batch` scans of up to 8, with the Rig drain's policy: a lone caller runs at once, and callers that arrive during a scan form the next batch (D-057, D-074). Where it lives (engine, bindings or a Python wrapper) is open.
**Why:** Python has no batcher, so each caller scans the whole table and all share one Rayon pool, where a worker waiting for its own scan can start another caller's. arXiv 1M, unfiltered, one caller per core, p50 / p99: c4d (4 threads) 51 / 310 ms at 59 QPS, c4a (8 threads) 18 / 491 ms at 184 QPS. One caller alone: 17 and 5.5 ms p50. A batch of 8 through Rig takes 24 and 15 ms (340 and 543 QPS). D-122 assumes one Python worker, but one worker can still make concurrent calls: our LlamaIndex `aquery` runs each search in `asyncio.to_thread`.
**Alternative:** the documented advice, `threads=1` per call. It should remove the tail, but every caller still scans the whole table: at most about 225 QPS on c4a, from the 35 ms 1T scan (estimate, not measured).
**Open:** whether D-122's assumption covers async apps; calls with different `k` or options in one batch; no background thread (D-026); fork safety; filtered callers.
**Kill test:** no engine change. A Python leader/follower wrapper over `search_batch`, against the default and `threads=1`, arXiv 100k and 1M, 1, 2, 4, 8 and 16 callers, M5 first, then c4a and c4d. Keep if at one caller per core on 1M it has `>= 1.5x` the QPS of `threads=1` with p99 no worse, and one caller is within noise.
**Refs:** `bench/results.md` ("Limit: concurrent unfiltered callers on a large store"), `crates/rig-ultrafine/src/coalesce.rs`, `python/ultrafine_vec/integrations/llamaindex.py` (`aquery`); D-050, D-057, D-074, D-121, D-122.

## D-147 PROPOSED: A per-doc in-RAM copy of zero points and steps for sparse gathers (2026-12-23)
**Decision:** Keep a second copy of each doc's block zero points and steps, contiguous per doc, built at load. Sparse gathers of single docs read it instead of `tile_zps` / `tile_steps`; tile and batch kernels keep the tile arrays. No on-disk format, result or certificate change.
**Why:** By layout arithmetic at 768 dims, an isolated candidate touches about 72 64-byte lines: 48 of codes, 12 of zero points and 12 of steps. The last 24 hold 96 bytes of data, which fit in 2 lines, so a gather would touch about 50 lines (30% fewer). Latency was not measured. Unlike INT16 rows (D-145) it adds no cold reads.
**Costs:** 96 bytes per doc at 768 dims, about 11% more code RAM (about 96 MB at 1M docs); load time; upserts, folds and compaction must keep the copy current.
**Rejected:** a contiguous copy of the codes as well (864 bytes per doc, about 2× code RAM; see D-145).
**Open:** it helps only scattered filters. D-144 may already hide part of the cost, so test it after D-144 is decided and on top of it.
**Kill test:** a prototype copy behind `__internals`, `rust/examples/sparse_gather.rs` on M5, then c4a and c4d, arXiv 100k and 1M, random m from 64 to 10%, one caller and one caller per core. Keep if `Q = 1` p50 gains `>= 15%` at 1M for m = 1,024 and 10,000 over D-144's outcome, with no cell more than 2% slower.
**Refs:** `rust/src/simd/tile.rs`, `score_doc_in_tile_sdot_*` in `rust/src/simd/`, branch `sparse-gather`; D-142, D-144, D-145.

## D-148 ACCEPTED: The kill tests of D-144, D-146 and D-147 also run on Intel `c4` (2026-12-23)
Amends D-144. Amends D-146. Amends D-147.
**Decision:** Add `c4-standard-8` (Xeon 8581C, 4 threads) to the machines of all three kill tests. The keep and kill thresholds are unchanged and apply to `c4` too.
**Why:** The three entries name only c4a and c4d, and Intel reads 1M-doc stores differently from AMD (D-149). For D-146, 0.4.0 on c4, arXiv 1M, unfiltered, 4 callers: 59 / 334 ms p50 / p99 at 51 QPS by default, 80 / 81 ms at 50 QPS with `threads=1`. A batch of 8 took 33 ms (about 243 QPS; 0.3.2, another VM).
**Refs:** `bench/runs/2026-12-23T0316Z-x86-c4-c4545acc4a`, [`bench/runs/2026-12-22T0934Z-x86-c4-a9f5609763`](https://github.com/mhcurylo/ultrafine/tree/bench-archive/bench/runs/2026-12-22T0934Z-x86-c4-a9f5609763) (`t4/batch_competitors.json`).

## D-149 PROPOSED: Software prefetch in the unfiltered single-query scan on x86 (2026-12-23)
**Decision:** `score_tiles_tracked_avx512vnni` hints the codes, zero points and steps a fixed distance ahead of the tile it scores. Only the filtered paths prefetch today (D-078, D-083). D-082 tabled deeper prefetch for gathers, not for this scan. No format, result or certificate change.
**Why:** On c4, one thread slows down far more than the data grows. 0.4.0, 768 dims, `Q = 1`, 1T p50, 100k → 1M docs: c4 2.26 → 74.0 ms (33×), c4d 2.50 → 25.1 ms (10×). At 1M that is about 12 GB/s of codes and metadata on one c4 core. Four threads are 3.3–3.7× faster than one, so the limit looks like one core's reads from DRAM, not the bandwidth of the VM. This is an inference; no hardware counters were read.
**Open:** It may not help: FAISS SQ8 drops in the same way on c4 (3.0 → 108.9 ms), so the cause may be the VM. The 0.3.2 run gave 3.47 → 69.5 ms on another VM, so the ratio varies by host. The best distance is unknown, as is whether the batch kernel gains.
**Kill test:** One binary with the distance as a switch (off and several distances), interleaved, 3 rounds, on c4 and c4d, arXiv 100k and 1M, 1T and 4T, `Q = 1`. Keep if `Q = 1` p50 gains `>= 10%` at 1M on c4 at 1T or 4T, with no cell more than 2% slower on either machine.
**Refs:** `rust/src/simd/avx512.rs` (`score_tiles_tracked_avx512vnni`), `rust/src/simd/tile.rs` (`prefetch_read_l1`), `bench/runs/2026-12-23T0316Z-x86-c4-c4545acc4a`, `bench/runs/2026-12-23T0130Z-x86-c4d-c4545acc4a`; D-078, D-082, D-083.

## D-150 TABLED: AMX-INT8 can be measured on `c4`, but `UFV3` fills a quarter of an AMX tile row (2026-12-23)
Amends D-143.
**Decision:** AMX stays tabled. Hardware for a kill test is no longer missing: `c4` reports `amx_tile` and `amx_int8`. CI still does not run on it. No recorded c4a run reports SME, so SME2 can be tested only on the M5.
**Why:** `UFV3` stores each 32-dim block as four groups of 4 docs, so a row that AMX can load directly holds 4 docs (16 bytes) of the 16 (64 bytes) it has room for. AMX would run at a quarter of its width or repack each block first. The per-block epilogue also runs outside AMX. No speed has been measured.
**Revive if:** D-140 is decided on x86 and `Q >= 8` on c4 is still compute-bound. Then compare AMX, with repacking, against AVX-512 VNNI with the same epilogue on one c4 VM.
**Refs:** `rust/src/simd/mod.rs` (`SUBTILE_BLOCK_BYTES`, `TILE_BLOCK_BYTES`), `bench/runs/2026-12-23T0316Z-x86-c4-c4545acc4a/machine.txt`; D-021, D-140, D-143.

## D-151 IMPLEMENTED: Prefetch 2 KB ahead in the unfiltered AVX-512 VNNI scan (2026-12-23)
Closes D-149.
**Decision:** The unfiltered `Q=1` scan prefetches codes and their metadata 2 KB (four 32-dim blocks) ahead into L1. The filtered and batch kernels do not. No switch.
**Why:** On `c4-standard-8` (Xeon 8581C, 4 cores), arXiv 1M × 768, separate builds in alternation: p50 81.1 → 58.2 ms on 1 thread (−28%), 21.3 → 15.8 ms on 4 (−26%); 100k +1.6% and −0.4%, inside the spread between rounds. On `c4d-standard-8` (EPYC 9B45), measured on the prototype: 1M −19.7% on 1 thread, −0.2% on 4. Ids, raw scores and certificates are identical.
**Rejected:** 3 KB: faster on Intel (−27% / −24%), but 2.6% slower on AMD at 1M on 4 threads. 1 KB: about half the Intel gain. L2 hint at 16 KB: −38% on Intel at 1M, but 8.7% slower at 100k on 1 thread.
**Not measured:** arm, and prefetch in the batch kernel.
**Refs:** d732a7e; `SCAN_PREFETCH_BYTES` in `rust/src/simd/avx512.rs`; D-149.

## D-152 KILLED: Software prefetch in the unfiltered NEON scan (2026-12-23)
Amends D-151, which left arm unmeasured.
**Decision:** The unfiltered `Q=1` scan on arm gets no software prefetch. The AVX-512 VNNI scan keeps its own (D-151).
**Why:** No distance passes the D-149 rule (`>= 10%` at 1M, no cell more than 2% slower). `c4a-standard-8` (Neoverse V2), one binary, 1T / 4T / 8T, 768 dims, p50 against no prefetch: L2 hint at 16 KB gives −5.5% / −3.7% / −14.9% at 1M but +6.4% at 100k on 8T. L2 at 8 KB: +0.3% / −2.1% / −5.9% at 1M, +2.8% at 100k on 8T. L1 at 2 KB slows no cell by more than 0.5% but gains at most 3.3% at 1M. L1 at 4 KB and 8 KB: 6% to 12% slower at 1M. On one core the scan already reads about 26 GB/s, against 27 GB/s for a plain read.
**Rejected:** L2 at 16 KB for large indexes only: a size cutoff to tune per CPU, for a gain that passes 10% only on 8T. Apple chips share this kernel: in one smoke run on a Mac (100k, 1T) L1 at 2 KB was about 17% slower and at 4 KB almost 3× slower.
**Revive if:** unfiltered `Q=1` scans of 1M or more docs on 8 or more arm threads become a priority. Then test L2 at 16 KB with a size cutoff, on Apple chips too.
**Refs:** branch `arm-prefetch` (96f60b0, local); D-149, D-151.

## D-153 IMPLEMENTED: A branch named in `DECISIONS.md` is pushed to `origin` and runs (2026-12-23)
Amends D-140, D-144, D-145 and D-152, which call their prototypes uncommitted or local.
**Decision:** An entry may name a branch only if the branch is on `origin`, its prototype is committed there, and it runs: it builds from a clean checkout, and an example, test or script on it reproduces what the entry measured, with its arguments in the file header. Tests that a prototype is known to fail are listed in the entry or the commit message. A named branch is not deleted or force-pushed. The branch does not have to be mergeable or pass `cargo xtask verify`.
**Why:** The repo is public and entries ask others to revive ideas. Six named branches existed only on one machine, and the prototypes of two were uncommitted, so nobody else could check a number or continue the work.
**Rejected:** Merging prototypes into `main` behind a feature: dead code in the hot paths. Citing only commit hashes: hashes from before a history rewrite no longer resolve (29 of them in D-001 to D-069).
**Refs:** `v0.4-int4-proto` a319751 (D-017, D-035), `d-046-progressive-levels` b4cf53b (D-048), `refactor/layout` 0559b16 (D-110, contained in `main`), `perf-audit` f512d97 (D-140, D-141), `sparse-gather` 976302c (D-144, D-145, D-147), `arm-prefetch` 96f60b0 (D-152).

## D-154 IMPLEMENTED: Batch kernels score in wrapping `i32` and prefetch; Apple uses `i8mm` from `Q=4` (2026-12-23)
Closes D-140. Amends D-019, D-099 and D-151.
**Decision:** The AVX-512 VNNI and SMMLA batch kernels accumulate modulo `2^32`. AVX-512 scores up to 8 queries in one pass, one ZMM each. The gate, per group of up to 8 queries, is `(||q|| + ||q - q_hat||) * max ||d_hat|| < 2^31` over the searched segments, proved in Lean; any other group uses the `i64` kernels. AVX-512 batch kernels at both widths hint 2 KB ahead into L1, like the `Q=1` scan; SMMLA hints 16 KB ahead into L2. Apple selects `i8mm`, with SDOT below 4 queries. No switch and no format change.
**Why:** `main` against this change, separate builds in alternation, arXiv × 768, unfiltered, throughput at `Q=8` (100k 1T / 100k all cores / 1M 1T / 1M all cores): c4a (8T) +56 / +35 / +50 / +45%, c4d (4T) +72 / +23 / +79 / +15%, c4 (4T) +61 / +28 / +56 / +49%. `Q=32` gains 18% to 51%. Ids, raw scores and certificates are identical. M5 (smoke, 100k): `i32` with `i8mm` +32% on 1T and +26% on 4T at `Q=8`; the prefetch changes nothing there.
**Gate:** D-140's bound `U + e_max` assumes unit rows; raw `i16` rows break it, and a test covers that.
**Rejected:** SDOT `i32` (+8% / +7% at `Q=8` on c4a) and AVX2 `i32` (0%), both under D-140's 10%. AVX-512 at 3 or 4 KB: 11% to 17% faster than 2 KB on Intel at 1M and `Q=8`, but 1% to 6% slower on 4 AMD threads at 1M and `Q=2..8`. SMMLA with an L1 hint at 2 KB: up to 12% slower on c4a and 18% slower on M5. SMMLA beyond 16 KB: the same.
**Caveat:** On c4d with 4 threads, the default build is 3% to 6% slower than `main` at `Q=2` and up to 3% slower at `Q=4` (1M docs). It is code placement: with functions aligned to 64 bytes (`-align-all-functions=6`) the medians are within 0.2% of `main`, and in a default build the `i64` kernel without prefetch is slow too. Stable Rust has no function alignment attribute.
**Not measured:** Apple chips other than M5, and prefetch in the SDOT and AVX2 batch kernels.
**Refs:** `EpilogueWidth` in `rust/src/simd/batch/mod.rs`, `SCAN_PREFETCH_BYTES` in `rust/src/simd/avx512.rs`, `I8MM_PREFETCH_BYTES` in `rust/src/simd/batch/neon.rs`, `lean/Ultrafine/Guard/Wrap.lean`; D-092, D-149, D-150, D-152.

## D-155 PROPOSED: 4-way interleaved sparse gather with rolling prefetch, `i32` epilogue, lazy error skip and subtile-aware dispatch (2026-12-23)
Amends D-078, D-083, D-144, D-147, D-148.
**Decision:** Replace single-doc sparse gathers and D-144's burst prefetch with: (1) a 4-way interleaved isolated-doc kernel sharing query loads per block (`vld1q_lane_s32`/`vdotq_laneq_s32` on NEON, 4-doc vertical `vpdpbusd` on AVX-512 VNNI) with D-154's `EpilogueWidth::for_norms` `i32` gate (`i64` fallback); (2) rolling in-loop prefetch (`b + PF_DIST` codes and `zps`/`steps`, continuing across `sub_run`/`run` and `STREAM_BATCH_DOCS` boundaries); (3) Cosine-only lazy `r_l2`/`d_hat_l2` skip when `v + e_max < running_cutoff` (strictly preserving `StreamingTopK` partition, `tau`, `sigma`, `pruned_count` and `ties_beyond_k`); (4) subtile-aware `run` dispatch (`sub_mask.count_ones() >= 3` for full tile, else active 4-doc subtiles; AVX-512 isolated remainder via `subtile4`). No format or RAM change.
**Why:** `score_doc_in_tile_sdot_*` does 8 scalar loads and a horizontal reduction per block, `run >= 4` over-reads idle subtiles, and D-144's whole-doc burst risks LFB overflow on 64-byte-line CPUs and regresses small `m`. M5 1T smoke (pinned P-core, random scattered, p50 vs baseline / D-144 burst, bit-identical): arXiv 1M `m=256` 1.23x (D-144 0.98x), `m=1,024` 1.79x (1.72x), `m=10,000` 1.43x (1.32x); DBpedia 100k `m=1,024` 1.65x (1.40x); arXiv 100k runs-of-10 1.09x.
**Caveat:** Bounded by `UFV3`'s 4,608 B/doc line amplification (still trails Qdrant Edge exact on 1M 1% scattered `Q=1`); intended to retire D-144 and narrow D-147's headroom, not solve layout amplification.
**Kill test:** Interleaved A/B against `main` and D-144 on `c4a`, `c4d`, `c4` and M5, arXiv 100k and 1M (random `m=64..25%` plus runs-of-10), `Q=1` and `Q=8`, 1T and all cores, plus Lean check on lazy error skip and `with_ties` parity. Keep if `Q=1` 1T gains `>= 15%` at 1M `m=1,024` and `10,000` with no cell `> 2%` slower; if kept, close D-144 and re-baseline D-147 on top of it.
**Refs:** `rust/src/simd/{neon,avx512,tile}.rs`, `rust/src/simd/batch/mod.rs` (`EpilogueWidth::for_norms`), `rust/src/engine/{scan,certify}.rs`; D-144, D-147, D-148, D-154.

## D-156 PROPOSED: Block-128 norm and `u_sq` bounds for tile-level L2 and Dot fast-reject (2026-12-23)
**Decision:** Maintain 16 bytes per 128-doc block in RAM (`min_norm_q20`, `max_norm_q20`, `min_n2_u_sq`, ~125 KB at 1M, derived from `recs`; no format change). For each 16-doc tile, compute `v_max` and compare the exact `i128` upper key at `d_hi = v_max + e_max` (branching on `d_hi >= 0` vs `d_hi < 0`) strictly against `skip_threshold(running_cutoff, shift) = (running_cutoff - 2) << shift` (`running_cutoff != i64::MIN`). When below, skip `DocRec`, `r_l2`, `d_hat_l2` and `IntMap::skips` for the tile. Add a zero-axiom Lean lemma extending `lazy_skip_implies_push_drop`, keeping `tau`, `sigma`, `pruned_count` and `ties_beyond_k` bit-identical.
**Why:** On SIFT 1M x 128d L2, `DocRec` (16 MB) and `r_l2`/`d_hat_l2` (8 MB) are 15% of scan bytes plus 1M `i128` multiplies, and `c4a` runs 18% lower GB/s than on 768d Cosine (20.6 vs 25.1 GB/s). Simulation on SIFT-1M L2 (`k=10`, online cutoff) skips 99.70% of 16-doc tiles (99.98% of docs).
**Rejected:** Applying this to 768d Cosine (`r_l2`/`d_hat_l2` is 0.9% of scan bytes; M5 smoke measured 0.98–1.01x).
**Kill test:** Interleaved A/B on M5, `c4a`, `c4d` and `c4`, SIFT 1M x 128d (L2 and Dot) and arXiv 100k/1M L2, 1T and all cores, plus Lean zero-axiom and `with_ties` differential tests. Keep if SIFT-1M L2 1T gains `>= 10%` on `c4a` or `c4d` with no cell `> 2%` slower.
**Refs:** `rust/src/engine/{metric,scan,certify}.rs`, `lean/Ultrafine/Guard/MetricCheck.lean` (`lazy_skip_implies_push_drop`), `lean/Ultrafine/Guard/TieClass.lean`.

## D-157 TABLED: Row-major doc-contiguous `u8` INT8 layout as a v5 replacement for `UFV3` (2026-12-23)
Amends D-142, D-145, D-147.
**Decision:** Keep `UFV3` through 0.4.x. Defer evaluating doc-contiguous `[codes: nb*32 u8 | zps: nb i16 | steps: nb u16]` (864 B/doc, zero extra RAM, zero cold `exact_i16.bin` reads) until 0.5.0.
**Why tabled:** M5 1T smoke overturned D-145's assumption that row-major slows unfiltered scans (`arXiv 100k` 1.03x, `DBpedia 100k` 0.99x, `arXiv 1M` 1.02x) while cutting isolated-doc cache lines from 72 to 14 (4.18–4.50x on scattered 1T gathers: `arXiv 1M m=10,000` 2,301 -> 550 us), removing `pack_doc_into_scratch_tile` on filtered batches, and running 0.94x on M5 `Q=8` batch vs `UFV3 SMMLA(i32)`. However, D-154 lifted `UFV3` AVX-512 `Q=8` by +28% to +79% (row-major needs per-`(doc, query)` horizontal folds on x86 and may lose `> 15%`), ARMv8.2 cores without `i8mm` lack `usdot`/`usmmla`, and a v5 format break plus `ultrafine-migrate` (D-131) only pays off when bundled with a planned format break.
**Revive if:** 0.5.0 plans a format break (e.g., alongside D-142). Gate first on a standalone x86 `Q=8` microbench on `c4d` and `c4` against post-D-154 `UFV3` (1T and 4T, arXiv 100k and 1M; can also run opportunistically during D-155's cloud session). Kill if unfiltered `Q=8` loses `> 10%` on `c4d` or `c4`, or `Q=1` unfiltered loses `> 2%`.
**Refs:** `rust/src/simd/{avx512,tile}.rs`, `rust/src/simd/batch/neon.rs`; D-131, D-142, D-145, D-147, D-154.

## D-158 KILLED: Streaming 4+4 bit-split INT8 progressive scan (2026-12-23)
Amends D-017, D-048.
**Decision:** Do not split INT8 codes into a high-4-bit pass followed by an in-RAM low-4-bit refinement pass (BitWeaving / RaBitQ progressive style).
**Why:** Online survival simulation looked favorable (`dbpedia_100k` 0.16% `lo4` reads / 1.80x less DRAM, `sift_1m` 0.65%, `arxiv_1m` 6.39% / 1.71x), but M5 1T silicon probes lost across every dataset (`arxiv_100k` 0.59x, `dbpedia_100k` 0.87x even at 1.02% `lo4` reads, `arxiv_1m` 0.68x; sparse filtered `arxiv_1m m=10,000` 934 us vs 550 us row-major). 4-bit nibble unpacking (`vand`/`vshr`/`vsub`/`vshl`) made the loop compute-bound against DRAM (matching D-017/D-048's compute-vs-bandwidth finding) and would regress compute-bound `Q >= 4` batches.
**Revive if:** 1T unfiltered cloud latency on low-bandwidth CPUs (`c4` 15 GB/s, `c4a` 27 GB/s) outweighs `Q >= 4` batch throughput and an unsigned `usdot`/`vpdpbusd` 4-bit unpack kernel without `vsub` beats post-D-151 `UFV3` by `>= 20%`.
**Refs:** `rust/src/simd/{neon,avx512}.rs`; D-017, D-048, D-151.

## D-159 PROPOSED: Wrapping `i32` ZMM epilogue in the `Q=1` AVX-512 VNNI scan (2026-12-23)
Amends D-099, D-151, D-154.
**Decision:** Non-blocking for 0.4.1. Reuse D-154's `EpilogueWidth::for_norms` gate and `define_batch_avx512vnni_i32!` epilogue (`dpbusd_quad_to_dot16`, `vpdpwssd`, factored `scale * (step * dot + zp * q_sum)`, no 8 KB stack pre-pack and no `vshufi64x2`) for `Q=1` `score_tile_sdot_avx512vnni`, keeping the `i64` path when the gate fails. No format change and no new Lean proofs.
**Why:** D-099 killed D-092(2) because its 8 KB stack pre-pack and 512-bit `i64` `vshufi64x2` epilogue regressed Zen 5 by 20%. D-154's `i32` ZMM epilogue avoids both and gained +56–61% on Intel `c4` at `Q=8`, leaving L3-resident `c4` `100k x 768d` (2.26 ms) and `100k x 1536d` (8.55 ms) as the main `Q=1` target (1M x 768d on `c4d` is already DRAM-bound).
**Kill test:** Interleaved A/B on `c4` and `c4d`, arXiv 100k/1M, DBpedia 100k and SIFT 1M, `Q=1` 1T and 4T. Keep if `c4` 100k (768d or 1536d) or SIFT-1M gains `>= 10%` with no cell `> 2%` slower; kill otherwise.
**Refs:** `rust/src/simd/avx512.rs` (`score_tile_sdot_avx512vnni`, `define_batch_avx512vnni_i32!`), `rust/src/simd/batch/mod.rs` (`EpilogueWidth::for_norms`), `lean/Ultrafine/Guard/Wrap.lean`; D-099, D-151, D-154.

## D-160 KILLED: Python searches sharing batched scans with the Rig drain's policy (2026-12-23)
Closes D-146.
**Decision:** Do not ship D-146's coalescer: a lone caller runs at once, and queued callers form the next batch without a wait.
**Why:** The keep rule needs `>= 1.5x` the QPS of `threads=1` at one caller per core on arXiv 1M. At `39abcf8`: c4a 2.67x, c4 2.29x, c4d 1.10x, M5 1.20x (smoke). p99 was lower than `threads=1` on all four, and one caller was within noise. Scans alternate between 1 query and all queued ones (2.49 per scan at 4 callers); full batches of 4 reach 1.70x on c4d.
**Caveat:** The default stays poor under concurrent callers: p99 282 to 504 ms on the VMs, against 21 to 38 ms coalesced. `threads=1` costs one caller 6.3x the QPS on c4a and 3.7x on c4.
**Not measured:** fixed-rate load, mixed filtered traffic, asyncio. A `fork()` during a scan left the child hanging.
**Revive if:** a policy that fills batches at 2 to 4 callers passes a rule set in advance for every load, against the better of the default and `threads=1`.
**Refs:** `bench/kill_search_coalesce.py` on branch [`search-coalesce`](https://github.com/mhcurylo/ultrafine/tree/search-coalesce) at `5382fa0`; D-057, D-074, D-122, D-148, D-154.

## D-161 PROPOSED: Default Python searches share batched scans, judged against today's default (2026-12-23)
Amends D-122 and D-160, whose **Revive if** asks for a win over `threads=1` at every load.
**Decision:** Concurrent unfiltered `VerifiedStore.search` calls on one store share `search_batch` scans of up to 8, by default and without a new option. A lone caller scans at once; callers that arrive during a scan form the next batch, with no wait (D-074) and no background thread (D-026). A search that passes `threads`, or a store opened with `threads=1`, never shares a scan.
**Rules:** Only searches with identical options share a scan, never `max(k)` with truncation: certificates depend on `k`. A query is validated before it joins, so a bad one fails alone; any other batch error reruns the group one by one. A filtered search takes one thread while a batch scans, as in the Rig adapter. A forked child starts with an empty queue. The queue lives in Rust, in the Python bindings: the Rig coalescer needs Tokio. Ctrl-C takes effect when the search returns, as today, so no waiter leaves the queue early.
**Why:** On arXiv 1M (D-160's runs on c4a, c4d and c4) the coalescer had 1.4-1.5x the QPS of the default at 2 callers, 2.1-2.4x at 4 and 3.0-4.1x at 8, with p99 at 0.51-0.64x, 0.13-0.16x and 0.03-0.05x. One caller was within noise.
**Known costs:** At 16 callers p50 is up to 1.25x the default's (c4, 100k). `threads=1` stays better at 2 callers on c4d (coalesced: 0.95x QPS, 1.55x p99). Separate worker processes gain nothing.
**Kill test:** c4a, c4d and c4, arXiv 100k and 1M, against the default of the same build. Keep if all hold: (1) hits, score bits and certificates equal a lone search; (2) closed loop: one caller within 1.05x on p50 and p99, p99 no worse at 2 to 16 callers, p50 at most 1.30x, QPS `>= 0.9x` of `threads=1`; (3) fixed-rate load at 50, 80 and 95% of the default's capacity: p50 and p99 at most 1.10x; (4) mixed load at the same rates: filtered p50 and p99 at most 1.10x. The bounds in (2) were set with D-160's results known; (3) and (4) are unmeasured.
**Refs:** `bench/kill_search_coalesce.py` on branch [`search-coalesce`](https://github.com/mhcurylo/ultrafine/tree/search-coalesce) at `5382fa0`, `crates/rig-ultrafine/src/coalesce.rs`; D-026, D-057, D-074, D-121, D-122, D-160.

## D-162 IMPLEMENTED: Isolated filtered docs are scored four at a time with rolling prefetch, with a known loss on busy AMD cores (2026-12-23)
Closes D-155 and waives its rule that no cell may be more than 2% slower. Amends D-078 and D-083.
**Decision:** On AVX-512 VNNI and NEON `dotprod`, `Q=1` and `Q=2` filtered scans score isolated docs in groups of 4 with an `i32` epilogue where D-154's bound holds, and prefetch 6 blocks ahead into L1, on into the next docs. Cosine skips the error term of a doc whose score plus the largest error is below the cutoff (proved in Lean). Isolated docs keep the single-doc kernel where the next 8 allowed ids average at least one per 6 slots. `Q >= 3` packing is unchanged. No format, result or certificate change.
**Why:** `main` at `79a0243` against this change, arXiv × 768, 1M docs, random filter, `Q=1` p50, 5 alternating rounds: 1% at 1T: c4a 1.40x, c4d 1.44x, c4 1.13x; 1% on all cores: 1.40x, 0.92x, 1.16x; m = 1,024 at 1T: 1.42x, 1.41x, 1.26x (`main` varied by 25% on c4). Hits, raw scores and certificates are identical. A scattered 1% filter is where we trail Qdrant Edge exact, and the user prefers a moderate gain everywhere to a large one in one place.
**Known costs:** c4d with 4 busy cores at 1M: 0.92x at 1%, 0.95x at 5%, 0.94x with one caller per core at 1%. c4 at 100k, 10%, `Q=2`: 0.88x (noisy).
**Rejected:** no rolling prefetch: c4d with 4 busy cores returns to 0.98x to 0.99x, but its 1T gain at 1% falls to 1.14x and c4 loses its gain. NTA hints, L2 hints at 6 or 12 blocks, and L1 hints at 2 or 3 blocks: the c4d loss stays. Rolling prefetch in the `Q >= 3` packer: 0.89x on c4d at `Q=8` with 4 threads. `subtile4` for dense isolated docs: 0.95x on c4 at 1M and 25%, against 0.98x.
**Not measured:** AVX2, where filtered docs that share a tile are now scored by subtile.
**Refs:** `SPARSE_PF_DIST` and `is_dense_at` in `rust/src/simd/tile.rs`, `score_4docs_sdot_*` in `rust/src/simd/{neon,avx512}.rs`, `cosine_lazy_skip_is_push` in `lean/Ultrafine/Guard/Streaming.lean`; D-154.

## D-163 KILLED: Prefetching every code block of the next doc in one burst (2026-12-23)
Closes D-144.
**Decision:** Do not ship D-144's burst prefetch.
**Why:** Its rule needs `>= 10%` at 1M for m = 1,024 and 10,000. Against `main` at `79a0243`, `Q=1` at 1T, 3 alternating rounds: c4a 0.98x and 0.96x, c4d 1.01x and 1.03x, c4 1.03x and 1.06x. On all cores at m = 10,000, c4a is 0.95x and c4d 0.97x. The M5 gain (1.26x and 1.18x) does not carry over. D-162 is faster on all three VMs at 1T.
**Refs:** D-148, D-162.

## D-164 KILLED: Default Python searches sharing batched scans (2026-12-23)
Closes D-161.
**Decision:** Do not ship D-161. Concurrent `VerifiedStore.search` calls keep their own scans.
**Why:** It fails D-161's keep rule on c4a, c4d and c4 (measured at `23251de`, before D-162 changed the scoring of filtered docs). Mixed load at 50% of capacity, arXiv 100k, 10% scattered filter: filtered p50 1.92x, 1.27x and 1.56x the default's (limit 1.10x); on c4a also 1.18x (100k, 10% block), 1.22x and 1.11x (1M, 10% and 1% scattered). 16 callers on c4, 100k: p50 1.47x (limit 1.30x). 2 callers on c4d, 1M: 0.67x the QPS of `threads=1` (limit 0.9x). The likely cause of the filtered loss is the rule that a filtered search takes one thread while a shared scan runs; not isolated.
**What held:** Every answer in the completed runs equalled a lone search. One caller within 1.03x. Unfiltered at 50 to 95% of capacity: p50 at most 0.72x, p99 at most 0.22x. 8 callers: 1.9-3.9x the default's QPS, p99 at most 0.14x.
**Small stores:** at 10k to 30k rows p50 reached 1.83x (c4a), so sharing would need a fixed minimum size above 30k rows.
**Not measured:** c4 at 1M (stopped once the rule had failed), asyncio.
**Revive if:** a policy for filtered searches beside a shared scan keeps filtered p50 within 1.10x at 50% load, and the limits at 2 and 16 callers are met or changed before the run.
**Refs:** branch [`search-coalesce`](https://github.com/mhcurylo/ultrafine/tree/search-coalesce) at `5382fa0`: prototype (`python/src/coalesce.rs`), its tests (`python/tests/test_shared_scans.py`) and the kill test (`bench/kill_shared_scans.py`); D-074, D-121, D-122, D-160.

## D-165 KILLED: Wrapping `i32` ZMM epilogue in the `Q=1` AVX-512 VNNI scan (2026-12-23)
Closes D-159.
**Decision:** Do not ship D-159. Unfiltered `Q=1` scans on AVX-512 VNNI keep the 256-bit `i64` epilogue.
**Why:** It fails both parts of D-159's rule. `main` at `18ec101` against the prototype, p50, 5 alternating rounds, 1T / 4T. c4: arXiv 100k 0.99x / 0.98x, DBpedia 100k 1.10x / 1.09x, SIFT 1M 1.04x / 1.03x, arXiv 1M 1.10x / 1.09x; the best of the cells the rule names is +9.7% (DBpedia 100k, 1T), under 10%. c4d: 0.95x / 0.99x, 0.97x / 1.01x, 0.90x / 0.99x, 0.96x / 1.01x, so up to 10% slower at 1T (limit 2%). Builds with functions aligned to 64 bytes lose the same at 1T on c4d (0.88x to 0.98x), so it is not code placement. Hits, raw scores and certificates are identical.
**Rejected:** Using it on Intel only: a vendor switch and a second kernel for at most 10%, and nothing at 100k × 768.
**Not measured:** Why Zen 5 is slower. The prototype also builds the query vectors with `vpermd` instead of broadcasts and inserts, and the two changes were not separated.
**Revive if:** a variant is no slower than the `i64` epilogue on Zen 5 at 1T, or single-query latency on Intel at 1M docs becomes a priority.
**Refs:** branch [`q1-i32-epilogue`](https://github.com/mhcurylo/ultrafine/tree/q1-i32-epilogue) at `32f8f3d`: prototype (`score_tile_i32_avx512vnni` in `rust/src/simd/avx512.rs`) and the kill test (`bench/kill_q1_epilogue.py`); D-099, D-151, D-154.

## D-166 IMPLEMENTED: Keyword keys held by one slot live in hash-sorted arrays with their text (2026-12-23)
Closes D-141. Amends D-104 (fold cost of a unique-keyword index).
**Decision:** A keyword index keeps each key in one place. Keys with one slot are in arrays sorted by `hash64`: hash, slot, text end, plus the concatenated text (16 bytes per key plus its bytes). Repeated keys, and keys added since the arrays were built, are in a hash table of `(String, RoaringBitmap)`. A key moves to the table on its second slot. The arrays are rebuilt by a linear merge once changes exceed `max(keys / 8, 4096)`, after an index build and on open. Delta layers build no arrays. Scalar strings are no longer repeated in the array-item map.
**Why:** 1M unique 36-byte keys, dim 64, M5, 5 alternating rounds against `6d945e1`: index 614 -> 70 MB after a bulk load, 52 MB after a build. `eq` search p50 1.71 -> 1.67 us in memory, 1.79 -> 1.83 us on disk (1 KB payloads); p99 -14% and +3%. Bulk upsert -19% and -1%. `in` over 100 keys -30%. Longest write that folds: 212 -> 5 ms and 220 -> 29 ms. With 10 or 1,000 rows per key: memory -50%, `eq` search p50 within 1%.
**Rejected:** D-141's 12-byte `(hash64, slot)` array without the text. A hash match is then checked against the payload, which fails D-141's 10% rule: `eq` search p50 on disk +16% with 1 KB payloads (+30% with 8 KB, one run), `eq` count p50 0.25 -> 0.54 us in memory.
**Known costs:** `eq` count p99 on unique keys 0.38 -> 0.46 us in memory; D-141's 10% rule was applied to searches. An in-memory write that no reader shares and that triggers a rebuild takes about 17 ms at 1M unique keys (0.4 ms before), once per about 125k changes, under the store lock.
**Not measured:** x86 and arm64 servers; open-loop p99 with concurrent writers.
**Revive if:** the rebuild shows in open-loop request p99 (move it to `fold_deltas`, as for D-117).
**Refs:** `rust/src/filter/index/keyword.rs` (`KeywordKeys`), [`rust/examples/keyword_index.rs`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/rust/examples/keyword_index.rs) (the A/B harness), `near_unique_keywords_match_brute_force` in `rust/src/filter/index/tests.rs`; branch [`keyword-12byte`](https://github.com/mhcurylo/ultrafine/tree/keyword-12byte) at `2eee1f8`: the rejected 12-byte form and its kill test (`rust/examples/keyword_index_kill.rs`, run with `mem 1000000 64 0`, `disk 1000000 64 1000` and `disk 200000 64 8000`); D-044, D-071, D-104, D-117, D-141.

## D-167 ACCEPTED: Tile-level fast-reject for L2 and Dot scans from block-128 norm bounds (2026-12-23)
Closes D-156.
**Decision:** Unfiltered `Q=1` L2 and Dot scans drop a 16-doc tile when its largest Stage-1 centre plus the largest error, with the norm bounds of its 128-doc block, is below the skip threshold. Bounds take 32 bytes per block (250 KB at 1M docs), not D-156's 16: `N^2 U` needs up to 112 bits. No format, result or certificate change. Before the merge, a c4 A/B with function-aligned builds must show Cosine no more than 2% slower.
**Why:** `main` at `3ac8250` against the prototype, `Q=1` p50, 5 alternating rounds, c4a / c4d / c4. SIFT 1M L2: 1T 1.38x / 1.47x / 1.62x, all cores 1.28x / 1.38x / 1.54x. SIFT 1M Dot: 1T 1.22x / 1.36x / 1.47x, all cores 1.18x / 1.34x / 1.46x. arXiv 1M L2: 1T 1.09x / 1.11x / 1.06x. No L2 or Dot cell of D-156's rule is slower. Hits, raw scores and certificates are identical.
**Known costs:** SIFT 1M with norms scaled 0.5 to 1.5 inside every block, L2: 0.90x on c4d at 1T, 0.94x on c4 on all cores.
**Open:** Cosine on c4 at 1T, whose scan source is unchanged: 0.97x on SIFT (rounds 0.88x to 1.05x), 0.92x on scaled SIFT (0.92x to 0.98x).
**Not measured:** batches (unchanged), filtered scans, AVX2.
**Refs:** branch `l2-tile-reject` at `a015c21`: `push_tiles` in `rust/src/engine/metric.rs`, `block_skip_implies_skip` in `lean/Ultrafine/Guard/MetricCheck.lean`, `tile_rejection_preserves_ties_and_deletes` in `rust/tests/component_with_ties.rs`, and the A/B harness `rust/examples/metric_ab.rs`; D-156.

## D-168 KILLED: A per-doc in-RAM copy of zero points and steps for sparse gathers (2026-12-23)
Closes D-147.
**Decision:** Sparse gathers keep reading `tile_zps` and `tile_steps`.
**Why:** The rule asked for 15% at 1M for m = 1,024 and 10,000, with no cell more than 2% slower. `main` at `3ac8250` (with D-162) against the prototype, arXiv 1M, `Q=1` 1T p50, 5 alternating rounds: c4a 1.17x and 1.18x, c4d 1.12x and 1.10x, c4 1.19x and 1.11x. c4d at 10% is 0.98x at 1T and 0.97x on all cores. Hits, raw scores and certificates are identical.
**Known costs:** the copy adds 96 bytes per doc at 768 dims, about 11% more code RAM.
**Rejected:** reading the copy at every density: 0.92x on M5 at 100k and 10%. The prototype reads it only from 32 slots per doc.
**Revive if:** D-157 is rejected for good and scattered filters are still where we trail; one caller per core gained most (c4a 1.35x, c4d 1.38x, c4 1.11x at m = 1,024).
**Refs:** branch `sparse-meta` at `dc2e7d4`: the prototype and the kill test (`rust/examples/gather_ab.rs`); D-147, D-148, D-157, D-162.

## D-169 IMPLEMENTED: Tile-level fast-reject for L2 and Dot scans (2026-12-23)
Closes D-167.
**Decision:** Merged as D-167 describes.
**Why:** D-167's condition holds. c4, builds with functions aligned to 64 bytes, 12 alternating rounds, `Q=1` p50, 1T / all cores: Cosine 0.995x / 1.014x on SIFT 1M and 0.998x / 0.998x with scaled norms, so the losses in D-167 were noise or code placement. SIFT 1M L2 1.54x / 1.47x, Dot 1.46x / 1.38x (3 rounds).
**Known costs:** L2 with norms scaled 0.5 to 1.5 inside every block, same builds: 0.98x / 0.95x; the losses in D-167 stand.
**Refs:** `push_tiles` in `rust/src/engine/metric.rs`, [`rust/examples/metric_ab.rs`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/rust/examples/metric_ab.rs); D-156, D-167.

## D-170 KILLED: Row-major doc-contiguous `u8` INT8 layout in place of the `UFV3` tiles (2026-12-24)
Closes D-157.
**Decision:** Keep the 16-doc tiles in memory and in the file. The row layout stays on a branch that may be rebased one day.
**Why:** It fails D-157's rule on c4: arXiv 1M `Q=8` 1T is 0.84x (limit 0.90x). Production code against the faster of `main` (`539b22f`) and `main` with its large arrays 64-byte aligned, p50, 5 alternating rounds, c4 / c4d at 1T and 4T, c4a at 1T and 8T:
- Unfiltered `Q=8`, 768 and 1536 dims: c4 0.84x to 1.09x, c4d 0.93x to 1.16x, c4a 1.02x to 1.04x.
- Unfiltered `Q=1`, 384 to 1536 dims: c4 0.97x to 1.02x, c4d 0.96x to 1.05x, c4a 0.89x to 1.03x.
- Unfiltered `Q=2` and `Q=4`: down to 0.83x on c4, 0.91x on c4d, 0.86x on c4a.
- Filtered, arXiv 1M: c4 1.9x to 5.1x, c4d 1.5x to 4.3x, c4a 1.4x to 6.0x.

Hits, raw scores and certificates are identical.
**Known costs:** The branch keeps the file format and converts on load, which takes 1.5x (c4), 1.9x (c4d) and 2.3x (c4a) as long.
**Open:** The c4 loss depends on the host. A 3-round run on another c4 VM, where `main` was slower, gave 1.18x in the same cell; byte order, huge pages and prefetch settings did not explain it. The first run decides, as the rule was fixed before it.
**Rejected:** Scoring two docs per pass for `Q=1` on ARM: 1.2x faster in cache on M5, but 0.73x to 0.89x on c4a at 1T.
**Not measured:** A file in row order, which would remove the conversion.
**Revive if:** 0.5.0 breaks the format anyway, or scattered filters matter more than unfiltered search; and unfiltered `Q=1` and `Q=4` on c4a are no longer slower. Then repeat D-157's rule on several c4 hosts.
**Refs:** branch [`row-major`](https://github.com/mhcurylo/ultrafine/tree/row-major) at `328bb11`: `rust/src/engine/rows.rs`, `rust/src/simd/rows/`, and the A/B harness `rust/examples/rows_ab.rs` (`UF_ALIGN=1` aligns the arrays); it passes `cargo xtask verify` and conflicts with `main` at `5821460` in `rust/tests/differential_lean.rs`. D-131, D-142, D-154, D-157, D-162, D-168.

## D-171 PROPOSED: Review four performance kills for causes that were not the idea's (2026-12-24)
Concerns D-020, D-158, D-165 and D-170.
**Decision:** Recheck the four entries with the `kill-test` skill and `rust/examples/kill_test`, the cheapest first. One closing entry gives each a verdict: stands, overturned, or a new PROPOSED entry. Rules set before the original runs stay as they were.
- **D-020, no run.** Its reason for closing the x86 batch kernels, "the shared epilogue dominates, so no hoist can win", did not hold: D-154 changed the epilogue and gained 15% to 79% on AVX-512 at `Q=8`. Record that, and check whether D-099 and D-154 also cover AVX2. Its other three items are not in question.
- **D-165, no run.** Rechecked on c4d with hardware counters: about 1.09x in cache (4,096 × 768), 0.85x to 0.98x from memory with the same 2 KB prefetch. Expected verdict: stands. Why it stalls from memory is not known.
- **D-170, c4 and c4d.** The cell that decided it, arXiv 1M `Q=8` at 1T, was 0.84x on one c4 host and 1.18x on another. Repeat it on three c4 hosts, with each host's memory bandwidth ([`bench/cloud/mem_probe.sh`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/cloud/mem_probe.sh)) and two builds. Its `Q=1` losses, down to 0.97x on c4 and 0.96x on c4d, also break D-157's 2% limit, so repeat those too: the kill stands if either loss does.
- **D-158, last.** Measured only on one thread of an M5, and no prototype is named. Build one kernel without `vsub`, as its Revive line asks, and run it on c4 and c4a. Stop unless it beats `UFV3` by 20% there.
**Why:** One of the four is known to be wrong in part, and two were decided by a single host or a single Mac. D-156 is the pattern: it ruled out cosine from a `Q=1` run on a Mac, and batches were not measured.
**Rejected:** Rechecking every KILLED entry: most rest on geometry, load tests or API reasons that counters do not touch.
**Refs:** `.claude/skills/kill-test/SKILL.md`, `rust/examples/kill_test`, `rust/examples/rows_ab.rs` on branch `row-major` at `328bb11`; D-092, D-099, D-154, D-156, D-157, D-169.

## D-172 PROPOSED: Batch scans drop whole tiles, for every metric (2026-12-24)
Amends D-156, which rejected cosine, and D-169, which covers only `Q=1` L2 and Dot.
**Decision:** The batch kernel returns the 16 Stage-1 centres of a tile and their maximum per query. A tile whose maximum plus the largest error cannot reach the query's cutoff is dropped before its error terms are computed. Cosine tests the cutoff itself, L2 and Dot the block bounds of D-169. No format, result or certificate change.
**Before a merge:** an arm kernel, the current path as the fallback on every other CPU and for `i64` groups, the Lean link for batches, differential tests with ties and deletions, then the kill test below. The prototype is AVX-512 VNNI only, and the test suite has not run on it.
**Why:** On `main`, 12% of a batch of 8 at arXiv 1M and 1T is spent on scores after the kernel (6.5% at 4T). D-156 rejected cosine from a `Q=1` run on an M5; a batch shares the kernel's cost, so the same work weighs more. Prototype on c4d, AVX-512 VNNI, unfiltered `Q=8`, one binary, 3 rounds, against the faster of two builds of the release path, 1T / 4T. SIFT 1M: L2 2.92x / 1.42x, Dot 2.42x / 1.22x, cosine 1.64x / 1.10x. arXiv 1M: L2 1.42x / 1.04x, Dot 1.26x / 1.04x, cosine 1.12x / 1.02x. Hits, raw scores and certificates are identical.
**Known costs:** At 8,192 docs × 768 on 4 threads there is no gain (cosine 1.01x, Dot 1.00x). Cosine needs the lanes of a kept tile picked without a branch; with one, that cell was 0.99x.
**Not measured:** c4, arm, AVX2, `i64` kernel groups, filtered batches (unchanged), `Q` other than 8 with the final prototype.
**Open:** Whether `cosine_lazy_skip_is_push` and `block_skip_implies_skip` cover the batch path as they stand.
**Kill test:** `rust/examples/kill_test` in full on c4a, c4d and c4, plus `Q=2`, `4` and `32`, arXiv 100k and 1M and SIFT 1M, two builds each. Keep each metric on its own if `Q=8` at 1M and 1T gains `>= 10%` on two of the three machines, with no cell more than 2% slower.
**Refs:** `push_tiles` in `rust/src/engine/metric.rs`, `rust/src/simd/batch/`, `rust/examples/kill_test`; D-154, D-156, D-162, D-169.

## D-173 IMPLEMENTED: Batch tile skip for L2, Dot and cosine (2026-12-25)
Closes D-172.
**Decision:** Built as D-172 describes, for unfiltered batches on AVX-512 VNNI and `i8mm` with `i32` kernel groups. Other CPUs, `i64` groups and filtered batches keep their path. Cosine for `Q=1` stays as D-156 left it.
**Why:** D-172's kill test on the merged code, tile skip on against off in one binary, two builds, `Q=8`, 1M docs, 1T, c4 / c4d / c4a. SIFT: L2 2.37x / 2.84x / 2.08x, Dot 2.04x / 2.58x / 1.77x, cosine 1.52x / 1.70x / 1.42x. arXiv: L2 1.20x / 1.31x / 1.27x, Dot 1.14x / 1.29x / 1.19x, cosine 1.06x / 1.07x / 1.10x (the lower build each). None of the 342 unfiltered batch cells (`Q` 2 to 32, 1T and 4T) is below 0.998x. Results are identical.
**Cosine:** passes the 10% rule on SIFT but not clearly on arXiv, and D-172 does not say which dataset decides. The user keeps it: it costs nothing measurable in a batch, and all metrics take one path.
**Known costs:** Against the previous code in separate binaries: c4 L2 `Q=8` at 8,192 docs and 4T 0.975x (0.96 to 1.01), c4a filtered cosine `Q=8` at 4T 0.98x (0.92 to 1.02), c4d cosine `Q=1` at 1M and 1T 0.99x. `Q=1` cosine at 1M on c4 varies by 7%, so a small loss there is not excluded.
**Rejected:** Testing all 8 tiles of a window at once for L2 and Dot: up to 3% faster in batches on c4a, but `Q=1` at 8,192 docs lost 4% to 5% there in three code layouts. Cause not known.
**Refs:** `push_tiles` in `rust/src/engine/metric.rs`, `CentreSink` in `rust/src/simd/batch/mod.rs`, `rust/examples/kill_test`, Lean `cosine_tile_drop_is_push` and `block_drop_is_push_later`; D-156, D-169, D-172.

## D-174 IMPLEMENTED: Tile skip for one cosine query (2026-12-25)
Amends D-156, which rejected cosine, and D-173, which left it out for `Q=1`.
**Decision:** One unfiltered cosine query drops a tile whose largest centre plus the largest error cannot reach the cutoff, as batches do, on every CPU. All metrics take one path. On AVX2 the kernel finds each tile's largest centre without a branch, also for L2 and Dot.
**Why:** Rule fixed before the run: SIFT 1M at 1T gains `>= 10%` on two of c4, c4d and c4a, with no cell more than 2% slower. Tile skip on against off in one binary, the lower of two builds, `Q=1`, 1M docs, 1T, c4 / c4d / c4a. SIFT 1.15x / 1.20x / 1.10x, with 3% deleted 1.22x / 1.32x / 1.16x. arXiv 1.02x / 1.05x / 1.04x. The lowest unfiltered cell is 0.993x (c4, arXiv 8,192 docs, 3% deleted, 4T; 1.006x in the other build). Results are identical. D-156 rested on an M5 smoke run.
**AVX2:** With a branchy maximum the skip lost up to 13% on c4d. Without the branch, SIFT 1M at 1T is 1.11x on c2d (Zen 3), 1.38x on c4d and 1.08x on c4, the last two limited to AVX2, and no unfiltered cell is below 1.00x. SIFT 100k at 1T against the previous code: L2 1.16x / 1.25x / 1.09x, Dot 1.15x / 1.25x / 1.17x.
**Not settled:** Filtered cells on c4 limited to AVX2, separate binaries, vary by 10%; five read 0.96x to 0.98x. The x86 code of L2 and Dot filtered queries is unchanged, and for cosine only the scan loop differs. On c2d the filtered cosine cells are 0.998x to 1.006x.
**Refs:** `scan_segments` in `rust/src/engine/scan.rs`, `score_tiles_values_avx2` in `rust/src/simd/avx2.rs`, `rust/examples/kill_test`, Lean `cosine_tile_drop_is_push`; D-156, D-169, D-172, D-173.

## D-175 IMPLEMENTED: Quantize without a rounding call per value (2026-12-25)
**Decision:** `prepare_unit_into` rounds by adding `1.5 * 2^52` and taking the low 16 bits. Vectors with a norm of at least `2^-100` take a loop without a branch per value; smaller ones keep the loop that flushes tiny values to 0.
**Why:** Baseline x86-64 has no rounding instruction, so `round_ties_even` was a call per value and one of the largest costs of large filtered batches. Alone at `Q=256`, 1% filter, all threads, c4d / c4 / c4a: 1M docs 1.15x / 1.16x / 1.02x, 100k docs 1.52x / 1.50x / 1.05x. Codes and `state_hash` are identical over 200,000 rows on all three and in tests at every norm.
**Rejected:** One loop with the flush inside: about 2.6x slower than the split loops on an M5.
**Refs:** `prepare_unit_into` and `round_code` in `rust/src/quant.rs`; D-176.

## D-176 IMPLEMENTED: One page-in hint per 4 KiB of exact rows (2026-12-25)
**Decision:** On Linux a mapped store calls `madvise(MADV_WILLNEED)` once per 4 KiB granule. When a query takes a major page fault, its stores forget which granules were hinted and hint them again.
**Why:** The call takes the address space's lock also for cached pages, once per query and run of rows. Alone at `Q=256`, 1% filter, all threads, c4d / c4 / c4a: 1M docs 1.12x / 1.15x / 1.26x, 100k docs 1.42x / 1.40x / 2.15x. With D-175 at 1M docs: 1.30x / 1.27x / 1.30x, no resolved cell more than 2% slower.
**Little memory:** Batches of 32 over 100k 1536-dimension rows, all threads, with the process limited to about 300 MB, against a hint per query, c4d / c4 / c4a: p50 1.01x / 1.00x / 0.99x, bytes read 1.02x / 1.04x / 1.00x. Limits fixed before the run: 1.05x and 1.10x, with over 1,000 major faults per run. c4d was run again to reach that count; on c4 it is 831 to 1,592.
**Rejected:** No hints: p50 of a cold store doubles on c4d and it reads 10x the bytes. `posix_fadvise` instead: gains less, 1.03x / 1.05x / 1.10x at 1M docs.
**Not measured:** L2 and Dot at 1M docs; network disks slower than Hyperdisk Balanced.
**Refs:** `MappedRows` and `after_exact_reads` in `rust/src/engine/exact.rs`; D-175.

## D-177 REJECTED: Per-slot versions and searches with `at_seq`; the Intel runs of D-148 are done (2026-12-25)
Closes D-064. Closes D-148.
**Decision:** Slots get no `born_seq` / `died_seq`, and no search takes `at_seq`. Bookkeeping: D-108 and D-130 decided this without closing D-064. D-148 needs no more work.
**Why:** D-108 replaced the per-slot design with retained versions, and D-130 replaced those with `store.view()`, held by the caller. The kill tests D-148 extended all ran on `c4`: D-144's in D-163, D-146's in D-160, D-147's in D-168. All three ideas were killed.
**Revive if:** D-130's condition holds: a caller needs a past `seq` it did not hold a view of, and `open_readonly_at` does not serve it.
**Refs:** D-103, D-108, D-130, D-160, D-163, D-168.

## D-178 IMPLEMENTED: Review of four performance kills: all four stand, two for other reasons than recorded (2026-12-25)
Closes D-171. Amends D-020, D-158 and D-170.
**Decision:** D-020, D-158, D-165 and D-170 stay killed. The bit split of D-158 gets a new proposal, D-179.
- **D-020 stands, its reason for x86 batches does not.** "The shared epilogue dominates, so no hoist can win" was wrong on AVX-512: D-154 changed the epilogue and gained 15% to 79% at `Q=8`. On AVX2 the kill holds by measurement: 0.81x for the rewrite (D-099), 0% for `i32` (D-154).
- **D-165 stands.** No new run. Why it is slower from memory on Zen 5 is still not known.
- **D-170 stands, because of AMD and not the c4 cell that decided it.** `row-major` against the faster of `539b22f` and `539b22f` with aligned arrays, arXiv × 768, 5 alternating rounds, two builds. c4d loses `Q=1` at 1T in both builds: 0.97x / 0.97x at 100k, 0.95x / 0.97x at 1M (limit 0.98x; one VM, rounds 0.90x to 1.07x). On c4 every cell passes as the median of three VMs, but the VMs differ: arXiv 1M `Q=8` 1T is 1.13x to 1.16x on two that read 9 GiB/s on one thread, and 0.86x on one that reads 17 GiB/s. All three report a Xeon 8581C. So the 0.84x and the 1.18x in D-170 can both be right. Against `da0916c`, which has the batch tile skip, `Q=8` is 0.87x to 1.06x on c4 and 0.89x to 1.12x on c4d, so the layout is not proposed again for unfiltered search.
- **D-158 stands by its rule, narrowly, and its reason does not hold on servers.** A kernel without `vsub`, arXiv 1M, `Q=1`, 1T, had to be 1.20x faster than both the engine and the same scan without the split, on c4 and on c4a. c4 gives 1.35x to 1.87x on two VMs, c4a 1.18x to 1.20x (1.198x at best). "Compute-bound against DRAM" came from one thread of an M5.
**Lesson:** Two c4 VMs with the same CPU name can differ by 1.8x in memory speed and reverse a result. Record memory bandwidth with every c4 run, and do not decide on one c4 VM.
**Refs:** branch [`row-major`](https://github.com/mhcurylo/ultrafine/tree/row-major) at `328bb11`, branch [`bitsplit-probe`](https://github.com/mhcurylo/ultrafine/tree/bitsplit-probe) at `2d55822`, `.claude/skills/kill-test/SKILL.md`; D-099, D-154, D-157, D-173, D-174.

## D-179 PROPOSED: Retry the 4+4 bit split for unfiltered single queries, batches first (2026-12-25)
Concerns D-158.
**Decision:** Scan the high 4 bits of every INT8 code, and read the low 4 bits only for docs that can still reach the top `k`. First extend the probe to `Q=8` and to all cores. Build it in the engine only if that passes.
**Why:** `bitsplit-probe` against the same scan without the split / against the engine at `da0916c`, arXiv × 768, cosine, `Q=1`, 1T, p50, each arm at its best prefetch distance, range over two builds:
- 1M: c4 with slow memory (9 GiB/s) 1.51x to 1.52x / 1.86x to 1.87x; c4 with fast memory (17 GiB/s) 1.45x to 1.48x / 1.35x to 1.37x; c4d 1.34x to 1.37x / 1.40x to 1.43x; c4a 1.20x / 1.18x to 1.19x.
- 100k: c4 1.39x to 1.44x / 1.42x to 1.47x; c4d 1.09x to 1.11x / 1.26x to 1.29x; c4a 1.07x to 1.14x / 1.09x to 1.10x.

3.6% of the docs need the low bits at 1M, 9.4% at 100k. The top 10 equals the engine's for all 48 queries.
**Kill test:** arXiv and DBpedia, 100k and 1M where available, 1T and all cores, on c4 (three VMs, with their memory bandwidth), c4d and c4a. Stop if `Q=8` is more than 10% slower than the engine on any machine, if any `Q=1` cell is more than 2% slower, or if `Q=1` at 1M gains less than 20% on c4 or c4d at all cores.
**Open:** The probe has one dataset, one metric and one thread, and its bounds are floats: the engine needs an integer bound for the high-bit pass, proved in Lean. Batches may lose, because they read both halves or skip less. The split needs a new file layout or a conversion on load. On an M5 with 1T it is slower (0.88x at 100k). x86 without AVX-512 VNNI was not measured.
**Rejected:** Shipping it on x86 alone for `Q=1`, next to the tiles: two copies of the codes in memory.
**Refs:** `rust/examples/bitsplit_probe.rs` on branch [`bitsplit-probe`](https://github.com/mhcurylo/ultrafine/tree/bitsplit-probe) at `2d55822`; D-151, D-158, D-174, D-178.

## D-180 IMPLEMENTED: Row layout for the INT8 codes in place of the 16-doc tiles, in memory and in `index.ufv` (2026-12-26)
Supersedes D-170. Closes D-142. Amends D-015, D-077, D-078, D-083, D-098, D-099, D-116, D-145, D-150, D-151, D-152, D-154, D-162, D-173 and D-179.
**Decision:** The codes of a doc are contiguous, in groups of 4 blocks of 32 dimensions; its zero points and steps lie the same way in a second array. One layout on every platform. `index.ufv` version 5 holds the rows as they are in RAM. Tiles and their kernels are gone. 0.5.0 ships it.
**Why:** D-170's revive condition: 0.5.0 breaks the format, and scattered filters matter more than unfiltered search. Both layouts were built from the same `main` and compared as equals, two builds each, 80 cells per machine (768 and 1536 dims, 100k to 1M docs, one query, batches, one caller per core, tenants). Speed of rows against tiles, geomean / cells ahead by over 3% / cells behind by over 3% / worst cell: c4d 2.33x / 58 / 8 / 0.93x, c4 2.16x / 68 / 3 / 0.88x, c4a 1.79x / 64 / 6 / 0.88x. All answers are exact, and results equal the tiles' in all 68 further cells.
**Known costs:** Unfiltered short vectors: 200 dims at 100k, `Q=1`, 1T 0.63x and 0.73x (two builds) on c4d, 0.82x on c4; SIFT 1M `Q=1` 0.85x at 1T and 0.90x at 8T on c4a. Unfiltered `Q=8` at 1536 dims on c4 0.88x. Rows are padded to 128 dims, not 32: no change at 128, 256, 384, 512, 768, 1024 and 1536, but +13% RAM at 200, +19% at 300, +82% at 64. The user accepts the extra RAM.
**Effect on earlier decisions:**
- **Replaced code:** scratch-tile packing (D-077), gather prefetch (D-078, the last two parts of D-083, D-162), and the tile batch kernels (D-098, D-099, D-154; the `i32` bound of D-154 stays).
- **Scan hints:** x86 keeps D-151's 2 KB; arm hints 16 KB ahead into L2, which D-152 had killed.
- **Tile skip (D-169, D-173, D-174):** kept, still 16 docs at a time.
- **`cluster_by` (D-116):** gains 1.2x to 2.3x for tenants of 4k and 65k docs, against 6x to 12x on tiles.
- **64-dim blocks (D-142):** rejected by the user at this format break; blocks stay at 32 dimensions. They save about 5% RAM at 768 dims, but 28% to 58% more docs reach Stage 1.5 in three of four datasets.
- **Reopened, not decided:** AMX (D-150's reason, a quarter-filled tile row, is gone); the bit split (D-179's gains are against tiles).
**Not measured:** x86 without AVX-512 VNNI; short vectors against competitors; the rows without the separate path for one query of up to 128 dims on x86.
**Refs:** `rust/src/simd/rows/`, `rust/src/engine/rows.rs`, `rust/src/engine/ufv.rs`; D-157, D-170, D-181, D-183.

## D-181 IMPLEMENTED: Stores are format version 3 with `index.ufv` version 5; version 2 with `index.ufv` version 4 is still read (2026-12-26)
Amends D-131 and D-132, which keep old readers out of the engine.
**Decision:** Stores and saved indexes of 0.4.0 and 0.4.1 open without `ultrafine-migrate`. The next checkpoint or compaction writes `index.ufv` version 5 and sets the manifest's `format_version` to 3; until then the store stays version 2 and 0.4.x can open it.
**Why:** Only the order of the codes differs, so the reader is one function (`read_tiles`), and nobody has to convert a store. Loading 1M x 768 from a version 4 file takes 0.21 s on c4d, 0.41 s on c4 and 0.27 s on c4a. With its own store version, 0.4.1 refuses a rewritten store as `UnsupportedFormat` and leaves it alone (checked with the released wheel); at version 2 it called the store corrupt.
**Rejected:** a conversion by `ultrafine-migrate`: a second copy of the store and a manual step for a reordering of bytes. Writing version 4: the conversion on every load and save (D-170).
**Known costs:** No way back once a store is version 3. A saved `VerifiedIndex` has no manifest, so 0.4.1 refuses one with `index.ufv` version 5 as `CorruptIndex`.
**Revive if:** another format change would add a third version to the reader; then drop version 4.
**Refs:** `OLDEST_FORMAT_VERSION` in `rust/src/disk/manifest.rs`, `read_tiles` in `rust/src/engine/ufv.rs`, `rust/tests/fixtures/index_v0_4_1.ufv`, `rust/tests/component_persistence.rs`; D-084, D-131, D-132, D-180.

## D-182 IMPLEMENTED: The rows of 16 or more `in` values are merged with roaring's multi-way union (2026-12-26)
**Decision:** One helper merges the row sets of `in`, `nin` and `any` on indexed fields: one by one below 16 sets, `MultiOps::union` from 16 on.
**Why:** One by one copies the growing result for every value, which is quadratic. M5, 1M docs, about 250 rows per value, filter alone: 50 values 279 -> 74 µs, 500 values 5.4 -> 0.2 ms on keywords; 357 -> 157 µs and 6.1 -> 1.1 ms on integers. With 2 and 8 values, keywords stay within 3% and integers lose 0.6 to 1.7 µs.
**Rejected:** merging in pairs: 0.24x to 0.5x where the values cover many rows. The union for every count: 4 to 16 µs slower for 2 or 3 values.
**Known costs:** 16 values of 25 rows: 8.4 -> 11.9 µs.
**Not measured:** x86 and arm servers. The limit of 16 comes from the M5 alone; at 10M docs with few rows per value the union lost up to 60 µs.
**Refs:** `union` in `rust/src/filter/index/eval.rs`; D-120.

## D-183 ACCEPTED: Review the constants and rules that were tuned on tiles, before 0.5.0-rc.1 (2026-12-26)
**Decision:** Sweep on c4d, c4 and c4a, idle and with one caller per core: (1) when a scan is split across threads (`SCAN_PAR_MIN_DOCS` 8192, `BATCH_SPLIT_MIN_DOCS` 512, `FINISH_PAR_MIN_DOCS` 4096, the clustered rule for batches); (2) the batch sizes 8 and 64 of the Rig adapter (D-097, D-100); (3) the 16 docs of a skip and `BOUND_DOCS` 128; (4) `GATHER_AHEAD` 8 and `RUN_DOCS` 32; (5) the separate x86 path for one query of up to 128 dims, which goes unless short vectors need it.
**Why:** Scoring a scattered doc costs a third to a tenth of what it did, so the balance between work and the cost of a split has moved. At 1M docs with a 1% filter, splitting one query over all cores gains 1.4x on c4d and 1.9x to 2.3x on c4 and c4a, against 2x to 4x on tiles. With one caller per core, not splitting is 1.3x to 1.5x faster.
**Rejected:** load-aware and time-based limits; they stay closed (D-113, D-115, D-118, D-119, D-122).
**Refs:** `rust/src/engine/scan.rs`, `rust/src/engine/segments.rs`, [`rust/examples/fanout_sweep.rs`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/rust/examples/fanout_sweep.rs), `rust/examples/fanout_load.rs`; D-180.

## D-184 KILLED: The 4+4 bit split of the INT8 codes (2026-12-26)
Closes D-179.
**Decision:** The codes stay whole. No engine prototype on the row layout, no file layout for it. Killed by the user after a kernel probe on rows.
**Why:** It speeds up single queries and slows down batches on arm, and one layout has to serve every platform. Kernel speed against the row kernels of D-180 on one c4a VM, random codes, 1T and 8T, 100k and 1M × 768 and 500k × 1536: `Q=1` 1.30x to 1.51x; `Q=8` 0.85x to 0.89x with the best way found to join the halves, below D-179's limit of 0.90x.
**What limits it:** Batches on arm are limited by the core, not by memory: the ratio is the same with 2,048 docs in cache. A 4-bit code takes the same 8-bit multiplier lane as a whole one, so the high half needs as many multiplications as the whole codes, plus the unpacking. The high half alone, without ever reading the low one, runs at 0.95x to 0.96x.
**Rejected:** The split on x86 alone: the layout and its RAM do not depend on the platform. Reading the low half only where a query of the batch needs it: 0.59x to 0.69x at arXiv's share of such docs, 0.92x at DBpedia's (0.2%).
**Not measured:** Rows with the split in the engine, on real data, with filters, with other metrics, on x86 (where `Q=8` waits for memory and could gain), or on a second c4a VM.
**Revive if:** batches wait for memory on every supported platform, or single-query speed is to count for more than batches on arm.
**Refs:** the probe on rows is the local commit `76fa0d8` (`rust/examples/bitsplit_rows.rs`), not pushed; the earlier one is in D-179; D-158, D-180.

## D-185 IMPLEMENTED: The engine keeps reading `index.ufv` version 4, also after another format change (2026-12-26)
Amends D-181, whose **Revive if** says to drop version 4 when a third version arrives.
**Decision:** `read_tiles` stays for as long as stores of format version 2 or 3 can be opened. A new version of `index.ufv` is no reason to remove it.
**Why:** The store version does not say which `index.ufv` versions a store holds. A checkpoint makes a store version 3 and can leave its large `index.ufv` at version 4 until `compact()` rewrites it. Without the reader, such a version 3 store would no longer open. The reader is one function.
**Rejected:** dropping version 4 at the next format change, as D-181 says.
**Revive if:** stores of format versions 2 and 3 are no longer opened at all, or a store's version guarantees that no file of version 4 is left in it.
**Refs:** `read_tiles` in `rust/src/engine/ufv.rs`, `OLDEST_FORMAT_VERSION` in `rust/src/disk/manifest.rs`, `rust/tests/fixtures/store_v0_4_1`, `rust/tests/component_store_lifecycle.rs`; D-181.

## D-186 PROPOSED: 4-doc PAX co-location of codes and metadata in RAM and `index.ufv` (2026-12-26)
Concerns D-180, D-181, D-185.
**Decision:** Pack 4 consecutive docs together as `[c0..c3 | m0..m3]` (`ng * 576 = ng * 9 * 64` bytes, exact 64-byte alignment for every `ng` with 0% RAM overhead except at most 3 trailing docs) instead of separate `codes` and `metas` arrays. Kill-test in an example before touching `index.ufv` (which would add format version 6).
**Why:** Separate `codes` and `metas` sit `768 MB` apart at `1M x 768`, costing 2 TLB entries and 2 DRAM row opens per scattered gather, unaligned `metas` line crossings (`96 B` at `768d`), and separate `hint_metas` in every kernel. Co-locating 4 docs keeps `c[d]` and `m[d]` within `<= 3.5 KB` (same 4 KB page up to `768d`, same 8 KB DRAM row at `1536d`) and reduces sequential scans from two memory streams to one.
**Kill test:** A/B on `c4d`, `c4`, and `c4a` for `1M x 768`, `500k x 1536`, and `128d` (`Q=1`, `Q=8`, unfiltered and 1% scattered). Stop if periodic `4 * ng * 16 B` metadata gaps regress Zen 5 or Intel sequential `Q=1` scans by more than 2%, or if 1% scattered gathers gain less than 10%.
**Refs:** `rust/src/engine/rows.rs`, `rust/src/simd/rows/mod.rs`, `rust/src/engine/ufv.rs`; D-180, D-181, D-185.

## D-187 PROPOSED: Pre-transpose 4 docs in the AVX-512 batch kernel with K-chunked groups and L2 panel tiling (2026-12-26)
Concerns D-180.
**Decision:** In `avx512::four`, transpose `lo[0..4]` and `hi[0..4]` once per group with 16 in-lane `vpunpck` instructions before `for q in 0..Q`, pre-broadcasting query words in `BatchGroup` (`640 B` vs `256 B`) so `vpdpbusd` reads memory directly with zero `fold_partials`. K-chunk the group loop (`STEP_G = 4`) across a 16-doc tile, drop the `AHEAD = 8` L1 (`T0`) floor on `Docs::From`, and for `Q > 8` tile `scan_segments_batch` over `M_BLK = 256..512` docs so one `RowBatch` stays L1/L2-resident.
**Why:** Assembly of `avx512::batch_q::<8>` shows `48` Port-5-only `vpunpck` + `24 vpaddd` in `fold_partials` (27% of the 270-instruction group loop) plus 4 ZMM stack spills in `Docs::From`. At `1536d Q=8` on Intel `c4` (`0.88x` vs tiles), `BatchGroup` (`24.6 KB`) + `AHEAD = 8` L1 prefetches (`13.8 KB`) + active docs/bufs (`15.6 KB`) exceed the 48 KB L1D; at `1536d Q=256`, 32 query tables (`786 KB`) + 128 docs (`221 KB`) overflow Zen 5's 1 MB L2.
**Kill test:** A/B on `c4` and `c4d` at `1M x 768` and `500k x 1536` (`Q=2..8`, `Q=256`, unfiltered and 1% filtered, small `m = 1000` to check `pack` overhead). Stop if small-`m` batches regress by more than 3% or `1536d Q=8` on `c4` gains less than 10%.
**Refs:** `rust/src/simd/rows/avx512.rs` (`BatchGroup`, `four`, `fold_partials`, `batch_q`), `rust/src/engine/scan.rs` (`scan_segments_batch`); D-180.

## D-188 PROPOSED: Tile skip for filtered batches and filtered queries, with a segment-global `BlockBound` for L2 and Dot (2026-12-26)
Concerns D-173, D-174.
**Decision:** Remove the `ids.is_none()` gate on `tile_reject` in `scan_segments_batch` (and extend `Identity::push_tiles` / `IntMap::push_tiles` to `Docs::Ids` for both filtered batches and filtered `Q=1`), using a segment-global `BlockBound` (`BlockBound::of(&recs)`) for filtered L2 and Dot. Interleave `(r_l2, d_hat_l2)` as `Vec<[u32; 2]>` in memory.
**Why:** Every filtered batch currently discards `tops` computed by AVX-512, re-gathers `r_l2[id]` and `d_hat_l2[id]` from two arrays `ceil(Q / 8)` times (`32x` at `Q=256`), and runs `zip_errors` and `StreamingTopK::push` on all `Q * m` pairs. Filtered L2/Dot also disables `lazy_v_skip`, paying 3 random misses per candidate. `cosine_tile_drop_is_push` and `blockOk_skips` already prove soundness for arbitrary doc subsets with no new Lean proofs.
**Kill test:** A/B on `c4d`, `c4`, and `c4a` at `1M x 768` and `500k x 1536`, 1% and 10% scattered filters, `Q=1`, `Q=8`, and `Q=256`, Cosine and L2 (including wide-norm L2 to verify no regression when the global bound rarely skips).
**Refs:** `rust/src/engine/scan.rs`, `rust/src/engine/metric.rs`, `rust/src/engine/rows.rs`, `rust/src/simd/rows/mod.rs`; D-173, D-174.

## D-189 PROPOSED: `AVX-VNNI` (256-bit `vpdpbusd`) tier and spill-free AVX2 row kernels (2026-12-26)
Concerns D-020, D-099, D-154, D-180.
**Decision:** Add `TierKind::AvxVnni` (`avx2,avxvnni`) using 256-bit `vpdpbusd` with `EpilogueWidth::I32`, and rewrite `avx2.rs` to eliminate register spills, `vphaddd` chains, repeated `vpmovsxbw` query widening, and missing `hint_metas` (comparing pre-widened `q_i16` vs exact saturation-free `vpabsb`+`vpsignb`+`vpmaddubsw`+`vpmaddwd` with the `+128 * sum` bias).
**Why:** Non-AVX-512 x86 CPUs (Intel 12th–14th gen / Meteor / Arrow Lake with `avxvnni`, and older AVX2-only servers) were not measured on rows. Assembly of `avx2::batch` shows `one::<4>` fails to unroll, spilling `acc` to `128(%rsp,%rsi)` on every query while executing `8 x vpmovsxbw` and `3 x vphaddd` (9 uops) per query, and `avx2::values` emits zero metadata prefetches.
**Open:** Coverage and CI testing for `TierKind::AvxVnni` on runners without `avxvnni` (same exclusion pattern as AVX-512 VNNI).
**Refs:** `rust/src/simd/mod.rs`, `rust/src/simd/rows/avx2.rs`; D-020, D-099, D-154, D-180.

## D-190 IMPLEMENTED: The unfiltered one-query scan on AVX-512 VNNI hints 4 KB ahead, not 2 KB (2026-12-26)
Amends D-151 and D-180.
**Decision:** Docs of more than 128 dims are hinted 4 KB ahead into L1. Docs of up to 128 dims keep 8 KB, batches keep 4 KB.
**Why:** `main` built with 2, 3 and 4 KB, two builds each, in the engine, SIFT and arXiv cut to 200 and 384 dims and at 768. c4: 1.13x to 1.21x at 1M docs, 0.99x to 1.03x at 100k. c4d, 100k to 1M: 1.02x to 1.14x on 1 thread, 0.97x to 1.04x on 4. The cell for which D-151 rejected 3 KB (768 dims, 1M, 4 AMD threads, then 2.6% slower) is now even at 4 KB.
**Known costs:** 200 dims at 300k on 4 AMD threads 0.97x in both builds. An earlier session on c4 (one binary) lost 3% to 5% at 100k on 4 threads; the separate builds, after a restart of the VM, did not. At 200 and 384 dims c4d gains 1.047x in the geomean, just under the 1.05x set for a new kernel in the same review; the user accepted it.
**Rejected:** 3 KB: 1.08x to 1.12x on c4 at 1M, a smaller gain. 6 KB: 1.12x to 1.26x on c4 at 1M, but 0.90x to 0.93x at 100k on 4 threads (one binary). An L2 hint at 4 KB, measured only with the kernel of D-192: 0.76x at 128 dims, 1M, 1 thread on c4.
**Not measured:** a second c4 host chosen for its memory speed, other metrics, one caller per core.
**Refs:** `SCAN_AHEAD` in `rust/src/simd/rows/avx512.rs`; D-151, D-154.

## D-191 IMPLEMENTED: The unfiltered one-query scan on arm sums in wrapping `i32` where the score fits (2026-12-26)
Amends D-154 and D-180.
**Decision:** The NEON scans of one query, two docs per pass, sum modulo `2^32` when D-154's bound holds for the query and the largest `||d_hat||` of the segment, else in `i64`. The docs of a pair are addressed and hinted from one pointer. Filtered searches keep `i64`.
**Why:** c4a, engine, two builds each against `main`, 8k to 1M docs, 1 and 8 threads: geomean 1.10x at 128, 200 and 384 dims (32 cells, 1.00x to 1.24x), 1.04x at 768 (12 cells; the worst, 1M on 1 thread, is 0.97x in one build and 1.14x in the other). Hits and raw scores are identical.
**Rejected:** 4 docs per pass: 0.88x to 0.98x at 200 to 768 dims from memory. 2 docs in `i64` with the new addressing: 0.99x to 1.16x, less than `i32` in cache. AVX-512 keeps `i64` (D-165).
**Still open:** the tiles stay faster for short vectors on c4a: against `main` before this change 1.29x at 200 dims, 100k, 8 threads, where the change gains 1% to 2%. The padding explains 1.14x of it.
**Not measured:** CPUs without `i8mm`, Apple chips in the engine.
**Refs:** `define_doc_kernels` in `rust/src/simd/rows/neon.rs`, `EpilogueWidth` in `rust/src/simd/rows/mod.rs`, `lean/Ultrafine/Guard/Wrap.lean`; D-154, D-165.

## D-192 KILLED: One AVX-512 kernel that scores four docs in address order, 4 block groups per pass (2026-12-26)
Amends D-180 and closes item 5 of D-183.
**Decision:** AVX-512 VNNI keeps scoring docs of more than 128 dims one by one, and keeps the separate path for one query of up to 128 dims with its hint 8 KB ahead.
**Why the kernel goes:** c4d, engine, two builds each against `main`, 8k to 1M docs: geomean 1.019x at 128, 200 and 384 dims (36 cells, 0.98x to 1.10x), where the rule set before the run asked for 1.05x. On c4 it gave 1.00x to 1.04x in one binary at the same hint distance. What it gained from memory came from the longer hint (D-190).
**Why the path stays:** scoring those docs one by one is 0.61x to 0.70x at 8k and 100k docs on c4d and 0.67x at 1M on 1 thread on c4. With a hint 2 KB ahead the path is 0.73x at 1M on 1 thread on c4. These are arms of one binary.
**What misled:** one binary with a switch showed 1.10x to 1.20x on c4d, and a kernel microbenchmark 1.27x to 1.56x in L2 on c4. On c4d the baseline arm of the binary was about 15% slower than `main` at 200 dims and 8k docs; the cause was not isolated.
**Known limit:** rows against tiles at 200 dims on c4d are 0.85x to 0.92x at 8k and 50k docs, about the 0.875x of the padding alone, and 0.74x to 0.79x at 100k, where the codes take 28.8 instead of 25.2 MB of a 32 MB L3.
**Not measured:** the clean kernel in separate builds on c4 at the 2 KB hint, and in L2 on c4 in the engine.
**Revive if:** one-query scans of indexes that fit in L2 matter, or a CPU gains 1.05x in separate builds.
**Refs:** local commits `446f202` (switches) and `75cdec8` (clean kernel), not pushed; D-180, D-183.

## D-193 KILLED: No new limits for splitting a scan across threads on the row layout (2026-12-27)
Closes item 1 of D-183.
**Decision:** `SCAN_PAR_MIN_DOCS` 8192, `BATCH_SPLIT_MIN_DOCS` 512, `FINISH_PAR_MIN_DOCS` 4096 and the clustered rule for batches stay, on all platforms.
**Why:** The batch limits are right as they are; the finer splits are faster on average on an idle machine and slower with one caller per core. The rule was set before the run: faster on average on every machine, no idle p50 more than 10% slower, no p99 more than 10% worse up to 95% load. 128, 768 and 1536 dims, 4 callers on 4 cores.
- Idle sweeps on c4a, c4d and c4, batches of 8: always splitting averages 0.98x, 0.99x and 1.00x of today (cells 0.41x to 1.46x), always finishing in parallel 0.96x, 1.01x and 1.00x (0.51x to 1.17x), no clustered rule 0.79x, 0.90x and 0.82x (0.53x to 1.30x). Batches of 64: 0.99x to 1.01x on average.
- One query splits at 6 MiB of codes instead of 8,192 docs: 1.4x to 1.9x idle at 1536 dims (c4d). With unfiltered traffic at 30% load the p50 of 4,096 scattered docs goes from 1 ms to 1.8 s. Same as D-113.
- Each thread takes 2 queries of a batch of 8: 1.2x to 1.5x idle; with scattered filters p99 7x to 13x worse at 80% filtered load, capacity 0.86x at 768 dims and 0.98x to 0.99x at the others (c4d).
- Each thread takes 8 or more queries and reads all candidates, from 8,192 docs. Scattered, c4d: capacity 0.86x at 768 dims, 0.95x at 1536, 1.00x at 128. Contiguous, up to 2 MiB per query: capacity on c4d 1.04x to 1.17x at 128 and 768 dims and 0.98x at 1536, but on c4 at 1536 dims 0.80x, with a filtered p99 3.9x worse at 80% load and idle cells down to 0.86x.
- Below 8,192 docs, shares of a batch are not rounded up to 8 queries: 1.1x to 1.5x idle for 33 to 65 queries (c4); with 33 queries capacity 0.90x (128 dims) and 0.95x (768), and p99 3.2x and 1.4x worse at 80% mixed load.
**What limits it:** Probably the total CPU time: a finer split costs more of it (shares below 8 queries lose the 8-query kernel, whole-query shares read the candidates once per thread). It pays only while cores are idle. Counters were not read.
**Not measured:** load on c4a (idle only); a second c4 host; 8 threads under load; L2 and Dot; several segments. The timings were taken on `79c2a1b`. Later code scans a contiguous filter like an unfiltered range and gathers scattered docs with fewer instructions, so the contiguous cells are the least certain.
**Revive if:** a split no longer adds CPU time, or searches know how many cores are free without the costs found in D-115 and D-119.
**Refs:** [`rust/examples/fanout_sweep.rs`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/rust/examples/fanout_sweep.rs), `rust/examples/fanout_load.rs`, [`bench/cloud/run_fanout.sh`](https://github.com/mhcurylo/ultrafine/blob/bench-archive/bench/cloud/run_fanout.sh); local commit `90d8cba` (prototype), not pushed; D-113, D-122, D-183.

## D-194 KILLED: No new values for the skip, bound, gather and Rig batch constants on the row layout (2026-12-27)
Closes items 2, 3 and 4 of D-183. Item 1 is closed by D-193, item 5 by D-192.
**Decision:** The Rig caps stay 8 (unfiltered) and 64 (filtered), a scan skips 16 docs at a time, `BOUND_DOCS` 128, `GATHER_AHEAD` 8 and `RUN_DOCS` 32 stay, on all platforms.
**Why:** No alternative met the rule set before the run on either machine that was measured, c4 (4 threads) and c4a (8 threads). A constant had to average 1.02x on every machine with no cell below 0.97x, a Rig cap 1.05x the throughput from 16 callers on with no cell below 0.95x. Averages are c4 / c4a.
- Skip 32 docs 0.97x / 0.96x, 64 docs 0.95x / 0.96x, no skip 0.86x / 0.89x (0.44x for Dot batches of 8 at 128 dims on c4). `BOUND_DOCS` 64 0.99x / 1.00x, 512 1.00x / 0.98x. 36 unfiltered cells, 128, 768 and 1536 dims, three metrics.
- `GATHER_AHEAD` 4 0.99x / 1.00x, 12 1.00x / 1.01x, 16 0.99x / 1.00x; `RUN_DOCS` 16 1.01x / 1.00x, off 1.00x / 1.00x. 48 filtered cosine cells. A second build of the same code gave 1.03x / 1.00x.
- Rig, 768 dims, 100k and 1M docs: an unfiltered cap of 16 loses 6% to 14% with 16 callers; a filtered cap of 32 falls to 0.52x (1% filter, 128 callers, c4a); a filtered cap of 128 averages 0.96x to 0.99x.
**Trade-off left out:** the filtered cap of 128 lowers the p99 of a 1% filter on c4 from 318 to 17 ms at 80% load (1M docs) and from 341 to 7.5 ms at 95% (100k docs), for 1% to 12% less throughput with 128 callers. On c4a the gain shows only at 95% load.
**Not measured:** AMD; skips finer than 16 docs, which need new kernels; L2 and Dot in the gathers; the gathers with the last metadata line hinted.
**Revive if:** the gather or skip kernels change, or the p99 near full load matters more than the throughput of the Rig coalescer.
**Refs:** `9c341d5`; `TILE_DOCS`, `BOUND_DOCS`, `GATHER_AHEAD`, `RUN_DOCS`, `MAX_BATCH_SIZE`, `MAX_FILTERED_BATCH_SIZE`; D-183, D-192, D-193.

## D-195 IMPLEMENTED: Fewer than 16 `in` values are merged as they come, and the limit for sorting grows with the store (2026-12-27)
Amends D-182.
**Decision:** `union` merges fewer than 16 sets one by one while they are built. From 16 sets on it sorts the rows if there are at most 2048, or at most 48 per 65,536 rows of the store, and uses roaring's multi-way union above that.
**Why:** D-182 built all sets before it merged them. On c4a, `in` with 4 to 12 numbers took 10% to 28% longer than before D-182 at 1M to 10M rows, and 16 numbers at 10M rows 35% longer. Now one cell of the sweep is more than 5% and 5 µs slower than before D-182: 12 text values at 4M rows on c4, 116 instead of 110 µs in two launches, on the same merge as before D-182. 100 text values at 10M rows take 107 instead of 271 µs on c4a, 500 numbers at 4M rows 5 instead of 34 ms as with D-182.
**Rejected:** moving owned sets into the multi-way union, up to 9% slower from 24 numbers on c4a; one limit of 4096 rows, 1.8x slower for 16 text values at 1M rows; sorting from 8 values on, up to 1.5x slower.
**Not measured:** AMD; stores over 10M rows. The limit per 65,536 rows was timed in one launch per machine at 4M and 10M rows.
**Refs:** `union` in `rust/src/filter/index/eval.rs`; D-182.

## D-196 IMPLEMENTED: Metadata starts on a cache line, and gathers hint its last line (2026-12-27)
Amends D-180.
**Decision:** The metadata array of the rows in RAM starts on a 64-byte line. Gathers also hint the line that holds a doc's last metadata value, except for one query on arm. `index.ufv` is unchanged.
**Why:** The array started 16 bytes into a line at some sizes. At 384 dims half the docs reach into a line that was never hinted. 1% filter, cosine, 384, 768 and 1536 dims, `Q=1` and `Q=8`, average of two builds: 1.04x on c4, 1.07x on c4d, 1.01x on c4a (1.13x to 1.24x at 384 dims, `Q=8`, 1 thread on c4d and c4a).
**Trade-off:** The rule set before the run allowed no cell below 0.97x in both builds. One is: c4a, 1536 dims, `Q=8`, 8 threads, 1% filter, 0.969x and 0.967x. The aligned array alone causes it; the reason is not known. The user accepted it.
**Rejected:** alignment without the hint, 1.00x to 1.05x and 0.92x and 0.97x in one unfiltered cell on c4d; the hint for one query on arm, 3% to 6% slower at 384 dims on 1 thread.
**Not measured:** L2 and Dot; the x86 numbers are from a build that differs only in arm code.
**Refs:** `MetaLine` in `rust/src/engine/rows.rs`, `hint_doc_metas` in `rust/src/simd/rows/avx512.rs`; D-180, D-186.

## D-197 KILLED: No pre-transposed docs, group chunks or doc panels in the AVX-512 batch kernel (2026-12-27)
Closes D-187.
**Decision:** The batch kernel stays as it is.
**Why:** The rule wanted 1.10x at 1536 dims, `Q=8`, no filter on c4, and 1.03x on average on c4 and c4d. Averages of two builds, c4 / c4d, 40 cells:
- 4 docs transposed once per group: 0.95x / 0.84x; the 1536-dim cell 0.76x / 0.39x.
- The same with 4 groups at a time: 0.97x / 0.88x; the 1536-dim cell 0.98x / 0.71x.
- The same with panels of 512 docs, only `Q=256`: 0.99x (6 cells) / 0.85x (10 cells).
**What limits it:** Probably the L1 cache: the query tables grow from 25 to 61 KB for 8 queries at 1536 dims. The unpacks were not the limit: at 768 dims, where the tables fit, lists of 1000 docs gain nothing. Counters were not read.
**Not measured:** L2 and Dot; a second c4 host; panels at 1M x 768 on c4 (out of memory); the shorter hint distance of D-187.
**Revive if:** a transposed kernel needs no larger query tables.
**Refs:** local commits `36bede7`, `4a5e3dc`, `c2bb11f` (not pushed); D-180, D-187.

## D-199 KILLED: Codes and metadata of 4 docs side by side (2026-12-27)
Closes D-186.
**Decision:** Codes and metadata stay two arrays, in RAM and in `index.ufv`. No format version 6.
**Why:** On c4d (Zen 5) searches with a random 1% filter run at 0.99x in both builds (one query 0.97x / 0.96x, 8 queries 1.01x / 1.02x); the rule asked for 1.10x. Unfiltered scans for one query on one thread run at 0.96x at 768 and 1536 dims in both builds, where the rule allowed 0.98x on every machine, so c4 and c4a could not change the outcome. At 128 dims the same scan runs at 1.14x, but the baseline in another code placement at 1.07x, and with all threads at 0.99x. 36 cells, cosine, 1M x 768, 500k x 1536 and 1M x 128, identical results.
**What limited it:** The baseline already starts the metadata on a cache line. With both arrays in huge pages a search of 10,000 scattered docs at 768 dims has about 470 dTLB misses, so there is no second TLB entry to save. The packed layout reads the same lines, takes 11% more instructions per gather and 1.7x the L2 misses in a scan.
**Rejected:** metadata behind the codes, as D-186 describes it: 0.78x and 0.69x in the same scans, because the first doc of a pack needs its metadata before the hints reach it. The numbers above are for metadata first.
**Not measured:** c4 and c4a; systems without transparent huge pages; L2 and Dot; batches above 8 queries.
**Revive if:** the arrays are no longer in huge pages, or a kernel scores a whole pack at once from memory without losing the one-query scan.
**Refs:** local commits `432cf01` (metadata last) and `5231641` (metadata first), not pushed; baseline `3924449`; D-180, D-181, D-186, D-196.

## D-200 TABLED: No `AVX-VNNI` tier and no AVX2 row kernel rewrite for 0.5.0 (2026-12-27)
Closes D-189.
**Decision:** The AVX2 row kernels stay as they are. CPUs with `avxvnni` and no AVX-512 keep running them.
**Why tabled:** It only helps x86 CPUs without AVX-512, mostly consumer and older ones. An AVX2 batch rewrite on tiles ran at 0.81x (D-099), and `i32` in the AVX2 batch kernel gained 0% (D-154).
**Not measured:** everything: nothing was built. The spills and missing metadata hints that D-189 names were not checked again after D-196, and the AVX2 row kernels have no server timings.
**Revive if:** speed on x86 CPUs without AVX-512 becomes a goal. First find what limits the kernels on such a machine, for example `c2d` (Zen 3). The `AVX-VNNI` tier also needs a machine that has it.
**Refs:** `rust/src/simd/rows/avx2.rs`; D-020, D-099, D-154, D-189, D-196.

## D-198 IMPLEMENTED: Filtered scans skip 16 candidates at a time, for cosine batches and single L2 and Dot queries (2026-12-27)
Closes D-188. Extends D-173 and D-174.
**Decision:** Docs from an id list are tested 16 at a time against the running cutoff, and a doc's error bound is read only if the doc passes with the largest error. L2 and Dot use one `BlockBound` for all docs of a segment. Single cosine queries and batches of L2 and Dot keep the old push.
**Why:** 1% and 10% scattered filters, 128, 768 and 1536 dims, 1 and 4 threads, average of two builds, c4 / c4d / c4a: cosine batches 1.12x / 1.11x / 1.13x, one L2 query 1.08x / 1.15x / 1.09x, one Dot query 1.11x / 1.22x / 1.14x. Results are identical.
**Trade-off:** The rule set before the run allowed no cell below 0.97x in both builds, with one rerun for searches that keep the old push. One cell misses it in the rerun: c4d, L2, 128 dims, widely varying norms, `Q=8`, 1 thread, 10% filter, 0.964x and 0.966x. The second build of the baseline is at 0.966x there, and the machine code differs only in offsets, so it is probably code placement. The user accepted it.
**Rule changed after the first run:** Dot batches on c4 had 16 of 72 cells below 0.97x. They were rerun with three builds of each version, compared by median: 1.00x, lowest cell 0.98x.
**Rejected:** the same for single cosine queries, 1.00x to 1.02x, and for batches of L2 and Dot, up to 23 of 72 cells below 0.97x.
**Not measured:** other filter shares; `r_l2` and `d_hat_l2` interleaved, as D-188 proposed.
**Refs:** `push_ids` in `rust/src/engine/metric.rs`, `VectorPart::bound` in `rust/src/store/vectors.rs`; D-173, D-174, D-188, D-196.

## D-201 IMPLEMENTED: `VerifiedIndex` leaves the public API in 0.5.0 without a deprecation release; `ultrafine-migrate` converts saved indexes to stores (2026-12-27)
Amends D-129 (a one-time exception; the rule stays for every other public item), D-131 and D-132 (a saved index no longer has to be rebuilt from its vectors).
**Decision:** `VerifiedStore` is the only public way to search dense vectors. `VerifiedIndex` stays as the engine inside it, but is not public in Rust or Python. `VerifiedIndexBuilder`, `PassTimings`, the Rust `SearchResult`, and the Python `SearchTimings` and `UltrafineIndexError` go with it. The bindings and the benchmarks use `VerifiedStore`; only this crate's own tests and benches reach the engine, through the `__internals` feature.
`ultrafine-migrate` takes a directory written by `VerifiedIndex.save` (`index.ufv` version 3 of 0.2.x and 0.3.x, or 4 of 0.4.x) and writes a cosine store: ids are the row numbers, payloads are `{}`, the `INT16` codes are copied. It parses the two files itself. The guarantees of D-131 hold: the source is not modified, and the store appears only after every row was compared.
**Why:** `VerifiedIndex` was an artifact of the first prototypes. It did not provide all the deterministic plumbing: it has no record ids and breaks score ties by row, so insertion order can change a result. It increased the API surface without need: a cosine store with row numbers as ids returns the same rows in the same order. D-129 is broken because the project lacks users who would need the warning (the user's call). The migration exists because the removal takes away the only public way to open saved indexes.
**Rejected:** deprecating it in 0.5.0 and removing it in 0.6.0, as D-129 asks. For the migration: reading through `__engine` (D-131: public API only); reading with published releases (0.3.2 refuses version 4 and 0.4.1 refuses version 3, so the tool would need both); accepting rows that are not unit vectors (0.3.0 and earlier did not normalize, so the index did not rank by cosine, which the store does).
**Known costs:** Code that uses it breaks without a warning first. The index kept no norms, so every migrated record has norm 1, or 0 for a zero vector. `exact_i16.bin` has no checksum: the tool compares the squared norm of each row with `index.ufv`, which does not find every damage. New `pareto` results have no `VerifiedIndex` rows to compare with older runs. `cargo semver-checks` fails until the version is 0.5.0.
**Refs:** `rust/src/lib.rs`, `python/src/index.rs`, `python/ultrafine_vec/_native.pyi`, `crates/ultrafine-migrate/src/index.rs`, fixture `tests/fixtures/index_v0_4_1`, `cargo xtask verify-migrate`, CHANGELOG 0.5.0 "Removed"; D-129, D-131, D-132.

## D-202 IMPLEMENTED: WAL version 4 salts every frame's CRC, checksums its header and allows no gap in the sequence (2026-12-27)
Amends D-133.
**Decision:** The WAL header grows from 16 to 28 bytes: magic, version, generation, a random 64-bit salt, and a CRC32 of the header. The CRC32 of a frame covers the salt and then the frame, nothing else, so an intact frame after a damaged one can still prove a sync (D-133). Frames are laid out as in version 3. For both versions, an incomplete header and a frame whose `seq` does not follow the one before it are `CorruptWal`; until now the first read as an empty log and the second was accepted. Version 3 logs are read, and appended to unsalted, until the next checkpoint starts a version 4 log. That checkpoint also makes the store version 3 (D-181), so 0.4.x refuses it as `UnsupportedFormat`.
**Why:** The search of D-133 also reads inside the bad frame, where the caller chooses the bytes. A `doc_id` that spells a frame with a valid CRC turned an ordinary torn write into "damage to synced frames", and the store no longer opened for writing. A log cut inside its header, or with a frame taken out, opened without the lost writes and without an error. The header is synced before a manifest names the file, so no crash leaves it incomplete. 0.5.0 changes the store format anyway.
**Rejected:** chaining the CRCs across frames: nothing after a damaged frame could be checked, which D-133 needs. A salt without a CRC over the header: a damaged salt would make every frame fail its CRC and the whole log read as a torn tail. Refusing version 3 logs: 0.5.0 opens 0.4.x stores directly (D-181).
**Known costs:** 12 bytes per log and 8 more bytes hashed per frame. A version 3 log keeps the `doc_id` hole until its first checkpoint. The salt is in the file and a CRC is not a MAC: whoever can read the log can still forge a frame. Damage to the last synced frames stays undetected, as in D-133.
**Not measured:** append and replay speed.
**Refs:** `3b77336`; `WalHeader` in `rust/src/disk/wal/frame.rs`, `scan_wal` in `rust/src/disk/wal/replay.rs`, `rust/tests/storage_review/{doc_id_forges_damage_proof,short_wal_header_reads_as_a_crash,wal_seq_gap_is_accepted}.rs`, fixture `store_v0_4_1`; D-012, D-133, D-181.

## D-203 PROPOSED: Interleave `r_l2` and `d_hat_l2` as `Vec<[u32; 2]>` in memory (2026-12-27)
Concerns D-188, D-198 (D-198 closed D-188 without measuring this part).
**Decision:** Store per-doc error norms as `Vec<[u32; 2]>` (`[r_l2, d_hat_l2]`) instead of two separate `Vec<u32>` columns in `QuantRows`, keeping `u_sq` separate (unused in Stage 1) and `index.ufv` unchanged.
**Why:** Separate `r_l2` and `d_hat_l2` arrays sit 4 MiB apart at 1M docs, taking two random cache-line fetches per surviving scattered doc in `push_ids`, `score_ids`, and `stage1_err` instead of one 8-byte load.
**Kill test:** A/B on `c4`, `c4d`, and `c4a` at 1M x 768 and 500k x 1536, 1% and 10% scattered filters, `Q=1` and `Q=8`, Cosine, Dot, and L2, plus unfiltered `Q=1` to confirm `stage1_errs` and AVX-512 `zip_errors` do not regress from de-interleaving. Stop if unfiltered regresses more than 2% or scattered filtered gains less than 3%.
**Refs:** `QuantRows` in `rust/src/engine/rows.rs`, `RowCodes` and `zip_errors` in `rust/src/simd/rows/mod.rs`, `rust/src/simd/rows/avx512.rs`; D-188, D-198.

## D-204 PROPOSED: `u16` per-tile dead mask in place of `[bool; 128]` for `DeadMask` scans (2026-12-27)
Concerns D-089 (which left a per-tile `u16` dead mask open).
**Decision:** Replace `[bool; STREAM_BATCH_DOCS]` expansion in `window_dead_mask` with `[u16; STREAM_BATCH_DOCS / TILE_DOCS]` (or two `u64` words), turning per-lane dead checks in `Identity::push_tiles` into `lanes & !dead_mask` and skipping fully dead tiles (`dead_mask == u16::MAX`) before `errs_of` in `Identity::push_tiles` and `IntMap::push_tiles`.
**Why:** Every unfiltered search with tombstones or TTLs expands 128 bits into 128 bytes per window and checks `dead[at + lane]` per surviving lane. Bitmasks avoid the expansion and skip all-dead 16-doc tiles before reading error norms.
**Kill test:** A/B on `c4`, `c4d`, and `c4a` at 1M x 768 and 1M x 128 (`Q=1`, `Q=8`, Cosine and L2) with 0% dead (verify `None` path is unchanged), 2% scattered dead, 25% dead, and contiguous dead blocks (0..25%). Stop if 0% dead regresses or dead-masked scans gain less than 3%.
**Refs:** `window_dead_mask` in `rust/src/engine/scan.rs`, `ChunkedBitset::copy_window` in `rust/src/util/bitset.rs`, `push_tiles` in `rust/src/engine/metric.rs`; D-089.

## D-205 PROPOSED: Contiguous metadata hints in NEON `batch_p` and `aarch64` `tops_of` codegen check (2026-12-27)
Concerns D-180, D-196.
**Decision:** For `Docs::From` in `neon::batch_p`, emit one contiguous `hint_metas(pm0, DOCS * nm)` (plus last-line hint if needed) instead of calling `hint_metas(pm, nm)` and `hint_l2(pm + nm - 1)` separately for each of the 4 adjacent docs. Inspect `tops_of` codegen on `aarch64` via `cargo xtask perf asm` (NEON lacks `vmaxq_s64`, lowering to `vcgtq_s64` + `vbslq_s64`) and test an explicit NEON `tile_tops` if `perf` shows it hot.
**Why:** Unlike `avx512.rs`, `neon::batch_p` emits up to 8x redundant `prfm` instructions on overlapping cache lines (12 hints for 6 lines at 768d, 8 hints for 1 line at 128d), pressuring the frontend and load-store queue on ARM64.
**Kill test:** `cargo xtask perf asm` on `aarch64`, then A/B on `c4a` (and Apple M5 smoke) at 128d, 384d, 768d, and 1536d (`Q=1`, `Q=4`, `Q=8`, unfiltered and 1% filtered, 1 and 8 threads). Keep only if unfiltered batches improve without regressing 1% filtered or 128d.
**Refs:** `batch_p` in `rust/src/simd/rows/neon.rs`, `tile_tops` and `tops_of` in `rust/src/simd/rows/mod.rs`, `avx512::batch_q` in `rust/src/simd/rows/avx512.rs`; D-180, D-196.

## D-206 PROPOSED: Measure `k >= 20` and `dedup_by_doc_id` before changing `INLINE_TOP` or `TopDesc` (2026-12-27)
**Decision:** Add `k = 50`, `k = 100`, `dedup_by_doc_id` (`eff_k = 40` at `k = 10`), and `128d`/`384d`/`1536d`/`3072d` cases to `microbench.rs` and the cloud sweep; then kill-test raising `INLINE_TOP` (currently 16, covering `k <= 15`) to 48 or switching `TopDesc::Heap` from sorted `Vec::insert` (`O(k)` shift) to a min-heap above `k = 64` while keeping the sorted inline array for small `k`.
**Why:** `INLINE_TOP = 16` avoids heap allocation for `k = 10` (`top_hi` needs `k + 1 = 11`), but allocates two `Vec`s per worker per query for `k >= 16` (reranking workloads `k = 20..100`) and at `k = 10` whenever `dedup_by_doc_id` runs on multi-chunk stores (`eff_k = 4 * k = 40`).
**Kill test:** A/B on `c4`, `c4d`, and `c4a` at `k = 10` (check no regression from larger `StreamingTopK`), `k = 10` with `dedup_by_doc_id`, `k = 50`, and `k = 100` (`Q=1`, `Q=8`, unfiltered and 1% filtered). Stop if `k = 10` regresses more than 1% or large-`k` / dedup gains less than 5%.
**Refs:** `INLINE_TOP` and `TopDesc` in `rust/src/engine/certify.rs`, `rust/benches/microbench.rs`.

## D-207 PROPOSED: Lazy `BatchBufs::scores` allocation and container-split parallel `Q=1` filtered scans (2026-12-27)
**Decision:** Kill-test two allocation-avoidance changes independently:
1. Move `BatchBufs::scores` (16 KiB of the 24.6 KiB per-worker buffer) to `Option<Box<...>>` initialized only when `!tile_reject`, cutting per-worker scratch to 8.5 KiB on Cosine, Dot, and L2 batches.
2. For parallel `Q=1` filtered scans (`scan_segments`), split `RoaringBitmap` by 64K container ranges instead of serially materializing `par_u32: Vec<Vec<u32>>` (up to 2 MiB at 50% selectivity on 1M docs) before Rayon starts.
**Why:** `BatchBufs::new()` zeroes 16 KiB per Rayon worker that `tile_reject` scans never read or write; serial `par_u32` collection runs on one thread before fan-out on wide `Q=1` filters.
**Kill test:** A/B on `c4`, `c4d`, and `c4a`: (1) small-`m` (`m = 1k..10k`) Cosine and L2 `Q=8` batches on 4 to 8 threads; (2) `Q=1` filtered scans at 10% and 50% scattered selectivity on 1M x 768 on 4 to 8 threads. Keep each only if target cells gain at least 3% with no cell below 0.98x.
**Refs:** `BatchBufs` in `rust/src/simd/rows/mod.rs`, `scan_segments` and `scan_segments_batch` in `rust/src/engine/scan.rs`.

## D-208 KILLED: Do not interleave `r_l2` and `d_hat_l2` as `Vec<[u32; 2]>` (2026-12-29)
Closes D-203.
**Decision:** Keep `r_l2: Vec<u32>` and `d_hat_l2: Vec<u32>` as separate columns in `QuantRows` and `RowCodes`.
**Why:** Interleaved A/B across two code-placement builds (`0` plain, `1` `-align-all-functions=6`) on `c4d-standard-8` (Zen 5, 4T), `c4-standard-8` (Xeon 8581C, 4T), and `c4a-standard-8` (Neoverse V2, 8T) over 48 scattered 1%/10% filtered cells (1M x 768 and 500k x 1536, Cosine/Dot/L2, `Q=1`/`Q=8`, 1T/allT) gave geomean speedups of `0.998/0.996` (`m1=0.991`) on `c4d`, `1.001/0.998` (`m1=0.995`) on `c4`, and `1.007/1.009` (`m1=0.998`) on `c4a`—far below the 1.03x gate. Hardware counters on `c4d` (1% `Q=1` L2) showed `dTLB-load-misses` halved (`1178 -> 579`), but `cache-misses` fell only 3% (`114.5k -> 111.0k`) and wall time moved +0.6% (`571.2 -> 567.9 us`): scattered scans are dominated by code and metadata misses, not norm loads.
**Not measured:** Corpora above 1M docs or lower dimensions (`<= 128d`) where norm arrays are a larger share of scattered memory traffic; `avx2` hosts without AVX-512.
**Revive if:** Scattered filtered profiles show `stage1_err` / `zip_errors` norm loads exceeding 5% of cycles on low-dim or multi-million-doc corpora.
**Refs:** `QuantRows` in `rust/src/engine/rows.rs`, `RowCodes` in `rust/src/simd/rows/mod.rs`; D-188, D-198, D-203.

## D-209 IMPLEMENTED: `u16` per-tile dead bitmasks and all-dead 128-doc window skipping on `DeadMask` scans (2026-12-29)
Closes D-204.
**Decision:** Replace `[bool; 128]` expansion in `window_dead_mask` with `ChunkedBitset::copy_bits_128` returning `([u16; 8], all_dead)`. Skip all-dead 128-doc windows before calling `values`/`score`/`RowBatch::values` in `Seg::push_tiles`, `Seg::push_docs`, and `scan_segments_batch`; skip all-dead 16-doc tiles (`dead_mask == u16::MAX`) before `errs_of` in `push_tiles` and `push_range_masked`; mask surviving lanes with `lanes & !u32::from(dead_mask)` in `Identity::push_tiles`.
**Why:** Interleaved 2-placement A/B across 1M x 768 and 1M x 128 (Cosine and L2, `Q=1`/`Q=8`, 1T/allT) gave `1.469/1.473x` (up to `1.974x`, instructions `-53%` to `-56%`) on `c4d`, `1.413/1.419x` (up to `1.860x`) on `c4`, and `1.396/1.416x` (up to `1.785x`) on `c4a` for contiguous 0..25% dead blocks; `1.011–1.025x` on 2% and 25% scattered dead (instructions `-8%` to `-13%` on 128d L2); and `0.996–1.014x` on 0% dead (`None` path unchanged).
**Rejected:** Skipping only `errs_of` after SIMD scoring without checking `all_dead` before `values()`/`RowBatch::values()`, which leaves contiguous dead/TTL blocks paying full SIMD dot products.
**Refs:** `ae5d9d4`, `5884a25`; `copy_bits_128` in `rust/src/util/bitset.rs`, `window_dead_mask` in `rust/src/engine/scan.rs`, `push_tiles` and `push_range_masked` in `rust/src/engine/metric.rs`; D-089, D-204.

## D-210 IMPLEMENTED: Contiguous metadata prefetch in NEON `batch_p`; kill explicit NEON `tile_tops` (2026-12-29)
Closes D-205.
**Decision:** For `Docs::From(s)` in `neon::batch_p`, emit one contiguous `hint_metas(pm0, DOCS * nm)` (with pointer-offset `ahead[d]`) instead of per-doc `hint_metas` + `hint_l2` calls. Keep scalar `tops_of` on `aarch64`; do not add a NEON `tile_tops`.
**Why:** Interleaved 2-placement A/B on `c4a-standard-8` (Neoverse V2, 1T/8T, 128d/384d/768d/1536d, Cosine) improved every unfiltered `Q>=4` cell (`1.019/1.019x` geomean, `minBoth=1.000`, `m1=0.997`), led by `Q=4` at 128d (`1.054x` 1T / `1.041x` 8T), 384d (`1.028x` / `1.022x`), 768d (`1.030x` / `1.019x`), and 1536d (`1.014x` / `1.015x`); `128d Q=8 1T` retired 5.3% fewer instructions (`193.8M -> 183.6M`) and half the branch misses (`15.6k -> 7.9k`), while 1% filtered stayed flat (`0.994/0.995x`, `>= 0.998x` vs `main1`). An explicit NEON `vcgtq_s64`+`vbslq_s64` tree `tile_tops` compiled to a 27-instruction zero-spill inner loop (vs 15 serial `cmp`/`csel` pairs in `tops_of`), but measured `0.999/0.997x` on unfiltered `Q>=4` and `1.003/0.993x` on `Q=1` with unchanged total instructions (`193.83M`), hidden inside Neoverse V2's out-of-order window.
**Not measured:** Apple Silicon and older in-order/narrow ARM64 cores (Cortex-A55/A76) for `neon::tile_tops`.
**Revive if:** A narrower ARM64 target or a much cheaper Stage-1 kernel makes `tops_of` exceed 3% of profile cycles.
**Refs:** `6de4f8c`; `batch_p` in `rust/src/simd/rows/neon.rs`; D-180, D-196, D-205.

## D-211 IMPLEMENTED: Binary min-heap for `TopDesc::Heap`; keep `INLINE_TOP = 16` (2026-12-29)
Closes D-206.
**Decision:** Replace sorted `Vec::insert` (`O(k)` shift) in `TopDesc::Heap` with an in-place binary min-heap (`heap[0]` is the minimum retained value, `O(1)` reject, `O(log k)` sift-down). Keep `INLINE_TOP = 16` unchanged.
**Why:** Interleaved 2-placement A/B across 100k x 768 (Cosine), 1M x 768 (Cosine), and 1M x 128 (L2) with `chunks2` (`k=10`, `k=10`+dedup `eff_k=40`, `k=50`, `k=100`, `Q=1`/`Q=8`, unfiltered and 1%, 1T/allT) showed the min-heap left `k=10` untouched (`1.002x` `c4d`, `0.993x` vs `m1=0.995` `c4`, `1.014x` `c4a`), gained on `k=10`+dedup (`1.015x` `c4d`, `1.003x` `c4`, `1.027x` `c4a`), `k=50` (`1.024x` / `1.011x` / `1.039x`), and `k=100` (`1.037x` / `1.024x` / `1.065x` overall; **`1.08–1.16x`** on parallel `Q=8 allT` cells across all three machines by removing `O(k)` shifts during per-chunk warmup and Rayon merges).
**Rejected:** Raising `INLINE_TOP` from 16 to 48, which measured `0.988–1.006x` on `k=10`+dedup across all three machines while enlarging `StreamingTopK` on the stack by 528 bytes per query.
**Not measured:** `k > 100` (where `O(log k)` vs `O(k)` grows further) and microsecond-scale single-segment `m < 1000` dedup scans where per-worker `Vec` allocation could matter more.
**Revive if:** Raising `INLINE_TOP` is revisited only if `k = 16..47` allocation overhead shows > 5% in `perf` on sub-millisecond scans.
**Refs:** `ca8cd34`; `TopDesc` and `insert_top_min_heap` in `rust/src/engine/certify.rs`; D-206.

## D-212 IMPLEMENTED: Stream `RoaringBitmap` ranges in parallel `Q=1` filtered scans; kill lazy `BatchBufs::scores` (2026-12-29)
Closes D-207.
**Decision:** Remove serial `par_u32: Vec<Vec<u32>>` materialization in parallel `Q=1` filtered `scan_segments`. Compute each segment's starting rank once via `bitmap.range_cardinality(0..base)`, split chunks with `bitmap.select` per Rayon worker, and stream `bitmap.range(slot_start..slot_end)` directly into the stack `id_buf`. Keep `BatchBufs::scores` inline and eagerly allocated.
**Why:** Interleaved 2-placement A/B on `1M x 768` 10%/50% scattered `Q=1` `allT` gained **`1.142/1.140x`** on `c4d`, **`1.202/1.195x`** (up to `1.277x`) on `c4`, and **`1.245/1.245x`** (up to `1.349x`) on `c4a`; on `1M x 128` 10%/50% `allT`, **`1.532/1.533x`** on `c4d`, **`1.585/1.591x`** on `c4`, and **`1.772/1.770x`** (up to `2.217x`) on `c4a`, with `-28` net LOC. Hardware counters at 50% `1M x 768` showed parallel efficiency (`task-clock / (T * wall)`) rising from `85.5% -> 95.9%` on `c4d` (with `dTLB-load-misses` `1381 -> 745`) and `67.8% -> 87.3%` on `c4a`.
**Rejected:** Lazy `Option<Box<...>>` for `BatchBufs::scores`, which measured flat on small-`m` (`m=1k..10k`) Cosine and L2 `Q=8`/`Q=16` `allT` batches (`1.001/0.993x` `c4d`, `1.001/0.994x` `c4`, `0.998/0.991x` `c4a`; zeroing 16 KiB once per worker per call is `< 0.3%` of runtime). Also rejected pure 64K container-boundary splitting for `RoaringBitmap` because a 100k-doc segment has only two 64K containers and would under-utilize 8 threads; `select`-based chunking preserves exact `chunk_pieces` load balance at any segment size.
**Not measured:** `Q > 1` batched filtered scans (which still materialize `bm_u32` once per query batch and amortize it across `Q` queries); `BatchBufs::scores` on `>= 32`-thread pools with `m < 500`.
**Revive if:** `BatchBufs::new` shows > 3% of profile cycles on high-core-count small-`m` batches, or `bm_u32` materialization shows > 3% of cycles on parallel `Q > 1` wide-filter batches.
**Refs:** `74dbeed`; `scan_segments` in `rust/src/engine/scan.rs`; D-207.

## D-213 IMPLEMENTED: Per-candidate expiry filtering for filtered and allow-list searches (2026-12-30)
**Decision:** In `StoreInner::scan_candidates`, resolve the filter and `allowed_ids` / `allowed_doc_ids` candidate set before applying TTL expiry. Add `ExpiryLayers::remove_expired_from` and `ExpiryLayers::filter_expired_cow` backed by bounded `expired_up_to(now_ms, cand.len())`: when expired rows exceed `cand.len()`, check `is_expired(slot, now_ms)` per candidate instead of materializing the full `expired_bitmap(now_ms)`. Keep `exact_bitmap` borrowed (`Cow::Borrowed`) when no candidate slot has expired. Unfiltered scans still call `expired_bitmap(now_ms)` for `ScanMask::DeadMask`.
**Why:** Previously every search built `expired_bitmap(now_ms)` across all expired slots before checking whether the query only touched a small filter or allow-list. Interleaved 2-placement A/B on 1M x 768 (`c4-standard-8` 4T, `c4d-standard-8` 4T, `c4a-standard-8` 8T) over 27 cells (0 / 100 / 50k expired, `10` and `10k` `allowed_ids`, 0.01%/1%/10% keyword and ordered filters, unfiltered, 1T/allT) gave `2.171/2.129x` (`c4`), `2.278/2.293x` (`c4d`), and `2.156/2.226x` (`c4a`) overall, and `12.58/12.49x` (`c4`), `16.43/16.10x` (`c4d`), and `13.14/14.11x` (`c4a`) across 50k-expired `<= 1%` target cells: `10 allowed_ids` `246-291x` (`1.56-1.82 ms -> 5-7 us`), `0.01%` keyword `106-139x`, `0.01%` ordered `52-78x`, `1%` keyword/ordered `2.97-4.70x`, `10k allowed_ids` `1.69-2.36x`, `10%` ordered `1.30-1.63x`, and unfiltered flat (`0.98-1.01x`). Cross-controls on untouched filter and batch-scan cells had `instr = 1.000x` and `0.986-1.029x` wall time.
**Not measured:** Workloads with large active Delta layers (`delta_len > 10k`) or `> 50%` expired ratios on `> 10%` filters where per-candidate `HashMap` lookups across Delta layers could cost more than materializing the expired bitmap once.
**Revive if:** Profiles on heavy-TTL stores with large active Deltas show `remove_expired_from` / `is_expired` exceeding 5% of search time.
**Refs:** `8737ff4`, `d011fb4`; `ExpiryLayers` in `rust/src/ttl.rs`, `scan_candidates` in `rust/src/store/search.rs`, `rust/tests/component_store_ttl.rs`.

## D-214 IMPLEMENTED: Single-pass multi-key probing and small-span slot scanning in `SortedKeys` (2026-12-30)
Amends D-117.
**Decision:** Add `OrderedKeys::probe_keys` (implemented on `SortedKeys` and `BTreeMap`) and route `probe_ordered_map` `In`/`Nin`/`Any` through it. `SortedKeys::probe_keys` deduplicates and sorts the query keys, locates disjoint merged base spans in one monotonic sweep, scans `slots` directly via `cand.contains(s)` when `total_span_rows * 2 <= cand.len()`, and otherwise runs a single pass (`in_spans`) over `cand` checking `pos[slot]` against the spans (linear scan for `<= 8` spans, branchless binary search above 8) before subtracting `removed` and checking `recent`. In `SortedKeys::probe_slots`, scan `slots[i..j]` via `cand.contains(s)` when `span_len * 16 <= cand.len()` instead of scanning `pos[slot]` across all candidates.
**Why:** Previously `probe_ordered_map` ran `probe_slots` once per key in `In`/`Nin`/`Any`, re-reading `pos[slot]` across `cand` `k` times, and single-key `Ne` with a tiny span still scanned the entire `cand` set. Interleaved 2-placement A/B across 74 cells (`c4` 4T, `c4d` 4T, `c4a` 8T; 1M x 128 and 1M x 768; 1%/5% running sets; `Ne` with 10/200/1k/10k rows; `In`/`Nin`/`Any` with 8/50/500 values; clean and dirty `removed=600, recent=600`; 1T/allT) gave `2.787/2.812x` (`c4`), `2.573/2.587x` (`c4d`), and `3.369/3.284x` (`c4a`) geomean with `-68%` to `-70%` retired instructions. Gate cells (`5%` `Nin` 50 values, 768d) gained `2.58-6.48x` (`c4`), `1.72-3.30x` (`c4d`), and `2.25-5.57x` (`c4a`); `Nin` 500 values gained `10-39x` (768d) and `29-43x` (128d) on both clean and dirty overlays. On `c4d` (Zen 5, 32 MiB L3), a `4:1` single-span crossover regressed `cand=10k, span=1k` (`10:1`) to `0.958-0.973x` (`+7k` instructions) because branchless `in_span` stayed L3-resident; raising `probe_slots`'s ratio from `4` to `16` eliminates that crossover loss while keeping `50:1` (`1.04-1.20x`) and `1000:1` (`1.06-1.15x`) wins.
**Not measured:** `probe_slots` with the adjusted `16:1` ratio was not re-benchmarked separately on cloud VMs (verified via coverage gate; `<= 10:1` reverts to the exact `in_span` path measured on `main`, and `>= 50:1` still takes `slots_in_cand`); `probe_keys` with `> 500` keys or high-churn `recent` sets (`recent > 10k`).
**Revive if:** `probe_keys` shows a crossover loss between `2:1` and `16:1` on multi-key spans, or `recent` lookups show > 3% of filter cycles before compaction.
**Refs:** `94d7574`, `d011fb4`; `OrderedKeys::probe_keys`, `in_spans`, `slots_in_cand`, `SortedKeys::probe_slots` in `rust/src/filter/index/ordered.rs`, `probe_ordered_map` in `rust/src/filter/index/eval.rs`, `rust/tests/component_meta_index.rs`; D-117.

## D-215 IMPLEMENTED: Stream `RoaringBitmap` ranges in parallel batched filtered scans (2026-12-30)
Amends D-212.
**Decision:** Drop serial `bm_u32: Vec<Vec<u32>>` materialization in `VerifiedIndex::scan_segments_batch`. Compute each segment's starting rank once via `bitmap.range_cardinality(0..base)`, split chunks per Rayon worker with `bitmap.select`, and stream `bitmap.range(slot_start..slot_end)` directly into the stack `id_buf` (matching D-212's `Q = 1` path).
**Why:** Serial `bm_u32` collection ran on one thread before Rayon fan-out and allocated up to 2 MiB at 50% selectivity on 1M docs, hurting small-to-medium parallel batches (`Q = 2..32`) before amortization caught up. Interleaved 2-placement A/B across `c4` (4T), `c4d` (4T), and `c4a` (8T) at 1M x 128 and 1M x 768 (10% and 50% scattered, `Q = 2, 4, 8, 32, 256`, 1T/allT) gave parallel target (`Q = 2, 4, 8, 32 allT`) geomeans of `1.310/1.339x` (`c4`), `1.229/1.235x` (`c4d`), and `1.279/1.253x` (`c4a`): 128d `Q = 2..8` `1.36-1.73x`, `Q = 32` `1.13-1.21x`; 768d `Q = 2..8` `1.11-1.31x`, `Q = 32` `1.05-1.08x`. Controls stayed neutral-to-positive: `Q = 256 allT` `1.020-1.024x` on all three machines, `1T` geomean `1.004-1.027x`, and cross-controls had `instr = 1.000x`.
**Not measured:** `Q > 256` filtered batches where re-iterating `RoaringBitmap` across every 8-query group (`Q / 8` passes) could eventually outweigh one serial `bm_u32` copy.
**Revive if:** `Q >= 512` filtered batches spend > 3% of cycles in `RoaringBitmap::range` iteration across groups.
**Refs:** `7d38ec5`, `d011fb4`; `scan_segments_batch` in `rust/src/engine/scan.rs`, `rust/tests/component_segments.rs`; D-212.

## D-216 KILLED: Do not parallelize `Q = 64..256` query quantization, `prepare_query`, or `RowBatch::new` (2026-12-30)
Confirms D-085.
**Decision:** Keep query quantization (`search_batch_with`), `prepare_query`, and `RowBatch::new` serial for batched searches.
**Why:** Full stage profiling on plain `main` (`Q = 64` and `Q = 256`, 1M x 768, 1% scattered filter, disk `mmap`, all cores) across `c4-standard-8` (4T), `c4d-standard-8` (4T), and `c4a-standard-8` (8T) with stage sums accounting for `99.5-100.0%` of Rust wall time showed combined `quant + prepare_query + RowBatch::new + bm_u32` was only `5.2-9.6%` at `k = 10` (`RowBatch::new` alone `0.1-0.3%`) and `1.0-4.6%` at `k = 10 + dedup` and `k = 100`, far below D-085's ~30% bar.
**Not measured:** `>= 16`-core hosts or corpora `< 100k` rows with `Q >= 256` where scan time is much smaller than query preparation.
**Revive if:** `quant + eng_prep` exceeds 15% of Rust wall time on high-core-count (`>= 16T`) or small-corpus `Q >= 256` batches after downstream merge/post/payload bottlenecks are removed.
**Refs:** `search_batch_with` in `rust/src/store/search.rs`, `prepare_query` and `RowBatch::new` in `rust/src/engine/mod.rs` and `rust/src/simd/rows/mod.rs`; D-085.

## D-217 KILLED: Do not remove or amortize per-query `getrusage` in `search_batch` (2026-12-30)
**Decision:** Keep per-query `thread_cpu_time_us` (`getrusage(RUSAGE_THREAD)`) measurement in `VerifiedIndex::finish_batch` unchanged.
**Why:** Stage profiling on plain `main` (`Q = 64` and `Q = 256`, 1M x 768, 1% scattered, all cores, disk `mmap`) across `c4`, `c4d`, and `c4a` measured `getrusage` at `0.1-0.8%` of wall time (`getrusage_ns / threads / wall`: `0.4-0.8%` at `k = 10`, `0.2-0.4%` at `k = 10 + dedup`, `0.1-0.2%` at `k = 100`), well below the 3% ceiling required to justify changing certificate accounting.
**Not measured:** macOS (`thread_info` / `getrusage` cost on Darwin) or microsecond-scale `Q >= 256` batches on `< 10k`-row stores where `256` syscalls are a larger share of wall time.
**Revive if:** Per-query `getrusage` exceeds 3% of wall time on a target batch workload (e.g. small-corpus high-`Q` batches or macOS).
**Refs:** `finish_batch` in `rust/src/engine/scan.rs`, `thread_cpu_time_us` in `rust/src/engine/mod.rs`.

## D-218 IMPLEMENTED: Parallel per-query merge, `finalize`, and `finish_segments` in `search_segments_batch` and `reduce_with` in `scan_segments`; kill `merge` cutoff propagation (2026-12-30)
**Decision:** Replace `.reduce` in `scan_segments` with `.reduce_with(...).unwrap_or_else(...)` so Rayon does not build an extra empty accumulator per fold leaf. Replace `scan_segments_batch`'s tree reduction with `scan_segments_batch_pieces`, returning `(first, rest)` fold pieces in chunk order, and add `StreamingTopK::finalize_with_rest` so `search_segments_batch` merges `top_lo`/`top_hi`/`min_lo`, classifies survivors across pieces without copying intermediate survivor buffers, and runs `finish_segments` per query in one parallel stage (keeping `FINISH_PAR_MIN_DOCS`, D-193, and dropping `rest` serially). Do not propagate `other.running_cutoff` inside `StreamingTopK::merge`.
**Why:** Stage profiling on plain `main` (`Q = 64, 256`, 1M x 768, 1% scattered) put serial `root_merge + finalize` at `7.0-21.3%` of wall time. Interleaved 2-placement A/B (`1M x 768` Cosine, `Q = 1, 8, 64, 256`, `k = 10` / `k = 10 + dedup` / `k = 100`, 1% scattered and unfiltered; 2 rounds on `c4`, 3-round clean re-test on `c4d` and `c4a`, 0 digest mismatches) gave `Q >= 8` (18 cells) geomeans of **`1.088/1.082x`** (`minBoth 1.034x`) on `c4` (4T), **`1.083/1.077x`** (`minBoth 1.022x`, `Q = 8`: `1.032/1.034x`, `Q >= 64`: `1.110/1.099x`) on `c4d` (4T), and **`1.144/1.148x`** (`minBoth 1.097x`, `Q = 8`: `1.121/1.134x`, `Q >= 64`: `1.156/1.156x`) on `c4a` (8T), with `-3.5%` to `-4.1%` instructions and flat `Q = 1` (`0.981-1.006x`). Standalone `reduce_with` (`M1.1`) gained only `1.013-1.030x` on `Q >= 8` before `M1.2` superseded it on batches (`M1.2` gained `1.052-1.136x` incrementally over `M1.1` at `Q >= 64`). Propagating `other.running_cutoff` in `StreamingTopK::merge` (`M1.3` vs `M1.1`) measured `0.997/1.003x` (`c4`), `0.958/1.003x` (`c4d`), and `1.002/0.996x` (`c4a`) with `instr = 1.000x`, because `sync_cutoff(&shared)` already propagates cutoffs across chunks during the scan.
**Rejected:** Dropping `rest` in a separate `rest.into_par_iter().for_each(drop)` loop, which added a third Rayon barrier (`~30-60 us`) and regressed `Q = 8, k = 10, filt1` to `0.883/0.845x` on `c4d` and `0.963/0.959x` on `c4a` (removing it lifted that cell to `1.051/1.024x` on `c4d` and `1.117/1.112x` on `c4a`).
**Not measured:** Open-loop load for `M1.2` (no extra Rayon fan-out is added—it reuses the existing `FINISH_PAR_MIN_DOCS` stage while removing the serial root merge); Dot and L2 `M1.2` batches; `Q > 256` where serial `drop(rest)` could grow.
**Revive if:** `Q >= 512` profiles show serial `drop(rest)` exceeding 3% of batch time, or `Q = 1` high-core-count (`>= 32T`) subtree merges show stale cutoffs.
**Refs:** `875c1db`; `StreamingTopK::finalize_with_rest` in `rust/src/engine/certify.rs`, `scan_segments` and `scan_segments_batch_pieces` in `rust/src/engine/scan.rs`, `search_segments_batch` in `rust/src/engine/segments.rs`; local `proto/batch2-killed` (`73c3c89`); D-193.

## D-219 KILLED: Do not fast-path `cosine_score` or skip the second loop in `last_passing` (2026-12-30)
**Decision:** Keep `last_passing` and `cosine_score` in `rust/src/store/search.rs` unchanged.
**Why:** Interleaved 2-placement A/B on `1M x 768` (1% scattered, `Q = 8, 64, 256`, `k = 10` and `k = 100`, plus `Q = 1, k = 100, 1T`; Cosine, Dot, L2; 0 digest mismatches) showed `last_passing` + single-test integer `cosine_score` cut total instructions by only `0.1-0.6%` (`instr = 0.994-0.999x`): Dot + L2 (15 cells) measured `0.996/0.997x` (`c4`), `0.952/0.966x` (`c4d`, host drift), `1.013/1.009x` (`c4a`); Cosine `k = 100` (4 cells) `1.026/1.010x` (`c4`), `0.941/0.976x` (`c4d`), `1.007/1.025x` (`c4a`). The `store_post` share in the stage profile comes from random DRAM loads (`slot_to_id`, `slot_to_doc_id`, `doc_norms_q20`) and allocations, not threshold rounding.
**Not measured:** Corpora `< 10k` rows with `k >= 500` where score rounding is a larger share of total search time.
**Revive if:** Profiles show `ExactScore::emitted` / `last_passing` exceeding 3% of search cycles on a target workload.
**Refs:** `last_passing` and `cosine_score` in `rust/src/store/search.rs`; local `proto/batch2-killed` (`73c3c89`).

## D-220 KILLED: Do not defer `slot_to_id`/`slot_to_doc_id` lookups out of `cosine_hits`/`metric_hits` for `&str` dedup (2026-12-30)
**Decision:** Keep `RankedHit` carrying `id` and `doc_id` and keep `dedup_ranked_by_doc_id` as on `main`.
**Why:** Deferring `slot_to_id` and `slot_to_doc_id` lookups to `read_hits` and deduplicating via `HashSet<&str>` over `self.slot_to_doc_id[h.slot]` cut instructions by `-4.3%` to `-5.2%` on `k = 100` filtered dedup (`Q = 1, 8, 64, 256`, 4 chunks per `doc_id`) and gained `1.049/1.052x` on `c4` and `1.040/1.043x` on `c4a` (with `k = 10` dedup at `0.998-1.018x`). However, on a clean 3-round `c4d` (Zen 5, placement noise `0.9949x`), it regressed `k = 100` filtered dedup to `0.972/0.992x` (`m33_q64_k100_dedup_filt1: 0.928/0.906x`, IPC `1.88 -> 1.72` despite `-5.6%` instructions and `-4%` cache misses), regressed `k = 10` dedup (`0.980/0.978x`) and non-dedup controls (`0.985/0.987x`), and dragged `M1.2` down from `1.083x` to `1.060x` when combined; `c4a` also dipped to `0.980/0.974x` on `Q = 256, k = 100` unfiltered dedup. Splitting the single random-load pass in `cosine_hits` into separate `ChunkedVec` lookups in `dedup_ranked_by_doc_id` and `read_hits` (loading `slot_to_doc_id` twice on dedup) hurts Zen 5 out-of-order memory-level parallelism more than skipping `String` clones saves.
**Not measured:** Very long `doc_id` strings (`> 100` bytes) or dedup overfetches with `> 10` chunks per document where `String::clone` dominates `ChunkedVec` pointer chases.
**Revive if:** Dedup is redesigned to borrow `&str` from a single `slot_to_doc_id` pass without splitting random loads across `cosine_hits`, `dedup_ranked_by_doc_id`, and `read_hits`, and passes 2-placement A/B on `c4d` with no cell below `0.98x`.
**Refs:** `RankedHit`, `dedup_ranked_by_doc_id`, `cosine_hits`, `metric_hits`, `read_hits` in `rust/src/store/search.rs`; local `proto/batch2-killed` (`73c3c89`).

## D-221 KILLED: Do not decode disk-backed batch payloads in parallel across Rayon workers (2026-12-30)
Confirms D-063, D-085, D-193.
**Decision:** Keep per-query `read_hits` payload CRC32 verification and JSON parsing sequential in `StoreInner::search_batch_padded_in`.
**Why:** Fanning out disk-backed `read_hits` when `total_hits >= 64` delivered large idle gains across 36 cells (`100k` and `1M x 768`, `0.1 / 1 / 8 KB` payloads, `Q = 8, 64, 256`, `k = 10, 100`, 1% scattered): `1.635/1.652x` (`c4`), `1.583/1.581x` (`c4d`), `1.811/1.789x` (`c4a`), up to `4.6-7.9x` at `100k, 8 KB, Q = 256, k = 100` (though `c4a` idle `Q = 8, k = 10` dipped to `0.809-0.845x`). Under open-loop load with `ALL_T` concurrent callers at 80% and 95% of `main` capacity, however, it reduced aggregate capacity and blew up p99 on every machine due to Rayon dispatch and cross-thread allocator contention in `serde_json::from_slice`:
- `c4` (4T): `100k` capacity `0.82-0.89x`, 95% p99 `25x-219x` worse (`2.1 -> 457 ms`, `9.6 -> 506 ms`); `1M Q = 8` capacity `0.92-0.96x`, 95% p99 `2.5x-10.7x` worse; `1M Q = 64` capacity `0.96-0.99x`, 95% p99 `1.00-1.33x`.
- `c4d` (4T): `100k Q = 8` 95% p99 `4.6-4.9x` worse; `100k p1/p8 Q = 64` capacity `0.915x`, 95% p99 `3.3-5.0x` worse; `1M p01 Q = 8` 95% p99 `3.97x` worse.
- `c4a` (8T): `100k` capacity `0.77-0.90x`, 95% p99 `15.8x-264x` worse (`2.6 -> 682 ms`); `1M Q = 8` capacity `0.93-0.96x`, 95% p99 `3.5x-10.8x` worse; `1M Q = 64` capacity `0.96-0.99x`, 80%/95% p99 `1.19-1.43x` / `1.04-1.25x` worse.
**Not measured:** Open-loop load with `PAYLOAD_PAR_MIN_HITS >= 2048` (e.g. `Q >= 64, k = 100`) or an explicit caller-opt-in single-tenant mode, or alternative allocators (`jemalloc`/`mimalloc`) reducing cross-thread `free` contention.
**Revive if:** A single-tenant latency mode or idle-pool detection (without D-115/D-119 overhead) gates parallel payload decode, or open-loop load tests at a much higher byte/hit threshold show zero capacity loss and p99 `<= 1.10x` at 80% and 95% load on all three machines.
**Refs:** `search_batch_padded_in` and `read_hits` in `rust/src/store/search.rs`; local `proto/batch2-killed` (`73c3c89`); D-063, D-085, D-193.

## D-222 KILLED: Do not cache Python payload dict key strings or hoisted hit keys in `to_py` (2026-12-30)
**Decision:** Keep `object_to_py` and `hit_to_py_dict` in `python/src/{convert,to_py}.rs` unchanged.
**Why:** Interleaved 2-placement Python A/B on `1M x 768` (`Q = 8, 64, 256`, `k = 10` / `k = 10 + dedup` / `k = 100`, payloads `off / 0.1 KB / 1 KB / 8 KB`, 0 digest mismatches) missed the 3% average gate across all 27 payload-on cells: `1.008/1.021x` (`c4`), `1.003/1.036x` (`c4d`), `1.021/1.029x` (`c4a`), with `pay = off` flat (`0.994-1.019x`) and `8 KB` flat-to-slightly-down (`0.982-1.020x`, `minBoth 0.940x` on `c4` at `Q = 256, k = 100`). Only `1 KB` payloads with nested dicts + arrays cleared 3% consistently (`1.033/1.037x` `c4`, `1.013/1.033x` `c4d`, `1.046/1.056x` `c4a`). Most of `py_out` time is constructing `PyDict`, `PyFloat`, `PyInt`, `PyString` values, and `SearchResult` namedtuples rather than allocating the payload key strings.
**Not measured:** Wide-schema payloads (`>= 30` keys per hit) with short scalar values where key creation dominates `object_to_py`, or returning columnar NumPy/Arrow batches instead of Python dicts.
**Revive if:** A columnar or struct-backed Python result API is considered, or profiles on wide-schema payloads show key `PyString` creation exceeding 5% of total Python `search_batch` time.
**Refs:** `object_to_py` in `python/src/convert.rs`, `hit_to_py_dict` and `search_result_to_py` in `python/src/to_py.rs`; local `proto/batch2-killed` (`73c3c89`).

## D-223 KILLED: Do not cache per-query Python filter objects by address in `search_batch` (2026-12-30)
**Decision:** Keep per-query `parse_filter` in `python/src/reads.rs` unchanged.
**Why:** Interleaved 2-placement Python A/B on `1M x 768` (`Q = 64, 256`, `k = 10`, `with_payload = False`, 1 and 8 shared filter references across simple `eq` and 3-term `and` dicts, plus all-distinct dict control; 0 digest mismatches) missed the 3% average gate across the 8 shared-filter cells: `1.007/1.023x` (`c4`), `1.007/1.046x` (`c4d`), `1.021/1.056x` (`c4a`), with simple `eq` at `~1.00-1.02x` and 3-term `and` at `1.018/1.032x` (`c4`), `1.025/1.075x` (`c4d`), `1.042/1.081x` (`c4a`). At 1M rows, filter parsing under the GIL is `< 2%` of total batch time compared to the scan and Rust filter grouping.
**Not measured:** Small corpora (`< 10k` rows) or deeply nested `filters=[...]` (`>= 20` clauses repeated across `Q >= 256` queries) where GIL parsing is a larger share of total call latency.
**Revive if:** After F6 removes Rust's JSON filter grouping overhead, profiling on small-corpus `search_batch(filters=...)` shows `parse_filter` exceeding 3% of wall time.
**Refs:** `search_batch` in `python/src/reads.rs`, `parse_filter` in `python/src/convert.rs`; local `proto/batch2-killed` (`73c3c89`).

## D-224 IMPLEMENTED: 1024-byte `aarch64` stack alignment for `RowQuery` and `AlignedVals`; defer `bm_base_rank` and `shared` allocations to parallel scans (2026-12-31)
Amends D-212, D-215.
**Decision:** Add `#[cfg_attr(target_arch = "aarch64", repr(align(1024)))]` to `RowQuery` and to the Stage-1 centre buffer (`AlignedVals([i64; STREAM_BATCH_DOCS])`) in `VerifiedIndex::scan_segments`. Move `bm_base_rank` (via `segment_base_ranks`) and `shared: Vec<AtomicI64>` inside the parallel `if let Some(chunk_size)` branches of `scan_segments` and `scan_segments_batch_pieces` so inline scans perform zero allocation and no `range_cardinality` call.
**Why:** In the `0.5.2-rc.1` release A/B on `c4a-standard-8` (Neoverse V2), 1T unfiltered `Q = 1` scans regressed to `0.86-0.89x` (`2.66 -> 3.01 ms` at 100k, `26.5 -> 29.8 ms` at 1M) despite bit-identical `values_i8mm::<true>` machine code (`287` instructions, `2,353M` retired instructions per 100 queries). Pinning ASLR (`setarch aarch64 -R`) and sweeping `SP` mod `1024` in 64-byte steps showed a 1024-byte stack-offset conflict with 2 MiB-aligned `codes`/`metas` (`64 mod 1024`) on Neoverse V2: bad slots doubled `l2d_cache_refill` (`1.04M -> 2.25M`), raised `l1d_cache_refill_outer` `3.7x` (`410k -> 1.52M`), and raised `stall_backend_mem` `6.4x` (`35M -> 225M` cycles). Both `RowQuery` (5/16 slow slots) and `vals` (5/16 slow slots) trigger it independently; `74dbeed` shifted `scan_segments`'s stack frame and separated their slow bands (`0.5.1`: 5/16 slow at 100k, 1-2/16 at 1M; `74dbeed`: 13/16 at 100k and 1M; `875c1db`: 10/16 at 100k, 9/16 at 1M). Aligning both `RowQuery` and `AlignedVals` to 1024 B on `aarch64` gave `0/16` slow slots across all 16 `SP % 1024` offsets on `100k x 768d` (`2.674-2.723 ms`), `100k x 1536d` (`5.658-5.713 ms`), and `1M x 768d` (`26.120-26.428 ms`), and 20/20 fast ASLR-on runs on `1M x 768d` (`26.11-26.34 ms`), with `8T` `Q = 1/8/256` and `128d`/`384d` flat.
**Known costs:** `RowQuery` grows from `3,200` to `4,096` bytes on `aarch64` (`0` bytes on `x86_64`); `AlignedVals` adds `0` bytes (`[i64; 128]` is already 1024 B).
**Refs:** `RowQuery` in `rust/src/simd/rows/mod.rs`, `AlignedVals`, `segment_base_ranks`, `scan_segments`, and `scan_segments_batch_pieces` in `rust/src/engine/scan.rs`; D-212, D-215.

## D-225 KILLED: Do not switch `avx512::values` to L2 or NTA prefetch above 256 MiB (2027-01-01)
Confirms D-151, D-190.
**Decision:** Keep `_MM_HINT_T0` at `SCAN_AHEAD = 4096 B` in `avx512::values` for all corpus sizes.
**Why:** Interleaved 2-placement A/B (`c4-standard-8` 4T and `c4d-standard-8` 4T; `100k x 768d`, `100k x 1536d`, `1M x 768d`, `500k x 1536d`; Cosine/Dot/L2, `Q = 1` 1T/4T + `Q = 8` control; 0 digest mismatches) failed both halves of the gate (`>= 10%` on `c4` `1M 1T`, no `100k` or `c4d` cell `< 0.98x`):
- `_MM_HINT_T1` at `8 KB`: `c4` gained only `1.033–1.047x` on `> 256 MiB` cells (`100k` untouched), while `c4d` regressed `8/8` `> 256 MiB` cells to `0.922–0.930x` (`0.974/0.974x` geomean).
- `_MM_HINT_T1` at `16 KB`: `c4` `1.027–1.039x`, `c4d` regressed to `0.884–0.887x`.
- `_MM_HINT_NTA` at `8 KB` / `16 KB`: `c4` collapsed to `0.424–0.514x` (`IPC 1.17 -> 0.55`), `c4d` `0.933–1.017x`.
**Not measured:** Corpora above 1M rows, multi-socket NUMA systems, or `_MM_HINT_T0` at distances between 4 KB and 8 KB gated above 256 MiB.
**Revive if:** A single-socket DRAM-bound x86 target shows `>= 10%` on `T0 @ 6–8 KB` gated above L3 without regressing Zen 5 (`c4d`) below `0.98x`.
**Refs:** `SCAN_AHEAD`, `one`, and `values` in `rust/src/simd/rows/avx512.rs`; D-151, D-190.

## D-226 IMPLEMENTED: `RoaringBitmap::Range::next_many` batching and zero-bitmap `ScanMask::Slice(&[u32])` for clean `SortedKeys` single-key `Eq` (2027-01-01)
Amends D-117, D-212, D-215.
**Decision:** (1) Replace scalar `it.next()` loops in `ScanMask::Bitmap` scans of `scan_segments` and `scan_segments_batch_pieces` with `it.next_many(&mut u32_buf[..need])`. (2) Add `SortedKeys::settle` (called from `MetadataIndex::settle_field` so loaded and freshly indexed ordered fields fold pending entries into the sorted base arrays) and `SortedKeys::exact_slice` / `MetadataIndex::exact_slice` / `MetaLayers::exact_slice`. (3) Add `OwnedCandidates::Slice(&[u32])` and `ScanMask::Slice { slots: &[u32], base }`: when an `Integer`, `Float`, or `Datetime` `Eq` filter has no Delta layers, no fallback slots, no pending overlay, and no expired rows (`!expiry.may_have_expired`), scan the already-sorted `slots` directly with `O(1)` parallel slice splitting and `O(1)` `count` / contiguous-run / cluster checks.
**Why:** Interleaved 2-placement A/B on disk-backed `mmap` stores across `c4-standard-8` (4T), `c4d-standard-8` (4T), and `c4a-standard-8` (8T) over 48 clean cells (`1M x 768d` and `1M x 128d`; `0.1%`/`1%`/`10%` integer `Eq`, `cat < 10`, compound `tenant AND cat < 10`, keyword `1%`; `Q = 1`/`Q = 8`; `1T`/`allT`) plus 2 dirty-overlay controls (0 digest mismatches) cleared both gates independently with zero regressions:
- `next_many`: **`1.075/1.078x`** on `c4` (`42/41` faster, 0 slower, min `0.998x`, max `1.351x`), **`1.076/1.079x`** on `c4d` (`42/42` faster, 0 slower, min `0.991x`, max `1.491x`), **`1.029/1.031x`** on `c4a` (`29/32` faster, 0 slower, min `0.992x`, max `1.201x`); `768d 1% 1T` `1.071x / 1.126x / 1.046x`, compound `tenant AND cat < 10` `1.020x / 1.025x / 1.013x`, dirty `1% 1T` `1.071x / 1.129x / 1.047x`.
- `ScanMask::Slice`: **`1.131/1.132x`** overall on `c4` (`24/24` target faster, 0 slower, min `0.994x`, max `1.982x`), **`1.112/1.115x`** on `c4d` (`23-24/24` faster, 0 slower, min `0.995x`, max `1.792x`), **`1.081/1.088x`** on `c4a` (`24/24` target faster, min `0.982x` untouched control, max `1.672x`). On `1M x 768d`: `eq 0.1%` `1.30x / 1.29x / 1.29x`, `eq 1% 1T` `1.21x / 1.31x / 1.12x`, `eq 1% allT` `1.34x / 1.26x / 1.12x`; on `1M x 128d eq 1%`: `1.82–1.98x / 1.39–1.79x / 1.12–1.47x`. Dirty overlays fall back to `Bitmap` cleanly (`1.000x`).
**Refs:** `SortedKeys::{exact_slice,settle}` in `rust/src/filter/index/ordered.rs`, `MetadataIndex::{exact_slice,settle_field}` in `rust/src/filter/index/field.rs`, `MetaLayers::exact_slice` in `rust/src/filter/index/layers.rs`, `OwnedCandidates::Slice` in `rust/src/store/{search,read,query}.rs`, `ScanMask::Slice` in `rust/src/store/vectors.rs` and `rust/src/engine/{scan,segments}.rs`; D-117, D-212, D-215.

## D-227 KILLED: Do not replace NEON `gather_pair_usdot` with unconditional `N = 4` L2-prefetched gather (2027-01-01)
Confirms D-191, D-194.
**Decision:** Keep `gather_pair_usdot::<true>` (`N = 2`, `prfm pldl1keep` at `GATHER_AHEAD = 8`) in `rust/src/simd/rows/neon.rs`.
**Why:** Zero-spill verified (`0 vec` in `cargo xtask perf asm`), then interleaved 2-placement A/B on `c4a-standard-8` (8T; 44 cells across `128d`/`384d`/`768d`/`1536d`, `100k`/`500k`/`1M`, `0.1%`/`1%`/`10%` scattered and contiguous, Cosine/Dot/L2, `1T`/`8T`, 0 digest mismatches):
- L2-only `N = 2` (`0.954/0.957x`) and `N = 4` (`0.973/0.968x`) regressed `1M 768d 1% 1T` to `0.860x` and `0.898x`: dropping L1 prefetch exposes L2-to-L1D fill latency.
- Dual-prefetch `N = 4` (`pldl2keep @ +8` + `pldl1keep @ +4`, `1.013/1.017x` overall) gained strongly at `>= 768d` (`1M 768d cos/l2/dot 1% 1T`: `1.038x / 1.121x / 1.164x`; `500k 1536d 1% 1T/8T`: `1.070x / 1.073x`; `1M 768d 10% 1T/8T`: `1.304x / 1.162x`), but failed the `< 0.98x` guard on `128d` (`0.893–0.974x`, `+6–9%` extra `prfm` instructions on short vectors).
**Not measured:** `ng >= 4` (`>= 512d`) dimension-gated dual-prefetch `N = 4`, or `N = 2` with dual `L2 + L1` prefetch; `dotprod`-only ARM hosts without `i8mm`.
**Revive if:** A dimension-gated (`ng >= 4`) dual-prefetch `gather_quad_usdot` (`L2 @ +8` + `L1 @ +4`) is kill-tested on `c4a` and Apple Silicon and passes `< 0.98x` across all `100k` and `1M` cells.
**Refs:** `gather_pair`, `gather_values` in `rust/src/simd/rows/neon.rs`; D-191, D-194.

## D-228 KILLED: Do not drop `+64` L2 prefetches, switch to `pldl2strm`, widen to `N = 4`, or split accumulators in `neon::values_i8mm::<true>` (2027-01-01)
Confirms D-191.
**Decision:** Keep `scan_usdot::<2, true>` with two 64-byte `prfm pldl2keep` hints per 128 B group on Linux `aarch64`.
**Why:** Zero-spill verified (`0 vec` in `cargo xtask perf asm`), then interleaved 2-placement A/B on `c4a-standard-8` (13 cells across `128d`/`384d`/`768d`/`1536d`, `100k`/`500k`/`1M`, Cosine/Dot/L2, `1T`/`8T`, plus `Q = 8` control; 0 digest mismatches) regressed `12/12` `Q = 1` cells across all five variants: `1x pldl2keep/128B` `0.837/0.842x`, `no prfm` `0.809/0.809x` (`min 0.634x` at `1536d`), `1x pldl2strm/128B` `0.849/0.845x`, `N = 4 + 1x pldl2keep` `0.793/0.784x`, and split `acc_dot`/`acc_zp` + `1x pldl2keep` `0.841/0.843x`. Instruction-level `perf annotate` on `c4a` (`17,981` samples) showed `61.5%` of cycles in `values_i8mm::<true>` sit on the first `usdot` per 64-byte doc cache line (`13.4%` doc 0 line 0, `20.0%` doc 1 line 0, `21.5%` doc 1 line 1, `6.6%` `ldp` line 1) waiting on **L2-to-L1D line fills** (counted in `stall_backend`, not `stall_backend_mem`), proving both 64-byte L2 hints are mandatory on Neoverse V2.
**Not measured:** Adding a short-distance `prfm pldl1keep` (`1–2 KB` ahead) alongside the existing `16 KB` `pldl2keep` on non-Apple `aarch64`.
**Revive if:** Dual-stage `pldl2keep @ 16 KB` + `pldl1keep @ 1–2 KB` on `#[cfg(not(target_vendor = "apple"))]` is kill-tested on `c4a` to hide the `61.5%` L2-to-L1D fill stalls.
**Refs:** `scan` and `values` in `rust/src/simd/rows/neon.rs`; D-191, D-210.

## D-229 KILLED: Do not fuse Cosine filtered `Q = 1` `score_ids` and `push_range` via a 64-doc bitmask loop (2027-01-01)
Confirms D-198.
**Decision:** Keep `RowCodes::score_ids` + `ScoreMap::push_range` for Cosine filtered `Q = 1` scans.
**Why:** Interleaved 2-placement A/B across `c4` (4T), `c4d` (4T), and `c4a` (8T) over 20 cells (`1M x 768d` and `1M x 128d`, `0.1%`/`1%`/`10%` and compound `tenant AND cat < 10`, `1T`/`allT`, plus Dot/L2 controls; 0 digest mismatches) missed the `3%` average gate on `768d 1% 1T` (`1.019x` `c4`, `1.025x` `c4d`, `1.011x` `c4a`, avg `1.018x`; overall geomeans `1.005/1.005x` `c4`, `0.992/0.995x` `c4d`, `1.010/1.011x` `c4a`) and failed the `< 0.98x` guard on small filters (`0.1%` and `tenant AND cat < 10`: `0.944–0.971x` on `c4d` with `+67–74` extra branch misses from the `while mask != 0` exit branch on warmup/small windows; `0.972–0.990x` on `c4`).
**Not measured:** Fusing `score_ids` and `push_range` without bitmask extraction (e.g. direct `acc.push_if` after a warmup threshold) or on `> 10%` scattered filters.
**Revive if:** A zero-branch-regression fused Cosine `Q = 1` path passes `>= 3%` on `768d 1% 1T` without regressing `0.1%` or small compound filters below `0.98x`.
**Refs:** `scan_segments` in `rust/src/engine/scan.rs`, `RowCodes::score_ids` in `rust/src/simd/rows/mod.rs`; D-198.

## D-230 IMPLEMENTED: Software prefetch `docs_to_read[i + 1]` and pass `SimdTier` directly in Pass-2 `finish_segments` (2027-01-01)
**Decision:** Before scoring `docs_to_read[i]` in `VerifiedIndex::finish_segments`, issue L1 CPU prefetches across the full exact row `docs_to_read[i + 1]` (`ExactStore::prefetch_doc_cpu`, 64-byte stride) and detect `SimdTier` once outside the loop via `ExactStore::dot_i16_with_tier`.
**Why:** Interleaved 2-placement A/B on disk-backed `mmap` `1M x 768d` across `c4` (4T), `c4d` (4T), and `c4a` (8T) (`1%` scattered `k = 10` and `k = 100`, `1T`/`allT`; compound `tenant AND cat < 10`; unfiltered `k = 10`/`k = 100` controls; 0 digest mismatches) cleared the `>= 3%` gate on `c4d` `k = 100` with zero regressions anywhere (`min 0.998x` across all 3 CPUs):
- Full-row prefetch (`v2`): `c4d` `1% k = 100` **`1.047–1.060x`** (`1T`) / **`1.046x`** (`4T`), `1% k = 10` `1.013–1.017x`, `tenant AND cat < 10` `1.011x` (`5/5` filtered faster, `0` slower); `c4` `1% k = 100` `1.011–1.019x`, `1% k = 10` `1.005–1.014x` (`0` slower); `c4a` `1% k = 100` `1.010–1.015x`, `1% k = 10` `1.001–1.008x` (`0` slower); unfiltered controls flat (`0.998–1.003x`).
- 4-line (`256 B`) prefetch (`v1`) gained less (`1.000–1.018x` across all machines) because a 768d exact row spans `1,536 B` (24 cache lines).
**Not measured:** Cold page-cache reads (where `madvise(WILLNEED)` via `PREFETCH_WINDOW` already handles disk page-in).
**Refs:** `finish_segments` in `rust/src/engine/finish.rs`, `ExactStore::{dot_i16_with_tier,prefetch_doc_cpu}` in `rust/src/engine/exact.rs`; D-020, D-176.
