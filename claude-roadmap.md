# `claude-roadmap.md` — Exact, Integer-First, Hardware-Aware Roadmap

Living plan. Each step is executed one at a time on `main`, reviewed, and this file is
updated (status + progress log) before the next step starts.

## Principles

1. **Integers are the source of truth.** Floats only where they can weaken pruning, never where they can change an answer.
2. **Every pruning trick has an integer bound**, proved zero-axiom in Lean and differentially tested against `ultrafine-guard`.
3. **Measure before building.** Research items carry a cheap *kill test* run first (the IVF lesson).
4. **No background threads** until a benchmark demands them.

## Baseline (already shipped)

`UFW1` WAL + atomic manifest generations + `FsyncPolicy`; `UFP1` disk payloads (crc32);
`.lock` writer exclusion; streaming compaction; roaring/range metadata indexes;
`patch_payload` / `count` / `stats` / `snapshot`; Lean `WalModel` (checkpoint, crash-prefix,
compaction, `UpdatePayload`, `Clear`; 122 zero-axiom symbols before step 4); `UFV3` vertical tiles with
`SDOT` / VNNI; `open_readonly`, `flush` / `close`, manifest metadata, storage docs.

Housekeeping: `rust/Cargo.toml` says `0.2.0` while `FEATURES.md` calls `v0.3.0` complete — reconcile at release time.
Release: no publishing to PyPI / crates.io from this plan; the maintainer sets up registries.

Order: v0.3.x (1 → 6) is done; cut v0.3.0 locally (version bump plus docs, no publishing).

### Order of work (re-plan, 2026-12-12)

Floats out of the kernel come first once the current work is done; determinism (16) lands alongside it, WASM after 14, replicas (15) parked for good.

1. ✅ **7b — closed (2026-12-12).** ✅ masked batch tiles; ✅ (b) / (e) / (f); ✗ (a) / (c) / (d) by measurement or bound; aarch64 `NeonI8mm` (SMMLA batch) added as a pinned tier, auto-select only if Neoverse V3 shows a win; SVE2 closed. Everything else on the list is closed (see Parked) except 15 and 18.
2. ✅ **17 — Integer `Dot` / `L2`.** 17.0 kill test → 17.1 integer norms → 17.2 Dot / L2 through the engine scan → 17.3 exact thresholds (cosine joined the exact contract) → 17.4 Lean, end to end into `TopKGuardrail`.
3. ✅ **16a — `state_hash()`, right after 17.1.** It then hashes only integers (`N_d`, no `f64` bits), so the hash format and the golden value are fixed once instead of being bumped when 17 lands.
4. ✅ **16 (2026-12-12) — Cross-arch CI (x86 + ARM)** on the 16a golden corpus: hash, top-k ids and certificate counts. It is the regression gate for 17.2–17.4. `tests/component_cross_arch.rs`: one BLAKE3 hash per metric over a full search transcript on 9k clustered dyadic docs (single queries + batches, filtered / unfiltered, k ∈ {1, 10, 50}, ordered / unordered). It covers hit ids, score / raw bits and every certificate field (sure winners, boundary, reads, pruned, zero-read, τ, σ), and asserts serial = parallel. On a mismatch it prints the transcripts so a cross-arch diff is readable. One CI matrix job (`verify-x86_64` / `verify-aarch64`, identical steps: fmt, clippy, Lean, ≥ 99 % coverage, microbench). Golden passes on x86_64 Linux, aarch64 Linux, M5 NEON and x86_64 AVX2 under Rosetta. Follow-ups done the same day: aarch64 tiers split into `Neon` (ARMv8.0, scalar SDOT fallback) and `NeonDotprod` (runtime-detected), so every ARM build tests both paths (closed the Linux-aarch64 coverage gap); public `set_fsync_enabled(bool)` / `fsync_enabled()` (Rust + Python) turns off every durability barrier for test suites and throwaway runs. The `test-nosync` dev feature makes it the default in our own tests: Rust suite 27 s → 14 s (the slow tests were I/O-bound; an opt-level-2 test profile gave nothing). New ARM SIMD candidate: an i8mm `SMMLA` batch kernel (and SVE2) once the runner flags confirm them.
5. ✅ **16b — Stabilization-boundary doc**, after 17.4, when "no floats inside the boundary" is true for all three metrics.
6. ✅ **11 remainder** (Linux cold run, `MADV_HUGEPAGE`).
7. ✅ **12 → 13** (sparse vectors, exact RRF).
8. ✅ **14** (group-commit WAL).
9. ✅ **16c — history-independent ties** (2026-12-12; golden unchanged, perf within noise) (`rfc-16c-id-tiebreak.md`): store search breaks exact-key ties by `id asc` in Pass 2 (dense `finish_search`, sparse heap), never by slot; Lean corollary `tie_class_survives` + sparse `RanksBefore` over an abstract tie key; permutation / churn invariance tests.
10. ✅ **16d — `with_ties`** (`rfc-16d-with-ties.md`, approved with revisions): implemented 2026-12-12 (`ordered` removed, `TiePolicy`, `ties_beyond_k`, sparse tie store, Lean gate 204; perf A/B vs `6801ca6` with `bench/ab_store.py`: M5 4 P cores 0.996–1.005× on arxiv 100k and synthetic, hits identical, `with_ties` on 8× duplicates 16 hits at 0.995×; GitHub 2-CPU runners 0.95–1.11× both directions over 3 rounds, i.e. VM noise); drop store `ordered`; `with_ties` + `max_results` parsed into `TiePolicy`; always-on `cert.ties_beyond_k`; unblocked (16c, 17.4, 14 on main).
11. **18 — WASM**: parked (2026-12-12, user: "no WASM for now"). The RFC and design stay in the row.

15 (log-shipping replicas) is parked permanently.

---

## v0.3.x — Trustworthy storage

| # | Step | Design | Proof / test | Status |
|---|---|---|---|---|
| 1 | **`verify()` + stop masking payload corruption** | Offline report re-checking `UFW1` + `UFP1` CRCs and `UFV3` / `exact_i16.bin` structure; `list()` must not turn a CRC failure into `null`. | Bit-flip tests: every corruption detected; regression for `list()`. | ✅ |
| 2 | **Block checksums for vectors** | `checksums.bin` per generation: CRC32 per 64 KiB block of every generation file, written at checkpoint; `verify()` uses it; budgeted, resumable `scrub()` on a read-only handle. | Bit-flip in any block detected; old generations without the sidecar report "unchecked". | ✅ |
| 3 | **Cursor pagination + vector export** | `list_page(filter, limit, cursor, with_vectors)`; cursor = `(layout_epoch, slot)`, invalidated by compaction / clear / reopen; exact INT16 codes + norm exported and re-imported via `upsert_exact`. | Concatenated pages == full `list()`; export → import round-trip bit-identical. | ✅ |
| 4 | **TTL as data** | Reserved `expires_at_ms`; reads hide expired records *inside* the filter (before top-k); `purge_expired(now)` emits ordinary `Delete` frames; injected clock. | Lean: `lookupAt t (purge t s) = lookupAt t s`; no new WAL op. | ✅ |
| 5 | **Point-in-time read + live backup** | `open_readonly(dir, at_seq=N)` replays the WAL prefix (sound by `crash_prefix_split`); `backup(dest)` hard-links the immutable generation + copies the WAL up to `last_seq`. | Differential: Rust replay at N == Lean replay of first N ops. | ✅ |
| 6 | **`in_memory()` + `python -m ultrafine_vec inspect`** | Thin wrappers over `stats()` / `verify()`. | Python tests. | ✅ |

## v0.4 — Beat the DRAM ceiling

Order: **11 → 9 (kill test A/B, then engine gate) → one index-format bump → 7 → 10**. The format is
settled before the batched kernels are written, so the SIMD register tiles are written once.

| # | Step | Design | Proof / kill test | Status |
|---|---|---|---|---|
| 11 | **Exact-read I/O hygiene** | Sort surviving slots before the INT16 exact reads (monotone forward I/O). `madvise(WILLNEED)` only behind a cold-cache benchmark on macOS *and* Linux (`purge` / `drop_caches`). `MADV_HUGEPAGE` on the RAM-resident code arrays, Linux only. | Bench only; no format change. | ✅ 2026-12-12. Linux (`linux_io_bench`, manual `linux-io-bench.yml`, 1M × 768d, 1T): `MADV_HUGEPAGE` on tile codes / zps / steps (advised before first touch, re-advised when growth moves the buffer). EPYC 7763 scan never → madvise 49.5–53.6 → 45.1–45.7 ms (runner default is `madvise`, ~747 MB `AnonHugePages`, = `always`); Neoverse N2 neutral (53 ms either way). Cold `WILLNEED` on vs off: exact pass x86 13.0 → 0.8 ms, ARM 21.3 → 1.8–2.1 ms. Follow-up candidate: the ARM runner has `i8mm` / `sve2` (an SMMLA tier, measure first). |
| 9 | **Low-rank integer projection + certified residual** (merges old 8 "PCA prefix" and 9 "two-sided centering") | Integer matrix `B` (k × n), frozen per generation and refit at `compact()`. No orthogonality is needed, and the INT16 reference stays unrotated. With `M = B·Bᵀ`, `e_q = c·q − BᵀB·q`, `e_d = c·d − BᵀB·d`: **`c²(q·d) = (2c·Bq − M·Bq)·(Bd) + e_q·e_d`**, exact in integers for *any* `B` (the final check in i128). Bound: `\|e_q·e_d\| ≤ ‖e_q‖·‖e_d‖` (ceil isqrt), or quantize `e_d` and bound its error. Non-orthogonal rounding only loosens the bound, never the answer. Centering is the special case `k = 1`, `B = μᵀ`. Layout: the projected block and the residual live in separate contiguous arrays (PDX-style 4-dim chunks so 8-bit SDOT / VPDPBUSD stay full speed). | Lean: the symmetric identity over `Int` plus `isqrt_ceil(n)² ≥ n` and the Cauchy–Schwarz residual bound. **Kill test, two modes kept separate:** (A) prefix-only pruning, skipping the tail (`k ∈ {64, 128, 256}`), against (B) low-rank removal plus an INT4/INT8-quantized residual (`k ∈ {1, 8, 16}`), on arxiv / dbpedia / scifact, extending `bench/kill_hadamard_centering.py` (the rank-1 centering result is below). Then an engine gate for the winner: latency and RAM against plain INT8. | ✗ parked: exact, wins warm multi-thread, loses cold (9× survivors) and 1T; branch `v0.4-int4-proto` |
| — | **Index-format bump (UFV4)** | — | — | ✗ dropped: unpublished, so formats change freely (17.1 just changes them) |
| 7 | **Batched queries (GEMM)** | Score Q queries per pass over each doc tile: BLIS-style register micro-kernels (outer loop over doc tiles, inner loop accumulating Q query accumulators against one loaded code block) on stable-Rust NEON `SDOT` / AVX2 / AVX-512 VNNI. SME2 / AMX parked (nightly-only intrinsics, no CI hardware). Helps throughput (evals, multi-query RAG, micro-batched servers), not Q = 1 latency. | Per-query bound unchanged (no Lean change); exit ≥ 3× throughput/GB at Q = 8. | ✓ NEON: 5T Q = 8 3.2–3.6× (Q = 100 3.5–4.0×), 1T ~1.7×, bit-identical; filtered batch 5T Q = 8 2.9–4.1× (m ≥ 10k); x86 kernels in CI; store-level batching open |
| 7b | **SIMD follow-ups (after the batch work)** | From the Dec 2026 dispatch review and the microbench baselines (`bench/baselines/`): (a) **✗ closed 2026-12-12 by bound** x86 batch kernels (on EPYC 7763 the AVX2 batch kernel scores 36.0 / 37.8 Mitem/s at Q = 4 / 8 vs 36.7 for the single-query scan, i.e. 0.98–1.03×, no gain, while NEON gets 1.24× at Q = 8): build the query broadcast table once per `search_batch` instead of per 128-doc call (it is 49 KiB at Q = 8 / 768d for AVX2, above L1d on all CI CPUs, and allocates in the hot path), then A/B a register-resident query-group micro-kernel (Q = 4 AVX2, Q = 8 VNNI, sub-stripe outside the block loop); (b) `dot_i16_*`: forward to `*_with_tier(detect())` only if the microbench shows no regression; (c) ✗ closed: aarch64 `NeonDotProd` vs `Neon` measured on the Neoverse-V3 runner, dotprod ≈ 16× the plain tier (which falls back to scalar SDOT); ARMv8.0-only cores are obsolete, so no NEON-without-dotprod kernel; (d) ✗ killed by estimate: NEON `dot_i16_i16` is 1.23× scalar on M5 (42 vs 52 ns at 768d), but a query makes ~13 exact boundary reads, ~0.55 µs of a ≥ 100 µs query, so even 2× would save < 0.3%; (b) ✅ `dot_i16_*` forward to `*_with_tier(detect())` (`c9568d2`); (e) ✅ dropped, together with the whole pre-UFV3 row-major family it served (`dot_i16_u8_32`, `score_doc_blocks`, `score_docs_tracked_with_tier`: NEON / AVX2 / AVX-512 bodies and wrappers, −845 lines; no `src/` caller). The scalar `score_doc_blocks_scalar` stays as the row-major test reference for the tile kernels. Fewer kernels to port in 18; (f) WAL torn-tail replay: 9.2 ms median on EPYC 9V45 (fastest 0.6 ms, bimodal) but 0.78 ms on EPYC 7763 (2.7× clean), so probably fsync variance on that runner's disk; re-check before changing code. ✅ It was the bench, not the WAL: rewriting one file per sample (truncate to 0) hits ext4 `auto_da_alloc`, whose close-time writeback the next `set_len` waits on; the bench now writes a fresh file per sample (`c9568d2`); (h) ✅ unindexed store filter regression: `PayloadStore::read_value` cloned a whole JSON `Value` per slot just to test the predicate (in-memory payloads are parsed `Value`s, not re-parsed bytes). `with_value` now matches by reference (also on store load). Same machine and script (`eq g 0`, 100k × 768d, 1%, 1T): v0.2.0 (`146d2f8`) 2.53 ms, main before ~7.0 ms, now 2.97 ms. The README's 1.173 ms/q came from a different harness: a compound `and` filter whose first `lt bucket` clause stops 99% of docs early. What remains (~27 ns/doc) is pointer-chasing 100k heap `Value` maps; `create_payload_index` is the fix for hot fields (12k QPS at 1%). (g) dense filters, **single-query masked-tile path killed**. Built it (sorted ids at F ≥ 0.1, runs of non-empty tiles scored with the unfiltered tile kernel, allowed lanes copied out) and measured at 1M, 1T: 79.9 / 76.9 / 72.9 QPS at F = 0.1 / 0.25 / 0.5, against 80.8 / 78.0 / 76.0 for the per-doc gather. So the gather is already as fast per doc as streaming tiles. The real gap to unfiltered was `validate_allowed_ids`: a bitmap over n_docs with one bit set per id, ~1.7 ms at m = 1M. ✅ Fixed with a sorted fast path (strictly increasing and last < n_docs ⇒ valid; one sequential pass): Rust 1T, m = 1M filtered 15.6 → 12.4 ms (unfiltered 12.3); Python 5T F = 0.5 107 → 116 QPS, F = 0.1 122 → 125. ✅ **Masked batch tiles** (the open item): for sorted filters with m / n_docs ≥ 0.3, each 128-doc window holding candidates is scored with the batch tile kernel and only the candidate lanes are kept. 1M × 768d, interleaved A/B (gather → masked), 5T Q = 100: F = 0.35 328 → 393 QPS, F = 0.4 322 → 391, F = 0.5 317 → 387 (Q = 8: 289 → 349); 1T Q = 100 F = 0.5 112 → 132. F = 0.25 loses (404 → 395, 1T 139 → 129), hence the 0.3 cut. Unsorted filters keep the gather. Tests: two dense filters added (long empty-window runs, unsorted); a lane mutation and a window off-by-one are both killed. | Each change: `6_scan_kernels` / `1_simd_kernels` medians against the same-CPU baseline; keep only wins on every CI CPU model (EPYC 7763, EPYC 9V45, Xeon 6). **Closing note (a):** the AVX2 batch shares only the code load + `cvtepi8_epi16` across queries; every (query, sub-stripe, block) still pays the horizontal reduce, `mullo`, two `mul_epi32` and the i64 add, as on NEON, where even SMMLA is capped at ~1.2× by that epilogue. Building the broadcast table costs `nq·n_blocks·8` converts per 256-doc call against `64·nq·n_blocks·8` madds (≤ 1/64), and the per-block 2 KiB slice the inner loop reads stays in L1. So neither the hoist nor a register micro-kernel can move 0.98–1.03× to a real win; x86 batch stays as is (bit-identical, never slower). **SMMLA (i8mm):** `TierKind::NeonI8mm`, stable `asm!("smmla")` under `#[target_feature(enable = "neon,i8mm")]` (`vmmlaq_s32` is still unstable), two query pairs × 2×8 doc rows per block, same exact i64 epilogue. M5: 0.90× SDOT at Q = 4, 0.92× at Q = 8, so `detect()` does not pick it; it is in `supported()` (tested everywhere it runs) and the microbench reports it on the V3 runner. **Neoverse V3 (CI run 48998847975, medians):** Q = 4 52.9 vs 51.5 Mitem/s (+2.8 %), Q = 8 55.0 vs 52.3 (+5.1 %) for `neon_i8mm` vs `neon_dotprod`. So it is a small win on V3 and a 10 % loss on M5; `detect()` selects it on non-Apple aarch64 with i8mm (pinned only on Apple). Same run confirmed (f): torn-tail replay is unimodal (aarch64 492–591 µs, x86 244–341 µs). `MAX_BATCH_Q` = 16 measured +2–4 % on M5 (noise level) and stays 8. **SVE2:** closed, intrinsics unstable (`stdarch_aarch64_sve`) and VL = 128 on Neoverse V2 / V3, no width over NEON. | ✅ |
| 10 | **Tile bounds / zone maps** | — | **Killed** (see the step 10 kill test): 0% of tiles skippable even with an oracle τ; the empty-bitmap skip is already implicit. Moved to Parked. | ✗ |

## v0.5 — Hybrid retrieval without NLP

-- some notes
Step 12: Sparse Vectors — Right Boundary, Wrong Storage SketchTaking (u32 dim, i16 w) pairs (SPLADE, BGE-M3, or externally scored BM25) is the right product boundary. The problem is the storage design Opus wrote down: roaring + UFP1.The random-I/O trap: RoaringBitmap only stores document presence (which slots contain dimension j), not the i16 weights. If the actual (dim, weight) vectors live row-oriented inside UFP1 (payloads.bin), any query containing a common term (which matches 10%–50% of the corpus in BM25 or SPLADE) forces thousands of random disk reads just to fetch weights. That would turn a sub-millisecond engine into a 20 ms disk thrasher.Prior art to copy instead (Posting Lists + Block-Max WAND): Every fast sparse engine (Tantivy, Lucene, Qdrant's sparse index, Seismic, BMP) stores column-oriented posting lists per dimension—dim -> [(doc_id, weight)]—grouped into fixed blocks with a single max_weight scalar per block. At query time, WAND (Broder et al., 2003) or Block-Max WAND (Ding & Suel, 2011; Mallia et al., 2019) scans only the query's posting lists and skips entire blocks whenever $\sum_j q_j \cdot \text{max\_weight}_{\text{block}, j} \le \tau_k$.A much better Lean proof target: Opus wrote "Reuse exact integer dot proofs," which undersells what happens here. If you store exact (u32, i16) sparse vectors and scan them directly, there is no quantization error to bound—your Cauchy–Schwarz error bar is literally 0. Where your zero-axiom Lean kernel actually shines is proving Block-Max WAND pruning soundness: if a block's exact integer upper bound $\sum_j q_j \cdot M_{b,j}$ is strictly below the $k$-th score, no document in that block can enter Top-$k$. That is the exact sparse twin of your dense interval pruning, with zero floats and zero axioms.Watch signed vs. unsigned weights and scaling: SPLADE, BGE-M3, and BM25 produce non-negative weights, where u16 gives you twice the resolution of i16 (only use i16 if you explicitly expect negative sparse weights from learned models). Also, make sure callers know that sparse i16/u16 weights must share a global fixed scale across documents—if you auto-quantize each vector with its own per-doc scale like dense UFV3, raw posting-list dot products stop being comparable across documents.Step 13: Exact RRF Fusion — Clean, Cute, and Honest About Its LimitsReciprocal Rank Fusion (Cormack, Clarke & Buettcher, 2009)—scoring each candidate by $\sum_{m=1}^{M} \frac{1}{k + r_m(d)}$—is standard everywhere (Qdrant, Elasticsearch, Weaviate). Doing it by exact integer cross-multiplication fits your Tarskian "no-ℝ, no floating-point drift" discipline nicely, with three practical catches:The u128 overflow cliff: For $M$ ranked lists with maximum denominator $D = k + L$ (where $L$ is the depth of each list), cross-multiplying two sums of unit fractions reaches roughly $M \cdot D^{2M - 1}$:$M = 2$ (dense + sparse): $2 D^3$. Even at $D = 10^9$, that is $2 \times 10^{27} \ll 2^{128} \approx 3.4 \times 10^{38}$. Completely overflow-proof.$M = 3$: $3 D^5$. Safe up to $D \approx 10^7$ (and effortless if fusing top-$L$ candidates with $L \le 10{,}000$).$M \ge 4$: Overflows u128 once $D > 200{,}000$ (or much sooner at $M = 5$). Either explicitly restrict u128 cross-multiplication to $M \le 2$ (or enforce a checked (M, L) precondition), or use exact multi-word integer arithmetic for arbitrary $M$.Don't botch absent documents: A document ranked in dense search but missing from the sparse top-$L$ contributes 0 to the sum, not $\frac{1}{k + L + 1}$. In cross-multiplication terms, a missing list simply drops that fraction from the sum (making the denominator smaller, not larger).What the Lean proof buys you—and what it doesn't: Lean's core library has no built-in rational type ℚ, so you define a tiny 3-line constructive PosRat (num : Nat, den : Nat, 0 < den) with zero axioms and prove that cross-multiplication + id tie-breaking forms a strict total order. That does buy you one real property floats can violate when fusing 3+ lists: list-order-independent deterministic tie-breaking (since float (a + b) + c can differ from a + (b + c) by 1 ULP and flip tied ranks). Just keep the framing honest: RRF itself is an empirical heuristic (k = 60 throws away score magnitudes), so Lean proves exact deterministic aggregation, not retrieval optimality.
| # | Step | Design | Proof | Status |
|---|---|---|---|---|
| 12 | **Sparse vectors** | Bring your own SPLADE / BGE-M3 / BM25 weights as `(u32 dim, u16 w)` (non-negative; `u16` doubles the resolution of `i16`) with **one fixed scale per collection** set at creation (per-doc scales would make dot products incomparable). Column-oriented **posting lists** `dim → [(slot, w)]` in fixed blocks with a per-block `max_w` (Tantivy / Lucene / Seismic style), rebuilt at `compact()`, plus an in-RAM delta for the WAL tail and tombstone filtering. Query with **block-max WAND**. Not roaring + `UFP1`: roaring stores only presence, so fetching weights row-wise would mean random reads for common terms. | Exact integer scores (zero quantization error). Lean: **block-max WAND pruning soundness**: a block whose integer bound `Σ_j q_j·max_w[b, j]` is below the k-th score holds no top-k doc. | ✅ 2026-12-12 (design reviewed with neon). `src/sparse.rs`: canonical `SparseVector` (u32 ids strictly increasing, nonzero u16 weights); CSR rows are the truth (`sparse.bin` `UFS1` per generation, block-CRC covered, `store_state.sparse_nnz` so a missing file is detected); postings derived in RAM, appended in slot order (so the WAL tail needs no delta), 128-slot windows with per-block `max_w`. Query: window bounds accumulated per window, max-heap by (bound desc, window asc), stop strictly at `bound < kth`, 128-entry `u64` accumulator per window; results score > 0 only, (score desc, slot asc), equal to brute force. Not DAAT BMW (neon: fine; revisit MaxScore only if real SPLADE queries show the ordering dominating). Store: optional `sparse` on `UpsertRecord` / `UpsertRecordF64` / `ExactRecord`, a WAL `Upsert` tail (sparse-free frames byte-identical), `update()` keeps the sparse part, compact / clear / checkpoint / reopen, `search_sparse` (k, filter, ids, doc ids, TTL; dense-only options rejected), `get_sparse`, `list_page` exports rows for a lossless `upsert_exact`. `StoreConfig::with_sparse_scale(u32)`: persisted in the manifest, a conflicting scale on open is refused, a store without one adopts it durably; `quantize_sparse` = `round_ties_even(w·scale)` in f64, rejecting non-finite / negative / > 65535. `state_hash`: sparse section appended only when a visible record has one (old goldens unchanged). Python: `sparse_scale=`, `upsert(sparse=)`, `upsert_exact(sparse=)`, `search_sparse`, `get_sparse`, `list_page()['sparse']`. Lean `SparseGuardrail` (zero axioms): `le_blockMax`, `block_bound_sound`, `window_prune_sound` (strict: ties are not pruned), `descending_prune_sound`. Bench (`examples/sparse_bench.rs`, 200k docs × 120 Zipf terms, 30-term queries, M5 1T): 2.9 ms vs 36.6 ms brute force, results equal; on this synthetic data (uniform weights) every window bound is about equal, so block-max prunes nothing: real gains need skewed / clustered weights, measure on real SPLADE before tuning. |
| 13 | **Exact RRF fusion** | `Σ_m w_m / (k + r_m(d))` compared by exact cross-multiplication, ties broken by id. A doc missing from list m *drops* that term (it contributes 0, not `1/(k + L + 1)`). Overflow: cross-multiplying is about `M·D^(2M−1)` with `D = k + L`, so `u128` is safe for M = 2 at any realistic D and M = 3 up to D ≈ 10⁷, while M ≥ 4 needs a checked `(M, L)` precondition or multi-word integers. The real gain over floats is detecting exact ties, e.g. ranks (1, 3) vs (3, 1), and fusing independently of list order. RRF itself remains a heuristic. | Lean: a constructive `PosRat` (`num`, `den > 0`); cross-multiplication plus id tie-break is a strict total order agreeing with rational order. Proves deterministic aggregation, not retrieval quality. | ✅ 2026-12-12. `src/rrf.rs` `rrf_fuse(lists, k, limit)` (Rust; Python `ultrafine_vec.rrf_fuse(lists, k=60, weights=None, limit=None)`): integer weights (neon: enough), each doc's score one fraction `num/den` (`den = Π (k + r_m)` over the lists holding it, reduced by gcd for display), compared by `u128` cross-multiplication, ties by id; the fused top-L union of the inputs (neon: standard). Overflow: checked precondition `M·max(W,1)·(k+L)^(2M−1) ≤ u128::MAX` up front (neon: reject rather than multi-word), so M = 2 fits at any k, M = 3 to D ≈ 10⁷. Repeated ids within a list and `k = 0` are rejected. Tests: exact (1,3) vs (3,1) tie, list-order independence, weights / missing lists / limit, overflow edges, and 300 random cases against an independent common-denominator oracle (order and fraction values). Lean `RrfOrder` (zero axioms): `before_irrefl`, `before_trans`, `before_total` (strict total order for distinct ids), `gt_scale_left/right`, `eqv_scale_left` (order depends only on the value, so gcd reduction is harmless); own `nat_lt_of_mul_lt_mul_right` since core's pulls `Classical`. Hybrid in one call (dense + `search_sparse` → `rrf_fuse`) is left to the caller / integrations. |

## v0.5a — Integer-only metrics (top priority after 7b)

| # | Step | Design | Proof / kill test | Status |
|---|---|---|---|---|
| 17 | **Integer `Dot` / `L2` (no `f64` in scoring, pruning or persistence)** (RFC "Track A", Dec 2026) | **What is float today (audit):** the store keeps `doc_norms: Vec<f64>` (+ `max_doc_norm`), persisted as `f64` in `store_state.json` (hence `float_roundtrip`) and in the WAL `ExactI16 { codes, norm: f64 }` frame (raw `F32` / `F64` WAL frames are re-quantized on replay). `run_metric_topk` maps every Stage-1 `(v, e)` through `f64` (`alpha = scale·q_norm·dn/S²`, `scale = clamp(1e8 / max_scale, 1, 1e6)`) and then widens by ±1. That is probably sound (relative `f64` error ≈ 1e-8 ≪ one unit), but it is unproven and outside Lean. Pass 2 ranks the boundary by an `f64` score (`dot·q_norm·dn/S²`; `L2` via `sqrt`), so near-ties are ordered by float rounding. Unordered sure winners report `v_int / scale`. L2 assumes `‖u_d‖² = S_ref²` (no `U_d` stored). It is also a second copy of the Stage-1 scan, so Dot / L2 get no batch path. **Design:** at ingest store `N_d = round(‖d‖·2^20)` (`u64`, Q20.20; reject `‖d‖ ≥ 2^20` or non-finite with a typed `NormOutOfRange`) and `U_d = Σ u_{d,j}²` (`u32`; derivable from the `i16` row, so store it in the index to keep load O(1) per doc). Scores: Dot `N_d·⟨u_q,u_d⟩` ∈ `N_d·[v−e, v+e]`; L2 (negated, query constant dropped) `2N_qN_d⟨u_q,u_d⟩ − N_d²U_d`, radius `2N_qN_d·e`, all in `i128` (worst case < 2^116). Pass 2 uses the exact `dot_i16_i16` with `e = 0`, and the ranking key is that exact `i128`. `f64` appears once, at the API presentation boundary, after certification. **Sub-steps:** 17.0 kill test: run the integer formula next to today's path on Dot / L2 corpora (top-k ids identical or explained; Stage-1 cost of the `i128` affine map per doc against today's `f64` map; must not be slower — performance over coverage). 17.1 `N_d` / `U_d`: index + `store_state.json` + WAL `ExactI16` carry `N_d` instead of `f64`. **No version bump, no legacy upgrade path**: nothing is published, there are no clients, so the formats just change (drop `float_roundtrip`). 17.2 Dot / L2 through the engine `scan_partition` / `finish_search` with a per-metric `(v, e) → (i128, u128)` lift: delete the store's duplicated scan; `search_batch` shares the scan for all three metrics. 17.3 `score_threshold`: no conversion at query entry is needed; the threshold is applied after certification (as today), to the final hits only. **Do not cross-multiply naively:** with `t = m·2^e` (`m < 2^53`) and score `P / Q`, `Q = (S_N·S_ref)² ≈ 2^70`, `P·2^{−e}` overflows `i128` for ordinary thresholds (0.3 has `e = −54`). Instead compute the exact integer cutoff `⌈m·Q / 2^{−e}⌉` (`m·Q < 2^123` fits `u128`; shift with exact remainder rounding; `e ≥ 0` multiplies, saturating to ±∞) and compare `P ≥ cutoff`. Negative Dot thresholds work the same (sign handled before the ceiling). L2 `1/(1+dist) ≥ t` needs no rounding rule: compare `dist²_num·a² ≤ Q·(b−a)²` exactly in `u256` (`t = a/b`) on the final k hits, short-circuiting `t ≤ 0` (all pass), `t > 1` (none), and very small `t` (`< 2^-22`, all pass by range). `−dist` thresholds likewise via `dist²` against `t²` for `t ≤ 0`. 17.4 Lean `MetricGuardrail.lean` (zero axioms, ~40–60 lines): scaling an interval by `N_d ≥ 0` and the affine `2N_qN_d(·) − N_d²U_d` preserve containment, so the `TopKGuardrail` trichotomy certifies Dot / L2 verbatim. | **17.4 ✅ (2026-12-12): Lean `MetricGuardrail.lean` (zero axioms; gate 141 → 196 clean symbols).**
- `dot_map_encloses` / `l2_map_encloses` are the Rust expressions verbatim; `l2_key_mono`.
- `dot_shifted_contains` / `l2_shifted_contains` compose with the 17.2 shift.
- `lazy_prune_floor_iff`: `ub < cutoff·2^s ↔ ⌊ub/2^s⌋ < cutoff`, so the Rust inner-loop skip is itself the shifted prune.
- `lazy_prune_sound` / `dot_` / `l2_lazy_prune_sound`.
- `metric_pruned_sound` / `metric_winners_sound`: end to end into `TopKGuardrail`. The `i64` trichotomy on the shifted intervals is sound for the **exact** `i128` keys: a pruned doc is strictly beaten by ≥ k exact keys, and at most k exact keys are ≥ a sure winner's. This goes via `FloorOf`, `countTrueGt_floor_le` and `countTrueGe_le_floor`.
- `shift_range` (the `i64` never overflows).

**17.3 ✅ (2026-12-12): exact `score_threshold`.** `src/threshold.rs`: the `f64` threshold is decoded bit-exactly as `±m·2^e`. Dot hits carry `P = N_qN_dD` (score `P/Q`, `Q = S²·2^40`) and pass iff `P ≥ ⌈m·S²·2^(40+e)⌉` (`i128`, saturating by sign). L2 hits carry `num = Q·dist² ≥ 0`: the score test is `num·m² ≤ Q·(2^k − m)²` in `u256`, and `k ≥ 83` passes outright (RHS ≥ 2^234 > LHS, bounded by types, not by the norm contract); the raw test (`dist ≥ t`) is `num·2^(2k) ≥ Q·m²` / `num ≥ Q·m²·2^(2e)` in `u256`. NaN rejects all; ±∞, `t ≤ 0` and `t ≥ 1` are short-circuited exactly. **Cosine (follow-up, 2026-12-12):** cosine now uses the same exact contract. The hit carries the exact `INT16`-ref dot `D` (value `D/S_REF²`, `0` for a zero vector), and `cosine_at_least` decides `clamp(D/S², lo, 1) ≥ t` (`lo = −1` raw, `0` canonical) as `dot_at_least(D·2^40, t)`. Previously the threshold compared the `f32`-rounded presentation, so `D = S²−1` (rounds to 1.0) passed `t = 1`. So `score_threshold` is now one exact-rational contract on all three metrics. Tests: `cosine_boundaries_are_exact` (non-dyadic `t` against an independent `i128` compare, the `f32` round-up case, clamps, NaN / ±∞, subnormals) and `exact_cosine_threshold_matches_integer_oracle` (store, raw and canonical, `t = j/2^20` straddling real scores). Tests: boundary-exact unit tests (`num = Q` vs `Q + 1` at t = ½, `9Q` at ¼, ceil cutoffs at non-integer `t·Q`, subnormals, 2^±1074) plus a store-level integer oracle (dyadic `t = j/1024` straddling real scores, Dot / L2). **Also:** the x86_64 build (AVX2, Rosetta on M5) reproduces every golden (`state_hash`, cross-arch transcript, int-metric oracle) bit-for-bit. | **17.2 ✅ (2026-12-12): integer Dot / L2 in the unified engine scan.** The store scan is deleted. `ScoreMap` / `MapSpec` are generic over the engine `scan_partition` / `finish_search` / batch scan; cosine is `Identity` (`const IDENTITY`, compiled out); Dot / L2 are `IntMap<const L2>` over one 16 B `DocRec {norm_q20, u_sq}` per doc. The per-query shift is `s = bitlen(M) − 61`, `M = a·N_max·B + (L2) N_max²·U`, with `B = U + 2(q_res_l2·max d̂ + q_l2·max r)` and `U = u_sq_bound(d)`; it is applied per 128-doc slice. Pass 2 ranks by the exact `i128` key, ties by slot. Scores are presented from exact integers (Dot `N_qN_dD/(S²2^40)`; L2 `√((N_q²U_q + N_d²U_d − 2N_qN_dD)/(S²2^40))`). **Tests:** `component_int_metric.rs` compares against a brute-force `i128` oracle (ids + score bits, filtered / unfiltered, k ∈ {1, 10, 64}, zero vectors, duplicates, norms 1e-5 to near 2^20); batch equals single (including cert τ / σ / counts). **Numbers** (100k × 768d arXiv, norms ×U(0.5, 2), k = 10, M-series): certificates match the old `f64` path (boundary / winners / reads per query within 0.02). Dot single 1T 810 vs 813 (1.00×). First cut: L2 single 1T 778 vs 806 (0.965×), from two 128×64 products + two variable `i128` shifts per doc. **Fixed by lazy ub-only pruning (neon):** the key is monotone in `D`, so the hot path computes only the exact `ub = key(v + e)` and skips on `ub < cutoff << s` (≡ `⌊ub/2^s⌋ < cutoff`, a superset of the shifted `hi < cutoff` prune, same soundness); `(c, r)` and both shifts run only for survivors, and `cutoff << s` is refreshed only when the cutoff moves. **Final:** L2 single 1T 802–805 vs 806 (**1.00×**), 5T 1092 vs 1095; Dot single 1T 821–829 vs 813 (1.01–1.02×). Batch Q = 8: Dot 1T 814 → 1271, 5T 1120 → 3499; L2 1T 805 → 1230, 5T 1105 → 3329 (Q = 100 up to 3.7k). Certificates match the old path exactly. Cosine unchanged. Lean: `ShiftEnclosure.lean` (zero axioms) proves the shifted interval encloses `⌊K/2^s⌋` and that `intervalLt` on shifted intervals implies the exact key order. **17.1 ✅ (2026-12-12): integer norms are the persisted truth.** **Follow-up `485a744`:** `u_sq = ‖u_d‖²` is now persisted per doc in `index.ufv` (`u64`, after `d_hat_l2`), so an mmap open never scans `exact_i16.bin`. The index has no unit-norm guarantee, which is why it is `u64` there; the store narrows it to `u32` for the 17.2 record. `u_sq_bound(d) = (S_REF + ⌈(isqrt(d)+1)/2⌉ + 1)²` is the ingest bound and `upsert_exact` enforces it. 17.2's shift uses this bound (or the running max), **never** `S_REF²`, since per-coordinate rounding pushes `‖u‖` up to `S_REF + √d/2`. **17.2 scope (review):** run integer Dot / L2 inside the unified engine scan and delete the duplicated store-side scan; Dot / L2 then get the batched Q = 8 path for free. `norm_q20 = max(1, round_ties_even(‖x‖·2^20))` for a nonzero vector, `0` for the zero vector. `‖x‖ ≥ 2^20` (or a norm the `f64` sum cannot represent) is a typed `NormOutOfRange` (Python `ValueError`) on upsert *and* query. `store_state.json` (`doc_norms_q20`), the WAL `ExactI16` frame (`norm_q20: u64`, same 8 bytes) and `ExactVector` / `upsert_exact` / `list_page(with_vectors)` (Python `norms_q20`, `uint64`) carry only the integer; a state or WAL norm ≥ 2^40 is corruption. **Zero-vector contract** (review): `upsert_exact` requires `norm_q20 == 0` ⇔ all codes zero, both ways. Ingest cannot produce anything else, since a nonzero vector has a code of magnitude ≥ `S_REF/√dim` > 0.5. Scoring still runs the `f64` map, from a runtime-only cache `q20 / 2^20` (exact, since `q20 < 2^40`; deleted in 17.2). Query norms also pass through Q20.20 (they become `N_q` in 17.2). `serde_json` `float_roundtrip` stays: it now protects user payload floats, not norms. **17.2 record (review, agreed):** one 16-byte AoS struct `{norm_q20: u64, u_sq: u32}`, with `b = N_d²·U_d` computed exactly per doc in `i128`; no pre-shifted `b`, no slack terms (the 17.0 approximate variants were probes only). Try 8 B only if 16 B shows a bandwidth dip, and note Q16.16 is not a free swap: its 2^-16 resolution is a 6.5% norm error at ‖x‖ = 1e-3, so it would need its own range contract. **The one shift, stated precisely:** the exact Stage-1 value fits `i128` without any shift (< 2^116). The shift exists only because `StreamingTopK` / the trichotomy stay `i64` (the kill test kept them there). It is an exact integer enclosure (centre `c >> s`, radius `(r >> s) + 2`), one Lean lemma, not an approximation. Pass 2 and the final ranking use the full `i128`. | **17.0 kill test ✅ passed (2026-12-12)** (throwaway harness, 100k × 768d, clustered docs with norms 0.2–5, 200 queries, k = 10, M5, best of 5 interleaved, int-first): the integer Stage-1 map gave the same top-k ids on 200/200 queries for Dot and L2 in all four (parallel × ordered) modes; exact reads equal (Dot) or +7 / 13 261 (L2); sure winners equal. Speed vs today's `f64` map, final variant (one 16-byte per-doc record `[N_d, b]`): Dot 0.99–1.00×, L2 0.98× (1T and 5T), at the 1–2% noise floor. **What the variants showed:** (1) the arithmetic is not the cost: exact `i128` with `N_d²U_d` computed per doc, exact with `b` precomputed, and an all-64-bit split (`a_hi < 2^28`, 24-bit pre-shifted `N_q`, floor errors folded into `err`) all measured ~0.97× for L2. (2) The cost is extra per-doc memory streams: loading two integer columns and discarding them (`black_box`) under the `f64` path alone cost 4.5% (1T). So **one AoS per-doc record** (`N_d` plus the doc-only `b = N_d²U_d` term, or `U_d` packed with `N_d`), never parallel columns. (3) Converting `f64` → `N_d` per doc per query costs 13% (Dot), so `N_d` is stored, never derived on the hot path. **Design fixed by it:** `StreamingTopK` stays `i64`. Stage 1 maps `(v, e)` to `i64` by one per-query right shift (floor on the centre, radius `(r >> s) + 2`, sound by `c/2^s ∈ [vi, vi+1)`, `r/2^s < ri+1`); Dot keeps the exact `i128` product (56-bit resolution), L2 the exact `i128` `2N_qN_d·v − b` (28–56 bit; today's `f64` map resolves ~27 bits). The exact `i128` score is only needed in Pass 2 / ranking. **Gate for 17.2:** single-query L2 ≥ 1.00× of today on this harness, met by applying the map per 128-doc slice over the record array inside the engine scan (where Dot / L2 also get the batch kernels). | Differential: cosine ranking unchanged bit-for-bit across the whole step; Dot / L2 top-k equal to an exact rational brute force; Lean build with no new axioms. | ✅ (2026-12-12) |

## v0.6 — Concurrency & flow

| # | Step | Design | Proof / test | Status |
|---|---|---|---|---|
| 14 | **Group-commit WAL** (RFC `rfc-14-group-commit.md`, neon-reviewed) | Opt-in `FsyncPolicy::GroupCommit`: append under the store lock, sync after releasing it; waiters elect one leader that syncs a dup of the WAL fd with the mutex released (`WalSync`, `Condvar`), with a bounded cohort wait (≤ min(200 µs, last sync / 4), only when the previous sync covered more than one writer) so one sync covers all returning writers. `EveryOp` stays the default (visible ⇒ durable). `Batched{max_ops, max_ms}` (`max_ms` is checked at the next write; no background thread, a fork hazard). Also: crash-atomic calls (a `CALL_END` bit in `op_tag`; replay drops a torn trailing call; `at_seq` inside a call is rejected); full-handle poisoning on any failed WAL write / sync / checkpoint / compaction (`StorePoisoned`, Python `StorePoisonedError`; `close()` still releases the lock); sync on `Drop` (owner-pid guarded) and a Python `atexit` hook (pid-tagged registry); open syncs a replayed non-empty tail; `DirLock` no longer unlocks explicitly (`fork()`-safe). | Lean `WalCalls.lean` (zero axioms): `torn_call_dropped`, `recover_encode`, `torn_call_replay`. Tests: `component_group_commit.rs` (8T mixed ops with forced rotations; reopen gives the same ids and `state_hash`; injected sync failures poison writes, reads, checkpoint, backup, snapshot and save; torn calls; `batched max_ms`; drop sync; open-sync). Gate: 8T ≥ 4× 1T, 1T no slower than `EveryOp`. | ✅ (2026-12-12) **Kill test:** `EveryOp` is flat at about 257 ops/s for 1 to 16 threads (the sync runs under the lock; macOS `F_FULLFSYNC` ≈ 3.9 ms). **Result:** `group_commit` 1T 256, 2T 521–528 (2.0×), 4T ~1,060 (4.1×), 8T ~1,520 (5.9×), 16T ~2,000 (7.8×). The first cut (leader holding the mutex across the sync) gave 2T 1.0× and 8T 3.6×: covered followers woke one at a time. With a condvar but no cohort wait, writers alternated in half-cohorts (8T 4.1×, 2T 1.0×). Lossy tiers on the same harness: `batched{8}` 2,094, `batched{64}` 14,309, `none` 329k ops/s. Store / WAL only, no engine change: committed, not pushed. |
| 15 | **Log-shipping read replicas** | — | — | ✗ parked permanently (2026-12-12) |
| 16 | **Cross-arch determinism CI** | ARM vs x86 bit-identical certificates for seeded corpora. | CI job. | ✅ |
| 7b h | **Filtered scan: masked dense-tile crossover by tiles hit, not by doc fraction** (neon review; measured 2026-12-12, `bench_batch.py arxiv768_100k --store --filter 1 0.1 0.01`, M-series, 5T cap) | Single query 1T scan/rest: unfiltered **1.161 ms**, `g = i % 10` (10% of docs, ~1.6 docs in *every* tile) **1.336 ms**, 1% 0.491 ms. So a scattered 10% filter scores slower than the full scan. Cause: the tile layout is vertical, so gathering one doc touches the same cache lines as the whole 16-doc tile. Per-doc gather costs ~11× a tile-kernel doc, so the crossover sits near **~1.5 allowed docs per hit tile**, not at the 30% doc fraction used by the batch path (`DENSE_BATCH_MIN_FRAC`). Plan: one shared criterion, `tiles_hit * TILE_DOCS * c_tile < m * c_gather` (calibrate the constant on 1T, not by %), for single-query `scan_partition` too (it has no dense path), then score whole tiles and keep the allowed lanes; the batch path switches to the same rule. Gate: 1/10 ≤ unfiltered time at 1T and 5T, with no loss at 1/100 or on contiguous filters. The unindexed filter evaluation itself is ~2.7 ms / 100k (≈27 ns/doc, borrowed `with_value`, no clone); neon's "~7 ms" predates the earlier fix, so this item covers only the scan. **Do after 17.2** (17.2 rewrites the same scan; Dot / L2 then share the batch path). **✗ Killed 2026-12-12.** Implemented per `STREAM_BATCH_DOCS` window (score the whole window with the tile kernel, compact the allowed lanes; bit-identical) and swept the threshold on `bench_batch.py arxiv768_100k --filter … --threads 1` (random sorted ids, single query, QPS gather vs dense at ≥12 / 6 / 3 % per window): 30 % 836 vs 821 / 829 / 824; 10 % 972 vs 1007 / 893 / 874; 5 % 2529 vs 2468 / **1447** / **953**; 1 % 11873 vs 11776 / 11756 / **7181**. On the index a 10 % gather (≈1.03 ms) already beats the full scan (≈1.19 ms), so the gate holds without the change; the best threshold buys ≈3 % in a narrow band (noise) and lower ones lose badly. The premise came from the store bench, whose extra ≈0.15–0.3 ms scan/rest at 1/10 is store work around the scan (id mapping, payload / hit assembly), not the kernel. Reverted; the batch path's `DENSE_BATCH_MIN_FRAC` stays (measured win at ≥30 %). | ✗ |
| 16a | **`state_hash()`: BLAKE3 fingerprint of the logical state** (idea from Valori; easy, ~50–80 lines + tests; **right after 17.1**, so it hashes integer `N_d` instead of `f64` bits) | `VerifiedStore.state_hash(now_ms=None) -> bytes` (Rust + Python). Hash only the *logical* live state, independent of tombstones, slot order, compaction, generations, mmap vs memory and WAL vs checkpoint. **Header:** format version, `metric`, `dim` as `Option<usize>` (tagged, so an empty dim-less store hashes cleanly), live record count. **Records:** live, non-expired records sorted by `id`. Each one hashes length-prefixed fields: `id`; `doc_id` (presence tag); the exact `i16` reference row at logical `dim` (LE bytes; quantized codes are derived from it, so not hashed); **the record's norm**, *unconditionally* (the `i16` row is unit-normalized, so without it `[1, 0]` and `[100, 0]` collide in Dot / L2 stores): after 17.1 that is the integer `N_d` (`u64` LE) and nothing else; the payload; `expires_at_ms`. **Payload hashing:** a small recursive `hash_json_value` (variant tag byte per JSON type; strings and keys length-prefixed; object keys explicitly sorted; numbers by an exact canonical encoding with `-0.0` → `+0.0`). Do *not* use `serde_json::to_string`: if any downstream crate enables `serde_json/preserve_order`, Cargo feature unification silently turns `Map` into an `IndexMap` and changes key order, and a local test cannot catch that. This also avoids a string allocation per record. **Excluded from the logical state:** secondary payload indexes (`create_payload_index` is an access path, not data), WAL / checkpoint layout, telemetry. TTL makes the hash time-dependent, so `now_ms` defaults to `clock.now_ms()` and replicas pass one instant. Computed on demand under the read lock: zero search latency (O(n·dim)). New dep: `blake3` (pure Rust, SIMD; pin the version). | Invariance tests: the same records via different upsert orders / batch sizes / delete-and-reinsert / `compact()` / checkpoint + reopen / `open_readonly` / mmap give an equal hash; any one-byte change in id, doc_id, vector, norm, payload (including key order *not* mattering, and `0.0` vs `-0.0` not mattering) or TTL gives a different hash; Dot / L2 `[1, 0]` vs `[100, 0]` differ. **Golden corpus:** explicit ids (auto ids are random `uuid` v4); seeded `f32` vectors built from pure integer PRNG bits or exact dyadic fractions (`k / 2^m`), never `sin` / `cos` / `exp` / `ln`, so glibc vs Apple libm cannot cause a 1-ULP difference before ingest. Commit the golden hash and check it on every CI arch. That is the cheap core of step 16 and also checks that f32 → i16 ingest is bit-identical across architectures. **CI:** add an ARM job. `ubuntu-24.04-arm` is free only for public repos, so if the repo is private use a `macos-*` (Apple Silicon) runner. | ✅ 2026-12-12. `VerifiedStore::state_hash(now_ms) -> [u8; 32]` / Python `state_hash(now_ms=None) -> bytes`, encoder in `src/state_hash.rs` (domain tag `ultrafine-vec/state_hash/v1`; ints are hashed as `i128` LE by value, floats as `f64` bits with `-0.0` folded; `1` and `1.0` stay distinct, since serde keeps them distinct through WAL and checkpoint). The TTL is the reserved payload key, so it is hashed as part of the payload. `blake3 = "=1.8.2"`. Tests (`component_state_hash.rs`, 100% line coverage of the module): all three metrics give equal hashes under reverse order / batch 7 / overwrite / delete + reinsert / payload index / compact / WAL tail / checkpoint + reopen with mmap and memory / `open_readonly`; Python adds export → `upsert_exact` import. Each logical edit gives a different hash: id, doc_id, vector, norm only, payload value / type / key, TTL, a missing record, metric, dim. Golden hashes for the 60-record dyadic corpus are pinned per metric. CI: new `test-aarch64` job (`ubuntu-24.04-arm`, `cargo nextest --release`) next to x86_64, so the golden hash runs on both arches. Step 16 extends this to top-k ids and certificate counts. |
| 16b | **Doc: the stabilization boundary** (framing inspired by Valori) | One section in the README / design doc: we do not try to make embedding inference (GPU float math) deterministic. We draw a type and data boundary where floats are frozen once into exact integers (`f32` → unit-normalized `i16` reference + quantized codes, at ingest). Everything downstream (scores as exact integer intervals, certified top-k, WAL replay, snapshots, `state_hash`) is integer arithmetic, so it is replayable and bit-identical across machines forever. State what is and is not inside the boundary: the embedding model and the `f32` input are outside; the `f32` → `i16` rounding is the one boundary operation (deterministic scalar code, covered by the 16a golden hash); cosine `score` floats in results are a presentation of exact integers. Citation: cite Valori (arXiv:2512.22280; check the id and title when writing) for separating non-deterministic float inference from a bit-exact fixed-point "deterministic memory substrate" with cryptographic state hashing. Do **not** attribute the phrase "stabilization boundary" to the paper; it is our wording. Link the Lean proofs as the "inside" guarantees. | Reviewed against the code: every claim names the function that enforces it. | ✅ 2026-12-12 (README "Determinism: the stabilization boundary"; Valori id/title checked; MMR f64 re-rank listed as the one exception) |

## v0.7 — WebAssembly (after 14)

| # | Step | Design | Proof / gate | Status |
|---|---|---|---|---|
| 18 | **`wasm32-unknown-unknown` + `simd128`** (RFC "Track B") | Single-threaded, `std` (no `no_std`), no `relaxed-simd` (non-deterministic by specification), no `SharedArrayBuffer` workers in v1. **Crate layout: Option 1, feature-gate** (`default = ["native"]`), plus a thin `crates/ultrafine-wasm` (`cdylib`, `wasm-bindgen`). Audit: the native-only surface is concentrated in `engine.rs` (mmap ×29, fs ×12, rayon ×8, `Instant` ×7), `store.rs` (fs ×25, rayon ×3), `wal.rs`, `checksum.rs`, the disk variants of `payload.rs`, and `ttl.rs` (clock). `filter.rs`, `meta_index.rs`, `error.rs` and `simd/` are already clean. Gate whole modules (`wal`, `checksum`) and the disk enum variants, and route rayon through a tiny `par` shim with a sequential fallback, so no code path is duplicated and native coverage is unchanged. Option 2 (`ultrafine-core` split) only if gating spreads past roughly 40 `cfg` sites. **Dependency audit (`cargo tree`):** the only `getrandom` is `uuid` v4 (auto ids), and `libc` comes only via `memmap2` and `getrandom`; `roaring`, `crc32fast`, `serde_json`, `thiserror` are clean (`blake3` from 16a is pure Rust). On wasm, auto ids come from an injected seed or counter (or ids are required) instead of `getrandom`. `fresh_layout_epoch` uses `RandomState`, which has fixed keys on `wasm32-unknown-unknown` (no panic); make it counter-based. Clock / TTL: keep `ttl.rs` on wasm (`Clock`, `ManualClock`, `ExpiryIndex`); gate only `SystemClock` behind `native`, and JS drives TTL via `Date.now()` through an injected clock. **Kernels:** `TierKind::WasmSimd128` (compile-time `cfg(target_feature = "simd128")`): `i16x8_extend_{low,high}_i8x16` + `i32x4_dot_i16x8` for the tile dot product, `i64x2_extmul_*_i32x4` epilogue, `dot_i16_i16` with the same `i32::MIN` overflow counter as AVX2. **API:** flat `Float32Array` / `Int16Array` in and out, JSON strings for filters / payloads, `export_snapshot() -> Uint8Array` / `import_snapshot(bytes)` for IndexedDB / OPFS. v1 keeps exact rows in linear memory (~120 MB at 50k × 768d); an async OPFS / HTTP-Range exact store later if needed. | 18.0: measure, don't estimate, the stripped gzipped size (`opt-level = "z"`, LTO; target < 200 KB. My guess is 100–200 KB gz, dominated by `serde_json` + `roaring`, unverified; the wasm target is not even installed yet). **CI gate:** run the Rust test suite on `wasm32-wasip1` with `wasmtime` as the cargo runner (same `simd128` codegen, plain `cargo test`, no browser, no flake), with and without `+simd128`; plus one Node `wasm-bindgen-test` smoke test of the JS API on `wasm32-unknown-unknown`, plus `cargo check --target wasm32-unknown-unknown --no-default-features` in CI (WASI shims for `SystemTime` / `getrandom` must not hide browser-target breakage). The step 16 golden corpus must give a bit-identical `state_hash()`, top-k ids and certificate counts on x86_64, aarch64 and wasm32. | ✗ parked (2026-12-12) |

## Parked

**Tile bounding boxes (old step 10)**: on normalized 768–1536d embeddings even 16-doc tiles of k-means-sorted docs have box bounds ≥ 1.18 > any cosine, so no τ can skip them. A filtered scan already visits only candidate positions, so "skip empty-bitmap tiles" has nothing to add.
**Arm SME2 / Intel AMX-INT8 kernels** for step 7: closed (2026-12-12), nightly-only Rust intrinsics and no CI hardware; revisit when they stabilize.
**SVE / SVE2 kernels**: closed (2026-12-12), intrinsics unstable and VL = 128 on Neoverse V2 / V3 (same width as NEON); SMMLA is reachable from NEON via `asm!` (7b).
**Low-rank projection (9)**: closed, stays killed (exact, wins warm multi-thread only, loses cold and 1T); revive only with a cold-I/O-free workload.
**Hadamard / randomized rotations before INT4** — killed by measurement (see the step-9 kill test in the progress log): block-32 scales already contain the outliers, embedding outliers are mild (max/rms 5–10), and a rotation preserves ‖r‖. Revisit only for an LLM KV-cache / activation product where 100× channel outliers are real (a zero-axiom `H·Hᵀ = n·I` proof would carry over).
All closed (2026-12-12): GPU / Metal (batched queries cover ≤2M); HNSW / approximate fallbacks (conflict with exactness);
built-in tokenization / BM25; distributed clustering.

---

## Progress log

_Each entry: step, executor (me / subagent), commits, review notes, deviations._

### Step 9 kill test — Hadamard ✗, two-sided centering ✓ (run early, Dec 2026)
- **Executor:** me. A numpy simulation only (`bench/kill_hadamard_centering.py`), no engine code.
- **Setup:** INT16 unit codes, block-32 asymmetric INT4/INT8, whole-vector Cauchy–Schwarz radius, k = 10, 100 queries. A survivor is a doc whose upper bound reaches the k-th best lower bound.
- **Is the sim honest?** On arxiv the INT8 survivors are 28 against 26.2 engine reads in the README. On dbpedia they are 13 against 5.7, because survivor counts include the top-k themselves, so the sim is pessimistic when counts are small.

| Survivors | arxiv 768d | scifact 384d | dbpedia 1536d |
|---|---|---|---|
| INT4 plain | 50,213 | 4,118 | 895 |
| INT4 + Hadamard (sign flip, block-diagonal) | 49,555 | 2,809 | 865 |
| INT4 one-sided centering (`d − μ`) | 6,173 | 734 | 717 |
| **INT4 two-sided centering** (`‖q − μ‖·‖r'‖`) | **644** | **273** | **587** |
| INT4 per-query optimal λ\* | 641 | 266 | 585 |
| INT8 plain → two-sided | 28 → 13 | 18 → 12 | 13 → 13 |

- **Findings:**
  - Hadamard misses its ≥10× gate everywhere: at most 1.5×, and about 1.0× on arxiv and dbpedia. It also gives about 1.0× with a single scale per vector.
  - Two-sided centering passes on arxiv: 644 survivors against a gate of ≤ 675 (78× fewer than plain).
  - A per-query λ\* adds under 1% over λ = 1, so integer λ ∈ {0, 1} is enough.
  - dbpedia is nearly isotropic (‖q − μ‖/‖q‖ = 0.96), so centering barely helps there.
  - The earlier "93.25% pruned" figure for plain INT4 is not reproducible; with one-sided centering the sim gives 93.8%.
- **Open before building:**
  - Confirm with an engine benchmark whether INT4 (about 5 bits/dim in RAM) with roughly 640 exact reads beats INT8 (about 9 bits/dim) with roughly 26.
  - Check the i32 range of `d − μ` and `q − μ` and the width of the block step.
  - Records upserted between compactions use the old `μ`: still exact, just less tight.

### Step 1 — `verify()` + strict reads — ✅ done
- **Executor:** me. It sets the shape of the `VerifyReport` that steps 2 and 6 build on, and it has to stay correct when files are damaged.
- **Delivered:**
  - `VerifiedStore::verify()` (open store, under its read lock) and `VerifiedStore::verify_dir(dir)` (no open, under a shared `.lock`; works on stores too damaged to load).
  - `VerifyReport { format_version, gen_id, checks: [FileCheck{file, status, detail}], payload_frames_checked, wal_frames, wal_torn_tail }` with `CheckStatus::{Ok, Corrupt, Missing, Unchecked}`.
  - `PayloadStore::verify_disk_frames` (length + CRC32 + JSON for every frame).
  - Extracted `read_store_state`.
  - Rust `try_list` / `try_get_many`; Python `get` / `get_many` / `list` now raise `CorruptIndexError` instead of returning `null` / `None`. The infallible Rust `get` / `get_many` / `list` keep the lenient behaviour, now documented.
  - Python `verify()` / `verify_dir()` plus `VerifyReport` / `FileCheck` TypedDicts; README integrity-scan bullet.
- **Tests:**
  - `rust/tests/component_store_verify.rs` (11 tests): every single-byte flip in `payloads.bin` is reported `corrupt`; every single-byte flip in the WAL is caught (corrupt, torn tail, or fewer frames); a frame with a valid CRC but bad JSON; a mid-frame WAL flip vs a torn tail (and the torn bytes are left in place); a truncated `exact_i16.bin`; missing `index.ufv`, WAL and `store_state.json`; an unparseable manifest; the legacy layout; the error-message cap; an empty store with no `dim`; lock refusal.
  - One Python test.
  - Workspace Rust tests pass 92/92, Python tests 127/127, clippy and mypy are clean, and new-code coverage was checked with `llvm-cov`.
- **Review notes and limits:**
  - `UFV3` vector data has no checksum, so `verify()` checks only its structure; step 2 closes that gap.
  - The last WAL frame failing its CRC is indistinguishable from a torn write, so it is reported as a torn tail.
  - `verify()` on a writer holds the read lock, so writers wait, and loads the index codes into RAM; it only sees WAL frames that have been flushed.
- **Next:** step 2 (`checksums.bin`). Executor: me. It defines an on-disk format written in the checkpoint path, and touches the commit protocol and backward compatibility.

### Step 2 — Block checksums + `scrub()` — ✅ done
- **Executor:** me. It adds an on-disk format written inside the checkpoint path.
- **Delivered:**
  - New module `rust/src/checksum.rs` with the `UFC1` sidecar `gen_N/checksums.bin`: header, then per file its name, length and a CRC32 per 64 KiB block, then a trailing CRC32 over the whole sidecar. File names are restricted to the four covered files, so a damaged name cannot point outside the generation directory.
  - Written by `save_gen_files` (checkpoint, `save`) and by persistent compaction, after all generation files and before `sync_dir` and the manifest rename. A committed generation therefore always has a complete sidecar.
  - `verify()` adds a `checksums.bin` check and a `<file>#blocks` check per covered file, flags covered files that are present but missing from the sidecar, and reports `blocks_checked`.
  - `VerifiedStore::scrub(cursor, max_bytes) -> ScrubProgress { gen_id, has_checksums, restarted, blocks_checked, bytes_checked, issues, next }`. Each call checks at least one block, and a cursor from an older generation restarts the scrub.
  - Python `scrub()` plus the `ScrubProgress`, `ScrubIssue` and `ScrubCursor` stubs; README updated.
- **Deviations from the plan:**
  - CRC32 (IEEE, via the existing `crc32fast`, which uses the ARM CRC and x86 PCLMUL instructions) instead of CRC32C, to avoid a new dependency.
  - The sidecar covers `store_state.json` and `payloads.bin` as well as the two vector files, so `scrub()` covers the whole generation.
  - The sidecar is computed by reading the files back sequentially after writing them, rather than hashing inside each writer. That is simpler and leaves the writers untouched.
- **Measured:** hashing 272 MB takes 15 ms (17.7 GB/s), against a 142 ms checkpoint for 100k × 768d with 200 B payloads on the M5, so about 10% overhead.
- **Tests:**
  - `rust/tests/component_store_checksums.rs` (8 tests): every single-bit flip in all four generation files is detected; vector bit rot that passes the structural check is caught and located (block 2, with its byte offset); scrubbing in one-block steps visits each block exactly once; zero and unlimited budgets; restart after checkpoint; compaction writes a sidecar; a past-end cursor; resized or missing files are reported while the rest is still scrubbed; generations without a sidecar stay unchecked until the next checkpoint; 9 kinds of damaged sidecar; a stray uncovered file; in-memory and never-checkpointed stores.
  - One Python test.
  - Rust tests pass 100/100, Python 128/128, clippy, mypy and fmt are clean, and new-code coverage was checked.
- **Review notes:**
  - Read-back hashing reads from the page cache, so it confirms what the OS holds rather than what physically reached the disk. Later `verify()` / `scrub()` runs are what catch media rot.
  - `scrub()` does not re-check WAL frames; use `verify()` for that. WAL frames are already checked one by one whenever the WAL is replayed.
- **Next:** step 3 (cursor pagination + vector export). Executor: me. It needs an exact-vector read path (`ExactStore`) in `store.rs` / `engine.rs` and has to stay sound across compaction.

### Step 3 — Cursor pagination + exact vector export — ✅ done
- **Executor:** me. It touches the WAL format, which a subagent should not change unsupervised.
- **Delivered:**
  - `VerifiedStore::list_page(filter, limit, cursor, with_vectors) -> ListPage { records, vectors: Option<Vec<ExactVector>>, next: Option<ListCursor> }`.
    - Each page costs `O(limit)` plus skipped slots. Unfiltered pages walk the tombstones from the cursor slot; filtered pages trim the candidate bitmap with `remove_range(..start)`.
    - Reads are strict: a corrupt payload is an error.
  - `ListCursor { epoch, slot }`. `layout_epoch` is a random `u64` (std `RandomState` plus a counter, no new dependency). It is drawn fresh on construction and open and redrawn by `compact`, `clear` and a replayed `Clear`. A stale cursor gives `InvalidParameter`.
  - `ExactVector { codes: Vec<i16>, norm: f64 }` (the stored unit codes, unpadded) with `to_f64()`, plus `ExactRecord` and `VerifiedStore::upsert_exact`, which validates codes in `[-S_REF, S_REF]` and a finite norm ≥ 0 before writing anything.
  - New `UFW1` vector kind `VEC_I16 = 2` (`WalVector::ExactI16 { codes, norm }`: dim, norm f64 bits, codes). Replay re-validates and reports `CorruptWal` on a bad code. `WalVector::dim()` helper.
  - Python: `list_page(...)` returns `{records, codes: (n, dim) int16 | None, norms: float64 | None, next}`, and `upsert_exact(codes, norms, ids, payloads, doc_ids)`. Payload extraction was shared into `payloads_from_py`. Stubs and README updated.
- **Bug found and fixed:** `serde_json` without `float_roundtrip` parsed `store_state.json` `doc_norms` up to 1 ulp off. A checkpoint followed by a reopen therefore changed Dot / L2 scores in the last bit. Enabled the `float_roundtrip` feature, and the round-trip test now guards it (live store vs. checkpoint + reopen compared bit-for-bit). Payload floats now reload exactly as well.
- **Deviations from the plan:**
  - The cursor is `(layout_epoch, slot)`, not `(gen_id, slot)`: in-memory compaction does not bump `gen_id`, and checkpoints do not renumber slots, so `gen_id` would both reject valid cursors and accept stale ones.
  - Re-quantizing a float reconstruction is not idempotent (renormalization shifts the rounding), so a lossless round trip needed the integer import path and its WAL kind rather than "export floats, upsert floats".
  - No separate Python `iter()`: `list_page` plus a three-line loop (in the docstring) covers it without a wrapper class.
- **Tests:**
  - `rust/tests/component_store_pagination.rs` (5 tests): page sizes 1 / 7 / 13 / 64 / 1000 concatenate to `try_list` with no filter, an unindexed filter and an indexed filter.
  - Export → `upsert_exact` is bit-identical (codes, norm bits, ids, scores and raw scores for 5 queries) for Cosine / Dot / L2, including mmap-delta records and a zero vector, across live, in-memory, WAL replay and checkpoint + read-only reopen.
  - Stale cursors after compact / clear / another handle; past-end cursors; cursors surviving a checkpoint with a delete and an append mid-walk; validation of `upsert_exact`; an invalid code in the WAL is reported as corruption.
  - One Python test.
  - Rust tests pass 105/105, Python 129/129 (plus `test_local_st`, which needs `sentence_transformers`, not installed in this venv), clippy, fmt and package mypy are clean, and the new Rust lines are fully covered.
- **Review notes:**
  - Vector kind 2 makes WALs written by `upsert_exact` unreadable to older builds, which reject them with an "unknown WAL vector kind" error. Generation files are unchanged.
  - Exporting holds the read lock for one page at a time, so writers interleave between pages. That is why re-upserted records can show up twice in one walk.
- **Next:** step 4 (TTL as data). Executor: me. It adds a Lean lemma and changes the filter and search path.

### Step 4 — TTL as data — ✅ done
- **Executor:** me. It changes the search and filter path and adds Lean theorems.
- **Delivered:**
  - New module `rust/src/ttl.rs`:
    - the reserved top-level payload key `EXPIRES_AT_KEY = "expires_at_ms"` (Unix ms);
    - a `Clock` trait with `SystemClock` (the default) and `ManualClock`;
    - `ExpiryIndex`: a slot → expiry `HashMap` plus a `(expiry, slot)` `BTreeSet`. "Anything expired?" costs `O(log n)`, and the expired bitmap costs `O(expired)`.
  - The index is kept in step with every slot mutation: `insert_slot`, `tombstone_slot`, `update`, `patch_payload`, replayed `UpdatePayload` / `Clear`, `clear()`, and compaction (`remapped`).
  - It is persisted as `expiries: [(slot, ms)]` in `store_state.json` (`serde(default)`). A pre-TTL state has no `expiries` and is rebuilt by a single payload scan at load. An entry pointing at a dead slot is `CorruptIndex`.
  - **Reads hide expired records:**
    - `candidate_slots` subtracts the expired bitmap *before* top-k, which covers `search` / `search_f64` / `search_batch` / `search_mmr`;
    - `get` / `get_many` / `try_*`, `list` / `try_list` / `list_page`, `count`, `len`, `info().count` and `stats().count` also hide them;
    - `update` / `patch_payload` treat an expired record as absent (they return `false`); `upsert` replaces it and `delete` removes it.
  - `purge_expired()` writes plain `WalOp::Delete` frames, so there is no new WAL op and no format change for older readers. It refuses on read-only handles.
  - `set_clock(Arc<dyn Clock>)` and `now_ms()`. `stats()` gains `ttl_records` and `expired_unpurged`, and `count + tombstones + expired_unpurged == total_slots`.
  - Writes reject an `expires_at_ms` that is neither absent, `null`, nor a `u64`, with `InvalidParameter` and before anything is written. This applies to `upsert`, `upsert_f64`, `upsert_exact`, `update`, and `patch_payload` (checked after the merge, so a merge-patch `null` clears the TTL).
  - Python: `purge_expired()`, `set_clock(now_ms=None)` (a frozen `ManualClock`, or the system clock when `None`), `now_ms()`, and the new `stats` keys. Stubs and README updated.
- **Lean** (`WalModel`, 19 new zero-axiom symbols, gate raised 122 → 141 in `xtask`):
  - `lookupAt alive t s q` is the timed read. `expiresAlive` is the Rust rule (alive iff no expiry, or `t < e`), with `expiresAlive_antitone`.
  - `purgeLog = (expiredIds … (liveIds s)).map delete` and `purge = replay s purgeLog`.
  - `purge_sound_now`: `lookupAt t (purge t s) = lookupAt t s` (the roadmap statement).
  - `purge_sound`: for every `t' ≥ t` under antitone `alive` (via `purge_sound_at` and `deletes_preserve_at`).
  - `purge_complete`: every record expired at `t` is physically gone afterwards.
  - Time is only a read parameter, and `WalOp` is unchanged.
- **Tests:**
  - `rust/tests/component_store_ttl.rs` (8 tests):
    - every read path at 7 clock values against a brute-force oracle;
    - search with expired records removed before top-k: identical ids and score bits to a store that only ever held the visible records, for k ∈ {1, 5, 25, 100} plus filter, allowed-ids, batch and MMR;
    - update / patch / upsert / delete semantics on expired records;
    - validation for all five write paths, with nothing written on failure;
    - the purge WAL holding only `Delete` ops, replayed on reopen, and refused on read-only handles;
    - a differential form of `purge_sound` (12 random histories, purge at `t`, reads at `t' ∈ {t, t+1, t+17, 200}` compared bit for bit);
    - expiries surviving checkpoint, compaction and reopen, the legacy-state scan with and without metadata indexes, and a dead-slot expiry reported as corruption;
    - WAL replay of `patch` / `update` / `Clear`.
  - Three unit tests in `ttl.rs` and one Python test.
  - Rust tests pass 116/116, Python 130 (plus `test_local_st`, which needs `sentence_transformers`), clippy, fmt and mypy are clean, and every new line in `store.rs` and `ttl.rs` is covered.
- **Review notes and limits:**
  - Hiding follows the clock, while purging is permanent. If the wall clock steps backwards past a purge time, purged records stay gone although unpurged ones would reappear; this is the antitonicity assumption in `purge_sound`.
  - Each read samples the clock once, so a `list_page` walk can lose records that expire between pages.
  - `delete` / `delete_by_*` also count expired-but-unpurged records they remove.
  - Only a top-level `expires_at_ms` is recognized, not a nested one.
- **Next:** step 5 (point-in-time read + live backup). Executor: me. It touches WAL replay and the file layout, and needs a Rust ↔ Lean replay differential.

### Step 5 — Point-in-time read + live backup — ✅ done
- **Executor:** me. It touches WAL replay and the on-disk layout.
- **Delivered:**
  - `WalReplayResult` gains `seqs` and `frame_ends`: the seq and end byte offset of each replayed frame.
  - `VerifiedStore::open_readonly_at(dir, use_mmap, at_seq)` replays only frames with `seq ≤ at_seq` (`partition_point` over `seqs`), and `last_seq()` reports `at_seq`.
    - Reachable seqs run from `manifest.last_seq` (the generation base) to the last intact frame; anything else, and the legacy layout, gives `InvalidParameter`.
  - `VerifiedStore::backup(dest) -> last_seq`, for a new or empty `dest` outside the store directory:
    - hard-links every file of the current generation, copying (with fsync) if linking fails;
    - copies exactly the applied WAL prefix: writers sync and copy the whole file under the write lock, while read-only handles copy `applied_wal_len`, so a backup from `open_readonly_at(N)` restores the state at `N`;
    - writes the manifest last via `write_manifest_atomic`, so an interrupted backup cannot be opened.
    - It refuses in-memory or `auto_persist=False` stores (pointing to `snapshot()`), closed handles, a non-empty or nested `dest`, a manifest whose generation changed under a read-only handle, and a WAL shorter than its replayed prefix.
  - Python: `open_readonly(dir, mmap, at_seq=None)` and `backup(dest)`. Stubs and README updated.
- **Tests:**
  - `rust/tests/component_store_backup.rs` (5 tests):
    - every seq from base to last, opened at that seq, matches the writer's state (records, exact vectors, search score bits) recorded after each op, including Clear and a point mid-batch;
    - out-of-range seqs and the legacy layout are rejected;
    - a live backup has hard-linked inodes, survives the source checkpointing, compacting and deleting the old generation, passes `verify_dir`, and opens read-only and as a writer;
    - backups from point-in-time handles restore that prefix;
    - every refusal case above.
  - `differential_lean.rs`: for each prefix of a 15-step script (upsert / overwrite / delete / missing delete / payload updates / Clear after a checkpoint), `open_readonly_at` at that step's seq equals Lean `replay` of the same prefix (`ultrafine-guard --mode wal-replay`).
  - One Python test.
  - Rust tests pass 122/122, Python 131 (plus `test_local_st`), clippy, fmt and mypy are clean. Every new line is covered except the copy-on-link-failure fallback (2 lines), which needs a cross-filesystem destination.
- **Deviations from the plan:**
  - No new Lean theorem: point-in-time soundness is the existing `crash_prefix_split`, and the step adds the planned Rust ↔ Lean differential.
  - `open_readonly_at` is a separate constructor rather than an `at_seq` parameter on `open_readonly`, to keep the Rust API backward compatible; Python uses a keyword argument.
- **Review notes and limits:**
  - Only the current generation's WAL tail can be replayed to a point, because checkpoints and compaction discard older history (reported clearly as "not reachable"). Older restore points need backups taken earlier.
  - A backup is only as independent as its storage, since hard links share inodes.
  - Writers are blocked while the WAL prefix is copied; this is bounded by `wal_max_bytes`.
- **Next:** step 6 (`in_memory()` + `python -m ultrafine_vec inspect`). Executor: a simple agent could do it, but it is small and touches the Python package entry points, so I'll do it inline.

### Step 6 — `in_memory()` + `python -m ultrafine_vec inspect` — ✅ done
- **Executor:** me, inline. It was small enough that handing it to an agent would have cost more than it saved.
- **Delivered:**
  - Rust `VerifiedStore::in_memory(dim, metric)` and Python `VerifiedStore.in_memory(dim=None, metric="cosine", name="memory")`.
  - New `ultrafine_vec/__main__.py` with `inspect DIR [--verify] [--json] [--at-seq N]`:
    - opens the store read-only (optionally at a point in time) and prints `stats()` and metadata;
    - `--verify` runs `verify_dir` first, so it also reports on stores that can no longer be opened.
    - Exit codes are `0` OK, `1` integrity problems found (this wins over a resulting open failure), `2` cannot open or inspect (`OSError` / `UltrafineError`, e.g. a writer holding the lock).
  - Stubs and README updated.
- **Tests:** two Python tests: text, JSON, verify and at-seq output; a corrupt payload; an unreachable seq; a locked store; a missing directory; one real `python -m` subprocess run. Python line and branch coverage stays at 100%, Rust tests pass 122/122, clippy, fmt and mypy are clean.
- **v0.3.x complete.** Before v0.4, run `cargo xtask verify --coverage` (maintainer), and reconcile the `0.2.0` crate version with `FEATURES.md`'s v0.3.0 at release time (no publishing from this plan).
- **Next:** v0.4, starting with step 9 (two-sided integer centering): first the open engine gate (INT4 with roughly 640 exact reads against INT8 with roughly 26 on arxiv), and the i32-range check.

### Step 11 — Exact-read I/O hygiene — ◐ slot sort + WILLNEED prefetch done
- **Executor:** me. Four call sites, a few lines each.
- **Delivered:** the survivors' exact INT16 rows are read in ascending slot order, for both the boundary and the ordered sure-winner rescoring, in `engine.rs` (Cosine) and `store.rs` (Dot / L2). The ranking is by (score, slot), so results are bit-identical; all 122 Rust tests pass unchanged.
- **Deferred:** `madvise(WILLNEED)` and `MADV_HUGEPAGE` need a cold-cache benchmark on macOS (`sudo purge`) and Linux (`echo 3 > /proc/sys/vm/drop_caches`), which the maintainer runs. I didn't benchmark the sort itself: on a warm page cache it is noise, since about 26 reads per query fit in a single small sort.
- **Next:** step 9 kill test, modes A and B.

### Step 9 kill test (modes A / B) — A ✗, B ✓ (Dec 2026)
- **Executor:** me; numpy only (`bench/kill_lowrank_projection.py`). Same setup as the rank-1 test: INT16 unit codes, block-32 asymmetric codes, certified radii, k = 10, 100 queries, and an uncentered PCA basis fitted on a 20k sample.
- **Mode A (prefix-only, INT8 prefix, tail bounded by `‖e_q‖·‖e_d‖`) dies.** Survivors at k = 64 / 128 / 256: arxiv 92,859 / 47,189 / 2,587 (energy 0.88 / 0.93 / 0.97); dbpedia 100,000 / 100,000 / 95,246; scifact 5,183 / 4,829 / 629. Plain INT8 has 28 / 13 / 18. The certified tail term swamps the prefix, so the earlier "96% pruned at 128/768" does not survive exact bounds.
- **Mode B (exact `Bd` plus quantized full-dimension residual) passes, and rank k beats rank 1.** INT4 survivors (B/doc):

| INT4 | plain | mean (k = 1) | k = 8 | k = 16 |
|---|---|---|---|---|
| arxiv 768d | 50,213 (480) | 632 (484) | 253 (512) | **178 (544)** |
| dbpedia 1536d | 895 (960) | 578 (964) | 366 (992) | **286 (1024)** |
| scifact 384d | 4,118 (240) | 265 (244) | 148 (272) | **113 (304)** |

  - INT8 + residual only goes from 28 → 12 (arxiv), which is not worth a format change on its own.
  - The top eigenvector at k = 1 matches the mean (628 vs 632), confirming centering is the rank-1 case.
- **Engine gate (next):** k = 16 INT4 at 544 B/doc against INT8 at 864 B/doc (−37% RAM) plus about 180 exact INT16 reads per query (≈ 140 KB from the mmap at 768d) instead of about 26. That needs an INT4 kernel prototype measured on arxiv: latency and QPS, warm and cold cache. An integer `B` (rounded PCA) is still exact but slightly looser; measure that in the prototype too.

### Step 10 kill test — ✗ (Dec 2026)
- **Executor:** me (`bench/kill_tile_boxes.py`). Docs are sorted by nearest of 256 / 4096 k-means centroids (5 Lloyd steps) and cut into 16- and 256-doc tiles; per-dimension `[lo, hi]` boxes; an oracle τ = the true 10th score.
- **Result:** 0.00% of tiles skippable on arxiv and on dbpedia in every configuration. Sanity check on arxiv: median τ is 0.846, the median tile true maximum 0.759, and the median box bound 1.379, with the *minimum* box bound at 1.18, above any cosine. The bound is valid but useless in 768d.
- **Bitmap-skip salvage:** not needed. Filtered search already scores only candidate positions (`score_candidates_into` over the slot list).

### Step 9 kill test, integer B (Dec 2026) — ✓, everything fits i64 at S = 2^7
- **Executor:** me (`bench/kill_lowrank_projection.py --integer`). Every per-doc quantity is an exact integer, computed the way the engine would store it: `B = round(S·U_k)`, `c = round(tr(BBᵀ)/k)`, `u_d = B·d`, `e_d = c·d − Bᵀu_d`, `e_d' = round(e_d/c)`, INT4 block-32 with integer zero-point and step, `R = e_d − c·dq`.
  - Query side: `w = 2c·u_q − M·u_q` and `σ = e_q − c·e_q'`.
  - Bound: `c²(q·d) = w·u_d + c²·e_q'·dq + c·σ·dq + e_q·R`, with radius `‖e_q‖·‖R‖ + c·‖σ‖·‖dq‖`.
  - A Python bigint spot check asserts the identity and the bound exactly on 200 sampled (q, d) pairs per configuration.
- **Survivors, k = 16, INT4 residual** (float B was 178 / 286 on arxiv / dbpedia 100k):

| S | arxiv 100k | dbpedia 100k | arxiv 1M | max bits: B / u_d / M / w / c²·q·d |
|---|---|---|---|---|
| 2^6 | 222 | 304 | 379 | 4 / 21 / 13 / 33 / 55 |
| **2^7** | **192** | **298** | **318** | **5 / 22 / 15 / 36 / 59** |
| 2^8 | 185 | 296 | 304 | 6 / 23 / 17 / 39 / 63 |
| 2^12 | 182 | 293 | 304 | 10 / 27 / 25 / 51 / 78 |
| plain INT8 | 28 | 13 | 34 | — |

  - k = 8 at S = 2^12 gives 260 / 377 / 454.
- **Findings:**
  - Rounding B to integers costs nothing for S ≥ 2^8 and about 5% at 2^7.
  - At **S = 2^7 the whole exact check fits i64** (59-bit magnitude; `B` fits i8, `u_d` i32, `M` i16), so no i128 is needed. At S = 2^8 the magnitude reaches 63 bits, too tight for i64 once terms are summed.
  - `e_d'` needs 12–13 bits (it fits i16, unlike the i32 worry for centering); the zero-point fits i16 and the step 9–10 bits (u16).
  - Exact bytes/doc: arxiv 560 (INT4 codes 384 + 96 block params + 64 `u_d` + 16 for `‖R‖`, `‖dq‖`) vs INT8 868 (−35%); dbpedia 1040 vs 1732 (−40%).
  - **Survivors grow with n:** at arxiv 1M it is 318 vs INT8's 34 (9.4×; 6.9× at 100k), so about 490 KB of exact INT16 reads per query from the mmap vs about 52 KB. The engine gate must measure at 1M, on a cold cache.
- **Next:** the engine-gate prototype at S = 2^7, k = 16, INT4, i64 throughout. (Superseded by the analytical bound below: S is chosen by a build-time check.)

### Step 9 analytical i64 bound (Dec 2026) — ✓ for S ≤ 2^7; S = 2^8 is unsafe
- **Executor:** me (`bench/kill_lowrank_projection.py --overflow`). The bits in the table above were *sampled*. This entry is a worst case over **all** int16 unit inputs, adversarial and collinear ones included, and over every prefix sum (Cauchy–Schwarz bounds prefixes too). It uses only the fixed `B` via `eig(M)`: `‖Bx‖ ≤ ‖B‖·X`, `‖(cI − BᵀB)x‖ ≤ max(c, λmax − c)·X`, `‖(2cI − M)u‖ ≤ max|2c − λ|·‖u‖`, plus the INT4 step and rounding terms. Here `X = 32767 + √d/2`.
- **A naive bound fails.** With a generic `‖B‖ ≤ S + √(kd)/2` and no spectrum, S = 2^7 gives 62.1 / 63.0 / 64.1 bits at d = 768 / 1536 / 3072. The bound must therefore use the actual `B`.
- **Bound on the i64 sum `w·u_d + c²·e_q'·dq`, k = 16** (arxiv / dbpedia PCA bases equal random orthonormal ones to within 0.1 bit):

| S | d = 768 | d = 1536 | d = 3072 |
|---|---|---|---|
| 2^6 | 2^56.0 (7.0 b headroom) | 2^56.3 (6.7 b) | 2^56.7 (6.3 b) |
| 2^7 | 2^60.0 (3.0 b) | 2^60.2 (2.8 b) | 2^60.6 (2.4 b) |
| 2^8 | 2^64.0 (**overflows**) | 2^64.2 (**overflows**) | 2^64.5 (**overflows**) |

- **Exact integer spectrum (no floats):** the engine replaces `eig(M)` with the Gershgorin interval on the integer 16×16 Gram `M`, `[min_i M_ii − Σ_{j≠i}|M_ij|, max_i Σ_j |M_ij|]`. Every eigenvalue lies inside it, and it can be certified in zero-axiom Lean. Because B is nearly orthonormal, it matches the float eigenvalues to within 0.1 bit in every row above (`--overflow` prints both).
- **Engine rule:**
  - Index build evaluates the Gershgorin bound with integer arithmetic (`isqrt`-ceil for the √d terms) on its own `B`, and requires it to be < 2^63.
  - **S = 2^7 is the default** whenever that check passes; with about 2.5 bits of *proven* headroom, no extra margin is needed. S = 2^6 is used only if a given `B` fails (it costs about 15% more survivors: arxiv 222 vs 192).
  - S is stored in the index, and the kernel needs no runtime overflow checks.
- **Next:** see the per-pass timing below, then the prototype.

### Step 9 baseline: per-pass timing of today's INT8 engine (Dec 2026)
- **Executor:** me. Added `VerifiedIndex::search_f32_timed` / Python `search_timed`, which returns prepare / scan / refine / exact / total ns with a result identical to `search` (both a Rust and a Python test assert this). The normal search path has no clock calls. Script: `bench/bench_pass_split.py` (k = 10, ordered, mmap-backed exact store; `--cold` runs `sudo purge` before each pass).
- **Warm, M-series, 10 cores (4P + 6E):**

| dataset | threads | total µs | scan (pass 1) | refine | exact (pass 2) | exact reads/q |
|---|---|---|---|---|---|---|
| arxiv 100k | 1T | 1172 | 1119 (95%) | 22 | 26 | 38.1 |
| arxiv 100k | 10T | 722 | 686 (95%) | 22 | 8 | 38.1 |
| dbpedia 100k | 1T | 2313 | 2284 (99%) | 0 | 18 | 18.0 |
| dbpedia 100k | 10T | 1353 | 1336 (99%) | 0 | 6 | 18.0 |
| arxiv 1M | 1T | 11693 | 11603 (99%) | 42 | 42 | 41.8 |
| arxiv 1M | 10T | 6785 | 6726 (99%) | 42 | 10 | 41.8 |

  - Exact reads/q include the 10 ordered winner reads, so they exceed the kill test's survivor counts.
- **Findings:**
  - **Warm, pass 1 is everything** (95–99%), and it is **memory-bandwidth bound**: 832 MiB of codes in 11.6 ms ≈ 75 GB/s on one core, about 130 GB/s on all cores. That is why 10T is only 1.7× faster than 1T.
  - So shrinking bytes/doc is the right lever: the −35% from step 9 should translate almost directly into a faster first pass.
  - Warm exact reads cost about 1 µs each. Even 318 survivors at 1M would add only about 0.3 ms to a 7.5 ms projected scan.
  - **Cold is the open risk:** 318 vs 42 page faults on a serial read path. This needs the maintainer's `--cold` run; if it hurts, issue the survivor reads in parallel or with `madvise(WILLNEED)` (step 11 part 2).
- **Next:** the prototype: S = 2^7 (Gershgorin-gated), k = 16, INT4, head-to-head with INT8 using the same timing hooks.


### Step 11 part 2: cold-cache exact reads + `madvise(WILLNEED)` (Dec 2026) — ✓ on macOS
- **Executor:** me (code); maintainer (cold runs, `sudo purge` before each pass). `bench/bench_pass_split.py --cold`, 100 queries, k = 10, ordered. The parallel pass now uses `--threads` (default **5**: on a MacBook Air more threads mostly add E-cores and throttle).
- **Cold, no hint:** every exact read is a serial page fault of about 75 µs. The exact pass becomes 22–44% of the query: arxiv 1M 3.36 ms for 42.4 reads, dbpedia 100k 1.30 ms for 18.
- **Experiment:** `madvise(WILLNEED)` per survivor row before the reads, vs a parallel (rayon) first-byte touch, vs nothing:

| cold exact pass (5T total) | none | **willneed** | touch |
|---|---|---|---|
| arxiv 1M | 3295 µs (11.4 ms) | **588 µs (8.7 ms)** | 1132 µs (9.1 ms) |
| dbpedia 100k | 1320 µs (3.0 ms) | **368 µs (2.0 ms)** | 495 µs (2.2 ms) |

  - Warm cost of `willneed`: about +7 µs per query (one syscall per row).
- **Landed:** `ExactStore::prefetch_rows` issues one `WILLNEED` per mmap-backed survivor row (sorted boundary rows plus winners when ordered) right before pass 2. It is advisory (errors ignored, results unchanged), Unix-only, and no-ops for in-memory rows and the in-RAM delta. Cold 5T queries are now 24–32% faster.
- **For step 9:** with overlapped page-ins, 318 cold survivors cost on the order of 2–4 ms instead of about 24 ms serial. The prototype stays viable but must be measured cold.
- **Hardening (review feedback):** hints are issued in a rolling 256-row window ahead of the reads (a degenerate many-survivor query never fires thousands of syscalls up front), and rows on the same or adjacent 4 KiB granule are coalesced into one `madvise`. memmap2 0.9 page-aligns the address itself (`unix.rs` `advise`), so Linux `EINVAL` cannot occur. Test: 3000 near-duplicates on mmap give more than 600 exact reads, identical to the in-memory index.
- **Pending:** a Linux cold run (`drop_caches`); `MADV_HUGEPAGE` on the code arrays (Linux only).

### Step 9 engine gate — ✗ parked (Dec 2026)
- The prototype is on the unmerged branch `v0.4-int4-proto` (`rust/src/lowrank_proto.rs`, `bench_pass_split.py --lowrank`; the full log is in that branch's roadmap). It is exact (top-10 identical on all queries) and certified (integer Gershgorin, i64).
- **Warm:** 16–31% faster than INT8 at 5–10T with 36–40% less RAM, but 33–49% slower at 1T (compute-bound row layout).
- **Cold:** survivors are 9× INT8's (377 vs 42); even with `WILLNEED` they cost about 2.5 ms vs 0.5 ms, so arxiv 1M 10T ties (7.23 vs 7.27 ms, p99 21 vs 8 ms) and dbpedia loses 1.9×.
- **Revive only if** a kill test shows about 5× fewer survivors, or for RAM-resident exact rows.
- **Next:** step 7.

### Step 7 kill test — ✓ (Dec 2026)
- Kernel: `simd::score_tiles_batch_tracked_with_tier`. Each 4-doc sub-stripe's 128-byte code block is loaded once per block for up to 8 queries. Query quads are broadcast with `vdotq_laneq_s32` from 2 registers. Accumulators are per-query i64. Queries run in register groups of 4 (Q = 8 in one group spilled: 1.38× vs 1.59× at Q = 4), and later groups re-read the codes from L1. x86 and scalar fall back to one single-query pass per query (identical results, no speedup yet). Q = 1 uses the single kernel.
- Parity (`tests/batch_kernel.rs`): bit-identical to the single-query NEON and scalar kernels for Q = 0..8, n_blocks ∈ {1, 3, 24}, ragged tails and offset starts.
- Throughput, synthetic 768-d codes, ms per query:

| | single | Q = 2 | Q = 4 | Q = 8 |
|---|---|---|---|---|
| 100k, 1T | 1.12 | 0.89 (1.25×) | 0.76 (1.47×) | 0.74 (1.51×) |
| 100k, 5T | 0.81 | 0.48 (1.69×) | 0.27 (2.98×) | **0.22 (3.66×)** |
| 1M, 1T | 11.80 | 9.89 (1.19×) | 7.20 (1.64×) | 7.02 (1.68×) |
| 1M, 5T | 7.99 | 4.76 (1.68×) | 2.56 (3.12×) | **2.01 (3.97×)** |

- At 5T, single-query is bandwidth-bound and batching removes ~Q× bytes, so the 3× gate is met at Q = 8. At 1T, batching is NEON-compute-bound (~3.6 ops/cycle; the per-block i64 step/zero-point epilogue is ~6 ops against 8 SDOTs), so it is capped at ~1.7×.
- **Next:** engine API (`search_batch`), parity tests (Q ∈ {0, 1, 3, 7, 8, 9, 17}, filtered and unfiltered), and the real-data bench.

### Step 7 engine — ✓ gate met (Dec 2026)
- API: `VerifiedIndex::search_batch_f32` / `search_batch_filtered_f32`. Python `VerifiedIndex.search_batch` now uses it (same output shape). The search is split into `scan_partition` → `finish_search`. The batch path prepares every query, runs one chunked scan (the same chunk sizes and parallel threshold as single-query, over a per-query `StreamingTopK` vector), and scores each 128-doc slice for all queries in kernel groups of 8 while it is cache-resident. Refine and exact passes then run per query (rayon across queries when `parallel`).
- Filtered batches and Q ≤ 1 delegate to per-query search (the sparse-gather batch kernel is not done). `VerifiedStore.search_batch` (filters, TTL) still loops per query.
- Parity (`component_engine::search_batch_matches_single_query_search_bit_for_bit`): ids, raw i64 scores, f32 score bits and certificates equal per-query search. Covers Q ∈ {0, 1, 3, 7, 8, 9, 17}, k ∈ {1, 10, n + 5}, ordered/unordered, serial/parallel, filtered/unfiltered, a Stage-1.5 wide-boundary corpus, dim 200 (padded 224) with a ragged final tile, and shape errors.
- Real data (`bench/bench_batch.py`, warm, 200 queries, QPS; ids checked identical on every query):

| | single | Q = 1 | Q = 4 | Q = 8 | Q = 32 | Q = 100 |
|---|---|---|---|---|---|---|
| arxiv 100k, 1T | 738 | 1.17× | 1.79× | 1.80× | 1.80× | 1.83× |
| arxiv 100k, 5T | 1114 | 1.00× | 2.65× | **3.23×** | 3.44× | 3.49× |
| dbpedia 100k, 1T | 419 | 1.05× | 1.35× | 1.57× | 1.71× | 1.75× |
| dbpedia 100k, 5T | 585 | 1.00× | 2.68× | **3.45×** | 3.86× | 4.02× |
| arxiv 1M, 1T | 82 | 1.04× | 1.69× | 1.70× | 1.69× | 1.72× |
| arxiv 1M, 5T | 119 | 1.00× | 2.91× | **3.61×** | 3.93× | 3.99× |

- Gate: ≥ 3× at Q = 8 multi-thread ✓ (3.2–3.6×), no Q = 1 regression ✓. At 1T it is capped at ~1.8× by NEON compute (the per-block i64 step/zero-point epilogue).
- **Open:** AVX2 / AVX-512 VNNI batch kernels (x86 is correct, via the per-query fallback, but has no speedup; needs x86 hardware to tune and verify); a filtered-batch kernel; store-level batching.
- **x86 batch kernels (unverified at run time; CI verifies):** `score_tiles_batch_avx2` (Avx2 and Avx512 tiers) and `score_tiles_batch_avx512vnni` reuse the CI-tested single-query sub-stripe helpers (`subtile_dot_s_avx2` / `subtile_dpbusd_avx512vnni` + `accum_subtile4_avx2`) in tile → sub-stripe → query → block order. Each 4-doc sub-stripe (3–6 KB) comes from DRAM once and from L1 for the other queries, so bandwidth is shared but per-query compute is unchanged (no register-blocked x86 micro-kernel yet).
  - The kernel parity test now runs every tier the CPU supports, so an AVX-512 VNNI runner (Zen 4) also checks the AVX2 kernel; a Zen 3 runner (EPYC 7763, AVX2 only) checks AVX2. The engine parity test uses the detected tier.
  - Locally: x86_64-linux `cargo clippy --all-targets` is clean and the code compiles (no Linux linker here, so nothing runs). No x86 speedup measured yet.
- **Register-blocked x86 batch kernels (replace the above):** per (block, 4-doc sub-stripe), the codes are loaded and widened (AVX2: 8 × `cvtepi8_epi16`; VNNI: 2 × 64 B `^ 0x80`) once and zero-points / steps widened to i64 once. Each query's quad broadcasts are precomputed once per call (AVX2: 8 ymm per block; VNNI: 2 zmm per block). Per query per sub-stripe-block that is 8 `vpmaddwd` (AVX2) or 2 `vpdpbusd` (VNNI) plus the shared epilogue, roughly half the previous per-query ops. Accumulators are `[[__m256i; 4]; 8]` per tile (L1). Same integer arithmetic as the single-query kernels (only the add association differs; ≤ 2^18 per lane, no overflow), so it stays bit-identical; CI's all-tier parity test is the run-time check.
- **Dispatch soundness (Dec 2026 review, items 1.1 / 1.3 / 1.5 / 2):** `SimdTier` is now a sealed capability witness (`SimdTier(TierKind)`, private field; minted only by `detect` / `scalar` / `try_new` / `supported`, all CPU-verified), so every safe `*_with_tier` entry point is sound with any tier value. `detect_tier` checks AVX2 explicitly. `score_tiles_tracked_with_tier` asserts the `r_l2` / `d_hat_l2` / code / meta bounds the NEON kernel reads unchecked, and the NEON filtered kernel indexes `r_l2` / `d_hat_l2` checked (per doc, outside the block loop). Batch dispatch: same `try_avx512 → match` shape as the rest. Tests: tier contract, plus out-of-bounds `r_l2` / filtered id must panic on every supported tier. Perf (M5, A/B against `8dedac7` in alternating runs): groups 1 / 3 / 6 within ±3%, end-to-end QPS unchanged (arxiv 100k 5T 1126.6, 1M 123.4). The remaining review items are in step 7b.
- **Filtered batch (`search_batch_filtered_f32`, Python `search_batch_filtered`):** no new kernel. Each 128-candidate slice of the shared `allowed_ids` is scored for every query back to back with the single-query filtered kernel, so later queries gather the same codes from L1/L2. Bit-identical by construction; the parity test covers dense (below and above the 8192 parallel threshold), sparse (1/29) and clustered filters. Warm, uniform-random filter, `bench_batch.py --filter`:

  | arxiv, Q = 8 vs loop of `search_filtered` | F = 0.5 | F = 0.1 | F = 0.01 |
  |---|---|---|---|
  | 100k, 5T | 2.88× | 3.49× | 1.06× (m = 976: fixed per-query cost) |
  | 1M, 5T | 3.03× | 4.13× | 3.45× |
  | 1M, 1T | 1.48× | 2.17× | 3.40× |

  Q = 1 at 5T: 1.00× everywhere. Possible follow-up: dense runs through the register-blocked batch tile kernel (F = 0.5 is ~10% below unfiltered).
- **Filtered batch selectivity sweep** (`bench_batch.py --filter 0.001 0.01 0.1 0.25 0.5`, pre-resolved ids, 5T, after the finish-threshold fix):

  | F (1M) | single QPS | Q = 8 | Q = 100 | F (100k) | single QPS | Q = 8 | Q = 100 |
  |---|---|---|---|---|---|---|---|
  | 0.001 | 11553 | 1.14× | 1.21× | 0.001 | 56650 | 1.16× | 1.23× |
  | 0.01 | 820 | 3.25× | 5.60× | 0.01 | 13291 | 1.10× | 1.19× |
  | 0.1 | 121.8 | 4.21× | 5.93× | 0.1 | 1197 | 3.44× | 5.09× |
  | 0.25 | 110.0 | 3.37× | 3.76× | 0.25 | 1096 | 2.94× | 3.49× |
  | 0.5 | 107.3 | 2.88× | 3.17× | 0.5 | 984 | 2.86× | 3.32× |

  (0.1–0.5 rows from the run just before the fix, which does not touch m ≥ 4096.) The fix: the batch's per-query finish (stages 2–3) fanned out on rayon even for m = 107, giving 0.61–0.73× at Q = 4–8. It now runs serially below `FINISH_PAR_MIN_DOCS = 4096` (1.11–1.23×; 4096 beat 512 at m ≈ 1000). Also seen: at 1T, batched Q = 1 is 1.08–1.7× faster than the single-query `search_filtered` wrapper, which suggests per-call overhead in the single filtered Python path (unmeasured).

- **Store-level batch (`VerifiedStore.search_batch`, Rust + Python):** the candidate slots (filter / allowed ids / TTL) are resolved once per batch, so every query in it sees one TTL snapshot. Cosine stores take their first fetch for every query from one shared engine batch scan; each query then runs its own refetch loop for dedup / threshold, so results match `search` exactly. Dot / L2 keep the per-query tracked path but share the slots. Test: store `search_batch` == loop of `search` (hits, payloads, certificates) for 3 metrics × 6 option sets with tombstones, with mutations killed (wrong first fetch, swapped results). `bench_batch.py --store [--index-payload]`, arxiv 100k in-memory cosine store, 5T, filter `eq g 0` over `g = i % (1/F)`:

  | payload filter | `g` indexed? | single QPS | Q = 8 | Q = 100 |
  |---|---|---|---|---|
  | none | — | 1111 | 3.15× | 3.48× |
  | 1/10 | yes | 1120 | 3.18× | 4.82× |
  | 1/100 | yes | 12240 | 1.07× | 1.20× |
  | 1/10 | no | 266 | 5.61× | 17.3× |
  | 1/100 | no | 338 | 6.62× | 31.6× |

  The indexed rows are the kernel story: at 1/100 the filtered scan is only ~1000 docs, so batching barely helps (1.07–1.20×). The unindexed rows are mostly *filter amortization*: the ~3 ms predicate scan over 100k payloads runs once per batch instead of once per query. Do not quote them as SIMD batching gains.
- **Coverage gate:** the AVX-512 kernels moved to `rust/src/simd/avx512.rs`, reached through `#[inline]` `try_*` wrappers called once per kernel call (the same feature checks as before; no hot-loop change; NEON re-benched: unchanged within noise). `cargo xtask verify --coverage` excludes only that file, with a printed note, on hosts without AVX-512 VNNI. Cause of the red CI: an EPYC 7763 (AVX2-only) runner passed all 124 tests but measured 95.4% lines, because ~340 AVX-512 lines cannot execute there.
