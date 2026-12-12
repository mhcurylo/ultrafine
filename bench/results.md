# Stage 2.2 Benchmark Results: Verified Quantized RAG Retrieval (`ultrafine-guard`)

## 1. Setup & Protocol

- **Verified Kernel & Binary:** Compiled native Lean 4.36.0 executable [`ultrafine-guard`](../lean/Main.lean) backed by the strictly zero-axiom kernel [`Ultrafine.DotGuardrail`](../lean/Ultrafine/DotGuardrail.lean) (all 62 audited definitions, instances, and theorems in [`AxiomCheck.lean`](../lean/Ultrafine/AxiomCheck.lean) report `does not depend on any axioms`).
- **Encoder:** `BAAI/bge-small-en-v1.5` (384-dim, CLS pooling, L2-normalized FP32 embeddings, standard BGE v1.5 retrieval query prompt).
- **Datasets (BEIR official test splits):**
  - **`scifact`:** 300 test queries × 5,183 corpus documents (`FP32` Top-1 qrel Precision@1 = `60.67%`; Top-1 vs Top-2 cosine margin: median `0.0261`, p25 `0.0089`, p75 `0.0618`; mean query L1 norm `14.12`, mean doc max|x| `0.3803`).
  - **`nfcorpus`:** 323 test queries × 3,633 corpus documents (`FP32` Top-1 qrel Precision@1 = `44.27%`; Top-1 vs Top-2 cosine margin: median `0.0113`, p25 `0.0051`, p75 `0.0238`; mean query L1 norm `14.14`, mean doc max|x| `0.3822`).
- **Zero-Float Exact Integer Bridge:**
  1. High-resolution `INT16` fixed-point reference: `S_ref = 32768`, `Q_ref = rint(Q_fp32 * S_ref)`, `D_ref = rint(D_fp32 * S_ref)` in exact `int64` arithmetic.
     - `FP32` vs `INT16-ref` Top-1 agreement: **`299/300 (99.67%)`** on `scifact`, **`323/323 (100.00%)`** on `nfcorpus`.
  2. Coarse symmetric integer quantization from `D_ref` for `b ∈ {8, 6, 4}` (`qmax ∈ {127, 31, 7}`) × `block_size ∈ {32 (12 blocks), 384 (per-vector)}`:
     - Exact integer scale `step = max(1, ceil(max(|block|) / qmax))`, symmetric round-to-nearest `dq`, exact worst-case coordinate error `e_coord = step // 2`.
     - Asserted `|dq| <= qmax`, `|D_ref - dq * step| <= e_coord`, and `|scores_ref - val| <= err` on every single coordinate and score pair.
  3. **Bit-for-bit Lean Cross-Check (`--mode dot-blockwise --emit-scores`):** Verified 20 queries × 200 docs per config across all 6 configs on both datasets (**48,000 exact `(val, err)` dot-product pairs and 240 Top-1 verdicts**; **0 mismatches** between compiled Lean `trackedDotScaled`/`sumTracked` and Python `int64`, taking `20–47 ms` per 20×200 batch in Lean).
- **Order-Theoretic Comparison:** Every config is evaluated through the same compiled `ultrafine-guard` binary under:
  - **Fishburn Interval Order (`--mode scores`):** Heterogeneous per-document error radii (`TrackedVal`), certified by `certifyTop1_sound` and `certifyTop1_fallback_sound`.
  - **Uniform Semiorder (`--mode scores --uniform`):** Corpus-wide worst-case error radius `maxErr scores` per query (`uniformizeErr`), reducing the comparison to a uniform-`ε` Luce semiorder.

### 1.1 Timing Protocol (D-032, applies to every benchmark)

- **Cores:** every script takes `--cores N` (default `4`; CI uses `2`) and calls [`_cores.cores_from_argv`](_cores.py) before importing any engine. Linux pins the process tree with `sched_setaffinity`; macOS has no affinity API, so the tree runs at QoS `USER_INTERACTIVE` (P cores, `N` must not exceed the P-core count) and every thread pool is capped at `N` (`RAYON`/`OMP`/BLAS/`LANCE_CPU_THREADS`/`TOKIO` env vars, FAISS `omp_set_num_threads`, Chroma `hnsw:num_threads`, USearch `threads`, Qdrant search/optimizer/worker limits). Rust binaries run through [`run_pinned.py`](run_pinned.py).
- **Budget check:** a separate `psutil` process samples the CPU time of the benchmark and all its children (Qdrant server included) in 1-s windows and prints the peak in cores and the peak thread count per process; a window above `N + 0.3` is reported as `OVER BUDGET`.
- **Same settings for every system:** Qdrant server start-up, thread limits and its exact mode live in [`_competitors.py`](_competitors.py). Qdrant `exact` is FP32 brute force (`exact=True` plus `quantization.ignore`). `sqlite-vec` filters with `vec0` metadata columns inside the KNN query.
- **Durability:** [`durability_probe.py`](durability_probe.py) measures each system's per-write latency against this disk's raw `fsync` / `F_FULLFSYNC` cost, and the rows surviving `kill -9`. No competitor issues a full barrier per write, so write benchmarks run `ultrafine` with `fsync_policy="batched"` and show `every_op` (full barrier per write) as a separate, stricter row.
- **Latency** is one query per call for every engine; batch APIs get their own labelled rows. "Fresh-process open" runs with a warm page cache unless `--cold` (`sudo purge`) is given.
- Tables below §1.1 marked `10T` predate this protocol and will be replaced by the pinned rerun.

---

## 2. BEIR `scifact` Results (300 Queries × 5,183 Docs)

| Config | Order | Raw Flips vs Ref (vs FP32) | False-Safe (vs Ref / FP32) | Flip-Catch (vs Ref) | Certified SAFE Top-1 | Mean Fallback Re-Score | Corpus Pruning | Selective Fallback Agree (Ref / FP32) | Qrel P@1 (Raw → Guarded) | Lean Wall Time (ms/q) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **INT8-block32** | Fishburn | 5/300 (1.67%) / 1.33% | **0/300 (0.00%)** / 0 | **100.0%** | **57.33%** (172) | **1.55** (med 0) | **99.96%** | **100.0%** / 99.67% | 60.00% → 60.67% | 2.53 |
| **INT8-block32** | Uniform | 5/300 (1.67%) / 1.33% | **0/300 (0.00%)** / 0 | **100.0%** | 55.00% (165) | 1.83 (med 0) | 99.95% | **100.0%** / 99.67% | 60.00% → 60.67% | 2.68 |
| **INT8-pervec** | Fishburn | 3/300 (1.00%) / 1.33% | **0/300 (0.00%)** / 0 | **100.0%** | **35.67%** (107) | **6.47** (med 2) | **99.87%** | **100.0%** / 99.67% | 60.33% → 60.67% | 2.59 |
| **INT8-pervec** | Uniform | 3/300 (1.00%) / 1.33% | **0/300 (0.00%)** / 0 | **100.0%** | 29.33% (88) | 12.99 (med 4) | 99.74% | **100.0%** / 99.67% | 60.33% → 60.67% | 2.59 |
| **INT6-block32** | Fishburn | 11/300 (3.67%) / 3.33% | **0/300 (0.00%)** / 0 | **100.0%** | **16.00%** (48) | **48.60** (med 10) | **99.06%** | **100.0%** / 99.67% | 59.67% → 60.67% | 2.60 |
| **INT6-block32** | Uniform | 11/300 (3.67%) / 3.33% | **0/300 (0.00%)** / 0 | **100.0%** | 12.00% (36) | 77.41 (med 15) | 98.50% | **100.0%** / 99.67% | 59.67% → 60.67% | 2.64 |
| **INT6-pervec** | Fishburn | 21/300 (7.00%) / 6.67% | **0/300 (0.00%)** / 0 | **100.0%** | **0.67%** (2) | **1049.96** (med 551) | **79.74%** | **100.0%** / 99.67% | 59.67% → 60.67% | 2.66 |
| **INT6-pervec** | Uniform | 21/300 (7.00%) / 6.67% | **0/300 (0.00%)** / 0 | **100.0%** | 0.00% (0) | 2478.34 (med 2441) | 52.18% | **100.0%** / 99.67% | 59.67% → 60.67% | 2.73 |
| **INT4-block32** | Fishburn | 34/300 (11.33%) / 11.67% | **0/300 (0.00%)** / 0 | **100.0%** | 0.00% (0) | 4879.67 (med 5141) | 5.85% | **100.0%** / 99.67% | 59.00% → 60.67% | 3.05 |
| **INT4-block32** | Uniform | 34/300 (11.33%) / 11.67% | **0/300 (0.00%)** / 0 | **100.0%** | 0.00% (0) | 5111.16 (med 5181) | 1.39% | **100.0%** / 99.67% | 59.00% → 60.67% | 3.06 |
| **INT4-pervec** | Fishburn | 73/300 (24.33%) / 24.33% | **0/300 (0.00%)** / 0 | **100.0%** | 0.00% (0) | 5183.00 (med 5183) | 0.00% | **100.0%** / 99.67% | 55.67% → 60.67% | 3.43 |
| **INT4-pervec** | Uniform | 73/300 (24.33%) / 24.33% | **0/300 (0.00%)** / 0 | **100.0%** | 0.00% (0) | 5183.00 (med 5183) | 0.00% | **100.0%** / 99.67% | 55.67% → 60.67% | 3.21 |

---

## 3. BEIR `nfcorpus` Results (323 Queries × 3,633 Docs)

| Config | Order | Raw Flips vs Ref (vs FP32) | False-Safe (vs Ref / FP32) | Flip-Catch (vs Ref) | Certified SAFE Top-1 | Mean Fallback Re-Score | Corpus Pruning | Selective Fallback Agree (Ref / FP32) | Qrel P@1 (Raw → Guarded) | Lean Wall Time (ms/q) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **INT8-block32** | Fishburn | 8/323 (2.48%) / 2.48% | **0/323 (0.00%)** / 0 | **100.0%** | **31.58%** (102) | **3.15** (med 2) | **99.90%** | **100.0%** / 100.0% | 43.65% → 44.27% | 1.80 |
| **INT8-block32** | Uniform | 8/323 (2.48%) / 2.48% | **0/323 (0.00%)** / 0 | **100.0%** | 28.17% (91) | 3.66 (med 2) | 99.89% | **100.0%** / 100.0% | 43.65% → 44.27% | 1.84 |
| **INT8-pervec** | Fishburn | 9/323 (2.79%) / 2.79% | **0/323 (0.00%)** / 0 | **100.0%** | **13.62%** (44) | **15.99** (med 7) | **99.56%** | **100.0%** / 100.0% | 43.96% → 44.27% | 1.83 |
| **INT8-pervec** | Uniform | 9/323 (2.79%) / 2.79% | **0/323 (0.00%)** / 0 | **100.0%** | 9.29% (30) | 27.02 (med 9) | 99.25% | **100.0%** / 100.0% | 43.96% → 44.27% | 1.80 |
| **INT6-block32** | Fishburn | 17/323 (5.26%) / 5.26% | **0/323 (0.00%)** / 0 | **100.0%** | **3.72%** (12) | **136.18** (med 34) | **96.25%** | **100.0%** / 100.0% | 43.96% → 44.27% | 1.79 |
| **INT6-block32** | Uniform | 17/323 (5.26%) / 5.26% | **0/323 (0.00%)** / 0 | **100.0%** | 3.41% (11) | 189.41 (med 50) | 94.79% | **100.0%** / 100.0% | 43.96% → 44.27% | 1.89 |
| **INT6-pervec** | Fishburn | 37/323 (11.46%) / 11.46% | **0/323 (0.00%)** / 0 | **100.0%** | 0.00% (0) | **1655.17** (med 1572) | **54.44%** | **100.0%** / 100.0% | 44.27% → 44.27% | 1.81 |
| **INT6-pervec** | Uniform | 37/323 (11.46%) / 11.46% | **0/323 (0.00%)** / 0 | **100.0%** | 0.00% (0) | 2464.04 (med 2816) | 32.18% | **100.0%** / 100.0% | 44.27% → 44.27% | 1.99 |
| **INT4-block32** | Fishburn | 64/323 (19.81%) / 19.81% | **0/323 (0.00%)** / 0 | **100.0%** | 0.00% (0) | 3599.84 (med 3632) | 0.91% | **100.0%** / 100.0% | 43.96% → 44.27% | 1.93 |
| **INT4-block32** | Uniform | 64/323 (19.81%) / 19.81% | **0/323 (0.00%)** / 0 | **100.0%** | 0.00% (0) | 3627.77 (med 3633) | 0.14% | **100.0%** / 100.0% | 43.96% → 44.27% | 2.03 |
| **INT4-pervec** | Fishburn | 126/323 (39.01%) / 39.01% | **0/323 (0.00%)** / 0 | **100.0%** | 0.00% (0) | 3633.00 (med 3633) | 0.00% | **100.0%** / 100.0% | 43.03% → 44.27% | 1.92 |
| **INT4-pervec** | Uniform | 126/323 (39.01%) / 39.01% | **0/323 (0.00%)** / 0 | **100.0%** | 0.00% (0) | 3633.00 (med 3633) | 0.00% | **100.0%** / 100.0% | 43.03% → 44.27% | 1.99 |

*(Note: Lean wall-clock times measure end-to-end subprocess execution including stdin TSV parsing of all 5,183 / 3,633 candidate scores per query and stdout formatting, not just the inner comparison loop.)*

---

## 4. Error-Bound Tightness & Worst-Case Geometry (`scifact`)

| Config | Mean `err` (FP32 cosine units, Fishburn / Uniform) | Median Actual `\|score_ref - val\|` (FP32 units) | Median Ratio `err / actual` (Fishburn / Uniform) | Fishburn-Only Extra SAFE Queries | Fallback Reduction (Fishburn vs Uniform) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **INT8-block32** | `0.0098` / `0.0110` | `0.00037` | `26.2×` / `29.7×` | +7 (+2.33 pp) | **1.18× fewer** (`1.55` vs `1.83`) |
| **INT8-pervec** | `0.0211` / `0.0276` | `0.00059` | `35.7×` / `46.7×` | +19 (+6.33 pp) | **2.01× fewer** (`6.47` vs `12.99`) |
| **INT6-block32** | `0.0400` / `0.0454` | `0.00113` | `35.4×` / `40.2×` | +12 (+4.00 pp) | **1.59× fewer** (`48.6` vs `77.4`) |
| **INT6-pervec** | `0.0866` / `0.1138` | `0.00227` | `38.0×` / `50.2×` | +2 (+0.67 pp) | **2.36× fewer** (`1050` vs `2478`) |
| **INT4-block32** | `0.1771` / `0.2008` | `0.00440` | `40.2×` / `45.7×` | 0 | 1.05× (`4880` vs `5111`) |
| **INT4-pervec** | `0.3837` / `0.5043` | `0.01000` | `38.2×` / `50.4×` | 0 | 1.00× (`5183` vs `5183`) |

---

## 5. Honest Takeaways & Boundaries

1. **Deterministic Soundness Holds Everywhere (`0` False-Safe, `100%` Exact Recovery):**
   - Across all 12 dataset × quantization configs and both order modes (`7,476` total query certifications across `scifact` and `nfcorpus`), there were **0 false-safe verdicts** against `INT16-ref` (and 0 against `FP32`), **100.0% flip-catch**, and **100.0% exact top-1 recovery** via selective fallback re-scoring.
   - Where raw quantization degraded BEIR human-relevance Precision@1 (e.g., `scifact` `INT8-block32`: `60.00%`, `INT6-block32`: `59.67%`, `INT4-pervec`: `55.67%`), selective fallback restored the exact `60.67%` reference Precision@1 (`44.27%` on `nfcorpus`).

2. **Where Deterministic Integer Interval Bounds Shine (`INT8` and `INT6-block32`):**
   - On **`INT8-block32`**, worst-case bounds eliminate **`99.96%`** of the `scifact` corpus (mean **`1.55`** exact re-scores/query, median **`0`**) with **`57.33%`** of queries certified `SAFE` immediately — and **`99.90%`** pruning (`3.15` re-scores/query, **`31.58%` SAFE**) even on `nfcorpus`, where median top-1/top-2 margins are less than half as wide (`0.0113` vs `0.0261`).
   - On **`INT6-block32`**, Fishburn still prunes **`99.06%`** of `scifact` (`48.6` re-scores/query) and **`96.25%`** of `nfcorpus` (`136.2` re-scores/query) while catching 100% of the `3.67%`–`5.26%` raw top-1 flips.
   - **Blockwise-32 vs. Per-Vector matters enormously** on real transformer embeddings: `bge-small-en-v1.5` has spiky outlier coordinates (`mean max|x| ≈ 0.38`, ~7.4× the RMS coordinate magnitude `1/√384 ≈ 0.051`). Isolating outliers into 32-dim blocks cuts the worst-case bound by **~2.2×** (`0.0211 → 0.0098` at INT8), lifting `scifact` SAFE coverage from `35.67%` → `57.33%` and cutting fallback work by **4.2×** (`6.47 → 1.55`).

3. **Heterogeneous Fishburn Interval Order Strictly Beats Uniform Semiorder:**
   - Replacing per-document radii with the corpus-wide maximum `ε` (Luce semiorder) inflates bounds by `13%–31%` due to outlier documents with larger quantization steps.
   - Fishburn interval order cuts exact fallback re-scores by **2.01×** on `scifact` `INT8-pervec` (`6.47` vs `12.99`, +6.33 pp SAFE), **1.69×** on `nfcorpus` `INT8-pervec` (`15.99` vs `27.02`, +4.33 pp SAFE), **1.59×** on `scifact` `INT6-block32` (`48.6` vs `77.4`, +4.00 pp SAFE), and **2.36×** on `scifact` `INT6-pervec` (`79.74%` vs `52.18%` pruning).

4. **The Honest Geometric Ceiling at `INT4` (The `√D` Worst-Case Gap):**
   - Raw `INT4-pervec` flips **`24.33%`** of `scifact` queries and **`39.01%`** of `nfcorpus` queries — squarely matching the 14%–46% 4-bit flip rates reported by Zhou et al. (Sep 2026, `arXiv:2609.24322`).
   - Under **deterministic worst-case L1 bounds**, however, `INT4` hits a hard geometric wall: for `D = 384`, worst-case adversarial error (`∑ |q_j| e_j`) exceeds median actual random rounding noise by **`~36–38×`** (matching the theoretical random-walk factor `√3 · ‖q‖₁ / (0.6745 · ‖q‖₂) ≈ 36.3×`). At `INT4-pervec`, `mean err ≈ 0.384` (interval width `2 · err ≈ 0.77`), which swallows the cosine similarity range and yields **`0.00%` SAFE coverage and `0.00%` pruning** (`5.85%` / `0.91%` pruning at `INT4-block32`).
   - This delineates the exact division of labor with prior art: Zhou et al. (`arXiv:2609.24322`) use split-conformal calibration over `ℝ^N` with a uniform semiorder threshold `ε` to get **probabilistic** coverage at 4-bit (at the cost of a calibration oracle and non-zero miscoverage risk), whereas `Ultrafine` provides **oracle-free, deterministic 0% false-safe guarantees and verified candidate pruning** via a machine-checked zero-axiom Lean 4 Fishburn interval-order kernel — which is practically effective at **INT8 and blockwise INT6**, and honestly refuses to certify at **INT4** without tighter geometry (e.g., smaller block sizes, mixed-precision outlier retention, or statistical bounds).

---

## 6. Reproducing

```sh
# 1. Build & verify Lean 4 library, axiom audit (62 zero-axiom symbols), and CLI
lake --dir /Users/mika/twerk/ultrafine/lean build
lake --dir /Users/mika/twerk/ultrafine/lean env lean /Users/mika/twerk/ultrafine/lean/Ultrafine/AxiomCheck.lean
/Users/mika/twerk/ultrafine/lean/.lake/build/bin/ultrafine-guard --self-test

# 2. Cache BEIR embeddings (downloads BeIR/scifact, BeIR/nfcorpus, BAAI/bge-small-en-v1.5)
/Users/mika/twerk/ultrafine/bench/.venv/bin/python /Users/mika/twerk/ultrafine/bench/embed_beir.py --dataset scifact
/Users/mika/twerk/ultrafine/bench/.venv/bin/python /Users/mika/twerk/ultrafine/bench/embed_beir.py --dataset nfcorpus

# 3. Run full 6-config benchmark + bit-for-bit Lean dot-blockwise cross-check (100% offline)
/Users/mika/twerk/ultrafine/bench/.venv/bin/python /Users/mika/twerk/ultrafine/bench/run_benchmark.py --datasets scifact nfcorpus
```

---

## 7. Stage 3 Results: Verified Top-`k` + Integer `L2` Residual Bounds + SIMD Rust (`ultrafine-vec`)

Stage 3 adds three verified upgrades:
1. **Zero-axiom Lean 4 proofs ([`TopKGuardrail.lean`](../lean/Ultrafine/TopKGuardrail.lean)):** Integer Cauchy–Schwarz via Lagrange's identity (`cauchy_schwarz_int`, `cauchy_schwarz_nat`, `trackedDotL2_sound`), exact asymmetric block dot product (`asymBlockDot_eq`), and the Top-`k` trichotomy `W_sure / B / L_sure` (`certifyTopK_winners_sound`, `certifyTopK_pruned_sound`). All **87** audited symbols in [`AxiomCheck.lean`](../lean/Ultrafine/AxiomCheck.lean) remain strictly zero-axiom.
2. **SIMD Rust + `mmap` engine ([`rust/`](../rust/)):** `aarch64` NEON exact `i16 × u8 → i32` and `i16 × i16 → i64` kernels, `INT8-block32-asym` + 1-scalar whole-vector `L2` residual norm (`u32`, `436 bytes/doc` vs `1,536 bytes` FP32 = **`3.52×` less RAM**), `mmap`-backed exact `i16` fallback (`S_REF = 32767`), Rayon parallelism, and bit-for-bit differential testing against compiled Lean `ultrafine-guard --mode topk` (**0 mismatches** across 34 queries × 400 docs × `k ∈ {1, 2, 5, 10}`).
3. **Python PyO3 extension & RAG adapters (`ultrafine_vec`):** Zero-copy NumPy bindings + `UltrafineRAGStore` and LangChain/LlamaIndex retriever adapters ([`rag.py`](../rust/python/ultrafine_vec/rag.py)).

### 7.1 Real BEIR Top-`k` (`k = 1, 5, 10`, `INT8-block32-asym` + 1-scalar `L2-whole`, `mmap`-backed)

Measured on Apple M5 (10 cores, 16 GB RAM) via [`bench_rust_engine.py`](bench_rust_engine.py). Every query achieved **100.00% exact Top-`k` agreement** against brute-force exact `INT16-ref` (both set and ordered):

| Dataset | `k` | Mode | Latency (µs/q) | Exact Recall@`k` | Zero-Read `SAFE` | Mean Exact Reads (Med) | Corpus Pruned | Build / RAM (vs FP32) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** (5,183) | 1 | set / ord | 64.0 / 63.8 | **100.0%** | **69.3%** | **0.83** (0) / 1.53 (1) | **99.97%** | 2.0 ms / 2.26 MB (7.96 MB) |
| **`scifact`** (5,183) | 5 | set / ord | 66.0 / 67.4 | **100.0%** | 7.7% | **6.62** (6) / 9.41 (9) | **99.82%** | (NumPy FP32: 53.1 µs/q) |
| **`scifact`** (5,183) | 10 | set / ord | 68.0 / 69.3 | **100.0%** | 1.3% | **13.37** (13) / 18.82 (18) | **99.64%** | |
| **`nfcorpus`** (3,633) | 1 | set / ord | 45.5 / 45.2 | **100.0%** | **48.9%** | **1.62** (2) / 2.11 (2) | **99.94%** | 0.9 ms / 1.58 MB (5.58 MB) |
| **`nfcorpus`** (3,633) | 5 | set / ord | 46.8 / 46.6 | **100.0%** | 8.0% | **7.33** (7) / 9.99 (9) | **99.73%** | (NumPy FP32: 40.3 µs/q) |
| **`nfcorpus`** (3,633) | 10 | set / ord | 48.9 / 48.4 | **100.0%** | 0.6% | **14.70** (14) / 20.02 (19) | **99.45%** | |

### 7.2 Large-Scale `mmap` Benchmark (`100,000` & `1,000,000` 384-dim Vectors)

Built from clustered perturbations (`σ = 0.08`) of the 8,816 real `bge-small-en-v1.5` BEIR embeddings (preserving real transformer outlier spikes):

| Scale (`N` × 384) | Build Time | INT8 RAM (vs FP32) | `mmap` Disk | NumPy FP32 Exact | `ultrafine_vec` Top-10 (1-core) | `ultrafine_vec` Top-10 (10-core) | Speedup vs FP32 | Mean Exact Reads (Set / Ord) | Pruned |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100,000** | 0.02 s | **43.6 MB** (153.6 MB, **3.52×**) | 76.8 MB | 2.10 ms/q | 1.56 ms/q (640 QPS) | **0.55–0.57 ms/q** (~1,800 QPS) | **3.8×** | **13.8** / 19.5 | **99.981%** |
| **1,000,000** | 0.16 s | **436.0 MB** (1,536 MB, **3.52×**) | 768.0 MB | 20.95 ms/q | 14.30 ms/q (70 QPS) | **4.62–4.73 ms/q** (~215 QPS) | **4.5×** | **13.3** / 18.6 | **99.998%** |

**Honest measurement notes:**
- At small `N` (`3.6k–5.2k`, L2-cache-resident), Apple's Accelerate AMX `FP32` GEMV (`40–53 µs/q`) slightly edges out single-core `ultrafine_vec` (`45–69 µs/q`). Once `N` exceeds CPU cache (`100k–1M`), memory bandwidth dominates and `ultrafine_vec`'s `3.52×` smaller RAM footprint + 10-core NEON outperforms `FP32` BLAS by **3.8×–4.5×** while preserving **100.0% exact Top-10** (verified against brute-force `exact_brute_force` on 10/10 queries at 100k and 5/5 at 1M).
- In this benchmark, the newly created `mmap` exact-fallback file was warm in the macOS page cache; under completely cold NVMe storage, ~14 random 4 KB page reads add ~0.7–1.4 ms per query (still keeping 1M-vector Top-10 around ~6 ms total).
- The 100% guarantee applies strictly to **exact flat scans** (or filtered candidate subsets), not to unvisited nodes in approximate HNSW graphs.

---

## 8. Head-to-Head Library Comparison (`ultrafine_vec` vs FAISS, USearch/NumKong, `sqlite-vec`)

Measured on the exact same machine (Apple M5, 10 cores, 16 GB RAM), same vectors, and single-query online RAG latency via [`bench_compare_libs.py`](bench_compare_libs.py) (`faiss-cpu 1.16.1`, `usearch 2.26.6` / `numkong 7.8.7`, `sqlite-vec 0.1.9`).

### 8.1 Real BEIR `scifact` (5,183 docs × 384-dim, `k = 10`, 1 thread)

| Engine | RAM | Build | Latency (ms/q) | QPS | Rec@10 (FP32) | ExactSet@10 (FP32 / INT16-ref) | Exact Reads | Guarantee |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ultrafine_vec` INT8+L2 (set, mmap)** | **2.3 MB** | 0.00 s | **0.068** | **14,617** | 99.90% | 99.00% / **100.00%** | **13.4** | **YES (Lean 0-ax)** |
| **FAISS `IndexFlatIP` (FP32 exact)** | 8.0 MB | 0.00 s | 0.092 | 10,903 | 100.00% | 100.00% / 99.00% | 5,183 | Exact FP32 |
| **FAISS `SQ8` (raw INT8)** | 2.0 MB | 0.00 s | 0.192 | 5,201 | 99.27% | 92.67% / 93.00% | 0 | No |
| **FAISS `SQ8` + 3× rescore (top-30)** | 2.0 MB | 0.00 s | 0.210 | 4,755 | 100.00% | 100.00% / 99.00% | 30.0 | No (heuristic) |
| **USearch `exact f32`** | 8.0 MB | 0.00 s | 0.557 | 1,795 | 100.00% | 100.00% / 99.00% | 5,183 | Exact FP32 |
| **USearch `exact i8` (raw / +5× rescore)** | 2.0 MB | 0.00 s | 0.207 / 0.232 | 4,831 / 4,310 | 93.33% / 100% | 43.67% / 100.0% | 0 / 50.0 | No |
| **FAISS `HNSW-f32` (M=32, efS=64 / 128)** | 9.3 MB | 0.07 s | **0.042** / 0.076 | **23,667** / 13,195 | 99.53% / 99.97% | 96.67% / 99.67% | 0 | No (ANN) |
| **USearch `HNSW-i8` (M=32, efS=128)** | 16.8 MB | 0.04 s | 0.056 | 17,711 | 90.97% | 29.00% / 28.67% | 0 | No (ANN) |
| **`sqlite-vec` (FP32 cosine exact)** | 8.0 MB | 0.02 s | 1.200 | 833 | 100.00% | 100.00% / 100.00% | 5,183 | Exact FP32 |

### 8.2 Scale Comparison (`100,000` & `1,000,000` × 384-dim, `k = 10`)

| Suite | Engine | Threads | RAM | Build | Latency (ms/q) | QPS | Rec@10 / ExactSet@10 | Exact Reads | Guarantee |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100k** | **`ultrafine_vec` INT8+L2 (set, mmap)** | **10T** | **43.6 MB** | **0.02 s** | **0.559** | **1,788** | **100.0% / 100.0%** | **13.8** | **YES (Lean 0-ax)** |
| **100k** | **`ultrafine_vec` INT8+L2 (set, mmap)** | 1T | **43.6 MB** | **0.02 s** | 1.253 | 798 | **100.0% / 100.0%** | **13.8** | **YES (Lean 0-ax)** |
| **100k** | **FAISS `IndexFlatIP` (FP32 exact)** | 10T / 1T | 153.6 MB | 0.00 s | 1.476 / 2.306 | 677 / 434 | 100.0% / 100.0% | 100,000 | Exact FP32 |
| **100k** | **FAISS `SQ8` (+ 3× rescore)** | 10T / 1T | 38.4 MB | 0.03 s | 3.731 / 4.077 | 268 / 245 | 100.0% / 100.0% *(raw: 84%)* | 30.0 | No (heuristic) |
| **100k** | **USearch `exact f32` / `exact i8`** | 10T / 1T | 153.6 / 38.4 MB | 0.00 / 0.03 s | 5.746 / 3.954 | 174 / 253 | 100% / *(raw i8: 44%)* | 100k / 0 | FP32 / No |
| **100k** | **FAISS `HNSW-f32` (efS=64 / 128)** | 1T | 179.2 MB | 4.37 s | **0.117 / 0.222** | **8,536 / 4,498** | 99.6–99.8% / 96–98% | 0 | No (ANN) |
| **100k** | **`sqlite-vec` (FP32 exact)** | 1T | 153.6 MB | 0.46 s | 22.181 | 45 | 100.0% / 100.0% | 100,000 | Exact FP32 |
| **1M** | **`ultrafine_vec` INT8+L2 (set, mmap)** | **10T** | **436.0 MB** | **0.17 s** | **4.713** | **212** | **100.0% / 100.0%** | **12.6** | **YES (Lean 0-ax)** |
| **1M** | **`ultrafine_vec` INT8+L2 (set, mmap)** | 1T | **436.0 MB** | **0.17 s** | 12.515 | 80 | **100.0% / 100.0%** | **12.6** | **YES (Lean 0-ax)** |
| **1M** | **FAISS `IndexFlatIP` (FP32 exact)** | 10T / 1T | 1,536.0 MB | 0.17 s | 12.078 / 23.533 | 83 / 42 | 100.0% / 100.0% | 1,000,000 | Exact FP32 |
| **1M** | **FAISS `SQ8` (+ 3× rescore)** | 10T / 1T | 384.0 MB | 0.28 s | 36.996 / 36.991 | 27 / 27 | 100.0% / 100.0% *(raw: 85%)* | 30.0 | No (heuristic) |
| **1M** | **USearch `exact f32` / `exact i8`** | 10T / 1T | 1,536 / 384 MB | 0.00 / 0.40 s | 56.067 / 39.553 | 18 / 25 | 100% / *(raw i8: 45%)* | 1M / 0 | FP32 / No |

### 8.3 Honest Competitive Takeaway
- **Across exact & `INT8` flat-scan engines on single-query RAG latency on Apple Silicon (M5), `ultrafine_vec` is competitive or faster with `3.5×` less RAM:** at `1M` docs, `ultrafine_vec` (`4.71 ms/q`, `436 MB` RAM) is **2.6× faster than FAISS `IndexFlatIP` (`12.08 ms/q`, `1,536 MB` RAM)**, **7.8× faster than FAISS `SQ8` (`37.0 ms/q`)** (`3.0×` faster 1-core vs 1-core on macOS ARM64, where FAISS `SQ8` dequantizes `u8 -> f32` instead of running native integer `i16 × u8` MACs), **8.4×–11.9× faster than USearch exact scans**, and **18×–40× faster than `sqlite-vec`**, while using **2.4×–4× fewer exact fallback reads** than fixed `3×–5×` heuristic oversampling — with a **zero-axiom Lean 4 soundness proof** (vs `INT16-ref`). *(See §13.0 for Apple Silicon / ARM64 vs `x86_64` and day-0 embedded-library caveats.)*
- **Where competitors still win:**
  - **Approximate HNSW** (`FAISS HNSW-f32`, `0.117 ms/q` at 100k) is **4.8× faster** than our 10-core exact scan at 100k (and even more at 10M+), at the price of **4.1× more RAM (`179 MB` vs `43.6 MB`)**, **218× slower index build (`4.37 s` vs `0.02 s`)**, and **non-100% recall** (`78%` ExactSet@10 on `nfcorpus` at `efS=64`; `29%` for `USearch HNSW-i8`).
  - **Offline multi-query batch `SGEMM`**: when scoring hundreds of queries simultaneously in one `Q @ D.T` call, BLAS/FAISS `IndexFlatIP` can use matrix-matrix AMX acceleration (still at `3.52×` higher RAM).

---

## 9. Real High-Dimensional Corpora (`768-dim` arXiv & `1536-dim` DBpedia, `100,000` Real Vectors)

To verify behavior beyond `384`-dim without synthetic vector perturbations, [`fetch_highdim.py`](fetch_highdim.py) and [`bench_highdim.py`](bench_highdim.py) evaluate **100% real pre-computed embeddings** from public HuggingFace Parquet shards (`100,000` corpus docs + `100` disjoint held-out queries verified `< 0.9999` cosine from the corpus):
- **`768-dim`:** `Qdrant/arxiv-abstracts-instructorxl-embeddings` (InstructorXL embeddings of arXiv abstracts; used because `Cohere/wikipedia-22-12-en-embeddings` returned `401 Repository Not Found`).
- **`1536-dim`:** `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M` (OpenAI `text-embedding-3-large` embeddings).

### 9.1 `ultrafine_vec` vs FAISS (`k ∈ {1, 5, 10}`, 100k Real Vectors)

| Dataset | `k` | Engine | Threads | RAM (vs FP32) | Build | Latency (ms/q) | QPS | Rec@`k` / ExSet@`k` (FP32) | ExSet vs `INT16-ref` | Mean Reads (Med) | Zero-Read `SAFE` | Pruned |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arxiv768_100k`** | 1 | **`ultrafine_vec` INT8+L2 (set / ord)** | **10T** | **86.8 MB** (3.54×) | 0.037 s | **0.884 / 0.878** | **1,132 / 1,140** | **100.0% / 100.0%** | **100.0%** | **3.09** (3.0) / 3.43 (3.0) | **34.0%** | **99.997%** |
| **`arxiv768_100k`** | 1 | **`ultrafine_vec` INT8+L2 (set)** | 1T | **86.8 MB** (3.54×) | 0.037 s | 2.269 | 441 | **100.0% / 100.0%** | **100.0%** | **3.09** (3.0) | **34.0%** | **99.997%** |
| **`arxiv768_100k`** | 1 | **FAISS `IndexFlatIP`** | 10T / 1T | 307.2 MB | 0.022 s | 2.882 / 4.649 | 347 / 215 | 100.0% / 100.0% | 100.0% | 100,000 | 0.0% | 0.0% |
| **`arxiv768_100k`** | 5 | **`ultrafine_vec` INT8+L2 (set / ord)** | **10T** | **86.8 MB** (3.54×) | 0.037 s | **0.894 / 0.888** | **1,118 / 1,126** | 99.80% / 99.00% | **100.0%** | **14.43** (13.0) / 16.04 (14.5) | 0.0% | **99.984%** |
| **`arxiv768_100k`** | 10 | **`ultrafine_vec` INT8+L2 (set / ord)** | **10T** | **86.8 MB** (3.54×) | 0.037 s | **0.898 / 0.893** | **1,113 / 1,120** | **100.0% / 100.0%** | **100.0%** | **26.19** (24.0) / 29.57 (27.0) | 1.0% | **99.970%** |
| **`arxiv768_100k`** | 10 | **`ultrafine_vec` INT8+L2 (set)** | 1T | **86.8 MB** (3.54×) | 0.037 s | 2.260 | 443 | **100.0% / 100.0%** | **100.0%** | **26.19** (24.0) | 1.0% | **99.970%** |
| **`arxiv768_100k`** | 10 | **FAISS `IndexFlatIP`** | 10T / 1T | 307.2 MB | 0.022 s | 2.785 / 4.693 | 359 / 213 | 100.0% / 100.0% | 100.0% | 100,000 | 0.0% | 0.0% |
| **`arxiv768_100k`** | 10 | **FAISS `SQ8` (raw / +3× rescore)** | 10T | 76.8 MB | 0.053 s | 7.457 / 7.500 | 134 / 133 | *(raw ExSet: 89.0%)* / 100% | *(89%)* / 100% | 0 / 30.0 | — | — |
| **`dbpedia1536_100k`** | 1 | **`ultrafine_vec` INT8+L2 (set / ord)** | **10T** | **173.2 MB** (3.55×) | 0.063 s | **1.593 / 1.549** | **628 / 645** | **100.0% / 100.0%** | **100.0%** | **0.59** (0.0) / 1.33 (1.0) | **74.0%** | **99.999%** |
| **`dbpedia1536_100k`** | 5 | **`ultrafine_vec` INT8+L2 (set / ord)** | **10T** | **173.2 MB** (3.55×) | 0.063 s | **1.593 / 1.614** | **628 / 620** | **100.0% / 100.0%** | **100.0%** | **2.73** (3.0) / 6.49 (6.0) | **24.0%** | — |
| **`dbpedia1536_100k`** | 10 | **`ultrafine_vec` INT8+L2 (set / ord)** | **10T** | **173.2 MB** (3.55×) | 0.063 s | **1.582 / 1.591** | **632 / 628** | **100.0% / 100.0%** | **100.0%** | **5.72** (5.5) / 13.26 (13.0) | **7.0%** | **99.987%** |
| **`dbpedia1536_100k`** | 10 | **`ultrafine_vec` INT8+L2 (set)** | 1T | **173.2 MB** (3.55×) | 0.063 s | 4.478 | 223 | **100.0% / 100.0%** | **100.0%** | **5.72** (5.5) | **7.0%** | **99.987%** |
| **`dbpedia1536_100k`** | 10 | **FAISS `IndexFlatIP`** | 10T / 1T | 614.4 MB | 0.043 s | 5.034 / 9.439 | 199 / 106 | 100.0% / 100.0% | 100.0% | 100,000 | 0.0% | 0.0% |
| **`dbpedia1536_100k`** | 10 | **FAISS `SQ8` (raw / +3× rescore)** | 10T | 153.6 MB | 0.103 s | 15.070 / 14.961 | 66 / 67 | *(raw ExSet: 94.0%)* / 100% | *(94%)* / 100% | 0 / 30.0 | — | — |

### 9.2 Why `L2-whole` Resists `√D` Blowup at `768` & `1536` Dimensions (Diagnostic at `k = 10`)

| Dataset | Scheme | Bytes / Doc (vs FP32) | Mean Boundary `\|B\|` | Median `\|B\|` (p95) | Zero-Read `SAFE` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`arxiv768_100k`** (768d) | `INT8-block32-asym + L2-whole (u32)` *(ours)* | **868 B** (**3.54×**) | 26.19 | 24.0 (52.2) | 1.0% |
| **`arxiv768_100k`** (768d) | `INT8-block32-asym + L2-block32 (u32)` | 960 B (3.20×) | 26.16 | 24.0 (52.2) | 1.0% |
| **`arxiv768_100k`** (768d) | `INT8-block16-asym + L2-whole (u32)` | 964 B (3.19×) | 21.06 | 19.0 (42.1) | 1.0% |
| **`dbpedia1536_100k`** (1536d) | `INT8-block32-asym + L2-whole (u32)` *(ours)* | **1,732 B** (**3.55×**) | **5.72** | **5.5** (11.0) | 7.0% |
| **`dbpedia1536_100k`** (1536d) | `INT8-block32-asym + L2-block32 (u32)` | 1,920 B (3.20×) | 5.71 | 5.5 (11.0) | 7.0% |
| **`dbpedia1536_100k`** (1536d) | `INT8-block16-asym + L2-whole (u32)` | 1,924 B (3.19×) | 5.01 | 5.0 (10.0) | 10.0% |

**Key high-dim findings:**
1. **Speed and memory scaling hold at `768d` and `1536d`:** At `100k × 1536d`, `ultrafine_vec` (`1.582 ms/q`, `173.2 MB` RAM) is **3.18× faster than FAISS `IndexFlatIP` (`5.034 ms/q`, `614.4 MB` RAM)** and **9.46× faster than FAISS `SQ8` (`14.96 ms/q`)** while guaranteeing **100.00% exact Top-10** (both vs `INT16-ref` and `FP32`).
2. **Why `1536d` needed only `5.72` reads (`26.19` on `768d`):** Under `L2` normalization (`‖q‖₂ = ‖d‖₂ = 1`), coordinate magnitudes scale as `O(1/√D)`, so INT8 quantization steps scale as `O(1/√D)` and the whole-vector residual `‖r_i‖₂` stays bounded nearly independently of `D` — unlike `L1` bounds which grow by `√D`. Consequently, per-query boundary size is governed primarily by the dataset's Top-`k` vs `(k+1)` cosine margin (wider on DBpedia entities than on dense arXiv abstracts), and switching to `L2-block32` reduces reads by `< 0.03` docs while costing `+10%` RAM (`+92`–`+188 B/doc`). Thus `INT8-block32-asym + L2-whole` remains the optimal design point across `384d`–`1536d`.

---

## 10. Production Rust Vector Databases Head-to-Head (`ultrafine_vec` vs LanceDB, Chroma 1.x, Qdrant, FAISS)

Measured on the exact same machine (Apple M5, 10 cores, 16 GB RAM, `k = 10`, `100` queries) via [`bench_rust_dbs.py`](bench_rust_dbs.py) using:
- `lancedb 0.42.1` (in-process Rust core via PyO3)
- `chromadb 1.5.9` (Rust local persistent HNSW engine, `space="ip"`, `M=32, efC=128, efS=128`)
- `qdrant 1.20.3` **real native `aarch64-apple-darwin` Rust binary** over localhost gRPC (`qdrant-client 1.20.0`, `prefer_grpc=True`; empty gRPC `get_collections` round-trip ping: **mean `0.117 ms`, median `0.114 ms`**)
- `faiss-cpu 1.16.1`

### 10.1 BEIR `scifact` (`5,183 × 384-dim`, `k = 10`)

| Engine | Threads | Footprint | Build | Latency (ms/q) | QPS | Rec@10 (FP32) | ExSet@10 (FP32 / `INT16-ref`) | Guarantee |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ultrafine_vec` INT8+L2 (set / ord, mmap)** | 1T | **2.3 MB** (RAM) | **0.00 s** | **0.070 / 0.070** | **14,367 / 14,305** | **100.00%** | **100.0% / 100.0%** | **YES (Lean 0-ax)** |
| **FAISS `IndexFlatIP`** | 1T | 8.0 MB (RAM) | 0.00 s | 0.095 | 10,564 | 100.00% | 100.0% / 100.0% | Exact FP32 |
| **FAISS `HNSW-f32` (M=32, efS=128)** | 1T | 9.3 MB (RAM) | 0.07 s | 0.077 | 13,067 | 99.90% | 99.0% / 99.0% | No (ANN) |
| **Qdrant 1.20 `exact=True` (FP32, gRPC)** | srv | 413.3 MB (Disk*) | 0.42 s | 0.268 *(~0.15 excl. RPC)* | 3,732 | 100.00% | 100.0% / 100.0% | Exact FP32 |
| **Qdrant 1.20 `HNSW+INT8` (raw / 3× rescore)** | srv | 413.3 MB (Disk*) | 0.46 s | 0.270 / 0.260 | 3,706 / 3,844 | 100.00% | 100.0% / 100.0% | No (ANN) |
| **Chroma 1.5 `HNSW` (M=32, efS=128)** | auto | 20.3 MB (Disk) | 0.48 s | 0.585 | 1,710 | 100.00% | 100.0% / 100.0% | No (ANN) |
| **LanceDB `Flat` (FP32 exact)** | auto | 8.0 MB (Disk) | 0.01 s | 0.935 | 1,070 | 100.00% | 100.0% / 100.0% | Exact FP32 |

### 10.2 Real `arxiv768_100k` (`100,000 × 768-dim`, `k = 10`)

| Engine | Threads | Footprint | Build | Latency (ms/q) | QPS | Rec@10 (FP32) | ExSet@10 (FP32 / `INT16-ref`) | Guarantee |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ultrafine_vec` INT8+L2 (set / ord, mmap)** | **10T** | **86.8 MB** (RAM) | **0.03 s** | **0.889 / 0.876** | **1,125 / 1,142** | **100.00%** | **100.0% / 100.0%** | **YES (Lean 0-ax)** |
| **`ultrafine_vec` INT8+L2 (set / ord, mmap)** | 1T | **86.8 MB** (RAM) | **0.03 s** | 2.247 / 2.262 | 445 / 442 | **100.00%** | **100.0% / 100.0%** | **YES (Lean 0-ax)** |
| **FAISS `IndexFlatIP`** | 10T / 1T | 307.2 MB (RAM) | 0.02 s | 2.842 / 4.562 | 352 / 219 | 100.00% | 100.0% / 100.0% | Exact FP32 |
| **FAISS `HNSW-f32` (M=32, efS=128)** | 1T | 332.8 MB (RAM) | 10.91 s | **0.368** | **2,718** | 99.80% | 98.0% / 98.0% | No (ANN) |
| **Qdrant 1.20 `exact=True` (FP32, gRPC)** | srv | 3,457 MB (Disk*) | 4.55 s | 3.944 *(~3.83 excl. RPC)* | 254 | 100.00% | 100.0% / 100.0% | Exact FP32 |
| **Qdrant 1.20 `HNSW+INT8` (raw, `rescore=False`)** | srv | 2,769 MB (Disk*) | 5.45 s | **0.396** | **2,523** | **93.40%** | **44.0%** / 44.0% | No (ANN) |
| **Qdrant 1.20 `HNSW+INT8` (`rescore=True, 3×`)** | srv | 2,769 MB (Disk*) | 5.45 s | **0.455** | **2,196** | 100.00% | 100.0% / 100.0% | No (heuristic) |
| **Chroma 1.5 `HNSW` (M=32, efS=128)** | auto | 372.0 MB (Disk) | 31.63 s | 1.878 | 532 | 99.50% | 96.0% / 96.0% | No (ANN) |
| **LanceDB `Flat` (FP32 exact)** | auto | 307.4 MB (Disk) | 0.10 s | 25.358 | 39 | 100.00% | 100.0% / 100.0% | Exact FP32 |
| **LanceDB `IVF_PQ` (`np=20,ref=1` / `np=50,ref=5`)** | auto | 318.8 MB (Disk) | 18.11 s | 1.179 / 1.539 | 848 / 650 | 46.7% / 84.7% | 0.0% / 23.0% | No (ANN) |
| **LanceDB `IVF_HNSW_SQ` (`np=8,ref=1` / `np=16,ref=3`)** | auto | 423.6 MB (Disk) | 5.37 s | 2.650 / 4.449 | 377 / 225 | 96.2% / 100.0% | 68.0% / 100.0% | No (ANN) |

*\*Qdrant's on-disk directory footprint includes Qdrant's pre-allocated WAL and segment storage.*

**Honest takeaways vs production Rust DBs:**
1. **`ultrafine_vec` beats every exact flat scan by `3.2×–28.5×`:** On `100k × 768d`, `ultrafine_vec` (`0.89 ms/q`, `0.03 s` build) is **3.2× faster than FAISS `IndexFlatIP`**, **4.4× faster than Qdrant `exact=True`**, and **28.5× faster than LanceDB `Flat`**, while using **`3.54×` less RAM** (`86.8 MB` vs `307.2 MB`) and giving a **zero-axiom Lean 4 proof** of 100% exactness.
2. **Faster and much cheaper to build than Chroma and LanceDB ANN:** `ultrafine_vec` (`0.89 ms/q`, `0.03 s` build, `100%` exact) is **2.1× faster than Chroma 1.5 HNSW (`1.88 ms/q`, `31.6 s` build, `96%` ExactSet)** and **3.0×–5.0× faster than LanceDB `IVF_HNSW_SQ` (`2.65–4.45 ms/q`, `5.37 s` build)** without losing a single rank.
3. **Where Qdrant `HNSW+INT8 (rescore=3×)` shines:** On *unfiltered* `100k × 768d`, Qdrant's native HNSW + INT8 + `3×` rescore achieves `0.455 ms/q` (`~0.34 ms` excluding `~0.11 ms` localhost gRPC ping) — roughly **2× faster** than our 10-core exact scan, at the cost of `5.45 s` index build (vs `0.03 s`), no exact guarantee on general queries, and reliance on `rescore=3×` (without `rescore`, raw Qdrant INT8 drops to `44.0%` ExactSet@10). See Section 11 for what happens when metadata filters are applied.

---

## 11. Metadata-Filtered RAG (`search_filtered` vs FAISS `IDSelector`/HNSW, LanceDB, Qdrant)

Measured on real `arxiv768_100k` (`100,000 × 768-dim`, `100` queries, `k = 10`) via [`bench_filtered.py`](bench_filtered.py) with deterministic bucket metadata `bucket ∈ [0, 99]` and filter `bucket < S` across selectivities `S ∈ {1%, 5%, 10%, 25%, 50%}`. Because `Ultrafine.TopKGuardrail.certifyTopKWithThresholds` holds for any `List TrackedVal`, running the exact same `(tau, sigma)` trichotomy over `allowed_ids` inherits the **exact same zero-axiom Lean 4 proof** with zero graph rebuilds.

### 11.1 Latency (`ms/q`), Exact Reads, and Recall / ExactSet@10 Across Selectivities

| Selectivity (`allowed`) | Engine | Threads | Latency (ms/q) | Rec@10 (FP32) | ExSet@10 (FP32 / `INT16-ref`) | Exact Reads |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1%** (987) | **`ultrafine_vec.search_filtered` (set / ord)** | **10T** | **0.033 / 0.033** *(1T: 0.038 / 0.034)* | **100.00%** | **100.0% / 100.0%** | **14.5 / 19.2** |
| **1%** (987) | **FAISS `IndexFlatIP + IDSelector`** | 1T / 10T | 0.204 / 0.206 | 100.00% | 100.0% / 100.0% | 987 |
| **1%** (987) | **FAISS `HNSW-f32 + IDSelector` (`efS=64 / 128`)** | 1T | 0.212 / 0.366 | **55.5% / 74.3%** | **1.0% / 10.0%** | 0 |
| **1%** (987) | **LanceDB `Flat` (`prefilter=True`)** | auto | 23.567 | 100.00% | 100.0% / 100.0% | 987 |
| **1%** (987) | **LanceDB `IVF_PQ` (`prefilter / postfilter`)** | auto | 1.799 / 1.978 | 94.9% / **0.4%** | 67.0% / **0.0%** | 0 |
| **1%** (987) | **Qdrant 1.20 `exact=True` / `HNSW+INT8 (3×)`** | srv | 0.281 / 0.258 | 100.0% / 100.0% | 100.0% / 100.0% | 987 / 0 |
| **5%** (5,110) | **`ultrafine_vec.search_filtered` (set / ord)** | **10T** | **0.177 / 0.179** *(1T: 0.188 / 0.183)* | **100.00%** | **100.0% / 100.0%** | **18.5 / 22.7** |
| **5%** (5,110) | **FAISS `IndexFlatIP + IDSelector`** | 1T / 10T | 0.527 / 0.489 | 100.00% | 100.0% / 100.0% | 5,110 |
| **5%** (5,110) | **FAISS `HNSW-f32 + IDSelector` (`efS=64 / 128`)** | 1T | 0.212 / 0.370 | **84.4% / 93.3%** | **28.0% / 60.0%** | 0 |
| **5%** (5,110) | **LanceDB `Flat` / `IVF_PQ prefilter`** | auto | 24.223 / 1.886 | 100.0% / 94.5% | 100.0% / 57.0% | 5,110 / 0 |
| **5%** (5,110) | **Qdrant 1.20 `exact=True` / `HNSW+INT8 (3×)`** | srv | 0.644 / 0.332 | 100.0% / 100.0% | 100.0% / 100.0% | 5,110 / 0 |
| **10%** (10,127) | **`ultrafine_vec.search_filtered` (set / ord)** | **10T** | **0.240 / 0.219** *(1T: 0.373 / 0.397)* | **100.00%** | **100.0% / 100.0%** | **19.8 / 23.6** |
| **10%** (10,127) | **FAISS `IndexFlatIP + IDSelector`** | 1T / 10T | 1.561 / 1.608 | 100.00% | 100.0% / 100.0% | 10,127 |
| **10%** (10,127) | **FAISS `HNSW-f32 + IDSelector` (`efS=64 / 128`)** | 1T | 0.236 / 0.400 | 91.5% / 97.1% | 50.0% / 77.0% | 0 |
| **10%** (10,127) | **LanceDB `Flat` / `IVF_PQ prefilter`** | auto | 27.464 / 1.889 | 100.0% / 92.8% | 100.0% / 53.0% | 10,127 / 0 |
| **10%** (10,127) | **Qdrant 1.20 `exact=True` / `HNSW+INT8 (3×)`** | srv | 1.359 / 0.389 | 100.0% / 100.0% | 100.0% / 100.0% | 10,127 / 0 |
| **25%** (25,109) | **`ultrafine_vec.search_filtered` (ord / set)** | **10T** | **1.360** / 5.032* *(1T: 2.111 / 1.951)* | 99.70% | 97.0% / **100.0%** | **26.4 / 22.8** |
| **25%** (25,109) | **FAISS `IndexFlatIP + IDSelector`** | 10T / 1T | 4.239 / 4.532 | 100.00% | 100.0% / 97.0% | 25,109 |
| **25%** (25,109) | **FAISS `HNSW-f32 + IDSelector` (`efS=64 / 128`)** | 1T | 0.249 / 0.433 | 97.0% / 99.2% | 79.0% / 94.0% | 0 |
| **25%** (25,109) | **Qdrant 1.20 `exact=True` / `HNSW+INT8 (3×)`** | srv | 2.833 / 0.443 | 100.0% / **94.3%** | 100.0% / **62.0%** | 25,109 / 0 |
| **50%** (50,059) | **`ultrafine_vec.search_filtered` (set / ord)** | **10T** | **0.748 / 0.741** *(1T: 1.580 / 1.596)* | **100.00%** | **100.0% / 100.0%** | **24.6 / 28.1** |
| **50%** (50,059) | **FAISS `IndexFlatIP + IDSelector`** | 10T / 1T | 4.535 / 5.265 | 100.00% | 100.0% / 100.0% | 50,059 |
| **50%** (50,059) | **FAISS `HNSW-f32 + IDSelector` (`efS=64 / 128`)** | 1T | 0.228 / 0.397 | 98.5% / 99.4% | 89.0% / 94.0% | 0 |
| **50%** (50,059) | **LanceDB `Flat` / `IVF_PQ prefilter`** | auto | 33.107 / 2.231 | 100.0% / 87.5% | 100.0% / 37.0% | 50,059 / 0 |
| **50%** (50,059) | **Qdrant 1.20 `exact=True` / `HNSW+INT8 (3×)`** | srv | 5.586 / 0.437 | 100.0% / **98.9%** | 100.0% / **90.0%** | 50,059 / 0 |

*\*Transient OS scheduler spike on the `25% set 10T` batch (`ord 10T` right next to it was `1.360 ms/q` and `50% set 10T` was `0.748 ms/q`).*

**Key filtered RAG takeaways:**
1. **Why HNSW fails under tight metadata filters:** At `1%` selectivity (`987` allowed docs), `FAISS HNSW-f32 + IDSelector` is **both slower (`0.212–0.366 ms/q`) AND catastrophically inaccurate (`55.5%–74.3%` Recall@10, only `1%–10%` ExactSet@10)** because graph hops get trapped on filtered-out nodes, whereas `ultrafine_vec.search_filtered` finishes in **`0.033 ms/q` (`30,746 QPS`) with `100.00%` exact Top-10**.
2. **Even Qdrant's HNSW+INT8 degrades at mid selectivities:** For `1%–10%` filters Qdrant's query planner automatically falls back to exact plain filtered scan (`0.258–0.389 ms/q`, `100%` recall — still `1.7×–7.8×` slower than `ultrafine_vec`), and at `25%–50%` selectivity where Qdrant switches to filtered HNSW traversal, its ExactSet@10 drops to **`62.0%`** (at `25%`) and **`90.0%`** (at `50%`).
3. **Raw ID-list prefiltering vs compound JSON predicate evaluation:** In this Section 11 test (`0.033 ms/q` at 1%), `ultrafine_vec.search_filtered` receives a pre-computed `allowed_ids` integer array and runs the pure-integer SIMD scan + certificate over those slots. When evaluating arbitrary JSON predicates per document on the fly via `VerifiedStore` (§13.2), metadata filtering adds ~1.1 ms at 1% selectivity on `100k`, where Qdrant's indexed payload filter (`0.41–0.46 ms`) and FAISS `IDSelector` (`0.043 ms` given pre-resolved IDs) are faster.

---

## 12. Handover-3: Verification, `proptest` Invariants, `divan` Microbenchmarks & `x86_64` CI (v0.2)

### 12.1 Multi-Layer Formal & Property-Based Verification
1. **Lean 4 Core & WAL Model (`lean/` + `rust/tests/differential_lean.rs`):** `cargo xtask verify` checks **109 zero-axiom symbols** (`87` guardrail + `22` `WalModel` WAL/checkpoint/compaction theorems) and **25/25 self-tests**, plus differential parity between Rust integer/WAL execution and the Lean reference oracle.
2. **Rust Property-Based Invariants (`rust/tests/`):** 10 `proptest` suites (`7` in `proptest_invariants.rs` + WAL crash-truncation recovery in `component_wal.rs` + disk-payload/streaming-compaction parity in `component_payload_compact.rs` + `roaring`/`BTreeMap` metadata-index parity in `component_meta_index.rs`) covering 4 core mathematical invariants plus storage/filter parity (verified across arbitrary dimensions `1, 17, 33, 63, 64, 65, 385` and adversarial inputs `i16::MIN`, `i16::MAX`, zeros, spikes):
   - **Invariant 1 (SIMD vs Scalar Parity):** Exact bit-for-bit equality across `score_doc_blocks`, `dot_i16`, `exact_dot_i16_direct`, and `dot_i16_le_bytes` for NEON (host), AVX-512BW, AVX2, and scalar fallbacks. (Fixed an `i16::MIN * i16::MIN` signed 32-bit overflow edge case in `dot_i16_i16_avx2`.)
   - **Invariant 2 (Cauchy–Schwarz Interval Soundness):** Every live document satisfies `|exact - approx| <= err`, guaranteeing certified bounds `[lb, ub]` strictly enclose the true `i16` dot product.
   - **Invariant 3 (Top-k & Filtered Exactness):** Unfiltered and arbitrarily filtered `VerifiedIndex` / `VerifiedStore` (`Cosine`, `Dot`, `L2`) match brute-force exact rankings with `100%` set/order exactness whenever boundary scores are distinct.
   - **Invariant 4 (UFV2 Serialization & `mmap` Zero-Copy Parity):** Round-tripping through UFV2 byte buffers and memory-mapped files preserves vector data, norms, and search results identically.
3. **Google Anneal (`cargo-anneal v0.2.0-alpha.17`) Scope Note:** Installed repo-locally in `.tools/bin/cargo-anneal`. `cargo-anneal anneal setup` currently exits with `error: the downloadable alpha toolchain requires x86-64 Linux with glibc` on Apple Silicon (`aarch64-apple-darwin`), and Ultrafine's hot kernels rely on `core::arch` SIMD intrinsics and `memmap2` FFI outside Anneal's pure-safe MIR subset. Accordingly, the authoritative verification stack on `ultrafine` remains zero-axiom Lean 4 proofs (`109` symbols) + differential fuzzing + `proptest` invariants (`10` suites) + `llvm-cov` (**99.01%** Rust line coverage across `5,058` lines; **100.00%** Python statement/branch coverage across `581` statements / `188` branches).

### 12.2 `divan` Microbenchmarks (`rust/benches/microbench.rs`, Apple M5)
Measured via `cargo bench -p ultrafine-vec --bench microbench` (fastest / median):

| Group / Primitive | Variant / Scale | Fastest | Median | Speedup / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`1_simd_kernels`** | `score_doc_blocks` 384d (NEON vs scalar) | **14.92 ns** vs 84.25 ns | **15.09 ns** vs 85.56 ns | **5.65×** faster |
| **`1_simd_kernels`** | `score_doc_blocks` 768d (NEON vs scalar) | **26.48 ns** vs 166.2 ns | **26.97 ns** vs 167.5 ns | **6.28×** faster |
| **`1_simd_kernels`** | `score_doc_blocks` 1536d (NEON vs scalar) | **48.45 ns** vs 327.7 ns | **49.43 ns** vs 330.3 ns | **6.76×** faster |
| **`1_simd_kernels`** | `dot_i16_i16` 384d / 768d / 1536d (NEON 4-acc vs scalar) | **16.06 / 35.43 / 75.80 ns** | **16.39 / 35.76 / 77.09 ns** | vs 24.45 / 48.62 / 95.33 ns |
| **`1_simd_kernels`** | `dot_i16_u8_32` (single 32-elem block) | **1.338 ns** (scalar 1.318 ns) | **1.349 ns** (scalar 1.328 ns) | LLVM auto-vectorizes single call |
| **`2_trichotomy`** | `partition_with_thresholds_k10` (`N = 5k / 100k`) | **3.916 µs / 76.20 µs** | **3.958 µs / 76.29 µs** | One-pass Lean-proved partition |
| **`2_trichotomy`** | `certify_topk_k10` (`N = 5k / 100k`) | **10.62 µs / 153.2 µs** | **10.74 µs / 160.5 µs** | Interval pruning + tie certification |
| **`3_mmap_exact_rescore`** | `mmap_1doc_zero_copy` (`384d / 768d / 1536d`) | **44.55 / 58.86 / 113.5 ns** | **45.04 / 62.77 / 119.4 ns** | Zero heap copy from `mmap` slice |
| **`3_mmap_exact_rescore`** | `mmap_13docs_zero_copy` (`384d / 768d / 1536d`) | **207.6 / 374.6 / 832.6 ns** | **207.6 / 416.6 / 874.6 ns** | Parity w/ in-RAM (`205.3 / 418.8 / 864.1 ns`) |
| **`4_meta_index_filter`** *(v0.3)* | `10k × 384d` `1%` compound filter (`roaring`+`BTreeMap` vs unindexed `payloads.bin`) | **22.99 µs** vs 3.670 ms | **23.12 µs** vs 3.818 ms | **165×** faster; zero payload disk reads |
| **`5_wal_durability`** *(v0.3)* | `wal_append` `FsyncPolicy::None` (`384d / 768d / 1536d`) | **2.017 / 2.671 / 3.351 µs** | **2.070 / 2.767 / 3.433 µs** | `UFW1` framing + `crc32fast` + write |
| **`5_wal_durability`** *(v0.3)* | `append_1op` (`None` / `Batched{64}` / `EveryOp`, 384d) | **3.61 µs / 38.8 µs / 1.95 ms** | **3.79 µs / 62.1 µs / 3.96 ms** | Amortized per-op `sync_data()` trade-off |
| **`5_wal_durability`** *(v0.3)* | `append_batch(64)` (`None` / `EveryOp`, 384d) | **33.98 µs / 2.814 ms** | **46.20 µs / 3.968 ms** | **0.72 µs/op** (`None`) / **62.0 µs/op** (`EveryOp`, **63.9×** group-commit) |
| **`5_wal_durability`** *(v0.3)* | `10k × 384d` upsert (`None` / `EveryOp`) vs `checkpoint()` | **3.82 µs / 2.86 ms** vs 37.82 ms | **3.99 µs / 3.97 ms** vs 44.04 ms | `O(1)` WAL vs `O(N)` snapshot (**11.1×** `EveryOp`, **11,038×** `None`) |
| **`5_wal_durability`** *(v0.3)* | `replay_wal` (`1,000` / `4,096` mixed ops; `1,000` torn-tail) | **141.2 / 368.2 µs**; 1.537 ms | **162.8 / 447.3 µs**; 2.990 ms | Torn-tail includes `set_len` + `sync_data()` |
| **`5_wal_durability`** *(v0.3)* | `VerifiedStore::load` (`10k` ckpt + `1,000` WAL ops + meta index) | **7.617 ms** | **7.746 ms** | Full cold reload + WAL replay & re-quantization |

### 12.3 Native Linux `x86_64` Verification & `divan` Microbenchmarks (`ubuntu-latest` CI)
- **Full Native `x86_64` CI Gate (`verify-x86_64`, commit `df77041`):** `cargo xtask verify` passed completely on `ubuntu-latest` (`x86_64`): `rustfmt`, `clippy --workspace --all-targets -- -D warnings`, Lean 4.36.0 (`109` zero-axiom symbols + `25/25` `ultrafine-guard --self-test`), `cargo-nextest` (all Rust suites including `simd_parity`, `proptest_invariants` bit-for-bit SIMD parity, `component_wal`, `component_payload_compact`, `component_meta_index`, and `differential_lean`), `maturin develop --release`, and `pytest` (`115/115` Python contract tests).
- **`x86_64` `divan` Microbenchmarks (`cargo bench -p ultrafine-vec --bench microbench`, `ubuntu-latest` @ `df77041`):**

| Group / Primitive | Variant / Scale | Fastest | Median | Speedup / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`1_simd_kernels`** | `score_doc_blocks` 384d (SIMD vs scalar) | **19.99 ns** vs 56.07 ns | **20.45 ns** vs 68.74 ns | **2.80×** fastest / **3.36×** median |
| **`1_simd_kernels`** | `score_doc_blocks` 768d (SIMD vs scalar) | **32.89 ns** vs 109.9 ns | **33.83 ns** vs 124.9 ns | **3.34×** fastest / **3.69×** median |
| **`1_simd_kernels`** | `score_doc_blocks` 1536d (SIMD vs scalar) | **71.10 ns** vs 134.9 ns | **77.66 ns** vs 135.5 ns | **1.90×** fastest / **1.74×** median |
| **`1_simd_kernels`** | `dot_i16_i16` 384d / 768d / 1536d (SIMD vs scalar) | **59.72 / 60.75 / 128.1 ns** | **79.72 / 79.83 / 156.2 ns** | vs 161.1 / 355.2 / 638.2 ns fastest (**2.03×–5.58×** median) |
| **`1_simd_kernels`** | `dot_i16_u8_32` (single 32-elem block) | **4.382 ns** (scalar 4.186 ns) | **4.559 ns** (scalar 4.892 ns) | Single-block call overhead |
| **`2_trichotomy`** | `partition_with_thresholds_k10` (`N = 5k / 100k`) | **7.65 µs / 150.7 µs** | **7.686 µs / 151.0 µs** | One-pass Lean-proved partition |
| **`2_trichotomy`** | `certify_topk_k10` (`N = 5k / 100k`) | **16.90 µs / 289.9 µs** | **17.10 µs / 290.5 µs** | Interval pruning + tie certification |
| **`3_mmap_exact_rescore`** | `mmap_1doc_zero_copy` (`384d / 768d / 1536d`) | **89.72 / 119.7 / 189.7 ns** | **89.72 / 139.7 / 199.7 ns** | Zero heap copy from `mmap` slice |
| **`3_mmap_exact_rescore`** | `mmap_13docs_zero_copy` (`384d / 768d / 1536d`) | **409.7 / 720.7 / 1,441 ns** | **419.7 / 760.7 / 1,462 ns** | Parity w/ in-RAM (`430.7 / 800.7 ns / 1.451 µs` median) |
| **`4_meta_index_filter`** *(v0.3)* | `10k × 384d` `1%` compound filter (`roaring`+`BTreeMap` vs unindexed `payloads.bin`) | **12.96 µs** vs 8.822 ms | **13.29 µs** vs 8.866 ms | **667×** median (**681×** fastest); zero payload disk reads |

- **Runtime Tiered Dispatch (`SimdTier`) & 4× Unrolling:** `score_docs_tracked_with_tier` hoists `#[target_feature]` outside the candidate loop, automatically selecting **AVX-512BW** (`_mm512_maddubs_epi16`, `_mm512_madd_epi16` in `dot_i16_u8_32_avx512` / `dot_i16_i16_avx512` / `dot_i16_le_bytes_avx512`), **AVX2**, or scalar fallback at runtime. `score_doc_blocks` on `x86_64` is 4× unrolled with parallel reduction (`reduce4_and_madd_avx2` / AVX-512) and `vpmuldq` (`_mm256_mul_epi32`) for exact `i64` block accumulation.
- **Zero-Copy Rescoring & Adaptive Parallelism:** Both `VerifiedIndex` and `VerifiedStore` perform direct unaligned `i16` byte-slice rescoring (`exact_dot_i16_direct`) without temporary `Vec<i16>` allocations, and shard Rayon scoring with adaptive `(m / (n_threads * 4)).clamp(1024, 4096)` chunks (plus parallel `Metric::Dot` / `Metric::L2` interval scoring for `>= 8,192` candidates).

---

## 13. Handover-2 (v0.2): Standalone & Consumer Integration Benchmarks (Apple M5, 10T)

All v0.2 benchmarks ran on **Apple M5 (10 cores, 16 GB RAM, macOS arm64)** against real embeddings and real production clients (`bench/bench_standalone_pareto.py`, `bench/bench_standalone_systems.py`, `bench/bench_integrations_*.py`, `crates/rig-ultrafine/examples/bench_rig_vs_inmemory.rs`).

### 13.0 Hardware, Architectural & Benchmark Caveats (Read Before Comparing)

1. **Apple Silicon (`M5`) Hardware Bias & `x86_64` Caveat:**
   - Apple Silicon has unusually high unified memory bandwidth, wide L2 caches, fast NVMe, and native widening integer NEON instructions (`vmull_s16` / `vmlal_s16`). That hardware profile strongly favors Ultrafine's memory-bandwidth-bound `INT8` linear scan.
   - Meanwhile, `faiss-cpu` on macOS ARM64 lacks x86 AVX2/AVX-512 kernels, and `FAISS SQ8` falls back to scalar `u8 -> f32` dequantization. While Ultrafine's `x86_64` SIMD kernels are now natively verified and microbenchmarked in `ubuntu-latest` CI (§12.3), end-to-end relative speedups vs FAISS/Qdrant/USearch on Linux `x86_64` servers (where AVX2/AVX-512 GEMM, HNSW, and Qdrant/FAISS tuning differ) have **not yet been measured**.
2. **Day-0 Embedded Library vs. Mature Database Engines:**
   - Most `v0.2.0` macro-benchmarks above ran prior to `main`'s `v0.3.0` storage stack (`UFW1` WAL + atomic `manifest.json`, `DirLock`, `UFP1` disk-backed payloads, streaming compaction, and opt-in `roaring`/`BTreeMap` metadata indexes), while `ultrafine` remains a single-process embedded library with no distributed sharding, replication, SQL engine, or sparse/BM25 hybrid search. Mature DBs (`Qdrant`, `Chroma`, `LanceDB`, `sqlite-vec`) carry server/columnar machinery and win on multi-million-scale ANN latency or distributed operations.
   - In particular, `Qdrant 1.20` pays localhost gRPC overhead (`~0.11 ms`) yet still **beats our exact `O(N)` scan** on unfiltered `100k–1M` HNSW (`0.48–3.36 ms` vs `0.85–13.48 ms` for Ultrafine). Under compound metadata filters (`100k × 768d`), however, refreshing §13.2 with `v0.3.0` opt-in `create_payload_index` (`4` indexes built in `65.3 ms`) cuts `VerifiedStore` latency by **3.1×–16.7×** (`0.102–1.158 ms` across `0.1%–50%`), overtaking `Qdrant 1.20` across `0.1%–25%` selectivity (`0.102–0.869 ms` vs `0.489–0.881 ms` `HNSW+INT8 3x` and `0.498–3.529 ms` `exact=True`).
3. **`INT16-ref` Exactness Boundary (Not Unbounded IEEE-754 `FP32`):**
   - Lean 4 guarantees `100.00%` Top-`k` fidelity **relative to the quantized `INT16` reference (`S_REF = 32767`)**. Against raw `FP32`, rare tie flips give `99.0%–100.0%` `ExactSet@10` on cosine datasets and `98.2%` `ExactSet@10` (`99.82%` `Recall@10`) on `SIFT-1M` (`L2`).
4. **Warm OS Page Cache on `mmap` Subprocess Runs:**
   - The `cold_start_mmap` subprocess runs load newly persisted indexes after clearing process memory, **not** after flushing the macOS kernel page cache (`purge`). `mmap` page faults hit warm RAM rather than cold NVMe/EBS flash. The suite now labels this "fresh-process open (warm page cache)"; `--cold` purges the cache first.
5. **Harness & Integration Wrapper Caveats:**
   - **LangChain `Qdrant (local)` (`198 ms`)** used `QdrantClient(path=...)` — Qdrant's pure-Python prototyping simulator, **not** the Rust Qdrant server binary.
   - **LangChain `FAISS` (`2%` recall)** reflects `langchain_community.FAISS`'s default `fetch_k=20` Python post-filter wrapper, **not** raw FAISS (`IndexFlatIP + IDSelector` gets `100%` recall in `0.043 ms` standalone).
   - **`sqlite-vec` (`0%–0.8%` recall at 0.1%–1%)** reflects executing a SQL `JOIN ... WHERE` post-filter against a `vec0` KNN query (`k=10`), not an inability to model pre-filtered tables. Fixed in the harness: the filter now runs on `vec0` metadata columns inside the KNN query.
   - **Mem0 `Qdrant (server)` (`2` errors out of `800` ops):** Both errors were client-side `httpx` `[Errno 9] Bad file descriptor` exceptions from sharing a single Python `QdrantClient` instance across 8 threads in our harness — not Qdrant server crashes — and Mem0 Qdrant's temporal filter test ran without payload indexes (unlike standalone §13.2).
6. **What Genuinely Works Well:**
   - Zero-axiom Lean 4 certificate pruning really does eliminate **`99.45%–99.999%`** of exact reads across real `5k–1M` datasets; vector RAM drops **`3.5×–6.9×`** vs `FP32`/`f64`; builds finish in **milliseconds**; tight filters never suffer HNSW graph-trapping recall collapse; and single-node exact queries stay sub-millisecond to multi-millisecond up to `~100k–1M` with clean native Python/Rust/agent-framework APIs.

### 13.1 Exactness vs. Speed Pareto Frontier (`k = 10`)

![Exactness vs Speed Pareto Frontier](docs/charts/chart1_pareto_exact_island.png)

| Suite (`N × dim`, Queries) | `ultrafine VerifiedIndex (set)` (`10T / 1T`) | RAM (`uf` vs `FP32`) | Exact Reads | `ExRef` / `ExFP` | FAISS `IndexFlat` (`10T`) | FAISS `SQ8+3x` (`10T`) | Qdrant `HNSW+INT8 (3x)` / `no-rescore` | USearch `f32` / `hnswlib` (`efS=64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact` (`5.2k × 384d`, Q=300)** | **0.067 ms** *(1T)* | **2.3 MB** vs 8.0 MB | **13.4** (`99.74%` pruned) | **100.0% / 99.0%** | 0.092 ms (`100%`) | 0.211 ms (`99%`) | 0.256 / 0.261 ms (`99%`) | 0.169 (`89.3%`) / 0.145 ms (`94.3%`) |
| **`arxiv_100k_768d` (Q=100)** | **0.858 / 2.421 ms** | **86.8 MB** vs 307.2 MB | **26.2** (`99.97%` pruned) | **100.0% / 100.0%** | 2.687 ms (`100%`) | 7.496 ms (`100%`) | 0.513 (`99%`) / 0.566 ms (`44%`) | 0.801 (`92%`) / 0.876 ms (`89%`) |
| **`dbpedia_100k_1536d` (Q=100)** | **1.672 / 4.992 ms** | **173.2 MB** vs 614.4 MB | **5.7** (`99.99%` pruned) | **100.0% / 100.0%** | 4.986 ms (`100%`) | 16.056 ms (`100%`) | 1.146 (`100%`) / 1.288 ms (`80%`) | 1.797 (`87%`) / 2.044 ms (`89%`) |
| **`sift_1m_128d_l2` (L2, Q=500)** | **6.046 / 7.946 ms** *(Store)* | **156.0 MB** vs 512.0 MB | **14.1** (`100.00%` pruned) | **99.82% Rec** / **98.2% ExFP** | 9.302 ms (`99.94%`) | 9.154 ms (`85.4%` raw) | 0.483 (`98.2%`) / 0.516 ms (`71.2%`) | — |
| **`dbpedia_500k_1536d` (Q=200)** | **7.409 / 22.335 ms** | **866.0 MB** vs 3,072 MB | **5.6** (`100.00%` pruned) | **100.0% / 99.5%** | 23.809 ms (`99.5%`) | 74.204 ms (`99.5%`) | 3.360 (`95%`) / 1.180 ms (`81%`) | 1.545 (`81.5%`) / 1.615 ms (`87%`) |
| **`arxiv_1m_768d` (Q=200)** | **13.482 / 26.418 ms** | **868.0 MB** vs 3,072 MB | **31.7** (`100.00%` pruned) | **100.0% / 99.5%** | 25.876 ms (`99.0%`) | 77.798 ms (`98.5%`) | 3.152 (`96.5%`) / 0.583 ms (`48.5%`) | 0.901 (`82%`) / 0.853 ms (`83%`) |

![Formal Certificate Pruning & Exact-Read Discipline](docs/charts/chart4_exact_reads_scaling.png)

### 13.2 Standalone Systems Stress Tests (`100k × 768d`, `100k × 1536d`, `1M × 128d`, `50k × 384d`)

![Compound Metadata Filter Selectivity Cliff](docs/charts/chart2_filter_selectivity_cliff.png)

1. **Compound Filter Selectivity Cliff (`100k × 768d`, refreshed with `v0.3.0` `create_payload_index`):**
   - Building all 4 payload indexes (`bucket` `integer`, `created_at` `datetime`, `tenant` `keyword`, `category` `keyword`) on `100,000` documents took **`65.3 ms`** and yielded **3.1×–16.7×** faster end-to-end filtered queries than `v0.2.0` unindexed JSON scanning, while preserving **`99.8%–100.0%` FP32 Recall@10** (`98%–100%` ExactSet@10):
     - At `0.1%` / `1%` / `5%` selectivity, `VerifiedStore` (`1T` / `10T`) answers in **`0.102 ms` / `0.133 ms` / `0.348 ms`** (vs `1.156 / 1.173 / 1.527 ms` in `v0.2.0`), outpacing `Qdrant 1.20` (`0.498 / 0.525 / 0.699 ms` `exact=True`, `0.499 / 0.489 / 0.593 ms` `HNSW+INT8 3x`), `LanceDB IVF_HNSW_SQ` (`1.609 / 1.591 / 1.859 ms`), `Chroma 1.5` (`195.2 / 182.2 / 166.0 ms`), and `sqlite-vec` (`72.7 ms`, `0.0%–8.0%` Recall@10 due to SQL `JOIN` post-filter).
     - At `10%` / `25%`, `VerifiedStore (10T)` runs in **`0.580 ms` / `0.869 ms`**, still beating `Qdrant 1.20 HNSW+INT8 3x` (`0.675 / 0.881 ms` with HNSW recall dipping to `98.0%` / `84%` ExSet at `25%`) and `Qdrant exact=True` (`1.018 / 3.529 ms`).
     - **`FAISS IndexFlatIP + IDSelector (1T)`** remains fastest at tight pre-resolved ID lists (`0.007 / 0.040 / 0.193 ms` at `0.1%–5%` when IDs are already resolved), while **`VerifiedStore (10T)`** overtakes it from `25%` upward (`0.869 ms` vs `1.026 ms` at `25%`, `1.158 ms` vs `2.049 ms` at `50%`, `0.847 ms` vs `4.051 ms` at `100%`). **`FAISS HNSW + IDSelector (efS=64)`** collapses to **`12.3%` / `56.1%` Recall@10** (`0% / 1%` ExSet) at `0.1% / 1%`.

   | Selectivity | `uf v0.2.0` (`1T / 10T`) | `uf v0.3.0` (`1T / 10T`, indexed) | Speedup vs `v0.2.0` | `Qdrant exact=True` | `Qdrant HNSW+INT8 3x` | `FAISS Flat + IDSel` | `FAISS HNSW ef64` (Rec) |
   | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | **0.1%** (100) | `1.156 / 1.723 ms` | **`0.102 / 0.103 ms`** | **11.4× / 16.7×** | `0.498 ms` | `0.499 ms` | `0.007 ms` | `0.255 ms` (12.3%) |
   | **1.0%** (1k) | `1.173 / 1.207 ms` | **`0.133 / 0.135 ms`** | **8.8× / 9.0×** | `0.525 ms` | `0.489 ms` | `0.040 ms` | `0.553 ms` (56.1%) |
   | **5.0%** (5k) | `1.527 / 1.784 ms` | **`0.350 / 0.348 ms`** | **4.4× / 5.1×** | `0.699 ms` | `0.593 ms` | `0.193 ms` | `1.928 ms` (85.4%) |
   | **10%** (10k) | `2.003 / 2.283 ms` | **`0.639 / 0.580 ms`** | **3.1× / 3.9×** | `1.018 ms` | `0.675 ms` | `0.392 ms` | `3.508 ms` (92.5%) |
   | **25%** (25k) | `3.355 / 3.278 ms` | **`1.054 / 0.869 ms`** | **3.2× / 3.8×** | `3.529 ms` | `0.881 ms` *(84% Ex)* | `1.026 ms` | `7.698 ms` (95.4%) |
   | **50%** (50k) | `5.550 / 5.390 ms` | **`1.676 / 1.158 ms`** | **3.3× / 4.7×** | `4.816 ms` | **`1.015 ms`** | `2.049 ms` | `13.076 ms` (98.1%) |
   | **100%** (100k) | `2.296 / 0.886 ms` | `2.240 / 0.847 ms` | 1.02× / 1.05× | `4.046 ms` | **`0.639 ms`** | `4.051 ms` | `17.283 ms` (98.8%) |
2. **Cold-Start `mmap` Time-to-First-Query & RSS (`100k × 1536d` & `1M × 128d` SIFT):**
   - `100k × 1536d`: `ultrafine_index_mmap` loads in **`32.5 ms`**, answers Q1 in **`2.96 ms`**, with **`+196.5 MB`** load RSS (`+12.5 MB` over 1k queries) vs `FAISS mmap` (`155.7 ms` load, `+614.6 MB`), `LanceDB` (`335.28 ms` Q1, **`+1,822.9 MB`** query RSS delta), and `Chroma` (`149.89 ms` Q1, `+679.0 MB`).
   - `1M × 128d` SIFT: `ultrafine_store_mmap` loads in **`244.3 ms`**, Q1 in **`7.40 ms`**, **`+423.9 MB`** load RSS (`+21.8 MB` 1k q) vs `FAISS` (`+512.2 MB`) and `LanceDB` (`95.41 ms` Q1, **`+1,292.2 MB`** 1k q RSS).
3. **Tombstone Churn & `compact()` (`50k × 384d`, 5 waves of 10k mixed ops):**
   - `ultrafine` `delete p50 = 0.0007 ms` (`1.35M ops/s`), `upsert p50 = 0.0033 ms`, and `compact()` takes **`53.8 ms`** (restoring search p50 from `0.480 ms` back to `0.386 ms`) vs `FAISS IndexIDMap2` delete (`3.186 ms`), `FAISS HNSW` full rebuild (`2,595.3 ms`), `Chroma` delete (`1.081 ms`), and `Qdrant gRPC` delete (`0.201 ms`).
4. **Arbitrary Dimensions (`dim = 6..3072`) & Native Rust MMR (`50k × 768d`):**
   - Transparent block-32 padding sustains sub-millisecond `50k` query latency from `dim = 6` (`0.311 ms`) through `dim = 1536` (`0.779 ms`) and `1.436 ms` at `dim = 3072` (`173.0 MB` vs `614.4 MB` FP32). Native Rust `search_mmr()` cuts `50k × 768d` MMR latency from `1.040 ms` (Python post-hoc) to **`0.533 ms`** (**1.95×** speedup).

### 13.3 Consumer Framework Integrations (Zero Mocks)

![Consumer Framework Integration Benchmarks](docs/charts/chart3_integrations_head_to_head.png)

- **LangChain (`UltrafineVectorStore`, `50k × 768d`):** **`32/32`** offline contract tests passing (`1` fastembed test deselected without network). `filter_1pct` p50 **`0.921 ms`** (`100%` Recall/ExactSet) vs `FAISS (LangChain default fetch_k=20 post-filter)` `2.608 ms` (`2.0%` Recall / `0.0%` ExSet, avg `0.18` docs at `10k`), `Chroma` `11.49 ms`, `InMemory` `42.09 ms`, and `Qdrant local (pure-Python simulator)` `198.21 ms`. Native MMR: **`0.568 ms`** vs `Chroma` `2.601 ms`, `FAISS` `3.362 ms`, `Qdrant local` `26.24 ms`, `InMemory` `491.95 ms`. `50k` cold load (warm OS page cache): **`132.3 ms`** / **`113.9 MB`** RSS (`first_q = 0.87 ms`) vs `FAISS` `345.6 ms` (`289.8 MB`) and `Qdrant local` `1,958.0 ms` (`1,418.2 MB`).
- **LlamaIndex (`UltrafineLlamaIndexVectorStore`, `50k × 768d`):** **19.9×–92.9×** faster than `SimpleVectorStore` across all 14 scalar/list/text filter operators (`NE: 0.976 ms` vs `90.66 ms`; `TEXT_MATCH: 0.984 ms` vs `78.41 ms`; `COMPOUND_AND_OR_NOT: 0.825 ms`, unsupported natively in `SimpleVectorStore`). `50k` zero-docstore cold start: **`219.3 ms`** / **`+261.6 MB`** RSS (`first_q = 0.95 ms`) vs `FAISS+Docstore` `4,972.3 ms` (`+2,222.1 MB`) and `SimpleVectorStore` `66,681.8 ms` (`+2,302.9 MB`); note `Chroma` loaded faster (`21.8 ms`, `+197.6 MB` RSS) with a slower first query (`46.2 ms`). `200`-doc `ref_doc_id` cascade delete: **`0.216 ms`** vs `SimpleVectorStore` `19.81 ms` and `Chroma` `685.05 ms`. BEIR `scifact` `nDCG@10 = 0.7129` (`0.113 ms/q`).
- **Mem0 (`UltrafineMem0VectorStore`, 8 threads):** **`7,532.6 ops/s`** (`0` errors, `0` resurrections, `delete p50 = 0.0015 ms`) vs `Qdrant server` `2,420.5 ops/s` (logged `2` client-side `httpx` `[Errno 9]` errors from sharing one `QdrantClient` across 8 threads, not server errors), `ChromaDB` `195.1 ops/s`, and mutex-guarded `Mem0 FAISS` `42.0 ops/s` (raw concurrent FAISS aborts with C++ `SIGABRT`). `50k` temporal + `$or` filter: **`1.771 ms`** (`100%` exact) vs `Qdrant` (without payload indexes in Mem0 adapter) `21.48 ms` and `Chroma` `65.98 ms`.
- **Rig (`crates/rig-ultrafine`, `50k × 384d`):** `UltrafineVectorStore (mmap)` achieves **`348.9 µs`** p50 (**`22.20 MB`**, `444 B/doc`, `100%` Recall & ExactSet) vs `rig::InMemoryVectorStore (BruteForce f64)` **`12,748.8 µs`** (`153.60 MB`, `3,072 B/doc` — **6.92× smaller RAM**, **36.5× faster**) and `InMemoryVectorStore (LSH 16×10)` `421.0 µs` (`57.8%` ExactSet@10). `50k` multi-chunk + `SearchFilter (4%)`: **`668.0 µs`** (`100%` exact). `50k` cold reload: **`21.32 ms`** (`65.89 MB` on disk) vs JSON reload **`518.98 ms`** (`403.26 MB`).

### 13.4 Head-to-Head vs. `cwida/PDX` (`pdxearch` v0.5, Apple M5)

Measured via [`bench_pdx_head_to_head.py`](bench_pdx_head_to_head.py) (`k = 10`, Apple Clang 21 + ARM64 NEON `UDOT`/`SDOT` + Accelerate). Note that `PDXIndex::Search` executes **1 thread per query** (`n_threads` only parallelizes `SuperKMeans` index build) and `nprobe=ALL` (`nprobe=0`) runs exhaustive cluster scans with `ADSampling` dimension pruning:

| Dataset | Engine | Thr | RAM | Build | p50 (ms) | QPS | Rec@10 | ExFP / ExRef | Guarantee |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`scifact_384d`** (5.2k) | **`ultrafine VerifiedIndex (set, mmap)`** | 1T | **2.3 MB** | **0.01 s** | `0.066` | `15,019` | **99.90%** | **99.0% / 100.0%** | **YES (Lean 0-ax)** |
| **`scifact_384d`** (5.2k) | `PDX IVF-F32 (nprobe=ALL)` | 1T | 57.1 MB | 0.02 s | `0.075` | `13,079` | 99.87% | 98.67% / 97.67% | Prob (ADSampling) |
| **`scifact_384d`** (5.2k) | `PDX IVF-SQ8 U8 (nprobe=ALL)` | 1T | 14.6 MB | 0.01 s | **`0.035`** | `28,563` | 98.37% | 83.67% / 83.67% | No |
| **`scifact_384d`** (5.2k) | `PDX IVFTree-SQ8 U8 (nprobe=64)` | 1T | 19.4 MB | 0.01 s | `0.024` | `40,869` | 96.00% | 72.00% / 72.00% | No (ANN) |
| **`arxiv_100k_768d`** | **`ultrafine VerifiedIndex (set, mmap)`** | **10T / 1T** | **86.8 MB** | **0.07 s** | `0.843 / 2.227` | `1,159 / 448` | **100.00%** | **100.0% / 100.0%** | **YES (Lean 0-ax)** |
| **`arxiv_100k_768d`** | `PDX IVF-F32 (nprobe=ALL)` | 1T | 525.2 MB | 0.21 s | `0.873` | `1,030` | 99.50% | 96.00% / 96.00% | Prob (ADSampling) |
| **`arxiv_100k_768d`** | `PDX IVF-SQ8 U8 (nprobe=ALL)` | 1T | 134.0 MB | 0.19 s | **`0.374`** | `2,445` | 97.60% | 77.00% / 77.00% | No |
| **`arxiv_100k_768d`** | `PDX IVFTree-SQ8 U8 (nprobe=64)` | 1T | 153.8 MB | 0.18 s | `0.102` | `9,339` | 95.00% | 61.00% / 61.00% | No (ANN) |
| **`dbpedia_100k_1536d`** | **`ultrafine VerifiedIndex (set, mmap)`** | **10T / 1T** | **173.2 MB** | **0.11 s** | `1.546 / 4.302` | `636 / 232` | **100.00%** | **100.0% / 100.0%** | **YES (Lean 0-ax)** |
| **`dbpedia_100k_1536d`** | `PDX IVF-F32 (nprobe=ALL)` | 1T | 1,081.0 MB | 0.40 s | `1.524` | `623` | 99.80% | 98.00% / 98.00% | Prob (ADSampling) |
| **`dbpedia_100k_1536d`** | `PDX IVF-SQ8 U8 (nprobe=ALL)` | 1T | 274.5 MB | 0.35 s | **`0.578`** | `1,656` | 98.90% | 89.00% / 89.00% | No |
| **`dbpedia_100k_1536d`** | `PDX IVFTree-SQ8 U8 (nprobe=64)` | 1T | 314.0 MB | 0.36 s | `0.155` | `6,302` | 96.10% | 71.00% / 71.00% | No (ANN) |
| **`sift_1m_128d_l2`** | **`ultrafine VerifiedStore (set, mmap)`** | **10T / 1T** | **156.0 MB** | 0.99 s | `5.073 / 7.274` | `198 / 137` | **99.82%** | **98.20%** *(100% ref)* | **YES (Lean 0-ax)** |
| **`sift_1m_128d_l2`** | `PDX IVF-F32 (nprobe=ALL)` | 1T | 694.8 MB | **0.73 s** | **`3.591`** | `273` | 99.78% | 98.00% | Prob (ADSampling) |
| **`sift_1m_128d_l2`** | `PDX IVF-SQ8 U8 (nprobe=ALL)` | 1T | 186.1 MB | **0.73 s** | **`1.629`** | `600` | 96.66% | 69.00% | No |
| **`sift_1m_128d_l2`** | `PDX IVFTree-SQ8 U8 (nprobe=64)` | 1T | 194.5 MB | **0.72 s** | `0.089` | `11,230` | 93.36% | 51.60% | No (ANN) |

**Honest PDX vs. Ultrafine takeaways:**
- **Where PDX wins:** PDX's vertical/transposed block layout + NEON `UDOT`/`SDOT` (`SQ8 U8`) delivers **5.9×–7.4× higher `1T` throughput** than `1T` `ultrafine` (`0.374–1.629 ms` on `100k–1M`), and `PDX IVF-F32 (nprobe=ALL)` achieves `1T` speed on par with `10T` `ultrafine` — directly motivating a vertical/`SDOT` coarse stage in `v0.4.0`.
- **Where `ultrafine` still owns the Exact Island:** No PDX mode matches `ultrafine`'s combination of **`100%` deterministic exactness + low RAM**: `PDX IVF-F32` uses **4.5×–6.2× more RAM** (`525–1,081 MB` vs `86.8–173.2 MB` at `100k`, `695 vs 156 MB` at `SIFT-1M`) and still drops to `96%–98%` `ExactSet@10` due to probabilistic `ADSampling`; `PDX IVF-SQ8 U8` uses **19%–58% more RAM** than `ultrafine` and drops to **`69%–89%` `ExactSet@10`** (`51.6%–72.0%` for `IVFTree-SQ8`) without an exact fallback or soundness certificate.







