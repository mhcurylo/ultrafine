# Ultrafine

Constructive, zero-dependency, **zero-axiom** formalization of finite-resolution order theory (**Stage 1: M1–M4**), verified quantized RAG Top-1 & Top-`k` guardrails with Lagrange integer Cauchy–Schwarz `L2` residual bounds (**Stage 2–3 Lean 4**), and a fast **SIMD Rust + Python (`PyO3`) `mmap` vector retrieval engine (`ultrafine-vec`)** differential-tested bit-for-bit against the compiled Lean kernel.

- **Python library guide & release plan:** [`PYTHON_LIBRARY.md`](PYTHON_LIBRARY.md)
- **Full benchmark tables & analysis:** [`bench/results.md`](bench/results.md)
- **Workspace guardrails & metatheory boundary:** [`INSTRUCTIONS.md`](INSTRUCTIONS.md)

---

## Headline Results (`ultrafine-vec`, Apple M5, 10 cores, 16 GB RAM)

Using `INT8-block32-asym` + **1-scalar whole-vector integer `L2` residual norm** (`436 B/doc` in RAM = **3.52× smaller** than `FP32`) + disk-backed `mmap` exact `i16` fallback (`S_REF = 32767`) + verified Top-`k` trichotomy (`W_sure / B / L_sure`):

| Workload (`k = 10`) | `ultrafine-vec` (10T / 1T) | FAISS `IndexFlatIP` (10T / 1T) | FAISS `SQ8 + 3×` (10T / 1T) | Qdrant `exact` / `HNSW+INT8` | `sqlite-vec` / LanceDB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BEIR `scifact`** (5,183 × 384d) | **0.068 ms/q** (1T, 2.3 MB RAM, **13.4** reads) | 0.092 ms/q (8.0 MB) | 0.210 ms/q (30 reads) | 0.268 / 0.260 ms/q | 1.20 / 0.94 ms/q |
| **100k × 384d** (`bge-small` pert.) | **0.56 / 1.25 ms/q** (43.6 MB RAM, **13.8** reads) | 1.48 / 2.31 ms/q (154 MB) | 3.73 / 4.08 ms/q (30 reads) | — | 22.18 ms/q (`sqlite`) |
| **100k × 768d** (real arXiv InstructorXL) | **0.89 / 2.25 ms/q** (86.8 MB RAM, **26.2** reads) | 2.79 / 4.69 ms/q (307 MB) | 7.50 / 7.43 ms/q (30 reads) | 3.94 / **0.46** ms/q *(ANN)* | 25.36 ms/q (`LanceDB Flat`) |
| **100k × 1536d** (real DBpedia OpenAI-3) | **1.58 / 4.48 ms/q** (173.2 MB RAM, **5.7** reads) | 5.03 / 9.44 ms/q (614 MB) | 14.96 / 15.11 ms/q (30 reads) | — | — |
| **100k × 768d filtered (1%)** | **0.033 ms/q** (**30,746 QPS**, **100% Exact**) | 0.206 ms/q *(HNSW: 56–74% Rec)* | — | 0.281 / 0.258 ms/q | 23.57 ms/q (`LanceDB Flat`) |
| **1M × 384d** (`bge-small` pert.) | **4.71 / 12.52 ms/q** (436 MB RAM, **12.6** reads) | 12.08 / 23.53 ms/q (1,536 MB) | 37.00 / 36.99 ms/q (30 reads) | — | — |

- **Exactness:** **100.00% exact Top-`k` recall** against `INT16-ref` on every single tested query (`scifact`, `nfcorpus`, `100k`/`1M` 384d, `100k` 768d, `100k` 1536d, and `1%–50%` metadata-filtered queries), backed by zero-axiom Lean 4 proofs (`certifyTopK_winners_sound`, `certifyTopK_pruned_sound`, `trackedDotL2_sound`).
- **Honest scope fence:** On *unfiltered* large-scale search, approximate HNSW (`FAISS HNSW-f32`: `0.368 ms/q`, `Qdrant HNSW+INT8 rescore=3×`: `0.455 ms/q` at `100k × 768d`) is ~`2×` faster than our 10-core exact scan at the cost of `3.8×` more RAM (`FAISS HNSW`) or slow graph builds (`5.45–10.91 s` vs `0.03 s`), `< 100%` exact guarantees (and Qdrant raw INT8 without rescore drops to `44%` ExactSet@10), and recall collapse under tight filters (`FAISS HNSW`: `55.5%–74.3%` Recall@10 at `1%` selectivity vs our `0.033 ms/q` at `100.0%`). See [`PYTHON_LIBRARY.md`](PYTHON_LIBRARY.md#2-honest-boundaries-what-ultrafine-vec-is-not) and [`bench/results.md`](bench/results.md#8-head-to-head-library-comparison-ultrafine_vec-vs-faiss-usearchnumkong-sqlite-vec).

---

## Repository Map

### 1. Rocq Prover 9.1.1 (`rocq/`, M1–M3 — frozen at dual-language cutoff)
| File | Milestone | Contents |
| :--- | :--- | :--- |
| `rocq/_CoqProject`, `rocq/Makefile` | M1 | Zero-dependency Rocq build + `rocq check` standalone kernel verification |
| `rocq/src/BlurCore.v` | M2 | `DegradingOrder`, `blurLt`, Regime 0 local Peano limit, interval-order core, `blurOrder` |
| `rocq/src/Semiorder.v` | M3 | `LuceSemiorder`, `blurLt_semitrans`, `blurLt_semiorder` (for all `k : nat`) |
| `rocq/src/PhaseTransition.v` | M3 | Theorem B1 (`indiff_crisp_threshold`, breaks at `n = k`), Theorem B2 (`indiff_trans_threshold`, breaks at `n = k + 1`), constructive witnesses |
| `rocq/src/AxiomCheck.v` | M1–M3 | 20 `Print Assumptions` audits — every symbol closed under the global context |

### 2. Lean 4.36.0 (`lean/`, M1–Stage 3 — active proof kernel & CLI)
| File | Milestone | Contents |
| :--- | :--- | :--- |
| `lean/lakefile.lean`, `lean/Ultrafine.lean` | M1–Stage 3 | Zero dependencies, `autoImplicit := false`, library + `ultrafine-guard` executable target |
| `lean/Ultrafine/NatArith.lean` | M1–M4 | Zero-axiom `Nat` arithmetic, fuel-independent `Nat.div`, and `Nat.pow` helpers |
| `lean/Ultrafine/IntArith.lean` | M4 | Zero-axiom `Int` ring, order, and `natAbs` layer via `intPos`/`intNeg` decomposition |
| `lean/Ultrafine/BlurCore.lean` | M2 | `DegradingOrder`, `blurLt`, constructive `Decidable` instances, Regime 0 local limit, `blurOrder` |
| `lean/Ultrafine/Semiorder.lean` | M3 | `LuceSemiorder`, `blurLt_semitrans`, Theorem A (`blurLt_semiorder` for all `k : Nat`) |
| `lean/Ultrafine/PhaseTransition.lean` | M3 | Theorem B1 (`indiff_crisp_threshold`), Theorem B2 (`indiff_trans_threshold`), constructive witnesses |
| `lean/Ultrafine/DyadicAdd.lean` | M4 | Regime 2 dyadic snapping (`snapStep`, `snap`, `dyadicAdd`), local associativity, exact breakdown at `2^p` (`p ≥ 2`) |
| `lean/Ultrafine/IntervalOrder.lean` | M4 | `TrackedVal`, `intervalLt`/`intervalIndiff`, `FishburnIntervalOrder`, `3 + 1` witness (`intervalLt_not_semitrans`), tracked-error ops + `intervalLt_sound` |
| `lean/Ultrafine/DotGuardrail.lean` | Stage 2.1 | Zero-axiom dot products (`trackedDotExactInput`, `trackedDotBoth`, `trackedDotScaled`, `sumTracked`), `certifyTop1`, `uniformizeErr`, and all soundness theorems |
| `lean/Ultrafine/TopKGuardrail.lean` | Stage 3 | Zero-axiom Lagrange integer Cauchy–Schwarz (`cauchy_schwarz_int`, `cauchy_schwarz_nat`, `trackedDotL2_sound`), exact asymmetric block dot (`asymBlockDot_eq`), and verified Top-`k` trichotomy `W_sure / B / L_sure` (`certifyTopK_winners_sound`, `certifyTopK_pruned_sound`) |
| `lean/Ultrafine/AxiomCheck.lean` | M1–Stage 3 | **87 `#print axioms` audits** (all `does not depend on any axioms`) + concrete `#eval` boundary tests |
| `lean/Main.lean` | Stage 2.1–3 | Native CLI `ultrafine-guard` (`--self-test` 21/21 passing, `--mode scores`, `--mode topk --k K`, `--mode dot-blockwise`) |

### 3. SIMD Rust + Python Extension (`rust/`, Stage 3–4)
| File | Contents |
| :--- | :--- |
| `rust/src/simd.rs` | Exact overflow-free `aarch64` NEON & `x86_64` AVX2 (`i16 × u8 → i32`, `i16 × i16 → i64`) + portable scalar fallback |
| `rust/src/engine.rs` | `VerifiedIndex` (`INT8-block32-asym` + 1-scalar `L2-whole`, `mmap` fallback, `search_filtered` / `search_filtered_mask`, `save` / `load`), Rayon parallelism, `SearchCertificate` |
| `rust/src/py.rs`, `rust/pyproject.toml` | PyO3 + NumPy zero-copy bindings (`maturin` wheel `ultrafine_vec`) |
| `rust/python/ultrafine_vec/rag.py` | `UltrafineRAGStore` (with `filter_fn`, `save`/`load`) + LangChain & LlamaIndex retriever adapters |
| `rust/tests/differential_lean.rs` | Bit-for-bit Rust ↔ compiled Lean `ultrafine-guard --mode topk` differential test suite (full & filtered) |
| `rust/tests/test_python.py` | Python unit & integration tests (`from_numpy`, `search`, `search_filtered`, `save`/`load`, RAG adapters) |

### 4. Benchmarks (`bench/`, Stage 2.2–4)
| File | Contents |
| :--- | :--- |
| `bench/embed_beir.py` | Downloads BEIR `scifact` & `nfcorpus` from HuggingFace and caches `BAAI/bge-small-en-v1.5` embeddings |
| `bench/fetch_highdim.py` | Caches real `768d` (`Qdrant/arxiv-abstracts-instructorxl-embeddings`) & `1536d` (`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M`) 100k corpora |
| `bench/run_benchmark.py` | Stage 2.2 6-config sweep (`INT8`/`INT6`/`INT4` × `block32`/`pervec`), Fishburn vs Uniform Semiorder, 48k Lean `dot-blockwise` cross-checks |
| `bench/bench_topk_l2.py` | Stage 3 feasibility study comparing `L1-worst` vs `L2-whole` vs `L2-block32` and symmetric vs asymmetric quantization for `k ∈ {1, 5, 10}` |
| `bench/bench_rust_engine.py` | End-to-end `ultrafine_vec` BEIR + `100k`/`1M` `mmap` benchmarks + RAG adapter smoke tests |
| `bench/bench_compare_libs.py` | Head-to-head comparison against `faiss-cpu`, `usearch` (NumKong), and `sqlite-vec` |
| `bench/bench_highdim.py` | Real `768d` & `1536d` benchmarks + `√D` tightness diagnostic (`L2-whole` vs `L2-block32` vs `block16`) |
| `bench/bench_rust_dbs.py` | Head-to-head against production Rust DBs (`lancedb`, `chromadb`, native `qdrant` binary, `faiss-cpu`) |
| `bench/bench_filtered.py` | Metadata-filtered RAG (`1%–50%` selectivity) vs FAISS `IDSelector`/HNSW, LanceDB, and native Qdrant |
| `bench/results.md` | Full benchmark tables, error-tightness diagnostics, prior-art fence, and honest boundaries |

---

## Build & Verify

### Rocq 9.1.1 (M1–M3)
```sh
make -C rocq clean
make -C rocq          # compiles all modules and prints 20 Print Assumptions checks
make -C rocq check    # standalone kernel checker across all 4 modules
```

### Lean 4.36.0 (M1–Stage 3)
```sh
lake --dir lean build
lake --dir lean env lean lean/Ultrafine/AxiomCheck.lean
lean/.lake/build/bin/ultrafine-guard --self-test
```

### Rust SIMD Engine & Python Wheel (`rust/`)
```sh
cargo test --manifest-path rust/Cargo.toml --release --offline
bench/.venv/bin/maturin build --release -i bench/.venv/bin/python --manifest-path rust/Cargo.toml --offline
bench/.venv/bin/python rust/tests/test_python.py
bench/.venv/bin/python bench/bench_rust_engine.py
bench/.venv/bin/python bench/bench_compare_libs.py
bench/.venv/bin/python bench/bench_highdim.py
bench/.venv-dbs/bin/python bench/bench_rust_dbs.py
bench/.venv-dbs/bin/python bench/bench_filtered.py
```

---

## Zero-Axiom Verification Summary

Every Stage 1, Stage 2.1, and Stage 3 kernel definition, `Decidable`/`Repr` instance, and theorem satisfies the strict constructive gate (zero external dependencies, no `Real`, no `propext`, no `Classical.choice`, no `Quot.sound`, no `Lean.ofReduceBool`):
- **Rocq (`rocq/src/AxiomCheck.v`):** all **20** `Print Assumptions` checks report `Closed under the global context`, and `rocq check` succeeds across all 4 modules.
- **Lean 4 (`lean/Ultrafine/AxiomCheck.lean`):** all **87** `#print axioms` checks report `does not depend on any axioms`, and all concrete `#eval` boundary tests match expected values.
- **Rust ↔ Lean Differential Guarantee:** `ultrafine-guard --self-test` passes 21/21 assertions; `cargo test --release` passes all unit tests and bit-for-bit Rust↔Lean Top-`k` differential checks (`0` mismatches across `k = 1, 2, 5, 10`).
