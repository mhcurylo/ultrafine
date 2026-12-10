# `ultrafine-vec` — Python Library Guide & Community Release Plan

> **One-sentence pitch:** A drop-in Python + SIMD Rust exact vector search library that stores **INT8-quantized embeddings in RAM (3.5× less memory)**, keeps exact `INT16` vectors memory-mapped on disk, and uses a **zero-axiom Lean 4–verified interval-order guardrail** to guarantee **100.0% exact Top-`k` recall** while reading only **~13 exact vectors per query out of 1,000,000**.

---

## 1. What `ultrafine-vec` Actually Is

Most RAG systems face an awkward trade-off when indexing embeddings (`384`–`1536` dims):

| Approach | RAM (1M × 384) | Build Time | Top-10 Exact Fidelity | Catch |
| :--- | :---: | :---: | :---: | :--- |
| **Exact FP32 (`FAISS IndexFlatIP`)** | 1,536 MB | 0.17 s | 100% | Eats full FP32 RAM & memory bandwidth (`12.1 ms/q`) |
| **Raw `INT8` (`FAISS SQ8` / `USearch i8`)** | 384 MB | 0.3–0.4 s | 45%–85% exact sets | Silent rank flips on 15%–55% of queries |
| **`INT8` + heuristic oversample (`top-50`)** | 384 MB + disk | 0.3–0.4 s | ~99.5%–100% | Blind hyperparameter (`3×`? `5×`? `10×`?), zero guarantee, wastes exact reads |
| **Approximate HNSW (`FAISS HNSW`)** | ~1,800 MB | Minutes at 1M | 78%–98% exact sets | Heavy RAM, slow build, breaks under metadata filters |
| **`ultrafine-vec` (`INT8+L2`, `mmap`)** | **436 MB** (+ 768 MB disk) | **0.17 s** | **100.0% exact** *(vs `INT16-ref`)* | **4.71 ms/q** (10 cores), only **~13 exact reads**, **Lean-verified** |

### How it works under the hood
1. **Reference fixed-point integer bridge (`S_REF = 32767`):** Converts L2-normalized `float32` vectors to exact 15-bit `i16` integers (written sequentially to a read-only `mmap` file on disk).
2. **Compressed RAM layout (`436 bytes/doc` at 384-dim = `3.52×` smaller than `FP32`):**
   - Asymmetric blockwise `INT8` (`32` dims/block): `u8` codes + `i16` zero-point + `u16` step per block.
   - **One** `u32` whole-vector integer `L2` residual norm per document: `R_i = ceil(‖d_i - d̂_i‖₂)`.
3. **Pure-integer SIMD scan + Cauchy–Schwarz interval bounds:**
   - On Apple Silicon (`aarch64` NEON), exact widening `i16 × u8 → i32` MACs compute each document's midpoint score `val_i` without decoding `u8 → f32` (3× faster per core than FAISS `SQ8`).
   - One integer multiply `err_i = Q_l2 · R_i` gives a guaranteed interval `[val_i - err_i, val_i + err_i]` containing the true exact inner product (proved via Lagrange's identity in [`TopKGuardrail.lean`](lean/Ultrafine/TopKGuardrail.lean)).
4. **Verified Fishburn Interval-Order Top-`k` Trichotomy (`W_sure / B / L_sure`):**
   - Computes two thresholds: `tau` (`k`-th largest lower bound) and `sigma` (`(k+1)`-th largest upper bound), validating `count(lo >= tau) >= k` and `count(hi > sigma) <= k`.
   - **`W_sure` (`lo_i > sigma`):** Provably *inside* the true Top-`k` (**0 exact disk reads** needed when you only need the Top-`k` set for an LLM prompt!).
   - **`L_sure` (`hi_i < tau`):** Provably *outside* the true Top-`k` (**pruned** — ~99.6%–99.998% of the corpus!).
   - **`B` (boundary):** Only the ~13 straddling documents are read from the `mmap` file and re-scored in exact `i16` arithmetic.
5. **Formal Verification Chain (Zero Axioms):**
   - Every core mathematical claim (`trackedDotL2_sound`, `asymBlockDot_eq`, `certifyTopK_winners_sound`, `certifyTopK_pruned_sound`) is proved in Lean 4 with **zero axioms** (no `propext`, no `Quot.sound`, no `Classical.choice`, no `Real`, no Mathlib — 87 audited symbols in [`AxiomCheck.lean`](lean/Ultrafine/AxiomCheck.lean)).
   - The Rust engine is differential-tested bit-for-bit against the compiled Lean verifier (`ultrafine-guard --mode topk`) in [`differential_lean.rs`](rust/tests/differential_lean.rs).

---

## 2. Honest Boundaries (What `ultrafine-vec` Is *Not*)

Be upfront about these whenever presenting the library — credibility comes from crisp scope fences:

- **Not "100% RAG answer accuracy":** It guarantees **100% exact Top-`k` rank fidelity relative to exact `INT16` brute-force search** (eliminating quantization rank flips). It cannot fix bad embeddings or LLM hallucinations.
- **Approximate HNSW on unfiltered corpora (`100k`+):** On unfiltered `100k × 768d`, `FAISS HNSW-f32` (`0.368 ms/q`) and `Qdrant HNSW+INT8 rescore=3×` (`0.455 ms/q`) are ~`2×` faster than our 10-core exact scan (`0.889 ms/q`), at the cost of larger RAM or slower graph builds (`5.45–10.91 s` vs `0.03 s`), `< 100%` exact guarantees, and severe recall degradation under tight metadata filters (`55.5%–74.3%` Recall@10 at `1%` selectivity for FAISS HNSW, where `ultrafine_vec.search_filtered` hits `0.033 ms/q` at `100.0%` exactness). Our sweet spot is **local/embedded RAG, regulated/auditable search, and metadata-filtered multi-tenant RAG** (`1k`–`5M` vectors) where exact scan is already preferred or required.
- **`INT8` (and blockwise `INT6`), not `INT4`:** Worst-case deterministic bounds hit the `√D` wall at 4-bit quantization (see [`bench/results.md`](bench/results.md#L97-L102)). We focus on `INT8-block32-asym`, where worst-case bounds prune 99.6%–99.998% of the corpus.
- **`INT16` reference vs `FP32`:** Our exact reference has 15-bit integer coordinate resolution (`S_REF = 32767`). On real BEIR datasets, `INT16-ref` matches `FP32` on `99.85%–100.0%` of Top-10 slots (differing only on `~10⁻⁵` boundary ties; note even `FAISS IndexFlatIP` differs from `NumPy` on rare FP32 ties due to float non-associativity, whereas our integer arithmetic is bit-deterministic across CPUs and thread counts).

---

## 3. Quickstart Usage (Python)

### Low-Level NumPy API
```python
import numpy as np
from ultrafine_vec import VerifiedIndex

# embeddings: L2-normalized float32 array of shape (N, dim), dim divisible by 32
index = VerifiedIndex.from_numpy(embeddings, mmap_path="/path/to/corpus_exact.bin")

# Exact Top-10 set for an LLM prompt (minimum disk reads; skips reading W_sure docs)
indices, scores, cert = index.search(query_vec, k=10, ordered=False, parallel=True)
print(cert)
# SearchCertificate(k=10, total=1000000, sure_winners=6, boundary=13, exact_reads=13, pruned=999981 [100.00%], zero_read=false)

# Exact ranked Top-10 with exact INT16-ref scores
indices, scores, cert = index.search(query_vec, k=10, ordered=True, parallel=True)

# Metadata-filtered certified exact search (by ID list or boolean mask)
allowed = np.array([0, 42, 107, 999], dtype=np.int64)
f_ids, f_scores, f_cert = index.search_filtered(query_vec, allowed, k=10, ordered=False)

# Persist compressed index (`index.ufv`) + exact fallback (`exact_i16.bin`) and reload instantly
index.save("/path/to/saved_index")
reloaded = VerifiedIndex.load("/path/to/saved_index", mmap=True)
```

### Drop-In RAG Store + LangChain / LlamaIndex Adapters
```python
from ultrafine_vec import UltrafineRAGStore

store = UltrafineRAGStore.from_texts(
    texts=chunks,
    embed_docs=embed_batch_fn,    # Sequence[str] -> np.ndarray (N, dim)
    embed_query=embed_query_fn,   # str -> np.ndarray (dim,)
    metadatas=metadatas,
    mmap_path="/path/to/corpus_exact.bin",
)

# Direct retrieval with mathematical certificate (and optional metadata filter)
docs, cert = store.retrieve(
    "What causes ...",
    k=10,
    ordered=False,
    filter_fn=lambda m: m.get("tenant") == "acme",
)

# Persist and reload full RAG store
store.save("/path/to/rag_store")
store = UltrafineRAGStore.load("/path/to/rag_store", embed_query=embed_query_fn, mmap=True)

# Drop-in LangChain retriever (inherits BaseRetriever if langchain_core is installed)
lc_retriever = store.as_langchain_retriever(k=10, ordered=False)
lc_docs = lc_retriever.invoke("What causes ...")

# Drop-in LlamaIndex retriever (inherits BaseRetriever if llama_index.core is installed)
li_retriever = store.as_llamaindex_retriever(k=10, ordered=False)
li_nodes = li_retriever.retrieve("What causes ...")
```

---

## 4. How to Pass `ultrafine-vec` to the Community

If we want real developers and researchers to actually install, inspect, and adopt `ultrafine-vec`, here is the minimal, high-signal engineering & release checklist:

### A. Engineering Status (v0.1.0 Ready)
1. **Cross-platform SIMD (`aarch64` NEON + `x86_64` AVX2):** [`simd.rs`](rust/src/simd.rs) includes both Apple Silicon NEON and runtime-dispatched `x86_64` AVX2 (`_mm256_cvtepu8_epi16` + `_mm256_madd_epi16`) kernels alongside the portable scalar fallback.
2. **Persistent index `save()` / `load()`:** `VerifiedIndex.save(dir)` / `VerifiedIndex.load(dir, mmap=True)` and `UltrafineRAGStore.save(dir)` / `load(dir, embed_query)` persist `index.ufv` + `exact_i16.bin` (+ `store_meta.json`) for instant cold-start loading.
3. **Metadata filtering (`search_filtered` / `search_filtered_mask`):** Exact subset/bitmap filtering in Rust, inheriting the exact same zero-axiom Lean 4 proof and verified against `ultrafine-guard` in [`differential_lean.rs`](rust/tests/differential_lean.rs).
4. **High-dim (`768d`/`1536d`), Rust DB (`LanceDB`, `Chroma`, `Qdrant`), and filtered RAG benchmarks:** Completed in [`bench/results.md`](bench/results.md) Sections 9–11.
5. **CI & Release Workflows:** Added [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and [`.github/workflows/release.yml`](.github/workflows/release.yml).

### B. Packaging & Distribution (`PyPI` + `crates.io`)
1. **Separate or dual-structure repo packaging:**
   - Keep the Lean 4 proofs (`lean/`) and Rust/Python engine (`rust/`) in the same monorepo so anyone can verify `lake build` + `cargo test` (differential Lean check) from one checkout.
   - Add a **GitHub Actions CI + Release workflow** using `PyO3/maturin-action`:
     - On every PR: run `lake build` + `AxiomCheck.lean` (zero-axiom gate!), `cargo test --release` (including Rust↔Lean differential tests!), and Python `pytest`.
     - On git tag `v0.1.0`: build and publish prebuilt `manylinux` (`x86_64`, `aarch64`), `macos` (`arm64`), and `windows` (`x86_64`) wheels to **PyPI** (`pip install ultrafine-vec`) via Trusted Publishing (OIDC), plus publish the Rust library crate to **crates.io** (`cargo add ultrafine-vec`).

### C. Where & How to Share It (Zero Hype, High Signal)
Four distinct communities care about different slices of this work — tailor the framing honestly for each:

1. **Hacker News ("Show HN") / r/rust / r/LocalLLaMA:**
   - *Angle:* **"I started formalizing ultrafinitist order theory in Lean 4, and accidentally built an INT8 vector search engine 2.6× faster than FAISS Flat and 7.8× faster than FAISS SQ8 with a zero-axiom proof of 100% exact Top-10."**
   - Lead with the reproducible benchmark table (`ultrafine-vec` vs FAISS vs USearch vs LanceDB vs `sqlite-vec`), the 1-command `pip install ultrafine-vec` demo, and an honest "where HNSW still beats us" section (HN respects honest trade-offs massively).
2. **Lean Zulip / Formal Methods community (CPP / ITP / Lean Together):**
   - *Angle:* End-to-end **zero-axiom Lean 4.36.0 formalization** (87 symbols, zero `propext`/`Quot.sound`/`Classical.choice`/`Real`/Mathlib) connecting Luce semiorders, Fishburn interval orders (`3 + 1` separation), Lagrange integer Cauchy–Schwarz, and Top-`k` pruning — differential-tested against a production SIMD Rust engine.
   - Cite prior work clearly: Fishburn (1970), Luce (1956), DeepMind `FishburnSemiorder.lean`, and Zhou et al. (`arXiv:2609.24322`, Sep 2026).
3. **Python RAG / AI Engineering ecosystem (LangChain, LlamaIndex, Haystack):**
   - Contribute thin community integration packages/docs (`langchain-ultrafine` / LlamaIndex community retriever) targeting **embedded local RAG, memory-constrained edge/laptop deployments, and regulated/auditable retrieval** ("replace `oversampling=50` with a provably minimal exact fallback certificate").
4. **Upstream Rust Vector DBs (Qdrant / LanceDB RFC or PR):**
   - Open an RFC/discussion showing our exact `INT8-block32-asym` + 1-scalar `L2-whole` + `W_sure / B / L_sure` pruning results on Qdrant's plain/filtered segment scanner or LanceDB's flat reranker — demonstrating how adaptive certified pruning replaces fixed heuristic oversampling with **2×–4× fewer exact reads** and **0% miscoverage**.
