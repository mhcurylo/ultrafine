# `ultrafine-vec` — Python Library Guide & Community Release Plan (`v0.2.0`)

> **One-sentence pitch:** A drop-in Python + SIMD Rust exact vector search library that stores **INT8-quantized embeddings in RAM (3.5× less memory)**, keeps exact `INT16` vectors memory-mapped on disk, and uses a **zero-axiom Lean 4–verified interval-order guardrail** to guarantee **100.0% exact Top-`k` recall** while reading only **~13 exact vectors per query out of 1,000,000** — with native LangChain, LlamaIndex, Mem0, and Rig integrations.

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
1. **Reference fixed-point integer bridge (`S_REF = 32767`):** Converts `float32`/`float64` vectors of **any dimension `dim >= 1`** (transparently zero-padded to a multiple of `32`) to exact 15-bit `i16` integers written to a read-only `mmap` file on disk (`ExactStore::{Memory, Mmap, MmapPlusDelta}`).
2. **Compressed RAM layout (`436 bytes/doc` at 384-dim = `3.52×` smaller than `FP32`):**
   - Asymmetric blockwise `INT8` (`32` dims/block): `u8` codes + `i16` zero-point + `u16` step per block.
   - **One** `u32` whole-vector integer `L2` residual norm per document: `R_i = ceil(‖d_i - d̂_i‖₂)`.
3. **Pure-integer SIMD scan + Cauchy–Schwarz interval bounds:**
   - On Apple Silicon (`aarch64` NEON) and `x86_64` AVX2, exact widening `i16 × u8 → i32` MACs compute each document's midpoint score `val_i` without decoding `u8 → f32` (3× faster per core than FAISS `SQ8`).
   - One integer multiply `err_i = Q_l2 · R_i` gives a guaranteed interval `[val_i - err_i, val_i + err_i]` containing the true exact inner product (proved via Lagrange's identity in [`TopKGuardrail.lean`](lean/Ultrafine/TopKGuardrail.lean)).
4. **Verified Fishburn Interval-Order Top-`k` Trichotomy (`W_sure / B / L_sure`):**
   - Computes two thresholds: `tau` (`k`-th largest lower bound) and `sigma` (`(k+1)`-th largest upper bound), validating `count(lo >= tau) >= k` and `count(hi > sigma) <= k`.
   - **`W_sure` (`lo_i > sigma`):** Provably *inside* the true Top-`k` (**0 exact disk reads** needed when you only need the Top-`k` set for an LLM prompt!).
   - **`L_sure` (`hi_i < tau`):** Provably *outside* the true Top-`k` (**pruned** — ~99.4%–99.998% of the corpus!).
   - **`B` (boundary):** Only the ~13 straddling documents are read from the `mmap` file and re-scored in exact `i16` arithmetic.
5. **Formal Verification Chain (Zero Axioms):**
   - Every core mathematical claim (`trackedDotL2_sound`, `asymBlockDot_eq`, `certifyTopK_winners_sound`, `certifyTopK_pruned_sound`) is proved in Lean 4 with **zero axioms** (no `propext`, no `Quot.sound`, no `Classical.choice`, no `Real`, no Mathlib — 87 audited symbols in [`AxiomCheck.lean`](lean/Ultrafine/AxiomCheck.lean)).
   - The Rust engine is differential-tested bit-for-bit against the compiled Lean verifier (`ultrafine-guard --mode topk`) in [`differential_lean.rs`](rust/tests/differential_lean.rs).

---

## 2. Honest Boundaries (What `ultrafine-vec` Is *Not*)

- **Not "100% RAG answer accuracy":** It guarantees **100% exact Top-`k` rank fidelity relative to exact `INT16` brute-force search** (eliminating quantization rank flips). It cannot fix bad embeddings or LLM hallucinations.
- **Approximate HNSW on unfiltered corpora (`100k`+):** On unfiltered `100k × 768d`, `FAISS HNSW-f32` (`0.368 ms/q`) and `Qdrant HNSW+INT8 rescore=3×` (`0.455 ms/q`) are ~`2×` faster than our 10-core exact scan (`0.889 ms/q`), at the cost of larger RAM or slower graph builds (`5.45–10.91 s` vs `0.03 s`), `< 100%` exact guarantees, and severe recall degradation under tight metadata filters (`55.5%–74.3%` Recall@10 at `1%` selectivity for FAISS HNSW, where `ultrafine_vec.search_filtered` hits `0.033 ms/q` at `100.0%` exactness). Our sweet spot is **local/embedded RAG, regulated/auditable search, agent memory, and metadata-filtered multi-tenant RAG** (`1k`–`5M` vectors).
- **`INT8`, not `INT4`:** Worst-case deterministic bounds hit the `√D` wall at 4-bit quantization (see [`bench/results.md`](bench/results.md)). We focus on `INT8-block32-asym`, where worst-case bounds prune 99.4%–99.998% of the corpus.
- **`INT16` reference vs `FP32`:** Our exact reference has 15-bit integer coordinate resolution (`S_REF = 32767`). On BEIR `scifact` & `nfcorpus`, `INT16-ref` matches `FP32` `Recall@10` and `P@1` identically (`0.8362` / `0.6067` and `0.1620` / `0.4427`), differing only on rare `~10⁻⁵` boundary ties.

---

## 3. Quickstart Usage (Python `v0.2.0`)

### Mutable `VerifiedStore` (Cosine / Dot / L2 + `FilterExpr` + `mmap`)
```python
import json
import numpy as np
from ultrafine_vec import VerifiedStore

store = VerifiedStore.open_or_create(
    "docs", "./db", dim=384, metric="cosine", auto_persist=True, use_mmap=True
)
vecs = np.random.randn(4, 384).astype(np.float32)
store.upsert(
    vecs,
    payloads=[{"tenant": "acme", "rank": i} for i in range(4)],
    ids=["d0", "d1", "d2", "d3"],
    doc_ids=["doc_a", "doc_a", "doc_b", "doc_c"],
)

# Strict update (returns False if missing or deleted; never creates/resurrects)
assert store.update("d0", payload={"tenant": "acme", "rank": 99}) is True

hits, cert = store.search(
    vecs[0],
    k=2,
    filter_json=json.dumps({"op": "eq", "key": "tenant", "value": "acme"}),
    dedup_by_doc_id=True,
)
mmr_hits, _ = store.search_mmr(vecs[0], k=2, fetch_k=4, lambda_mult=0.5)
```

### Low-Level NumPy API (`VerifiedIndex`)
```python
from ultrafine_vec import VerifiedIndex

# embeddings: float32 array of shape (N, dim) for any dim >= 1
index = VerifiedIndex.from_numpy(embeddings, mmap_path="/path/to/corpus_exact.bin")

# Exact Top-10 set for an LLM prompt (minimum disk reads; skips reading W_sure docs)
indices, scores, cert = index.search(query_vec, k=10, ordered=False, parallel=True)

# Exact ranked Top-10 with exact INT16-ref scores
indices, scores, cert = index.search(query_vec, k=10, ordered=True, parallel=True)

# Metadata-filtered certified exact search (by ID list or boolean mask)
allowed = np.array([0, 42, 107, 999], dtype=np.int64)
f_ids, f_scores, f_cert = index.search_filtered(query_vec, allowed, k=10, ordered=False)

# Persist compressed index (`index.ufv` in UFV2 format) + exact fallback (`exact_i16.bin`)
index.save("/path/to/saved_index")
reloaded = VerifiedIndex.load("/path/to/saved_index", mmap=True)
```

### Consumer Framework Integrations
See [`README.md`](README.md) and [`FEATURES.md`](FEATURES.md) for complete examples across:
- **LangChain:** `ultrafine_vec.integrations.langchain.{UltrafineVectorStore, UltrafineRetriever}` (`pip install "ultrafine-vec[langchain]"`) — passes **4/4** `RetrieversIntegrationTests` and **24/24** `VectorStoreIntegrationTests`.
- **LlamaIndex:** `ultrafine_vec.integrations.llamaindex.UltrafineLlamaIndexVectorStore` (`pip install "ultrafine-vec[llamaindex]"`) — `BasePydanticVectorStore` with `stores_text=True`, all 14 `FilterOperator`s, MMR, 1:N `ref_doc_id` delete cascade, and `VectorStoreIndex.as_retriever()`.
- **Mem0:** `ultrafine_vec.integrations.mem0.UltrafineMem0VectorStore` (`pip install "ultrafine-vec[mem0]"`) — full 11-method `VectorStoreBase` + `search_batch`, strict no-upsert `update`, auto-persist, enhanced filter dict, and `[0, 1]` score normalization.
- **Rig (Rust):** workspace crate `crates/rig-ultrafine` (`InsertDocuments`, `VectorStoreIndex`, blanket `Tool` / `DynamicSearchFilter` / `RetrieveAdapter`).

---

## 4. Verification & Community Checklist

- **Automated Workspace Gate:** `cargo xtask verify --full --local-st` runs `rustfmt`, `clippy -D warnings`, Lean 4 zero-axiom gate (87 symbols + 21 self-tests), `cargo llvm-cov nextest` (**99.24%** Rust line coverage), `pytest --cov-branch` (**100.00%** Python stmt+branch coverage), live `FastEmbed` ONNX tests (Python & Rig), isolated wheel E2E, `cargo publish --dry-run`, and local `sentence-transformers`.
- **CI Matrix:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `cargo xtask verify --coverage` on both `ubuntu-latest` (`x86_64` AVX2) and `macos-14` (`arm64` NEON).
- **Release Wheels:** [`.github/workflows/release.yml`](.github/workflows/release.yml) builds `manylinux` (`x86_64`, `aarch64`), `macos` (`arm64`), `windows` (`x86_64`), and `sdist` on `v*` tags.
