# `ultrafine-vec` — Python Library Guide & Community Release Plan (`v0.2.0`)

> **One-sentence pitch:** A drop-in Python + SIMD Rust exact vector search library that stores **INT8-quantized embeddings in RAM (3.5× less memory)**, keeps exact `INT16` vectors memory-mapped on disk, and uses a **zero-axiom Lean 4–verified interval-order guardrail** to guarantee **100.0% exact Top-`k` recall relative to `INT16` reference** while reading only **~6–32 exact vectors per query across real 100k–1M corpora** — with native LangChain, LlamaIndex, Mem0, and Rig integrations.

---

## 1. What `ultrafine-vec` Actually Is

Most RAG systems face an awkward trade-off when indexing embeddings (`384`–`1536` dims):

| Approach | RAM (1M × 384) | Build Time | Top-10 Exact Fidelity | Catch |
| :--- | :---: | :---: | :---: | :--- |
| **Exact FP32 (`FAISS IndexFlatIP`)** | 1,536 MB | 0.17 s | 100% | Eats full FP32 RAM & memory bandwidth (`12.1 ms/q`) |
| **Raw `INT8` (`FAISS SQ8` / `USearch i8`)** | 384 MB | 0.3–0.4 s | 45%–85% exact sets | Silent rank flips on 15%–55% of queries |
| **`INT8` + heuristic oversample (`top-50`)** | 384 MB + disk | 0.3–0.4 s | ~99.5%–100% | Blind hyperparameter (`3×`? `5×`? `10×`?), zero guarantee, wastes exact reads |
| **Approximate HNSW (`FAISS HNSW`)** | ~1,800 MB | Minutes at 1M | 78%–98% exact sets | Heavy RAM, slow build, breaks under metadata filters |
| **`ultrafine-vec` (`INT8+L2`, `mmap`)** | **436 MB** (+ 768 MB disk) | **0.17 s** | **100.0% exact** *(vs `INT16-ref`)* | **4.71 ms/q** (10T Apple M5, `bge-small` pert.), ~13 reads, **Lean-verified** |

*(Note: on real `1M × 768d` arXiv, `ultrafine-vec` runs in `13.48 ms/q` with `31.7` exact reads and `99.5%` FP32 `ExactSet@10`, while HNSW engines like `Qdrant` / `hnswlib` / `USearch` hit `0.85–3.15 ms/q` with `82%–96.5%` `ExactSet@10`.)*

### How it works under the hood
1. **Reference fixed-point integer bridge (`S_REF = 32767`):** Converts `float32`/`float64` vectors of **any dimension `dim >= 1`** (transparently zero-padded to a multiple of `32`) to exact 15-bit `i16` integers written to a read-only `mmap` file on disk (`ExactStore::{Memory, Mmap, MmapPlusDelta}`).
2. **Compressed RAM layout (`436 bytes/doc` at 384-dim = `3.52×` smaller than `FP32`):**
   - Asymmetric blockwise `INT8` (`32` dims/block): `u8` codes + `i16` zero-point + `u16` step per block.
   - **One** `u32` whole-vector integer `L2` residual norm per document: `R_i = ceil(‖d_i - d̂_i‖₂)`.
3. **Pure-integer SIMD scan + Cauchy–Schwarz interval bounds:**
   - On Apple Silicon (`aarch64` NEON), widening `i16 × u8 → i32` MACs compute each document's midpoint score `val_i` without decoding `u8 → f32` (**~3× faster per core than `FAISS SQ8` on macOS ARM64**, where `FAISS SQ8` dequantizes `u8 -> f32`); on Linux `x86_64` (`ubuntu-latest` CI), the 4×-unrolled AVX-512BW/AVX2 kernels pass full SIMD parity + Lean differential tests and deliver **2.62×–2.75×** median `score_doc_blocks` (**1.94×–4.56×** `dot_i16_i16`) speedup over scalar in `divan` microbenchmarks.
   - One integer multiply `err_i = Q_l2 · R_i` gives a guaranteed interval `[val_i - err_i, val_i + err_i]` containing the true exact inner product (proved via Lagrange's identity in [`lean` (`Guard/TopK.lean`)](lean/Ultrafine/Guard/TopK.lean)).
4. **Verified Fishburn Interval-Order Top-`k` Trichotomy (`W_sure / B / L_sure`):**
   - Computes two thresholds: `tau` (`k`-th largest lower bound) and `sigma` (`(k+1)`-th largest upper bound), validating `count(lo >= tau) >= k` and `count(hi > sigma) <= k`.
   - **`W_sure` (`lo_i > sigma`):** Provably *inside* the true Top-`k` (**0 exact disk reads** needed when you only need the Top-`k` set for an LLM prompt!).
   - **`L_sure` (`hi_i < tau`):** Provably *outside* the true Top-`k` (**pruned** — ~99.4%–99.998% of the corpus!).
   - **`B` (boundary):** Only the ~13 straddling documents are read from the `mmap` file and re-scored in exact `i16` arithmetic.
5. **Formal Verification Chain (Zero Axioms):**
   - Every core mathematical and durability claim (`trackedDotL2_sound`, `asymBlockDot_eq`, `certifyTopK_winners_sound`, `certifyTopK_pruned_sound`, `checkpoint_sound`, `crash_prefix_sound`, `compact_replay_sound`) is proved in Lean 4 with **zero axioms** (no `propext`, no `Quot.sound`, no `Classical.choice`, no `Real`, no Mathlib — 109 audited symbols in [`AxiomCheck.lean`](lean/AxiomCheck.lean)).
   - The Rust engine is differential-tested bit-for-bit against the compiled Lean verifier (`ultrafine-guard --mode topk` and `--mode wal-replay`) in [`differential_lean.rs`](rust/tests/differential_lean.rs).

---

## 2. Honest Boundaries (What `ultrafine-vec` Is *Not*)

- **Single-node embedded library vs. distributed databases:** `main` (`v0.3.0`-dev) adds single-writer OS `.lock` mutual exclusion, `UFW1` WAL crash recovery with atomic `manifest.json` generation swaps, `UFP1` disk-backed payloads, streaming compaction, and opt-in `roaring::RoaringBitmap` + `BTreeMap` metadata indexes — while remaining a single-process embedded library with no distributed sharding, replication, or sparse/BM25 hybrid search.
- **Apple Silicon M5 macro-benchmark caveat:** Macro-benchmarks against FAISS/Qdrant/USearch were run on Apple M5 (high unified-memory bandwidth, wide caches, native widening NEON), which strongly favors bandwidth-bound `INT8` linear scans, while `faiss-cpu` on ARM64 lacks x86 AVX2/AVX-512 kernels. Our `x86_64` AVX-512BW/AVX2 kernels are natively verified and microbenchmarked in `ubuntu-latest` CI (see [`bench/results.md`](bench/results.md) §12.3), while end-to-end corpus comparisons against FAISS/Qdrant/USearch have not yet been run on `x86_64` servers. Cold-start `mmap` timings kept macOS page cache warm. The `10T` numbers predate D-032; benchmarks now pin every system to `--cores N` real cores (see [`bench/results.md`](bench/results.md) §1.1).
- **Not "100% RAG answer accuracy":** It guarantees **100% exact Top-`k` rank fidelity relative to exact `INT16` brute-force search** (`S_REF = 32767`). Against `FP32`, `ExactSet@10` is `99.0%–100.0%` on cosine corpora and `98.2%` (`99.82%` Recall@10) on `SIFT-1M` (`L2`).
- **Approximate HNSW & filtered search at `100k–1M+`:** On unfiltered `100k × 768d`, HNSW (`Qdrant`, `FAISS HNSW`) is ~`2×` faster than our 10-core exact scan (`0.46–0.51 ms` vs `0.86 ms`), and at `1M × 768d` HNSW is **`4×–15×` faster** (`0.85–3.15 ms` vs `13.48 ms`). In the historical `v0.2.0` macro-benchmark (`100k × 768d`, `1%` filter, prior to opt-in payload indexes), `VerifiedStore` evaluated unindexed JSON predicates on the fly in `1.173 ms/q` — slower than Qdrant's indexed payload filter (`0.41–0.46 ms/q`). On `main`, opt-in `create_payload_index` (`roaring` + `BTreeMap`) accelerates `10k × 384d` `1%`-filtered `VerifiedStore.search` from `3.704 ms` to **`23.29 µs` median** (**159.0× speedup**) with zero `payloads.bin` disk reads, while avoiding HNSW's tight-filter recall collapse (`56.1%` on `FAISS HNSW efS=64`).
- **`INT8`, not `INT4`:** Worst-case deterministic bounds hit the `√D` wall at 4-bit quantization (see [`bench/results.md`](bench/results.md)). We focus on `INT8-block32-asym`, where worst-case bounds prune 99.45%–99.999% of the corpus.

---

## 3. Quickstart Usage (Python `v0.3`-dev / `v0.2` API)

### Mutable `VerifiedStore` (WAL + `UFP1` Disk Payloads + Opt-In Payload Indexes + `FilterExpr`)
```python
import json
import numpy as np
from ultrafine_vec import VerifiedStore

with VerifiedStore.open_or_create(
    "docs",
    "./db",
    dim=384,
    metric="cosine",
    auto_persist=True,
    use_mmap=True,
    fsync_policy="batched",
    auto_compact_tombstone_ratio=0.35,
) as store:
    vecs = np.random.randn(4, 384).astype(np.float32)
    store.upsert(
        vecs,
        payloads=[{"tenant": "acme", "rank": i} for i in range(4)],
        ids=["d0", "d1", "d2", "d3"],
        doc_ids=["doc_a", "doc_a", "doc_b", "doc_c"],
    )

    # Opt-in roaring/BTreeMap payload indexes + partial object patch
    store.create_payload_index("tenant", "keyword")
    store.create_payload_index("rank", "integer")
    assert store.patch_payload("d0", {"rank": 99}) is True

    flt = json.dumps({"op": "eq", "key": "tenant", "value": "acme"})
    assert store.count(flt) >= 1
    hits, cert = store.search(vecs[0], k=2, filter_json=flt, dedup_by_doc_id=True)
    # Ties at the k-th exact score: cert.ties_beyond_k says how many were left out;
    # with_ties=True returns them all (max_results=N caps the total, N > k).
    hits, cert = store.search(vecs[0], k=2, with_ties=True, max_results=8)
    mmr_hits, _ = store.search_mmr(vecs[0], k=2, fetch_k=4, lambda_mult=0.5)
    print(store.stats()["total_pruned"], store.stats()["payload_disk_bytes"])
    store.snapshot("./db_backup")
```

**Threads.** A store's `threads=` (on every constructor) is its budget: `None` (default) uses
rayon's global pool, `1` runs every scan on the calling thread and never starts a thread
(safe to `fork()`), `n > 1` starts one pool of `n` threads for that store, once. `threads=` on
`search` / `search_batch` / `search_hybrid` / `search_mmr` caps one query's share (`1`:
inline, e.g. one query per worker thread). Results are bit-identical for every combination.
The GIL is released during every search.

**Receipts.** `search_with_receipt` returns `(hits, cert, receipt)`, where `receipt` is a JSON
string binding the search to the exact state it ran on: `seq` (last WAL op), `now_ms` (the TTL
instant), `state_hash`, a hash of the quantized query, the options, every hit's id and score
bits, the certificate, and a BLAKE3 `digest`. Anyone with the store directory and the query can
check it bit for bit, even after later writes:

```python
hits, cert, receipt = store.search_with_receipt(q, k=10)
# ... later, on a closed store or a copy of its directory:
assert VerifiedStore.verify_receipt_at("./db", receipt, q) == "valid"
```

`verify_receipt_at` reopens the store read-only at the receipt's `seq` with the clock frozen at
`now_ms`; history before the last checkpoint or compaction is gone, so keep a copy of the
directory for receipts you must verify later. `store.verify_receipt(receipt, q)` checks against
a live store that still holds the same state. The digest catches edits, not forgery: what a
receipt proves comes from re-running it against a `state_hash` you trust.

### Low-Level NumPy API (`VerifiedIndex`)
```python
from ultrafine_vec import VerifiedIndex

# embeddings: float32 array of shape (N, dim) for any dim >= 1
index = VerifiedIndex.from_numpy(embeddings, mmap_path="/path/to/corpus_exact.bin")

# Exact ranked Top-10 with exact INT16-ref scores (ties by id / slot asc)
# threads=None uses rayon's global pool; threads=1 runs on the calling thread
indices, scores, cert = index.search(query_vec, k=10, threads=None)

# Metadata-filtered certified exact search (by ID list or boolean mask)
allowed = np.array([0, 42, 107, 999], dtype=np.int64)
f_ids, f_scores, f_cert = index.search_filtered(query_vec, allowed, k=10)

# Persist compressed index (`index.ufv` in UFV3 format) + exact fallback (`exact_i16.bin`)
index.save("/path/to/saved_index")
reloaded = VerifiedIndex.load("/path/to/saved_index", mmap=True)
```

### Consumer Framework Integrations
See [`README.md`](README.md) for complete examples across:
- **LangChain:** `ultrafine_vec.integrations.langchain.{UltrafineVectorStore, UltrafineRetriever}` (`pip install "ultrafine-vec[langchain]"`) — passes **4/4** `RetrieversIntegrationTests` and **24/24** `VectorStoreIntegrationTests`.
- **LlamaIndex:** `ultrafine_vec.integrations.llamaindex.UltrafineLlamaIndexVectorStore` (`pip install "ultrafine-vec[llamaindex]"`) — `BasePydanticVectorStore` with `stores_text=True`, all 14 `FilterOperator`s, MMR, 1:N `ref_doc_id` delete cascade, and `VectorStoreIndex.as_retriever()`.
- **Mem0:** `ultrafine_vec.integrations.mem0.UltrafineMem0VectorStore` (`pip install "ultrafine-vec[mem0]"`) — full 11-method `VectorStoreBase` + `search_batch`, strict no-upsert `update`, auto-persist, enhanced filter dict, and `[0, 1]` score normalization.
- **Rig (Rust):** workspace crate `crates/rig-ultrafine` (`InsertDocuments`, `VectorStoreIndex`, blanket `Tool` / `DynamicSearchFilter` / `RetrieveAdapter`).

---

## 4. Verification & Community Checklist

- **Automated Workspace Gate:** `cargo xtask verify` runs `rustfmt`, `clippy -D warnings`, Lean 4 zero-axiom gate (109 symbols + 25 self-tests), `cargo-nextest` (including 10 `proptest` suites), `maturin develop --release`, and `pytest` (`115` offline contract tests; `4` network model tests run under `cargo xtask verify --full`). With `--coverage`, `cargo-llvm-cov` enforces `>= 99%` and measured **99.01%** Rust line coverage (`5,058` lines) and `pytest --cov-branch` measured **100.00%** Python stmt+branch coverage (`581` stmts / `188` branches); `cargo bench -p ultrafine-vec --bench microbench` runs `divan` kernel/trichotomy/`mmap`/metadata-index microbenchmarks.
- **CI:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `cargo xtask verify` and `divan` microbenchmarks natively on `ubuntu-latest` (`x86_64`) on `main` pushes.
- **Release Wheels:** [`.github/workflows/release.yml`](.github/workflows/release.yml) builds `manylinux` (`x86_64`, `aarch64`), `macos` (`arm64`), `windows` (`x86_64`), and `sdist` on `v*` tags.
