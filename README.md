# Ultrafine (`ultrafine-vec` v0.2.0)

**INT8 vector retrieval in SIMD Rust and Python with exactness certified relative to `INT16` brute force via a zero-axiom Lean 4 proof kernel — with native LangChain, LlamaIndex, Mem0, and Rig integrations.**

`ultrafine-vec` stores asymmetric block-32 `INT8` vectors plus a single whole-vector `L2` residual norm in RAM (**3.52× smaller** than `FP32`), keeps exact `INT16` reference vectors memory-mapped on disk (`mmap`), and uses a machine-checked Fishburn interval-order trichotomy (`W_sure / B / L_sure`) to guarantee **100.00% exact Top-`k` recall relative to the `INT16` reference** while pruning **99.45%–99.999%** of exact reads.

- **Feature inventory:** [`FEATURES.md`](FEATURES.md)
- **Python library guide:** [`PYTHON_LIBRARY.md`](PYTHON_LIBRARY.md)
- **Coding-agent operational guide:** [`AGENT.md`](AGENT.md)
- **Full benchmark tables & analysis:** [`bench/results.md`](bench/results.md)
- **Workspace guardrails & metatheory boundary:** [`INSTRUCTIONS.md`](INSTRUCTIONS.md)

---

## Headline Performance & Verified Parity (Apple M5, 10 cores, 16 GB RAM)

Full v0.2 standalone Pareto curves, systems stress tests, consumer integrations, `divan` microbenchmarks, and `proptest`/Lean verification details are in [bench/results.md](bench/results.md) (charts in [bench/docs/charts/](bench/docs/charts/)).

| Workload (`k = 10`, real embeddings) | `ultrafine` (`10T / 1T`) | FAISS `IndexFlat` (`10T`) | FAISS `SQ8 + 3×` (`10T`) | Qdrant `HNSW+INT8 (3×)` / `exact` | USearch / `hnswlib` (`efS=64`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BEIR `scifact`** (`5,183 × 384d`) | **0.067 ms/q** (`1T`, 2.3 MB, **13.4** reads, `100%` ExRef) | 0.092 ms/q (8.0 MB) | 0.211 ms/q | 0.256 / 0.260 ms/q | 0.169 (`89%`) / 0.145 ms/q (`94%`) |
| **arXiv `100k × 768d`** (`Cosine`) | **0.858 / 2.421 ms/q** (86.8 MB, **26.2** reads, **`100%` ExFP**) | 2.687 ms/q (307.2 MB) | 7.496 ms/q | 0.513 (`99%`) / 4.178 ms/q | 0.801 (`92%`) / 0.876 ms/q (`89%`) |
| **DBpedia `100k × 1536d`** (`Cosine`) | **1.672 / 4.992 ms/q** (173.2 MB, **5.7** reads, **`100%` ExFP**) | 4.986 ms/q (614.4 MB) | 16.056 ms/q | 1.146 (`100%`) / 8.350 ms/q | 1.797 (`87%`) / 2.044 ms/q (`89%`) |
| **SIFT `1M × 128d`** (`L2`, Store) | **6.046 / 7.946 ms/q** (156.0 MB, **14.1** reads, `99.82%` Rec) | 9.302 ms/q (512.0 MB) | 9.154 ms/q *(raw 85.4%)* | 0.483 (`98.2%`) / — | — |
| **DBpedia `500k × 1536d`** (`Cosine`) | **7.409 / 22.335 ms/q** (866.0 MB, **5.6** reads, `99.5%` ExFP) | 23.809 ms/q (3,072 MB) | 74.204 ms/q (`99.5%`) | 3.360 (`95.0%`) / — | 1.545 (`81.5%`) / 1.615 ms/q (`87.0%`) |
| **arXiv `1M × 768d`** (`Cosine`) | **13.482 / 26.418 ms/q** (868.0 MB, **31.7** reads, `99.5%` ExFP) | 25.876 ms/q (3,072 MB) | 77.798 ms/q (`98.5%`) | 3.152 (`96.5%`) / — | 0.901 (`82.0%`) / 0.853 ms/q (`83.0%`) |
| **`100k × 768d` filtered (`1%`)** | **1.173 ms/q** (`1T` Store, **`99.8%` Rec**) | 0.043 ms/q (`Flat`) | 0.704 ms/q *(`HNSW`: **`56.1%`**)* | 0.457 / 0.414 ms/q (`100%`) | Chroma `181.1 ms` / LanceDB `Flat 27.1 ms` |

> **Hardware & Benchmark Caveats (Apple M5, Day-0 Embedded Library):** All timings above ran on Apple Silicon M5 (high unified-memory bandwidth + widening integer NEON instructions), where `faiss-cpu` lacks x86 AVX2/AVX-512 kernels and `FAISS SQ8` falls back to scalar `u8 -> f32` dequantization. Our `x86_64` AVX-512BW/AVX2 kernels compile with `0` clippy warnings (`--target x86_64-unknown-linux-gnu`) but are **not yet benchmarked on physical `x86_64` hardware**. Cold-start `mmap` timings kept macOS page cache warm.
>
> **Verification & Microbenchmarks:** Zero-axiom **Lean 4** proofs (`87` symbols, `21` self-tests) + `proptest` invariants (`7` suites) + `divan` microbenchmarks (**5.65×–6.76×** NEON kernel speedup vs scalar) + `llvm-cov` (**98.95%** Rust / **100%** Python line & branch) + `cargo xtask verify` (`114` offline contract tests passing; `4` network model tests deselected locally).
>
> **Framework Head-to-Head (`v0.2` real clients):** **LangChain** `50k × 768d` (`0.921 ms` 1%-filtered `100%` Rec vs LangChain `FAISS` default `fetch_k=20` post-filter `2.0%` Rec, or Python simulator `Qdrant local` `198.2 ms`; `0.568 ms` native MMR vs InMemory `491.95 ms`); **LlamaIndex** (`20×–93×` faster than `SimpleVectorStore` on 14 filter ops; `219 ms` vs `66,682 ms` `50k` cold start); **Mem0** (`7,533 ops/s` 8T churn vs Qdrant server `2,420 ops/s`, note Qdrant logged `2` client-side `httpx` thread-sharing errors); **Rig** (`348.9 µs` vs `12,748.8 µs` brute force at `50k × 384d`, **6.92×** smaller vector RAM).


### BEIR End-to-End Parity (`bench/run_beir_parity.py`, `BAAI/bge-small-en-v1.5`)
- **`scifact` (`N = 5,183`, `Q = 300`):** **100.00%** Top-10 fidelity vs `INT16-ref` for both `VerifiedIndex` and `VerifiedStore`, **0** false-safe certificates, **99.64%** pruning/read savings (`NDCG@10 = 0.7129`, `Recall@10 = 0.8362`, `P@1 = 0.6067`).
- **`nfcorpus` (`N = 3,633`, `Q = 323`):** **100.00%** Top-10 fidelity vs `INT16-ref` for both `VerifiedIndex` and `VerifiedStore`, **0** false-safe certificates, **99.45%** pruning/read savings (`NDCG@10 = 0.3455`, `Recall@10 = 0.1620`, `P@1 = 0.4427`).

### Honest Scope Boundaries
- **Day-0 embedded library vs. full databases:** `ultrafine-vec` (`v0.2.0`) is a single-process embedded library without distributed sharding, replication, WAL crash recovery (only atomic snapshot saves), or sparse/BM25 hybrid search.
- **`INT16` reference vs. `FP32`:** Lean 4 certifies **100.00% exact Top-`k` recall relative to `INT16` (`S_REF = 32767`) brute force**, eliminating `INT8` rank flips (`FP32` `ExactSet@10` is `99.0%–100.0%` on cosine corpora and `98.2%` / `99.82%` Recall@10 on `SIFT-1M` L2).
- **Where HNSW and indexed DBs win:** On *unfiltered* `100k–1M` corpora, approximate HNSW (`Qdrant`, `USearch`, `hnswlib`) is **`2×` faster at `100k`** and **`4×–15×` faster at `1M`** (`0.85–3.15 ms` vs `13.48 ms` for our `O(N)` exact scan) and scales logarithmically beyond `1M`. Under compound `1%` metadata filters on `100k × 768d`, raw `VerifiedIndex.search_filtered` (with pre-computed `allowed_ids`) hits `0.033 ms/q`, while `VerifiedStore` (evaluating JSON predicates on the fly) takes `1.173 ms/q` — slower than Qdrant's indexed payload filter (`0.41–0.46 ms/q`) and `FAISS IndexFlatIP + IDSelector` (`0.043 ms/q`), while avoiding HNSW's filter recall collapse (`56.1%` on `FAISS HNSW efS=64`).
- **Warm OS page cache on `mmap`:** Cold-start `mmap` timings cleared process RAM between runs, not the kernel buffer cache (`purge`), so page faults hit RAM rather than cold disk.

---

## Quickstarts

### 1. Python Core (`VerifiedStore` & `VerifiedIndex`)
```python
import json
import numpy as np
from ultrafine_vec import VerifiedIndex, VerifiedStore

# Arbitrary dim >= 1 (transparent block-32 zero-padding under the hood)
store = VerifiedStore(name="docs", metric="cosine", persist_dir="./db", auto_persist=True, use_mmap=True)
vecs = np.random.randn(4, 384).astype(np.float32)
store.upsert(
    vecs,
    payloads=[{"tenant": "acme", "year": 2025}, {"tenant": "beta", "year": 2024}, {"tenant": "acme", "year": 2026}, {"tenant": "acme", "year": 2023}],
    ids=["d0", "d1", "d2", "d3"],
    doc_ids=["parent_a", "parent_b", "parent_a", "parent_c"],
)

hits, cert = store.search(
    vecs[0],
    k=2,
    filter_json=json.dumps({"op": "and", "filters": [
        {"op": "eq", "key": "tenant", "value": "acme"},
        {"op": "gte", "key": "year", "value": 2025},
    ]}),
)
print(hits[0]["id"], hits[0]["score"], cert)

# Or raw NumPy exact-index API:
idx = VerifiedIndex.from_numpy(vecs, mmap_path="./exact_i16.bin")
ids, scores, cert = idx.search(vecs[0], k=2, ordered=True)
```

### 2. LangChain (`UltrafineVectorStore` & `UltrafineRetriever`)
```python
from langchain_community.embeddings import FastEmbedEmbeddings
from ultrafine_vec.integrations.langchain import UltrafineVectorStore

emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vs = UltrafineVectorStore.from_texts(
    ["Statins inhibit HMG-CoA reductase.", "CRISPR enables targeted DNA cleavage."],
    embedding=emb,
    metadatas=[{"topic": "cardio"}, {"topic": "genetics"}],
)
docs = vs.similarity_search("cholesterol lowering enzymes", k=1, filter={"topic": "cardio"})
mmr_docs = vs.max_marginal_relevance_search("biology", k=2, fetch_k=4, lambda_mult=0.5)
retriever = vs.as_retriever(search_type="similarity_score_threshold", search_kwargs={"k": 2, "score_threshold": 0.2})
```

### 3. LlamaIndex (`UltrafineLlamaIndexVectorStore`)
```python
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from ultrafine_vec.integrations.llamaindex import UltrafineLlamaIndexVectorStore

vs = UltrafineLlamaIndexVectorStore(collection_name="papers", persist_dir="./li_db", auto_persist=True)
ctx = StorageContext.from_defaults(vector_store=vs)
index = VectorStoreIndex([TextNode(text="...", metadata={"tenant": "acme"})], storage_context=ctx, embed_model=embed_model)

retriever = index.as_retriever(
    similarity_top_k=5,
    filters=MetadataFilters(filters=[MetadataFilter(key="tenant", value="acme")]),
)
```

### 4. Mem0 (`UltrafineMem0VectorStore`)
```python
from ultrafine_vec.integrations.mem0 import UltrafineMem0VectorStore

mem_vs = UltrafineMem0VectorStore(
    collection_name="memories",
    embedding_model_dims=384,
    path="./mem0_db",
    distance_strategy="cosine",
)
mem_vs.insert(vectors=[[...]], payloads=[{"user_id": "alice", "data": "Prefers Rust"}], ids=["m1"])
assert mem_vs.update("m1", payload={"user_id": "alice", "data": "Prefers Rust and Lean"}) is True
assert mem_vs.update("missing", payload={"data": "never-created"}) is False
results = mem_vs.search("", vectors=[...], top_k=5, filters={"user_id": "alice"})
```

### 5. Rig (`crates/rig-ultrafine`)
```rust
use rig_core::vector_store::{InsertDocuments, VectorStoreIndex, request::{Filter, VectorSearchRequest}};
use rig_ultrafine::UltrafineVectorStore;
use serde_json::json;
use ultrafine_vec::Metric;

let store = UltrafineVectorStore::in_memory("docs", Metric::Cosine, embedding_model)?;
store.insert_documents(embedded_docs).await?;
let req = VectorSearchRequest::builder()
    .query("cholesterol synthesis")
    .samples(5)
    .filter(Filter::eq("topic", json!("cardio")))
    .build();
let hits = store.top_n::<MyDoc>(req).await?;
```

---

## Repository Map

| Path | Role |
| :--- | :--- |
| `lean/` | Active zero-axiom Lean 4.36.0 proof kernel (`Ultrafine.TopKGuardrail`, `Ultrafine.AxiomCheck` with 87 clean symbols, `ultrafine-guard` CLI). |
| `rocq/` | Frozen Stage 1 M1–M3 Rocq 9.1.1 formalization (20/20 `Print Assumptions` clean). |
| `rust/src/` | Core Rust crate (`ultrafine-vec` v0.2.0): `simd.rs` (`NEON`/`AVX-512BW`/`AVX2`/scalar; `x86_64` compile-checked), `engine.rs` (`VerifiedIndex`, `UFV2`/`UFV1`, `mmap`), `filter.rs` (`FilterExpr`), `store.rs` (`VerifiedStore`, `StoreManager`), `error.rs`, `py.rs` (PyO3/NumPy). |
| `rust/python/ultrafine_vec/` | Python package (`__init__.py`, `rag.py`) and optional consumer adapters under `integrations/{langchain,llamaindex,mem0}.py`. |
| `rust/tests/` | Rust component, persistence, filter, SIMD parity, `proptest` invariants, and Lean differential tests + Python PyO3 & consumer contract suites (using checked-in `scifact_mini_bge` and `ufv_v1_golden` fixtures). |
| `crates/rig-ultrafine/` | Rig workspace crate (`InsertDocuments`, `VectorStoreIndex<Filter = Filter<Value>>`, blanket `Tool` / `DynamicSearchFilter` / `RetrieveAdapter`). |
| `xtask/` | Workspace verification runner (`cargo xtask verify [--coverage] [--full] [--local-st]`). |
| `bench/` | BEIR parity (`run_beir_parity.py`), v0.2 standalone/integration suites (`bench_standalone_*.py`, `bench_integrations_*.py`, `ci_smoke_bench.py`), chart generator (`plot_presentation.py` -> `docs/charts/`), and `results.md`. |

---

## Build & Verify

Everything is orchestrated through `cargo xtask` (no `Makefile` or `justfile` at root):

```sh
# Fast PR verification gate: fmt, clippy -D warnings, Lean 4 (87 zero-axiom symbols + 21 self-tests),
# Rust nextest suite, maturin wheel rebuild, and Python contract tests
cargo xtask verify

# Full coverage audit (>= 95% Rust & Python line/branch gate)
cargo xtask verify --coverage

# Full release gate: adds real FastEmbed tests (Python & Rig), isolated wheel E2E,
# cargo package --list, cargo publish --dry-run, and optional local PyTorch sentence-transformers
cargo xtask verify --full --local-st

# BEIR quality & exactness parity (scifact & nfcorpus)
.venv-test/bin/python bench/run_beir_parity.py --datasets scifact nfcorpus
```

Core Python wheel dependency stays strictly `numpy>=1.26`; framework integrations are isolated under `[project.optional-dependencies]` (`langchain`, `llamaindex`, `mem0`, `all`).
