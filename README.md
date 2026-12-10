# Ultrafine (`ultrafine-vec` v0.2.0)

**Certified 100%-exact Top-`k` INT8 vector retrieval in SIMD Rust and Python, backed by a zero-axiom Lean 4 proof kernel — with native LangChain, LlamaIndex, Mem0, and Rig integrations.**

`ultrafine-vec` stores asymmetric block-32 `INT8` vectors plus a single whole-vector `L2` residual norm in RAM (**3.52× smaller** than `FP32`), keeps exact `INT16` reference vectors memory-mapped on disk (`mmap`), and uses a machine-checked Fishburn interval-order trichotomy (`W_sure / B / L_sure`) to guarantee **100.00% exact Top-`k` recall** relative to exact `INT16` brute-force search while pruning **99.4%–99.998%** of exact reads.

- **Feature inventory:** [`FEATURES.md`](FEATURES.md)
- **Python library guide:** [`PYTHON_LIBRARY.md`](PYTHON_LIBRARY.md)
- **Coding-agent operational guide:** [`AGENT.md`](AGENT.md)
- **Full benchmark tables & analysis:** [`bench/results.md`](bench/results.md)
- **Workspace guardrails & metatheory boundary:** [`INSTRUCTIONS.md`](INSTRUCTIONS.md)

---

## Headline Performance & Verified Parity (Apple M5, 10 cores, 16 GB RAM)

| Workload (`k = 10`) | `ultrafine-vec` (10T / 1T) | FAISS `IndexFlatIP` (10T / 1T) | FAISS `SQ8 + 3×` (10T / 1T) | Qdrant `exact` / `HNSW+INT8` | `sqlite-vec` / LanceDB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BEIR `scifact`** (5,183 × 384d) | **0.068 ms/q** (1T, 2.3 MB RAM, **13.4** reads) | 0.092 ms/q (8.0 MB) | 0.210 ms/q (30 reads) | 0.268 / 0.260 ms/q | 1.20 / 0.94 ms/q |
| **100k × 384d** (`bge-small` pert.) | **0.56 / 1.25 ms/q** (43.6 MB RAM, **13.8** reads) | 1.48 / 2.31 ms/q (154 MB) | 3.73 / 4.08 ms/q (30 reads) | — | 22.18 ms/q (`sqlite`) |
| **100k × 768d** (real arXiv InstructorXL) | **0.89 / 2.25 ms/q** (86.8 MB RAM, **26.2** reads) | 2.79 / 4.69 ms/q (307 MB) | 7.50 / 7.43 ms/q (30 reads) | 3.94 / **0.46** ms/q *(ANN)* | 25.36 ms/q (`LanceDB Flat`) |
| **100k × 1536d** (real DBpedia OpenAI-3) | **1.58 / 4.48 ms/q** (173.2 MB RAM, **5.7** reads) | 5.03 / 9.44 ms/q (614 MB) | 14.96 / 15.11 ms/q (30 reads) | — | — |
| **100k × 768d filtered (1%)** | **0.033 ms/q** (**30,746 QPS**, **100% Exact**) | 0.206 ms/q *(HNSW: 56–74% Rec)* | — | 0.281 / 0.258 ms/q | 23.57 ms/q (`LanceDB Flat`) |
| **1M × 384d** (`bge-small` pert.) | **4.71 / 12.52 ms/q** (436 MB RAM, **12.6** reads) | 12.08 / 23.53 ms/q (1,536 MB) | 37.00 / 36.99 ms/q (30 reads) | — | — |

### BEIR End-to-End Parity (`bench/run_beir_parity.py`, `BAAI/bge-small-en-v1.5`)
- **`scifact` (`N = 5,183`, `Q = 300`):** **100.00%** Top-10 fidelity vs `INT16-ref` for both `VerifiedIndex` and `VerifiedStore`, **0** false-safe certificates, **99.64%** pruning/read savings (`NDCG@10 = 0.7129`, `Recall@10 = 0.8362`, `P@1 = 0.6067`).
- **`nfcorpus` (`N = 3,633`, `Q = 323`):** **100.00%** Top-10 fidelity vs `INT16-ref` for both `VerifiedIndex` and `VerifiedStore`, **0** false-safe certificates, **99.45%** pruning/read savings (`NDCG@10 = 0.3455`, `Recall@10 = 0.1620`, `P@1 = 0.4427`).

### Honest Scope Boundaries
- `ultrafine-vec` guarantees **100.00% exact Top-`k` recall relative to `INT16` (`S_REF = 32767`) brute force**, eliminating quantization rank flips (`INT16` vs `FP32` differs only on `~10⁻⁵` boundary ties).
- On *unfiltered* `100k+` corpora, approximate HNSW (`FAISS HNSW-f32`, `Qdrant HNSW+INT8`) is ~`2×` faster than our 10-core exact scan, at the expense of `3.8×` more RAM or multi-second graph builds, non-exact recall, and recall collapse under tight metadata filters (`55.5%–74.3%` Recall@10 at `1%` selectivity vs `ultrafine-vec` `0.033 ms/q` at `100%` exactness).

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
| `rust/src/` | Core Rust crate (`ultrafine-vec` v0.2.0): `simd.rs` (NEON/AVX2/scalar), `engine.rs` (`VerifiedIndex`, `UFV2`/`UFV1`, `mmap`), `filter.rs` (`FilterExpr`), `store.rs` (`VerifiedStore`, `StoreManager`), `error.rs`, `py.rs` (PyO3/NumPy). |
| `rust/python/ultrafine_vec/` | Python package (`__init__.py`, `rag.py`) and optional consumer adapters under `integrations/{langchain,llamaindex,mem0}.py`. |
| `rust/tests/` | Rust component, persistence, filter, SIMD parity, and Lean differential tests + Python PyO3 & consumer contract suites (using checked-in `scifact_mini_bge` and `ufv_v1_golden` fixtures). |
| `crates/rig-ultrafine/` | Rig workspace crate (`InsertDocuments`, `VectorStoreIndex<Filter = Filter<Value>>`, blanket `Tool` / `DynamicSearchFilter` / `RetrieveAdapter`). |
| `xtask/` | Workspace verification runner (`cargo xtask verify [--coverage] [--full] [--local-st]`). |
| `bench/` | BEIR parity (`run_beir_parity.py`) and comparative benchmarks (`bench_compare_libs.py`, `bench_rust_dbs.py`, `bench_filtered.py`, `bench_highdim.py`, `results.md`). |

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
