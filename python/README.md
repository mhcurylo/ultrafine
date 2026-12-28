# ultrafine-vec

[![PyPI](https://img.shields.io/badge/PyPI-ultrafine--vec-3775A9?logo=pypi&logoColor=white)](https://pypi.org/project/ultrafine-vec/)
[![Python >=3.11](https://img.shields.io/badge/python-%3E%3D3.11-3776AB?logo=python&logoColor=white)](https://github.com/mhcurylo/ultrafine/blob/main/python/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/mhcurylo/ultrafine/blob/main/LICENSE)
![AI: Claude/Gemini](https://img.shields.io/badge/AI-Claude%2FGemini-8A2BE2)

A deterministic embedded vector database for Python, with a SIMD Rust core.

Most vector databases trade exactness for speed with approximate indexes (HNSW, IVF), so results can drift with insertion order, deletes, and compaction. A `VerifiedStore` returns the same ids, in the same order, with the same score bits, for the same records (ids included) and query, whatever the write history, thread count, batch size, or supported platform.

It scans INT8 codes in RAM and rescores the few candidates they cannot decide on INT16 vectors memory-mapped on disk. The top-k is exact relative to INT16 brute force, not to the original floats.

## Supported platforms

- Linux: `x86_64`, `aarch64`
- macOS: Apple Silicon (`arm64`), Intel (`x86_64`)
- Python: `>= 3.11` (prebuilt `abi3` wheels)
- Windows is not supported.

## Features

- `VerifiedStore`: ids, payloads, persistence; cosine, dot product, or L2.
- Pre-filtered top-k with payload indexes, exact at any selectivity; `cluster_by(field)` stores the rows of a tenant contiguously.
- Exact sparse search (SPLADE, BM25 weights), reciprocal-rank fusion (`rrf_fuse`), weighted hybrid scoring (`search_hybrid`), and MMR (`search_mmr`).
- Write-ahead log with selectable fsync policy, crash recovery, snapshots, and backups; `store.view()` for several reads of one version.
- Adapters for LangChain, LlamaIndex, and Mem0.

## Install

```sh
pip install ultrafine-vec
```

Optional framework adapters:

```sh
pip install "ultrafine-vec[langchain]"
pip install "ultrafine-vec[llamaindex]"
pip install "ultrafine-vec[mem0]"
pip install "ultrafine-vec[all]"
```

## Quickstart

```python
import numpy as np
from ultrafine_vec import FilterDict, VerifiedStore

vecs = np.random.randn(4, 384).astype(np.float32)

with VerifiedStore.open_or_create("./db", metric="cosine") as store:
    store.upsert(
        vecs,
        ids=[0, 1, 2, 3],
        payloads=[
            {"tenant": "acme", "year": 2025}, {"tenant": "beta", "year": 2024},
            {"tenant": "acme", "year": 2026}, {"tenant": "acme", "year": 2023},
        ],
    )
    store.create_payload_index("tenant", "keyword")
    filt: FilterDict = {"op": "and", "filters": [
        {"op": "eq", "key": "tenant", "value": "acme"},
        {"op": "gte", "key": "year", "value": 2025},
    ]}
    hits, cert = store.search(vecs[0], k=2, filter=filt)
    print([h["id"] for h in hits], cert.ties_beyond_k, store.state_hash().hex())
```

When several Python threads search one store at once, pass `threads=1` to `search` to keep the slowest calls short; the default is for one caller at a time.

Inspect or verify a persisted store from the command line:

```sh
ultrafine inspect ./db --verify
```

With LangChain (`pip install "ultrafine-vec[langchain]"`):

```python
from langchain_core.embeddings import DeterministicFakeEmbedding  # use your embedding model
from ultrafine_vec.integrations.langchain import UltrafineVectorStore

with UltrafineVectorStore(DeterministicFakeEmbedding(size=384), persist_directory="./langchain_db") as vs:
    vs.add_texts(["Refunds take five days.", "Shipping is free."], ids=["refunds", "shipping"])
    docs = vs.as_retriever(search_kwargs={"k": 1}).invoke("How long does a refund take?")
```

Full API, sparse/hybrid search, and adapter documentation: [`PYTHON_LIBRARY.md`](https://github.com/mhcurylo/ultrafine/blob/main/PYTHON_LIBRARY.md).

## Performance

arXiv 1M × 768, k = 10, one query at a time, p50 ms, ultrafine-vec 0.5.0rc1 (same code as 0.5.0). Cells read Intel Xeon 8581C, 4 threads / AMD EPYC 9B45, 4 threads / arm Axion, 8 threads:

| Engine | No filter | 1% filter | Index RAM | Exact |
| :--- | ---: | ---: | ---: | :--- |
| **ultrafine** | 12.7 / 16.5 / 4.07 | 0.255 / 0.157 / 0.197 | 880 MB | `INT16` |
| FAISS Flat | 107 / 70.1 / 35.3 | 1.17 / 0.802 / 1.96 | 3072 MB | `FP32` |
| Qdrant Edge 0.9 exact | 63.0 / 57.4 / 34.4 | 0.482 / 0.438 / 0.500 | 3840 MB | `FP32` |
| Qdrant Edge 0.9 HNSW+INT8 | 0.706 / 0.655 / 0.916 | 0.265 / 0.110 / 0.322 | 3840 MB | no |

- **Fewer bytes than other exact scans.** Without a filter an exact scan has to get every row from memory. ultrafine reads 880 bytes per row, an `FP32` scan 3,072; it is 3.5x to 8.7x faster than the two exact engines above. A batch shares one pass: 256 queries take 0.8 to 1.4 ms each.
- **No collapse under a filter.** A filter leaves fewer rows to scan, so the search gets faster, here 21x to 105x, and stays exact. A graph index can lose recall instead: that of FAISS HNSW (`efSearch=128`) falls from 0.99 to 0.65 with this filter. Qdrant Edge keeps its recall.
- **HNSW wins without a filter.** It visits a small part of the corpus and is 4x to 25x faster here.

One run per machine; `Index RAM` is computed. Batches, tenants, concurrent callers and other engines: [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md).

## Format stability (`0.x`)

During `0.x`, on-disk store formats may change between minor releases. A build refuses a version it does not read with `UnsupportedFormatError`, leaving the directory unchanged. `0.5.x` writes version 3 and also opens version 2 (`0.4.x`); its first checkpoint or compaction makes the store version 3, which `0.4.x` does not open. Stores written by `0.3.x` or earlier are not opened. A migration tool, `ultrafine-migrate` (`uvx ultrafine-migrate SRC DST` or `pip install ultrafine-migrate`), converts `0.2.x` and `0.3.x` stores, and directories that `VerifiedIndex.save` wrote in `0.4.x` or earlier. `list_page` and `upsert_exact` provide logical export and import.

## Limits

- Single node, single writer, local filesystems only (advisory file lock).
- Exact scan: search cost grows linearly with the corpus. From about 100k vectors, HNSW indexes are faster.
- Results are exact relative to the `INT16` reference vectors, not the original floats.
- Give records your own ids: with random ids, equal scores can come back in another order after a rebuild.

## Links

- Source & documentation: [github.com/mhcurylo/ultrafine](https://github.com/mhcurylo/ultrafine)
- Benchmarks: [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)
- Determinism: [`DETERMINISM.md`](https://github.com/mhcurylo/ultrafine/blob/main/DETERMINISM.md)
- Changelog: [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md)
- Issues: [github.com/mhcurylo/ultrafine/issues](https://github.com/mhcurylo/ultrafine/issues)
