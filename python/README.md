# ultrafine-vec

[![PyPI](https://img.shields.io/pypi/v/ultrafine-vec.svg)](https://pypi.org/project/ultrafine-vec/)
[![Python >=3.11](https://img.shields.io/badge/python-%3E%3D3.11-3776AB?logo=python&logoColor=white)](https://github.com/mhcurylo/ultrafine/blob/main/python/pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/mhcurylo/ultrafine/ci.yml?branch=main&label=CI)](https://github.com/mhcurylo/ultrafine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/mhcurylo/ultrafine)](https://github.com/mhcurylo/ultrafine/blob/main/LICENSE)
[![Python coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmhcurylo%2Fultrafine%2Fbadges%2Fpython.json)](https://github.com/mhcurylo/ultrafine/actions/workflows/ci.yml)
![AI: Claude/Gemini](https://img.shields.io/badge/AI-Claude%2FGemini-8A2BE2)

An embedded vector database for exact, deterministic top-k search in Python, backed by a SIMD Rust core and zero-axiom Lean 4 interval-order proofs.

Most vector databases trade exactness for speed with approximate indexes (HNSW, IVF), so results drift with thread scheduling, insertion order, and CPU. `ultrafine-vec` stores block-32 INT8 codes in RAM alongside exact INT16 vectors memory-mapped on disk, computes deterministic integer interval bounds, and returns the exact same top-k relative to INT16 brute force — bit for bit on every supported machine.

## Supported platforms

- Linux: `x86_64`, `aarch64`
- macOS: Apple Silicon (`arm64`), Intel (`x86_64`)
- Python: `>= 3.11` (prebuilt `abi3` wheels)
- Windows is not supported.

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
import json
import numpy as np
from ultrafine_vec import VerifiedStore

vecs = np.random.randn(4, 384).astype(np.float32)

with VerifiedStore.open_or_create("docs", "./db", metric="cosine") as store:
    store.upsert(
        vecs,
        ids=["d0", "d1", "d2", "d3"],
        payloads=[
            {"tenant": "acme", "year": 2025}, {"tenant": "beta", "year": 2024},
            {"tenant": "acme", "year": 2026}, {"tenant": "acme", "year": 2023},
        ],
    )
    store.create_payload_index("tenant", "keyword")
    filt = json.dumps({"op": "and", "filters": [
        {"op": "eq", "key": "tenant", "value": "acme"},
        {"op": "gte", "key": "year", "value": 2025},
    ]})
    hits, cert = store.search(vecs[0], k=2, filter_json=filt)
    print([h["id"] for h in hits], cert.ties_beyond_k, store.state_hash().hex())
```

Inspect or verify a persisted store from the command line:

```sh
ultrafine inspect ./db --verify
```

Full API, sparse/hybrid search, and adapter documentation: [`PYTHON_LIBRARY.md`](https://github.com/mhcurylo/ultrafine/blob/main/PYTHON_LIBRARY.md).

## Format stability (`0.x`)

During `0.x`, on-disk store formats (`manifest.json`, `UFW1`, `UFV3`, `UFP1`, `UFD1`, `store_state.bin`, `UFS1`) may change between minor releases, and no migration tool ships (see [`DECISIONS.md` D-109](https://github.com/mhcurylo/ultrafine/blob/main/DECISIONS.md)). `0.3.1` opens stores written by `0.2.x`; `0.2.x` does not open a store that `0.3.1` has checkpointed into delta chunks. `list_page` and `upsert_exact` provide logical export and import.

## Links

- Source & documentation: [github.com/mhcurylo/ultrafine](https://github.com/mhcurylo/ultrafine)
- Benchmarks: [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)
- Changelog: [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md)
- Issues: [github.com/mhcurylo/ultrafine/issues](https://github.com/mhcurylo/ultrafine/issues)
