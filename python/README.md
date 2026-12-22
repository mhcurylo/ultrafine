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

Inspect or verify a persisted store from the command line:

```sh
ultrafine inspect ./db --verify
```

Full API, sparse/hybrid search, and adapter documentation: [`PYTHON_LIBRARY.md`](https://github.com/mhcurylo/ultrafine/blob/main/PYTHON_LIBRARY.md).

## Format stability (`0.x`)

During `0.x`, on-disk store formats may change between minor releases, and a release that changes the format ships a tool that converts stores of the previous one. A build opens one format version and refuses any other with `UnsupportedFormatError`, leaving the directory unchanged; `0.4.0` writes version 2 and does not open stores written by `0.3.x` or earlier. [`ultrafine-migrate`](https://github.com/mhcurylo/ultrafine/tree/main/crates/ultrafine-migrate) converts those (`cargo install --git https://github.com/mhcurylo/ultrafine --tag v0.4.0 ultrafine-migrate`, then `ultrafine-migrate SRC DST`); it leaves `SRC` unchanged and compares every record. `VerifiedIndex` directories from `0.3.x` still load. `list_page` and `upsert_exact` provide logical export and import.

## Links

- Source & documentation: [github.com/mhcurylo/ultrafine](https://github.com/mhcurylo/ultrafine)
- Benchmarks: [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)
- Changelog: [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md)
- Issues: [github.com/mhcurylo/ultrafine/issues](https://github.com/mhcurylo/ultrafine/issues)
