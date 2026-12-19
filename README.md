# ultrafine

[![Linux x86_64](https://img.shields.io/github/check-runs/mhcurylo/ultrafine/main?nameFilter=pipeline%20%2F%20verify-x86_64-linux&label=Linux%20x86_64)](https://github.com/mhcurylo/ultrafine/actions/workflows/ci.yml)
[![Linux aarch64](https://img.shields.io/github/check-runs/mhcurylo/ultrafine/main?nameFilter=pipeline%20%2F%20verify-aarch64-linux&label=Linux%20aarch64)](https://github.com/mhcurylo/ultrafine/actions/workflows/ci.yml)
[![Release (Linux + macOS)](https://img.shields.io/github/actions/workflow/status/mhcurylo/ultrafine/release.yml?label=Release%20%28Linux%20%2B%20macOS%29)](https://github.com/mhcurylo/ultrafine/actions/workflows/release.yml)

[![crates.io](https://img.shields.io/crates/v/ultrafine-vec.svg)](https://crates.io/crates/ultrafine-vec)
[![docs.rs](https://img.shields.io/docsrs/ultrafine-vec)](https://docs.rs/ultrafine-vec)
[![PyPI](https://img.shields.io/pypi/v/ultrafine-vec.svg)](https://pypi.org/project/ultrafine-vec/)
[![Rust >=1.89](https://img.shields.io/badge/rust-%3E%3D1.89-orange?logo=rust)](https://github.com/mhcurylo/ultrafine/blob/main/Cargo.toml)
[![Python >=3.11](https://img.shields.io/badge/python-%3E%3D3.11-3776AB?logo=python&logoColor=white)](https://github.com/mhcurylo/ultrafine/blob/main/python/pyproject.toml)
[![License: MIT](https://img.shields.io/github/license/mhcurylo/ultrafine)](https://github.com/mhcurylo/ultrafine/blob/main/LICENSE)
[![Rust coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmhcurylo%2Fultrafine%2Fbadges%2Frust.json)](https://github.com/mhcurylo/ultrafine/actions/workflows/ci.yml)
[![Python coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmhcurylo%2Fultrafine%2Fbadges%2Fpython.json)](https://github.com/mhcurylo/ultrafine/actions/workflows/ci.yml)
![AI: Claude/Gemini](https://img.shields.io/badge/AI-Claude%2FGemini-8A2BE2)

> The syntax is correct; the semantics is irrelevant. So it is with mathematics. It works.
>
> — Edward Nelson

An embedded vector database for exact, deterministic top-k search. Rust core, Python bindings.

Most vector databases trade exactness for speed with approximate indexes (HNSW, IVF). Results drift with thread scheduling, insertion order, and CPU.

ultrafine uses integer interval arithmetic to return the exact same top-k — bit for bit, for the same store, on every machine.

## How it works

Each vector is stored twice:

- in RAM: block-32 INT8 codes plus one integer error bound;
- on disk, memory-mapped: exact INT16 codes.

Search computes the error; it does not guess it:

1. Score every document on its INT8 codes.
2. Turn each score and error bound into an integer interval containing the exact INT16 score.
3. Reject any document whose interval lies entirely below the k-th best lower bound.
4. Rescore the survivors on their INT16 codes to get the exact top-k.

Across the benchmarks (5 thousand to 1 million documents, k=10), queries average 18–38 INT16 row reads (at most 70), skipping 99.07–99.98% of the corpus ([`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)). The result matches INT16 brute force; the pruning rule is proved in Lean 4 with zero axioms.

## Determinism

A deterministic retrieval engine gives you testability and auditability, confining uncertainty to other parts of the system.

Floats are converted once, at ingest and query preparation, into integers using only correctly rounded IEEE operations.

Everything else is integer arithmetic (except `search_mmr`, which reranks its candidate pool in deterministic `f64`), guaranteeing bit-identical results for:

- scores, ranking, thresholds, WAL replay, checkpoints, certificates, and `state_hash`;
- tie-breaking: exact-score ties break by id ascending (never insertion order), with dropped ties reported via `ties_beyond_k`;
- full tie classes: `with_ties=True` returns every document tied at the k-th INT16 score instead of cutting at `k`.

Across:

- all SIMD tiers (NEON, SDOT, i8mm, AVX2, AVX-512, scalar);
- batched, unbatched, filtered, single- and multithreaded queries;
- different CPU architectures and operating systems.

Verified in CI on Linux (`x86_64`, `aarch64`) and macOS (`arm64`, `x86_64`) against a golden hash, and differentially tested against a Lean 4 oracle.

Boundary: The embedding model and LLM live outside the deterministic boundary.

## Supported platforms

- Linux: `x86_64`, `aarch64`
- macOS: Apple Silicon (`arm64`), Intel (`x86_64`)
- Python: `>= 3.11` (prebuilt `abi3` wheels)
- Rust: `>= 1.89`
- Windows is not supported.

## Features

- `VerifiedStore` (collection with ids, payloads, and persistence) and `VerifiedIndex` (cosine-only raw index).
- Fixed metric per `VerifiedStore` (cosine, dot product, or L2), set at creation; any dimension; cosine-only MMR (`search_mmr`, deterministic `f64` rerank over `fetch_k` exact candidates).
- Pre-filtered top-k (`eq`, ranges, `in`, `and`/`or`/`not`) with keyword, integer, float, bool, and ISO datetime payload indexes.
- `cluster_by(field)`: compaction orders rows by one indexed payload field, so a filter on it (a tenant id) scans contiguous rows; results are unchanged.
- Exact sparse search (SPLADE, BM25 weights), exact reciprocal-rank fusion (`rrf_fuse`), and exact weighted hybrid scoring on cosine stores (`search_hybrid`: `w_dense·cos + w_sparse·sparse`).
- Write-ahead log with selectable fsync policy, crash recovery, checkpoints, snapshots, and hard-link backups.
- Read-only opens, point-in-time reads (`open_readonly(dir, at_seq=N)`), offline `verify_dir`, incremental `scrub`, and `ultrafine inspect DIR --verify`.
- TTL via `expires_at_ms`; paged export and bit-exact import (`list_page`, `upsert_exact`).
- Adapters for LangChain, LlamaIndex, Mem0, and Rig (`rig-ultrafine`).

## Install

### Python

```sh
pip install ultrafine-vec
# Optional framework adapters:
pip install "ultrafine-vec[langchain,llamaindex,mem0]"
```

Inspect or verify a store from the CLI:

```sh
ultrafine inspect ./db --verify
```

### Rust

```sh
cargo add ultrafine-vec
# Optional Rig integration:
cargo add rig-ultrafine
```

Building from source in a checkout requires stable Rust `>= 1.89` and Python `>= 3.11`:

```sh
cd python && maturin develop --release
```

## Quickstart

### Python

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

Sparse/hybrid search and framework adapters: [`PYTHON_LIBRARY.md`](https://github.com/mhcurylo/ultrafine/blob/main/PYTHON_LIBRARY.md).

### Rust

```rust
use serde_json::json;
use ultrafine_vec::{Metric, SearchOptions, UpsertRecord, VerifiedStore};

let store = VerifiedStore::in_memory(Some(3), Metric::Cosine)?;
let rec = |id: &str, v: Vec<f32>| UpsertRecord {
    id: Some(id.into()), doc_id: None, vector: v, payload: json!({}), sparse: None,
};
store.upsert(vec![rec("a", vec![1.0, 0.0, 0.0]), rec("b", vec![0.6, 0.8, 0.0])])?;
let res = store.search(&[1.0, 0.1, 0.0], &SearchOptions { k: 1, ..Default::default() })?;
assert_eq!(res.hits[0].id, "a");
println!("ties_beyond_k = {}", res.cert.ties_beyond_k);
```

Runnable as `cargo run --example readme_quickstart` in `rust/`.

The Rust API is the set of items exported at the crate root (`ultrafine_vec::*`); the modules are private.

## Format stability (`0.x`)

During `0.x`, on-disk store formats (`manifest.json`, `UFW1`, `UFV3`, `UFP1`, `UFD1`, `store_state.bin`, `UFS1`) may change between minor releases, and no migration tool ships (see [`DECISIONS.md` D-109](https://github.com/mhcurylo/ultrafine/blob/main/DECISIONS.md)). `0.3.1` opens stores written by `0.2.x`; `0.2.x` does not open a store that `0.3.1` has checkpointed into delta chunks. `list_page` and `upsert_exact` provide logical export and import.

## Limits

- Single node, single writer, local filesystems only (advisory file lock).
- Exact scan: O(n) — search cost grows linearly with the corpus. Around 100k vectors the fastest HNSW indexes are several times faster, and at 1M vectors 5–40× faster, trading away exactness and determinism.
- Results are exact relative to the INT16 reference vectors, not the original FP32 floats.
- Sparse search reads every posting of every query term, so cost grows linearly with the posting lists it touches.

## Repository

| Path | Contents |
| :--- | :--- |
| `rust/` | Pure Rust core crate `ultrafine-vec`, benchmarks, examples, and tests |
| `python/` | PyPI package `ultrafine-vec`, PyO3 bindings, framework adapters, and Python tests |
| `crates/rig-ultrafine/` | Rig adapter crate `rig-ultrafine` |
| `lean/` | Lean 4 zero-axiom proofs and the `ultrafine-guard` reference checker |
| `bench/` | Benchmarks against other engines ([`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)) |
| `xtask/` | `cargo xtask verify` (lint, proofs, tests; `--coverage`, `--full`) |

Design decisions: [`DECISIONS.md`](https://github.com/mhcurylo/ultrafine/blob/main/DECISIONS.md). Changelog: [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md). Security: [`SECURITY.md`](https://github.com/mhcurylo/ultrafine/blob/main/SECURITY.md). Contributing and agent rules: [`CONTRIBUTING.md`](https://github.com/mhcurylo/ultrafine/blob/main/CONTRIBUTING.md), [`AGENTS.md`](https://github.com/mhcurylo/ultrafine/blob/main/AGENTS.md).
