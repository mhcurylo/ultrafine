# ultrafine

[![crates.io](https://img.shields.io/badge/crates.io-ultrafine--vec-e6822a?logo=rust)](https://crates.io/crates/ultrafine-vec)
[![PyPI](https://img.shields.io/badge/PyPI-ultrafine--vec-3775A9?logo=pypi&logoColor=white)](https://pypi.org/project/ultrafine-vec/)
[![docs.rs](https://img.shields.io/badge/docs.rs-ultrafine--vec-66c2a5?logo=docsdotrs)](https://docs.rs/ultrafine-vec)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/mhcurylo/ultrafine/blob/main/LICENSE)
![AI: Claude/Gemini](https://img.shields.io/badge/AI-Claude%2FGemini-8A2BE2)

> The syntax is correct; the semantics is irrelevant. So it is with mathematics. It works.
>
> — Edward Nelson

A deterministic embedded vector database. Rust core, Python bindings.

Most vector databases trade exactness for speed with approximate indexes (HNSW, IVF). Results can drift with insertion order, deletes, compaction, sharding, and execution details (threads, batching, CPU).

ultrafine returns the same ids, in the same order, with the same score bits, for the same records and query. How the records got there does not matter, nor do the thread count, the batch size or the CPU. The top-k is exact relative to `INT16` brute force.

## Why ultrafine

- **Built for tests and CI:** No Docker container or daemon to spin up. A 100k × 768 index builds in under two seconds on one thread and loads via `mmap`. Stores return bit-identical rankings on a developer's Mac and a Linux CI runner, and expose `state_hash()` for exact snapshot assertions.
- **Reproducible agent retrieval:** The same top-k for the same records, across rebuilds, delete/re-insert churn, compaction, thread counts, or batching—with `state_hash()` to verify store state.
- **Zero-tuning exact pre-filtered search:** No `M`, `ef_construct`, `hnsw_ef`, or `full_scan_threshold` cliffs to tune. Pre-filtered queries (such as per-tenant RAG with `cluster_by(field)`) are exact relative to the `INT16` reference at any selectivity.
- **Embedded Rust and local Rig:** `rig-ultrafine` runs in-process with no external server or `protoc` build, coalescing concurrent async `top_n` futures across CPU cores without blocking Tokio worker threads.
- **Low RAM, no graph to build:** Block-32 `INT8` codes live in RAM with exact `INT16` codes memory-mapped on disk—roughly 3.5× less index RAM than `FP32` flat scans. A 1M × 768 store with a payload index is built, saved and reopened in 10–14 s on one thread.
- **Exact hybrid search in one dependency:** Dense vector search, exact sparse search (SPLADE, BM25 weights), and exact integer Reciprocal Rank Fusion (`rrf_fuse`) in a single embedded store.

## That sounds great! Should I use ultrafine in production?

If you are feeling adventurous!

ultrafine-vec is a fresh, single-maintainer database built as an experiment in full AI codegen under tight mechanical constraints (zero-axiom Lean 4 proofs, brute-force oracles, cross-CPU determinism checks, good test coverage with prop tests).

It is a great fit for speeding up your test suite or running a low-memory store for a side project or local Rig setup.

If you do take it to production, give me a shout—I'm happy to fix bugs or build out a feature — just be ready to fork, because the bus factor here is 1.

## Install

### Python

```sh
pip install ultrafine-vec
# Optional framework adapters (`langchain`, `llamaindex`, `mem0`, or `all`):
pip install "ultrafine-vec[all]"
```

Inspect or verify a store from the CLI (pass `--at-seq N` for a point-in-time summary at WAL sequence `N`):

```sh
ultrafine inspect ./db --verify [--at-seq N]
```

### Rust

```sh
cargo add ultrafine-vec
# Optional Rig integration:
cargo add rig-ultrafine
```

Building from source in a checkout requires stable Rust `>= 1.90` and Python `>= 3.11`:

```sh
cd python && maturin develop --release
```

## Quickstart

### Python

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

Sparse/hybrid search and framework adapters: [`PYTHON_LIBRARY.md`](https://github.com/mhcurylo/ultrafine/blob/main/PYTHON_LIBRARY.md).

### Rust

```rust
use ultrafine_vec::{Metric, SearchOptions, UpsertRecord, VerifiedStore};

let store = VerifiedStore::in_memory(Some(3), Metric::Cosine)?;
store.upsert(vec![
    UpsertRecord::new(vec![1.0f32, 0.0, 0.0]).with_id(1),
    UpsertRecord::new(vec![0.6f32, 0.8, 0.0]).with_id(2),
])?;
let res = store.search(&[1.0f32, 0.1, 0.0], &SearchOptions::default().with_k(1))?;
assert_eq!(res.hits[0].id, 1.into());
println!("ties_beyond_k = {}", res.cert.ties_beyond_k);
```

Runnable as `cargo run --example readme_quickstart` in `rust/`.

The Rust API is the set of items exported at the crate root (`ultrafine_vec::*`); the modules are private.

## How it works

Each vector is stored twice:

- in RAM: block-32 `INT8` codes plus one integer error bound;
- on disk, memory-mapped: exact `INT16` codes.

Search computes the error; it does not guess it:

1. Score every document on its `INT8` codes.
2. Turn each score and error bound into an integer interval containing the exact `INT16` score.
3. Reject any document whose interval lies entirely below the k-th best lower bound.
4. Rescore the survivors on their `INT16` codes to get the exact top-k.

Across four corpora of 3.6 to 100 thousand documents (k = 10), queries average 18–38 `INT16` row reads and skip 99.07–99.98% of the corpus ([`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)). The result matches `INT16` brute force; the pruning rule is proved in Lean 4 with zero axioms.

## Determinism and history invariance

A deterministic retrieval engine gives you testability and auditability, confining uncertainty to other parts of the system.

Floats are converted once, at ingest and query preparation, into integers using only correctly rounded IEEE-754 operations. Scoring, pruning and ranking are integer arithmetic; `f64` scores are derived from the exact integers by fixed rounding, and `search_mmr` reranks its candidates in `f64` in a fixed order. For the same records, ids included, a `VerifiedStore` gives bit-identical:

- ids, order, scores, threshold decisions, search certificates, and `state_hash`;
- canonical tie-breaking in `VerifiedStore`: exact-score ties break by id ascending (never insertion order), with dropped ties reported via `ties_beyond_k`;
- full tie classes: `with_ties=True` returns every document tied at the k-th `INT16` score instead of cutting at k.

Across:

- insertion order, delete/re-insert churn, WAL replay, checkpoints, and compaction;
- sharding of a cosine store, when the top-k lists are merged by (score descending, id ascending);
- all SIMD tiers (NEON, SDOT, i8mm, AVX2, AVX-512, scalar);
- batched, unbatched, filtered, single- and multithreaded queries;
- different CPU architectures and operating systems.

### Replay determinism vs. history invariance

Self-agreement on arXiv 100k × 768, 1,000 distinct queries, k = 10 (ultrafine `0.5.0-rc.1`, Apple M5, one run; cells show `self_set@10 / self_ord@10`; `same hash`: both stores have the same `state_hash`, which `P4` cannot compare because its two shards stay separate):

| engine | P0 replay | P1t threads | P1q batch | P2 permute | P3pre churn | P3post compact | P4 shard |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ultrafine** | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 |
| FAISS Flat FP32 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 0.9961 | 1.0000 / 0.9990 | 1.0000 / 0.9990 | N/A | 1.0000 / 0.9990 |
| Qdrant Edge HNSW | 0.9999 / 0.9980 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9945 / 0.9540 | 0.9976 / 0.9790 | 0.9965 / 0.9720 | 0.9962 / 0.9700 |
| PDX `IndexPDXIVF` (`nprobe=ALL`) | 1.0000 / 1.0000 | N/A | N/A | 0.9967 / 0.9660 | 0.9999 / 0.9980 | 0.9999 / 0.9980 | 0.9971 / 0.9700 |

Pinning a seed gives **replay determinism** (`P0 = 1.0`, as in PDX), not **history invariance** (`P2`–`P4`): permuting or sharding the same vectors shifts 3.0–3.4% of PDX rankings and 3.0–4.6% of Qdrant Edge HNSW rankings, while FAISS Flat FP32 shifts rank order on near-duplicates under row reordering (`P2`–`P4`) and `Q=1` vs. `Q=256` BLAS `sgemm` rounding (`P1q`, 3–8 ULP). Full methodology, `scifact` results, and query-level diagnostics: [`DETERMINISM.md`](https://github.com/mhcurylo/ultrafine/blob/main/DETERMINISM.md).

CI compares searches with golden hashes on Linux `x86_64` and `aarch64`, and on macOS `arm64` before a release. macOS `x86_64` runs only the Python test suite, under Rosetta 2. The Rust engine is also tested against a Lean 4 reference checker.

**Boundary:** The embedding model and LLM are outside the guarantee. Give records your own ids: with random ids, equal scores can come back in another order after a rebuild. Expiry (TTL) depends on the clock. Results are exact relative to `INT16` brute force, not `f64` cosine (ingest `f32` → `INT16` quantization is slightly less precise than `FAISS Flat FP32` relative to `f64`).

## Benchmark highlights

All figures are those of `0.5.0-rc.1`, which has the same code as `0.5.0`, from one run per machine. Small gaps are not significant. Full results: [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md).

Where ultrafine is slow, at 1M vectors:

- **Unfiltered search against HNSW.** Every query scans the whole corpus. HNSW is 2.6x to 25x faster for one query in the table below, and up to 141x faster on one core (zvec, Intel).
- **One tenant's rows scattered over the store.** Without `cluster_by`, Qdrant Edge exact is 1.1x to 1.2x faster in three of the 15 tenant searches (1,024 rows on AMD, 4,096 on Intel and arm), and its HNSW is up to 2.4x faster.
- **Many Python callers with default threads.** See [Concurrent callers in Python](#concurrent-callers-in-python).

Where it is fast, at 1M vectors:

- **Unfiltered search against other exact scans** (FAISS Flat, Qdrant, Qdrant Edge). Every exact scan has to get all rows from memory: ultrafine reads 880 bytes per row, an `FP32` scan 3,072, and a batch shares one pass. It is 3.5x (Qdrant Edge, AMD) to 14x (Qdrant, arm) faster for one query, 4.9x (Qdrant Edge, AMD) to 37x (Qdrant, arm) in batches of 8, and 2.7x (FAISS Flat, arm) to 20x (Qdrant Edge, arm) in batches of 256. The tables below have the times.
- **No collapse under a filter.** A filter leaves fewer rows to scan, so a search gets faster and stays exact: 21x to 105x faster with the 1% filter than without. A graph index can lose recall instead: that of FAISS HNSW (`efSearch=128`) falls from 0.99 to 0.65 with this filter. Qdrant and zvec keep theirs.
- **Filtered search.** With a 1% filter over scattered rows it is 1.9x to 10x faster than those exact scans for one query and 3.3x to 15x in batches. Qdrant Edge HNSW is 1.4x faster for one query on AMD, level on Intel and 1.6x slower on arm; in batches it is 1.7x to 5.4x slower.
- **Tenants after `cluster_by`.** For tenants of 256 to 65k rows it is 1.5x to 6.3x faster than Qdrant Edge exact.

ultrafine 0.5.0-rc.1, arXiv 1M × 768, k = 10, one query at a time, p50 ms, warm page cache. `Index RAM` is computed, not measured:

| Workload | Engine | Intel Xeon 8581C, 4 threads | AMD EPYC 9B45, 4 threads | arm Axion, 8 threads | Index RAM | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Unfiltered | **ultrafine** | 12.7 | 16.5 | 4.07 | 880 MB | `INT16` |
| | FAISS Flat | 107 | 70.1 | 35.3 | 3072 MB | `FP32` |
| | Qdrant 1.20 exact | 77.6 | 61.0 | 55.4 | 3840 MB | `FP32` |
| | Qdrant Edge 0.9 exact | 63.0 | 57.4 | 34.4 | 3840 MB | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 1.79 | 1.22 | 1.54 | 3840 MB | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.706 | 0.655 | 0.916 | 3840 MB | no |
| 1% filter | **ultrafine** | 0.255 | 0.157 | 0.197 | 880 MB | `INT16` |
| | FAISS Flat | 1.17 | 0.802 | 1.96 | 3072 MB | `FP32` |
| | Qdrant 1.20 exact | 1.29 | 1.07 | 1.50 | 3840 MB | `FP32` |
| | Qdrant Edge 0.9 exact | 0.482 | 0.438 | 0.500 | 3840 MB | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 0.870 | 0.471 | 1.06 | 3840 MB | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.265 | 0.110 | 0.322 | 3840 MB | no |

### 0.5.0-rc.1 against 0.4.1

Speed of 0.5.0-rc.1 relative to 0.4.1 (2.0x: half the time), arXiv 1M × 768, k = 10, p50. Both versions were built and run on the same machine; 4 threads on Intel and AMD, 8 on arm:

| Workload | Threads | Intel | AMD | arm |
| :--- | :--- | ---: | ---: | ---: |
| 1% filter, one query | 1 | 5.8x | 10.7x | 6.4x |
| | all | 3.4x | 8.0x | 3.3x |
| 1% filter, batches of 8 | all | 3.3x | 4.9x | 2.6x |
| Tenant of 4k scattered rows, one query | all | 9.8x | 6.7x | 5.2x |
| Tenant of 65k scattered rows, one query | all | 7.7x | 5.5x | 3.8x |
| Unfiltered, one query | 1 | 1.01x | 1.07x | 1.35x |
| | all | 0.97x | 1.02x | 1.25x |
| Unfiltered, batches of 8 | all | 1.12x | 0.99x | 1.17x |
| Unfiltered, batches of 256 | all | 1.19x | 1.31x | 1.18x |
| Unfiltered, one caller per core | all | 0.96x | 1.02x | 1.26x |

Where 0.5.0-rc.1 is slower at 1M rows: one unfiltered query on Intel with all cores (1% to 3%; 3% to 5% with one caller per core), and unfiltered batches of 8 on AMD (1% to 2%). [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md) lists slower cases of other dimensions and CPUs. All 78 searches: [`bench/report-0.5.0.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/report-0.5.0.md).

### Batching

A single unfiltered query (Q = 1) reads all `INT8` codes from memory. Batching (`search_batch` or concurrent `rig-ultrafine` `top_n` calls) scores multiple queries against the same `INT8` codes while they are in L1/L2 cache:

- **ultrafine:** One pass over the `INT8` codes serves the whole batch. On arXiv 1M, unfiltered, all cores, going from one query at a time to batches of 8 raises QPS from 79 to 460 on Intel, 61 to 413 on AMD and 244 to 949 on arm; batches of 256 reach 700, 1,230 and 1,004.
- **FAISS Flat at large batches (Q ≥ 256 at d = 768):** It dispatches to BLAS `sgemm` (`n_q · d ≥ 128,000`) with full `FP32` RAM and the `P1q` batch rounding drift documented in [`DETERMINISM.md`](https://github.com/mhcurylo/ultrafine/blob/main/DETERMINISM.md).

ultrafine 0.5.0-rc.1, arXiv 1M × 768, k = 10, batches of 8 and 256 queries, ms per query. The 1% filter allows every 100th row and is shared by the batch:

| Workload | Engine | Intel Xeon 8581C, 4 threads | AMD EPYC 9B45, 4 threads | arm Axion, 8 threads | Exact |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Unfiltered, batches of 8 | **ultrafine** | 2.17 | 2.42 | 1.05 | `INT16` |
| | FAISS Flat | 20.5 | 12.7 | 5.90 | `FP32` |
| | Qdrant 1.20 exact | 23.8 | 14.1 | 39.2 | `FP32` |
| | Qdrant Edge 0.9 exact | 19.8 | 12.0 | 22.9 | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 1.14 | 1.09 | 1.35 | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.677 | 0.680 | 0.825 | no |
| | zvec 0.9 HNSW+INT8 | 0.130 | 0.094 | 0.116 | no |
| Unfiltered, batches of 256 | **ultrafine** | 1.43 | 0.813 | 0.996 | `INT16` |
| | FAISS Flat | 9.16 | 7.35 | 2.64 | `FP32` |
| | Qdrant 1.20 exact | 16.2 | 12.3 | 12.7 | `FP32` |
| | Qdrant Edge 0.9 exact | 13.9 | 10.5 | 20.2 | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 0.909 | 0.891 | 0.632 | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.649 | 0.661 | 0.785 | no |
| | zvec 0.9 HNSW+INT8 | 0.105 | 0.084 | 0.088 | no |
| 1% filter, batches of 8 | **ultrafine** | 0.060 | 0.044 | 0.059 | `INT16` |
| | FAISS Flat | 0.869 | 0.669 | 0.403 | `FP32` |
| | Qdrant 1.20 exact | 0.623 | 0.524 | 0.864 | `FP32` |
| | Qdrant Edge 0.9 exact | 0.198 | 0.173 | 0.312 | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 0.459 | 0.380 | 0.691 | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.104 | 0.088 | 0.188 | no |
| | zvec 0.9 HNSW+INT8 | 0.423 | 0.236 | 0.231 | no |
| 1% filter, batches of 256 | **ultrafine** | 0.032 | 0.027 | 0.030 | `INT16` |
| | FAISS Flat | 0.379 | 0.297 | 0.216 | `FP32` |
| | Qdrant 1.20 exact | 0.433 | 0.391 | 0.453 | `FP32` |
| | Qdrant Edge 0.9 exact | 0.158 | 0.134 | 0.240 | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 0.350 | 0.338 | 0.416 | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.078 | 0.068 | 0.163 | no |
| | zvec 0.9 HNSW+INT8 | 0.425 | 0.234 | 0.230 | no |

### Rig

`rig-ultrafine` 0.5.0-rc.1 against `rig-qdrant` 0.47 with a local Qdrant 1.20 server, arXiv 100k × 768, k = 10. `rig-ultrafine` runs in the process and batches concurrent unfiltered queries; `rig-qdrant` calls the server over gRPC. Cells read Intel / AMD / arm:

| Workload | Engine | p50 ms, 1 request | p50 ms, 8 requests | p99 ms, 8 requests | QPS, 8 requests | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Unfiltered | **`rig-ultrafine`** | 0.927 / 1.28 / 0.523 | 2.15 / 2.94 / 1.62 | 3.04 / 4.31 / 2.07 | 3,704 / 2,769 / 4,858 | `INT16` |
| | `rig-qdrant` exact | 23.3 / 7.73 / 8.96 | 51.2 / 30.5 / 15.0 | 77.1 / 49.9 / 23.7 | 156 / 263 / 520 | `FP32` |
| | `rig-qdrant` HNSW+INT8 | 0.599 / 0.449 / 0.808 | 1.41 / 1.06 / 1.66 | 3.06 / 2.39 / 3.49 | 5,348 / 7,086 / 4,538 | no |
| 10% filter | **`rig-ultrafine`** | 0.237 / 0.143 / 0.216 | 0.662 / 0.534 / 0.658 | 1.35 / 1.16 / 1.12 | 11,764 / 14,105 / 12,664 | `INT16` |
| | `rig-qdrant` exact | 2.50 / 1.68 / 2.10 | 5.51 / 3.90 / 3.74 | 9.93 / 7.98 / 6.80 | 1,421 / 1,972 / 2,076 | `FP32` |
| | `rig-qdrant` HNSW+INT8 | 0.578 / 0.390 / 0.706 | 1.22 / 0.892 / 1.45 | 2.62 / 1.99 / 3.01 | 6,137 / 8,400 / 5,191 | no |
| 1% filter | **`rig-ultrafine`** | 0.086 / 0.054 / 0.105 | 0.221 / 0.164 / 0.246 | 0.431 / 0.313 / 0.417 | 34,837 / 47,006 / 32,156 | `INT16` |
| | `rig-qdrant` exact | 0.416 / 0.159 / 0.416 | 0.812 / 0.410 / 0.752 | 1.79 / 0.925 / 1.48 | 9,194 / 18,020 / 10,024 | `FP32` |
| | `rig-qdrant` HNSW+INT8 | 0.263 / 0.125 / 0.331 | 0.529 / 0.298 / 0.593 | 1.19 / 0.699 / 1.19 | 14,004 / 24,459 / 12,711 | no |

At 8 requests without a filter, `rig-ultrafine` serves 9.3x to 24x the QPS of `rig-qdrant` exact. HNSW serves 1.4x the QPS of `rig-ultrafine` on Intel and 2.6x on AMD; on arm `rig-ultrafine` serves 1.07x as many. With a 10% filter `rig-ultrafine` serves 1.7x to 2.4x the QPS of HNSW, with a 1% filter 1.9x to 2.5x; against `rig-qdrant` exact it is 6.1x to 8.3x and 2.6x to 3.8x.

### Concurrent callers in Python

When several Python threads search one store at once, pass `threads=1` to `search` to keep the slowest calls short. The default is for one caller: it fans a scan of 8,192 or more candidates out over a pool that all callers share, and a call can wait for the scans of others. `threads=1` costs about 10% of the throughput on Intel and arm and doubles it on AMD. arXiv 1M × 768, unfiltered, one caller per core, Intel / AMD / arm:

| `threads` | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| `1` | 55.9 / 32.3 / 34.8 | 59.9 / 39.0 / 35.3 | 71 / 122 / 230 |
| default | 36.9 / 49.5 / 11.9 | 238 / 282 / 312 | 80 / 61 / 256 |

## Supported platforms

- Linux: `x86_64`, `aarch64`
- macOS: Apple Silicon (`arm64`), Intel (`x86_64`)
- Python: `>= 3.11` (prebuilt `abi3` wheels)
- CPU: `x86_64` with AVX2, better with AVX-512 (`avx512f`, `avx512bw` and `avx512vl`; fastest with `avx512vnni`), or any `aarch64`, better with `dotprod` and `i8mm`. The best set is chosen at run time and the results are the same on all; an `x86_64` CPU without AVX2 runs scalar code, which is much slower.
- Rust: `>= 1.90`; `rig-ultrafine` needs `>= 1.97.1`, as `rig-core` does
- Windows is not supported.

## Features

- `VerifiedStore`: a collection with ids, payloads, and persistence; in Rust, `StoreManager` manages multiple named collections under one directory and shared `ThreadBudget`.
- Fixed metric per `VerifiedStore` (cosine, dot product, or L2), set at creation; any dimension; cosine-only MMR (`search_mmr`, deterministic `f64` rerank over `fetch_k` exact candidates).
- Pre-filtered top-k (`eq`, ranges, `in`, `and`/`or`/`not`) with keyword, integer, float, bool, and ISO datetime payload indexes.
- `cluster_by(field)`: compaction orders rows by one indexed payload field, so a filter on it (a tenant id) scans contiguous rows; results are unchanged.
- Exact sparse search (SPLADE, BM25 weights), exact reciprocal-rank fusion (`rrf_fuse`), and exact weighted hybrid scoring on cosine stores (`search_hybrid`: `w_dense · cos + w_sparse · sparse`).
- `store.view()`: several reads (dense, sparse, `get_many`) of one version while writers continue.
- Write-ahead log with selectable fsync policy, crash recovery, checkpoints, snapshots, and hard-link backups.
- Read-only opens, point-in-time reads (`open_readonly(dir, at_seq=N)`), offline `verify_dir`, incremental `scrub`, and `ultrafine inspect DIR --verify [--at-seq N]`.
- Record ids are 16 bytes: a `u64` or a UUID. `record_id_from_name` (Rust `RecordId::from_name`) maps any other name to a UUIDv5.
- TTL via `expires_at_ms`; paged export and bit-exact import (`list_page`, `upsert_exact`).
- Adapters for LangChain, LlamaIndex, Mem0, and Rig (`rig-ultrafine`).

## Format stability (`0.x`)

During `0.x`, on-disk store formats may change between minor releases. A build refuses a version it does not read with `UnsupportedFormat` (Python `UnsupportedFormatError`), leaving the directory unchanged. `0.5.0` writes version 3 and also opens version 2 (`0.4.x`); its first checkpoint or compaction makes the store version 3, which `0.4.x` does not open. Stores written by `0.3.x` or earlier are not opened. A migration tool, `ultrafine-migrate` (`uvx ultrafine-migrate SRC DST`, `pip install ultrafine-migrate` or `cargo install --locked ultrafine-migrate`), converts `0.2.x` and `0.3.x` stores, and directories that `VerifiedIndex.save` wrote in `0.4.x` or earlier. `list_page` and `upsert_exact` provide logical export and import.

## Limits

- Single node, single writer, local filesystems only (advisory file lock).
- Exact scan: O(n) — search cost grows linearly with the corpus. For one unfiltered query on arXiv (`d = 768`), HNSW is 1.4 to 13 times faster at 100k vectors (Qdrant Edge, zvec) and 2.6 to 141 times faster at 1M (Qdrant, Qdrant Edge, zvec), depending on the engine, CPU and thread count.
- Results are exact relative to the `INT16` reference vectors, not the original `FP32` floats.
- Sparse search reads every posting of every query term, so cost grows linearly with the posting lists it touches.

## Development methodology

ultrafine started from attempts to formalize basic intuitions behind Brian Rotman's ultrafinitist arithmetic (the `blurLt` Lean 4 toy model, kept in the repo as a fossil) and asking AI, 'what is it good for?'.

The engine uses Fishburn interval orders and integer Cauchy–Schwarz bounds to prove that pruning INT8 candidates cannot drop an exact INT16 top-k result. All Lean 4 proofs live in zero-axiom `Nat`/`Int` rather than `ℝ`. They are about models of the algorithms, not the Rust code itself: tests connect the two.

Unsafe SIMD kernels are property-tested against scalar code, and the engine is differentially tested against the compiled Lean 4 oracle (`ultrafine-guard`), alongside component tests. There are no mocked unit tests for core behavior, as LLM-written mocks are slop.

Everything—specs, proofs, code, tests and most of the documentation—is AI-generated under these constraints. Before releases, an uncanny number of adversarial LLM reviews are run against the code, tests and benchmark results.

API decisions are led by the frameworks' own contract test suites, strict typing and human taste.

Determinism is verified across platforms by component tests via golden hashes.

Design decisions—marked `PROPOSED | ACCEPTED | IMPLEMENTED | TABLED | KILLED | REJECTED`—live in an append-only log in [DECISIONS.md](https://github.com/mhcurylo/ultrafine/blob/main/DECISIONS.md) to keep memory of why things are how they are, and why other things are not.

Most of the branches behind killed experiments are kept in the repo for documentation.

The benches are kept as fair as humanly possible, but god, is benchmarking hard.

## Repository

| Path | Contents |
| :--- | :--- |
| `rust/` | Pure Rust core crate `ultrafine-vec`, benchmarks, examples, and tests |
| `python/` | PyPI package `ultrafine-vec`, PyO3 bindings, framework adapters, and Python tests |
| `crates/rig-ultrafine/` | Rig adapter crate `rig-ultrafine` |
| `lean/` | Lean 4 zero-axiom proofs and the `ultrafine-guard` reference checker |
| `bench/` | Benchmarks against other engines ([`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md), [`DETERMINISM.md`](https://github.com/mhcurylo/ultrafine/blob/main/DETERMINISM.md)) |
| `xtask/` | `cargo xtask verify` (lint, proofs, tests; `--coverage`, `--full`, `--prerelease`), `cargo xtask test` (Rust tests only) |

Design decisions: [`DECISIONS.md`](https://github.com/mhcurylo/ultrafine/blob/main/DECISIONS.md). Changelog: [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md). Security: [`SECURITY.md`](https://github.com/mhcurylo/ultrafine/blob/main/SECURITY.md). Contributing and agent rules: [`CONTRIBUTING.md`](https://github.com/mhcurylo/ultrafine/blob/main/CONTRIBUTING.md), [`AGENTS.md`](https://github.com/mhcurylo/ultrafine/blob/main/AGENTS.md).
