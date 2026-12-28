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
- **Low RAM, no graph to build:** Block-32 `INT8` codes live in RAM with exact `INT16` codes memory-mapped on disk—roughly 3.5× less index RAM than `FP32` flat scans. A 1M × 768 store with a payload index is built, saved and reopened in 15–28 s on one thread.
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

Self-agreement on arXiv 100k × 768, 1,000 distinct queries, k = 10 (ultrafine `0.4.1`, Apple M5, one run; cells show `self_set@10 / self_ord@10`; `same hash`: both stores have the same `state_hash`, which `P4` cannot compare because its two shards stay separate):

| engine | P0 replay | P1t threads | P1q batch | P2 permute | P3pre churn | P3post compact | P4 shard |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ultrafine** | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 |
| FAISS Flat FP32 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 0.9961 | 1.0000 / 0.9990 | 1.0000 / 0.9990 | N/A | 1.0000 / 0.9990 |
| Qdrant Edge HNSW | 0.9996 / 0.9980 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9943 / 0.9530 | 0.9978 / 0.9770 | 0.9966 / 0.9710 | 0.9963 / 0.9700 |
| PDX `IndexPDXIVF` (`nprobe=ALL`) | 1.0000 / 1.0000 | N/A | N/A | 0.9967 / 0.9660 | 0.9999 / 0.9980 | 0.9999 / 0.9980 | 0.9971 / 0.9700 |

Pinning a seed gives **replay determinism** (`P0 = 1.0`, as in PDX), not **history invariance** (`P2`–`P4`): permuting or sharding the same vectors shifts 3.0–3.4% of PDX rankings and 3.0–4.7% of Qdrant Edge HNSW rankings, while FAISS Flat FP32 shifts rank order on near-duplicates under row reordering (`P2`–`P4`) and `Q=1` vs. `Q=256` BLAS `sgemm` rounding (`P1q`, 3–8 ULP). Full methodology, `scifact` results, and query-level diagnostics: [`DETERMINISM.md`](https://github.com/mhcurylo/ultrafine/blob/main/DETERMINISM.md).

CI compares searches with golden hashes on Linux `x86_64` and `aarch64`, and on macOS `arm64` before a release. macOS `x86_64` runs only the Python test suite, under Rosetta 2. The Rust engine is also tested against a Lean 4 reference checker.

**Boundary:** The embedding model and LLM are outside the guarantee. Give records your own ids: with random ids, equal scores can come back in another order after a rebuild. Expiry (TTL) depends on the clock. Results are exact relative to `INT16` brute force, not `f64` cosine (ingest `f32` → `INT16` quantization is slightly less precise than `FAISS Flat FP32` relative to `f64`).

## Benchmark highlights

All figures are those of `0.4.1`, from one run per machine. Small gaps are not significant. `0.5.0` is several times faster with a filter; [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md) compares the two versions. Full results: [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md).

Where ultrafine is slow, at 1M vectors:

- **Unfiltered search against HNSW.** Every query scans the whole corpus. HNSW is 3.4x to 25x faster for one query in the table below, and up to 154x faster on one core (zvec, Intel).
- **One query with a selective filter over scattered rows.** With a 1% filter, Qdrant Edge is 1.2x to 3.3x faster in exact mode and 2x to 13x faster with HNSW. For one tenant's rows in insertion order, its exact mode is 1.4x to 11x faster.
- **Many Python callers with default threads.** See [Concurrent callers in Python](#concurrent-callers-in-python).

Where it is fast, at 1M vectors:

- **Unfiltered search against other exact scans** (FAISS Flat, Qdrant, Qdrant Edge): 3.6x (Qdrant Edge, AMD) to 10x (Qdrant, arm) faster for one query, 4.8x (Qdrant Edge, AMD) to 30x (Qdrant, arm) in batches of 8, and 2.2x (FAISS Flat, arm) to 17x (Qdrant Edge, arm) in batches of 256. The tables below have the times.
- **Filtered batches.** With a 1% filter and 256 queries, it is 1.6x to 12x faster than those exact scans. Against Qdrant Edge HNSW it is level on Intel, takes 1.2x the time on AMD and is 2.6x faster on arm. In batches of 8, Qdrant Edge exact is 1.4x faster on AMD, level on Intel and 2.3x slower on arm.
- **Large tenants after `cluster_by`.** For tenants of 16k and 65k rows it is 2.5x to 4.4x faster than Qdrant Edge exact.

ultrafine 0.4.1, arXiv 1M × 768, k = 10, one query at a time, p50 ms, warm page cache. `Index RAM` is computed, not measured:

| Workload | Engine | Intel Xeon 8581C, 4 threads | AMD EPYC 9B45, 4 threads | arm Axion, 8 threads | Index RAM | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Unfiltered | **ultrafine** | 16.5 | 18.9 | 5.42 | 880 MB | `INT16` |
| | FAISS Flat | 117 | 90.1 | 35.5 | 3072 MB | `FP32` |
| | Qdrant 1.20 exact | 93.9 | 73.7 | 54.3 | 3840 MB | `FP32` |
| | Qdrant Edge 0.9 exact | 70.1 | 67.3 | 34.4 | 3840 MB | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 2.05 | 1.39 | 1.61 | 3840 MB | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.79 | 0.76 | 0.96 | 3840 MB | no |
| 1% filter | **ultrafine** | 1.09 | 1.48 | 0.65 | 880 MB | `INT16` |
| | FAISS Flat | 3.98 | 3.73 | 3.62 | 3072 MB | `FP32` |
| | Qdrant 1.20 exact | 1.45 | 1.36 | 1.74 | 3840 MB | `FP32` |
| | Qdrant Edge 0.9 exact | 0.48 | 0.45 | 0.55 | 3840 MB | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 1.10 | 0.54 | 1.04 | 3840 MB | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.28 | 0.11 | 0.33 | 3840 MB | no |

### 0.4.1 against 0.4.0

Queries per second of 0.4.1 relative to 0.4.0 on the same three machine types (4 threads on Intel and AMD, 8 on arm), each cell from builds on one machine:

| Workload | Threads | Intel | AMD | arm |
| :--- | :--- | ---: | ---: | ---: |
| arXiv 1M, unfiltered, batches of 8 | 1 | 1.56x | 1.79x | 1.50x |
| | all | 1.49x | 1.15x | 1.45x |
| arXiv 1M, random 1% filter, one query | 1 | 1.13x | 1.44x | 1.40x |
| | all | 1.16x | 0.92x | 1.40x |
| SIFT 1M, L2, one query | 1 | 1.62x | 1.47x | 1.38x |

Where 0.4.1 is slower: one query with a 1% or 5% filter on 4 busy AMD cores (5% to 8%), some batches of 2 on AMD and Intel (up to 6% and 12%), L2 where the norms of neighbouring rows vary widely (up to 10%), and unfiltered sparse search with one thread (4% to 5% on arm; on AMD 12% slower than the published 0.4.0 wheel over 57,638 records, but 15% faster than 0.4.0 built on the same machine). With a filter that allows every 100th row instead of a random 1%, arm gains 4% to 6%; AMD gains 47% on one thread and loses 4% to 6% on 4. All 82 searches on arm and on AMD: [`bench/report-0.4.1.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/report-0.4.1.md).

### Batching

A single unfiltered query (Q = 1) reads all `INT8` codes from memory. Batching (`search_batch` or concurrent `rig-ultrafine` `top_n` calls) scores multiple queries against the same `INT8` codes while they are in L1/L2 cache:

- **ultrafine:** One pass over the `INT8` codes serves the whole batch. On arXiv 1M, unfiltered, all cores, going from one query at a time to batches of 8 raises QPS from 60 to 310 on Intel, 53 to 381 on AMD and 183 to 799 on arm; batches of 256 reach 429, 915 and 844.
- **FAISS Flat at large batches (Q ≥ 256 at d = 768):** It dispatches to BLAS `sgemm` (`n_q · d ≥ 128,000`) with full `FP32` RAM and the `P1q` batch rounding drift documented in [`DETERMINISM.md`](https://github.com/mhcurylo/ultrafine/blob/main/DETERMINISM.md).

ultrafine 0.4.1, arXiv 1M × 768, k = 10, batches of 8 and 256 queries, ms per query. The 1% filter allows every 100th row and is shared by the batch:

| Workload | Engine | Intel Xeon 8581C, 4 threads | AMD EPYC 9B45, 4 threads | arm Axion, 8 threads | Exact |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Unfiltered, batches of 8 | **ultrafine** | 3.22 | 2.62 | 1.25 | `INT16` |
| | FAISS Flat | 23.2 | 14.0 | 5.95 | `FP32` |
| | Qdrant 1.20 exact | 30.2 | 15.3 | 37.2 | `FP32` |
| | Qdrant Edge 0.9 exact | 23.0 | 12.5 | 23.3 | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 1.33 | 1.17 | 1.34 | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.742 | 0.742 | 0.834 | no |
| | zvec 0.9 HNSW+INT8 | 0.144 | 0.121 | 0.115 | no |
| Unfiltered, batches of 256 | **ultrafine** | 2.33 | 1.09 | 1.18 | `INT16` |
| | FAISS Flat | 11.1 | 7.38 | 2.64 | `FP32` |
| | Qdrant 1.20 exact | 21.5 | 12.7 | 12.7 | `FP32` |
| | Qdrant Edge 0.9 exact | 16.8 | 10.4 | 20.1 | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 1.09 | 0.992 | 0.652 | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.716 | 0.787 | 0.800 | no |
| | zvec 0.9 HNSW+INT8 | 0.119 | 0.102 | 0.086 | no |
| 1% filter, batches of 8 | **ultrafine** | 0.233 | 0.250 | 0.145 | `INT16` |
| | FAISS Flat | 1.07 | 1.04 | 0.427 | `FP32` |
| | Qdrant 1.20 exact | 0.749 | 0.636 | 0.912 | `FP32` |
| | Qdrant Edge 0.9 exact | 0.234 | 0.179 | 0.330 | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 0.691 | 0.430 | 0.668 | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.121 | 0.095 | 0.189 | no |
| | zvec 0.9 HNSW+INT8 | 0.475 | 0.345 | 0.226 | no |
| 1% filter, batches of 256 | **ultrafine** | 0.089 | 0.085 | 0.065 | `INT16` |
| | FAISS Flat | 1.06 | 0.999 | 0.382 | `FP32` |
| | Qdrant 1.20 exact | 0.603 | 0.499 | 0.503 | `FP32` |
| | Qdrant Edge 0.9 exact | 0.190 | 0.135 | 0.240 | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 0.628 | 0.379 | 0.435 | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.092 | 0.070 | 0.164 | no |
| | zvec 0.9 HNSW+INT8 | 0.463 | 0.307 | 0.226 | no |

### Rig

`rig-ultrafine` 0.4.1 against `rig-qdrant` 0.47 with a local Qdrant 1.20 server, arXiv 100k × 768, k = 10. `rig-ultrafine` runs in the process and batches concurrent unfiltered queries; `rig-qdrant` calls the server over gRPC. Cells read Intel / AMD / arm:

| Workload | Engine | p50 ms, 1 request | p50 ms, 8 requests | p99 ms, 8 requests | QPS, 8 requests | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Unfiltered | **`rig-ultrafine`** | 0.964 / 1.39 / 0.565 | 2.77 / 3.13 / 1.69 | 3.81 / 4.43 / 2.09 | 2,817 / 2,590 / 4,658 | `INT16` |
| | `rig-qdrant` exact | 25.4 / 9.69 / 8.65 | 55.1 / 35.5 / 15.0 | 84.3 / 54.8 / 21.0 | 145 / 233 / 528 | `FP32` |
| | `rig-qdrant` HNSW+INT8 | 0.682 / 0.455 / 0.783 | 1.58 / 1.09 / 1.60 | 3.32 / 2.48 / 3.38 | 4,774 / 6,816 / 4,705 | no |
| 10% filter | **`rig-ultrafine`** | 0.406 / 0.291 / 0.288 | 1.35 / 1.30 / 1.12 | 2.85 / 2.84 / 2.06 | 5,664 / 5,844 / 7,194 | `INT16` |
| | `rig-qdrant` exact | 2.87 / 1.71 / 1.94 | 6.12 / 4.11 / 3.62 | 10.9 / 8.44 / 6.76 | 1,269 / 1,860 / 2,130 | `FP32` |
| | `rig-qdrant` HNSW+INT8 | 0.681 / 0.430 / 0.669 | 1.40 / 0.913 / 1.43 | 2.98 / 2.04 / 3.06 | 5,375 / 8,175 / 5,256 | no |
| 1% filter | **`rig-ultrafine`** | 0.396 / 0.185 / 0.278 | 0.842 / 0.691 / 0.636 | 1.61 / 1.36 / 1.06 | 9,291 / 11,238 / 12,202 | `INT16` |
| | `rig-qdrant` exact | 0.466 / 0.160 / 0.368 | 0.900 / 0.416 / 0.701 | 1.94 / 0.955 / 1.34 | 8,299 / 17,689 / 10,810 | `FP32` |
| | `rig-qdrant` HNSW+INT8 | 0.295 / 0.128 / 0.298 | 0.586 / 0.308 / 0.557 | 1.29 / 0.710 / 1.14 | 12,673 / 23,659 / 13,480 | no |

At 8 requests without a filter, `rig-ultrafine` serves 8.8x to 19x the QPS of `rig-qdrant` exact. HNSW serves 1.7x the QPS of `rig-ultrafine` on Intel and 2.6x on AMD, and is level on arm. With a 1% filter HNSW serves 1.1x to 2.1x as many, and `rig-qdrant` exact is 11% behind on Intel and arm and 1.6x ahead on AMD.

### Concurrent callers in Python

When several Python threads search one store at once, pass `threads=1` to `search`. The default is for one caller: it fans a scan of 8,192 or more candidates out over a pool that all callers share. arXiv 1M × 768, unfiltered, one caller per core, Intel / AMD / arm:

| `threads` | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| `1` | 65.9 / 41.4 / 36.8 | 70.9 / 65.6 / 38.3 | 61 / 102 / 217 |
| default | 49.3 / 56.4 / 16.8 | 316 / 337 / 561 | 61 / 53 / 191 |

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
- Exact scan: O(n) — search cost grows linearly with the corpus. For one unfiltered query on arXiv (`d = 768`), HNSW is 1.6 to 14 times faster at 100k vectors (Qdrant Edge, zvec) and 3.4 to 154 times faster at 1M (Qdrant, Qdrant Edge, zvec), depending on the engine, CPU and thread count, but approximate and dependent on insertion history.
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
| `xtask/` | `cargo xtask verify` (lint, proofs, tests; `--coverage`, `--full`), `cargo xtask test` (Rust tests only) |

Design decisions: [`DECISIONS.md`](https://github.com/mhcurylo/ultrafine/blob/main/DECISIONS.md). Changelog: [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md). Security: [`SECURITY.md`](https://github.com/mhcurylo/ultrafine/blob/main/SECURITY.md). Contributing and agent rules: [`CONTRIBUTING.md`](https://github.com/mhcurylo/ultrafine/blob/main/CONTRIBUTING.md), [`AGENTS.md`](https://github.com/mhcurylo/ultrafine/blob/main/AGENTS.md).
