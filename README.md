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
- **Low RAM, no graph to build:** Block-32 `INT8` codes live in RAM with exact `INT16` codes memory-mapped on disk—roughly 3.5× less index RAM than `FP32` flat scans. A 1M × 768 `VerifiedIndex` builds in 8–14 s on one thread.
- **Exact hybrid search in one dependency:** Dense vector search, exact sparse search (SPLADE, BM25 weights), and exact integer Reciprocal Rank Fusion (`rrf_fuse`) in a single embedded store.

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

Self-agreement on arXiv 100k × 768, 1,000 distinct queries, k = 10 (ultrafine `0.4.0`, Apple M5, one run; cells show `self_set@10 / self_ord@10`; `same hash`: both stores have the same `state_hash`, which `P4` cannot compare because its two shards stay separate):

| engine | P0 replay | P1t threads | P1q batch | P2 permute | P3pre churn | P3post compact | P4 shard |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ultrafine** | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 |
| FAISS Flat FP32 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 0.9961 | 1.0000 / 0.9990 | 1.0000 / 0.9990 | N/A | 1.0000 / 0.9990 |
| Qdrant Edge HNSW | 0.9999 / 0.9980 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9946 / 0.9560 | 0.9976 / 0.9790 | 0.9960 / 0.9690 | 0.9959 / 0.9690 |
| PDX `IndexPDXIVF` (`nprobe=ALL`) | 1.0000 / 1.0000 | N/A | N/A | 0.9967 / 0.9660 | 0.9999 / 0.9980 | 0.9999 / 0.9980 | 0.9971 / 0.9700 |

Pinning a seed gives **replay determinism** (`P0 = 1.0`, as in PDX), not **history invariance** (`P2`–`P4`): permuting or sharding the same vectors shifts 3.0–3.4% of PDX rankings and 3.1–4.4% of Qdrant Edge HNSW rankings, while FAISS Flat FP32 shifts rank order on near-duplicates under row reordering (`P2`–`P4`) and `Q=1` vs. `Q=256` BLAS `sgemm` rounding (`P1q`, 3–8 ULP). Full methodology, `scifact` results, and query-level diagnostics: [`DETERMINISM.md`](https://github.com/mhcurylo/ultrafine/blob/main/DETERMINISM.md).

CI compares searches with golden hashes on Linux `x86_64` and `aarch64`, and on macOS `arm64` before a release. macOS `x86_64` runs only the Python test suite, under Rosetta 2. The Rust engine is also tested against a Lean 4 reference checker.

**Boundary:** The embedding model and LLM are outside the guarantee. Give records your own ids: with random ids, equal scores can come back in another order after a rebuild. `VerifiedIndex` has no ids and breaks ties by row, so there insertion order matters. Expiry (TTL) depends on the clock. Results are exact relative to `INT16` brute force, not `f64` cosine (ingest `f32` → `INT16` quantization is slightly less precise than `FAISS Flat FP32` relative to `f64`).

## Benchmark highlights

All figures come from one run per machine. Small gaps are not significant. Full results: [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md).

Where ultrafine is slow, at 1M vectors:

- **Unfiltered search against HNSW.** Every query scans the whole corpus. HNSW is 3.4x to 29x faster for one query in the table below, and up to 223x faster on one core (zvec, Intel).
- **One query with a selective filter over scattered rows.** With a 1% filter, Qdrant Edge is 1.4x to 2.5x faster in exact mode and 2x to 10x faster with HNSW. For one tenant's rows in insertion order, its exact mode is 1.4x to 12x faster.
- **Many Python callers with default threads.** See [Concurrent callers in Python](#concurrent-callers-in-python).

Where it is fast, at 1M vectors:

- **Unfiltered search against other exact scans** (FAISS Flat, Qdrant, Qdrant Edge): 3.1x (Qdrant Edge, Intel) to 9.3x (Qdrant, arm) faster for one query, 1.9x (FAISS Flat, arm) to 14x (Qdrant Edge, arm) in batches of 256. The tables below have the times.
- **Filtered batches.** With a 1% filter and 256 queries, it is 1.9x to 14x faster than those exact scans. Against Qdrant Edge HNSW it is about 5% slower on Intel and AMD and 2.2x faster on arm.
- **Large tenants after `cluster_by`.** For tenants of 16k and 65k rows it is 2.6x to 4.2x faster than Qdrant Edge exact.

ultrafine 0.4.0, arXiv 1M × 768, k = 10, one query at a time, p50 ms, warm page cache. `Index RAM` is computed, not measured:

| Workload | Engine | Intel Xeon 8581C, 4 threads | AMD EPYC 9B45, 4 threads | arm Axion, 8 threads | Index RAM | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Unfiltered | **ultrafine** | 19.9 | 17.3 | 5.39 | 880 MB | `INT16` |
| | FAISS Flat | 105 | 69.7 | 34.9 | 3072 MB | `FP32` |
| | Qdrant 1.20 exact | 85.6 | 59.9 | 49.9 | 3840 MB | `FP32` |
| | Qdrant Edge 0.9 exact | 62.5 | 57.0 | 34.6 | 3840 MB | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 1.80 | 1.19 | 1.58 | 3840 MB | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.70 | 0.70 | 0.92 | 3840 MB | no |
| 1% filter | **ultrafine** | 0.95 | 1.08 | 0.68 | 880 MB | `INT16` |
| | FAISS Flat | 3.31 | 3.71 | 3.31 | 3072 MB | `FP32` |
| | Qdrant 1.20 exact | 1.27 | 1.04 | 1.68 | 3840 MB | `FP32` |
| | Qdrant Edge 0.9 exact | 0.40 | 0.44 | 0.50 | 3840 MB | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 0.91 | 0.46 | 1.04 | 3840 MB | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.21 | 0.11 | 0.33 | 3840 MB | no |

### 0.4.1 against 0.4.0

The other tables in this section show 0.4.0. In 0.4.1, on the same three machine types (4 threads on Intel and AMD, 8 on arm), queries per second relative to 0.4.0, each cell from builds on one machine:

| Workload | Threads | Intel | AMD | arm |
| :--- | :--- | ---: | ---: | ---: |
| arXiv 1M, unfiltered, batches of 8 | 1 | 1.56x | 1.79x | 1.50x |
| | all | 1.49x | 1.15x | 1.45x |
| arXiv 1M, random 1% filter, one query | 1 | 1.13x | 1.44x | 1.40x |
| | all | 1.16x | 0.92x | 1.40x |
| SIFT 1M, L2, one query | 1 | 1.62x | 1.47x | 1.38x |

Where 0.4.1 is slower: one query with a 1% or 5% filter on 4 busy AMD cores (5% to 8%), some batches of 2 on AMD and Intel (up to 6% and 12%), L2 where the norms of neighbouring rows vary widely (up to 10%), and unfiltered sparse search on arm with one thread (4% to 5%). With a filter that allows every 100th row instead of a random 1%, arm gains 4% to 6%. All 82 searches measured on arm: [`bench/report-0.4.1.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/report-0.4.1.md).

### Batching

A single unfiltered query (Q = 1) reads all `INT8` codes from memory. Batching (`search_batch` or concurrent `rig-ultrafine` `top_n` calls) scores multiple queries against each `INT8` tile while it sits in L1/L2 cache:

- **ultrafine:** One pass over the `INT8` codes serves the whole batch. On arXiv 1M, unfiltered, all cores, going from one query at a time to batches of 256 raises QPS from 50 to 380 on Intel, 58 to 672 on AMD and 184 to 711 on arm.
- **FAISS Flat at large batches (Q ≥ 256 at d = 768):** It dispatches to BLAS `sgemm` (`n_q · d ≥ 128,000`) with full `FP32` RAM and the `P1q` batch rounding drift documented in [`DETERMINISM.md`](https://github.com/mhcurylo/ultrafine/blob/main/DETERMINISM.md).

ultrafine 0.4.0, arXiv 1M × 768, k = 10, batches of 256 queries, ms per query. The 1% filter allows every 100th row and is shared by the batch:

| Workload | Engine | Intel Xeon 8581C, 4 threads | AMD EPYC 9B45, 4 threads | arm Axion, 8 threads | Exact |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Unfiltered | **ultrafine** | 2.63 | 1.49 | 1.41 | `INT16` |
| | FAISS Flat | 9.13 | 7.57 | 2.64 | `FP32` |
| | Qdrant 1.20 exact | 18.0 | 12.9 | 12.0 | `FP32` |
| | Qdrant Edge 0.9 exact | 13.9 | 10.9 | 20.2 | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 0.991 | 0.870 | 0.684 | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.633 | 0.654 | 0.802 | no |
| | zvec 0.9 HNSW+INT8 | 0.103 | 0.082 | 0.084 | no |
| 1% filter | **ultrafine** | 0.080 | 0.072 | 0.075 | `INT16` |
| | FAISS Flat | 0.890 | 1.02 | 0.375 | `FP32` |
| | Qdrant 1.20 exact | 0.500 | 0.442 | 0.489 | `FP32` |
| | Qdrant Edge 0.9 exact | 0.155 | 0.133 | 0.240 | `FP32` |
| | Qdrant 1.20 HNSW+INT8 | 0.471 | 0.349 | 0.459 | no |
| | Qdrant Edge 0.9 HNSW+INT8 | 0.076 | 0.068 | 0.163 | no |
| | zvec 0.9 HNSW+INT8 | 0.408 | 0.234 | 0.223 | no |

### Rig

`rig-ultrafine` 0.4.0 against `rig-qdrant` 0.47 with a local Qdrant 1.20 server, arXiv 100k × 768, k = 10. `rig-ultrafine` runs in the process and batches concurrent unfiltered queries; `rig-qdrant` calls the server over gRPC. Cells read Intel / AMD / arm:

| Workload | Engine | p50 ms, 1 request | p50 ms, 8 requests | p99 ms, 8 requests | QPS, 8 requests | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Unfiltered | **`rig-ultrafine`** | 0.796 / 1.34 / 0.610 | 2.81 / 3.28 / 2.57 | 4.45 / 4.09 / 3.27 | 2,786 / 2,453 / 3,081 | `INT16` |
| | `rig-qdrant` exact | 24.7 / 7.60 / 8.62 | 53.0 / 30.7 / 15.0 | 80.3 / 46.7 / 22.9 | 151 / 253 / 523 | `FP32` |
| | `rig-qdrant` HNSW+INT8 | 0.578 / 0.444 / 0.771 | 1.27 / 1.05 / 1.63 | 2.80 / 2.29 / 3.40 | 5,919 / 7,164 / 4,630 | no |
| 10% filter | **`rig-ultrafine`** | 0.365 / 0.259 / 0.293 | 1.23 / 1.39 / 1.17 | 2.64 / 3.02 / 2.17 | 6,275 / 5,534 / 6,817 | `INT16` |
| | `rig-qdrant` exact | 2.50 / 1.65 / 1.93 | 5.22 / 3.85 / 3.58 | 9.79 / 7.56 / 6.88 | 1,474 / 2,002 / 2,148 | `FP32` |
| | `rig-qdrant` HNSW+INT8 | 0.578 / 0.387 / 0.672 | 1.15 / 0.889 / 1.42 | 2.49 / 1.93 / 3.08 | 6,506 / 8,438 / 5,312 | no |
| 1% filter | **`rig-ultrafine`** | 0.322 / 0.297 / 0.289 | 0.739 / 0.743 / 0.717 | 1.45 / 1.45 / 1.21 | 10,530 / 10,409 / 10,863 | `INT16` |
| | `rig-qdrant` exact | 0.428 / 0.157 / 0.377 | 0.781 / 0.401 / 0.704 | 1.76 / 0.924 / 1.39 | 9,487 / 18,370 / 10,709 | `FP32` |
| | `rig-qdrant` HNSW+INT8 | 0.265 / 0.125 / 0.302 | 0.504 / 0.296 / 0.552 | 1.11 / 0.691 / 1.10 | 14,775 / 24,737 / 13,639 | no |

At 8 requests without a filter, `rig-ultrafine` serves 5.9x to 18x the QPS of `rig-qdrant` exact, but HNSW serves 1.5x to 2.9x the QPS of `rig-ultrafine`. With a 1% filter HNSW serves 1.3x to 2.4x as many, and `rig-qdrant` exact is level on arm, 10% behind on Intel and 1.8x ahead on AMD.

### Concurrent callers in Python

When several Python threads search one store at once, pass `threads=1` to `search`. The default is for one caller: it fans a scan of 8,192 or more candidates out over a pool that all callers share. arXiv 1M × 768, unfiltered, one caller per core, Intel / AMD / arm:

| `threads` | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| `1` | 80.2 / 34.3 / 36.6 | 81.2 / 52.0 / 40.1 | 50 / 113 / 215 |
| default | 59.0 / 51.9 / 16.2 | 334 / 276 / 403 | 51 / 58 / 193 |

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
- Exact sparse search (SPLADE, BM25 weights), exact reciprocal-rank fusion (`rrf_fuse`), and exact weighted hybrid scoring on cosine stores (`search_hybrid`: `w_dense · cos + w_sparse · sparse`).
- `store.view()`: several reads (dense, sparse, `get_many`) of one version while writers continue.
- Write-ahead log with selectable fsync policy, crash recovery, checkpoints, snapshots, and hard-link backups.
- Read-only opens, point-in-time reads (`open_readonly(dir, at_seq=N)`), offline `verify_dir`, incremental `scrub`, and `ultrafine inspect DIR --verify`.
- Record ids are 16 bytes: a `u64` or a UUID. `record_id_from_name` (Rust `RecordId::from_name`) maps any other name to a UUIDv5.
- TTL via `expires_at_ms`; paged export and bit-exact import (`list_page`, `upsert_exact`).
- Adapters for LangChain, LlamaIndex, Mem0, and Rig (`rig-ultrafine`).

## Install

### Python

```sh
pip install ultrafine-vec
# Optional framework adapters (`langchain`, `llamaindex`, `mem0`, or `all`):
pip install "ultrafine-vec[all]"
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

## Format stability (`0.x`)

During `0.x`, on-disk store formats may change between minor releases. A build opens one format version and refuses any other with `UnsupportedFormat` (Python `UnsupportedFormatError`), leaving the directory unchanged; `0.4.0` writes version 2 and does not open stores written by `0.3.x` or earlier. Saved `VerifiedIndex` directories from `0.3.x` are refused as well (`CorruptIndex` / `CorruptIndexError`). A migration tool, `ultrafine-migrate` (`uvx ultrafine-migrate SRC DST`, `pip install ultrafine-migrate` or `cargo install --locked ultrafine-migrate`), ships with `0.4.0`: it converts `0.2.x` and `0.3.x` stores, but not saved `VerifiedIndex` directories. `list_page` and `upsert_exact` provide logical export and import.

## Limits

- Single node, single writer, local filesystems only (advisory file lock).
- Exact scan: O(n) — search cost grows linearly with the corpus. For one unfiltered query on arXiv (`d = 768`), HNSW is 1.5 to 16 times faster at 100k vectors (Qdrant Edge, zvec) and 3.4 to 223 times faster at 1M (Qdrant, Qdrant Edge, zvec), depending on the engine, CPU and thread count, but approximate and dependent on insertion history.
- Results are exact relative to the `INT16` reference vectors, not the original `FP32` floats.
- Sparse search reads every posting of every query term, so cost grows linearly with the posting lists it touches.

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