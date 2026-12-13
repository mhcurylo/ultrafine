# ultrafine

> The syntax is correct; the semantics is irrelevant. So it is with mathematics. It works.
>
> — Edward Nelson

An embedded vector database for exact, deterministic top-k search. Rust core, Python bindings.

ultrafine internal engine uses integer representation and algebra to return the exact same top-k, bit for bit, for the same store, on every machine.

Most vector databases trade exactness for speed with approximate indexes (HNSW, IVF), their results drifting with thread scheduling, insertion order and CPU. 

## How it works

Each vector is stored twice:

- in RAM: block-32 INT8 codes plus one integer bound on the quantization error (about 3.5x smaller than FP32);
- on disk, memory-mapped: exact INT16 codes.

Search computes the error, it does not guess it:

1. Every document is scored on its INT8 codes. The stored error bound turns that score into an integer interval guaranteed to contain the exact INT16 score.
2. A document whose interval lies entirely below the k-th best lower bound cannot be in the top-k and is never read again.
3. The remaining candidates, the boundary set, are rescored exactly on their INT16 codes.

The boundary set is small and does not grow with the corpus. At k=10, the benchmarks read 18–38 INT16 rows per query on average (at most 70), whether the corpus has 5 thousand or 1 million documents. That leaves 99.07–99.98% of documents never read exactly. At k=1, about half the queries have an empty boundary and read only the winner. The result is always the exact top-k relative to INT16 brute force. The interval rule is proved in Lean 4 with zero axioms.

## Determinism

Floats are converted once, at ingest and query preparation, into integers (unit INT16 codes plus a Q20.20 norm; u16 sparse weights; score thresholds decoded exactly from their bits) using only correctly rounded IEEE operations. Everything after that is integer arithmetic:

- scores, certificates, ranking, thresholds, WAL replay, checkpoints and `state_hash` (BLAKE3 over the stored state);
- ties on the exact score are broken by id ascending: in `VerifiedStore` the string id in UTF-8 byte order, so results do not depend on insertion order, updates or compaction; in `VerifiedIndex`, which has no external ids, the row index;
- every search reports `ties_beyond_k`, and `with_ties=True` returns the whole tie class at the k-th score.

SIMD tiers (NEON, SDOT, i8mm, AVX2, AVX-512, scalar) give identical results, and a golden transcript test checks x86_64 and aarch64 against the same hash. The point is testability: a failing query replays exactly, an evaluation does not move between runs, and two replicas fed the same operations have the same hash.

The embedding model is outside this boundary. If two machines produce different floats, they build different stores.

## Features

- `VerifiedStore` (collection with ids, payloads and persistence) and `VerifiedIndex` (raw NumPy index).
- Cosine, dot product and L2; any dimension.
- Payload filters (`eq`, ranges, `in`, `and`/`or`/`not`) with keyword and integer indexes, applied before top-k.
- Exact sparse search (SPLADE, BM25 weights). Hybrid search by exact reciprocal-rank fusion (`rrf_fuse`), or by an exact weighted sum `w_dense·cos + w_sparse·sparse` over every record (`search_hybrid`); MMR.
- Write-ahead log with selectable fsync policy, crash recovery, checkpoints, snapshots and hard-link backups.
- Read-only opens, point-in-time reads (`open_readonly(dir, at_seq=N)`), offline `verify_dir` and incremental `scrub`.
- TTL via an `expires_at_ms` payload field; paged export and bit-exact import (`list_page`, `upsert_exact`).
- Adapters for LangChain, LlamaIndex, Mem0 and Rig.

## Install

Not published yet. Build from source (stable Rust, Python 3.10+):

```sh
pip install maturin
cd rust && maturin develop --release
# adapters: pip install -e "rust[langchain,llamaindex,mem0]"
```

Rust: depend on the crate by path, `ultrafine-vec = { path = "<checkout>/rust" }`.

## Quickstart

```python
import json
import numpy as np
from ultrafine_vec import VerifiedStore, rrf_fuse

vecs = np.random.randn(4, 384).astype(np.float32)

with VerifiedStore.open_or_create("docs", "./db", metric="cosine") as store:
    store.upsert(
        vecs,
        ids=["d0", "d1", "d2", "d3"],
        payloads=[{"tenant": "acme", "year": 2025}, {"tenant": "beta", "year": 2024},
                  {"tenant": "acme", "year": 2026}, {"tenant": "acme", "year": 2023}],
    )
    store.create_payload_index("tenant", "keyword")
    filt = json.dumps({"op": "and", "filters": [
        {"op": "eq", "key": "tenant", "value": "acme"},
        {"op": "gte", "key": "year", "value": 2025},
    ]})
    hits, cert = store.search(vecs[0], k=2, filter_json=filt)
    print([h["id"] for h in hits], cert.ties_beyond_k, store.state_hash().hex())

# Hybrid: dense + sparse, fused exactly.
with VerifiedStore.open_or_create("hyb", "./hyb", dim=384, sparse_scale=1000) as store:
    store.upsert(vecs[:2], ids=["a", "b"], sparse=[([17, 4051], [0.8, 0.31]), ([17], [0.2])])
    sparse, _ = store.search_sparse([17, 4051], [1.0, 0.5], k=10)
    dense, _ = store.search(vecs[0], k=10)
    fused = rrf_fuse([[h["id"] for h in dense], [h["id"] for h in sparse]], k=60)
    # Or rank every record by an exact weighted sum (integer weights over cos and the sparse score).
    hits, cert, _ = store.search_hybrid(vecs[0], [17, 4051], [1.0, 0.5], w_dense=1_000_000, w_sparse=1, k=10)
```

More examples, including the framework adapters: [`PYTHON_LIBRARY.md`](https://github.com/mhcurylo/ultrafine/blob/main/PYTHON_LIBRARY.md).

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


## Limits

- Single node, single writer, local filesystems only (the writer lock is an advisory file lock).
- Search is an exact scan: cost grows linearly with the corpus. Around 100k vectors the fastest HNSW indexes are already several times faster, and at 1M vectors 5–40× faster, at the price of approximate and non-deterministic results.
- Exact means exact relative to the INT16 reference vectors, not to the original FP32 floats.
- Sparse search reads every posting of every query term, so its cost grows linearly with the posting lists it touches.

## Repository

| Path | Contents |
| :--- | :--- |
| `rust/` | Core crate `ultrafine-vec`, PyO3 bindings, Python package and tests |
| `crates/rig-ultrafine/` | Rig adapter |
| `lean/` | Lean 4 proofs (`Guard`: engine soundness, `Wal`: replay, `Arith`: shared lemmas, `Blur`: toy model) and the `ultrafine-guard` reference checker |
| `bench/` | Benchmarks against other engines; results in [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md) |
| `xtask/` | `cargo xtask verify` (lint, proofs, tests; `--coverage`, `--full`) |

Design decisions and the reasons for them: [`DECISIONS.md`](https://github.com/mhcurylo/ultrafine/blob/main/DECISIONS.md). Working rules for contributors and agents: [`AGENT.md`](https://github.com/mhcurylo/ultrafine/blob/main/AGENT.md).
