# Ultrafine (`ultrafine-vec` v0.2.0)

**INT8 vector retrieval in SIMD Rust and Python with exactness certified relative to `INT16` brute force via a zero-axiom Lean 4 kernel — plus LangChain, LlamaIndex, Mem0, and Rig integrations.**

`ultrafine-vec` stores asymmetric block-32 `INT8` vectors plus a single whole-vector `L2` residual norm in RAM (**~3.52× smaller** than `FP32`), keeps exact `INT16` reference vectors memory-mapped (`mmap`) on disk, and uses a machine-checked Fishburn interval-order trichotomy (`W_sure / B / L_sure`) to guarantee **100.00% exact Top-`k` recall against the `INT16` reference** (`S_REF = 32767`) while pruning **99.45%–99.999%** of exact reads.

- **Decisions:** [`DECISIONS.md`](DECISIONS.md) (what we chose, killed and tabled, and why)
- **Python API:** [`PYTHON_LIBRARY.md`](PYTHON_LIBRARY.md)
- **Agent guide:** [`AGENT.md`](AGENT.md)
- **Benchmarks & analysis:** [`bench/results.md`](bench/results.md)
- **Guardrails & metatheory boundary:** [`INSTRUCTIONS.md`](INSTRUCTIONS.md)

---

## Install

Core Python wheel depends only on `numpy>=1.26`; framework adapters live under optional extras (`langchain`, `llamaindex`, `mem0`, `all`).

~~~sh
pip install ultrafine-vec
# Optional framework adapters:
pip install "ultrafine-vec[langchain,llamaindex,mem0]"
~~~

~~~toml
# Rust (workspace / crate)
ultrafine-vec = "0.2.0"
~~~

---

## Headline Performance & Parity (Apple M5, 10 cores, 16 GB RAM, `k = 10`)

Full v0.2 standalone Pareto curves, systems stress tests, consumer integrations, `divan` microbenchmarks, `proptest` suites, and charts are in [`bench/results.md`](bench/results.md) and [`bench/docs/charts/`](bench/docs/charts/).

> **These numbers predate D-032** (10 unpinned threads, `10T`). Every benchmark now takes `--cores N` (default 4 locally, 2 in CI), pins every engine and competitor to `N` real cores and reports the process tree's measured peak (see [`bench/results.md`](bench/results.md) §1.1). The tables will be replaced by the pinned rerun.

| Workload (`k = 10`, real embeddings) | `ultrafine` (`10T / 1T`) | FAISS `IndexFlat` (`10T`) | FAISS `SQ8 + 3×` (`10T`) | Qdrant `HNSW+INT8 (3×)` / `exact` | USearch / `hnswlib` (`efS=64`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BEIR `scifact`** (`5,183 × 384d`) | **0.067 ms/q** (`1T`, 2.3 MB, **13.4** reads, `100%` ExRef) | 0.092 ms/q (8.0 MB) | 0.211 ms/q | 0.256 / 0.260 ms/q | 0.169 (`89%`) / 0.145 ms/q (`94%`) |
| **arXiv `100k × 768d`** (`Cosine`) | **0.858 / 2.421 ms/q** (86.8 MB, **26.2** reads, **`100%` ExFP**) | 2.687 ms/q (307.2 MB) | 7.496 ms/q | 0.513 (`99%`) / 4.178 ms/q | 0.801 (`92%`) / 0.876 ms/q (`89%`) |
| **DBpedia `100k × 1536d`** (`Cosine`) | **1.672 / 4.992 ms/q** (173.2 MB, **5.7** reads, **`100%` ExFP**) | 4.986 ms/q (614.4 MB) | 16.056 ms/q | 1.146 (`100%`) / 8.350 ms/q | 1.797 (`87%`) / 2.044 ms/q (`89%`) |
| **SIFT `1M × 128d`** (`L2`, Store) | **6.046 / 7.946 ms/q** (156.0 MB, **14.1** reads, `99.82%` Rec) | 9.302 ms/q (512.0 MB) | 9.154 ms/q *(raw 85.4%)* | 0.483 (`98.2%`) / — | — |
| **DBpedia `500k × 1536d`** (`Cosine`) | **7.409 / 22.335 ms/q** (866.0 MB, **5.6** reads, `99.5%` ExFP) | 23.809 ms/q (3,072 MB) | 74.204 ms/q (`99.5%`) | 3.360 (`95.0%`) / — | 1.545 (`81.5%`) / 1.615 ms/q (`87.0%`) |
| **arXiv `1M × 768d`** (`Cosine`) | **13.482 / 26.418 ms/q** (868.0 MB, **31.7** reads, `99.5%` ExFP) | 25.876 ms/q (3,072 MB) | 77.798 ms/q (`98.5%`) | 3.152 (`96.5%`) / — | 0.901 (`82.0%`) / 0.853 ms/q (`83.0%`) |
| **`100k × 768d` filtered (`1%`)** | **1.173 ms/q** (`1T` Store, **`99.8%` Rec**) | 0.043 ms/q (`Flat`) | 0.704 ms/q *(`HNSW`: **`56.1%`**)* | 0.457 / 0.414 ms/q (`100%`) | Chroma `181.1 ms` / LanceDB `Flat 27.1 ms` |

### Verification & Framework Summary
- **Verification & microbenchmarks:** Zero-axiom **Lean 4** proofs (**141** symbols across `DotGuardrail`, `TopKGuardrail`, `WalModel`, and `VerticalGuardrail`, `31/31` `ultrafine-guard` self-tests) + `proptest` invariants across SIMD (`NEON`/`SDOT`, `AVX-512 VNNI`/`BW`, `AVX2`), Cauchy–Schwarz, WAL crash-truncation, streaming compaction, and metadata-index parity + `divan` microbenchmarks (`69.28 ns` `score_tile_sdot_simd` median for 16 × `384d` docs on M5; `27.99 µs` vs `3.859 ms` unindexed `10k` 1%-filtered search) + `llvm-cov` (**99.07%** Rust line coverage / **100.00%** Python line & branch coverage) + `cargo xtask verify --coverage` (`115` offline contract tests passing).
- **`v0.4.0-dev` `UFV3` + `SDOT` preview (Apple M5, pre-`fold`/`reduce`, capped at `5T`):** Single-thread latency dropped **1.92×–2.15×** over `v0.3.0`: `scifact_384d` `0.033 ms`, `arxiv_100k_768d` `1.147 ms` (`5T`: `0.889 ms`), `dbpedia_100k_1536d` `2.236 ms` (`5T`: `1.665 ms`), and `sift_1m_128d_l2` `3.383 ms` (`5T`: `1.848 ms`, **2.75×** faster than `v0.3.0` `10T`) — with `10T` comparison pending. (The headline table above reflects the full `v0.2.0` / `v0.3.0` cross-system comparison.)
- **BEIR parity (`BAAI/bge-small-en-v1.5`):**
  - `scifact` (`N = 5,183`, `Q = 300`): **100.00%** Top-10 match vs `INT16-ref`, **0** false-safe certificates, **99.64%** read pruning (`NDCG@10 = 0.7129`, `Recall@10 = 0.8362`, `P@1 = 0.6067`).
  - `nfcorpus` (`N = 3,633`, `Q = 323`): **100.00%** Top-10 match vs `INT16-ref`, **0** false-safe certificates, **99.45%** read pruning (`NDCG@10 = 0.3455`, `Recall@10 = 0.1620`, `P@1 = 0.4427`).
- **Framework head-to-head (`v0.2` real clients):**
  - **LangChain (`50k × 768d`):** `0.921 ms` 1%-filtered (`100%` Rec) vs LangChain `FAISS` default `fetch_k=20` post-filter (`2.0%` Rec) or `Qdrant local` (`198.2 ms`); `0.568 ms` native MMR vs InMemory (`491.95 ms`).
  - **LlamaIndex:** `20×–93×` faster than `SimpleVectorStore` on 14 filter ops; `219 ms` vs `66,682 ms` `50k` cold start.
  - **Mem0:** `7,533 ops/s` 8T churn vs Qdrant server (`2,420 ops/s`, which logged `2` client-side `httpx` thread-sharing errors).
  - **Rig:** `348.9 µs` vs `12,748.8 µs` brute force at `50k × 384d` (**6.92×** smaller vector RAM).

### Scope & Caveats
- **Proof boundary:** The **Lean 4 kernel is formally proved** (`141` zero-axiom symbols in `Ultrafine.AxiomCheck`, covering Top-`k` interval pruning, vertical shifted `i8 × u8` error bounds in `VerticalGuardrail`, and the logical WAL/compaction state machine `WalModel`); the **Rust SIMD engine and storage layer are differentially tested** against Lean and brute-force oracles rather than directly verified in Lean.
- **`INT16` reference vs. `FP32`:** Lean 4 certifies **100.00% exact Top-`k` recall relative to `INT16` (`S_REF = 32767`) brute force**, eliminating `INT8` rank flips (`FP32` `ExactSet@10` is `99.0%–100.0%` on cosine corpora and `98.2%` / `99.82%` Recall@10 on `SIFT-1M` L2).
- **Where HNSW and unindexed vs. indexed filters sit:** On *unfiltered* `100k–1M` corpora, approximate HNSW (`Qdrant`, `USearch`, `hnswlib`) is **`2×` faster at `100k`** and **`4×–15×` faster at `1M`** (`0.85–3.15 ms` vs `13.48 ms` for our `O(N)` exact scan) and scales logarithmically beyond `1M`. In the historical `v0.2.0` macro-benchmark (`100k × 768d`, `1%` filter, prior to `v0.3.0` opt-in payload indexes on `main`), `VerifiedStore` evaluated JSON predicates on the fly in `1.173 ms/q` — slower than Qdrant's indexed payload filter (`0.41–0.46 ms/q`) — whereas with `v0.3.0` opt-in `create_payload_index` (`roaring::RoaringBitmap` + `BTreeMap`), `10k × 384d` `1%`-filtered `VerifiedStore::search` drops from `3.704 ms` to **`23.29 µs` median** (**159.0× speedup**) with zero `payloads.bin` disk reads, while avoiding HNSW's filter recall collapse (`56.1%` on `FAISS HNSW efS=64`).
- **Hardware & OS cache:** Macro-benchmark tables ran on Apple Silicon M5 (where `faiss-cpu` lacks x86 AVX2/AVX-512 kernels and `FAISS SQ8` falls back to scalar dequantization). Our `x86_64` SIMD kernels (`AVX-512BW`/`AVX2`, 4× unrolled `score_doc_blocks`) pass `x86_64` `clippy` and run full `cargo xtask verify` + `divan` microbenchmarks natively on `ubuntu-latest` `x86_64` CI (see [`bench/results.md`](bench/results.md) §12.3), while end-to-end FAISS/Qdrant/USearch corpus comparisons on `x86_64` have not yet been run. `mmap` fallback timings ran with a warm OS page cache; cold NVMe reads (~15–26 random pages) add roughly `1–2 ms`.
- **Single-node scope:** `main` (`v0.3.0`-dev) includes single-process OS `.lock` mutual exclusion, append-only `UFW1` WAL crash recovery, atomic `manifest.json` generation swapping, `UFP1` disk-backed payloads, streaming compaction, opt-in `roaring`/`BTreeMap` metadata indexes, `patch_payload`, `count`, `stats()`, and hot read-locked `snapshot()`; distributed sharding, replication, and sparse/BM25 hybrid search remain out of scope.

### Determinism: the stabilization boundary
We do not try to make embedding inference deterministic: GPU float math differs between drivers, batch sizes and kernels. Instead there is one type and data boundary. Floats are frozen into exact integers there, once, and everything after it is integer arithmetic, so it replays bit-identically on any machine. (The separation of non-deterministic float inference from a bit-exact fixed-point memory layer with cryptographic state hashing follows Valori, [arXiv:2512.22280](https://arxiv.org/abs/2512.22280), *Valori: A Deterministic Memory Substrate for AI Systems*. "Stabilization boundary" is our name for it.)

- **Outside:** the embedding model and the `f32` vectors it emits. Two machines that disagree on the floats will disagree on the store. That is expected, not a bug.
- **The boundary (ingest and query preparation):** `prepare_unit_f32_padded` (`rust/src/store.rs`) turns `x` into unit `INT16` codes `round_ties_even(clamp(x/‖x‖, −1, 1)·S_REF)` and a Q20.20 norm `norm_q20 = round_ties_even(‖x‖·2^20)` (`norm_to_q20`). It uses only IEEE-754 `+ × ÷ √`, which are correctly rounded on every platform (no libm, and Rust never fuses into FMA), in a fixed scalar order. The WAL records the input `f32`, and replay calls the same function. `upsert_exact` imports `(codes, norm_q20)` directly. The 16a golden `state_hash` (`tests/component_state_hash.rs::golden_state_hash`) pins this step.
- **Inside (all integer):**
  - Stage-1 scores are exact `i64` intervals: SIMD `INT8` block dots plus integer `L2` residual bounds, bit-identical across the NEON, NEON+SDOT, AVX2, AVX-512 and scalar tiers (`tests/simd_parity.rs`).
  - Dot and `L2` rank by the exact `i128` keys `N_d·D` and `2N_qN_dD − N_d²U_d` (`IntMap`, `rust/src/engine.rs`).
  - Top-`k` certificates and exact rescoring are integer as well. Exact-key ties are broken by record `id` in UTF-8 byte order (`id asc`), never by internal storage slot, across dense search, sparse search and `rrf_fuse`. With `state_hash()` this makes stored state and search results invariant to insertion order, updates, WAL replay and compaction (roadmap 16c, Lean `TieClass`). `list` / `scroll` return storage order.
  - Every search reports `cert.ties_beyond_k` (sparse: `stats["ties_beyond_k"]`): how many candidates share the `k`-th exact key but were not returned. `with_ties=True` returns that whole tie class (`max_results` caps the total, `> k`), so the result is `{ d : key(d) ≥ key_k }`, independent of ids. It costs no extra exact reads: Pass 1 never prunes a class member (roadmap 16d, Lean `tie_class_complete`, `window_complete`). `search_mmr` rejects it.
  - Score thresholds compare the exact integers against the decoded dyadic threshold (`rust/src/threshold.rs`).
  - WAL replay, checkpoints, snapshots and `state_hash` (BLAKE3 over integer rows and canonical payloads) are integer too.
- **Presentation only:** the `score` / `raw_score` floats in results are computed *from* the exact integers after ranking (`RankedHit.exact` keeps the integer). They never feed back into a decision.
- **Exception:** `search_mmr`'s diversity re-rank (`λ·sim − (1−λ)·max_sim`) is `f64`. It uses the same correctly rounded operations, so it is reproducible, but it is not integer.
- **Proved (zero-axiom Lean 4):**
  - `TopKGuardrail`: the interval trichotomy certifies top-`k`.
  - `ShiftEnclosure` and `MetricGuardrail`: the Dot / `L2` maps and per-query shift preserve containment, lazy pruning is sound, and the shifted values fit `i64` (`shift_range`).
  - `WalModel`: crash-prefix replay is deterministic (`crash_prefix_split`).
- **Tested across architectures:** `tests/component_cross_arch.rs::golden_search_transcript` hashes the full search transcript per metric (ids, score bits, every certificate field; serial = parallel). It passes on x86_64 and aarch64 Linux CI, Apple M5 and x86_64 under Rosetta.

### On-disk compatibility & storage caveats
- **Index files (`index.ufv`):** `UFV1` and `UFV2` files are still read and repacked in memory into `UFV3` vertical tiles; the next checkpoint/save writes `UFV3`. A `UFV3` file with any version other than the one this build writes fails with `CorruptIndex("unsupported UFV3 version N")`, and an unrecognized magic fails with `CorruptIndex("invalid index.ufv magic")`.
- **Manifest (`manifest.json`):** only `format_version = 1` is accepted; any other value is rejected with a `CorruptIndex` error that reports the version found. The optional `metadata` string map (`VerifiedStore.metadata` / `set_metadata()`; at most 64 keys, keys 1–128 bytes, values up to 4096 bytes) is omitted when empty, and manifests without it load normally.
- **WAL and payloads:** the WAL is `UFW1` and disk-backed payloads are `UFP1`; a wrong magic or unsupported payload version is also reported as `CorruptIndex` (Python: `CorruptIndexError`).
- **Legacy `v0.2.0` layout:** a directory with `store_state.json`, `index.ufv` and `exact_i16.bin` at its root and no `manifest.json` still loads; the first checkpoint writes `gen_000001` plus `manifest.json` and removes the legacy root files.
- **Integrity scan:** `store.verify()` (or `VerifiedStore::verify_dir(dir)` / Python `VerifiedStore.verify_dir(dir)` without opening the store, under a shared lock) re-checks every `UFP1` payload frame (length, CRC32, JSON), every `UFW1` WAL frame (CRC32, sequence, decoding), `store_state.json`, the `index.ufv` / `exact_i16.bin` header and layout sizes, and every 64 KiB block of every generation file against that generation's `checksums.bin`, returning a per-file report (`ok` / `corrupt` / `missing` / `unchecked`) instead of stopping at the first error. It never repairs anything; a torn final WAL frame is reported as `wal_torn_tail`, not corruption. Each checkpoint and compaction writes `gen_N/checksums.bin` (`UFC1`: a CRC32 per 64 KiB block of `store_state.json`, `index.ufv`, `exact_i16.bin` and `payloads.bin`) before `manifest.json` points at the generation, so bit rot inside `UFV3` vector data is caught; generations written by older builds report the sidecar as `unchecked` until the next checkpoint. `store.scrub(cursor, max_bytes)` re-hashes the same blocks in bounded steps (resume with the returned `next` cursor; a checkpoint in between restarts it) on writable or read-only stores. Hashing costs about 10% of a checkpoint (15 ms of 142 ms for `100k × 768d`, M5). Python `get`, `get_many` and `list` raise `CorruptIndexError` on a damaged payload (Rust: `try_get` / `try_get_many` / `try_list`; the infallible `get_many` / `list` still map it to `null`).
- **Pagination & exact export:** `store.list_page(filter_json, limit, cursor, with_vectors)` returns one page in slot order plus a `next` cursor (`None` when done), at `O(limit)` cost per page. With `with_vectors=True` it also returns the stored vectors as `codes` (`(n, dim)` `int16`, the unit `INT16` codes the index scores with) and `norms` (`float64`). `codes / S_REF * norms[:, None]` reconstructs the vectors to within half a quantization step. `store.upsert_exact(codes, norms, ids, payloads, doc_ids)` imports them exactly: the WAL records the integer codes (vector kind `2` in `UFW1` upsert frames, which older builds reject), so an export → import round trip is bit-identical, search scores included. A cursor is bound to the open handle's slot layout: `compact()`, `clear()` or reopening the store makes it stale, and using it then is an error rather than a silent skip. Records left unchanged during a walk appear exactly once. A record re-upserted mid-walk moves to a later slot, so it can appear again.
- **TTL as data:** put `"expires_at_ms": <Unix ms>` (a non-negative integer, or `null` for none) at the top level of a payload, and the record is hidden from `search`, `search_mmr`, `get`, `list`, `list_page`, `count` and `len` from that instant on. It is removed *inside* the candidate filter, before top-k, so `k` hits still come back when enough unexpired records remain. Expired records cannot be `update`d or `patch_payload`ed, but `upsert` replaces them and `delete` removes them. Expiries are kept in an in-RAM index persisted in `store_state.json`, so a store with nothing expired pays nothing. `purge_expired()` physically deletes them with ordinary `Delete` WAL frames (there is no new op); the zero-axiom Lean theorem `purge_sound` proves a purge at `t` is invisible to every read at `t' ≥ t`. The clock is injectable (`set_clock(now_ms)` / `set_clock()` for the system clock; Rust `set_clock(Arc<dyn Clock>)`). If the wall clock steps backwards, hidden records reappear, but purged ones stay gone. `stats()` reports `ttl_records` and `expired_unpurged`.
- **Point-in-time reads & live backup:** `VerifiedStore.open_readonly(dir, at_seq=N)` replays only the WAL ops with `seq ≤ N` on top of the current generation, which gives the exact state right after op `N`. This is sound by the Lean `crash_prefix_split` theorem and differentially tested against Lean `replay` of every prefix. Reachable seqs run from the last checkpoint's `last_seq` to the final WAL frame, since older history is not retained. `store.backup(dest)` makes a fast backup into a new or empty directory: it hard-links the immutable current generation (copying it if linking fails), copies the WAL up to the handle's `last_seq`, and writes `manifest.json` last. It returns that seq and costs `O(WAL tail)`, compared with the full rewrite `snapshot()` does. It needs a WAL-persisted store, and writers wait while it runs. `open_readonly(dir, at_seq=N).backup(dest)` backs up the state at `N`. Hard-linked files share storage with the source, so copy the backup elsewhere for protection against media failure.
- **Inspect & in-memory:** `python -m ultrafine_vec inspect DIR [--verify] [--json] [--at-seq N]` opens the store read-only and prints its `stats()` (records, tombstones, TTL, generation, WAL and storage sizes, indexes) and metadata. `--verify` adds the offline `verify_dir` scan, which also works on stores too damaged to open. Exit status is `0` for OK, `1` if integrity problems were found, and `2` if the store could not be opened (for example because a writer holds the lock). `VerifiedStore.in_memory(dim=None, metric="cosine")` (Rust `VerifiedStore::in_memory`) creates an explicitly directory-less store.
- **Local filesystems only:** do not place a store on NFS, SMB, other network mounts, or FUSE filesystems. Single-writer exclusion relies on an OS advisory lock on `<dir>/.lock` (`std::fs::File::try_lock`, flock-style), which can be a no-op or client-local on network filesystems, so two writers may both succeed. The memory-mapped `index.ufv`/`exact_i16.bin` and `payloads.bin` files can also return stale data or raise `SIGBUS` if another host modifies or truncates them.
- **Read-only mode:** `VerifiedStore::open_readonly(dir, use_mmap)` (Python: `VerifiedStore.open_readonly(dir)`) takes a shared OS lock on `.lock`: many readers XOR one writer, so a conflicting writer or reader fails with `StoreLocked` / `StoreLockedError`.
- **Never modifies files:** a read-only open does not create `.lock`, delete orphaned generations, or repair the WAL; a torn WAL tail is skipped in memory only (the next writer `load` truncates it). If `.lock` is absent no lock is taken, so that case is best-effort and the store is a point-in-time view.
- **Mutations rejected:** every mutator (including same-directory `save`/`checkpoint`) raises `ReadOnlyStoreError` (Rust: `UltrafineError::ReadOnlyStore`, a `PermissionError` in Python); reads, `metadata`, and `snapshot()`/`save()` into a different directory still work.
- **Closing:** `close()` (or leaving a Python `with` block) flushes the WAL and releases the `.lock` deterministically; afterwards reads still work, but mutations raise `StoreClosedError` (Rust: `UltrafineError::StoreClosed`) instead of writing to disk.

---

## Quickstarts

### 1. Python Core (`VerifiedStore` & `VerifiedIndex`)
~~~python
import json
import numpy as np
from ultrafine_vec import VerifiedIndex, VerifiedStore, rrf_fuse

# Arbitrary dim >= 1 (block-32 zero-padding), WAL + disk payloads + opt-in payload indexes
with VerifiedStore.open_or_create("docs", "./db", metric="cosine", auto_persist=True, use_mmap=True) as store:
    vecs = np.random.randn(4, 384).astype(np.float32)
    store.upsert(
        vecs,
        payloads=[{"tenant": "acme", "year": 2025}, {"tenant": "beta", "year": 2024}, {"tenant": "acme", "year": 2026}, {"tenant": "acme", "year": 2023}],
        ids=["d0", "d1", "d2", "d3"],
        doc_ids=["parent_a", "parent_b", "parent_a", "parent_c"],
    )
    store.create_payload_index("tenant", "keyword")
    store.create_payload_index("year", "integer")
    store.patch_payload("d3", {"year": 2027})

    filt = json.dumps({"op": "and", "filters": [
        {"op": "eq", "key": "tenant", "value": "acme"},
        {"op": "gte", "key": "year", "value": 2025},
    ]})
    assert store.count(filt) == 3
    hits, cert = store.search(vecs[0], k=2, filter_json=filt)
    print(hits[0]["id"], hits[0]["score"], store.stats()["total_pruned"], cert)
    store.snapshot("./db_snapshot")

# Or raw NumPy exact-index API:
idx = VerifiedIndex.from_numpy(vecs, mmap_path="./exact_i16.bin")
ids, scores, cert = idx.search(vecs[0], k=2)

# Sparse vectors (SPLADE / BGE-M3 / BM25 weights) next to the dense one: exact integer scores.
# One scale per collection, persisted: float weights become round_half_even(w * scale) as u16.
with VerifiedStore.open_or_create("hyb", "./hyb", dim=384, sparse_scale=1000) as store:
    store.upsert(vecs[:2], ids=["a", "b"], sparse=[([17, 4051], [0.8, 0.31]), ([17], [0.2])])
    hits, stats = store.search_sparse([17, 4051], [1.0, 0.5], k=10)  # score = exact sum q_j * w_j
    dense, _ = store.search(vecs[0], k=10)
    # Exact RRF: fractions compared by integer cross-multiplication, ties by id, order-independent.
    fused = rrf_fuse([[h["id"] for h in dense], [h["id"] for h in hits]], k=60)
~~~

### 2. LangChain, LlamaIndex & Mem0
~~~python
# LangChain
from langchain_community.embeddings import FastEmbedEmbeddings
from ultrafine_vec.integrations.langchain import UltrafineVectorStore

emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vs = UltrafineVectorStore.from_texts(
    ["Statins inhibit HMG-CoA reductase.", "CRISPR enables targeted DNA cleavage."],
    embedding=emb,
    metadatas=[{"topic": "cardio"}, {"topic": "genetics"}],
)
docs = vs.similarity_search("cholesterol lowering enzymes", k=1, filter={"topic": "cardio"})

# LlamaIndex
from ultrafine_vec.integrations.llamaindex import UltrafineLlamaIndexVectorStore
li_vs = UltrafineLlamaIndexVectorStore(collection_name="papers", persist_dir="./li_db", auto_persist=True)

# Mem0
from ultrafine_vec.integrations.mem0 import UltrafineMem0VectorStore
mem_vs = UltrafineMem0VectorStore(collection_name="memories", embedding_model_dims=384, path="./mem0_db", distance_strategy="cosine")
~~~
*(See [`PYTHON_LIBRARY.md`](PYTHON_LIBRARY.md) for full MMR, score-threshold retriever, `MetadataFilters`, and CRUD examples.)*

### 3. Rig (`crates/rig-ultrafine`)
~~~rust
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
~~~

---

## Repository Map

| Path | Role |
| :--- | :--- |
| `lean/` | Active zero-axiom Lean 4.36.0 proof kernel (`TopKGuardrail`, `VerticalGuardrail`, `WalModel`, `AxiomCheck` with 141 clean symbols, `ultrafine-guard` CLI with 31/31 self-tests). |
| `rocq/` | Frozen Stage 1 M1–M3 Rocq 9.1.1 formalization (20/20 `Print Assumptions` clean). |
| `rust/src/` | Core Rust crate (`ultrafine-vec`): `simd.rs` (`NEON`/`SDOT`, `AVX-512 VNNI`/`BW`, `AVX2`, scalar), `engine.rs` (`VerifiedIndex`, `UFV3` vertical tiles + `UFV2`/`UFV1` repack, `StreamingTopK`, streaming compaction), `wal.rs` (`UFW1` WAL, `manifest.json`, `.lock`), `payload.rs` (`UFP1` `payloads.bin`), `meta_index.rs` (`roaring` + `BTreeMap`), `filter.rs` (`FilterExpr`), `store.rs` (`VerifiedStore`, `StoreManager`), `error.rs`, `py.rs` (PyO3/NumPy). |
| `rust/python/ultrafine_vec/` | Python package (`__init__.py`, `rag.py`) and optional consumer adapters under `integrations/{langchain,llamaindex,mem0}.py`. |
| `rust/tests/` | Rust component, persistence, filter, SIMD parity, `proptest` invariants, and Lean differential tests + Python PyO3 & consumer contract suites. |
| `crates/rig-ultrafine/` | Rig workspace crate (`InsertDocuments`, `VectorStoreIndex<Filter = Filter<Value>>`, blanket `Tool` / `DynamicSearchFilter` / `RetrieveAdapter`). |
| `xtask/` | Workspace verification runner (`cargo xtask verify [--coverage] [--full] [--local-st]`). |
| `bench/` | BEIR parity (`run_beir_parity.py`), v0.2 standalone/integration suites, core pinning (`_cores.py`, `run_pinned.py`), shared competitor settings (`_competitors.py`), `durability_probe.py`, chart generator (`plot_presentation.py` -> `docs/charts/`), and `results.md`. |

---

## Build & Verify

Everything is orchestrated through `cargo xtask` (no `Makefile` or `justfile` at root):

~~~sh
# Fast PR verification gate: fmt, clippy -D warnings, Lean 4 (115 zero-axiom symbols + 25 self-tests),
# Rust nextest suite, maturin wheel rebuild, and Python contract tests
cargo xtask verify

# Full coverage audit (>= 99% Rust & Python line/branch gate)
cargo xtask verify --coverage

# Full release gate: adds real FastEmbed tests (Python & Rig), isolated wheel E2E,
# cargo package --list, cargo publish --dry-run, and optional local PyTorch sentence-transformers
cargo xtask verify --full --local-st

# BEIR quality & exactness parity (scifact & nfcorpus)
.venv-test/bin/python bench/run_beir_parity.py --datasets scifact nfcorpus
~~~
