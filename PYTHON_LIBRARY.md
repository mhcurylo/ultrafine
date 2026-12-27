# `ultrafine-vec` — Python Library Guide

A deterministic embedded vector search library with a SIMD Rust core. A `VerifiedStore` gives the same ids, order and score bits for the same records (ids included) and query, whatever the write history, thread count, batch size or supported platform. It keeps block-32 `INT8` codes in RAM (`~3.5×` less memory than `FP32`) and `INT16` vectors memory-mapped on disk; the top-`k` is exact relative to `INT16` brute force.

---

## 1. Quickstart Usage

### Mutable `VerifiedStore` (WAL + `UFP1` Disk Payloads + Payload Indexes + `FilterExpr`)

```python
import numpy as np
from ultrafine_vec import FilterDict, VerifiedStore

with VerifiedStore.open_or_create(
    "./db",
    name="docs",
    dim=384,
    metric="cosine",
    fsync_policy="batched",
    auto_compact_tombstone_ratio=0.35,
) as store:
    vecs = np.random.randn(4, 384).astype(np.float32)
    store.upsert(
        vecs,
        payloads=[{"tenant": "acme", "rank": i} for i in range(4)],
        ids=[0, 1, 2, 3],
        doc_ids=["doc_a", "doc_a", "doc_b", "doc_c"],
    )

    # Opt-in payload indexes (missing keys are also auto-indexed on filter use)
    store.create_payload_index("tenant", "keyword")
    store.create_payload_index("rank", "integer")
    assert store.patch_payload(0, {"rank": 99}) is True

    flt: FilterDict = {"op": "eq", "key": "tenant", "value": "acme"}  # or the same as a JSON string
    assert store.count(filter=flt) >= 1
    hits, cert = store.search(vecs[0], k=2, filter=flt, dedup_by_doc_id=True)
    # Ties at the k-th exact score: cert.ties_beyond_k says how many were left out;
    # with_ties=True returns them all (max_results=N caps the total, N > k).
    hits, cert = store.search(vecs[0], k=2, with_ties=True, max_results=8)
    mmr_hits, _ = store.search_mmr(vecs[0], k=2, fetch_k=4, lambda_mult=0.5)
    # A new version of doc_a with one chunk; its other records are deleted in the same write
    store.replace_documents(vecs[3:], doc_ids=["doc_a"], payloads=[{"tenant": "acme"}])
    print(store.stats()["total_pruned"], store.stats()["payload_disk_bytes"])
    store.snapshot("./db_backup")
```

**Ids.** A record id is 16 bytes: an integer in `0..2**64` or a `uuid.UUID`. Arguments take either one or its exact text (`"7"`, `"550e8400-e29b-41d4-a716-446655440000"`); results return an `int` or a `UUID`, equal to what was passed in, except that the nil UUID is the id `0`. `ids=None` gives each record a random UUID. For any other name use `record_id_from_name(name)`, the name's version 5 UUID under a fixed namespace, and keep the name in the payload if it is needed back: the store holds only the id. `bool` raises `TypeError`; a string that is no id raises `UltrafineValueError`. Exact-score ties sort by the id's 128-bit value, so numbers sort numerically and before UUIDs. `doc_id` is a separate, optional string that groups the records of one source document.

**Signatures.** What a method acts on is positional-only, and every option, `k` included, is keyword-only: `store.search(query, k=5)`, `store.list(filter=...)`. Paths are `str` or `os.PathLike`. `ids`, `payloads` and the other per-record columns take any `Sequence`; type checkers refuse a NumPy array of ids, so pass `ids.tolist()`.

**Types.** Every type in the signatures (`RecordId`, `RecordIdLike`, `SearchHit`, `StoredRecord`, `FilterLike`, `Metric`, ...) can be imported from `ultrafine_vec` at runtime. A filter built outside the call needs an annotation to type-check: `f: FilterDict = {"op": "eq", "key": "tenant", "value": "acme"}`. Payloads are mappings, and a filter key that its `op` does not define raises `UltrafineValueError`.

**Results.** Every `VerifiedStore` search returns a NamedTuple that unpacks as a 2-tuple: `SearchResult(hits, certificate)` from `search`, `search_mmr` and each row of `search_batch`; `SparseSearchResult(hits, stats)` from `search_sparse`; `HybridSearchResult(hits, certificate)` from `search_hybrid`, with `certificate.postings_scored` set. `search_batch` takes the same options as `search`, plus `filters` (one filter per query).

**Persistence.** A writable directory store logs every write to its WAL before the call returns (`durability="wal"`, the default; synced per `fsync_policy`). With `durability="manual"` writes reach the directory only through `checkpoint()` or `save()`; a crash or `close()` loses the rest. `mmap=True` (the default) maps the `INT16` exact rows instead of reading them into memory. `VerifiedStore(path=...)` creates a store and raises `FileExistsError` if the directory already holds one; `load` opens an existing store; `open_or_create` does either, and raises `UltrafineValueError` when a given `dim` or `metric` differs from the stored one. `fsync_batch_size` and `fsync_batch_ms` need `fsync_policy="batched"`.

**Copies.** `save(path)` and `snapshot(path)` replace a store that is already in `path`, whatever it holds. `backup(path)` refuses a directory that is not empty.

**Clustering.** `store.cluster_by("tenant")` sets a cluster key and compacts. Every later compaction (`compact()`, or the one `auto_compact_tombstone_ratio` triggers) orders records by that field's key, so `tenant == X` scans one contiguous run instead of scattered rows. On arXiv 1M x 768 with tenants of about 4,000 and 65,000 rows, one query at a time on all cores of Google Cloud `c4d`, `c4`, `c2d` and `c4a` machines and on 4 threads of an Apple M5, the p50 of a tenant filter is 1.6x to 3.9x lower than in insertion order. Records written after a compaction stay in write order until the next one. Search results, `state_hash` and filter counts do not change. The field needs a payload index (`ValueError` otherwise); `store.cluster_key` reads the key back and `cluster_by(None)` clears it. A filter on any other field gains nothing, and one that matched contiguous rows before (an insertion-time range) may scan more scattered rows after.

**From texts.** `store_from_texts(texts, embed, metadatas=None, ids=None, store=None, text_key="text", batch_size=1024)` calls `embed(chunk) -> (len, dim)` per chunk and upserts each text with payload `{**metadata, text_key: text}`; `store` defaults to a new in-memory cosine store.

```python
from ultrafine_vec import store_from_texts

store = store_from_texts(texts, embed, metadatas=metas)
hits, cert = store.search(embed(["query"])[0], k=5)
```

**Threads.** `threads=` on every constructor sets the store's budget: `None` (default) uses rayon's global pool, `1` runs every scan on the calling thread and spawns no threads (`fork`-safe), `n > 1` starts one pool of `n` threads once. `threads=` on `search` / `search_batch` / `search_hybrid` / `search_mmr` caps a single call's share (`1`: inline). Results are bit-identical across all thread settings, and the GIL is released during every search.

The default is for one caller at a time. When several Python threads search one store at once, pass `threads=1` to each `search`: by default a scan of 8,192 or more candidates fans out over the pool that all callers share, and a query can wait for the scans of others. `threads=1` on the constructor does the same for every search, but `search_batch` then runs on one thread too. When the queries are available together, use `search_batch` with the default threads.

**asyncio.** There is no async API. Run a call on a thread, with `threads=1` when several run at once:

```python
hits, cert = await asyncio.to_thread(store.search, query, k=5, threads=1)
```

### Sparse & Exact Hybrid Search (`search_sparse`, `search_hybrid`, `rrf_fuse`)

```python
from ultrafine_vec import VerifiedStore, rrf_fuse

with VerifiedStore.open_or_create(
    "./hybrid_db",
    name="hybrid",
    dim=384,
    metric="cosine",
    sparse_scale=1000,
) as store:
    store.upsert(
        vecs,
        ids=[0, 1, 2, 3],
        sparse=[([1, 7], [1.2, 0.5]), ([7], [2.0]), None, ([1], [0.9])],
    )
    sparse_hits, stats = store.search_sparse(([1, 7], [1.0, 1.0]), k=2)
    hybrid_hits, cert = store.search_hybrid(vecs[0], ([1, 7], [1.0, 1.0]), k=2, w_dense=1, w_sparse=1)
    print(cert.postings_scored)  # sparse postings the hybrid scan scored
    fused = rrf_fuse([[0, 1], [1, 0]], k=60)
```

### Consistent Reads (`view`) and `with_payload`

Each call on a store reads its newest version, so a write between two calls can make them disagree. `store.view()` returns a `StoreView` of the store as it is at that moment. All its reads (`search*`, `get`, `get_many`, `get_sparse`, `list`, `list_page`, `count`, `state_hash`) see the same records at the same TTL time.

```python
query, terms = vecs[0], ([1, 7], [1.0, 1.0])
with store.view() as view:
    dense = view.search(query, k=100, with_payload=False).hits
    sparse = view.search_sparse(terms, k=100, with_payload=False).hits
    fused = rrf_fuse([[h["id"] for h in dense], [h["id"] for h in sparse]], limit=10)
    records = view.get_many([f["id"] for f in fused])  # payloads of the 10 winners only
```

`with_payload=False` skips the payload reads: each hit's `payload` is `None`; ids, scores and certificate are unchanged. For a single search whose hits are all used, keep the default.

Writers do not wait for a view. An open view keeps its version in memory: usually the parts written since, but after a compaction a full copy of the old index. Close it (`with`, or `close()`) when the reads are done.

### CLI Inspection

```sh
ultrafine inspect ./db --verify
python -m ultrafine_vec inspect ./db --verify --json
```

### Consumer Framework Integrations

The adapters take and return any string id. One that is not itself a record id is stored under `record_id_from_name(id)`, which is the id the backing `VerifiedStore` shows.

- **LangChain:** `ultrafine_vec.integrations.langchain.UltrafineVectorStore` (`pip install "ultrafine-vec[langchain]"`) — passes `VectorStoreIntegrationTests`; `as_retriever()` gives a `VectorStoreRetriever`, and `.client` is the backing `VerifiedStore`.
- **LlamaIndex:** `ultrafine_vec.integrations.llamaindex.UltrafineLlamaIndexVectorStore` (`pip install "ultrafine-vec[llamaindex]"`) — `BasePydanticVectorStore` with `stores_text=True`, all 14 `FilterOperator`s, MMR, 1:N `ref_doc_id` delete cascade, and `VectorStoreIndex.as_retriever()`. `aquery` runs each search on its own thread, so for concurrent queries pass a store opened with `threads=1` as `verified_store`.
- **Mem0:** `ultrafine_vec.integrations.mem0.UltrafineMem0VectorStore` (`pip install "ultrafine-vec[mem0]"`) — 11-method `VectorStoreBase` + `search_batch`, strict no-upsert `update`, WAL-logged writes, enhanced filter dict, and `[0, 1]` score normalization.
- **Rig (Rust):** `rig-ultrafine` (`cargo add rig-ultrafine`) — `InsertDocuments`, `VectorStoreIndex`, blanket `Tool` / `DynamicSearchFilter` / `RetrieveAdapter`.

### Coming from FAISS or Qdrant

- **Order of results.** `search` returns `(hits, certificate)`, the best hit first; FAISS returns `(distances, labels)`. With fewer than `k` candidates the list is shorter, not padded with `-1`.
- **Row numbers.** FAISS numbers the rows itself. For the same, pass `ids=range(len(matrix))` to `upsert`; `allowed_ids` then takes the place of an `IDSelector`.
- **Cosine.** Cosine stores normalize vectors themselves. `faiss.IndexFlatIP` gives cosine only for vectors that you normalize first.
- **Scores and thresholds.** `score` is higher for better hits on every metric: on a cosine store a negative cosine gives `0`, on an L2 store it is `1 / (1 + distance)`. `raw_score` is the cosine or the distance itself. For a threshold on the cosine or the L2 distance, as in Qdrant, pass `threshold_on_raw=True`; on an L2 store it then keeps hits with `raw_score <= score_threshold`.
- **Filters.** Qdrant's `must`, `should` and `must_not` are `and`, `or` and `not` of a list of filters: `{"op": "not", "filter": {"op": "or", "filters": [...]}}` for `must_not`.
- **Payloads.** `with_payload` is `True` or `False`; it does not select fields.

---

## 2. Supported Platforms & Limits

- **Supported platforms:** Linux (`x86_64`, `aarch64`) and macOS (`arm64`, `x86_64`), Python `>= 3.11`, Rust `>= 1.89`. Windows is not supported.
- **Format stability (`0.x`):** During `0.x`, on-disk store formats may change between minor releases. A build refuses a version it does not read with `UnsupportedFormatError`, leaving the directory unchanged. `0.5.0` writes version 3 and also opens version 2 (`0.4.x`); its first checkpoint or compaction makes the store version 3, which `0.4.x` does not open. Stores written by `0.3.x` or earlier are not opened. A migration tool, `ultrafine-migrate` (`uvx ultrafine-migrate SRC DST` or `pip install ultrafine-migrate`), converts `0.2.x` and `0.3.x` stores, and directories that `VerifiedIndex.save` wrote in `0.4.x` or earlier. `list_page` and `upsert_exact` provide logical export and import.
- **Single-node embedded library:** Single-writer advisory `.lock` (`File::try_lock`), checksummed `UFW1` WAL crash recovery, atomic `manifest.json` generation swaps, `UFP1` disk-backed payloads, streaming compaction, and `roaring` + sorted-array payload indexes. No distributed sharding or replication.
- **Reference precision:** The top-`k` ids and their order equal an `INT16` brute-force search (`S_REF = 32767`); exact-score ties break by `id` ascending.
- **Linear scan scaling:** Unfiltered exact scan is `O(n)`. Above ~100k–1M vectors, HNSW indexes are faster, but approximate and dependent on insertion history (see [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)).

---

## 3. How `ultrafine-vec` Works

1. **Reference fixed-point integer bridge (`S_REF = 32767`):** Widens `float32` / `float64` vectors of any dimension `dim >= 1` (zero-padded to a multiple of `32`) to exact 15-bit `i16` integers stored in `exact_i16.bin` (`mmap` or memory).
2. **Compressed RAM layout:**
   - Asymmetric blockwise `INT8` (`32` dims/block): `u8` codes + `i16` zero-point + `u16` step per block.
   - The codes of a row are contiguous and padded to a multiple of `128` dimensions.
   - Whole-vector integer `L2` residual norm per document: `R_i = ceil(‖d_i - d̂_i‖₂)`.
3. **Pure-integer SIMD scan + Cauchy–Schwarz interval bounds:**
   - Computes midpoint integer dot products using `NEON` / `SDOT` / `i8mm` on `aarch64` and `AVX2` / `AVX-512 VNNI` on `x86_64`, plus a single integer multiply `err_i = Q_l2 · R_i + Q_res_l2 · d̂_l2` for `[val_i - err_i, val_i + err_i]`.
4. **Pruning and exact rescoring:**
   - Computes `tau` (`k`-th largest lower bound) and `sigma` (`(k+1)`-th largest upper bound).
   - Documents with `hi_i < tau` are pruned; boundary documents straddling the cutoff are rescored in exact `i16` arithmetic.
5. **Formal verification chain (zero axioms):**
   - Core interval arithmetic, metric reductions, sparse/RRF ordering, and WAL algebra are proved in Lean 4 with zero axioms (`AxiomCheck.lean`) and differential-tested against `ultrafine-guard`.

---

## 4. Verification & Releases

- **Automated workspace gate:** `cargo xtask verify --coverage` runs `rustfmt`, `clippy -D warnings`, `cargo doc -D warnings`, `cargo test --doc`, Lean 4 zero-axiom gate (`AxiomCheck.lean` + `ultrafine-guard --self-test`), `cargo-nextest` + `cargo-llvm-cov` (`>= 99%` Rust line coverage), `maturin develop`, `mypy --strict`, `mypy.stubtest`, `basedpyright --verifytypes`, and `pytest --cov-branch` (`>= 99%` Python branch coverage).
- **CI & Releases:** [`.github/workflows/ci.yml`](https://github.com/mhcurylo/ultrafine/blob/main/.github/workflows/ci.yml) and [`.github/workflows/release.yml`](https://github.com/mhcurylo/ultrafine/blob/main/.github/workflows/release.yml) share [`.github/workflows/_pipeline.yml`](https://github.com/mhcurylo/ultrafine/blob/main/.github/workflows/_pipeline.yml), building and testing `abi3-py311` wheels for Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and `sdist` across Python `3.11+` before publishing on `v*` tags.
