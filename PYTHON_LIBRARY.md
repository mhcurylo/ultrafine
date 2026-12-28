# `ultrafine-vec` — Python Library Guide

A deterministic embedded vector search library with a SIMD Rust core. A `VerifiedStore` gives the same ids, order and score bits for the same records (ids included) and query, whatever the write history, thread count, batch size or supported platform. It keeps block-32 `INT8` codes in RAM (`~3.5×` less memory than `FP32`) and `INT16` vectors memory-mapped on disk; the top-`k` is exact relative to `INT16` brute force.

---

## 1. Quickstart Usage

The Python blocks of this guide build on each other: run in order, in an empty directory, they work as they are.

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

**Clustering.** `store.cluster_by("tenant")` sets a cluster key and compacts. Every later compaction (`compact()`, or the one `auto_compact_tombstone_ratio` triggers) orders records by that field's key, so `tenant == X` scans one contiguous run instead of scattered rows. On arXiv 1M x 768 with tenants of about 4,000 and 65,000 rows, one query at a time on all cores of Google Cloud `c4`, `c4d` and `c4a` machines, the p50 of a tenant filter is 1.6x to 2.5x lower than in insertion order. Records written after a compaction stay in write order until the next one. Search results, `state_hash` and filter counts do not change. The field needs a payload index (`ValueError` otherwise); `store.cluster_key` reads the key back and `cluster_by(None)` clears it. A filter on any other field gains nothing, and one that matched contiguous rows before (an insertion-time range) may scan more scattered rows after.

**From texts.** `store_from_texts(texts, embed, metadatas=None, ids=None, store=None, text_key="text", batch_size=1024)` calls `embed(chunk) -> (len, dim)` per chunk and upserts each text with payload `{**metadata, text_key: text}`; `store` defaults to a new in-memory cosine store.

```python
from ultrafine_vec import store_from_texts

def embed(texts: list[str]) -> np.ndarray:
    """Counts letters, so that this runs without a model. Call your embedding model here."""
    return np.array([[t.lower().count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts], dtype=np.float32)

texts = ["The cat sat on the mat.", "Rust has no garbage collector.", "A kitten is a young cat."]
notes = store_from_texts(texts, embed, metadatas=[{"topic": "cats"}, {"topic": "code"}, {"topic": "cats"}], ids=[1, 2, 3])
hits, cert = notes.search(embed(["young cats"])[0], k=2, filter={"op": "eq", "key": "topic", "value": "cats"})
for hit in hits:
    print(hit["id"], round(hit["score"], 3), hit["payload"]["text"])
```

**Threads.** `threads=` on every constructor sets the store's budget: `None` (default) uses rayon's global pool, `1` runs every scan on the calling thread and spawns no threads, `n > 1` starts one pool of `n` threads once. `threads=` on `search` / `search_batch` / `search_hybrid` / `search_mmr` caps a single call's share (`1`: inline). Results are bit-identical across all thread settings, and the GIL is released during every search.

**`fork`.** A forked child can search a store it inherited, but it cannot write to, checkpoint, compact, check, copy or close it, even with `threads=1`: those calls raise `ReadOnlyStoreError`, and only the process that opened the store can make them. This also holds for in-memory stores. A child that needs to write opens a store of its own; a directory takes one writer at a time. With `threads=1` no thread is lost in the fork; a store with a pool scans on the calling thread in the child. Do not fork while another thread is in a call on the store.

The default is for one caller at a time. When several Python threads search one store at once, pass `threads=1` to each `search`: by default a scan of 8,192 or more candidates fans out over the pool that all callers share, and a query can wait for the scans of others. On arXiv 1M x 768 without a filter, with one caller per core, `threads=1` lowers the p99 from 238–312 ms to 35–60 ms; it costs about 10% of the throughput on Intel and arm servers and doubles it on AMD ([`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)). `threads=1` on the constructor does the same for every search, but `search_batch` then runs on one thread too. When the queries are available together, use `search_batch` with the default threads.

**asyncio.** There is no async API. Run a call on a thread, with `threads=1` when several run at once:

```python
import asyncio

async def answer(question: str) -> list[str]:
    hits, cert = await asyncio.to_thread(notes.search, embed([question])[0], k=1, threads=1)
    return [hit["payload"]["text"] for hit in hits]

async def main() -> None:
    print(await asyncio.gather(answer("garbage"), answer("mat")))

asyncio.run(main())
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
with VerifiedStore.load("./hybrid_db") as store, store.view() as view:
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
python -m ultrafine_vec inspect ./db --verify --json --at-seq 42
```

`inspect` opens the store read-only (shared lock, never modifies the directory) and prints `stats()` and `metadata`. `--at-seq N` inspects the point-in-time state at WAL sequence `N`; `--verify` runs `VerifiedStore.verify_dir` (which also works on stores too damaged to open); `--json` prints one JSON object. Exit status: `0` OK, `1` integrity problems found, `2` store could not be opened or inspected.

### Filter Language & Payload Indexes

```python
from ultrafine_vec import FilterDict, VerifiedStore

shop = VerifiedStore.in_memory(dim=2)
shop.upsert(
    np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32),
    ids=[1, 2, 3],
    payloads=[
        {"brand": "acme", "price": 20, "tags": ["new"], "added": "2026-01-10"},
        {"brand": "acme", "price": 80, "tags": ["sale", "new"], "added": "2026-03-01"},
        {"brand": "beta", "price": 50, "tags": [], "added": "2025-12-24"},
    ],
)
cheap_or_on_sale: FilterDict = {"op": "and", "filters": [
    {"op": "eq", "key": "brand", "value": "acme"},
    {"op": "or", "filters": [
        {"op": "lt", "key": "price", "value": 30},
        {"op": "contains", "key": "tags", "value": "sale"},
    ]},
]}
hits, cert = shop.search([1.0, 0.0], k=10, filter=cheap_or_on_sale)
assert [hit["id"] for hit in hits] == [1, 2]
assert shop.count(filter={"op": "gte", "key": "added", "value": "2026-01-01"}) == 2
assert shop.delete_by_filter({"op": "not", "filter": {"op": "in", "key": "brand", "values": ["acme"]}}) == 1
```

A filter is a `FilterDict` mapping or the same structure as a JSON string. Every operator rejects unknown or missing keys with `UltrafineValueError`, and non-finite floats (`NaN`, `±Inf`) raise `UltrafineValueError`.

| `op` | Fields | Matches when |
| :--- | :--- | :--- |
| `eq` | `key`, `value` | Field equals `value` |
| `ne` | `key`, `value` | Field is missing or differs from `value` |
| `gt`, `gte`, `lt`, `lte` | `key`, `value` | Field orders `>`, `>=`, `<`, `<=` against `value` |
| `in` | `key`, `values` | An element of a list field, or a field that is not a list, equals one of `values` (`eq` compares a whole list) |
| `nin` | `key`, `values` | `in` does not match, also where the field is missing or an empty list |
| `any` | `key`, `values` | Non-null field (or a list element) equals one of `values` |
| `all` | `key`, `values` | List field holds every value in `values` (or non-null scalar equals every value of a non-empty `values`) |
| `contains` | `key`, `value` | List field has an element equal to `value`, or string field contains string `value` |
| `icontains` | `key`, `value` | String field (or a string element of a list) contains string `value`, case-insensitive |
| `is_empty` | `key` | Field is missing, `None` (`null`), `""`, `[]`, or `{}` |
| `wildcard` | `key` | Always true (`key` is not read) |
| `and`, `or` | `filters` | All (`and`, true if empty) or at least one (`or`, false if empty) of `filters` match |
| `not` | `filter` | `filter` does not match |

- **Dotted keys:** `"a.b"` reads nested objects when the payload has no literal top-level key `"a.b"`.
- **Value comparison:** Numbers compare by value (`int` and `float` compare equal when mathematically equal, e.g. `5 == 5.0`). Strings that both parse as ISO-8601 dates or datetimes (`YYYY-MM-DD[T| ][HH:MM[:SS[.frac]]][Z|±HH[:MM]]`) compare as UTC instants at nanosecond resolution; other strings compare in UTF-8 byte order. Booleans order `False < True`. Values of different JSON types are unequal and unordered (every ordering comparison returns `False`).
- **Missing keys and `null`:** A missing key matches only `ne`, `nin`, `is_empty`, and `wildcard`. On a field whose value is `None` (`null`), `in` with `None` in `values` matches, whereas `any` always returns `False` on `null`.
- **Auto-indexing:** `create_payload_index(field, kind)` creates an index of kind `"keyword"`, `"integer"`, `"float"`, `"bool"`, or `"datetime"` (`drop_payload_index`, `list_payload_indexes` manage them). Before evaluating a filter, missing indexes are also built automatically for `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, and non-empty `in`, `nin`, `any`, `all` (recursing through `and`, `or`, `not`), inferring `"integer"` from `int`, `"float"` from `float`, `"datetime"` from ISO-8601 strings, `"bool"` from `bool` (non-range ops only), and `"keyword"` from other strings (non-range ops only). `contains`, `icontains`, `is_empty`, `wildcard`, empty membership lists, and `None`/container operands do not auto-index. Read-only handles and `StoreView` build missing indexes in memory only. Payload values of another type fall back to payload evaluation, so results always equal a full scan.

### TTL (`expires_at_ms`)

```python
cache = VerifiedStore.in_memory(dim=2)
cache.set_clock(now_ms=1_000)  # a fixed clock for the example; leave it out to use the real time
cache.upsert(np.eye(2, dtype=np.float32), ids=[1, 2], payloads=[{"expires_at_ms": 1_500}, {}])
assert len(cache) == 2
cache.set_clock(now_ms=1_500)
assert len(cache) == 1 and cache.get(1) is None  # hidden, but still stored
assert cache.purge_expired() == 1
```

`expires_at_ms` is a reserved top-level payload key holding an expiry instant in Unix epoch milliseconds: a non-negative `int` (`0..2**64`) or `None` (no expiry). Any other value (negative integer, `float`, `bool`, `str`, container) raises `UltrafineValueError` on write (`upsert`, `upsert_exact`, `update`, `patch_payload`).

- A record with `expires_at_ms <= store.now_ms()` is hidden from `search*`, `get`, `get_many`, `get_sparse`, `list`, `list_page`, `count`, `len()`, `state_hash()`, `update()`, and `patch_payload()`.
- Expired records continue to occupy slots (`stats()["expired_unpurged"]`) until `store.purge_expired()` removes them (writing ordinary deletes to the WAL and returning the count purged) or `compact()` drops tombstones afterwards.
- `store.set_clock(now_ms=N)` freezes the store clock at `N` (Unix ms) for deterministic tests; `store.set_clock(now_ms=None)` restores the system wall clock; `store.now_ms()` reads the current clock. `store.state_hash(now_ms=N)` evaluates expiry at `N`, and `store.view()` freezes `now_ms()` at creation time.

### Durability, CRUD, Pagination, Recovery & Admin

```python
with VerifiedStore.open_or_create("./notes", dim=2, metric="cosine") as db:
    db.upsert(np.eye(2, dtype=np.float32), ids=[1, 2], payloads=[{"v": 1}, {"v": 1}])
    before = db.backup("./notes_backup")  # the sequence number of the last write in the copy
    db.update(1, payload={"v": 2})
    db.delete([2])

    # Copy every record to another store, page by page, bit for bit.
    copy = VerifiedStore.in_memory(dim=2)
    page = db.list_page(limit=1000, with_vectors=True)
    while page["records"]:
        copy.upsert_exact(
            page["codes"],
            page["norms_q20"],
            [r["id"] for r in page["records"]],
            payloads=[r["payload"] for r in page["records"]],
            doc_ids=[r["doc_id"] for r in page["records"]],
            sparse=page["sparse"],
        )
        if page["next"] is None:
            break
        page = db.list_page(limit=1000, cursor=page["next"], with_vectors=True)
    assert copy.state_hash() == db.state_hash()

# The state before the update, read from the write-ahead log.
with VerifiedStore.open_readonly("./notes", at_seq=before) as past:
    assert [r["payload"] for r in past.get_many([1, 2])] == [{"v": 1}, {"v": 1}]
assert VerifiedStore.verify_dir("./notes_backup")["ok"]
```

- **Durability and `fsync_policy`:** Writable directory stores default to `durability="wal"`. Setting `durability="manual"` skips the WAL so writes reach disk only on `checkpoint()` or `save()` (a crash or `close()` loses subsequent writes; a payload of `4 GiB` or more is rejected at `checkpoint()` / `save()` rather than on write). Under `durability="wal"`, `fsync_policy` controls `sync_data()`:
  - `"every_op"` (default): syncs each call's frames before applying; acknowledged writes are durable before readers see them.
  - `"group_commit"`: appends under the store lock and syncs outside it so concurrent writers share one `sync_data()`; acknowledged writes are durable, though a concurrent reader may briefly see an un-synced write that a power loss could drop.
  - `"batched"`: syncs once `fsync_batch_size` (default `64`, `>= 1`) frames are pending or the oldest pending frame is `fsync_batch_ms` ms old (checked at the next write), plus on `flush()`, `close()`, and `checkpoint()`. Survives process crash; power loss can drop pending frames. `fsync_batch_size` and `fsync_batch_ms` require `fsync_policy="batched"`.
  - `"none"`: writes to the OS page cache only; synced on `checkpoint()`, `flush()`, `close()`, or drop. Survives process crash, not power loss.
  - `set_fsync_enabled(False)` (`fsync_enabled()` reads it) disables every fsync/fdatasync barrier process-wide, including checkpoints and directory syncs; files remain crash-consistent via checksums and atomic renames, not power-loss durable (for tests and throwaway runs).
  - Automatic checkpoints run once the WAL reaches `wal_max_bytes` (default `16_777_216` / 16 MiB) or `wal_max_ops` (default `4096`). `flush()` syncs pending WAL writes; `checkpoint()` writes a generation or delta chunk and truncates the WAL.
  - Opening a store for writing copies a WAL that holds writes to a new synced file, up to about `wal_max_bytes`. On a full disk the open fails with `OSError` and changes nothing; `open_readonly` still works. Call `checkpoint()` before `close()` for the fastest next open.
- **Poisoning and maintenance errors:** A failed WAL write or sync, or a failure at or after manifest commit, poisons the handle: all subsequent reads and writes raise `StorePoisonedError` until the store is closed and reopened. Automatic compactions, checkpoints, and disk folds that fail before manifest rename leave the store usable and do not fail the triggering write; `store.stats()["maintenance_error"]` keeps the error until that task kind (or a compaction) succeeds, and later writes retry at growing intervals.
- **CRUD and metadata:** `update(id, vector=..., payload=...) -> bool` replaces the vector, the payload, or both of an existing visible record (preserving `doc_id` and sparse part; returns `False` if missing, deleted, or expired; raises `UltrafineValueError` if neither is given). `patch_payload(id, patch) -> bool` merges mappings recursively; setting a key to `None` stores JSON `null` rather than removing the key. `delete(ids) -> int`, `delete_by_doc_id(doc_id) -> int`, `delete_by_filter(filter) -> int`, and `clear()` remove records. `store.metadata` and `store.set_metadata(mapping)` read and replace a string-to-string map persisted in `manifest.json` (at most `64` keys, keys `1..=128` UTF-8 bytes, values `<= 4096` UTF-8 bytes).
- **Pagination and bit-exact export/import:** `list(filter=None, limit=None)` returns matching records in slot order. `list_page(filter=None, limit=1000, cursor=None, with_vectors=False)` walks the store in `O(limit)` per page using opaque `ListCursor` tokens (`compact()`, `clear()`, or reopening invalidates cursors with `UltrafineValueError`). Passing `with_vectors=True` returns `ListPageWithVectors` (`records`, `codes`, `norms_q20`, `sparse`, `next`), which `upsert_exact(codes, norms_q20, ids, payloads=..., doc_ids=..., sparse=...)` imports bit-identically without re-quantizing.
- **Read-only, point-in-time recovery, backup, and verification:**
  - `VerifiedStore.open_readonly(path, mmap=True, at_seq=None, threads=None)` opens under a shared lock without modifying the directory. `at_seq=N` replays WAL frames with `seq <= N` within `[checkpoint_seq, last_intact_seq]`. If damage corrupts synced WAL frames followed by a later intact frame, `load` and `open_readonly` raise `CorruptIndexError` naming the last readable `seq`; recover with `VerifiedStore.open_readonly(path, at_seq=seq).backup(new_path)`.
  - `store.backup(path) -> int` hard-links immutable generation files (copying across filesystems) and copies the WAL up to `last_seq` (returned) into a new or empty directory (`.lock` aside); requires a WAL-persisted store (use `snapshot(path)` for in-memory or `durability="manual"` stores).
  - `store.verify()` and `VerifiedStore.verify_dir(path)` scan the manifest, `segment.bin`, every `payloads.bin` frame (CRC32 + JSON), `index.ufv` / `exact_i16.bin`, every 64 KiB block against `checksums.bin`, and every WAL frame, returning a `VerifyReport` dict (`ok`, `checks`, `wal_torn_tail`, `blocks_checked`, `payload_frames_checked`, `wal_frames`).
  - `store.scrub(cursor=None, max_bytes=67_108_864)` incrementally re-hashes Main and delta chunks against `checksums.bin`; pass `progress["next"]` back as `cursor` until `None`.

### Exception Hierarchy

Every native library error inherits from `UltrafineError` and a matching Python standard exception:

| Exception | Base classes | Raised for |
| :--- | :--- | :--- |
| `UltrafineError` | `Exception` | Catch-all base; raised directly if a native panic is caught at the FFI boundary |
| `UltrafineValueError` | `UltrafineError`, `ValueError` | Invalid dimension, non-finite vector, out-of-range norm/option, malformed record id or filter, stale cursor, payload depth/TTL violation, unsupported JSON value |
| `StoreClosedError` | `UltrafineError`, `ValueError` | Write, `verify`, `scrub`, or `backup` on a closed store, or any read on a closed `StoreView` |
| `StoreLockedError` | `UltrafineError`, `BlockingIOError` | Directory `.lock` held by another incompatible handle |
| `ReadOnlyStoreError` | `UltrafineError`, `PermissionError` | Mutation attempted on a store from `open_readonly`, or a write, checkpoint, check, copy or `close` in a forked child that inherited the store |
| `StorePoisonedError` | `UltrafineError`, `OSError` | Read or write after a failed WAL write/sync or manifest commit |
| `CorruptIndexError` | `UltrafineError`, `OSError` | Corrupt or missing generation, payload, checksum, or WAL data |
| `UnsupportedFormatError` | `UltrafineError`, `OSError` | On-disk store format version not readable by this build (directory untouched) |

Filesystem I/O failures raise plain `OSError` (`FileNotFoundError`, `FileExistsError`, etc.), and wrong Python argument types (`bool` for a number, `bytes` in JSON, non-float vector array) raise `TypeError`.

### Consumer Framework Integrations

The adapters take and return any string id. One that is not itself a record id is stored under `record_id_from_name(id)`, which is the id the backing `VerifiedStore` shows. All three Python adapters accept `threads=` and support `close()` and `with ...:` context management. The examples use the fake embeddings of each framework, so that they run without a model; pass your own instead.

```python
from langchain_core.embeddings import DeterministicFakeEmbedding
from ultrafine_vec.integrations.langchain import UltrafineVectorStore

with UltrafineVectorStore(DeterministicFakeEmbedding(size=384), persist_directory="./langchain_db") as vs:
    vs.add_texts(
        ["Refunds take five days.", "Shipping is free."],
        metadatas=[{"tenant": "acme"}, {"tenant": "beta"}],
        ids=["refunds", "shipping"],
    )
    retriever = vs.as_retriever(search_kwargs={"k": 1, "filter": {"tenant": "acme"}})
    print(retriever.invoke("How long does a refund take?")[0].page_content)
```

```python
from llama_index.core import MockEmbedding, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from ultrafine_vec.integrations.llamaindex import UltrafineLlamaIndexVectorStore

with UltrafineLlamaIndexVectorStore(persist_dir="./llamaindex_db") as vector_store:
    index = VectorStoreIndex(
        [TextNode(id_="refunds", text="Refunds take five days."), TextNode(id_="shipping", text="Shipping is free.")],
        storage_context=StorageContext.from_defaults(vector_store=vector_store),
        embed_model=MockEmbedding(embed_dim=384),
    )
    print(index.as_retriever(similarity_top_k=1).retrieve("How long does a refund take?")[0].text)
```

The configuration of Mem0's `Memory` accepts only the vector stores that Mem0 ships, so use this adapter directly:

```python
from ultrafine_vec.integrations.mem0 import UltrafineMem0VectorStore

with UltrafineMem0VectorStore(collection_name="memories", embedding_model_dims=2, path="./mem0_db") as memories:
    memories.insert(
        vectors=[[1.0, 0.0], [0.0, 1.0]],
        payloads=[{"data": "Likes tea", "user_id": "ana"}, {"data": "Likes coffee", "user_id": "ben"}],
        ids=["m1", "m2"],
    )
    found = memories.search("tea", [0.9, 0.1], top_k=1, filters={"user_id": "ana"})
    print(found[0].id, found[0].payload)
```

- **LangChain:** `ultrafine_vec.integrations.langchain.UltrafineVectorStore` (`pip install "ultrafine-vec[langchain]"`) — passes `VectorStoreIntegrationTests`; `as_retriever()` gives a `VectorStoreRetriever`, and `.client` is the backing `VerifiedStore`.
- **LlamaIndex:** `ultrafine_vec.integrations.llamaindex.UltrafineLlamaIndexVectorStore` (`pip install "ultrafine-vec[llamaindex]"`) — `BasePydanticVectorStore` with `stores_text=True`, all 14 `FilterOperator`s, MMR, 1:N `ref_doc_id` delete cascade, and `VectorStoreIndex.as_retriever()`. `aquery` runs each search on its own thread; pass `threads=1` for concurrent queries.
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

- **Supported platforms:** Linux (`x86_64`, `aarch64`) and macOS (`arm64`, `x86_64`), Python `>= 3.11`, Rust `>= 1.90`. Windows is not supported. On `x86_64` the AVX-512 kernels need `avx512f`, `avx512bw` and `avx512vl`; other CPUs run AVX2 or, without it, much slower scalar code, with the same results.
- **Format stability (`0.x`):** During `0.x`, on-disk store formats may change between minor releases. A build refuses a version it does not read with `UnsupportedFormatError`, leaving the directory unchanged. `0.5.x` writes version 3 and also opens version 2 (`0.4.x`); its first checkpoint or compaction makes the store version 3, which `0.4.x` does not open. Stores written by `0.3.x` or earlier are not opened. A migration tool, `ultrafine-migrate` (`uvx ultrafine-migrate SRC DST` or `pip install ultrafine-migrate`), converts `0.2.x` and `0.3.x` stores, and directories that `VerifiedIndex.save` wrote in `0.4.x` or earlier. `list_page` and `upsert_exact` provide logical export and import.
- **Single-node embedded library:** Single-writer advisory `.lock` (`File::try_lock`), checksummed `UFW1` WAL crash recovery, atomic `manifest.json` generation swaps, `UFP1` disk-backed payloads, streaming compaction, and `roaring` + sorted-array payload indexes. No distributed sharding or replication.
- **Reference precision:** The top-`k` ids and their order equal an `INT16` brute-force search (`S_REF = 32767`); exact-score ties break by `id` ascending.
- **Linear scan scaling:** Unfiltered exact scan is `O(n)`. Above ~100k–1M vectors, HNSW indexes are faster (see [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)).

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

- **Automated workspace gate:** `cargo xtask verify --coverage` runs `rustfmt`, `clippy -D warnings`, `cargo doc -D warnings`, `cargo test --doc`, Lean 4 zero-axiom gate (`AxiomCheck.lean` + `ultrafine-guard --self-test`), `cargo-nextest` + `cargo-llvm-cov` (`>= 99%` Rust line coverage), `maturin develop`, `mypy --strict`, `mypy.stubtest`, `basedpyright --verifytypes`, the four-checker typing suite (`mypy`, `basedpyright`, `ty`, `pyrefly`), and `pytest --cov-branch` (`>= 99%` Python branch coverage).
- **CI & Releases:** [`.github/workflows/ci.yml`](https://github.com/mhcurylo/ultrafine/blob/main/.github/workflows/ci.yml) and [`.github/workflows/release.yml`](https://github.com/mhcurylo/ultrafine/blob/main/.github/workflows/release.yml) share [`.github/workflows/_pipeline.yml`](https://github.com/mhcurylo/ultrafine/blob/main/.github/workflows/_pipeline.yml), building and testing `abi3-py311` wheels for Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and `sdist` across Python `3.11+` before publishing on `v*` tags.
