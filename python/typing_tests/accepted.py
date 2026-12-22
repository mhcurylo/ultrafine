"""Calls that every type checker must accept, with the types it must infer. Checked, never run
(`test_typing_packaging.py`)."""

from pathlib import Path
from typing import TypedDict, assert_type
from uuid import UUID, uuid4

import numpy as np
from numpy.typing import NDArray

from ultrafine_vec import (
    FilterDict,
    FusedHit,
    HybridHit,
    JsonInput,
    JsonValue,
    ListCursor,
    ListPage,
    ListPageWithVectors,
    SearchCertificate,
    SearchHit,
    SearchResult,
    SearchTimings,
    SparseHit,
    StoredRecord,
    StoreView,
    VerifiedIndex,
    VerifiedStore,
    rrf_fuse,
)

row = np.ones(3, dtype=np.float32)
matrix = np.ones((2, 3), dtype=np.float32)
store = VerifiedStore(dim=3, metric="cosine", fsync_policy="batched", fsync_batch_size=8)
with VerifiedStore.open_or_create(Path("a") / "b", dim=3) as opened:
    assert_type(opened, VerifiedStore)

# Vectors: arrays, sequences of floats, and sequences of either.
assert_type(store.upsert(matrix, ids=[1, uuid4()]), list[int | UUID])
store.upsert(np.ones((2, 3)), payloads=[{"a": 1}, {"b": [1, "x", None]}], doc_ids=["d", None])
store.upsert([[1.0, 2.0, 3.0], (1, 2, 3)], sparse=[([1, 2], [0.5, 1.0]), None])
store.upsert([row, row])
store.search_batch([row.astype(np.float64)])
assert_type(store.replace_documents(matrix, doc_ids=["a", "a"]), list[int | UUID])
store.search([1.0, 2.0, 3.0])
rows: list[NDArray[np.float32]] = [row]
assert_type(store.search_batch(rows), list[SearchResult])

# Results.
result = store.search(row, k=5)
assert_type(result, SearchResult)
hits, certificate = result
assert_type(hits, list[SearchHit])
assert_type(certificate, SearchCertificate)
assert_type(hits[0]["id"], int | UUID)
assert_type(hits[0]["score"], float)
assert_type(hits[0]["payload"], dict[str, JsonValue] | None)
assert_type(store.search(row, with_payload=False), SearchResult)
assert_type(store.get(1), StoredRecord | None)
assert_type(store.get_many([1, "7", uuid4()]), list[StoredRecord])
assert_type(store.list(limit=3), list[StoredRecord])
assert_type(store.search_sparse(([1], [1.0])).hits, list[SparseHit])
assert_type(store.search_hybrid(row, ([1], [1.0])).hits, list[HybridHit])
assert_type(rrf_fuse([[hit["id"] for hit in hits], [1, 2]]), list[FusedHit])
store.delete([hit["id"] for hit in hits])

# Filters.
by_key: FilterDict = {"op": "gt", "key": "a", "value": 1}
values = ["x", "y"]
store.search(row, filter=by_key)
store.search(row, filter={"op": "in", "key": "a", "values": values})
store.search(row, filter={"op": "eq", "key": "a", "value": values})
operand: JsonInput = values
store.count(filter={"op": "eq", "key": "a", "value": operand})
tagged: FilterDict = {"op": "in", "key": "a", "values": values}
store.count(filter=tagged)

# Payloads: any mapping with string keys, whatever a checker infers for its values.
store.upsert(matrix, payloads=[{"tags": values}, None])
mixed = [{"tenant": "a", "n": 1}, {"tenant": "b", "n": 2}]
store.upsert(matrix, payloads=mixed)


class Document(TypedDict):
    title: str


document: Document = {"title": "x"}
store.update(1, payload=document)
for record in store.list():
    store.patch_payload(record["id"], record["payload"])
store.search(row, filter={"op": "and", "filters": [by_key, {"op": "is_empty", "key": "a"}]})
store.search(row, filter={"op": "not", "filter": by_key})
store.search_batch(matrix, filters=[by_key, None])

# Views.
with store.view() as view:
    assert_type(view, StoreView)
    dense = view.search(row, k=100, filter=by_key, with_payload=False).hits
    sparse = view.search_sparse(([1], [1.0]), k=100, with_payload=False).hits
    fused = rrf_fuse([[h["id"] for h in dense], [h["id"] for h in sparse]], limit=10)
    records = view.get_many([f["id"] for f in fused])
    assert_type(records[0]["payload"], dict[str, JsonValue])
    assert_type(view.search_batch(matrix, filters=[by_key, None]), list[SearchResult])
    assert_type(view.search_hybrid(row, ([1], [1.0])).hits, list[HybridHit])
    assert_type(view.list_page(), ListPage)
    assert_type(view.list_page(with_vectors=True), ListPageWithVectors)
    assert_type(view.dim, int | None)


def first_hit() -> SearchHit:
    """`StoreView.__exit__` never swallows an exception, so no path falls through."""
    with store.view() as v:
        return v.search(row, k=1).hits[0]


def first_record() -> StoredRecord:
    with VerifiedStore.in_memory(dim=3) as s:
        return s.list(limit=1)[0]


# Pages and cursors.
page = store.list_page()
assert_type(page, ListPage)
store.list_page(cursor=page["next"])
store.list_page(cursor=ListCursor((1, 2)))
full = store.list_page(with_vectors=True)
assert_type(full, ListPageWithVectors)
assert_type(full["codes"], NDArray[np.int16])
store.upsert_exact(
    full["codes"],
    full["norms_q20"],
    [record["id"] for record in full["records"]],
    sparse=full["sparse"],
)
flag = bool(values)
assert_type(store.list_page(with_vectors=flag)["codes"], NDArray[np.int16] | None)
store.scrub(cursor=store.scrub()["next"])

index = VerifiedIndex.from_numpy(matrix)
ids, scores, _ = index.search(row)
assert_type(ids, NDArray[np.int64])
assert_type(scores, NDArray[np.float32])
assert_type(index.search_timed(row)[3], SearchTimings)
assert_type(index.search_timed(row)[3]["scan_ns"], int)
VerifiedIndex.from_numpy(np.ones((2, 3))).search(np.ones(3))
