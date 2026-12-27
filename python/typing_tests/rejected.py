"""Calls that every type checker must refuse, one per line. Checked, never run
(`test_typing_packaging.py`)."""

from datetime import datetime

import numpy as np

from ultrafine_vec import VerifiedStore

row = np.ones(3, dtype=np.float32)
store = VerifiedStore(dim=3)

# Every line below is a type error.
VerifiedStore("docs")
VerifiedStore(metric="euclid")
VerifiedStore(fsync_policy="always")
VerifiedStore(durability="none")
store.search(row, 5)
store.search(row, top_k=5)
store.search(row, k="5")
store.search(row, k=5.0)
store.search(np.ones(3, dtype=np.int32))
store.search(row, filter={"op": "eq", "key": "a"})
store.search(row, filter={"op": "equals", "key": "a", "value": 1})
store.search(row, filter={"op": "in", "key": "a", "values": 3})
store.search(row, filter={"op": "eq", "key": "a", "value": 1, "vaule": 2})
store.search_hybrid(row, ([1], [1.0]), w_dense=0.5)
store.upsert([[1.0, 2.0, 3.0]], payloads=["text"])
store.upsert([[1.0, 2.0, 3.0]], doc_ids=[7])
store.replace_documents([[1.0, 2.0, 3.0]])
store.replace_documents([[1.0, 2.0, 3.0]], doc_ids=[None])
store.get(1.5)
store.get(None)
print(store.search(row).hits[0]["scor"])
print(store.search(row).hit)
print(store.search(row).hits[0]["payload"]["title"])
store.search(row, with_payload=["title"])
store.view().upsert([[1.0, 2.0, 3.0]])
store.view().delete([1])
print(store.get(1)["payload"])
print(store.dim + 1)
print(store.list_page()["codes"].shape)
store.list_page(cursor=(0, 1))
store.list_page(cursor=store.scrub()["next"])
store.scrub(cursor=(0, 0, 0, 0))
store.create_payload_index("tenant", "text")
store.upsert([[1.0, 2.0, 3.0]], payloads=[{1: "a"}])
store.search(row, filter={"op": "eq", "key": "a", "value": datetime(2026, 1, 1)})
store.search(row, filter={"op": "in", "key": "a", "values": [{"a", "b"}]})
VerifiedStore(metric="ip")
VerifiedStore(path="db", fsync_policy="batched:8")
VerifiedStore(fsync_policy="batched")
VerifiedStore(durability="manual")
VerifiedStore(mmap=False)
VerifiedStore(path=None, wal_max_ops=100)
store.upsert_exact(np.zeros((1, 3), dtype=np.int16), np.zeros(1, dtype=np.uint64), [1], sparse=[([1], [0.5])])
store.search(row).certificate.k = 1
