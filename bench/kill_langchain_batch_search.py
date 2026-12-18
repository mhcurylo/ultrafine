"""Kill test: does routing LangChain retriever .batch() to VerifiedStore.search_batch pay?

A = LangChain's default Runnable.batch shape: ThreadPoolExecutor(default workers), one
    adapter similarity search per query (embedding excluded).
B = one VerifiedStore.search_batch call (what a batch override would do after embedding).
Wall time for the whole batch, median of R repetitions, arxiv 50k x 768.
"""
import json, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from langchain_core.embeddings import DeterministicFakeEmbedding
from ultrafine_vec.integrations.langchain import UltrafineVectorStore

root = sys.argv[1]
z = np.load(f"{root}/bench/cache/arxiv_50k_docs.npz")
D, Q = z["D_fp32"], z["Q_fp32"]
n = D.shape[0]
vs = UltrafineVectorStore(embedding=DeterministicFakeEmbedding(size=768))
store = vs.client
store.upsert(D, payloads=[{"b": i % 100} for i in range(n)], ids=[str(i) for i in range(n)])
store.create_payload_index("b", "integer") if hasattr(store, "create_payload_index") else None
R = 15
filters = {"none": None, "20%": json.dumps({"op": "lt", "key": "b", "value": 20})}
lc_filters = {"none": None, "20%": {"op": "lt", "key": "b", "value": 20}}

def med(f):
    f()
    ts = []
    for _ in range(R):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3

for fname in filters:
    for nq in (4, 16, 64, 200):
        qs = [np.ascontiguousarray(Q[i % len(Q)]) for i in range(nq)]
        qa = np.ascontiguousarray(np.stack(qs))
        def a():
            with ThreadPoolExecutor() as ex:
                list(ex.map(lambda q: vs.similarity_search_by_vector(q, k=10, filter=lc_filters[fname]), qs))
        def b():
            store.search_batch(qa, k=10, filter_json=filters[fname])
        def s():
            for q in qs: store.search(q, k=10, filter_json=filters[fname])
        ta, tb, ts_ = med(a), med(b), med(s)
        print(f"filter={fname:4s} Q={nq:3d}  threaded-invoke {ta:7.2f} ms | search_batch {tb:7.2f} ms | sequential {ts_:7.2f} ms | A/B {ta/tb:4.2f}x")
