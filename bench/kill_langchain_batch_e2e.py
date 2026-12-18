"""retriever.batch end to end: LangChain's VectorStoreRetriever vs UltrafineVectorStore.as_retriever.
arxiv 50k x 768, DeterministicFakeEmbedding(768) for queries, k=10, median of 15 runs."""
import statistics, sys, time
import numpy as np
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import VectorStoreRetriever
from ultrafine_vec.integrations.langchain import UltrafineVectorStore

z = np.load(f"{sys.argv[1]}/bench/cache/arxiv_50k_docs.npz")
D = z["D_fp32"]; n = D.shape[0]
vs = UltrafineVectorStore(embedding=DeterministicFakeEmbedding(size=768))
vs.client.upsert(D, payloads=[{"b": i % 100} for i in range(n)], ids=[str(i) for i in range(n)])
vs.client.create_payload_index("b", "integer")

def med(f, r=15):
    f(); ts = []
    for _ in range(r):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3

for fname, flt in (("none", None), ("20%", {"op": "lt", "key": "b", "value": 20})):
    kw = {"k": 10} | ({"filter": flt} if flt else {})
    stock = VectorStoreRetriever(vectorstore=vs, search_kwargs=kw)
    ours = vs.as_retriever(search_kwargs=kw)
    for nq in (4, 16, 64, 200):
        qs = [f"query {i}" for i in range(nq)]
        assert [[d.id for d in r] for r in stock.batch(qs)] == [[d.id for d in r] for r in ours.batch(qs)]
        a, b = med(lambda: stock.batch(qs)), med(lambda: ours.batch(qs))
        print(f"filter={fname:4s} Q={nq:3d}  stock {a:7.2f} ms | search_batch {b:7.2f} ms | {a/b:4.2f}x")
