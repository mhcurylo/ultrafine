"""retriever.batch with an embedder that releases the GIL for `ms` per query (ONNX / HTTP stand-in).
arxiv 50k x 768, k=10, unfiltered and 20% filter, median of 7 runs."""
import statistics, sys, time
import numpy as np
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import VectorStoreRetriever
from ultrafine_vec.integrations.langchain import UltrafineVectorStore

class SleepEmb(DeterministicFakeEmbedding):
    ms: float = 0.0
    def embed_query(self, text: str) -> list[float]:
        time.sleep(self.ms / 1e3)
        return super().embed_query(text)

z = np.load(f"{sys.argv[1]}/bench/cache/arxiv_50k_docs.npz")
D = z["D_fp32"]; n = D.shape[0]
emb = SleepEmb(size=768)
vs = UltrafineVectorStore(embedding=emb)
vs.client.upsert(D, payloads=[{"b": i % 100} for i in range(n)], ids=[str(i) for i in range(n)])
vs.client.create_payload_index("b", "integer")

def med(f, r=7):
    f(); ts = []
    for _ in range(r):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3

for ms in (2.0, 20.0):
    emb.ms = ms
    for fname, flt in (("none", None), ("20%", {"op": "lt", "key": "b", "value": 20})):
        kw = {"k": 10} | ({"filter": flt} if flt else {})
        stock = VectorStoreRetriever(vectorstore=vs, search_kwargs=kw)
        ours = vs.as_retriever(search_kwargs=kw)
        for nq in (4, 16, 64):
            qs = [f"query {i}" for i in range(nq)]
            a, b = med(lambda: stock.batch(qs)), med(lambda: ours.batch(qs))
            print(f"embed={ms:4.0f}ms filter={fname:4s} Q={nq:3d}  stock {a:7.2f} ms | search_batch {b:7.2f} ms | {a/b:4.2f}x", flush=True)
