"""Real SPLADE sparse and dense+sparse hybrid search (D-033): ultrafine vs Qdrant server vs
Qdrant Edge on BEIR corpora encoded by `embed_beir.py` (bge-small, dense) and `embed_splade.py`
(`naver/splade-cocondenser-ensembledistil`, sparse).

- **Sparse:** exact top-k by dot product. ultrafine quantizes weights to integers
  (`sparse_scale`) and returns the exact integer top-k; Qdrant scores float32 weights through
  its inverted index (exact). Both are compared with the float brute force (`ExSet`).
- **Hybrid:** dense top-`H` + sparse top-`H`, fused by RRF (`k = 60`, both lists weighted 1),
  top-10. Dense legs are exact on every system (ultrafine certified exact; Qdrant FP32 with
  `exact=True`), so the fused result has one right answer: RRF over the exact FP32 dense and
  float sparse rankings (`ExSet`).
- nDCG@10 against BEIR qrels for every row. One query per call, `--cores` budget; ultrafine
  sparse runs on one thread, Qdrant with `cores` search threads.

Usage: bench/.venv/bin/python bench/bench_sparse_hybrid.py [--datasets scifact fiqa] [--cores 4]
"""

from __future__ import annotations

import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from _cores import cores_from_argv  # noqa: E402

CORES, CORES_DESC = cores_from_argv()

import argparse  # noqa: E402
from importlib.metadata import version  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import qdrant_edge as qe  # noqa: E402
from qdrant_client import models  # noqa: E402

import _competitors as comp  # noqa: E402
import ultrafine_vec as uf  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
K, H, RRF_K = 10, 50, 60
SPARSE_SCALE = 1000  # SPLADE weights are < 4: integer weights stay < 4000 <= 65535
QDRANT_HTTP, QDRANT_GRPC = 16353, 16354


def rows_of(indptr, indices, values, i):
    s, e = indptr[i], indptr[i + 1]
    return indices[s:e], values[s:e]


def sparse_gt(sp, n_d: int, k: int) -> tuple[list[list[int]], list[list[int]]]:
    """Float brute force: (top-k, top-H) doc indices per query, ties by index."""
    order = np.argsort(sp["D_indices"], kind="stable")
    terms = sp["D_indices"][order]
    docs = np.repeat(np.arange(n_d), np.diff(sp["D_indptr"]))[order]
    vals = sp["D_values"][order]
    bounds = np.searchsorted(terms, np.arange(terms.max() + 2))
    top_k, top_h = [], []
    for qi in range(len(sp["Q_indptr"]) - 1):
        qidx, qval = rows_of(sp["Q_indptr"], sp["Q_indices"], sp["Q_values"], qi)
        sc = np.zeros(n_d, dtype=np.float64)
        for t, w in zip(qidx, qval):
            if t + 1 < len(bounds):
                a, b = bounds[t], bounds[t + 1]
                np.add.at(sc, docs[a:b], w * vals[a:b].astype(np.float64))
        rank = np.lexsort((np.arange(n_d), -sc))
        pos = rank[sc[rank] > 0]
        top_k.append(pos[:k].tolist())
        top_h.append(pos[:H].tolist())
    return top_k, top_h


def rrf(lists: list[list[int]], k: int) -> list[int]:
    score: dict[int, float] = {}
    for lst in lists:
        for r, d in enumerate(lst, 1):
            score[d] = score.get(d, 0.0) + 1.0 / (RRF_K + r)
    return [d for d, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:k]]


def ndcg10(preds: list[list[int]], doc_ids, query_ids, qrels) -> float:
    tot = 0.0
    for qi, p in enumerate(preds):
        rel = qrels.get(str(query_ids[qi]), {})
        dcg = sum((1.0 / np.log2(r + 2)) for r, d in enumerate(p[:10]) if str(doc_ids[d]) in rel)
        idcg = sum(1.0 / np.log2(r + 2) for r in range(min(10, len(rel))))
        tot += dcg / idcg if idcg else 0.0
    return tot / len(preds)


def load_qrels(path: Path) -> dict[str, set[str]]:
    q: dict[str, set[str]] = {}
    with path.open() as f:
        next(f)
        for line in f:
            a = line.rstrip("\n").split("\t")
            if len(a) >= 3 and int(float(a[2])) > 0:
                q.setdefault(a[0], set()).add(a[1])
    return q


def run(ds: str, tmp: Path, q_client, only_ultrafine: bool = False) -> list[dict]:
    dense = np.load(CACHE / f"{ds}__BAAI__bge-small-en-v1.5.npz")
    sp = dict(np.load(CACHE / f"{ds}__splade.npz"))
    assert (dense["doc_ids"] == sp["doc_ids"]).all() and (dense["query_ids"] == sp["query_ids"]).all()
    D = np.ascontiguousarray(dense["D_fp32"], dtype=np.float32)
    Q = np.ascontiguousarray(dense["Q_fp32"], dtype=np.float32)
    n_d, dim, n_q = D.shape[0], D.shape[1], Q.shape[0]
    doc_ids, query_ids = dense["doc_ids"], dense["query_ids"]
    qrels = load_qrels(CACHE / ds / "qrels" / "test.tsv")
    nnz_d = len(sp["D_indices"]) / n_d
    nnz_q = len(sp["Q_indices"]) / n_q
    print(f"\n=== {ds}: {n_d:,} docs x {dim}d + SPLADE ({nnz_d:.0f} nnz/doc, {nnz_q:.0f} nnz/query), {n_q} queries ===")

    gt_sparse, gt_sparse_h = sparse_gt(sp, n_d, K)
    dense_rank = [np.lexsort((np.arange(n_d), -(D @ q)))[:H].tolist() for q in Q]
    gt_hybrid = [rrf([dense_rank[qi], gt_sparse_h[qi]], K) for qi in range(n_q)]
    qsp = [rows_of(sp["Q_indptr"], sp["Q_indices"], sp["Q_values"], qi) for qi in range(n_q)]
    dsp = [rows_of(sp["D_indptr"], sp["D_indices"], sp["D_values"], i) for i in range(n_d)]
    rows: list[dict] = []

    def record(mode: str, engine: str, threads: str, build_s: float, fn, gt) -> None:
        fn(0)
        lats, preds = [], []
        for qi in range(n_q):
            t0 = time.perf_counter()
            preds.append(fn(qi))
            lats.append((time.perf_counter() - t0) * 1e3)
        a = np.asarray(lats)
        ex = np.mean([set(p[:K]) == set(g[:K]) for p, g in zip(preds, gt)])
        row = {
            "dataset": ds, "n_docs": n_d, "mode": mode, "engine": engine, "threads": threads,
            "build_s": build_s, "p50_ms": float(np.percentile(a, 50)), "p99_ms": float(np.percentile(a, 99)),
            "mean_ms": float(a.mean()), "exact_set": float(ex), "ndcg10": ndcg10(preds, doc_ids, query_ids, qrels),
        }
        rows.append(row)
        print(
            f"  {mode:6s} | {engine:42s} | {threads:4s} | bld={build_s:6.2f}s | p50={row['p50_ms']:7.3f} "
            f"p99={row['p99_ms']:7.3f} ms | ExSet={100 * ex:6.2f}% | nDCG@10={row['ndcg10']:.4f}"
        )

    # --- ultrafine: one store holding dense + sparse parts ---
    t0 = time.perf_counter()
    st = uf.VerifiedStore(name=ds, dim=dim, metric="cosine", sparse_scale=SPARSE_SCALE)
    for s in range(0, n_d, 10_000):
        e = min(n_d, s + 10_000)
        st.upsert(D[s:e], ids=[str(i) for i in range(s, e)], sparse=[(dsp[i][0].tolist(), dsp[i][1].tolist()) for i in range(s, e)])
    st.save(str(tmp / f"{ds}_uf"))
    st.close()
    st = uf.VerifiedStore.load(str(tmp / f"{ds}_uf"), mmap=True)
    uf_build = time.perf_counter() - t0

    def uf_sparse(qi, k=K):
        hits, _ = st.search_sparse(qsp[qi][0].tolist(), qsp[qi][1].tolist(), k=k)
        return [int(h["id"]) for h in hits]

    def uf_hybrid(qi, parallel):
        dh, _ = st.search(Q[qi], k=H, threads=None if parallel else 1)
        sh, _ = st.search_sparse(qsp[qi][0].tolist(), qsp[qi][1].tolist(), k=H)
        fused = uf.rrf_fuse([[h["id"] for h in dh], [h["id"] for h in sh]], k=RRF_K, limit=K)
        return [int(f["id"]) for f in fused]

    record("sparse", "ultrafine search_sparse (exact int)", "1T", uf_build, uf_sparse, gt_sparse)
    record("hybrid", "ultrafine dense + sparse + rrf_fuse", "1T", uf_build, lambda qi: uf_hybrid(qi, False), gt_hybrid)
    if CORES > 1:
        record("hybrid", "ultrafine dense + sparse + rrf_fuse", f"{CORES}T", uf_build, lambda qi: uf_hybrid(qi, True), gt_hybrid)
    st.close()
    del st
    if only_ultrafine:
        return rows

    # --- Qdrant server: named dense (HNSW+INT8 like every other suite) + sparse vectors ---
    col = f"sh_{ds}"

    def build_qdrant() -> None:
        q_client.create_collection(
            col,
            vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"splade": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))},
            hnsw_config=models.HnswConfigDiff(m=32, ef_construct=128),
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, always_ram=True)
            ),
        )
        for s in range(0, n_d, 1000):
            pts = [
                models.PointStruct(
                    id=i,
                    vector={
                        "dense": D[i].tolist(),
                        "splade": models.SparseVector(indices=dsp[i][0].tolist(), values=dsp[i][1].tolist()),
                    },
                )
                for i in range(s, min(n_d, s + 1000))
            ]
            q_client.upsert(col, points=pts, wait=True)

    q_build = comp.qdrant_cached(q_client, col, n_d, build_qdrant, build_threads=CORES)
    qs = [models.SparseVector(indices=a.tolist(), values=b.tolist()) for a, b in qsp]
    fusion = models.RrfQuery(rrf=models.Rrf(k=RRF_K))

    def q_sparse(qi):
        r = q_client.query_points(col, query=qs[qi], using="splade", limit=K)
        return [int(p.id) for p in r.points]

    def q_hybrid(qi, dense_params):
        r = q_client.query_points(
            col,
            prefetch=[
                models.Prefetch(query=Q[qi].tolist(), using="dense", limit=H, params=dense_params),
                models.Prefetch(query=qs[qi], using="splade", limit=H),
            ],
            query=fusion,
            limit=K,
        )
        return [int(p.id) for p in r.points]

    hnsw = models.SearchParams(hnsw_ef=128, quantization=models.QuantizationSearchParams(rescore=True, oversampling=3.0))
    record("sparse", "Qdrant 1.20 sparse (inverted index)", "srv", q_build, q_sparse, gt_sparse)
    record("hybrid", "Qdrant 1.20 RRF (dense exact FP32)", "srv", q_build, lambda qi: q_hybrid(qi, comp.qdrant_exact()), gt_hybrid)
    record("hybrid", "Qdrant 1.20 RRF (dense HNSW+INT8 3x)", "srv", q_build, lambda qi: q_hybrid(qi, hnsw), gt_hybrid)

    # --- Qdrant Edge (in-process), same layout ---
    cfg = qe.EdgeConfig(
        vectors={"dense": qe.EdgeVectorParams(size=dim, distance=qe.Distance.Cosine)},
        sparse_vectors={"splade": qe.EdgeSparseVectorParams()},
        hnsw_config=qe.HnswIndexConfig(m=32, ef_construct=128, full_scan_threshold=10_000, max_indexing_threads=CORES),
        quantization_config=qe.ScalarQuantizationConfig(type=qe.ScalarType.Int8, quantile=0.99, always_ram=True),
        max_search_threads=CORES,
    )

    def build_edge(d: Path) -> None:
        sh = qe.EdgeShard.create(str(d), cfg)
        for s in range(0, n_d, 4000):
            pts = [
                qe.Point(id=i, vector={"dense": D[i].tolist(), "splade": qe.SparseVector(dsp[i][0].tolist(), dsp[i][1].tolist())})
                for i in range(s, min(n_d, s + 4000))
            ]
            sh.update(qe.UpdateOperation.upsert_points(pts))
        sh.optimize()
        sh.flush()
        sh.close()

    edge_dir, e_build = comp.dir_cached(
        f"edge{version('qdrant-edge-py')}_sh_{ds}",
        build_edge,
        build_threads=CORES,
    )
    edge = qe.EdgeShard.load(str(edge_dir), cfg)
    es = [qe.SparseVector(a.tolist(), b.tolist()) for a, b in qsp]

    def e_sparse(qi):
        r = edge.query(qe.QueryRequest(limit=K, query=qe.Query.Nearest(es[qi], using="splade")))
        return [int(p.id) for p in r]

    def e_hybrid(qi, dense_params):
        r = edge.query(
            qe.QueryRequest(
                limit=K,
                prefetches=[
                    qe.Prefetch(limit=H, query=qe.Query.Nearest(Q[qi].tolist(), using="dense"), params=dense_params),
                    qe.Prefetch(limit=H, query=qe.Query.Nearest(es[qi], using="splade")),
                ],
                query=qe.Fusion.Rrf(k=RRF_K),
            )
        )
        return [int(p.id) for p in r]

    record("sparse", "Qdrant Edge sparse (inverted index)", f"{CORES}T", e_build, e_sparse, gt_sparse)
    record("hybrid", "Qdrant Edge RRF (dense exact FP32)", f"{CORES}T", e_build, lambda qi: e_hybrid(qi, comp.edge_params(exact=True)), gt_hybrid)
    record("hybrid", "Qdrant Edge RRF (dense HNSW+INT8 3x)", f"{CORES}T", e_build, lambda qi: e_hybrid(qi, comp.edge_params()), gt_hybrid)
    edge.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["scifact", "fiqa"])
    ap.add_argument("--only-ultrafine", action="store_true")
    a = ap.parse_args()
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="uf_sparse_", dir=CACHE) as td:
        tmp = Path(td)
        if a.only_ultrafine:
            for ds in a.datasets:
                rows += run(ds, tmp, None, only_ultrafine=True)
        else:
            proc, client, _ = comp.start_qdrant(comp.qdrant_storage(), QDRANT_HTTP, QDRANT_GRPC, CORES)
            try:
                for ds in a.datasets:
                    rows += run(ds, tmp, client)
            finally:
                comp.stop_qdrant(proc, client)
    out = CACHE / "v4_sparse_hybrid.json"
    out.write_text(json.dumps({"hardware": comp.hardware(CORES_DESC), "rrf_k": RRF_K, "prefetch": H, "rows": rows}, indent=2))
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
