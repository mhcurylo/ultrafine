"""Batches of 8 and 256 against the competition: every engine through its own batch API, unfiltered
and with a 1% payload filter (`g == 0`, g = row % 100), at `--cores` threads.

Rows, per dataset and filter:
  - ultrafine `VerifiedStore` (cosine, payload index on `g`): `search` vs `search_batch`
  - FAISS `IndexFlatIP` (exact FP32) and `IndexHNSWFlat` (M=32, efC=128, efS=128): one
    `search` call per query vs one per batch; filtered through `IDSelectorBatch`
  - USearch HNSW f32 (M=32, efC=128, efS=128): unfiltered only (no filtered batch API)
  - Qdrant 1.20 server, exact FP32 and HNSW+INT8 with 3x rescore (the `standalone_systems`
    settings): `query_points` vs `query_batch_points` over gRPC
Q=1 rows send the same queries one call at a time; Q=8 and Q=256 (`--batches`) send blocks of that
size. Rows report per-call p50/p99 and the amortized ms per query. ExSet@10 is measured against filtered FP32 brute force.

Usage (repo root): bench/.venv/bin/python bench/bench_batch_competitors.py --cores 8 arxiv768_100k arxiv768_1m
Writes bench/cache/batch_competitors.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from _cores import cores_from_argv  # noqa: E402

CORES, CORES_DESC = cores_from_argv()  # before any engine import
import _competitors as comp  # noqa: E402
import faiss  # noqa: E402
from qdrant_client import models  # noqa: E402
from ultrafine_vec import VerifiedStore  # noqa: E402
from usearch.index import Index as UsearchIndex  # noqa: E402
from usearch.index import MetricKind, ScalarKind  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
BATCHES = [1, 8, 256]
MOD = 100  # g = row % MOD; the filter keeps g == 0 (1%)
QDRANT_HTTP_PORT, QDRANT_GRPC_PORT = 6343, 6344


def stats(batch_lats_s: list[float], n_queries: int, preds: list[list[int]], gt: np.ndarray) -> dict:
    lat = np.array(batch_lats_s) * 1e3
    exset = float(np.mean([set(p) == set(g.tolist()) for p, g in zip(preds, gt, strict=True)]))
    total = float(lat.sum())
    return {
        "p50_ms": float(np.percentile(lat, 50)),
        "p99_ms": float(np.percentile(lat, 99)),
        "ms_per_query": total / n_queries,
        "qps": n_queries / total * 1e3,
        "exset": exset,
    }


def run(name: str, fn, Q: np.ndarray, gt: np.ndarray, rows: list, meta: dict) -> None:
    """`fn(Qb) -> list[list[int]]` for a block of queries; Q = 1 sends one row at a time."""
    fn(Q[: max(BATCHES)])  # warm
    for bq in BATCHES:
        lats, preds = [], []
        for i in range(0, len(Q), bq):
            t0 = time.perf_counter()
            out = fn(Q[i : i + bq])
            lats.append(time.perf_counter() - t0)
            preds += out
        r = {**meta, "engine": name, "q": bq, **stats(lats, len(Q), preds, gt)}
        rows.append(r)
        print(
            f"  {meta['filter']:>4} | {name:<34} | Q={bq:<3} | batch p50 {r['p50_ms']:8.3f} p99 {r['p99_ms']:8.3f} ms"
            f" | {r['ms_per_query']:7.3f} ms/q {r['qps']:8.0f} QPS | ExSet {r['exset']:.3f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--queries", type=int, default=1024)
    ap.add_argument("--batches", default="1,8,256")
    ap.add_argument("-k", type=int, default=10)
    a = ap.parse_args()
    BATCHES[:] = [int(b) for b in a.batches.split(",")]
    k = a.k
    faiss.omp_set_num_threads(CORES)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="uf_bq_") as td:
        q_proc, q_client, _ = comp.start_qdrant(Path(td) / "qdrant", QDRANT_HTTP_PORT, QDRANT_GRPC_PORT, CORES)
        try:
            for name in a.names:
                z = np.load(CACHE / f"{name}.npz")
                D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
                Q = np.ascontiguousarray(np.resize(z["Q_fp32"], (a.queries, D.shape[1])), dtype=np.float32)
                n, dim = D.shape
                g = np.arange(n) % MOD
                allowed = np.flatnonzero(g == 0).astype(np.int64)
                print(f"== {name}: n={n} d={dim} queries={len(Q)} k={k} cores={CORES_DESC}", flush=True)

                flat = faiss.IndexFlatIP(dim)
                flat.add(D)
                sel = faiss.IDSelectorBatch(allowed)
                gt = {"none": flat.search(Q, k)[1], "1%": flat.search(Q, k, params=faiss.SearchParameters(sel=sel))[1]}
                builds: dict[str, float] = {}

                t0 = time.perf_counter()
                store = VerifiedStore.in_memory(dim=dim)
                store.create_payload_index("g", "integer")
                for s in range(0, n, 50_000):
                    e = min(n, s + 50_000)
                    store.upsert(D[s:e], payloads=[{"g": int(j % MOD)} for j in range(s, e)], ids=[str(j) for j in range(s, e)])
                builds["ultrafine"] = time.perf_counter() - t0

                t0 = time.perf_counter()
                hnsw = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
                hnsw.hnsw.efConstruction = 128
                hnsw.add(D)
                builds["faiss_hnsw"] = time.perf_counter() - t0

                t0 = time.perf_counter()
                us = UsearchIndex(ndim=dim, metric=MetricKind.IP, dtype=ScalarKind.F32, connectivity=32,
                                  expansion_add=128, expansion_search=128)
                us.add(np.arange(n, dtype=np.uint64), D, threads=CORES)
                builds["usearch"] = time.perf_counter() - t0

                col = f"bq_{name}"
                t0 = time.perf_counter()
                if q_client.collection_exists(col):
                    q_client.delete_collection(col)
                q_client.create_collection(
                    col,
                    vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
                    hnsw_config=models.HnswConfigDiff(m=32, ef_construct=128),
                    quantization_config=models.ScalarQuantization(
                        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, always_ram=True)
                    ),
                )
                q_client.create_payload_index(col, "g", models.PayloadSchemaType.INTEGER)
                for s in range(0, n, 10_000):
                    e = min(n, s + 10_000)
                    q_client.upload_collection(col, vectors=D[s:e], payload=[{"g": int(j % MOD)} for j in range(s, e)],
                                               ids=list(range(s, e)), parallel=1)
                comp.wait_qdrant_green(q_client, col)
                builds["qdrant"] = time.perf_counter() - t0
                print("  build s: " + ", ".join(f"{e} {s:.1f}" for e, s in builds.items()), flush=True)

                q_hnsw = models.SearchParams(hnsw_ef=128, quantization=models.QuantizationSearchParams(rescore=True, oversampling=3.0))
                q_exact = comp.qdrant_exact()
                for fname in ("none", "1%"):
                    meta = {"dataset": name, "filter": fname, "cores": CORES}
                    uf_f = None if fname == "none" else json.dumps({"op": "eq", "key": "g", "value": 0})
                    q_f = None if fname == "none" else models.Filter(must=[models.FieldCondition(key="g", match=models.MatchValue(value=0))])
                    fp = None if fname == "none" else faiss.SearchParameters(sel=sel)
                    hp = faiss.SearchParametersHNSW(efSearch=128) if fname == "none" else faiss.SearchParametersHNSW(sel=sel, efSearch=128)

                    def uf(Qb, uf_f=uf_f):
                        if len(Qb) == 1:
                            hits, _ = store.search(Qb[0], k=k, filter_json=uf_f)
                            return [[int(h["id"]) for h in hits]]
                        return [[int(h["id"]) for h in hits] for hits, _ in store.search_batch(Qb, k=k, filter_json=uf_f)]

                    def qd(Qb, params, q_f=q_f):
                        if len(Qb) == 1:
                            return [[int(p.id) for p in q_client.query_points(col, query=Qb[0].tolist(), limit=k,
                                                                              search_params=params, query_filter=q_f).points]]
                        reqs = [models.QueryRequest(query=q.tolist(), limit=k, params=params, filter=q_f) for q in Qb]
                        return [[int(p.id) for p in r.points] for r in q_client.query_batch_points(col, requests=reqs)]

                    gtf = gt[fname]
                    run("ultrafine VerifiedStore", uf, Q, gtf, rows, meta)
                    run("FAISS Flat (exact FP32)", lambda Qb, fp=fp: flat.search(Qb, k, params=fp)[1].tolist(), Q, gtf, rows, meta)
                    run("FAISS HNSW efS128", lambda Qb, hp=hp: hnsw.search(Qb, k, params=hp)[1].tolist(), Q, gtf, rows, meta)
                    if fname == "none":
                        run("USearch HNSW f32 efS128",
                            lambda Qb: np.atleast_2d(us.search(Qb, k, threads=CORES).keys).astype(np.int64).tolist(), Q, gtf, rows, meta)
                    run("Qdrant exact (FP32, gRPC)", lambda Qb: qd(Qb, q_exact), Q, gtf, rows, meta)
                    run("Qdrant HNSW+INT8 3x (gRPC)", lambda Qb: qd(Qb, q_hnsw), Q, gtf, rows, meta)
                rows.append({"dataset": name, "builds_s": builds})
                q_client.delete_collection(col)
                del store, hnsw, us, flat
        finally:
            comp.stop_qdrant(q_proc, q_client)
    out = CACHE / "batch_competitors.json"
    out.write_text(json.dumps({"hardware": comp.hardware(CORES_DESC), "cores": CORES, "k": k, "batches": BATCHES, "rows": rows}, indent=2))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
