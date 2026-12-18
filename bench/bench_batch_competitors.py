"""Batches of 8 and 256 against the competition: every engine through its own batch API, unfiltered
and with two 1% payload filters at `--cores` threads: strided `g == 0` (g = row % 100, one allowed
row in every 100) and clustered `c == 0` (c = row * 100 // n, the first n/100 rows).

Rows, per dataset and filter:
  - ultrafine `VerifiedStore` (cosine, mmap, payload indexes on `g` and `c`): `search` vs `search_batch`
  - FAISS `IndexFlatIP` (exact FP32) and `IndexHNSWFlat` (M=32, efC=128, efS=128): one
    `search` call per query vs one per batch; filtered through `IDSelectorBatch`
  - USearch HNSW f32 (M=32, efC=128, efS=128): unfiltered only (no filtered batch API)
  - cwida/PDX IVF F32 and SQ8 with nprobe = every cluster (ADSampling prunes dimensions, so not an
    exact scan); filtered through `filtered_search(row_ids)`. `pdxearch` accepts 1D queries only, so
    Q=8 and Q=256 call `search` once per query.
  - Qdrant Edge (in-process, exact FP32 and HNSW+INT8 with 3x rescore, `--cores` data segments):
    `query` (Q=1) vs native `query_batch` (`QueryBatchRequest`)
  - Qdrant 1.20 server, exact FP32 and HNSW+INT8 with 3x rescore (the `standalone_systems`
    settings): `query_points` vs `query_batch_points` over gRPC
  - zvec 0.9 (read-only mmap, inverted indexes on `g` and `c`), Flat FP32 and HNSW+INT8 (M=32,
    efC=128, ef=128, 3x FP32 refine): no batch API and one thread per query, so Q=8 and Q=256
    dispatch the block's `query` calls over a `--cores`-thread pool (`_competitors.ZVEC_BATCH_METHOD`)
Q=1 rows send the same queries one call at a time; Q=8 and Q=256 (`--batches`) send blocks of that
size. Rows report per-call p50/p99 and the amortized ms per query. Engines whose requests are Python
objects (Qdrant Edge, zvec) build them before the timer; `prep_share` is that build time over the
timed time. `--queries` tiles the dataset's
queries; ExSet@10 counts only the distinct ones (`exset_queries`) and is tie-safe: a result passes when
it is k distinct allowed rows each scoring at least the k-th f64 score of the filtered f64 brute force
(`_competitors.topk_f64`, `exset_tie_safe`). Rec@10 is against the same f64 top-k, same queries.
FAISS HNSW, USearch and Qdrant indexes are built once (`_competitors.cached_index`) and reused by
later thread counts; build times are not measured here.

Usage (repo root): bench/.venv/bin/python bench/bench_batch_competitors.py --cores 8 arxiv768_100k arxiv768_1m
Writes bench/cache/batch_competitors.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from _cores import cores_from_argv  # noqa: E402

CORES, CORES_DESC = cores_from_argv()  # before any engine import
import _competitors as comp  # noqa: E402
import faiss  # noqa: E402
import qdrant_edge as qe  # noqa: E402
from pdxearch import IndexPDXIVF, IndexPDXIVFSQ8  # noqa: E402
from qdrant_client import models  # noqa: E402
from ultrafine_vec import VerifiedStore  # noqa: E402
from usearch.index import Index as UsearchIndex  # noqa: E402
from usearch.index import MetricKind, ScalarKind  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
BATCHES = [1, 8, 256]
MOD = 100  # g = row % MOD, c = row * MOD // n; each filter keeps 1%
QDRANT_HTTP_PORT, QDRANT_GRPC_PORT = 6343, 6344


def stats(batch_lats_s: list[float], n_queries: int, acc: tuple[float, float], prep_s: float) -> dict:
    lat = np.array(batch_lats_s) * 1e3
    total = float(lat.sum())
    return {
        "p50_ms": float(np.percentile(lat, 50)),
        "p99_ms": float(np.percentile(lat, 99)),
        "ms_per_query": total / n_queries,
        "qps": n_queries / total * 1e3,
        "exset": acc[0],
        "recall": acc[1],
        "prep_share": prep_s * 1e3 / total,
    }


def run(name: str, fn, Q: np.ndarray, check, rows: list, meta: dict, prep=None, method: str | None = None) -> None:
    """`fn(prep(Qb)) -> list[list[int]]` for a block of queries; Q = 1 sends one row at a time.
    `prep` (default identity) builds the engine's request objects before the timer."""
    prep = prep or (lambda Qb: Qb)
    fn(prep(Q[: max(BATCHES)]))  # warm
    for bq in BATCHES:
        lats, preds, prep_s = [], [], 0.0
        for i in range(0, len(Q), bq):
            t0 = time.perf_counter()
            x = prep(Q[i : i + bq])
            t1 = time.perf_counter()
            out = fn(x)
            lats.append(time.perf_counter() - t1)
            prep_s += t1 - t0
            preds += out
        r = {**meta, "engine": name, "q": bq, **stats(lats, len(Q), check(preds), prep_s)}
        if method is not None and bq > 1:
            r["method"] = method
        rows.append(r)
        print(
            f"  {meta['filter']:>12} | {name:<34} | Q={bq:<3} | batch p50 {r['p50_ms']:8.3f} p99 {r['p99_ms']:8.3f} ms"
            f" | {r['ms_per_query']:7.3f} ms/q {r['qps']:8.0f} QPS | ExSet {r['exset']:.3f} Rec {r['recall']:.3f}"
            f" | prep {r['prep_share']:.1%}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--queries", type=int, default=1024)
    ap.add_argument("--batches", default="1,8,256")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--only-ultrafine", action="store_true")
    a = ap.parse_args()
    BATCHES[:] = [int(b) for b in a.batches.split(",")]
    k = a.k
    faiss.omp_set_num_threads(CORES)
    rows: list[dict] = []
    q_proc, q_client = (None, None) if a.only_ultrafine else comp.start_qdrant(comp.qdrant_storage(), QDRANT_HTTP_PORT, QDRANT_GRPC_PORT, CORES)[:2]
    try:
        for name in a.names:
            z = np.load(CACHE / f"{name}.npz")
            D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
            Q = np.ascontiguousarray(np.resize(z["Q_fp32"], (a.queries, D.shape[1])), dtype=np.float32)
            n_distinct = min(len(z["Q_fp32"]), a.queries)  # np.resize tiles: rows [0, n_distinct) are distinct
            n, dim = D.shape
            rows_ = np.arange(n)
            g, c = rows_ % MOD, rows_ * MOD // n
            allowed = {"1%": np.flatnonzero(g == 0).astype(np.int64), "1% clustered": np.flatnonzero(c == 0).astype(np.int64)}
            payloads = [{"g": int(g[j]), "c": int(c[j])} for j in range(n)]
            print(f"== {name}: n={n} d={dim} queries={len(Q)} ({n_distinct} distinct, scored) k={k} cores={CORES_DESC}", flush=True)

            if not a.only_ultrafine:
                flat = faiss.IndexFlatIP(dim)
                flat.add(D)
                sels = {f: faiss.IDSelectorBatch(a) for f, a in allowed.items()}
            Qd = Q[:n_distinct]
            grading = {
                "distinct_queries": n_distinct,
                "timing_queries": len(Q),
                "exset_queries": n_distinct,
                "ground_truth_ref": "f64 oracle (topk_f64; ExSet tie-safe, zero epsilon)",
            }
            gt = {"none": comp.topk_f64(D, Qd, k)} | {f: comp.topk_f64(D, Qd, k, rows=a) for f, a in allowed.items()}

            mem_store = VerifiedStore.in_memory(dim=dim)
            mem_store.create_payload_index("g", "integer")
            mem_store.create_payload_index("c", "integer")
            for s in range(0, n, 50_000):
                e = min(n, s + 50_000)
                mem_store.upsert(D[s:e], payloads=payloads[s:e], ids=[str(j) for j in range(s, e)])
            uf_dir = Path(tempfile.mkdtemp(prefix=f"uf_batch_{name}_"))
            try:
                mem_store.save(str(uf_dir))
                mem_store.close()
                del mem_store
                store = VerifiedStore.load(str(uf_dir), mmap=True)
                for fname in ("none", "1%", "1% clustered"):
                    if not a.only_ultrafine:
                        break
                    meta = {"dataset": name, "filter": fname, "cores": CORES, **grading}
                    fkey = "g" if fname == "1%" else "c"
                    uf_f = None if fname == "none" else json.dumps({"op": "eq", "key": fkey, "value": 0})

                    def uf(Qb, uf_f=uf_f):
                        if len(Qb) == 1:
                            hits, _ = store.search(Qb[0], k=k, filter_json=uf_f)
                            return [[int(h["id"]) for h in hits]]
                        return [[int(h["id"]) for h in hits] for hits, _ in store.search_batch(Qb, k=k, filter_json=uf_f)]

                    def gtf(preds, fname=fname):
                        p = preds[:n_distinct]
                        return comp.exset_tie_safe(D, Qd, p, gt[fname], allowed.get(fname)), comp.recall_at_k(p, gt[fname])

                    run("ultrafine VerifiedStore (mmap)", uf, Q, gtf, rows, meta)

                if not a.only_ultrafine:
                    def build_hnsw():
                        h = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
                        h.hnsw.efConstruction = 128
                        h.add(D)
                        return h

                    hnsw, _ = comp.faiss_cached(f"hnsw_ip_m32_efc128_{name}", build_hnsw, build_threads=CORES)
                    us, _ = comp.usearch_cached(
                        f"hnsw_ip_f32_m32_efc128_{name}",
                        lambda: UsearchIndex(ndim=dim, metric=MetricKind.IP, dtype=ScalarKind.F32, connectivity=32,
                                             expansion_add=128, expansion_search=128),
                        lambda i: i.add(np.arange(n, dtype=np.uint64), D, threads=CORES),
                        build_threads=CORES,
                    )
                    edge, _ = comp.edge_shard(
                        uf_dir / "edge", dim, "cosine", CORES, D,
                        payloads=payloads, indexes={"g": "integer", "c": "integer"},
                        cache_key=f"bq_edge_{name}_gc", build_threads=CORES,
                    )
                    edge_method = f"{comp.EDGE_BATCH_METHOD}; {comp.last_edge_segments()} segments"
                    zpool = ThreadPoolExecutor(CORES)

                    zv = {
                        kind: comp.zvec_cached(f"bq_{name}_gc", kind, "cosine", D, CORES, {"g": g, "c": c})[0]
                        for kind in ("flat", "hnsw_int8")
                    }
                    zv_hnsw_p = comp.zvec_hnsw_params(128, refine=3.0)

                    pdx = {}
                    for label, pdx_key, cls in (
                        ("PDX IVF F32 all probes", f"ivf_f32_cosine_{name}", IndexPDXIVF),
                        ("PDX IVF SQ8 all probes", f"ivf_sq8_cosine_{name}", IndexPDXIVFSQ8),
                    ):
                        ix, _ = comp.pdx_cached(
                            pdx_key,
                            cls,
                            {"num_dimensions": dim, "distance_metric": "cosine", "normalize": True, "n_threads": CORES},
                            D,
                            build_threads=CORES,
                        )
                        pdx[label] = ix

                    col = f"bq_{name}_gc"

                    def build_qdrant():
                        q_client.create_collection(
                            col,
                            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
                            hnsw_config=comp.qdrant_hnsw_config(),
                            quantization_config=comp.qdrant_int8(),
                        )
                        for key in ("g", "c"):
                            q_client.create_payload_index(col, key, models.PayloadSchemaType.INTEGER)
                        for s in range(0, n, 10_000):
                            e = min(n, s + 10_000)
                            q_client.upload_collection(col, vectors=D[s:e], payload=payloads[s:e], ids=list(range(s, e)), parallel=1)

                    comp.qdrant_cached(q_client, col, n, build_qdrant, build_threads=CORES, min_indexed=comp.qdrant_min_indexed(n, dim))
                    q_state = comp.last_qdrant_state()

                    q_hnsw = comp.qdrant_hnsw_params()
                    q_exact = comp.qdrant_exact()
                    edge_exact_p = comp.edge_params(exact=True)
                    edge_hnsw_p = comp.edge_params()
                    for fname in ("none", "1%", "1% clustered"):
                        meta = {"dataset": name, "filter": fname, "cores": CORES, **grading, "qdrant_state": q_state}
                        fkey = "g" if fname == "1%" else "c"
                        sel = sels.get(fname)
                        uf_f = None if fname == "none" else json.dumps({"op": "eq", "key": fkey, "value": 0})
                        edge_f = None if fname == "none" else qe.Filter(must=[qe.FieldCondition(key=fkey, match=qe.MatchValue(value=0))])
                        q_f = None if fname == "none" else models.Filter(must=[models.FieldCondition(key=fkey, match=models.MatchValue(value=0))])
                        z_f = None if fname == "none" else f"{fkey} = 0"
                        fp = None if fname == "none" else faiss.SearchParameters(sel=sel)
                        hp = faiss.SearchParametersHNSW(efSearch=128) if fname == "none" else faiss.SearchParametersHNSW(sel=sel, efSearch=128)

                        def uf(Qb, uf_f=uf_f):
                            if len(Qb) == 1:
                                hits, _ = store.search(Qb[0], k=k, filter_json=uf_f)
                                return [[int(h["id"]) for h in hits]]
                            return [[int(h["id"]) for h in hits] for hits, _ in store.search_batch(Qb, k=k, filter_json=uf_f)]

                        def qedge_prep(Qb, params, edge_f=edge_f):
                            if len(Qb) == 1:
                                return comp.edge_request(Qb[0], k, params, edge_f)
                            return comp.edge_batch_request(Qb, k, params, edge_f)

                        def qedge(x):
                            if isinstance(x, qe.QueryRequest):
                                return [comp.edge_run(edge, x)]
                            return comp.edge_query_batch(edge, x)

                        def zv_prep(Qb, zp):
                            return [comp.zvec_query(q, zp) for q in Qb]

                        def zv_run(zqs, col, z_f=z_f):
                            if len(zqs) == 1:
                                return [comp.zvec_run(col, zqs[0], k, z_f)]
                            return comp.zvec_search_many(col, zqs, k, z_f, zpool)

                        def qd(Qb, params, q_f=q_f):
                            if len(Qb) == 1:
                                return [[int(p.id) for p in q_client.query_points(col, query=Qb[0].tolist(), limit=k,
                                                                                  search_params=params, query_filter=q_f).points]]
                            reqs = [models.QueryRequest(query=q.tolist(), limit=k, params=params, filter=q_f) for q in Qb]
                            return [[int(p.id) for p in r.points] for r in q_client.query_batch_points(col, requests=reqs)]

                        def gtf(preds, fname=fname):
                            p = preds[:n_distinct]
                            return comp.exset_tie_safe(D, Qd, p, gt[fname], allowed.get(fname)), comp.recall_at_k(p, gt[fname])

                        run("ultrafine VerifiedStore (mmap)", uf, Q, gtf, rows, meta)
                        run("FAISS Flat (exact FP32)", lambda Qb, fp=fp: flat.search(Qb, k, params=fp)[1].tolist(), Q, gtf, rows, meta)
                        run("FAISS HNSW efS128", lambda Qb, hp=hp: hnsw.search(Qb, k, params=hp)[1].tolist(), Q, gtf, rows, meta)
                        for label, ix in pdx.items():
                            allow = None if sel is None else allowed[fname].astype(np.uint64)

                            def pd(Qb, ix=ix, allow=allow):
                                npr = ix.num_clusters
                                if allow is None:
                                    return [np.asarray(ix.search(q, k, nprobe=npr)[0]).astype(np.int64).tolist() for q in Qb]
                                return [np.asarray(ix.filtered_search(q, k, allow, nprobe=npr)[0]).astype(np.int64).tolist() for q in Qb]

                            run(label, pd, Q, gtf, rows, meta)
                        if fname == "none":
                            run("USearch HNSW f32 efS128",
                                lambda Qb: np.atleast_2d(us.search(Qb, k, threads=CORES).keys).astype(np.int64).tolist(), Q, gtf, rows, meta)
                        run("Qdrant Edge exact (FP32)", qedge, Q, gtf, rows, meta,
                            prep=lambda Qb: qedge_prep(Qb, edge_exact_p), method=edge_method)
                        run("Qdrant Edge HNSW+INT8 3x", qedge, Q, gtf, rows, meta,
                            prep=lambda Qb: qedge_prep(Qb, edge_hnsw_p), method=edge_method)
                        run("zvec Flat (FP32)", lambda x: zv_run(x, zv["flat"]), Q, gtf, rows, meta,
                            prep=lambda Qb: zv_prep(Qb, None), method=comp.ZVEC_BATCH_METHOD)
                        run("zvec HNSW+INT8 ef128 3x", lambda x: zv_run(x, zv["hnsw_int8"]), Q, gtf, rows, meta,
                            prep=lambda Qb: zv_prep(Qb, zv_hnsw_p), method=comp.ZVEC_BATCH_METHOD)
                        run("Qdrant exact (FP32, gRPC)", lambda Qb: qd(Qb, q_exact), Q, gtf, rows, meta)
                        run("Qdrant HNSW+INT8 3x (gRPC)", lambda Qb: qd(Qb, q_hnsw), Q, gtf, rows, meta)
                    edge.close()
                    zpool.shutdown()
                    for zc in zv.values():
                        zc.close()
                    del hnsw, us, flat, pdx, edge, zv
                store.close()
                del store
            finally:
                shutil.rmtree(uf_dir, ignore_errors=True)
    finally:
        if q_proc is not None:
            comp.stop_qdrant(q_proc, q_client)
    out = comp.results_dir() / "batch_competitors.json"
    out.write_text(json.dumps({"hardware": comp.hardware(CORES_DESC), "provenance": comp.provenance(CORES), "cores": CORES, "k": k, "batches": BATCHES, "rows": rows}, indent=2))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
