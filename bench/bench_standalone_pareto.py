#!/usr/bin/env python3
"""Standalone Benchmark A (§2.1): Quantized Exactness vs Speed/RAM Pareto Frontier.

Apples-to-apples comparison matching upstream benchmark conventions:
  - BEIR `scifact` (5,183 x 384d, Cosine, 300q, BEIR qrel NDCG@10)
  - SIFT-1M (`sift-128-euclidean.hdf5`, 1,000,000 x 128d, L2, 500q, official ground truth)
  - arXiv InstructorXL (`100k` & `1M` x 768d, Cosine, VectorDBBench Performance768D1M scale)
  - DBpedia OpenAI-3-large (`100k` & `500k` x 1536d, Cosine, VectorDBBench Performance1536D500K scale)

Engines compared sequentially (with explicit memory cleanup between runs):
  - `ultrafine_vec.VerifiedIndex` (1T & NT, mmap)
  - `ultrafine_vec.VerifiedStore` (`cosine` / `l2` / `dot`, 1T & NT (`--cores`), mmap)
  - `FAISS IndexFlatIP` / `IndexFlatL2` (FP32 exact baseline, 1T & NT (`--cores`))
  - `FAISS IndexScalarQuantizer(QT_8bit)` raw & +3x/+5x FP32 rescore
  - `USearch` (`f32` and `i8` HNSW, `ef_search` in {16, 64, 128}) + exact scan
  - `Qdrant Edge` (in-process, same HNSW m=32 / INT8 settings as the server; exact <= 100k)
  - `zvec 0.9` (in-process, read-only mmap): Flat FP32, HNSW-f32 (m=32, efC=128, ef in {64, 128}),
    HNSW+INT8 (ef=128, with and without 3x FP32 refine)
  - `pgvector 1.0.0` on Postgres 18.7 (exact parallel seq scan <= 100k; HNSW m=32, efC=128, efS in {64, 128};
    corpora up to 512 MB of FP32 vectors)
  - `Qdrant 1.20.3` native Rust binary over localhost gRPC (`exact=True`, `HNSW+INT8` `rescore=False` & `rescore=True oversampling=3.0`)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

from _cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import faiss
import h5py
import numpy as np
import psutil
from qdrant_client import QdrantClient, models
from usearch.index import Index as UsearchIndex
from usearch.index import MetricKind, ScalarKind
from usearch.index import search as usearch_search

from ultrafine_vec import VerifiedIndex, VerifiedStore

import _competitors as comp


BENCH_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCH_DIR / "cache"
SUITES: set[str] = set()  # --suites; empty runs every suite
QDRANT_HTTP_PORT = 16333
QDRANT_GRPC_PORT = 16334
PROC = psutil.Process(os.getpid())
MT_THREADS = CORES
MT_LABEL = f"{MT_THREADS}T"


def rss_mb() -> float:
    return PROC.memory_info().rss / 1e6


def latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "qps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
    }


def eval_predictions(
    preds: list[list[int]],
    gt_fp32_ranked: list[list[int]],
    gt_ref_sets: list[set[int]],
    k: int,
) -> dict[str, float]:
    n_q = len(preds)
    rec_fp = 0.0
    ex_fp = 0
    rec_ref = 0.0
    ex_ref = 0
    ndcg_sum = 0.0
    idcg = sum(1.0 / np.log2(i + 2.0) for i in range(k))

    for pred, gfp_list, gref_set in zip(preds, gt_fp32_ranked, gt_ref_sets):
        p_k = pred[:k]
        ps = set(p_k)
        gfp_set = set(gfp_list[:k])
        rec_fp += len(ps & gfp_set) / k
        if ps == gfp_set:
            ex_fp += 1
        rec_ref += len(ps & gref_set) / k
        if ps == gref_set:
            ex_ref += 1
        dcg = sum(1.0 / np.log2(rank + 2.0) for rank, doc_id in enumerate(p_k) if doc_id in gfp_set)
        ndcg_sum += dcg / idcg if idcg > 0 else 0.0

    return {
        "recall_fp32": rec_fp / n_q,
        "exact_set_fp32": ex_fp / n_q,
        "recall_ref": rec_ref / n_q,
        "exact_set_ref": ex_ref / n_q,
        "ndcg_fp32": ndcg_sum / n_q,
    }


def load_beir_qrels(qrels_path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[1], int(float(parts[2]))
            if score > 0:
                qrels.setdefault(qid, {})[did] = score
    return qrels


def compute_beir_ndcg10(
    preds: list[list[int]],
    doc_ids: list[str],
    query_ids: list[str],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
) -> float:
    ndcgs: list[float] = []
    for qid, pred in zip(query_ids, preds):
        rel_map = qrels.get(qid)
        if not rel_map:
            continue
        gains = [rel_map.get(doc_ids[idx], 0) if 0 <= idx < len(doc_ids) else 0 for idx in pred[:k]]
        ideal = sorted(rel_map.values(), reverse=True)[:k]
        dcg = sum((2.0**g - 1.0) / np.log2(i + 2.0) for i, g in enumerate(gains) if g > 0)
        idcg = sum((2.0**g - 1.0) / np.log2(i + 2.0) for i, g in enumerate(ideal) if g > 0)
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(ndcgs)) if ndcgs else 0.0


def compute_gt_cosine(
    D: np.ndarray, Q: np.ndarray, uf: VerifiedIndex, k: int
) -> tuple[list[list[int]], list[set[int]]]:
    n_q = Q.shape[0]
    gt_fp_ranked = [[int(x) for x in row] for row in comp.topk_f64(D, Q, k)]

    gt_ref_sets: list[set[int]] = []
    for qi in range(n_q):
        ref_i, _ = uf.exact_brute_force(Q[qi], k=k)
        gt_ref_sets.append(set(int(x) for x in ref_i.tolist()))
    return gt_fp_ranked, gt_ref_sets


def rescore_candidates_fp32(
    D: np.ndarray, q: np.ndarray, cand_ids: np.ndarray, k: int, metric: str
) -> list[int]:
    valid = cand_ids[cand_ids >= 0]
    if valid.size == 0:
        return []
    sub = D[valid]
    if metric == "cosine":
        sc = sub @ q
        take = min(k, valid.size)
        top_local = np.argpartition(sc, -take)[-take:]
        top_local = top_local[np.argsort(-sc[top_local])]
    else:
        diff = sub - q
        dist = np.einsum("ij,ij->i", diff, diff)
        take = min(k, valid.size)
        top_local = np.argpartition(dist, take - 1)[:take]
        top_local = top_local[np.argsort(dist[top_local])]
    return [int(valid[j]) for j in top_local.tolist()]


def start_qdrant(storage_dir: Path) -> tuple[subprocess.Popen[bytes], QdrantClient, dict[str, float]]:
    proc, client, ping = comp.start_qdrant(storage_dir, QDRANT_HTTP_PORT, QDRANT_GRPC_PORT, CORES)
    return proc, client, {"grpc_ping_mean_ms": ping["ping_mean_ms"], "grpc_ping_median_ms": ping["ping_median_ms"]}


def wait_qdrant_green(client: QdrantClient, col_name: str) -> None:
    comp.wait_qdrant_green(client, col_name)


def run_dataset_suite(
    name: str,
    D: np.ndarray,
    Q: np.ndarray,
    metric: str,  # "cosine" or "l2"
    k: int,
    tmp_dir: Path,
    qdrant_client: QdrantClient | None,
    qdrant_rss_fn=None,
    gt_fp_override: list[list[int]] | None = None,
    beir_info: tuple[list[str], list[str], dict[str, dict[str, int]]] | None = None,
    run_qdrant: bool = True,
    run_usearch_exact: bool = False,
    pg_conn=None,
    only_ultrafine: bool = False,
) -> list[dict[str, Any]]:
    n_d, dim = D.shape
    n_q = Q.shape[0]
    rows: list[dict[str, Any]] = []
    if SUITES and name not in SUITES:
        return rows
    n_distinct = len(np.unique(Q, axis=0))
    print(f"\n==================== {name} (N={n_d:,} x {dim}d, metric={metric}, Q={n_q}, k={k}) ====================")

    def record(
        engine: str,
        threads: str,
        ram_mb: float,
        footprint_kind: str,
        build_s: float,
        lat_ms: list[float],
        preds: list[list[int]],
        exact_reads: float,
        guarantee: str,
        build_threads: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        st = latency_stats(lat_ms)
        ev = eval_predictions(preds, gt_fp_ranked, gt_ref_sets, k)
        ev["exact_set_fp32"] = comp.exset_tie_safe(
            D, Q, preds, gt_fp_ranked, metric="l2" if metric == "l2" else "ip"
        )
        row: dict[str, Any] = {
            "suite": name,
            "n_docs": n_d,
            "dim": dim,
            "metric": metric,
            "n_queries": n_q,
            "k": k,
            "engine": engine,
            "threads": threads,
            "ram_mb": ram_mb,
            "footprint_kind": footprint_kind,
            "build_s": build_s,
            "build_threads": build_threads,
            **st,
            **ev,
            "exact_reads": exact_reads,
            "guarantee": guarantee,
            # L2 has no INT16 reference here: its `exact_set_ref` is set equality with the f64 GT.
            "ref_kind": "fp64" if metric == "l2" else "int16",
            "distinct_queries": n_distinct,
            "timing_queries": n_q,
            "ground_truth_ref": "f64 oracle (topk_f64; ExSet tie-safe); *_ref: " + ("f64 set" if metric == "l2" else "INT16 brute force"),
        }
        if extra:
            row.update(extra)
        if beir_info is not None:
            doc_ids, query_ids, qrels = beir_info
            row["beir_ndcg10"] = compute_beir_ndcg10(preds, doc_ids, query_ids, qrels, k)
        rows.append(row)
        beir_str = f" | qrel_nDCG={row['beir_ndcg10']:.4f}" if "beir_ndcg10" in row else ""
        print(
            f"  {engine:40s} | {threads:3s} | {footprint_kind:4s}={ram_mb:7.1f}MB | "
            f"bld={build_s:5.2f}s | p50={st['p50_ms']:6.3f} p99={st['p99_ms']:6.3f}ms "
            f"({st['qps']:6.0f} QPS) | Rec={100*ev['recall_fp32']:6.2f}% "
            f"ExSet={100*ev['exact_set_fp32']:6.2f}% (ref {100*ev['exact_set_ref']:6.2f}%){beir_str} | "
            f"reads={exact_reads:7.1f}"
        )

    # --- 1. ultrafine_vec ---
    if metric == "cosine":
        mmap_path = tmp_dir / f"{name}_uf.bin"
        t0 = time.perf_counter()
        uf_idx = VerifiedIndex.from_numpy(D, mmap_path=str(mmap_path))
        uf_build = time.perf_counter() - t0
        uf_ram_mb = uf_idx.quantized_ram_bytes / 1e6

        gt_fp_ranked, gt_ref_sets = (
            (gt_fp_override, []) if gt_fp_override is not None else compute_gt_cosine(D, Q, uf_idx, k)
        )
        if gt_fp_override is not None:
            for qi in range(n_q):
                ref_i, _ = uf_idx.exact_brute_force(Q[qi], k=k)
                gt_ref_sets.append(set(int(x) for x in ref_i.tolist()))

        for par, t_lbl in ([(False, "1T")] if (n_d < 8192 or MT_THREADS == 1) else [(False, "1T"), (True, MT_LABEL)]):
            for ordered, tag in [(True, "ord")]:
                _ = uf_idx.search(Q[0], k=k, threads=None if par else 1)
                lats: list[float] = []
                preds: list[list[int]] = []
                reads: list[int] = []
                for qi in range(n_q):
                    t0 = time.perf_counter()
                    ids_arr, _, cert = uf_idx.search(Q[qi], k=k, threads=None if par else 1)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    preds.append(ids_arr.tolist())
                    reads.append(cert.exact_reads_performed)
                record(
                    f"ultrafine VerifiedIndex ({tag}, mmap)",
                    t_lbl,
                    uf_ram_mb,
                    "RAM",
                    uf_build,
                    lats,
                    preds,
                    float(np.mean(reads)),
                    "YES (Lean 0-ax)",
                    build_threads=MT_THREADS,
                )
        del uf_idx
        gc.collect()

        # Also benchmark VerifiedStore on scifact & 100k
        if n_d <= 100_000:
            store_dir = tmp_dir / f"{name}_uf_store"
            t0 = time.perf_counter()
            store = VerifiedStore(name=name, dim=dim, metric="cosine")
            for start in range(0, n_d, 25_000):
                end = min(n_d, start + 25_000)
                store.upsert(D[start:end], ids=[str(i) for i in range(start, end)])
            store.save(str(store_dir))
            del store
            store = VerifiedStore.load(str(store_dir), mmap=True)
            st_build = time.perf_counter() - t0
            for par, t_lbl in ([(False, "1T")] if n_d < 8192 else [(True, MT_LABEL)]):
                _ = store.search(Q[0], k=k, threads=None if par else 1)
                lats = []
                preds = []
                reads = []
                for qi in range(n_q):
                    t0 = time.perf_counter()
                    hits, cert = store.search(Q[qi], k=k, threads=None if par else 1)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    preds.append([int(h["id"]) for h in hits])
                    reads.append(cert.exact_reads_performed)
                record(
                    "ultrafine VerifiedStore (cosine, mmap)",
                    t_lbl,
                    uf_ram_mb,
                    "RAM",
                    st_build,
                    lats,
                    preds,
                    float(np.mean(reads)),
                    "YES (Lean 0-ax)",
                    build_threads=MT_THREADS,
                )
            del store
            shutil.rmtree(store_dir, ignore_errors=True)
            gc.collect()
    else:
        # L2 (SIFT-1M): VerifiedStore(metric="l2", mmap=True)
        assert gt_fp_override is not None
        gt_fp_ranked = gt_fp_override
        gt_ref_sets = [set(g[:k]) for g in gt_fp_ranked]

        store_dir = tmp_dir / f"{name}_uf_l2_store"
        rss_before = rss_mb()
        t0 = time.perf_counter()
        store = VerifiedStore(name=name, dim=dim, metric="l2")
        for start in range(0, n_d, 50_000):
            end = min(n_d, start + 50_000)
            store.upsert(D[start:end], ids=[str(i) for i in range(start, end)])
        store.save(str(store_dir))
        del store
        gc.collect()
        store = VerifiedStore.load(str(store_dir), mmap=True)
        st_build = time.perf_counter() - t0
        # Quantized index bytes = n_d * (padded_dim + 4*n_blocks + 4), plus 8B doc_norm
        padded_dim = ((dim + 31) // 32) * 32
        n_blocks = padded_dim // 32
        uf_l2_ram_mb = n_d * (padded_dim + 4 * n_blocks + 4 + 8) / 1e6

        for par, t_lbl in ([(False, "1T")] if (n_d < 8192 or MT_THREADS == 1) else [(False, "1T"), (True, MT_LABEL)]):
            _ = store.search(Q[0], k=k, threads=None if par else 1)
            lats = []
            preds = []
            reads = []
            for qi in range(n_q):
                t0 = time.perf_counter()
                hits, cert = store.search(Q[qi], k=k, threads=None if par else 1)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([int(h["id"]) for h in hits])
                reads.append(cert.exact_reads_performed)
            record(
                "ultrafine VerifiedStore (l2, mmap)",
                t_lbl,
                uf_l2_ram_mb,
                "RAM",
                st_build,
                lats,
                preds,
                float(np.mean(reads)),
                "YES (Lean 0-ax)",
                build_threads=MT_THREADS,
            )
        del store
        shutil.rmtree(store_dir, ignore_errors=True)
        gc.collect()

    if only_ultrafine:
        return rows

    # --- 2. FAISS IndexFlat (FP32 exact) ---
    faiss_metric = faiss.METRIC_INNER_PRODUCT if metric == "cosine" else faiss.METRIC_L2
    t0 = time.perf_counter()
    f_flat = faiss.IndexFlatIP(dim) if metric == "cosine" else faiss.IndexFlatL2(dim)
    f_flat.add(D)
    ff_build = time.perf_counter() - t0
    ff_ram = D.nbytes / 1e6
    for n_t in ([1] if (n_d < 8192 or MT_THREADS == 1) else [1, MT_THREADS]):
        faiss.omp_set_num_threads(n_t)
        _ = f_flat.search(Q[0:1], k)
        lats = []
        preds = []
        for qi in range(n_q):
            t0 = time.perf_counter()
            _, ids = f_flat.search(Q[qi : qi + 1], k)
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([int(x) for x in ids[0].tolist()])
        record(
            f"FAISS IndexFlat{'IP' if metric == 'cosine' else 'L2'} (FP32)",
            f"{n_t}T",
            ff_ram,
            "RAM",
            ff_build,
            lats,
            preds,
            float(n_d),
            "Exact FP32",
            build_threads=1,
        )
    del f_flat
    gc.collect()

    # --- 3. FAISS IndexScalarQuantizer(QT_8bit) ---
    def build_sq8():
        faiss.omp_set_num_threads(MT_THREADS)
        idx = faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_8bit, faiss_metric)
        idx.train(D)
        idx.add(D)
        return idx

    f_sq8, sq_build = comp.faiss_cached(f"sq8_{metric}_{name}", build_sq8, build_threads=MT_THREADS)
    sq_bt = comp.last_build_threads()
    sq_ram = (n_d * dim) / 1e6

    for n_t in ([1] if (n_d < 8192 or MT_THREADS == 1) else [1, MT_THREADS]):
        faiss.omp_set_num_threads(n_t)
        # IndexScalarQuantizer parallelises over queries only: a Q = 1 search runs on one
        # thread whatever omp_set_num_threads says (1.00 cores at omp=4, M5; Flat uses 3.4).
        sq_extra = {"omp_threads": n_t, "q1_threads_used": 1}
        _ = f_sq8.search(Q[0:1], k)
        lats = []
        preds = []
        for qi in range(n_q):
            t0 = time.perf_counter()
            _, ids = f_sq8.search(Q[qi : qi + 1], k)
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([int(x) for x in ids[0].tolist()])
        record("FAISS SQ8 (raw INT8)", f"{n_t}T", sq_ram, "RAM", sq_build, lats, preds, 0.0, "No",
               build_threads=sq_bt, extra=sq_extra)

        for mult in (3, 5):
            cand_k = min(n_d, k * mult)
            _ = f_sq8.search(Q[0:1], cand_k)
            lats = []
            preds = []
            for qi in range(n_q):
                t0 = time.perf_counter()
                _, ids = f_sq8.search(Q[qi : qi + 1], cand_k)
                res = rescore_candidates_fp32(D, Q[qi], ids[0], k, metric)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append(res)
            record(
                f"FAISS SQ8 + {mult}x rescore (top-{cand_k})",
                f"{n_t}T",
                sq_ram,
                "RAM",
                sq_build,
                lats,
                preds,
                float(cand_k),
                "No (heuristic)",
                build_threads=sq_bt,
                extra=sq_extra,
            )
    del f_sq8
    gc.collect()

    # --- 4. USearch exact (small/medium) & HNSW f32/i8 ---
    us_metric = MetricKind.Cos if metric == "cosine" else MetricKind.L2sq
    if run_usearch_exact:
        for n_t in ([1] if (n_d < 8192 or MT_THREADS == 1) else [1, MT_THREADS]):
            _ = usearch_search(D, Q[0], k, us_metric, exact=True, threads=n_t)
            lats = []
            preds = []
            for qi in range(n_q):
                t0 = time.perf_counter()
                m = usearch_search(D, Q[qi], k, us_metric, exact=True, threads=n_t)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([int(x) for x in m.keys.tolist()])
            record("USearch exact f32", f"{n_t}T", D.nbytes / 1e6, "RAM", 0.0, lats, preds, float(n_d), "Exact FP32",
                   build_threads=n_t)

    keys = np.arange(n_d, dtype=np.uint64)
    for dtype_lbl, skind in [("f32", ScalarKind.F32), ("i8", ScalarKind.I8)]:
        u_hnsw, uh_build = comp.usearch_cached(
            f"hnsw_{metric}_{dtype_lbl}_m32_efc128_{name}",
            lambda skind=skind: UsearchIndex(
                ndim=dim,
                metric=us_metric,
                dtype=skind,
                connectivity=32,
                expansion_add=128,
                expansion_search=64,
            ),
            lambda i: i.add(keys, D, threads=MT_THREADS),
            build_threads=MT_THREADS,
        )
        uh_bt = comp.last_build_threads()
        uh_ram = u_hnsw.memory_usage / 1e6
        for efs in (16, 64, 128):
            u_hnsw.expansion_search = efs
            _ = u_hnsw.search(Q[0], k, threads=1)
            lats = []
            preds = []
            for qi in range(n_q):
                t0 = time.perf_counter()
                m = u_hnsw.search(Q[qi], k, threads=1)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([int(x) for x in m.keys.tolist()])
            record(
                f"USearch HNSW-{dtype_lbl} (M=32, efS={efs})",
                "1T",
                uh_ram,
                "RAM",
                uh_build,
                lats,
                preds,
                0.0,
                "No (ANN)",
                build_threads=uh_bt,
            )
        del u_hnsw
        gc.collect()

    def timed(fn) -> tuple[list[float], list[list[int]]]:
        fn(Q[0])
        lats, preds = [], []
        for qi in range(n_q):
            t0 = time.perf_counter()
            preds.append(fn(Q[qi]))
            lats.append((time.perf_counter() - t0) * 1000.0)
        return lats, preds

    # --- 5. Qdrant Edge (in-process, same HNSW/INT8 settings as the server) ---
    edge, e_build = comp.edge_shard(tmp_dir / f"{name}_edge", dim, metric, MT_THREADS, D,
                                     cache_key=f"hnsw_{metric}_m32_efc128_int8_{name}",
                                     build_threads=MT_THREADS)
    e_bt = comp.last_build_threads()
    e_ram = (D.nbytes + n_d * dim) / 1e6
    e_configs = [
        ("Qdrant Edge HNSW+INT8 (rescore=False)", comp.edge_params(rescore=None), 0.0, "No (ANN+INT8)"),
        ("Qdrant Edge HNSW+INT8 (rescore=3x)", comp.edge_params(), float(min(n_d, k * 3)), "No (heuristic)"),
    ]
    if n_d <= 100_000:
        e_configs.insert(0, ("Qdrant Edge exact (FP32)", comp.edge_params(exact=True), float(n_d), "Exact FP32"))
    for eng_lbl, sp, reads_est, guar in e_configs:
        for qi in range(n_q):  # untimed pass, as for zvec below
            comp.edge_search(edge, Q[qi], k, sp)
        lats, preds = timed(lambda q, sp=sp: comp.edge_search(edge, q, k, sp))
        record(eng_lbl, MT_LABEL, e_ram, "EST", e_build, lats, preds, reads_est, guar, build_threads=e_bt)
    edge.close()
    del edge
    gc.collect()

    # --- 5b. zvec (in-process, read-only mmap). One query runs on one thread whatever zvec's
    # `query_threads` (peak 1.0 cores with query_threads=4), so these rows are 1T. ---
    for kind, configs in (
        ("flat", [("zvec Flat (FP32)", None, float(n_d), "Exact FP32")]),
        ("hnsw", [(f"zvec HNSW-f32 (m=32, ef={ef})", comp.zvec_hnsw_params(ef), 0.0, "No (ANN)") for ef in (64, 128)]),
        ("hnsw_int8", [
            ("zvec HNSW+INT8 (ef=128)", comp.zvec_hnsw_params(128), 0.0, "No (ANN+INT8)"),
            ("zvec HNSW+INT8 (ef=128, refine=3x)", comp.zvec_hnsw_params(128, refine=3.0), float(min(n_d, k * 3)), "No (heuristic)"),
        ]),
    ):
        z_col, z_dir, z_build = comp.zvec_cached(name, kind, metric, D, CORES)
        z_bt = comp.last_build_threads()
        z_disk = comp.dir_bytes(z_dir) / 1e6
        for eng_lbl, zp, reads_est, guar in configs:
            # One untimed pass over every query: a freshly opened read-only mmap collection
            # otherwise charges its page faults to the first config's tail.
            for qi in range(n_q):
                comp.zvec_search(z_col, Q[qi], k, zp)
            lats, preds = timed(lambda q, zp=zp: comp.zvec_search(z_col, q, k, zp))
            record(eng_lbl, "1T", z_disk, "DISK", z_build, lats, preds, reads_est, guar, build_threads=z_bt)
        z_col.close()
        del z_col
        gc.collect()

    # --- 6. pgvector (Postgres 18.7 + pgvector 1.0.0, local socket, 1 + (cores-1) workers) ---
    if pg_conn is not None and D.nbytes <= 512e6:
        _, op = comp.PG_OPS[metric]
        pg_tbl = f"items_{name}"
        pg_meta = comp.INDEX_CACHE / f"pg_{name}.json"
        sql = f"SELECT id FROM {pg_tbl} ORDER BY embedding {op} %s LIMIT {k}"
        # Unprepared: psycopg prepares a query after 5 runs, and a prepared plan made under
        # `enable_indexscan = off` (the exact pass) is not replanned by `RESET`, so the HNSW
        # pass would keep the sequential scan.
        pg_fn = lambda q, sql=sql: [r[0] for r in pg_conn.execute(sql, (q,), prepare=False).fetchall()]  # noqa: E731
        reg = pg_conn.execute(f"SELECT to_regclass('{pg_tbl}')").fetchone()[0]
        has_idx = reg is not None and pg_meta.exists() and pg_conn.execute(f"SELECT count(*) FROM {pg_tbl}").fetchone()[0] == n_d
        if has_idx:
            info = json.loads(pg_meta.read_text())
            p_load = info.get("load_s", info["build_s"])
            p_build = info["build_s"]
            p_bt = info.get("build_threads")
        else:
            comp._warn_if_1t_build(pg_tbl, MT_THREADS)
            p_load = comp.pg_load(pg_conn, pg_tbl, D)
            p_build = p_load + comp.pg_hnsw(pg_conn, pg_tbl, metric)
            p_bt = MT_THREADS
            pg_meta.write_text(json.dumps({"load_s": p_load, "build_s": p_build, "build_threads": p_bt}))
        p_ram = pg_conn.execute(f"SELECT pg_total_relation_size('{pg_tbl}')").fetchone()[0] / 1e6
        prewarm = comp.pg_prewarm(pg_conn, pg_tbl)
        print(f"  [pg_prewarm] {prewarm}")

        def pg_timed(label: str, expect: str):
            # After every SET: one untimed pass over every query (shared_buffers and page cache
            # misses of a fresh server would otherwise land on the first setting timed), and the
            # plan, which must be `expect`.
            plan = comp.pg_plan(pg_conn, sql, Q[0])
            assert expect in plan, f"{label}: plan is {plan!r}, expected {expect!r}"
            for qi in range(n_q):
                pg_fn(Q[qi])
            lats, preds = timed(pg_fn)
            return lats, preds, {"pg_plan": plan, "pg_prewarm": prewarm}

        if n_d <= 100_000:
            pg_conn.execute("SET enable_indexscan = off")
            pg_conn.execute("SET enable_bitmapscan = off")
            lats, preds, pg_info = pg_timed("exact", "Seq Scan")
            pg_conn.execute("RESET enable_indexscan")
            pg_conn.execute("RESET enable_bitmapscan")
            record("pgvector exact (seq scan)", "srv", D.nbytes / 1e6, "EST", p_load, lats, preds, float(n_d),
                   "Exact FP32", build_threads=p_bt, extra=pg_info)
        for efs in (64, 128):
            pg_conn.execute(f"SET hnsw.ef_search = {efs}")
            lats, preds, pg_info = pg_timed(f"efS={efs}", "Index Scan using")
            record(f"pgvector HNSW (m=32, efS={efs})", "srv", p_ram, "DISK", p_build, lats, preds, 0.0,
                   "No (ANN)", build_threads=p_bt, extra=pg_info)
        gc.collect()

    # --- 7. Qdrant 1.20.3 server (gRPC) ---
    if run_qdrant and qdrant_client is not None:
        q_dist = models.Distance.COSINE if metric == "cosine" else models.Distance.EUCLID
        col_name = f"pareto_{name}_int8_ram"

        def build_qdrant() -> None:
            qdrant_client.create_collection(
                collection_name=col_name,
                vectors_config=models.VectorParams(size=dim, distance=q_dist, on_disk=False),
                hnsw_config=comp.qdrant_hnsw_config(),
                quantization_config=comp.qdrant_int8(),
            )
            batch = 2000 if dim >= 768 else 4000
            for start in range(0, n_d, batch):
                end = min(n_d, start + batch)
                qdrant_client.upload_collection(
                    collection_name=col_name,
                    vectors=D[start:end],
                    ids=list(range(start, end)),
                    parallel=1,  # client worker processes would sit outside the core budget
                )

        q_build = comp.qdrant_cached(qdrant_client, col_name, n_d, build_qdrant, build_threads=MT_THREADS,
                                    min_indexed=comp.qdrant_min_indexed(n_d, dim))
        q_state = comp.last_qdrant_state()
        print(f"  [qdrant ready] {q_state}")
        q_bt = comp.last_build_threads()
        q_ram = (D.nbytes + n_d * dim) / 1e6

        configs = [
            ("Qdrant 1.20 HNSW+INT8 (rescore=False)", comp.qdrant_hnsw_params(rescore=False), 0.0, "No (ANN+INT8)"),
            ("Qdrant 1.20 HNSW+INT8 (rescore=3x)", comp.qdrant_hnsw_params(), float(min(n_d, k * 3)), "No (heuristic)"),
        ]
        if n_d <= 100_000:
            configs.insert(0, ("Qdrant 1.20 exact=True (FP32, gRPC)", comp.qdrant_exact(), float(n_d), "Exact FP32"))

        for eng_lbl, sp, reads_est, guar in configs:
            q0_list = Q[0].tolist()
            _ = qdrant_client.query_points(col_name, query=q0_list, limit=k, search_params=sp)
            lats = []
            preds = []
            for qi in range(n_q):
                qv = Q[qi].tolist()
                t0 = time.perf_counter()
                res = qdrant_client.query_points(col_name, query=qv, limit=k, search_params=sp)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([int(pt.id) for pt in res.points])
            record(
                eng_lbl,
                "srv",
                q_ram,
                "EST",
                q_build,
                lats,
                preds,
                reads_est,
                guar,
                build_threads=q_bt,
                extra={"qdrant_state": q_state},
            )
        gc.collect()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-1m", action="store_true", help="Skip 500k/1M corpora for fast debugging.")
    parser.add_argument("--only-ultrafine", action="store_true")
    parser.add_argument("--suites", default="", help="Comma-separated suite names to run (default: all)")
    args = parser.parse_args()
    SUITES.update(s for s in args.suites.split(",") if s)

    out_path = comp.results_dir() / "v2_standalone_pareto.json"
    all_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="uf_pareto_") as td:
        tmp_dir = Path(td)
        if args.only_ultrafine:
            q_proc, q_client, ping = None, None, None
            pg_proc, pg_conn = None, None
        else:
            q_proc, q_client, ping = start_qdrant(comp.qdrant_storage())
            pg_proc, pg_conn = comp.start_postgres(comp.pg_storage("pareto"), CORES)
            print(f"Qdrant 1.20.3 started (gRPC ping mean={ping['grpc_ping_mean_ms']:.3f} ms)")

        try:
            # 1. BEIR scifact (5,183 x 384d, Cosine, 300q)
            sci = np.load(CACHE_DIR / "scifact__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)
            D_sci = np.ascontiguousarray(sci["D_fp32"], dtype=np.float32)
            Q_sci = np.ascontiguousarray(sci["Q_fp32"], dtype=np.float32)
            qrels = load_beir_qrels(CACHE_DIR / "scifact" / "qrels" / "test.tsv")
            beir_info = ([str(x) for x in sci["doc_ids"]], [str(x) for x in sci["query_ids"]], qrels)
            all_rows.extend(
                run_dataset_suite(
                    "scifact_384d", D_sci, Q_sci, "cosine", 10, tmp_dir, q_client, pg_conn=pg_conn,
                    beir_info=beir_info, run_usearch_exact=True, only_ultrafine=args.only_ultrafine,
                )
            )
            del sci, D_sci, Q_sci
            gc.collect()

            # 2. arXiv-100K (100,000 x 768d, Cosine, 100q)
            ax100 = np.load(CACHE_DIR / "arxiv768_100k.npz", allow_pickle=False)
            D_ax100 = np.ascontiguousarray(ax100["D_fp32"], dtype=np.float32)
            Q_ax100 = np.ascontiguousarray(ax100["Q_fp32"], dtype=np.float32)
            all_rows.extend(
                run_dataset_suite(
                    "arxiv_100k_768d", D_ax100, Q_ax100, "cosine", 10, tmp_dir, q_client, pg_conn=pg_conn,
                    run_usearch_exact=False, only_ultrafine=args.only_ultrafine,
                )
            )
            del ax100, D_ax100, Q_ax100
            gc.collect()

            # 3. DBpedia-100K (100,000 x 1536d, Cosine, 100q)
            db100 = np.load(CACHE_DIR / "dbpedia1536_100k.npz", allow_pickle=False)
            D_db100 = np.ascontiguousarray(db100["D_fp32"], dtype=np.float32)
            Q_db100 = np.ascontiguousarray(db100["Q_fp32"], dtype=np.float32)
            all_rows.extend(
                run_dataset_suite(
                    "dbpedia_100k_1536d", D_db100, Q_db100, "cosine", 10, tmp_dir, q_client, pg_conn=pg_conn,
                    run_usearch_exact=False, only_ultrafine=args.only_ultrafine,
                )
            )
            del db100, D_db100, Q_db100
            gc.collect()

            if not args.skip_1m:
                # 4. SIFT-1M (1,000,000 x 128d, L2, 500q, official ground truth)
                with h5py.File(CACHE_DIR / "sift-128-euclidean.hdf5", "r") as f:
                    D_sift = np.ascontiguousarray(f["train"][:], dtype=np.float32)
                    Q_sift = np.ascontiguousarray(f["test"][:500], dtype=np.float32)
                    gt_sift = [[int(x) for x in row[:10]] for row in f["neighbors"][:500]]
                all_rows.extend(
                    run_dataset_suite(
                        "sift_1m_128d_l2", D_sift, Q_sift, "l2", 10, tmp_dir, q_client, pg_conn=pg_conn,
                        gt_fp_override=gt_sift, run_qdrant=True, only_ultrafine=args.only_ultrafine,
                    )
                )
                del D_sift, Q_sift, gt_sift
                gc.collect()

                # 5. arXiv-1M (1,000,000 x 768d, Cosine, 200q)
                ax1m = np.load(CACHE_DIR / "arxiv768_1m.npz", allow_pickle=False)
                D_ax1m = np.ascontiguousarray(ax1m["D_fp32"], dtype=np.float32)
                Q_ax1m = np.ascontiguousarray(ax1m["Q_fp32"][:200], dtype=np.float32)
                all_rows.extend(
                    run_dataset_suite(
                        "arxiv_1m_768d", D_ax1m, Q_ax1m, "cosine", 10, tmp_dir, q_client, pg_conn=pg_conn,
                        run_qdrant=True, only_ultrafine=args.only_ultrafine,
                    )
                )
                del ax1m, D_ax1m, Q_ax1m
                gc.collect()

                # 6. DBpedia-500K (500,000 x 1536d, Cosine, 200q)
                db500 = np.load(CACHE_DIR / "dbpedia1536_500k.npz", allow_pickle=False)
                D_db500 = np.ascontiguousarray(db500["D_fp32"], dtype=np.float32)
                Q_db500 = np.ascontiguousarray(db500["Q_fp32"][:200], dtype=np.float32)
                all_rows.extend(
                    run_dataset_suite(
                        "dbpedia_500k_1536d", D_db500, Q_db500, "cosine", 10, tmp_dir, q_client, pg_conn=pg_conn,
                        run_qdrant=True, only_ultrafine=args.only_ultrafine,
                    )
                )
                del db500, D_db500, Q_db500
                gc.collect()
        finally:
            if pg_proc is not None:
                comp.stop_postgres(pg_proc, pg_conn)
            if q_proc is not None:
                comp.stop_qdrant(q_proc, q_client)

    payload = {
        "hardware": comp.hardware(CORES_DESC),
        "provenance": comp.provenance(CORES),
        "qdrant_grpc_ping": ping,
        "rows": all_rows,
    }
    with out_path.open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[saved] {out_path} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
