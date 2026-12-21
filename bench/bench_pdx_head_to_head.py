#!/usr/bin/env python3
"""Head-to-Head Benchmark: `ultrafine-vec` vs `cwida/PDX` (`pdxearch`).

Compares ONLY `ultrafine-vec` and `pdxearch` across the cached datasets:
  - BEIR `scifact` (`5,183 x 384d`, Cosine, 300q)
  - arXiv InstructorXL (`100,000 x 768d`, Cosine, 100q)
  - DBpedia OpenAI-3-large (`100,000 x 1536d`, Cosine, 100q)
  - SIFT-1M (`1,000,000 x 128d`, L2, 500q, official HDF5 ground truth)
  - Optional `--include-large`: `arxiv_1m_768d` (200q) & `dbpedia_500k_1536d` (200q)
"""

from __future__ import annotations

from harness.cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import argparse
import gc
import json
import os
from pathlib import Path
import tempfile
import time
from collections.abc import Sequence
from typing import Any

import h5py
import numpy as np
import psutil
from pdxearch import (
    IndexPDXIVF,
    IndexPDXIVFSAQ,
    IndexPDXIVFSQ8,
    IndexPDXIVFTreeSQ8,
)

from ultrafine_vec import VerifiedIndex, VerifiedStore

from harness import metrics
from harness.adapters import pdx_
from harness.provenance import hardware, provenance


BENCH_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCH_DIR / "cache"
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
    gt_ref_sets: list[set[int]] | None,
    k: int,
) -> dict[str, float | None]:
    n_q = len(preds)
    rec_fp = 0.0
    ex_fp = 0
    rec_ref = 0.0
    ex_ref = 0
    ndcg_sum = 0.0
    idcg = sum(1.0 / np.log2(i + 2.0) for i in range(k))

    refs: Sequence[set[int] | None] = [None] * n_q if gt_ref_sets is None else gt_ref_sets
    for pred, gfp_list, gref_set in zip(preds, gt_fp32_ranked, refs):
        p_k = pred[:k]
        ps = set(p_k)
        gfp_set = set(gfp_list[:k])
        rec_fp += len(ps & gfp_set) / k
        if ps == gfp_set:
            ex_fp += 1
        if gref_set is not None:
            rec_ref += len(ps & gref_set) / k
            if ps == gref_set:
                ex_ref += 1
        dcg = sum(1.0 / np.log2(rank + 2.0) for rank, doc_id in enumerate(p_k) if doc_id in gfp_set)
        ndcg_sum += dcg / idcg if idcg > 0 else 0.0

    return {
        "recall_fp32": rec_fp / n_q,
        "exact_set_fp32": ex_fp / n_q,
        "recall_ref": None if gt_ref_sets is None else rec_ref / n_q,
        "exact_set_ref": None if gt_ref_sets is None else ex_ref / n_q,
        "ndcg_fp32": ndcg_sum / n_q,
    }


def compute_gt_cosine(
    D: np.ndarray, Q: np.ndarray, uf: VerifiedIndex, k: int
) -> tuple[list[list[int]], list[set[int]]]:
    n_q = Q.shape[0]
    gt_fp_ranked = [[int(x) for x in row] for row in metrics.topk_f64(D, Q, k)]

    gt_ref_sets: list[set[int]] = []
    for qi in range(n_q):
        ids_r, _ = uf.exact_brute_force(Q[qi], k=k)
        gt_ref_sets.append({int(x) for x in ids_r.tolist()})
    return gt_fp_ranked, gt_ref_sets


def run_suite(
    name: str,
    D: np.ndarray,
    Q: np.ndarray,
    metric: str,
    k: int,
    tmp_dir: Path,
    gt_fp_override: list[list[int]] | None = None,
) -> list[dict[str, Any]]:
    n_d, dim = D.shape
    n_q = Q.shape[0]
    rows: list[dict[str, Any]] = []
    print(f"\n==================== {name} ({n_d:,} x {dim}d, metric={metric}, Q={n_q}, k={k}) ====================")

    # Prepare ground truth
    if metric == "cosine":
        uf_mmap_path = tmp_dir / f"{name}_uf.bin"
        t0 = time.perf_counter()
        uf = VerifiedIndex.from_numpy(D, mmap_path=str(uf_mmap_path))
        uf_build = time.perf_counter() - t0
        gt_fp_ranked, gt_ref_sets = compute_gt_cosine(D, Q, uf, k)
    else:
        assert gt_fp_override is not None
        gt_fp_ranked = gt_fp_override
        # No INT16 reference for L2 (the store's L2 oracle is not exposed to Python): ExRef "—".
        gt_ref_sets = None
        uf = None
        uf_build = 0.0

    def record(
        engine: str,
        threads: str,
        ram_mb: float,
        ram_kind: str,
        rss_delta_mb: float,
        build_s: float,
        lats: list[float],
        preds: list[list[int]],
        exact_reads: float,
        guarantee: str,
        build_threads: int | None = None,
    ) -> None:
        st = latency_stats(lats)
        ev = eval_predictions(preds, gt_fp_ranked, gt_ref_sets, k)
        # SIFT's official neighbours break distance ties arbitrarily: count any tie-break at rank k.
        ev["exact_set_fp32"] = metrics.exset_tie_safe(
            D, Q, preds, np.asarray(gt_fp_ranked, dtype=np.int64)[:, :k], metric="l2" if metric == "l2" else "ip"
        )
        ex_ref = "     —" if ev["exact_set_ref"] is None else f"{100 * ev['exact_set_ref']:6.2f}%"
        row = {
            "suite": name,
            "n_docs": n_d,
            "dim": dim,
            "metric": metric,
            "k": k,
            "engine": engine,
            "threads": threads,
            "ram_mb": ram_mb,
            "ram_kind": ram_kind,
            "rss_delta_mb": rss_delta_mb,
            "build_s": build_s,
            "build_threads": build_threads,
            **st,
            **ev,
            "exact_reads": exact_reads,
            "guarantee": guarantee,
        }
        rows.append(row)
        print(
            f"  {engine:42s} | {threads:3s} | RAM={ram_mb:6.1f}MB ({ram_kind}, dRSS={rss_delta_mb:6.1f}) "
            f"| bld={build_s:5.2f}s | p50={st['p50_ms']:7.3f}ms ({st['qps']:7.0f} QPS) "
            f"| Rec={100*ev['recall_fp32']:6.2f}% ExFP={100*ev['exact_set_fp32']:6.2f}% "
            f"ExRef={ex_ref} | reads={exact_reads:7.1f} | {guarantee}"
        )

    # --- 1. ultrafine-vec ---
    if metric == "cosine":
        assert uf is not None
        uf_ram = uf.quantized_ram_bytes / 1e6
        rss_uf = uf_ram
        for par, thr_lbl in ([(False, "1T")] if (n_d < 8192 or MT_THREADS == 1) else [(False, "1T"), (True, MT_LABEL)]):
            for ordered in (True,):
                _ = uf.search(Q[0], k=k, threads=None if par else 1)
                lats, preds, rds = [], [], []
                for qi in range(n_q):
                    t0 = time.perf_counter()
                    ids_u, _, cert = uf.search(Q[qi], k=k, threads=None if par else 1)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    preds.append([int(x) for x in ids_u.tolist()])
                    rds.append(cert.exact_reads_performed)
                mode_lbl = "ord" if ordered else "set"
                record(
                    f"ultrafine VerifiedIndex ({mode_lbl}, mmap)",
                    thr_lbl,
                    uf_ram,
                    "RAM",
                    rss_uf,
                    uf_build,
                    lats,
                    preds,
                    float(np.mean(rds)),
                    "YES (Lean 0-ax)",
                    build_threads=MT_THREADS,
                )
        del uf
        uf_mmap_path.unlink(missing_ok=True)
        gc.collect()
    else:
        uf_store_dir = tmp_dir / f"{name}_uf_store"
        rss_before = rss_mb()
        t0 = time.perf_counter()
        st = VerifiedStore(name=name, dim=dim, metric="l2")
        for start in range(0, n_d, 50_000):
            end = min(n_d, start + 50_000)
            st.upsert(D[start:end], ids=[str(i) for i in range(start, end)])
        st.save(str(uf_store_dir))
        st.close()
        del st
        gc.collect()
        st = VerifiedStore.load(str(uf_store_dir), mmap=True, durability="manual")
        uf_build = time.perf_counter() - t0
        padded_dim = ((dim + 31) // 32) * 32
        n_blocks = padded_dim // 32
        uf_ram = n_d * (padded_dim + 4 * n_blocks + 4 + 8) / 1e6
        rss_uf = max(0.0, rss_mb() - rss_before)
        for par, thr_lbl in ([(False, "1T")] if (n_d < 8192 or MT_THREADS == 1) else [(False, "1T"), (True, MT_LABEL)]):
            for ordered in (True,):
                _ = st.search(Q[0], k=k, threads=None if par else 1)
                lats, preds, rds = [], [], []
                for qi in range(n_q):
                    t0 = time.perf_counter()
                    hits, cert = st.search(Q[qi], k=k, threads=None if par else 1)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    preds.append([int(h["id"]) for h in hits])
                    rds.append(cert.exact_reads_performed)
                mode_lbl = "ord" if ordered else "set"
                record(
                    f"ultrafine VerifiedStore ({mode_lbl}, mmap)",
                    thr_lbl,
                    uf_ram,
                    "RAM",
                    rss_uf,
                    uf_build,
                    lats,
                    preds,
                    float(np.mean(rds)),
                    "YES (Lean 0-ax)",
                    build_threads=MT_THREADS,
                )
        st.close()
        del st
        gc.collect()

    # --- 2. cwida/PDX (pdxearch) ---
    # Note: PDXIndex::Search executes on 1 thread per query; builds use the core budget.
    pdx_metric = "cosine" if metric == "cosine" else "l2sq"
    pdx_norm = metric == "cosine"

    # (a) PDX F32 (exhaustive nprobe=0 with ADSampling pruning, plus IVF nprobe=64)
    gc.collect()
    rss_before = rss_mb()
    pdx_f32, f32_build, f32_bt = pdx_.cached_cls(
        f"ivf_f32_{metric}_{name}",
        IndexPDXIVF,
        {"num_dimensions": dim, "distance_metric": pdx_metric, "normalize": pdx_norm, "n_threads": CORES},
        D,
        build_threads=CORES,
    )
    f32_ram = pdx_f32.in_memory_size_bytes / 1e6
    f32_rss = max(0.0, rss_mb() - rss_before)
    n_clusters = pdx_f32.num_clusters
    for nprobe, lbl, guar in [
        (0, f"PDX IVF-F32 (nprobe=ALL/{n_clusters}, exh)", "Prob (ADSampling)"),
        (min(64, n_clusters), f"PDX IVF-F32 (nprobe={min(64, n_clusters)})", "No (IVF+ADSampling)"),
    ]:
        _ = pdx_f32.search(Q[0], k, nprobe=nprobe)
        lats, preds = [], []
        for qi in range(n_q):
            qv = Q[qi]
            t0 = time.perf_counter()
            ids_p, _ = pdx_f32.search(qv, k, nprobe=nprobe)
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([int(x) for x in ids_p.tolist()])
        record(lbl, "1T", f32_ram, "RAM", f32_rss, f32_build, lats, preds, 0.0, guar, build_threads=f32_bt)
    del pdx_f32
    gc.collect()

    # (b) PDX SQ8 (U8 quantization + NEON UDOT/SDOT; exhaustive nprobe=0 & IVF nprobe=64)
    rss_before = rss_mb()
    pdx_u8, u8_build, u8_bt = pdx_.cached_cls(
        f"ivf_sq8_{metric}_{name}",
        IndexPDXIVFSQ8,
        {"num_dimensions": dim, "distance_metric": pdx_metric, "normalize": pdx_norm, "n_threads": CORES},
        D,
        build_threads=CORES,
    )
    u8_ram = pdx_u8.in_memory_size_bytes / 1e6
    u8_rss = max(0.0, rss_mb() - rss_before)
    n_clusters_u8 = pdx_u8.num_clusters
    for nprobe, lbl, guar in [
        (0, f"PDX IVF-SQ8 U8 (nprobe=ALL/{n_clusters_u8}, exh)", "No (SQ8+ADSampling)"),
        (min(64, n_clusters_u8), f"PDX IVF-SQ8 U8 (nprobe={min(64, n_clusters_u8)})", "No (IVF-SQ8)"),
    ]:
        _ = pdx_u8.search(Q[0], k, nprobe=nprobe)
        lats, preds = [], []
        for qi in range(n_q):
            qv = Q[qi]
            t0 = time.perf_counter()
            ids_p, _ = pdx_u8.search(qv, k, nprobe=nprobe)
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([int(x) for x in ids_p.tolist()])
        record(lbl, "1T", u8_ram, "RAM", u8_rss, u8_build, lats, preds, 0.0, guar, build_threads=u8_bt)
    del pdx_u8
    gc.collect()

    # (c) PDX Two-Level Tree SQ8 (PDX's fastest ANN configuration)
    rss_before = rss_mb()
    pdx_tree_u8, tree_build, tree_bt = pdx_.cached_cls(
        f"ivftree_sq8_{metric}_{name}",
        IndexPDXIVFTreeSQ8,
        {"num_dimensions": dim, "distance_metric": pdx_metric, "normalize": pdx_norm, "n_threads": CORES},
        D,
        build_threads=CORES,
    )
    tree_ram = pdx_tree_u8.in_memory_size_bytes / 1e6
    tree_rss = max(0.0, rss_mb() - rss_before)
    n_clusters_tree = pdx_tree_u8.num_clusters
    for nprobe in (32, 64):
        eff_np = min(nprobe, n_clusters_tree)
        _ = pdx_tree_u8.search(Q[0], k, nprobe=eff_np)
        lats, preds = [], []
        for qi in range(n_q):
            qv = Q[qi]
            t0 = time.perf_counter()
            ids_p, _ = pdx_tree_u8.search(qv, k, nprobe=eff_np)
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([int(x) for x in ids_p.tolist()])
        record(
            f"PDX IVFTree-SQ8 U8 (nprobe={eff_np})",
            "1T",
            tree_ram,
            "RAM",
            tree_rss,
            tree_build,
            lats,
            preds,
            0.0,
            "No (IVF2-SQ8)",
            build_threads=tree_bt,
        )
    del pdx_tree_u8
    gc.collect()

    # (d) PDX SAQ 4-bit (smallest footprint / 4-bit comparison)
    if metric == "cosine":
        rss_before = rss_mb()
        pdx_saq4, saq_build, saq_bt = pdx_.cached_cls(
            f"ivf_saq4_{metric}_{name}",
            IndexPDXIVFSAQ,
            {"num_dimensions": dim, "bits": 4, "distance_metric": pdx_metric, "normalize": True, "n_threads": CORES},
            D,
            build_threads=CORES,
        )
        saq_ram = pdx_saq4.in_memory_size_bytes / 1e6
        saq_rss = max(0.0, rss_mb() - rss_before)
        n_clusters_saq = pdx_saq4.num_clusters
        for nprobe, lbl in [
            (0, f"PDX IVF-SAQ4 (nprobe=ALL/{n_clusters_saq}, exh)"),
            (min(64, n_clusters_saq), f"PDX IVF-SAQ4 (nprobe={min(64, n_clusters_saq)})"),
        ]:
            _ = pdx_saq4.search(Q[0], k, nprobe=nprobe)
            lats, preds = [], []
            for qi in range(n_q):
                qv = Q[qi]
                t0 = time.perf_counter()
                ids_p, _ = pdx_saq4.search(qv, k, nprobe=nprobe)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([int(x) for x in ids_p.tolist()])
            record(lbl, "1T", saq_ram, "RAM", saq_rss, saq_build, lats, preds, 0.0, "No (SAQ4)", build_threads=saq_bt)
        del pdx_saq4
        gc.collect()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-large",
        action="store_true",
        help="Also run 1M x 768d arXiv and 500k x 1536d DBpedia.",
    )
    args = parser.parse_args()

    out_path = CACHE_DIR / "v3_pdx_head_to_head.json"
    all_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="uf_pdx_") as td:
        tmp_dir = Path(td)

        # 1. BEIR scifact (5,183 x 384d, Cosine, 300q)
        sci = np.load(CACHE_DIR / "scifact__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)
        D_sci = np.ascontiguousarray(sci["D_fp32"], dtype=np.float32)
        Q_sci = np.ascontiguousarray(sci["Q_fp32"], dtype=np.float32)
        all_rows.extend(run_suite("scifact_384d", D_sci, Q_sci, "cosine", 10, tmp_dir))
        del sci, D_sci, Q_sci
        gc.collect()

        # 2. arXiv-100K (100,000 x 768d, Cosine, 100q)
        ax100 = np.load(CACHE_DIR / "arxiv768_100k.npz", allow_pickle=False)
        D_ax100 = np.ascontiguousarray(ax100["D_fp32"], dtype=np.float32)
        Q_ax100 = np.ascontiguousarray(ax100["Q_fp32"], dtype=np.float32)
        all_rows.extend(run_suite("arxiv_100k_768d", D_ax100, Q_ax100, "cosine", 10, tmp_dir))
        del ax100, D_ax100, Q_ax100
        gc.collect()

        # 3. DBpedia-100K (100,000 x 1536d, Cosine, 100q)
        db100 = np.load(CACHE_DIR / "dbpedia1536_100k.npz", allow_pickle=False)
        D_db100 = np.ascontiguousarray(db100["D_fp32"], dtype=np.float32)
        Q_db100 = np.ascontiguousarray(db100["Q_fp32"], dtype=np.float32)
        all_rows.extend(run_suite("dbpedia_100k_1536d", D_db100, Q_db100, "cosine", 10, tmp_dir))
        del db100, D_db100, Q_db100
        gc.collect()

        # 4. SIFT-1M (1,000,000 x 128d, L2, 500q, official ground truth)
        with h5py.File(CACHE_DIR / "sift-128-euclidean.hdf5", "r") as f:
            D_sift = np.ascontiguousarray(f["train"][:], dtype=np.float32)
            Q_sift = np.ascontiguousarray(f["test"][:500], dtype=np.float32)
            gt_sift = [[int(x) for x in row[:10]] for row in f["neighbors"][:500]]
        all_rows.extend(
            run_suite("sift_1m_128d_l2", D_sift, Q_sift, "l2", 10, tmp_dir, gt_fp_override=gt_sift)
        )
        del D_sift, Q_sift, gt_sift
        gc.collect()

        if args.include_large:
            ax1m = np.load(CACHE_DIR / "arxiv768_1m.npz", allow_pickle=False)
            D_ax1m = np.ascontiguousarray(ax1m["D_fp32"], dtype=np.float32)
            Q_ax1m = np.ascontiguousarray(ax1m["Q_fp32"][:200], dtype=np.float32)
            all_rows.extend(run_suite("arxiv_1m_768d", D_ax1m, Q_ax1m, "cosine", 10, tmp_dir))
            del ax1m, D_ax1m, Q_ax1m
            gc.collect()

            db500 = np.load(CACHE_DIR / "dbpedia1536_500k.npz", allow_pickle=False)
            D_db500 = np.ascontiguousarray(db500["D_fp32"], dtype=np.float32)
            Q_db500 = np.ascontiguousarray(db500["Q_fp32"][:200], dtype=np.float32)
            all_rows.extend(run_suite("dbpedia_500k_1536d", D_db500, Q_db500, "cosine", 10, tmp_dir))
            del db500, D_db500, Q_db500
            gc.collect()

    payload = {
        "hardware": hardware(CORES_DESC),
        "provenance": provenance(CORES, CORES_DESC),
        "pdx_commit": "cwida/PDX (v0.5)",
        "rows": all_rows,
    }
    with out_path.open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[saved] {out_path} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
