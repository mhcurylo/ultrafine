#!/usr/bin/env python3
"""Stage 4.1: Real High-Dimensional Corpora Benchmark (768-dim arXiv InstructorXL & 1536-dim DBpedia OpenAI-3-large).

Evaluates:
  - ultrafine_vec (INT8-block32-asym + L2-whole, mmap) for k in {1, 5, 10}, 1T & NT (`--cores`), set & ord
  - FAISS IndexFlatIP (FP32 exact, 1T & NT (`--cores`))
  - FAISS IndexScalarQuantizer(QT_8bit) raw, +3x rescore, +5x rescore (1T & NT)
  - sqrt(D) geometric diagnostic at k=10 comparing INT8-block32+L2-whole vs INT8-block32+L2-block32 vs INT8-block16+L2-whole
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

from _cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import faiss
import numpy as np

from ultrafine_vec import S_REF, VerifiedIndex


def eval_topk_metrics(
    pred_ids: list[list[int]],
    gt_fp32_sets: list[set[int]],
    gt_ref_sets: list[set[int]],
    k: int,
) -> tuple[float, float, float, float]:
    n_q = len(pred_ids)
    rec_fp32 = 0.0
    ex_fp32 = 0
    rec_ref = 0.0
    ex_ref = 0
    for pred, gfp, gref in zip(pred_ids, gt_fp32_sets, gt_ref_sets):
        ps = set(pred[:k])
        rec_fp32 += len(ps & gfp) / k
        if ps == gfp:
            ex_fp32 += 1
        rec_ref += len(ps & gref) / k
        if ps == gref:
            ex_ref += 1
    return rec_fp32 / n_q, ex_fp32 / n_q, rec_ref / n_q, ex_ref / n_q


def compute_gt_sets(
    D_fp32: np.ndarray, Q_fp32: np.ndarray, uf_idx: VerifiedIndex, k: int
) -> tuple[list[set[int]], list[set[int]]]:
    n_q = Q_fp32.shape[0]
    gt_fp32_sets: list[set[int]] = []
    gt_ref_sets: list[set[int]] = []
    for qi in range(n_q):
        sc = D_fp32 @ Q_fp32[qi]
        top_part = np.argpartition(sc, -k)[-k:]
        gt_fp32_sets.append(set(int(x) for x in top_part.tolist()))
        ref_i, _ = uf_idx.exact_brute_force(Q_fp32[qi], k=k)
        gt_ref_sets.append(set(int(x) for x in ref_i.tolist()))
    return gt_fp32_sets, gt_ref_sets


def rescore_fp32_candidates(
    D_fp32: np.ndarray, q: np.ndarray, cand_ids: np.ndarray, k: int
) -> list[int]:
    valid = cand_ids[cand_ids >= 0]
    if valid.size <= k:
        return [int(x) for x in valid.tolist()]
    sc = D_fp32[valid] @ q
    top_local = np.argpartition(sc, -k)[-k:]
    top_local = top_local[np.argsort(-sc[top_local])]
    return [int(valid[j]) for j in top_local.tolist()]


def ceilsqrt_fast_exact(arr: np.ndarray) -> np.ndarray:
    n = arr.astype(np.int64)
    s = np.floor(np.sqrt(np.maximum(0, n - 1).astype(np.float64))).astype(np.int64) + 1
    s = np.where(n <= 0, 0, s)
    while True:
        too_small = (n > 0) & (s * s < n)
        if not np.any(too_small):
            break
        s = np.where(too_small, s + 1, s)
    while True:
        too_large = (n > 0) & ((s - 1) * (s - 1) >= n)
        if not np.any(too_large):
            break
        s = np.where(too_large, s - 1, s)
    return s


def sqrt_d_diagnostic(D: np.ndarray, Q: np.ndarray, k: int = 10) -> list[dict[str, Any]]:
    """Measure exact boundary read counts (|B|) for L2-whole vs L2-block32 vs block16+L2-whole."""
    n_d, dim = D.shape
    n_q = Q.shape[0]
    Q_ref = np.rint(np.clip(Q, -1.0, 1.0) * float(S_REF)).astype(np.int64)
    Q_l2_whole = ceilsqrt_fast_exact(np.sum(Q_ref * Q_ref, axis=1))  # (n_q,)

    configs = [
        ("INT8-block32-asym + L2-whole (u32)", 32, False, dim + (dim // 32) * 4 + 4),
        ("INT8-block32-asym + L2-block32 (u32)", 32, True, dim + (dim // 32) * 8),
        ("INT8-block16-asym + L2-whole (u32)", 16, False, dim + (dim // 16) * 4 + 4),
    ]
    out: list[dict[str, Any]] = []
    chunk_sz = 20_000

    for label, block_size, use_blk_l2, bytes_per_doc in configs:
        n_blocks = dim // block_size
        Q_blocks = Q_ref.reshape(n_q, n_blocks, block_size)
        Q_sum_blk = np.sum(Q_blocks, axis=2)  # (n_q, n_blocks)
        Q_l2_blk = ceilsqrt_fast_exact(np.sum(Q_blocks * Q_blocks, axis=2)) if use_blk_l2 else None

        val_all = np.empty((n_q, n_d), dtype=np.int64)
        err_all = np.empty((n_q, n_d), dtype=np.int64)

        for start in range(0, n_d, chunk_sz):
            end = min(start + chunk_sz, n_d)
            cnt = end - start
            D_chunk = np.rint(np.clip(D[start:end], -1.0, 1.0) * float(S_REF)).astype(np.int64)
            X = D_chunk.reshape(cnt, n_blocks, block_size)
            zp = np.min(X, axis=2)
            span = np.max(X, axis=2) - zp
            step = np.maximum(1, (span + 254) // 255)
            half = step // 2
            dq = (X - zp[:, :, None] + half[:, :, None]) // step[:, :, None]
            recon = zp[:, :, None] + dq * step[:, :, None]
            res = X - recon

            # Midpoint score: sum_b (Q_sum_b * zp_b + (Q_b @ dq_b^T) * step_b)
            # Use float64 intermediate only? No! Max |Q_b @ dq_b^T| <= 32 * 32767 * 255 < 2^28 << 2^53,
            # or exact int64 loop over blocks.
            val_chunk = np.zeros((n_q, cnt), dtype=np.int64)
            for b in range(n_blocks):
                dot_b = Q_blocks[:, b, :] @ dq[:, b, :].T
                val_chunk += Q_sum_blk[:, b][:, None] * zp[:, b][None, :] + dot_b * step[:, b][None, :]
            val_all[:, start:end] = val_chunk

            if use_blk_l2:
                assert Q_l2_blk is not None
                R_l2_blk = ceilsqrt_fast_exact(np.sum(res * res, axis=2))  # (cnt, n_blocks)
                err_all[:, start:end] = Q_l2_blk @ R_l2_blk.T
            else:
                res_flat = res.reshape(cnt, dim)
                R_l2_whole = ceilsqrt_fast_exact(np.sum(res_flat * res_flat, axis=1))
                err_all[:, start:end] = Q_l2_whole[:, None] * R_l2_whole[None, :]

        lo = val_all - err_all
        hi = val_all + err_all
        b_counts: list[int] = []
        w_counts: list[int] = []
        boundary_empty_n = 0
        for qi in range(n_q):
            lo_q = lo[qi]
            hi_q = hi[qi]
            tau = int(np.partition(lo_q, n_d - k)[n_d - k])
            sigma = int(np.partition(hi_q, n_d - (k + 1))[n_d - (k + 1)])
            w_cnt = int(np.sum(lo_q > sigma))
            l_cnt = int(np.sum(hi_q < tau))
            b_cnt = n_d - w_cnt - l_cnt
            w_counts.append(w_cnt)
            b_counts.append(b_cnt)
            if b_cnt == 0:
                boundary_empty_n += 1

        row = {
            "dim": dim,
            "k": k,
            "scheme": label,
            "bytes_per_doc": bytes_per_doc,
            "ram_mb": n_d * bytes_per_doc / 1e6,
            "fp32_ratio": (dim * 4.0) / bytes_per_doc,
            "mean_boundary_reads": float(np.mean(b_counts)),
            "median_boundary_reads": float(np.median(b_counts)),
            "p95_boundary_reads": float(np.percentile(b_counts, 95)),
            "mean_sure_winners": float(np.mean(w_counts)),
            "boundary_empty_rate": boundary_empty_n / n_q,
        }
        out.append(row)
        print(
            f"  [diag {dim}d k={k}] {label:38s} | {bytes_per_doc:4d} B/doc ({row['fp32_ratio']:.2f}x) | "
            f"mean |B|={row['mean_boundary_reads']:6.2f} (med {row['median_boundary_reads']:5.1f}, "
            f"p95 {row['p95_boundary_reads']:6.1f}) | boundary_empty={100*row['boundary_empty_rate']:5.1f}%"
        )
    return out


def bench_dataset(name: str, npz_path: Path, tmp_dir: Path) -> dict[str, Any]:
    data = np.load(npz_path, allow_pickle=False)
    D = np.ascontiguousarray(data["D_fp32"], dtype=np.float32)
    Q = np.ascontiguousarray(data["Q_fp32"], dtype=np.float32)
    n_d, dim = D.shape
    n_q = Q.shape[0]

    print(f"\n==================== {name} ({n_d:,} docs x {dim}-dim, {n_q} real queries) ====================")

    mmap_path = tmp_dir / f"{name}_exact_i16.bin"
    t0 = time.perf_counter()
    uf = VerifiedIndex.from_numpy(D, mmap_path=str(mmap_path))
    uf_build_s = time.perf_counter() - t0
    uf_ram_mb = uf.quantized_ram_bytes / 1e6
    uf_b_per_doc = uf.quantized_ram_bytes / n_d
    print(f"  ultrafine_vec build={uf_build_s:.3f}s, RAM={uf_ram_mb:.2f} MB ({uf_b_per_doc:.0f} B/doc vs {dim*4} B FP32 = {(dim*4)/uf_b_per_doc:.2f}x)")

    # Pre-build FAISS indexes
    t0 = time.perf_counter()
    f_flat = faiss.IndexFlatIP(dim)
    f_flat.add(D)
    f_flat_build = time.perf_counter() - t0
    f_flat_ram = D.nbytes / 1e6

    faiss.omp_set_num_threads(CORES)
    t0 = time.perf_counter()
    f_sq8 = faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    f_sq8.train(D)
    f_sq8.add(D)
    f_sq8_build = time.perf_counter() - t0
    f_sq8_ram = (n_d * dim) / 1e6

    rows: list[dict[str, Any]] = []
    for k in (1, 5, 10):
        print(f"\n  --- k = {k} ---")
        gt_fp32_sets, gt_ref_sets = compute_gt_sets(D, Q, uf, k)
        r_fp, ex_fp, _, _ = eval_topk_metrics([list(s) for s in gt_ref_sets], gt_fp32_sets, gt_fp32_sets, k)
        print(f"  [ref] INT16-ref vs FP32: Recall@{k}={100*r_fp:.3f}%, ExactSet@{k}={100*ex_fp:.2f}%")

        def record(
            engine: str,
            threads: int,
            ram_mb: float,
            build_s: float,
            ms_q: float,
            preds: list[list[int]],
            mean_reads: float,
            med_reads: float,
            boundary_empty_rate: float,
            prune_rate: float,
            guaranteed: str,
            verify_ref: bool = False,
        ) -> None:
            rec_fp, ex_fp, rec_ref, ex_ref = eval_topk_metrics(preds, gt_fp32_sets, gt_ref_sets, k)
            if verify_ref:
                assert rec_ref == 1.0 and ex_ref == 1.0, (
                    f"Exactness violation for {engine} k={k}: rec_ref={rec_ref}, ex_ref={ex_ref}"
                )
            row = {
                "dataset": name,
                "n_docs": n_d,
                "dim": dim,
                "n_queries": n_q,
                "k": k,
                "engine": engine,
                "threads": threads,
                "ram_mb": ram_mb,
                "build_s": build_s,
                "ms_per_q": ms_q,
                "qps": 1000.0 / ms_q if ms_q > 0 else 0.0,
                "recall_fp32": rec_fp,
                "exact_set_fp32": ex_fp,
                "recall_ref": rec_ref,
                "exact_set_ref": ex_ref,
                "mean_exact_reads": mean_reads,
                "median_exact_reads": med_reads,
                "boundary_empty_rate": boundary_empty_rate,
                "pruning_rate": prune_rate,
                "guaranteed": guaranteed,
            }
            rows.append(row)
            print(
                f"    {engine:36s} | {threads:2d}T | {ms_q:7.3f} ms/q ({row['qps']:6.0f} QPS) | "
                f"Rec@{k}={100*rec_fp:6.2f}% | ExSet={100*ex_fp:6.2f}% (ref {100*ex_ref:6.2f}%) | "
                f"reads={mean_reads:6.1f} (med {med_reads:5.1f}) | boundary_empty={100*boundary_empty_rate:4.1f}%"
            )

        for par, n_t in [(False, 1), (True, CORES)]:
            for ordered, tag in [(True, "ord")]:
                _ = uf.search(Q[0], k=k, threads=None if par else 1)
                t0 = time.perf_counter()  # one query per call, like the competitors
                res = [uf.search(Q[qi], k=k, threads=None if par else 1) for qi in range(n_q)]
                ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
                all_ids, certs = [r[0] for r in res], [r[2] for r in res]
                reads_arr = [c.exact_reads_performed for c in certs]
                mean_r = float(np.mean(reads_arr))
                med_r = float(np.median(reads_arr))
                zero_r = float(np.mean([1.0 if c.boundary_empty else 0.0 for c in certs]))
                prune_r = float(np.mean([c.pruning_rate for c in certs]))
                preds = [all_ids[i].tolist() for i in range(n_q)]
                record(
                    f"ultrafine_vec INT8+L2 ({tag}, mmap)",
                    n_t,
                    uf_ram_mb,
                    uf_build_s,
                    ms_q,
                    preds,
                    mean_r,
                    med_r,
                    zero_r,
                    prune_r,
                    "YES (Lean 0-ax)",
                    verify_ref=True,
                )

        # FAISS IndexFlatIP
        for n_t in (1, CORES):
            faiss.omp_set_num_threads(n_t)
            _ = f_flat.search(Q[0:1], k)
            t0 = time.perf_counter()
            preds = []
            for qi in range(n_q):
                _, ids = f_flat.search(Q[qi : qi + 1], k)
                preds.append([int(x) for x in ids[0].tolist()])
            ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
            record("FAISS IndexFlatIP (FP32 exact)", n_t, f_flat_ram, f_flat_build, ms_q, preds, float(n_d), float(n_d), 0.0, 0.0, "Exact FP32")

        # FAISS SQ8 raw + 3x + 5x rescore
        for n_t in (1, CORES):
            faiss.omp_set_num_threads(n_t)
            _ = f_sq8.search(Q[0:1], k)
            t0 = time.perf_counter()
            preds_raw = []
            for qi in range(n_q):
                _, ids = f_sq8.search(Q[qi : qi + 1], k)
                preds_raw.append([int(x) for x in ids[0].tolist()])
            ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
            record("FAISS SQ8 (raw INT8)", n_t, f_sq8_ram, f_sq8_build, ms_q, preds_raw, 0.0, 0.0, 1.0, 1.0, "No")

            for mult in (3, 5):
                cand_k = min(n_d, k * mult)
                _ = f_sq8.search(Q[0:1], cand_k)
                t0 = time.perf_counter()
                preds_rs = []
                for qi in range(n_q):
                    _, ids = f_sq8.search(Q[qi : qi + 1], cand_k)
                    preds_rs.append(rescore_fp32_candidates(D, Q[qi], ids[0], k))
                ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
                record(f"FAISS SQ8 + {mult}x rescore (top-{cand_k})", n_t, f_sq8_ram, f_sq8_build, ms_q, preds_rs, float(cand_k), float(cand_k), 0.0, 1.0 - cand_k / n_d, "No (heuristic)")

    del f_flat, f_sq8
    print("\n  --- sqrt(D) Tightness Diagnostic (k = 10) ---")
    diag_rows = sqrt_d_diagnostic(D, Q, k=10)
    mmap_path.unlink(missing_ok=True)
    return {"rows": rows, "diagnostic": diag_rows}


def main() -> None:
    bench_dir = Path(__file__).resolve().parent
    cache_dir = bench_dir / "cache"
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="ultrafine_hd_") as tmp:
        tmp_dir = Path(tmp)
        results["arxiv768_100k"] = bench_dataset("arxiv768_100k", cache_dir / "arxiv768_100k.npz", tmp_dir)
        results["dbpedia1536_100k"] = bench_dataset("dbpedia1536_100k", cache_dir / "dbpedia1536_100k.npz", tmp_dir)

    out_path = cache_dir / "highdim_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
