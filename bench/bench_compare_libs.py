#!/usr/bin/env python3
"""Head-to-head benchmark: `ultrafine_vec` vs FAISS, USearch (NumKong), and sqlite-vec.

Measures RAM footprint, build time, single-query latency (1 core & `--cores N`), exact fallback reads,
Recall@k, and Exact Top-k Set Match Rate (zero-flip rate) on the exact same machine and vectors:
  1. Real BEIR `scifact`  (300 queries x 5,183 docs, dim=384)
  2. Real BEIR `nfcorpus` (323 queries x 3,633 docs, dim=384)
  3. 100,000 x 384-dim clustered perturbations of real BGE-small-en-v1.5 embeddings
  4. 1,000,000 x 384-dim clustered perturbations of real BGE-small-en-v1.5 embeddings
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

from _cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import faiss
import numpy as np
import sqlite_vec
from usearch.index import Index as UsearchIndex
from usearch.index import MetricKind
from usearch.index import search as usearch_search

from ultrafine_vec import VerifiedIndex


def eval_topk_metrics(
    pred_ids: list[list[int]],
    gt_fp32_sets: list[set[int]],
    gt_ref_sets: list[set[int]],
    k: int,
) -> tuple[float, float, float, float]:
    """Return (recall_vs_fp32, exact_set_vs_fp32, recall_vs_ref, exact_set_vs_ref)."""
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


def make_realistic_corpus(base_docs: np.ndarray, target_n: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_base, dim = base_docs.shape
    out = np.empty((target_n, dim), dtype=np.float32)
    chunk = 50_000
    pos = 0
    while pos < target_n:
        cnt = min(chunk, target_n - pos)
        sel = rng.integers(0, n_base, size=cnt)
        if pos == 0 and cnt >= n_base:
            out[:n_base] = base_docs
            rem = cnt - n_base
            if rem > 0:
                noise = rng.normal(0.0, 0.08, size=(rem, dim)).astype(np.float32)
                vecs = base_docs[sel[n_base:]] + noise
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                out[n_base:cnt] = vecs / norms
        else:
            noise = rng.normal(0.0, 0.08, size=(cnt, dim)).astype(np.float32)
            vecs = base_docs[sel] + noise
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            out[pos : pos + cnt] = vecs / norms
        pos += cnt
    return out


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


def bench_suite(
    name: str,
    D: np.ndarray,
    Q: np.ndarray,
    k: int,
    tmp_dir: Path,
    run_hnsw: bool = True,
    run_sqlite: bool = True,
) -> list[dict[str, Any]]:
    n_d, dim = D.shape
    n_q = Q.shape[0]
    rows: list[dict[str, Any]] = []

    print(f"\n================ {name} (N={n_d:,} docs x {dim}-dim, {n_q} queries, k={k}) ================")

    # 1. Build ultrafine_vec (mmap) first & compute ground truth sets
    mmap_path = tmp_dir / f"{name}_exact_i16.bin"
    t0 = time.perf_counter()
    uf = VerifiedIndex.from_numpy(D, mmap_path=str(mmap_path))
    uf_build_s = time.perf_counter() - t0
    uf_ram_mb = uf.quantized_ram_bytes / 1e6

    gt_fp32_sets, gt_ref_sets = compute_gt_sets(D, Q, uf, k)
    fp32_vs_ref_rec, fp32_vs_ref_ex, _, _ = eval_topk_metrics(
        [list(s) for s in gt_ref_sets], gt_fp32_sets, gt_ref_sets, k
    )
    print(
        f"  [reference] INT16-ref vs FP32: Recall@{k}={100*fp32_vs_ref_rec:.3f}%, "
        f"ExactSet@{k}={100*fp32_vs_ref_ex:.2f}%"
    )

    def record(
        engine: str,
        threads: int,
        ram_mb: float,
        build_s: float,
        ms_per_q: float,
        preds: list[list[int]],
        exact_reads: float,
        guaranteed: str,
    ) -> None:
        r_fp, ex_fp, r_ref, ex_ref = eval_topk_metrics(preds, gt_fp32_sets, gt_ref_sets, k)
        row = {
            "suite": name,
            "n_docs": n_d,
            "k": k,
            "engine": engine,
            "threads": threads,
            "ram_mb": ram_mb,
            "build_s": build_s,
            "ms_per_q": ms_per_q,
            "qps": 1000.0 / ms_per_q if ms_per_q > 0 else 0.0,
            "recall_fp32": r_fp,
            "exact_set_fp32": ex_fp,
            "recall_ref": r_ref,
            "exact_set_ref": ex_ref,
            "exact_reads": exact_reads,
            "guaranteed": guaranteed,
        }
        rows.append(row)
        print(
            f"  {engine:36s} | {threads:2d}T | RAM={ram_mb:6.1f}MB | "
            f"build={build_s:5.2f}s | {ms_per_q:7.3f} ms/q ({1000.0/ms_per_q:7.0f} QPS) | "
            f"Rec@{k}={100*r_fp:6.2f}% | ExSet={100*ex_fp:6.2f}% (ref {100*ex_ref:6.2f}%) | "
            f"reads={exact_reads:5.1f} | {guaranteed}"
        )

    # --- A. ultrafine_vec (1T & NT, set & ordered) ---
    for par, n_t in [(False, 1), (True, CORES)]:
        if n_d < 8192 and par:
            continue
        for ordered, tag in [(True, "ord")]:
            _ = uf.search(Q[0], k=k, threads=None if par else 1)
            t0 = time.perf_counter()  # one query per call, like the competitors
            res = [uf.search(Q[qi], k=k, threads=None if par else 1) for qi in range(n_q)]
            ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
            all_ids, certs = [r[0] for r in res], [r[2] for r in res]
            mean_reads = float(np.mean([c.exact_reads_performed for c in certs]))
            preds = [all_ids[i].tolist() for i in range(n_q)]
            record(
                f"ultrafine_vec INT8+L2 ({tag}, mmap)",
                n_t,
                uf_ram_mb,
                uf_build_s,
                ms_q,
                preds,
                mean_reads,
                "YES (Lean 0-ax)",
            )

    # --- B. FAISS IndexFlatIP (FP32 exact) ---
    t0 = time.perf_counter()
    f_flat = faiss.IndexFlatIP(dim)
    f_flat.add(D)
    f_flat_build = time.perf_counter() - t0
    f_flat_ram = D.nbytes / 1e6

    for n_t in (1, CORES):
        if n_d < 8192 and n_t == CORES:
            continue
        faiss.omp_set_num_threads(n_t)
        _ = f_flat.search(Q[0:1], k)
        t0 = time.perf_counter()
        preds = []
        for qi in range(n_q):
            _, ids = f_flat.search(Q[qi : qi + 1], k)
            preds.append([int(x) for x in ids[0].tolist()])
        ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
        record("FAISS IndexFlatIP (FP32 exact)", n_t, f_flat_ram, f_flat_build, ms_q, preds, float(n_d), "Exact FP32")
    del f_flat

    # --- C. FAISS IndexScalarQuantizer(QT_8bit): raw, +3x rescore, +5x rescore ---
    faiss.omp_set_num_threads(CORES)
    t0 = time.perf_counter()
    f_sq8 = faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    f_sq8.train(D)
    f_sq8.add(D)
    f_sq8_build = time.perf_counter() - t0
    f_sq8_ram = (n_d * dim) / 1e6  # 1 byte/dim (plus tiny global min/max)

    for n_t in (1, CORES):
        if n_d < 8192 and n_t == CORES:
            continue
        faiss.omp_set_num_threads(n_t)
        # Raw SQ8
        _ = f_sq8.search(Q[0:1], k)
        t0 = time.perf_counter()
        preds_raw = []
        for qi in range(n_q):
            _, ids = f_sq8.search(Q[qi : qi + 1], k)
            preds_raw.append([int(x) for x in ids[0].tolist()])
        ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
        record("FAISS SQ8 (raw INT8)", n_t, f_sq8_ram, f_sq8_build, ms_q, preds_raw, 0.0, "No")

        # SQ8 + oversample 3x / 5x exact FP32 rescore
        for mult in (3, 5):
            cand_k = min(n_d, k * mult)
            _ = f_sq8.search(Q[0:1], cand_k)
            t0 = time.perf_counter()
            preds_rs = []
            for qi in range(n_q):
                _, ids = f_sq8.search(Q[qi : qi + 1], cand_k)
                preds_rs.append(rescore_fp32_candidates(D, Q[qi], ids[0], k))
            ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
            record(
                f"FAISS SQ8 + {mult}x rescore (top-{cand_k})",
                n_t,
                f_sq8_ram,
                f_sq8_build,
                ms_q,
                preds_rs,
                float(cand_k),
                "No (heuristic)",
            )
    del f_sq8

    # --- D. USearch / NumKong exact f32 & exact i8 (+ 5x rescore) ---
    for n_t in (1, CORES):
        if n_d < 8192 and n_t == CORES:
            continue
        _ = usearch_search(D, Q[0], k, MetricKind.IP, exact=True, threads=n_t)
        t0 = time.perf_counter()
        preds = []
        for qi in range(n_q):
            m = usearch_search(D, Q[qi], k, MetricKind.IP, exact=True, threads=n_t)
            preds.append([int(x) for x in m.keys.tolist()])
        ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
        record("USearch/NumKong exact f32", n_t, D.nbytes / 1e6, 0.0, ms_q, preds, float(n_d), "Exact FP32")

    # USearch exact i8 (quantize once as int8 [-127, 127] scaled by 127, matching USearch's own i8 scale)
    t0 = time.perf_counter()
    D_i8 = np.rint(np.clip(D, -1.0, 1.0) * 127.0).astype(np.int8)
    Q_i8 = np.rint(np.clip(Q, -1.0, 1.0) * 127.0).astype(np.int8)
    ui8_build = time.perf_counter() - t0
    for n_t in (1, CORES):
        if n_d < 8192 and n_t == CORES:
            continue
        _ = usearch_search(D_i8, Q_i8[0], k, MetricKind.IP, exact=True, threads=n_t)
        t0 = time.perf_counter()
        preds_i8 = []
        for qi in range(n_q):
            m = usearch_search(D_i8, Q_i8[qi], k, MetricKind.IP, exact=True, threads=n_t)
            preds_i8.append([int(x) for x in m.keys.tolist()])
        ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
        record("USearch/NumKong exact i8 (raw)", n_t, D_i8.nbytes / 1e6, ui8_build, ms_q, preds_i8, 0.0, "No")

        cand_k = min(n_d, k * 5)
        t0 = time.perf_counter()
        preds_i8_rs = []
        for qi in range(n_q):
            m = usearch_search(D_i8, Q_i8[qi], cand_k, MetricKind.IP, exact=True, threads=n_t)
            preds_i8_rs.append(rescore_fp32_candidates(D, Q[qi], np.asarray(m.keys, dtype=np.int64), k))
        ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
        record(
            f"USearch exact i8 + 5x rescore",
            n_t,
            D_i8.nbytes / 1e6,
            ui8_build,
            ms_q,
            preds_i8_rs,
            float(cand_k),
            "No (heuristic)",
        )
    del D_i8, Q_i8

    # --- E. HNSW Approximate Nearest Neighbor baselines (FAISS HNSW & USearch HNSW) ---
    if run_hnsw:
        faiss.omp_set_num_threads(CORES)
        t0 = time.perf_counter()
        f_hnsw = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        f_hnsw.hnsw.efConstruction = 128
        f_hnsw.add(D)
        fh_build = time.perf_counter() - t0
        # Approximate RAM: FP32 vectors + ~64*4 bytes/node graph links
        fh_ram = (D.nbytes + n_d * 256) / 1e6
        faiss.omp_set_num_threads(1)
        for ef_s in (64, 128):
            f_hnsw.hnsw.efSearch = ef_s
            _ = f_hnsw.search(Q[0:1], k)
            t0 = time.perf_counter()
            preds = []
            for qi in range(n_q):
                _, ids = f_hnsw.search(Q[qi : qi + 1], k)
                preds.append([int(x) for x in ids[0].tolist()])
            ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
            record(f"FAISS HNSW-f32 (M=32, efS={ef_s})", 1, fh_ram, fh_build, ms_q, preds, 0.0, "No (ANN)")
        del f_hnsw

        t0 = time.perf_counter()
        u_hnsw = UsearchIndex(ndim=dim, metric="ip", dtype="i8", connectivity=32, expansion_add=128, expansion_search=128)
        u_hnsw.add(np.arange(n_d, dtype=np.uint64), D, threads=CORES)
        uh_build = time.perf_counter() - t0
        uh_ram = u_hnsw.memory_usage / 1e6
        _ = u_hnsw.search(Q[0], k, threads=1)
        t0 = time.perf_counter()
        preds = []
        for qi in range(n_q):
            m = u_hnsw.search(Q[qi], k, threads=1)
            preds.append([int(x) for x in m.keys.tolist()])
        ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
        record("USearch HNSW-i8 (M=32, efS=128)", 1, uh_ram, uh_build, ms_q, preds, 0.0, "No (ANN)")
        del u_hnsw

    # --- F. sqlite-vec (embedded SQLite flat exact FP32) ---
    if run_sqlite:
        db = sqlite3.connect(":memory:")
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        t0 = time.perf_counter()
        db.execute(f"CREATE VIRTUAL TABLE vecs USING vec0(emb float[{dim}] distance_metric=cosine)")
        # Batch insert in chunks
        chunk = 1000
        with db:
            for s in range(0, n_d, chunk):
                e = min(s + chunk, n_d)
                db.executemany(
                    "INSERT INTO vecs(rowid, emb) VALUES (?, ?)",
                    [(i, D[i].tobytes()) for i in range(s, e)],
                )
        sq_build = time.perf_counter() - t0
        n_sq_q = min(n_q, 50)
        _ = db.execute(
            "SELECT rowid FROM vecs WHERE emb MATCH ? AND k = ?", (Q[0].tobytes(), k)
        ).fetchall()
        t0 = time.perf_counter()
        preds_sq = []
        for qi in range(n_sq_q):
            res = db.execute(
                "SELECT rowid FROM vecs WHERE emb MATCH ? AND k = ?", (Q[qi].tobytes(), k)
            ).fetchall()
            preds_sq.append([int(r[0]) for r in res])
        ms_q = (time.perf_counter() - t0) * 1000.0 / n_sq_q
        # Evaluate on the first n_sq_q queries
        r_fp, ex_fp, r_ref, ex_ref = eval_topk_metrics(
            preds_sq, gt_fp32_sets[:n_sq_q], gt_ref_sets[:n_sq_q], k
        )
        rows.append(
            {
                "suite": name,
                "n_docs": n_d,
                "k": k,
                "engine": "sqlite-vec (FP32 cosine exact)",
                "threads": 1,
                "ram_mb": D.nbytes / 1e6,
                "build_s": sq_build,
                "ms_per_q": ms_q,
                "qps": 1000.0 / ms_q,
                "recall_fp32": r_fp,
                "exact_set_fp32": ex_fp,
                "recall_ref": r_ref,
                "exact_set_ref": ex_ref,
                "exact_reads": float(n_d),
                "guaranteed": "Exact FP32",
            }
        )
        print(
            f"  {'sqlite-vec (FP32 cosine exact)':36s} |  1T | RAM={D.nbytes/1e6:6.1f}MB | "
            f"build={sq_build:5.2f}s | {ms_q:7.3f} ms/q ({1000.0/ms_q:7.0f} QPS) | "
            f"Rec@{k}={100*r_fp:6.2f}% | ExSet={100*ex_fp:6.2f}% (ref {100*ex_ref:6.2f}%) | "
            f"reads={float(n_d):5.1f} | Exact FP32"
        )
        db.close()

    mmap_path.unlink(missing_ok=True)
    return rows


def main() -> None:
    bench_dir = Path(__file__).resolve().parent
    sf = np.load(bench_dir / "cache" / "scifact__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)
    nf = np.load(bench_dir / "cache" / "nfcorpus__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)

    D_sf = np.ascontiguousarray(sf["D_fp32"], dtype=np.float32)
    Q_sf = np.ascontiguousarray(sf["Q_fp32"], dtype=np.float32)
    D_nf = np.ascontiguousarray(nf["D_fp32"], dtype=np.float32)
    Q_nf = np.ascontiguousarray(nf["Q_fp32"], dtype=np.float32)

    all_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ultrafine_cmp_") as tmp:
        tmp_dir = Path(tmp)

        all_rows.extend(bench_suite("scifact_k10", D_sf, Q_sf, k=10, tmp_dir=tmp_dir, run_hnsw=True, run_sqlite=True))
        all_rows.extend(bench_suite("nfcorpus_k10", D_nf, Q_nf, k=10, tmp_dir=tmp_dir, run_hnsw=True, run_sqlite=True))

        base_docs = np.ascontiguousarray(np.concatenate([D_sf, D_nf], axis=0), dtype=np.float32)

        D_100k = make_realistic_corpus(base_docs, 100_000, seed=2026)
        all_rows.extend(
            bench_suite("scale_100k_k10", D_100k, Q_sf[:50], k=10, tmp_dir=tmp_dir, run_hnsw=True, run_sqlite=True)
        )
        del D_100k

        D_1m = make_realistic_corpus(base_docs, 1_000_000, seed=2026)
        all_rows.extend(
            bench_suite("scale_1M_k10", D_1m, Q_sf[:20], k=10, tmp_dir=tmp_dir, run_hnsw=False, run_sqlite=False)
        )
        del D_1m

    out_path = bench_dir / "cache" / "library_comparison.json"
    out_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
