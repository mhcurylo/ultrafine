"""Batched-query throughput (roadmap step 7): `VerifiedIndex.search_batch` in micro-batches of Q
against a loop of single-query `search`, warm, at 1 thread (`parallel=False`) and `--threads`
(default 5) with `parallel=True`. Results must be identical (checked on every query).

Reuses the mmap-backed indexes in `bench/cache/passsplit/<name>/` (built by
`bench_pass_split.py` on first use).

Usage (repo root):
  .venv-test/bin/python bench/bench_batch.py arxiv768_100k dbpedia1536_100k arxiv768_1m
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

_threads = sys.argv[sys.argv.index("--threads") + 1] if "--threads" in sys.argv else "5"
os.environ["RAYON_NUM_THREADS"] = _threads

sys.path.insert(0, os.path.dirname(__file__))
from bench_pass_split import open_index  # noqa: E402

BATCHES = (1, 4, 8, 32, 100)


def single(idx, Q: np.ndarray, k: int, parallel: bool) -> tuple[float, np.ndarray]:
    t0 = time.perf_counter()
    ids = np.stack([idx.search(q, k=k, parallel=parallel)[0] for q in Q])
    return time.perf_counter() - t0, ids


def batched(idx, Q: np.ndarray, k: int, parallel: bool, bq: int) -> tuple[float, np.ndarray]:
    t0 = time.perf_counter()
    ids = np.concatenate(
        [idx.search_batch(Q[i : i + bq], k=k, parallel=parallel)[0] for i in range(0, len(Q), bq)]
    )
    return time.perf_counter() - t0, ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("-k", type=int, default=10)
    a = ap.parse_args()
    for name in a.names:
        idx, Q = open_index(name)
        n = a.queries
        Q = np.ascontiguousarray(np.resize(Q, (n, Q.shape[1])), dtype=np.float32)
        print(f"{name}: n={len(idx)} d={idx.dim} queries={n}", flush=True)
        for parallel, label in ((False, "1T"), (True, f"{a.threads}T")):
            single(idx, Q[: min(n, 20)], a.k, parallel)  # warm the page cache and the pool
            t_s, ids_s = single(idx, Q, a.k, parallel)
            line = f"  {label:>3} single {n / t_s:7.1f} QPS |"
            for bq in BATCHES:
                t_b, ids_b = batched(idx, Q, a.k, parallel, bq)
                assert np.array_equal(ids_s, ids_b), f"{name} Q={bq}: batch ids differ"
                line += f" Q={bq} {n / t_b:7.1f} ({t_s / t_b:4.2f}x)"
            print(line, flush=True)
        print("  ids identical to single-query search on every query", flush=True)


if __name__ == "__main__":
    main()
