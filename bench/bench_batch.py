"""Batched-query throughput of an in-memory cosine `VerifiedStore`: `search_batch` in micro-batches of
Q against a loop of single-query `search`, warm, at 1 thread (`threads=1`) and `--cores` (default 5)
with `threads=None`. Hits, payloads and certificates must be identical (checked on every query).

Unfiltered, or with `--filter F [F ...]` a payload filter that keeps the fraction F of the rows
(`{"op": "eq", "key": "g", "value": 0}` over `g = i % round(1 / F)`); `--index-payload` adds a payload
index on `g`. Each run also prints the per-query split: filter (`count(filter)`) vs the rest (scan +
rescore + hits).

Usage (repo root, datasets in `bench/cache/<name>.npz`):
  .venv-test/bin/python bench/bench_batch.py arxiv768_100k dbpedia1536_100k arxiv768_1m
  .venv-test/bin/python bench/bench_batch.py arxiv768_100k --filter 1 0.1 0.01
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from harness.cores import cores_from_argv  # noqa: E402

CORES, CORES_DESC = cores_from_argv()  # before the engine import
from ultrafine_vec import VerifiedStore  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
BATCHES = (1, 4, 8, 32, 100)


def store_run(store, Q: np.ndarray, k: int, parallel: bool, bq: int, filt: str | None):
    t0 = time.perf_counter()
    if bq == 0:
        out = [store.search(q, k=k, filter=filt, threads=None if parallel else 1) for q in Q]
    else:
        out = []
        for i in range(0, len(Q), bq):
            out += store.search_batch(Q[i : i + bq], k=k, filter=filt, threads=None if parallel else 1)
    return time.perf_counter() - t0, out


def same(a, b) -> bool:
    return all(
        ha == hb
        and ca.exact_reads_performed == cb.exact_reads_performed
        and (ca.tau, ca.sigma, ca.sure_winners_count, ca.pruned_count) == (cb.tau, cb.sigma, cb.sure_winners_count, cb.pruned_count)
        for (ha, ca), (hb, cb) in zip(a, b, strict=True)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--filter", type=float, nargs="+", default=[1.0], metavar="F")
    ap.add_argument("--index-payload", action="store_true", help="index the `g` field")
    a = ap.parse_args()
    for name in a.names:
        z = np.load(CACHE / f"{name}.npz")
        D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
        Q = np.ascontiguousarray(np.resize(z["Q_fp32"], (a.queries, D.shape[1])), dtype=np.float32)
        for frac in a.filter:
            mod = max(1, round(1 / frac))
            store = VerifiedStore.in_memory(dim=D.shape[1])
            if a.index_payload:
                store.create_payload_index("g", "integer")
            step = 50_000
            for i in range(0, len(D), step):
                store.upsert(D[i : i + step], payloads=[{"g": j % mod} for j in range(i, min(i + step, len(D)))])
            filt = None if mod == 1 else json.dumps({"op": "eq", "key": "g", "value": 0})
            print(f"{name} store: n={len(D)} d={D.shape[1]} queries={a.queries} filter=1/{mod}"
                f"{' (g indexed)' if a.index_payload else ''}", flush=True)
            for parallel, label in (((False, "1T"),) if CORES == 1 else ((False, "1T"), (True, f"{CORES}T"))):
                store_run(store, Q[:20], a.k, parallel, 0, filt)  # warm
                t_s, res_s = store_run(store, Q, a.k, parallel, 0, filt)
                # `count(filter)` resolves the same candidate set without scoring: filter time.
                n_f = 20
                t0 = time.perf_counter()
                for _ in range(n_f if filt else 0):
                    store.count(filter=filt)
                filter_ms = (time.perf_counter() - t0) / n_f * 1e3
                total_ms = t_s / a.queries * 1e3
                print(
                    f"  {label:>3} per query: total {total_ms:.3f} ms = filter {filter_ms:.3f}"
                    f" + scan/rest {total_ms - filter_ms:.3f}",
                    flush=True,
                )
                line = f"  {label:>3} single {a.queries / t_s:7.1f} QPS |"
                for bq in BATCHES:
                    t_b, res_b = store_run(store, Q, a.k, parallel, bq, filt)
                    assert same(res_s, res_b), f"{name} Q={bq}: store batch differs"
                    line += f" Q={bq} {a.queries / t_b:7.1f} ({t_s / t_b:4.2f}x)"
                print(line, flush=True)
            print("  hits, payloads and certificates identical to single-query search", flush=True)
            del store


if __name__ == "__main__":
    main()
