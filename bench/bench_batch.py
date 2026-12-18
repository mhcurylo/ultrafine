"""Batched-query throughput (roadmap step 7): `VerifiedIndex.search_batch` in micro-batches of Q
against a loop of single-query `search`, warm, at 1 thread (`threads=1`) and `--cores`
(default 5) with `threads=None`. Results must be identical (checked on every query).

Reuses the mmap-backed indexes in `bench/cache/passsplit/<name>/` (built by
`bench_pass_split.py` on first use).

`--filter F [F ...]` instead benchmarks `search_batch_filtered` against a loop of
`search_filtered`, with a seeded uniform-random sorted `allowed_ids` keeping fraction F of docs.

`--store` runs the same comparison one level up, on an in-memory cosine `VerifiedStore` (hits,
payloads and certificates must match): unfiltered, and with `--filter F` a payload filter
(`{"op": "eq", "key": "g", "value": 0}` over `g = i % round(1 / F)`); `--index-payload` adds a
payload index on `g`. Each run also prints the per-query split: filter (`count(filter)`) vs the
rest (scan + rescore + hits).

Usage (repo root):
  .venv-test/bin/python bench/bench_batch.py arxiv768_100k dbpedia1536_100k arxiv768_1m
  .venv-test/bin/python bench/bench_batch.py arxiv768_100k --filter 0.5 0.1 0.01
  .venv-test/bin/python bench/bench_batch.py arxiv768_100k --store --filter 1 0.1 0.01
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from harness.cores import cores_from_argv  # noqa: E402

CORES, CORES_DESC = cores_from_argv()  # before the engine import
from bench_pass_split import CACHE, open_index  # noqa: E402

BATCHES = (1, 4, 8, 32, 100)


def single(idx, Q: np.ndarray, k: int, parallel: bool, allowed=None) -> tuple[float, np.ndarray]:
    t0 = time.perf_counter()
    if allowed is None:
        ids = np.stack([idx.search(q, k=k, threads=None if parallel else 1)[0] for q in Q])
    else:
        ids = np.stack([idx.search_filtered(q, allowed, k=k, threads=None if parallel else 1)[0] for q in Q])
    return time.perf_counter() - t0, ids


def batched(
    idx, Q: np.ndarray, k: int, parallel: bool, bq: int, allowed=None
) -> tuple[float, np.ndarray]:
    t0 = time.perf_counter()
    if allowed is None:
        parts = [idx.search_batch(Q[i : i + bq], k=k, threads=None if parallel else 1)[0] for i in range(0, len(Q), bq)]
    else:
        parts = [
            idx.search_batch_filtered(Q[i : i + bq], allowed, k=k, threads=None if parallel else 1)[0]
            for i in range(0, len(Q), bq)
        ]
    ids = np.concatenate(parts)
    return time.perf_counter() - t0, ids


def store_run(store, Q: np.ndarray, k: int, parallel: bool, bq: int, filt: str | None):
    t0 = time.perf_counter()
    if bq == 0:
        out = [store.search(q, k=k, filter_json=filt, threads=None if parallel else 1) for q in Q]
    else:
        out = []
        for i in range(0, len(Q), bq):
            out += store.search_batch(Q[i : i + bq], k=k, filter_json=filt, threads=None if parallel else 1)
    return time.perf_counter() - t0, out


def same(a, b) -> bool:
    return all(
        ha == hb
        and ca.exact_reads_performed == cb.exact_reads_performed
        and (ca.tau, ca.sigma, ca.sure_winners_count, ca.pruned_count) == (cb.tau, cb.sigma, cb.sure_winners_count, cb.pruned_count)
        for (ha, ca), (hb, cb) in zip(a, b, strict=True)
    )


def main_store(a) -> None:
    from ultrafine_vec import VerifiedStore

    for name in a.names:
        z = np.load(CACHE / f"{name}.npz")
        D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
        Q = np.ascontiguousarray(np.resize(z["Q_fp32"], (a.queries, D.shape[1])), dtype=np.float32)
        for frac in a.filter or [1.0]:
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
                    store.count(filt)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--filter", type=float, nargs="+", default=None, metavar="F")
    ap.add_argument("--store", action="store_true")
    ap.add_argument("--index-payload", action="store_true", help="--store: index the `g` field")
    a = ap.parse_args()
    if a.store:
        main_store(a)
        return
    for name in a.names:
        idx, Q = open_index(name)
        n = a.queries
        Q = np.ascontiguousarray(np.resize(Q, (n, Q.shape[1])), dtype=np.float32)
        rng = np.random.default_rng(7)
        fracs = [None] if a.filter is None else a.filter
        for frac in fracs:
            allowed = None
            tag = ""
            if frac is not None:
                keep = rng.random(len(idx)) < frac
                allowed = np.flatnonzero(keep).astype(np.int64)
                tag = f" filter={frac:g} (m={len(allowed)})"
            print(f"{name}: n={len(idx)} d={idx.dim} queries={n}{tag}", flush=True)
            for parallel, label in (((False, "1T"),) if CORES == 1 else ((False, "1T"), (True, f"{CORES}T"))):
                single(idx, Q[: min(n, 20)], a.k, parallel, allowed)  # warm cache and pool
                t_s, ids_s = single(idx, Q, a.k, parallel, allowed)
                line = f"  {label:>3} single {n / t_s:7.1f} QPS |"
                for bq in BATCHES:
                    t_b, ids_b = batched(idx, Q, a.k, parallel, bq, allowed)
                    assert np.array_equal(ids_s, ids_b), f"{name} Q={bq}: batch ids differ"
                    line += f" Q={bq} {n / t_b:7.1f} ({t_s / t_b:4.2f}x)"
                print(line, flush=True)
            print("  ids identical to single-query search on every query", flush=True)


if __name__ == "__main__":
    main()
