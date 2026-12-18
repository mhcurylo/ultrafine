"""Per-query filters in one call: `search_batch(filters_json=...)` (queries grouped by filter;
small groups side by side on one thread each, large ones on all threads) against a loop of
`search`, which is what a server does today with requests from different tenants.

Records carry `tenant = row % T`. Each of the `--nq` queries picks a tenant at random (seeded),
so with T tenants a batch holds about nq / T queries per filter. `--unfiltered F` makes that
fraction of the queries unfiltered. Results must be identical (checked on every query).

Usage (repo root): bench/.venv/bin/python bench/bench_batch_filters.py --cores 4 arxiv768_100k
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
from ultrafine_vec import VerifiedStore  # noqa: E402

CACHE = os.path.join(os.path.dirname(__file__), "cache")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--nq", type=int, nargs="+", default=[64, 256])
    ap.add_argument("--tenants", type=int, nargs="+", default=[1000, 100, 8])
    ap.add_argument("--unfiltered", type=float, default=0.0)
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    for name in a.names:
        z = np.load(os.path.join(CACHE, f"{name}.npz"))
        D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
        Qall = np.ascontiguousarray(z["Q_fp32"], dtype=np.float32)
        for T in a.tenants:
            store = VerifiedStore.in_memory(dim=D.shape[1])
            store.create_payload_index("tenant", "integer")
            for s in range(0, len(D), 50_000):
                e = min(len(D), s + 50_000)
                store.upsert(D[s:e], payloads=[{"tenant": j % T} for j in range(s, e)])
            for nq in a.nq:
                Q = np.resize(Qall, (nq, D.shape[1]))
                tenants = rng.integers(0, T, nq)
                filters = [
                    None if rng.random() < a.unfiltered else json.dumps({"op": "eq", "key": "tenant", "value": int(t)})
                    for t in tenants
                ]
                loop_t, batch_t = [], []
                for _ in range(a.repeats):
                    t0 = time.perf_counter()
                    single = [store.search(q, k=a.k, filter_json=f) for q, f in zip(Q, filters, strict=True)]
                    loop_t.append(time.perf_counter() - t0)
                    t0 = time.perf_counter()
                    grouped = store.search_batch(Q, k=a.k, filters_json=filters)
                    batch_t.append(time.perf_counter() - t0)
                    assert [[h["id"] for h in hs] for hs, _ in single] == [[h["id"] for h in hs] for hs, _ in grouped]
                lm, bm = np.median(loop_t) * 1e3, np.median(batch_t) * 1e3
                groups = len(set(filters))
                print(
                    f"{name} T={T:5d} ({len(D) // T:6d} rows/tenant) nq={nq:3d} groups={groups:3d} | "
                    f"loop {lm:8.2f} ms ({lm / nq:.3f}/q) | grouped batch {bm:8.2f} ms ({bm / nq:.3f}/q) | {lm / bm:5.2f}x",
                    flush=True,
                )
            del store
    print("results identical to a loop of search on every query")


if __name__ == "__main__":
    main()
