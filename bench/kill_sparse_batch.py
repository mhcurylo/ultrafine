"""Interleaved A/B kill test for sparse filtered batching and prefetch (D-077 / D-078).

Builds read-only mmap VerifiedStores once under `/tmp/kill_sparse_batch_stores` from
`bench/cache/arxiv768_{100k,1m}.npz`, then runs alternating base and head child processes
pinned via `harness.cores.pin_cores(--cores)` across 1T and NT (`threads=None`).

Checks exact bit-parity of hit IDs and score bits across every cell, and reports median
batch p50 (ms) and speedup (`base / head`) across `--rounds`.

Usage (repo root):
  .venv-test/bin/python bench/kill_sparse_batch.py \
      --base-pypath /tmp/uf_base --cores 4 --rounds 5
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness.cores import start_monitor  # noqa: E402

BENCH = Path(__file__).resolve().parent
CACHE = BENCH / "cache"
STORE_ROOT = Path("/tmp/kill_sparse_batch_stores")

SETUP_CHILD = r"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, {bench!r})
from harness.cores import pin_cores
pin_cores({cores})
import numpy as np
import ultrafine_vec as uf

root = Path({store_root!r})
cache = Path({cache!r})
for name in {datasets!r}:
    sdir = root / name
    marker = sdir / ".ready"
    if marker.exists():
        continue
    z = np.load(cache / f"{{name}}.npz")
    D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
    n, dim = D.shape
    rows = np.arange(n)
    g = rows % 100
    c = rows * 100 // n
    t = rows % 10
    if sdir.exists():
        import shutil
        shutil.rmtree(sdir)
    store = uf.VerifiedStore(
        name=name,
        dim=dim,
        metric="cosine",
        persist_dir=str(sdir),
        durability="manual",
        mmap=True,
        fsync_policy="none",
    )
    store.create_payload_index("g", "integer")
    store.create_payload_index("c", "integer")
    store.create_payload_index("t", "integer")
    for s in range(0, n, 50_000):
        e = min(n, s + 50_000)
        payloads = [{{"g": int(g[j]), "c": int(c[j]), "t": int(t[j])}} for j in range(s, e)]
        store.upsert(D[s:e], payloads=payloads, ids=[str(j) for j in range(s, e)])
    store.compact()
    del store
    marker.write_text("ok\n")
print("SETUP_OK")
"""

BENCH_CHILD = r"""
import hashlib, json, struct, sys, time
from pathlib import Path
sys.path.insert(0, {bench!r})
from harness.cores import pin_cores
desc = pin_cores({cores})
import numpy as np
import ultrafine_vec as uf

root = Path({store_root!r})
cache = Path({cache!r})

SCENARIOS = {{
    "arxiv768_1m": [
        ("none", None, [1, 8, 256]),
        ("1%", {{"op": "eq", "key": "g", "value": 0}}, [1, 2, 8, 256]),
        ("1% clustered", {{"op": "eq", "key": "c", "value": 0}}, [1, 2, 8, 256]),
        ("10%", {{"op": "eq", "key": "t", "value": 0}}, [1, 8, 256]),
    ],
    "arxiv768_100k": [
        ("1%", {{"op": "eq", "key": "g", "value": 0}}, [1, 8, 16, 24, 256]),
        ("1% clustered", {{"op": "eq", "key": "c", "value": 0}}, [1, 8, 16, 24, 256]),
    ],
}}

out = {{"desc": desc, "cells": {{}}, "digest": {{}}}}

for name in {datasets!r}:
    z = np.load(cache / f"{{name}}.npz")
    Q_raw = np.ascontiguousarray(z["Q_fp32"], dtype=np.float32)
    Q_1024 = np.ascontiguousarray(np.resize(Q_raw, (1024, Q_raw.shape[1])), dtype=np.float32)
    store = uf.VerifiedStore.open_readonly(str(root / name), mmap=True)
    for t_label, threads in [("1T", 1), ("NT", None)]:
        for fname, fobj, batches in SCENARIOS[name]:
            fjson = None if fobj is None else json.dumps(fobj)
            # Warm once per filter
            store.search_batch(Q_1024[:8], k=10, filter_json=fjson, threads=threads)
            for bq in batches:
                if bq <= 2:
                    nq = 256 if not (name == "arxiv768_1m" and fname == "none") else 64
                elif bq <= 24:
                    target = 256 if (name == "arxiv768_1m" and fname == "none") else 512
                    nq = (target // bq) * bq
                else:
                    nq = 1024
                Qs = Q_1024[:nq]
                lats = []
                h = hashlib.blake2b(digest_size=8)
                for i in range(0, nq, bq):
                    Qb = Qs[i : i + bq]
                    t0 = time.perf_counter()
                    if bq == 1:
                        res = [store.search(Qb[0], k=10, filter_json=fjson, threads=threads)]
                    else:
                        res = store.search_batch(Qb, k=10, filter_json=fjson, threads=threads)
                    lats.append((time.perf_counter() - t0) * 1e3)
                    for hits, _ in res:
                        for hit in hits:
                            h.update(hit["id"].encode())
                            h.update(struct.pack("<d", float(hit["score"])))
                lats.sort()
                p50 = float(np.percentile(lats, 50))
                ms_per_q = float(sum(lats)) / nq
                key = f"{{name}}|{{t_label}}|{{fname}}|Q={{bq}}"
                out["cells"][key] = {{"p50_ms": p50, "ms_per_q": ms_per_q}}
                out["digest"][key] = h.hexdigest()
    del store

print("RESULT " + json.dumps(out))
"""


def run_child(py: str, code: str, pypath: str | None) -> str:
    env = dict(os.environ)
    if pypath:
        env["PYTHONPATH"] = pypath
    else:
        env.pop("PYTHONPATH", None)
    p = subprocess.run([py, "-c", code], capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise SystemExit(f"child failed (PYTHONPATH={pypath}):\n{p.stderr[-2500:]}\n{p.stdout[-1000:]}")
    return p.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=sys.executable)
    ap.add_argument("--head", default=sys.executable)
    ap.add_argument("--base-pypath", default="/tmp/uf_base")
    ap.add_argument("--head-pypath", default=None)
    ap.add_argument("--datasets", default="arxiv768_1m,arxiv768_100k")
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    datasets = [d.strip() for d in a.datasets.split(",") if d.strip()]
    start_monitor(a.cores)

    setup_code = SETUP_CHILD.format(
        bench=str(BENCH),
        cores=a.cores,
        store_root=str(STORE_ROOT),
        cache=str(CACHE),
        datasets=datasets,
    )
    run_child(a.head, setup_code, a.head_pypath)

    bench_code = BENCH_CHILD.format(
        bench=str(BENCH),
        cores=a.cores,
        store_root=str(STORE_ROOT),
        cache=str(CACHE),
        datasets=datasets,
    )

    res: dict[str, list[dict]] = {"base": [], "head": []}
    for r in range(a.rounds):
        order = ("base", "head") if r % 2 == 0 else ("head", "base")
        for who in order:
            py = a.base if who == "base" else a.head
            pypath = a.base_pypath if who == "base" else a.head_pypath
            stdout = run_child(py, bench_code, pypath)
            line = next(x for x in stdout.splitlines() if x.startswith("RESULT "))
            res[who].append(json.loads(line[len("RESULT ") :]))
        print(f"round {r + 1}/{a.rounds} done", file=sys.stderr, flush=True)

    b0, h0 = res["base"][0], res["head"][0]
    for key, d in b0["digest"].items():
        if h0["digest"][key] != d:
            raise SystemExit(f"digest mismatch in {key}: base={d} head={h0['digest'][key]}")

    print(f"\n### Kill test ({h0['desc']}, {a.rounds} interleaved rounds, mmap readonly)")
    print("| dataset | threads | filter | Q | base p50 ms (ms/q) | head p50 ms (ms/q) | speedup (base/head p50) |")
    print("| :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
    summary_rows = []
    for key in b0["cells"]:
        b_p50 = statistics.median(x["cells"][key]["p50_ms"] for x in res["base"])
        h_p50 = statistics.median(x["cells"][key]["p50_ms"] for x in res["head"])
        b_mpq = statistics.median(x["cells"][key]["ms_per_q"] for x in res["base"])
        h_mpq = statistics.median(x["cells"][key]["ms_per_q"] for x in res["head"])
        ds, t_lbl, fname, q_lbl = key.split("|")
        sp = b_p50 / h_p50
        print(
            f"| {ds} | {t_lbl} | {fname} | {q_lbl} | "
            f"{b_p50:.3f} ({b_mpq:.3f}) | {h_p50:.3f} ({h_mpq:.3f}) | {sp:.3f}x |"
        )
        summary_rows.append(
            {
                "key": key,
                "base_p50_ms": b_p50,
                "head_p50_ms": h_p50,
                "base_ms_per_q": b_mpq,
                "head_ms_per_q": h_mpq,
                "speedup": sp,
            }
        )
    print("\nAll hit IDs and score bits identical across every cell.")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({"desc": h0["desc"], "rounds": a.rounds, "rows": summary_rows}, indent=2))


if __name__ == "__main__":
    main()
