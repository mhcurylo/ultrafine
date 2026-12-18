"""Check `harness.cores.pin_cores` placement by timing (no root needed): one process per mode, the
same CPU-bound batch search, queries/s per thread. `ecores` runs the child under
`taskpolicy -b` (Darwin background band: E cores only, the reference a stray E-core thread would
show). QoS `utility` is not such a reference: macOS still runs it on idle P cores.

Usage: .venv-test/bin/python bench/check_cores.py [name] [--cores 1 4]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

CHILD = r"""
import sys, time, json
sys.path.insert(0, {bench!r})
from harness.cores import pin_cores
desc = pin_cores({n}, {qos!r})
import numpy as np
from bench_pass_split import open_index
idx, Q = open_index({name!r})
Q = np.ascontiguousarray(Q[:100])
idx.search_batch(Q, k=10, threads=None)  # warm
best = 0.0
for _ in range(5):
    t0 = time.perf_counter(); r = 0
    while time.perf_counter() - t0 < 1.0:
        idx.search_batch(Q, k=10, threads=None); r += 1
    best = max(best, r * len(Q) / (time.perf_counter() - t0))
print(json.dumps({{"desc": desc, "qps": best}}))
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="arxiv768_100k")
    ap.add_argument("--cores", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--modes", nargs="+", default=["interactive", "default", "ecores"])
    a = ap.parse_args()
    bench = os.path.dirname(os.path.abspath(__file__))
    for n in a.cores:
        for qos in a.modes:
            q = "default" if qos == "ecores" else qos
            code = CHILD.format(bench=bench, n=n, qos=q, name=a.name)
            wrap = ["taskpolicy", "-b"] if qos == "ecores" else []
            out = subprocess.run([*wrap, sys.executable, "-c", code], capture_output=True, text=True)
            if out.returncode != 0:
                print(f"n={n} {qos}: FAILED {out.stderr.strip().splitlines()[-1:]}")
                continue
            r = json.loads(out.stdout.strip().splitlines()[-1])
            print(f"n={n} {qos:12s} {r['qps']:8.0f} q/s  {r['qps'] / n:7.0f} q/s/thread  ({r['desc']})")


if __name__ == "__main__":
    main()
