"""Stage 0 memory roof, measured with the engine: `t` independent single-thread scanners.

Each of `--processes t` worker processes is pinned to its own CPU (Linux affinity: CPU 0, 1, ...),
opens the prepared store (`bench/cache/cloud/<name>/store`, see `prepare.py`) with `threads=1`,
waits at a barrier, then runs unfiltered k=10 searches for `--seconds`. No Rayon, no shared
barriers while scanning. Each search streams the whole code table once, so a worker's rate is
`table bytes x searches / seconds`; the sum over workers is the machine's achieved Pass-1
bandwidth. b_1 = the rate at t = 1; B_sock = the plateau of the sum as t grows.

Every worker holds its own copy of the code table (the RAM tier is per process), so the workers
read disjoint memory, as independent tenants would. Needs t x table bytes of RAM.

Usage (repo root):
  for t in 1 2 4 8 16; do bench/.venv/bin/python bench/cloud/roof.py --processes $t arxiv768_1m; done
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import time
from pathlib import Path
from typing import TextIO

import numpy as np

CLOUD = Path(__file__).resolve().parents[1] / "cache" / "cloud"


def perf_ctl(files: list[TextIO], cmd: str) -> None:
    """Send `enable` or `disable` to a `perf --control fifo:CTL,ACK` and wait until it has done so."""
    if files:
        files[0].write(cmd + "\n")
        files[0].flush()
        os.read(files[1].fileno(), 16)


def worker(cpu: int, name: str, seconds: float, barrier, results) -> None:  # type: ignore[no-untyped-def]
    if sys.platform == "linux":
        os.sched_setaffinity(0, {cpu})
    os.environ["RAYON_NUM_THREADS"] = "1"
    from ultrafine_vec import VerifiedStore

    store = VerifiedStore.open_readonly(str(CLOUD / name / "store"), mmap=True, threads=1)
    st = store.stats()
    dim = int(st["dim"] or 0)
    queries = np.fromfile(CLOUD / name / "queries.f32", dtype="<f4").reshape(-1, dim)
    table = st["quantized_ram_bytes"]
    for q in queries[:3]:  # warm: page cache, code paths
        store.search(q, k=10, threads=1)
    barrier.wait()
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < seconds:
        store.search(queries[n % len(queries)], k=10, threads=1)
        n += 1
    secs = time.perf_counter() - t0
    results.put({"cpu": cpu, "searches": n, "seconds": secs, "gb_s": table * n / secs / 1e9, "table_bytes": table})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None, help="append one JSON line per run")
    ap.add_argument("--perf-ctl", default=None, help="CTL,ACK fifos of a `perf -D -1 --control`: count the scans only")
    args = ap.parse_args()
    ctl, ack = args.perf_ctl.split(",") if args.perf_ctl else ("", "")
    perf = [open(ctl, "w"), open(ack)] if args.perf_ctl else []
    if sys.platform == "linux" and args.processes > len(os.sched_getaffinity(0)):
        raise SystemExit(f"--processes {args.processes} > {len(os.sched_getaffinity(0))} CPUs")

    ctx = mp.get_context("spawn")
    totals = []
    for rep in range(args.repeats):
        barrier = ctx.Barrier(args.processes + 1)
        results = ctx.Queue()
        procs = [
            ctx.Process(target=worker, args=(cpu, args.name, args.seconds, barrier, results))
            for cpu in range(args.processes)
        ]
        for p in procs:
            p.start()
        while barrier.n_waiting < args.processes:
            if any(p.exitcode for p in procs):
                for p in procs:
                    p.terminate()
                raise SystemExit("a worker failed before its first scan; see its traceback above")
            time.sleep(0.01)
        perf_ctl(perf, "enable")
        barrier.wait()
        rows: list[dict[str, float]] = []
        while len(rows) < len(procs):
            try:
                rows.append(results.get(timeout=1.0))
            except queue.Empty:
                dead = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
                if dead:
                    for p in procs:
                        p.terminate()
                    raise SystemExit(f"a worker failed (exit codes {dead}); see its traceback above")
        perf_ctl(perf, "disable")
        for p in procs:
            p.join()
        total = sum(r["gb_s"] for r in rows)
        totals.append(total)
        per = [round(r["gb_s"], 1) for r in sorted(rows, key=lambda r: r["cpu"])]
        print(f"t={args.processes} run {rep + 1}: {total:.1f} GB/s total, per process {per}")
        if args.out:
            with args.out.open("a") as f:
                f.write(json.dumps({"name": args.name, "t": args.processes, "rep": rep, "total_gb_s": total, "workers": rows}) + "\n")
    print(f"t={args.processes} median {float(np.median(totals)):.1f} GB/s")


if __name__ == "__main__":
    main()
