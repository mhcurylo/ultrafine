"""Per-pass timing of today's INT8 engine (roadmap step 9 baseline): where does a query spend
its time? First-pass in-RAM quantized scan vs stage-1.5 refine vs second-pass exact INT16 reads
from the mmap, at 1 thread (`threads=1`) and `--cores` (default 4) with `threads=None`,
warm and cold.

Indexes are built once into `bench/cache/passsplit/<name>/` and reopened mmap-backed.
`--cold` runs `sudo purge` (macOS; it prompts for the password) after loading and before each
timed pass, so the exact rows each query reads come from disk. Queries read mostly disjoint
rows, so every query in a cold pass is (nearly) cold.

Usage (repo root):
  .venv-test/bin/python bench/bench_pass_split.py arxiv768_100k dbpedia1536_100k arxiv768_1m
  .venv-test/bin/python bench/bench_pass_split.py --cold arxiv768_1m
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# Rayon reads RAYON_NUM_THREADS when its pool starts, so pin before importing the engine. When
# imported (bench_batch, check_cores) the caller has already pinned the process.
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    from harness.cores import cores_from_argv

    CORES, CORES_DESC = cores_from_argv()
else:
    CORES = int(os.environ.get("RAYON_NUM_THREADS", "4"))

from ultrafine_vec import CorruptIndexError  # noqa: E402

# The engine under a store; the public API has no per-pass timings.
from ultrafine_vec._native import _VerifiedIndex as VerifiedIndex  # noqa: E402

CACHE = Path("bench/cache")
PASSES = ("prepare_ns", "scan_ns", "refine_ns", "exact_ns", "total_ns")


def open_index(name: str) -> tuple[VerifiedIndex, np.ndarray]:
    z = np.load(CACHE / f"{name}.npz")
    Q = np.ascontiguousarray(z["Q_fp32"], dtype=np.float32)
    out = CACHE / "passsplit" / name
    if (out / "index.ufv").exists():
        try:
            return VerifiedIndex.load(str(out), mmap=True), Q
        except CorruptIndexError:  # written by an older format (no format compat): rebuild
            print(f"{name}: cached index is from an older format, rebuilding", flush=True)
    D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
    print(f"{name}: building index ({len(D)} docs) ...", flush=True)
    VerifiedIndex.from_numpy(D, mmap_path=str(out.with_suffix(".tmp.bin"))).save(str(out))
    out.with_suffix(".tmp.bin").unlink()
    del D
    return VerifiedIndex.load(str(out), mmap=True), Q


def run(idx: VerifiedIndex, Q: np.ndarray, parallel: bool) -> dict[str, float]:
    rows = []
    reads = []
    for q in Q:
        _, _, cert, t = idx.search_timed(q, k=10, threads=None if parallel else 1)
        rows.append([t[p] for p in PASSES])
        reads.append(cert.exact_reads_performed)
    a = np.asarray(rows, dtype=np.float64) / 1e3  # us
    res = {p[:-3]: float(a[:, i].mean()) for i, p in enumerate(PASSES)}
    res["p50_total"] = float(np.median(a[:, -1]))
    res["p99_total"] = float(np.percentile(a[:, -1], 99))
    res["reads"] = float(np.mean(reads))
    return res


def report(name: str, mode: str, threads: str, r: dict[str, float]) -> None:
    tot = r["total"]
    print(
        f"  {mode:<4} {threads:<3} total {tot:8.0f} us (p50 {r['p50_total']:7.0f}, p99 {r['p99_total']:7.0f})"
        f" | scan {r['scan']:8.0f} ({100 * r['scan'] / tot:3.0f}%)"
        f"  refine {r['refine']:6.0f} ({100 * r['refine'] / tot:3.0f}%)"
        f"  exact {r['exact']:7.0f} ({100 * r['exact'] / tot:3.0f}%)"
        f"  prep {r['prepare']:4.0f} | exact reads/q {r['reads']:6.1f}  QPS(1 stream) {1e6 / tot:7.1f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--cold", action="store_true", help="sudo purge before each timed pass")
    ap.add_argument("--queries", type=int, default=200)
    args = ap.parse_args()
    for name in args.names:
        idx, Q = open_index(name)
        Q = Q[: args.queries]
        print(f"{name}: n={len(idx)} d={idx.dim} queries={len(Q)}  RAM {idx.quantized_ram_bytes / 2**20:.0f} MiB"
              f"  exact {idx.exact_store_bytes / 2**20:.0f} MiB (mmap)")
        for parallel, threads in ((False, "1T"), (True, f"{CORES}T")):
            if args.cold:
                subprocess.run(["sudo", "purge"], check=True)
                report(name, "cold", threads, run(idx, Q, parallel))
            else:
                run(idx, Q[:20], parallel)  # warm the mmap and the caches
                report(name, "warm", threads, run(idx, Q, parallel))


if __name__ == "__main__":
    main()
