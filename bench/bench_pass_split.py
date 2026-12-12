"""Per-pass timing of today's INT8 engine (roadmap step 9 baseline): where does a query spend
its time? First-pass in-RAM quantized scan vs stage-1.5 refine vs second-pass exact INT16 reads
from the mmap, at 1 thread (`parallel=False`) and `--threads` (default 5) with `parallel=True`,
warm and cold.

Indexes are built once into `bench/cache/passsplit/<name>/` and reopened mmap-backed.
`--cold` runs `sudo purge` (macOS; it prompts for the password) after loading and before each
timed pass, so the exact rows each query reads come from disk. Queries read mostly disjoint
rows, so every query in a cold pass is (nearly) cold.

`--lowrank` also builds the step 9 prototype (`LowRankProto`: rank-16 integer PCA basis at
`--scale` S, certified INT4 residual) over the *same* `exact_i16.bin` and times it back-to-back
with INT8 in every pass (same full-query timer), checking both return identical top-k ids.

Usage (repo root):
  .venv-test/bin/python bench/bench_pass_split.py arxiv768_100k dbpedia1536_100k arxiv768_1m
  .venv-test/bin/python bench/bench_pass_split.py --cold arxiv768_1m
  .venv-test/bin/python bench/bench_pass_split.py --lowrank [--cold] arxiv768_100k dbpedia1536_100k arxiv768_1m
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

# Rayon reads RAYON_NUM_THREADS when its pool starts, so set it before importing the engine.
# Default 5: on a MacBook Air more threads mostly add E-cores and thermal throttling.
_threads = sys.argv[sys.argv.index("--threads") + 1] if "--threads" in sys.argv else "5"
os.environ["RAYON_NUM_THREADS"] = _threads

from ultrafine_vec import VerifiedIndex  # noqa: E402
from ultrafine_vec._native import LowRankProto  # noqa: E402

CACHE = Path("bench/cache")
PASSES = ("prepare_ns", "scan_ns", "refine_ns", "exact_ns", "total_ns")


def open_index(name: str) -> tuple[VerifiedIndex, np.ndarray]:
    z = np.load(CACHE / f"{name}.npz")
    Q = np.ascontiguousarray(z["Q_fp32"], dtype=np.float32)
    out = CACHE / "passsplit" / name
    if not (out / "index.ufv").exists():
        D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
        print(f"{name}: building index ({len(D)} docs) ...", flush=True)
        VerifiedIndex.from_numpy(D, mmap_path=str(out.with_suffix(".tmp.bin"))).save(str(out))
        out.with_suffix(".tmp.bin").unlink()
        del D
    return VerifiedIndex.load(str(out), mmap=True), Q


# One query -> (top-k ids, timings ns, exact reads).
Searcher = Callable[[np.ndarray, bool], tuple[list[int], dict[str, int], int]]


def int8_searcher(idx: VerifiedIndex) -> Searcher:
    def f(q: np.ndarray, parallel: bool) -> tuple[list[int], dict[str, int], int]:
        ids, _, cert, t = idx.search_timed(q, k=10, ordered=True, parallel=parallel)
        return ids.tolist(), t, cert.exact_reads_performed

    return f


def open_lowrank(name: str, idx: VerifiedIndex, scale: int) -> LowRankProto:
    out = CACHE / "passsplit" / name
    exact = out / "exact_i16.bin"
    b_path = out / f"lowrank_B_S{scale}.npy"
    if not b_path.exists():
        rows = np.memmap(exact, dtype="<i2", mode="r").reshape(-1, idx.padded_dim)
        rng = np.random.default_rng(0)
        sample = rows[np.sort(rng.choice(len(rows), min(len(rows), 20000), replace=False))]
        vt = np.linalg.svd(sample.astype(np.float64), full_matrices=False)[2]
        np.save(b_path, np.round(vt[:16] * scale).astype(np.int32))
    t0 = time.perf_counter()
    proto = LowRankProto(str(exact), idx.dim, idx.padded_dim, np.load(b_path))
    print(
        f"  lowrank S={scale}: built in {time.perf_counter() - t0:.1f}s  c={proto.c}  i64 bound 2^{proto.bound_log2:.1f}"
        f"  RAM {proto.ram_bytes / 2**20:.0f} MiB ({proto.bytes_per_doc} B/doc vs INT8 {idx.quantized_ram_bytes // len(idx)})"
    )
    return proto


def lowrank_searcher(proto: LowRankProto) -> Searcher:
    def f(q: np.ndarray, parallel: bool) -> tuple[list[int], dict[str, int], int]:
        ids, _, survivors, t = proto.search_timed(q, k=10, parallel=parallel)
        return ids.tolist(), t, survivors

    return f


def run(search: Searcher, Q: np.ndarray, parallel: bool, ids_out: list[list[int]] | None = None) -> dict[str, float]:
    rows = []
    reads = []
    for q in Q:
        ids, t, r = search(q, parallel)
        rows.append([t[p] for p in PASSES])
        reads.append(r)
        if ids_out is not None:
            ids_out.append(ids)
    a = np.asarray(rows, dtype=np.float64) / 1e3  # us
    res = {p[:-3]: float(a[:, i].mean()) for i, p in enumerate(PASSES)}
    res["p50_total"] = float(np.median(a[:, -1]))
    res["p99_total"] = float(np.percentile(a[:, -1], 99))
    res["reads"] = float(np.mean(reads))
    return res


def report(name: str, mode: str, threads: str, r: dict[str, float], engine: str = "int8") -> None:
    tot = r["total"]
    print(
        f"  {engine:<7} {mode:<4} {threads:<3} total {tot:8.0f} us (p50 {r['p50_total']:7.0f}, p99 {r['p99_total']:7.0f})"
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
    ap.add_argument("--threads", type=int, default=5, help="threads for the parallel pass")
    ap.add_argument("--lowrank", action="store_true", help="also time the step 9 prototype")
    ap.add_argument("--scale", type=int, default=128, help="prototype basis scale S")
    args = ap.parse_args()
    for name in args.names:
        idx, Q = open_index(name)
        Q = Q[: args.queries]
        print(f"{name}: n={len(idx)} d={idx.dim} queries={len(Q)}  RAM {idx.quantized_ram_bytes / 2**20:.0f} MiB"
              f"  exact {idx.exact_store_bytes / 2**20:.0f} MiB (mmap)")
        engines = [("int8", int8_searcher(idx))]
        if args.lowrank:
            engines.append(("lowrank", lowrank_searcher(open_lowrank(name, idx, args.scale))))
        for parallel, threads in ((False, "1T"), (True, f"{args.threads}T")):
            got: dict[str, list[list[int]]] = {}
            for engine, search in engines:
                got[engine] = []
                if args.cold:
                    subprocess.run(["sudo", "purge"], check=True)
                else:
                    run(search, Q[:20], parallel)  # warm the mmap and the caches
                mode = "cold" if args.cold else "warm"
                report(name, mode, threads, run(search, Q, parallel, got[engine]), engine)
            if args.lowrank:
                bad = sum(a != b for a, b in zip(got["int8"], got["lowrank"]))
                print(f"  top-10 ids identical on {len(Q) - bad}/{len(Q)} queries", flush=True)


if __name__ == "__main__":
    main()
