#!/usr/bin/env python3
"""Kill test of D-159: the `i32` ZMM epilogue in the `Q=1` AVX-512 VNNI scan, against its parent commit.

Builds `rust/examples/q1_epilogue_ab.rs` at `--base` and at `--new` in temporary worktrees, runs the two
binaries in alternation and prints the median p50 of each cell. `x` is base / new: above 1 the prototype
is faster. `ctl_*` cells do not run the changed kernel. Only an AVX-512 VNNI CPU runs it at all.

    python bench/fetch_datasets_v2.py --only arxiv768_1m sift
    python bench/fetch_highdim.py
    python bench/kill_q1_epilogue.py --threads 4 --datasets arxiv100k dbpedia100k arxiv1m sift1m

`--aligned` builds both with functions aligned to 64 bytes, which removes code placement effects.
The commits default to the branch tip and its parent.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "bench" / "cache"
# name: (file, dim, metric)
DATASETS = {
    "arxiv100k": ("arxiv768_100k.npz", 768, "cos"),
    "dbpedia100k": ("dbpedia1536_100k.npz", 1536, "cos"),
    "arxiv1m": ("arxiv768_1m.npz", 768, "cos"),
    "sift1m": ("sift-128-euclidean.hdf5", 128, "l2"),
}


def dump(name: str, tmp: Path) -> tuple[Path, Path]:
    path = CACHE / DATASETS[name][0]
    if path.suffix == ".hdf5":
        import h5py

        with h5py.File(path) as f:
            docs, queries = f["train"][:], f["test"][:1000]
    else:
        z = np.load(path)
        docs, queries = z["D_fp32"], z["Q_fp32"]
    d, q = tmp / f"{name}.f32", tmp / f"{name}.q"
    docs.astype("<f4").tofile(d)
    queries.astype("<f4").tofile(q)
    return d, q


def build(label: str, commit: str, tmp: Path, aligned: bool) -> Path:
    tree = tmp / f"tree_{label}"
    subprocess.run(["git", "worktree", "add", "-q", "--detach", tree, commit], cwd=ROOT, check=True)
    try:
        env = dict(os.environ)
        if aligned:
            env["RUSTFLAGS"] = "-C llvm-args=-align-all-functions=6"
        subprocess.run(
            ["cargo", "build", "--release", "-q", "-p", "ultrafine-vec", "--features", "__internals"]
            + ["--example", "q1_epilogue_ab", "--target-dir", tmp / f"target_{label}"],
            cwd=tree, env=env, check=True,
        )
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", tree], cwd=ROOT, check=True)
    return tmp / f"target_{label}" / "release" / "examples" / "q1_epilogue_ab"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="HEAD~1")
    ap.add_argument("--new", default="HEAD")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=["arxiv100k"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--aligned", action="store_true")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="q1_epilogue_"))
    try:
        bins = {b: build(b, c, tmp, args.aligned) for b, c in (("base", args.base), ("new", args.new))}
        print(f"{'cell':<30}{'base us':>10}{'new us':>10}{'x':>7}  x per round")
        for ds in args.datasets:
            docs, queries = dump(ds, tmp)
            p50: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            hashes: dict[str, set[str]] = defaultdict(set)
            for r in range(args.rounds):
                for b in ("base", "new") if r % 2 == 0 else ("new", "base"):
                    cmd = [bins[b], docs, queries, str(DATASETS[ds][1]), DATASETS[ds][2], b, str(args.threads)]
                    for line in subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.splitlines():
                        if line.startswith("RESULT"):
                            _, _, cell, p, *_, h = line.split()
                            p50[cell][b].append(float(p.removeprefix("p50=")))
                            hashes[cell].add(h)
            for cell, v in p50.items():
                o, n = statistics.median(v["base"]), statistics.median(v["new"])
                rounds = " ".join(f"{a / b:.2f}" for a, b in zip(v["base"], v["new"]))
                differs = "" if len(hashes[cell]) == 1 else "  RESULTS DIFFER"
                print(f"{ds + ' ' + cell:<30}{o:>10.1f}{n:>10.1f}{o / n:>7.3f}  {rounds}{differs}")
            docs.unlink()
            queries.unlink()
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
