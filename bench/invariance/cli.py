"""Entry point behind `bench/test_invariance.py`: writes the fixture, runs every (engine, regime)
in its own `run_one` interpreter, grades the pairs and prints the Markdown table.

Pairs (`clean` is a build in id order at 1 thread, searched Q = 1):

- P0: `clean` vs a second `clean` in another process.
- P1t: one snapshot built at 1 thread, loaded and searched at 1 vs 4 threads.
- P1q: first `BATCH_Q` queries, Q = 1 calls vs one native batch call, at 1 thread.
- P2: builds in two seeded permutations of the ingest order.
- P3pre / P3post: `clean` vs delete + re-insert of `CHURN_FRAC` of the ids, before / after
  native compaction.
- P4: `clean` vs two disjoint half shards merged by (score desc, id asc).

Exit status 1 when an ultrafine cell is not 1.0 / 1.0 or its state hashes differ.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from . import grade, report, splits
from .run_one import BATCH_Q, CHURN_FRAC, MODULES

BENCH = Path(__file__).resolve().parent.parent
ALIASES = {"scifact": "scifact__BAAI__bge-small-en-v1.5"}
PERM_SEEDS = (1, 2)
CHURN_SEED, SHARD_SEED = 3, 4
THREADS = (1, 4)
PACKAGES = {"uf": "ultrafine-vec", "faiss": "faiss-cpu", "qdrant": "qdrant-edge-py", "pdx": "pdxearch"}
LABELS = {"uf": "ultrafine", "faiss": "FAISS Flat FP32", "qdrant": "Qdrant Edge HNSW", "pdx": "PDX IVF-F32 nprobe=ALL"}
PDX_THREADS = "pdxearch IndexPDXIVF.search() has no thread parameter; n_threads is build-only"

# (job, regime, cores, seed)
Job = tuple[str, str, int, int]


def jobs(engine: str) -> list[Job]:
    out: list[Job] = [("clean_a", "clean", 1, 0), ("clean_b", "clean", 1, 0)]
    if engine != "pdx":
        out += [("snap", "snap", 1, 0), *((f"load_{t}", "load", t, 0) for t in THREADS), ("batch", "batch", 1, 0)]
    else:
        out.append(("clean_t4", "clean", THREADS[1], 0))
    out += [(f"perm_{s}", "perm", 1, s) for s in PERM_SEEDS]
    return [*out, ("churn", "churn", 1, CHURN_SEED), ("shard", "shard", 1, SHARD_SEED)]


def run(engine: str, job: Job, fixture: Path, root: Path, k: int) -> dict[str, Any]:
    name, regime, n, seed = job
    work, out = root / engine / name, root / engine / f"{name}.json"
    work.mkdir(parents=True)
    argv = [sys.executable, "-m", "invariance.run_one", "--engine", engine, "--regime", regime, "--cores", str(n),
            "--fixture", str(fixture), "-k", str(k), "--seed", str(seed), "--snap", str(root / engine / "snapshot"),
            "--workdir", str(work), "--out", str(out)]
    env = {key: v for key, v in os.environ.items() if key != "ULTRAFINE_CORE_BUDGET"}
    print(f"[invariance] {engine} {name} ({regime}, {n}T)", file=sys.stderr, flush=True)
    subprocess.run(argv, cwd=BENCH, env=env, check=True)
    if regime == "snap":
        return {}
    r: dict[str, Any] = json.loads(out.read_text())
    return r


def _side(r: dict[str, Any], side: str) -> tuple[list[list[int]] | None, str | None, str | None]:
    """(ids, state hash, N/A reason) of one side."""
    if side in r["na"]:
        return None, None, str(r["na"][side])
    return r["sides"][side]["ids"], r["hash"].get(side), None


def cell(engine: str, p: str, a: tuple[dict[str, Any], str], b: tuple[dict[str, Any], str], k: int) -> grade.Cell:
    ia, ha, na_a = _side(*a)
    ib, hb, na_b = _side(*b)
    if na_a or na_b or ia is None or ib is None:
        return grade.not_applicable(LABELS[engine], p, na_a or na_b or "missing side")
    eq = None if ha is None or hb is None else ha == hb
    return grade.grade(LABELS[engine], p, ia, ib, k, eq)


def cells(engine: str, R: dict[str, dict[str, Any]], k: int) -> list[grade.Cell]:
    c = R["clean_a"], "hits"
    out = [cell(engine, "P0", c, (R["clean_b"], "hits"), k)]
    if engine == "pdx":
        out += [grade.not_applicable(LABELS[engine], p, PDX_THREADS if p == "P1t" else
                                     "pdxearch IndexPDXIVF.search() takes one 1-D query; no native batch call")
                for p in ("P1t", "P1q")]
    else:
        out += [cell(engine, "P1t", (R["load_1"], "hits"), (R["load_4"], "hits"), k),
                cell(engine, "P1q", (R["batch"], "single"), (R["batch"], "batch"), k)]
    s1, s2 = PERM_SEEDS
    out += [cell(engine, "P2", (R[f"perm_{s1}"], "hits"), (R[f"perm_{s2}"], "hits"), k),
            cell(engine, "P3pre", c, (R["churn"], "pre"), k),
            cell(engine, "P3post", c, (R["churn"], "post"), k),
            cell(engine, "P4", c, (R["shard"], "merged"), k)]
    return out


def load_fixture(dataset: str, limit: int | None, fixture: Path) -> tuple[int, int]:
    """Writes unit-norm f32 `D.npy` (first `limit` docs) and `Q.npy` (every query, distinct)."""
    z = np.load(BENCH / "cache" / f"{ALIASES.get(dataset, dataset)}.npz", allow_pickle=False)
    D = np.asarray(z["D_fp32"][:limit], dtype=np.float32)
    Q = np.asarray(z["Q_fp32"], dtype=np.float32)
    Q = splits.distinct_queries(Q, len(Q))
    fixture.mkdir(parents=True)
    for name, X in (("D", D), ("Q", Q)):
        np.save(fixture / f"{name}.npy", np.ascontiguousarray(X / np.linalg.norm(X, axis=1, keepdims=True), dtype=np.float32))
    return len(D), len(Q)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="scifact", help="bench/cache/<name>.npz, or an alias: scifact")
    p.add_argument("--limit", type=int, default=None, help="first N documents (default: all)")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--engines", nargs="+", choices=list(MODULES), default=list(MODULES))
    p.add_argument("--out", type=Path, default=None, help="write <out>.json and <out>.md")
    p.add_argument("--sides", action="store_true",
                   help="with --out, also write <out>.sides.json: every run's per-query ids and scores")
    a = p.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="invariance-") as tmp:
        root = Path(tmp)
        n_docs, n_q = load_fixture(a.dataset, a.limit, root / "fixture")
        R = {e: {j[0]: run(e, j, root / "fixture", root, a.k) for j in jobs(e)} for e in a.engines}
    all_cells = [c for e in a.engines for c in cells(e, R[e], a.k)]
    footer = [f"{LABELS[e]} P4: {R[e]['shard']['ties']} of {n_q} queries have equal k-th and (k+1)-th "
              f"merged scores (ultrafine: raw_score)" for e in a.engines]
    if "pdx" in a.engines:
        t = cell("pdx", "build", (R["pdx"]["clean_a"], "hits"), (R["pdx"]["clean_t4"], "hits"), a.k)
        footer.append(f"{LABELS['pdx']}: build at n_threads={THREADS[1]} vs n_threads=1 (both seed 42): "
                      f"{t.set_k:.4f} / {t.ord_k:.4f}")
    meta = {"dataset": a.dataset, "n_docs": n_docs, "n_distinct_queries": n_q, "k": a.k, "P1q_queries": BATCH_Q,
            "churn_frac": CHURN_FRAC, "platform": f"{platform.system()}-{platform.machine()}",
            "versions": "; ".join(f"{PACKAGES[e]} {version(PACKAGES[e])}" for e in a.engines)}
    md = report.to_markdown(meta, all_cells, footer)
    print(md)
    if a.out is not None:
        a.out.with_suffix(".json").write_text(report.to_json({**meta, "footer": footer}, all_cells))
        a.out.with_suffix(".md").write_text(md)
        if a.sides:
            a.out.with_suffix(".sides.json").write_text(json.dumps(R))
    bad = [c for c in all_cells if c.engine == LABELS["uf"] and c.na is None
           and (c.set_k != 1.0 or c.ord_k != 1.0 or c.state_hash_eq is False)]
    for c in bad:
        print(f"ultrafine {c.perturbation}: {c.set_k} / {c.ord_k} / hash_eq={c.state_hash_eq}", file=sys.stderr)
    return 1 if bad else 0
