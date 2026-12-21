"""One (engine, regime) run in a fresh, core-pinned interpreter; writes a JSON result.

    python -m invariance.run_one --engine uf --regime perm --cores 1 --fixture DIR -k 10 \\
        --seed 1 --out OUT.json [--snap DIR]

`--fixture` holds `D.npy` / `Q.npy` (unit-norm f32, written once by the CLI). Regimes:

- `clean`: build in id order, search Q = 1.
- `snap`: build in id order, save to `--snap`; no hits.
- `load`: load `--snap`, search Q = 1.
- `batch`: build in id order, search the first `BATCH_Q` queries as Q = 1 calls (`single`) and
  as one native batch call (`batch`).
- `perm`: build in `splits.permutation(n, seed)` order, search Q = 1.
- `churn`: build in id order, delete `splits.churn_subset(n, CHURN_FRAC, seed)`, re-insert it
  (`pre`), then native compaction (`post`).
- `shard`: build `A` and `B` of `splits.shard_split(n, seed)` separately, search each for `k`,
  merge by (score desc, id asc) (`merged`). `ties`: queries whose f32-cast k-th and (k+1)-th
  merged scores are equal while their f64 values differ.

The result maps side name to ids and scores, plus `hash` (per side, `None` when the engine has
no state hash) and `na` (side name to reason).
"""

from __future__ import annotations

import argparse
import sys

from harness import cores  # standard library only: pin before numpy or an engine loads

BATCH_Q = 256
CHURN_FRAC = 0.15
MODULES = {"uf": "uf", "faiss": "faiss_", "qdrant": "qdrant_", "pdx": "pdx_"}
REGIMES = ("clean", "snap", "load", "batch", "perm", "churn", "shard")


def _args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=MODULES, required=True)
    p.add_argument("--regime", choices=REGIMES, required=True)
    p.add_argument("--cores", type=int, required=True)
    p.add_argument("--fixture", required=True)
    p.add_argument("-k", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--snap")
    p.add_argument("--workdir", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    a = _args(argv)
    cores.pin_cores(a.cores)

    import importlib
    import json
    from pathlib import Path
    from typing import Any

    import numpy as np

    from . import engines, grade, splits

    mod: Any = importlib.import_module(f"invariance.engines.{MODULES[a.engine]}")
    fx, work = Path(a.fixture), Path(a.workdir)
    D: engines.F32 = np.load(fx / "D.npy")
    Q: engines.F32 = np.load(fx / "Q.npy")
    n, k = len(D), a.k
    ids_all = np.arange(n, dtype=np.int64)
    sides: dict[str, engines.Hits] = {}
    hashes: dict[str, str | None] = {}
    na: dict[str, str] = {}
    out: dict[str, Any] = {}

    def fresh() -> engines.Wrapper:
        w: engines.Wrapper = mod.make(a.cores, work)
        return w

    def take(name: str, w: engines.Wrapper, Qs: engines.F32, batch: bool = False, hash_: bool = True) -> None:
        try:
            sides[name] = w.search(Qs, k, batch)
        except engines.NotApplicable as e:
            na[name] = str(e)
            return
        if hash_:
            hashes[name] = w.state_hash()

    def built(order: engines.I64) -> engines.Wrapper:
        w = fresh()
        w.build(np.ascontiguousarray(D[order]), order)
        return w

    if a.regime == "clean":
        take("hits", built(ids_all), Q)
    elif a.regime == "snap":
        built(ids_all).save(Path(a.snap))
    elif a.regime == "load":
        w = fresh()
        w.load(Path(a.snap))
        take("hits", w, Q)
    elif a.regime == "batch":
        w, Qb = built(ids_all), splits.distinct_queries(Q, BATCH_Q)
        take("single", w, Qb)
        take("batch", w, Qb, batch=True)
    elif a.regime == "perm":
        take("hits", built(splits.permutation(n, a.seed)), Q)
    elif a.regime == "churn":
        w = built(ids_all)
        sub = splits.churn_subset(n, CHURN_FRAC, a.seed)
        w.delete(sub)
        w.add(np.ascontiguousarray(D[sub]), sub)
        take("pre", w, Q)
        try:
            w.compact()
        except engines.NotApplicable as e:
            na["post"] = str(e)
        else:
            take("post", w, Q)
    elif a.regime == "shard":
        parts = [w.search(Q, k, False) for w in (built(s) for s in splits.shard_split(n, a.seed))]
        for h in parts:
            _check_monotone(h, k)
        merged, ties = [], 0
        for j in range(len(Q)):
            shards = [list(zip(h.ids[j], h.scores[j], strict=True)) for h in parts]
            merged.append(grade.merge_topk(shards, k))
            s = sorted((sc for sh in shards for _, sc in sh), reverse=True)
            ties += int(np.float32(s[k - 1]) == np.float32(s[k]) and s[k - 1] != s[k])
        sides["merged"] = engines.Hits(merged, [])
        out["ties"] = ties

    for h in sides.values():
        if h.scores:
            _check_monotone(h, k)
    out |= {"sides": {s: {"ids": h.ids, "scores": h.scores} for s, h in sides.items()}, "hash": hashes, "na": na}
    Path(a.out).write_text(json.dumps(out))
    return 0


def _check_monotone(h: object, k: int) -> None:
    from . import engines

    assert isinstance(h, engines.Hits)
    for row_ids, row in zip(h.ids, h.scores, strict=True):
        if len(row_ids) != k:
            raise AssertionError(f"{len(row_ids)} hits != k={k}")
        if any(b > a for a, b in zip(row, row[1:], strict=False)):
            raise AssertionError(f"scores increase along a row: {row}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
