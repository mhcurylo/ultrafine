#!/usr/bin/env python3
"""Run one benchmark suite: `bench/.venv/bin/python bench/run.py <suite> [--cores 1,4] [...]`.

Suites: pareto, batch, filtered, systems, gate, tenants (`run.py <suite> -h` lists each one's options).

`--cores` takes a list; each budget runs as a fresh, pinned subprocess (process-wide thread pools
are sized once per process), writing under `<results>/t<N>/` when there are several. Engine
selection: `--self-only` runs ultrafine rows only; `--baseline SUBSTR` adds the competitor rows
whose label contains SUBSTR (a single-baseline canary, e.g. `--baseline "FAISS IndexFlat"`).
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))

from harness import cores  # noqa: E402  (standard library only at import)

SUITES = ("pareto", "batch", "filtered", "systems", "gate", "tenants")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)  # else a suite's `--only` parses as `--only-ultrafine`
    ap.add_argument("suite", choices=SUITES)
    ap.add_argument("--cores", default=None, help="comma-separated budgets (default 4)")
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--self-only", "--only-ultrafine", dest="self_only", action="store_true")
    sel.add_argument("--baseline", default=None, metavar="SUBSTR")
    ap.add_argument("--callers", default="1", metavar="N|cores",
                    help="also time Q=1 from N Python threads sharing each engine, the nt_concurrent track "
                         "(`cores`: the core budget); batch, filtered, systems (filter cliff), tenants")
    a, rest = ap.parse_known_args()
    budgets = [int(c) for c in (a.cores or "4").split(",")]
    if len(budgets) > 1:
        base = os.environ.get("BENCH_OUT_DIR") or str(BENCH / "cache")
        rc = 0
        for n in budgets:
            os.environ["BENCH_OUT_DIR"] = f"{base}/t{n}"
            r = cores.isolate([sys.argv[0], *_strip_cores(sys.argv[1:])], [n])
            rc = rc or r
        return rc
    n = budgets[0]
    desc = cores.budget(n)  # before the suite import: numpy and engine pools size at import
    mod = importlib.import_module(f"suites.{a.suite}")
    sp = argparse.ArgumentParser(prog=f"run.py {a.suite}", allow_abbrev=False)
    mod.add_args(sp)
    args = sp.parse_args(rest)
    args.self_only, args.baseline = a.self_only, a.baseline
    args.callers = n if a.callers == "cores" else int(a.callers)
    return int(mod.main(args, n, desc) or 0)


def _strip_cores(argv: list[str]) -> list[str]:
    """`argv` without `--cores V` / `--cores=V` (`isolate` appends its own)."""
    out: list[str] = []
    skip = False
    for x in argv:
        if skip:
            skip = False
        elif x == "--cores":
            skip = True
        elif not x.startswith("--cores="):
            out.append(x)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
