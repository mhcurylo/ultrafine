"""Kill test for D-161: `VerifiedStore.search` sharing scans by default, against the default without it.

Policies, all from one build and one mmap store:
  default    `search(q, threads=<cores>)`: the whole pool and never a shared scan, which is what a search
             without `threads` does when no scans are shared
  shared     `search(q)`
  threads=1  `search(q, threads=1)`; closed loop only

Parts (`--parts`):
  closed  1 to 16 callers back to back.
  rate    unfiltered requests at 50, 80 and 95% of the default's capacity.
  mixed   half filtered and half unfiltered requests: at load L, L/2 of the default's filtered capacity and
          L/2 of its unfiltered capacity. Filters: 1% and 10% of the records scattered, and a 10% block.
Capacity is the default's best closed-loop QPS over one caller per core and 16 callers, measured first.

`rate` and `mixed` are open loops: Poisson arrivals from a fixed seed, so both policies serve the same
requests at the same times. 16 threads per kind of request serve them, and a latency runs from the time the
request was due. Rounds alternate the policy order. Every answer (hits, score bits, certificate) is compared
with a lone `threads=1` search after its cell.

  P=bench/.venv/bin/python
  $P bench/kill_shared_scans.py build arxiv768_100k
  $P bench/kill_shared_scans.py run arxiv768_100k --cores 4
`NAME@N` takes the first N rows of a dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import statistics
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness.cores import cores_from_argv  # noqa: E402

CORES, CORES_DESC = cores_from_argv()  # before the engine import: sizes the Rayon pool

import numpy as np  # noqa: E402
import ultrafine_vec  # noqa: E402
from ultrafine_vec import VerifiedStore  # noqa: E402

from harness import data  # noqa: E402
from harness.provenance import CACHE, cpu_model  # noqa: E402

OUT = CACHE / "kill_shared_scans"
K = 10
NQ = 100  # a multiple of every filter's number of values
WARM_S = 0.4
DRAIN_S = 30.0  # callers stop this long after the window even if a starved call has not returned
CALLERS = (1, 2, 4, 8, 16)
SERVERS = 16
LOADS = (0.5, 0.8, 0.95)
FILTERS = {"1% scattered": ("c", 100), "10% scattered": ("d", 10), "10% block": ("b", 10)}
Search = Callable[[int], Any]  # request number -> SearchResult


def answer(res: Any) -> tuple[Any, ...]:
    """Ids, score bits and certificate."""
    c = res.certificate
    cert = tuple(getattr(c, n) for n in dir(c) if not n.startswith("_") and not callable(getattr(c, n)))
    return tuple((h["id"], h["score"].hex(), h["raw_score"].hex()) for h in res.hits), cert


class Bench:
    def __init__(self, name: str) -> None:
        self.st = VerifiedStore.load(str(store_dir(name)), mmap=True, durability="manual")
        self.Q = list(np.ascontiguousarray(np.load(OUT / f"queries_{name}.npy")[:NQ], dtype=np.float32))
        self.want: dict[tuple[str | None, int], tuple[Any, ...]] = {}

    def filter_of(self, kind: str, i: int) -> dict[str, Any]:
        key, values = FILTERS[kind]
        return {"op": "eq", "key": key, "value": i % values}

    def search(self, policy: str, kind: str | None = None) -> Search:
        threads = {"default": CORES, "shared": None, "threads=1": 1}[policy]
        st, Q = self.st, self.Q
        if kind is None:
            return lambda i: st.search(Q[i % NQ], k=K, threads=threads)
        return lambda i: st.search(Q[i % NQ], k=K, threads=threads, filter=self.filter_of(kind, i))

    def check(self, kind: str | None, got: list[tuple[int, Any]]) -> None:
        lone = self.search("threads=1", kind)
        for i, res in got:
            key = (kind, i % NQ)
            if key not in self.want:
                self.want[key] = answer(lone(i))
            if answer(res) != self.want[key]:
                raise SystemExit(f"FAIL: request {i} ({kind}) differs from a lone search")

    def closed(self, policy: str, callers: int, window: float, kind: str | None = None) -> dict[str, Any]:
        """Callers back to back; latencies of the calls that start in the window."""
        search = self.search(policy, kind)
        go = threading.Barrier(callers + 1)
        t = [0.0, 0.0]
        past = [False] * callers  # every caller keeps the load up until all have passed the window
        calls: list[list[tuple[float, float]]] = [[] for _ in range(callers)]
        got: list[list[tuple[int, Any]]] = [[] for _ in range(callers)]
        errors: list[BaseException] = []

        def work(c: int) -> None:
            try:
                i = c * NQ // callers
                go.wait()
                prev = time.perf_counter()
                while not (all(past) or errors or prev > t[1] + DRAIN_S):
                    res = search(i)
                    now = time.perf_counter()
                    calls[c].append((prev, now))
                    got[c].append((i, res))
                    past[c] = now >= t[1]
                    prev, i = now, i + 1
            except BaseException as e:  # re-raised on the main thread
                errors.append(e)

        before = self.st._shared_scans()
        ts = [threading.Thread(target=work, args=(c,)) for c in range(callers)]
        for th in ts:
            th.start()
        t[0] = time.perf_counter() + WARM_S
        t[1] = t[0] + window
        go.wait()
        for th in ts:
            th.join()
        if errors:
            raise errors[0]
        self.check(kind, [x for g in got for x in g])
        every = [x for c in calls for x in c]
        return {"lat": [(b - a) * 1e3 for a, b in every if t[0] <= a < t[1]],
                "qps": sum(t[0] <= b < t[1] for _, b in every) / window, **self.scans(before)}

    def scans(self, before: tuple[int, int]) -> dict[str, int]:
        s, q = self.st._shared_scans()
        return {"scans": s - before[0], "scanned": q - before[1]}

    def open(self, policy: str, rates: dict[str | None, float], window: float, seed: int) -> dict[str, Any]:
        """Serves each kind's requests at its rate for `window` seconds; latencies from the due times."""
        lat: dict[str | None, list[float]] = {}
        got: dict[str | None, list[tuple[int, Any]]] = {}
        errors: list[BaseException] = []
        ts = []
        go = threading.Barrier(SERVERS * len(rates) + 1)
        start = [0.0]
        for kind, rate in rates.items():
            rng = np.random.default_rng([seed, 0 if kind is None else 1])
            due = np.cumsum(rng.exponential(1 / rate, max(1, round(rate * window)))).tolist()
            search, number = self.search(policy, kind), itertools.count()
            mine, answers = lat.setdefault(kind, []), got.setdefault(kind, [])

            def serve(due: list[float] = due, search: Search = search, number: Any = number,
                      mine: list[float] = mine, answers: list[tuple[int, Any]] = answers) -> None:
                try:
                    go.wait()
                    while not errors and (i := next(number)) < len(due):
                        at = start[0] + due[i]
                        if (wait := at - time.perf_counter()) > 0:
                            time.sleep(wait)
                        res = search(i)
                        mine.append((time.perf_counter() - at) * 1e3)
                        answers.append((i, res))
                except BaseException as e:  # re-raised on the main thread
                    errors.append(e)

            ts += [threading.Thread(target=serve) for _ in range(SERVERS)]
        before = self.st._shared_scans()
        for th in ts:
            th.start()
        start[0] = time.perf_counter() + 0.05
        go.wait()
        for th in ts:
            th.join()
        if errors:
            raise errors[0]
        for kind, answers in got.items():
            self.check(kind, answers)
        return {"lat": lat[None], "filtered": [x for k, v in lat.items() if k is not None for x in v],
                **self.scans(before)}

    def capacity(self, kind: str | None, window: float) -> float:
        return max(statistics.median(self.closed("default", c, window, kind)["qps"] for _ in range(3))
                   for c in sorted({CORES, 16}))


def store_dir(name: str) -> Path:
    return OUT / f"store_{name}"


def build(name: str) -> None:
    base, _, limit = name.partition("@")
    ds = data.npz(base)
    n = min(ds.n, int(limit)) if limit else ds.n
    st = VerifiedStore(name=base, dim=ds.dim, metric="cosine")
    for s in range(0, n, 25_000):
        ids = range(s, min(n, s + 25_000))
        st.upsert(ds.D[s:ids.stop], ids=ids, payloads=[{"c": i % 100, "d": i % 10, "b": i * 10 // n} for i in ids])
    for key, _ in FILTERS.values():
        st.create_payload_index(key, "integer")
    st.save(str(store_dir(name)))
    st.close()
    np.save(OUT / f"queries_{name}.npy", ds.Q[:NQ])


def run(name: str, a: argparse.Namespace) -> None:
    b = Bench(name)
    parts = a.parts.split(",")
    for i in range(NQ):  # also warms the mmap and the pool
        b.check(None, [(i, b.search("default")(i)), (i, b.search("shared")(i))])
    so = Path(ultrafine_vec.__file__).parent / "_native.abi3.so"
    meta: dict[str, Any] = {
        "dataset": name, "n": len(b.st), "cpu": cpu_model(), "cores": CORES_DESC, "k": K, "rounds": a.rounds,
        "window_s": a.window, "open_s": a.open_s, "engine_sha256": hashlib.sha256(so.read_bytes()).hexdigest()}
    if {"rate", "mixed"} & set(parts):
        meta["capacity"] = {str(k): b.capacity(k, a.window) for k in [None, *(FILTERS if "mixed" in parts else ())]}
    print(json.dumps(meta), flush=True)
    out, rows = OUT / f"{a.tag}_{name}.json", []

    def add(r: int, part: str, cell: str, policy: str, res: dict[str, Any]) -> None:
        rows.append({"round": r, "part": part, "cell": cell, "policy": policy, **res})

    for r in range(a.rounds):
        pair = ("default", "shared") if r % 2 == 0 else ("shared", "default")
        if "closed" in parts:
            for ci, c in enumerate(CALLERS):
                three = ("default", "threads=1", "shared")
                shift = (r + ci) % 3
                for p in three[shift:] + three[:shift]:
                    add(r, "closed", f"{c} callers", p, b.closed(p, c, a.window))
        cells: list[tuple[str, str, dict[str | None, float]]] = []
        cap = meta.get("capacity", {})
        if "rate" in parts:
            cells += [("rate", f"{x:.0%}", {None: x * cap["None"]}) for x in LOADS]
        if "mixed" in parts:
            cells += [("mixed", f"{f}, {x:.0%}", {None: x * cap["None"] / 2, f: x * cap[f] / 2})
                      for f in FILTERS for x in LOADS]
        for ci, (part, cell, rates) in enumerate(cells):
            for p in pair if ci % 2 == 0 else pair[::-1]:
                add(r, part, cell, p, b.open(p, rates, a.open_s, seed=1000 * r + ci))
        out.write_text(json.dumps({"meta": {**meta, "rounds": r + 1}, "rows": rows}))
        print(f"round {r + 1}/{a.rounds}", file=sys.stderr, flush=True)
    b.st.close()
    report(out)


def report(path: Path) -> None:
    """Latencies pooled over the rounds; `x` columns are shared / default, with the per-round range."""
    d = json.loads(path.read_text())
    m = d["meta"]
    print(f"\n{m['dataset']}, {m['cpu']}, {m['cores']}, {m['rounds']} rounds")
    if "capacity" in m:
        print("default's capacity, QPS: " + ", ".join(f"{'unfiltered' if k == 'None' else k} {v:.0f}" for k, v in m["capacity"].items()))
    failed = []
    groups = dict.fromkeys((r["part"], r["cell"]) for r in d["rows"])
    for lat, title in (("lat", "unfiltered"), ("filtered", "filtered")):
        print(f"\n{title:<28} {'p50 ms: default':>16} {'shared':>8} {'x':>5} {'(rounds)':>11}  {'p99 ms: default':>16} {'shared':>8} {'x':>5} "
              f"{'(rounds)':>11}  {'calls':>6} {'q/scan':>6}  bound")
        for part, cell in groups:
            by = {p: [r for r in d["rows"] if (r["part"], r["cell"], r["policy"]) == (part, cell, p)] for p in ("default", "shared", "threads=1")}
            if not by["shared"][0].get(lat):
                continue
            one = cell == "1 callers"
            limits = {"closed": (1.05, 1.05) if one else (1.30, 1.00), "rate": (1.10, 1.10),
                      "mixed": (1.10, 1.10) if lat == "filtered" else (None, None)}[part]
            line = f"{part + ' ' + cell:<28}"
            bad = []
            for q, limit in zip((50, 99), limits, strict=True):
                x, y = (float(np.percentile([v for r in by[p] for v in r[lat]], q)) for p in ("default", "shared"))
                per = [float(np.percentile(s[lat], q) / np.percentile(t[lat], q)) for s, t in zip(by["shared"], by["default"], strict=True)]
                line += f" {x:16.2f} {y:8.2f} {y / x:5.2f} {min(per):5.2f}-{max(per):<5.2f} "
                if limit is not None and y / x > limit:
                    bad.append(f"p{q}>{limit}")
            scans = sum(r["scans"] for r in by["shared"])
            line += f" {sum(len(r[lat]) for r in by['shared']):6} {sum(r['scanned'] for r in by['shared']) / max(1, scans):6.2f}"
            if part == "closed":
                qps = {p: statistics.median(r["qps"] for r in by[p]) for p in by}
                line += "  QPS " + " / ".join(f"{qps[p]:.0f}" for p in by) + f" = {qps['shared'] / qps['threads=1']:.2f}x threads=1"
                if qps["shared"] < 0.9 * qps["threads=1"]:
                    bad.append("QPS<0.9")
            print(line + ("  FAIL " + " ".join(bad) if bad else "  -" if limits[0] is None else "  ok"))
            failed += [f"{part} {cell} {x}" for x in bad]
    print("\nKILL: " + "; ".join(failed) if failed else "\nKEEP: every bound holds here")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "run", "report"))
    ap.add_argument("name")
    ap.add_argument("--parts", default="closed,rate,mixed")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--window", type=float, default=1.5, help="seconds per closed-loop cell")
    ap.add_argument("--open-s", type=float, default=4.0, help="seconds of arrivals per open-loop cell")
    ap.add_argument("--tag", default="m5")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        build(a.name)
    elif a.cmd == "run":
        run(a.name, a)
    else:
        report(OUT / f"{a.tag}_{a.name}.json")


if __name__ == "__main__":
    main()
