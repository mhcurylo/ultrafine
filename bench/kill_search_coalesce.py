"""Kill test for D-146: concurrent unfiltered `VerifiedStore.search` calls sharing `search_batch` scans.

`Coalescer` is a leader/follower wrapper with the Rig drain's policy (`crates/rig-ultrafine/src/coalesce.rs`):
a caller that finds the store idle scans at once; callers that arrive during a scan queue, and the next
scan takes up to 8 of them with the same `k`, without waiting for more. It starts no thread: when its scan
ends, a leader answers its group and wakes the first queued caller to lead the next one.

Policies, each under 1, 2, 4, 8 and 16 closed-loop Python threads on one mmap store:
  default    `search(q)`: every caller's scan splits over the shared Rayon pool
  threads=1  `search(q, threads=1)`: every caller scans on its own thread
  coalesce   `Coalescer.search(q)`
A cell warms for `WARM_S` under its own load, then runs for `--window` seconds. Latencies are of the calls
that start in the window; every caller keeps the load up until the last of those has returned, or for
`DRAIN_S` after the window: a call starved for longer counts at least `DRAIN_S`. QPS counts the calls that end in the window. Rounds rotate the policy order. Every
answer's ids are compared with a lone `search`. `batch` rows time `search_batch` of Q from one caller.

Linux pins the process to `--cores` CPUs. macOS has no affinity: `threads=1` with more callers than P cores
also runs on E cores, which the pool of the other two policies never uses (see the `cores` column).

  PYTHONPATH=target/kt-py bench/.venv/bin/python bench/kill_search_coalesce.py build arxiv768_100k
  PYTHONPATH=target/kt-py bench/.venv/bin/python bench/kill_search_coalesce.py run arxiv768_100k --cores 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import threading
import time
from collections import Counter, deque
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

OUT = CACHE / "kill_search_coalesce"
K = 10
MAX_BATCH = 8
WARM_S = 0.4
DRAIN_S = 30.0
CALLERS = (1, 2, 4, 8, 16)
POLICIES = ("default", "threads=1", "coalesce")


class _Pending:
    __slots__ = ("query", "k", "gate", "result", "error", "done")

    def __init__(self, query: np.ndarray, k: int) -> None:
        self.query, self.k = query, k
        self.gate = threading.Lock()  # held while queued; released when answered or made leader
        self.gate.acquire()
        self.result: Any = None
        self.error: BaseException | None = None
        self.done = False


class Coalescer:
    """Unfiltered single-query searches over `store`, up to `max_batch` per scan, one scan at a time."""

    def __init__(self, store: VerifiedStore, max_batch: int = MAX_BATCH) -> None:
        self.store, self.max_batch = store, max_batch
        self.lock = threading.Lock()
        self.active = False  # a leader exists; while False, `pending` is empty
        self.pending: deque[_Pending] = deque()
        self.sizes: Counter[int] = Counter()

    def search(self, query: np.ndarray, k: int = K) -> Any:
        me = _Pending(query, k)
        with self.lock:
            lead = not self.active
            if lead:
                self.active = True
            else:
                self.pending.append(me)
        if lead:
            group = [me]
        else:
            me.gate.acquire()
            if not me.done:  # woken as the next leader, still at the front of the queue
                with self.lock:
                    group = self._pop_group()
        if not me.done:
            try:
                self._run(group)
            finally:
                self._finish(group, me)
        if me.error is not None:
            raise me.error
        return me.result

    def _pop_group(self) -> list[_Pending]:
        k = self.pending[0].k
        group: list[_Pending] = []
        rest: deque[_Pending] = deque()
        for p in self.pending:
            (group if p.k == k and len(group) < self.max_batch else rest).append(p)
        self.pending = rest
        return group

    def _run(self, group: list[_Pending]) -> None:
        self.sizes[len(group)] += 1
        if len(group) > 1:
            try:
                res = self.store.search_batch(np.stack([p.query for p in group]), k=group[0].k)
            except Exception:  # one bad query fails the batch: answer each alone below
                pass
            else:
                for p, r in zip(group, res, strict=True):
                    p.result, p.done = r, True
                return
        for p in group:
            try:
                p.result = self.store.search(p.query, k=p.k)
            except Exception as e:
                p.error = e
            p.done = True

    def _finish(self, group: list[_Pending], me: _Pending) -> None:
        """Answer the group, then wake the next leader or go idle."""
        for p in group:
            if not p.done:  # the leader was interrupted
                p.error, p.done = RuntimeError("the leading search was interrupted"), True
            if p is not me:
                p.gate.release()
        with self.lock:
            nxt = self.pending[0] if self.pending else None
            if nxt is None:
                self.active = False
        if nxt is not None:
            nxt.gate.release()


def ids(res: Any) -> list[int]:
    return [int(h["id"]) for h in res[0]]


def cell(search: Callable[[np.ndarray], Any], Q: list[np.ndarray], want: list[list[int]], callers: int,
         window: float) -> dict[str, Any]:
    """One closed-loop cell. A call's latency runs from the caller's previous result."""
    go = threading.Barrier(callers + 1)
    t = [0.0, 0.0]  # window start, window end
    past = [False] * callers  # caller i has returned after the window: its calls from the window are done
    calls: list[list[tuple[float, float]]] = [[] for _ in range(callers)]
    bad = [0] * callers
    errors: list[BaseException] = []

    def work(i: int) -> None:
        mine, j = calls[i], i * len(Q) // callers
        try:
            go.wait()
            prev = time.perf_counter()
            while not (all(past) or errors or prev > t[1] + DRAIN_S):
                res = search(Q[j])
                now = time.perf_counter()
                mine.append((prev, now))
                bad[i] += ids(res) != want[j]
                past[i] = now >= t[1]
                prev, j = now, (j + 1) % len(Q)
        except BaseException as e:  # re-raised on the main thread
            errors.append(e)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(callers)]
    for th in ts:
        th.start()
    t[0] = time.perf_counter() + WARM_S
    t[1] = t[0] + window
    go.wait()
    time.sleep(max(0.0, t[0] - time.perf_counter()))
    c0, w0 = time.process_time(), time.perf_counter()
    time.sleep(max(0.0, t[1] - time.perf_counter()))
    cores = (time.process_time() - c0) / (time.perf_counter() - w0)
    for th in ts:
        th.join()
    if errors:
        raise errors[0]
    if sum(bad):
        raise SystemExit(f"{sum(bad)} answers differ from a lone search")
    every = [x for c in calls for x in c]
    lat = [(b - a) * 1e3 for a, b in every if t[0] <= a < t[1]]
    return {"lat": lat, "qps": sum(t[0] <= b < t[1] for _, b in every) / window, "cores": cores}


def store_dir(name: str) -> Path:
    return OUT / f"store_{name}"


def build(name: str) -> None:
    ds = data.npz(name)
    st = VerifiedStore(name=name, dim=ds.dim, metric="cosine")
    for s in range(0, ds.n, 25_000):
        e = min(ds.n, s + 25_000)
        st.upsert(ds.D[s:e], ids=range(s, e))
    st.save(str(store_dir(name)))
    st.close()
    np.save(OUT / f"queries_{name}.npy", ds.Q)


def run(name: str, callers: tuple[int, ...], rounds: int, window: float, rest: float, tag: str) -> None:
    st = VerifiedStore.load(str(store_dir(name)), mmap=True, durability="manual")
    M = np.load(OUT / f"queries_{name}.npy")
    M = np.ascontiguousarray(M[:200], dtype=np.float32)
    Q = list(M)
    want = [ids(st.search(q, k=K)) for q in Q]  # also warms the mmap and the pool
    so = Path(ultrafine_vec.__file__).parent / "_native.abi3.so"
    meta = {"dataset": name, "n": len(st), "cpu": cpu_model(), "cores": CORES_DESC, "window_s": window, "rounds": rounds, "rest_s": rest,
            "engine": str(so), "engine_sha256": hashlib.sha256(so.read_bytes()).hexdigest(), "k": K}
    print(json.dumps(meta), flush=True)
    out = OUT / f"{tag}_{name}.json"
    rows: list[dict[str, Any]] = []
    for r in range(rounds):
        for b in (1, 2, 4, 8):
            lat, end, j = [], time.perf_counter() + window / 4, 0
            while time.perf_counter() < end or not lat:
                Qb = np.take(M, range(j, j + b), axis=0, mode="wrap")
                a = time.perf_counter()
                st.search_batch(Qb, k=K)
                lat.append((time.perf_counter() - a) * 1e3)
                j = (j + b) % len(M)
            rows.append({"round": r, "policy": f"batch{b}", "callers": 1, "lat": lat, "qps": b * 1e3 / statistics.mean(lat)})
        for ci, c in enumerate(callers):
            shift = (r + ci) % len(POLICIES)
            for p in POLICIES[shift:] + POLICIES[:shift]:
                co = Coalescer(st)
                fn: Callable[[np.ndarray], Any] = {
                    "default": lambda q: st.search(q, k=K),
                    "threads=1": lambda q: st.search(q, k=K, threads=1),
                    "coalesce": co.search,
                }[p]
                time.sleep(rest)
                res = cell(fn, Q, want, c, window)
                rows.append({"round": r, "policy": p, "callers": c, "sizes": dict(co.sizes), **res})
        out.write_text(json.dumps({"meta": {**meta, "rounds": r + 1}, "rows": rows}))
        print(f"round {r + 1}/{rounds}", file=sys.stderr, flush=True)
    st.close()
    report(out)


def report(path: Path) -> None:
    """Pooled p50 / p99 over all rounds, median QPS, and the min..max over rounds of each."""
    d = json.loads(path.read_text())
    print(f"\n{d['meta']['dataset']}, {d['meta']['cpu']}, {d['meta']['cores']}, {d['meta']['rounds']} rounds x {d['meta']['window_s']} s")
    print(f"{'callers':>7} {'policy':<10} {'p50 ms':>8} {'(rounds)':>17} {'p99 ms':>8} {'(rounds)':>17} {'QPS':>7} {'(rounds)':>13} "
          f"{'cores':>5} {'calls':>6}  queries/scan")
    keys = sorted({(r["callers"], r["policy"]) for r in d["rows"]}, key=lambda x: (not x[1].startswith("batch"), x[0], x[1]))
    for c, p in keys:
        rs = [r for r in d["rows"] if (r["callers"], r["policy"]) == (c, p)]
        pool = [x for r in rs for x in r["lat"]]
        p50s, p99s = ([float(np.percentile(r["lat"], q)) for r in rs] for q in (50, 99))
        qps = [r["qps"] for r in rs]
        sizes: Counter[int] = Counter()
        for r in rs:
            sizes.update({int(s): n for s, n in r.get("sizes", {}).items()})
        scans = sum(sizes.values())
        mix = f"{sum(s * n for s, n in sizes.items()) / scans:.2f}  " + " ".join(
            f"{s}:{n / scans:.0%}" for s, n in sorted(sizes.items()) if n / scans >= 0.005) if scans else ""
        cores = f"{statistics.median(r['cores'] for r in rs):5.2f}" if "cores" in rs[0] else "     "
        print(f"{c:>7} {p:<10} {np.percentile(pool, 50):8.2f} {min(p50s):8.2f}-{max(p50s):<8.2f} {np.percentile(pool, 99):8.2f} "
              f"{min(p99s):8.2f}-{max(p99s):<8.2f} {statistics.median(qps):7.0f} {min(qps):6.0f}-{max(qps):<6.0f} {cores} {len(pool):>6}  {mix}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "run", "report"))
    ap.add_argument("name")
    ap.add_argument("--callers", default=",".join(map(str, CALLERS)))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--window", type=float, default=1.5)
    ap.add_argument("--rest", type=float, default=0.0, help="idle seconds before each cell (a fanless machine throttles)")
    ap.add_argument("--tag", default="m5")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        build(a.name)
    elif a.cmd == "run":
        run(a.name, tuple(int(c) for c in a.callers.split(",")), a.rounds, a.window, a.rest, a.tag)
    else:
        report(OUT / f"{a.tag}_{a.name}.json")


if __name__ == "__main__":
    main()
