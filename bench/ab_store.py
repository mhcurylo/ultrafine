"""Store-level A/B between two builds (16d perf check): `VerifiedStore.search` throughput on the
same corpus and queries, base and head processes interleaved round by round, medians reported.
Hits (ids) must be identical between the builds for every query (`Cut`, the default).

Each build is a Python interpreter whose venv has that build of `ultrafine_vec` installed.
Every child calls `harness.cores.pin_cores(--cores)` first (P cores on macOS, CPU affinity on Linux).

Scenarios (k = 10 unless named): `1T` (`threads=1`), `NT` (`threads=None`), `k100`,
`dedup` (doc_id = i // 4), `filter10` (payload `eq` on 10% of docs). Head only: `ties` on a
duplicate-heavy corpus, `Cut` vs `with_ties=True` (q/s and mean hits), the payload-read cost.

Usage (repo root):
  python bench/ab_store.py --base .venv-base/bin/python --head .venv-test/bin/python \
      --data arxiv768_100k --cores 4 --rounds 5
  python bench/ab_store.py ... --data synthetic   # 100k x 768 seeded clusters (CI)
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness.cores import start_monitor  # noqa: E402

BENCH = Path(__file__).resolve().parent

CHILD = r"""
import json, sys, time, hashlib
sys.path.insert(0, {bench!r})
from harness.cores import pin_cores
desc = pin_cores({cores})
import numpy as np
import ultrafine_vec as uf

def corpus(data):
    if data == "synthetic":
        rng = np.random.default_rng(7)
        C = rng.standard_normal((256, 768)).astype(np.float32)
        lab = rng.integers(0, 256, {n})
        D = C[lab] + 0.35 * rng.standard_normal(({n}, 768)).astype(np.float32)
        Q = C[rng.integers(0, 256, 200)] + 0.35 * rng.standard_normal((200, 768)).astype(np.float32)
        return D, Q
    z = np.load({cache!r} + "/" + data + ".npz")
    return np.ascontiguousarray(z["D_fp32"][:{n}], np.float32), np.ascontiguousarray(z["Q_fp32"][:200], np.float32)

D, Q = corpus({data!r})
n = len(D)
s = uf.VerifiedStore.in_memory(dim=D.shape[1])
# Decimal text of one width is an id in every release, with one tie order as text or as a number.
for i in range(0, n, 20000):
    j = min(n, i + 20000)
    s.upsert(D[i:j], ids=[str(10_000_000 + x) for x in range(i, j)],
             payloads=[{{"g": x % 10}} for x in range(i, j)],
             doc_ids=[f"d{{x // 4}}" for x in range(i, j)])
flt = json.dumps({{"op": "eq", "key": "g", "value": 0}})
SC = {{
    "1T": dict(k=10, threads=1),
    "NT": dict(k=10, threads=None),
    "k100": dict(k=100, threads=None),
    "dedup": dict(k=10, threads=None, dedup_by_doc_id=True),
    "filter10": dict(k=10, threads=None, filter=flt),
}}
out = {{"desc": desc, "qps": {{}}, "digest": {{}}}}
for name, kw in SC.items():
    h = hashlib.blake2b(digest_size=8)
    for q in Q[:20]:
        s.search(q, **kw)  # warm
    best = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        for q in Q:
            hits, _ = s.search(q, **kw)
        best = max(best, len(Q) / (time.perf_counter() - t0))
    for q in Q:
        h.update("|".join(str(x["id"]) for x in s.search(q, **kw)[0]).encode())
    out["qps"][name] = best
    out["digest"][name] = h.hexdigest()

if {ties}:
    # Duplicate-heavy: 2k distinct vectors, each stored 8 times (exact-key ties of 8).
    rng = np.random.default_rng(3)
    base = D[rng.choice(n, 2000, replace=False)]
    T = np.repeat(base, 8, axis=0)
    t = uf.VerifiedStore.in_memory(dim=D.shape[1])
    t.upsert(T, ids=[str(10_000_000 + x) for x in range(len(T))], payloads=[{{"x": x}} for x in range(len(T))])
    for name, kw in {{"cut": {{}}, "with_ties": {{"with_ties": True}}}}.items():
        best, hits_n = 0.0, 0
        for _ in range(3):
            t0 = time.perf_counter(); hits_n = 0
            for q in Q:
                hits, _ = t.search(q, k=10, threads=None, **kw); hits_n += len(hits)
            best = max(best, len(Q) / (time.perf_counter() - t0))
        out["qps"]["ties_" + name] = best
        out["hits_" + name] = hits_n / len(Q)
print("RESULT " + json.dumps(out))
"""


def run(py: str, a: argparse.Namespace, ties: bool) -> dict:
    code = CHILD.format(
        bench=str(BENCH), cores=a.cores, n=a.n, data=a.data, cache=str(BENCH / "cache"), ties=ties
    )
    p = subprocess.run([py, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"{py} failed:\n{p.stderr[-2000:]}")
    line = next(x for x in p.stdout.splitlines() if x.startswith("RESULT "))
    return json.loads(line[len("RESULT ") :])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="python of the base build")
    ap.add_argument("--head", required=True, help="python of the head build")
    ap.add_argument("--data", default="synthetic")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--summary", default=None, help="append a markdown table here")
    a = ap.parse_args()
    start_monitor(a.cores)  # budget report for the whole A/B tree

    res: dict[str, list[dict]] = {"base": [], "head": []}
    for r in range(a.rounds):
        order = ("base", "head") if r % 2 == 0 else ("head", "base")
        for who in order:
            res[who].append(run(getattr(a, who), a, ties=(who == "head")))
        print(f"round {r + 1}/{a.rounds} done", file=sys.stderr, flush=True)

    b0, h0 = res["base"][0], res["head"][0]
    for name, d in b0["digest"].items():
        if h0["digest"][name] != d:
            raise SystemExit(f"hits differ between builds in scenario {name}")

    def med(who: str, name: str) -> float:
        return statistics.median(x["qps"][name] for x in res[who])

    lines = [
        f"### Store A/B: {a.data} n={a.n}, {h0['desc']}, {a.rounds} interleaved rounds (median q/s)",
        "",
        "| scenario | base | head | head / base |",
        "|---|---:|---:|---:|",
    ]
    for name in b0["qps"]:
        b, h = med("base", name), med("head", name)
        lines.append(f"| {name} | {b:.0f} | {h:.0f} | {h / b:.3f}× |")
    lines += [
        "",
        "Hits identical between builds in every scenario.",
        "",
        f"Head, duplicate-heavy store (2k vectors × 8): Cut {med('head', 'ties_cut'):.0f} q/s, "
        f"{h0['hits_cut']:.1f} hits; with_ties {med('head', 'ties_with_ties'):.0f} q/s, "
        f"{h0['hits_with_ties']:.1f} hits "
        f"({med('head', 'ties_with_ties') / med('head', 'ties_cut'):.3f}×).",
    ]
    text = "\n".join(lines)
    print(text)
    if a.summary:
        with open(a.summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
