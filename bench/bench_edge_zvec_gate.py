"""Fairness gate for the Qdrant Edge and zvec wrappers in `_competitors` (arxiv768_100k, k=10).

One subprocess per configuration, so process-wide pools (`zvec.init`, Edge's search pool) never
carry over: `--cores 1` (zvec query_threads 1), `--cores 4` (query_threads 4) and `--cores 4`
(query_threads 1, zvec only). Each child times, on the 100 distinct queries:
  - Q=1: one call per query, unfiltered and with the 1% filter `g == 0` (g = row % 100);
  - Q=256 (the queries tiled, unfiltered): Edge `query_batch` vs a `cores`-thread pool over `query`,
    zvec serial loop vs a `cores`-thread pool, request objects built before the timer;
  - cores used per phase: process CPU time (all threads) over wall time, phases >= 0.5 s.
ExSet@10 (tie-safe) and Rec@10 are against the f64 top-k (`topk_f64`) of the distinct queries.
The parent prints the 7 checks with PASS/FAIL. Edge shards are cached per segment count
(`edge_shard` default: `cores` segments); zvec collections reuse the `bench_batch_competitors` ones.

Usage (repo root): bench/.venv/bin/python bench/bench_edge_zvec_gate.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

NAME = "arxiv768_100k"
K = 10
MOD = 100
CHILDREN = [(1, 1, "edge,zvec"), (4, 4, "edge,zvec"), (4, 1, "zvec")]
TAG = "GATE_JSON "


def child() -> None:
    import resource
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _cores import cores_from_argv

    cores, desc = cores_from_argv()
    zqt = int(sys.argv[sys.argv.index("--zqt") + 1])
    engines = sys.argv[sys.argv.index("--engines") + 1].split(",")
    import numpy as np

    import _competitors as comp

    z = np.load(Path(__file__).resolve().parent / "cache" / f"{NAME}.npz")
    D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
    Qd = np.ascontiguousarray(z["Q_fp32"], dtype=np.float32)
    Q256 = np.ascontiguousarray(np.resize(Qd, (256, D.shape[1])), dtype=np.float32)
    n = len(D)
    g = np.arange(n) % MOD
    allowed = np.flatnonzero(g == 0).astype(np.int64)
    gt = {"none": comp.topk_f64(D, Qd, K), "1%": comp.topk_f64(D, Qd, K, rows=allowed)}
    allow = {"none": None, "1%": allowed}
    out: dict = {"cores": cores, "zqt": zqt, "desc": desc, "rows": []}

    def cpu() -> float:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return ru.ru_utime + ru.ru_stime

    def timed(fn, items, min_s: float = 0.5):
        """Calls `fn` on `items` in order, repeated until `min_s`; (per-call ms, cores, first-pass outputs)."""
        first = [fn(x) for x in items]  # warm pass, also the graded outputs
        lats: list[float] = []
        w0, c0 = time.perf_counter(), cpu()
        while True:
            for x in items:
                t = time.perf_counter()
                fn(x)
                lats.append((time.perf_counter() - t) * 1e3)
            if time.perf_counter() - w0 >= min_s and len(lats) >= 3:
                break
        wall = time.perf_counter() - w0
        return lats, (cpu() - c0) / wall, first

    def row(engine, cfg, flt, shape, method, lats, cores_used, nq_per_call, preds=None, **extra):
        r = {
            "engine": engine, "cfg": cfg, "filter": flt, "shape": shape, "method": method,
            "p50_ms": float(np.percentile(lats, 50)), "p99_ms": float(np.percentile(lats, 99)),
            "mean_ms": float(np.mean(lats)), "qps": nq_per_call * 1e3 / float(np.mean(lats)),
            "cores_used": cores_used, **extra,
        }
        if preds is not None:
            r["exset"] = comp.exset_tie_safe(D, Qd, preds, gt[flt], allow[flt])
            r["recall"] = comp.recall_at_k(preds, gt[flt])
        out["rows"].append(r)
        acc = f" ExSet {r['exset']:.3f} Rec {r['recall']:.3f}" if preds is not None else ""
        print(f"  [{cores}T zqt={zqt}] {engine:5} {cfg:6} {flt:4} {shape:5} {method:22} p50 {r['p50_ms']:9.3f} ms"
              f" mean {r['mean_ms']:9.3f} ms {r['qps']:8.0f} QPS {cores_used:5.2f} cores{acc}", file=sys.stderr, flush=True)

    if "edge" in engines:
        import qdrant_edge as qe

        scratch = Path(os.environ.get("TMPDIR", "/tmp")) / "uf_gate_edge"
        edge, _ = comp.edge_shard(scratch, D.shape[1], "cosine", cores, D, payloads=[{"g": int(x)} for x in g],
                                  indexes={"g": "integer"}, cache_key=f"gate_{NAME}_g", build_threads=cores)
        out["edge_segments"] = comp.last_edge_segments()
        flts = {"none": None, "1%": qe.Filter(must=[qe.FieldCondition(key="g", match=qe.MatchValue(value=0))])}
        for cfg, params in (("exact", comp.edge_params(exact=True)), ("hnsw", comp.edge_params())):
            for flt, ef in flts.items():
                reqs = [comp.edge_request(q, K, params, ef) for q in Qd]
                lats, cu, preds = timed(lambda r: comp.edge_run(edge, r), reqs)
                row("edge", cfg, flt, "Q=1", "query", lats, cu, 1, preds)
            t0 = time.perf_counter()
            breq = comp.edge_batch_request(Q256, K, params)
            build_ms = (time.perf_counter() - t0) * 1e3
            lats, cu, _ = timed(lambda b: comp.edge_query_batch(edge, b), [breq])
            row("edge", cfg, "none", "Q=256", "query_batch", lats, cu, 256, request_build_ms=build_ms)
            reqs256 = list(breq.queries)
            with ThreadPoolExecutor(cores) as pool:
                lats, cu, _ = timed(lambda rs: list(pool.map(lambda r: comp.edge_run(edge, r), rs)), [reqs256])
            row("edge", cfg, "none", "Q=256", f"pool({cores}) query", lats, cu, 256, request_build_ms=build_ms)
        edge.close()

    if "zvec" in engines:
        comp.zvec_init(cores, query_threads=zqt)
        zflts = {"none": None, "1%": "g = 0"}
        cols = {kind: comp.zvec_cached(f"bq_{NAME}_gc", kind, "cosine", D, cores, {"g": g, "c": np.arange(n) * MOD // n})[0]
                for kind in ("flat", "hnsw_int8")}
        for kind, zp in (("flat", None), ("hnsw_int8", comp.zvec_hnsw_params(128, refine=3.0))):
            col = cols[kind]
            cfg = "exact" if kind == "flat" else "hnsw"
            zqs = [comp.zvec_query(q, zp) for q in Qd]
            for zq in zqs:  # warm: fresh read-only mmap collection
                comp.zvec_run(col, zq, K)
            if kind == "flat":
                d_default = col.query(zqs[0], topk=K)[0]
                d_empty = col.query(zqs[0], topk=K, output_fields=[])[0]
                out["zvec_fields_default"] = dict(d_default.fields or {})
                out["zvec_fields_empty"] = dict(d_empty.fields or {})
                out["zvec_option"] = str(col.option)
                lats, cu, _ = timed(lambda zq: [int(d.id) for d in col.query(zq, topk=K)], zqs)
                row("zvec", cfg, "none", "Q=1", "query default fields", lats, cu, 1)
            for flt, zf in zflts.items():
                lats, cu, preds = timed(lambda zq, zf=zf: comp.zvec_run(col, zq, K, zf), zqs)
                row("zvec", cfg, flt, "Q=1", "query of=[]", lats, cu, 1, preds)
            zq256 = [comp.zvec_query(q, zp) for q in Q256]
            lats, cu, _ = timed(lambda b: [comp.zvec_run(col, zq, K) for zq in b], [zq256])
            row("zvec", cfg, "none", "Q=256", "serial loop", lats, cu, 256)
            with ThreadPoolExecutor(cores) as pool:
                lats, cu, _ = timed(lambda b: comp.zvec_search_many(col, b, K, None, pool), [zq256])
            row("zvec", cfg, "none", "Q=256", f"pool({cores})", lats, cu, 256)
        for c in cols.values():
            c.close()
    print(TAG + json.dumps(out), flush=True)


def parent() -> None:
    here = os.path.abspath(__file__)
    py = sys.executable
    res = []
    for cores, zqt, engines in CHILDREN:
        print(f"== child --cores {cores} zvec query_threads {zqt} ({engines})", flush=True)
        p = subprocess.run([py, here, "--child", "--cores", str(cores), "--zqt", str(zqt), "--engines", engines],
                           capture_output=True, text=True)
        sys.stdout.write(p.stderr)
        if p.returncode != 0:
            raise SystemExit(f"child failed rc={p.returncode}")
        res.append(json.loads(next(ln for ln in p.stdout.splitlines() if ln.startswith(TAG))[len(TAG):]))
    a, b, c = res  # 1T, 4T zqt4, 4T zqt1

    def get(r, engine, cfg, flt, shape, method_prefix):
        return next(x for x in r["rows"] if x["engine"] == engine and x["cfg"] == cfg and x["filter"] == flt
                    and x["shape"] == shape and x["method"].startswith(method_prefix))

    verdicts = []

    def check(n, name, ok, detail):
        verdicts.append((n, name, "PASS" if ok else "FAIL", detail))

    # 1. Cores. Selected Q=256 method = the faster per engine/config.
    def best256(r, engine, cfg):
        cands = [x for x in r["rows"] if x["engine"] == engine and x["cfg"] == cfg and x["shape"] == "Q=256"]
        return min(cands, key=lambda x: x["mean_ms"])

    a_max = max(x["cores_used"] for x in a["rows"])
    b_max = max(x["cores_used"] for x in b["rows"] + c["rows"])
    sel = {(e, cf): best256(b, e, cf) for e in ("edge", "zvec") for cf in ("exact", "hnsw")}
    low = {k: v["cores_used"] for k, v in sel.items() if v["cores_used"] <= 2.5}
    q1_4t = {f"{x['engine']} {x['cfg']} {x['filter']}": round(x["cores_used"], 2) for x in b["rows"] if x["shape"] == "Q=1"}
    check(1, "Core utilisation", a_max <= 1.05 and b_max <= 4.2 and not low,
          f"1T max {a_max:.2f}; 4T max {b_max:.2f}; 4T Q=256 selected: "
          + ", ".join(f"{e} {cf} {v['method']} {v['cores_used']:.2f}" for (e, cf), v in sel.items())
          + f"; 4T Q=1: {q1_4t}")

    e1, e4 = get(a, "edge", "exact", "none", "Q=1", "query"), get(b, "edge", "exact", "none", "Q=1", "query")
    h1, h4 = get(a, "edge", "hnsw", "none", "Q=1", "query"), get(b, "edge", "hnsw", "none", "Q=1", "query")
    sp = e1["mean_ms"] / e4["mean_ms"]
    check(2, "Qdrant Edge 4T scaling", sp >= 2.0,
          f"exact Q=1 mean 1T {e1['mean_ms']:.3f} ms ({a['edge_segments']} seg) vs 4T {e4['mean_ms']:.3f} ms "
          f"({b['edge_segments']} seg) = {sp:.2f}x, 4T cores {e4['cores_used']:.2f}; HNSW {h1['mean_ms']:.3f} -> {h4['mean_ms']:.3f} ms")

    parts, ok3 = [], True
    for cf in ("exact", "hnsw"):
        qb, pl = get(b, "edge", cf, "none", "Q=256", "query_batch"), get(b, "edge", cf, "none", "Q=256", "pool")
        share = qb["request_build_ms"] / qb["mean_ms"]
        ok3 &= share < 0.05
        parts.append(f"{cf}: query_batch {qb['mean_ms']:.1f} ms vs {pl['method']} {pl['mean_ms']:.1f} ms -> "
                     f"{'query_batch' if qb['mean_ms'] <= pl['mean_ms'] else 'pool'}; request build {qb['request_build_ms']:.2f} ms = {share:.1%}")
    check(3, "Qdrant Edge batch method", ok3, "; ".join(parts))

    zd, ze = get(b, "zvec", "exact", "none", "Q=1", "query default"), get(b, "zvec", "exact", "none", "Q=1", "query of=[]")
    ok4 = bool(b["zvec_fields_default"]) and not b["zvec_fields_empty"] and "read_only" in b["zvec_option"].lower()
    check(4, "Zvec output_fields & read-only", ok4,
          f"default fields {b['zvec_fields_default']} vs output_fields=[] {b['zvec_fields_empty']}; option {b['zvec_option']}; "
          f"Flat Q=1 mean {zd['mean_ms']:.3f} (default) vs {ze['mean_ms']:.3f} ms (of=[])")

    parts, ok5 = [], True
    for cf in ("exact", "hnsw"):
        q4, q1 = get(b, "zvec", cf, "none", "Q=256", "pool"), get(c, "zvec", cf, "none", "Q=256", "pool")
        one = get(a, "zvec", cf, "none", "Q=256", "pool")
        best = q4 if q4["qps"] >= q1["qps"] else q1
        scale = best["qps"] / one["qps"]
        ok5 &= scale >= 2.5
        parts.append(f"{cf}: pool(4) qt=4 {q4['qps']:.0f} QPS vs qt=1 {q1['qps']:.0f} QPS -> qt={b['zqt'] if best is q4 else c['zqt']}; "
                     f"1T {one['qps']:.0f} QPS; scale {scale:.2f}x")
    check(5, "Zvec batch thread split", ok5, "; ".join(parts))

    parts, ok6 = [], True
    for e in ("edge", "zvec"):
        for cf in ("exact", "hnsw"):
            un, fl = get(b, e, cf, "none", "Q=1", "query"), get(b, e, cf, "1%", "Q=1", "query" if e == "edge" else "query of")
            if e == "zvec":
                un = get(b, e, cf, "none", "Q=1", "query of")
            ratio = fl["mean_ms"] / un["mean_ms"]
            ok6 &= ratio <= 0.5
            parts.append(f"{e} {cf} 4T: {un['mean_ms']:.3f} -> {fl['mean_ms']:.3f} ms ({ratio:.2f}x)")
    check(6, "Filter index active", ok6, "; ".join(parts))

    parts, ok7 = [], True
    for r in (a, b):
        for e, m in (("edge", "query"), ("zvec", "query of")):
            for flt in ("none", "1%"):
                x = get(r, e, "exact", flt, "Q=1", m)
                ok7 &= x["exset"] >= 0.998
                parts.append(f"{e} exact {r['cores']}T {flt}: ExSet {x['exset']:.3f} Rec {x['recall']:.3f}")
    check(7, "Exactness (f64 oracle)", ok7, "; ".join(parts))

    print("\n| # | Check | Result | Measured |\n|---|---|---|---|")
    for n_, name, v, d in verdicts:
        print(f"| {n_} | {name} | {v} | {d} |")


if __name__ == "__main__":
    if "--child" in sys.argv:
        sys.argv.remove("--child")
        child()
    else:
        parent()
