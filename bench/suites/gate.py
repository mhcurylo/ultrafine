"""Fast local fairness gate: runs the real suites on arXiv 100k (and the 100k x 384d cold-start
corpus) through `run.py` into a scratch `BENCH_OUT_DIR` (bench/cache results stay untouched),
then checks the JSON they wrote. Checks:

  1. budgets: `--cores 1,4` ran as two pinned subprocesses (t1/, t4/ with matching provenance);
     every row's measured `cores_used` <= budget + 10%; ultrafine Q=256 at 4T uses >= 2 cores
  2. grading: 256 timed, 100 distinct graded against the named f64 oracle; ultrafine rows meet the
     INT16 contract; exact competitors (FAISS Flat, Edge exact) ExSet >= 0.998
  3. requests outside the timer: Edge / zvec Q=256 `prep_share` < 5%; Edge Q=256 through
     `query_batch`, zvec through a `cores`-thread pool; Edge exact Q=1 at 4T uses >= 2 cores
     (the 1T -> 4T speedup is reported, not gated: it is Edge's own segment parallelism)
  4. filter indexes: Edge exact 1% filtered Q=1 mean <= 0.5x unfiltered at 1T (a scan that
     post-filters cannot be faster); HNSW ratios are reported, not gated
  5. pgvector (filter cliff, 1 core): unfiltered plan is the HNSW index scan (seq scan for exact),
     prewarmed
  6. FAISS SQ8 / BLAS: BLAS and thread env in provenance; SQ8 Q=1 row at 1T only, skipped from
     nt_q1 with a recorded reason
  7. Qdrant settled before timing: status, optimizer ok, HNSW covers all but one sub-threshold
     appendable segment (`min_indexed`); segment count recorded (filtered suite)
  8. Qdrant applies the filter: exact rows ExSet = 1.0 at 10% / 25%. HNSW+INT8 ExSet is reported,
     not gated: identical multithreaded builds of this collection score 0.89-1.00 at 25%
  9. fresh-process open: >= 3 subprocesses, labelled warm cache, faiss_mmap maps lazily
 10. churn: >= 3 s per policy on public fsync policies, compaction reader p99 recorded; Mem0 churn
 11. LangChain 10k / 50k: first query after build timed with RSS; Qdrant local / fetch_k labels
 12. report.py takes the latest run and the runs sharing its commit and version (or the latest run
     of `--commit`); with `--all`, refuses mixed or dirty runs and renders them with --allow-mixed
     under a banner
 13. tracks (`harness/capabilities.py`), batch run: every row in a track; peak cores <= budget x
     1.05 (+ one CPU-time tick per window; servers excluded as in 1), fewer cores than the
     budget allowed; unfiltered Q > 1 prep_share
     < 5% (filtered shares reported: a cheap filtered search makes request building, timed
     outside `run`, a large share); zvec skipped from nt_q1, and Edge from nt_concurrent, with a
     reason; unfiltered rows of N one-thread callers keep `callers_floor(N)` cores busy
 14. report.py splits tables by track, prints Active Cores, refuses nt_q1 rows of engines without
     intra-query parallelism and rows whose mean cores exceed the budget cap; a 1.0-core row at 4
     cores renders
 15. L2: SIFT-1M rows of ultrafine graded against the INT16 reference, all equal to it
 16. builds: the widest budget builds every index and the 1-core pass none (`BENCH_INDEX_CACHE` is
     empty at the start); a reopened Qdrant server collection is the one built; 1-core Edge rows
     come from a 1-segment graph built with all cores; each Qdrant row names its payload indexes,
     and batch's are the ones on `g`

`--only 1,3` runs a subset. Exits 1 when any check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from harness.capabilities import budget_cap, callers_floor
from harness.cores import BUDGET_ENV
from harness.provenance import BENCH

Check = tuple[bool, str]
PY = sys.executable


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--out", type=Path, default=None, help="result directory (default: a new temp directory)")
    ap.add_argument("--only", default="", help="comma-separated check numbers")


class Gate:
    def __init__(self, out: Path, cores: int) -> None:
        self.out, self.cores = out, cores
        self._docs: dict[str, Any] = {}

    def run(self, log: str, *args: str, script: str = "run.py") -> tuple[int, float]:
        env = {k: v for k, v in os.environ.items() if k != BUDGET_ENV} | {
            "BENCH_OUT_DIR": str(self.out), "BENCH_INDEX_CACHE": str(self.out / "idx")}
        t0 = time.perf_counter()
        with (self.out / log).open("w") as f:
            rc = subprocess.run([PY, script, *args], cwd=BENCH, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        return rc, time.perf_counter() - t0

    def load(self, name: str) -> Any:
        return json.loads((self.out / name).read_text())

    def once(self, key: str, log: str, *args: str) -> tuple[int, float]:
        """Run a suite once per gate; later checks reuse its JSON."""
        if key not in self._docs:
            self._docs[key] = self.run(log, *args)
        r: tuple[int, float] = self._docs[key]
        return r

    def batch(self) -> list[dict[str, Any]] | None:
        rc, _ = self.once("batch", "batch.log", "batch", "arxiv768_100k", "--cores", f"{self.cores},1",
                          "--queries", "256", "--batches", "1,256", "--callers", "cores")
        if rc:
            return None
        rows: list[dict[str, Any]] = []
        for t in (1, self.cores):
            doc = self.load(f"t{t}/batch_competitors.json")
            rows += [dict(r, budget=t, prov_cores=doc["provenance"]["cores"]) for r in doc["rows"]]
        return rows

    def pareto(self, budget: int) -> Any:
        """The Pareto document of the 1-core or the `cores` budget (both run once)."""
        rc, _ = self.once("pareto", "pareto.log", "pareto", "--skip-1m", "--suites", "arxiv_100k_768d", "--cores",
                          f"{self.cores},1")
        return None if rc else self.load(f"t{budget}/v2_standalone_pareto.json")

    def cliff(self, budget: int) -> list[dict[str, Any]] | None:
        """Filter-cliff rows of the 1-core or the `cores` budget (both run once)."""
        rc, _ = self.once("cliff", "cliff.log", "systems", "--only", "filter-cliff", "--cores", f"{self.cores},1")
        if rc:
            return None
        rows: list[dict[str, Any]] = self.load(f"t{budget}/v2_standalone_systems.json")["filter_selectivity_cliff"]
        return rows


def pick(rows: list[dict[str, Any]], budget: int, engine: str, flt: str = "none", q: int = 1) -> dict[str, Any]:
    return next(r for r in rows if r["budget"] == budget and r["engine"] == engine and r["filter"] == flt and r["q"] == q)


def capped(r: dict[str, Any]) -> bool:
    """Whether the core budget can bind on this row. Not on a server's own row, and not on callers
    rows on macOS: it has no CPU affinity, so callers that each start a thread team spill over."""
    return bool(r["threads"] != "srv" and not (sys.platform == "darwin" and r["track"] == "nt_concurrent"))


def check1(g: Gate) -> Check:
    rows = g.batch()
    if rows is None:
        return False, "batch run failed (batch.log)"
    prov_ok = all(r["prov_cores"] == r["budget"] for r in rows)
    over = [f"{r['engine']} {r['budget']}T Q={r['q']} {r['cores_used']:.2f}" for r in rows
            if capped(r) and r["cores_used"] > r["budget"] * 1.1]
    uf = pick(rows, g.cores, "ultrafine VerifiedStore (mmap)", q=256)
    ok = prov_ok and not over and uf["cores_used"] >= 2.0
    return ok, (f"provenance cores match budget: {prov_ok}; over budget: {over or 'none'}; "
                f"ultrafine {g.cores}T Q=256 uses {uf['cores_used']:.2f} cores")


EXACT = ("FAISS Flat (exact FP32)", "Qdrant Edge exact (FP32)")


def check2(g: Gate) -> Check:
    rows = g.batch()
    if rows is None:
        return False, "batch run failed (batch.log)"
    counts = all(r["distinct_queries"] == 100 and r["timing_queries"] == 256 and "f64" in r["ground_truth_ref"] for r in rows)
    contract = all(r["contract_ok"] for r in rows)
    uf_ref = min(r["exact_set_ref"] for r in rows if r["engine"].startswith("ultrafine"))
    ex = {f"{r['engine']} {r['budget']}T {r['filter']}": r["exact_set_fp32"] for r in rows if r["engine"] in EXACT}
    low = {k: round(v, 3) for k, v in ex.items() if v < 0.998}
    return counts and contract and uf_ref == 1.0 and not low, (
        f"{len(rows)} rows, 100 distinct / 256 timed: {counts}; ultrafine INT16 ExSet min {uf_ref:.3f}; "
        f"exact competitors below 0.998: {low or 'none'}")


def check3(g: Gate) -> Check:
    rows = g.batch()
    if rows is None:
        return False, "batch run failed (batch.log)"
    c = g.cores
    parts, ok = [], True
    for e in ("Qdrant Edge exact (FP32)", "Qdrant Edge HNSW+INT8 3x", "zvec HNSW+INT8 ef128 3x"):
        r = pick(rows, c, e, q=256)
        good = r["prep_share"] < 0.05 and (("query_batch" in r["method"]) if "Edge" in e else ("ThreadPoolExecutor" in r["method"]))
        ok &= good
        parts.append(f"{e} Q=256 prep {r['prep_share']:.1%} via {r['method'].split(';')[0]!r}")
    e1, e4 = pick(rows, 1, "Qdrant Edge exact (FP32)"), pick(rows, c, "Qdrant Edge exact (FP32)")
    ok &= e4["cores_used"] >= 2.0
    return ok, "; ".join(parts) + (f"; Edge exact Q=1 {c}T uses {e4['cores_used']:.2f} cores "
                                   f"({e4['edge_segments']} segments), 1T {e1['mean_ms']:.3f} -> {c}T "
                                   f"{e4['mean_ms']:.3f} ms = {e1['mean_ms'] / e4['mean_ms']:.2f}x")


def check4(g: Gate) -> Check:
    rows = g.batch()
    if rows is None:
        return False, "batch run failed (batch.log)"
    parts, ok = [], True
    for e in EXACT[1:] + ("Qdrant Edge HNSW+INT8 3x", "zvec HNSW+INT8 ef128 3x"):
        un, fl = pick(rows, 1, e), pick(rows, 1, e, "1%")
        ratio = fl["mean_ms"] / un["mean_ms"]
        gated = e in EXACT
        ok &= ratio <= 0.5 or not gated
        parts.append(f"{e}: {un['mean_ms']:.3f} -> {fl['mean_ms']:.3f} ms ({ratio:.2f}x{'' if gated else ', not gated'})")
    return ok, "; ".join(parts)


def check5(g: Gate) -> Check:
    rows = g.cliff(1)
    if rows is None:
        return False, "filter-cliff run failed (cliff.log)"
    pg = {r["engine_family"]: r for r in rows if r["engine"].startswith("pgvector") and r["filter"] == "100.0%"}
    ex, hn = pg["pgvector_exact"], pg["pgvector_hnsw"]
    ok = "Index Scan using" in hn["pg_plan"] and "Seq Scan" in ex["pg_plan"] and "error" not in hn["pg_prewarm"]
    return ok, f"HNSW {hn['pg_plan']!r}, p50 {hn['p50_ms']:.3f} ms; exact {ex['pg_plan']!r}; prewarm {hn['pg_prewarm']}"


def check6(g: Gate) -> Check:
    one, doc = g.pareto(1), g.pareto(g.cores)
    if one is None or doc is None:
        return False, "pareto run failed (pareto.log)"
    prov = doc["provenance"]
    blas, env = prov["blas"], prov["thread_env"]
    sq = [r for r in one["rows"] if r["engine"].startswith("FAISS SQ8")]
    skipped = [s for s in doc["skipped_ineligible"] if s["engine"].startswith("FAISS SQ8") and s["track"] == "nt_q1"]
    ok = (bool(blas.get("faiss")) and bool(blas.get("numpy")) and env.get("OMP_NUM_THREADS") == str(g.cores)
          and len(sq) == 1 and all(r["threads"] == "1T" and r["q1_threads_used"] == 1 for r in sq) and len(skipped) == 1
          and not any(r["engine"].startswith("FAISS SQ8") for r in doc["rows"]))
    return ok, (f"blas numpy={blas.get('numpy')} faiss={blas.get('faiss')}; OMP_NUM_THREADS={env.get('OMP_NUM_THREADS')}; "
                f"{len(sq)} SQ8 1T rows, cores_used " + ", ".join(f"{r['cores_used']:.2f}" for r in sq)
                + f"; {len(skipped)} skipped from nt_q1 at {g.cores}T"
                + (f" ({skipped[0]['reason']})" if skipped else ""))


def filtered(g: Gate) -> Any:
    rc, _ = g.once("filtered", "filtered.log", "filtered", "--baseline", "Qdrant 1.20", "--selectivities", "10,25",
                   "--cores", str(g.cores))
    return None if rc else g.load("filtered_results.json")


def check7(g: Gate) -> Check:
    doc = filtered(g)
    if doc is None:
        return False, "filtered run failed (filtered.log)"
    st = doc["qdrant_state"]
    sq = st["filt_pidx_sq8"]
    ready = all(s["optimizer_status"] == "ok" and s["status"] in ("green", "grey") for s in st.values())
    covered = sq["min_indexed"] > 0 and sq["indexed_vectors_count"] >= sq["min_indexed"]
    return ready and covered, f"{st}"


def check8(g: Gate) -> Check:
    doc = filtered(g)
    if doc is None:
        return False, "filtered run failed (filtered.log)"
    def exset(prefix: str) -> dict[int, float]:
        return {r["selectivity_pct"]: r["exact_set_fp32"] for r in doc["rows"] if r["engine"].startswith(prefix)}

    ex, hn = exset("Qdrant 1.20 exact"), exset("Qdrant 1.20 HNSW")
    ok = set(ex) == {10, 25} and min(ex.values()) == 1.0 and set(hn) == {10, 25}
    return ok, ("exact ExSet " + ", ".join(f"{p}%={v:.2f}" for p, v in sorted(ex.items()))
                + "; HNSW+INT8 ExSet (not gated) " + ", ".join(f"{p}%={v:.2f}" for p, v in sorted(hn.items())))


def check9(g: Gate) -> Check:
    rc, s = g.run("cold.log", "systems", "--only", "cold-start", "--cold-corpora", "100k_384d", "--cores", str(g.cores))
    if rc:
        return False, f"rc={rc} (cold.log)"
    rows = {r["engine"]: r for r in g.load("v2_standalone_systems.json")["cold_start_mmap"]}
    mm, ram = rows["faiss_mmap"], rows["faiss_ram"]
    ok = (all(r["runs"] >= 3 and r["load_ms_min"] <= r["load_ms"] <= r["load_ms_max"] for r in rows.values())
          and all(r["page_cache"] == "warm page cache" for r in rows.values())
          and mm["rss_delta_load_mb"] < 0.25 * ram["rss_delta_load_mb"])
    return ok, (f"faiss_mmap load RSS +{mm['rss_delta_load_mb']:.1f} MB vs faiss_ram +{ram['rss_delta_load_mb']:.1f} MB; "
                f"load {mm['load_ms']:.1f} ms (mean {mm['load_ms_mean']:.1f}) n={mm['runs']}; {len(rows)} engines ({s:.0f}s)")


def check10(g: Gate) -> Check:
    rc1, s1 = g.run("mem0.log", "--only-churn", "--cores", str(g.cores), script="bench_integrations_mem0.py")
    rc2, s2 = g.run("churn.log", "systems", "--only", "churn", "--self-only", "--cores", str(g.cores))
    if rc1 or rc2:
        return False, f"rc={rc1}/{rc2} (mem0.log, churn.log)"
    rows = g.load("v2_integration_mem0.json")["concurrent_churn"]
    window = all(r["wall_s"] >= 3.0 or r["n_ops"] >= 10_000 for r in rows)
    policies = {r["fsync_policy"] for r in rows if "fsync_policy" in r}
    public = policies <= {"every_op", "group_commit", "batched", "none"} and len(policies) == 4
    durab = all(r.get("durability") for r in rows)
    churn = g.load("v2_standalone_systems.json")["churn_compact"]["ultrafine"]
    sustained = all(d["churn_s"] >= 3.0 for d in churn.values())
    p99 = {m: d["compact_reader"].get("p99_ms") for m, d in churn.items()}
    ok = window and public and durab and sustained and all(v is not None for v in p99.values())
    return ok, (f"mem0 window ok {window}, policies {sorted(policies)}; churn " +
                ", ".join(f"{m} {d['churn_s']:.1f} s / compact reader p99 {p99[m]:.3f} ms" for m, d in churn.items())
                + f" ({s1 + s2:.0f}s)")


def check11(g: Gate) -> Check:
    rc, s = g.run("langchain.log", "--cores", str(g.cores), script="bench_integrations_langchain.py")
    if rc:
        return False, f"rc={rc} (langchain.log)"
    msgs, ok = [], True
    for sc in g.load("v2_integration_langchain.json")["scales"]:
        filt = [r for r in sc["rows"] if r["scenario"].startswith("filter_")]
        engines = {r["engine"] for r in sc["rows"]}
        labels = ("Qdrant local mode (Python simulator, LangChain)" in engines
                  and "FAISS (LangChain default fetch_k=20)" in engines)
        ok &= (all("first_query_ms" in r and "first_query_rss_delta_mb" in r for r in filt) and labels
               and all("first_q_ms" in c and "rss_delta_after_q_mb" in c for c in sc["cold_start"]) and len(engines) == 5)
        uf = next(r for r in filt if r["engine"] == "UltrafineVectorStore" and r["scenario"] == "filter_1pct")
        msgs.append(f"{sc['n_docs'] // 1000}k: first 1% query {uf['first_query_ms']:.1f} ms RSS +{uf['first_query_rss_delta_mb']:.1f} MB")
    return ok, "; ".join(msgs) + f" ({s:.0f}s)"


def check12(g: Gate) -> Check:
    root = Path(tempfile.mkdtemp(prefix="report_", dir=g.out))

    def mk(name: str, commit: str, dirty: bool, done: str) -> Path:
        d = root / name
        (d / "t4").mkdir(parents=True)
        (d / "machine.txt").write_text("Architecture: arm64\nModel name: Test CPU\nCPU(s): 4\n")
        (d / "DONE").write_text(done)
        (d / "manifest.json").write_text(json.dumps({"x": {"ultrafine": {"commit": commit[:10], "version": "0.0.1",
                                                                          "dirty": dirty}}}))
        prov = {"git_commit": commit, "dirty": dirty, "cores": 4, "engine_versions": {}}
        row = {"dataset": "d", "filter": "none", "q": 1, "engine": "E", "ms_per_q": 1.0}
        (d / "t4" / "batch_competitors.json").write_text(json.dumps({"provenance": prov, "rows": [row]}))
        return d

    a = mk("20261218T000000Z-arm64-aaaaaaaaaa", "a" * 40, False, "Fri Dec 18 00:00:00 UTC 2026")
    b = mk("20261218T010000Z-arm64-bbbbbbbbbb", "b" * 40, False, "Fri Dec 18 01:00:00 UTC 2026")
    c = mk("20261218T020000Z-arm64-aaaaaaaaaa", "a" * 40, True, "Fri Dec 18 02:00:00 UTC 2026")

    def report(*paths: Path, allow: bool = False, extra: tuple[str, ...] = ("--all",)) -> tuple[int, str, str]:
        o = root / f"out_{len(list(root.glob('out_*')))}.md"
        cmd = [PY, "report.py", *map(str, paths), "-o", str(o), "--key", str(root / "key.md"), *extra,
               *(["--allow-mixed"] if allow else [])]
        r = subprocess.run(cmd, cwd=BENCH, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr, o.read_text() if o.exists() else ""

    clean_rc, _, clean = report(a)
    mixed_rc, mixed_err, _ = report(a, b)
    dirty_rc, dirty_err, _ = report(a, c)
    allow_rc, _, allowed = report(a, b, c, allow=True)
    # Default selection: latest run (b) and its commit only; --commit aaaa: latest a-run (c) plus a.
    latest_rc, latest_out, latest = report(a, b, extra=())
    pick_rc, pick_out, _ = report(a, b, c, allow=True, extra=("--commit", "aaaa"))
    sel_ok = (latest_rc == 0 and "Runs ingested:** 1" in latest and "bbbbbbbbbb" in latest_out
              and pick_rc == 0 and "Selected 2 run(s) at commit aaaaaaaaaa" in pick_out)
    # Names are plain by default; `--anonymize all` leaves none, `faiss_mmap` and the run's notes included.
    n = mk("20261218T030000Z-x86-c4d-aaaaaaaaaa", "a" * 40, False, "Fri Dec 18 03:00:00 UTC 2026")
    (n / "comments.md").write_text("ultrafine and FAISS Flat on c4d-standard-8\n")
    (n / "t4" / "v2_standalone_systems.json").write_text(json.dumps(
        {"cold_start_mmap": [{"corpus": "c", "engine": e} for e in ("faiss_mmap", "zvec_ram", "ultrafine_store_mmap")]}))
    _, _, plain = report(n)
    blind_rc, _, blind = report(n, extra=("--all", "--anonymize", "all"))
    leaks = [w for w in ("faiss", "zvec", "ultrafine", "c4d", "aaaaaaaaaa") if w in blind.lower()]
    anon_ok = blind_rc == 0 and not leaks and "Engine-" in blind and "faiss_mmap" in plain and "c4d-standard-8" in plain
    ok = (anon_ok and clean_rc == 0 and "MIXED/DIRTY" not in clean and mixed_rc != 0 and "refusing" in mixed_err
          and dirty_rc != 0 and "dirty tree" in dirty_err and allow_rc == 0 and "MIXED/DIRTY RUNS" in allowed and "(!)" in allowed
          and sel_ok)
    return ok, (f"clean rc={clean_rc}; --all mixed rc={mixed_rc}; dirty rc={dirty_rc}; --all --allow-mixed rc={allow_rc} "
                f"banner={'MIXED/DIRTY RUNS' in allowed} row tags={'(!)' in allowed}; "
                f"default picks latest commit only rc={latest_rc}; --commit aaaa rc={pick_rc} selection={sel_ok}; plain by default and blind on request={anon_ok} leaks={leaks}")


def check13(g: Gate) -> Check:
    rows = g.batch()
    if rows is None:
        return False, "batch run failed (batch.log)"
    bad: list[str] = []
    prep: list[str] = []  # filtered blocks: request building outside the timer, reported
    for r in rows:
        name = f"{r['engine']} {r['budget']}T Q={r['q']} {r['filter']}"
        if r.get("track") not in ("1t_q1", "nt_q1", "nt_batch", "nt_concurrent") or r["requested_cores"] != r["budget"]:
            bad.append(f"{name}: track {r.get('track')} at {r.get('requested_cores')} cores")
            continue
        cap = budget_cap(r["requested_cores"])
        if capped(r) and r["observed_cores_peak"] > cap:
            bad.append(f"{name}: peak {r['observed_cores_peak']:.2f} > {cap:.2f}")
        if r["q"] > 1 and r["prep_share"] >= 0.05:
            (bad if r["filter"] == "none" else prep).append(f"{name}: prep_share {r['prep_share']:.1%}")
        if r["track"] == "nt_concurrent" and not 0.9 <= r["qps"] * r["mean_ms"] / 1e3 / r["callers"] <= 1.02:
            bad.append(f"{name}: {r['qps'] * r['mean_ms'] / 1e3:.2f} calls in flight from {r['callers']} callers")
    # One thread per query: timed under callers only, and all callers at once.
    ones = [r for r in rows if r["budget"] == g.cores and r["threads"].startswith("1T")]
    for r in ones:
        if r["track"] != "nt_concurrent" or r["threads"] != f"1T/{g.cores}C":
            bad.append(f"{r['engine']}: {r['threads']} in {r['track']} at {g.cores} cores")
        elif r["filter"] == "none" and r["observed_cores_mean"] < callers_floor(r["callers"]):
            bad.append(f"{r['engine']}: {r['observed_cores_mean']:.2f} cores from {r['callers']} one-thread callers")
    if {r["engine_family"] for r in ones} != {"ultrafine", "faiss_flat"}:
        bad.append(f"one-thread callers rows of {sorted({r['engine_family'] for r in ones})}, expected ultrafine and faiss_flat")
    skipped = g.load(f"t{g.cores}/batch_competitors.json")["skipped_ineligible"]
    need = {(e, t) for e, t in (("zvec HNSW+INT8 ef128 3x", "nt_q1"), ("Qdrant Edge exact (FP32)", "nt_concurrent"),
                                ("Qdrant Edge HNSW+INT8 3x", "nt_concurrent"))
            if not any(s["engine"] == e and s["track"] == t for s in skipped)}
    nt = [r for r in rows if r["track"] in ("nt_q1", "nt_batch") and r["filter"] == "none"]
    return not bad and not need, (
        f"{len(rows)} rows; violations: {bad or 'none'}; missing skip records: {sorted(need) or 'none'}; "
        "one-thread callers " + ", ".join(f"{r['engine']} {r['filter']} {r['observed_cores_mean']:.2f} cores" for r in ones) + "; "
        f"highest callers peak {max((r['observed_cores_peak'] for r in rows if r['track'] == 'nt_concurrent'), default=0.0):.2f}; "
        f"filtered Q > 1 prep >= 5% (not gated): {prep or 'none'}; "
        "unfiltered N-core mean cores: " + ", ".join(f"{r['engine']} Q={r['q']} {r['observed_cores_mean']:.2f}" for r in nt))


def check14(g: Gate) -> Check:
    root = Path(tempfile.mkdtemp(prefix="report_tracks_", dir=g.out))

    def mk(name: str, rows: list[dict[str, Any]]) -> Path:
        d = root / name
        (d / "t4").mkdir(parents=True)
        (d / "machine.txt").write_text("Architecture: arm64\nModel name: Test CPU\nCPU(s): 4\n")
        (d / "manifest.json").write_text(json.dumps({"x": {"ultrafine": {"commit": "a" * 10, "dirty": False}}}))
        prov = {"git_commit": "a" * 40, "dirty": False, "cores": 4, "engine_versions": {}}
        (d / "t4" / "batch_competitors.json").write_text(json.dumps({"provenance": prov, "rows": rows}))
        return d

    def r(engine: str, family: str, track: str, q: int, mean: float) -> dict[str, Any]:
        return {"dataset": "arxiv768_100k", "n_docs": 100_000, "filter": "none", "q": q, "engine": engine,
                "engine_family": family, "threads": "4T", "track": track, "requested_cores": 4,
                "observed_cores_mean": mean, "ms_per_q": 1.0}

    clean = mk("20261218T000000Z-arm64-aaaaaaaaaa", [r("E1", "ultrafine", "nt_q1", 1, 3.9), r("E1", "ultrafine", "nt_batch", 8, 3.9),
                                                     r("E2", "zvec", "nt_batch", 8, 3.5), r("E3", "faiss_flat", "nt_batch", 8, 1.0)])
    intra = mk("20261218T010000Z-arm64-aaaaaaaaaa", [r("E2", "zvec", "nt_q1", 1, 1.0)])
    over = mk("20261218T020000Z-arm64-aaaaaaaaaa", [r("E3", "faiss_flat", "nt_batch", 8, 4.6)])

    def report(path: Path, allow: bool = False) -> tuple[int, str, str]:
        o = root / f"out_{path.name}_{allow}.md"
        cmd = [PY, "report.py", str(path), "-o", str(o), "--key", str(root / "key.md"), *(["--allow-mixed"] if allow else [])]
        p = subprocess.run(cmd, cwd=BENCH, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr, o.read_text() if o.exists() else ""

    c_rc, _, c_md = report(clean)
    i_rc, i_err, _ = report(intra)
    o_rc, o_err, _ = report(over)
    a_rc, _, a_md = report(over, allow=True)
    split = c_md.count("*Track `nt_q1`, 4 cores*") == 1 and c_md.count("*Track `nt_batch`, 4 cores*") == 1
    ok = (c_rc == 0 and split and "Active Cores" in c_md and "TRACK VIOLATIONS" not in c_md
          and i_rc != 0 and "intra-query" in i_err and o_rc != 0 and "over its 4-core budget" in o_err
          and a_rc == 0 and "TRACK VIOLATIONS" in a_md)
    return ok, (f"clean rc={c_rc} split={split} (incl. a 1.0-core nt_batch row); zvec nt_q1 rc={i_rc}; "
                f"4.6-core mean at 4 cores rc={o_rc}; "
                f"--allow-mixed rc={a_rc} banner={'TRACK VIOLATIONS' in a_md}")


def check15(g: Gate) -> Check:
    rc, s = g.run("sift.log", "pareto", "--suites", "sift_1m_128d_l2", "--self-only", "--cores", str(g.cores))
    if rc:
        return False, f"rc={rc} (sift.log)"
    rows = g.load("v2_standalone_pareto.json")["rows"]
    ok = bool(rows) and all(r["metric"] == "l2" and r["ref_kind"] == "int16" and r["n_docs"] == 1_000_000
                            and r["exact_set_ref"] == 1.0 for r in rows)
    return ok, "; ".join(f"{r['engine']}: INT16 ExSet {r['exact_set_ref']} over {r['distinct_queries']} queries, "
                         f"FP32 ExSet {r['exact_set_fp32']:.3f}" for r in rows) + f" ({s:.0f}s)"


def check16(g: Gate) -> Check:
    if g.pareto(1) is None or g.cliff(1) is None or g.batch() is None:
        return False, "pareto, filter-cliff or batch run failed"
    # Batch at one core times ultrafine and FAISS Flat on the VMs, so its other engines build there.
    rows = {b: [*g.pareto(b)["rows"], *(g.cliff(b) or [])] for b in (1, g.cores)}
    built = [ln for log in ("pareto.log", "cliff.log") for ln in (g.out / log).read_text().splitlines()
             if ln.startswith("[cache] warning: building")]
    built += [ln for ln in (g.out / "batch.log").read_text().splitlines() if ln.startswith("[cache] rebuilding")]
    late = sorted({r["engine"] for r in rows[1] if not r["engine"].startswith(("ultrafine", "FAISS IndexFlat"))
                   and r["build_threads"] != g.cores})
    seg = {b: {r["edge_segments"] for r in rows[b] if "edge_segments" in r} for b in rows}
    # One graph segment plus Edge's empty appendable one.
    layout = seg[1] <= {1, 2} and bool(seg[1]) and max(seg[g.cores], default=0) >= g.cores
    batch = [r for r in g.batch() or [] if r["engine"].startswith("Qdrant")]
    late += sorted({r["engine"] for r in batch if r["engine_family"] == "qdrant_srv" and r["build_threads"] != g.cores})
    named = (all("payload_indexes" in r for b in rows for r in rows[b] if r["engine"].startswith("Qdrant"))
             and bool(batch) and all(r["payload_indexes"] == ["g"] for r in batch))
    return not built and not late and layout and named, (
        f"1-core builds: {built or 'none'}; 1-core rows not built at {g.cores}T: {late or 'none'}; "
        f"Edge segments {({b: sorted(s) for b, s in seg.items()})}; payload indexes named: {named}")


CHECKS: dict[int, tuple[str, Callable[[Gate], Check]]] = {
    1: ("One pinned subprocess per budget; measured CPU within budget", check1),
    2: ("Distinct-query grading vs f64 oracle; INT16 contract; exact competitors exact", check2),
    3: ("Requests built outside the timer; native batch / pool dispatch; Edge uses its threads", check3),
    4: ("Edge payload index active (exact 1% filter <= 0.5x)", check4),
    5: ("pgvector plan checked, prewarmed", check5),
    6: ("FAISS SQ8 BLAS and thread env logged; Q=1 on one thread recorded", check6),
    7: ("Qdrant settled before timing (filtered collections)", check7),
    8: ("Qdrant filter applied: exact ExSet = 1.0 at 10% / 25%", check8),
    9: ("Fresh-process open: >= 3 runs, warm-cache label, faiss_mmap lazy", check9),
    10: ("Churn >= 3 s on public fsync policies; compaction p99 recorded; Mem0", check10),
    11: ("LangChain first query after build timed; competitor labels", check11),
    12: ("report.py selects latest commit+version or --commit; refuses mixed / dirty runs; --allow-mixed banner", check12),
    13: ("Every row in a track; peak within budget; prep < 5%; callers rows obey Little's law", check13),
    14: ("report.py splits tracks, Active Cores, refuses track violations and over-budget rows", check14),
    15: ("SIFT-1M (L2) graded against INT16", check15),
    16: ("Indexes built once, at the widest budget; Qdrant graph layout named", check16),
}


def main(a: Any, cores: int, desc: str) -> int:
    out = a.out or Path(tempfile.mkdtemp(prefix="bench_gate_"))
    out.mkdir(parents=True, exist_ok=True)
    picks = [int(x) for x in a.only.split(",") if x] or sorted(CHECKS)
    print(f"gate results and logs: {out}", flush=True)
    g = Gate(out, cores)
    results = []
    t0 = time.perf_counter()
    for n in picks:
        title, fn = CHECKS[n]
        try:
            ok, detail = fn(g)
        except Exception as e:  # a missing key or file fails the check, not the gate
            ok, detail = False, f"{type(e).__name__}: {e}"
        results.append((n, title, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {n}. {title}\n       {detail}", flush=True)
    shutil.rmtree(out / "idx", ignore_errors=True)  # several GB; the JSON and logs stay
    print("\n| # | Check | Result | Evidence |\n|---|---|---|---|")
    for n, title, ok, detail in results:
        print(f"| {n} | {title} | {'PASS' if ok else 'FAIL'} | {detail} |")
    print(f"\n{sum(r[2] for r in results)}/{len(results)} PASS in {time.perf_counter() - t0:.0f}s")
    return 0 if all(r[2] for r in results) else 1
