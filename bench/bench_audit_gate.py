#!/usr/bin/env python3
"""Fast verification gate for the benchmark harnesses: runs each real script on one small or 100k
corpus with `BENCH_OUT_DIR` pointing at a scratch directory (bench/cache results stay untouched)
and checks the JSON it writes. Eight checks:

  1. faiss_mmap maps lazily; fresh-process open is labelled warm-cache, median of 3 with range (100k_384d)
  2. pgvector: plan is the HNSW index scan; efS=64 not slower than efS=128 (arXiv 100k)
  3. Qdrant settled (status, optimizer ok, all points indexed) before timing; filtered ExSet >= 0.95 at 10% / 25%
  4. FAISS SQ8: BLAS and thread env recorded; Q=1 runs on one thread at 4T, and the row says so
  5. Mem0 churn: >= 3 s window, public fsync_policy names only, durability per row; compaction p99 in JSON
  6. Distinct-query grading: arXiv 100k, Q=256 timed, 100 distinct graded, ground truth named
  7. LangChain 10k / 50k: first query after build timed with RSS; Qdrant local mode and FAISS fetch_k=20 labelled
  8. merge_bench refuses mixed or dirty runs; renders them with --allow-mixed under a banner

Usage: bench/.venv/bin/python bench/bench_audit_gate.py --cores 4 [--out DIR] [--only 1,3]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

BENCH = Path(__file__).resolve().parent
PY = sys.executable


def run(cmd: list[str], out: Path, log: str) -> tuple[int, float]:
    env = {**os.environ, "BENCH_OUT_DIR": str(out)}
    t0 = time.perf_counter()
    with (out / log).open("w") as f:
        rc = subprocess.run(cmd, cwd=BENCH, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    return rc, time.perf_counter() - t0


def load(out: Path, name: str) -> dict[str, Any]:
    return json.loads((out / name).read_text())


Check = tuple[bool, str]


def check1(out: Path, cores: int) -> Check:
    rc, s = run([PY, "bench_standalone_systems.py", "--only-cold-start", "--cold-corpora", "100k_384d",
                 "--cores", str(cores)], out, "c1.log")
    if rc:
        return False, f"rc={rc} (c1.log)"
    rows = {r["engine"]: r for r in load(out, "v2_standalone_systems.json")["cold_start_mmap"]}
    mm, ram = rows["faiss_mmap"], rows["faiss_ram"]
    ok = (
        all(r["runs"] >= 3 and r["load_ms_min"] <= r["load_ms"] <= r["load_ms_max"] for r in rows.values())
        and all(r["page_cache"] == "warm page cache" for r in rows.values())
        and mm["rss_delta_load_mb"] < 0.25 * ram["rss_delta_load_mb"]
    )
    return ok, (f"faiss_mmap load RSS +{mm['rss_delta_load_mb']:.1f} MB vs faiss_ram +{ram['rss_delta_load_mb']:.1f} MB; "
                f"load {mm['load_ms']:.1f} ms [{mm['load_ms_min']:.1f}-{mm['load_ms_max']:.1f}] n={mm['runs']}; "
                f"cache={mm['page_cache']!r}; {len(rows)} engines ({s:.0f}s)")


_pareto_done: dict[str, Any] = {}


def pareto(out: Path, cores: int) -> dict[str, Any] | None:
    if "doc" not in _pareto_done:
        rc, s = run([PY, "bench_standalone_pareto.py", "--skip-1m", "--suites", "arxiv_100k_768d", "--cores", str(cores)],
                    out, "c2_c4_pareto.log")
        _pareto_done["doc"] = None if rc else load(out, "v2_standalone_pareto.json")
        _pareto_done["s"] = s
    return _pareto_done["doc"]


def check2(out: Path, cores: int) -> Check:
    doc = pareto(out, cores)
    if doc is None:
        return False, "pareto run failed (c2_c4_pareto.log)"
    pg = {r["engine"]: r for r in doc["rows"] if r["engine"].startswith("pgvector")}
    e64, e128, ex = pg["pgvector HNSW (m=32, efS=64)"], pg["pgvector HNSW (m=32, efS=128)"], pg["pgvector exact (seq scan)"]
    ok = (
        e64["p50_ms"] <= e128["p50_ms"]
        and "Index Scan using" in e64["pg_plan"] and "Index Scan using" in e128["pg_plan"]
        and "Seq Scan" in ex["pg_plan"]
        and "error" not in e64["pg_prewarm"]
    )
    return ok, (f"p50 efS=64 {e64['p50_ms']:.3f} ms <= efS=128 {e128['p50_ms']:.3f} ms; "
                f"plan {e64['pg_plan']!r}; exact {ex['pg_plan']!r}; prewarm {e64['pg_prewarm']}")


def check3(out: Path, cores: int) -> Check:
    rc, s = run([PY, "bench_filtered.py", "--selectivities", "10,25", "--cores", str(cores)], out, "c3.log")
    if rc:
        return False, f"rc={rc} (c3.log)"
    doc = load(out, "filtered_results.json")
    states = doc["qdrant_state"]
    sq = states["filt_pidx_sq8"]
    ready = all(st["optimizer_status"] == "ok" and st["status"] in ("green", "grey") for st in states.values())
    full = sq["indexed_vectors_count"] >= sq["points_count"]
    ex = {r["selectivity_pct"]: r["exact_set_fp32"] for r in doc["rows"] if r["engine"].startswith("Qdrant 1.20 HNSW")}
    ok = ready and full and set(ex) == {10, 25} and min(ex.values()) >= 0.95
    return ok, (f"sq8 {sq}; HNSW+INT8 ExSet " + ", ".join(f"{p}%={v:.2f}" for p, v in sorted(ex.items())) + f" ({s:.0f}s)")


def check4(out: Path, cores: int) -> Check:
    doc = pareto(out, cores)
    if doc is None:
        return False, "pareto run failed (c2_c4_pareto.log)"
    prov = doc["provenance"]
    blas, tenv = prov["blas"], prov["thread_env"]
    sq = [r for r in doc["rows"] if r["engine"].startswith("FAISS SQ8") and r["threads"] == f"{cores}T"]
    ok = (
        bool(blas.get("faiss")) and bool(blas.get("numpy"))
        and tenv.get("OMP_NUM_THREADS") == str(cores)
        and len(sq) == 3 and all(r["omp_threads"] == cores and r["q1_threads_used"] == 1 for r in sq)
    )
    return ok, (f"blas numpy={blas.get('numpy')} faiss={blas.get('faiss')}; OMP_NUM_THREADS={tenv.get('OMP_NUM_THREADS')}; "
                f"{len(sq)} SQ8 {cores}T rows with q1_threads_used=1; pareto {_pareto_done.get('s', 0):.0f}s")


def check5(out: Path, cores: int) -> Check:
    rc, s1 = run([PY, "bench_integrations_mem0.py", "--only-churn", "--cores", str(cores)], out, "c5_mem0.log")
    rc2, s2 = run([PY, "bench_standalone_systems.py", "--only-churn", "--only-ultrafine", "--cores", str(cores)],
                  out, "c5_compact.log")
    if rc or rc2:
        return False, f"rc={rc}/{rc2} (c5_*.log)"
    rows = load(out, "v2_integration_mem0.json")["concurrent_churn"]
    src = (BENCH / "bench_integrations_mem0.py").read_text()
    window = all(r["wall_s"] >= 3.0 or r["n_ops"] >= 10_000 for r in rows)
    policies = {r.get("fsync_policy") for r in rows if "fsync_policy" in r}
    public = policies <= {"every_op", "group_commit", "batched", "none"} and "set_fsync_enabled" not in src
    durab = all(r.get("durability") for r in rows)
    churn = load(out, "v2_standalone_systems.json")["churn_compact"]["ultrafine"]
    p99 = {m: d["compact_reader"].get("p99_ms") for m, d in churn.items()}
    ok = window and public and durab and all(v is not None for v in p99.values()) and len(policies) == 4
    short = ", ".join(f"{r['engine'].split(' (')[-1].rstrip(')') if 'Ultrafine' in r['engine'] else r['engine']}"
                      f" {r['n_ops']}ops/{r['wall_s']:.1f}s" for r in rows)
    return ok, (f"{short}; policies={sorted(policies)}; compaction reader p99 "
                + ", ".join(f"{m}={v:.3f} ms (n={churn[m]['compact_reader']['n']})" for m, v in p99.items() if v is not None)
                + f" ({s1 + s2:.0f}s)")


def check6(out: Path, cores: int) -> Check:
    rc, s = run([PY, "bench_batch_competitors.py", "arxiv768_100k", "--queries", "256", "--batches", "1,256",
                 "--cores", str(cores)], out, "c6.log")
    if rc:
        return False, f"rc={rc} (c6.log)"
    rows = load(out, "batch_competitors.json")["rows"]
    ok = bool(rows) and all(
        r.get("distinct_queries") == 100 and r.get("timing_queries") == 256 and "f64" in r.get("ground_truth_ref", "")
        for r in rows
    )
    bad = [r["engine"] for r in rows if r.get("distinct_queries") != 100]
    return ok, (f"{len(rows)} rows, distinct_queries=100 timing_queries=256 on all: {not bad}; "
                f"ground_truth_ref={rows[0].get('ground_truth_ref')!r} ({s:.0f}s)")


def check7(out: Path, cores: int) -> Check:
    rc, s = run([PY, "bench_integrations_langchain.py", "--cores", str(cores)], out, "c7.log")
    if rc:
        return False, f"rc={rc} (c7.log)"
    doc = load(out, "v2_integration_langchain.json")
    msgs, ok = [], True
    for sc in doc["scales"]:
        filt = [r for r in sc["rows"] if r["scenario"].startswith("filter_")]
        engines = {r["engine"] for r in sc["rows"]}
        has_first = all("first_query_ms" in r and "first_query_rss_delta_mb" in r for r in filt)
        labels = "Qdrant local mode (Python simulator, LangChain)" in engines and "FAISS (LangChain default fetch_k=20)" in engines
        cold = all("first_q_ms" in c and "rss_delta_after_q_mb" in c for c in sc["cold_start"])
        ok = ok and has_first and labels and cold and len(engines) == 5
        uf = next(r for r in filt if r["engine"] == "UltrafineVectorStore" and r["scenario"] == "filter_1pct")
        msgs.append(f"{sc['n_docs'] // 1000}k: UF first 1% query {uf['first_query_ms']:.1f} ms "
                    f"RSS +{uf['first_query_rss_delta_mb']:.1f} MB, labels={labels}")
    return ok, "; ".join(msgs) + f" ({s:.0f}s)"


def check8(out: Path, cores: int) -> Check:
    root = Path(tempfile.mkdtemp(prefix="merge_", dir=out))

    def mk(name: str, commit: str, dirty: bool) -> Path:
        d = root / name
        (d / "t4").mkdir(parents=True)
        (d / "machine.txt").write_text("Architecture: arm64\nModel name: Test CPU\nCPU(s): 4\n")
        (d / "manifest.json").write_text(json.dumps({"x": {"ultrafine": {"commit": commit[:10], "dirty": dirty}}}))
        prov = {"git_commit": commit, "dirty": dirty, "cores": 4, "engine_versions": {}}
        row = {"dataset": "d", "filter": "none", "q": 1, "engine": "E", "ms_per_q": 1.0}
        (d / "t4" / "batch_competitors.json").write_text(json.dumps({"provenance": prov, "rows": [row]}))
        return d

    a = mk("20261218T000000Z-arm64-aaaaaaaaaa", "a" * 40, False)
    b = mk("20261218T010000Z-arm64-bbbbbbbbbb", "b" * 40, False)
    c = mk("20261218T020000Z-arm64-aaaaaaaaaa", "a" * 40, True)

    def merge(*paths: Path, allow: bool = False) -> tuple[int, str, str]:
        o = root / f"out_{len(list(root.glob('out_*')))}.md"
        cmd = [PY, "merge_bench.py", *map(str, paths), "-o", str(o), "--key", str(root / "key.md")]
        r = subprocess.run(cmd + (["--allow-mixed"] if allow else []), cwd=BENCH, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr, o.read_text() if o.exists() else ""

    clean_rc, _, clean_md = merge(a)
    mixed_rc, mixed_err, _ = merge(a, b)
    dirty_rc, dirty_err, _ = merge(a, c)
    allow_rc, _, allow_md = merge(a, b, c, allow=True)
    ok = (
        clean_rc == 0 and "MIXED/DIRTY" not in clean_md
        and mixed_rc != 0 and "refusing" in mixed_err
        and dirty_rc != 0 and "dirty tree" in dirty_err
        and allow_rc == 0 and "MIXED/DIRTY RUNS" in allow_md and "(!)" in allow_md
    )
    return ok, (f"clean rc={clean_rc}; mixed rc={mixed_rc}; dirty rc={dirty_rc}; "
                f"--allow-mixed rc={allow_rc} banner={'MIXED/DIRTY RUNS' in allow_md} row tags={'(!)' in allow_md}")


CHECKS: dict[int, tuple[str, Callable[[Path, int], Check]]] = {
    1: ("faiss_mmap + warm-cache fresh-process open, 100k_384d, 3 runs", check1),
    2: ("pgvector efS=64 <= efS=128, EXPLAIN shows HNSW index scan", check2),
    3: ("Qdrant ready before timing; filtered ExSet >= 0.95 at 10%/25%", check3),
    4: ("FAISS SQ8 BLAS logged, threads verified / Q=1 documented", check4),
    5: ("Mem0 window >= 3 s, public fsync_policy, compaction p99 in JSON", check5),
    6: ("Distinct-query ExSet, arXiv 100k Q=256, distinct_queries=100", check6),
    7: ("LangChain 10k/50k first query logged; Qdrant local / fetch_k=20 labels", check7),
    8: ("merge_bench refuses mixed/dirty; --allow-mixed banner", check8),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None, help="Result directory (default: a new temp directory)")
    ap.add_argument("--only", default="", help="Comma-separated check numbers")
    a = ap.parse_args()
    out = a.out or Path(tempfile.mkdtemp(prefix="bench_gate_"))
    out.mkdir(parents=True, exist_ok=True)
    picks = [int(x) for x in a.only.split(",") if x] or sorted(CHECKS)
    print(f"gate results and logs: {out}", flush=True)
    results = []
    t0 = time.perf_counter()
    for n in picks:
        title, fn = CHECKS[n]
        try:
            ok, detail = fn(out, a.cores)
        except Exception as e:  # a missing key or file is a failed check, not a crashed gate
            ok, detail = False, f"{type(e).__name__}: {e}"
        results.append((n, title, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {n}. {title}\n       {detail}", flush=True)
    print(f"\n| # | Check | Result | Evidence |\n|---|---|---|---|")
    for n, title, ok, detail in results:
        print(f"| {n} | {title} | {'PASS' if ok else 'FAIL'} | {detail} |")
    print(f"\n{sum(r[2] for r in results)}/{len(results)} PASS in {time.perf_counter() - t0:.0f}s")
    sys.exit(0 if all(r[2] for r in results) else 1)


if __name__ == "__main__":
    main()
