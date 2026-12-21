"""Tenant filters on one collection: `tenants_results.json`.

Payload per row: `tenant` = `"tNNNN"` drawn i.i.d. from Zipf(`--zipf`) over `--tenants` tenants
(numpy `default_rng(2026)`; each tenant is scattered in insertion order) and `cat` uniform in
`0..100`, uncorrelated with tenant. Size bands: for each `--targets` m, up to `--band` tenants with
`m / sqrt 2 <= size <= m sqrt 2`, closest first. A band row rotates its filters: block `j` (one
query at Q = 1, eight queries sharing one filter at Q = 8) uses filter `j mod band`, so consecutive
blocks read different rows. Shapes: `tenant`, `tenant AND cat < 10` per band; `tenant in {8}`
and `tenant in {8} AND cat < 10` (the same eight sets of 8 tenants drawn uniformly, mostly small
ones), `cat < 10`, unfiltered.

Engines: ultrafine `VerifiedStore` in insertion order and after `cluster_by("tenant")` (same
answers; graded against the INT16 reference); Qdrant Edge (in-process) and the Qdrant server
(gRPC on localhost, the same settings) under the default HNSW layout (ANN with re-score, and
`exact=True`) with `tenant` a plain keyword index and with `is_tenant=True`, and under Qdrant's
multitenancy layout `m = 0, payload_m = 16` with `is_tenant=True` (labelled override); FAISS `IndexFlatIP` + `IDSelectorBatch`; zvec Flat with `tenant` as an integer field.
Every engine returns ids only. Index caches are keyed by dataset, `--tenants` and `--zipf`.
"""

from __future__ import annotations

import argparse
import gc
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from harness import data, metrics, runner
from harness.adapters import Engine
from harness.provenance import write_result
from harness.runner import log, row, want
from harness.capabilities import Track
from harness.types import I64, Cond, Dataset, Filter, QuerySet, Timing

OUT = "tenants_results.json"
K = 10


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--dataset", default="arxiv768_1m")
    ap.add_argument("--tenants", type=int, default=2000)
    ap.add_argument("--zipf", type=float, default=1.0)
    ap.add_argument("--targets", default="256,1024,4096,16384,65536", help="comma-separated band sizes")
    ap.add_argument("--band", type=int, default=8, help="tenants (filters) per band")
    ap.add_argument("--nq", type=int, default=128, help="distinct queries (also the timing set)")
    ap.add_argument("--batches", default="1,8", help="block sizes; Q > 1 shares one filter per block")


def tenant_name(k: int) -> str:
    return f"t{k:04d}"


def tenant_int(c: Cond) -> Cond:
    """zvec stores `tenant` as its integer index."""
    if c.key != "tenant":
        return c
    if isinstance(c.value, tuple):
        return Cond(c.key, c.op, tuple(str(int(v[1:])) for v in c.value))
    return Cond(c.key, c.op, int(str(c.value)[1:]))


class Band:
    """One table row: a shape over a size band, `filters` used round-robin by block."""

    def __init__(self, shape: str, target: int, filters: Sequence[Filter]) -> None:
        self.shape, self.target, self.filters = shape, target, list(filters)
        self.truth: dict[int, tuple[list[np.ndarray], list[np.ndarray], list[int]]] = {}

    @property
    def m_mean(self) -> float:
        return float(np.mean([len(f.allowed) if f.allowed is not None else 0 for f in self.filters]))


def bands(tenant: np.ndarray, cat: np.ndarray, targets: Sequence[int], band: int, n_tenants: int) -> list[Band]:
    sizes = np.bincount(tenant, minlength=n_tenants)
    rows_of = {k: np.flatnonzero(tenant == k).astype(np.int64) for k in range(n_tenants) if sizes[k]}
    low_cat = cat < 10
    out = [Band("unfiltered", 0, [Filter("none")])]
    for m in targets:
        lo, hi = int(np.floor(m / np.sqrt(2))), int(np.ceil(m * np.sqrt(2)))
        ks = sorted((k for k in rows_of if lo <= sizes[k] <= hi), key=lambda k: abs(int(sizes[k]) - m))[:band]
        if not ks:
            continue
        out.append(Band("tenant", m, [Filter(f"{tenant_name(k)}", rows_of[k], (Cond("tenant", "eq", tenant_name(k)),))
                                      for k in ks]))
        out.append(Band("tenant AND cat < 10", m, [
            Filter(f"{tenant_name(k)}&cat<10", rows_of[k][low_cat[rows_of[k]]],
                   (Cond("tenant", "eq", tenant_name(k)), Cond("cat", "lt", 10))) for k in ks]))
    rng = np.random.default_rng(7)
    present = np.asarray(sorted(rows_of), dtype=np.int64)
    sets = []
    for j in range(band):
        ks = sorted(int(x) for x in rng.choice(present, size=min(8, len(present)), replace=False))
        allowed = np.sort(np.concatenate([rows_of[k] for k in ks]))
        sets.append(Filter(f"in8#{j}", allowed, (Cond("tenant", "in", tuple(tenant_name(k) for k in ks)),)))
    out.append(Band("tenant in {8 tenants}", 0, sets))
    out.append(Band("tenant in {8 tenants} AND cat < 10", 0, [
        Filter(f"{f.name}&cat<10", f.allowed[low_cat[f.allowed]], (*f.must, Cond("cat", "lt", 10)))
        for f in sets if f.allowed is not None]))
    out.append(Band("cat < 10 (no tenant)", 0, [Filter("cat<10", np.flatnonzero(low_cat).astype(np.int64),
                                                       (Cond("cat", "lt", 10),))]))
    assert all(f.allowed is None or len(f.allowed) >= K for b in out for f in b.filters), "a filter has < k rows"
    return out


def truth(ds: Dataset, Qd: np.ndarray, b: Band, q: int) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """Per distinct query: f64 top-k and INT16 top-k over the filter its block uses, and that
    filter's index. Computed once per (band, block size) and kept on `b`."""
    if q in b.truth:
        return b.truth[q]
    nd = len(Qd)
    which = [(i // q) % len(b.filters) for i in range(nd)]
    fp: list[np.ndarray] = [np.empty(0, np.int64)] * nd
    r16: list[np.ndarray] = [np.empty(0, np.int64)] * nd
    for fi, f in enumerate(b.filters):
        idx = [i for i in range(nd) if which[i] == fi]
        if not idx:
            continue
        g = metrics.topk_f64(ds.D, Qd[idx], K, rows=f.allowed, metric="ip")
        r = metrics.int16_ref(ds.D, Qd[idx], K, rows=f.allowed)
        for j, i in enumerate(idx):
            fp[i], r16[i] = g[j], r[j]
    b.truth[q] = fp, r16, which
    return b.truth[q]


def measure_band(eng: Engine[Any], ds: Dataset, qs: QuerySet, b: Band, q: int, callers: int, track: Track,
                 cores: int) -> Timing:
    """`runner.measure` of one `runner.plan` cell with block `j` under `b.filters[j mod len]`: one
    untimed pass, then timed passes until `MIN_TIMED_S` from `callers` Python threads (caller `i`
    starts at block `i * blocks / callers`); grades the distinct prefix per query against its own
    filter."""
    Qt, nd = qs.timing, qs.n_distinct
    eng.track = track
    runner.note_corpus(eng, ds)
    blocks = [(Qt[i : i + q], b.filters[(i // q) % len(b.filters)]) for i in range(0, len(Qt), q)]
    eng.activate()

    def one_pass(c: int = 0) -> tuple[list[float], float, list[list[int]]]:
        lats, prep, preds = [], 0.0, []
        s = c * len(blocks) // callers
        for Qb, f in blocks[s:] + blocks[:s]:
            t0 = time.perf_counter()
            req = eng.prepare(Qb, f, K)
            t1 = time.perf_counter()
            out = eng.run(req)
            t2 = time.perf_counter()
            lats.append((t2 - t1) * 1e3)
            prep += t1 - t0
            preds += out
        return lats, prep, preds

    if callers == 1:
        one_pass()
    eng.reads.clear()
    lats, prep, reps, wall, cpu, first, peak = runner.timed(one_pass, callers, eng.activate)
    eng.track = None
    graded = first[2][:nd]
    fp, r16, which = truth(ds, qs.distinct, b, q)
    exset = 0.0
    for fi, f in enumerate(b.filters):
        idx = [i for i in range(nd) if which[i] == fi]
        if idx:
            exset += len(idx) * metrics.exset_tie_safe(ds.D, qs.distinct[idx], [graded[i] for i in idx],
                                                       np.asarray([fp[i] for i in idx]), f.allowed, "ip")
    gt_fp: I64 = np.asarray(fp)
    gt_16: I64 = np.asarray(r16)
    st = metrics.latency_stats(lats)
    mpq, qps, prep_share = runner.rates(lats, prep, wall, len(Qt) * reps, callers)
    cr = eng.caps.reads
    m = b.m_mean if b.filters[0].allowed is not None else float(ds.n)
    reads = float(np.mean(eng.reads)) if eng.reads else m if cr == "scan" else float(min(m, cr * K))
    return Timing(
        q=q, n_timed=len(Qt), passes=reps, n_graded=nd,
        mean_ms=st["mean_ms"], p50_ms=st["p50_ms"], p95_ms=st["p95_ms"], p99_ms=st["p99_ms"],
        ms_per_query=mpq, qps=qps, prep_share=prep_share,
        cores_used=cpu / wall if wall > 0 else 0.0, callers=callers, cores_peak=peak, track=track,
        requested_cores=cores, exact_set_fp32=exset / nd, recall_fp32=metrics.recall_at_k(graded, gt_fp),
        exact_set_ref=metrics.set_match(graded, gt_16), recall_ref=metrics.recall_at_k(graded, gt_16),
        exact_reads=reads,
    )


Group = Callable[[], list[Engine[Any]]]


def groups(a: Any, ds: Dataset, tenant: np.ndarray, cat: np.ndarray, cores: int, tmp: Path,
           srv: Any) -> list[Group]:
    """One builder per build that engines share, in timing order. `main` builds, times and drops
    each group before the next: the client then holds one group's engines over arxiv768_1m, not
    every engine's."""
    from harness.adapters import uf

    key = f"tenants_{ds.name}_t{a.tenants}_z{a.zipf:g}"  # cached shards hold these payloads

    th: list[int | None] = [1 if cores == 1 else None]
    idx: dict[str, uf.PayloadKind] = {"tenant": "keyword", "cat": "integer"}
    kinds = {"tenant": "keyword", "cat": "integer"}

    def store(cluster: str | None, tag: str) -> Group:
        def build() -> list[Engine[Any]]:
            st, bi = uf.build_store(ds, tmp / f"uf_{tag[:7]}", idx, cluster=cluster)
            return [uf.Store(st, f"ultrafine VerifiedStore ({tag})", bi, cores, t) for t in th]

        return build

    out: list[Group] = [store(None, "insertion order"), store("tenant", 'cluster_by("tenant")')]
    if want(a, "Qdrant Edge", family=True):
        from harness.adapters import qdrant_ as qd

        def edge_plain() -> list[Engine[Any]]:
            ps, pb, psegs = qd.edge_shard(ds, key, cores, kinds)
            return [qd.EdgeEngine(ps, "Qdrant Edge HNSW+INT8 (rescore=3x)", pb, cores, psegs),
                    qd.EdgeEngine(ps, "Qdrant Edge exact=True", pb, cores, psegs, exact=True)]

        def edge_tenant() -> list[Engine[Any]]:
            sh, eb, segs = qd.edge_shard(ds, key, cores, kinds, tenant="tenant")
            return [qd.EdgeEngine(sh, "Qdrant Edge HNSW+INT8 (rescore=3x) + is_tenant", eb, cores, segs),
                    qd.EdgeEngine(sh, "Qdrant Edge exact=True + is_tenant", eb, cores, segs, exact=True)]

        def edge_m0() -> list[Engine[Any]]:
            mt, mb, msegs = qd.edge_shard(ds, key, cores, kinds, tenant="tenant", m=0, payload_m=16)
            e = qd.EdgeEngine(mt, "Qdrant Edge m=0 payload_m=16 + is_tenant (override)", mb, cores, msegs)
            e.info["override"] = "m=0, payload_m=16: Qdrant's documented multitenancy layout; unfiltered search has no graph"
            return [e]

        out += [edge_plain, edge_tenant, edge_m0]
    if srv is not None:
        from harness.adapters import qdrant_ as qd

        col = key.replace(".", "p")

        def server(suffix: str, tag: str, tenant_key: str | None) -> Group:
            def build() -> list[Engine[Any]]:
                sb, state = qd.collection(srv, ds, col + suffix, cores, kinds, batch=10_000, tenant=tenant_key)
                return [qd.ServerEngine(srv, col + suffix, f"Qdrant server HNSW+INT8 (rescore=3x){tag}", sb, state),
                        qd.ServerEngine(srv, col + suffix, f"Qdrant server exact=True{tag}", sb, state, exact=True)]

            return build

        def server_m0() -> list[Engine[Any]]:
            sb, state = qd.collection(srv, ds, col + "_ten_m0pm16", cores, kinds, batch=10_000, tenant="tenant",
                                      m=0, payload_m=16)
            se = qd.ServerEngine(srv, col + "_ten_m0pm16", "Qdrant server m=0 payload_m=16 + is_tenant (override)",
                                 sb, state)
            se.info["override"] = "m=0, payload_m=16: Qdrant's documented multitenancy layout; unfiltered search has no graph"
            return [se]

        out += [server("", "", None), server("_ten", " + is_tenant", "tenant"), server_m0]
    if want(a, "FAISS", family=True):
        from harness.adapters import faiss_ as fa

        def faiss_flat() -> list[Engine[Any]]:
            fl, fb = fa.flat(ds)
            return [fa.Faiss(fl, "FAISS IndexFlatIP + IDSelector", fb, ds, cores, "exact_fp32", "Exact FP32",
                             reads="scan")]

        out.append(faiss_flat)
    if want(a, "zvec", family=True):
        from harness.adapters import zvec_ as zv

        def zvec_flat() -> list[Engine[Any]]:
            fields = {"tenant": tenant.astype(np.int64), "cat": cat.astype(np.int64)}
            zf, _, zfb = zv.collection(ds, key, "flat", cores, fields)
            return [zv.Zvec(zf, "zvec Flat + filter", zfb, cores, "exact_fp32", "Exact FP32", reads="scan",
                            rewrite=tenant_int)]

        out.append(zvec_flat)
    return out


def main(a: Any, cores: int, desc: str) -> int:
    base = data.npz(a.dataset)
    n = base.n
    rng = np.random.default_rng(2026)
    w = 1.0 / np.arange(1, a.tenants + 1, dtype=np.float64) ** a.zipf
    cdf = np.cumsum(w) / w.sum()
    tenant = np.minimum(np.searchsorted(cdf, rng.random(n)), a.tenants - 1).astype(np.int64)
    cat = rng.integers(0, 100, size=n, dtype=np.int64)
    ds = Dataset(base.name, base.D, base.Q, "cosine",
                 [{"tenant": tenant_name(int(t)), "cat": int(c)} for t, c in zip(tenant, cat, strict=True)])
    qs = QuerySet.tiled(ds.Q[: a.nq])
    batches = [int(x) for x in a.batches.split(",")]
    bs = bands(tenant, cat, [int(x) for x in a.targets.split(",")], a.band, a.tenants)
    rows: list[dict[str, Any]] = []
    srv = None
    if want(a, "Qdrant server", family=True):
        from harness.adapters import qdrant_ as qd

        srv = qd.Server(cores, 6353, 6354, storage=qd.storage_dir("tenants"))

    def time_group(engs: list[Engine[Any]]) -> None:
        engs = [e for e in engs if want(a, e.label)]
        if not engs:
            return
        for b in bs:
            print(f"\n== {b.shape} (band m={b.target}, {len(b.filters)} filters, mean m={b.m_mean:,.0f}, "
                  f"n={n:,}, k={K}) ({desc})", flush=True)
            for eng in engs:
                for q, c, track in runner.plan(eng, cores, batches, a.callers):
                    t = measure_band(eng, ds, qs, b, q, c, track, cores)
                    r = row(eng, t, Filter(b.shape if b.target == 0 else f"{b.shape} m~{b.target}"),
                            shape=b.shape, band_m=b.target, m_mean=b.m_mean, n_filters=len(b.filters),
                            filters=[f.name for f in b.filters], k=K)
                    rows.append(r)
                    log(r)

    with tempfile.TemporaryDirectory(prefix="ultrafine_tenants_") as td:
        for build in groups(a, ds, tenant, cat, cores, Path(td), srv):
            time_group(build())
            gc.collect()
    if srv is not None:
        srv.stop()
    write_result(OUT, {"tenants": a.tenants, "zipf": a.zipf, "dataset": a.dataset, "rows": rows,
                       "skipped_ineligible": runner.take_skipped()}, cores, desc)
    return 0 if all(r["contract_ok"] for r in rows) else 1
