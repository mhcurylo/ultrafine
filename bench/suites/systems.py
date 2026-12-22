"""System behaviour beyond top-k speed: `v2_standalone_systems.json`, one key per section.

- `filter_selectivity_cliff`: compound filter `bucket < S*10 AND created_at >= 2024-01-01 AND
  (tenant IN 3 of 5 OR category IN all 4)` on arXiv 100k x 768d (bucket = row % 1000), S in
  {0.1, 1, 5, 10, 25, 50, 100}%; engines filter natively (timestamp ranges as `created_ts`
  integers where the engine has no string range). sqlite-vec times its first 25 queries.
- `cold_start_mmap`: fresh-process open + first query, per engine, in `--cold-runs` subprocesses
  (median by load time, plus mean / min / max). RSS deltas from the process's own baseline are
  sampled after the open, after 1 query (`_1q`), after each distinct query once (`_100q`; every
  corpus has 100) and after all calls. An engine's files are read into the page cache before each
  run and `cached_pct` is the resident share measured then (lowest over the runs); the row says
  "warm page cache" only at >= 99.9%. `--cold` runs `sudo purge` instead (macOS).
  `ultrafine_index_mmap` ranks by cosine on every corpus, `1M_128d_sift` (L2) included.
- `churn_compact`: per ultrafine fsync policy (`batched`, `every_op`), 10k mixed ops on 50k x 384d
  (more 2k-op waves until `--churn-min-s` seconds), then `compact()` under an open-loop reader
  (1T every 2 ms, latency from the scheduled time); competitor single-row deletes.
- `reader_stalls`: open-loop reader latency while writes sync and while `compact()` runs.
- `certificate_histogram`: certificate counters of `VerifiedIndex.search_batch` per corpus.
- `dimensions_and_mmr`: latency and RAM over dims 6..3072 (50k random unit rows), native MMR vs
  NumPy post-hoc MMR.

`--only SECTION` updates that section of the existing JSON (its provenance under
`section_provenance`); `--only filter-cliff` also writes `v3_filter_cliff.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from harness import data, metrics, pagecache
from harness.adapters import Engine
from harness.provenance import BENCH, DURABILITY, WRITE_POLICY, write_result
from harness.runner import log, measure, reference, row, take_skipped, want
from harness.types import Cond, Dataset, Filter, Payload, QuerySet

OUT = "v2_standalone_systems.json"
K = 10
SECTIONS = ("filter_selectivity_cliff", "cold_start_mmap", "churn_compact", "reader_stalls",
            "certificate_histogram", "dimensions_and_mmr")
ONLY = {"filter-cliff": "filter_selectivity_cliff", "cold-start": "cold_start_mmap", "churn": "churn_compact",
        "reader-stalls": "reader_stalls"}
TENANTS = ("acme", "globex", "initech", "umbrella", "soylent")
CATS = ("cs.LG", "cs.CL", "cs.CV", "stat.ML")
CLIFF = (0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0)


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--only", choices=sorted(ONLY), default=None)
    for name in ONLY:  # spellings the cloud runner and older notes use
        ap.add_argument(f"--only-{name}", dest="only", action="store_const", const=name, help=argparse.SUPPRESS)
    ap.add_argument("--cold", action="store_true", help="sudo purge before each fresh-process open (macOS)")
    ap.add_argument("--cold-corpora", default="", help="comma-separated: 100k_384d,100k_1536d,1M_128d_sift")
    ap.add_argument("--cold-runs", type=int, default=3, help="fresh-process opens per engine (3-5)")
    ap.add_argument("--churn-min-s", type=float, default=3.0, help="minimum churn duration per policy")
    ap.add_argument("--cold-worker", nargs=4, metavar=("ENGINE", "PATH", "QUERIES", "N"), help=argparse.SUPPRESS)


def lat_stats(fn: Callable[[int], object], n: int) -> dict[str, float]:
    """`fn(i)` for i < n untimed, then timed: latency percentiles in ms."""
    for i in range(n):
        fn(i)
    lats = []
    for i in range(n):
        t0 = time.perf_counter()
        fn(i)
        lats.append((time.perf_counter() - t0) * 1e3)
    return metrics.latency_stats(lats)


# --- filter cliff -------------------------------------------------------------------------------


def cliff_dataset() -> tuple[Dataset, list[Filter]]:
    base = data.npz("arxiv768_100k")
    i = np.arange(base.n)
    month, day = i % 12 + 1, i % 28 + 1
    pl: list[Payload] = [{"bucket": int(i[j] % 1000), "tenant": TENANTS[j % 5], "category": CATS[j % 4],
           "created_at": f"2024-{month[j]:02d}-{day[j]:02d}T12:00:00Z", "created_ts": int(20240000 + month[j] * 100 + day[j])}
          for j in range(base.n)]
    ds = Dataset("arxiv768_100k", base.D, base.Q, "cosine", pl)
    bucket, ts = i % 1000, 20240000 + month * 100 + day
    tenant_ok = np.isin(np.asarray(TENANTS)[i % 5], TENANTS[:3])
    cat_ok = np.isin(np.asarray(CATS)[i % 4], CATS)
    fs = []
    for pct in CLIFF:
        if pct >= 100.0:
            fs.append(Filter(f"{pct}%"))
            continue
        cut = int(round(pct * 10))
        ok = (bucket < cut) & (ts >= 20240101) & (tenant_ok | cat_ok)
        fs.append(Filter(f"{pct}%", np.flatnonzero(ok).astype(np.int64),
                         (Cond("bucket", "lt", cut), Cond("created_at", "gte", "2024-01-01T00:00:00Z")),
                         (Cond("tenant", "in", TENANTS[:3]), Cond("category", "in", CATS))))
    return ds, fs


def cliff_engines(a: Any, ds: Dataset, cores: int, tmp: Path, srv: Any, pg: Any) -> list[Engine[Any]]:
    from harness.adapters import uf

    idx: dict[str, uf.PayloadKind] = {"bucket": "integer", "created_at": "datetime", "tenant": "keyword", "category": "keyword"}
    st, b = uf.build_store(ds, tmp / "uf_filter_store", idx)
    out: list[Engine[Any]] = [uf.Store(st, f"ultrafine VerifiedStore ({cores}T)", b, cores, 1 if cores == 1 else None)]
    if want(a, "FAISS", family=True):
        from harness.adapters import faiss_ as fa

        fl, fb = fa.flat(ds)
        h, hb = fa.hnsw(ds, "hnsw_ip_m32_efc128_arxiv768_100k", cores)
        out.append(fa.Faiss(fl, "FAISS IndexFlatIP + IDSelector", fb, ds, cores, "exact_fp32", "Exact FP32",
                            reads="scan", selector="array"))
        out += [fa.Faiss(h, f"FAISS HNSW + IDSelector (efS={ef})", hb, ds, cores, "ann", "No (ANN)", ef=ef)
                for ef in (64, 128)]
    num = {"bucket": "integer", "created_ts": "integer", "tenant": "keyword", "category": "keyword"}
    if srv is not None:
        from harness.adapters import qdrant_ as qd

        qb, state = qd.collection(srv, ds, "filter_cliff_100k", cores, num)
        print(f"  [qdrant ready] {state}", flush=True)
        out += [qd.ServerEngine(srv, "filter_cliff_100k", "Qdrant 1.20 HNSW+INT8 (3x)", qb, state),
                qd.ServerEngine(srv, "filter_cliff_100k", "Qdrant 1.20 exact=True (FP32)", qb, state, exact=True)]
    if want(a, "Qdrant Edge", family=True):
        from harness.adapters import qdrant_ as qd

        shard, eb, segs = qd.edge_shard(ds, "filter_cliff_100k_edge", cores, num)
        out += [qd.EdgeEngine(shard, "Qdrant Edge HNSW+INT8 (3x)", eb, cores, segs),
                qd.EdgeEngine(shard, "Qdrant Edge exact (FP32)", eb, cores, segs, exact=True)]
    if pg is not None:
        from harness.adapters import pg as pgv

        cols = ("bucket", "created_ts", "tenant", "category")
        be = pgv.table(pg, ds, "items_fc_exact", "pg_systems_fc_exact", cores, cols, hnsw=False)
        bh = pgv.table(pg, ds, "items_fc_hnsw", "pg_systems_fc_hnsw", cores, cols)
        # Exact: the planner's choice (B-tree / bitmap scan + sort) on a table without HNSW.
        out += [pgv.PgEngine(pg, "items_fc_exact", ds, "pgvector exact (FP32)", be, "exact_fp32", "Exact FP32", "", {}),
                pgv.PgEngine(pg, "items_fc_hnsw", ds, "pgvector HNSW (efS=128, iterative)", bh, "ann", "No (ANN)", "",
                             {"hnsw.ef_search": "128", "hnsw.iterative_scan": "strict_order"})]
    if want(a, "LanceDB", family=True):
        from harness.adapters import lance

        def ann(t: Any) -> None:
            t.create_index(metric="cosine", index_type="IVF_HNSW_SQ", num_partitions=16, m=32, ef_construction=128)

        db, lb = lance.db(ds, "filter_cliff_100k", cores, {"docs_flat": lambda t: None, "docs_ann": ann},
                          {"bucket": "BTREE", "created_at": "BTREE", "tenant": "BITMAP", "category": "BITMAP"})
        out += [lance.Lance(db.open_table("docs_flat"), "LanceDB Flat (SQL prefilter)", lb, "exact_fp32", "Exact FP32",
                            reads="scan"),
                lance.Lance(db.open_table("docs_ann"), "LanceDB IVF_HNSW_SQ (prefilter)", lb, "ann", "No (ANN)",
                            lambda q: q.distance_type("cosine").nprobes(8).refine_factor(3))]
    if want(a, "Chroma", family=True):
        from harness.adapters import chroma

        col, cb = chroma.collection(ds, "filter_cliff_100k", cores)
        out.append(chroma.Chroma(col, "Chroma 1.5 HNSW (where)", cb, cores))
    return out


def filter_cliff(a: Any, cores: int, tmp: Path, srv: Any, pg: Any) -> list[dict[str, Any]]:
    ds, fs = cliff_dataset()
    print(f"\n== filter cliff: {ds.n:,} x {ds.dim}d, q={len(ds.Q)}, k={K}", flush=True)
    ref = reference(ds, QuerySet.tiled(ds.Q), K, fs)
    rows: list[dict[str, Any]] = []

    def go(eng: Engine[Any], r: Any) -> None:
        if not want(a, eng.label):
            return
        for flt, pct in zip(fs, CLIFF, strict=True):
            for t, _ in measure(eng, r, flt, callers=a.callers, cores=cores):
                rr = row(eng, t, flt, selectivity_pct=pct)
                rows.append(rr)
                log(rr)

    for eng in cliff_engines(a, ds, cores, tmp, srv, pg):
        go(eng, ref)
    if want(a, "sqlite-vec", family=True):
        from harness.adapters import sqlite

        conn, sb = sqlite.build(ds, tmp / "sqlite_filter.db", ("bucket", "tenant", "category", "created_at"))
        # An exact scan of 100k rows per query: 25 queries.
        go(sqlite.SqliteVec(conn, "sqlite-vec (vec0 metadata, exact)", sb), reference(ds, QuerySet.tiled(ds.Q[:25]), K, fs))
        conn.close()
    return rows


# --- fresh-process open -------------------------------------------------------------------------


def _open(engine: str, path: str, cores: int) -> Callable[[np.ndarray], object]:
    if engine == "ultrafine_store_mmap":
        from ultrafine_vec import VerifiedStore

        st = VerifiedStore.load(path, mmap=True, durability="manual")
        return lambda q: st.search(q, k=K, threads=None)
    if engine == "ultrafine_index_mmap":
        from ultrafine_vec import VerifiedIndex

        ix = VerifiedIndex.load(path, mmap=True)
        return lambda q: ix.search(q, k=K, threads=None)
    if engine in ("faiss_mmap", "faiss_ram"):
        import faiss

        # IO_FLAG_MMAP alone still copies the code arrays into RAM; IO_FLAG_MMAP_IFC maps them.
        fi = faiss.read_index(path, faiss.IO_FLAG_MMAP_IFC | faiss.IO_FLAG_READ_ONLY if engine == "faiss_mmap" else 0)
        return lambda q: fi.search(q[None, :], K)
    if engine == "lancedb":
        import lancedb

        tbl = lancedb.connect(path).open_table("docs")
        return lambda q: tbl.search(q).limit(K).select(["id"]).to_list()
    if engine == "chromadb":
        import chromadb

        col = chromadb.PersistentClient(path=path).get_collection("docs")
        return lambda q: col.query(query_embeddings=[q.tolist()], n_results=K, include=[])
    if engine in ("zvec_mmap", "zvec_ram"):
        import zvec

        from harness.adapters import zvec_ as zv

        zv.init(cores)
        zc = zv.open_collection(Path(path), engine == "zvec_mmap")
        return lambda q: zc.query(zvec.Query(field_name=zv.FIELD, vector=q), topk=K, output_fields=[])
    raise ValueError(engine)


def cold_worker(engine: str, path: str, queries: str, n: int, cores: int) -> dict[str, Any]:
    Q = np.load(queries, allow_pickle=False)
    n = min(n, 200) if engine in ("lancedb", "chromadb") else n
    distinct = min(n, len(Q))
    base, sb = metrics.rss_mb(), metrics.rss_split_mb()
    t0 = time.perf_counter()
    search = _open(engine, path, cores)
    load_ms = (time.perf_counter() - t0) * 1e3
    loaded, sl = metrics.rss_mb(), metrics.rss_split_mb()
    t1 = time.perf_counter()
    search(Q[0])
    first_ms = (time.perf_counter() - t1) * 1e3
    s1 = metrics.rss_split_mb()
    for i in range(distinct):
        search(Q[i])
    sd = metrics.rss_split_mb()
    for i in range(distinct, n):
        search(Q[i % len(Q)])
    after, sa = metrics.rss_mb(), metrics.rss_split_mb()
    r: dict[str, Any] = {"engine": engine, "load_ms": load_ms, "first_q_ms": first_ms, "rss_base_mb": base,
                         "rss_after_load_mb": loaded, "rss_after_queries_mb": after,
                         "rss_delta_load_mb": max(0.0, loaded - base), "rss_delta_queries_mb": max(0.0, after - loaded),
                         "calls": n + 1, "distinct_queries": distinct}
    for kind in ("anon", "file"):
        b0, b1 = sb[kind], sa[kind]
        if b0 is not None and b1 is not None:
            r[f"rss_{kind}_after_queries_mb"], r[f"rss_{kind}_delta_mb"] = b1, b1 - b0
        for when, s in (("load", sl), ("1q", s1), (f"{distinct}q", sd)):
            if b0 is not None and (v := s[kind]) is not None:
                r[f"rss_{kind}_delta_{when}_mb"] = v - b0
    return r


def cold_corpora() -> list[tuple[str, Callable[[], Dataset], bool]]:
    def sci100k() -> Dataset:
        s = data.npz(data.SCIFACT, 100)
        D = np.ascontiguousarray(s.D[np.random.default_rng(7).integers(0, s.n, size=100_000)])
        return Dataset("100k_384d", D, s.Q, "cosine")

    return [("100k_384d", sci100k, True),
            ("100k_1536d", lambda: data.npz("dbpedia1536_100k", label="100k_1536d"), True),
            ("1M_128d_sift", lambda: data.sift(100, label="1M_128d_sift"), False)]


def cold_start(a: Any, cores: int, tmp: Path) -> list[dict[str, Any]]:
    print(f"\n== fresh-process open ({'cold: purged' if a.cold else 'files read before each run'}, {a.cold_runs} runs per engine)", flush=True)
    only = {c for c in a.cold_corpora.split(",") if c}
    rows: list[dict[str, Any]] = []
    comp = not a.self_only
    for label, load, with_chroma in cold_corpora():
        if only and label not in only:
            continue
        ds = load()
        work = tmp / f"cold_{label}"
        work.mkdir(parents=True, exist_ok=True)
        q_npy = work / "queries.npy"
        np.save(q_npy, ds.Q)
        from ultrafine_vec import VerifiedIndex, VerifiedStore

        st = VerifiedStore(name=label, dim=ds.dim, metric=ds.metric)
        for s in range(0, ds.n, 50_000):
            st.upsert(ds.D[s : s + 50_000], ids=range(s, min(ds.n, s + 50_000)))
        st.save(str(work / "uf_store"))
        del st
        engines: list[tuple[str, Path]] = [("ultrafine_store_mmap", work / "uf_store")]
        VerifiedIndex.from_numpy(ds.D).save(str(work / "uf_index"))
        engines.append(("ultrafine_index_mmap", work / "uf_index"))
        if comp:
            static = static_artifacts(ds, label, cores, with_chroma)
            engines += [("faiss_mmap", static / "faiss.index"), ("faiss_ram", static / "faiss.index"),
                        ("lancedb", static / "lance")]
            if with_chroma:
                engines.append(("chromadb", static / "chroma"))
            from harness.adapters import zvec_ as zv

            for eng, mm in (("zvec_mmap", True), ("zvec_ram", False)):
                zc, zpath, _ = zv.collection(ds, f"cold_{label}", "flat", cores, mmap=mm)
                zc.close()
                engines.append((eng, zpath))
        gc.collect()
        for eng, path in engines:
            cmd = [sys.executable, str(BENCH / "run.py"), "systems", "--cores", str(cores),
                   "--cold-worker", eng, str(path), str(q_npy), "1000"]
            runs = []
            cached = []
            for _ in range(a.cold_runs):
                if a.cold:
                    subprocess.run(["sudo", "purge"], check=True)
                else:
                    pagecache.warm(path)
                cached.append(pagecache.resident_pct(path))
                runs.append(json.loads(subprocess.check_output(cmd, text=True).strip().splitlines()[-1]))
            runs.sort(key=lambda r: r["load_ms"])
            res = runs[len(runs) // 2]  # median by load time: the first open after a build pays write-back
            pct = min(cached)
            page = "cold: purged" if a.cold else "warm page cache" if pct >= 99.9 else f"partly cached ({pct:.1f}%)"
            fq = sorted(r["first_q_ms"] for r in runs)
            res.update(runs=len(runs), load_ms_min=runs[0]["load_ms"], load_ms_max=runs[-1]["load_ms"],
                       load_ms_mean=statistics.fmean(r["load_ms"] for r in runs),
                       first_q_ms_min=fq[0], first_q_ms_max=fq[-1], first_q_ms_mean=statistics.fmean(fq),
                       page_cache=page, cached_pct=pct, corpus=label, n_docs=ds.n, dim=ds.dim)
            rows.append(res)
            split = " / ".join(f"{res[k]:.1f}" if k in res else "n/a" for k in
                               ("rss_anon_delta_mb", "rss_file_delta_1q_mb", f"rss_file_delta_{res['distinct_queries']}q_mb"))
            print(f"  {label:12s} | {eng:22s} | load {res['load_ms']:7.1f} ms [{res['load_ms_min']:.1f}-{res['load_ms_max']:.1f}] "
                  f"| 1st q {res['first_q_ms']:6.2f} ms | RSS +{res['rss_delta_load_mb']:.1f} / +{res['rss_delta_queries_mb']:.1f} MB "
                  f"| anon / file 1q / file {res['distinct_queries']}q: {split} MB | cached {pct:.1f}%",
                  flush=True)
        shutil.rmtree(work, ignore_errors=True)
    return rows


def static_artifacts(ds: Dataset, label: str, cores: int, with_chroma: bool) -> Path:
    """FAISS Flat file, LanceDB table and (`with_chroma`) a Chroma HNSW, cached per library versions."""
    import chromadb
    import faiss
    import lancedb

    from harness import cache

    def build(d: Path) -> None:
        import pyarrow as pa

        fi = faiss.IndexFlatIP(ds.dim) if ds.metric == "cosine" else faiss.IndexFlatL2(ds.dim)
        fi.add(ds.D)
        faiss.write_index(fi, str(d / "faiss.index"))
        lancedb.connect(str(d / "lance")).create_table("docs", data=pa.table({
            "id": pa.array(np.arange(ds.n, dtype=np.int64)),
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(ds.D.reshape(-1), type=pa.float32()), ds.dim)}), mode="overwrite")
        if with_chroma:
            col = chromadb.PersistentClient(path=str(d / "chroma")).create_collection(
                "docs", metadata={"hnsw:space": "ip", "hnsw:M": 32, "hnsw:construction_ef": 64, "hnsw:num_threads": cores})
            for s in range(0, ds.n, 5000):
                col.add(ids=[str(i) for i in range(s, min(ds.n, s + 5000))], embeddings=ds.D[s : s + 5000].tolist())

    key = f"cold_{label}_l{lancedb.__version__}_c{chromadb.__version__}_f{faiss.__version__}"
    return cache.dir_cached(key, build, build_threads=cores)[0]


# --- churn, reader stalls -----------------------------------------------------------------------


def churn_corpus() -> tuple[np.ndarray, np.ndarray]:
    s = data.npz(data.SCIFACT)
    return np.ascontiguousarray(s.D[np.random.default_rng(42).integers(0, s.n, size=50_000)]), s.Q


Policy = Literal["every_op", "group_commit", "batched", "none"]


def _store(D: np.ndarray, d: Path, policy: Policy) -> Any:
    from ultrafine_vec import VerifiedStore

    st = VerifiedStore(name="churn", dim=D.shape[1], metric="cosine")
    st.upsert(D, ids=range(len(D)))
    st.save(str(d))
    del st
    return VerifiedStore.load(str(d), mmap=True, fsync_policy=policy)


class Reader:
    """Open-loop 1T reader: a search scheduled every `interval_s`; samples are (scheduled, sent, done)."""

    def __init__(self, st: Any, Q: np.ndarray, interval_s: float) -> None:
        self.st, self.Q, self.dt = st, Q, interval_s
        self.samples: list[tuple[float, float, float]] = []
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        t_next, i = time.perf_counter(), 0
        while not self.stop.is_set():
            now = time.perf_counter()
            if now < t_next:
                time.sleep(t_next - now)
                continue
            t_send = time.perf_counter()
            self.st.search(self.Q[i % len(self.Q)], k=K, threads=1)
            self.samples.append((t_next, t_send, time.perf_counter()))
            t_next += self.dt
            i += 1

    def __enter__(self) -> Reader:
        self.th.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.th.join()


def _pct(xs: Sequence[float]) -> dict[str, float]:
    x = np.asarray(xs if len(xs) else [np.nan])
    return {"p50_ms": float(np.percentile(x, 50)), "p99_ms": float(np.percentile(x, 99)), "max_ms": float(x.max())}


def churn(a: Any, cores: int, tmp: Path, srv: Any) -> dict[str, Any]:
    D, Q = churn_corpus()
    n, dim = D.shape
    print(f"\n== churn & compact() ({n:,} x {dim}d, >= 10k mixed ops and >= {a.churn_min_s:g} s per policy)", flush=True)
    per: dict[str, Any] = {}
    policies: tuple[Policy, ...] = (WRITE_POLICY, "every_op")
    for policy in policies:
        rng = np.random.default_rng(2026)
        d = tmp / "churn_uf"
        st = _store(D, d, policy)
        deleted = 0

        def probe(label: str) -> dict[str, Any]:
            s = lat_stats(lambda i: st.search(Q[i % len(Q)], k=K, threads=None), 50)
            info = st.info()
            return {"stage": label, "live": info["count"], "tombstones": info["tombstones"], **s}

        checkpoints = [probe("0% initial")]
        ops: dict[str, list[float]] = {"search": [], "upsert": [], "update": [], "delete": []}
        t_start, wave = time.perf_counter(), 0
        # 2k-op waves: 50% search, 25% upsert overwrite, 15% update, 10% delete of distinct ids.
        while wave < 5 or time.perf_counter() - t_start < a.churn_min_s:
            for j in range(2000):
                r = j % 20
                t0 = time.perf_counter()
                if r < 10:
                    st.search(Q[(wave * 2000 + j) % len(Q)], k=K, threads=None)
                    op = "search"
                elif r < 15:
                    st.upsert(D[int(rng.integers(0, n))][None, :], ids=[int(rng.integers(0, n))])
                    op = "upsert"
                elif r < 18:
                    st.update(int(rng.integers(0, n)), vector=D[int(rng.integers(0, n))], payload={"wave": wave})
                    op = "update"
                else:
                    st.delete([n - 1 - deleted])
                    deleted += 1
                    op = "delete"
                ops[op].append((time.perf_counter() - t0) * 1e3)
            wave += 1
            checkpoints.append(probe(f"wave_{wave}"))
        churn_s = time.perf_counter() - t_start
        with Reader(st, Q, 0.002) as rd:
            time.sleep(0.05)
            t0 = time.perf_counter()
            st.compact()
            t1 = time.perf_counter()
        win = [(dn - sch) * 1e3 for sch, _, dn in rd.samples if sch < t1 and dn > t0]
        compact_reader = {"n": len(win), **(metrics.latency_stats(win) if win else {}), "max_ms": max(win) if win else None}
        checkpoints.append(probe("post_compact"))
        st.close()
        del st
        shutil.rmtree(d, ignore_errors=True)
        per[policy] = {"durability": DURABILITY[f"ultrafine {policy}"], "checkpoints": checkpoints, "waves": wave,
                       "churn_s": churn_s, "compact_ms": (t1 - t0) * 1e3, "compact_reader": compact_reader,
                       "op_latencies": {k: metrics.latency_stats(v) for k, v in ops.items()}}
        print(f"  {policy:9s} | {wave} waves in {churn_s:.1f} s | compact {(t1 - t0) * 1e3:.1f} ms | reader during compact "
              f"n={len(win)} p99={compact_reader.get('p99_ms', float('nan')):.3f} ms", flush=True)
    if a.self_only:
        return {"ultrafine": per, "competitor_deletes": [], "durability": {}}
    return {"ultrafine": per, "competitor_deletes": competitor_deletes(D, cores, tmp, srv),
            "durability": {k: v for k, v in DURABILITY.items() if not k.startswith("ultrafine")}}


def competitor_deletes(D: np.ndarray, cores: int, tmp: Path, srv: Any) -> list[dict[str, Any]]:
    """100 single-row deletes per engine (FAISS HNSW has no delete: one full rebuild)."""
    import faiss

    n, dim = D.shape
    out: list[dict[str, Any]] = []

    def time_each(fn: Callable[[int], object]) -> dict[str, float]:
        lats = []
        for i in range(100):
            t0 = time.perf_counter()
            fn(i)
            lats.append((time.perf_counter() - t0) * 1e3)
        return metrics.latency_stats(lats)

    f = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    f.add_with_ids(D, np.arange(n, dtype=np.int64))
    out.append({"engine": "FAISS IndexIDMap2(FlatIP) delete", **time_each(lambda i: f.remove_ids(faiss.IDSelectorBatch(np.array([i], dtype=np.int64))))})
    t0 = time.perf_counter()
    h = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    h.hnsw.efConstruction = 64
    h.add(D[1:])
    ms = (time.perf_counter() - t0) * 1e3
    out.append({"engine": "FAISS HNSW delete (full rebuild)", "mean_ms": ms, "p50_ms": ms, "p99_ms": ms})
    if srv is not None:
        from qdrant_client import models

        from harness.adapters import qdrant_ as qd

        c, col = srv.client, "churn_50k"
        if c.collection_exists(col):
            c.delete_collection(col)
        c.create_collection(col, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        for s in range(0, n, 2500):
            c.upload_collection(col, vectors=D[s : s + 2500], ids=list(range(s, min(n, s + 2500))), parallel=1)
        qd.wait_ready(c, col)
        out.append({"engine": "Qdrant 1.20 delete (gRPC)",
                    **time_each(lambda i: c.delete(col, points_selector=models.PointIdsList(points=[i])))})
        c.delete_collection(col)
    import chromadb

    cc = chromadb.PersistentClient(path=str(tmp / "churn_chroma"))
    cco = cc.create_collection("churn", metadata={"hnsw:num_threads": cores})
    for s in range(0, n, 5000):
        cco.add(ids=[str(i) for i in range(s, min(n, s + 5000))], embeddings=D[s : s + 5000].tolist())
    out.append({"engine": "Chroma 1.5 delete", **time_each(lambda i: cco.delete(ids=[str(i)]))})
    shutil.rmtree(tmp / "churn_chroma", ignore_errors=True)
    for r in out:
        print(f"  [competitor] {r['engine']:36s} | p50 {r['p50_ms']:7.3f} p99 {r['p99_ms']:7.3f} ms", flush=True)
    return out


def reader_stalls(tmp: Path, interval_ms: float = 2.0, write_interval_ms: float = 1.0, n_writes: int = 1000) -> list[dict[str, Any]]:
    """Per fsync policy, an open-loop reader through phases `steady` (1 s, no writes), `writes`
    (`n_writes` single-record upserts / deletes scheduled every `write_interval_ms`), `settle`
    (0.5 s), `compact` and `post` (0.5 s). `lat` is scheduled send to done (includes waiting
    behind the store lock), `svc` actual send to done."""
    D, Q = churn_corpus()
    n = len(D)
    print(f"\n== reader latency under writes & compact() ({n:,} x {D.shape[1]}d)", flush=True)
    rows = []
    policies: tuple[Policy, ...] = (WRITE_POLICY, "group_commit", "every_op")
    for policy in policies:
        d = tmp / f"stall_{policy}"
        st = _store(D, d, policy)
        for i in range(len(Q)):
            st.search(Q[i], k=K, threads=1)
        rng = np.random.default_rng(2026)
        marks: list[tuple[float, str]] = []
        writes = []
        with Reader(st, Q, interval_ms / 1e3) as rd:
            marks.append((time.perf_counter(), "steady"))
            time.sleep(1.0)
            t_w = time.perf_counter()
            marks.append((t_w, "writes"))
            for j in range(n_writes):
                t_sched = t_w + j * write_interval_ms / 1e3
                if (wait := t_sched - time.perf_counter()) > 0:
                    time.sleep(wait)
                t_send = time.perf_counter()
                if j % 3 == 2:
                    st.delete([n - 1 - j // 3])
                else:
                    st.upsert(D[int(rng.integers(0, n))][None, :], ids=[int(rng.integers(0, n // 2))])
                writes.append((t_sched, t_send, time.perf_counter()))
            marks.append((time.perf_counter(), "settle"))
            time.sleep(0.5)
            marks.append((time.perf_counter(), "compact"))
            t0 = time.perf_counter()
            st.compact()
            compact_ms = (time.perf_counter() - t0) * 1e3
            marks.append((time.perf_counter(), "post"))
            time.sleep(0.5)
        st.close()
        del st
        shutil.rmtree(d, ignore_errors=True)
        lat: dict[str, list[float]] = {m: [] for _, m in marks}
        svc: dict[str, list[float]] = {m: [] for _, m in marks}
        for sch, sent, done in rd.samples:
            ph = [m for tm, m in marks if sch >= tm][-1] if sch >= marks[0][0] else marks[0][1]
            lat[ph].append((done - sch) * 1e3)
            svc[ph].append((done - sent) * 1e3)
        r: dict[str, Any] = {"policy": policy, "durability": DURABILITY.get(f"ultrafine {policy}", policy),
             "reader_interval_ms": interval_ms, "write_interval_ms": write_interval_ms, "n_writes": n_writes,
             "writes_wall_ms": (marks[2][0] - marks[1][0]) * 1e3, "compact_ms": compact_ms,
             "write_lat": _pct([(dn - s) * 1e3 for s, _, dn in writes]), "write_svc": _pct([(dn - t) * 1e3 for _, t, dn in writes]),
             "phases": {m: {"n": len(lat[m]), "lat": _pct(lat[m]), "svc": _pct(svc[m])} for m in lat}}
        rows.append(r)
        print(f"  {policy:12s} | writes {r['writes_wall_ms']:7.1f} ms | compact {compact_ms:6.1f} ms | "
              + " ".join(f"{m} p99 {v['lat']['p99_ms']:.3f}" for m, v in r["phases"].items()), flush=True)
    return rows


# --- certificates, dimensions, MMR --------------------------------------------------------------


def certificate_histogram(tmp: Path) -> list[dict[str, Any]]:
    from ultrafine_vec import VerifiedIndex

    rows = []
    for name, npz, q in (("scifact_384d", data.SCIFACT, 300), ("nfcorpus_384d", "nfcorpus__BAAI__bge-small-en-v1.5", 323),
                         ("arxiv_100k_768d", "arxiv768_100k", 100), ("dbpedia_100k_1536d", "dbpedia1536_100k", 100)):
        ds = data.npz(npz, q)
        pad = (ds.dim + 31) // 32 * 32
        ix = VerifiedIndex.from_numpy(ds.D, mmap_path=str(tmp / f"hist_{name}.bin"))
        _, _, certs = ix.search_batch(ds.Q, k=K, threads=None)
        reads = np.array([c.exact_reads_performed for c in certs])
        r = {"dataset": name, "n_docs": ds.n, "dim": ds.dim, "n_queries": len(ds.Q), "ordered": True,
             "sure_winners_mean": float(np.mean([c.sure_winners_count for c in certs])),
             "boundary_mean": float(np.mean([c.boundary_rescore_count for c in certs])),
             "exact_reads_mean": float(reads.mean()), "exact_reads_median": float(np.median(reads)),
             "exact_reads_p95": float(np.percentile(reads, 95)), "exact_reads_max": int(reads.max()),
             "boundary_empty_pct": float(np.mean([c.boundary_empty for c in certs]) * 100),
             "pruning_rate_pct": float((1 - reads.mean() / ds.n) * 100),
             "disk_bytes_per_q_uf": float(reads.mean()) * pad * 2.0, "disk_bytes_per_q_3x_fp32": 30.0 * ds.dim * 4,
             "disk_bytes_per_q_full_fp32": float(ds.n) * ds.dim * 4}
        rows.append(r)
        print(f"  {name:18s} | reads mean {r['exact_reads_mean']:6.2f} p95 {r['exact_reads_p95']:6.1f} | "
              f"boundary empty {r['boundary_empty_pct']:5.1f}%", flush=True)
        del ix
    return rows


def dims_and_mmr() -> dict[str, Any]:
    from ultrafine_vec import VerifiedIndex, VerifiedStore

    rng = np.random.default_rng(123)
    dim_rows = []
    for dim in (6, 31, 32, 33, 384, 385, 1024, 1536, 3072):
        raw = rng.standard_normal((50_100, dim)).astype(np.float32)
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)
        D, Q = np.ascontiguousarray(raw[:50_000]), np.ascontiguousarray(raw[50_000:])
        t0 = time.perf_counter()
        ix = VerifiedIndex.from_numpy(D)
        build_ms = (time.perf_counter() - t0) * 1e3
        s = lat_stats(lambda i: ix.search(Q[i], k=K, threads=None), len(Q))
        dim_rows.append({"dim": dim, "padded_dim": ix.padded_dim, "ram_mb": ix.quantized_ram_bytes / 1e6,
                         "fp32_ram_mb": D.nbytes / 1e6, "build_ms": build_ms, **s})
        print(f"  dim={dim:4d} pad={ix.padded_dim:4d} | p50 {s['p50_ms']:.3f} p99 {s['p99_ms']:.3f} ms", flush=True)
    ax = data.npz("arxiv768_100k")
    D50 = np.ascontiguousarray(ax.D[:50_000])
    st = VerifiedStore(name="mmr_50k", dim=ax.dim, metric="cosine")
    for s0 in range(0, 50_000, 25_000):
        st.upsert(D50[s0 : s0 + 25_000], ids=range(s0, s0 + 25_000))

    def py_mmr(q: np.ndarray, k: int = 10, fetch_k: int = 40, lam: float = 0.5) -> list[int]:
        """LangChain's `maximal_marginal_relevance` loop over the top `fetch_k`."""
        hits, _ = st.search(q, k=fetch_k, threads=None)
        ids = [int(h["id"]) for h in hits]
        E = D50[np.array(ids, dtype=np.int64)]
        sim, pair = E @ q, E @ E.T
        sel = [int(np.argmax(sim))]
        rest = [i for i in range(len(ids)) if i != sel[0]]
        while len(sel) < min(k, len(ids)) and rest:
            best = max(rest, key=lambda p: lam * float(sim[p]) - (1 - lam) * float(np.max(pair[p, sel])))
            sel.append(best)
            rest.remove(best)
        return [ids[i] for i in sel]

    mmr = {"rust_search_mmr": lat_stats(lambda i: st.search_mmr(ax.Q[i], k=K, fetch_k=40, lambda_mult=0.5, threads=None), len(ax.Q)),
           "python_posthoc_mmr": lat_stats(lambda i: py_mmr(ax.Q[i]), len(ax.Q))}
    print(f"  MMR 50k x 768d: native p50 {mmr['rust_search_mmr']['p50_ms']:.3f} ms, "
          f"NumPy p50 {mmr['python_posthoc_mmr']['p50_ms']:.3f} ms", flush=True)
    return {"dimensions": dim_rows, "mmr": mmr}


# --- main ---------------------------------------------------------------------------------------


def main(a: Any, cores: int, desc: str) -> int:
    if a.cold_worker:
        eng, path, queries, n = a.cold_worker
        print(json.dumps(cold_worker(eng, path, queries, int(n), cores)))
        return 0
    only = ONLY.get(a.only) if a.only else None
    run = set(SECTIONS) if only is None else {only}
    srv = pg = None
    if not a.self_only and {"filter_selectivity_cliff", "churn_compact"} & run and want(a, "Qdrant 1.20", family=True):
        from harness.adapters import qdrant_ as qd

        srv = qd.Server(cores, 16335, 16336, storage=qd.storage_dir("systems"))
    if not a.self_only and "filter_selectivity_cliff" in run and want(a, "pgvector", family=True):
        from harness.adapters import pg as pgv

        pg = pgv.Postgres("systems", cores)
    out: dict[str, Any] = {}
    try:
        with tempfile.TemporaryDirectory(prefix="uf_sys_") as td:
            tmp = Path(td)
            if "filter_selectivity_cliff" in run:
                out["filter_selectivity_cliff"] = filter_cliff(a, cores, tmp, srv, pg)
                out["filter_cliff_skipped_ineligible"] = take_skipped()
                if pg is not None:
                    pg.stop()
                    pg = None
            if "cold_start_mmap" in run:
                out["cold_start_mmap"] = cold_start(a, cores, tmp)
            if "churn_compact" in run:
                out["churn_compact"] = churn(a, cores, tmp, srv)
            if "reader_stalls" in run:
                out["reader_stalls"] = reader_stalls(tmp)
            if "certificate_histogram" in run:
                out["certificate_histogram"] = certificate_histogram(tmp)
            if "dimensions_and_mmr" in run:
                out["dimensions_and_mmr"] = dims_and_mmr()
    finally:
        if pg is not None:
            pg.stop()
        if srv is not None:
            srv.stop()
    write_result(OUT, out, cores, desc, sections=tuple(out), update=only is not None)
    if only == "filter_selectivity_cliff":
        write_result("v3_filter_cliff.json", {"version": "v0.3.0-payload-indexed", **out}, cores, desc, sections=tuple(out))
    rows = out.get("filter_selectivity_cliff", [])
    return 0 if all(r["contract_ok"] for r in rows) else 1

