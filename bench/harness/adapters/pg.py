"""pgvector on a local Postgres (bench/cache/pg, built by bench/cloud/setup_stage4.sh): one backend
plus `cores - 1` parallel workers, JIT off, default durability, Unix socket only. Vectors are
stored inline (STORAGE PLAIN). Tables persist under bench/cache/idx/pg_<name> across budgets.

Before timing a configuration, `activate` applies its session settings, checks the EXPLAIN plan
(sequential scan for exact, the HNSW index for ANN) and leaves the untimed pass to the runner.
Statements run unprepared: psycopg prepares after 5 executions, and a plan prepared under
`enable_indexscan = off` survives `RESET`, so a later HNSW pass would keep the sequential scan.
"""

from __future__ import annotations

import atexit
import json
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import cache
from ..provenance import CACHE
from ..types import F32, BuildInfo, Capabilities, Dataset, Exactness, Filter
from . import Engine

PG_DIR = CACHE / "pg"
OPS = {"cosine": ("vector_cosine_ops", "<=>"), "l2": ("vector_l2_ops", "<->"), "dot": ("vector_ip_ops", "<#>")}


class Postgres:
    def __init__(self, name: str, cores: int, shared_buffers: str = "4GB") -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        pg_bin = PG_DIR / "bin"
        if not (pg_bin / "postgres").exists():
            raise FileNotFoundError(f"Postgres not built at {PG_DIR} (bench/cloud/setup_stage4.sh builds it)")
        data = cache.INDEX_CACHE / f"pg_{name}"
        data.parent.mkdir(parents=True, exist_ok=True)
        sock = Path(tempfile.mkdtemp(prefix="pg", dir="/tmp"))  # socket paths are limited to ~100 bytes
        if not (data / "PG_VERSION").exists():
            subprocess.run([str(pg_bin / "initdb"), "-D", str(data), "-U", "bench", "-A", "trust", "-E", "UTF8",
                            "--locale=C", "-N"], check=True, capture_output=True)
        w = str(max(0, cores - 1))
        conf = {
            "listen_addresses": "", "unix_socket_directories": str(sock), "shared_buffers": shared_buffers,
            "maintenance_work_mem": "4GB", "work_mem": "256MB", "jit": "off",
            "max_worker_processes": str(cores + 4), "max_parallel_workers": w,
            "max_parallel_workers_per_gather": w, "max_parallel_maintenance_workers": w,
        }
        args = [str(pg_bin / "postgres"), "-D", str(data)]
        for kk, v in conf.items():
            args += ["-c", f"{kk}={v}"]
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(self._kill)
        deadline = time.perf_counter() + 30.0
        while True:
            try:
                self.conn: Any = psycopg.connect(host=str(sock), user="bench", dbname="postgres", autocommit=True)
                break
            except psycopg.OperationalError:
                if time.perf_counter() > deadline:
                    self.proc.kill()
                    raise RuntimeError("Postgres failed to start within 30 s") from None
                time.sleep(0.1)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)

    def _kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()

    def stop(self) -> None:
        self.conn.close()
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def one(self, sql: str) -> Any:
        row = self.conn.execute(sql).fetchone()
        return None if row is None else row[0]


def table(pg: Postgres, ds: Dataset, tbl: str, meta_key: str, cores: int, cols: Sequence[str] = (),
          hnsw: bool = True) -> BuildInfo:
    """Create (or reuse) `tbl`: binary COPY of `ds` (ids = rows) and the payload columns `cols`
    with a B-tree each, then (`hnsw`) an HNSW index m=32 ef_construction=128. `build_s` covers
    the load and every index; `extra` has `load_s` and `pg_prewarm` (blocks loaded per relation,
    or the error when the extension is missing). Build metadata: `<index cache>/<meta_key>.json`."""
    meta = cache.meta_path(meta_key)
    if pg.one(f"SELECT to_regclass('{tbl}')") is not None and meta.exists() and pg.one(f"SELECT count(*) FROM {tbl}") == ds.n:
        info = json.loads(meta.read_text())
        load_s, build_s, bt = info.get("load_s", info["build_s"]), info["build_s"], info.get("build_threads")
    else:
        cache.warn_1t_build(tbl, cores)
        c = pg.conn
        types = {f: "bigint" if isinstance(ds.payloads[0][f], int) else "text" for f in cols} if ds.payloads else {}
        c.execute(f"DROP TABLE IF EXISTS {tbl}")
        extra = "".join(f", {f} {t}" for f, t in types.items())
        c.execute(f"CREATE TABLE {tbl} (id bigint PRIMARY KEY, embedding vector({ds.dim}){extra})")
        # Inline vectors (no TOAST decode per row): pgvector's guidance for exact search.
        c.execute(f"ALTER TABLE {tbl} ALTER COLUMN embedding SET STORAGE PLAIN")
        t0 = time.perf_counter()
        with c.cursor().copy(f"COPY {tbl} ({', '.join(['id', 'embedding', *types])}) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int8", "vector", *("int8" if t == "bigint" else "text" for t in types.values())])
            for i in range(ds.n):
                cp.write_row((i, ds.D[i], *(ds.payloads[i][f] for f in types)) if ds.payloads else (i, ds.D[i]))
        for f in types:
            c.execute(f"CREATE INDEX ON {tbl} ({f})")
        c.execute(f"VACUUM ANALYZE {tbl}")
        load_s = time.perf_counter() - t0
        if hnsw:
            c.execute(f"CREATE INDEX ON {tbl} USING hnsw (embedding {OPS[ds.metric][0]}) WITH (m = 32, ef_construction = 128)")
        build_s, bt = time.perf_counter() - t0, cores
        meta.write_text(json.dumps({"load_s": load_s, "build_s": build_s, "build_threads": bt}))
    size = pg.one(f"SELECT pg_total_relation_size('{tbl}')") / 1e6
    return BuildInfo(build_s, bt, size, "DISK", {"load_s": load_s, "pg_prewarm": prewarm(pg, tbl)})


def prewarm(pg: Postgres, tbl: str) -> dict[str, Any]:
    """Load `tbl`, its TOAST relation and its indexes into shared_buffers (`pg_prewarm`)."""
    import psycopg

    try:
        pg.conn.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
    except psycopg.Error as e:
        return {"error": str(e).strip().splitlines()[0]}
    rels = [tbl]
    toast = pg.one(f"SELECT reltoastrelid::regclass::text FROM pg_class WHERE oid = '{tbl}'::regclass AND reltoastrelid <> 0")
    if toast:
        rels.append(toast)
    rels += [r[0] for r in pg.conn.execute(f"SELECT indexrelid::regclass::text FROM pg_index WHERE indrelid = '{tbl}'::regclass")]
    return {r: pg.conn.execute("SELECT pg_prewarm(%s)", (r,)).fetchone()[0] for r in rels}


class PgEngine(Engine[Any]):
    """`settings` are applied by `activate` (and `RESET` first); the plan must contain `expect`."""

    def __init__(self, pg: Postgres, tbl: str, ds: Dataset, label: str, build: BuildInfo, exactness: Exactness,
                 guarantee: str, expect: str, settings: Mapping[str, str], numeric_dates: bool = True) -> None:
        super().__init__(label, Capabilities(exactness, guarantee, "srv", "server",
                                             reads="scan" if exactness == "exact_fp32" else 0.0), build,
                         family="pgvector_exact" if exactness == "exact_fp32" else "pgvector_hnsw")
        self.pg, self.tbl, self.ds, self.expect, self.settings = pg, tbl, ds, expect, dict(settings)
        self.op = OPS[ds.metric][1]
        self._sql: dict[tuple[str, int], str] = {}

    def activate(self) -> None:
        self.pg.conn.execute("RESET ALL")
        for k, v in self.settings.items():
            self.pg.conn.execute(f"SET {k} = {v}")
        self._plan_checked: set[str] = set()

    def sql(self, flt: Filter, k: int) -> str:
        key = (flt.name, k)
        if key not in self._sql:
            where = flt.sql(numeric=True)
            self._sql[key] = (f"SELECT id FROM {self.tbl}{'' if where is None else ' WHERE ' + where} "
                              f"ORDER BY embedding {self.op} %s LIMIT {k}")
        return self._sql[key]

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Any:
        sql = self.sql(flt, k)
        if flt.name not in self._plan_checked:
            lines = [r[0] for r in self.pg.conn.execute("EXPLAIN " + sql, (Qb[0],), prepare=False).fetchall()]
            scans = [ln.strip().lstrip("-> ").split("  (")[0] for ln in lines if "Scan" in ln]
            plan = scans[-1] if scans else lines[0]
            self.info["pg_plan"] = plan
            if self.expect not in plan and flt.is_none:
                raise RuntimeError(f"{self.label}: plan is {plan!r}, expected {self.expect!r}")
            self._plan_checked.add(flt.name)
        return sql, Qb

    def run(self, req: Any) -> list[list[int]]:
        sql, Qb = req
        return [[r[0] for r in self.pg.conn.execute(sql, (q,), prepare=False).fetchall()] for q in Qb]
