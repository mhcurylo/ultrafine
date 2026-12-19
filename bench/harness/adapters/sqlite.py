"""sqlite-vec `vec0` exact scan with metadata columns, so the filter runs inside the KNN (a JOIN
to a side table applies `k` before the WHERE: 1 of 10 rows returned at 1% selectivity). Built in
a temporary file per run; a block is a loop of single-query statements."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..types import F32, BuildInfo, Capabilities, Dataset, Filter
from . import Engine


def build(ds: Dataset, path: Path, cols: Sequence[str] = ()) -> tuple[sqlite3.Connection, BuildInfo]:
    import sqlite_vec

    t0 = time.perf_counter()
    conn = sqlite3.connect(str(path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    metric = "l2" if ds.metric == "l2" else "cosine"
    types = {f: "integer" if isinstance(ds.payloads[0][f], int) else "text" for f in cols} if ds.payloads else {}
    extra = "".join(f", {f} {t}" for f, t in types.items())
    conn.execute(f"CREATE VIRTUAL TABLE vecs USING vec0(id INTEGER PRIMARY KEY, embedding float[{ds.dim}] "
                 f"distance_metric={metric}{extra})")
    names = ", ".join(["id", "embedding", *types])
    marks = ", ".join("?" * (2 + len(types)))
    with conn:
        conn.executemany(f"INSERT INTO vecs({names}) VALUES ({marks})",
                         [(i, ds.D[i].tobytes(), *(ds.payloads[i][f] for f in types)) if ds.payloads else (i, ds.D[i].tobytes())
                          for i in range(ds.n)])
    return conn, BuildInfo(time.perf_counter() - t0, 1, path.stat().st_size / 1e6, "DISK")


class SqliteVec(Engine[Any]):
    callers_ok = False  # one sqlite3 connection, bound to its creating thread

    def __init__(self, conn: sqlite3.Connection, label: str, build: BuildInfo) -> None:
        super().__init__(label, Capabilities("exact_fp32", "Exact FP32", "1T", "ram", reads="scan"), build)
        self.conn = conn

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Any:
        where = flt.sql(numeric=False)
        sql = f"SELECT id FROM vecs WHERE embedding MATCH ? AND k = ?{'' if where is None else ' AND ' + where} ORDER BY distance"
        return sql, [q.tobytes() for q in Qb], k

    def run(self, req: Any) -> list[list[int]]:
        sql, qs, k = req
        return [[int(r[0]) for r in self.conn.execute(sql, (qb, k)).fetchall()] for qb in qs]
