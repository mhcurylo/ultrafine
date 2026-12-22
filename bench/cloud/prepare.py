"""Build the stores the cloud run opens, once per VM: `bench/cache/cloud/<name>/{store,queries.f32}`.

Records look like ones the Rig adapter's `insert_documents` writes (id `d000042#0`, doc id
`d000042`, payload `{"g": i % 100}` for the 1%-filtered storm), so `bench_rig_concurrent
--store` measures the adapter's real work, `dedup_by_doc_id` included. The store is saved
mmap-backed; `queries.f32` holds the dataset's held-out queries as little-endian float32 rows.

Usage (repo root, after the datasets are fetched):
  bench/.venv/bin/python bench/cloud/prepare.py                       # arxiv768_1m arxiv768_100k
  bench/.venv/bin/python bench/cloud/prepare.py arxiv768_100k --force
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from ultrafine_vec import UnsupportedFormatError, VerifiedStore, record_id_from_name

CACHE = Path(__file__).resolve().parents[1] / "cache"
OUT = CACHE / "cloud"
CHUNK = 50_000


def usable(out: Path) -> bool:
    """True if `out` holds the queries and a store in this build's on-disk format."""
    if not ((out / "store").exists() and (out / "queries.f32").exists()):
        return False
    try:
        VerifiedStore.open_readonly(out / "store").close()
    except UnsupportedFormatError:
        print(f"[stale] {out}: store has another on-disk format, rebuilding")
        return False
    return True


def prepare(name: str, force: bool) -> None:
    out = OUT / name
    if not force and usable(out):
        print(f"[cached] {out}")
        return
    z = np.load(CACHE / f"{name}.npz", allow_pickle=False)
    docs = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
    queries = np.ascontiguousarray(z["Q_fp32"], dtype=np.float32)
    n, dim = docs.shape
    t0 = time.perf_counter()
    store = VerifiedStore.in_memory(dim=dim, metric="cosine", name=name)
    for s in range(0, n, CHUNK):
        e = min(n, s + CHUNK)
        store.upsert(
            docs[s:e],
            payloads=[{"g": i % 100} for i in range(s, e)],
            ids=[record_id_from_name(f"d{i:06}#0") for i in range(s, e)],
            doc_ids=[f"d{i:06}" for i in range(s, e)],
        )
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    store.save(str(out / "store"))
    queries.astype("<f4").tofile(out / "queries.f32")
    st = store.stats()
    print(
        f"[built] {out}: n={st['count']:,} dim={dim} code table {st['quantized_ram_bytes'] / 1e6:.0f} MB, "
        f"{len(queries)} queries, {time.perf_counter() - t0:.1f} s"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=["arxiv768_1m", "arxiv768_100k"])
    ap.add_argument("--force", action="store_true", help="rebuild even if the store exists")
    args = ap.parse_args()
    for name in args.names:
        prepare(name, args.force)


if __name__ == "__main__":
    main()
