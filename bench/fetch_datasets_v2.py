#!/usr/bin/env python3
"""Download and cache ambitious apples-to-apples benchmark datasets.

Datasets cached under `bench/cache/`:
  1. `sift-128-euclidean.hdf5` (1,000,000 x 128d L2, 10,000 queries, official ground truth)
     from ANN-Benchmarks / FAISS SIFT-1M standard.
  2. `arxiv768_1m.npz` (1,000,000 x 768d L2-normalized InstructorXL + 1,000 held-out queries)
     from Qdrant/arxiv-abstracts-instructorxl-embeddings (VectorDBBench Performance768D1M scale).
  3. `dbpedia1536_500k.npz` (500,000 x 1536d L2-normalized OpenAI 3-large + 1,000 held-out queries)
     from Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M (VectorDBBench Performance1536D500K).
  4. `arxiv_50k_docs.npz` + `arxiv_50k_meta.json` (50,000 real arXiv abstracts + DOIs + metadata
     + 768d vectors + 200 disjoint queries) for LangChain, LlamaIndex, and Mem0 integration benchmarks.

`--only NAME ...` fetches a subset (sift, arxiv_50k, arxiv768_1m, dbpedia1536_500k). The 100k
sets (`arxiv768_100k.npz`, `dbpedia1536_100k.npz`) come from `fetch_highdim.py`.

Note: Existing `scifact__BAAI__bge-small-en-v1.5.npz`, `nfcorpus__BAAI__bge-small-en-v1.5.npz`,
`arxiv768_100k.npz`, and `dbpedia1536_100k.npz` are preserved and reused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.request

import h5py
from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import pyarrow.parquet as pq


CACHE_DIR = Path(__file__).resolve().parent / "cache"

ARXIV_REPO = "Qdrant/arxiv-abstracts-instructorxl-embeddings"
DBPEDIA_REPO = "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M"
SIFT_URL = "https://ann-benchmarks.com/sift-128-euclidean.hdf5"


def _l2_normalize_valid_with_idx(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    valid = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-8) & np.all(np.isfinite(vecs), axis=1)
    idx = np.flatnonzero(valid)
    vecs = vecs[idx]
    norms = norms[idx]
    return np.ascontiguousarray(vecs / norms, dtype=np.float32), idx


def _extract_embedding_column(
    table, preferred_names: list[str], expected_dim: int
) -> tuple[np.ndarray, list[str]]:
    cols = table.column_names
    emb_col = None
    for name in preferred_names:
        if name in cols:
            emb_col = name
            break
    if emb_col is None:
        for name in cols:
            field = table.schema.field(name)
            t_str = str(field.type)
            if "list" in t_str or "fixed_size_list" in t_str:
                emb_col = name
                break
    if emb_col is None:
        raise ValueError(f"Could not locate embedding column in {cols}")

    arr = table[emb_col].to_numpy(zero_copy_only=False)
    mat = np.vstack([np.asarray(x, dtype=np.float32) for x in arr])
    if mat.shape[1] != expected_dim:
        raise ValueError(f"Expected dim {expected_dim}, got {mat.shape[1]}")

    id_col = None
    for candidate in ("_id", "doi", "DOI", "id", "title"):
        if candidate in cols:
            id_col = candidate
            break
    if id_col is not None:
        ids = [str(x) for x in table[id_col].to_pylist()]
    else:
        ids = [str(i) for i in range(mat.shape[0])]
    return mat, ids


def _dedup_queries(D: np.ndarray, Q_cand: np.ndarray, n_queries: int) -> tuple[np.ndarray, np.ndarray]:
    """Filter out any query candidate that has cosine >= 0.9999 with any corpus doc."""
    max_cos = np.full(Q_cand.shape[0], -1.0, dtype=np.float32)
    for start in range(0, D.shape[0], 50_000):
        sims = Q_cand @ D[start : start + 50_000].T
        max_cos = np.maximum(max_cos, sims.max(axis=1))
    keep = np.flatnonzero(max_cos < 0.9999)
    if len(keep) < n_queries:
        raise RuntimeError(f"Only {len(keep)} non-duplicate queries found (need {n_queries})")
    chosen = keep[:n_queries]
    return np.ascontiguousarray(Q_cand[chosen], dtype=np.float32), chosen


def fetch_sift1m() -> None:
    out_path = CACHE_DIR / "sift-128-euclidean.hdf5"
    if out_path.exists():
        with h5py.File(out_path, "r") as f:
            if "train" in f and "test" in f and "neighbors" in f and f["train"].shape == (1_000_000, 128):
                print(
                    f"[cached] {out_path} train={f['train'].shape} test={f['test'].shape} "
                    f"neighbors={f['neighbors'].shape}"
                )
                return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".hdf5.tmp")
    print(f"[download] {SIFT_URL} -> {out_path} ...")
    req = urllib.request.Request(SIFT_URL, headers={"User-Agent": "ultrafine-vec-bench/0.2"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp_path.open("wb") as fout:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            fout.write(chunk)
            done += len(chunk)
            if total > 0 and (done % (64 * 1024 * 1024) < len(chunk) or done == total):
                print(f"  {done / 1e6:.1f} / {total / 1e6:.1f} MB ({100.0 * done / total:.1f}%)")
    with h5py.File(tmp_path, "r") as f:
        assert f["train"].shape == (1_000_000, 128), f["train"].shape
        assert f["test"].shape == (10_000, 128), f["test"].shape
        assert f["neighbors"].shape == (10_000, 100), f["neighbors"].shape
    tmp_path.replace(out_path)
    print(f"[saved] {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def fetch_hf_embeddings(
    repo_id: str,
    preferred_emb_cols: list[str],
    expected_dim: int,
    out_path: Path,
    n_docs: int,
    n_queries: int,
) -> None:
    if out_path.exists():
        data = np.load(out_path, allow_pickle=False)
        if data["D_fp32"].shape == (n_docs, expected_dim) and data["Q_fp32"].shape == (n_queries, expected_dim):
            print(f"[cached] {out_path} shape={data['D_fp32'].shape}, Q={data['Q_fp32'].shape}")
            return

    api = HfApi()
    shards = sorted(f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet"))
    if len(shards) < 2:
        raise RuntimeError(f"Expected >= 2 shards in {repo_id}, found {len(shards)}")
    print(f"[fetch] {repo_id}: {len(shards)} parquet shards (target {n_docs:,} x {expected_dim}d)")

    doc_chunks: list[np.ndarray] = []
    doc_ids: set[str] = set()
    total_collected = 0
    shard_idx = 0

    while total_collected < n_docs and shard_idx < len(shards) - 1:
        shard = shards[shard_idx]
        shard_idx += 1
        print(f"  shard {shard_idx}: {shard} ...")
        local_p = hf_hub_download(repo_id, shard, repo_type="dataset")
        tbl = pq.read_table(local_p)
        mat, ids = _extract_embedding_column(tbl, preferred_emb_cols, expected_dim)
        mat, valid_idx = _l2_normalize_valid_with_idx(mat)
        ids = [ids[i] for i in valid_idx.tolist()]
        need = n_docs - total_collected
        take = min(need, mat.shape[0])
        doc_chunks.append(mat[:take])
        doc_ids.update(ids[:take])
        total_collected += take

    if total_collected < n_docs:
        raise RuntimeError(f"Collected only {total_collected} docs from {repo_id}")

    D_fp32 = np.ascontiguousarray(np.vstack(doc_chunks)[:n_docs], dtype=np.float32)

    q_shard = shards[-1]
    print(f"  held-out query shard: {q_shard} ...")
    q_local = hf_hub_download(repo_id, q_shard, repo_type="dataset")
    q_tbl = pq.read_table(q_local)
    q_mat, q_ids = _extract_embedding_column(q_tbl, preferred_emb_cols, expected_dim)
    disjoint_mask = np.array([qid not in doc_ids for qid in q_ids], dtype=bool)
    q_mat_filt, _ = _l2_normalize_valid_with_idx(q_mat[disjoint_mask][: max(n_queries * 3, 2500)])
    Q_fp32, _ = _dedup_queries(D_fp32, q_mat_filt, n_queries)

    assert D_fp32.shape == (n_docs, expected_dim)
    assert Q_fp32.shape == (n_queries, expected_dim)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use uncompressed savez for fast mmap-friendly loading of 1M/500K arrays.
    np.savez(out_path, D_fp32=D_fp32, Q_fp32=Q_fp32, repo_id=np.array(repo_id))
    print(f"[saved] {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def fetch_arxiv_50k_docs() -> None:
    npz_path = CACHE_DIR / "arxiv_50k_docs.npz"
    meta_path = CACHE_DIR / "arxiv_50k_meta.json"
    if npz_path.exists() and meta_path.exists():
        data = np.load(npz_path, allow_pickle=False)
        if data["D_fp32"].shape == (50_000, 768) and data["Q_fp32"].shape == (200, 768):
            print(f"[cached] {npz_path} & {meta_path}")
            return

    api = HfApi()
    shards = sorted(f for f in api.list_repo_files(ARXIV_REPO, repo_type="dataset") if f.endswith(".parquet"))
    p0 = hf_hub_download(ARXIV_REPO, shards[0], repo_type="dataset")
    tbl = pq.read_table(p0)
    mat, ids = _extract_embedding_column(tbl, ["vector", "embedding"], 768)
    mat, valid_idx = _l2_normalize_valid_with_idx(mat)

    abstracts_raw = tbl["abstract"].to_pylist()
    dois_raw = tbl["DOI"].to_pylist() if "DOI" in tbl.column_names else ids
    id_raw = tbl["id"].to_pylist() if "id" in tbl.column_names else ids

    take_n = 50_000
    assert mat.shape[0] >= take_n, f"part-00 only had {mat.shape[0]} valid rows"
    D_fp32 = np.ascontiguousarray(mat[:take_n], dtype=np.float32)

    tenants = ["acme", "globex", "initech", "umbrella", "soylent"]
    categories = ["cs.LG", "cs.CL", "cs.CV", "stat.ML", "math.OC", "physics.comp-ph"]
    docs_meta: list[dict] = []
    doc_id_set: set[str] = set()
    for i in range(take_n):
        orig_i = int(valid_idx[i])
        text = (abstracts_raw[orig_i] or "").strip()
        if not text:
            text = f"arXiv abstract {i}"
        doc_id = str(id_raw[orig_i] or f"arxiv-{i}")
        doc_id_set.add(doc_id)
        # Deterministic realistic multi-tenant + numeric + ISO-8601 date metadata
        month = (i % 12) + 1
        day = (i % 28) + 1
        docs_meta.append(
            {
                "id": f"doc_{i:05d}",
                "arxiv_id": doc_id,
                "doi": str(dois_raw[orig_i] or ""),
                "text": text[:1200],
                "tenant": tenants[i % len(tenants)],  # 20% each; acme + score_rank>=95 => 1%
                "bucket": i % 100,                    # exact 1%..100% bucket
                "score_rank": i % 100,                # 0..99
                "category": categories[i % len(categories)],
                "created_at": f"2024-{month:02d}-{day:02d}T12:00:00Z",
                "tags": [categories[i % len(categories)], f"tier_{i % 4}"],
            }
        )

    # Disjoint held-out queries from last shard
    q_local = hf_hub_download(ARXIV_REPO, shards[-1], repo_type="dataset")
    q_tbl = pq.read_table(q_local)
    q_mat, q_ids = _extract_embedding_column(q_tbl, ["vector", "embedding"], 768)
    q_abstracts = q_tbl["abstract"].to_pylist()
    disjoint = np.array([qid not in doc_id_set for qid in q_ids], dtype=bool)
    q_mat_valid, q_valid_idx = _l2_normalize_valid_with_idx(q_mat[disjoint][:800])
    Q_fp32, chosen = _dedup_queries(D_fp32, q_mat_valid, 200)

    q_texts_disjoint = [t for t, keep in zip(q_abstracts, disjoint.tolist()) if keep][:800]
    query_texts = [
        (q_texts_disjoint[int(q_valid_idx[idx])] or f"Query abstract {i}").strip()[:500]
        for i, idx in enumerate(chosen.tolist())
    ]

    np.savez(npz_path, D_fp32=D_fp32, Q_fp32=Q_fp32)
    with meta_path.open("w") as f:
        json.dump({"docs": docs_meta, "query_texts": query_texts}, f)
    print(f"[saved] {npz_path} ({npz_path.stat().st_size / 1e6:.1f} MB) + {meta_path}")


FETCHERS = {
    "sift": fetch_sift1m,
    "arxiv_50k": fetch_arxiv_50k_docs,
    "arxiv768_1m": lambda: fetch_hf_embeddings(
        repo_id=ARXIV_REPO,
        preferred_emb_cols=["vector", "embedding"],
        expected_dim=768,
        out_path=CACHE_DIR / "arxiv768_1m.npz",
        n_docs=1_000_000,
        n_queries=1_000,
    ),
    "dbpedia1536_500k": lambda: fetch_hf_embeddings(
        repo_id=DBPEDIA_REPO,
        preferred_emb_cols=["text-embedding-3-large-1536-embedding", "embedding"],
        expected_dim=1536,
        out_path=CACHE_DIR / "dbpedia1536_500k.npz",
        n_docs=500_000,
        n_queries=1_000,
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=sorted(FETCHERS), help="fetch only these datasets")
    for name in ap.parse_args().only or FETCHERS:
        FETCHERS[name]()


if __name__ == "__main__":
    main()
