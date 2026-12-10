#!/usr/bin/env python3
"""Download and cache 100k real high-dimensional pre-computed embeddings from HuggingFace Parquet shards.

Datasets:
  - 768-dim:  Qdrant/arxiv-abstracts-instructorxl-embeddings (InstructorXL, 768-dim)
  - 1536-dim: Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M (OpenAI text-embedding-3-large, 1536-dim)

Anti-leakage hygiene:
  - Corpus documents (N = 100,000) and held-out queries (Q = 100) are taken from disjoint
    shards/slices with disjoint IDs/titles, and verified to have max cosine similarity < 0.9999
    against the corpus (no exact duplicates).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download


CACHE_DIR = Path(__file__).resolve().parent / "cache"


def _l2_normalize_valid(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    valid = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-8) & np.all(np.isfinite(vecs), axis=1)
    vecs = vecs[valid]
    norms = norms[valid]
    return np.ascontiguousarray(vecs / norms, dtype=np.float32)


def _extract_embedding_column(table, preferred_names: list[str], expected_dim: int) -> tuple[np.ndarray, list[str]]:
    cols = table.column_names
    emb_col = None
    for name in preferred_names:
        if name in cols:
            emb_col = name
            break
    if emb_col is None:
        # Fallback: inspect list-like column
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
    for candidate in ("_id", "doi", "id", "title"):
        if candidate in cols:
            id_col = candidate
            break
    if id_col is not None:
        ids = [str(x) for x in table[id_col].to_pylist()]
    else:
        ids = [str(i) for i in range(mat.shape[0])]
    return mat, ids


def _dedup_queries(D: np.ndarray, Q_cand: np.ndarray, n_queries: int) -> np.ndarray:
    """Filter out any query candidate that has cosine >= 0.9999 with any corpus doc."""
    # Process in chunks to keep RAM modest
    max_cos = np.full(Q_cand.shape[0], -1.0, dtype=np.float32)
    for start in range(0, D.shape[0], 25_000):
        sims = Q_cand @ D[start : start + 25_000].T
        max_cos = np.maximum(max_cos, sims.max(axis=1))
    keep = max_cos < 0.9999
    Q_clean = Q_cand[keep]
    if Q_clean.shape[0] < n_queries:
        raise RuntimeError(f"Only {Q_clean.shape[0]} non-duplicate query candidates found (need {n_queries})")
    return np.ascontiguousarray(Q_clean[:n_queries], dtype=np.float32)


def fetch_dataset(
    repo_id: str,
    preferred_emb_cols: list[str],
    expected_dim: int,
    out_path: Path,
    n_docs: int = 100_000,
    n_queries: int = 100,
) -> None:
    if out_path.exists():
        data = np.load(out_path, allow_pickle=False)
        if data["D_fp32"].shape == (n_docs, expected_dim) and data["Q_fp32"].shape == (n_queries, expected_dim):
            print(f"[cached] {out_path} already exists with shape {data['D_fp32'].shape}, {data['Q_fp32'].shape}")
            return

    api = HfApi()
    shards = sorted(f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet"))
    if not shards:
        raise RuntimeError(f"No parquet shards found in {repo_id}")
    print(f"[fetch] {repo_id}: {len(shards)} parquet shards")

    doc_chunks: list[np.ndarray] = []
    doc_ids: set[str] = set()
    total_collected = 0
    shard_idx = 0

    while total_collected < n_docs and shard_idx < len(shards) - 1:
        shard = shards[shard_idx]
        shard_idx += 1
        print(f"  downloading corpus shard {shard} ...")
        local_p = hf_hub_download(repo_id, shard, repo_type="dataset")
        tbl = pq.read_table(local_p)
        print(f"    schema cols={tbl.column_names}, rows={tbl.num_rows}")
        mat, ids = _extract_embedding_column(tbl, preferred_emb_cols, expected_dim)
        mat = _l2_normalize_valid(mat)
        need = n_docs - total_collected
        take = min(need, mat.shape[0])
        doc_chunks.append(mat[:take])
        doc_ids.update(ids[:take])
        total_collected += take

    if total_collected < n_docs:
        raise RuntimeError(f"Collected only {total_collected} docs from {repo_id}")

    D_fp32 = np.ascontiguousarray(np.vstack(doc_chunks)[:n_docs], dtype=np.float32)

    # Pull held-out queries from the LAST shard (strictly disjoint from initial shards)
    q_shard = shards[-1]
    print(f"  downloading held-out query shard {q_shard} ...")
    q_local = hf_hub_download(repo_id, q_shard, repo_type="dataset")
    q_tbl = pq.read_table(q_local)
    q_mat, q_ids = _extract_embedding_column(q_tbl, preferred_emb_cols, expected_dim)
    disjoint_mask = np.array([qid not in doc_ids for qid in q_ids], dtype=bool)
    q_mat = _l2_normalize_valid(q_mat[disjoint_mask][: max(n_queries * 5, 500)])
    Q_fp32 = _dedup_queries(D_fp32, q_mat, n_queries)

    assert D_fp32.shape == (n_docs, expected_dim)
    assert Q_fp32.shape == (n_queries, expected_dim)
    assert expected_dim % 32 == 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, D_fp32=D_fp32, Q_fp32=Q_fp32, repo_id=np.array(repo_id))
    print(f"[saved] {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    fetch_dataset(
        repo_id="Qdrant/arxiv-abstracts-instructorxl-embeddings",
        preferred_emb_cols=["embedding", "emb", "vector", "embeddings"],
        expected_dim=768,
        out_path=CACHE_DIR / "arxiv768_100k.npz",
    )
    fetch_dataset(
        repo_id="Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M",
        preferred_emb_cols=["text-embedding-3-large-1536-embedding", "embedding", "emb"],
        expected_dim=1536,
        out_path=CACHE_DIR / "dbpedia1536_100k.npz",
    )


if __name__ == "__main__":
    main()
