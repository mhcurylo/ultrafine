"""Cache real SPLADE sparse vectors for a BEIR dataset (D-033: real sparse / hybrid baseline).

Model: `naver/splade-cocondenser-ensembledistil` (sentence-transformers `SparseEncoder`), docs
truncated at 256 tokens. Output `bench/cache/<dataset>__splade.npz` holds CSR arrays for queries
(`Q_indptr`, `Q_indices`, `Q_values`) and docs (`D_*`), plus `query_ids` / `doc_ids` in the same
order as `embed_beir.py`, so dense and sparse rows line up for hybrid search.

Usage: bench/.venv/bin/python bench/embed_splade.py --dataset scifact [--force]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_beir import download_beir_hf, load_beir_split  # noqa: E402

MODEL = "naver/splade-cocondenser-ensembledistil"


def to_csr(rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Torch sparse (n, vocab) -> CSR (indptr, indices int32, values float32)."""
    coo = rows.coalesce().cpu()
    r, c = coo.indices().numpy()
    v = coo.values().numpy().astype(np.float32)
    order = np.lexsort((c, r))
    r, c, v = r[order], c[order], v[order]
    indptr = np.zeros(rows.shape[0] + 1, dtype=np.int64)
    np.add.at(indptr, r + 1, 1)
    return np.cumsum(indptr), c.astype(np.int32), v


def main() -> None:
    import torch
    from sentence_transformers import SparseEncoder

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cache = Path(__file__).resolve().parent / "cache"
    out = cache / f"{a.dataset}__splade.npz"
    if out.exists() and not a.force:
        print(f"[cache] already exists: {out}")
        return
    qids, qtexts, dids, dtexts, _ = load_beir_split(download_beir_hf(a.dataset, cache))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SparseEncoder(MODEL, device=device)
    model.max_seq_length = 256
    t0 = time.perf_counter()
    Q = model.encode_query(qtexts, batch_size=a.batch_size, convert_to_sparse_tensor=True)
    D = model.encode_document(dtexts, batch_size=a.batch_size, convert_to_sparse_tensor=True, show_progress_bar=True)
    qp, qi, qv = to_csr(Q)
    dp, di, dv = to_csr(D)
    print(
        f"[splade:{a.dataset}] {len(qids)} queries ({len(qi) / len(qids):.0f} nnz), "
        f"{len(dids)} docs ({len(di) / len(dids):.0f} nnz) in {time.perf_counter() - t0:.0f} s"
    )
    np.savez_compressed(
        out, Q_indptr=qp, Q_indices=qi, Q_values=qv, D_indptr=dp, D_indices=di, D_values=dv,
        query_ids=np.array(qids), doc_ids=np.array(dids),
    )
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
