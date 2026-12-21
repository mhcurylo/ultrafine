"""Gate (D-042): exact linear hybrid `search_hybrid` in the real engine vs dense-only and sparse.

Per weight `w` of `w·cos + (1-w)·S/C` (C: the median top-1 float sparse score, as in
`kill_linear_hybrid.py`), reported as integer weights over the presented scores:
`w_dense = round(w·C·scale² / (1-w))`, `w_sparse = 1` (w = 1: `w_sparse = 0`).

Reports mean / p95 exact reads (certificate), p50 latency on one thread, and nDCG@10, next to
dense-only `search` and `search_sparse` (k = 10).
Gate: hybrid reads <= dense-only reads, and hybrid p50 <= dense p50 + sparse p50.

Usage (repo root): bench/.venv/bin/python bench/gate_linear_hybrid.py --cores 4
Writes `bench/cache/v4_linear_hybrid.json`.
"""

from __future__ import annotations

import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from harness.cores import cores_from_argv  # noqa: E402

CORES, CORES_DESC = cores_from_argv()

import json  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from harness.provenance import hardware  # noqa: E402
import ultrafine_vec as uf  # noqa: E402
from bench_sparse_hybrid import CACHE, K, SPARSE_SCALE, load_qrels, ndcg10, rows_of  # noqa: E402
from kill_linear_hybrid import sparse_scores  # noqa: E402

WEIGHTS = (1.0, 0.9, 0.7, 0.5)


def timed(fn, n_q):
    fn(0)
    lats, outs = [], []
    for qi in range(n_q):
        t0 = time.perf_counter()
        outs.append(fn(qi))
        lats.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(lats)), outs


def run(ds: str, tmp: Path) -> list[dict]:
    dense = np.load(CACHE / f"{ds}__BAAI__bge-small-en-v1.5.npz")
    sp = dict(np.load(CACHE / f"{ds}__splade.npz"))
    D = np.ascontiguousarray(dense["D_fp32"], dtype=np.float32)
    Q = np.ascontiguousarray(dense["Q_fp32"], dtype=np.float32)
    n_d, n_q = len(D), len(Q)
    qrels = load_qrels(CACHE / ds / "qrels" / "test.tsv")
    nd = lambda preds: ndcg10(preds, dense["doc_ids"], dense["query_ids"], qrels)  # noqa: E731
    S = sparse_scores(sp, n_d)
    C = float(np.median(S.max(1)))
    qsp = [tuple(a.tolist() for a in rows_of(sp["Q_indptr"], sp["Q_indices"], sp["Q_values"], qi)) for qi in range(n_q)]
    dsp = [rows_of(sp["D_indptr"], sp["D_indices"], sp["D_values"], i) for i in range(n_d)]

    st = uf.VerifiedStore(name=ds, dim=D.shape[1], metric="cosine", sparse_scale=SPARSE_SCALE)
    for s in range(0, n_d, 10_000):
        e = min(n_d, s + 10_000)
        st.upsert(D[s:e], ids=[str(i) for i in range(s, e)], sparse=[(dsp[i][0].tolist(), dsp[i][1].tolist()) for i in range(s, e)])
    st.save(str(tmp / ds))
    st.close()
    st = uf.VerifiedStore.load(str(tmp / ds), mmap=True, durability="manual")
    print(f"\n{ds}: n={n_d} queries={n_q} C={C:.2f}")

    d_ms, d_out = timed(lambda qi: st.search(Q[qi], k=K, threads=1), n_q)
    d_reads = [c.exact_reads_performed for _, c in d_out]
    s_ms, _ = timed(lambda qi: st.search_sparse(*qsp[qi], k=K), n_q)
    print(f"  dense  search         reads mean {np.mean(d_reads):6.1f} p95 {np.percentile(d_reads, 95):6.1f}  p50 {d_ms:.3f} ms  "
          f"nDCG@10 {nd([[int(h['id']) for h in hs] for hs, _ in d_out]):.4f}")
    print(f"  sparse search_sparse                                   p50 {s_ms:.3f} ms")
    rows = [
        {"corpus": ds, "mode": "dense", "reads_mean": float(np.mean(d_reads)), "p50_ms": d_ms,
         "ndcg10": nd([[int(h['id']) for h in hs] for hs, _ in d_out])},
        {"corpus": ds, "mode": "sparse", "p50_ms": s_ms},
    ]

    for w in WEIGHTS:
        if w == 1.0:
            wd, ws = 1, 0
        else:
            wd, ws = round(w * C * SPARSE_SCALE**2 / (1 - w)), 1
        h_ms, h_out = timed(lambda qi: st.search_hybrid(Q[qi], *qsp[qi], w_dense=wd, w_sparse=ws, k=K, threads=1), n_q)
        reads = [c.exact_reads_performed for _, c, _ in h_out]
        preds = [[int(h["id"]) for h in hs] for hs, _, _ in h_out]
        Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        Dn = D / np.linalg.norm(D, axis=1, keepdims=True)
        agree = np.mean([
            set(p) == set(np.argsort(-(w * (Dn @ Qn[qi]) + (1 - w) * S[qi] / C), kind="stable")[:K].tolist())
            for qi, p in enumerate(preds)
        ])
        print(f"  w={w:.1f} hybrid (wd={wd}, ws={ws})  reads mean {np.mean(reads):6.1f} p95 {np.percentile(reads, 95):6.1f}  "
              f"p50 {h_ms:.3f} ms  nDCG@10 {nd(preds):.4f}  set= float {100 * agree:.1f}%")
        rows.append({"corpus": ds, "mode": "hybrid", "w": w, "w_dense": wd, "w_sparse": ws,
                     "reads_mean": float(np.mean(reads)), "reads_p95": float(np.percentile(reads, 95)),
                     "p50_ms": h_ms, "ndcg10": nd(preds), "set_eq_float": float(agree)})
    st.close()
    return rows


def main() -> None:
    with tempfile.TemporaryDirectory() as t:
        rows = [r for ds in ("scifact", "fiqa") for r in run(ds, Path(t))]
    out = CACHE / "v4_linear_hybrid.json"
    out.write_text(json.dumps({"hardware": hardware(CORES_DESC), "k": K, "rows": rows}, indent=2))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
