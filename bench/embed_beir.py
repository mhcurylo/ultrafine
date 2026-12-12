#!/usr/bin/env python3
"""Download a BEIR retrieval dataset from HuggingFace (BeIR/*) and cache
L2-normalized FP32 embeddings.

Uses BAAI/bge-small-en-v1.5 (384-dim, CLS pooling, L2-normalized) with the
standard BGE v1.5 retrieval query prompt.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "


def download_beir_hf(dataset: str, cache_dir: Path) -> Path:
    ds_dir = cache_dir / dataset
    corpus_pq = ds_dir / "corpus.parquet"
    queries_pq = ds_dir / "queries.parquet"
    qrels_tsv = ds_dir / "qrels" / "test.tsv"
    if corpus_pq.exists() and queries_pq.exists() and qrels_tsv.exists():
        print(f"[beir] using cached dataset at {ds_dir}")
        return ds_dir

    (ds_dir / "qrels").mkdir(parents=True, exist_ok=True)
    print(f"[beir] downloading BeIR/{dataset} and BeIR/{dataset}-qrels from HuggingFace ...")
    c_src = hf_hub_download(
        repo_id=f"BeIR/{dataset}",
        filename="corpus/corpus-00000-of-00001.parquet",
        repo_type="dataset",
    )
    q_src = hf_hub_download(
        repo_id=f"BeIR/{dataset}",
        filename="queries/queries-00000-of-00001.parquet",
        repo_type="dataset",
    )
    r_src = hf_hub_download(
        repo_id=f"BeIR/{dataset}-qrels",
        filename="test.tsv",
        repo_type="dataset",
    )
    shutil.copy2(c_src, corpus_pq)
    shutil.copy2(q_src, queries_pq)
    shutil.copy2(r_src, qrels_tsv)
    return ds_dir


def load_beir_split(
    ds_dir: Path,
) -> tuple[list[str], list[str], list[str], list[str], dict[str, set[str]]]:
    # Read test qrels to identify the official BEIR test queries
    test_qrels: dict[str, set[str]] = {}
    test_qids_ordered: list[str] = []
    with (ds_dir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        _header = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, did, score_s = parts[0], parts[1], parts[2]
            if qid not in test_qrels:
                test_qrels[qid] = set()
                test_qids_ordered.append(qid)
            if int(float(score_s)) > 0:
                test_qrels[qid].add(did)

    q_table = pq.read_table(ds_dir / "queries.parquet")
    q_rows = q_table.to_pydict()
    all_queries: dict[str, str] = {
        str(qid): str(text)
        for qid, text in zip(q_rows["_id"], q_rows["text"])
    }

    query_ids: list[str] = []
    query_texts: list[str] = []
    for qid in test_qids_ordered:
        if qid in all_queries:
            query_ids.append(qid)
            query_texts.append(all_queries[qid])

    c_table = pq.read_table(ds_dir / "corpus.parquet")
    c_rows = c_table.to_pydict()
    titles = c_rows.get("title", [""] * len(c_rows["_id"]))
    doc_ids: list[str] = []
    doc_texts: list[str] = []
    for did, title, text in zip(c_rows["_id"], titles, c_rows["text"]):
        doc_ids.append(str(did))
        t_s = str(title or "").strip()
        x_s = str(text or "").strip()
        doc_texts.append(f"{t_s} {x_s}".strip() if t_s else x_s)

    return query_ids, query_texts, doc_ids, doc_texts, test_qrels


def encode_texts(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 512,
    label: str = "texts",
) -> np.ndarray:
    t0 = time.perf_counter()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    ordered_texts = [texts[i] for i in order]

    out_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(ordered_texts), batch_size):
            batch = ordered_texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            model_out = model(**enc)
            cls_emb = model_out.last_hidden_state[:, 0]
            cls_emb = F.normalize(cls_emb.float(), p=2, dim=-1)
            out_chunks.append(cls_emb.cpu().numpy().astype(np.float32))
            done = min(start + batch_size, len(ordered_texts))
            if done == len(ordered_texts) or done % (batch_size * 16) == 0:
                dt = time.perf_counter() - t0
                print(f"[embed:{label}] {done}/{len(ordered_texts)} ({dt:.1f}s)")

    ordered_emb = np.concatenate(out_chunks, axis=0)
    emb = np.empty_like(ordered_emb)
    for pos, orig_idx in enumerate(order):
        emb[orig_idx] = ordered_emb[pos]
    return emb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="scifact", choices=["scifact", "nfcorpus", "fiqa"])
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    bench_dir = Path(__file__).resolve().parent
    cache_dir = bench_dir / "cache"
    model_slug = args.model.replace("/", "__")
    out_npz = cache_dir / f"{args.dataset}__{model_slug}.npz"

    ds_dir = download_beir_hf(args.dataset, cache_dir)
    if out_npz.exists() and not args.force:
        data = np.load(out_npz, allow_pickle=False)
        print(f"[cache] already exists: {out_npz} Q={data['Q_fp32'].shape} D={data['D_fp32'].shape}")
        return

    query_ids, query_texts, doc_ids, doc_texts, test_qrels = load_beir_split(ds_dir)
    print(f"[beir:{args.dataset}] loaded {len(query_ids)} test queries, {len(doc_ids)} corpus docs")

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[model] loading {args.model} on {device} ...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model)
    model.eval()
    model.to(device)

    prompted_queries = [BGE_QUERY_PROMPT + q for q in query_texts]
    Q_fp32 = encode_texts(
        model, tokenizer, prompted_queries, device,
        batch_size=args.batch_size, max_length=args.max_length, label="queries"
    )
    D_fp32 = encode_texts(
        model, tokenizer, doc_texts, device,
        batch_size=args.batch_size, max_length=args.max_length, label="docs"
    )

    sims = Q_fp32 @ D_fp32.T
    top1 = np.argmax(sims, axis=1)
    hits = sum(
        1 for qi, di in enumerate(top1)
        if doc_ids[int(di)] in test_qrels.get(query_ids[qi], set())
    )
    print(
        f"[sanity] FP32 Top-1 qrel Precision@1 on {args.dataset}: "
        f"{hits}/{len(query_ids)} ({100.0 * hits / len(query_ids):.2f}%)"
    )

    np.savez_compressed(
        out_npz,
        Q_fp32=Q_fp32,
        D_fp32=D_fp32,
        query_ids=np.array(query_ids),
        doc_ids=np.array(doc_ids),
    )
    print(f"[saved] {out_npz}")


if __name__ == "__main__":
    main()
