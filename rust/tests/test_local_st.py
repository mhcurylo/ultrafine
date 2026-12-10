"""Local PyTorch `sentence-transformers` end-to-end tests (excluded from CI)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ultrafine_vec import UltrafineRAGStore, VerifiedIndex, VerifiedStore


@pytest.mark.local_st
def test_sentence_transformers_end_to_end() -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    texts = [
        "mRNA vaccines elicit strong neutralizing antibody responses against viral spike proteins.",
        "CRISPR-Cas9 gene editing enables targeted double-strand DNA cleavage.",
        "Statins reduce LDL cholesterol synthesis by inhibiting HMG-CoA reductase.",
        "Deep ocean hydrothermal vents support chemosynthetic archaeal ecosystems.",
    ]
    metas = [
        {"topic": "bio", "id": 0},
        {"topic": "bio", "id": 1},
        {"topic": "cardio", "id": 2},
        {"topic": "geo", "id": 3},
    ]

    doc_vecs = np.ascontiguousarray(model.encode(texts, normalize_embeddings=True), dtype=np.float32)
    q_text = "Represent this sentence for searching relevant passages: How do statins lower cholesterol?"
    q_vec = np.ascontiguousarray(model.encode([q_text], normalize_embeddings=True)[0], dtype=np.float32)

    # 1. VerifiedIndex exact Top-k
    idx = VerifiedIndex.from_numpy(doc_vecs)
    ids, _, cert = idx.search(q_vec, k=2, ordered=True)
    assert int(ids[0]) == 2 and cert.total_docs == 4

    # 2. VerifiedStore Cosine + L2 + filter
    for metric in ("cosine", "l2"):
        store = VerifiedStore(name=f"st_{metric}", dim=doc_vecs.shape[1], metric=metric)
        store.upsert(doc_vecs, payloads=metas, ids=[f"d{i}" for i in range(len(texts))])
        hits, _ = store.search(
            q_vec,
            k=2,
            filter_json=json.dumps({"op": "eq", "key": "topic", "value": "cardio"}),
        )
        assert len(hits) == 1 and hits[0]["id"] == "d2"

    # 3. UltrafineRAGStore
    rag = UltrafineRAGStore.from_texts(
        texts=texts,
        embed_docs=lambda ts: np.ascontiguousarray(
            model.encode(ts, normalize_embeddings=True), dtype=np.float32
        ),
        embed_query=lambda q: np.ascontiguousarray(
            model.encode([f"Represent this sentence for searching relevant passages: {q}"], normalize_embeddings=True)[0],
            dtype=np.float32,
        ),
        metadatas=metas,
    )
    retrieved, rag_cert = rag.retrieve("How do statins lower cholesterol?", k=1)
    assert (
        len(retrieved) == 1
        and "HMG-CoA reductase" in retrieved[0].text
        and rag_cert.total_docs == 4
    )
