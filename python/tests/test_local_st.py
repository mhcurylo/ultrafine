"""Local PyTorch `sentence-transformers` end-to-end tests (excluded from CI)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ultrafine_vec import VerifiedStore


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

    for metric in ("cosine", "l2"):
        store = VerifiedStore(name=f"st_{metric}", dim=doc_vecs.shape[1], metric=metric)
        store.upsert(doc_vecs, payloads=metas, ids=range(len(texts)))
        hits, _ = store.search(
            q_vec,
            k=2,
            filter=json.dumps({"op": "eq", "key": "topic", "value": "cardio"}),
        )
        assert len(hits) == 1 and hits[0]["id"] == 2
        hits, cert = store.search(q_vec, k=2)
        assert hits[0]["id"] == 2 and cert.total_docs == 4
