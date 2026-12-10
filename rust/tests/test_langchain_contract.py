"""Contract & component tests for LangChain integrations (`BaseRetriever` in v0.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings
from langchain_tests.integration_tests.retrievers import RetrieversIntegrationTests

from ultrafine_vec import UltrafineRAGStore
from ultrafine_vec.integrations.langchain import UltrafineRetriever

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _build_scifact_rag_store() -> tuple[UltrafineRAGStore, str]:
    npz = np.load(FIXTURES_DIR / "scifact_mini_bge.npz", allow_pickle=False)
    meta = json.loads((FIXTURES_DIR / "scifact_mini_bge.json").read_text(encoding="utf-8"))
    D = np.ascontiguousarray(npz["D_fp32"], dtype=np.float32)
    Q = np.ascontiguousarray(npz["Q_fp32"], dtype=np.float32)

    texts = [d["text"] for d in meta["docs"]]
    metas = [{"tenant": d["tenant"], "score_rank": d["score_rank"]} for d in meta["docs"]]
    query_map = {q["text"]: Q[i] for i, q in enumerate(meta["queries"])}

    def embed_docs(_t: list[str]) -> np.ndarray:
        return D

    def embed_query(q: str) -> np.ndarray:
        return query_map.get(q, Q[0])

    store = UltrafineRAGStore.from_texts(
        texts=texts,
        embed_docs=embed_docs,
        embed_query=embed_query,
        metadatas=metas,
    )
    return store, meta["queries"][0]["text"]


class TestUltrafineRetrieverStandard(RetrieversIntegrationTests):
    """Official upstream LangChain `RetrieversIntegrationTests` contract (zero overrides)."""

    @property
    def retriever_constructor(self) -> type[UltrafineRetriever]:
        return UltrafineRetriever

    @property
    def retriever_constructor_params(self) -> dict[str, Any]:
        store, _ = _build_scifact_rag_store()
        return {"store": store, "k": 4}

    @property
    def retriever_query_example(self) -> str:
        _, q_example = _build_scifact_rag_store()
        return q_example


def test_retriever_filter_and_empty_match() -> None:
    store, q_example = _build_scifact_rag_store()
    retriever = store.as_langchain_retriever(
        k=3, filter_fn=lambda m: m["tenant"] == "beta"
    )
    docs = retriever.invoke(q_example)
    assert len(docs) == 3
    assert all(d.metadata["tenant"] == "beta" for d in docs)

    empty_docs = retriever.invoke(
        q_example, filter_fn=lambda m: m["tenant"] == "does_not_exist"
    )
    assert empty_docs == []


@pytest.mark.real_embed
def test_retriever_with_real_fastembed() -> None:
    from langchain_community.embeddings import FastEmbedEmbeddings

    emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    texts = [
        "mRNA vaccines elicit strong neutralizing antibody responses against viral spike proteins.",
        "CRISPR-Cas9 gene editing enables targeted double-strand DNA cleavage.",
        "Statins reduce LDL cholesterol synthesis by inhibiting HMG-CoA reductase.",
        "Deep ocean hydrothermal vents support chemosynthetic archaeal ecosystems.",
    ]
    metas = [{"topic": "bio"}, {"topic": "bio"}, {"topic": "cardio"}, {"topic": "geo"}]

    def embed_docs(ts: list[str]) -> np.ndarray:
        return np.asarray(emb.embed_documents(ts), dtype=np.float32)

    def embed_query(q: str) -> np.ndarray:
        return np.asarray(emb.embed_query(q), dtype=np.float32)

    store = UltrafineRAGStore.from_texts(
        texts=texts,
        embed_docs=embed_docs,
        embed_query=embed_query,
        metadatas=metas,
    )
    retriever = store.as_langchain_retriever(k=2)
    res = retriever.invoke("How do statins lower cholesterol?")
    assert len(res) == 2
    assert "HMG-CoA reductase" in res[0].page_content
