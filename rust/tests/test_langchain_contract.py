"""Contract & component tests for LangChain integrations (`BaseRetriever` + `VectorStore`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Generator
import warnings

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_tests.integration_tests.retrievers import RetrieversIntegrationTests
from langchain_tests.integration_tests.vectorstores import VectorStoreIntegrationTests

from ultrafine_vec import UltrafineRAGStore
from ultrafine_vec.integrations.langchain import UltrafineRetriever, UltrafineVectorStore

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


class TestUltrafineVectorStoreStandard(VectorStoreIntegrationTests):
    """Official upstream LangChain `VectorStoreIntegrationTests` (24/24 sync + async, zero overrides)."""

    @pytest.fixture
    def vectorstore(self) -> Generator[UltrafineVectorStore, None, None]:
        store = UltrafineVectorStore(embedding=self.get_embeddings())
        try:
            yield store
        finally:
            store.delete(None)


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


def test_vectorstore_metrics_mmr_filter_retriever_and_persist(tmp_path: Path) -> None:
    emb = DeterministicFakeEmbedding(size=384)
    texts = [
        "Alpha clinical vaccine trial",
        "Beta genomic sequencing study",
        "Gamma protein folding paper",
        "Delta clinical oncology trial",
    ]
    metas = [
        {"tenant": "alpha", "tags": ["clinical", "biomed"]},
        {"tenant": "beta", "tags": ["genetics"]},
        {"tenant": "gamma", "tags": ["biomed"]},
        {"tenant": "alpha", "tags": ["clinical"]},
    ]

    for metric in ("cosine", "l2", "dot"):
        vs = UltrafineVectorStore.from_texts(
            texts,
            embedding=emb,
            metadatas=metas,
            ids=["d0", "d1", "d2", "d3"],
            metric=metric,
        )
        assert vs.embeddings is emb

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rel = vs.similarity_search_with_relevance_scores("Alpha clinical vaccine trial", k=3)
            assert len(rel) == 3
            assert all(0.0 <= sc <= 1.0 for _, sc in rel)
            assert not any("Relevance scores must be between" in str(w.message) for w in caught)

    vs = UltrafineVectorStore.from_documents(
        [
            Document(id="d0", page_content=texts[0], metadata=metas[0]),
            Document(id="d1", page_content=texts[1], metadata=metas[1]),
            Document(id="d2", page_content=texts[2], metadata=metas[2]),
            Document(id="d3", page_content=texts[3], metadata=metas[3]),
        ],
        embedding=emb,
        persist_directory=str(tmp_path / "lc_store"),
        auto_persist=True,
    )

    # Filter dict, FilterExpr JSON dict, callable filter, empty callable filter
    f_dict = vs.similarity_search("trial", k=4, filter={"tenant": "alpha"})
    assert len(f_dict) == 2 and all(d.metadata["tenant"] == "alpha" for d in f_dict)
    f_list = vs.similarity_search("trial", k=4, filter={"tenant": ["beta", "gamma"]})
    assert len(f_list) == 2
    f_expr = vs.similarity_search(
        "trial", k=4, filter={"op": "contains", "key": "tags", "value": "clinical"}
    )
    assert len(f_expr) == 2
    f_call = vs.similarity_search("trial", k=4, filter=lambda m: m["tenant"] == "beta")
    assert len(f_call) == 1 and f_call[0].id == "d1"
    assert vs.similarity_search("trial", k=4, filter=lambda _m: False) == []
    assert vs.max_marginal_relevance_search("trial", k=2, filter=lambda _m: False) == []

    # By vector + MMR + as_retriever modes
    q_vec = emb.embed_query("Alpha clinical vaccine trial")
    by_vec = vs.similarity_search_by_vector(q_vec, k=2)
    assert len(by_vec) == 2 and by_vec[0].id == "d0"

    mmr_docs = vs.max_marginal_relevance_search("Alpha clinical vaccine trial", k=2, fetch_k=4, lambda_mult=0.5)
    assert len(mmr_docs) == 2
    mmr_vec = vs.max_marginal_relevance_search_by_vector(q_vec, k=2, fetch_k=4, lambda_mult=0.5)
    assert mmr_vec == mmr_docs

    for st in ("similarity", "mmr", "similarity_score_threshold"):
        kwargs = {"k": 2} if st != "similarity_score_threshold" else {"k": 2, "score_threshold": 0.0}
        r = vs.as_retriever(search_type=st, search_kwargs=kwargs)
        out = r.invoke("Alpha clinical vaccine trial")
        assert len(out) >= 1

    # Save & load persistence roundtrip
    save_dir = tmp_path / "manual_save"
    vs.save(save_dir)
    loaded = UltrafineVectorStore.load(save_dir, embedding=emb, mmap=True)
    assert loaded.get_by_ids(["d0"])[0].page_content == texts[0]

    # Input length validation
    with pytest.raises(ValueError):
        vs.add_documents([Document(page_content="x")], ids=["a", "b"])
    with pytest.raises(ValueError):
        vs.add_texts(["x"], metadatas=[{}, {}])
    with pytest.raises(ValueError):
        vs.add_texts(["x"], ids=["a", "b"])
    with pytest.raises(ValueError):
        vs.similarity_search("x", filter=12345)


@pytest.mark.real_embed
def test_vectorstore_and_retriever_with_real_fastembed() -> None:
    from langchain_community.embeddings import FastEmbedEmbeddings

    emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    texts = [
        "mRNA vaccines elicit strong neutralizing antibody responses against viral spike proteins.",
        "CRISPR-Cas9 gene editing enables targeted double-strand DNA cleavage.",
        "Statins reduce LDL cholesterol synthesis by inhibiting HMG-CoA reductase.",
        "Deep ocean hydrothermal vents support chemosynthetic archaeal ecosystems.",
    ]
    metas = [{"topic": "bio"}, {"topic": "bio"}, {"topic": "cardio"}, {"topic": "geo"}]

    vs = UltrafineVectorStore.from_texts(texts, embedding=emb, metadatas=metas)
    res = vs.similarity_search("How do statins lower cholesterol?", k=2)
    assert len(res) == 2
    assert "HMG-CoA reductase" in res[0].page_content

    def embed_docs(ts: list[str]) -> np.ndarray:
        return np.asarray(emb.embed_documents(ts), dtype=np.float32)

    def embed_query(q: str) -> np.ndarray:
        return np.asarray(emb.embed_query(q), dtype=np.float32)

    rag_store = UltrafineRAGStore.from_texts(
        texts=texts,
        embed_docs=embed_docs,
        embed_query=embed_query,
        metadatas=metas,
    )
    ret_res = rag_store.as_langchain_retriever(k=2).invoke("How do statins lower cholesterol?")
    assert "HMG-CoA reductase" in ret_res[0].page_content


@pytest.mark.local_st
def test_vectorstore_with_local_sentence_transformers() -> None:
    from langchain_core.embeddings import Embeddings
    from sentence_transformers import SentenceTransformer

    class LocalSTEmbeddings(Embeddings):
        def __init__(self) -> None:
            self.model = SentenceTransformer("BAAI/bge-small-en-v1.5")

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return self.model.encode(texts, normalize_embeddings=True).tolist()

        def embed_query(self, text: str) -> list[float]:
            return self.model.encode([f"Represent this sentence for searching relevant passages: {text}"], normalize_embeddings=True)[0].tolist()

    emb = LocalSTEmbeddings()
    vs = UltrafineVectorStore.from_texts(
        [
            "Statins lower LDL cholesterol by inhibiting HMG-CoA reductase.",
            "Plate tectonics describes the large-scale motion of Earth's lithosphere.",
        ],
        embedding=emb,
    )
    docs = vs.similarity_search("cholesterol enzyme inhibition", k=1)
    assert "HMG-CoA reductase" in docs[0].page_content
