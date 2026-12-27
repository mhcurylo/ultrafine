"""Contract and component tests for the LangChain `VectorStore` adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Generator
import warnings

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_tests.integration_tests.vectorstores import VectorStoreIntegrationTests

from ultrafine_vec.integrations.langchain import UltrafineVectorStore


class TestUltrafineVectorStoreStandard(VectorStoreIntegrationTests):
    """Official upstream LangChain `VectorStoreIntegrationTests` (24/24 sync + async, zero overrides)."""

    @pytest.fixture
    def vectorstore(self) -> Generator[UltrafineVectorStore, None, None]:
        store = UltrafineVectorStore(embedding=self.get_embeddings())
        try:
            yield store
        finally:
            store.delete(None)


def test_as_retriever_filters_and_empty_match() -> None:
    emb = DeterministicFakeEmbedding(size=64)
    texts = [f"doc {i}" for i in range(6)]
    metas = [{"tenant": "beta" if i % 2 else "alpha"} for i in range(6)]
    vs = UltrafineVectorStore.from_texts(texts, embedding=emb, metadatas=metas)

    by_dict = vs.as_retriever(search_kwargs={"k": 3, "filter": {"tenant": "beta"}})
    docs = by_dict.invoke("doc 1")
    assert len(docs) == 3
    assert all(d.metadata["tenant"] == "beta" for d in docs)

    by_fn = vs.as_retriever(search_kwargs={"k": 3, "filter": lambda m: m["tenant"] == "alpha"})
    assert all(d.metadata["tenant"] == "alpha" for d in by_fn.invoke("doc 0"))
    assert vs.as_retriever(search_kwargs={"k": 3, "filter": {"tenant": "none"}}).invoke("x") == []

    hits, cert = vs.client.search(np.asarray(emb.embed_query("doc 2"), dtype=np.float32), k=1)
    assert len(hits) == 1 and cert.total_docs == 6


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
        if metric != "cosine":
            # MMR mixes relevance and redundancy, both cosine: Dot / L2 stores refuse it.
            with pytest.raises(ValueError, match="cosine store"):
                vs.max_marginal_relevance_search("Alpha clinical vaccine trial", k=2, fetch_k=4)

    vs = UltrafineVectorStore.from_documents(
        [
            Document(id="d0", page_content=texts[0], metadata=metas[0]),
            Document(id="d1", page_content=texts[1], metadata=metas[1]),
            Document(id="d2", page_content=texts[2], metadata=metas[2]),
            Document(id="d3", page_content=texts[3], metadata=metas[3]),
        ],
        embedding=emb,
        persist_directory=str(tmp_path / "lc_store"),
    )

    f_dict = vs.similarity_search("trial", k=4, filter={"tenant": "alpha"})
    assert len(f_dict) == 2 and all(d.metadata["tenant"] == "alpha" for d in f_dict)
    f_list = vs.similarity_search("trial", k=4, filter={"tenant": ["beta", "gamma"]})
    assert len(f_list) == 2
    f_both = vs.similarity_search("trial", k=4, filter={"tenant": "alpha", "tags": ["biomed"]})
    assert [d.id for d in f_both] == ["d0"]
    f_expr = vs.similarity_search(
        "trial", k=4, filter={"op": "contains", "key": "tags", "value": "clinical"}
    )
    assert len(f_expr) == 2
    f_call = vs.similarity_search("trial", k=4, filter=lambda m: m["tenant"] == "beta")
    assert len(f_call) == 1 and f_call[0].id == "d1"
    assert vs.add_documents([]) == []
    assert len(vs.similarity_search("trial", k=2, filter={})) == 2
    assert vs.similarity_search("trial", k=4, filter=lambda _m: False) == []
    assert vs.max_marginal_relevance_search("trial", k=2, filter=lambda _m: False) == []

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

    save_dir = tmp_path / "manual_save"
    vs.save(save_dir)
    loaded = UltrafineVectorStore.load(save_dir, embedding=emb, mmap=True)
    assert loaded.get_by_ids(["d0"])[0].page_content == texts[0]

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

    ret_res = vs.as_retriever(search_kwargs={"k": 2}).invoke("How do statins lower cholesterol?")
    assert "HMG-CoA reductase" in ret_res[0].page_content


@pytest.mark.parametrize("doc_id", ["1", "007", "doc#3", "6F1C2A34-5B6D-4E7F-8A9B-0C1D2E3F4A5B", "ż"])
def test_document_ids_come_back_as_given(doc_id: str) -> None:
    emb = DeterministicFakeEmbedding(size=8)
    vs = UltrafineVectorStore(embedding=emb)
    assert vs.add_texts(["a", "b"], metadatas=[{"t": 1}, {"t": 2}], ids=[doc_id, "other"]) == [doc_id, "other"]
    seen: list[dict[str, Any]] = []

    def keep(metadata: dict[str, Any]) -> bool:
        seen.append(metadata)
        return bool(metadata["t"] == 1)

    want = Document(id=doc_id, page_content="a", metadata={"t": 1})
    assert vs.similarity_search("a", k=2, filter=keep) == [want]
    assert seen == [{"t": 1}, {"t": 2}]
    assert vs.max_marginal_relevance_search("a", k=1) == [want]
    assert vs.get_by_ids([doc_id]) == [want]
    assert vs.delete([doc_id]) and vs.get_by_ids([doc_id]) == []
    assert len(vs.client) == 1


def test_reserved_metadata_key_is_refused() -> None:
    vs = UltrafineVectorStore(embedding=DeterministicFakeEmbedding(size=8))
    with pytest.raises(ValueError, match="reserved"):
        vs.add_texts(["a"], metadatas=[{"__ultrafine_id__": "x"}])
    with pytest.raises(ValueError, match="reserved"):
        vs.add_texts(["a"], metadatas=[{"__ultrafine_page_content__": "x"}])
    with pytest.raises(ValueError, match="reserved"):
        vs.add_documents([Document(page_content="a", metadata={"__ultrafine_page_content__": "x"})])
    assert len(vs.client) == 0


def test_unsupported_kwargs_raise() -> None:
    emb = DeterministicFakeEmbedding(size=8)
    vs = UltrafineVectorStore(embedding=emb)
    vs.add_texts(["a", "b"], ids=["1", "2"])
    q = emb.embed_query("a")
    calls: list[Callable[[], object]] = [
        lambda: vs.add_texts(["c"], batch_size=4),
        lambda: vs.add_documents([Document(page_content="c")], batch_size=4),
        lambda: vs.delete(["1"], cascade=True),
        lambda: vs.similarity_search_with_score_by_vector(q, k=1, ef=64),
        lambda: vs.max_marginal_relevance_search_by_vector(q, k=1, ef=64),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="does not support"):
            call()
    assert len(vs.similarity_search_with_score_by_vector(q, k=2)) == 2


class PointEmbeddings(Embeddings):
    """Text ``"3"`` is the point ``(3, 0)``, at L2 distance 3 from ``"0"``."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(text), 0.0]


def test_l2_score_threshold_is_a_distance_bound() -> None:
    texts = [str(i) for i in range(1, 41)]
    vs = UltrafineVectorStore.from_texts(texts, embedding=PointEmbeddings(), ids=texts, metric="l2")
    for k in (2, 40):
        near = vs.similarity_search_with_score("0", k=k, score_threshold=30.0)
        assert [(d.id, s) for d, s in near] == [(str(i), float(i)) for i in range(1, min(k, 30) + 1)]
    assert vs.similarity_search_with_score("0", k=2, score_threshold=0.5) == []
    # LangChain applies this threshold itself, to relevance scores: 1 / (1 + distance) here.
    rel = vs.similarity_search_with_relevance_scores("0", k=40, score_threshold=0.25)
    assert [d.id for d, _ in rel] == ["1", "2", "3"]


def test_threads_and_context_manager(tmp_path: Path) -> None:
    emb = DeterministicFakeEmbedding(size=16)
    db = tmp_path / "lc_ctx"
    with UltrafineVectorStore(embedding=emb, persist_directory=db, threads=1) as vs:
        vs.add_texts(["alpha", "beta"], ids=["a", "b"])
        assert [d.id for d in vs.similarity_search("alpha", k=1)] == ["a"]
        assert len(vs.max_marginal_relevance_search("alpha", k=1, fetch_k=2)) == 1
        assert not vs.client.closed
    assert vs.client.closed

    with UltrafineVectorStore.load(db, embedding=emb, threads=1) as loaded:
        assert [d.id for d in loaded.similarity_search("beta", k=1)] == ["b"]
    assert loaded.client.closed

    with pytest.raises(ValueError):
        UltrafineVectorStore(embedding=emb, threads=0)
