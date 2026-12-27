"""Contract & component tests for the LlamaIndex `BasePydanticVectorStore` integration.

LlamaIndex ships no shared vector-store conformance suite, so this file exercises the full
`BasePydanticVectorStore` surface against real `VerifiedStore` instances seeded with the
checked-in `scifact_mini_bge` fixture (64 real BGE-small vectors + 8 real queries). No mocks.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import fsspec
import numpy as np
import pytest
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
)

from _scifact import D, DOCS, META_KEYS, QUERIES, Q, brute_force
from ultrafine_vec import VerifiedStore
from ultrafine_vec.integrations.llamaindex import (
    UltrafineLlamaIndexVectorStore,
    metadata_filters_to_expr,
)

if TYPE_CHECKING:
    from ultrafine_vec import Metric



def _make_nodes() -> list[TextNode]:
    nodes = []
    for i, d in enumerate(DOCS):
        nodes.append(
            TextNode(
                id_=d["id"],
                text=d["text"],
                metadata={k: d[k] for k in META_KEYS if k in d},
                embedding=D[i].tolist(),
                relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=d["doc_id"])},
            )
        )
    return nodes


def _cos(q: np.ndarray, doc_idx: int) -> float:
    return float(D[doc_idx] @ q / (np.linalg.norm(D[doc_idx]) * np.linalg.norm(q)))


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


@pytest.fixture
def store() -> UltrafineLlamaIndexVectorStore:
    s = UltrafineLlamaIndexVectorStore()
    s.add(_make_nodes())
    return s


class FixtureEmbedding(BaseEmbedding):
    """Deterministic lookup embedder over the real checked-in BGE vectors (no network, no model)."""

    def _lookup(self, text: str) -> list[float]:
        for raw in (text, text.split("\n\n", 1)[-1]):
            body = raw.strip()
            for i, q in enumerate(QUERIES):
                if q["text"].strip() == body:
                    return list(map(float, Q[i]))
            for i, d in enumerate(DOCS):
                if d["text"].strip() == body:
                    return list(map(float, D[i]))
        raise KeyError(text)

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._lookup(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._lookup(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._lookup(text)


def test_contract_shape_and_client() -> None:
    s = UltrafineLlamaIndexVectorStore(metric="cosine", dim=384)
    assert BasePydanticVectorStore in type(s).__mro__
    assert s.stores_text is True
    assert s.flat_metadata is False
    assert s.is_embedding_query is True
    assert UltrafineLlamaIndexVectorStore.class_name() == "UltrafineLlamaIndexVectorStore"
    assert isinstance(s.client, VerifiedStore)
    assert s.client.dim == 384
    assert s.add([]) == []


def test_add_returns_ids_and_roundtrips_nodes(store: UltrafineLlamaIndexVectorStore) -> None:
    assert len(store.client) == len(DOCS)
    got = store.get_nodes(node_ids=["doc_03", "missing", "doc_00"])
    assert [n.node_id for n in got] == ["doc_03", "doc_00"]
    n3 = got[0]
    assert n3.get_content() == DOCS[3]["text"]
    assert n3.ref_doc_id == DOCS[3]["doc_id"]
    assert n3.metadata == {k: DOCS[3][k] for k in META_KEYS if k in DOCS[3]}
    assert n3.embedding is None
    assert len(store.get_nodes()) == len(DOCS)


def test_add_is_idempotent_upsert(store: UltrafineLlamaIndexVectorStore) -> None:
    replacement = TextNode(id_="doc_00", text="rewritten", metadata={"tenant": "zeta"}, embedding=D[1].tolist())
    assert store.add([replacement]) == ["doc_00"]
    assert len(store.client) == len(DOCS)
    (n,) = store.get_nodes(node_ids=["doc_00"])
    assert n.get_content() == "rewritten" and n.metadata == {"tenant": "zeta"}
    assert n.ref_doc_id is None


@pytest.mark.parametrize("node_id", ["1", "007", "doc#3", "6F1C2A34-5B6D-4E7F-8A9B-0C1D2E3F4A5B", "ż"])
def test_node_ids_come_back_as_given(node_id: str) -> None:
    s = UltrafineLlamaIndexVectorStore()
    s.add([TextNode(id_="other", text="o", metadata={"t": 1}, embedding=D[1].tolist())])
    node = TextNode(id_=node_id, text="x", metadata={"t": 1}, embedding=D[0].tolist())
    assert s.add([node]) == [node_id]
    query = VectorStoreQuery(query_embedding=D[0].tolist(), similarity_top_k=1, node_ids=[node_id])
    assert s.query(query).ids == [node_id]
    same_tenant = _f("t", 1, FilterOperator.EQ)
    for filters in (None, same_tenant):
        (got,) = s.get_nodes(node_ids=[node_id], filters=filters)
        assert got.node_id == node_id and got.metadata == {"t": 1}
    s.delete_nodes(node_ids=[node_id], filters=same_tenant)
    assert [n.node_id for n in s.get_nodes()] == ["other"]


def test_add_without_embedding_raises() -> None:
    s = UltrafineLlamaIndexVectorStore()
    with pytest.raises(ValueError):
        s.add([TextNode(id_="x", text="no embedding")])


@pytest.mark.parametrize("qi", range(len(QUERIES)))
def test_default_query_matchesbrute_force(store: UltrafineLlamaIndexVectorStore, qi: int) -> None:
    res = store.query(VectorStoreQuery(query_embedding=Q[qi].tolist(), similarity_top_k=10))
    assert res.ids is not None and res.nodes is not None and res.similarities is not None
    assert res.ids == brute_force(Q[qi], 10)
    assert [n.node_id for n in res.nodes] == res.ids
    expected = [_cos(Q[qi], int(i[4:])) for i in res.ids]
    np.testing.assert_allclose(res.similarities, expected, atol=2e-3)
    assert res.similarities == sorted(res.similarities, reverse=True)


def test_query_node_ids_and_doc_ids(store: UltrafineLlamaIndexVectorStore) -> None:
    allowed = ["doc_10", "doc_20", "doc_30", "doc_40"]
    res = store.query(VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=10, node_ids=allowed))
    assert res.ids == brute_force(Q[0], 10, lambda d: d["id"] in allowed)

    parents = ["parent_01", "parent_05"]
    res = store.query(VectorStoreQuery(query_embedding=Q[1].tolist(), similarity_top_k=10, doc_ids=parents))
    assert res.ids == brute_force(Q[1], 10, lambda d: d["doc_id"] in parents)
    assert res.nodes is not None
    assert all(n.ref_doc_id in parents for n in res.nodes)

    # LlamaIndex convention (`as_retriever()` on text-storing stores passes `node_ids=[]`).
    unrestricted = store.query(
        VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=3, node_ids=[], doc_ids=[])
    )
    assert unrestricted.ids == brute_force(Q[0], 3)
    none_match = store.query(
        VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=3, node_ids=["missing"])
    )
    assert none_match.ids == [] and none_match.nodes == [] and none_match.similarities == []


def test_mmr_query(store: UltrafineLlamaIndexVectorStore) -> None:
    q = Q[2].tolist()
    top = brute_force(Q[2], 5)
    res = store.query(VectorStoreQuery(query_embedding=q, similarity_top_k=5, mode=VectorStoreQueryMode.MMR))
    assert res.ids is not None and res.similarities is not None
    assert len(res.ids) == 5 and len(set(res.ids)) == 5
    assert res.ids[0] == top[0]
    assert len(res.similarities) == 5

    # lambda = 1.0 => pure relevance => identical to dense Top-k.
    pure = store.query(
        VectorStoreQuery(query_embedding=q, similarity_top_k=5, mode=VectorStoreQueryMode.MMR, mmr_threshold=1.0)
    )
    assert pure.ids is not None
    assert pure.ids == top
    via_kwargs = store.query(
        VectorStoreQuery(query_embedding=q, similarity_top_k=5, mode=VectorStoreQueryMode.MMR),
        mmr_threshold=1.0,
        mmr_prefetch_k=64,
    )
    assert via_kwargs.ids == top
    factor = store.query(
        VectorStoreQuery(query_embedding=q, similarity_top_k=3, mode=VectorStoreQueryMode.MMR), mmr_prefetch_factor=2.0
    )
    assert factor.ids is not None
    assert len(factor.ids) == 3

    filtered = store.query(
        VectorStoreQuery(
            query_embedding=q,
            similarity_top_k=4,
            mode=VectorStoreQueryMode.MMR,
            filters=MetadataFilters(filters=[MetadataFilter(key="tenant", value="beta")]),
        )
    )
    assert filtered.ids is not None and filtered.nodes is not None
    assert len(filtered.ids) == 4 and all(n.metadata["tenant"] == "beta" for n in filtered.nodes)

    with pytest.raises(ValueError, match="mmr_threshold"):
        store.query(VectorStoreQuery(query_embedding=q, mode=VectorStoreQueryMode.MMR), mmr_threshold=1.5)
    with pytest.raises(ValueError, match="mutually exclusive"):
        store.query(VectorStoreQuery(query_embedding=q, mode=VectorStoreQueryMode.MMR), mmr_prefetch_k=8, mmr_prefetch_factor=2.0)


def test_query_errors(store: UltrafineLlamaIndexVectorStore) -> None:
    with pytest.raises(ValueError, match="query_embedding"):
        store.query(VectorStoreQuery(query_str="text only"))
    with pytest.raises(ValueError, match="Unsupported query mode"):
        store.query(VectorStoreQuery(query_embedding=Q[0].tolist(), mode=VectorStoreQueryMode.HYBRID))
    with pytest.raises(ValueError):
        store.query(VectorStoreQuery(query_embedding=[0.1, 0.2]))


def test_empty_store_query() -> None:
    s = UltrafineLlamaIndexVectorStore()
    res = s.query(VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=4))
    assert res.ids == [] and res.nodes == []


@pytest.mark.parametrize("metric", ["l2", "dot"])
def test_l2_and_dot_similarity_semantics(metric: Metric) -> None:
    s = UltrafineLlamaIndexVectorStore(metric=metric)
    s.add(_make_nodes())
    res = s.query(VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=8))
    assert res.ids is not None and res.similarities is not None
    assert len(res.ids) == 8
    assert res.similarities == sorted(res.similarities, reverse=True)
    if metric == "l2":
        assert all(0.0 < sim <= 1.0 for sim in res.similarities)
        dists = np.linalg.norm(D - Q[0], axis=1)
        expected = [DOCS[i]["id"] for i in np.argsort(dists, kind="stable")[:8]]
        assert res.ids == expected
    else:
        dots = D @ Q[0]
        expected = [DOCS[i]["id"] for i in np.argsort(-dots, kind="stable")[:8]]
        assert res.ids == expected


def _f(key: str, value: Any, op: FilterOperator) -> MetadataFilters:
    return MetadataFilters(filters=[MetadataFilter(key=key, value=value, operator=op)])


def _is_empty(v: Any) -> bool:
    return v is None or v == "" or v == []


FILTER_CASES: list[tuple[str, MetadataFilters, Callable[[dict[str, Any]], bool]]] = [
    ("eq", _f("tenant", "alpha", FilterOperator.EQ), lambda d: d["tenant"] == "alpha"),
    ("ne", _f("tenant", "alpha", FilterOperator.NE), lambda d: d["tenant"] != "alpha"),
    ("gt", _f("score_rank", 40, FilterOperator.GT), lambda d: d["score_rank"] > 40),
    ("gte", _f("weight", 3.2, FilterOperator.GTE), lambda d: d["weight"] >= 3.2 - 1e-9),
    ("lt", _f("score_rank", 10, FilterOperator.LT), lambda d: d["score_rank"] < 10),
    ("lte", _f("weight", 1.0, FilterOperator.LTE), lambda d: d["weight"] <= 1.0 + 1e-9),
    ("in", _f("tenant", ["beta", "gamma"], FilterOperator.IN), lambda d: d["tenant"] in ("beta", "gamma")),
    ("in_scalar", _f("tenant", "beta", FilterOperator.IN), lambda d: d["tenant"] == "beta"),
    ("nin", _f("tenant", ["alpha"], FilterOperator.NIN), lambda d: d["tenant"] != "alpha"),
    (
        "any",
        _f("tags", ["clinical", "genetics"], FilterOperator.ANY),
        lambda d: bool(set(d.get("tags") or []) & {"clinical", "genetics"}),
    ),
    (
        "all",
        _f("tags", ["clinical", "genetics"], FilterOperator.ALL),
        lambda d: {"clinical", "genetics"} <= set(d.get("tags") or []),
    ),
    ("text_match", _f("title", "human", FilterOperator.TEXT_MATCH), lambda d: "human" in d["title"]),
    (
        "text_match_insensitive",
        _f("title", "HUMAN", FilterOperator.TEXT_MATCH_INSENSITIVE),
        lambda d: "human" in d["title"].lower(),
    ),
    ("contains", _f("tags", "verified", FilterOperator.CONTAINS), lambda d: "verified" in (d.get("tags") or [])),
    ("is_empty_tags", _f("tags", None, FilterOperator.IS_EMPTY), lambda d: _is_empty(d.get("tags"))),
    ("is_empty_note", _f("optional_note", None, FilterOperator.IS_EMPTY), lambda d: _is_empty(d.get("optional_note"))),
    (
        "iso_datetime_range",
        MetadataFilters(
            filters=[
                MetadataFilter(key="created_at", value="2024-03-01T00:00:00Z", operator=FilterOperator.GTE),
                MetadataFilter(key="created_at", value="2024-09-01T00:00:00+02:00", operator=FilterOperator.LT),
            ]
        ),
        lambda d: _ts("2024-03-01T00:00:00+00:00") <= _ts(d["created_at"]) < _ts("2024-09-01T00:00:00+02:00"),
    ),
    (
        "or",
        MetadataFilters(
            filters=[
                MetadataFilter(key="tenant", value="gamma"),
                MetadataFilter(key="score_rank", value=5, operator=FilterOperator.LT),
            ],
            condition=FilterCondition.OR,
        ),
        lambda d: d["tenant"] == "gamma" or d["score_rank"] < 5,
    ),
    (
        "not_multi",
        MetadataFilters(
            filters=[MetadataFilter(key="tenant", value="alpha"), MetadataFilter(key="tenant", value="beta")],
            condition=FilterCondition.NOT,
        ),
        lambda d: d["tenant"] not in ("alpha", "beta"),
    ),
    (
        "not_single",
        MetadataFilters(filters=[MetadataFilter(key="tenant", value="alpha")], condition=FilterCondition.NOT),
        lambda d: d["tenant"] != "alpha",
    ),
    (
        "nested_and_or",
        MetadataFilters(
            filters=[
                MetadataFilter(key="tenant", value="alpha"),
                MetadataFilters(
                    filters=[
                        MetadataFilter(key="score_rank", value=50, operator=FilterOperator.GT),
                        MetadataFilter(key="tags", value="clinical", operator=FilterOperator.CONTAINS),
                    ],
                    condition=FilterCondition.AND,
                ),
            ],
            condition=FilterCondition.OR,
        ),
        lambda d: d["tenant"] == "alpha" or (d["score_rank"] > 50 and "clinical" in (d.get("tags") or [])),
    ),
]


@pytest.mark.parametrize("name,filters,pred", FILTER_CASES, ids=[c[0] for c in FILTER_CASES])
def test_filters_match_python_truth(
    store: UltrafineLlamaIndexVectorStore,
    name: str,
    filters: MetadataFilters,
    pred: Callable[[dict[str, Any]], bool],
) -> None:
    expected_ids = {d["id"] for d in DOCS if pred(d)}
    assert expected_ids, f"filter case {name} must match at least one doc"
    assert len(expected_ids) < len(DOCS), f"filter case {name} must exclude at least one doc"
    assert {n.node_id for n in store.get_nodes(filters=filters)} == expected_ids
    res = store.query(VectorStoreQuery(query_embedding=Q[3].tolist(), similarity_top_k=7, filters=filters))
    assert res.ids == brute_force(Q[3], 7, pred)


def test_filter_translation_edge_cases() -> None:
    assert metadata_filters_to_expr(None) is None
    assert metadata_filters_to_expr(MetadataFilters(filters=[])) is None
    assert metadata_filters_to_expr(MetadataFilters(filters=[MetadataFilters(filters=[])])) is None
    with pytest.raises(ValueError, match="TEXT_MATCH"):
        metadata_filters_to_expr(_f("title", 5, FilterOperator.TEXT_MATCH))
    with pytest.raises(ValueError, match="TEXT_MATCH_INSENSITIVE"):
        metadata_filters_to_expr(_f("title", 5, FilterOperator.TEXT_MATCH_INSENSITIVE))


def test_get_nodes_with_ids_and_filters(store: UltrafineLlamaIndexVectorStore) -> None:
    got = store.get_nodes(node_ids=["doc_00", "doc_01", "doc_03"], filters=_f("tenant", "alpha", FilterOperator.EQ))
    assert sorted(n.node_id for n in got) == ["doc_00", "doc_03"]


def test_delete_ref_doc_cascade(store: UltrafineLlamaIndexVectorStore) -> None:
    children = {d["id"] for d in DOCS if d["doc_id"] == "parent_00"}
    assert len(children) > 1
    store.delete("parent_00")
    remaining = {n.node_id for n in store.get_nodes()}
    assert remaining == {d["id"] for d in DOCS} - children
    store.delete("parent_does_not_exist")
    assert len(store.client) == len(remaining)


def test_delete_nodes_variants(store: UltrafineLlamaIndexVectorStore) -> None:
    store.delete_nodes()
    store.delete_nodes(node_ids=[])
    assert len(store.client) == len(DOCS)
    assert len(store.get_nodes(node_ids=[])) == len(DOCS)

    store.delete_nodes(node_ids=["doc_00", "missing"])
    assert store.get_nodes(node_ids=["doc_00"]) == []

    store.delete_nodes(node_ids=["doc_01", "doc_02", "doc_03"], filters=_f("tenant", "beta", FilterOperator.EQ))
    left = {n.node_id for n in store.get_nodes(node_ids=["doc_01", "doc_02", "doc_03"])}
    assert left == {"doc_02", "doc_03"}

    store.delete_nodes(filters=_f("tenant", "gamma", FilterOperator.EQ))
    assert store.get_nodes(filters=_f("tenant", "gamma", FilterOperator.EQ)) == []

    store.clear()
    assert len(store.client) == 0 and store.get_nodes() == []


def test_persist_and_from_persist_dir(store: UltrafineLlamaIndexVectorStore, tmp_path: Path) -> None:
    persist_path = tmp_path / "default__vector_store.json"
    store.persist(str(persist_path))
    loaded = UltrafineLlamaIndexVectorStore.from_persist_dir(str(tmp_path))
    assert loaded.client.is_mmap_backed
    assert loaded.metric == "cosine"
    q = VectorStoreQuery(query_embedding=Q[4].tolist(), similarity_top_k=5)
    assert loaded.query(q).ids == store.query(q).ids
    loaded.client.close()

    by_path = UltrafineLlamaIndexVectorStore.from_persist_path(str(persist_path), mmap=False)
    assert not by_path.client.is_mmap_backed and len(by_path.client) == len(DOCS)


def test_storage_context_persist_roundtrip(store: UltrafineLlamaIndexVectorStore, tmp_path: Path) -> None:
    ctx = StorageContext.from_defaults(vector_store=store)
    ctx.persist(persist_dir=str(tmp_path))
    loaded = UltrafineLlamaIndexVectorStore.from_persist_dir(str(tmp_path), namespace="default")
    assert len(loaded.client) == len(DOCS)


def test_non_local_fs_rejected(store: UltrafineLlamaIndexVectorStore, tmp_path: Path) -> None:
    mem_fs = fsspec.filesystem("memory")
    with pytest.raises(NotImplementedError):
        store.persist("/vs", fs=mem_fs)
    with pytest.raises(NotImplementedError):
        UltrafineLlamaIndexVectorStore.from_persist_path("/vs", fs=mem_fs)
    store.persist(str(tmp_path / "local"), fs=fsspec.filesystem("file"))
    assert (tmp_path / "local" / "manifest.json").exists()
    assert (tmp_path / "local" / "gen_000001" / "segment.bin").exists()


def test_wal_reopen(tmp_path: Path) -> None:
    d = tmp_path / "auto"
    s = UltrafineLlamaIndexVectorStore(collection_name="li", persist_dir=str(d))
    s.add(_make_nodes()[:8])
    s.delete("parent_00")
    s.client.close()
    reopened = UltrafineLlamaIndexVectorStore(collection_name="li", persist_dir=str(d))
    assert {n.node_id for n in reopened.get_nodes()} == {d["id"] for d in DOCS[:8] if d["doc_id"] != "parent_00"}
    assert reopened.client.info()["name"] == "li"


async def test_async_crud_and_query() -> None:
    s = UltrafineLlamaIndexVectorStore()
    ids = await s.async_add(_make_nodes())
    assert len(ids) == len(DOCS)
    res = await s.aquery(VectorStoreQuery(query_embedding=Q[5].tolist(), similarity_top_k=3))
    assert res.ids == brute_force(Q[5], 3)
    got = await s.aget_nodes(node_ids=["doc_05"])
    assert got[0].node_id == "doc_05"
    await s.adelete_nodes(node_ids=["doc_05"])
    assert await s.aget_nodes(node_ids=["doc_05"]) == []
    await s.adelete("parent_02")
    assert all(n.ref_doc_id != "parent_02" for n in await s.aget_nodes())
    results = await asyncio.gather(
        *(s.aquery(VectorStoreQuery(query_embedding=Q[i].tolist(), similarity_top_k=2)) for i in range(4))
    )
    assert all(r.ids is not None and len(r.ids) == 2 for r in results)
    await s.aclear()
    assert len(s.client) == 0


def test_vector_store_index_as_retriever(store: UltrafineLlamaIndexVectorStore) -> None:
    index = VectorStoreIndex.from_vector_store(store, embed_model=FixtureEmbedding())
    retriever = index.as_retriever(similarity_top_k=4)
    for qi in (0, 6):
        hits = retriever.retrieve(QUERIES[qi]["text"])
        assert [h.node.node_id for h in hits] == brute_force(Q[qi], 4)
        assert all(h.score is not None for h in hits)
        assert hits[0].node.get_content() == next(d["text"] for d in DOCS if d["id"] == hits[0].node.node_id)

    filtered = index.as_retriever(
        similarity_top_k=3, filters=MetadataFilters(filters=[MetadataFilter(key="tenant", value="gamma")])
    ).retrieve(QUERIES[1]["text"])
    assert [h.node.node_id for h in filtered] == brute_force(Q[1], 3, lambda d: d["tenant"] == "gamma")

    mmr = index.as_retriever(similarity_top_k=3, vector_store_query_mode=VectorStoreQueryMode.MMR).retrieve(QUERIES[2]["text"])
    assert len(mmr) == 3


def test_vector_store_index_insert_path() -> None:
    s = UltrafineLlamaIndexVectorStore()
    ctx = StorageContext.from_defaults(vector_store=s)
    nodes = [TextNode(id_=d["id"], text=d["text"], metadata={"tenant": d["tenant"]}) for d in DOCS[:16]]
    index = VectorStoreIndex(nodes, storage_context=ctx, embed_model=FixtureEmbedding())
    assert len(s.client) == 16
    hits = index.as_retriever(similarity_top_k=1).retrieve(DOCS[7]["text"])
    assert hits[0].node.node_id == DOCS[7]["id"]


@pytest.mark.real_embed
def test_real_fastembed_vector_store_index() -> None:
    from fastembed import TextEmbedding

    model = TextEmbedding("BAAI/bge-small-en-v1.5")

    class FastEmbedLI(BaseEmbedding):
        def _get_query_embedding(self, query: str) -> list[float]:
            return list(map(float, next(iter(model.query_embed([query])))))

        async def _aget_query_embedding(self, query: str) -> list[float]:
            return self._get_query_embedding(query)

        def _get_text_embedding(self, text: str) -> list[float]:
            return list(map(float, next(iter(model.embed([text])))))

    texts = [
        "mRNA vaccines elicit strong neutralizing antibody responses against viral spike proteins.",
        "CRISPR-Cas9 gene editing enables targeted double-strand DNA cleavage.",
        "Statins reduce LDL cholesterol synthesis by inhibiting HMG-CoA reductase.",
        "Deep ocean hydrothermal vents support chemosynthetic archaeal ecosystems.",
    ]
    s = UltrafineLlamaIndexVectorStore()
    ctx = StorageContext.from_defaults(vector_store=s)
    index = VectorStoreIndex([TextNode(text=t) for t in texts], storage_context=ctx, embed_model=FastEmbedLI())
    hits = index.as_retriever(similarity_top_k=2).retrieve("How do statins lower cholesterol?")
    assert "HMG-CoA reductase" in hits[0].node.get_content()


def test_unsupported_kwargs_raise() -> None:
    s = UltrafineLlamaIndexVectorStore()
    s.add(_make_nodes())
    calls: list[Callable[[], object]] = [
        lambda: s.add(_make_nodes(), batch_size=4),
        lambda: s.delete("doc", cascade=True),
        lambda: s.delete_nodes(["n"], cascade=True),
        lambda: s.query(VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=1), ef=64),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="does not support"):
            call()


async def test_threads_context_manager_and_pydantic_literals(tmp_path: Path) -> None:
    db = tmp_path / "li_ctx"
    with UltrafineLlamaIndexVectorStore(persist_dir=str(db), threads=1) as s:
        assert s.threads == 1
        s.add(_make_nodes()[:8])
        q = VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=2)
        assert (await s.aquery(q)).ids == s.query(q).ids
        assert len(s.query(VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=2, mode=VectorStoreQueryMode.MMR)).ids or []) == 2
        assert not s.client.closed
    assert s.client.closed

    with UltrafineLlamaIndexVectorStore.from_persist_path(str(db), threads=1) as loaded:
        assert loaded.threads == 1
        assert len(loaded.get_nodes()) == 8
    assert loaded.client.closed

    with pytest.raises(ValueError):
        UltrafineLlamaIndexVectorStore(threads=0)
    with pytest.raises(ValueError):
        UltrafineLlamaIndexVectorStore(metric="euclid")
    with pytest.raises(ValueError):
        UltrafineLlamaIndexVectorStore(durability="none")
