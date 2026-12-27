"""Contract & component tests for the Mem0 `VectorStoreBase` integration.

Includes full 11-method `VectorStoreBase` lifecycle, `search_batch`, strict no-upsert `update`,
concurrent `ThreadPoolExecutor` lock safety, auto-persist reload, Mem0's enhanced filter dict,
and Mem0's `test_score_normalization` & `test_e2e_threshold` invariants. Zero mocks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
import uuid

from mem0.vector_stores.base import VectorStoreBase
import numpy as np
import pytest

from _scifact import D, DOCS, META_KEYS, QUERIES, Q, brute_force
from ultrafine_vec.integrations.mem0 import (
    DistanceStrategy,
    OutputData,
    UltrafineMem0VectorStore,
    mem0_filters_to_expr,
)



def _payloads() -> list[dict[str, Any]]:
    return [{k: d[k] for k in META_KEYS if k in d} | {"data": d["text"]} for d in DOCS]


def _ids() -> list[str]:
    return [d["id"] for d in DOCS]


def _scores(results: list[OutputData]) -> list[float]:
    out: list[float] = []
    for r in results:
        assert r.score is not None
        out.append(r.score)
    return out


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


@pytest.fixture
def store() -> UltrafineMem0VectorStore:
    s = UltrafineMem0VectorStore(
        collection_name="mem0_test", embedding_model_dims=384, distance_strategy="cosine"
    )
    s.insert(vectors=D.tolist(), payloads=_payloads(), ids=_ids())
    return s


def test_contract_shape_insert_get_delete_and_list(store: UltrafineMem0VectorStore) -> None:
    assert isinstance(store, VectorStoreBase)
    assert store.keyword_search("anything") is None
    assert store.list_cols() == ["mem0_test"]

    info = store.col_info()
    assert info["name"] == "mem0_test"
    assert info["count"] == len(DOCS)
    assert info["dimension"] == 384
    assert info["distance"] == "cosine"
    assert info["metric"] == "cosine"

    rec = store.get("doc_03")
    assert isinstance(rec, OutputData)
    assert rec.id == "doc_03" and rec.score is None
    assert rec.payload is not None
    assert rec.payload["tenant"] == DOCS[3]["tenant"]
    assert store.get("does_not_exist") is None

    listed = store.list(top_k=10)
    assert isinstance(listed, list) and len(listed) == 1
    assert len(listed[0]) == 10 and all(isinstance(r, OutputData) for r in listed[0])

    store.delete("doc_03")
    assert store.get("doc_03") is None
    store.delete("does_not_exist")  # silent no-op
    assert store.col_info()["count"] == len(DOCS) - 1

    assert store.insert([]) == []
    auto_ids = store.insert([D[0].tolist()])
    assert len(auto_ids) == 1
    assert uuid.UUID(auto_ids[0])
    auto_rec = store.get(auto_ids[0])
    assert auto_rec is not None
    assert auto_rec.payload == {}

    with pytest.raises(ValueError):
        store.insert([D[0].tolist()], payloads=[{}, {}])
    with pytest.raises(ValueError):
        store.insert([D[0].tolist()], ids=["a", "b"])


def test_search_and_search_batch_accuracy(store: UltrafineMem0VectorStore) -> None:
    for qi in range(len(QUERIES)):
        hits = store.search(query=QUERIES[qi]["text"], vectors=Q[qi].tolist(), top_k=10)
        assert [h.id for h in hits] == brute_force(Q[qi], 10)
        assert all(isinstance(h, OutputData) for h in hits)
        assert all(0.0 <= sc <= 1.0 for sc in _scores(hits))

    assert store.search_batch([], []) == []
    assert store.search_batch([], np.empty((0, 384), dtype=np.float32)) == []  # type: ignore[arg-type]
    batch = store.search_batch(
        [QUERIES[0]["text"], QUERIES[1]["text"]],
        [Q[0].tolist(), Q[1].tolist()],
        top_k=5,
        filters={"tenant": "alpha"},
    )
    assert len(batch) == 2
    assert [h.id for h in batch[0]] == brute_force(Q[0], 5, lambda d: d["tenant"] == "alpha")
    assert [h.id for h in batch[1]] == brute_force(Q[1], 5, lambda d: d["tenant"] == "alpha")

    batch_nd = store.search_batch(
        [QUERIES[0]["text"], QUERIES[1]["text"]],
        Q[:2],  # type: ignore[arg-type]
        top_k=5,
        filters={"tenant": "alpha"},
    )
    assert [[h.id for h in row] for row in batch_nd] == [[h.id for h in row] for row in batch]


def test_strict_no_upsert_update_and_concurrency() -> None:
    s = UltrafineMem0VectorStore(collection_name="strict", embedding_model_dims=384)
    s.insert([D[0].tolist(), D[1].tolist()], [{"v": 0}, {"v": 1}], ["id0", "id1"])

    assert s.update("missing", vector=D[2].tolist(), payload={"v": 2}) is False
    assert s.get("missing") is None

    assert s.update("id0", payload={"v": 10}) is True
    rec0 = s.get("id0")
    assert rec0 is not None and rec0.payload == {"v": 10}
    assert s.update("id0", vector=D[5].tolist()) is True
    rec0 = s.get("id0")
    assert rec0 is not None and rec0.payload == {"v": 10}
    assert s.update("id1", vector=D[2].tolist(), payload={"v": 20}) is True
    rec1 = s.get("id1")
    assert rec1 is not None and rec1.payload == {"v": 20}

    # Deleted record must never be resurrected by update.
    s.delete("id0")
    assert s.update("id0", vector=D[0].tolist(), payload={"v": 99}) is False
    assert s.get("id0") is None

    # Concurrent update vs delete race under ThreadPoolExecutor: never resurrects or raises.
    ids = [f"k_{i}" for i in range(40)]
    s.insert(D[:40].tolist(), [{"idx": i} for i in range(40)], ids)

    def worker(idx: int) -> None:
        vid = f"k_{idx}"
        if idx % 2 == 0:
            s.delete(vid)
            assert s.update(vid, payload={"idx": idx, "resurrected": True}) is False
        else:
            ok = s.update(vid, vector=D[(idx + 1) % 40].tolist(), payload={"idx": idx, "ok": True})
            assert ok is True

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(40)))

    for idx in range(40):
        rec = s.get(f"k_{idx}")
        if idx % 2 == 0:
            assert rec is None
        else:
            assert rec is not None and rec.payload is not None
            assert rec.payload["ok"] is True


@pytest.mark.parametrize("vid", ["1", "007", "doc#3", "6F1C2A34-5B6D-4E7F-8A9B-0C1D2E3F4A5B", "ż"])
def test_ids_come_back_as_given(vid: str) -> None:
    s = UltrafineMem0VectorStore(embedding_model_dims=384)
    assert s.insert([D[0].tolist(), D[1].tolist()], [{"v": 0}, {"v": 1}], [vid, "other"]) == [vid, "other"]
    assert s.update(vid, vector=D[2].tolist()) and s.update(vid, payload={"v": 2})
    want = {"v": 2}
    rec = s.get(vid)
    assert rec is not None and (rec.id, rec.payload) == (vid, want)
    (hit,) = s.search("", D[2].tolist(), top_k=1)
    ((batch_hit,),) = s.search_batch([""], [D[2].tolist()], top_k=1)
    (listed,) = s.list(filters=want)[0]
    assert [(h.id, h.payload) for h in (hit, batch_hit, listed)] == [(vid, want)] * 3
    s.delete(vid)
    assert s.get(vid) is None and s.col_info()["count"] == 1


def test_collection_lifecycle_and_wal_reopen(tmp_path: Path) -> None:
    s = UltrafineMem0VectorStore(
        collection_name="col_a",
        embedding_model_dims=384,
        path=str(tmp_path),
        distance_strategy="cosine",
    )
    s.insert(D[:8].tolist(), _payloads()[:8], _ids()[:8])
    assert s.update("doc_00", payload={"tenant": "updated", "score_rank": 999}) is True
    s.delete("doc_01")
    assert s.list_cols() == ["col_a"]

    s2 = UltrafineMem0VectorStore(
        collection_name="col_b", embedding_model_dims=384, path=str(tmp_path)
    )
    s2.create_col("col_b")
    s2.insert(D[8:10].tolist(), _payloads()[8:10], _ids()[8:10])
    assert s.list_cols() == ["col_a", "col_b"]

    orig_top = [h.id for h in s.search("", Q[0].tolist(), top_k=3)]
    assert s._store is not None
    s._store.close()
    reopened = UltrafineMem0VectorStore(collection_name="col_a", path=str(tmp_path))
    assert reopened.col_info()["count"] == 7
    reopened_rec = reopened.get("doc_00")
    assert reopened_rec is not None and reopened_rec.payload is not None
    assert reopened_rec.payload["tenant"] == "updated"
    assert reopened.get("doc_01") is None
    assert [h.id for h in reopened.search("", Q[0].tolist(), top_k=3)] == orig_top

    reopened.reset()
    assert reopened.col_info()["count"] == 0
    assert reopened.list() == [[]]

    # delete_col removes directory (and second delete_col is a safe no-op).
    reopened.delete_col()
    reopened.delete_col()
    assert not (tmp_path / "col_a").exists()
    assert reopened.col_info() == {"name": "col_a", "count": 0}
    assert reopened.list() == [[]]
    assert reopened.list_cols() == ["col_b"]
    with pytest.raises(ValueError, match="not initialized"):
        reopened.search("", Q[0].tolist())

    mem = UltrafineMem0VectorStore(collection_name="mem", embedding_model_dims=4)
    mem.delete_col()
    assert mem.list_cols() == []
    assert mem.col_info() == {"name": "mem", "count": 0}


FILTER_CASES: list[tuple[str, dict[str, Any], Callable[[dict[str, Any]], bool]]] = [
    ("scalar_eq", {"tenant": "alpha"}, lambda d: d["tenant"] == "alpha"),
    ("list_in_shorthand", {"tenant": ["beta", "gamma"]}, lambda d: d["tenant"] in ("beta", "gamma")),
    ("eq_op", {"tenant": {"eq": "gamma"}}, lambda d: d["tenant"] == "gamma"),
    ("ne_op", {"tenant": {"ne": "alpha"}}, lambda d: d["tenant"] != "alpha"),
    ("gt_op", {"score_rank": {"gt": 40}}, lambda d: d["score_rank"] > 40),
    ("lt_op", {"score_rank": {"lt": 12}}, lambda d: d["score_rank"] < 12),
    ("range_both", {"weight": {"gte": 1.0, "lt": 3.0}}, lambda d: 1.0 - 1e-9 <= d["weight"] < 3.0 - 1e-9),
    (
        "iso_datetime_range",
        {"created_at": {"gte": "2024-03-01T00:00:00Z", "lt": "2024-09-01T00:00:00+02:00"}},
        lambda d: _ts("2024-03-01T00:00:00+00:00") <= _ts(d["created_at"]) < _ts("2024-09-01T00:00:00+02:00"),
    ),
    ("in_op", {"tenant": {"in": ["alpha", "gamma"]}}, lambda d: d["tenant"] in ("alpha", "gamma")),
    ("in_scalar", {"tenant": {"in": "beta"}}, lambda d: d["tenant"] == "beta"),
    ("nin_op", {"tenant": {"nin": ["alpha"]}}, lambda d: d["tenant"] != "alpha"),
    ("contains_str", {"title": {"contains": "human"}}, lambda d: "human" in d["title"]),
    ("icontains_str", {"title": {"icontains": "HUMAN"}}, lambda d: "human" in d["title"].lower()),
    ("contains_list", {"tags": {"contains": "verified"}}, lambda d: "verified" in (d.get("tags") or [])),
    (
        "and_explicit",
        {"AND": [{"tenant": "alpha"}, {"score_rank": {"gte": 30}}]},
        lambda d: d["tenant"] == "alpha" and d["score_rank"] >= 30,
    ),
    (
        "or_dollar",
        {"$or": [{"tenant": "gamma"}, {"score_rank": {"lt": 5}}]},
        lambda d: d["tenant"] == "gamma" or d["score_rank"] < 5,
    ),
    (
        "not_multi",
        {"NOT": [{"tenant": "alpha"}, {"tenant": "beta"}]},
        lambda d: d["tenant"] not in ("alpha", "beta"),
    ),
    (
        "not_single",
        {"$not": [{"tenant": "alpha"}]},
        lambda d: d["tenant"] != "alpha",
    ),
    (
        "and_or_not_nested",
        {
            "$and": [{"tenant": {"in": ["alpha", "beta"]}}],
            "OR": [{"score_rank": {"gt": 50}}, {"tags": {"contains": "clinical"}}],
            "$not": [{"score_rank": {"lt": 10}}],
        },
        lambda d: d["tenant"] in ("alpha", "beta")
        and (d["score_rank"] > 50 or "clinical" in (d.get("tags") or []))
        and not (d["score_rank"] < 10),
    ),
]


@pytest.mark.parametrize("name,flt,pred", FILTER_CASES, ids=[c[0] for c in FILTER_CASES])
def test_enhanced_filters_match_python_truth(
    store: UltrafineMem0VectorStore,
    name: str,
    flt: dict[str, Any],
    pred: Callable[[dict[str, Any]], bool],
) -> None:
    expected_ids = {d["id"] for d in DOCS if pred(d)}
    assert expected_ids and len(expected_ids) < len(DOCS), f"case {name} must partition docs"
    listed = store.list(filters=flt)[0]
    assert {r.id for r in listed} == expected_ids
    hits = store.search(query=QUERIES[2]["text"], vectors=Q[2].tolist(), top_k=7, filters=flt)
    assert [h.id for h in hits] == brute_force(Q[2], 7, pred)


def test_filter_wildcards_dedup_and_validation_errors(store: UltrafineMem0VectorStore) -> None:
    assert mem0_filters_to_expr(None) is None
    assert mem0_filters_to_expr({}) is None
    assert mem0_filters_to_expr({"AND": [{}]}) is None

    assert len(store.list(filters={"tenant": "*"})[0]) == len(DOCS)

    # Conflicting logical aliases in the same dict raise ValueError instead of dropping one.
    duplicate_alias_filters: list[dict[str, Any]] = [
        {"$or": [{"tenant": "alpha"}], "OR": [{"tenant": "beta"}]},
        {"OR": [{"tenant": "alpha"}], "$or": [{"tenant": "beta"}]},
        {"AND": [{"tenant": "alpha"}], "$and": [{"tenant": "beta"}]},
        {"$and": [{"tenant": "alpha"}], "AND": [{"tenant": "beta"}]},
        {"NOT": [{"tenant": "alpha"}], "$not": [{"tenant": "beta"}]},
        {"$not": [{"tenant": "alpha"}], "NOT": [{"tenant": "beta"}]},
    ]
    for dup in duplicate_alias_filters:
        with pytest.raises(ValueError, match="Duplicate logical filter operator"):
            mem0_filters_to_expr(dup)

    bad_filters: list[dict[str, Any]] = [
        {"score_rank": {}},
        {"score_rank": {"bogus": 1}},
        {"score_rank": {"gt": 1, "eq": 2}},
        {"score_rank": {"eq": 1, "ne": 2}},
        {"title": {"icontains": 42}},
        {"AND": "not-a-list"},
        {"OR": [123]},
    ]
    for bad in bad_filters:
        with pytest.raises(ValueError):
            mem0_filters_to_expr(bad)


def _score_norm_vectors() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    dims = 128
    query = rng.standard_normal(dims).astype(np.float32)
    query /= np.linalg.norm(query)

    close = query + rng.standard_normal(dims).astype(np.float32) * 0.1
    close /= np.linalg.norm(close)

    mid = query + rng.standard_normal(dims).astype(np.float32) * 0.5
    mid /= np.linalg.norm(mid)

    far = rng.standard_normal(dims).astype(np.float32)
    far /= np.linalg.norm(far)

    return {
        "query": query.tolist(),
        "docs": [close.tolist(), mid.tolist(), far.tolist()],
        "payloads": [{"label": "close"}, {"label": "mid"}, {"label": "far"}],
        "ids": ["close", "mid", "far"],
    }


def _assert_similarity_scores(results: list[OutputData], *, allow_negative: bool = False) -> None:
    scores = _scores(results)
    labels = []
    for r in results:
        assert r.payload is not None
        labels.append(r.payload["label"])
    assert len(results) == 3
    if not allow_negative:
        assert all(0.0 <= s <= 1.0 for s in scores), f"Scores out of [0, 1]: {scores}"
    assert scores[0] >= scores[1] >= scores[2]
    assert labels[0] == "close"
    threshold = scores[1]
    assert len([sc for sc in scores if sc >= threshold]) >= 2


@pytest.mark.parametrize(
    "distance,allow_negative",
    [("cosine", False), ("euclidean", False), ("inner_product", True)],
)
def test_mem0_score_normalization_and_e2e_threshold(
    distance: DistanceStrategy, allow_negative: bool
) -> None:
    data = _score_norm_vectors()
    s = UltrafineMem0VectorStore(
        collection_name=f"norm_{distance}",
        embedding_model_dims=128,
        distance_strategy=distance,
    )
    s.insert(vectors=data["docs"], payloads=data["payloads"], ids=data["ids"])
    results = s.search(query="", vectors=data["query"], top_k=3)
    _assert_similarity_scores(results, allow_negative=allow_negative)
    if distance == "euclidean":
        assert all(0.0 < sc <= 1.0 for sc in _scores(results))

    # Mirror Mem0's `test_e2e_threshold.py` 5-vector spread & non-inverted threshold check.
    rng = np.random.default_rng(7)
    q = rng.standard_normal(128).astype(np.float32)
    q /= np.linalg.norm(q)
    spread = []
    for scale in (0.05, 0.15, 0.4, 0.8, 1.5):
        v = q + rng.standard_normal(128).astype(np.float32) * scale
        v /= np.linalg.norm(v)
        spread.append(v.tolist())

    s_thr = UltrafineMem0VectorStore(
        collection_name=f"thr_{distance}",
        embedding_model_dims=128,
        distance_strategy=distance,
    )
    s_thr.insert(
        vectors=spread,
        payloads=[{"label": f"doc_{i}"} for i in range(5)],
        ids=[f"id_{i}" for i in range(5)],
    )
    thr_results = s_thr.search(query="", vectors=q.tolist(), top_k=5)
    scores = _scores(thr_results)
    assert scores[0] > scores[-1]
    assert len({round(sc, 6) for sc in scores}) > 1

    if not allow_negative:
        assert all(sc >= 0.0 for sc in scores)
        mid_thresh = (scores[0] + scores[-1]) / 2.0
        kept = [sc for sc in scores if sc >= mid_thresh]
        assert 0 < len(kept) < len(thr_results)
        assert all(sc >= mid_thresh for sc in kept)
        assert len([sc for sc in scores if sc >= 0.99]) < len(thr_results)


@pytest.mark.real_embed
def test_real_fastembed_mem0_roundtrip(tmp_path: Path) -> None:
    from fastembed import TextEmbedding

    model = TextEmbedding("BAAI/bge-small-en-v1.5")
    texts = [
        "mRNA vaccines elicit strong neutralizing antibody responses against viral spike proteins.",
        "CRISPR-Cas9 gene editing enables targeted double-strand DNA cleavage.",
        "Statins reduce LDL cholesterol synthesis by inhibiting HMG-CoA reductase.",
        "Deep ocean hydrothermal vents support chemosynthetic archaeal ecosystems.",
    ]
    vecs = [v.tolist() for v in model.embed(texts)]
    payloads = [{"data": t, "user_id": "alice" if i < 3 else "bob"} for i, t in enumerate(texts)]
    ids = [f"m_{i}" for i in range(len(texts))]

    s = UltrafineMem0VectorStore(
        collection_name="memories",
        embedding_model_dims=384,
        path=str(tmp_path),
        distance_strategy="cosine",
    )
    s.insert(vectors=vecs, payloads=payloads, ids=ids)

    q_vec = next(iter(model.query_embed(["How do statins lower cholesterol?"]))).tolist()
    hits = s.search(query="statins", vectors=q_vec, top_k=2, filters={"user_id": "alice"})
    assert len(hits) == 2
    assert hits[0].payload is not None
    assert "HMG-CoA reductase" in hits[0].payload["data"]


def test_mem0_constructor_is_keyword_only() -> None:
    with pytest.raises(TypeError, match="positional"):
        UltrafineMem0VectorStore("name", 4)  # type: ignore[call-arg]


def test_threads_and_context_manager(tmp_path: Path) -> None:
    with UltrafineMem0VectorStore(
        collection_name="ctx",
        embedding_model_dims=384,
        path=str(tmp_path),
        threads=1,
    ) as s:
        assert s.threads == 1
        s.insert(D[:6].tolist(), _payloads()[:6], _ids()[:6])
        assert len(s.search("", Q[0].tolist(), top_k=2)) == 2
        assert len(s.search_batch([""], [Q[0].tolist()], top_k=2)) == 1
        assert s._store is not None and not s._store.closed
    assert s._store is not None and s._store.closed

    # Reopening immediately succeeds because `__exit__` released `.lock`.
    with UltrafineMem0VectorStore(collection_name="ctx", path=str(tmp_path), threads=1) as reopened:
        assert reopened.col_info()["count"] == 6
        reopened.delete_col()
    # Exiting after `delete_col()` (no open store) is a safe no-op.

    with pytest.raises(ValueError):
        UltrafineMem0VectorStore(embedding_model_dims=4, threads=0)
