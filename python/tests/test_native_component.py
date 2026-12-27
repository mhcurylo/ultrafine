"""Component tests for the native `_VerifiedIndex`, `VerifiedStore` and `SearchCertificate`."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import threading
from typing import Any, Callable
import uuid

import numpy as np
import pytest

from ultrafine_vec import (
    BLOCK_SIZE,
    S_REF,
    CorruptIndexError,
    FilterDict,
    FilterLike,
    ListCursor,
    ReadOnlyStoreError,
    HybridSearchResult,
    RecordId,
    RecordIdLike,
    ScrubCursor,
    SearchCertificate,
    SearchResult,
    SparseSearchResult,
    StoreClosedError,
    StoreLockedError,
    StorePoisonedError,
    StoreView,
    StoredRecord,
    UltrafineError,
    UltrafineValueError,
    UnsupportedFormatError,
    VerifiedStore,
    fsync_enabled,
    record_id_from_name,
    rrf_fuse,
    set_fsync_enabled,
    store_from_texts,
)
from ultrafine_vec._native import UltrafineIndexError, _VerifiedIndex as VerifiedIndex

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "rust" / "tests" / "fixtures"


def _load_scifact_mini() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    npz = np.load(FIXTURES_DIR / "scifact_mini_bge.npz", allow_pickle=False)
    meta = json.loads((FIXTURES_DIR / "scifact_mini_bge.json").read_text(encoding="utf-8"))
    return np.ascontiguousarray(npz["D_fp32"], dtype=np.float32), np.ascontiguousarray(
        npz["Q_fp32"], dtype=np.float32
    ), meta


def test_verified_index_scifact_mini_exact_and_props(tmp_path: Path) -> None:
    D, Q, _ = _load_scifact_mini()
    assert BLOCK_SIZE == 32
    assert S_REF == 32767

    mmap_path = tmp_path / "exact.bin"
    idx_mem = VerifiedIndex.from_numpy(D)
    idx_mmap = VerifiedIndex.from_numpy(D, mmap_path=mmap_path)

    assert not idx_mem.is_mmap_backed
    assert idx_mmap.is_mmap_backed
    assert len(idx_mmap) == 64
    assert idx_mmap.dim == 384
    assert idx_mmap.padded_dim == 384
    assert idx_mmap.quantized_ram_bytes == 64 * 448
    assert idx_mmap.exact_store_bytes == 64 * 384 * 2

    for qi in range(Q.shape[0]):
        gt_ids, gt_sc = idx_mmap.exact_brute_force(Q[qi], k=10)
        for par in (False, True):
            ids, sc, cert = idx_mmap.search(Q[qi], k=10, threads=None if par else 1)
            assert isinstance(cert, SearchCertificate)
            assert cert.total_docs == 64
            assert 0.0 <= cert.pruning_rate <= 1.0
            assert 0.0 <= cert.exact_read_savings <= 1.0
            assert "SearchCertificate(" in repr(cert)
            assert ids.tolist() == gt_ids.tolist()
            np.testing.assert_allclose(sc, gt_sc, atol=1e-6)

    for par in (False, True):
        ids, sc, cert = idx_mmap.search(Q[0], k=10, threads=None if par else 1)
        t_ids, t_sc, t_cert, t = idx_mmap.search_timed(Q[0], k=10, threads=None if par else 1)
        assert t_ids.tolist() == ids.tolist() and t_sc.tolist() == sc.tolist()
        assert t_cert.exact_reads_performed == cert.exact_reads_performed
        assert set(t) == {"prepare_ns", "scan_ns", "refine_ns", "exact_ns", "total_ns"}
        parts = t["prepare_ns"] + t["scan_ns"] + t["refine_ns"] + t["exact_ns"]
        assert 0 < parts <= t["total_ns"]
    with pytest.raises(UltrafineValueError):
        idx_mmap.search_timed(Q[0][:10])

    batch_ids, batch_sc, certs = idx_mmap.search_batch(Q, k=5, threads=None)
    assert batch_ids.shape == (8, 5)
    assert batch_sc.shape == (8, 5)
    assert len(certs) == 8


def test_arbitrary_dims_and_empty_index(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    for dim in (1, 6, 33, 384):
        D = rng.normal(size=(24, dim)).astype(np.float32)
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        q = rng.normal(size=(dim,)).astype(np.float32)
        q /= np.linalg.norm(q)

        idx = VerifiedIndex.from_numpy(D)
        assert idx.dim == dim
        assert idx.padded_dim == ((dim + 31) // 32) * 32
        gt_ids, _ = idx.exact_brute_force(q, k=5)
        ids, _, _ = idx.search(q, k=5)
        assert ids.tolist() == gt_ids.tolist()

        save_dir = tmp_path / f"d{dim}"
        idx.save(save_dir)
        loaded = VerifiedIndex.load(save_dir, mmap=True)
        ids_l, _, _ = loaded.search(q, k=5)
        assert ids_l.tolist() == gt_ids.tolist()

    empty_D = np.zeros((0, 6), dtype=np.float32)
    empty_idx = VerifiedIndex.from_numpy(empty_D, mmap_path=tmp_path / "empty.bin")
    assert len(empty_idx) == 0
    ids, sc, cert = empty_idx.search(np.zeros(6, dtype=np.float32), k=5)
    assert ids.size == 0 and sc.size == 0
    assert cert.pruning_rate == 1.0
    assert cert.exact_read_savings == 1.0


def test_filtered_and_input_validation_errors(tmp_path: Path) -> None:
    D, Q, _ = _load_scifact_mini()
    idx = VerifiedIndex.from_numpy(D)
    q = Q[0]

    ids_e, sc_e, cert_e = idx.search_filtered(q, np.array([], dtype=np.int64), k=10)
    assert ids_e.size == 0 and sc_e.size == 0 and cert_e.boundary_empty

    subset = np.array([0, 7, 15, 23, 31, 47, 63], dtype=np.int64)
    sub_idx = VerifiedIndex.from_numpy(np.ascontiguousarray(D[subset]))
    gt_local, _ = sub_idx.exact_brute_force(q, k=5)
    gt_global = [int(subset[j]) for j in gt_local.tolist()]

    ids_f, _, cert_f = idx.search_filtered(q, subset, k=5)
    assert ids_f.tolist() == gt_global
    assert cert_f.total_docs == len(subset)

    mask = np.zeros(len(idx), dtype=bool)
    mask[subset] = True
    ids_m, _, _ = idx.search_filtered_mask(q, mask, k=5)
    assert ids_m.tolist() == gt_global

    with pytest.raises(ValueError):
        VerifiedIndex.from_numpy(np.zeros((2, 0), dtype=np.float32))
    with pytest.raises(ValueError):
        VerifiedIndex.from_numpy(D[:, ::2])  # non-contiguous
    with pytest.raises(ValueError):
        idx.search(q[::2], k=5)
    with pytest.raises(ValueError):
        idx.search(np.zeros(10, dtype=np.float32), k=5)
    with pytest.raises(ValueError):
        idx.search_batch(Q[:, :10], k=5)
    with pytest.raises(ValueError):
        idx.search_batch(Q[:, ::2], k=5)
    with pytest.raises(UltrafineIndexError):
        idx.search_filtered(q, np.array([-1], dtype=np.int64), k=5)
    with pytest.raises(UltrafineIndexError):
        idx.search_filtered(q, np.array([64], dtype=np.int64), k=5)
    with pytest.raises(ValueError):
        idx.search_filtered(q, np.array([1, 2, 1], dtype=np.int64), k=5)
    with pytest.raises(ValueError):
        idx.search_filtered_mask(q, np.zeros(10, dtype=bool), k=5)
    with pytest.raises(ValueError):
        idx.exact_brute_force(np.zeros(10, dtype=np.float32), k=5)
    bad_q = q.copy()
    bad_q[0] = np.nan
    with pytest.raises(ValueError):
        idx.search(bad_q, k=5)
    with pytest.raises(OSError):
        VerifiedIndex.load(tmp_path / "missing_dir", mmap=True)


def test_index_mmap_reload_and_gil_release_concurrency(tmp_path: Path) -> None:
    D, Q, _ = _load_scifact_mini()
    index = VerifiedIndex.from_numpy(D)
    index.save(tmp_path / "idx")
    loaded = VerifiedIndex.load(tmp_path / "idx", mmap=True)
    assert loaded.is_mmap_backed

    expected = [index.search(Q[qi], k=5)[0].tolist() for qi in range(8)]

    def worker(qi: int) -> list[int]:
        ids, _, _ = loaded.search(Q[qi], k=5)
        return [int(i) for i in ids]

    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(worker, [i % 8 for i in range(32)]))
    for i, res in enumerate(got):
        assert res == expected[i % 8]


def test_verified_store_python_lifecycle_and_metrics(tmp_path: Path) -> None:
    D, Q, meta = _load_scifact_mini()
    store_dir = tmp_path / "py_store"
    store = VerifiedStore.open_or_create(store_dir, name="scifact", dim=None, metric="cosine", mmap=True)
    assert len(store) == 0
    assert store.dim is None
    assert store.metric == "cosine"

    payloads = [
        {
            "tenant": d["tenant"],
            "score_rank": d["score_rank"],
            "weight": d["weight"],
            "active": i % 2 == 0,
            "tags": d.get("tags"),
        }
        for i, d in enumerate(meta["docs"][:20])
    ]
    ids = [i if i < 19 else None for i in range(20)]
    doc_ids = [d["doc_id"] for d in meta["docs"][:20]]
    out_ids = store.upsert(D[:20], payloads=payloads, ids=ids, doc_ids=doc_ids)
    assert len(out_ids) == 20
    assert out_ids[:19] == list(range(19)) and isinstance(out_ids[19], uuid.UUID)
    assert len(store) == 20
    assert store.dim == 384

    assert store.update(0, payload={"tenant": "updated", "score_rank": 999, "active": True})
    assert not store.update(999, payload={"tenant": "x"})
    got_00 = store.get(0)
    assert got_00 is not None and got_00["payload"]["tenant"] == "updated"
    assert len(store.get_many([0, 999, 1])) == 2

    filt = json.dumps({"op": "eq", "key": "tenant", "value": "alpha"})
    hits, cert = store.search(Q[0], k=3, filter=filt, dedup_by_doc_id=True)
    assert len(hits) <= 3
    assert cert.total_docs > 0
    assert all((h["payload"] or {})["tenant"] == "alpha" for h in hits)

    mmr_hits, _ = store.search_mmr(Q[0], k=3, fetch_k=10, lambda_mult=0.5)
    assert len(mmr_hits) == 3

    batch_res = store.search_batch(Q[:3], k=2, filter=filt)
    assert len(batch_res) == 3
    beta = json.dumps({"op": "eq", "key": "tenant", "value": "beta"})
    per_query = [filt, None, beta, filt]
    mixed = store.search_batch(Q[:4], k=2, filters=per_query)
    for q, f, (hits_b, _) in zip(Q[:4], per_query, mixed, strict=True):
        hits_s, _ = store.search(q, k=2, filter=f)
        assert [(h["id"], h["raw_score"]) for h in hits_b] == [
            (h["id"], h["raw_score"]) for h in hits_s
        ]
    mixed_f64 = store.search_batch(Q[:4].astype(np.float64), k=2, filters=per_query)
    for (hb, _), (hb64, _) in zip(mixed, mixed_f64, strict=True):
        assert [(h["id"], h["raw_score"]) for h in hb] == [
            (h["id"], h["raw_score"]) for h in hb64
        ]
    with pytest.raises(UltrafineValueError):
        store.search_batch(Q[:2], k=2, filters=[None])
    rows = [list(map(float, Q[0])), list(map(float, Q[1]))]
    assert [h["id"] for h in store.search_batch(rows, k=2)[1].hits] == [
        h["id"] for h in store.search(Q[1], k=2).hits
    ]
    assert store.search_batch([], k=2) == []
    with pytest.raises(UltrafineValueError):
        store.search_batch([rows[0], rows[1][:-1]], k=2)
    with pytest.raises(UltrafineValueError):
        store.search_batch(np.zeros((2, 0), dtype=np.float32), k=2)

    store.delete([1, 2])
    assert store.delete_by_doc_id("parent_01") == 4
    assert store.delete_by_filter(json.dumps({"op": "eq", "key": "score_rank", "value": 999})) == 1
    store.compact()
    assert store.info()["tombstones"] == 0
    expected_len = len(store)
    store.flush()
    store.checkpoint()
    assert store.gen_id >= 2
    assert store.last_seq > 0
    with pytest.raises(StoreLockedError, match="already locked") as locked:
        VerifiedStore.load(store_dir, mmap=True, durability="manual")
    assert isinstance(locked.value, (BlockingIOError, OSError, UltrafineError))
    store.close()

    with VerifiedStore.load(
        str(store_dir),
        mmap=True,
        fsync_policy="batched",
        fsync_batch_size=2,
        wal_max_bytes=1024 * 1024,
        wal_max_ops=64,
        auto_compact_tombstone_ratio=0.5,
    ) as reloaded:
        assert len(reloaded) == expected_len
        assert reloaded.is_mmap_backed
        assert reloaded.is_payload_disk_backed
        reloaded.upsert(D[20:22], ids=[100, 101])
        reloaded.flush()

        for metric in ("dot", "l2"):
            mstore = VerifiedStore(name=f"m_{metric}", metric=metric)
            vecs_f64 = np.ascontiguousarray(D[:4], dtype=np.float64) * 2.0
            mstore.upsert(vecs_f64, ids=range(4))
            res, _ = mstore.search((Q[0].astype(np.float64) * 2.0).tolist(), k=2)
            assert len(res) == 2
            if metric == "l2":
                assert all(0.0 < h["score"] <= 1.0 for h in res)

        with pytest.raises(ValueError):
            reloaded.upsert(D[:2], payloads=[{}])
        with pytest.raises(ValueError):
            reloaded.upsert(D[:2], ids=[1])
        with pytest.raises(ValueError):
            reloaded.upsert(D[:2], doc_ids=["a"])
        with pytest.raises(ValueError):
            reloaded.search(Q[0], filter="{bad")
        with pytest.raises(ValueError):
            VerifiedStore(metric="invalid_metric")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            VerifiedStore.open_or_create(tmp_path / "z", fsync_policy="bad_policy")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            VerifiedStore.open_or_create(tmp_path / "z", fsync_policy="batched", fsync_batch_size=0)
        with pytest.raises(ValueError):
            VerifiedStore(auto_compact_tombstone_ratio=0.0)
        with pytest.raises(ValueError):
            reloaded.upsert(D[:1], payloads=[{"bad": float("nan")}])
        reloaded.clear()
    assert len(reloaded) == 0

    cstore = VerifiedStore(dim=384, metric="cosine")
    cstore.upsert(D[:32], ids=range(32))

    def rw_task(idx: int) -> int:
        if idx % 4 == 0:
            cstore.upsert(D[idx : idx + 1], ids=[idx])
            return 1
        h, _ = cstore.search(Q[idx % 8], k=5)
        return len(h)

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(rw_task, range(32)))
    assert all(c >= 1 for c in counts)


def test_verified_store_meta_index_patch_count_stats_and_snapshot(tmp_path: Path) -> None:
    D, Q, meta = _load_scifact_mini()
    store_dir = tmp_path / "live_meta_store"
    snap_dir = tmp_path / "snap_meta_store"

    with VerifiedStore.open_or_create(store_dir, name="py_meta", dim=384, metric="cosine", mmap=True) as store:
        payloads = [
            {
                "tenant": d["tenant"],
                "score_rank": int(d["score_rank"]),
                "weight": float(d["weight"]),
                "active": i % 2 == 0,
                "created": f"202{i % 4}-05-01T00:00:00Z",
                "meta": {"tier": "gold" if i < 5 else "silver"},
            }
            for i, d in enumerate(meta["docs"][:15])
        ]
        ids = range(15)
        store.upsert(D[:15], payloads=payloads, ids=ids)

        store.create_payload_index("tenant", "keyword")
        store.create_payload_index("score_rank", "integer")
        store.create_payload_index("weight", "float")
        store.create_payload_index("active", "bool")
        store.create_payload_index("created", "datetime")
        assert store.list_payload_indexes() == {
            "active": "bool",
            "created": "datetime",
            "score_rank": "integer",
            "tenant": "keyword",
            "weight": "float",
        }

        assert store.patch_payload(0, {"meta": {"tier": "platinum"}, "tenant": "patched"})
        assert not store.patch_payload(999, {"tenant": "none"})
        rec0 = store.get(0)
        assert rec0 is not None
        payload = rec0["payload"]
        assert isinstance(payload, dict) and payload["meta"] == {"tier": "platinum"}
        assert payload["tenant"] == "patched"

        flt = json.dumps({"op": "eq", "key": "tenant", "value": "patched"})
        assert store.count() == 15
        assert store.count(filter=flt) == 1
        hits, _ = store.search(Q[0], k=5, filter=flt)
        assert [h["id"] for h in hits] == [0]

        st = store.stats()
        assert st["count"] == 15
        assert st["total_queries"] >= 1
        assert st["indexed_fields"]["tenant"] == "keyword"
        assert st["payload_disk_bytes"] > 0

        assert store.drop_payload_index("weight") is True
        assert store.drop_payload_index("weight") is False

        store.snapshot(snap_dir)
        with pytest.raises(ValueError):
            store.create_payload_index("tenant", "bad_kind")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            store.patch_payload(0, [1, 2])  # type: ignore[arg-type]

    with VerifiedStore.load(snap_dir, mmap=True, durability="manual") as snap:
        assert snap.count() == 15
        assert snap.count(filter=flt) == 1
        assert "tenant" in snap.list_payload_indexes()
        assert "weight" not in snap.list_payload_indexes()


def test_exception_hierarchy(tmp_path: Path) -> None:
    assert issubclass(UltrafineError, Exception)
    assert issubclass(UltrafineValueError, (UltrafineError, ValueError))
    assert issubclass(UltrafineIndexError, (UltrafineError, IndexError))
    assert issubclass(StoreLockedError, (UltrafineError, BlockingIOError))
    assert issubclass(CorruptIndexError, (UltrafineError, OSError))

    D, Q, _ = _load_scifact_mini()
    idx = VerifiedIndex.from_numpy(np.ascontiguousarray(D[:50]))
    q = Q[0]
    with pytest.raises(UltrafineIndexError):
        idx.search_filtered(q, np.array([10_000], dtype=np.int64), k=1)
    with pytest.raises(UltrafineValueError):
        idx.search(np.zeros(10, dtype=np.float32), k=1)
    # Plain OSError (not an UltrafineError) for a missing directory.
    with pytest.raises(OSError) as missing:
        VerifiedIndex.load(tmp_path / "missing_dir", mmap=True)
    assert not isinstance(missing.value, UltrafineError)


def test_verified_store_closed_state_and_exception(tmp_path: Path) -> None:
    store_dir = tmp_path / "closed_store"
    vec = np.ones((1, 8), dtype=np.float32)
    with VerifiedStore.open_or_create(store_dir, name="py_closed", dim=8, metric="cosine") as store:
        store.upsert(vec, ids=[1])
        assert store.closed is False
    assert store.closed is True
    store.close()  # idempotent
    assert len(store) == 1

    with pytest.raises(StoreClosedError, match="closed") as closed:
        store.upsert(vec, ids=[2])
    assert isinstance(closed.value, ValueError)
    assert isinstance(closed.value, UltrafineError)
    assert issubclass(StoreClosedError, (UltrafineError, ValueError))
    with pytest.raises(StoreClosedError):
        store.checkpoint()

    with VerifiedStore.load(store_dir, mmap=False) as reloaded:
        assert len(reloaded) == 1


def test_verified_store_manifest_metadata_roundtrip(tmp_path: Path) -> None:
    store_dir = tmp_path / "meta_store"
    vec = np.ones((1, 8), dtype=np.float32)
    with VerifiedStore.open_or_create(store_dir, name="py_meta_kv", dim=8, metric="cosine") as store:
        assert store.metadata == {}
        store.set_metadata({"embedder": "bge", "version": "3"})
        store.upsert(vec, ids=[1])
        assert store.metadata == {"embedder": "bge", "version": "3"}
        with pytest.raises(UltrafineValueError):
            store.set_metadata({"": "x"})
        with pytest.raises(TypeError):
            store.set_metadata({"k": 1})  # type: ignore[dict-item]
    with pytest.raises(StoreClosedError):
        store.set_metadata({"a": "b"})

    with VerifiedStore.load(store_dir, mmap=False) as reloaded:
        assert len(reloaded) == 1
        assert reloaded.metadata == {"embedder": "bge", "version": "3"}
        reloaded.set_metadata({})
    with VerifiedStore.load(store_dir, mmap=False) as again:
        assert again.metadata == {}
        assert len(again) == 1


def test_verified_store_cluster_by_groups_records(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    vecs = rng.standard_normal((60, 8)).astype(np.float32)
    tenants = ["c", "a", "b"]
    payloads = [{"tenant": tenants[i % 3], "i": i} for i in range(60)]
    ids = range(60)
    store_dir = tmp_path / "cluster_store"
    filt = json.dumps({"op": "eq", "key": "tenant", "value": "a"})
    with VerifiedStore.open_or_create(store_dir, name="py_cluster", dim=8, metric="cosine") as store:
        store.create_payload_index("tenant", "keyword")
        store.upsert(vecs, payloads=payloads, ids=ids)
        before = [store.search(q, k=5, filter=filt)[0] for q in vecs[:4]]
        digest = store.state_hash()
        assert store.cluster_key is None
        with pytest.raises(UltrafineValueError, match="no payload index"):
            store.cluster_by("i")
        store.cluster_by("tenant")
        assert store.cluster_key == "tenant"
        listed = [str(r["payload"]["tenant"]) for r in store.list_page()["records"]]
        assert listed == sorted(listed)
        assert [store.search(q, k=5, filter=filt)[0] for q in vecs[:4]] == before
        assert store.state_hash() == digest
    with VerifiedStore.load(store_dir, mmap=False) as reloaded:
        assert reloaded.cluster_key == "tenant"
        reloaded.cluster_by(None)
        assert reloaded.cluster_key is None


def test_verified_store_open_readonly(tmp_path: Path) -> None:
    store_dir = tmp_path / "ro_store"
    vec = np.ones((1, 8), dtype=np.float32)
    with VerifiedStore.open_or_create(store_dir, name="py_ro", dim=8, metric="cosine") as store:
        store.upsert(vec, ids=[1])
        assert store.read_only is False

    ro = VerifiedStore.open_readonly(store_dir)
    assert ro.read_only is True
    assert len(ro) == 1
    with pytest.raises(ReadOnlyStoreError, match="read-only") as err:
        ro.upsert(vec, ids=[2])
    assert isinstance(err.value, PermissionError)
    assert isinstance(err.value, UltrafineError)
    with pytest.raises(StoreLockedError):
        VerifiedStore.load(store_dir, mmap=False)
    ro.close()
    with pytest.raises(StoreClosedError):
        ro.upsert(vec, ids=[2])

    with VerifiedStore.open_readonly(store_dir, mmap=False) as ro2:
        assert len(ro2) == 1
    with VerifiedStore.load(store_dir, mmap=False) as w:
        w.upsert(vec, ids=[3])
        with pytest.raises(StoreLockedError):
            VerifiedStore.open_readonly(store_dir)


def test_store_repr_reflects_state(tmp_path: Path) -> None:
    mem = VerifiedStore(name="café", dim=8)
    assert repr(mem) == (
        "VerifiedStore('café', path=None, count=0, dim=8, metric='cosine', mmap=False)"
    )

    store_dir = tmp_path / "repr_store"
    vecs = np.random.default_rng(3).standard_normal((5, 8)).astype(np.float32)
    with VerifiedStore.open_or_create(store_dir, name="kb", dim=8) as store:
        store.upsert(vecs)
        assert repr(store) == (
            f"VerifiedStore('kb', path={str(store_dir)!r}, count=5, dim=8, "
            "metric='cosine', mmap=False)"
        )
        store.checkpoint()  # so the reader below mmaps the generation instead of replaying a WAL
    assert repr(store).endswith(", closed=True)")

    with VerifiedStore.open_readonly(store_dir, mmap=True) as reader:
        text = repr(reader)
        assert "count=5" in text and "mmap=True" in text
        assert text.endswith(", read_only=True)")
    assert repr(reader).endswith(", read_only=True, closed=True)")


def test_store_verify_reports_and_strict_reads_raise(tmp_path: Path) -> None:
    with pytest.raises(UltrafineValueError):
        VerifiedStore(dim=8).verify()

    store_dir = tmp_path / "verify_store"
    vecs = np.random.default_rng(4).standard_normal((4, 8)).astype(np.float32)
    with VerifiedStore.open_or_create(store_dir, name="kb", dim=8) as store:
        store.upsert(vecs, ids=[1, 2, 3, 4], payloads=[{"i": i} for i in range(4)])
        store.checkpoint()
        report = store.verify()
        assert report["ok"] and report["payload_frames_checked"] == 4
        with pytest.raises(StoreLockedError):
            VerifiedStore.verify_dir(store_dir)

    report = VerifiedStore.verify_dir(store_dir)
    assert report["ok"] and report["gen_id"] is not None and report["wal_frames"] == 0
    assert {c["status"] for c in report["checks"]} == {"ok"}

    payloads = store_dir / f"gen_{report['gen_id']:06d}" / "payloads.bin"
    raw = bytearray(payloads.read_bytes())
    raw[-6] ^= 0x5A
    payloads.write_bytes(bytes(raw))

    bad = VerifiedStore.verify_dir(store_dir)
    assert not bad["ok"]
    [pcheck] = [c for c in bad["checks"] if c["file"].endswith("payloads.bin")]
    assert pcheck["status"] == "corrupt" and "1 of 4 frames corrupt" in pcheck["detail"]

    with VerifiedStore.load(store_dir, mmap=False) as reopened:
        with pytest.raises(CorruptIndexError):
            reopened.list()
        with pytest.raises(CorruptIndexError):
            reopened.get_many([1, 2, 3, 4])


def test_damage_to_synced_wal_writes_is_refused_and_recoverable(tmp_path: Path) -> None:
    store_dir = tmp_path / "wal_store"
    with VerifiedStore.open_or_create(store_dir, dim=8) as store:
        for i in range(4):
            store.upsert(np.eye(8, dtype=np.float32)[i : i + 1], ids=[i])
    [wal] = store_dir.glob("wal_*.bin")
    raw = bytearray(wal.read_bytes())
    raw[len(raw) * 5 // 8] ^= 0x5A  # the third of four equal frames
    wal.write_bytes(raw)

    report = VerifiedStore.verify_dir(store_dir)
    assert not report["ok"] and not report["wal_torn_tail"] and report["wal_frames"] == 2
    for open_store in (VerifiedStore.load, VerifiedStore.open_readonly):
        with pytest.raises(CorruptIndexError, match="read-only at seq 2 "):
            open_store(store_dir)
    assert wal.read_bytes() == raw

    with VerifiedStore.open_readonly(store_dir, at_seq=2) as reader:
        assert reader.backup(tmp_path / "recovered") == 2
    with VerifiedStore.load(tmp_path / "recovered") as recovered:
        assert len(recovered) == 2 and recovered.get(1) and not recovered.get(2)


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root ignores directory permissions"
)
def test_maintenance_error_is_reported_until_a_compaction_succeeds(tmp_path: Path) -> None:
    store_dir = tmp_path / "s"
    with VerifiedStore.open_or_create(store_dir, dim=8) as store:
        store.upsert(np.eye(8, dtype=np.float32), ids=range(8))
        mode = store_dir.stat().st_mode
        store_dir.chmod(0o555)
        try:
            with pytest.raises(OSError):
                store.compact()
            error = store.stats()["maintenance_error"]
            assert error is not None and error.startswith("Compaction failed: ")
            assert store.delete([0]) == 1 and store.get(1)
        finally:
            store_dir.chmod(mode)
        store.compact()
        assert store.stats()["maintenance_error"] is None
        assert len(store) == 7


def test_index_load_refuses_a_damaged_file(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    rows = rng.standard_normal((40, 32)).astype(np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    index = VerifiedIndex.from_numpy(rows)
    index.save(tmp_path)
    assert len(VerifiedIndex.load(tmp_path)) == 40

    ufv = tmp_path / "index.ufv"
    good = ufv.read_bytes()
    for damaged in (good[:-1], good[:200] + bytes([good[200] ^ 1]) + good[201:]):
        ufv.write_bytes(damaged)
        for mmap in (True, False):
            with pytest.raises(CorruptIndexError):
                VerifiedIndex.load(tmp_path, mmap=mmap)
    ufv.write_bytes(good)
    assert len(VerifiedIndex.load(tmp_path)) == 40


def test_store_scrub_resumes_and_locates_bit_rot(tmp_path: Path) -> None:
    with pytest.raises(UltrafineValueError):
        VerifiedStore(dim=8).scrub()

    store_dir = tmp_path / "scrub_store"
    vecs = np.random.default_rng(5).standard_normal((1200, 64)).astype(np.float32)
    with VerifiedStore.open_or_create(store_dir, name="kb", dim=64) as store:
        store.upsert(vecs)
        store.checkpoint()
        gen_id = store.verify()["gen_id"]
    assert gen_id is not None
    exact = store_dir / f"gen_{gen_id:06d}" / "exact_i16.bin"
    raw = bytearray(exact.read_bytes())
    raw[2 * 65536 + 7] ^= 1
    exact.write_bytes(bytes(raw))

    report = VerifiedStore.verify_dir(store_dir)
    assert not report["ok"] and report["blocks_checked"] > 3
    [blocks] = [c for c in report["checks"] if c["file"].endswith("exact_i16.bin#blocks")]
    assert blocks["status"] == "corrupt"

    with VerifiedStore.open_readonly(store_dir) as reader:
        cursor = None
        issues = []
        steps = 0
        while True:
            progress = reader.scrub(cursor=cursor, max_bytes=65536)
            assert not progress["restarted"]
            issues += progress["issues"]
            steps += 1
            cursor = progress["next"]
            if cursor is None:
                break
        assert steps > 3
        assert [(i["file"].split("/")[-1], i["block"]) for i in issues] == [("exact_i16.bin", 2)]
        stale = reader.scrub(cursor=ScrubCursor((gen_id + 7, 0, 0, 0)))
        assert stale["restarted"] and stale["next"] is None


def test_store_list_page_export_import_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    vecs = (rng.standard_normal((250, 24)) * rng.uniform(0.1, 5, (250, 1))).astype(np.float32)
    ids = range(250)
    payloads = [{"i": i, "even": i % 2 == 0} for i in range(250)]
    with VerifiedStore.open_or_create(tmp_path / "src", name="kb", dim=24, metric="dot") as src:
        src.upsert(vecs, payloads=payloads, ids=ids, doc_ids=[f"d{i // 3}" for i in range(250)])
        src.delete(ids[::9])

        flt = json.dumps({"op": "eq", "key": "even", "value": True})
        assert [r["id"] for r in _walk(src, flt, 17)[0]] == [r["id"] for r in src.list(filter=flt)]
        records, codes, norms = _walk(src, None, 64)
        assert records == src.list()
        assert codes.dtype == np.int16 and codes.shape == (len(records), 24)
        assert norms.dtype == np.uint64
        recon = codes / 32767.0 * (norms / 2.0**20)[:, None]
        orig = vecs[[int(r["id"]) for r in records]]
        assert np.abs(recon - orig).max() <= (0.5 / 32767 + 1e-6) * (norms.max() / 2.0**20) + 2.0**-21
        want = np.round(np.linalg.norm(orig.astype(np.float64), axis=1) * 2.0**20)
        assert np.abs(norms.astype(np.float64) - want).max() <= 1

        page = src.list_page(limit=5)
        assert page["codes"] is None and page["norms_q20"] is None and page["next"] is not None
        src.compact()
        with pytest.raises(UltrafineValueError, match="stale"):
            src.list_page(cursor=page["next"])

        dst = VerifiedStore(dim=24, metric="dot")
        dst.upsert_exact(
            codes,
            norms,
            [r["id"] for r in records],
            payloads=[r["payload"] for r in records],
            doc_ids=[r["doc_id"] for r in records],
        )
        r2, c2, n2 = _walk(dst, None, 1000)
        assert r2 == records and np.array_equal(c2, codes) and np.array_equal(n2, norms)
        q = rng.standard_normal(24).astype(np.float32)
        assert dst.search(q, k=20)[0] == src.search(q, k=20)[0]
        # Lossless export/import preserves the logical state exactly.
        assert dst.state_hash(now_ms=0) == src.state_hash(now_ms=0)

    empty = VerifiedStore(dim=4)
    no_rows = empty.list_page(with_vectors=True)
    assert no_rows["records"] == [] and no_rows["next"] is None
    assert no_rows["codes"].shape == (0, 4)
    ok_codes = np.zeros((2, 4), dtype=np.int16)
    ok_norms = np.zeros(2, dtype=np.uint64)
    bad_calls: list[tuple[tuple[Any, Any, Any], dict[str, Any]]] = [
        ((ok_codes, np.zeros(1, dtype=np.uint64), [1, 2]), {}),
        ((ok_codes, ok_norms, [1]), {}),
        ((ok_codes, ok_norms, [1, 2]), {"doc_ids": [None]}),
        ((ok_codes, ok_norms, [1, 2]), {"payloads": [{}]}),
        ((ok_codes, np.full(2, 1 << 40, dtype=np.uint64), [1, 2]), {}),
    ]
    for args, kwargs in bad_calls:
        with pytest.raises(UltrafineValueError):
            empty.upsert_exact(*args, **kwargs)
    with pytest.raises(UltrafineValueError):
        empty.upsert_exact(ok_codes, np.zeros(4, dtype=np.uint64)[::2], [1, 2])
    with pytest.raises(UltrafineValueError):
        empty.list_page(limit=0)
    assert empty.upsert_exact(ok_codes, ok_norms, [1, 2], payloads=[None, {"x": 1}]) == [1, 2]
    assert [r["payload"] for r in empty.list()] == [{}, {"x": 1}]

    # Norms are frozen to Q20.20 at ingest: ‖x‖ >= 2**20 is a ValueError (queries too).
    with pytest.raises(UltrafineValueError, match="2\\^20"):
        empty.upsert(np.array([[2.0**20, 0, 0, 0]], dtype=np.float32))
    with pytest.raises(UltrafineValueError, match="2\\^20"):
        empty.search(np.array([2.0**20, 0, 0, 0], dtype=np.float32))


def _walk(
    store: VerifiedStore, flt: str | None, limit: int
) -> tuple[list[StoredRecord], np.ndarray, np.ndarray]:
    records: list[StoredRecord] = []
    codes, norms = [], []
    cursor = None
    while True:
        page = store.list_page(filter=flt, limit=limit, cursor=cursor, with_vectors=True)
        assert len(page["records"]) <= limit
        records += page["records"]
        codes.append(page["codes"])
        norms.append(page["norms_q20"])
        cursor = page["next"]
        if cursor is None:
            return records, np.concatenate(codes), np.concatenate(norms)


def test_store_ttl_hides_expired_and_purges(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    vecs = rng.standard_normal((10, 8)).astype(np.float32)
    ids = range(10)
    payloads: list[dict[str, object]] = [
        {"i": i, "expires_at_ms": 100 * i} if i % 2 else {"i": i} for i in range(10)
    ]
    with VerifiedStore.open_or_create(tmp_path / "s", name="ttl", dim=8) as store:
        store.set_clock(now_ms=250)
        assert store.now_ms() == 250
        store.upsert(vecs, payloads=payloads, ids=ids)
        visible = [0, 2, 3, 4, 5, 6, 7, 8, 9]
        assert [r["id"] for r in store.list()] == visible
        assert store.get(1) is None and store.count() == len(store) == 9
        hits, _ = store.search(vecs[1], k=10)
        assert {h["id"] for h in hits} == set(visible)
        st = store.stats()
        assert st["ttl_records"] == 5 and st["expired_unpurged"] == 1
        assert st["maintenance_error"] is None
        assert not store.patch_payload(1, {"i": -1})

        store.set_clock(now_ms=500)
        assert store.count() == 7 and store.stats()["expired_unpurged"] == 3
        assert store.purge_expired() == 3
        assert store.stats()["tombstones"] == 3 and store.count() == 7
        with pytest.raises(UltrafineValueError, match="expires_at_ms"):
            store.upsert(vecs[:1], payloads=[{"expires_at_ms": "soon"}], ids=[99])
        store.set_clock()
        assert store.now_ms() > 1_600_000_000_000
        assert store.count() == 5


def test_store_point_in_time_and_backup(tmp_path: Path) -> None:
    src = tmp_path / "src"
    vecs = np.eye(8, dtype=np.float32)
    with VerifiedStore.open_or_create(src, name="pit", dim=8) as store:
        store.upsert(vecs[:3], ids=[1, 2, 3])
        store.checkpoint()
        base = store.stats()["last_seq"]
        store.delete([1])
        store.upsert(vecs[3:4], ids=[4])
        bak_seq = store.backup(tmp_path / "bak")
        assert bak_seq == base + 2
        store.upsert(vecs[4:5], ids=[5])
    ids_at = {}
    for n in range(base, base + 4):
        with VerifiedStore.open_readonly(src, at_seq=n) as ro:
            ids_at[n] = sorted(r["id"] for r in ro.list())
    assert ids_at == {
        base: [1, 2, 3],
        base + 1: [2, 3],
        base + 2: [2, 3, 4],
        base + 3: [2, 3, 4, 5],
    }
    with pytest.raises(UltrafineValueError, match="not reachable"):
        VerifiedStore.open_readonly(src, at_seq=base + 4)
    with VerifiedStore.open_readonly(tmp_path / "bak") as bak:
        assert sorted(r["id"] for r in bak.list()) == [2, 3, 4]
    with pytest.raises(UltrafineValueError, match="snapshot"):
        VerifiedStore(dim=8).backup(tmp_path / "mem")


def test_in_memory_constructor() -> None:
    store = VerifiedStore.in_memory(dim=4, metric="dot")
    assert store.dim == 4 and not store.read_only
    assert repr(store).startswith("VerifiedStore('memory', path=None")
    store.upsert(np.eye(4, dtype=np.float32), ids=[1, 2, 3, 4])
    assert len(store) == 4
    with pytest.raises(UltrafineValueError):
        VerifiedStore.in_memory(metric="nope")  # type: ignore[arg-type]
    named = VerifiedStore.in_memory(name="n", dim=3, metric="l2")
    assert (named.info()["name"], named.dim, named.metric) == ("n", 3, "l2")


def test_certificates_compare_hash_and_pickle() -> None:
    store = VerifiedStore(dim=4)
    store.upsert(np.eye(4, dtype=np.float32), ids=[1, 2, 3, 4], doc_ids=["a", "a", "b", "b"])
    q = np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float32)
    result = store.search(q, k=2)
    cert = result.certificate
    again, other = store.search(q, k=2).certificate, store.search(q, k=3).certificate
    assert cert == again and hash(cert) == hash(again) and cert is not again
    assert cert != other and cert != "certificate"
    assert copy.deepcopy(cert) == cert
    assert pickle.loads(pickle.dumps(result)) == result
    hybrid = store.search_hybrid(q, ([1], [1.0])).certificate
    assert pickle.loads(pickle.dumps(hybrid)) == hybrid
    assert SearchCertificate.__module__ == VerifiedStore.__module__ == "ultrafine_vec"
    assert store.search(q, k=1, dedup_by_doc_id=True).certificate.k > 1


def test_save_and_snapshot_replace_the_store_in_the_target(tmp_path: Path) -> None:
    eye = np.eye(4, dtype=np.float32)
    source = VerifiedStore(dim=4)
    source.upsert(eye[:1], ids=[99])
    for name, write in (("save", source.save), ("snapshot", source.snapshot)):
        d = tmp_path / name
        with VerifiedStore(path=d, dim=4) as old:
            old.upsert(eye[:2], ids=[1, 2])
        (d / "mine.txt").write_text("kept")
        write(d)
        with VerifiedStore.load(d) as replaced:
            assert [r["id"] for r in replaced.list()] == [99]
        assert (d / "mine.txt").read_text() == "kept"


def test_a_closed_store_still_reads_and_copies(tmp_path: Path) -> None:
    store = VerifiedStore(path=tmp_path / "s", dim=4)
    store.upsert(np.eye(4, dtype=np.float32)[:2], ids=[1, 2])
    store.close()
    assert [r["id"] for r in store.get_many([2, 7, 1])] == [2, 1]
    store.save(tmp_path / "saved")
    store.snapshot(tmp_path / "snapshot")
    refused: list[Callable[[], object]] = [
        lambda: store.delete([1]),
        store.verify,
        store.scrub,
        lambda: store.backup(tmp_path / "backup"),
    ]
    for call in refused:
        with pytest.raises(StoreClosedError):
            call()


def test_constructor_durability_and_reopen_checks(tmp_path: Path) -> None:
    d = tmp_path / "s"
    eye = np.eye(4, dtype=np.float32)
    with VerifiedStore(path=d, name="s", dim=4, metric="dot") as created:
        created.upsert(eye[:1], ids=[1])
    with pytest.raises(FileExistsError):
        VerifiedStore(path=d, name="s", dim=4)
    with pytest.raises(FileNotFoundError):
        VerifiedStore.load(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="empty' holds no store"):
        VerifiedStore.load(tmp_path / "empty")
    with pytest.raises(UltrafineValueError):
        VerifiedStore.load(d, durability="fsync")  # type: ignore[arg-type]

    with VerifiedStore.load(d) as logged:
        logged.upsert(eye[1:2], ids=[2])
    with VerifiedStore.load(d, durability="manual") as manual:
        assert manual.get(2) is not None
        manual.upsert(eye[2:3], ids=[3])
    with VerifiedStore.open_or_create(d, name="other") as reopened:
        assert reopened.get(3) is None and len(reopened) == 2
        assert (reopened.info()["name"], reopened.metric) == ("s", "dot")

    with pytest.raises(UltrafineValueError):
        VerifiedStore.open_or_create(d, name="s", metric="cosine")
    with pytest.raises(UltrafineValueError):
        VerifiedStore.open_or_create(d, name="s", dim=5)



def test_filters_accept_mappings_and_json_strings() -> None:
    from types import MappingProxyType

    store = VerifiedStore.in_memory(dim=4, metric="dot")
    store.upsert(
        np.eye(4, dtype=np.float32),
        ids=[1, 2, 3, 4],
        payloads=[
            {"t": "x", "r": 0},
            {"t": "x", "r": 5},
            MappingProxyType({"t": "y", "r": 1}),
            {"t": "y", "r": 9, "tags": ["p", "q"]},
        ],
    )
    assert store.get(3) == {"id": 3, "doc_id": None, "payload": {"t": "y", "r": 1}}
    as_dict: FilterDict = {
        "op": "and",
        "filters": [
            {"op": "eq", "key": "t", "value": "x"},
            {"op": "not", "filter": {"op": "lt", "key": "r", "value": 1}},
        ],
    }
    assert store.count(filter=as_dict) == store.count(filter=json.dumps(as_dict)) == 1
    proxy = MappingProxyType({"op": "any", "key": "tags", "values": ["q"]})
    assert store.count(filter=proxy) == 1  # type: ignore[arg-type]
    assert [r["id"] for r in store.list(filter={"op": "eq", "key": "t", "value": "y"})] == [3, 4]
    q = np.ones(4, dtype=np.float32)
    per_query: list[FilterLike | None] = [
        {"op": "eq", "key": "t", "value": "x"},
        None,
        '{"op": "eq", "key": "r", "value": 9}',
    ]
    batch = store.search_batch(np.stack([q, q, q]), k=4, filters=per_query)
    assert [[h["id"] for h in hits] for hits, _ in batch] == [[1, 2], [1, 2, 3, 4], [4]]

    with pytest.raises(UltrafineValueError):
        store.count(filter={"op": "between", "key": "r"})  # type: ignore[arg-type]
    with pytest.raises(UltrafineValueError):
        store.count(filter="{bad")
    with pytest.raises(TypeError, match="filter must be a dict"):
        store.count(filter=42)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="needs a filter"):
        store.delete_by_filter(None)  # type: ignore[arg-type]
    assert store.delete_by_filter({"op": "eq", "key": "t", "value": "x"}) == 2
    assert len(store) == 2


def test_search_results_are_named_tuples_and_batch_options_match_search() -> None:
    s = VerifiedStore.in_memory(dim=2, metric="cosine")
    vecs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.8, 0.2]], dtype=np.float32)
    s.upsert(vecs, ids=[1, 2, 3, 4], doc_ids=["x", "x", "y", "z"])
    q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    res = s.search(q[0], k=2)
    assert isinstance(res, SearchResult) and res == (res.hits, res.certificate)
    assert res.certificate.postings_scored is None
    assert isinstance(s.search_mmr(q[0], k=2, fetch_k=3), SearchResult)

    def same(**kw: Any) -> None:
        batch = s.search_batch(q, k=3, **kw)
        assert all(isinstance(r, SearchResult) for r in batch)
        assert [r.hits for r in batch] == [s.search(row, k=3, **kw).hits for row in q], kw

    same(allowed_ids=[2, 3])
    same(allowed_doc_ids=["x", "z"])
    same(dedup_by_doc_id=True)
    same(score_threshold=0.95, threshold_on_raw=True)
    assert [h["id"] for h in s.search_batch(q, k=3, dedup_by_doc_id=True)[0].hits] == [1, 4, 3]


def test_cli_inspect(tmp_path: Path) -> None:
    import io

    from ultrafine_vec.__main__ import main

    d = tmp_path / "s"
    with VerifiedStore.open_or_create(d, name="cli", dim=8) as store:
        store.upsert(np.eye(8, dtype=np.float32)[:5], payloads=[{"g": i} for i in range(5)])
        store.create_payload_index("g", "integer")
        store.set_metadata({"owner": "tests"})
        store.checkpoint()
        store.delete([store.list()[0]["id"]])

    def run(*args: str) -> tuple[int, str]:
        buf = io.StringIO()
        code = main(["inspect", str(d), *args], out=buf)
        return code, buf.getvalue()

    code, text = run()
    assert code == 0
    assert "live records           4" in text and "index g" in text and "meta owner" in text
    code, text = run("--verify")
    assert code == 0 and "verify OK" in text
    code, text = run("--json", "--verify", "--at-seq", "5")
    doc = json.loads(text)
    assert code == 0 and doc["stats"]["count"] == 5 and doc["verify"]["ok"]

    code, text = run("--at-seq", "999")
    assert code == 2 and "error:" in text and "not reachable" in text
    with VerifiedStore.load(d):
        code, text = run("--verify")  # a live writer holds the exclusive lock
        assert code == 2 and "verify error:" in text and "error:" in text

    payloads = next(d.glob("gen_*")) / "payloads.bin"
    raw = bytearray(payloads.read_bytes())
    raw[-3] ^= 0xFF
    payloads.write_bytes(bytes(raw))
    code, text = run("--verify")
    assert code == 1 and "verify FAILED" in text and "corrupt" in text


    missing = str(tmp_path / "nope")
    buf = io.StringIO()
    assert main(["inspect", missing, "--verify"], out=buf) == 2
    assert "verify error:" in buf.getvalue() and "does not exist" in buf.getvalue()

    proc = subprocess.run(
        [sys.executable, "-m", "ultrafine_vec", "inspect", str(tmp_path / "nope"), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2 and "error" in json.loads(proc.stdout)


def test_store_state_hash(tmp_path: Path) -> None:
    vecs = np.array([[1.0, 0.0, 2.0], [0.5, 3.0, 0.0], [100.0, 0.0, 0.0]], dtype=np.float32)
    payloads: list[dict[str, object]] = [{"a": 1, "b": [0.0]}, {"b": [-0.0], "a": 1}, {"expires_at_ms": 50}]

    def build(name: str, order: list[int]) -> VerifiedStore:
        st = VerifiedStore.open_or_create(tmp_path / name, name=name, metric="dot")
        st.upsert(vecs[order], payloads=[payloads[i] for i in order], ids=order)
        return st

    with build("a", [0, 1, 2]) as a, build("b", [2, 0, 1]) as b:
        h = a.state_hash(now_ms=0)
        assert isinstance(h, bytes) and len(h) == 32
        assert b.state_hash(now_ms=0) == h
        assert a.state_hash(now_ms=50) != h  # record 2 expired
        b.delete([2])
        assert b.state_hash(now_ms=0) == a.state_hash(now_ms=50)
        assert len(a.state_hash()) == 32


def test_fsync_switch_round_trips_a_persistent_store(tmp_path: Path) -> None:
    assert fsync_enabled()
    set_fsync_enabled(False)
    try:
        assert not fsync_enabled()
        s = VerifiedStore.open_or_create(tmp_path, name="f", dim=3)
        s.upsert(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 1.0]], dtype=np.float32), ids=[1, 2])
        s.checkpoint()
        s.upsert(np.array([[2.0, 2.0, 0.0]], dtype=np.float32), ids=[3])
        want = s.state_hash(now_ms=0)
        s.close()
        r = VerifiedStore.open_or_create(tmp_path, name="f", dim=3)
        assert r.state_hash(now_ms=0) == want and r.count() == 3
        r.close()
    finally:
        set_fsync_enabled(True)
    assert fsync_enabled()


def test_search_hybrid_ranks_by_the_weighted_sum() -> None:
    s = VerifiedStore(name="h", dim=2, metric="cosine")
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    s.upsert(vecs, ids=[1, 2, 3], doc_ids=["x", "y", "x"], sparse=[([1], [1]), ([1], [9]), None])
    q = np.array([1.0, 0.0], dtype=np.float32)
    res = s.search_hybrid(q, ([1], [1.0]))
    assert isinstance(res, HybridSearchResult)
    hits, cert = res
    # 1: 1 + 1, 2: 0 + 9, 3: -1 + 0.
    assert [(h["id"], h["dense_score"], h["sparse_score"], h["score"]) for h in hits] == [
        (2, 0.0, 9, 9.0),
        (1, 1.0, 1, 2.0),
        (3, -1.0, 0, -1.0),
    ]
    assert cert.postings_scored == 2 and cert.k == 3 and res.certificate is cert
    assert "postings_scored=2" in repr(cert) and "postings_scored" not in repr(s.search(q, k=1).certificate)
    assert [h["id"] for h in s.search_hybrid(q, ([1], [1.0]), w_sparse=0, k=1)[0]] == [1]
    assert [h["id"] for h in s.search_hybrid(q, ([1], [1.0]), allowed_doc_ids=["x"], threads=1)[0]] == [1, 3]
    with pytest.raises(UltrafineValueError):
        s.search_hybrid(q, ([1], [-1.0]))
    d = VerifiedStore(name="d", dim=2, metric="dot")
    with pytest.raises(UltrafineValueError):
        d.search_hybrid(q, ([1], [1.0]))


def test_sparse_upsert_search_scale_and_export_round_trip(tmp_path: Path) -> None:
    s = VerifiedStore.open_or_create(tmp_path, name="sp", dim=3, sparse_scale=100)
    assert s.sparse_scale == 100
    vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    s.upsert(
        vecs,
        ids=[1, 2, 3],
        payloads=[{"g": 1}, {"g": 2}, {"g": 1}],
        sparse=[([5, 1], [0.5, 0.125]), None, ([1], [2.0])],
    )
    # 0.125 * 100 = 12.5 -> 12 (half to even); 0.5 * 100 = 50.
    assert s.get_sparse(1) == ([1, 5], [12, 50])
    assert s.get_sparse(2) is None and s.get_sparse(99) is None
    sparse_res = s.search_sparse(([1, 5], [1.0, 0.01]))
    assert isinstance(sparse_res, SparseSearchResult)
    hits, stats = sparse_res
    # 3: 200*100 = 20000; 1: 12*100 + 50*1 = 1250; 2 has no sparse part.
    assert [(h["id"], h["score"]) for h in hits] == [(3, 20000), (1, 1250)]
    assert stats["postings_scored"] == 3 and stats["ties_beyond_k"] == 0
    f = json.dumps({"op": "eq", "key": "g", "value": 1})
    assert [h["id"] for h in s.search_sparse(([5], [1.0]), filter=f)[0]] == [1]
    assert [h["id"] for h in s.search_sparse(([1], [1.0]), allowed_ids=[1])[0]] == [1]
    assert s.search_sparse(([1], [1.0]), allowed_doc_ids=["none"])[0] == []
    with pytest.raises(UltrafineValueError):
        s.upsert(vecs[:1], sparse=[([1], [-1.0])])
    with pytest.raises(UltrafineValueError):
        s.upsert(vecs[:1], sparse=[])
    page = s.list_page(with_vectors=True)
    want = s.state_hash(now_ms=0)
    s.close()

    # Scale persists; a conflicting one is refused.
    with pytest.raises(UltrafineValueError):
        VerifiedStore.open_or_create(tmp_path, name="sp", dim=3, sparse_scale=7)
    r = VerifiedStore.open_or_create(tmp_path, name="sp", dim=3)
    assert r.sparse_scale == 100 and r.state_hash(now_ms=0) == want
    r.close()

    # Export -> upsert_exact (integer rows, never rescaled) reproduces the state.
    codes, norms, rows = page["codes"], page["norms_q20"], page["sparse"]
    assert codes is not None and norms is not None and rows is not None
    t = VerifiedStore.in_memory(dim=3)
    assert t.sparse_scale is None
    t.upsert_exact(
        codes,
        norms,
        [rec["id"] for rec in page["records"]],
        payloads=[rec["payload"] for rec in page["records"]],
        sparse=rows,
    )
    assert t.state_hash(now_ms=0) == want
    # Without a scale, weights must be integers in 0..=65535.
    t.upsert(vecs[:1], ids=[9], sparse=[([3], [7])])
    assert t.get_sparse(9) == ([3], [7])
    for bad in ([0.5], [70000], [-1]):
        with pytest.raises(UltrafineValueError):
            t.upsert(vecs[:1], sparse=[([3], bad)])


def test_with_ties_policies_and_ties_beyond_k() -> None:
    s = VerifiedStore.in_memory(dim=3)
    top = [1.0, 0.0, 0.0]
    tied = [0.6, 0.8, 0.0]
    ids = [0, 14, 9, 13, 12, 5]  # 9 before 12: numeric, not text order
    s.upsert(
        np.array([top, tied, tied, tied, tied, [0.0, 0.0, 1.0]], dtype=np.float32),
        ids=ids,
        payloads=[{"d": i} for i in ["a", "b", "b", "c", "d", "e"]],
    )
    q = np.array(top, dtype=np.float32)

    def got(**kw: Any) -> tuple[list[RecordId], int]:
        hits, cert = s.search(q, **kw)
        return [h["id"] for h in hits], cert.ties_beyond_k

    assert got(k=2) == ([0, 9], 3)
    assert got(k=2, with_ties=True) == ([0, 9, 12, 13, 14], 0)
    assert got(k=2, with_ties=True, max_results=4) == ([0, 9, 12, 13], 1)
    assert got(k=5) == ([0, 9, 12, 13, 14], 0)
    assert got(k=1, with_ties=True) == ([0], 0)
    assert "ties_beyond_k=3" in repr(s.search(q, k=2)[1])
    rows = s.search_batch(np.array([top, top], dtype=np.float32), k=2, with_ties=True)
    assert [[h["id"] for h in hits] for hits, _ in rows] == [[0, 9, 12, 13, 14]] * 2
    bads: list[dict[str, Any]] = [{"max_results": 9}, {"with_ties": True, "max_results": 2}]
    for bad in bads:
        with pytest.raises(UltrafineValueError):
            s.search(q, k=2, **bad)
        with pytest.raises(UltrafineValueError):
            s.search_batch(np.array([top], dtype=np.float32), k=2, **bad)
    with pytest.raises(TypeError):  # MMR has no tie policy (16d)
        s.search_mmr(q, k=2, with_ties=True)  # type: ignore[call-arg]

    sp = VerifiedStore.in_memory(dim=3)
    sp.upsert(
        np.array([top] * 4, dtype=np.float32),
        ids=[3, 1, 4, 2],
        sparse=[([1], [2]), ([1], [1]), ([1], [1]), ([1], [1])],
    )
    hits, stats = sp.search_sparse(([1], [1.0]), k=2)
    assert [h["id"] for h in hits] == [3, 1] and stats["ties_beyond_k"] == 2
    hits, stats = sp.search_sparse(([1], [1.0]), k=2, with_ties=True, max_results=3)
    assert [h["id"] for h in hits] == [3, 1, 2] and stats["ties_beyond_k"] == 1


def test_rrf_fuse_exact_ties_weights_and_hybrid_lists() -> None:
    f = rrf_fuse([[1, 8, 2], [2, 9, 1]])
    assert [h["id"] for h in f] == [1, 2, 8, 9]
    assert (f[0]["num"], f[0]["den"]) == (f[1]["num"], f[1]["den"]) == (124, 3843)
    assert f[0]["ranks"] == [1, 3] and f[2]["ranks"] == [2, None]
    assert f[0]["score"] == pytest.approx(124 / 3843)
    assert [h["id"] for h in rrf_fuse([[2, 9, 1], [1, 8, 2]])] == [1, 2, 8, 9]
    w = rrf_fuse([[1], [2]], k=1, weights=[1, 3], limit=1)
    assert [(h["id"], h["num"], h["den"]) for h in w] == [(2, 3, 2)]
    bad_calls: list[Callable[[], object]] = [
        lambda: rrf_fuse([[1, 1]]),
        lambda: rrf_fuse([[1]], k=0),
        lambda: rrf_fuse([[1]], weights=[1, 2]),
    ]
    for bad in bad_calls:
        with pytest.raises(UltrafineValueError):
            bad()


def test_group_commit_batched_ms_poison_type_and_exit_hook(tmp_path: Path) -> None:
    from ultrafine_vec import _native

    d = tmp_path / "gc"
    store = VerifiedStore.open_or_create(d, name="gc", dim=8, fsync_policy="group_commit")
    vecs = np.eye(8, dtype=np.float32)

    def put(i: int) -> list[RecordId]:
        return store.upsert(vecs[i : i + 1], ids=[i])

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert [i for ids in pool.map(put, range(8)) for i in ids] == list(range(8))
    store.close()
    with VerifiedStore.load(d, mmap=False) as re:
        assert len(re) == 8

    b = VerifiedStore.open_or_create(
        tmp_path / "b", name="b", dim=8, fsync_policy="batched", fsync_batch_size=4, fsync_batch_ms=50
    )
    b.upsert(vecs[:2], ids=[1, 2])
    assert issubclass(StorePoisonedError, (UltrafineError, OSError))
    with pytest.raises(UltrafineValueError, match="group_commit"):
        VerifiedStore.open_or_create(tmp_path / "c", fsync_policy="sometimes")  # type: ignore[arg-type]

    # The atexit hook closes (and syncs) every store this process still has open.
    assert not b.closed
    _native._close_open_stores()
    assert b.closed



def test_float64_inputs_are_not_narrowed_to_float32() -> None:
    """`search_batch` and `update` keep float64 input, as `search` and `upsert` do."""
    rng = np.random.default_rng(7)
    docs = rng.standard_normal((300, 384))
    queries = rng.standard_normal((64, 384))
    ids = range(300)

    store = VerifiedStore.in_memory(dim=384, metric="cosine")
    store.upsert(docs, ids=ids)

    def key(hits: list[Any]) -> list[tuple[RecordId, float]]:
        return [(h["id"], h["raw_score"]) for h in hits]

    single = [key(store.search(q, k=10)[0]) for q in queries]
    batch = [key(hits) for hits, _ in store.search_batch(queries, k=10)]
    assert batch == single
    # The sample is sensitive: narrowing the queries to float32 changes some answers.
    narrowed = [key(store.search(q.astype(np.float32), k=10)[0]) for q in queries]
    assert narrowed != single

    twin = VerifiedStore.in_memory(dim=384, metric="cosine")
    twin.upsert(docs, ids=ids)
    new = rng.standard_normal((20, 384))
    for i, v in enumerate(new):
        assert store.update(ids[i * 7], vector=v)
    twin.upsert(new, ids=[ids[i * 7] for i in range(20)])
    assert store.state_hash() == twin.state_hash()

    docs_f32 = docs[:120].astype(np.float32)
    q_f32 = queries[:16].astype(np.float32)
    s32 = VerifiedStore.in_memory(dim=384, metric="cosine")
    s64 = VerifiedStore.in_memory(dim=384, metric="cosine")
    s32.upsert(docs_f32, ids=ids[:120])
    s64.upsert(docs_f32.astype(np.float64), ids=ids[:120])
    assert s32.state_hash() == s64.state_hash()
    assert [key(h) for h, _ in s32.search_batch(q_f32, k=10)] == [
        key(h) for h, _ in s64.search_batch(q_f32.astype(np.float64), k=10)
    ]


def _letter_counts(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), 26), dtype=np.float32)
    for i, t in enumerate(texts):
        for ch in t.lower():
            if "a" <= ch <= "z":
                out[i, ord(ch) - 97] += 1.0
    return out


def test_store_from_texts_chunks_payloads_and_errors() -> None:
    texts = ["apple pie", "banana bread", "cherry tart", "apple crumble", "date loaf"]
    calls: list[int] = []

    def embed(chunk: list[str]) -> np.ndarray:
        calls.append(len(chunk))
        return _letter_counts(chunk)

    store = store_from_texts(
        texts,
        embed,
        metadatas=[{"n": i} for i in range(5)],
        ids=range(5),
        batch_size=2,
    )
    assert calls == [2, 2, 1]
    assert len(store) == 5 and store.metric == "cosine"
    rec = store.get(1)
    assert rec is not None and rec["payload"] == {"n": 1, "text": "banana bread"}
    hits, cert = store.search(embed(["apple"])[0], k=2)
    assert {h["id"] for h in hits} == {0, 3} and cert.total_docs == 5

    l2 = VerifiedStore(name="l2", metric="l2")
    assert store_from_texts(texts[:2], _letter_counts, store=l2, text_key="body") is l2
    assert l2.metric == "l2" and sorted(str(r["payload"]["body"]) for r in l2.list()) == texts[:2]

    calls.clear()
    assert len(store_from_texts([], embed)) == 0 and calls == []

    bad: list[tuple[Callable[[], object], str]] = [
        (lambda: store_from_texts(texts, embed, batch_size=0), "batch_size"),
        (lambda: store_from_texts(texts, embed, metadatas=[{}]), "metadatas length"),
        (lambda: store_from_texts(texts, embed, ids=[1]), "ids length"),
        (lambda: store_from_texts(texts[:1], embed, metadatas=[{"text": "x"}]), "text key"),
        (lambda: store_from_texts(texts, lambda c: _letter_counts(c)[:1]), "embed returned"),
        (lambda: store_from_texts(texts, lambda c: _letter_counts(c)[0]), "embed returned"),
    ]
    for call, msg in bad:
        with pytest.raises(ValueError, match=msg):
            call()


def test_record_ids_round_trip_as_numbers_and_uuids(tmp_path: Path) -> None:
    v4 = uuid.UUID("6f1c2a34-5b6d-4e7f-8a9b-0c1d2e3f4a5b")
    big = 2**64 - 1
    given: list[RecordIdLike] = [0, big, v4, "7", np.int64(9), "00000000-0000-4000-8000-00000000000A"]
    want: list[RecordId] = [0, big, v4, 7, 9, uuid.UUID("00000000-0000-4000-8000-00000000000a")]
    with VerifiedStore.open_or_create(tmp_path, dim=6) as store:
        out = store.upsert(np.eye(6, dtype=np.float32), ids=given)
        assert out == want
        assert [type(i) for i in out] == [type(i) for i in want]
    with VerifiedStore.load(tmp_path) as store:
        assert [r["id"] for r in store.list()] == want
        assert [r["id"] for r in store.get_many(given)] == want
        for spelling in (v4, str(v4), str(v4).upper()):
            rec = store.get(spelling)
            assert rec is not None and rec["id"] == v4
        # The nil UUID and the number 0 are one id.
        nil = store.get(uuid.UUID(int=0))
        assert nil is not None and nil["id"] == 0
        hits = store.search(np.ones(6, dtype=np.float32), k=6).hits
        assert [h["id"] for h in hits] == [0, 7, 9, big, want[5], v4]
        assert store.delete([str(big), v4]) == 2
        assert [h["id"] for h in rrf_fuse([["7", v4], [v4, 7]])] == [7, v4]


def test_upsert_returns_a_nil_uuid_as_zero() -> None:
    out = VerifiedStore.in_memory(dim=2).upsert(np.eye(1, 2, dtype=np.float32), ids=[uuid.UUID(int=0)])
    assert out == [0] and type(out[0]) is int


def test_invalid_record_ids_are_refused() -> None:
    store = VerifiedStore.in_memory(dim=2)
    v = np.eye(2, dtype=np.float32)[:1]
    for bad in ("doc_1", "", "007", "+7", " 7", "-1", str(2**64), "{" + str(uuid.uuid4()) + "}"):
        with pytest.raises(UltrafineValueError, match="record_id_from_name"):
            store.upsert(v, ids=[bad])
    for number in (-1, 2**64):
        with pytest.raises(UltrafineValueError, match="outside 0"):
            store.get(number)
    for wrong in (True, 1.0, b"7", (1,)):
        with pytest.raises(TypeError, match="record id must be"):
            store.get(wrong)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        store.delete("12")
    assert len(store) == 0


def test_record_id_from_name_is_uuid5() -> None:
    namespace = uuid.uuid5(uuid.NAMESPACE_DNS, "ultrafine-vec")
    for name in ("", "doc_1", "7", "zażółć"):
        assert record_id_from_name(name) == uuid.uuid5(namespace, name)


def test_options_are_keyword_only(tmp_path: Path) -> None:
    store = VerifiedStore.in_memory(dim=2)
    eye = np.eye(2, dtype=np.float32)
    store.upsert(eye, ids=[1, 2])
    index = VerifiedIndex.from_numpy(eye)
    calls: list[Callable[[], object]] = [
        lambda: VerifiedStore("s"),  # type: ignore[call-arg]
        lambda: VerifiedStore.in_memory("s"),  # type: ignore[call-arg]
        lambda: VerifiedStore.open_or_create("s", tmp_path),  # type: ignore[call-arg, arg-type]
        lambda: VerifiedStore.load(path=tmp_path),  # type: ignore[call-arg]
        lambda: store.upsert(eye, [{}, {}]),  # type: ignore[call-arg]
        lambda: store.update(1, eye[0]),  # type: ignore[call-arg]
        lambda: store.search(eye[0], 1),  # type: ignore[call-arg]
        lambda: store.search_batch(eye, 1),  # type: ignore[call-arg]
        lambda: store.search_mmr(eye[0], 1),  # type: ignore[call-arg]
        lambda: store.list(None),  # type: ignore[call-arg]
        lambda: store.list_page(None, 10),  # type: ignore[call-overload]
        lambda: store.count(None),  # type: ignore[call-arg]
        lambda: store.state_hash(0),  # type: ignore[call-arg]
        lambda: store.set_clock(0),  # type: ignore[call-arg]
        lambda: store.get(id=1),  # type: ignore[call-arg]
        lambda: index.search(eye[0], 1),  # type: ignore[call-arg]
        lambda: VerifiedIndex.load(tmp_path, False),  # type: ignore[call-arg]
        lambda: rrf_fuse([[1]], 60),  # type: ignore[call-arg]
    ]
    for call in calls:
        with pytest.raises(TypeError, match="positional|argument"):
            call()
    assert list(tmp_path.iterdir()) == []


def test_columns_accept_any_sequence_and_mapping() -> None:
    from types import MappingProxyType

    store = VerifiedStore.in_memory(dim=2)
    store.upsert(
        ((1.0, 0.0), (0.0, 1.0)),
        ids=(1, 2),
        payloads=({"a": 1}, None),
        doc_ids=("x", None),
        sparse=(((1,), (2,)), None),
    )
    assert [r["payload"] for r in store.list()] == [{"a": 1}, {}]
    store.set_metadata(MappingProxyType({"k": "v"}))
    assert store.metadata == {"k": "v"}
    assert store.update(1, vector=(0.0, 1.0), payload=MappingProxyType({"a": 2}))
    assert [h["id"] for h in store.search((0.0, 1.0), k=2, allowed_ids=(1, 2)).hits] == [1, 2]


def test_fsync_batch_options_need_the_batched_policy(tmp_path: Path) -> None:
    for kwargs in ({"fsync_batch_ms": 5}, {"fsync_batch_size": 64}):
        with pytest.raises(UltrafineValueError, match="batched"):
            VerifiedStore.open_or_create(tmp_path / "s", **kwargs)  # type: ignore[arg-type]
    assert not (tmp_path / "s").exists()
    VerifiedStore.open_or_create(tmp_path / "s", fsync_policy="batched").close()


def test_other_format_versions_are_refused(tmp_path: Path) -> None:
    with VerifiedStore.open_or_create(tmp_path, dim=2) as store:
        store.upsert(np.eye(2, dtype=np.float32), ids=[1, 2])
        store.checkpoint()
    manifest = tmp_path / "manifest.json"
    doc = json.loads(manifest.read_text())
    doc["format_version"] = 1
    manifest.write_text(json.dumps(doc))
    openers: list[Callable[[], object]] = [
        lambda: VerifiedStore.load(tmp_path),
        lambda: VerifiedStore.open_or_create(tmp_path),
        lambda: VerifiedStore.open_readonly(tmp_path),
        lambda: VerifiedStore.verify_dir(tmp_path),
    ]
    for call in openers:
        with pytest.raises(UnsupportedFormatError, match="version 1.*ultrafine-migrate.*rebuild") as err:
            call()
        assert isinstance(err.value, OSError) and isinstance(err.value, UltrafineError)
    assert json.loads(manifest.read_text()) == doc


def test_payloads_must_be_mappings() -> None:
    store = VerifiedStore.in_memory(dim=2)
    v = np.eye(2, dtype=np.float32)
    store.upsert(v, ids=[1, 2], payloads=[{"a": 1}, None])
    before = store.state_hash()
    page = store.list_page(with_vectors=True)
    codes, norms = page["codes"], page["norms_q20"]
    assert codes is not None and norms is not None
    for bad in ([1], "text", 1, True):
        calls: list[Callable[[], object]] = [
            lambda: store.upsert(v, payloads=[{}, bad]),  # type: ignore[list-item]
            lambda: store.upsert_exact(codes, norms, [1, 2], payloads=[{}, bad]),  # type: ignore[list-item]
            lambda: store.update(1, payload=bad),  # type: ignore[arg-type]
            lambda: store.patch_payload(1, bad),  # type: ignore[arg-type]
        ]
        for call in calls:
            with pytest.raises(TypeError, match="payload must be a dict"):
                call()
    for number in (2**64, -(2**63) - 1):
        with pytest.raises(UltrafineValueError, match="integer in JSON"):
            store.update(1, payload={"n": number})
    assert store.state_hash() == before


def test_nesting_is_limited() -> None:
    def nested(depth: int) -> dict[str, object]:
        value: object = 1
        for level in range(depth - 1):
            value = [value] if level % 2 else {"k": value}
        return {"x": value}

    store = VerifiedStore.in_memory(dim=2)
    v = np.eye(2, dtype=np.float32)[:1]
    store.upsert(v, ids=[1], payloads=[nested(64)])
    record = store.get(1)
    assert record is not None and record["payload"] == nested(64)
    before = store.state_hash()
    page = store.list_page(with_vectors=True)
    endless: list[object] = []
    endless.append(endless)
    for bad in (nested(65), nested(100_000), {"x": endless}):
        calls: list[Callable[[], object]] = [
            lambda: store.upsert(v, payloads=[bad]),
            lambda: store.upsert_exact(page["codes"], page["norms_q20"], [1], payloads=[bad]),
            lambda: store.update(1, payload=bad),
            lambda: store.update(1, vector=v[0], payload=bad),
            lambda: store.patch_payload(1, bad),
        ]
        for call in calls:
            with pytest.raises(UltrafineValueError, match="at most 64"):
                call()
    assert store.state_hash() == before

    leaf: dict[str, object] = {"op": "is_empty", "key": "missing"}
    deep = leaf
    for _ in range(100):
        deep = {"op": "not", "filter": deep}
    assert store.count(filter=deep) == store.count(filter=json.dumps(deep)) == 1  # type: ignore[arg-type]
    for _ in range(100_000):
        deep = {"op": "not", "filter": deep}
    with pytest.raises(UltrafineValueError, match="a filter 127"):
        store.count(filter=deep)  # type: ignore[arg-type]


def test_filters_with_unknown_keys_are_refused() -> None:
    store = VerifiedStore.in_memory(dim=2)
    store.upsert(np.eye(2, dtype=np.float32), payloads=[{"t": 1, "u": 1}, {"t": 1, "u": 2}])
    leaf: FilterDict = {"op": "eq", "key": "t", "value": 1}
    stray = {**leaf, "and": [{"op": "eq", "key": "u", "value": 2}]}
    for bad in (stray, {"op": "not", "filter": stray}, json.dumps(stray)):
        with pytest.raises(UltrafineValueError, match="unknown field `and`"):
            store.count(filter=bad)  # type: ignore[arg-type]
        with pytest.raises(UltrafineValueError, match="unknown field `and`"):
            store.delete_by_filter(bad)  # type: ignore[arg-type]
    assert len(store) == 2


def test_out_of_range_numbers_are_value_errors(tmp_path: Path) -> None:
    store = VerifiedStore.in_memory(dim=2)
    v = np.eye(2, dtype=np.float32)
    store.upsert(v, ids=[1, 2], sparse=[([1], [1]), None])
    index = VerifiedIndex.from_numpy(v)
    q = v[0]
    rows = np.array([0], dtype=np.int64)
    calls: list[Callable[[int], object]] = [
        lambda n: store.search(q, k=n),
        lambda n: store.search(q, threads=n),
        lambda n: store.search(q, with_ties=True, max_results=n),
        lambda n: store.search_batch(v, k=n),
        lambda n: store.search_mmr(q, fetch_k=n),
        lambda n: store.search_sparse(([1], [1]), k=n),
        lambda n: store.search_sparse(([n], [1])),
        lambda n: store.search_hybrid(q, ([1], [1]), w_dense=n),
        lambda n: store.search_hybrid(q, ([1], [1]), w_sparse=n),
        lambda n: store.upsert(v, sparse=[([n], [1]), None]),
        lambda n: store.list(limit=n),
        lambda n: store.list_page(limit=n),
        lambda n: store.list_page(cursor=ListCursor((0, n))),
        lambda n: store.scrub(max_bytes=n),
        lambda n: store.set_clock(now_ms=n),
        lambda n: store.state_hash(now_ms=n),
        lambda n: VerifiedStore.in_memory(dim=n),
        lambda n: VerifiedStore(threads=n),
        lambda n: VerifiedStore.open_or_create(tmp_path / "s", wal_max_ops=n),
        lambda n: VerifiedStore.open_or_create(tmp_path / "s", sparse_scale=n),
        lambda n: VerifiedStore.open_readonly(tmp_path / "s", at_seq=n),
        lambda n: index.search(q, k=n),
        lambda n: index.search_filtered(q, rows, k=n),
        lambda n: index.exact_brute_force(q, k=n),
        lambda n: rrf_fuse([[1]], k=n),
        lambda n: rrf_fuse([[1]], weights=[n]),
    ]
    for i, call in enumerate(calls):
        for n in (-1, 2**70):
            with pytest.raises(UltrafineValueError, match="out of range for this argument"):
                call(n)
                pytest.fail(f"call {i} accepted {n}")
    huge = 10**400
    with pytest.raises(UltrafineValueError, match="out of range"):
        store.search(q, score_threshold=huge)
    with pytest.raises(UltrafineValueError, match="out of range"):
        store.search([huge, 0])
    with pytest.raises(TypeError):
        store.search(q, k=1.5)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_search_mmr_applies_threshold_and_dedup() -> None:
    rng = np.random.default_rng(3)
    store = VerifiedStore.in_memory(dim=8)
    store.upsert(
        rng.standard_normal((40, 8)).astype(np.float32),
        ids=list(range(40)),
        doc_ids=[f"doc_{i % 8}" for i in range(40)],
    )
    q = rng.standard_normal(8).astype(np.float32)
    deduped, _ = store.search_mmr(q, k=8, fetch_k=8, dedup_by_doc_id=True)
    assert len({h["doc_id"] for h in deduped}) == 8
    cut = store.search(q, k=6).hits[-1]["raw_score"]
    above, _ = store.search_mmr(q, k=10, score_threshold=cut, threshold_on_raw=True)
    want, _ = store.search(q, k=10, score_threshold=cut, threshold_on_raw=True)
    assert 5 <= len(above) <= 6
    assert {h["id"] for h in above} == {h["id"] for h in want}


def test_replace_documents_leaves_only_the_new_records(tmp_path: Path) -> None:
    eye = np.eye(4, dtype=np.float32)

    def stored(s: VerifiedStore) -> list[tuple[RecordId, str | None, object]]:
        return [(r["id"], r["doc_id"], r["payload"].get("v")) for r in s.list()]

    with VerifiedStore(path=tmp_path / "s", dim=4) as store:
        store.upsert(eye, ids=[1, 2, 3, 4], doc_ids=["a", "a", "b", "c"], payloads=[{"v": 1}] * 4)
        old = stored(store)
        bad = eye[:2].copy()
        bad[1, 0] = np.nan
        failing: list[tuple[Callable[[], object], type[Exception]]] = [
            (lambda: store.replace_documents(bad, doc_ids=["a", "a"]), UltrafineValueError),
            (lambda: store.replace_documents(eye[:2], doc_ids=["a"]), UltrafineValueError),
            (lambda: store.replace_documents(np.eye(3), doc_ids=["a"] * 3), UltrafineValueError),
            (lambda: store.replace_documents(eye[:1], doc_ids="a"), TypeError),
            (lambda: store.replace_documents(eye[:1], doc_ids=[None]), TypeError),  # type: ignore[list-item]
        ]
        for call, error in failing:
            with pytest.raises(error):
                call()
            assert stored(store) == old

        # `a` keeps one record and gains one, `b` is replaced under a random id, `c` is not named.
        rows = [[0.0, 1.0, 0.0, 0.0], eye[2], eye[3].astype(np.float64)]
        ids = store.replace_documents(
            rows, doc_ids=["a", "a", "b"], ids=[2, 7, None], payloads=[{"v": 2}] * 3
        )
        assert ids[:2] == [2, 7] and isinstance(ids[2], uuid.UUID)
        new = [(4, "c", 1), (2, "a", 2), (7, "a", 2), (ids[2], "b", 2)]
        assert stored(store) == new
        assert store.replace_documents([], doc_ids=[]) == []
        assert stored(store) == new
    with VerifiedStore.load(tmp_path / "s") as store:
        assert stored(store) == new


def _view_store(**options: Any) -> VerifiedStore:
    store = VerifiedStore(dim=3, sparse_scale=10, **options)
    store.upsert(
        [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0]],
        ids=[1, 2, 3],
        doc_ids=["a", "a", "b"],
        payloads=[{"n": 1}, {"n": 2}, {"n": 3, "expires_at_ms": 2**60}],
        sparse=[([1], [1.0]), ([1, 2], [0.5, 1.0]), ([2], [2.0])],
    )
    return store


def test_store_view_is_one_version(tmp_path: Path) -> None:
    query, terms = np.array([1.0, 0.2, 0.0], dtype=np.float32), ([1, 2], [1.0, 1.0])
    for store in (_view_store(), _view_store(path=tmp_path / "s")):

        def answers(view: StoreView) -> list[Any]:
            page = view.list_page(with_vectors=True)
            dense, certificate = view.search(query, filter={"op": "gt", "key": "n", "value": 0})
            return [
                dense,
                certificate.total_docs,
                [r.hits for r in view.search_batch([query, query], filters=[None, None])],
                view.search_mmr(query, k=2, fetch_k=3).hits,
                view.search_sparse(terms).hits,
                view.search_hybrid(query, terms).hits,
                view.get(1),
                view.get_many([h["id"] for h in dense]),
                view.get_sparse(2),
                view.list(limit=2),
                page["codes"].tolist(),
                view.count(filter={"op": "eq", "key": "n", "value": 2}),
                view.state_hash(),
                (len(view), view.dim, view.metric, view.last_seq),
            ]

        with store.view() as view:
            before = answers(view)
            assert before[-1] == (3, 3, "cosine", store.last_seq)
            assert before[-2] == store.state_hash()
            assert "count=3" in repr(view) and not view.closed
            now = view.now_ms()
            store.set_clock(now_ms=2**61)
            store.delete([1])
            store.upsert([[0.0, 0.0, 1.0]], ids=[2], payloads=[{"n": 20}])
            store.compact()
            assert (len(store), len(view)) == (1, 3)
            assert answers(view) == before
            assert view.now_ms() == now
            store.close()
            assert answers(view) == before
        assert view.closed
        view.close()
        assert "closed=True" in repr(view)
        for read in (lambda: view.search(query), lambda: view.get(1), lambda: len(view),
                     lambda: view.dim, view.now_ms):
            with pytest.raises(StoreClosedError):
                read()
        with pytest.raises(UltrafineValueError):
            store.view().search(query, k=1, max_results=5)
    with pytest.raises(TypeError):
        StoreView()


def test_with_payload_false_changes_only_the_payload() -> None:
    store = _view_store()
    query, terms = np.array([1.0, 0.2, 0.0], dtype=np.float32), ([1, 2], [1.0, 1.0])

    def searches(s: VerifiedStore | StoreView) -> list[Callable[[bool], list[Any]]]:
        return [
            lambda p: s.search(query, with_payload=p).hits,
            lambda p: s.search(query, dedup_by_doc_id=True, with_payload=p).hits,
            lambda p: s.search_batch([query], with_payload=p)[0].hits,
            lambda p: s.search_mmr(query, k=2, with_payload=p).hits,
            lambda p: s.search_sparse(terms, with_payload=p).hits,
            lambda p: s.search_hybrid(query, terms, with_payload=p).hits,
        ]

    with store.view() as view:
        for search in searches(store) + searches(view):
            full, bare = search(True), search(False)
            assert full and all(h["payload"]["n"] for h in full)
            assert bare == [{**h, "payload": None} for h in full]
        # The documented use: over-fetch without payloads, fuse, then read the winners.
        dense = view.search(query, with_payload=False).hits
        sparse = view.search_sparse(terms, with_payload=False).hits
        fused = rrf_fuse([[h["id"] for h in dense], [h["id"] for h in sparse]], limit=2)
        records = view.get_many([f["id"] for f in fused])
        assert [r["id"] for r in records] == [f["id"] for f in fused]
        assert all(r["payload"]["n"] == r["id"] for r in records)


def test_option_names_are_exact(tmp_path: Path) -> None:
    for metric in ("ip", "inner_product", "euclidean", "COSINE", " cosine "):
        with pytest.raises(UltrafineValueError, match="unknown"):
            VerifiedStore.in_memory(metric=metric)  # type: ignore[arg-type]
    for options in (
        {"metric": "Dot"},
        {"durability": "WAL"},
        {"durability": " wal"},
        {"fsync_policy": "every-op"},
        {"fsync_policy": "Batched"},
        {"fsync_policy": "batched:8"},
        {"fsync_policy": "batched:8", "fsync_batch_size": 8},
    ):
        with pytest.raises(UltrafineValueError, match="unknown"):
            VerifiedStore.open_or_create(tmp_path / "s", **options)
    assert not (tmp_path / "s").exists()
    store = VerifiedStore.in_memory(dim=2)
    for kind in ("int", "Keyword", "integer "):
        with pytest.raises(UltrafineValueError, match="unknown"):
            store.create_payload_index("a", kind)  # type: ignore[arg-type]
    assert store.list_payload_indexes() == {}


def test_file_options_need_a_path(tmp_path: Path) -> None:
    options: list[dict[str, object]] = [
        {"durability": "wal"},
        {"mmap": True},
        {"fsync_policy": "every_op"},
        {"fsync_batch_size": 8},
        {"fsync_batch_ms": 5},
        {"wal_max_bytes": 1 << 20},
        {"wal_max_ops": 10},
    ]
    for option in options:
        (name,) = option
        with pytest.raises(UltrafineValueError, match=f"{name} needs path"):
            VerifiedStore(dim=2, **option)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="unexpected keyword"):
            VerifiedStore.in_memory(dim=2, **option)  # type: ignore[arg-type]
    store = VerifiedStore(
        path=tmp_path / "s", dim=2, mmap=False, fsync_policy="batched", fsync_batch_size=8, wal_max_ops=10
    )
    store.close()
    assert len(VerifiedStore(dim=2, auto_compact_tombstone_ratio=0.5, sparse_scale=100)) == 0


def test_bools_are_not_numbers() -> None:
    store = VerifiedStore.in_memory(dim=2)
    v = np.eye(2, dtype=np.float32)
    store.upsert(v, ids=[1, 2], sparse=[([1], [1]), None])
    index = VerifiedIndex.from_numpy(v)
    rows = np.zeros(1, dtype=np.int64)
    before = store.state_hash()
    calls: list[Callable[[], object]] = [
        lambda: VerifiedStore.in_memory(dim=True),
        lambda: VerifiedStore.in_memory(threads=True),
        lambda: VerifiedStore(auto_compact_tombstone_ratio=True),
        lambda: store.search(v[0], k=True),
        lambda: store.search(v[0], threads=True),
        lambda: store.search(v[0], score_threshold=True),
        lambda: store.search(v[0], with_ties=True, max_results=True),
        lambda: store.search_batch(v, k=True),
        lambda: store.search_mmr(v[0], fetch_k=True),
        lambda: store.search_mmr(v[0], lambda_mult=True),
        lambda: store.search_sparse(([1], [1.0]), k=True),
        lambda: store.search_hybrid(v[0], ([1], [1.0]), w_dense=True),
        lambda: store.list(limit=True),
        lambda: store.set_clock(now_ms=True),
        lambda: store.get(True),
        lambda: index.search(v[0], k=True),
        lambda: index.search_filtered(v[0], rows, k=True),
        lambda: rrf_fuse([[1]], k=True),
        lambda: rrf_fuse([[1]], limit=True),
    ]
    for call in calls:
        with pytest.raises(TypeError):
            call()
    assert store.state_hash() == before


def test_binary_data_is_not_json_or_a_vector() -> None:
    store = VerifiedStore.in_memory(dim=2)
    v = np.eye(2, dtype=np.float32)
    store.upsert(v, ids=[1, 2], payloads=[{"a": [97, 98]}, None])
    before = store.state_hash()
    for data in (b"ab", bytearray(b"ab"), memoryview(b"ab")):
        calls: list[Callable[[], object]] = [
            lambda: store.upsert(v, payloads=[{"a": data}, None]),
            lambda: store.update(1, payload={"a": {"b": [data]}}),
            lambda: store.patch_payload(1, {"a": data}),
            lambda: store.count(filter={"op": "eq", "key": "a", "value": data}),
            lambda: store.count(filter={"op": "in", "key": "a", "values": [data]}),
            lambda: store.count(filter={"op": "in", "key": "a", "values": data}),
        ]
        for call in calls:
            with pytest.raises(TypeError, match=f"{type(data).__name__} is not a JSON value"):
                call()
        for vector in (lambda: store.search(data), lambda: store.upsert([data])):
            with pytest.raises(TypeError, match=type(data).__name__):
                vector()
    assert store.state_hash() == before


def test_vectors_are_float32_or_float64_arrays() -> None:
    store = VerifiedStore.in_memory(dim=2)
    v = np.eye(2, dtype=np.float32)
    store.upsert(v, ids=[1, 2])
    index = VerifiedIndex.from_numpy(v)
    rows = np.zeros(1, dtype=np.int64)
    mask = np.ones(2, dtype=np.bool_)
    before = store.state_hash()
    for dtype in (np.bool_, np.int32, np.int64, np.uint8, np.float16):
        m: Any = np.eye(2, dtype=dtype)
        q = m[0]
        calls: list[Callable[[], object]] = [
            lambda: store.upsert(m),
            lambda: store.upsert([q]),
            lambda: store.update(1, vector=q),
            lambda: store.search(q),
            lambda: store.search_mmr(q),
            lambda: store.search_hybrid(q, ([1], [1.0])),
            lambda: store.search_batch(m),
            lambda: VerifiedIndex.from_numpy(m),
            lambda: index.search(q),
            lambda: index.search_timed(q),
            lambda: index.search_batch(m),
            lambda: index.search_batch_filtered(m, rows),
            lambda: index.search_filtered(q, rows),
            lambda: index.search_filtered_mask(q, mask),
            lambda: index.exact_brute_force(q),
        ]
        for call in calls:
            with pytest.raises(TypeError, match=f"float32 or float64 array, not .*{np.dtype(dtype)}"):
                call()
    wrong: Any = v
    with pytest.raises(TypeError, match="1-D float32 or float64 array, not a 2-D"):
        store.search(wrong)
    not_an_array: Any = [1.0, 0.0]
    with pytest.raises(TypeError, match="float64 array, not list"):
        index.search(not_an_array)
    assert store.state_hash() == before


def test_index_takes_float64_without_narrowing() -> None:
    rng = np.random.default_rng(3)
    d64 = rng.standard_normal((300, 24))
    q64 = rng.standard_normal((4, 24))
    mask = np.zeros(300, dtype=np.bool_)
    mask[::3] = True
    rows = np.flatnonzero(mask).astype(np.int64)
    allowed = [int(i) for i in rows]
    store = VerifiedStore.in_memory(dim=24)
    store.upsert(d64, ids=list(range(300)))
    index = VerifiedIndex.from_numpy(d64)
    batch = index.search_batch(q64, k=7)
    filtered = index.search_batch_filtered(q64, rows, k=7)
    for i, q in enumerate(q64):
        want = [h["id"] for h in store.search(q, k=7).hits]
        assert index.search(q, k=7)[0].tolist() == want
        timed = index.search_timed(q, k=7)
        assert timed[0].tolist() == want
        assert set(timed[3]) == {"prepare_ns", "scan_ns", "refine_ns", "exact_ns", "total_ns"}
        assert index.exact_brute_force(q, k=7)[0].tolist() == want
        assert batch[0][i].tolist() == want
        some = [h["id"] for h in store.search(q, k=7, allowed_ids=allowed).hits]
        assert index.search_filtered(q, rows, k=7)[0].tolist() == some
        assert index.search_filtered_mask(q, mask, k=7)[0].tolist() == some
        assert filtered[0][i].tolist() == some
    with pytest.raises(UltrafineValueError, match="contiguous"):
        index.search_batch(np.asfortranarray(q64))
    with pytest.raises(UltrafineValueError, match="contiguous"):
        index.search(np.repeat(q64[0], 2)[::2])


def test_thresholds_and_filter_numbers_are_finite() -> None:
    store = VerifiedStore.in_memory(dim=2)
    v = np.eye(2, dtype=np.float32)
    store.upsert(v, payloads=[{"a": None}, {"a": 1}])
    for x in (float("nan"), float("inf"), float("-inf")):
        calls: list[Callable[[], object]] = [
            lambda: store.search(v[0], score_threshold=x),
            lambda: store.search_batch(v, score_threshold=x),
            lambda: store.search_mmr(v[0], score_threshold=x),
            lambda: store.count(filter={"op": "eq", "key": "a", "value": x}),
            lambda: store.search(v[0], filter={"op": "gt", "key": "a", "value": x}),
        ]
        for call in calls:
            with pytest.raises(UltrafineValueError, match="finite"):
                call()


def test_update_needs_a_vector_or_a_payload() -> None:
    store = VerifiedStore.in_memory(dim=2)
    store.upsert(np.eye(2, dtype=np.float32), ids=[1, 2], payloads=[{"a": 1}, None])
    with pytest.raises(UltrafineValueError, match="needs a vector, a payload or both"):
        store.update(1)
    assert store.update(1, vector=[0.0, 1.0])
    assert store.update(1, payload={"b": 2})
    record = store.get(1)
    assert record is not None and record["payload"] == {"b": 2}
    assert [h["id"] for h in store.search([0.0, 1.0], k=2).hits] == [1, 2]
    assert not store.update(9, vector=[0.0, 1.0]) and not store.update(9, payload={})


def test_matrices_not_in_row_major_order_are_refused() -> None:
    v = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
    store = VerifiedStore.in_memory(dim=4)
    index = VerifiedIndex.from_numpy(v)
    rows = np.zeros(1, dtype=np.int64)
    # Every matrix has 4 columns, so only its layout is wrong.
    layouts: list[Callable[[np.ndarray], np.ndarray]] = [
        np.asfortranarray,
        lambda x: x.reshape(4, 3).T,
        lambda x: np.repeat(x, 2, axis=1)[:, ::2],
        lambda x: np.repeat(x, 2, axis=0)[::2, :],
        lambda x: x[::-1],
        lambda x: x[:, ::-1],
    ]
    for m in [f(x) for f in layouts for x in (v, v.astype(np.float64))]:
        calls: list[Callable[[], object]] = [
            lambda: store.upsert(m),
            lambda: store.search_batch(m),
            lambda: VerifiedIndex.from_numpy(m),
            lambda: index.search_batch(m),
            lambda: index.search_batch_filtered(m, rows),
            lambda: store.search(v[0, ::-1]),
            lambda: index.search(v[0, ::-1]),
        ]
        for call in calls:
            with pytest.raises(UltrafineValueError, match=r"C-contiguous: use np\.ascontiguousarray"):
                call()
    assert len(store) == 0
    # Read by row, whatever the layout.
    store.upsert(v, ids=[1, 2, 3])
    page = store.list_page(with_vectors=True)
    copy = VerifiedStore.in_memory(dim=4)
    copy.upsert_exact(np.asfortranarray(page["codes"]), page["norms_q20"], [1, 2, 3])
    assert copy.state_hash() == store.state_hash()


def test_nested_bool_and_binary_arguments_are_rejected() -> None:
    store = VerifiedStore.in_memory(dim=4)
    store_sp = VerifiedStore(dim=4, sparse_scale=100)
    store_sp.upsert([[1.0, 0.0, 0.0, 0.0]], ids=[1], sparse=[([1], [1.0])])
    before = store_sp.state_hash()
    calls: list[Callable[[], object]] = [
        lambda: store_sp.search_sparse((b"ab", [1.0, 2.0])),
        lambda: store_sp.search_sparse((bytearray(b"ab"), [1.0, 2.0])),
        lambda: store_sp.search_sparse((memoryview(b"ab"), [1.0, 2.0])),
        lambda: store_sp.upsert([[1.0, 0.0, 0.0, 0.0]], sparse=[(b"a", [1.0])]),
        lambda: store_sp.search_sparse(([True], [1.0])),
        lambda: store_sp.search_sparse(([1], [True])),
        lambda: store_sp.search_sparse(([1], np.array([True]))),  # type: ignore[arg-type]
        lambda: store_sp.search_hybrid([1.0, 0.0, 0.0, 0.0], ([True], [True])),
        lambda: rrf_fuse([[1]], weights=[True]),
        lambda: store.search([True, False, 0.0, 0.0]),
        lambda: store.upsert([[True, False, 0.0, 0.0]]),
        lambda: store.update(1, vector=[True, False, 0.0, 0.0]),
        lambda: store_sp.list_page(cursor=(False, False)),  # type: ignore[call-overload]
        lambda: store_sp.scrub(cursor=(False, 0, 0, 0)),  # type: ignore[arg-type]
    ]
    for call in calls:
        with pytest.raises(TypeError):
            call()
    assert store_sp.state_hash() == before


def test_oversized_dim_is_rejected(tmp_path: Path) -> None:
    for bad in (2**24 + 1, 2**32, 2**63 - 1):
        with pytest.raises(UltrafineValueError):
            VerifiedStore.in_memory(dim=bad)
        with pytest.raises(UltrafineValueError):
            VerifiedStore(path=tmp_path / f"s_{bad}", dim=bad)


def test_verified_index_copies_numpy_buffers_before_releasing_gil() -> None:
    # Flippers mutate arrays using Python-level writes that hold the GIL; if VerifiedIndex
    # dereferenced borrowed slices after releasing the GIL, these loops would observe torn rows,
    # torn masks, or torn query batches.
    def run_race(
        flip: Callable[[bool], None],
        check: Callable[[], None],
        iterations: int,
    ) -> None:
        stop = threading.Event()

        def worker() -> None:
            flag = False
            while not stop.is_set():
                flip(flag)
                flag = not flag

        t = threading.Thread(target=worker)
        t.start()
        try:
            for _ in range(iterations):
                check()
        finally:
            stop.set()
            t.join()

    # 1. from_numpy: spans multiple 12 MiB chunks so the flipper races across GIL
    # release/re-acquire boundaries. memoryview slice assignment holds the GIL for the whole
    # write (unlike ndarray.fill, which releases the GIL on large arrays); chunks may observe
    # different flips, while whole-row GIL-protected copies keep every row untorn.
    n, d = 20_000, 256
    big = np.ones((n, d), dtype=np.float32)
    q_ones = np.ones(d, dtype=np.float32)
    big_mv = memoryview(big).cast("B")
    pos_bytes = big.tobytes()
    neg_bytes = (-big).tobytes()

    def flip_big(flag: bool) -> None:
        big_mv[:] = pos_bytes if flag else neg_bytes

    def check_from_numpy() -> None:
        idx = VerifiedIndex.from_numpy(big)
        _, scores, _ = idx.search(q_ones, k=n)
        torn = scores[(scores > -0.95) & (scores < 0.95)]
        assert len(torn) == 0

    run_race(flip_big, check_from_numpy, 15)

    # 2. search_filtered_mask (memoryview slice write holds the GIL, unlike ndarray.fill)
    n_m, d_m = 40_000, 16
    rng = np.random.default_rng(0)
    idx_m = VerifiedIndex.from_numpy(rng.standard_normal((n_m, d_m)).astype(np.float32))
    q_m = rng.standard_normal(d_m).astype(np.float32)
    mask = np.ones(n_m, dtype=np.bool_)
    mask_mv = memoryview(mask).cast("B")
    mask_true = np.ones(n_m, dtype=np.bool_).tobytes()
    mask_false = np.zeros(n_m, dtype=np.bool_).tobytes()

    def flip_mask(flag: bool) -> None:
        mask_mv[:] = mask_true if flag else mask_false

    def check_mask() -> None:
        _, _, cert = idx_m.search_filtered_mask(q_m, mask, k=10)
        assert cert.total_docs in (0, n_m)

    run_race(flip_mask, check_mask, 20)

    # 3. search_batch
    q_count, d_b = 1_000, 32
    queries = np.ones((q_count, d_b), dtype=np.float32)
    idx_b = VerifiedIndex.from_numpy(np.array([[1.0] * d_b, [-1.0] * d_b], dtype=np.float32))
    q_mv = memoryview(queries).cast("B")
    q_pos = queries.tobytes()
    q_neg = (-queries).tobytes()

    def flip_queries(flag: bool) -> None:
        q_mv[:] = q_pos if flag else q_neg

    def check_batch() -> None:
        ids, scores, _ = idx_b.search_batch(queries, k=1)
        torn = scores[(scores < 0.99) & (scores > -0.99)]
        assert len(torn) == 0 and len(set(ids[:, 0].tolist())) == 1

    run_race(flip_queries, check_batch, 20)


def test_from_numpy_chunked_bit_identical_and_large_dim(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)

    def save_bytes(idx: VerifiedIndex, name: str) -> tuple[bytes, bytes]:
        out = tmp_path / name
        idx.save(out)
        return (out / "index.ufv").read_bytes(), (out / "exact_i16.bin").read_bytes()

    # dim=768 -> 12 MiB scratch gives 4096 f32 rows / 2048 f64 rows per chunk.
    # Test n divisible by chunk & TILE_DOCS (8192), divisible by TILE_DOCS only (4112),
    # and non-divisible by both (4103).
    dim = 768
    for n in (8192, 4112, 4103):
        d32 = np.ascontiguousarray(rng.standard_normal((n, dim)), dtype=np.float32)
        d64 = np.ascontiguousarray(d32, dtype=np.float64)

        idx_mem32 = VerifiedIndex.from_numpy(d32)
        idx_mmap32 = VerifiedIndex.from_numpy(d32, mmap_path=tmp_path / f"m32_{n}.bin")
        idx_mem64 = VerifiedIndex.from_numpy(d64)
        idx_mmap64 = VerifiedIndex.from_numpy(d64, mmap_path=tmp_path / f"m64_{n}.bin")

        want_ufv, want_exact = save_bytes(idx_mem32, f"mem32_{n}")
        for tag, idx in (
            ("mmap32", idx_mmap32),
            ("mem64", idx_mem64),
            ("mmap64", idx_mmap64),
        ):
            got_ufv, got_exact = save_bytes(idx, f"{tag}_{n}")
            assert got_ufv == want_ufv, f"index.ufv mismatch for {tag} n={n}"
            assert got_exact == want_exact, f"exact_i16.bin mismatch for {tag} n={n}"

        if n == 4103:
            q = np.ascontiguousarray(rng.standard_normal(dim), dtype=np.float32)
            ids, scores, cert = idx_mem32.search(q, k=10)
            bf_ids, bf_scores = idx_mem32.exact_brute_force(q, k=10)
            assert cert.total_docs == n
            assert np.array_equal(ids, bf_ids)
            assert np.array_equal(scores, bf_scores)

    # Large dim where 16 * dim * 4 > 12 MiB -> chunk_rows falls back to TILE_DOCS=16, clamped to n.
    big_dim = 200_000
    for n in (20, 5):
        d_big = np.ascontiguousarray(rng.standard_normal((n, big_dim)), dtype=np.float32)
        idx_mem = VerifiedIndex.from_numpy(d_big)
        idx_mmap = VerifiedIndex.from_numpy(d_big, mmap_path=tmp_path / f"big_{n}.bin")
        assert save_bytes(idx_mem, f"big_mem_{n}") == save_bytes(idx_mmap, f"big_mmap_{n}")


def test_from_numpy_chunked_errors_preserve_global_lowest_index_and_mmap_atomicity(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    n, dim = 5000, 768  # spans 2 f32 chunks (4096 + 904) and 3 f64 chunks (2048 + 2048 + 904)
    d32 = np.ascontiguousarray(rng.standard_normal((n, dim)), dtype=np.float32)
    nan_row, nan_col = 4500, 17
    inf_row, inf_col = 4800, 3
    norm_row = 4900
    d32[nan_row, nan_col] = np.nan
    d32[inf_row, inf_col] = np.inf
    d32[norm_row, 0] = 2.0e6
    d64 = np.ascontiguousarray(d32, dtype=np.float64)

    existing_dir = tmp_path / "existing"
    existing_dir.mkdir()
    existing_path = existing_dir / "exact_i16.bin"
    existing_path.write_bytes(b"keep")

    absent_dir = tmp_path / "absent"
    absent_dir.mkdir()
    absent_path = absent_dir / "exact_i16.bin"

    want_elem = nan_row * dim + nan_col
    for arr in (d32, d64):
        with pytest.raises(UltrafineValueError, match=f"element {want_elem}\\b"):
            VerifiedIndex.from_numpy(arr)
        with pytest.raises(UltrafineValueError, match=f"element {want_elem}\\b"):
            VerifiedIndex.from_numpy(arr, mmap_path=existing_path)
        with pytest.raises(UltrafineValueError, match=f"element {want_elem}\\b"):
            VerifiedIndex.from_numpy(arr, mmap_path=absent_path)

    assert existing_path.read_bytes() == b"keep"
    assert [p.name for p in existing_dir.iterdir()] == ["exact_i16.bin"]
    assert not absent_path.exists()
    assert list(absent_dir.iterdir()) == []

    # Clear NaN and Inf -> NormOutOfRange on row 4900 (chunk 2+ for both f32 and f64).
    d32[nan_row, nan_col] = 0.0
    d32[inf_row, inf_col] = 0.0
    d64 = np.ascontiguousarray(d32, dtype=np.float64)
    for arr in (d32, d64):
        with pytest.raises(UltrafineValueError, match="outside the supported range"):
            VerifiedIndex.from_numpy(arr)
        with pytest.raises(UltrafineValueError, match="outside the supported range"):
            VerifiedIndex.from_numpy(arr, mmap_path=existing_path)
        with pytest.raises(UltrafineValueError, match="outside the supported range"):
            VerifiedIndex.from_numpy(arr, mmap_path=absent_path)

    assert existing_path.read_bytes() == b"keep"
    assert [p.name for p in existing_dir.iterdir()] == ["exact_i16.bin"]
    assert not absent_path.exists()
    assert list(absent_dir.iterdir()) == []


# Runs in a process of its own: whether rayon's global pool has started is process state.
_FORK_SCRIPT = """
import os, signal, sys
import numpy as np
from ultrafine_vec import VerifiedStore
from ultrafine_vec._native import _VerifiedIndex as VerifiedIndex

case = sys.argv[1]
threads = 2 if case == "own_pool" else None
rng = np.random.default_rng(0)
rows = rng.standard_normal((9_000, 32)).astype(np.float32)  # above the 8,192-row fan-out
queries = rng.standard_normal((8, 32)).astype(np.float32)
groups = [{"g": i % 300} for i in range(len(rows))]


def build(threads):
    store = VerifiedStore.in_memory(dim=32, threads=threads)
    # Batches of fewer than 256 rows are prepared without a pool.
    for i in range(0, len(rows), 250):
        ids = list(range(i, min(i + 250, len(rows))))
        store.upsert(rows[i : i + 250], ids=ids, payloads=groups[i : i + 250])
    return store


def answers(store):
    filters = [{"op": "eq", "key": "g", "value": i % 2} for i in range(len(queries))]
    out = [store.search(queries[0]), store.search_batch(queries)]
    out.append(store.search_batch(queries, filters=filters))
    store.upsert(rows[:300], ids=list(range(300)), payloads=groups[:300])
    ids, scores, cert = VerifiedIndex.from_numpy(rows).search(queries[0])
    return repr((out, store.search(queries[1]), ids.tolist(), scores.tolist(), cert))


def n_threads():
    return len(os.listdir("/proc/self/task"))


store = build(threads)
want = answers(build(1)) if case != "before_pool" else None
if case != "before_pool":
    assert answers(store) == want
pid = os.fork()
if pid == 0:
    status = 1
    try:
        signal.alarm(30)  # kills a child that hangs in native code
        if case == "before_pool":
            before = n_threads()
            store.search(queries[0])
            assert n_threads() == before + 2, "the child did not start its own pool"
        else:
            assert answers(store) == want
            assert answers(build(2)) == want  # a pool that the child starts
        status = 0
    finally:
        os._exit(status)
sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize(
    "case",
    [
        "global_pool",
        "own_pool",
        pytest.param(
            "before_pool",
            marks=pytest.mark.skipif(sys.platform != "linux", reason="counts threads in /proc"),
        ),
    ],
)
def test_a_forked_child_never_waits_for_its_parents_pool(case: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c", _FORK_SCRIPT, case],
        env={**os.environ, "RAYON_NUM_THREADS": "2"},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
