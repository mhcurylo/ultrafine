"""Component tests for the native `VerifiedIndex`, `VerifiedStore` and `SearchCertificate`."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pytest

if TYPE_CHECKING:
    from ultrafine_vec._native import StoredRecord

from ultrafine_vec import (
    BLOCK_SIZE,
    S_REF,
    CorruptIndexError,
    ReadOnlyStoreError,
    HybridSearchResult,
    SearchCertificate,
    SearchResult,
    SparseSearchResult,
    StoreClosedError,
    StoreLockedError,
    StorePoisonedError,
    UltrafineError,
    UltrafineIndexError,
    UltrafineValueError,
    VerifiedIndex,
    VerifiedStore,
    fsync_enabled,
    set_fsync_enabled,
    store_from_texts,
)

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
    idx_mmap = VerifiedIndex.from_numpy(D, mmap_path=str(mmap_path))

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
        idx.save(str(save_dir))
        loaded = VerifiedIndex.load(str(save_dir), mmap=True)
        ids_l, _, _ = loaded.search(q, k=5)
        assert ids_l.tolist() == gt_ids.tolist()

    empty_D = np.zeros((0, 6), dtype=np.float32)
    empty_idx = VerifiedIndex.from_numpy(empty_D, mmap_path=str(tmp_path / "empty.bin"))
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
    with pytest.raises(TypeError):
        VerifiedIndex.from_numpy(D.astype(np.float64))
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
        VerifiedIndex.load(str(tmp_path / "missing_dir"), mmap=True)


def test_index_mmap_reload_and_gil_release_concurrency(tmp_path: Path) -> None:
    D, Q, _ = _load_scifact_mini()
    index = VerifiedIndex.from_numpy(D)
    index.save(str(tmp_path / "idx"))
    loaded = VerifiedIndex.load(str(tmp_path / "idx"), mmap=True)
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
    store = VerifiedStore.open_or_create(
        "scifact", str(store_dir), dim=None, metric="cosine", mmap=True
    )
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
    ids = [d["id"] if i < 19 else None for i, d in enumerate(meta["docs"][:20])]
    doc_ids = [d["doc_id"] for d in meta["docs"][:20]]
    out_ids = store.upsert(D[:20], payloads=payloads, ids=ids, doc_ids=doc_ids)
    assert len(out_ids) == 20
    assert out_ids[18] == "doc_18"
    assert len(store) == 20
    assert store.dim == 384

    assert store.update("doc_00", payload={"tenant": "updated", "score_rank": 999, "active": True})
    assert not store.update("missing_id", payload={"tenant": "x"})
    got_00 = store.get("doc_00")
    assert got_00 is not None and got_00["payload"]["tenant"] == "updated"
    assert len(store.get_many(["doc_00", "nope", "doc_01"])) == 2

    filt = json.dumps({"op": "eq", "key": "tenant", "value": "alpha"})
    hits, cert = store.search(Q[0], k=3, filter=filt, dedup_by_doc_id=True)
    assert len(hits) <= 3
    assert cert.total_docs > 0
    assert all(h["payload"]["tenant"] == "alpha" for h in hits)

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

    store.delete(["doc_01", "doc_02"])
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
        VerifiedStore.load(str(store_dir), mmap=True, durability="manual")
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
        reloaded.upsert(D[20:22], ids=["extra_0", "extra_1"])
        reloaded.flush()

        for metric in ("dot", "l2"):
            mstore = VerifiedStore(name=f"m_{metric}", metric=metric)
            vecs_f64 = np.ascontiguousarray(D[:4], dtype=np.float64) * 2.0
            mstore.upsert(vecs_f64, ids=["a", "b", "c", "d"])
            res, _ = mstore.search((Q[0].astype(np.float64) * 2.0).tolist(), k=2)
            assert len(res) == 2
            if metric == "l2":
                assert all(0.0 < h["score"] <= 1.0 for h in res)

        with pytest.raises(ValueError):
            reloaded.upsert(D[:2], payloads=[{}])
        with pytest.raises(ValueError):
            reloaded.upsert(D[:2], ids=["a"])
        with pytest.raises(ValueError):
            reloaded.upsert(D[:2], doc_ids=["a"])
        with pytest.raises(ValueError):
            reloaded.search(Q[0], filter="{bad")
        with pytest.raises(ValueError):
            VerifiedStore(metric="invalid_metric")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            VerifiedStore(fsync_policy="bad_policy")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            VerifiedStore(fsync_policy="batched", fsync_batch_size=0)
        with pytest.raises(ValueError):
            VerifiedStore(auto_compact_tombstone_ratio=0.0)
        with pytest.raises(ValueError):
            reloaded.upsert(D[:1], payloads=[{"bad": float("nan")}])
        reloaded.clear()
    assert len(reloaded) == 0

    cstore = VerifiedStore(dim=384, metric="cosine")
    cstore.upsert(D[:32], ids=[f"c_{i}" for i in range(32)])

    def rw_task(idx: int) -> int:
        if idx % 4 == 0:
            cstore.upsert(D[idx : idx + 1], ids=[f"c_{idx}"])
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

    with VerifiedStore.open_or_create(
        "py_meta", str(store_dir), dim=384, metric="cosine", mmap=True
    ) as store:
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
        ids = [d["id"] for d in meta["docs"][:15]]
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

        assert store.patch_payload("doc_00", {"meta": {"tier": "platinum"}, "tenant": "patched"})
        assert not store.patch_payload("missing_id", {"tenant": "none"})
        rec0 = store.get("doc_00")
        assert rec0 is not None
        payload = rec0["payload"]
        assert isinstance(payload, dict) and payload["meta"] == {"tier": "platinum"}
        assert payload["tenant"] == "patched"

        flt = json.dumps({"op": "eq", "key": "tenant", "value": "patched"})
        assert store.count() == 15
        assert store.count(flt) == 1
        hits, _ = store.search(Q[0], k=5, filter=flt)
        assert [h["id"] for h in hits] == ["doc_00"]

        st = store.stats()
        assert st["count"] == 15
        assert st["total_queries"] >= 1
        assert st["indexed_fields"]["tenant"] == "keyword"
        assert st["payload_disk_bytes"] > 0

        assert store.drop_payload_index("weight") is True
        assert store.drop_payload_index("weight") is False

        store.snapshot(str(snap_dir))
        with pytest.raises(ValueError):
            store.create_payload_index("tenant", "bad_kind")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            store.patch_payload("doc_00", [1, 2])  # type: ignore[arg-type]

    with VerifiedStore.load(str(snap_dir), mmap=True, durability="manual") as snap:
        assert snap.count() == 15
        assert snap.count(flt) == 1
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
        VerifiedIndex.load(str(tmp_path / "missing_dir"), mmap=True)
    assert not isinstance(missing.value, UltrafineError)


def test_verified_store_closed_state_and_exception(tmp_path: Path) -> None:
    store_dir = tmp_path / "closed_store"
    vec = np.ones((1, 8), dtype=np.float32)
    with VerifiedStore.open_or_create(
        "py_closed", str(store_dir), dim=8, metric="cosine"
    ) as store:
        store.upsert(vec, ids=["a"])
        assert store.closed is False
    assert store.closed is True
    store.close()  # idempotent
    assert len(store) == 1

    with pytest.raises(StoreClosedError, match="closed") as closed:
        store.upsert(vec, ids=["b"])
    assert isinstance(closed.value, ValueError)
    assert isinstance(closed.value, UltrafineError)
    assert issubclass(StoreClosedError, (UltrafineError, ValueError))
    with pytest.raises(StoreClosedError):
        store.checkpoint()

    with VerifiedStore.load(str(store_dir), mmap=False) as reloaded:
        assert len(reloaded) == 1


def test_verified_store_manifest_metadata_roundtrip(tmp_path: Path) -> None:
    store_dir = tmp_path / "meta_store"
    vec = np.ones((1, 8), dtype=np.float32)
    with VerifiedStore.open_or_create(
        "py_meta_kv", str(store_dir), dim=8, metric="cosine"
    ) as store:
        assert store.metadata == {}
        store.set_metadata({"embedder": "bge", "version": "3"})
        store.upsert(vec, ids=["a"])
        assert store.metadata == {"embedder": "bge", "version": "3"}
        with pytest.raises(UltrafineValueError):
            store.set_metadata({"": "x"})
        with pytest.raises(TypeError):
            store.set_metadata({"k": 1})  # type: ignore[dict-item]
    with pytest.raises(StoreClosedError):
        store.set_metadata({"a": "b"})

    with VerifiedStore.load(str(store_dir), mmap=False) as reloaded:
        assert len(reloaded) == 1
        assert reloaded.metadata == {"embedder": "bge", "version": "3"}
        reloaded.set_metadata({})
    with VerifiedStore.load(str(store_dir), mmap=False) as again:
        assert again.metadata == {}
        assert len(again) == 1


def test_verified_store_cluster_by_groups_records(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    vecs = rng.standard_normal((60, 8)).astype(np.float32)
    tenants = ["c", "a", "b"]
    payloads = [{"tenant": tenants[i % 3], "i": i} for i in range(60)]
    ids = [f"r{i:03d}" for i in range(60)]
    store_dir = tmp_path / "cluster_store"
    filt = json.dumps({"op": "eq", "key": "tenant", "value": "a"})
    with VerifiedStore.open_or_create(
        "py_cluster", str(store_dir), dim=8, metric="cosine"
    ) as store:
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
    with VerifiedStore.load(str(store_dir), mmap=False) as reloaded:
        assert reloaded.cluster_key == "tenant"
        reloaded.cluster_by(None)
        assert reloaded.cluster_key is None


def test_verified_store_open_readonly(tmp_path: Path) -> None:
    store_dir = tmp_path / "ro_store"
    vec = np.ones((1, 8), dtype=np.float32)
    with VerifiedStore.open_or_create(
        "py_ro", str(store_dir), dim=8, metric="cosine"
    ) as store:
        store.upsert(vec, ids=["a"])
        assert store.read_only is False

    ro = VerifiedStore.open_readonly(str(store_dir))
    assert ro.read_only is True
    assert len(ro) == 1
    with pytest.raises(ReadOnlyStoreError, match="read-only") as err:
        ro.upsert(vec, ids=["b"])
    assert isinstance(err.value, PermissionError)
    assert isinstance(err.value, UltrafineError)
    with pytest.raises(StoreLockedError):
        VerifiedStore.load(str(store_dir), mmap=False)
    ro.close()
    with pytest.raises(StoreClosedError):
        ro.upsert(vec, ids=["b"])

    with VerifiedStore.open_readonly(str(store_dir), mmap=False) as ro2:
        assert len(ro2) == 1
    with VerifiedStore.load(str(store_dir), mmap=False) as w:
        w.upsert(vec, ids=["c"])
        with pytest.raises(StoreLockedError):
            VerifiedStore.open_readonly(str(store_dir))


def test_store_repr_reflects_state(tmp_path: Path) -> None:
    mem = VerifiedStore(name="café", dim=8)
    assert repr(mem) == (
        "VerifiedStore('café', path=None, count=0, dim=8, metric='cosine', mmap=False)"
    )

    store_dir = tmp_path / "repr_store"
    vecs = np.random.default_rng(3).standard_normal((5, 8)).astype(np.float32)
    with VerifiedStore.open_or_create("kb", str(store_dir), dim=8) as store:
        store.upsert(vecs)
        assert repr(store) == (
            f"VerifiedStore('kb', path={str(store_dir)!r}, count=5, dim=8, "
            "metric='cosine', mmap=False)"
        )
        store.checkpoint()  # so the reader below mmaps the generation instead of replaying a WAL
    assert repr(store).endswith(", closed=True)")

    with VerifiedStore.open_readonly(str(store_dir), mmap=True) as reader:
        text = repr(reader)
        assert "count=5" in text and "mmap=True" in text
        assert text.endswith(", read_only=True)")
    assert repr(reader).endswith(", read_only=True, closed=True)")


def test_store_verify_reports_and_strict_reads_raise(tmp_path: Path) -> None:
    with pytest.raises(UltrafineValueError):
        VerifiedStore(dim=8).verify()

    store_dir = tmp_path / "verify_store"
    vecs = np.random.default_rng(4).standard_normal((4, 8)).astype(np.float32)
    with VerifiedStore.open_or_create("kb", str(store_dir), dim=8) as store:
        store.upsert(vecs, ids=["a", "b", "c", "d"], payloads=[{"i": i} for i in range(4)])
        store.checkpoint()
        report = store.verify()
        assert report["ok"] and report["payload_frames_checked"] == 4
        with pytest.raises(StoreLockedError):
            VerifiedStore.verify_dir(str(store_dir))

    report = VerifiedStore.verify_dir(str(store_dir))
    assert report["ok"] and report["gen_id"] is not None and report["wal_frames"] == 0
    assert {c["status"] for c in report["checks"]} == {"ok"}

    payloads = store_dir / f"gen_{report['gen_id']:06d}" / "payloads.bin"
    raw = bytearray(payloads.read_bytes())
    raw[-6] ^= 0x5A
    payloads.write_bytes(bytes(raw))

    bad = VerifiedStore.verify_dir(str(store_dir))
    assert not bad["ok"]
    [pcheck] = [c for c in bad["checks"] if c["file"].endswith("payloads.bin")]
    assert pcheck["status"] == "corrupt" and "1 of 4 frames corrupt" in pcheck["detail"]

    with VerifiedStore.load(str(store_dir), mmap=False) as reopened:
        with pytest.raises(CorruptIndexError):
            reopened.list()
        with pytest.raises(CorruptIndexError):
            reopened.get_many(["a", "b", "c", "d"])


def test_store_scrub_resumes_and_locates_bit_rot(tmp_path: Path) -> None:
    with pytest.raises(UltrafineValueError):
        VerifiedStore(dim=8).scrub()

    store_dir = tmp_path / "scrub_store"
    vecs = np.random.default_rng(5).standard_normal((1200, 64)).astype(np.float32)
    with VerifiedStore.open_or_create("kb", str(store_dir), dim=64) as store:
        store.upsert(vecs)
        store.checkpoint()
        gen_id = store.verify()["gen_id"]
    assert gen_id is not None
    exact = store_dir / f"gen_{gen_id:06d}" / "exact_i16.bin"
    raw = bytearray(exact.read_bytes())
    raw[2 * 65536 + 7] ^= 1
    exact.write_bytes(bytes(raw))

    report = VerifiedStore.verify_dir(str(store_dir))
    assert not report["ok"] and report["blocks_checked"] > 3
    [blocks] = [c for c in report["checks"] if c["file"].endswith("exact_i16.bin#blocks")]
    assert blocks["status"] == "corrupt"

    with VerifiedStore.open_readonly(str(store_dir)) as reader:
        cursor = None
        issues = []
        steps = 0
        while True:
            progress = reader.scrub(cursor, max_bytes=65536)
            assert progress["has_checksums"] and not progress["restarted"]
            issues += progress["issues"]
            steps += 1
            cursor = progress["next"]
            if cursor is None:
                break
        assert steps > 3
        assert [(i["file"].split("/")[-1], i["block"]) for i in issues] == [("exact_i16.bin", 2)]
        stale = reader.scrub((gen_id + 7, 0, 0, 0))
        assert stale["restarted"] and stale["next"] is None


def test_store_list_page_export_import_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    vecs = (rng.standard_normal((250, 24)) * rng.uniform(0.1, 5, (250, 1))).astype(np.float32)
    ids = [f"r{i}" for i in range(250)]
    payloads = [{"i": i, "even": i % 2 == 0} for i in range(250)]
    with VerifiedStore.open_or_create("kb", str(tmp_path / "src"), dim=24, metric="dot") as src:
        src.upsert(vecs, payloads=payloads, ids=ids, doc_ids=[f"d{i // 3}" for i in range(250)])
        src.delete(ids[::9])

        flt = json.dumps({"op": "eq", "key": "even", "value": True})
        assert [r["id"] for r in _walk(src, flt, 17)[0]] == [r["id"] for r in src.list(flt)]
        records, codes, norms = _walk(src, None, 64)
        assert records == src.list()
        assert codes.dtype == np.int16 and codes.shape == (len(records), 24)
        assert norms.dtype == np.uint64
        recon = codes / 32767.0 * (norms / 2.0**20)[:, None]
        orig = vecs[[int(r["id"][1:]) for r in records]]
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
        assert dst.state_hash(0) == src.state_hash(0)

    empty = VerifiedStore(dim=4)
    page = empty.list_page(with_vectors=True)
    assert page["records"] == [] and page["next"] is None
    assert page["codes"] is not None and page["codes"].shape == (0, 4)
    ok_codes = np.zeros((2, 4), dtype=np.int16)
    ok_norms = np.zeros(2, dtype=np.uint64)
    for kwargs in (
        {"codes": ok_codes, "norms_q20": np.zeros(1, dtype=np.uint64), "ids": ["a", "b"]},
        {"codes": ok_codes, "norms_q20": ok_norms, "ids": ["a"]},
        {"codes": ok_codes, "norms_q20": ok_norms, "ids": ["a", "b"], "doc_ids": [None]},
        {"codes": ok_codes, "norms_q20": ok_norms, "ids": ["a", "b"], "payloads": [{}]},
        {"codes": ok_codes, "norms_q20": np.full(2, 1 << 40, dtype=np.uint64), "ids": ["a", "b"]},
    ):
        with pytest.raises(UltrafineValueError):
            empty.upsert_exact(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(UltrafineValueError):
        empty.upsert_exact(ok_codes, np.zeros(4, dtype=np.uint64)[::2], ["a", "b"])
    with pytest.raises(UltrafineValueError):
        empty.list_page(limit=0)
    assert empty.upsert_exact(ok_codes, ok_norms, ["a", "b"], payloads=[None, {"x": 1}]) == ["a", "b"]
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
        page = store.list_page(flt, limit=limit, cursor=cursor, with_vectors=True)
        assert len(page["records"]) <= limit
        records += page["records"]
        assert page["codes"] is not None and page["norms_q20"] is not None
        codes.append(page["codes"])
        norms.append(page["norms_q20"])
        cursor = page["next"]
        if cursor is None:
            return records, np.concatenate(codes), np.concatenate(norms)


def test_store_ttl_hides_expired_and_purges(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    vecs = rng.standard_normal((10, 8)).astype(np.float32)
    ids = [f"r{i}" for i in range(10)]
    payloads: list[dict[str, object]] = [
        {"i": i, "expires_at_ms": 100 * i} if i % 2 else {"i": i} for i in range(10)
    ]
    with VerifiedStore.open_or_create("ttl", str(tmp_path / "s"), dim=8) as store:
        store.set_clock(250)
        assert store.now_ms() == 250
        store.upsert(vecs, payloads=payloads, ids=ids)
        visible = ["r0", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9"]
        assert [r["id"] for r in store.list()] == visible
        assert store.get("r1") is None and store.count() == len(store) == 9
        hits, _ = store.search(vecs[1], k=10)
        assert sorted(h["id"] for h in hits) == sorted(visible)
        st = store.stats()
        assert st["ttl_records"] == 5 and st["expired_unpurged"] == 1
        assert not store.patch_payload("r1", {"i": -1})

        store.set_clock(500)
        assert store.count() == 7 and store.stats()["expired_unpurged"] == 3
        assert store.purge_expired() == 3
        assert store.stats()["tombstones"] == 3 and store.count() == 7
        with pytest.raises(UltrafineValueError, match="expires_at_ms"):
            store.upsert(vecs[:1], payloads=[{"expires_at_ms": "soon"}], ids=["bad"])
        store.set_clock()
        assert store.now_ms() > 1_600_000_000_000
        assert store.count() == 5


def test_store_point_in_time_and_backup(tmp_path: Path) -> None:
    src = tmp_path / "src"
    vecs = np.eye(8, dtype=np.float32)
    with VerifiedStore.open_or_create("pit", str(src), dim=8) as store:
        store.upsert(vecs[:3], ids=["a", "b", "c"])
        store.checkpoint()
        base = store.stats()["last_seq"]
        store.delete(["a"])
        store.upsert(vecs[3:4], ids=["d"])
        bak_seq = store.backup(str(tmp_path / "bak"))
        assert bak_seq == base + 2
        store.upsert(vecs[4:5], ids=["e"])
    ids_at = {}
    for n in range(base, base + 4):
        with VerifiedStore.open_readonly(str(src), at_seq=n) as ro:
            ids_at[n] = sorted(r["id"] for r in ro.list())
    assert ids_at == {
        base: ["a", "b", "c"],
        base + 1: ["b", "c"],
        base + 2: ["b", "c", "d"],
        base + 3: ["b", "c", "d", "e"],
    }
    with pytest.raises(UltrafineValueError, match="not reachable"):
        VerifiedStore.open_readonly(str(src), at_seq=base + 4)
    with VerifiedStore.open_readonly(str(tmp_path / "bak")) as bak:
        assert sorted(r["id"] for r in bak.list()) == ["b", "c", "d"]
    with pytest.raises(UltrafineValueError, match="snapshot"):
        VerifiedStore(dim=8).backup(str(tmp_path / "mem"))


def test_in_memory_constructor() -> None:
    store = VerifiedStore.in_memory(dim=4, metric="dot")
    assert store.dim == 4 and not store.read_only
    assert repr(store).startswith("VerifiedStore('memory', path=None")
    store.upsert(np.eye(4, dtype=np.float32), ids=list("abcd"))
    assert len(store) == 4
    with pytest.raises(UltrafineValueError):
        VerifiedStore.in_memory(metric="nope")  # type: ignore[arg-type]
    named = VerifiedStore.in_memory("n", 3, "l2")
    assert (named.info()["name"], named.dim, named.metric) == ("n", 3, "l2")


def test_constructor_durability_and_reopen_checks(tmp_path: Path) -> None:
    d = str(tmp_path / "s")
    eye = np.eye(4, dtype=np.float32)
    with VerifiedStore("s", 4, "dot", persist_dir=d) as created:
        created.upsert(eye[:1], ids=["a"])
    with pytest.raises(FileExistsError):
        VerifiedStore("s", 4, persist_dir=d)
    with pytest.raises(FileNotFoundError):
        VerifiedStore.load(str(tmp_path / "missing"))
    with pytest.raises(UltrafineValueError):
        VerifiedStore.load(d, durability="fsync")  # type: ignore[arg-type]

    with VerifiedStore.load(d) as logged:
        logged.upsert(eye[1:2], ids=["logged"])
    with VerifiedStore.load(d, durability="manual") as manual:
        assert manual.get("logged") is not None
        manual.upsert(eye[2:3], ids=["lost"])
    with VerifiedStore.open_or_create("other", d) as reopened:
        assert reopened.get("lost") is None and len(reopened) == 2
        assert (reopened.info()["name"], reopened.metric) == ("s", "dot")

    with pytest.raises(UltrafineValueError):
        VerifiedStore.open_or_create("s", d, metric="cosine")
    with pytest.raises(UltrafineValueError):
        VerifiedStore.open_or_create("s", d, dim=5)



def test_filters_accept_mappings_and_json_strings() -> None:
    from types import MappingProxyType

    store = VerifiedStore.in_memory(dim=4, metric="dot")
    store.upsert(
        np.eye(4, dtype=np.float32),
        ids=list("abcd"),
        payloads=[
            {"t": "x", "r": 0},
            {"t": "x", "r": 5},
            MappingProxyType({"t": "y", "r": 1}),
            {"t": "y", "r": 9, "tags": ["p", "q"]},
        ],
    )
    assert store.get("c") == {"id": "c", "doc_id": None, "payload": {"t": "y", "r": 1}}
    as_dict = {
        "op": "and",
        "filters": [
            {"op": "eq", "key": "t", "value": "x"},
            {"op": "not", "filter": {"op": "lt", "key": "r", "value": 1}},
        ],
    }
    assert store.count(as_dict) == store.count(json.dumps(as_dict)) == 1
    assert store.count(MappingProxyType({"op": "any", "key": "tags", "values": ["q"]})) == 1
    assert [r["id"] for r in store.list(filter={"op": "eq", "key": "t", "value": "y"})] == ["c", "d"]
    q = np.ones(4, dtype=np.float32)
    per_query = [
        {"op": "eq", "key": "t", "value": "x"},
        None,
        '{"op": "eq", "key": "r", "value": 9}',
    ]
    batch = store.search_batch(np.stack([q, q, q]), k=4, filters=per_query)
    assert [[h["id"] for h in hits] for hits, _ in batch] == [["a", "b"], list("abcd"), ["d"]]

    with pytest.raises(UltrafineValueError):
        store.count({"op": "between", "key": "r"})
    with pytest.raises(UltrafineValueError):
        store.count("{bad")
    with pytest.raises(TypeError, match="filter must be a dict"):
        store.count(42)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="needs a filter"):
        store.delete_by_filter(None)  # type: ignore[arg-type]
    assert store.delete_by_filter({"op": "eq", "key": "t", "value": "x"}) == 2
    assert len(store) == 2


def test_search_results_are_named_tuples_and_batch_options_match_search() -> None:
    s = VerifiedStore.in_memory(dim=2, metric="cosine")
    vecs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.8, 0.2]], dtype=np.float32)
    s.upsert(vecs, ids=list("abcd"), doc_ids=["x", "x", "y", "z"])
    q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    res = s.search(q[0], 2)
    assert isinstance(res, SearchResult) and res == (res.hits, res.certificate)
    assert res.certificate.postings_scored is None
    assert isinstance(s.search_mmr(q[0], 2, fetch_k=3), SearchResult)

    def same(**kw: Any) -> None:
        batch = s.search_batch(q, 3, **kw)
        assert all(isinstance(r, SearchResult) for r in batch)
        assert [r.hits for r in batch] == [s.search(row, 3, **kw).hits for row in q], kw

    same(allowed_ids=["b", "c"])
    same(allowed_doc_ids=["x", "z"])
    same(dedup_by_doc_id=True)
    same(score_threshold=0.95, threshold_on_raw=True)
    assert [h["id"] for h in s.search_batch(q, 3, dedup_by_doc_id=True)[0].hits] == ["a", "d", "c"]
    with pytest.raises(TypeError):
        s.search(q[0], 2, None)  # type: ignore[call-arg]

def test_cli_inspect(tmp_path: Path) -> None:
    import io
    import subprocess
    import sys

    from ultrafine_vec.__main__ import main

    d = tmp_path / "s"
    with VerifiedStore.open_or_create("cli", str(d), dim=8) as store:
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
    with VerifiedStore.load(str(d)):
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
        st = VerifiedStore.open_or_create(name, str(tmp_path / name), metric="dot")
        st.upsert(vecs[order], payloads=[payloads[i] for i in order], ids=[f"r{i}" for i in order])
        return st

    with build("a", [0, 1, 2]) as a, build("b", [2, 0, 1]) as b:
        h = a.state_hash(0)
        assert isinstance(h, bytes) and len(h) == 32
        assert b.state_hash(0) == h
        assert a.state_hash(50) != h  # r2 expired
        b.delete(["r2"])
        assert b.state_hash(0) == a.state_hash(50)
        assert len(a.state_hash()) == 32


def test_fsync_switch_round_trips_a_persistent_store(tmp_path: Path) -> None:
    assert fsync_enabled()
    set_fsync_enabled(False)
    try:
        assert not fsync_enabled()
        s = VerifiedStore.open_or_create("f", str(tmp_path), dim=3)
        s.upsert(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 1.0]], dtype=np.float32), ids=["a", "b"])
        s.checkpoint()
        s.upsert(np.array([[2.0, 2.0, 0.0]], dtype=np.float32), ids=["c"])
        want = s.state_hash(0)
        s.close()
        r = VerifiedStore.open_or_create("f", str(tmp_path), dim=3)
        assert r.state_hash(0) == want and r.count() == 3
        r.close()
    finally:
        set_fsync_enabled(True)
    assert fsync_enabled()


def test_search_hybrid_ranks_by_the_weighted_sum() -> None:
    s = VerifiedStore(name="h", dim=2, metric="cosine")
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    s.upsert(vecs, ids=["a", "b", "c"], doc_ids=["x", "y", "x"], sparse=[([1], [1]), ([1], [9]), None])
    q = np.array([1.0, 0.0], dtype=np.float32)
    res = s.search_hybrid(q, ([1], [1.0]))
    assert isinstance(res, HybridSearchResult)
    hits, cert = res
    # a: 1 + 1, b: 0 + 9, c: -1 + 0.
    assert [(h["id"], h["dense_score"], h["sparse_score"], h["score"]) for h in hits] == [
        ("b", 0.0, 9, 9.0),
        ("a", 1.0, 1, 2.0),
        ("c", -1.0, 0, -1.0),
    ]
    assert cert.postings_scored == 2 and cert.k == 3 and res.certificate is cert
    assert "postings_scored=2" in repr(cert) and "postings_scored" not in repr(s.search(q, 1).certificate)
    assert [h["id"] for h in s.search_hybrid(q, ([1], [1.0]), w_sparse=0, k=1)[0]] == ["a"]
    assert [h["id"] for h in s.search_hybrid(q, ([1], [1.0]), allowed_doc_ids=["x"], threads=1)[0]] == ["a", "c"]
    with pytest.raises(UltrafineValueError):
        s.search_hybrid(q, ([1], [-1.0]))
    d = VerifiedStore(name="d", dim=2, metric="dot")
    with pytest.raises(UltrafineValueError):
        d.search_hybrid(q, ([1], [1.0]))


def test_sparse_upsert_search_scale_and_export_round_trip(tmp_path: Path) -> None:
    s = VerifiedStore.open_or_create("sp", str(tmp_path), dim=3, sparse_scale=100)
    assert s.sparse_scale == 100
    vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    s.upsert(
        vecs,
        ids=["a", "b", "c"],
        payloads=[{"g": 1}, {"g": 2}, {"g": 1}],
        sparse=[([5, 1], [0.5, 0.125]), None, ([1], [2.0])],
    )
    # 0.125 * 100 = 12.5 -> 12 (half to even); 0.5 * 100 = 50.
    assert s.get_sparse("a") == ([1, 5], [12, 50])
    assert s.get_sparse("b") is None and s.get_sparse("zz") is None
    sparse_res = s.search_sparse(([1, 5], [1.0, 0.01]))
    assert isinstance(sparse_res, SparseSearchResult)
    hits, stats = sparse_res
    # c: 200*100 = 20000; a: 12*100 + 50*1 = 1250; b has no sparse part.
    assert [(h["id"], h["score"]) for h in hits] == [("c", 20000), ("a", 1250)]
    assert stats["postings_scored"] == 3 and stats["ties_beyond_k"] == 0
    f = json.dumps({"op": "eq", "key": "g", "value": 1})
    assert [h["id"] for h in s.search_sparse(([5], [1.0]), filter=f)[0]] == ["a"]
    assert [h["id"] for h in s.search_sparse(([1], [1.0]), allowed_ids=["a"])[0]] == ["a"]
    assert s.search_sparse(([1], [1.0]), allowed_doc_ids=["none"])[0] == []
    with pytest.raises(UltrafineValueError):
        s.upsert(vecs[:1], sparse=[([1], [-1.0])])
    with pytest.raises(UltrafineValueError):
        s.upsert(vecs[:1], sparse=[])
    page = s.list_page(with_vectors=True)
    want = s.state_hash(0)
    s.close()

    # Scale persists; a conflicting one is refused.
    with pytest.raises(UltrafineValueError):
        VerifiedStore.open_or_create("sp", str(tmp_path), dim=3, sparse_scale=7)
    r = VerifiedStore.open_or_create("sp", str(tmp_path), dim=3)
    assert r.sparse_scale == 100 and r.state_hash(0) == want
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
    assert t.state_hash(0) == want
    # Without a scale, weights must be integers in 0..=65535.
    t.upsert(vecs[:1], ids=["x"], sparse=[([3], [7])])
    assert t.get_sparse("x") == ([3], [7])
    for bad in ([0.5], [70000], [-1]):
        with pytest.raises(UltrafineValueError):
            t.upsert(vecs[:1], sparse=[([3], bad)])


def test_with_ties_policies_and_ties_beyond_k() -> None:
    s = VerifiedStore.in_memory(dim=3)
    top = [1.0, 0.0, 0.0]
    tied = [0.6, 0.8, 0.0]
    ids = ["top", "t4", "t1", "t3", "t2", "low"]
    s.upsert(
        np.array([top, tied, tied, tied, tied, [0.0, 0.0, 1.0]], dtype=np.float32),
        ids=ids,
        payloads=[{"d": i} for i in ["a", "b", "b", "c", "d", "e"]],
    )
    q = np.array(top, dtype=np.float32)

    def got(**kw: Any) -> tuple[list[str], int]:
        hits, cert = s.search(q, **kw)
        return [h["id"] for h in hits], cert.ties_beyond_k

    assert got(k=2) == (["top", "t1"], 3)
    assert got(k=2, with_ties=True) == (["top", "t1", "t2", "t3", "t4"], 0)
    assert got(k=2, with_ties=True, max_results=4) == (["top", "t1", "t2", "t3"], 1)
    assert got(k=5) == (["top", "t1", "t2", "t3", "t4"], 0)
    assert got(k=1, with_ties=True) == (["top"], 0)
    assert "ties_beyond_k=3" in repr(s.search(q, k=2)[1])
    rows = s.search_batch(np.array([top, top], dtype=np.float32), k=2, with_ties=True)
    assert [[h["id"] for h in hits] for hits, _ in rows] == [["top", "t1", "t2", "t3", "t4"]] * 2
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
        ids=["c", "a", "d", "b"],
        sparse=[([1], [2]), ([1], [1]), ([1], [1]), ([1], [1])],
    )
    hits, stats = sp.search_sparse(([1], [1.0]), k=2)
    assert [h["id"] for h in hits] == ["c", "a"] and stats["ties_beyond_k"] == 2
    hits, stats = sp.search_sparse(([1], [1.0]), k=2, with_ties=True, max_results=3)
    assert [h["id"] for h in hits] == ["c", "a", "b"] and stats["ties_beyond_k"] == 1


def test_rrf_fuse_exact_ties_weights_and_hybrid_lists() -> None:
    from ultrafine_vec import rrf_fuse

    f = rrf_fuse([["a", "x", "b"], ["b", "y", "a"]])
    assert [h["id"] for h in f] == ["a", "b", "x", "y"]
    assert (f[0]["num"], f[0]["den"]) == (f[1]["num"], f[1]["den"]) == (124, 3843)
    assert f[0]["ranks"] == [1, 3] and f[2]["ranks"] == [2, None]
    assert f[0]["score"] == pytest.approx(124 / 3843)
    assert [h["id"] for h in rrf_fuse([["b", "y", "a"], ["a", "x", "b"]])] == ["a", "b", "x", "y"]
    w = rrf_fuse([["a"], ["b"]], k=1, weights=[1, 3], limit=1)
    assert [(h["id"], h["num"], h["den"]) for h in w] == [("b", 3, 2)]
    bad_calls: list[Callable[[], object]] = [
        lambda: rrf_fuse([["a", "a"]]),
        lambda: rrf_fuse([["a"]], k=0),
        lambda: rrf_fuse([["a"]], weights=[1, 2]),
    ]
    for bad in bad_calls:
        with pytest.raises(UltrafineValueError):
            bad()


def test_group_commit_batched_ms_poison_type_and_exit_hook(tmp_path: Path) -> None:
    from ultrafine_vec import _native

    d = str(tmp_path / "gc")
    store = VerifiedStore.open_or_create("gc", d, dim=8, fsync_policy="group_commit")
    vecs = np.eye(8, dtype=np.float32)

    def put(i: int) -> list[str]:
        return store.upsert(vecs[i : i + 1], ids=[f"t{i}"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sorted(sum(pool.map(put, range(8)), [])) == [f"t{i}" for i in range(8)]
    store.close()
    with VerifiedStore.load(d, mmap=False) as re:
        assert len(re) == 8

    b = VerifiedStore.open_or_create(
        "b", str(tmp_path / "b"), dim=8, fsync_policy="batched", fsync_batch_size=4, fsync_batch_ms=50
    )
    b.upsert(vecs[:2], ids=["x", "y"])
    assert issubclass(StorePoisonedError, (UltrafineError, OSError))
    with pytest.raises(UltrafineValueError, match="group_commit"):
        VerifiedStore(fsync_policy="sometimes")  # type: ignore[arg-type]

    # The atexit hook closes (and syncs) every store this process still has open.
    assert not b.closed
    _native._close_open_stores()
    assert b.closed



def test_float64_inputs_are_not_narrowed_to_float32() -> None:
    """`search_batch` and `update` keep float64 input, as `search` and `upsert` do."""
    rng = np.random.default_rng(7)
    docs = rng.standard_normal((300, 384))
    queries = rng.standard_normal((64, 384))
    ids = [f"d{i}" for i in range(300)]

    store = VerifiedStore.in_memory(dim=384, metric="cosine")
    store.upsert(docs, ids=ids)

    def key(hits: list[Any]) -> list[tuple[str, float]]:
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
        ids=[f"t{i}" for i in range(5)],
        batch_size=2,
    )
    assert calls == [2, 2, 1]
    assert len(store) == 5 and store.metric == "cosine"
    rec = store.get("t1")
    assert rec is not None and rec["payload"] == {"n": 1, "text": "banana bread"}
    hits, cert = store.search(embed(["apple"])[0], k=2)
    assert {h["id"] for h in hits} == {"t0", "t3"} and cert.total_docs == 5

    l2 = VerifiedStore(name="l2", metric="l2")
    assert store_from_texts(texts[:2], _letter_counts, store=l2, text_key="body") is l2
    assert l2.metric == "l2" and sorted(str(r["payload"]["body"]) for r in l2.list()) == texts[:2]

    calls.clear()
    assert len(store_from_texts([], embed)) == 0 and calls == []

    bad: list[tuple[Callable[[], object], str]] = [
        (lambda: store_from_texts(texts, embed, batch_size=0), "batch_size"),
        (lambda: store_from_texts(texts, embed, metadatas=[{}]), "metadatas length"),
        (lambda: store_from_texts(texts, embed, ids=["a"]), "ids length"),
        (lambda: store_from_texts(texts[:1], embed, metadatas=[{"text": "x"}]), "text key"),
        (lambda: store_from_texts(texts, lambda c: _letter_counts(c)[:1]), "embed returned"),
        (lambda: store_from_texts(texts, lambda c: _letter_counts(c)[0]), "embed returned"),
    ]
    for call, msg in bad:
        with pytest.raises(ValueError, match=msg):
            call()
