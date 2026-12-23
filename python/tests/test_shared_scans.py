"""Concurrent `VerifiedStore.search` calls that share scans answer as lone searches do."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any

import numpy as np
import pytest
from ultrafine_vec import UltrafineValueError, VerifiedStore

N, DIM = 40_000, 128
CALLERS = 8


def _rows(n: int) -> np.ndarray[Any, np.dtype[np.float32]]:
    rows = np.random.default_rng(0).standard_normal((n, DIM)).astype(np.float32)
    rows[n // 2 : n // 2 + 50] = rows[0]  # a tie class for `with_ties`
    return rows


ROWS = _rows(N)
QUERIES = [ROWS[0], *np.random.default_rng(1).standard_normal((31, DIM)).astype(np.float32)]


def _fill(store: VerifiedStore, n: int) -> VerifiedStore:
    for s in range(0, n, 10_000):
        ids = list(range(s, min(s + 10_000, n)))
        docs = [str(i // 3) for i in ids]
        store.upsert(ROWS[s : s + len(ids)], ids=ids, doc_ids=docs, payloads=[{"g": i % 4} for i in ids])
    return store


@pytest.fixture(scope="module")
def filled() -> Iterator[VerifiedStore]:
    store = _fill(VerifiedStore.in_memory(dim=DIM, threads=2), N)
    yield store
    store.close()


def _bits(res: Any) -> str:
    """Hits with score bits, and every certificate field."""
    hits = [(h["id"], h["doc_id"], h["score"].hex(), h["raw_score"].hex(), h["payload"]) for h in res.hits]
    cert = res.certificate
    fields = {n: getattr(cert, n) for n in dir(cert) if not n.startswith("_") and not callable(getattr(cert, n))}
    return repr((hits, cert, fields))


def _together(calls: list[Callable[[], Any]], rounds: int = 1) -> list[list[Any]]:
    """Each call on its own thread, `rounds` times over; exceptions are returned as results."""
    out: list[list[Any]] = [[] for _ in calls]
    go = threading.Barrier(len(calls))

    def work(i: int) -> None:
        go.wait()
        for _ in range(rounds):
            try:
                out[i].append(calls[i]())
            except UltrafineValueError as e:
                out[i].append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(calls))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def _shares(store: VerifiedStore, calls: list[Callable[[], Any]]) -> list[list[Any]]:
    """[`_together`] until two of the calls shared a scan."""
    scans, queries = store._shared_scans()
    out: list[list[Any]] = [[] for _ in calls]
    end = time.monotonic() + 30
    while time.monotonic() < end:
        for mine, got in zip(out, _together(calls, rounds=5), strict=True):
            mine.extend(got)
        s, q = store._shared_scans()
        if q - queries > s - scans:
            return out
    raise AssertionError("no two searches shared a scan")


OPTIONS: list[dict[str, Any]] = [
    {},
    {"k": 3},
    {"k": 3, "with_payload": False},
    {"k": 5, "with_ties": True},
    {"k": 5, "with_ties": True, "max_results": 20},
    {"score_threshold": 0.2},
    {"score_threshold": 0.2, "threshold_on_raw": True},
    {"dedup_by_doc_id": True},
]


def test_shared_answers_have_the_bits_of_a_lone_search(filled: VerifiedStore) -> None:
    for opts in OPTIONS:
        want = [_bits(filled.search(q, threads=1, **opts)) for q in QUERIES[:CALLERS]]
        got = _shares(filled, [partial(filled.search, q, **opts) for q in QUERIES[:CALLERS]])
        for w, results in zip(want, got, strict=True):
            assert {_bits(r) for r in results} == {w}


def test_searches_with_different_options_keep_their_own_answers(filled: VerifiedStore) -> None:
    calls = [(q, o) for o in OPTIONS for q in QUERIES[:2]]
    want = [_bits(filled.search(q, threads=1, **o)) for q, o in calls]
    got = _shares(filled, [partial(filled.search, q, **o) for q, o in calls])
    for w, results in zip(want, got, strict=True):
        assert {_bits(r) for r in results} == {w}


def test_a_bad_query_or_option_fails_alone(filled: VerifiedStore) -> None:
    nan, huge = QUERIES[1].copy(), np.full(DIM, 1e300)
    nan[3] = np.nan
    good = _bits(filled.search(QUERIES[0], threads=1))
    bad: list[Callable[[], Any]] = [
        lambda: filled.search(nan),
        lambda: filled.search(huge),
        lambda: filled.search(QUERIES[0][:5]),
        lambda: filled.search(QUERIES[0], k=5, with_ties=True, max_results=5),
        lambda: filled.search(QUERIES[0], score_threshold=float("nan")),
    ]
    messages = []
    for call in bad:
        with pytest.raises(UltrafineValueError) as e:
            call()
        messages.append(str(e.value))
    got = _shares(filled, bad + [lambda: filled.search(QUERIES[0])] * 6)
    for message, results in zip(messages, got[: len(bad)], strict=True):
        assert {str(r) for r in results} == {message}
        assert all(isinstance(r, UltrafineValueError) for r in results)
    for results in got[len(bad) :]:
        assert {_bits(r) for r in results} == {good}


def test_filtered_searches_beside_shared_scans_answer_the_same(filled: VerifiedStore) -> None:
    options: list[dict[str, Any]] = [
        {"filter": {"op": "eq", "key": "g", "value": 1}},
        {"allowed_ids": list(range(0, N, 2))},
        {"allowed_doc_ids": [str(i) for i in range(500)]},
    ]
    want = [_bits(filled.search(QUERIES[0], threads=1, **o)) for o in options]
    calls: list[Callable[[], Any]] = [partial(filled.search, QUERIES[0], **o) for o in options]
    got = _shares(filled, calls + [partial(filled.search, q) for q in QUERIES[:4]])
    for w, results in zip(want, got, strict=False):
        assert {_bits(r) for r in results} == {w}


def test_threads_views_and_small_stores_never_share(filled: VerifiedStore) -> None:
    small = _fill(VerifiedStore.in_memory(dim=DIM), 8_191)
    inline = _fill(VerifiedStore.in_memory(dim=DIM, threads=1), 8_192)
    before = filled._shared_scans()
    with filled.view() as view:
        for call in (
            lambda: filled.search(QUERIES[0], threads=1),
            lambda: filled.search(QUERIES[0], threads=2),
            lambda: view.search(QUERIES[0]),
            lambda: small.search(QUERIES[0]),
            lambda: inline.search(QUERIES[0]),
        ):
            _together([call] * 4, rounds=5)
    assert filled._shared_scans() == before
    assert small._shared_scans() == inline._shared_scans() == (0, 0)


def test_a_search_sees_the_writes_that_returned_before_it() -> None:
    store = _fill(VerifiedStore.in_memory(dim=DIM, threads=2), 20_000)
    stop = threading.Event()

    def load() -> None:
        while not stop.is_set():
            store.search(QUERIES[1])

    threads = [threading.Thread(target=load) for _ in range(4)]
    for t in threads:
        t.start()
    try:
        for i in range(100):
            new = 1_000_000 + i
            v = np.random.default_rng(new).standard_normal(DIM).astype(np.float32)
            store.upsert(v[None], ids=[new])
            assert store.search(v, k=1).hits[0]["id"] == new
            store.delete([new])
            assert store.search(v, k=1).hits[0]["id"] != new
    finally:
        stop.set()
        for t in threads:
            t.join()


_FORK_SCRIPT = """
import os, signal, sys, threading, time
import numpy as np
from ultrafine_vec import VerifiedStore

rows = np.random.default_rng(0).standard_normal((60_000, 256)).astype(np.float32)
store = VerifiedStore.in_memory(dim=256, threads=2)
for s in range(0, len(rows), 10_000):
    store.upsert(rows[s : s + 10_000], ids=list(range(s, s + 10_000)))
want = repr(store.search(rows[1]))
stop = threading.Event()


def load():
    while not stop.is_set():
        store.search(rows[0])


threads = [threading.Thread(target=load) for _ in range(4)]
for t in threads:
    t.start()
time.sleep(0.05)
pid = os.fork()
if pid == 0:
    status = 1
    try:
        signal.alarm(20)  # kills a child that waits for a leader it does not have
        assert store._shared_scans() == (0, 0)
        assert repr(store.search(rows[1])) == want
        assert store._shared_scans() == (1, 1)
        status = 0
    finally:
        os._exit(status)
code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
stop.set()
for t in threads:
    t.join()
sys.exit(code)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_child_forked_during_a_shared_scan_has_its_own_queue() -> None:
    proc = subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c", _FORK_SCRIPT],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
