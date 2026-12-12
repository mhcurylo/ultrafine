# RFC 14: group-commit WAL

Status: **approved with revisions (neon review + 4 refinements), implemented 2026-12-12.**
Sections 1–8 are the draft as reviewed; section 0 records what was decided and built, and
where the implementation deviates from the draft.

## 0. Decision and outcome

**Decided:**
- **Option B** (leader/follower sync outside the store lock).
- **No background thread.** The process-wide flusher (b′) is rejected: it is a `fork()`
  hazard and breaks the zero-thread invariant.
- **`EveryOp` stays the default.**
- **Policies:** `every_op`, `group_commit`, `batched{max_ops, max_ms}` (checked lazily, at the
  next write) and `none`.

**Built:**
- **`WalSync`** (`wal.rs`), shared outside the store lock:
  - `GroupCommit` waiters elect a leader. The leader syncs a dup of the WAL fd with the
    mutex **released** and wakes everyone with a `Condvar`.
  - Rotation swaps the handle and raises `durable` under the mutex. A leader still syncing the
    previous handle is harmless, because its frames are inside the new snapshot.
  - **Deviation from the review's "leader holds `m` across the sync":** measured, holding the
    mutex hands covered followers off one at a time. The condvar version also needs a
    **bounded cohort wait**:
    - before syncing, the leader waits until the writers the previous sync covered are back
      with their next frames;
    - it waits only if the previous sync had more than one writer, and at most
      min(200 µs, last sync / 4).

    Without that wait, writers alternate between two half-cohorts and each sync covers about
    N/2 of them.
- **Crash-atomic calls.** The high bit of `op_tag` (`CALL_END`) marks the last frame of each
  call.
  - Replay (repairing and read-only) drops a torn trailing call; the repairing replay
    truncates it from the file.
  - `open_readonly_at(seq)` inside a multi-record call is rejected.
  - Lean `WalCalls.lean` (zero axioms): `torn_call_dropped` (any crash cut recovers exactly
    the first `n` whole calls), `recover_encode` and `torn_call_replay`.
- **Full-handle poisoning.**
  - **What poisons:** any failed WAL write or sync (every policy) and any failed
    checkpoint or compaction.
  - **What fails afterwards** with `StorePoisoned` (Python `StorePoisonedError`, an
    `OSError`):
    - all writes;
    - every `Result`-returning read: `search*`, `try_get*`, `try_list`, `list_page`,
      `count`, `state_hash`, `verify`, `scrub`;
    - `snapshot`, `backup`, `save`, `checkpoint` and `flush`.
  - **Lenient reads:** `get`, `get_many` and `list` return empty.
  - **`close()`:**
    - on a poisoned store, it closes without syncing;
    - if its own final sync fails, it poisons and closes anyway, returning the error.

    Either way, closing releases the lock, so the same process can reopen.
- **Sync on drop and on exit.**
  - `VerifiedStore::drop` syncs a still-open writer. It is skipped when poisoned, or when
    `std::process::id() != owner_pid` (a forked child).
  - A Python `atexit` hook closes the stores this process opened. The registry is pid-tagged
    and is read with `try_lock` at exit.
- **Open syncs a replayed, non-empty WAL tail** before serving it. Frames left in the page
  cache by a crashed `none` / `batched` run are made durable before they are visible.
- **`DirLock` no longer unlocks explicitly on drop.** `flock` belongs to the shared open file
  description, so an explicit unlock in a forked child dropping an inherited handle would
  release the parent's lock. Closing the fd releases the lock instead.
- **Fix 3 verified:** opening a new directory checkpoints at once. `wal_000001.bin` is created
  and synced before the manifest naming it is renamed in and its directory synced. Test:
  `fresh_store_creates_wal_before_the_manifest_names_it`.
- **Fix 5:** `sync_data` errors are never downgraded.

**Measured** (macOS M5, `F_FULLFSYNC`, single-record upserts, `wal_concurrency`, ops/s):

| threads | `every_op` | `group_commit` |
|---|---|---|
| 1 | 257 | 256 |
| 2 | 256 | 521–528 (2.0×) |
| 4 | 255 | 1,057–1,065 (4.1×) |
| 8 | 256 | 1,501–1,541 (5.9×) |
| 16 | 256 | 1,976–2,046 (7.8×) |

**Gate:** 8 threads reach at least 4× the 1-thread rate; this run gave 5.9×. 1-thread
`group_commit` is no slower than `every_op`. **Passed.**

**Durability tiers** (for benchmark labels):
- `every_op` / `group_commit` are power-loss durable; label the platform sync (macOS
  `F_FULLFSYNC` vs Linux `fdatasync`).
- `batched` / `none` are process-crash safe. On the same harness they ran 2,094 ops/s
  (`{8}`), 14,309 ops/s (`{64}`) and 329k ops/s (`none`).

## 1. Problem (measured)

`FsyncPolicy::EveryOp` (the default) runs `sync_data` inside `record_wal_ops`, which runs under
the store's write lock. On macOS, Rust's `sync_data` is `F_FULLFSYNC`, about 3.8 ms. Every writer
waits for the previous writer's fsync, so throughput does not scale with threads:

| writer threads (single-record upserts, EveryOp, real fsync, M5) | ops/s |
|---|---|
| 1 | ~261 |
| 2 | ~261 |
| 4 | ~261 |
| 8 | ~261 |

The applied work per op (encode the frame, update the index, payloads and maps) costs
microseconds. About 99.7% of the time spent holding the lock is the fsync.

Python write calls already release the GIL (`allow_threads_checked`), so Python threads and
`asyncio.to_thread` callers hit this limit too. It is not only a Rust-side problem.

## 2. Goals and non-goals

**Goals**

- Concurrent writers share one fsync.
- **ack ⇒ durable.** A call returns `Ok` only after its WAL frames are on stable storage.
- **WAL order = seq order = apply order.** Replay after a crash gives a prefix of the
  acknowledged history, plus possibly some unacknowledged tail.
- `EveryOp`, `Batched` and `None` behave exactly as they do today.
- No cost for single-threaded users, for in-memory stores, or for WASM (roadmap 18 is
  single-threaded with no WAL).

**Non-goals**

- **Durable-before-visible** for the new policy. See §5; `EveryOp` keeps that guarantee for
  anyone who needs it.
- Cross-run determinism of the interleaving between concurrent writers. That is lock order
  today and stays lock order under every option below. Determinism holds per history: replaying
  the WAL gives the same `state_hash`.

## 3. Options

### A. One writer thread with a message queue (your question)

Each store owns a writer thread. A mutating call sends `(op, reply_tx)` over a channel and
blocks on the reply. The writer drains whatever is queued and then:

1. takes the write lock once;
2. validates and applies each request in queue order, recording a per-request `Result`;
3. appends all frames in one `write`;
4. releases the lock;
5. runs one fsync;
6. replies to every request.

**For:**

- One fsync per drained batch.
- One write-lock acquisition per batch rather than per op.
- A single place owns the WAL fd, so no cloned fd or atomics are needed.
- Easy to reason about.

**Against:**

- **Latency for everyone.** Every write, including `None` / `Batched` policies and in-memory
  stores, pays a channel round trip plus two thread wake-ups (roughly 5–20 µs) where it pays
  ~0 today. To avoid that, the queue would be used only for `GroupCommit`, which means two
  write paths.
- **Thread lifecycle.**
  - The thread is spawned per store, and `Collection` holds many stores.
  - `close()` and `Drop` must join it.
  - A panic inside the writer has to come back to the right caller. Today `catch_unwind` in
    `py.rs` covers the caller's own thread.
  - The writer must not outlive the directory lock.
- **Requests must be `'static` and `Send`.** Calls that borrow (`delete(&[String])`,
  `delete_by_filter(&Filter)`, `update(&str, Option<&[f32]>, …)`) would clone their arguments
  into an owned request enum. That enum mirrors the whole mutating API, about 12 variants, and
  must be kept in sync with it.
- **WASM (18)** has no threads in v1, so it needs the direct path anyway. That is the
  two-path problem again.
- **The gain is fsync sharing.** The extra lock batching saves microseconds against a
  3.8 ms fsync.

### B. Leader/follower fsync outside the lock (my proposal)

Writers keep doing what they do today under the lock: validate, apply, append the frame. With
`GroupCommit`, the append does **not** sync. It records `pending = last_seq` instead. The
mutator then releases the store lock and calls `group.wait_durable(pending)`:

```
GroupSync { m: Mutex<{ durable_seq: u64, fd: File /* dup of WAL fd */, poisoned: bool }>,
            appended_seq: AtomicU64 }

wait_durable(seq):
  lock m
  if poisoned            -> Err
  if durable_seq >= seq  -> Ok          // a previous leader's fsync covered us (follower)
  target = appended_seq.load(Acquire)   // every frame fully written so far (target >= seq)
  fd.sync_data()                        // we are the leader; others queue on m
     err -> poisoned = true; Err
  durable_seq = target; Ok
```

**Why the target is sound.** The frame bytes are written (`write_all`) under the store lock
*before* `appended_seq.store(seq, Release)`. So a leader that loads `target` and then fsyncs
covers every frame up to `target`, including frames from writers still waiting behind it. While
one fsync runs, the next batch accumulates. The next leader covers all of it with one sync, so
throughput is about N ops per fsync.

**Checkpoint and compaction rotation** create a new WAL. Under the store lock they take `m`,
swap `fd` to the new file, and set `durable_seq = last_seq`: the snapshot plus the manifest was
already synced, so everything up to `last_seq` is durable. Lock order is always store → `m`. A
leader holding `m` never takes the store lock, so there is no deadlock. A leader still syncing
the old (possibly unlinked) fd is harmless.

**Open** in `GroupCommit` mode syncs the replayed WAL once before accepting writes. Frames left
in the page cache by a crashed *process* would otherwise be visible but not durable.

**`flush()` / `close()`** sync under the lock as today and set `durable_seq = last_seq`.

**For:**

- Small change, about 150 lines.
- No thread, no channel, no request enum.
- Other policies untouched. WASM unaffected.
- Single-threaded cost is one uncontended mutex plus one atomic per write, about 20 ns against
  a 3.8 ms fsync.

**Against:**

- Concurrent *readers* can see a write before it is acknowledged. It could then be lost on an
  OS crash. The writer itself never returned `Ok`, so no acknowledged write is lost.
- One extra fd per store, and only under this policy.

### C. RocksDB-style write queue without a thread

Callers enqueue themselves. The head of the queue becomes leader, takes the lock, applies
everyone's ops, appends, unlocks, fsyncs and wakes the followers. It combines A's lock batching
with B's lack of a thread, but needs the same owned request enum as A, plus leader handoff
logic. It is strictly more complex than B for the same fsync sharing.

### D. Do nothing; document batching

`upsert(records)` with many records is already one frame batch and one fsync. Callers that
control batching should batch. This does not help independent concurrent callers (web
handlers, Python thread pools), which is the case the kill test models.

## 4. Recommendation

**B.**

- The measured problem is the fsync held under the lock. B removes exactly that, and nothing
  else changes.
- A and C buy lock batching worth microseconds per op. They pay with a second write path, a
  thread lifecycle (A) or a request enum mirroring the API (A and C), and extra latency on
  every write (A).
- B can grow into A later. If profiling ever shows the *apply* under the lock is the
  bottleneck (around 50–100k ops/s), a writer thread can sit in front of the same
  `GroupSync`.

**Expected result.** With N concurrent writers, about min(N, fsync/apply) × 261 ops/s. Each
writer's latency stays about one to two fsyncs.

**Acceptance gate.** On the kill test, 8 threads reach at least 4× the 1-thread `GroupCommit`
throughput, and 1-thread `GroupCommit` is no slower than `EveryOp`.

## 5. Why not durable-before-visible under concurrency

The only way to get both would be:

1. append and fsync first;
2. *then* apply in seq order.

But ops are computed against current state:

- `update` and `patch_payload` read the existing payload;
- `upsert` decides insert versus replace;
- dimension, scale and TTL checks run before the append.

If op n+1 were computed while op n was appended but not yet applied, it would see stale state.
Avoiding that needs a pending-state overlay. A database does this with MVCC; we have no MVCC,
and adding it is out of proportion. The honest contract is:

| policy | visible ⇒ durable | ack ⇒ durable | concurrent writers share fsync |
|---|---|---|---|
| `EveryOp` (default) | yes | yes | no |
| `GroupCommit` (new, opt-in) | no (readers may see un-acked writes) | yes | yes |
| `Batched{n}` / `None` | no | no | n/a |

## 5b. Consistency model

There are no multi-call transactions. Each API call is one "transaction" and is applied
atomically under the write lock. A search holds the read lock for its whole duration, so it
reads one consistent snapshot.

**Without crashes.** All policies are **linearizable**, i.e. strictly serializable over
single-call transactions. The linearization point is the apply under the lock. Under
`GroupCommit` that point is still inside the call's interval, because the ack comes later.

**Across a crash**, using the durable-linearizability vocabulary of Izraelevitz, Mendes and
Scott (2016):

| policy | recovered state | acked op lost? | observed op lost? | model |
|---|---|---|---|---|
| `EveryOp` | a prefix of the linearization order | never | never | durable linearizability |
| `GroupCommit` | a prefix of the linearization order | never | possible (un-acked, but a reader saw it) | linearizable per crash epoch; acked ⇒ survives; no durable linearizability for reads |
| `Batched` / `None` | a prefix of the linearization order | possible | possible | buffered durable linearizability |

**The prefix property holds for all three.** WAL order = seq order = lock order =
linearization order. That gives no holes and no reordering: what survives is the history cut
at one point (`crash_prefix_split`).

**`GroupCommit` is the same trade as MongoDB `writeConcern {j: true}` with `readConcern
"local"`.** Writers are acked only once the data is journaled. Readers can see journaled-soon
data that a crash rolls back. It is **not** `synchronous_commit = off` (Postgres), which is
the opposite: ack before flush.

**Pre-existing gap: multi-record calls are not crash-atomic.** `append_batch` writes N frames
in one `write`, and replay truncates at frame granularity. A crash during the sync of an
`upsert([r1..rN])` can recover `r1..rj` only. Nobody had acked or observed it under `EveryOp`,
but it breaks all-or-nothing per call. The proposed fix is cheap:

- mark the last frame of a call (or carry `batch_len` in the first frame);
- have replay drop an incomplete trailing batch;
- add a Lean lemma: replay of a batch-prefix cut = sequential state of whole calls.

It belongs in 14 regardless of A/B, because group commit makes multi-call batches in the WAL
the normal case.

## 6. Failure semantics (strict)

After a failed fsync the kernel may have dropped the dirty pages ("fsyncgate"). A later
successful fsync then proves nothing. So the first failure **poisons** the `GroupSync`:

- the failing leader returns the error;
- every waiter that is not yet covered returns the error;
- every later `GroupCommit` write fails with "WAL sync failed; reopen the store".

Reopening replays whatever actually reached the disk. Today's `EveryOp` returns the error but
keeps going. Should it be poisoned too? See open question 4.

## 7. Verification plan

**Rust stress test.**

- 8 threads × M single-record upserts, deletes and patches on a `GroupCommit` store, with
  rotations forced by a tiny `wal_max_ops`.
- Then reopen and check:
  - every acknowledged op is present;
  - the replayed `state_hash` equals the live `state_hash` at close;
  - replay equals sequential application of the WAL in seq order.

**Fault injection** (test-only hook on the sync function):

- a failing sync poisons the group;
- covered followers were acknowledged earlier, and uncovered ones get `Err`.

**Lean (zero axioms).** Extend the WAL model next to `crash_prefix_split`:

- frames ordered by seq, then cut at any durable prefix, replay to the sequential state of
  that prefix;
- `durable_seq` is monotone;
- `ack(seq) ⇒ seq ≤ durable_seq`, so every acknowledged op is in the replayed prefix.

The concurrency itself (mutex, atomic) is argued in Rust comments, not in Lean.

**Bench.** `wal_concurrency` at 1, 2, 4 and 8 threads × {EveryOp, GroupCommit}.

**Platforms.** This is store/WAL code, not engine code. Commit locally, no CI push. One push
is optional if you want a Linux `fdatasync` number.

## 7b. Lossy policies: bounded windows, close and idle (added after review)

**What we already have.** WAL appends are a plain `write_all` on the fd, with no userspace
buffer. So `Batched` and `None` already survive a **process crash** (kill -9, panic, OOM); only
power loss or a kernel crash loses the unsynced tail. That matches the RocksDB default
(`sync = false`) and SQLite `WAL + synchronous=NORMAL`. Two gaps:

1. **No time bound.** `Batched{64}` with 63 pending writes and then silence keeps them unsynced
   until the next write, `flush()` or `close()`. That window is unbounded.
2. **No sync on drop.** `VerifiedStore` has no `Drop` that syncs (only `DirLock` has a `Drop`).
   Python never calls `close()` at interpreter exit.

**Options.**

- **(a) Sync on `Drop` (best effort, errors ignored).** Do it. Add a Python `atexit` hook that
  closes still-open stores (a `weakref.WeakSet`). This is free, and it covers "commit on exit".
- **(b) A time-bounded batch: `Batched{max_ops, max_ms}`, sync when either limit is hit.**
  - Checked only on the next write, it costs nothing extra but still does not bound an idle
    store.
  - **(b′)** The bound becomes real with one process-wide flusher thread. It is lazily
    started, wakes every `max_ms`, and syncs each registered store whose oldest unsynced frame
    is older than `max_ms`.
  - It syncs through the B `GroupSync` (dup fd, no store lock), so the background sync never
    blocks writers or readers. That is the same machinery as group commit, reused.
  - Use a "max age of the oldest unsynced write", **not** an idle debounce: under constant load
    a debounce never fires.
  - On WASM there is no WAL, so nothing changes.
- **(c) Idle debounce** ("sync after t ms without writes"). Subsumed by (b′).

**What others do (defaults).**

- **Postgres / pgvector:** `synchronous_commit = on`, so commit ⇒ fsync. It has built-in
  leader/follower group commit, the same as B.
- **SQLite (sqlite-vec):** the default journal plus `synchronous = FULL` is durable per
  commit. The widely recommended `WAL + NORMAL` loses recent commits on power loss, never on a
  process crash, and the DB is never corrupted.
- **RocksDB / LevelDB:** `sync = false` by default, so process-crash safe and
  machine-crash lossy. Periodic `SyncWAL()` is left to the user.
- **MongoDB (WiredTiger):** journal group-synced every 100 ms. `j: true` waits for it.
- **Redis AOF:** `appendfsync everysec`.
- **Weaviate:** a WAL entry is written before success; the docs say the log is synced on
  rotation, which suggests no fsync per write (inferred, not confirmed in source).
- **Qdrant:** a WAL plus periodic `flush_interval_sec` (5 s in example configs). Whether a
  write is fsynced before ack is unverified; I believe not.
- **Chroma:** SQLite plus an HNSW dump every `sync_threshold` (1000) ops. Its SQLite
  `synchronous` setting is unverified.
- **LanceDB:** a commit writes a new manifest. Fsync behaviour is unverified.

So most embedded and vector stores default to "process-crash safe, lose ≤ about 1 s (or N ops)
on power loss". The ones that default to fsync per commit (Postgres, SQLite FULL) are general
databases. Our `EveryOp` default is stricter than every vector store I could check.

**Cloud local disk.** On an ephemeral instance store (NVMe), a host failure loses the disk
anyway. Fsync buys nothing against the failure that matters there, so `None` plus sync-on-close
is rational. On network block storage (EBS / PD), fsync costs about 0.5–2 ms, so the trade-off
is the same as on a laptop.

**Proposed policy set:**

| policy | process crash | power loss | throughput (1 thread, measured M5) |
|---|---|---|---|
| `every_op` | nothing lost | nothing acked lost; visible ⇒ durable | ~265 ops/s |
| `group_commit` | nothing lost | nothing acked lost | ~265 at 1 thread, ×N concurrent |
| `interval{max_ops, max_ms}` (b′) | nothing lost | ≤ `max_ms` / `max_ops` of acked writes | ≈ `None` (the sync is off-thread) |
| `none` | nothing lost | everything since the last checkpoint or close | ~330k ops/s |

All four sync on `close()`, `Drop` and Python exit. `interval` replaces `Batched` (no format
compat needed).

**Default.** Either keep `every_op` (strictest, ~265 single-op writes/s), or switch to
`interval{max_ms: 1000}`. The second is comparable to RocksDB, SQLite-WAL-NORMAL, Mongo,
Redis, Qdrant and Weaviate, and runs about 1000× faster for single-record writes. **Your call.**
I lean to `interval{1000}` as the default, with `every_op` / `group_commit` documented as the
strict modes, because "comparable defaults and performance" is the stated goal.

## 8. Open questions for review

1. **Should `GroupCommit` become the default?** I would keep `EveryOp` as default: it is the
   stricter visibility contract, and single-threaded users gain nothing from the switch.
2. Is "readers may see un-acked writes" acceptable as documented, or do you want B plus a
   per-call `wait_durable` barrier for readers? Such a barrier is cheap to add later.
3. A per-store fd dup under `GroupCommit`. A `Collection` with thousands of stores doubles its
   WAL fds. Is that fine, or should it be shared and keyed by directory?
4. Poison on fsync failure for `EveryOp` too? That is stricter than today, and a behaviour
   change.
5. Python: expose `fsync_policy="group_commit"` only, or also a `store.sync()` barrier?
