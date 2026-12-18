# Store write path: architecture proposals

Status: proposal, 2026-12-17. Nothing here is decided, and `DECISIONS.md` is unchanged.

Inputs:
- `to_review.md` items 1–7.
- A second read of `rust/src/store/{mod,inner,search}.rs`, `rust/src/wal.rs`, `rust/src/engine/{mod,ufv,exact}.rs` and `rust/src/payload.rs`.
- Decisions D-012, D-026, D-061, D-064, D-070, D-084, D-086, D-094, D-095, D-101 and D-102.

Numbers marked "estimate" come from reading the code, not from a run.

## 1. Diagnosis

### 1.1 How writes work today

- State and locks: one `StoreInner` behind an `RwLock`, plus `writer: Mutex<()>`, which serializes state changes (D-101).
- On disk: one immutable generation directory (`index.ufv`, `exact_i16.bin`, `payloads.bin`, `store_state.bin`, `sparse.bin`, `checksums.bin`) and one WAL.
- Writes since the last checkpoint live in RAM on top of that generation:
  - index arrays grow with `Vec::resize`;
  - exact rows go into `ExactStore::MmapPlusDelta`;
  - payloads go into `PayloadStore::DiskBacked { delta }`;
  - deletes are recorded in `tombstones: Vec<bool>`.
- A checkpoint (`checkpoint_to_dir`) writes a complete new generation: every index tile, every exact row, every payload and the full state file. Triggers:
  - `wal_max_ops` (4096) WAL frames, counted one frame per record;
  - `wal_max_bytes` (16 MiB);
  - `checkpoint()`, `create_payload_index()` and `drop_payload_index()`.
- A search holds the read lock for its whole duration: filter evaluation, both passes and payload reads for the hits.
- A write runs `plan` under the read lock. The rest depends on the policy:
  - `EveryOp`: append and sync outside the write lock, then `apply` under it (D-102).
  - Other policies: `apply`, then append, both under the write lock.

### 1.2 New findings from this pass

- N1. Checkpoint write amplification.
  - A 384-dim row costs 448 B in `index.ufv` and 768 B in `exact_i16.bin`. At 1M rows one checkpoint writes about 1.2 GB plus payloads and state.
  - That happens once per 4096 records: roughly 300 KB written per ~1 KB record (estimate).
  - Bulk ingest of 1M rows in calls of 1,000 checkpoints about 200 times at a mean store size of ~0.6 GB. That is on the order of 100 GB written to ingest 1.2 GB (estimate).
  - All of it runs under the write lock. With `use_mmap`, `checkpoint_to_dir` then drops the index and re-reads all of `index.ufv`.
- N2. Array growth happens under the write lock.
  - `push_i16_batch` grows the tile arrays with `Vec::resize`, which doubles capacity, and quantizes the new rows. Both happen inside `apply`.
  - At 1M × 384, a doubling copies hundreds of MB while readers wait, and RSS peaks at 2× the arrays during the copy (estimate).
- N3. Readers and writers form a convoy.
  - Rust's `std::sync::RwLock` blocks new readers once a writer is waiting; D-102 observed this.
  - Readers hold the lock for a whole search. So every `apply` first waits for the longest in-flight read, and all new reads queue behind it.
  - Example: a Q=256 batch at 1M × 768 takes about 72 ms (D-086: 0.281 ms/q). Whenever writes stream, that is the floor for reader stalls.
  - Any long read-lock holder plus one write does the same: `snapshot()` (which writes a whole generation under the read lock), `list`, `count`, and the read side of index builds.
- N4. `backup()` and `flush()` take the write lock.
  - `backup()` hard-links the generation, or copies all of it when crossing filesystems, with all readers excluded.
  - `flush()` runs `sync_data` with all readers excluded.
  - Both need only the writer mutex.
- N5. A failed auto-index build likely leaves a partial index.
  - `build_payload_index` registers the field (`create_empty_field`) before it reads payloads.
  - If a payload read fails part-way, the error is returned but the field stays registered, so `missing_indexes` stops reporting it.
  - Later filters on that key are then evaluated against an index that lacks the unread slots: silently wrong results.
  - Confirm with a fault-injection test.
- Correction to `to_review.md` item 6: it is mostly sound.
  - `backup()` holds the writer mutex, so it never sees appended-but-unapplied frames.
  - `snapshot()` and `state_hash()` see the applied state with a matching `last_seq`.
  - A poisoned store refuses reads (`read_healthy`).
  - What remains: three write orderings exist.

    | Policy | Order |
    |---|---|
    | `EveryOp` | log → sync → apply |
    | `GroupCommit`, `Batched` | apply → log → sync |
    | `None` | apply → log |

  - Only the first never lets memory get ahead of the log.

### 1.3 Root causes

| Root cause | Issues |
|---|---|
| R1. A reader isolates itself by holding a lock for the whole read | 1 (stall), 2, N2, N3, N4 |
| R2. One generation, rewritten in full at every checkpoint | 1, N1 |
| R3. Three log/apply orderings; partial state after a failure or panic mid-apply | 6, 7, N5 |
| R4. Files are trusted on open | 3 |
| R5. The WAL's end-of-log rule | 4 |
| Docs disagree with code | 5 |

R4, R5 and the docs do not depend on the architecture; section 3 covers them. The three proposals differ in how they answer R1 and R2.

## 2. Requirements

These come from `DECISIONS.md` and the standing rules.

- Q1. Writes, checkpoints, compactions, index builds and backups do not raise reader p99 (open loop, ≤95% load) beyond CPU and I/O contention.
- Q2. Under the default `EveryOp`, acknowledged implies durable, and visible implies durable (D-026, D-102).
- Q3. Checkpoint I/O is proportional to the data written since the previous checkpoint. Merge or compaction I/O is proportional to what it reclaims, or amortized O(log N) per row.
- Q4. Crash recovery is call-atomic, and recovery time is bounded by the un-checkpointed tail.
- Q5. No background threads until a benchmark demands them (D-026).
- Q6. No new allocation on the hot path, and no regression beyond noise on the D-094 and D-095 benches (D-028).
- Q7. Results do not depend on physical layout.
  - This already holds through the tie-break by id (D-024) and the logical `state_hash` (D-023).
  - It is what makes a multi-segment layout possible without changing answers.
- Q8. Lean models the logical algebra; physical layout stays outside it (D-012).
- Q9. One writer process per directory (D-027, D-070).

## 3. Fixes needed under every proposal

### 3.1 Item 5: `close()`

Keep the code and fix the docs. Retrying an fsync after a failure is unsafe: Linux may drop the dirty pages and clear the error, so the retry can report success for data that is gone. This is the PostgreSQL "fsyncgate" case from 2018; PostgreSQL now panics on an fsync failure. Poisoning, releasing the lock and returning the error is the correct behaviour.

### 3.2 Item 7: panics

- Take `read()` and `write()` with `unwrap_or_else(PoisonError::into_inner)`, and rely on the `wal_sync` poison flag instead.
- Add an unwind guard in `mutate` and `compact_holding_writer` that poisons `wal_sync` if `apply` or `compact_install` unwinds. In-place state may be half-applied at that point.
- Result: a panic leads to `StorePoisoned` on later calls instead of a panic on every later call.

### 3.3 Item 3: trust boundary on open

- Always: return `CorruptIndex` instead of panicking for any loaded value that an invariant relies on. That includes `u_sq ≤ u_sq_bound(dim)`, which replaces the `expect` in `doc_rec` (`rust/src/store/inner.rs:91`).
- Decide between two options:
  - (a) Check `index.ufv` against its block CRCs in `checksums.bin` while loading it. The file is already read into RAM in full. The cost is one CRC32 pass, but cold open at SIFT-1M is 51 ms (D-061), so measure it: it may be a 10–25% cold-open regression.
  - (b) The Lucene approach: check only footers at open, and full checksums whenever a merge or scrub reads the file anyway (`CodecUtil.checkFooter`, `checkIntegrity`). The README guarantee then has to name its condition: "exact relative to the INT16 rows, given an intact `index.ufv`".
- `exact_i16.bin` under mmap stays the job of `scrub()`.

### 3.4 Item 4: the WAL's end-of-log rule

- Option (a): the first invalid frame ends the log. This is what SQLite WAL, PostgreSQL, and the LevelDB/RocksDB point-in-time mode do. It is simple, but a bit flip in an acknowledged frame silently drops that frame and everything after it.
- Option (b): keep D-012's strictness by adding a durable watermark.
  - Each frame header carries `durable_seq`: the last seq known to be synced when the frame was appended. That costs 8 bytes per frame.
  - Recovery: find the first invalid frame (bad CRC, impossible length or zero fill) after the last valid seq `p`. Look for any later frame that passes its CRC and its gen/seq checks and has `durable_seq > p`.
    - If one exists, the bad frame had been synced, so it is bit rot: hard `CorruptWal`.
    - If none exists, the bad frame was never acknowledged as durable, so it is a torn tail: truncate at `p`.
  - This covers non-prefix sector persistence of multi-frame and group-commit appends, and zero-filled tails.
  - I know of no system that uses this exact rule. It needs its own Lean torn-tail lemma and a proptest that persists random subsets of sectors from the unsynced suffix.
- Recommendation: (b). It changes the format; no compatibility is needed (unpublished).

### 3.5 Item 6: one write ordering for every policy

1. `plan` from a read view.
2. Append to the WAL under the writer mutex, with no store lock.
3. Sync, if `EveryOp`.
4. Apply or publish.
5. For `GroupCommit` and `Batched`, wait for the sync after releasing every lock.

Memory is then never ahead of the log, and `last_seq` advances together with the apply. `GroupCommit` keeps its documented visible-before-durable behaviour.

### 3.6 N5: build indexes detached

Build an index as a detached structure and install it whole, or not at all. Every proposal needs this; they differ only in how.

## 4. Proposal A: keep the lock, shrink what runs under it, checkpoint deltas

Shape: `RwLock<StoreInner>` and the writer mutex stay, and a reader still holds the read lock for a whole search.

- A1. Delta checkpoints.
  - A generation becomes a base plus an ordered list of delta directories.
  - Each delta holds the tiles, exact rows, payload frames, ids and sparse rows appended since the previous checkpoint. It also holds a deletion bitmap over the base and the earlier deltas, like Lucene's `.liv` generations, Lance deletion files or Delta Lake deletion vectors.
  - At open, deltas load into the RAM delta structures that already exist (`MmapPlusDelta`, the payload `delta` map).
  - `compact()` folds base and deltas into a new base. That is today's compaction.
  - Checkpoint I/O becomes O(rows since the last checkpoint) + O(deletion bitmap).
  - Deltas keep exact rows in RAM until the next fold, so fold when deltas exceed x% of the base. Write amplification is then about 1/x per row.
- A2. Split the checkpoint like D-101: write the delta under the read lock plus the writer mutex, then install it (WAL switch, manifest rename) under a short write lock.
- A3. Keep `apply` small.
  - Quantize tiles into a side buffer during `plan`.
  - Store the index arrays in fixed-size chunks (for example 64 Ki rows each) so growth never copies.
  - `apply` then copies into the tail chunk and registers ids. Scans iterate over chunks; the extra loop level must be measured.
- A4. Index builds become optimistic.
  - Build a detached `FieldIndex` under the read lock, without the writer mutex, tagged with `(layout_epoch, last_seq)`.
  - Install it under the write lock if neither has changed. Otherwise retry once, and if that fails, evaluate the filter by scanning payloads for this query.
  - Searches never take the writer mutex, and no partial index is ever visible.
- A5. `backup()`, `flush()` and `snapshot()` take the writer mutex and the read lock, never the write lock.
- A6. Adopt the single write ordering from §3.5.

Solves: items 1, 2 and 6; item 7 together with §3.2; N1, N2, N4 and N5.

Does not solve N3. Readers still exclude writers. Every `apply` waits for the longest in-flight read, and new readers queue behind it. Any long reader (a `snapshot()`, a Q=256 batch, the read side of an index build) plus one write stalls every read. Q1 holds only while all reads are short.

| Aspect | Assessment |
|---|---|
| Risk | Lowest of the three |
| Hot path | Unchanged apart from chunked arrays (A3) |
| Lean | A checkpoint stays a logical no-op; folding deltas is compaction |
| Decisions | Amends D-012 (generation = base + deltas), extends D-101 to checkpoints, amends D-102 (one ordering) |

## 5. Proposal B: versioned snapshots over immutable segments

This is the shape that RocksDB, Lucene, Tantivy, Qdrant, Milvus and Lance all converge on.

### Shape

- `Segment`: an immutable unit.
  - It holds its own `VerifiedIndex`, exact rows, payloads, ids, sparse rows and norms.
  - It builds field indexes lazily, one `OnceLock` per field.
  - A sealed segment is a set of files, written once and checksummed, and only read after that.
- `MemSegment`: the single appendable segment.
  - Rows are appended into chunks. A full tile is immutable once written.
  - The partial last tile (at most 16 rows) is copied on each publish, so a reader never reads bytes that are being written.
  - It is sealed at M rows (for example 64 Ki) or at B bytes.
- Deletes use per-slot `died_seq` (D-064).
  - Each segment has an `AtomicU64` column. The writer sets a slot's entry before it publishes the Version that deletes the slot.
  - A slot is visible at seq `s` iff `born_seq ≤ s < died_seq`.
  - A checkpoint persists one deletion bitmap per segment.
- `Version { seq, segments: Vec<Arc<Segment>>, mem: MemSnapshot, schema, metadata }` is published through a single pointer.
  - With std only, that is a `Mutex<Arc<Version>>` held just long enough to clone the `Arc`. Add `arc-swap` only if refcount contention shows up in a benchmark.

### Reads

- `let v = store.current();`, then search `v` with no lock held.
- The search sees exactly the state at `v.seq`, across filters, both passes and the payload reads for its hits. Sealed segments never change, and deletes are filtered by seq.
- Upsert's delete-old and insert-new become visible in the same publish. A reader can never see the old row deleted while the new row is still invisible.

### Writes (under the writer mutex)

1. `plan` against the current Version.
2. Append to the WAL.
3. Sync, under `EveryOp`.
4. Append rows to the `MemSegment` and set `died_seq` on the rows being replaced or deleted.
5. Publish `Version(seq)`.
6. For `GroupCommit` and `Batched`, wait for the sync after releasing the mutex.

Under `EveryOp`, visible-implies-durable follows directly from publishing after the sync.

### Seal (the checkpoint)

1. Rotate the `MemSegment` into an immutable one, as RocksDB does with `imm`, and start a new WAL.
2. The write that triggered the seal writes the segment files after releasing the writer mutex, the same way a group-commit leader syncs.
3. A later write installs the segment. The manifest lists segments, deletion bitmaps and the live WALs.

Readers never wait, and other writers do not wait for the seal's I/O. A seal costs O(M) I/O.

### Merge (the compaction)

- A merge policy picks the input segments:
  - tiered, merging segments of similar size, as in Lucene's `TieredMergePolicy`; or
  - capped: one base plus at most k segments.
- The merge builds from a Version with no lock held.
- At install, it re-applies deletes that landed on the inputs after the build's seq: `died_seq > build_seq`, mapped from old slot to new slot. Lucene does the same in `commitMergedDeletes`.
- Inserts never touch sealed segments, so writes continue during a merge. This delivers D-101's rejected "build while writes continue" without replaying a WAL suffix.

### Indexes and id lookups

- A sealed segment builds a field index lazily in its `OnceLock`, from immutable data, on any thread and without a store lock. A failed build leaves the `OnceLock` empty, so a partial index cannot exist.
- The `MemSegment` maintains its own indexes incrementally; it is small.
- Id lookups:
  - The writer keeps a private global id → (segment, slot) map for upserts and deletes. It is never shared with readers.
  - Readers look up ids in per-segment indexes, newest first, with seq visibility.

### Reclamation

- A retired segment is unmapped, and its files deleted, when its last `Arc` drops.
- Do not let that happen on a query thread: unmapping gigabytes there adds to reader p99. Readers push retired segments onto a list that the writer drains. This is RCU-style deferred reclamation.
- It also covers D-070's "never delete files a reader still uses".

### Hot path

- A search scans each segment with the existing kernels into one `StreamingTopK` with a shared cutoff. D-076 already shares the cutoff across threads.
- Global slot = segment base + local slot. The tie-break by id (D-024) keeps answers independent of how rows are split into segments.
- New costs:
  - setup per segment;
  - a partial tile at the end of each segment;
  - one `Arc` clone per search;
  - a `died_seq` mask of 8 B per slot instead of 1 B for `tombstones`.
- Check: any per-index maximum that feeds a reported value must become store-wide, or certificates will differ by layout. Candidates are `max_rd()` and `max_norm_q20`, which feed the `IntMap` shift.

### What B solves

- Item 1 and N1: O(M) per seal. Merge cost depends on the policy: amortized O(log N) per row for tiered, about 1/x per row for capped.
- Item 2 and N5: a `OnceLock` per segment.
- Item 6: one ordering, by construction.
- Item 7: a panic before publish leaves the old Version intact; the poison flag then blocks only writes.
- N2: chunked arrays, so no reallocation.
- N3: readers hold no lock.
- N4: `backup()` hard-links the Version's segment files and copies the WAL prefix, with no lock beyond the clone.

It also makes three tabled decisions cheap later:
- D-064: reads at a given seq within a retention window.
- D-070: a read-only second process (manifest plus immutable segments).
- D-027: log shipping (ship sealed segments and the WAL).

### Costs and risks

- It is the largest change: the on-disk format (the manifest lists segments), a rewrite of the store module, and a merge policy to tune.
- Scanning several segments costs something on the hot path; K3 measures it.
- During a merge, the inputs and the output coexist in memory, as they do in today's compaction.
- Merges that run inline on a write give that write a latency spike (Q5). An explicit `maintain(budget)` call lets the application schedule them. A background merger would need a benchmark under D-026.

### Lean

- The logical state at seq `s` is the fold of the ops up to `s`.
- New lemmas:
  - sealing preserves the state;
  - a merge with concurrent deletes preserves the visible set;
  - the visibility predicate.
- A search over a union of segments covers the same candidate set. Check that the certificate lemmas do not assume contiguous slots.

### Prior art

- RocksDB: memtable, `imm`, SST files, and `SuperVersion` as the refcounted read view.
- LevelDB: `VersionSet`.
- Lucene: segments, per-commit `.liv` deletes, NRT readers, `TieredMergePolicy`, and deletes during merges.
- Tantivy: segments, delete bitsets, and `Searcher` snapshots.
- Qdrant: appendable and immutable segments, and its optimizers.
- Milvus: growing and sealed segments, and delete logs.
- Lance: fragments, deletion files and versioned manifests.

### Decisions affected

- Amends D-012 (segments and manifest), D-101 (merges do not stall writers), D-102 (one ordering) and D-061 (state per segment).
- Adopts D-064's visibility rule as a component.
- Changes the on-disk format, which D-084 and the no-compat rule allow.

## 6. Proposal C: one slot space, visibility by seq, scans without a lock

Shape: keep one global slot numbering and one logical index, so there is no multi-segment scan, and make it safe to scan without holding a lock.

- Per-slot columns become append-only chunked arenas: tiles, exact rows, norms, ids, payloads and sparse rows.
  - Chunks never move, and the writer appends only beyond the published watermark.
  - Full tiles are immutable. The last partial tile is copied on write, as in B.
- Per-slot data is immutable once written. Every in-place mutation (`patch_payload`, strict `update`) becomes retire-and-append; this is D-064's open item.
- Deletes use `died_seq` per slot (D-064).
- Aggregate structures that are mutated in place stay behind a short `RwLock`: the `IdIndex` hash tables, `MetadataIndex` bitmaps and B-trees, sparse posting lists and the expiry index.
  - A search takes that lock to resolve ids, turn the filter into a candidate bitmap and record the watermark.
  - It then releases the lock, scans, and reads hit payloads with no lock. Slots below the watermark never change except for `died_seq`.
- On disk:
  - Arenas become append-only files, and the manifest records each file's valid length, as Kafka log segments and Bitcask do.
  - A checkpoint appends the tails, syncs, and writes deletion deltas and the manifest: O(delta).
  - Bytes past the recorded length are a torn tail, truncated at open.
  - The AGENTS rule against truncating an active mmap still holds, because files only grow until a compaction writes new ones.
- Compaction:
  - Rewrite everything into new files from a watermark snapshot while writes continue.
  - At install, copy the rows appended in the meantime (already quantized, so a memcpy with renumbered slots) and remap deletes by `died_seq`.
  - Each compaction costs O(N); there is no tiered merging.

### What C solves

- Item 1 and N1: checkpoints only append.
- N2: arenas, so no reallocation.
- N3, for the scan only. The short lock is held just for filter evaluation and id lookups. A filter with many uncertain slots read from payloads still holds it for a long time.
- Item 6, N4 and N5. N5 still needs detached builds under the short lock.
- Item 7 only partially.

### Costs and risks

- The hot path stays closest to today: one contiguous slot space, plus iterating over chunks.
- The concurrency risk is the highest of the three:
  - unsafe append-only arenas with a release/acquire watermark, which need Miri and loom tests;
  - every aggregate structure needs its own concurrency design.
- Compaction stays O(N). It stalls nothing, but under churn it rewrites everything each time.

### Prior art

Qdrant's chunked vector storage in appendable segments; the `boxcar` and `append-only-vec` crates; length-delimited logs in Kafka and Bitcask; timestamp-based MVCC visibility in HyPer and DuckDB. There is less direct prior art for this combination as a whole store.

### Decisions affected

Completes D-064, and amends D-012, D-101 and D-102.

## 7. Comparison

| | A: shorter critical sections, deltas | B: snapshots over segments | C: one slot space, visibility by seq |
|---|---|---|---|
| 1. Checkpoint stall | Fixed (O(delta), built off the write lock) | Fixed (O(M) seal, readers never wait) | Fixed (append-only) |
| N1. Write amplification | ~1/x per row, plus folds | Amortized O(log N) per row, or 1/x capped | ~1× until compaction, then O(N) |
| 2, N5. Index builds | Optimistic detached build | `OnceLock` per sealed segment | Detached build under the short lock |
| 3. Trust on open | §3.3 | §3.3, plus checks during merges | §3.3 |
| 4. WAL end of log | §3.4 | §3.4 | §3.4 |
| 5. `close()` docs | §3.1 | §3.1 | §3.1 |
| 6. Write ordering | §3.5 | By construction | §3.5 |
| 7. Panics | §3.2 | Old Version survives the panic | §3.2 |
| N2. Growth under lock | Chunked arrays | Chunks in `MemSegment` | Arenas |
| N3. Reader convoy | Not solved | Solved | Solved for scans; not for filter evaluation |
| N4. `backup()`, `flush()` | Writer mutex only | No lock | Writer mutex only |
| Hot path | Unchanged | Multi-segment scan (K3) | Nearly unchanged |
| Size of change | Small to medium | Large | Large |
| Concurrency risk | Low | Medium (well-trodden design) | High (unsafe arenas, aggregates) |
| Lean work | Small | Medium | Medium |
| Writers during compaction | Wait | Continue | Continue |
| Enables later | Little | D-064, D-070, D-027 | D-064 |

## 8. Recommendation and kill tests

Measure before building (D-014). Do the §3 fixes first under any outcome: they are small and independent of the choice.

Kill tests:

- K1. Checkpoint cost, on a 1M × 384 persisted store under `EveryOp`.
  - (a) Bulk-ingest 1M rows in calls of 1,000. Record total bytes written (`fs_usage` or `iostat`) and wall time, against the in-memory build.
  - (b) Stream single upserts while a reader searches every 2 ms. Record reader p99 around the checkpoint that fires every 4096 writes.
  - K1 kills nothing; it measures N1 and item 1.
- K2. Reader convoy, at 1M × 768, all open loop.
  - Run a Q=1 reader, a Q=256 batch reader, and one write every 10 ms.
  - Compare Q=1 p99 with and without the writes.
  - If p99 stays within about 2× of the no-write baseline, A is enough. Otherwise snapshot reads (B or C) are required.
- K3. Cost of scanning several segments.
  - Split one index into 1, 2, 4 and 8 `VerifiedIndex` segments and scan them into one `StreamingTopK`.
  - Measure p50 and p99 at 100k and 1M, 1T and 4T, Q = 1, 8 and 256, filtered and unfiltered.
  - Kill B if 4 segments cost more than an agreed tolerance (for example 3%).
- K4. `died_seq` mask against `tombstones: &[bool]` on the D-094 bench. This is D-064's existing kill test, and both B and C depend on it.

Decision path: run K1 and K2.
- If K2 shows the convoy, choose B, unless K3 kills it; in that case choose C.
- If K2 does not show the convoy, choose A.

My expectation is B. With batch readers at 1M, K2 should show the convoy. K3 should cost little with 4 or fewer segments: a 64 Ki-row `MemSegment` is about 6% of a 1M scan, and the kernels already process chunks. That is a guess to check, not a result.

If B is chosen, build it in steps that each leave a working store:

1. The §3 fixes.
2. Publish a `Version` through an `Arc`, with today's generation as the only sealed segment and the RAM delta as a chunked `MemSegment`. Readers stop holding the lock, which fixes N3. Seals still fold into one base, as in A1.
3. Visibility by `died_seq` (K4 gates this step).
4. Seal into new segments and scan several segments (K3 gates this step).
5. A merge policy, and merges that run while writes continue.
