# To review

Leads from a general architectural sweep of `rust/src` (2026-12-17), with a light pass over the Python bindings and `rig-ultrafine`. Everything here comes from reading the code. Nothing was reproduced and no tests were run. Ordered by priority.

## 1. Auto-checkpoint writes a whole new generation under the write lock

`checkpoint_inner` → `checkpoint_to_dir` (`rust/src/store/inner.rs:401`) writes the full index, payloads, state and checksums under the write lock. With `use_mmap` it then reloads the index from disk, still under that lock. It runs automatically every `DEFAULT_WAL_MAX_OPS` (4096) ops or `DEFAULT_WAL_MAX_BYTES` (16 MiB) of WAL: the `checkpoint_due` path in `mutate`, and probably `record_wal_ops` too. D-101 moved `compact()` to build/install but left checkpointing as it was, so readers stall for one full generation write, periodically.

- The reader-stall bench (1,000 writes) likely never crossed the 4096-op threshold, so D-101 and D-102 did not measure this.
- Kill test: stream more than 4096 writes on 1M × 384 and look at reader p99.
- If it shows, apply the same build/install split as `compact_build` / `compact_install`.

## 2. Filtered search can take the writer mutex and the write lock

When a filter uses a key with no payload index, `read_filtered_many` (`rust/src/store/mod.rs:763`) calls `write_lock()`. That search then:

- waits behind a whole compaction build, and behind any `EveryOp` sync, because `mutate` holds the writer mutex across `wait_durable`;
- blocks every reader while it scans payloads (possibly from disk) to build the index;
- may do file I/O under the write lock. Its I/O errors are returned without poisoning the store; check that this is consistent with the rest of the write path.

This undoes D-101 and D-102 for the first filtered query on each new key. Decide whether index builds should use the same plan/apply split.

## 3. `index.ufv` is not checked against its CRCs on open

`VerifiedIndex::load` (`rust/src/engine/ufv.rs:270+`) checks the header, the length and that no step is zero. It trusts `r_l2`, `d_hat_l2` and `u_sq` as read, and `checksums.bin` is consulted only by `verify()` and `scrub()`.

- Pruning relies on these values, so a flipped bit in `r_l2` silently breaks "exact relative to INT16 brute force".
- `u_sq >= 2^32` panics in `doc_rec` (`rust/src/store/inner.rs:91`). That breaks the rule against panicking on disk files.
- The loader already streams the whole file through a `BufReader`, so a CRC pass should be cheap. Measure it before claiming that (D-014).
- Separately, decide the policy for the mmapped `exact_i16.bin`. It is the reference data itself, so this is a question of scrub policy.

## 4. WAL recovery after power loss can refuse to open the store

`replay_wal_with` (`rust/src/wal.rs:875`) treats a CRC mismatch as a crash only on the last frame.

- `append_batch` writes several frames in one write. A power loss before the sync can persist a non-prefix subset of sectors: a bad CRC on a middle frame with a valid frame after it. Recovery then returns a hard `CorruptWal` for a write that was never acknowledged.
- A zero-filled tail (XFS, some ext4 modes) reads as `body_len < 9`, which is also a hard error.
- The WAL never records how far it was durably synced, so bit rot mid-file cannot be told apart from a torn tail.
- Prior art: RocksDB `WALRecoveryMode` (`kTolerateCorruptedTailRecords` vs `kPointInTimeRecovery`), LevelDB's zero-padding handling.
- Decide the policy, then check whether the Lean `WalModel` needs a torn-tail case that is not a clean prefix cut.

## 5. `close()` docs contradict the code

The doc comment (`rust/src/store/mod.rs:~918`) says that if the final flush fails, "the store stays open so the caller can retry". The body poisons the store, closes it anyway and returns the error. Fix whichever is wrong. The Python docs and `_native.pyi` likely repeat the claim.

## 6. Write-path state after D-102

Review against `lean/Ultrafine/WalCalls.lean`:

- **Appended but not yet applied.** Under `EveryOp`, frames are appended under the read lock and applied later. Check what `backup()`, `snapshot()`, `state_hash()` and `scrub()` see during that window. For example, a writer's `backup()` can copy a WAL that holds frames whose writes are not yet visible. Is that acceptable?
- **`apply` failure after the sync.** `last_seq` is set before `apply`. If `apply` fails, the store is poisoned with `last_seq` ahead of the in-memory state. Confirm that `close`, `Drop` and `last_seq()` behave correctly afterwards.
- **Other policies.** `apply` runs before `record_wal_ops`. If the append then fails, the change is visible in memory but not logged. Confirm that the store is poisoned and that the change cannot leak through `snapshot()` or `save()` on the poisoned handle. `close()` explicitly allows those calls.

## 7. A panic under the write lock makes every later call panic

There are 24 `expect("store lock poisoned")` calls in `rust/src/store/mod.rs`. A panic while the write lock is held poisons the `RwLock`, and every later call on that handle then panics instead of returning `StorePoisoned`. `Drop` already uses `PoisonError::into_inner`, so the handling is inconsistent. From Python the panic surfaces as a repeated `PanicException`.

## 8. Public API surface before publishing

`rust/src/lib.rs` exports `simd`, `wal`, `checksum`, `durable`, `state_file`, `payload`, `meta_index` and more as `pub mod`. That exposes `WalWriter`, `replay_wal`, `write_manifest_atomic`, the raw kernels and `set_fsync_enabled`. Once published on crates.io, every one of these is a semver commitment. Decide what is API and what becomes `pub(crate)` or `#[doc(hidden)]` for tests and benches. This is cheaper while formats and APIs can still change freely.

## 9. Module size and cohesion

- `rust/src/simd/mod.rs` (3.4k lines) holds scalar, NEON, AVX2, dispatch and batch packing in one file, while AVX-512 has its own. A split per instruction set would make kernel-parity review tractable.
- `rust/src/engine/mod.rs` (2.6k) mixes building, mutation, scan, compaction tiles and hugepage handling.
- `rust/src/store/mod.rs` (2.8k) holds the public API, the locking protocol and batch grouping. `mutate`, `write_lock`, `compact_holding_writer` and `read_filtered_many` could move to a small module that states the lock order in one place.

## 10. Smaller checks

- `padded_dim_for` has no upper bound on the dimension. Per-block `i32` and cross-block `i64` accumulation look safe, but `(dot_s + bias) * qscale` is `i32`: confirm that its bound is proved for the full `qscale` range.
- Fork safety: `ThreadBudget::Global` and `Pool` are documented as not fork-safe. Check what Python `multiprocessing` with fork does with an open store. The `owner_pid` check covers only `Drop`.
- `unsafe`: about 130 occurrences across `simd/` and `avx512.rs`, with only 12 `SAFETY:` comments in `simd/mod.rs`. Audit the preconditions.

## Not covered by the sweep

- SIMD kernel bodies against their scalar references, beyond accumulator widths
- The Lean ↔ Rust correspondence
- `rust/src/sparse.rs` and meta-index evaluation
- The `rig-ultrafine` coalescer's cancellation behaviour
- `StoreManager`
