# `claude-roadmap.md` — Exact, Integer-First, Hardware-Aware Roadmap

Living plan. Each step is executed one at a time on `main`, reviewed, and this file is
updated (status + progress log) before the next step starts.

## Principles

1. **Integers are the source of truth.** Floats only where they can weaken pruning, never where they can change an answer.
2. **Every pruning trick has an integer bound**, proved zero-axiom in Lean and differentially tested against `ultrafine-guard`.
3. **Measure before building.** Research items carry a cheap *kill test* run first (the IVF lesson).
4. **No background threads** until a benchmark demands them.

## Baseline (already shipped)

`UFW1` WAL + atomic manifest generations + `FsyncPolicy`; `UFP1` disk payloads (crc32);
`.lock` writer exclusion; streaming compaction; roaring/range metadata indexes;
`patch_payload` / `count` / `stats` / `snapshot`; Lean `WalModel` (checkpoint, crash-prefix,
compaction, `UpdatePayload`, `Clear`; 122 zero-axiom symbols); `UFV3` vertical tiles with
`SDOT` / VNNI; `open_readonly`, `flush` / `close`, manifest metadata, storage docs.

Housekeeping: `rust/Cargo.toml` says `0.2.0` while `FEATURES.md` calls `v0.3.0` complete — reconcile at release time.

---

## v0.3.x — Trustworthy storage

| # | Step | Design | Proof / test | Status |
|---|---|---|---|---|
| 1 | **`verify()` + stop masking payload corruption** | Offline report re-checking `UFW1` + `UFP1` CRCs and `UFV3` / `exact_i16.bin` structure; `list()` must not turn a CRC failure into `null`. | Bit-flip tests: every corruption detected; regression for `list()`. | ✅ |
| 2 | **Block checksums for vectors** | `checksums.bin` per generation: CRC32 per 64 KiB block of every generation file, written at checkpoint; `verify()` uses it; budgeted, resumable `scrub()` on a read-only handle. | Bit-flip in any block detected; old generations without the sidecar report "unchecked". | ✅ |
| 3 | **Cursor pagination + vector export** | `list(filter, limit, cursor)`; cursor = `(gen_id, slot)`, invalidated by compaction; `iter(with_vectors=True)` streams exact INT16 vectors in slot order. | Concatenated pages == full `list()`; export → import round-trip bit-identical. | ⏳ |
| 4 | **TTL as data** | Reserved `expires_at_ms`; reads hide expired records *inside* the filter (before top-k); `purge_expired(now)` emits ordinary `Delete` frames; injected clock. | Lean: `lookupAt t (purge t s) = lookupAt t s`; no new WAL op. | ⏳ |
| 5 | **Point-in-time read + live backup** | `open_readonly(dir, at_seq=N)` replays the WAL prefix (sound by `crash_prefix_split`); `backup(dest)` hard-links the immutable generation + copies the WAL up to `last_seq`. | Differential: Rust replay at N == Lean replay of first N ops. | ⏳ |
| 6 | **`in_memory()` + `python -m ultrafine_vec inspect`** | Thin wrappers over `stats()` / `verify()`. | Python tests. | ⏳ |

## v0.4 — Beat the DRAM ceiling (three independent levers)

| # | Step | Design | Proof / kill test | Status |
|---|---|---|---|---|
| 7 | **Batched queries (GEMM)** | Score Q queries per pass over each doc tile: compute-bound INT8 GEMM on `SDOT` register tiles, Arm SME2, Intel AMX-INT8. | Per-query bound unchanged; exit ≥3× throughput/GB at Q=8. | ⏳ |
| 8 | **PCA prefix pruning, integer bounds** | Prefix/suffix split + `u32` suffix norm; `q·d ≤ q_p·d_p + ⌈‖q_s‖⌉·⌈‖d_s‖⌉` via ceil integer sqrt; INT16 basis; unrotated delta tail refit on `compact()`. | Lean: `isqrt_ceil(n)² ≥ n`, split bound over `Int`. Kill: first-128-dim energy on arxiv/dbpedia. | ⏳ |
| 9 | **Hadamard-INT4 cascade** (gated) | Integer ±1 Walsh–Hadamard spreads outliers before INT4; INT4 → INT8 → INT16. | Lean: `H·Hᵀ = n·I`. Kill: arxiv INT4 survivors must drop ≥10×. | ⏳ |
| 10 | **Tile bounds / zone maps** (gated) | Locality-sorted tiles at compaction with per-dim `[lo, hi]`; `q·d ≤ Σ max(qᵢloᵢ, qᵢhiᵢ)`; skip tiles with empty filter bitmap. | Kill: box tightness on normalized embeddings. | ⏳ |
| 11 | **Exact-read I/O hygiene** | Sort surviving slots before INT16 reads, `madvise(WILLNEED)`, huge pages for codes. | Bench only. | ⏳ |

## v0.5 — Hybrid retrieval without NLP

| # | Step | Design | Proof | Status |
|---|---|---|---|---|
| 12 | **Sparse vectors** | `(u32 dim, i16 w)` inverted index on roaring + `UFP1`; bring your own SPLADE / BGE-M3 / BM25 weights. | Reuse exact integer dot proofs. | ⏳ |
| 13 | **Exact RRF fusion** | Compare `Σ 1/(k+rᵢ)` by `u128` cross-multiplication, ties by id. | Lean: fused order is total and agrees with rational order. | ⏳ |

## v0.6 — Concurrency & flow

| # | Step | Design | Proof / test | Status |
|---|---|---|---|---|
| 14 | **Group-commit WAL** | Reserve seq under lock, `sync_data` outside it. | Lean: seq-ordered batch == sequential replay; stress test. | ⏳ |
| 15 | **Log-shipping read replicas** | Read-only follower tails the WAL. | Differential. | ⏳ |
| 16 | **Cross-arch determinism CI** | ARM vs x86 bit-identical certificates for seeded corpora. | CI job. | ⏳ |

## Parked

GPU / Metal (batched queries cover ≤2M); HNSW / approximate fallbacks (conflict with exactness);
built-in tokenization / BM25; distributed clustering.

---

## Progress log

_Each entry: step, executor (me / subagent), commits, review notes, deviations._

### Step 1 — `verify()` + strict reads — ✅ done
- **Executor:** me. It sets the shape of the `VerifyReport` that steps 2 and 6 build on, and it has to stay correct when files are damaged.
- **Delivered:**
  - `VerifiedStore::verify()` (open store, under its read lock) and `VerifiedStore::verify_dir(dir)` (no open, under a shared `.lock`; works on stores too damaged to load).
  - `VerifyReport { format_version, gen_id, checks: [FileCheck{file, status, detail}], payload_frames_checked, wal_frames, wal_torn_tail }` with `CheckStatus::{Ok, Corrupt, Missing, Unchecked}`.
  - `PayloadStore::verify_disk_frames` (length + CRC32 + JSON for every frame).
  - Extracted `read_store_state`.
  - Rust `try_list` / `try_get_many`; Python `get` / `get_many` / `list` now raise `CorruptIndexError` instead of returning `null` / `None`. The infallible Rust `get` / `get_many` / `list` keep the lenient behaviour, now documented.
  - Python `verify()` / `verify_dir()` plus `VerifyReport` / `FileCheck` TypedDicts; README integrity-scan bullet.
- **Tests:**
  - `rust/tests/component_store_verify.rs` (11 tests): every single-byte flip in `payloads.bin` is reported `corrupt`; every single-byte flip in the WAL is caught (corrupt, torn tail, or fewer frames); a frame with a valid CRC but bad JSON; a mid-frame WAL flip vs a torn tail (and the torn bytes are left in place); a truncated `exact_i16.bin`; missing `index.ufv`, WAL and `store_state.json`; an unparseable manifest; the legacy layout; the error-message cap; an empty store with no `dim`; lock refusal.
  - One Python test.
  - Workspace Rust tests pass 92/92, Python tests 127/127, clippy and mypy are clean, and new-code coverage was checked with `llvm-cov`.
- **Review notes and limits:**
  - `UFV3` vector data has no checksum, so `verify()` checks only its structure; step 2 closes that gap.
  - The last WAL frame failing its CRC is indistinguishable from a torn write, so it is reported as a torn tail.
  - `verify()` on a writer holds the read lock, so writers wait, and loads the index codes into RAM; it only sees WAL frames that have been flushed.
- **Next:** step 2 (`checksums.bin`). Executor: me. It defines an on-disk format written in the checkpoint path, and touches the commit protocol and backward compatibility.

### Step 2 — Block checksums + `scrub()` — ✅ done
- **Executor:** me. It adds an on-disk format written inside the checkpoint path.
- **Delivered:**
  - New module `rust/src/checksum.rs` with the `UFC1` sidecar `gen_N/checksums.bin`: header, then per file its name, length and a CRC32 per 64 KiB block, then a trailing CRC32 over the whole sidecar. File names are restricted to the four covered files, so a damaged name cannot point outside the generation directory.
  - Written by `save_gen_files` (checkpoint, `save`) and by persistent compaction, after all generation files and before `sync_dir` and the manifest rename. A committed generation therefore always has a complete sidecar.
  - `verify()` adds a `checksums.bin` check and a `<file>#blocks` check per covered file, flags covered files that are present but missing from the sidecar, and reports `blocks_checked`.
  - `VerifiedStore::scrub(cursor, max_bytes) -> ScrubProgress { gen_id, has_checksums, restarted, blocks_checked, bytes_checked, issues, next }`. Each call checks at least one block, and a cursor from an older generation restarts the scrub.
  - Python `scrub()` plus the `ScrubProgress`, `ScrubIssue` and `ScrubCursor` stubs; README updated.
- **Deviations from the plan:**
  - CRC32 (IEEE, via the existing `crc32fast`, which uses the ARM CRC and x86 PCLMUL instructions) instead of CRC32C, to avoid a new dependency.
  - The sidecar covers `store_state.json` and `payloads.bin` as well as the two vector files, so `scrub()` covers the whole generation.
  - The sidecar is computed by reading the files back sequentially after writing them, rather than hashing inside each writer. That is simpler and leaves the writers untouched.
- **Measured:** hashing 272 MB takes 15 ms (17.7 GB/s), against a 142 ms checkpoint for 100k × 768d with 200 B payloads on the M5, so about 10% overhead.
- **Tests:**
  - `rust/tests/component_store_checksums.rs` (8 tests): every single-bit flip in all four generation files is detected; vector bit rot that passes the structural check is caught and located (block 2, with its byte offset); scrubbing in one-block steps visits each block exactly once; zero and unlimited budgets; restart after checkpoint; compaction writes a sidecar; a past-end cursor; resized or missing files are reported while the rest is still scrubbed; generations without a sidecar stay unchecked until the next checkpoint; 9 kinds of damaged sidecar; a stray uncovered file; in-memory and never-checkpointed stores.
  - One Python test.
  - Rust tests pass 100/100, Python 128/128, clippy, mypy and fmt are clean, and new-code coverage was checked.
- **Review notes:**
  - Read-back hashing reads from the page cache, so it confirms what the OS holds rather than what physically reached the disk. Later `verify()` / `scrub()` runs are what catch media rot.
  - `scrub()` does not re-check WAL frames; use `verify()` for that. WAL frames are already checked one by one whenever the WAL is replayed.
- **Next:** step 3 (cursor pagination + vector export). Executor: me. It needs an exact-vector read path (`ExactStore`) in `store.rs` / `engine.rs` and has to stay sound across compaction.
