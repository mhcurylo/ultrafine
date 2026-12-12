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
| 2 | **Block checksums for vectors** | `checksums.bin` per generation: CRC32C per 64 KiB block of `index.ufv` / `exact_i16.bin`, written at checkpoint; `verify()` uses it; budgeted, resumable `scrub()` on a read-only handle. | Bit-flip in any block detected; old generations without the sidecar report "unchecked". | ⏳ |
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
