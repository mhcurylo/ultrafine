# `FEATURES.md` — Developed Features & Roadmap (`v0.1.0` → `v0.4.0`)

Complete inventory of implemented capabilities in `ultrafine-vec` and `rig-ultrafine`.

---

## 1. Core Certified Vector Engine (`rust/src/{engine,simd,error}.rs`)

- **Quantized + Exact Hybrid Architecture (`VerifiedIndex`, `UFV3`):**
  - Reference `i16` fixed-point vectors (`S_REF = 32767`, zero overflow).
  - Asymmetric block-32 `INT8` codes stored in vertical micro-block tiles (`TILE_DOCS = 16`, `SUBTILE_DOCS = 4`, `QUADS_PER_BLOCK = 8` 4-dim-interleaved lanes, shifted `u8 = q + 128` codes stored as `i8` for signed `vdotq_s32` / `_mm512_dpbusd_epi32`), `i16` zero-points, `u16` steps, whole-vector exact integer `L2` residual norm (`R_i = ceilsqrt(||d_ref - d_hat||_2^2)`), and quantized approximation `L2` norm (`d_hat_l2`).
  - Zero-allocation `StreamingTopK` interval pruning (with Rayon `fold`/`reduce` survivor pruning for parallel scans) + Stage-1.5 exact-`q_i16` vertical refinement (`score_doc_in_tile_i16`) when coarse boundaries exceed `64` candidates.
  - Exact fallback storage via `ExactStore::{Memory, Mmap, MmapPlusDelta}` (safe 0-doc handling without `mmap` `EINVAL`).
- **SIMD Integer Kernels (`simd.rs`):**
  - `aarch64` NEON + DotProd vertical tiles (`vdotq_s32` `i8 × u8 → i32`, 4×16-doc tile/subtile kernels) alongside horizontal `i16 × u8 → i32` and `i16 × i16 → i64` paths.
  - Runtime-detected `x86_64` `AVX-512 VNNI` (`_mm512_dpbusd_epi32` requiring `avx512vl`), `AVX-512BW` (`_mm512_maddubs_epi16`, `_mm512_madd_epi16`), and `AVX2` (`_mm256_cvtepi8_epi16`/`_mm256_cvtepu8_epi16`, `_mm256_madd_epi16`) vertical & horizontal kernels; verified with `cargo clippy --target x86_64-unknown-linux-gnu`.
  - Portable scalar fallback verified bit-for-bit against NEON/AVX-512/AVX2 and Lean 4.
- **Arbitrary Dimension Support (`F1`):**
  - Accepts any `logical_dim >= 1` via transparent zero-padding to `padded_dim = logical_dim.next_multiple_of(32)` (mathematically preserves `Cosine`, `Dot`, and `L2`).
- **Binary Persistence (`UFV3`, `UFV2`, `UFV1`):**
  - Atomic `save()` writes `UFV3` vertical tile layout via sibling temp file + `sync_all()` + `fs::rename`, handling in-place saves on active `mmap`.
  - `load()` reads `UFV3` natively and transparently repacks legacy `UFV2` (40-byte header) and `UFV1` (36-byte header) indexes into `UFV3` on load, validating magic, version, dims, `BLOCK_SIZE`, `S_REF`, non-zero steps, exact byte lengths, and `exact_i16.bin` size.
- **Typed Error API (`F2`, `UltrafineError`):**
  - Eliminates user-input `assert!` panics (`InvalidDim`, `DimMismatch`, `BufferLengthMismatch`, `MaskLengthMismatch`, `OutOfBoundsId`, `DuplicateAllowedId`, `NonFiniteVector`, `CorruptIndex`, `FilterError`, `CollectionError`, `InvalidParameter`, `Io`).
- **Search Modes & Certification:**
  - Unfiltered, ID-allowlist (`search_filtered_*`), boolean mask (`search_filtered_mask_f32`), always ranked with exact scores (sure winners are read too), automatic Rayon parallelism (`m >= 8192`), `f32`/`f64`/`i16` inputs, and exact `i16` Maximal Marginal Relevance (`search_mmr_*`).
  - Every search emits a `SearchCertificate` (`k`, `total_docs`, `sure_winners_count`, `boundary_rescore_count`, `exact_reads_performed`, `pruned_count`, `certified_zero_read`, `tau`, `sigma`).

---

## 2. Unified Mutable `VerifiedStore` & `StoreManager` (`rust/src/store.rs`)

- **String IDs & Parent Document Grouping (`F3`, `F9`):**
  - External `String` IDs (auto-UUIDv4 if omitted) mapped bijectively to internal slots (`id_to_slot` / `slot_to_id`).
  - Optional `doc_id` 1:N parent index (`doc_id_to_slots`) for cascade delete (`delete_by_doc_id`) and max-score deduplication (`dedup_by_doc_id`).
  - Arbitrary JSON metadata payloads (`serde_json::Value`).
- **Mutable Lifecycle (`F4`):**
  - Thread-safe `RwLock` (`Send + Sync`).
  - `upsert` / `upsert_f64` (atomic dim/vector validation before mutation; idempotent overwrite via tombstoning old slot + `MmapPlusDelta` append).
  - Strict no-upsert `update(id, vector?, payload?) -> bool` (returns `false` for missing or deleted IDs; never creates or resurrects).
  - `delete` (silent on missing), `delete_by_doc_id`, `delete_by_filter`, `get`, `get_many`, `list(filter, limit)`, `clear`, and `compact()` (reclaims tombstones and rewrites contiguous `mmap` index).
- **Metrics, Normalization & Thresholds (`F6`, `F7`):**
  - `Metric::{Cosine, Dot, L2}` (Cosine auto-L2-normalizes; Dot & L2 scale and certify via `certify_topk_scores` + stored `doc_norms`).
  - Both canonical higher-is-better `score` (`Cosine`: `[0, 1]`, `L2`: `1 / (1 + dist)`, `Dot`: raw inner product) and `raw_score` (`Cosine`: `[-1, 1]`, `L2`: Euclidean distance, `Dot`: raw inner product).
  - Optional `score_threshold` (`threshold_on_raw` selectable; no implicit default threshold), `search_batch`, and `search_mmr`.
- **Persistence & Multi-Collection Management (`F8`):**
  - Zero-clone `PersistedStoreStateRef` JSON serialization + `VerifiedIndex::save`.
  - `open_or_create`, `auto_persist`, and `StoreManager` (`open`, `create_collection`, `get_collection`, `list_collections`, `delete_collection`, `collection_info`, `reset_collection`).

---

## 3. Unified Metadata Filter AST (`rust/src/filter.rs`, `F5`)

- Recursive JSON-deserializable `FilterExpr` supporting:
  - **14 leaf operators:** `Eq`, `Ne`, `Gt`, `Gte`, `Lt`, `Lte`, `In`, `Nin`, `Contains`, `IContains`, `Any`, `All`, `IsEmpty`, `Wildcard`.
  - **Boolean combinators:** `And`, `Or`, `Not`.
- Dotted nested field lookup (`"nested.key"`).
- Exact missing-key semantics: `Ne` and `Nin` return `true` on missing key; `IsEmpty` matches `missing | null | "" | [] | {}`; all other leaf operators return `false`.
- Built-in ISO-8601 date/datetime parser (`YYYY-MM-DD[T| ][HH:MM[:SS[.frac]]][Z|±HH[:MM]]` to UTC nanoseconds since epoch) for cross-timezone chronological comparisons.

---

## 4. Python Bindings & Consumer Integrations (`F10`)

- **Python Native (`rust/src/py.rs`, `rust/python/ultrafine_vec/`):**
  - GIL-releasing (`py.allow_threads`) PyO3 bindings for `VerifiedIndex`, `VerifiedStore`, and `SearchCertificate` with zero-copy C-contiguous NumPy array support and `UltrafineRAGStore` (`rag.py`).
  - Core wheel dependency strictly `numpy>=1.26`; framework dependencies isolated under `[project.optional-dependencies]`.
- **LangChain (`ultrafine_vec.integrations.langchain`):**
  - `UltrafineRetriever(BaseRetriever)` — passes 4/4 upstream `RetrieversIntegrationTests`.
  - `UltrafineVectorStore(VectorStore)` — sync + async, MMR, `similarity_search_with_score`, `similarity_search_with_relevance_scores` strictly in `[0, 1]` with zero warnings, dict/`FilterExpr`/callable filters, `save`/`load`, `as_retriever()`, passes 24/24 upstream `VectorStoreIntegrationTests`.
- **LlamaIndex (`ultrafine_vec.integrations.llamaindex`):**
  - `UltrafineLlamaIndexVectorStore(BasePydanticVectorStore)` (`stores_text=True`, `flat_metadata=False`) translating recursive `MetadataFilters` (`AND`/`OR`/`NOT`) and all 14 `FilterOperator`s, `DEFAULT` & `MMR`, `node_ids` & `doc_ids`, 1:N `ref_doc_id` delete cascade, `persist`/`from_persist_path`/`from_persist_dir`, async methods, and `VectorStoreIndex.from_vector_store(...).as_retriever()`.
- **Mem0 (`ultrafine_vec.integrations.mem0`):**
  - `UltrafineMem0VectorStore(VectorStoreBase)` with `OutputData`, `threading.RLock`, all 11 abstract methods + native `search_batch`, strict no-upsert `update -> bool`, auto-persist directory collections, full enhanced filter dict (`AND`/`$and`, `OR`/`$or`, `NOT`/`$not`, scalar `eq`, list `in`, `*`, range dicts with ISO-8601 dates, mixed-operator validation), and Mem0 `[0, 1]` score normalization (`cosine`, `euclidean`, `inner_product`).
- **Rig (`crates/rig-ultrafine`):**
  - `UltrafineVectorStore` implementing `InsertDocuments` (`f64` vectors, 1:N `doc_id` replacement) and `VectorStoreIndex<Filter = Filter<Value>>` (automatically unlocking `rig-core` blanket `Tool`, `DynamicSearchFilter`, and `RetrieveAdapter`), `SamplesOutOfRange` check, raw/L2 threshold filtering, max-score dedup, persistence (`open_or_create`/`save`/`load`), and optional `real-embed` (`rig-fastembed`).

---

## 5. Formal Verification, Workspace Tooling & Quality Gates (`F11`)

- **Lean 4 Zero-Axiom Kernel (`lean/`):** 122 clean symbols in `AxiomCheck.lean` (87 core guardrail symbols + 29 logical `WalModel` WAL/compaction theorems + 6 `VerticalGuardrail` shifted `i8 × u8` query+doc error theorems; zero `propext`, `Quot.sound`, `Classical.choice`, `Real`, Mathlib) + `ultrafine-guard` (`31/31` self-test + Rust↔Lean bit-for-bit differential test suite).
- **Workspace Runner (`xtask/`):** `cargo xtask verify [--coverage] [--full] [--local-st]` enforcing `rustfmt`, `clippy -D warnings`, Lean 4 zero-axiom check (`>= 115` symbols), `cargo nextest` / `cargo-llvm-cov` (`--fail-under-lines 99`), `maturin develop --release`, `pytest --cov-branch` (`--cov-fail-under=99`), `real_embed` (`FastEmbed`), isolated `wheel-e2e`, `cargo package --list`, `cargo publish --dry-run`, and `local_st` (`sentence-transformers`).
- **BEIR Parity (`bench/run_beir_parity.py`):** Verified 100.00% Top-10 fidelity and 0 false-safe certificates on `scifact` and `nfcorpus`.
- **CI Matrix (`.github/workflows/ci.yml`):** Native Linux `x86_64` verification (`ubuntu-latest` running `cargo xtask verify` + `divan` microbenchmarks on `main` pushes).

---

## 6. Out of Scope in `v0.3.0`

- GPU / Metal Pass-1 compute shaders for multi-million+ corpora (deferred to `v0.4+` if needed).
- Distributed clustering and replication (single-node embedded store with exclusive `DirLock` in `v0.3.0`).
- Sparse / lexical BM25 hybrid retrieval (deferred to `v0.5.0+`).

---

## 7. Consolidated Roadmap (`v0.3.0` Complete → `v0.4.0` → `v0.5.0+`)

### `v0.3.0` — PR 1: Storage Foundation & Zero-Axiom Logical WAL *(Implemented)*
- **Zero-Axiom Lean 4 Logical WAL Model (`lean/Ultrafine/WalModel.lean`):** Pure list-folding state machine proving checkpoint homomorphism (`checkpoint_sound`), crash-prefix determinism (`crash_prefix_split` / `crash_prefix_sound`), compaction soundness (`compact_preserves_live`, `compact_no_tombstones`), payload-only updates (`lookup_applyOp_updatePayload`, `updatePayload_absent_noop`), and clear semantics (`clear_resets`) over the full Rust `WalOp` set (`Upsert`, `Delete`, `UpdatePayload`, `Clear`), exposed via `ultrafine-guard --mode wal-replay` for Rust↔Lean differential testing.
- **OS-Level Multi-Process File Locking:** Exclusive writer lock on `persist_dir/.lock` via `std::fs::File::try_lock()` (mapping contention to `UltrafineError::StoreLocked`, released automatically on `Drop` / `close()`).
- **Append-Only Binary WAL (`UFW1`):** Self-delimiting little-endian frames (`body_len`, `op_tag`, `seq`, `payload`, `crc32fast` checksum) with single-buffer framing (`encode_frame_into`), batch group commit (`WalWriter::append_batch`), and configurable `FsyncPolicy::{EveryOp, GroupCommit, Batched { max_ops, max_ms }, None}` (roadmap 14: group commit shares one sync among concurrent writers outside the store lock; each call's frames are crash-atomic via a call-end flag; any failed WAL sync or checkpoint poisons the handle) (`5_wal_durability` `divan` microbenchmarks in `rust/benches/microbench.rs`).
- **Atomic Manifest Checkpointing:** Immutable generation directories (`gen_000001/` + `wal_000001.bin`) swapped atomically via `manifest.json.tmp` → `sync_all()` → `rename` → directory `sync_all()`, with auto-checkpoint thresholds (`wal_max_bytes`, `wal_max_ops`), torn-tail WAL crash truncation recovery, and transparent upgrade from legacy `v0.2.0` root files.
- **Verification Gate:** `>= 99%` Rust line coverage and `>= 99%` Python statement/branch coverage enforced in `cargo xtask verify --coverage`, backed by crash-truncation `proptest`, mid-checkpoint crash recovery, lock contention, and Lean differential component tests.

### `v0.3.0` — PR 2: Disk-Backed Payloads & Streaming Compaction *(Implemented)*
- **Disk-Backed Payload Log (`rust/src/payload.rs`, `UFP1` `payloads.bin`):** Append-only `crc32fast`-framed payload log paired with an in-RAM `PayloadSpan` (`offset`, `len`) slot table, compacted in lockstep with `UFV2` / `exact_i16.bin` under the single `manifest.json` + `UFW1` WAL commit domain (eliminating `Vec<serde_json::Value>` RAM bloat in RAG workloads, reading/deserializing payloads only for the final Top-$k$ hits or unindexed filters, and streaming untouched frames raw between generations).
- **Streaming Compaction (`VerifiedIndex::compact_streaming_to_dir` / `compact_in_memory`):** Copies compressed `INT8` codes/params directly (zero re-quantization) and streams live `exact_i16` vectors into `gen_<N+1>/exact_i16.bin` with `O(padded_dim)` exact-vector RAM, plus configurable `auto_compact_tombstone_ratio` (`StoreConfig` & Python kwargs).
- **Hot-Path Cleanup:** Immediate payload reclamation on `tombstone_slot` and direct `id_to_slot` / `doc_id_to_slots` candidate resolution in `VerifiedStore::candidate_slots` (`O(|allowed|)` instead of full-table scans).

### `v0.3.0` — PR 3: Opt-In Metadata Indexes, Ergonomics & Benchmarks *(Implemented)*
- **Opt-In Per-Field Payload Indexes (`rust/src/meta_index.rs`):** `roaring::RoaringBitmap` compressed bitsets for keyword/array/empty predicates (`Eq`, `Ne`, `In`, `Nin`, `Any`, `All`, `IsEmpty`, `Wildcard`) paired with sorted `BTreeMap` range indexes (`Integer`, `Float`, `Bool`, `Datetime`) using sound 3-valued (`definite` / `uncertain`) evaluation, in-RAM slot remapping across `compact()`, WAL replay recovery, and differential `proptest` verification against brute-force `FilterExpr::matches`. Refreshed `100k × 768d` compound filter cliff (`bench/bench_standalone_systems.py`) achieves **3.1×–16.7×** speedup over `v0.2.0` (`0.102–1.158 ms`), overtaking `Qdrant 1.20` across `0.1%–25%` selectivity (`667×` median speedup on `x86_64` `4_meta_index_filter`).
- **Store Ergonomics & Observability:** `patch_payload` (strict deep JSON object merge persisted via WAL), `count(filter?)` (zero-disk-read indexed bitmap cardinality), `stats()` (live/tombstone ratio, WAL bytes/ops, quantized/exact/payload footprint, schema, and atomic cumulative pruning telemetry), and lock-friendly `snapshot()` export (`VerifiedStore`, Python `_native`).
- **Rival Benchmarks:** Added `cwida/PDX` (`pdxearch` v0.5) head-to-head (`bench/bench_pdx_head_to_head.py`), confirming PDX's `1T` vertical/`UDOT` raw scan advantage (`5.9×–7.4×` on `SQ8` at `69%–89%` ExactSet@10) while `ultrafine` holds the `100%` exactness + `3.5×` lower RAM Pareto corner (`4.5×–6.2×` smaller than `PDX-F32`).

### `v0.4.0` — Kernel & Layout Performance Plan (Owning the `~1M–2M` Certified Embedded Sweet Spot)
1. **Tier A — Vertical Micro-Blocks (`UFV3`) + `SDOT`/`VPDPBUSD` (`i8 × u8`) Coarse Stage *(Implemented)*:**
   - Implemented `UFV3` transposed vertical micro-blocks (`TILE_DOCS = 16`, `SUBTILE_DOCS = 4`, `QUADS_PER_BLOCK = 8`), ARMv8.2 `vdotq_s32` (`SDOT`), `x86_64` `AVX-512 VNNI` (`_mm512_dpbusd_epi32`), `AVX2`, and scalar parity kernels, Stage-1.5 exact-`q_i16` vertical refinement, and zero-allocation `StreamingTopK` (with `fold`/`reduce` pruning) in `engine.rs`/`store.rs` plus `d_hat_l2` & `StoreInner::max_doc_norm`.
   - Proved shifted `i8 × u8` query+doc quantization Cauchy–Schwarz bound cleanly in `lean/Ultrafine/VerticalGuardrail.lean` (**115** zero-axiom Lean symbols), passing `cargo xtask verify --coverage` (**99.07%** Rust line / **100.00%** Python stmt+branch coverage).
   - Verified pre-`fold`/`reduce` release wheel on Apple M5: **1.92×–2.15×** `1T` speedups across `scifact_384d` (`0.033 ms`), `arxiv_100k_768d` (`1.147 ms`), `dbpedia_100k_1536d` (`2.236 ms`), and `sift_1m_128d_l2` (`3.383 ms`; **`1.848 ms` @ 5T**, **2.75×** faster than `v0.3.0` 10T), while `100k × 768d` sparse filters stayed within `<= 10.5%` (`0.111 ms` @ 0.1%, `0.147 ms` @ 1%) and `10%–100%` improved `1.11×–1.88×`. (`10T` head-to-head rerun pending after `fold`/`reduce`.)
2. **Tier B — PCA Progressive Prefix Pruning *(~1.5–2 weeks)*:**
   - Split vectors into a contiguous prefix array (`r` dims, e.g., `128d`) and suffix array (`D - r` dims) in `UFV3`, storing 1 extra `u32` suffix residual norm `‖d_tail‖₂` (`+4 B/doc`) so deterministic Cauchy–Schwarz tail bounds prune candidates mid-vector with **zero false-safe** (unlike PDX's probabilistic `ADSampling`).
   - Route live `VerifiedStore` WAL inserts into an unrotated horizontal delta tail packed + PCA-refit on `compact()` (avoiding topic-drift degradation and documenting that exactness is relative to the rotated `INT16` reference).
3. **Optional / Gated — 3-Stage `INT4 → INT8 → INT16` Cascade:**
   - Hierarchical `INT4 → INT8 → INT16` cascade for wide-margin high-dim corpora (avoiding direct `INT4 → INT16` where `93.25%` pruning still triggers `6.7k–67k` `mmap` reads on tight margins).

### `v0.5.0+` — Retrieval & Platform Breadth
- **Hybrid Lexical (BM25) + Dense Retrieval:** ✅ exact sparse vectors (`search_sparse`: integer `u16` weights with one persisted collection scale, block-max pruned, equal to brute force; Lean `SparseGuardrail`). ✅ exact weighted Reciprocal Rank Fusion (`rrf_fuse`: exact fractions, ties by id, list-order independent; Lean `RrfOrder`).
- **End-to-End Linux `x86_64` Macro-Benchmarks:** Full `100k–1M` head-to-head runs vs. FAISS AVX-512, Qdrant, USearch, and `cwida/PDX` on Linux `x86_64` hardware.
- **Reduced-Lock Group-Commit WAL Path:** Decouple slow `sync_data()` calls from `StoreInner`'s `RwLock` if high-concurrency multi-writer workloads hit lock contention.
