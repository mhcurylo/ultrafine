# `FEATURES.md` — Developed Features (`v0.1.0` → `v0.2.0`)

Complete inventory of implemented capabilities in `ultrafine-vec` and `rig-ultrafine`.

---

## 1. Core Certified Vector Engine (`rust/src/{engine,simd,error}.rs`)

- **Quantized + Exact Hybrid Architecture (`VerifiedIndex`):**
  - Reference `i16` fixed-point vectors (`S_REF = 32767`, zero overflow).
  - Asymmetric block-32 `INT8` codes (`u8` codes, `i16` zero-point, `u16` step) + **1** whole-vector integer `L2` residual norm (`R_i = ceilsqrt(||d_ref - d_hat||_2^2)`).
  - Exact fallback storage via `ExactStore::{Memory, Mmap, MmapPlusDelta}` (safe 0-doc handling without `mmap` `EINVAL`).
- **SIMD Integer Kernels (`simd.rs`):**
  - `aarch64` NEON (`vmull_s16`/`vmlal_s16` widening `i16 × u8 → i32`, `vmull_s16`/`vpadalq_s32` for `i16 × i16 → i64`).
  - Runtime-detected `x86_64` AVX-512BW (`_mm512_maddubs_epi16`, `_mm512_madd_epi16`) and AVX2 (`_mm256_cvtepu8_epi16`, `_mm256_madd_epi16`) kernels with 4× unrolled `score_doc_blocks`, parallel reduction, and `vpmuldq` (`_mm256_mul_epi32`); verified natively on `ubuntu-latest` `x86_64` CI (`cargo xtask verify` + `divan` microbenchmarks) and locally on ARM64 NEON.
  - Portable scalar fallback verified bit-for-bit against NEON/AVX-512BW/AVX2 and Lean 4.
- **Arbitrary Dimension Support (`F1`):**
  - Accepts any `logical_dim >= 1` via transparent zero-padding to `padded_dim = logical_dim.next_multiple_of(32)` (mathematically preserves `Cosine`, `Dot`, and `L2`).
- **Binary Persistence (`UFV2` & `UFV1`):**
  - Atomic `save()` via sibling temp file + `sync_all()` + `fs::rename`, handling in-place saves on active `mmap`.
  - `load()` reads both `UFV2` (40-byte header) and legacy `UFV1` (36-byte header), validating magic, version, dims, `BLOCK_SIZE`, `S_REF`, non-zero steps, exact byte lengths, and `exact_i16.bin` size.
- **Typed Error API (`F2`, `UltrafineError`):**
  - Eliminates user-input `assert!` panics (`InvalidDim`, `DimMismatch`, `BufferLengthMismatch`, `MaskLengthMismatch`, `OutOfBoundsId`, `DuplicateAllowedId`, `NonFiniteVector`, `CorruptIndex`, `FilterError`, `CollectionError`, `InvalidParameter`, `Io`).
- **Search Modes & Certification:**
  - Unfiltered, ID-allowlist (`search_filtered_*`), boolean mask (`search_filtered_mask_f32`), `ordered` vs zero-read `W_sure` (`ordered=false`), automatic Rayon parallelism (`m >= 8192`), `f32`/`f64`/`i16` inputs, and exact `i16` Maximal Marginal Relevance (`search_mmr_*`).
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

- **Lean 4 Zero-Axiom Kernel (`lean/`):** 109 clean symbols in `AxiomCheck.lean` (87 core guardrail symbols + 22 logical `WalModel` WAL/compaction theorems; zero `propext`, `Quot.sound`, `Classical.choice`, `Real`, Mathlib) + `ultrafine-guard` (`25/25` self-test + Rust↔Lean bit-for-bit differential test suite).
- **Workspace Runner (`xtask/`):** `cargo xtask verify [--coverage] [--full] [--local-st]` enforcing `rustfmt`, `clippy -D warnings`, Lean 4 zero-axiom check (`>= 109` symbols), `cargo nextest` / `cargo-llvm-cov` (`--fail-under-lines 99`), `maturin develop --release`, `pytest --cov-branch` (`--cov-fail-under=99`), `real_embed` (`FastEmbed`), isolated `wheel-e2e`, `cargo package --list`, `cargo publish --dry-run`, and `local_st` (`sentence-transformers`).
- **BEIR Parity (`bench/run_beir_parity.py`):** Verified 100.00% Top-10 fidelity and 0 false-safe certificates on `scifact` and `nfcorpus`.
- **CI Matrix (`.github/workflows/ci.yml`):** Native Linux `x86_64` verification (`ubuntu-latest` running `cargo xtask verify` + `divan` microbenchmarks on `main` pushes).

---

## 6. Out of Scope in `v0.2.0`

- GPU / Metal Pass-1 compute shaders for multi-million+ corpora (deferred to `v0.3+` if needed).
- Distributed clustering, replication, and WAL crash recovery (only atomic whole-file snapshot persistence in `v0.2.0`).
- Sparse / lexical BM25 hybrid retrieval (only dense retrieval is in `v0.2.0`).

---

## 7. `v0.3.0` Progress & Planned Roadmap

### `v0.3.0` — PR 1: Storage Foundation & Zero-Axiom Logical WAL *(Implemented)*
- **Zero-Axiom Lean 4 Logical WAL Model (`lean/Ultrafine/WalModel.lean`):** Pure list-folding state machine proving checkpoint homomorphism (`checkpoint_sound`), crash-prefix determinism (`crash_prefix_split` / `crash_prefix_sound`), and compaction soundness (`compact_preserves_live`, `compact_no_tombstones`), exposed via `ultrafine-guard --mode wal-replay` for Rust↔Lean differential testing.
- **OS-Level Multi-Process File Locking:** Exclusive writer lock on `persist_dir/.lock` via `std::fs::File::try_lock()` (mapping contention to `UltrafineError::StoreLocked`, released automatically on `Drop` / `close()`).
- **Append-Only Binary WAL (`UFW1`):** Self-delimiting little-endian frames (`body_len`, `op_tag`, `seq`, `payload`, `crc32fast` checksum) with configurable `FsyncPolicy::{EveryOp, Batched { max_ops }, None}`.
- **Atomic Manifest Checkpointing:** Immutable generation directories (`gen_000001/` + `wal_000001.bin`) swapped atomically via `manifest.json.tmp` → `sync_all()` → `rename` → directory `sync_all()`, with auto-checkpoint thresholds (`wal_max_bytes`, `wal_max_ops`), torn-tail WAL crash truncation recovery, and transparent upgrade from legacy `v0.2.0` root files.
- **Verification Gate:** `>= 99%` Rust line coverage and `>= 99%` Python statement/branch coverage enforced in `cargo xtask verify --coverage`, backed by crash-truncation `proptest`, mid-checkpoint crash recovery, lock contention, and Lean differential component tests.

### `v0.3.0` — PR 2: Disk-Backed Payloads & Streaming Compaction *(Implemented)*
- **Disk-Backed Payload Log (`rust/src/payload.rs`, `UFP1` `payloads.bin`):** Append-only `crc32fast`-framed payload log paired with an in-RAM `PayloadSpan` (`offset`, `len`) slot table, compacted in lockstep with `UFV2` / `exact_i16.bin` under the single `manifest.json` + `UFW1` WAL commit domain (eliminating `Vec<serde_json::Value>` RAM bloat in RAG workloads, reading/deserializing payloads only for the final Top-$k$ hits or unindexed filters, and streaming untouched frames raw between generations).
- **Streaming Compaction (`VerifiedIndex::compact_streaming_to_dir` / `compact_in_memory`):** Copies compressed `INT8` codes/params directly (zero re-quantization) and streams live `exact_i16` vectors into `gen_<N+1>/exact_i16.bin` with `O(padded_dim)` exact-vector RAM, plus configurable `auto_compact_tombstone_ratio` (`StoreConfig` & Python kwargs).
- **Hot-Path Cleanup:** Immediate payload reclamation on `tombstone_slot` and direct `id_to_slot` / `doc_id_to_slots` candidate resolution in `VerifiedStore::candidate_slots` (`O(|allowed|)` instead of full-table scans).

### `v0.3.0` — PR 3: Opt-In Metadata Indexes & Store Ergonomics *(Implemented)*
- **Opt-In Per-Field Payload Indexes (`rust/src/meta_index.rs`):** `roaring::RoaringBitmap` compressed bitsets for keyword/array/empty predicates (`Eq`, `Ne`, `In`, `Nin`, `Any`, `All`, `IsEmpty`, `Wildcard`) paired with sorted `BTreeMap` range indexes (`Integer`, `Float`, `Bool`, `Datetime`) using sound 3-valued (`definite` / `uncertain`) evaluation, in-RAM slot remapping across `compact()`, WAL replay recovery, and differential `proptest` verification against brute-force `FilterExpr::matches`.
- **Store Ergonomics & Observability:** `patch_payload` (strict deep JSON object merge persisted via WAL), `count(filter?)` (zero-disk-read indexed bitmap cardinality), `stats()` (live/tombstone ratio, WAL bytes/ops, quantized/exact/payload footprint, schema, and atomic cumulative pruning telemetry), and lock-friendly `snapshot()` export (`VerifiedStore`, Python `_native`).

### `v0.4.0+` — Research & Scale Backlog (Parked)
- **PCA Progressive Prefix Pruning:** PDX-style vertical prefix/suffix layout with exact Cauchy–Schwarz tail bounds over rotated `INT16` references.
- **3-Stage `INT4 → INT8 → INT16` Cascade:** Hierarchical pass-1 `INT4` filtering into `INT8` interval pruning on wide-margin high-dimensional corpora.
- **Hybrid Lexical (BM25) + Dense Retrieval:** Embedded sparse + dense Reciprocal Rank Fusion (RRF) for exact identifier/keyword recall alongside dense semantics.
- **End-to-End `x86_64` Macro-Benchmarks:** Full `100k–1M` corpus head-to-head runs vs. FAISS, Qdrant, and USearch on Linux `x86_64` hardware.
