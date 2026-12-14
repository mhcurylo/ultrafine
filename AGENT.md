# `AGENT.md` — Operational Guide for Coding Agents

This file gives coding agents everything needed to navigate, modify, test, and verify `/Users/mika/twerk/ultrafine` safely without drifting or hitting known toolchain traps.

---
# 1. Personality:
- **Be calm, clear, and critical of our ideas.** Do not validate overstatements, half-baked definitions, grandiose framing, or shaky algebra uncritically.
- **Check sources and prior art first.** Always verify whether what we are doing has already been done in db engineering, formal verification, order theory, numerical analysis, or quantized ML. If it already exists, and usually it does, state plainly what to copy/adapt, what to cite, and what to avoid.

# 2. Principles

1. **Integers are the source of truth.** Floats only where they can weaken pruning, never where they can change an answer (D-022).
2. **Every pruning trick has an integer bound**, proved zero-axiom in Lean and differentially tested against `ultrafine-guard` (D-002, D-011).
3. **Measure before building.** Research items carry a cheap kill test run first (D-014).
4. **No background threads** until a benchmark demands them (D-026).
5. **Performance over coverage** (D-028).

---

## 3. Repository & Crate Layout

- **Cargo workspace ([`Cargo.toml`](Cargo.toml)):**
  - `rust/` — `ultrafine-vec` (`rlib` + `cdylib` PyO3 extension via `python` feature)
  - `crates/rig-ultrafine/` — Rig integration (`InsertDocuments`, `VectorStoreIndex`)
  - `xtask/` — verification orchestrator (`cargo xtask ...`, aliased in `.cargo/config.toml`)
- **Formal verification:**
  - `lean/` — Lean 4.36.0 zero-axiom proofs and the `ultrafine-guard` binary (`Main.lean`):
    `Ultrafine/Arith` (shared `Nat`/`Int` lemmas), `Ultrafine/Guard` (engine soundness),
    `Ultrafine/Wal` (replay model), `Ultrafine/Blur` (the `blurLt` toy model), `AxiomCheck.lean`
- **Python package & tests:**
  - `rust/python/ultrafine_vec/` — Python exports, `rag.py`, `integrations/{langchain,llamaindex,mem0}.py`
  - `rust/tests/` — Rust integration tests (`*.rs`), Python component & contract tests (`test_*.py`), checked-in `fixtures/scifact_mini_bge.*`
- **Tooling & virtualenvs (repo-local):**
  - `.tools/bin/{cargo-nextest,cargo-llvm-cov}`
  - `.venv-test/` — Python 3.12 test env synced from `rust/uv.lock` by `mise run venv` (groups `test`, `real-embed`, `local-st`: `maturin`, `mypy`, `pytest*`, `langchain-*`, `llama-index-core`, `mem0ai`, `fastembed`, `sentence-transformers`). Also runs `--local-st`.
  - `bench/.venv/` — benchmark env synced from `bench/uv.lock` by `mise run bench-venv` (competitors, `h5py`, `matplotlib`, and the `embed` group: `torch`, `transformers`, `sentence-transformers`). Use it for every `bench/*.py`.
  - `mise run develop` rebuilds `ultrafine_vec` into both after Rust changes; `mise run lock` re-resolves both lockfiles. Never `pip install` into either venv: add the dependency to the matching `pyproject.toml` and lock.
  - `mise.toml` — pins `uv`, defines the tasks above, and adds `.tools/bin` and `~/.elan/bin` to `PATH`

---

## 4. Hard Guardrails

1. **Zero-Axiom Lean 4 Policy:** Never introduce `propext`, `Quot.sound`, `Classical.choice`, `Real`, `Lean.ofReduceBool`, or Mathlib in `lean/`. `lake --dir lean env lean lean/AxiomCheck.lean` must report `>= 199` clean symbols and zero `depends on axioms`.
2. **Strict typing:** `mypy --strict` (config `rust/pyproject.toml`, `strict = true`) must pass on `rust/python/ultrafine_vec` and `rust/tests`; `cargo xtask verify` runs it. `# type: ignore[code]` only with an exact code, for arguments that are invalid on purpose inside `pytest.raises`. `_native.pyi` covers every public native member (`tests/test_typing_packaging.py`).
3. **No global installs or dotfile edits:** Never run `brew install`, global `pip install`, or edit `~/.zshrc`, `~/.tmux.conf`, `~/.config/nvim`, `~/.config/mise/config.toml`. Keep all tools repo-local.
4. **No `Makefile` / `justfile` at repo root:** Use `cargo xtask` exclusively.
5. **Optional extras isolation:** Keep `rust/pyproject.toml` core `dependencies = ["numpy>=1.26"]` only. Keep `langchain-core`, `llama-index-core`, and `mem0ai` under `[project.optional-dependencies]`.
6. **`.fastembed_cache/`:** Never commit model weights (`**/.fastembed_cache/` is in `.gitignore`).

---

## 5. Verified Commands & Sandbox Notes

Commands using `~/.elan/bin` (`lake`/`lean`), `.venv-test` / `bench/.venv` (`uv` Python symlinks in `~/.local/share/uv`), or network crate/model fetches need `BypassSandbox: true`.

```sh
# Format + Clippy
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# Standard fast gate (~15s)
cargo xtask verify

# Full coverage gate (Lean + Rust llvm-cov + Python pytest --cov-branch)
cargo xtask verify --coverage

# Exact uncovered Rust lines per file
PATH="$PWD/.tools/bin:$PATH" .tools/bin/cargo-llvm-cov llvm-cov nextest --workspace --ignore-filename-regex "xtask/" --show-missing-lines

# Rig real-embed test (requires network/cache for HF FastEmbed)
PATH="$PWD/.tools/bin:$PATH" cargo nextest run -p rig-ultrafine --features real-embed --status-level pass

# Full pre-release gate (adds real_embed, wheel_e2e, cargo package/publish dry-run, local_st)
cargo xtask verify --full --local-st

# BEIR quality parity
.venv-test/bin/python bench/run_beir_parity.py --datasets scifact nfcorpus
```

---

## 6. Testing Discipline & Coverage Standard

- **Component-first, zero mocks by default:** Drive coverage through real `VerifiedIndex` / `VerifiedStore` instances, real `mmap`/tempdirs, real PyO3 wheels, and real upstream adapter classes over `scifact_mini_bge`.
- **Two narrow exceptions:**
  1. Pure integer/SIMD boundary unit tests (`simd_parity.rs`).
  2. Fault injection strictly for impossible/external failures (e.g., `FailingTransport` for `VectorStoreError::EmbeddingError`, hostile/corrupted disk files in `component_persistence.rs`).
- **Coverage target:** `>= 99%` Rust line coverage and `100%` Python statement+branch coverage (`--fail-under-lines 99` / `--cov-fail-under=99` enforced in `xtask verify --coverage`).
- **Markers:**
  - `@pytest.mark.real_embed` — real ONNX `FastEmbed` inference (run by `--full`).
  - `@pytest.mark.local_st` — isolated in `rust/tests/test_local_st.py`, run by `--local-st` in `.venv-test`. Do not put `@pytest.mark.local_st` inside files that import `langchain_core`/`llama_index`/`mem0`.

---

## 7. Rust Coding Standards & Performance Rules

- **Hot-path zero-allocation discipline (`engine.rs`, `store.rs`, `simd.rs`):**
  - Never allocate temporary `Vec`s inside `score_doc_tracked`, `score_candidates_into`, `StreamingTopK::push`, `search_indexed_i16`, `prepare_unit_*`, or unfiltered `VerifiedStore::search`.
  - Keep vertical `UFV3` tile geometry (`TILE_DOCS = 16`, `SUBTILE_DOCS = 4`, `QUADS_PER_BLOCK = 8`) aligned and keep `.as_chunks::<BLOCK_SIZE>().0` in horizontal kernels so LLVM eliminates bounds checks.
  - Keep unfiltered `VerifiedStore::candidate_slots` returning `None` (zero `Vec<usize>` allocation) and use `VerifiedIndex::search_padded_i16_unchecked` so `Metric::Cosine` skips `validate_allowed_ids` bitset allocation.
  - Keep `PersistedStoreStateRef<'a>` zero-clone serialization in `StoreInner::save_to_dir`.
  - **Do not apply style refactors (trait objects, dynamic dispatch, extra cloning) if they risk hurting inner-loop throughput.**
- **Rust 1.100 Clippy lints:** Prefer `.as_chunks::<N>().0.iter()` over `chunks_exact` and `.is_multiple_of(...)` over `% == 0`.
- **Attributes & error hygiene:** Keep `#[must_use]` on pure getters/functions. Zero panics/unwraps on user-supplied dimensions, buffers, IDs, JSON filters, or disk files — always return `UltrafineError`.
- **`rig-core` specifics:** `VectorStoreError` is 176 bytes, so `crates/rig-ultrafine/src/lib.rs` uses `#![allow(clippy::result_large_err)]`. Keep `#[cfg(feature = "real-embed")] pub use rig_fastembed;` so `--features real-embed` triggers zero `unused_dependencies` warnings.
- **macOS `0`-byte `mmap` trap:** `Mmap::map` returns `EINVAL` on 0-byte files on macOS; `VerifiedIndex` always uses `ExactStore::Memory(Vec::new())` when `n_docs == 0`.
- **In-place `save` / `compact`:** Never truncate an active `mmap` backing file in place. Write to temp sibling + `sync_all()` + `fs::rename`, and `drop(old_idx)` before replacing on disk during `compact()`.

---

## 8. Writing (comments and docs)

1. A comment states what the code cannot show: an invariant, a bound, a reason, a hazard.
2. No history. No roadmap or decision tags, no "now", "new", "previously". History lives in git and `DECISIONS.md`.
3. No selling. No bold for emphasis, no "blazing", "robust", "seamless".
4. Public API docs say what holds: inputs, outputs, errors, guarantees.
5. Precise language. Name the exact quantity, type, unit and condition ("exact relative to INT16 brute force", not "exact"; "p50 over 1k queries, 4 P cores", not "fast").
6. Shorter wins. Delete a sentence that the reader would not miss.
