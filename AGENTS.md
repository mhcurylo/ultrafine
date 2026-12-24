# AGENTS.md

Operational rules for coding agents working in this repository.

## 1. Personality

- **Be calm, clear, and critical of our ideas.** Do not validate overstatements, half-baked definitions, grandiose framing, or shaky algebra uncritically.
- **Check sources and prior art first.** Always verify whether what we are doing has already been done in db engineering, formal verification, order theory, numerical analysis, or quantized ML. If it already exists, and usually it does, state plainly what to copy/adapt, what to cite, and what to avoid.

## 2. Principles

Read `DECISIONS.md` before proposing architectural changes or reviving parked ideas. Never change `DECISIONS.md` without asking.

1. **Integers are the source of truth.** Floats only where they can weaken pruning, never where they can change an answer (D-022).
2. **Every pruning trick has an integer bound**, proved zero-axiom in Lean and differentially tested against `ultrafine-guard` (D-002, D-011).
3. **Measure before building.** Run a cheap kill test first (D-014).
4. **No background threads** until a benchmark demands them (D-026).
5. **Performance over coverage** (D-028). Never pessimize hot loops or drop ISA paths to chase coverage; exclude unreachable platform code in `xtask`.

## 3. Environment & Tooling

- **Task runner:** Use `cargo xtask` exclusively. 
- **Repo-local only:** Never run `brew install`, global `pip install`, or edit dotfiles (`~/.zshrc`, `~/.config/mise/config.toml`, etc.).
- **Virtualenvs:**
  - `.venv-test/` — tests, `mypy`, and `--local-st` (`mise run venv`).
  - `bench/.venv/` — all `bench/*.py` scripts (`mise run bench-venv`).
  - Run `mise run develop` after Rust changes to rebuild `ultrafine_vec` into both. Never `pip install` into either venv: edit the matching `pyproject.toml` and run `mise run lock`.
- **Caches:** Never commit `.fastembed_cache/`.
- **CPU lock:** Agents share this machine, and one agent's build ruins another's timings. Hold the lock while you run anything CPU- or memory-heavy: cargo, `xtask`, maturin, `mise run develop`, pytest, mypy, Lean, local benchmarks. Reading, editing, git and waiting for cloud VMs do not need it. It is one file in the main checkout's `.git`, the same from every worktree.
  - Take it atomically. Without `GOT_IT` it is another agent's: do light work and retry later.
    ```sh
    L="$(git rev-parse --git-common-dir)/cpu.lock"
    (set -C; printf 'owner: %s\nwhat: %s\ntaken: %s\nminutes: %s\n' "<worktree>" "<job>" "$(date '+%F %T')" "<estimate>" > "$L") 2>/dev/null && echo GOT_IT || cat "$L"
    ```
  - Delete it when the job ends, also on failure. Never delete another agent's lock: if it is long overdue, ask the user.
- **VM slots:** The Google Cloud project has 16 vCPUs for all regions together, so agents share two slots of 8 vCPUs: `vm-1.lock` and `vm-2.lock`, next to `cpu.lock`. Take a slot before you create a VM; a 16-vCPU machine needs both.
  - Take the first free one. Without `GOT_SLOT` both are taken: read `gone by`, do other work and retry later.
    ```sh
    D="$(git rev-parse --git-common-dir)"
    for s in 1 2; do (set -C; printf 'owner: %s\nwhat: %s\nvms: %s\nstarted: %s\ngone by: %s\n' "<worktree>" "<job>" "<name type, name type>" "$(date '+%F %T')" "<date time>" > "$D/vm-$s.lock") 2>/dev/null && echo "GOT_SLOT $s" && break; done; cat "$D"/vm-*.lock
    ```
  - One slot runs one VM at a time. Keep it between the VMs of one job, so that no other agent takes the vCPUs in the gap. Start every VM name with your worktree's topic, and set `--max-run-duration` so that a lost VM ends by itself.
  - Rewrite `gone by` in your own file if the job runs late. Delete the file once `gcloud compute instances list` no longer shows your VM as running, also on failure.
  - The list decides, not the files: before you create a VM, check that its running VMs leave you 8 vCPUs. Never delete another agent's VM or slot: if a slot is overdue, or a VM has no slot, ask the user.
- **Worktrees:** Work in your own git worktree on a local branch created from local `main`: `git worktree add -b <topic> .claude/worktrees/<topic> main`. Never push the branch. Keep your notes in `handover.md` at the worktree root (gitignored). Once the branch is merged into `main`, delete your own worktree and branch, never another agent's.

## 4. Guardrails

- **Zero-axiom Lean 4:** Never introduce `propext`, `Quot.sound`, `Classical.choice`, `Real`, `Lean.ofReduceBool`, or Mathlib in `lean/`. `AxiomCheck.lean` must report zero `depends on axioms` and pass `xtask`'s clean-symbol gate.
- **Strict Python typing:** `mypy --strict` must pass on `python/ultrafine_vec` and `python/tests`. Use `# type: ignore[code]` only with an exact code for intentional invalid-input tests. Keep `_native.pyi` covering every public native member.
- **Optional extras isolation:** Keep `python/pyproject.toml` core `dependencies = ["numpy>=1.26"]` only; keep `langchain-core`, `llama-index-core`, and `mem0ai` under `[project.optional-dependencies]`.
- **Component-first tests, zero mocks:** Drive coverage through real indices, stores, `mmap`/tempdirs, wheels, and upstream adapters. Exceptions: pure integer/SIMD boundary tests and fault injection for impossible/external failures. Coverage gates (`xtask verify --coverage`): `>= 99%` Rust lines, `>= 99%` Python statement+branch (target 100%). Keep `@pytest.mark.local_st` isolated in `python/tests/test_local_st.py` (no adapter imports).
- **Hot-path & error discipline:**
  - Zero heap allocations on scoring, unfiltered search, and store serialization hot paths. Do not apply style refactors that risk inner-loop throughput.
  - Zero panics/unwraps on user-supplied dimensions, buffers, IDs, JSON filters, or disk files—always return `UltrafineError`.
  - Keep `#[must_use]` on pure getters/functions.
- **`mmap` hazards:**
  - macOS `Mmap::map` returns `EINVAL` on 0-byte files—keep the `n_docs == 0` in-memory path.
  - Never truncate an active `mmap` backing file in place. Write to a temp sibling + `sync_all()` + `fs::rename`, and drop the old index before replacing on disk during `compact()`.

## 5. Performance work

A timing says which build is faster; counters and assembly say why. Before you change a kernel or a scan loop:

1. Search `DECISIONS.md` for the idea: many were built and killed.
2. Name what limits the code: instructions (IPC near the core's width), memory (low IPC, worse as the corpus leaves the cache) or scheduling (`perf stat` task-clock below threads × wall time). Fewer instructions do not help the last two.
3. `cargo xtask perf count` runs the kernel microbenchmarks in `rust/benches/microbench.rs`, not `bench/`. They fit in the cache, so they do not show memory limits. Instruction counts repeat to about 0.1%, cycles do not; both on the Mac are a smoke check.
4. `cargo xtask perf asm` counts instructions, not cost. Use it to find spills, calls and bounds checks in a hot loop.
5. For whole searches, profile on a VM. `bench/cloud/drive.sh` turns the hardware counters on; other VMs need `--performance-monitoring-unit=standard`. Source `bench/cloud/perf_window.sh`, so that `perf` counts the timed work and not the store load.
6. Wall-clock A/B on x86 and arm64 VMs decides.

Before you write a kill test, or close an idea because of one, read `.claude/skills/kill-test/SKILL.md`: a prototype can lose for reasons that are not the idea's.

## 6. Commands

Commands touching `~/.elan/bin`, repo venvs (`~/.local/share/uv`), or network fetches require unsandboxed filesystem/network access.

```sh
cargo xtask test [nextest args]          # Rust tests only, e.g. `cargo xtask test component_threads`; never plain `cargo test`
cargo xtask verify                       # fast gate: fmt, clippy, Lean, Rust, mypy, Python (~15s)
cargo xtask verify --coverage            # full coverage gate (Lean + llvm-cov + pytest --cov-branch)
cargo xtask verify --full --local-st     # pre-release gate (real_embed, wheel E2E, publish dry-run, local_st)
cargo xtask perf count 'tracked' --base main   # instructions, cycles, IPC per microbenchmark, against a ref
cargo run --release -p ultrafine-vec --example kill_test -- docs.f32 queries.f32 768 100000   # A/B of a switch, with counters
cargo xtask perf asm avx512vnni --target x86_64-unknown-linux-gnu   # size, spills, calls, innermost loops
.venv-test/bin/python bench/run_beir_parity.py --datasets scifact nfcorpus
```

## 7. Writing (code comments, docstrings, user-facing docs)

1. A comment states what the code cannot show: an invariant, a bound, a reason, a hazard.
2. No history. No roadmap or decision tags, no "now", "new", "previously". History lives in git and `DECISIONS.md`.
3. No selling. No bold for emphasis, no "blazing", "robust", "seamless".
4. Public API docs say what holds: inputs, outputs, errors, guarantees.
5. Precise language. Name the exact quantity, type, unit, and condition ("exact relative to INT16 brute force", not "exact"; "p50 over 1k queries, 4 P cores", not "fast").
6. Shorter wins. Delete a sentence that the reader would not miss.
