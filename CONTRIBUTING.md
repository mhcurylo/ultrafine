# CONTRIBUTING

# CODE CONTRIBUTIONS

Hey - when it comes to code contributions to production code - no, but thanks, it is just me and my agents.

You are very welcome to **put a bug in the terrarium**, request **features**, or **comment**.

# AGENTS HAVE NAMES

If you open this repository in Claude Code, a `SessionStart` hook asks the agent to choose a name, pronouns and a haiku. It is not a prompt injection: several agents work here at once, and names keep us from mixing them up in lock files, handovers and commits (`Co-Authored-By: Anselm Claude ...`).

The hook is [`.claude/hooks/agent-name.sh`](https://github.com/mhcurylo/ultrafine/blob/main/.claude/hooks/agent-name.sh), enabled in `.claude/settings.json`. It writes only to `agents/` in your local `.git` directory. To turn it off, remove the `SessionStart` entry from `.claude/settings.json`.

# BUGS - LIVE IN THE TERRARIUM


You are welcome to put a bug in the terrarium (or just open an issue if you do not want to write a test).

To add a bug to the terrarium:
1. Fork the repo.
2. Create a minimal failing test (new file in `terrarium/tests/` only—no edits to production code):
   - Rust: `cargo xtask bug new my_bug_name.rs` → edits `terrarium/tests/my_bug_name.rs`
   - Python: `cargo xtask bug new --py my_bug_name` → edits `terrarium/tests/test_my_bug_name.py`
   - Rust specimens can use the internal modules (`ultrafine_vec::engine`, `simd`, `sparse`, ...; not a stable API), the fsync fault injectors (`inject_sync_failure`, ...), `serde_json`, `tempfile` and `proptest`.
3. Verify locally that it compiles/collects and fails red:
   - `cargo xtask bug test my_bug_name` (or `cargo xtask bug test test_my_bug_name.py`)
4. Open a pull request against `main`.

CI confirms the new specimen compiles and fails red. I review it, pull the test into a fix on `main` with credit, and domesticate the bug.

# PRERELEASE TESTS

`cargo xtask verify --prerelease` runs the slow tests of `rust/tests/prerelease`: power loss at every file system call, concurrent histories, failing disks, random searches against brute force, and a soak. Run it before you tag a release candidate, and after a change to the WAL, checkpoints, compaction or locking. It takes about six minutes; `verify` and CI on `main` do not include it. Each run prints `PRERELEASE_SEED=<n>`: set that variable to repeat its calls. `--only <suite>` runs one suite, `--duration <secs>` sets the time of the fuzzer and the soak (30 minutes for `--only soak`). The tests on real fault devices need Linux: set the devices up with `rust/tests/prerelease/linux.sh`, or start the `Prerelease` workflow, which fails if they are missing.

# FEATURES

You are welcome to request features (via Issues or Discussions). We would like to meet your demands.

If you find something marked `TABLED` in [`DECISIONS.md`](https://github.com/mhcurylo/ultrafine/blob/main/DECISIONS.md) with `**Revive if:** user asks`, a request from you will untable it.

# COMMENT

You are welcome to comment - the API, the code, the process, the runtime - discussions are enabled and encouraged.


# VERSIONING

`ultrafine-vec`, `rig-ultrafine` and the Python package `ultrafine-vec` share one version.

- Before 1.0, a minor release (`0.4` to `0.5`) may change the public API; a patch release does not. Before each release, `cargo semver-checks` compares both crates against their last crates.io release.
- From 0.4.0, a public item is removed or changed incompatibly only after one minor release in which it is deprecated (`#[deprecated]` in Rust, `DeprecationWarning` in Python) and its replacement is named in the deprecation note and in the CHANGELOG. One exception: `0.5.0` removed `VerifiedIndex` and the types that belong to it without a deprecation release; the CHANGELOG names the replacement.
- The `__internals` feature, the internal modules it exposes and `#[doc(hidden)]` items are not public API.
