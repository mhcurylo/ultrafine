# Releasing

For maintainers. Every release is first published as a release candidate (rc). Only candidates are benchmarked: the README of a published version cannot be changed on crates.io or PyPI, so the numbers have to be ready before the release.

`X.Y.Z` is the version to release, `A.B.C` the last one.

## 1. Prepare

- [ ] Set the version to `X.Y.Z-rc.1` in:
  - `Cargo.toml` (workspace)
  - `crates/ultrafine-migrate/Cargo.toml` (its own version)
  - the `ultrafine-vec` dependency in `python/Cargo.toml`, `crates/rig-ultrafine/Cargo.toml` and `crates/ultrafine-migrate/Cargo.toml`
- [ ] Update `Cargo.lock` and `crates/ultrafine-migrate/Cargo.lock`.
- [ ] Set `X.Y.Z`, without the suffix, in `lean/lakefile.lean`, `.github/ISSUE_TEMPLATE/bug_report.yml` and `bench/cloud/Dockerfile`.
- [ ] Write the `X.Y.Z` section of `CHANGELOG.md`: what got faster, what got slower, what changed, how to upgrade. It becomes the text of the GitHub release, for the candidate too.
- [ ] Patch release: compare hits, scores, hashes and store files with `A.B.C`. `bench/compat-040` does this against 0.4.0; its `old` dependency names the version.
  ```sh
  cargo run --release --manifest-path bench/compat-040/Cargo.toml -- 1 60 300
  ```

## 2. Publish the candidate

- [ ] `cargo xtask verify --full --local-st` passes. It includes `cargo semver-checks`.
- [ ] The `Prerelease` workflow, started by hand, is green on the commit to be tagged, or on an earlier one if only versions and docs changed since. The tag starts it again, but `release.yml` does not wait for it.
- [ ] Minor release: the version bump allows every break, so that check finds none. List the breaks since `A.B.C` and compare them with "Removed" and "Changed" in `CHANGELOG.md`. The command fails if there are any; one that is not in the changelog is a mistake.
  ```sh
  .tools/bin/cargo-semver-checks semver-checks -p ultrafine-vec -p rig-ultrafine --baseline-rev vA.B.C --release-type minor
  ```
- [ ] Push `main` and wait for green CI. It has no macOS job; the tag's pipeline has one and publishes nothing before it passes. Do not start a dry run of `release.yml` first: GitHub has few macOS machines, and the release needs one.
- [ ] Tag. `release.yml` builds everything, macOS included, then publishes.
  ```sh
  git tag vX.Y.Z-rc.1 && git push origin vX.Y.Z-rc.1
  ```

PyPI shows the candidate as `X.Y.Zrc1`, GitHub as a pre-release, not as "Latest". `pip` and `cargo` install it only when asked for it by version (`pip install ultrafine-vec==X.Y.Zrc1`, `cargo add ultrafine-vec@=X.Y.Z-rc.1`). `pip install --pre` also takes candidates of the dependencies.

## 3. Benchmark the candidate

- [ ] Pin `ultrafine-vec` and `rig-ultrafine` to `=X.Y.Z-rc.1` in `bench/rig-bench/Cargo.toml`, update its `Cargo.lock` and commit. Without this the Rig rows measure the old version.
- [ ] Run the fleet: the published wheel and crates against the competitors, on arm, AMD and Intel. Rules for comparing runs: [`bench/benchmark.md`](bench/benchmark.md).
  ```sh
  UF_VERSION=X.Y.Z-rc.1 bench/cloud/run_fleet.sh
  ```
- [ ] Compare the speed with `A.B.C` on one VM, with `bench/cloud/run_release_ab.sh`. Set `OLD=A.B.C` and `OLD_REF` to the commit of `vA.B.C`: the defaults name an older release. Two VMs of the same type can differ by more than the code does, so two fleet runs do not show a regression.
- [ ] Run `bench/test_invariance.py` with the candidate's wheel, as in [`DETERMINISM.md`](DETERMINISM.md#reproduce).

If the code has to change, fix it and go back to step 1 with `rc.2`. After the last candidate only versions, docs and the changelog change.

## 4. Release

- [ ] Put the numbers in `README.md`, `DETERMINISM.md`, `bench/results.md` and `CHANGELOG.md`. Name the candidate they were measured on. List what got slower.
- [ ] Minor release: update the supported versions in `SECURITY.md`.
- [ ] Set the version to `X.Y.Z` in the files of step 1, and the date in the changelog.
- [ ] Repeat step 2 with the tag `vX.Y.Z`. No benchmark: the numbers are those of the last candidate.

## 5. Check

- [ ] PyPI: `ultrafine-vec`, `ultrafine-migrate`. crates.io: `ultrafine-vec`, `rig-ultrafine`, `ultrafine-migrate`. GitHub: `vX.Y.Z` is "Latest".
- [ ] The wheel installs in a new virtual environment, and an upsert and a search work.
- [ ] Pin `X.Y.Z` in `bench/rig-bench`.

## When it goes wrong

- **A build job is cancelled because GitHub has no macOS machine:** nothing was published. Run the failed jobs again: `gh run rerun <run id> --failed`.
- **Publishing stops halfway:** run the failed jobs again. The crates.io jobs skip versions that are already there. PyPI refuses files it already has, so if a PyPI job stopped after some uploads, see which files are missing before you run it again.
- **A published version is broken:** yank it on crates.io and PyPI and release the next patch version. A version number is never used twice, not even a candidate's.
