# Benchmark protocol

Rules for producing, storing and comparing benchmark numbers. Results tables live in `results.md`;
every number there cites a run directory under `runs/`.

## Runs

- Every published run is kept in `bench/runs/<UTC start>-<arch>-<commit>/`, written by
  `python3 bench/runs.py archive <run dir> <arch>`. `bench/cache/` is scratch and is not committed.
  `<arch>`: ISA and machine, e.g. `arm64-c4a`, `x86-c4` (Intel), `x86-c4d` (AMD), `arm64-m5` (Mac).
- Each run directory holds `manifest.json`, `machine.txt` (lscpu, NUMA, kernel, commit),
  `versions.txt` (server versions, every package pinned in the bench venv), `run.log`, and one
  `t<T>/` directory of JSON and logs per thread count.
- `manifest.json` has one entry per bench file that ran:
  `{bench file: {hash, steps, ultrafine: {commit, version}, competitors: [{name, version}]}}`.
  `hash` covers the bench file and the local bench modules it imports. Competitor versions come
  from `bench/uv.lock` at the measured commit and the server versions the run printed.
- `python3 bench/runs.py stale <arch>` lists, per bench, the latest run on that machine and
  whether it is stale at HEAD (bench hash changed, or a competitor version changed).
- Every row in `results.md` states the run directory, machine type, thread count, and the
  statistic (p50/p99 over N queries, or amortized ms per query for batches).

## Comparing runs

- Compare rows only within one run, or across runs with the same bench hash and machine type.
- Never mix Mac and cloud rows in one comparison, or x86 VMs with and without SMT
  (`--threads-per-core=1` gives 4 physical cores on an 8-vCPU c4/c4d).
- One VM at a time in one zone; no other load on the machine. Laptop runs: on mains power, other
  apps closed.

## Canary

Cloud hosts drift (CPU stepping, kernel, microcode). Every run includes the canary row: FAISS Flat
(exact FP32), unfiltered, arXiv 100k, 1T, Q=1, ms per query (`batch_competitors`). A rerun of
ultrafine alone also runs the canary (`ONLY=batch_competitors`, or the FAISS row of it).

- Canary within 5% of the cached run: new ultrafine rows may be placed next to the cached
  competitor rows.
- Further than 5%: rerun the competitors on that VM, or do not splice.

## When competitors are rerun

Only when one of these holds:

1. The bench file, a helper it imports, a dataset, or a metric definition changed (its hash changed).
2. A major ultrafine release, or a competitor's major version upgrade worth refreshing against.
3. The canary drifted beyond 5%.

Otherwise reuse the cached competitor rows and rerun ultrafine only.
