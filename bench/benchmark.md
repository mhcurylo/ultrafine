# Benchmark protocol

Rules for producing, storing and comparing benchmark numbers. Results tables live in `results.md`;
every number there cites a run directory under `runs/`.

## Runs

- Every published run is kept in `bench/runs/<date>-<arch>-<bench hash>-<commit>/`, written by
  `bench/archive_run.sh <run dir> <arch>`. `bench/cache/` is scratch and is not committed.
  - `<date>`: UTC start date. `<arch>`: ISA and machine, e.g. `arm64-c4a`, `x86-c4` (Intel),
    `x86-c4d` (AMD), `arm64-m5` (Mac).
  - `<bench hash>`: 8 hex of the git tree of the harness at the measured commit (`bench/*.py`,
    `bench/cloud/`, `bench/pyproject.toml`, `bench/uv.lock`). Equal hashes mean the same harness,
    datasets, metrics and pinned competitor versions.
  - `<commit>`: the ultrafine commit measured.
- Each run directory holds `machine.txt` (lscpu, NUMA, kernel, commit), `versions.txt` (Qdrant and
  Postgres server versions, every Python package pinned in the bench venv), `run.log`, and one
  `t<T>/` directory of JSON and logs per thread count.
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

1. The harness, a dataset, or a metric definition changed (the bench hash changed).
2. A major ultrafine release, or a competitor's major version upgrade worth refreshing against.
3. The canary drifted beyond 5%.

Otherwise reuse the cached competitor rows and rerun ultrafine only.
