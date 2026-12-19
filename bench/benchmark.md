# Benchmark protocol

Rules for producing, storing and comparing benchmark numbers. Results tables live in `results.md`;
every number there cites a run directory under `runs/`.

## Runs

- Every published run is kept in `bench/runs/<UTC start>-<arch>-<commit>/`, written by
  `python3 bench/runs.py archive <run dir> <arch>`. `bench/cache/` is scratch and is not committed.
  `<arch>`: ISA and machine, e.g. `arm64-c4a`, `x86-c4` (Intel), `x86-c4d` (AMD), `arm64-m5` (Mac).
- Each run directory holds `manifest.json`, `machine.txt` (lscpu, NUMA, kernel, commit),
  `versions.txt` (commit, dirty file count, server versions, every package pinned in the bench venv), `run.log`, and one
  `t<T>/` directory of JSON and logs per thread count.
- `manifest.json` has one entry per bench file that ran:
  `{bench file: {steps, sources, ultrafine: {commit, version, dirty}, competitors: [{name, version}]}}`.
  `sources` are the bench file and the local bench modules it imports. Competitor versions come
  from `bench/uv.lock` at the measured commit and the server versions the run printed.
- `python3 bench/runs.py stale <arch>` lists, per bench, the latest run on that machine and
  whether it is stale at HEAD (git shows a change to one of its sources since the run's commit, or a
  competitor version changed).
- `comments.md` in each run directory records irregularities, failed steps and how to read
  surprising rows. Raw logs stay in the run directory.
- Every row in `results.md` states the run directory, machine type, thread count, and the
  statistic (p50/p99 over N queries, or amortized ms per query for batches).

## Comparing runs

- Compare rows only within one run, or across runs on the same machine type whose sources did not change in between.
- Never mix Mac and cloud rows in one comparison, or x86 VMs with and without SMT
  (`--threads-per-core=1` gives 4 physical cores on an 8-vCPU c4/c4d).
- One VM at a time in one zone; no other load on the machine. Laptop runs: on mains power, other
  apps closed.

## Filtered batches

- Q=8: one tenant. All 8 queries share one filter.
- Q=256: many tenants allowed. Each query may carry its own filter (`search_batch(filters_json=...)`).

## Canary

Cloud hosts drift (CPU stepping, kernel, microcode). Every run includes the canary row: FAISS Flat
(exact FP32), unfiltered, arXiv 100k, 1T, Q=1, ms per query (`batch_competitors`). A rerun of
ultrafine alone also runs the canary: `ULTRA_ONLY=1` runs `batch_competitors` as
`run.py batch --baseline "FAISS Flat"`.

- Canary within 5% of the cached run: new ultrafine rows may be placed next to the cached
  competitor rows.
- Further than 5%: rerun the competitors on that VM, or do not splice.

## When competitors are rerun

Only when one of these holds:

1. The bench file, a helper it imports, a dataset, or a metric definition changed (`runs.py stale` reports it).
2. A major ultrafine release, or a competitor's major version upgrade worth refreshing against.
3. The canary drifted beyond 5%.

Otherwise reuse the cached competitor rows and rerun ultrafine only.
