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

## Tracks

Every timed row of the `run.py` suites belongs to one workload track (`harness/capabilities.py`),
and a table holds one track at one core budget. A row at an N-core budget is an engine configured
for all N cores; a 1-thread configuration is timed under the 1-core budget only.

| Track | Budget | Load | Engines |
| --- | --- | --- | --- |
| `1t_q1` | 1 core | Q=1, one caller | every engine (the only track for single-threaded ones) |
| `nt_q1` | N > 1 cores | Q=1, one caller | `supports_intra_query_mt` only; Q=1 is never wrapped in a pool |
| `nt_batch` | N > 1 cores | one call of Q >= max(8, N) | `supports_inter_query_mt` with a batch path |
| `nt_concurrent` | N > 1 cores | N callers of Q=1 on one handle (`--callers`) | every engine whose handle takes concurrent callers |

- `capabilities.CAPS` states per engine family: intra- and inter-query parallelism, `batch_mode`
  (`native` call, `thread_pool` over single-query calls for engines that release the GIL,
  `loop` of calls that each span the budget, or `none`), Qdrant's indexing threshold, and the
  documented cases where an N-core row runs on about one core (ultrafine below 8,192 allowed rows,
  `SCAN_PAR_MIN_DOCS`; Edge on a filter held by one segment). Suites never branch on engine names
  for eligibility.
- A cell outside every track or excluded by the engine's capabilities is not run; the result JSON
  lists it under `skipped_ineligible` with the reason. A `ThreadPoolExecutor` exists only inside
  an `nt_batch` cell of a `thread_pool` engine (`Engine.pool`).
- Every row records `track`, `requested_cores`, `observed_cores_mean` (process-tree CPU over wall
  time), `observed_cores_peak` (over 0.25 s windows), `batch_size`, `batch_mode` and
  `prep_share`; `fallback_exact_expected` marks an ANN row on a corpus whose segments stay under
  the engine's indexing threshold (scanned, not searched by HNSW).
- `run.py gate` (check 13) fails a row over its budget (peak > 1.05 N) and unfiltered Q > 1 prep
  over 5%. A row using fewer cores than N is the engine's choice and fails nothing.
- `report.py` takes the run with the latest timestamp and every run with the same ultrafine commit
  and version (`--commit PREFIX`: the latest run of that commit; `--all`: every run found). It
  splits tables by track, prints Active Cores, and refuses (`--allow-mixed` renders under a banner)
  mixed commits or dirty runs, a mixed table, an `nt_q1` row of an engine without intra-query
  parallelism, a row in no track, and a row whose mean cores exceed 1.05 N.
- Callers (`nt_concurrent`): `run.py --callers cores` (the cloud default in `run_stage4.sh`) times
  Q=1 again from as many Python threads as the core budget, sharing one engine handle inside the
  same pinned budget, the way an application's threads call a library. Rows read `threads` as
  `<engine threads>/<N>C` and report QPS over wall time. pgvector and sqlite-vec hold one
  connection and get none.

## Comparing runs

- Compare rows only within one run, or across runs on the same machine type whose sources did not change in between.
- Never mix Mac and cloud rows in one comparison, or x86 VMs with and without SMT
  (`--threads-per-core=1` gives 4 physical cores on an 8-vCPU c4/c4d).
- One VM at a time in one zone; no other load on the machine. Laptop runs: on mains power, other
  apps closed.

## Filtered batches

- Q=8: one tenant. All 8 queries share one filter.
- Q=256: many tenants allowed. Each query may carry its own filter (`search_batch(filters=...)`).

## Tenant filters

One collection, tenants drawn i.i.d. from Zipf(1) over 2000 tenants (arXiv 1M: band sizes 256,
1024, 4096, 16384 and 65536 rows), so a tenant is scattered in insertion order. Reported only from
the cloud VMs.

- Rotation: a band holds up to 8 tenants with `m / sqrt 2 <= size <= m sqrt 2`. Block `j` uses
  tenant `j mod 8`, so consecutive queries do not reread one small tenant from cache. Under Zipf(1)
  the 65536 band has one tenant; the row records how many each band had.
- `tenants` (`run.py tenants`): ultrafine in insertion order and after `cluster_by("tenant")`,
  Qdrant Edge (in-process) and the Qdrant server (gRPC on localhost, same settings), each under
  default HNSW (ANN and `exact=True`) with `tenant` a plain keyword index and with
  `is_tenant=True`, plus the multitenancy layout `m = 0, payload_m = 16` with `is_tenant=True`
  (labelled as an override), FAISS Flat + `IDSelectorBatch`, zvec Flat. Shapes: tenant, tenant
  AND `cat < 10`, `tenant in` 8 tenants alone and AND `cat < 10`, `cat < 10`, unfiltered; Q=1 and
  Q=8 (one filter per block).
- `cluster_bench` (ultrafine only): the same layout with `t` (insertion index), `cat` and
  `archived`. Shapes per band: tenant, tenant AND `t >= n/2`, tenant AND `cat < 10`, tenant AND
  NOT archived, a `t` range of the band's size, and the floor (an unfiltered search on a store
  holding only that tenant's rows). Global: `cat < s`; `tenant in` 2/8/64 tenants alone, AND
  `t >= n/2`, and AND `cat < 10` (the same sets). Phases: before,
  after `cluster_by` (answers must be identical, and the floor must equal the tenant filter),
  and after a 64Ki-row uncompacted tail. Q=8 shares one tenant; Q=256 mixes the band's tenants.
  Linux: resident and peak MB of each compaction. `cluster_bench_shared`: 10% of rows belong to
  two tenants (array-valued `tenant`).
- `tenant_load`: open-loop single filtered queries (`fanout_load`) with a block of `m` slots
  (clustered tenant) and `m` random slots (scattered tenant), one fan-out rule on both sides
  (8192 candidates).
  p50 and p99 at 10/30/50/80/95% of each layout's own capacity; capacity is in the row. `TENANT_CELLS`
  overrides the cells.

Expected costs, not regressions: a `t` range alone is contiguous before clustering and scattered
after. Shared rows sort after every tenant run.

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
