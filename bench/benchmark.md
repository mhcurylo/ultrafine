# Benchmark protocol

Rules for producing, storing and comparing benchmark numbers. Results tables live in `results.md`;
every number there cites a run directory under `runs/`.

## Runs

- Every published run is kept in `bench/runs/<UTC start>-<arch>-<commit>/`, written by
  `python3 bench/runs.py archive <run dir> <arch>`. `bench/cache/` is scratch and is not committed.
  Runs of releases before 0.4.0 are on the branch
  [`bench-archive`](https://github.com/mhcurylo/ultrafine/tree/bench-archive/bench/runs).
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

## Matrix

`cloud/run_stage4.sh` runs six groups per machine. The widest budget runs first and builds every index with all
cores; the 1-core pass reuses them.

| Group | Steps | Corpora | Budgets | Engines |
| --- | --- | --- | --- | --- |
| Single query | `standalone_pareto` | arXiv 1M and 100k, DBpedia 100k, SIFT 1M | widest, 1 | ultrafine, FAISS Flat and SQ8 3x, Qdrant Edge HNSW, zvec HNSW, PDX; Qdrant server on arXiv 1M |
| Batch and callers | `batch_competitors` | arXiv 1M, unfiltered and 1% | widest; 1 for ultrafine and FAISS Flat | ultrafine, FAISS Flat and HNSW, Qdrant Edge exact and HNSW, zvec HNSW, Qdrant server exact and HNSW |
| Filter selectivity | `filter_cliff` | arXiv 100k at 0.1, 1, 10, 100% | widest, 1 | ultrafine, FAISS Flat, Qdrant Edge exact and HNSW, pgvector exact and HNSW |
| Tenants | `tenants` | arXiv 1M | widest | ultrafine, FAISS Flat, Qdrant Edge, Qdrant server |
| Store | `store_systems`, `durability`, `mem0` | 50k to 1M | widest | ultrafine, FAISS, zvec, Qdrant server; Chroma in Mem0 |
| Sparse and hybrid | `sparse_hybrid` | SciFact, FiQA | widest | ultrafine, Qdrant Edge |
| Rig | `rig_competitors` | arXiv 100k | widest | ultrafine, Qdrant server |

- On a machine with more than 4 cores a 4-core pass runs the first two steps for ultrafine and FAISS Flat only: a
  scaling check, not a competitor comparison.
- On demand (`ONLY=<step>`): `batch`, `rig_sweep_1m`, `rig_sweep_100k`, `filtered`, `cluster_bench`,
  `cluster_bench_shared`, `tenant_load`, `pdx_head_to_head`.
- `batch_competitors` runs Q=1, 8 and 256. It times an exact scan on 256 queries (per caller, too) and an ANN engine on
  1,024. Every engine is graded on the first 256.
- Qdrant Edge searches one segment per thread, so its N-core shard has N segments and its 1-core shard one: two graphs,
  both built with all cores.
- Payload indexes add links to a Qdrant HNSW graph. Every arXiv 1M row of `standalone_pareto` and `batch_competitors`
  comes from one build indexed on `g`; the 100k, DBpedia and SIFT graphs of `standalone_pareto` are plain. Rows carry
  `payload_indexes`, and `report.py` prints it under each section.

## Tracks

Every timed row of the `run.py` suites belongs to one workload track (`harness/capabilities.py`),
and a table holds one track at one core budget. A row at an N-core budget is an engine configured
for all N cores. A 1-thread configuration is timed under the 1-core budget, and in `nt_concurrent` where N callers of
one thread each fill the budget (ultrafine and FAISS Flat, `threads=1`).

| Track | Budget | Load | Engines |
| --- | --- | --- | --- |
| `1t_q1` | 1 core | Q=1, one caller | every engine (the only track for single-threaded ones) |
| `nt_q1` | N > 1 cores | Q=1, one caller | `supports_intra_query_mt` only; Q=1 is never wrapped in a pool |
| `nt_batch` | N > 1 cores | one call of Q >= max(8, N) | `supports_inter_query_mt` with a batch path |
| `nt_concurrent` | N > 1 cores | N callers of Q=1 on one handle (`--callers`) | every engine whose handle takes concurrent callers and whose binding releases the GIL |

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
  time), `observed_cores_peak` (highest full 0.25 s window, sampled by a separate process), `batch_size`, `batch_mode` and
  `prep_share`; `fallback_exact_expected` marks an ANN row on a corpus whose segments stay under
  the engine's indexing threshold (scanned, not searched by HNSW).
- `run.py gate` (check 13) fails a row over its budget (peak > 1.05 N), unfiltered Q > 1 prep over
  5%, and unfiltered `threads=1` callers that keep fewer than 0.7 N cores busy. Any other row using
  fewer cores than N is the engine's choice and fails nothing.
- `report.py` takes the run with the latest timestamp and every run with the same ultrafine commit
  and version (`--commit PREFIX`: the latest run of that commit; `--all`: every run found). It
  splits tables by track, prints Active Cores, and refuses (`--allow-mixed` renders under a banner)
  mixed commits or dirty runs, a mixed table, an `nt_q1` row of an engine without intra-query
  parallelism, a row in no track, a row whose mean cores exceed 1.05 N, and `threads=1` callers below 0.7 N.
- `report.py` prints engine and machine names. `--anonymize all` replaces them for a blind review, leaves out run notes, commits
  and directory names, and writes the names to `--key`; do not commit that file.
- `report.py` gives the p99 of a batch only from 100 timed batches up. An unfiltered Q=256 batch at 1M rows takes 0.3 to 5 s, so
  100 of them would take up to 9 minutes per row; such rows have the number of batches, p50 and the slowest batch (`max_ms`).
- `report.py` warns above a Pareto section when an exact scan gains less than 1.2x from 1 core to the budget.
- Callers (`nt_concurrent`): `run.py --callers cores` (the cloud default in `run_stage4.sh`) times
  Q=1 again from as many Python threads as the core budget, sharing one engine handle inside the
  same pinned budget, the way an application's threads call a library. Rows read `threads` as
  `<engine threads>/<N>C`, run for at least 3 s, and report QPS over wall time. pgvector holds one
  connection and gets none. Qdrant Edge and PDX get none: their bindings hold the GIL during a query,
  so callers in one process run one at a time.

## Timing and grading

- `runner.timed` freezes the heap (`gc.freeze`) before a timed loop. Python's garbage collection stays on, but a full collection
  does not walk the harness's payload dicts (1M of them at 1M rows), which would add its pause to whichever call triggers it.
- ExSet compares the f64 scores of the answer with those of the f64 top-k, without tolerance. The score of a row may not depend on
  the other rows scored with it, so the grader uses `einsum` per row and no BLAS.
- Mem0 churn: 5 repeats, every store once per repeat in a new shuffled order, each run from an empty store. The row is the run
  with the median ops/s; `ops_per_sec_runs` holds all of them. Errors and resurrections are summed over the 5 runs.

## Comparing runs

- Compare rows only within one run, or across runs on the same machine type whose sources did not change in between.
- Never mix Mac and cloud rows in one comparison, or x86 VMs with and without SMT
  (`--threads-per-core=1` gives 4 physical cores on an 8-vCPU c4/c4d).
- No other load on the machine. Two VMs may run at once (16 vCPU quota), on the same `BUNDLE_REF`. Laptop runs: on mains power, other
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
  (labelled as an override), FAISS Flat. FAISS has no payload filters: each call evaluates the filter
  over sorted numpy columns (`harness/columns.py`), builds an ID selector and searches, all inside
  the timer. The selector is the faster of `IDSelectorArray` and `IDSelectorBitmap` for that filter
  and block size. Shapes: tenant, tenant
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
- `tenant_load`: open-loop single filtered queries (`fanout_load`, an in-memory store with the tenant field indexed) with a block of `m` slots
  (clustered tenant) and `m` random slots (scattered tenant), one fan-out rule on both sides
  (8192 candidates).
  p50 and p99 at 10/30/50/80/95% of each layout's own capacity; capacity is in the row. `TENANT_CELLS`
  overrides the cells.

Expected costs, not regressions: a `t` range alone is contiguous before clustering and scattered
after. Shared rows sort after every tenant run.

## Canary

Cloud hosts drift (CPU stepping, kernel, microcode). Every run includes the canary row: FAISS Flat
(exact FP32), unfiltered, arXiv 1M, 1T, Q=1, ms per query (`batch_competitors`). A rerun of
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
