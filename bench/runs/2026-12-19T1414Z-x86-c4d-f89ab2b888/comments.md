# 2026-12-19T1414Z-x86-c4d-f89ab2b888

Kill-test run kt-f89ab2b (amd c4d, 4 physical cores, THREAD_LIST=4): `tenants`, `tenant_load`,
`store_load` at f89ab2b (probing AND e760c8d, solo gate f588202; both revertible prototypes).
0 contract misses.

## Dirty rows (do not cite)

- `tenants_results.json`, every multi-caller row (`threads` `<T>/4C`, 476 of 952 rows):
  - QPS and ms/q of GIL-holding engines (Qdrant Edge, zvec): the main thread read the start
    clock late (fixed in 244a161), so their QPS is inflated. Latencies are valid.
  - ultrafine multi-caller rows: not part of the design (one caller over the thread budget);
    superseded by the `nt_concurrent` track (10aa85c), which reruns every engine at Q=1.
  - Multi-caller rows at Q=8 belong to no track (10aa85c).
- `tenants_results.json`, 1T rows: timed inside the 4-core budget; under the track rules (10aa85c)
  1T rows come from the 1-core budget only.

## Valid for the kill test

- `tenant_load.log`: `--min-docs 8192` against `solo512-8192` at the same capacity per cell;
  unaffected by the callers bug.
- `store_load.log` (one store per tenant) is not a target layout and is not part of the verdict.
- `tenants_results.json` one-caller ultrafine rows: the probing AND comparison against
  2026-12-19T0623Z-x86-c4d-a4bd5d5929 (same machine type). That comparison also spans dbaff6c
  (a block fans out from 65,536): clustered `tenant m~16384` / `m~65536` at 4T, Q=1 are 1.55x /
  2.11x slower from that gate change, not from probing AND.
- 4-core amd p99 is noisy (same-gate reruns differed up to 4.7x); judge p99 only on large ratios.
- `tenant_load.log` capacities are about half those of the earlier amd runs at the same cells
  (block 65536: 446 against 880 / 891 QPS in T1318Z / T1341Z; block 16384: 2495 against 4488;
  random 4096: 1222 against 2237 in T0623Z), while p50 at 10% load matches (block 16384 0.55-0.59
  against 0.54 ms). The 80% and 95% bands therefore offered about 40-48% of the absolute rate of
  those runs; this run does not test the solo gate at high load. Cause not found: the id-list path
  `fanout_load` drives is untouched by e760c8d, and the solo counter is off under `8192`.
