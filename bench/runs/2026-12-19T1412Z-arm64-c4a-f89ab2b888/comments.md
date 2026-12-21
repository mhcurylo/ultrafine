# 2026-12-19T1412Z-arm64-c4a-f89ab2b888

Kill-test run kt-f89ab2b (arm c4a, 8 cores, THREAD_LIST=8): `tenants`, `tenant_load`, `store_load`
at f89ab2b (probing AND e760c8d, solo gate f588202; both revertible prototypes). 0 contract misses.

## Dirty rows (do not cite)

- `tenants_results.json`, every multi-caller row (`threads` `<T>/8C`): QPS of GIL-holding engines
  (Qdrant Edge, zvec) is inflated (start clock read late; fixed in 244a161); ultrafine multi-caller
  rows and multi-caller Q=8 rows belong to no track (10aa85c).
- `tenants_results.json`, 1T rows: timed inside the 8-core budget; 1T rows come from the 1-core
  budget only (10aa85c).

## Valid for the kill test

- `tenant_load.log`: `--min-docs 8192` against `solo512-8192` per cell.
- `store_load.log` (one store per tenant) is not a target layout and is not part of the verdict.
- `tenants_results.json` one-caller ultrafine rows against `2026-12-19T0620Z-arm64-c4a-a4bd5d5929`:
  the comparison spans dbaff6c. Clustered `tenant m~16384` / `m~65536` at 8T, Q=1 are 2.80x / 4.55x
  slower (0.28 -> 0.78 ms, 0.58 -> 2.62 ms) from that gate change, not from probing AND.
