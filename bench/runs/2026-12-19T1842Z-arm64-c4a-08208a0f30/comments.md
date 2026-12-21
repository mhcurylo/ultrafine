# 2026-12-19T1842Z-arm64-c4a-08208a0f30

Probe `rig`: `tenant_load` only, `--min-docs 8192,8192+rig,inline` on one VM.

## Invalid rows (do not cite)

- `inline` rows of the `both` mix: the solo gate behind `inline` also kept unfiltered single queries
  inline, so a one-query wave scanned on one thread (arm 10% load: unfiltered p50 34 ms against
  5.9 ms; fixed in the commit after 08208a0). Most visible at 10-50% load, where waves are often one
  query. Their filtered latencies ran beside a lighter pool and are not a valid baseline either.

## Valid

- `8192` and `8192+rig` rows in every mix; `inline` rows of the `filtered` mix.
