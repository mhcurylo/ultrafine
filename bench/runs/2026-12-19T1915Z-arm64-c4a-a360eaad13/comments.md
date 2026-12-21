# 2026-12-19T1915Z-arm64-c4a-a360eaad13

Probe `rig2`: `tenant_load` only, `--min-docs 8192,8192+rig,inline` on one VM at a360eaa (`inline`
fixed: a single filtered query never fans out; batches and unfiltered Q = 1 keep the release rule).
Every row valid. Read against gate item 2 in `scratch-pad-decision.md` with
`bench/cache/cloud/gate2.py`.

Random 4,096 never fans out under any of the three gates (4,096 single-doc gathers), so its rows
run the same code: their spread at 95% filtered only (amd 1.9 / 3.0 / 25.6 ms p50, arm 37 / 63 /
77 ms) is noise at the knee.
