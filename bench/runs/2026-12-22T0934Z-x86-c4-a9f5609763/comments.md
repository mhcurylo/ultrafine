# 2026-12-22T0934Z-x86-c4-a9f5609763

Fleet `v032r3`, published 0.3.2 wheel and crates, bench code `a9f5609`, c4-standard-8 with
`--threads-per-core=1` (Intel Xeon Platinum 8581C, 4 cores). Passes t = 4, 1, 09:34–18:11 UTC.

- 0 `!! FAILED` steps; 54/54 `[cores] budget … -> ok` lines (run.log and step logs).
- t=4, the first pass: 17 steps, 30 files. t=1: 10 steps, 20 files. File names and `versions.txt`
  match the amd run.
- The local `run_fleet.sh` ended with a bash syntax error after archiving: the script was edited
  while running. Only its final status line was lost.
