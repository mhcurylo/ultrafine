# Scratch-pad decisions

Work tried since D-117 that has not reached a decision. Each entry moves to `DECISIONS.md` as
IMPLEMENTED or KILLED once it is built or its kill test decides it; this file is then pruned.
Numbers: arXiv 1M x 768, k = 10, `fanout_load` open loop unless stated.

## Status and handover (2026-12-19, 19:05 UTC)

**Question being settled:** when does a single filtered query fan out over the rayon pool? Under
mixed load (filtered single queries plus unfiltered batch waves of 8) a fanned-out query queues
behind a wave on the shared pool (the convoy), and clustered 65k / 131k tenants collapse to
0.1-1.4 s p50 on amd and Mac. Idle, fan-out is worth 2-5x (arm scattered 4k / 8k: 4.2-4.8x).

**The three `fanout_load --min-docs` gates compared on one VM:**
- `8192`: the release rule at 8192 single-doc gathers (dbaff6c: a clustered run of m ids counts
  about m / 8, so a block fans out from 65,536; a scattered set from 8,192).
- `8192+rig`: the same, plus the Rig adapter's rule (`crates/rig-ultrafine/src/lib.rs`): a filtered
  query that starts while an unfiltered wave scans runs `threads = INLINE` on its own thread beside
  the pool. Checked once, at query start. No helpers.
- `inline`: a single filtered query never fans out; batches and unfiltered Q = 1 keep the release
  rule (fixed in a360eaa; earlier `inline` rows are marked [inline-bug] / [inline-bug-2]).

**Running (detached, do not cancel):** `rig2-a360eaa` on amd c4d (4 cores) and arm c4a (8 cores),
`tenant_load` only, `--min-docs 8192,8192+rig,inline`, cells block 16k / 65k / 131k and random
4k / 8k, loads 10-95%, mixes filtered and both. Logs `bench/cache/cloud/fleet-rig2-{amd,arm}.log`;
launchers `bench/cache/cloud/launch-rig2-{amd,arm}.sh`. Each archives to `bench/runs/<UTC>-<arch>-a360eaa*`
(started 19:00 UTC; about 45 min each).

**Recorded in `DECISIONS.md`:** S-2 as D-118 KILLED (solo gate in tiles); S-3, with the morsel
scan and S-5's token-bound morsel version (gate item 3), as D-119 KILLED; S-4 as D-120
IMPLEMENTED (AND checks large later terms per candidate, e760c8d), its open costs listed there.
Dropped: a store per tenant (not a supported layout).

**Gate item 2 verdict (rig2, 19:35 UTC): fails as written; waiting for the user's call.**
Runs `bench/runs/2026-12-19T1917Z-x86-c4d-a360eaad13` (amd), `T1915Z-arm64-c4a-a360eaad13` (arm).
- Passes: mixed 50-95% filtered p50 within 1.15x of `inline` in every cell on both machines; the
  collapse is gone (amd block 65k at 95%: 856 -> 7.1 ms p50 against `8192`).
- Misses that reproduced from the first `rig` runs (p99 only): amd block 65k at 80% filtered p99
  32 against 18 ms (`inline`); amd random 8k at 50% filtered p99 23 against 17 ms; arm block 131k
  at 50% unfiltered p99 17.9 against 11.0 ms (`8192`; `inline` 17.8 misses the same way).
- New misses (p99 only, one run): amd block 65k 95% f99 1.21x, u99 1.23x (`inline` 1.24x too);
  amd block 131k 80% f99 1.36x; amd random 4k 95% f99 1.53x; amd random 8k 80% f99 1.42x; arm block
  65k 50% u99 1.14x; arm block 131k 95% u99 1.59x; arm random 8k 95% u99 1.18x (`inline` 1.23x);
  arm random 4k 10% u99 1.14x (same code under all three gates).
- Filtered-only p50 misses: random 4k at 95% on both machines (1.56x / 1.71x), where all three gates
  run the same code: noise at the knee.
- What the fallback (`inline`) pays, filtered only, p50: arm block 65k / 131k 2.65-2.95 / 5.3-5.7
  against 0.66-1.8 / 1.08-3.0 ms (1.6-4.9x) at every load; amd block 65k / 131k 1.4-2.2x.
- Not measured by item 2: arm 30-50% mixed, `8192+rig` p50 3.3-3.6x `8192` on block 65k / 131k
  (0.83 -> 2.74, 1.67 -> 5.37 ms); `inline` the same.

**Next agent, in order:**
1. When both `rig2` runs archive: `python3 bench/cache/cloud/gate2.py <run>/t4/tenant_load.log`
   (amd) and `<run>/t8/tenant_load.log` (arm). It prints every cell and the misses against gate
   item 2 below. Read item 2 exactly as written; this rerun is also the one rerun for cells that
   missed on p99 alone in the first `rig` runs. Write `comments.md` in each run directory.
2. Report the verdict to the user; do not change the gate. Note the cost item 2 does not measure:
   on arm at 30-50% mixed, `8192+rig` p50 is 2-3.5x `8192` on block 65k / 131k (first run,
   `2026-12-19T1842Z-arm64-c4a-08208a0f30`), because `+rig` drops to one thread whenever any wave runs.
3. If item 2 passes: plan the engine version of `+rig` with the user (S-5 without helpers): a
   store-wide count of scans holding the pool; a single filtered query that would fan out while
   it is held runs on the caller's thread, decided before `ThreadBudget::run`'s `p.install` (today
   every non-INLINE call takes a pool worker, even when it then scans inline). Batches keep sharing
   the pool. Judge on `nt_concurrent` (8 Python callers, `threads=8`), Q = 1 one caller, and
   `tenant_load`.
4. If item 2 fails: ship "a single filtered query never fans out" (fan-out kept for unfiltered
   Q = 1 and batches) after confirming with the user, and record the idle cost once.
5. Either way, then D-120's open costs: a same-VM A/B (all comparisons so far span dbaff6c),
   upsert / open / compaction cost of the forward column, the probe-ratio sweep.
6. Ask before any `DECISIONS.md` change. Do not push. Do not commit `bench/runs/` or `bench/cache/`.

`fanout_load --min-docs inline` before 82fdd51 also kept unfiltered batch waves on one thread
(wave capacity 125 against 421 QPS on M5, 131 against ~370 on amd). Every `inline` row before
82fdd51 is valid only for filtered-only traffic; its mixed rows ran slower waves at a lower
offered rate. Marked [inline-bug] below.
Before a360eaa, `inline` also kept unfiltered single queries inline: a one-query wave (common at
10-50% load) scanned on one thread (arm 8T: unfiltered p50 34 against 5.9 ms at 10%). `inline`
mixed rows before a360eaa at 10-50% load ran a slower unfiltered stream beside a lighter pool;
their 80-95% rows and every filtered-only row stand. Marked [inline-bug-2] below. Ratios are new / old;
below 1 is better.

## Gate for the single-query fan-out rule (locked 2026-12-19 before the amd `solo-2e09677`, `idle-2e09677` and `rig` results; amended once, before `idle` and `rig` printed)
1. S-2: closed (failed on the Mac). Moves to `DECISIONS.md` as KILLED with S-1's outcome.
2. The amd `rig` run: `8192`, `8192+rig` and `inline` on one VM (e32d383, same cells as `idle-2e09677`). Pass needs every cell:
   - mixed load 50-95%: filtered p50 and p99 within 1.15x of `inline`;
   - unfiltered p99 within 1.10x of `8192` in every band;
   - filtered only: p50 within 1.10x of `8192`. p99 is not a criterion here: the rule does not fire without waves, so both rows run the same code and a p99 gap is noise.
   p99 noise: same-gate amd reruns differed up to 4.7x (`2026-12-19T1414Z-x86-c4d-f89ab2b888`). A cell that misses on p99 alone is rerun once, on a new VM, with the same three gates; the rerun decides that cell.
   Any cell misses: ship "a single filtered query never fans out" (fan-out kept for unfiltered Q = 1 and batches), record the idle cost once, close S-3 and S-5, next cycle is S-4.
3. If 2 passes, one more step only: the morsel caller-runs scan with the token bound (S-3 step 2 merged into S-5), behind `__internals`. Pass needs:
   - mixed load 10-30%: filtered p99 within 1.5x of `inline` (the one-wave tail that a start-time check leaves);
   - every condition in 2;
   - `nt_concurrent` (8 Python callers on one handle, `threads=8`) p50 and p99 no worse than at 690ca35;
   - the token count lives in the store (`VerifiedStore` / `ThreadBudget`), not in an adapter: `search`, `search_batch` and Rig callers all take tokens from it;
   - Q = 1 one caller (`nt_q1`, `1t_q1`) within 1.05x.
   Fails: ship as in 2's miss. No further variant (no S-6).
   First `rig` runs (`2026-12-19T1828Z-x86-c4d-adbde75cad`, `T1842Z-arm64-c4a-08208a0f30`): their `inline` mixed rows carry [inline-bug-2], so item 2 cannot be read from them. Rerun of all three gates at a360eaa on both machines (`rig2`); item 2 is read from the rerun, unchanged. Valid from the first runs: `8192+rig` against `8192`.
4. S-3 step 1b (`idle-2e09677`, `inline+idle3` against `inline`) prices helper posting for 3. Short circuit: if empty helpers alone cost more than 1.10x filtered p50 in any 80-95% cell, or more than 1.5x p99 in a cell where the gap reproduces (same rerun rule as 2), skip 3: real helpers add scan work on top of the posting cost. The short circuit closes step 3 only; `+rig` posts no helpers, so item 2 still decides between `+rig` and `inline` (clarified by the user before the `rig` run printed).
The 10% mixed tail is not a criterion in 2: a check at query start cannot remove it by construction (Mac `+rig`, b864a19).

## S-1 INVESTIGATING: Single-query fan-out gate counts tile work, so a clustered run of m ids counts ~m/8 (2026-12-19)
**State:** in the release engine (dbaff6c, `scan_work` / `slots_work` in `rust/src/engine/scan.rs`). Batches keep the candidate count.
**Why tried:** arm c4a a4bd5d5 `tenant_load`: a clustered block of m = 16,384 fanned out at the 8,192 gate and collapsed in the mixed load (80%: filtered p50 1,262 ms); block m = 4,096, inline, stayed flat.
**Result:**
- Fixed that cell: arm 80% mixed, block 16,384 filtered p50 1,262 -> 1.8 ms.
- Idle cost: clustered tenants between 8k and ~65k rows no longer fan out. Arm idle p50 0.26 -> 0.78 ms (block 16,384). `tenants` suite, Q = 1, clustered `tenant m~16384` / `m~65536`: amd 4T 1.55x / 2.11x, arm 8T 2.80x / 4.55x slower (0.28 -> 0.78, 0.58 -> 2.62 ms; the 65k-band tenant has fewer than 65,536 rows).
- Arm 8 cores (`2026-12-19T1412Z-arm64-c4a-f89ab2b888`, `tenant_load`): idle fan-out against inline is 4.2-4.8x on scattered tenants (random 4,096 / 8,192 at 10%: 0.51 / 0.85 against 2.18 / 4.11 ms; both inline under dbaff6c). This is the idle cost a rule that never fans out a single filtered query pays on arm.
- Clustered runs from 65,536 still fan out and still collapse in the mixed load on amd c4d 4 cores: block 65,536 filtered p50 at 80% / 95% is 141-397 / 640-680 ms, against 7.5 ms inline (T1318Z, T1341Z). Arm is milder (1.4-2x at 80-95%). Block 131,072, amd 95%: 41 against 14 ms.
- In filtered-only traffic, fanning out a clustered 65k / 131k run is 2-5x better at p50 at every load; p99 at 95% is worse (arm 15-17 against 5-7 ms).
- [inline-bug: compares runs with different wave speed and offered rate; withdrawn] Mac, arXiv 1M (M5, 4 P cores, not reported), mixed load, filtered p50 under `8192` against `inline`: block 65,536 at 50 / 80 / 95%: 250 / 1,124 / 1,276 ms against 1.0 / 1.5 / 1.3 ms; block 131,072 at 80 / 95%: 74 / 535 ms against 3.0 / 2.5 ms.
- [inline-bug-2: 10-50% mixed rows] Mac rerun at 82fdd51 (`inline` keeps batch waves fanned out; same capacity per cell on both sides), `8192` against `inline`, filtered p50 / p99:
  - Mixed load: block 65,536 at 50 / 80 / 95%: 257 / 1,101 / 1,361 ms against 1.6 / 2.7 / 3.2 ms; block 131,072 at 80 / 95%: 91 / 453 against 4.1 / 5.5 ms; random 16,384 at 95%: 19.4 / 50.7 against 8.0 / 10.2 ms; random 8,192 ties at 80-95%. Unfiltered p99 equal or better under `inline` (random 16,384 at 95%: 29 against 78 ms). At 10% mixed, fanned-out cells have filtered p99 11-13 ms, one wave length: the query waited for a whole wave.
  - Filtered only: fanning out wins random 16,384 (2.33 against 3.6-6.2 ms at every load), block 65,536 / 131,072 by 5-10% below 95%; random 8,192 ties.
**Reading:** no fixed size cutoff fits clustered tenants. Fanning out a single query pays only while no batch wave holds the pool; under mixed load inline wins or ties every cell. That is the Rig adapter's rule (S-5).
**Open:** keep dbaff6c or revert it (S-2 and S-3 are killed: D-118, D-119).
**Refs:** dbaff6c; `bench/runs/2026-12-19T1236Z-arm64-c4a-dbaff6c667`, `T1301Z-arm64-c4a-1fdb963135`, `T1318Z-x86-c4d-1fdb963135`, `T1341Z-x86-c4d-1fdb963135`; D-113, D-115.

## S-2, S-3, S-4: recorded
S-2 is D-118 KILLED, S-3 is D-119 KILLED, S-4 is D-120 IMPLEMENTED.

## S-5 INVESTIGATING: Store-wide core tokens; a caller is one of the N threads (2026-12-19)
**Goal:** 8 application threads (Python workers, `nt_concurrent`) on one store with an 8-thread budget get good p50/p99 in every load band, with at most 8 scans running.
**Idea:** the store holds N core tokens. A call takes one for its own thread and scans on it (no `p.install`, so a single query never queues behind pool work). It posts pool helpers only for tokens that are free, and helpers give their token back at morsel boundaries when callers are waiting. One caller alone gets N threads; N callers get one each. A batch is one caller like any other.
**Bound:** running scan threads <= N + (callers above N); the excess is the application's own threads, never ours. Callers never wait for a token (that wait is the convoy).
**Prior art:** oneTBB `task_arena(max_concurrency, reserved_for_masters)` (external threads take an arena slot); PostgreSQL parallel query (leader participates, workers launched = min(planned, free)); GNU make jobserver tokens; morsel-driven parallelism (Leis et al., SIGMOD 2014) for the hand-back points.
**Depends on:** nothing left: helpers are killed (D-119), so only the version without helpers stays open (handover step 3). The Rig adapter's rule (a filtered query scans `INLINE` while a wave holds the pool) is the same idea without the token bound: one extra thread per distinct filter in flight.
**Kill test:** `fanout_load` `8192` vs `8192+rig` (adapter rule) first; then `nt_concurrent` (8 Python callers, `threads=8`) before and after, plus Q=1 one caller (must not regress) and unfiltered p99 under mixed load.
**Mac, arXiv 1M, `8192` against `8192+rig` (690ca35, not reported), filtered p50 / p99:**
- Mixed load, the collapse is gone: block 65,536 at 50 / 80 / 95%: 244 / 1,158 / 1,430 -> 3.0 / 3.3 / 3.3 ms p50; block 131,072 at 80 / 95%: 268 / 529 -> 6.2 / 6.2 ms; random 16,384 at 95%: 40.7 / 112.6 -> 8.8 / 11.3 ms. Within 1.15x of `inline` at 82fdd51 in those cells.
- Unfiltered p99 equal or better: block 131,072 at 95%: 56 -> 38 ms; random 16,384 at 95%: 80 -> 36 ms; random 8,192 at 80%: 90 -> 36 ms.
- Filtered only: the rule never fires (no waves); same as `8192`, so fanning out keeps its idle win.
- Left: at 10-30% mixed, block 65,536 / 131,072 and random 16,384 keep filtered p99 11-13 ms (one wave) under both rules, against 1.7-5 ms under `inline`. The check runs when a query starts; a query that fanned out before a wave started still waits behind it. A caller that scans its own morsels (S-3 step 2) bounds that wait by the inline scan time.
**Refs:** `crates/rig-ultrafine/src/lib.rs` (`INLINE` while the batcher is active); `rust/src/threads.rs` (`ThreadBudget::run`).

## Dropped
- A store per tenant (`store_load`, 1fdb963): not a supported layout; removed in 30607e9. Tenants are clustered (`cluster_by`) or scattered rows of one collection.
