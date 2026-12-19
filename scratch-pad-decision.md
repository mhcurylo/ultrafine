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

**Killed (record as KILLED in `DECISIONS.md` only after asking the user):**
- S-2, the in-flight solo gate: Mac 131k collapse, scattered regressions, amd unfiltered p99 up
  to 1.59x at 95%.
- S-3, caller-runs with pool helpers, and with it the morsel scan and S-5's token-bound morsel
  version (gate item 3): on amd, empty helpers alone cost 1.11-1.36x filtered p50 at 80-95%; a
  helper starts 160-440 us after posting against 0.7-4 ms scans.
- Dropped: a store per tenant (not a supported layout).

**What we want to keep:** S-4, probing AND (e760c8d, in the release engine): `tenant AND cat < 10`
on 256-row tenants 2.7-3.2x faster on amd and arm, 1,024-row 1.7-2.3x, neutral on large tenants,
0 contract misses. Its open items are below in S-4.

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
5. Either way, then S-4: a same-VM A/B (all comparisons so far span dbaff6c), memory / upsert /
   open cost of the forward column, the probe-ratio sweep.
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
**Open:** keep dbaff6c, revert it, or replace it with S-2 or S-3.
**Refs:** dbaff6c; `bench/runs/2026-12-19T1236Z-arm64-c4a-dbaff6c667`, `T1301Z-arm64-c4a-1fdb963135`, `T1318Z-x86-c4d-1fdb963135`, `T1341Z-x86-c4d-1fdb963135`; D-113, D-115.

## S-2 INVESTIGATING: In-flight solo gate in tiles (D-115 revival prototype) (2026-12-19)
**State:** `__internals` only (f588202, `SCAN_SOLO_TILES`), revertible; release builds keep S-1.
**Rule:** a single query touching fewer than 512 distinct 16-doc tiles scans inline, from 8,192 tiles it fans out, and in between it fans out only when no other Pass-1 scan is in flight. Clustered: idle fan-out from 8,192 rows, unconditional from 131,072. Scattered: about one tile per id.
**Result (amd c4d, 4 cores, kt-f89ab2b, `8192` against `solo512-8192`, p50):**
- Scattered 4,096 / 8,192, filtered only: 0.36-0.45 at 10-80% load (2.2-2.8x faster); 0.99 at 95% for 8,192.
- Clustered 16,384, filtered only: 0.67-0.76. Mixed: 0.78 at 10%, 0.93-1.05 above.
- Clustered 65,536, mixed: 0.45-0.59 at 30-95% (p99 2-4x better).
- No p50 band worse than 1.10x; p99 bands up to 1.67x worse at 80-95% mixed, inside amd's measured noise (same-gate reruns differ up to 4.7x at p99).
- Unfiltered traffic in the mixed load unchanged (0.98-1.02). D-115's solo gate (candidate count, 8 callers, arm) made it 1.9-2.7x worse; that difference is not explained.
**Mac, arXiv 1M (M5, 4 P cores, not reported), `8192` against `solo512-8192`:**
- Clustered 65,536, mixed: fixes the collapse (p50 at 50-95% 2.7-2.9 ms against 250-1,276 ms).
- Clustered 131,072, mixed: both collapse at 80-95% (solo 152 / 462 ms, `8192` 74 / 535 ms): 8,192 tiles is the unconditional fan-out bound, too low for a clustered run.
- Clustered 16,384: no gain (p50 0.93-1.09).
- Scattered 4,096 / 8,192: p50 0.60-0.64 at 10-30% load, 1.00 from 50-80%. Mixed p99 2.1-4.4x worse at 10-50% (about 12 ms, one unfiltered wave: a fanned-out query waits behind a wave that starts after the in-flight check). Scattered 8,192 loses 8% capacity (982 against 1,069 QPS) and collapses at 95% filtered only (p50 74 against 9 ms).
- Against the kill criteria (no band more than 1.10x worse) this fails on the Mac.
**Caveat:** this run's measured capacities are about half those of earlier amd runs at the same cells (block 65,536: 446 against 880-891 QPS; block 16,384: 2,495 against 4,488; random 4,096: 1,222 against 2,237) while p50 at 10% load matches. Its 80% and 95% bands offered 40-48% of the earlier absolute rates, so the gate is not yet tested at high load. Cause not found.
**amd c4d rerun at full capacity (`bench/runs/2026-12-19T1733Z-x86-c4d-d7a1d6e7a4`, capacities within 12% of the earlier amd runs), `solo512-8192` against `8192`, mixed load:**
- Block 65,536 at 80 / 95%: filtered p50 8.3 / 7.2 against 413 / 689 ms; unfiltered p99 at 95% 229 against 144 ms (1.59x).
- Block 16,384 at 95%: unfiltered p99 231 against 185 ms (1.25x). Block 131,072: no collapse under either rule on amd (p50 15-24 ms).
- Scattered 4k / 8k: p50 within 1.04x; p99 noisy in both directions.
- Arm c4a 8 cores (`2026-12-19T1412Z-arm64-c4a-f89ab2b888`): no collapse under either rule. Mixed block 65,536 at 80 / 95%: solo p50 4.2 / 4.4 against 6.1 / 6.8 ms (p99 11-12 against 16-21); filtered only from 50%, solo is 2.7-2.9 against 0.68-0.74 ms (it stops fanning out a run that `8192` fans out). Idle: solo fans out scattered 4k / 8k and block 16k (0.29-0.85 against 0.79-4.1 ms).
**Closed** by the gate above: fixes the 65k collapse on amd, but unfiltered p99 rises up to 1.59x at 95%, and the Mac 131k collapse and scattered regressions stand.
**Refs:** f588202; `bench/runs/2026-12-19T1414Z-x86-c4d-f89ab2b888` (`comments.md`); D-115.

## S-3 INVESTIGATING: Caller-runs late fan-out (D-114 revival) (2026-12-19)
**Idea:** the caller scans Pass-1 morsels itself and posts helper jobs; a helper that starts after the morsels are claimed exits. Width follows idle cores, so no load-dependent cutoff is needed. A direct caller today hands a fanned-out query to the pool (`rayon` from a non-worker thread blocks it), so fanned-out tenant queries and unfiltered waves queue on the same N workers while the callers sit idle.
**Why D-115 does not settle it:** D-115 killed D-114 unbuilt, by analogy with the occupancy and solo gates, which split up front and make the caller wait for pool chunks. Caller-runs removes that wait. It does not remove helper spin and wake costs, or time-slicing when a pool thread is idle but every core runs a caller.
**Kill test, step 1 (`fanout_load --min-docs inline,inline+noopH`):** each filtered request posts H = pool - 1 empty pool jobs. Kill if filtered capacity (`gate cap`) drops more than 5%, if p99 is more than 1.10x worse at 80% or 95% in any mix, or if the mean wake-up (`h wake us`) is a large fraction of a clustered 16k query (0.4 ms). `h free` estimates how often a helper would find a free core.
**Mac smoke (M5, 4 P cores, arXiv 100k, block 16,384, not reported):** capacity 7,465 against 7,446 QPS; wake-up 11-13 us; on time 1.00 at every load; free core 1.00 / 1.00 / 0.24 at 10 / 50 / 95% filtered-only and 0.92 / 0.50 / 0.00 mixed. A helper always starts in time, but under load it would mostly time-slice with a caller: a morsel helper must check a core budget before it claims work.
**Mac, arXiv 1M (M5, 4 P cores, H = 3, not reported):** [inline-bug: mixed rows ran slow waves on both sides; filtered-only rows valid]
- Capacity: 0.99-1.00x for block 16,384 and 65,536 and random 4,096; 0.97x random 8,192; 0.94x block 131,072 (838 -> 784 QPS).
- Wake-up 10-17 us (3-5% of a clustered 16k query, 0.3 ms).
- p99: 1.00-1.05x in most cells, from 0.37x to 2.52x elsewhere (one point each, both directions: Mac noise). Unfiltered p99 1.27-1.42x in three mixed cells.
- Free core: filtered only, 1.00 up to 80% load and 0.00-0.86 at 95%; mixed, 0.91 / 0.74 / 0.51 / 0.00-0.07 / 0.00 at 10 / 30 / 50 / 80 / 95%. In filtered-only traffic a helper would find a core over most of the load range; with unfiltered waves it would not from 50%.
**amd c4d, 4 cores, arXiv 1M, H = 3 (`bench/runs/2026-12-19T1653Z-x86-c4d-d16ae4e988`):** step 1 fails as specified. [inline-bug: mixed rows ran slow waves on both sides; filtered-only rows valid]
- Capacity: 0.97-1.00x except random 4,096, 0.92x (2,025 -> 1,872 QPS).
- 10-50% load: p50 and p99 within 1.07x everywhere; wake-up 5-14 us at 10-30%.
- 80-95% load, filtered only: p50 1.08-1.37x worse (block 16,384 at 95%: 0.92 -> 1.27 ms; random 4,096: 1.77 -> 2.41 ms), p99 1.14-1.36x and 3.81x (random 4,096, 95%). Mixed 80%: p99 1.13x / 1.22x (block 16,384 / random 4,096).
- Wake-up 70-850 us at 80-95%: with 4 callers and 4 pool threads on 4 pinned CPUs, a woken helper preempts a caller. The bad cells are the ones where `h free` is low (0.0-0.36), i.e. helpers a core check would not have posted.
- This run's capacities match T1318Z / T1341Z (block 65,536 884 against 880-891; block 16,384 4,248 against 4,488), so the halved capacities of kt-f89ab2b came from that VM (S-2 caveat).
**Step 1b (`+idleH`):** post `min(H, pool - busy)` helpers, counting the request itself, so helpers go only onto cores no request occupies. Runs on the Mac and amd (TAG `idle-2e09677`).
Mac rerun at 82fdd51, `inline+idle3` against `inline` (not reported): mixed rows: filtered p50 within 1.05x in 25 of 25 cells; unfiltered p99 at 10% load 1.16-1.30x worse in 5 of 5 cells (cause not measured), within 1.05x from 30%; filtered only within 1.05x except block 16,384 / 65,536 at 80% (1.33x / 1.26x) and block 131,072 at 95% (0.74x).
Mac, arXiv 1M, `inline+idle3` (not reported): [inline-bug: mixed rows ran slow waves on both sides; filtered-only rows valid] capacity 1.00-1.02x in every cell (no-op: 0.94-1.00x); p50 within 1.05x in 48 of 50 cells, the others random 4,096 at 95% filtered only (1.38x; no-op 1.45x) and random 8,192 at 80% (1.09x); helpers that were posted found a free core 0.95-1.00 of the time below 95%. p99 ranges 0.51-7.80x in both directions (Mac noise); amd decides p99.
**amd c4d step 1b (`bench/runs/2026-12-19T1800Z-x86-c4d-e1407bb5f7`, `inline+idle3` against `inline`, one VM):** the gate's short circuit (item 4) fires. Filtered p50 above 1.10x at 80-95%: block 16,384 filtered only 80 / 95% 1.15 / 1.11x (0.80 against 0.70 ms); block 65,536 filtered only 95% 1.36x (p99 1.66x); block 131,072 filtered only 95% 3.26x (both rows queueing: 212 against 65 ms); block 65,536 mixed 95% 1.11x. Where those helpers ran they found a free core 0.69-0.94 of the time and started 160-440 us after posting, against 0.7-4 ms scans. Mixed cells otherwise within 1.10x at p50; unfiltered p99 at 95% 1.05-1.23x. Step 3 of the gate is skipped.
Across VMs, unfiltered p50 at 95% mixed differs up to 4x on the same filtered path (random 4,096 is inline under both `8192` and `inline`: 58 ms in T1733Z, 250 ms here): the 95% band is at the knee, so only same-VM rows compare.
**Step 2, if step 1b passes:** build the morsel scan behind `__internals` with D-114's kill test on clustered 16k / 65k / 131k and scattered 4k / 8k.
**Refs:** `rust/examples/fanout_load.rs` (`+noopH`); D-114, D-115.

## S-4 INVESTIGATING: AND probes later terms over the running set (D-117 forward-column revival) (2026-12-19)
**State:** prototype in the release engine (e760c8d, `rust/src/filter/index/{eval,field,ordered}.rs`), revertible.
**Result (amd c4d, `tenants`, one caller, against a4bd5d5 on the same machine type, p50):**
- `tenant AND cat < 10`, Q = 1: 256-row tenants 0.33-0.38 (2.7-3x faster); 1,024-row 0.43-0.51; clustered 4,096-row 0.68.
- Tenants of 16k rows and up, `tenant in {8}` sets, and `cat < 10` alone: within +/-4%. 0 contract misses (exact relative to INT16 brute force).
- Mac A/B: 256-band `tenant AND t >= n/2` eval 0.79 -> 0.003 ms; a tail-phase regression (recent-overlay walk) was fixed with a recent-key map.
**Arm c4a 8T, one caller, Q = 1, against a4bd5d5 (`2026-12-19T1412Z-arm64-c4a-f89ab2b888`), p50:** `tenant AND cat < 10`: 256-row 0.31-0.38x, 1,024-row 0.43-0.58x, clustered 4,096-row 0.65x; `tenant in {8} AND cat < 10` clustered 0.64-0.65x, insertion order 0.87-0.91x; 16k / 65k tenants 0.96-1.13x. 0 contract misses.
**Open:** a same-VM A/B (both comparisons span dbaff6c); memory, upsert and open cost of the forward column; the probe-ratio sweep.
**Refs:** e760c8d; `bench/runs/2026-12-19T1414Z-x86-c4d-f89ab2b888`, `T0623Z-x86-c4d-a4bd5d5929`; D-117.

## S-5 INVESTIGATING: Store-wide core tokens; a caller is one of the N threads (2026-12-19)
**Goal:** 8 application threads (Python workers, `nt_concurrent`) on one store with an 8-thread budget get good p50/p99 in every load band, with at most 8 scans running.
**Idea:** the store holds N core tokens. A call takes one for its own thread and scans on it (no `p.install`, so a single query never queues behind pool work). It posts pool helpers only for tokens that are free, and helpers give their token back at morsel boundaries when callers are waiting. One caller alone gets N threads; N callers get one each. A batch is one caller like any other.
**Bound:** running scan threads <= N + (callers above N); the excess is the application's own threads, never ours. Callers never wait for a token (that wait is the convoy).
**Prior art:** oneTBB `task_arena(max_concurrency, reserved_for_masters)` (external threads take an arena slot); PostgreSQL parallel query (leader participates, workers launched = min(planned, free)); GNU make jobserver tokens; morsel-driven parallelism (Leis et al., SIGMOD 2014) for the hand-back points.
**Depends on:** S-3 (morsel scan, helpers only onto free cores; amd step 1b `idle-2e09677` pending). The Rig adapter's rule (a filtered query scans `INLINE` while a wave holds the pool) is the same idea without the token bound: one extra thread per distinct filter in flight.
**Kill test:** `fanout_load` `8192` vs `8192+rig` (adapter rule) first; then `nt_concurrent` (8 Python callers, `threads=8`) before and after, plus Q=1 one caller (must not regress) and unfiltered p99 under mixed load.
**Mac, arXiv 1M, `8192` against `8192+rig` (690ca35, not reported), filtered p50 / p99:**
- Mixed load, the collapse is gone: block 65,536 at 50 / 80 / 95%: 244 / 1,158 / 1,430 -> 3.0 / 3.3 / 3.3 ms p50; block 131,072 at 80 / 95%: 268 / 529 -> 6.2 / 6.2 ms; random 16,384 at 95%: 40.7 / 112.6 -> 8.8 / 11.3 ms. Within 1.15x of `inline` at 82fdd51 in those cells.
- Unfiltered p99 equal or better: block 131,072 at 95%: 56 -> 38 ms; random 16,384 at 95%: 80 -> 36 ms; random 8,192 at 80%: 90 -> 36 ms.
- Filtered only: the rule never fires (no waves); same as `8192`, so fanning out keeps its idle win.
- Left: at 10-30% mixed, block 65,536 / 131,072 and random 16,384 keep filtered p99 11-13 ms (one wave) under both rules, against 1.7-5 ms under `inline`. The check runs when a query starts; a query that fanned out before a wave started still waits behind it. A caller that scans its own morsels (S-3 step 2) bounds that wait by the inline scan time.
**Refs:** `crates/rig-ultrafine/src/lib.rs` (`INLINE` while the batcher is active); `rust/src/threads.rs` (`ThreadBudget::run`).

## Dropped
- A store per tenant (`store_load`, 1fdb963): not a supported layout; removed in 30607e9. Tenants are clustered (`cluster_by`) or scattered rows of one collection.
