---
name: kill-test
description: How to run a kill test of a performance idea and read its result without closing a good idea by mistake. Use before writing a kill test or its rule, when a prototype comes out slower or even, and before proposing a KILLED or REJECTED entry on performance grounds.
---

# Kill tests

A kill test asks whether an idea is worth building. It can fail an idea for reasons that belong to
the prototype, the machine or the cells that were chosen. This page is about telling them apart.

## Before the run

1. Search `DECISIONS.md` for the idea and its **Revive if**.
2. Name what limits the code today: instructions (IPC near the core's width), memory (low IPC, worse
   as the corpus leaves the cache) or scheduling (task-clock below threads × wall time). An idea that
   saves instructions gains little where memory is the limit.
3. Compute the ceiling. A part with share `s` of the profile can give at most `1 / (1 - s)`.
4. Write the rule down first: the cells, the gain that keeps the idea, the loss that kills it. Do not
   change it after the run.

## The run

`rust/examples/kill_test` compares two variants in one binary. Put the change behind a run-time
switch, set the switch in `select`, and pass raw `f32` files:

```sh
cargo run --release -p ultrafine-vec --example kill_test -- docs.f32 queries.f32 768 100000
```

It covers the three metrics, `Q=1` and `Q=8`, no filter, a 1% filter and 3% deleted, one and all
threads, a small and the full corpus. `--only cos,q8,1T` narrows it while you work; the run that
decides uses every cell. The Mac is a smoke check. Decide on x86 and arm64 VMs created with
`--performance-monitoring-unit=standard`.

## Reading a cell

| Reading | Meaning | Next |
|---|---|---|
| `NOT EXERCISED` | same instructions, same time | No evidence. The switch is off or this path never reaches the change. |
| `unresolved` | inside the control arm's noise | More rounds or a quieter machine. |
| `slower on FEWER instructions` | work was saved, time was lost to stalls | Find the stall before the cell counts. |
| `fewer instructions, same time` | something else limits this cell | Usually memory. Look at the small corpus and at 1 thread. |
| `INVALID` | results differ | Fix the prototype. |

Usual stalls, most of them the prototype's fault: a shared atomic or a debug counter in the loop, a
new branch that mispredicts (compare the `branch misses` columns; one costs about 15 cycles), stores
that split a cache line, spills (`cargo xtask perf asm`).

## Before you close the idea

- **The log closes the version that was built.** Say what limited it.
- **A large profile share is a target.** "X dominates, so nothing can win" is a reason to change X.
- **Copy the unmeasured cells** from the end of the output into `Not measured`. A result at `Q=1` says
  nothing about batches, one metric nothing about the others, a Mac nothing about x86.
- **Repeat a result near the limit** with a second build and on a second VM. One build is one code
  placement, and the release path alone has moved 14% between two builds. Hosts of one machine type
  differ too.
- **Keep the prototype** on a branch (D-153), so that the test can be run again.

## Cases

- D-020 closed the x86 batch kernels because "the shared epilogue dominates". D-154 changed the
  epilogue: 15% to 79% more throughput at `Q=8`.
- A prototype that skips tiles in batches ran at 0.965x on a small cosine store. Its instructions had
  gone down. Without a stray atomic and a mispredicted branch the same cell was 1.009x.
- D-165 looked like a false kill, because it is faster in cache. Counters confirmed the kill: from
  memory it is slower, or at best even, at every prefetch distance tried.
