# Cloud Benchmark & Tropical Roofline Specification

This specification defines the analytical performance model, hardware caveats, cloud VM configuration, and benchmark protocol for evaluating `ultrafine-vec` and `rig-ultrafine` on Linux `x86_64` and `arm64` servers. Its deliverables are settling **D-058** (multi-slot concurrent batching) and producing the canonical server benchmark tables for `results.md`.

### Run Plan
1. **Sweep (today):** Stages 0–3 on the 16-core machines. They decide D-058.
2. **Final test (today):** Stage 4 on the 8-core machines, built from the release candidate commit, plus the MacBook Air `1T` / `4T` columns locally. Every table is read for irregularities (numbers that disagree with each other or with earlier runs, ExSet below 1.0 for ultrafine, crashes, timeouts, budget overruns) before anything is released. A bug found here is fixed and its tables rerun.
3. **Release:** the maintainer publishes the packages.
4. **Rerun on the release:** the same Stage 4 tables, built from the published version (`bench/cloud/Dockerfile`, `SOURCE=pypi`, or `cargo add` of the published crate). These replace the final-test numbers in `results.md` and name the version.
5. **After the release:** Stage 5 (filter–query correlation, 5M row). Not a release gate.

Readers new to the codebase: start with **Appendix A**. It explains the engine, the Rig adapter, the vocabulary (Q, C, t, slots, scan, thread budget) and every file this run touches.

### Architectural Boundaries
* **Engine boundary:** Dynamic request coalescing stays in `rig-ultrafine` (D-057); `ultrafine-vec` remains synchronous, queue-free, and free of async runtimes.
* **No pre-v1 multi-slot implementation:** D-058 is evaluated experimentally in this run, judged by open-loop p99 (Stage 3b), rather than implemented before v1. Multi-slot behaviour is *emulated in the benchmark harness* (Stages 2b and 3b), not added to the adapter.
* **Core engine freeze:** `rust/src/` and `crates/rig-ultrafine/src/` remain unmodified during cross-machine benchmarking; unexpected hardware variance is diagnosed in the harness or scheduling layer first. Harness changes live in `bench/` and `crates/rig-ultrafine/examples/` only (§5).
* **Measure the Rig path, not a proxy:** Every batch number that feeds D-058 is measured the way `rig-ultrafine` runs a batch in production: on a Tokio runtime, offloaded with `spawn_blocking`, calling `VerifiedStore::search_batch_f64` on a store wrapped with a `ThreadBudget`, with the `SearchOptions` the coalescer builds. Earlier synchronous measurements behaved differently from the async adapter (Tokio workers blocked by scans, wave rhythms at C = 4; see D-050 and D-057), so Python or synchronous Rust timings are cross-checks only, never the decision input.
* **User-equivalent build:** Build without `target-cpu=native` (generic release build, SIMD tier chosen at run time), exactly as a `pip install` / `cargo add` user gets it.

---

## 1. Tropical Roofline Model ($\mathbb{R}_{\max}$)

Single-scan execution is modeled in the **max-plus semiring** $(\mathbb{R} \cup \{-\infty\}, \oplus, \otimes)$, where $\oplus = \max$ models overlapping resource ceilings and $\otimes = +$ models sequential pipeline stages. The model is a guide for *where to look* (kink locations) and for interpreting results; every decision in §4 is taken from measurements, not from model predictions.

### 1.1 Scan Latency Polynomial
For a corpus of Pass-1 scan byte size $B$, batch width $Q \in \{1..8\}$, and $t$ physical cores, wall-clock query/batch latency is bounded below by:

$$T(Q, t) \;=\; \tau_{\text{sync}}(t) \;\otimes\; \Big(\,\underbrace{\frac{B}{B_{\text{sock}}}}_{\text{VM DRAM floor}} \;\oplus\; \underbrace{\frac{B}{t \cdot b_1}}_{\text{per-core BW}} \;\oplus\; \underbrace{\frac{c_0 + Q \cdot c_1}{t}}_{\text{SIMD + epilogue}}\,\Big) \;\otimes\; Q \cdot \tau_{\text{p2}}$$

| Symbol | Meaning | Units / Notes |
| :--- | :--- | :--- |
| $B$ | Bytes streamed in Pass 1 | Read from the index's reported in-RAM size on the VM (≈ 880 MB for `arXiv 1M` 768d INT8; ≈ 88 MB for `arXiv 100k`, per `results.md`) |
| $Q$ | Queries per tile traversal | $Q = 1$ (`search`); $Q \in \{2..8\}$ (`search_batch`). 8 is the adapter's `MAX_BATCH_SIZE` |
| $C$ | Concurrent client callers | $C = 1$ in Stages 1–2; $C = t$ in Stage 0; $C \in \{1, 4, 8, 16\}$ in Stage 3 |
| $t$ | Physical cores per scan | $t \in \{1, 2, 4, 8, 16\}$ on both machines (§3) |
| $s$ | Drain slots (concurrent batches) | $s \in \{1, 2, 4\}$ in Stage 2b; $t = N/s$ |
| $B_{\text{sock}}$ | VM / socket DRAM read ceiling | Measured in Stage 0 (GB/s) |
| $b_1$ | Single-core streaming DRAM read rate | Measured in Stage 0 (GB/s) |
| $c_0$ | Per-tile load and unpack work | Solved in Stage 1 from $Q \in \{1, 2, 8\}$ at $C = 1, t = 1$ |
| $c_1$ | Per-query SIMD MAC + `i64` epilogue work | Solved in Stage 1 from $Q \in \{1, 2, 8\}$ at $C = 1, t = 1$ |
| $\tau_{\text{sync}}(t)$ | Serial setup, Rayon fork-join, heap merge, `spawn_blocking` hand-off | Grows with $t$ and serial merge tail |
| $\tau_{\text{p2}}$ | Per-query Pass-2 exact rescoring | ~14–42 row reads per query; ~0.7 µs/read warm (from `bench_pass_split.py`) |

Because $\otimes$ distributes over $\oplus$ ($a + \max(b, c) = \max(a+b, a+c)$), $T(Q, t)$ expands into a piecewise-affine **tropical polynomial** whose kinks (tropical roots) mark the hardware regime transitions:

1. **Solo-query bandwidth knee ($t_{\text{bw}}^*$):**
   $$t_{\text{bw}}^* \;=\; \left\lceil \frac{B_{\text{sock}}}{b_1} \right\rceil$$
   For $t \ge t_{\text{bw}}^*$, a single query ($C = 1, Q = 1$) saturates $B_{\text{sock}}$, flattening single-query latency scaling.
2. **Batch ridge point ($Q^*$):** The smallest $Q$ at which compute overtakes memory transfer:
   $$\frac{c_0 + Q \cdot c_1}{t} \;\ge\; \frac{B}{\min(B_{\text{sock}},\, t \cdot b_1)}$$
   Below $Q^*$, amortizing tile loads across $Q$ queries increases throughput nearly linearly; above $Q^*$, the kernel is compute-bound.
3. **Leftover service curve (Real-Time Calculus):** When filtered queries bypass the coalescer on 1 thread while a batch runs, their available memory service curve is $\beta_{\text{filt}} = [\beta_{\text{bus}} - \alpha_{\text{batch}}]^+$, explaining why batching reduces bus contention for concurrent filtered traffic.

### 1.2 Analytical Condition for Multi-Slot Batching (D-058)
Suppose $N$ physical cores are partitioned into $s$ concurrent drain slots of $t = N/s$ cores each, with every slot executing a batch of $Q = 8$. Each slot cycle completes $8s$ queries, giving steady-state throughput:

$$\text{QPS}(s) \;=\; \frac{8}{\;\underbrace{\frac{B}{B_{\text{sock}}}}_{\text{invariant in } s} \;\oplus\; \underbrace{\frac{B}{N b_1}}_{\text{invariant in } s} \;\oplus\; \underbrace{\frac{c_0 + 8c_1}{N}}_{\text{invariant in } s} \;\oplus\; \underbrace{\frac{\tau_{\text{sync}}(N/s) + 8\tau_{\text{p2}}}{s}}_{\text{shrinks with } s}\;}$$

* **When $s = 1$ dominates:** The shared DRAM ceiling, the aggregate per-core bandwidth and the aggregate compute are all invariant in $s$. If a single batch of $8$ across $N$ cores already saturates $B_{\text{sock}}$ or total ALU throughput, increasing $s$ yields no throughput gain while increasing batch queuing/completion latency by roughly $s\times$.
* **When $s > 1$ can win:** Only the serial term shrinks with $s$. Splitting into $s > 1$ slots improves throughput only when single-slot $Q = 8$ plateaus at $t_{\text{knee}} < N$ while aggregate DRAM bandwidth remains well below $B_{\text{sock}}$ (due to Rayon barrier width, serial merges, the `spawn_blocking` hand-off, or chiplet/NUMA boundaries).

---

## 2. Model & Hardware Caveats

* **Apple Silicon M5 vs. multi-channel server DDR5:** On Apple M5, one P-core reads ~75–78 GB/s out of a ~90 GB/s that four P cores reach together (D-057). Multi-channel DDR5 server CPUs typically give each core a much smaller fraction of socket bandwidth, allowing unbatched `1T` inter-query parallelism to scale across more cores before saturating DRAM. The software is mostly for servers: the headline `results.md` tables become the Linux `x86_64` and `arm64` **8-core** runs. Headline columns: `x86_64` and `arm64` at `1T`, `4T`, `8T`; MacBook Air (M5) at `1T` and `4T` as a developer-laptop point of interest. Every other laptop table is removed.
* **Soft saturation knees vs. sharp tropical corners:** Real DDR5 memory controllers, bank conflicts, and chiplet interconnects introduce queuing latency above ~75–80% of peak bandwidth, rounding the sharp $\max$ transition. Treat tropical predictions as theoretical floors and kink locators rather than exact p99 models near saturation.
* **Server L3 cache masking on `100k` datasets:** `arXiv 100k` (~88 MB) fits partially or wholly inside large server L3 caches. Anchor D-058's DRAM-wall decision strictly to `arXiv 1M` (~880 MB) so Pass 1 streams from DRAM.
* **SMT / Hyperthreading on `x86_64`:** SMT siblings add no DRAM bandwidth while doubling barrier synchronization and execution-port contention. Boot the `x86_64` VM with `--threads-per-core=1` so every vCPU is a physical core.
* **Batch ratio, to be measured (hypotheses only):** D-019 measured on NEON a ~1.7× throughput gain at $Q = 8$, $t = 1$ (capped by the per-block `i64` epilogue), i.e. $T(8, 1) / T(1, 1) \approx 4.7$, and 3.2–3.6× at $Q = 8$ multi-thread. No `x86_64` batch ratio has ever been measured; D-020 only shows that hoisting work out of the x86 batch kernel gains nothing (0.98–1.03×). Stage 1 measures $T(8,1)/T(1,1)$ on both machines; do not assume a value.
* **SMPL limitation:** Variable-width live coalescing ($Q \in \{1..8\}$) is a Switching Max-Plus Linear (SMPL) system rather than a fixed linear max-plus schedule. Evaluate discrete static policies (`pure 1T inter-query`, `slots = 1`, `slots = s` emulated) instead of adding runtime adaptive slot heuristics.
* **Cloud noise:** Neighbours on a shared host move bandwidth numbers by several percent. Run every configuration **3 times and report the median**; keep the spread in the JSON.

---

## 3. Cloud Instance Specification (GCP)

The run uses two tiers of machines, so nobody pays for 16 cores to wait on long single-configuration table runs:

* **Large tier (Stages 0–3, D-058):** two 16-core VMs, up for ~1 hour. The thread sweeps must come from one memory system, so the low-$t$ points of those curves stay here. They are short: a 1M scan at one thread is ~15 ms, so 200 queries × 3 runs take seconds.
* **8-core tier (Stage 4, the headline `results.md` tables):** two 8-core VMs, up for the long table runs. 8 cores is the budget most published vector-database benchmarks use, so our headline numbers are comparable with theirs. Measuring on a real 8-core VM is cheaper and closer to what a user rents than pinning 8 cores of a 16-core box, which gets a whole socket's L3 and memory controllers to itself.

Both tiers can run at the same time. Delete every instance immediately after copying out the JSON artifacts.

### 3.0 Large tier
Both large machines expose **16 physical cores**, so D-058's "one batch plateaus at 4–8 threads" regime is reachable on both. (With only 8 x86 cores, a batch of 8 would very likely scale to the end of the range, and D-058 would be killed on x86 without its regime ever being tested.)

| Role | GCP Machine Type | CPU Architecture & SIMD | Physical Cores / vCPUs | RAM & Disk | Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`x86_64` Server** | **`c4d-standard-32`**, `--threads-per-core=1` | AMD EPYC Turin (Zen 5); `avx512f`, `avx512bw`, `avx512_vnni`, `avx2` | **16 physical cores** (32 vCPUs billed, 16 visible) | ~124 GiB RAM; `hyperdisk-balanced` | ~2× the `-16` rate; check the GCP pricing page before booking |
| **`arm64` Server** | **`c4a-standard-16`** | Google Axion (Neoverse V2, ARMv9); `asimddp` (`dotprod`), `i8mm` | **16 physical cores** (16 vCPUs, no SMT) | 64 GiB RAM; `hyperdisk-balanced` | ~$0.75–$0.85/hr |

### 3.1 Provisioning & Teardown Commands
~~~bash
ZONE="europe-west4-a"   # pick a zone that offers both families (check below)

# 0. Both machine families must exist in the zone
gcloud compute machine-types list --zones="$ZONE" --filter="name~'^c4[ad]-standard-(16|32)$'"

# 1. x86_64 (AMD EPYC Turin, 16 physical cores, SMT off)
gcloud compute instances create ultrafine-x86 \
  --zone="$ZONE" \
  --machine-type=c4d-standard-32 \
  --threads-per-core=1 \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=100GB \
  --boot-disk-type=hyperdisk-balanced \
  --boot-disk-auto-delete \
  --max-run-duration=4h --instance-termination-action=DELETE

# 2. arm64 (Google Axion / Neoverse V2, 16 physical cores)
gcloud compute instances create ultrafine-arm \
  --zone="$ZONE" \
  --machine-type=c4a-standard-16 \
  --image-family=ubuntu-2404-lts-arm64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=100GB \
  --boot-disk-type=hyperdisk-balanced \
  --boot-disk-auto-delete \
  --max-run-duration=4h --instance-termination-action=DELETE
~~~

`--max-run-duration … DELETE` is a safety net: a forgotten VM deletes itself after 4 hours (use `2h` for the large tier once Stages 0–3 are timed).

### 3.1b 8-core tier (Stage 4)
| Role | GCP Machine Type | Physical Cores | RAM |
| :--- | :--- | :--- | :--- |
| `x86_64` 8-core | `c4d-standard-16`, `--threads-per-core=1` | 8 (16 vCPUs billed) | ~62 GiB |
| `arm64` 8-core | `c4a-standard-8` | 8 | 32 GiB |

Same `gcloud compute instances create` flags as above (names `ultrafine-x86-8`, `ultrafine-arm-8`), with `--max-run-duration=6h`. Same setup (§3.3), plus the competitor engines from `bench/uv.lock` and the Qdrant / Postgres servers (`bench/_competitors.py`).


**Teardown (mandatory after `scp` of `bench/cache/cloud/`):**
~~~bash
gcloud compute instances delete ultrafine-x86 ultrafine-arm ultrafine-x86-8 ultrafine-arm-8 --zone="$ZONE" --quiet
gcloud compute disks list   # must show no ultrafine-* disks
~~~

### 3.2 Cloud Environment Notes
* **Quotas:** Verify regional vCPU quotas for `C4D` (32 vCPUs) and `C4A` (16) before provisioning. Fallbacks if blocked: `c4d-standard-16` with SMT off (8 cores; state in `results.md` that D-058 was not tested past 8 x86 cores), or `c4a-standard-8`.
* **Disk type:** `C4D` and `C4A` require `hyperdisk-balanced` (legacy `pd-ssd` / `pd-balanced` are unsupported).
* **Storage durability baseline:** `c4a-standard-16` does not support Local NVMe (`-lssd`), so `fdatasync` WAL benchmarks on `c4a` measure network-attached Hyperdisk latency; document this in `results.md` (and optionally capture local NVMe `fdatasync` numbers on a `-lssd` variant if needed).
* **Billing hygiene:** Stopping a GCP VM retains attached Hyperdisk charges; always run `instances delete` with `--boot-disk-auto-delete`.

### 3.3 VM Setup (both machines, ~15 min)
~~~bash
sudo apt-get update && sudo apt-get install -y build-essential git sysbench numactl
curl -LsSf https://astral.sh/uv/install.sh | sh                  # uv; then pin with mise or use 0.13.13
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal   # toolchain from rust-toolchain / Dockerfile
# The repo is private: no GitHub credentials on the VMs. Ship it as a git bundle instead
#   (laptop) git bundle create /tmp/ultrafine.bundle main && gcloud compute scp /tmp/ultrafine.bundle <vm>:~ --zone <zone>
git clone ~/ultrafine.bundle ultrafine && cd ultrafine && git checkout <rev>

# Bench venv WITHOUT the `embed` group (torch is not needed; datasets are pre-embedded)
(cd bench && uv sync --frozen --python 3.12)
VIRTUAL_ENV=$PWD/bench/.venv bench/.venv/bin/maturin develop --uv --release --manifest-path rust/Cargo.toml
cargo build --release -p rig-ultrafine --examples

# Data: fetch large datasets on the VM from Hugging Face, never upload them (arXiv 1M is 3 GB)
# 16-core tier (Stages 0-3):
bench/.venv/bin/python bench/fetch_datasets_v2.py --only arxiv768_1m
bench/.venv/bin/python bench/fetch_highdim.py                         # arxiv768_100k, dbpedia1536_100k
bench/.venv/bin/python bench/cloud/prepare.py                         # stores + queries.f32 in bench/cache/cloud/
# 8-core tier (Stage 4): every dataset
bench/.venv/bin/python bench/fetch_datasets_v2.py                     # SIFT-1M, arXiv 50k / 1M, DBpedia 500k
bench/.venv/bin/python bench/fetch_highdim.py
# The BEIR files are small but need torch to re-embed: copy them from the laptop instead
#   (laptop) scp bench/cache/{scifact,nfcorpus,fiqa}__*.npz <vm>:ultrafine/bench/cache/

# Record the machine next to every result
mkdir -p bench/cache/cloud && { lscpu; numactl --hardware; uname -a; git rev-parse HEAD; \
  echo "RUSTFLAGS=${RUSTFLAGS:-<none>}"; } > bench/cache/cloud/machine.txt
~~~

---

## 4. Benchmark Protocol

All timing runs pin with `--cores t` (D-032: `sched_setaffinity` to the first `t` CPUs, thread pools sized to `t`). Do not combine it with `taskset` or `RAYON_NUM_THREADS`. Warm the page cache before each dataset's first timed run (one untimed pass). Every configuration: 3 runs, median reported.

Priority on the large tier: Stages 0 → 1 → 2 → 2b → 3b are mandatory (3b decides D-058 by open-loop p99; also run 3b on the 8-core tier); Stage 3 next; then delete the large VMs. Stage 4 runs on the 8-core tier in parallel.

### Stage 0 — Hardware Topology & Memory Roof ($b_1, B_{\text{sock}}$)
* **Parameters:** $C = t$ independent single-thread readers (no Rayon, no barriers), $t \in \{1, 2, 4, 8, 16\}$. Working set ≥ 2 GiB **per thread**, so reads come from DRAM, not cache.
* **Primary (the engine itself):** $t$ independent processes, each running $Q = 1$ searches on `arXiv 1M` with `--cores 1`, started together. Per-process bytes/s = $B$ / scan time. $b_1$ = the $t = 1$ rate; $B_{\text{sock}}$ = the plateau of the summed rate. This measures our real access pattern.
  ~~~bash
  for t in 1 2 4 8 16; do
    bench/.venv/bin/python bench/cloud/roof.py --processes "$t" arxiv768_1m --out bench/cache/cloud/stage0_roof.jsonl
  done
  ~~~
* **Cross-check (sysbench):** one buffer of 2 GiB per thread. (`--memory-block-size` is the per-thread buffer that sysbench re-reads; at 1M it stays in L2 and measures cache, not DRAM.)
  ~~~bash
  for t in 1 2 4 8 16; do
    sysbench memory --memory-block-size=2G --memory-total-size=256G \
      --memory-oper=read --memory-access-mode=seq --threads="$t" run | grep "transferred"
  done
  ~~~
* **Outputs:** $b_1$, $B_{\text{sock}}$ (GB/s) from both methods, and $t_{\text{bw}}^* = \lceil B_{\text{sock}} / b_1 \rceil$.

### Stage 1 — Single-Core Compute Line ($c_0, c_1$)
* **Parameters:** $C = 1$ caller, $t = 1$ (`--cores 1`; store budget 1 thread, so the scan runs inline on the blocking thread), `arXiv 1M`, $Q \in \{1, 2, 8\}$ (add $Q = 4$ if the three points are not collinear). Measured through the **Rig path** (`spawn_blocking` → `search_batch_f64`), with `bench_pass_split.py` supplying the Pass-2 share $\tau_{\text{p2}}$.
* **Commands:**
  ~~~bash
  bench/.venv/bin/python bench/run_pinned.py --cores 1 -- target/release/examples/bench_rig_concurrent \
    --cores 1 --store bench/cache/cloud/arxiv768_1m --sweep 1,2,4,8 --out bench/cache/cloud/stage1.json
  bench/.venv/bin/python bench/bench_pass_split.py --cores 1 --queries 200 arxiv768_1m  # τ_p2
  ~~~
* **Note — the adapter's dedup is in the numbers:** the adapter always sets `dedup_by_doc_id` (Rig records are `<doc>#<chunk>`), and dedup makes the engine fetch $4k$ candidates instead of $k$, so Pass 2 rescores more rows. On M5 at 100k / 4 threads a batch of 8 costs 3.1 ms with it and 2.4 ms without. `prepare.py` builds the store with doc ids so the bench pays exactly what the adapter pays; `bench_batch.py --store` does not dedup and is therefore ~25% faster. Do not "fix" this gap in the harness.
* **Outputs:** $T_{\text{scan}}(Q, 1) = T(Q, 1) - Q\,\tau_{\text{p2}}$; solve $c_0, c_1$ from $T_{\text{scan}}(Q, 1) = c_0 + Q c_1$; report $T(8,1)/T(1,1)$ per architecture; predicted batch knee
  $$t^*(8) \;\approx\; t_{\text{bw}}^* \cdot \frac{T_{\text{scan}}(8, 1)}{T_{\text{scan}}(1, 1)}$$

### Stage 2 — Tropical Kinks (one batch over $t$)
* **Parameters:** $C = 1$ caller, Rig path, store budget $t \in \{1, 2, 4, 8, 16\}$, `arXiv 1M`, $Q \in \{1, 8\}$.
* **Commands:**
  ~~~bash
  for t in 1 2 4 8 16; do
    bench/.venv/bin/python bench/run_pinned.py --cores "$t" -- target/release/examples/bench_rig_concurrent \
      --cores "$t" --store bench/cache/cloud/arxiv768_1m --sweep 1,8 --out "bench/cache/cloud/stage2_t$t.json"
  done
  ~~~
* **Outputs:** $T(Q, t)$, speedup per doubling $T(Q, t/2) / T(Q, t)$, and achieved Pass-1 bandwidth $\text{BW}(Q, t) = B / T_{\text{scan}}(Q, t)$.
* **Definitions:** One batch **plateaus** at $t_{\text{knee}}$ = the smallest $t$ where the next doubling gives $< 1.3\times$. It **scales to $N$** if every doubling up to $t = N = 16$ gives $\ge 1.3\times$.

### Stage 2b — D-058 Gate: Emulated Slots
Multi-slot is emulated in the harness, so no adapter or engine code changes. One store with an $N = 16$ thread budget (as the adapter builds it); $s$ concurrent `spawn_blocking` tasks, each looping `search_batch_f64` on 8 queries with `SearchOptions.threads = N/s` (the per-call cap: concurrent calls then share the one pool, exactly as slots inside the adapter would). Closed loop, fixed duration, $s \in \{1, 2, 4\}$ (and $s = N/t_{\text{knee}}$ if not already in the set).
* **Command:**
  ~~~bash
  bench/.venv/bin/python bench/run_pinned.py --cores 16 -- target/release/examples/bench_rig_concurrent \
    --cores 16 --store bench/cache/cloud/arxiv768_1m --slots 1,2,4,8 --out bench/cache/cloud/stage2b.json
  # the same at 8 cores, for the 8-core server question
  bench/.venv/bin/python bench/run_pinned.py --cores 8 -- target/release/examples/bench_rig_concurrent \
    --cores 8 --store bench/cache/cloud/arxiv768_1m --slots 1,2,4 --out bench/cache/cloud/stage2b_8.json
  ~~~
* **Outputs:** aggregate QPS, batch p50/p99, achieved aggregate bandwidth $s \cdot B / T_{\text{scan}}$, per $s$.
* **These closed-loop numbers are capacity only.** p99 is the target (web serving), and a closed loop hides queueing, so D-058 is decided in Stage 3b under open-loop load. Keep the closed-loop table for the model: the capacity ratio $\text{QPS}(s)/\text{QPS}(1)$ and $\text{BW}/B_{\text{sock}}$ per $s$.

### Stage 3 — Concurrency Policy Showdown (`rig-ultrafine`)
* **Parameters:** $C \in \{1, 4, 8, 16\}$ concurrent async callers (`bench_rig_concurrent`, Tokio workers = store budget = $N$) on `arXiv 1M` (DRAM regime) and `arXiv 100k` (L3/overhead regime):
  1. **Pure inter-query `1T`:** mode B (offloaded, unbatched, one thread per query).
  2. **D-057 coalescer (`slots = 1`):** mode C, the shipping adapter.
  3. **Multi-slot:** not measurable here. The Stage 2b emulation keeps every slot full (closed loop of batches of 8), which equals live load only at $C \ge 8s$; below that, real slots would run partial batches and would need adapter code. Compare Stage 2b's $s > 1$ QPS with mode C at $C = 16$ as the saturated case only.
* **Command** (per dataset):
  ~~~bash
  for d in arxiv768_1m arxiv768_100k; do
    bench/.venv/bin/python bench/run_pinned.py --cores 16 -- target/release/examples/bench_rig_concurrent \
      --cores 16 --store "bench/cache/cloud/$d" --modes B,C --conc 1,4,8,16 --out "bench/cache/cloud/stage3_$d.json"
  done
  ~~~
* **Outputs:** QPS, p50/p99, ExSet@10, queries per scan, Tokio heartbeat lag, filtered-query p99 in the C = 16 storm (as on M5 in D-057).

### Stage 3b — Open Loop: p99 under constant arrivals (decides D-058)
Requests are due at fixed intervals (request $i$ at $t_0 + i/R$, no randomness) and each latency is counted from its due time, so a server that falls behind pays for every request it delays. Servers at the same offered rates: the real adapter, and emulated slots $s \in \{1, 2, 4\}$ (one shared queue, $s$ drain threads that mirror the adapter's drain, each wave on $N/s$ threads; the $s = 1$ row must match the adapter row, which checks the emulation), and the load-adaptive server `auto <= 4 slots` (`--auto-slots 4`: the 1-slot coalescer at light load; a parked drain opens another slot only when $8(d+1)$ requests are queued for the $d$ waves running, so every slot gets a full wave, and a slot closes when fewer than 8 are queued; waves run on $N/d$ threads, or the whole budget alone; rows also report the mean and max slots per wave). Rates are fractions of capacity (back-to-back waves of 8 on the whole budget, measured first). A row marked `sender late: rerun` means the machine stalled the sender (sender p99 lag > 0.25 ms); rerun it.
* **Command** (per machine, per dataset; 8 and 16 cores):
  ~~~bash
  for d in arxiv768_1m arxiv768_100k; do
    bench/.venv/bin/python bench/run_pinned.py --cores 16 -- target/release/examples/bench_rig_concurrent \
      --cores 16 --store "bench/cache/cloud/$d" --load 0.5,0.8,0.9,1.0,1.1 --slots 1,2,4 --auto-slots 4 \
      --seconds 5 --repeats 3 --out "bench/cache/cloud/stage3b_$d.json"
  done
  ~~~
* **Outputs:** per server and load: offered and achieved QPS, p50 / p99 / p99.9 / max, ExSet@10, sender lag.
* **Decision rule for D-058 (per machine):**
  * **Kill:** no $s > 1$ improves p99 at any load $\le 90\%$, and none sustains a higher achieved QPS at 100–110%.
  * **Trade-off (table with numbers, a candidate for an opt-in or load-adaptive policy):** $s > 1$ worsens p99 at $\le 90\%$ but keeps p99 bounded at $\ge 100\%$ where $s = 1$ diverges. Record the p99 cost at 50/80/90% and the extra sustained QPS.
  * **Win:** some $s > 1$ improves p99 at 80–90% load without a cost at 50%.
  * **Adaptive:** `auto` p99 within noise of the adapter at 50/80/90% (it should open no slots there) and within ~1.5× of the best static $s$ at 100/110%, with achieved QPS at least the 1-slot row's. Then D-058 closes as load-adaptive slots in the adapter (opened only under backlog), not static slots. If some static $s > 1$ has lower capacity than $s = 1$ on a machine (one batch scales to the whole budget), `auto` must not lose achieved QPS to the adapter there either, or it is killed on that machine.
* **M5 (4 cores, arXiv 100k, a fanless laptop whose capacity drifts 2,430 → ~2,040 QPS within a session, so treat the load fractions as approximate):**

  | p99 ms at load | 50% | 80% | 90% | 100% | 110% |
  |---|---:|---:|---:|---:|---:|
  | adapter (1 slot × 4T) | 2.5 | 3.8 | 7.3 | 445 | 1,210 |
  | 2 slots × 2T | 5.7 | 9.5 | 9.9 | 51 | 442 |
  | 4 slots × 1T | 8.4 | 14.7 | 17.2 | 18.7 | 179 |

  Trade-off: below 90% one batch has the best p99 (2–4× better); at and past the 1-slot capacity, slots keep p99 bounded because they sustain ~1.2× the throughput.

  Load-adaptive smoke run (same laptop, 1 repeat × 2 s, capacity 2,549 QPS; p99 ms): adapter 2.3 / 3.4 / 5.7 / 14.2 / 197 at 50/80/90/100/110%; `auto <= 4 slots` 2.7 / 3.5 / 5.3 / 13.0 / 17.3 (mean slots per wave 1.00 up to 90%, 1.53 at 100%, 2.27 at 110%; achieved 2,781 vs 2,551 QPS at 110%); 4 slots × 1T 6.2 / 8.7 / 9.2 / 10.6 / 11.9.

### Stage 4 — Canonical Linux Headline Tables (`results.md`, 8-core tier, `--cores 8`)
Columns: `1T`, `4T` and `8T` on both 8-core machines, each run with `--cores 1`, `--cores 4`, `--cores 8` (every engine and every competitor server capped at that many threads, D-032). The `4T` runs pin 4 of the 8 cores; a cloud VM's memory bandwidth is not partitioned per vCPU, so a separate 4-core VM would measure the same and cost a second setup. The MacBook Air's `1T` / `4T` numbers sit next to them as the laptop column.

1. **`ultrafine` Batching Table (`1T`, `4T`, `8T`):** no batching ($Q = 1$) and batching ($Q = 8$: amortized ms/query, QPS, batch p50/p99), both 8-core machines, for `arXiv 100k`, `arXiv 1M`, `DBpedia 100k`, `SIFT-1M`, with `FAISS IndexFlat` ($Q = 1$ and $Q = 8$) as the exact reference (`bench/bench_batch.py`, `bench/bench_standalone_systems.py`). The full `1T`–`16T` scaling curve comes from the large tier's Stage 2 sweep, labelled as such.
2. **Cross-Engine Server Comparison (`1T`, `4T`, `8T`; `8T` first if time is short):** `ultrafine` against `FAISS` (`Flat`, `SQ8`, `HNSW`), `USearch`, `Qdrant`, `pgvector`, `LanceDB`, and `Chroma`: single-query latency/QPS, RSS/RAM, build time, `ExSet@10`, plus batch rows where supported (`bench_standalone_systems.py`, `bench_standalone_pareto.py`, `bench_filtered.py`). Lowest priority: HNSW builds alone took 94–642 s at 1M on M5. It is rerun later on the published package.
3. **Operational & Durability Tables (8 cores):**
   * **Cold open & RSS:** fresh-process `VerifiedStore` open latency and RSS on `SIFT-1M` and `arXiv 100k/1M` (`bench_standalone_systems.py --only-cold-start`).
   * **Filtered search:** `arXiv 100k` at 1% and 10% selectivity (`bench_filtered.py`).
   * **Linux durability:** WAL write throughput and p50/p99 under `none` (page cache only), `batched` (one `fdatasync` per `max_ops` / `max_ms`), `group_commit` (`fdatasync`, shared by concurrent writers), and `every_op` (`fdatasync`) (`durability_probe.py`).
   * **Mem0 churn:** rows labelled only by the public `fsync_policy` (`none`, `group_commit`, `every_op`). The `none` row replaces today's "`every_op`, `set_fsync_enabled(False)`" row (`bench_integrations_mem0.py`); `none` still syncs on checkpoint and close, so it is the stricter comparison.
   * **Disk caveat, stated under every write table:** both VMs write to network-attached `hyperdisk-balanced` (§3.2), so `fdatasync` cost is Hyperdisk round-trip latency, not local NVMe; the M5 column uses `F_FULLFSYNC` on internal NVMe.
4. **Laptop column:** the MacBook Air (M5) `1T` and `4T` rows of tables 1 and 2, rerun locally with the same scripts and the same commit, labelled as a developer laptop. Remove the other laptop tables from `results.md`.
5. **Retrieval quality with confidence intervals (machine-independent; run locally):** `run_beir_parity.py`, `bench_sparse_hybrid.py` and `gate_linear_hybrid.py` save per-query nDCG@10 (today they keep only the mean) and report:
   * paired bootstrap 95% CIs (1,000 resamples over per-query ΔnDCG@10) for ultrafine vs the FP32 exact oracle, dense vs RRF hybrid, and dense vs linear hybrid;
   * the oracle gap $\text{nDCG}_{\text{FP32}} - \text{nDCG}_{\text{ultrafine}}$ next to ExSet@10;
   * a disagreement count: queries where hybrid brought a relevant document into the top 10, vs queries where it only reordered.
   The linear-hybrid weights are tuned on the test qrels today: tune them on a held-out split of the queries, or label those rows as an upper bound.
6. **Hygiene before `results.md` is frozen:**
   * Every number comes from a JSON in `bench/cache/`; no scratch runs (today: filtered sparse search in §7, the DBpedia 100k 1T reruns in §2).
   * Integration cold-start rows: median of 3 fresh processes (the standalone rows already are).
   * LangChain and Mem0 filtered rows: the first-query payload-index build latency in parentheses (D-044 builds the index on first use).
   * §7 states that `rrf_fuse` is exact over the dense and sparse top-50 lists, while `search_hybrid` is exact over the whole corpus.

### Stage 5 — After the release (not a release gate)
Runs on the 8-core tier after the rerun on the published version; none of it blocks the release.

1. **Filter–query correlation:** `arXiv 100k`, k-means cluster id as a payload field (100 clusters for ~1% selectivity, 20 for ~5%). Each query runs three predicates at the same selectivity: **positive** (the cluster nearest the query), **uncorrelated** (the existing modulo `bucket`; every current predicate is a modulo, so today's sweep is this case only), **negative** (the cluster farthest from the query). Engines: ultrafine, FAISS Flat + IDSelector, Qdrant Edge HNSW+INT8, pgvector HNSW iterative, FAISS HNSW + IDSelector (`bench_standalone_systems.py` filter section). Outputs: p50/p99, ExSet@10 vs filtered FP32, and ultrafine's exact rows read. Hypothesis to test, not assume: ultrafine's scan time tracks the allowed count only, while its Pass-2 reads and the HNSW engines' recall move with correlation.
2. **5M × 768 exact scaling row:** real vectors only, no perturbed copies of `arXiv 1M` (near-duplicates inflate the Pass-2 boundary set); if the source has fewer than 5M rows, use its largest real size and name it. `1T`, `4T`, `8T`, $Q = 1$ and $Q = 8$ (batch p50/p99 and amortized ms/query), against FAISS `IndexFlatIP` FP32 only, plus one 1% filtered exact row. No HNSW builds. Not on Spot (preemption breaks the 3-run medians). Memory: FAISS FP32 at 5M × 768 is 15.4 GB and `c4a-standard-8` has 32 GiB, so each engine runs in its own process and the source vectors are read through `mmap`, never held twice.

---

## 5. Harness (ready)

All of it is in `bench/` and `crates/rig-ultrafine/examples/`; neither `rust/src/` nor `crates/rig-ultrafine/src/` changed. `cargo xtask verify` type-checks the Rig examples (`clippy --workspace --all-targets`), so a rig-core upgrade cannot silently break them; timing runs happen only on the VMs.

Not ready yet (Stage 4 items 3, 5, 6 and Stage 5): the `none` Mem0 row, per-query nDCG output and the bootstrap, the cold-start repeats and index-build timing in the integration benches, and the correlated filter predicates. All are `bench/` changes.

| Item | Where | Usage |
| :--- | :--- | :--- |
| Thread count | `bench_rig_concurrent.rs` | `--cores N`: Tokio workers and store `ThreadBudget`. Affinity comes from `run_pinned.py --cores N`; the binary warns on Linux if it sees more CPUs than `--cores` |
| Prebuilt store | `bench_rig_concurrent.rs` | `--store DIR`: opens `DIR/store` mmap-backed, queries from `DIR/queries.f32` |
| Sweep | `bench_rig_concurrent.rs` | `--sweep 1,2,8`: one caller, waves of Q exactly as the coalescer runs them (`spawn_blocking`; Q = 1 → `search_f64`, Q > 1 → `search_batch_f64`; adapter options) |
| Slot emulation | `bench_rig_concurrent.rs` | `--slots 1,2,4`: $s$ concurrent wave loops of 8, each with `threads = cores / s` on the one pool ($s$ must divide `--cores`) |
| Adaptive slots | `bench_rig_concurrent.rs` | `--auto-slots MAX` (open loop only): one more server, `auto <= MAX slots`, that opens up to `MAX` slots only while full waves queue (`AutoServer`); rows add `slots_mean` / `slots_max` |
| Modes table | `bench_rig_concurrent.rs` | `--modes B,C --conc 1,4,8,16` (default: all of A, B, C) |
| Repeats, output | `bench_rig_concurrent.rs` | `--repeats 3` (medians; QPS min/max kept), `--seconds 3` per sweep / slot point, `--queries 200`, `--out FILE.json`; every row reports ExSet@10 against a sequential reference |
| Diagnostic | `bench_rig_concurrent.rs` | `--direct`: sweep / slot waves without `spawn_blocking`, to isolate the hand-off cost (on M5 it is within noise) |
| Dataset subset | `bench/fetch_datasets_v2.py` | `--only sift arxiv_50k arxiv768_1m dbpedia1536_500k` |
| Store prep | `bench/cloud/prepare.py` | Builds `bench/cache/cloud/<name>/{store,queries.f32}` (default `arxiv768_1m arxiv768_100k`) with adapter-shaped ids |
| Engine roof | `bench/cloud/roof.py` | `--processes t`: $t$ single-thread scanners on distinct CPUs, read-only opens, summed GB/s, `--out FILE.jsonl` |

**Smoke run on the MacBook Air (M5, arXiv 100k, 4 threads), for orientation:** roof $b_1$ = 76 GB/s, two processes 81 GB/s total (the bus). Sweep: $Q = 1$ 1.21 ms, $Q = 8$ 3.1 ms per batch (2,560 QPS). Slots: $s = 1$ × 4 threads 2,595 QPS, $s = 2$ × 2 3,374, $s = 4$ × 1 3,700 (batch p50 8.7 ms). On 100k that already exceeds the 1.15× bar, while D-057 measured one drain slot *per core* under live coalescing at 1,559 vs 2,079 QPS (C = 8). The difference: here every slot always has a full batch of 8 (the saturated case, $C \ge 8s$), while live coalescing at C = 8 split into 4 slots gives each about 2 queries. On arXiv 1M the same laptop gives: batch of 8 at 1 / 2 / 4 threads 58.5 / 35.0 / 24.1 ms; slots $s = 1$ × 4 316 QPS (p99 28 ms), $s = 2$ × 2 343 (1.09×), $s = 4$ × 1 379 (1.20×, p99 92 ms = 3.3×), so slots fail the bar at 1M. A profile of the 4-thread batch at 1M puts ~80% of CPU samples in the batch SIMD kernel (`score_tiles_batch`) and ~4% in the per-query finish (exact rescoring, merges); at 100k the finish is ~12–15%. Fixed per-batch costs explain why slots help at 100k and barely at 1M; the sub-linear 1 → 4 thread scaling sits inside the kernel (on a passively cooled laptop, likely lower all-core clocks), which the VMs measure cleanly. So the emulation is an upper bound for slots: if it does not clear the bar on arXiv 1M, D-058 is killed; if it does, the result holds only at saturation and D-058 is tabled with that limit stated.

---

## Appendix A — Orientation for Someone New to the Codebase

### A.1 What is being measured
* **`ultrafine-vec`** (`rust/`, Python package `ultrafine_vec`) is an *exact* vector search engine: it returns the true top-k, not an approximation. Each query does:
  * **Pass 1 (scan):** stream the whole quantized table (INT8 codes, ≈ 880 MB for 1M × 768) from RAM and compute integer dot products with SIMD (AVX-512/AVX2 on x86, NEON `dotprod`/`i8mm` on arm64). This is memory-bandwidth-bound; it is what the roofline models.
  * **Pass 2 (exact rescoring):** re-read a few dozen candidate rows at higher precision (INT16, memory-mapped) and prove the final order.
* **Batching:** `search_batch` scores up to 8 queries per pass over each tile, so the table is read once for 8 queries. On a memory-bound scan this is the main lever.
* **`VerifiedIndex`** is the bare index; **`VerifiedStore`** adds ids, payloads, filters, WAL durability and persistence. The Rig adapter uses `VerifiedStore`.
* **`rig-ultrafine`** (`crates/rig-ultrafine/`) adapts the store to [Rig](https://github.com/0xPlaygrounds/rig), a Rust framework for LLM agents. It is async (Tokio):
  * Store work runs in `tokio::task::spawn_blocking`, so a scan never blocks an async worker.
  * A **coalescer** (`src/coalesce.rs`) batches concurrent queries: the first caller scans alone; callers arriving meanwhile queue; when the scan ends, up to 8 queued queries run as one `search_batch_f64`. Filtered queries bypass it.

### A.2 Vocabulary
| Term | Meaning |
| :--- | :--- |
| $Q$ | Queries in one batch scan (1 = plain `search`, max 8) |
| $C$ | Concurrent callers (Tokio tasks issuing `top_n`) |
| $t$, `--cores t` | Physical cores used. `--cores` pins the process to the first $t$ CPUs and sizes every thread pool (D-032) |
| Thread budget | `ThreadBudget` (`rust/src/threads.rs`): the one Rayon pool a store owns. `SearchOptions.threads` caps how many of its threads one call may use; `Some(1)` runs inline |
| Slot | One concurrently running batch. Today there is exactly one (D-057). D-058 asks whether several, each on $N/s$ threads, beat one |
| Exact / ExSet@10 | Fraction of queries whose top-10 set equals the brute-force FP32 top-10 |
| D-NNN | An entry in `DECISIONS.md`, the project's append-only decision log |

### A.3 Decisions this run touches
* **D-019:** batched scan on NEON: 3.2–3.6× throughput at $Q = 8$ multi-thread, ~1.7× at 1 thread.
* **D-020:** x86 batch-kernel micro-optimisations gain nothing (0.98–1.03×).
* **D-032:** every benchmark takes `--cores` and pins to real cores.
* **D-050 → D-057:** the async Rig adapter and its always-on coalescer; measured on M5 at 4 cores, 100k.
* **D-058:** the question of this run: split a large thread budget into several concurrent batches? Kill if one batch scales to the full budget on every target.

### A.4 Files
| Path | Role |
| :--- | :--- |
| `rust/src/` | Engine (frozen for this run) |
| `rust/src/threads.rs` | `ThreadBudget`, `Threads` per-call cap |
| `crates/rig-ultrafine/src/lib.rs`, `src/coalesce.rs` | Rig adapter and coalescer (frozen) |
| `crates/rig-ultrafine/examples/bench_rig_concurrent.rs` | Rig concurrency bench: modes B (unbatched) / C (coalesced); gains `--sweep`, `--slots` (§5) |
| `bench/bench_pass_split.py` | Per-pass timing (Pass 1 vs Pass 2), $Q = 1$ |
| `bench/bench_batch.py` | `search_batch` vs a loop of `search` (Python cross-check, Stage 4 table) |
| `bench/bench_standalone_systems.py`, `bench_filtered.py`, `durability_probe.py` | Stage 4 tables |
| `bench/_cores.py`, `bench/run_pinned.py` | Core pinning (`--cores`), run any command pinned |
| `bench/fetch_datasets_v2.py` | Downloads datasets into `bench/cache/` |
| `bench/cloud/Dockerfile` | Portable image: generic release build, `SOURCE=local` or `pypi` (for the later published-artifact rerun) |
| `bench/results.md` | Where the tables end up |
| `DECISIONS.md` | Decision log; D-058 is closed there after the run |

### A.5 Pitfalls
* Never build with `RUSTFLAGS=-C target-cpu=native`: users get the generic build with run-time SIMD dispatch. Record `RUSTFLAGS` in `machine.txt`.
* Never combine `taskset`/`RAYON_NUM_THREADS` with `--cores`; `--cores` already sets both.
* Never time the first pass over a dataset: it measures the page cache filling from disk.
* `arXiv 100k` may sit in L3; decide D-058 from `arXiv 1M` only.
* Do not run benchmarks in CI or under `cargo xtask verify`; verify only compiles the benchmark targets.
* Delete both VMs and check `gcloud compute disks list` before leaving.
