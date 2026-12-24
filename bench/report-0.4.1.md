# ultrafine 0.4.1 against 0.4.0

Both versions on one machine, measured on two Google Cloud types on 2026-12-24: `c4a-standard-8` (arm Axion, Neoverse V2, 8 cores) with the
tree at `ae3f11d`, and `c4d-standard-8` (AMD EPYC 9B45, 4 cores, SMT off) with the released code (`09e75ed`). The commits between the two
do not change the search code. Four rounds; in each, every step ran once per build, back to back, in an order that rotates by round, in a
fresh process with a fresh store. Script: [`cloud/run_release_ab.sh`](cloud/run_release_ab.sh).

- Times are the mean ms per query of a round, the median of the four rounds. Speed is 0.4.0 time / 0.4.1 time, the median of the per-round
  ratios, with the lowest and highest round. Above 1.00x, 0.4.1 is faster.
- 0.4.0 is built on the VM like 0.4.1. The published 0.4.0 wheel is level with that build (median 0.996 of its time over all
  searches on arm, 1.004 on AMD), except for sparse search on AMD: see below.
- Every graded ultrafine row equals INT16 brute force.
- Of 82 searches on arm, 36 are at least 2% faster in every round and 2 at least 2% slower in every round. The median speed is 1.03x.
- Of the same 82 on AMD, 42 are at least 2% faster in every round and 1 at least 2% slower in every round. The median speed is 1.04x.
- The 1% filter of the 1M searches allows every 100th row. The random 1% filter under "Each change on its own" gains more.
- Not measured here: Intel, 4 threads on arm, and tenants on one thread. For Intel see "Each change on its own".

## Slower on arm

Slower in all four rounds:

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| tenant AND cat < 10 m~4096, Q=1, clustered | 8T / 8C | 0.024 | 0.026 | 0.93x (0.91 to 0.97) |
| fiqa, sparse | 1T | 0.360 | 0.379 | 0.95x (0.91 to 0.98) |
| tenant in {8 tenants} AND cat < 10, Q=1, clustered | 8T / 8C | 0.029 | 0.030 | 0.96x (0.93 to 0.98) |
| scifact, sparse | 1T | 0.059 | 0.062 | 0.96x (0.95 to 0.98) |
| fiqa, hybrid | 8T | 0.877 | 0.898 | 0.98x (0.96 to 0.99) |

## Slower on AMD

Slower in all four rounds:

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| 100k rows, 10.0% of rows | 1T | 0.269 | 0.280 | 0.96x (0.95 to 0.97) |
| arXiv 1M, 1% filter, Q=1 | 4T | 1.190 | 1.237 | 0.96x (0.94 to 0.98) |
| tenant m~65536, Q=1, insertion order | 4T / 4C | 6.389 | 6.592 | 0.96x (0.96 to 0.99) |
| tenant m~4096, Q=1, clustered | 4T | 0.138 | 0.142 | 0.97x (0.93 to 0.99) |
| tenant AND cat < 10 m~4096, Q=1, clustered | 4T / 4C | 0.024 | 0.025 | 0.98x (0.89 to 0.99) |
| tenant m~65536, Q=1, clustered | 4T | 0.900 | 0.918 | 0.98x (0.96 to 0.99) |
| 100k rows, 1.0% of rows | 1T | 0.104 | 0.105 | 0.98x (0.98 to 0.99) |

With the 1% filter and one caller per core, 0.4.1 is 0.94x (0.94 to 1.01), slower in three of four rounds.

Sparse search over fiqa on one thread took 0.239 ms in 0.4.1 and 0.274 ms in 0.4.0, both built on the VM, but the published 0.4.0 wheel
took only 0.212 ms. Against that wheel 0.4.1 is 0.89x (0.86 to 0.91). The wheel and the source build
have the same code, so the difference comes from the build. The published 0.4.1 wheel was not part of this run.

## Each change on its own

Speed of each change against the tree before it, all three machines, from the measurements in [`DECISIONS.md`](../DECISIONS.md) (D-154, D-162,
D-167, D-169). `Q` is the batch size; all cores is 8 threads on arm and 4 on AMD and Intel.

| Search | Threads | arm `c4a` | AMD `c4d` | Intel `c4` |
| :--- | :--- | ---: | ---: | ---: |
| arXiv 100k, no filter, Q=8 | 1 | 1.56x | 1.72x | 1.61x |
| arXiv 100k, no filter, Q=8 | all cores | 1.35x | 1.23x | 1.28x |
| arXiv 1M, no filter, Q=8 | 1 | 1.50x | 1.79x | 1.56x |
| arXiv 1M, no filter, Q=8 | all cores | 1.45x | 1.15x | 1.49x |
| arXiv 1M, random 1% filter, Q=1 | 1 | 1.40x | 1.44x | 1.13x |
| arXiv 1M, random 1% filter, Q=1 | all cores | 1.40x | 0.92x | 1.16x |
| SIFT 1M, L2, Q=1 | 1 | 1.38x | 1.47x | 1.62x |
| SIFT 1M, Dot, Q=1 | 1 | 1.22x | 1.36x | 1.47x |

Known losses on AMD and Intel: with 4 busy AMD cores at 1M rows, 0.95x with a 5% filter, and 0.94x with a 1% filter and one caller per core.
Batches of 2 are up to 6% slower on 4 AMD cores at 1M rows, and 0.88x on Intel at 100k rows with a 10% filter (a noisy measurement).

## All searches on arm

### 100k, no filter

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| arxiv_100k_768d, ultrafine Index (ord, mmap) | 1T | 3.455 | 3.486 | 1.00x (0.97 to 1.00) |
| arxiv_100k_768d, ultrafine Store (cosine, mmap) | 1T | 3.558 | 3.469 | 1.03x (1.01 to 1.03) |
| dbpedia_100k_1536d, ultrafine Index (ord, mmap) | 1T | 7.376 | 7.079 | 1.05x (0.97 to 1.07) |
| dbpedia_100k_1536d, ultrafine Store (cosine, mmap) | 1T | 7.379 | 7.228 | 1.03x (0.96 to 1.06) |
| arxiv_100k_768d, ultrafine Index (ord, mmap) | 8T | 0.563 | 0.563 | 0.99x (0.97 to 1.03) |
| arxiv_100k_768d, ultrafine Store (cosine, mmap) | 8T | 0.588 | 0.591 | 1.00x (0.99 to 1.00) |
| dbpedia_100k_1536d, ultrafine Index (ord, mmap) | 8T | 1.164 | 1.148 | 1.01x (0.99 to 1.11) |
| dbpedia_100k_1536d, ultrafine Store (cosine, mmap) | 8T | 1.182 | 1.170 | 1.02x (0.97 to 1.05) |

### 100k, filter selectivity

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| 0.1% of rows | 1T | 0.067 | 0.060 | 1.13x (1.09 to 1.15) |
| 1.0% of rows | 1T | 0.151 | 0.150 | 1.01x (0.99 to 1.01) |
| 10.0% of rows | 1T | 0.439 | 0.433 | 1.01x (0.98 to 1.05) |
| 100.0% of rows | 1T | 3.578 | 3.518 | 1.02x (1.01 to 1.04) |
| 0.1% of rows | 8T | 0.066 | 0.060 | 1.12x (1.09 to 1.13) |
| 1.0% of rows | 8T | 0.148 | 0.148 | 1.01x (1.00 to 1.02) |
| 10.0% of rows | 8T | 0.224 | 0.220 | 1.02x (1.02 to 1.02) |
| 100.0% of rows | 8T | 0.616 | 0.607 | 1.00x (1.00 to 1.03) |

### arXiv 1M x 768

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| no filter, Q=1 | 1T | 35.361 | 34.815 | 1.01x (1.00 to 1.03) |
| 1% filter, Q=1 | 1T | 3.052 | 2.907 | 1.06x (0.98 to 1.11) |
| no filter, Q=1 | 8T | 5.329 | 5.355 | 1.00x (0.98 to 1.02) |
| no filter, Q=8 | 8T | 1.853 | 1.250 | 1.48x (1.48 to 1.49) |
| no filter, Q=256 | 8T | 1.420 | 1.208 | 1.17x (1.17 to 1.18) |
| no filter, Q=1 | 8T / 8C | 5.085 | 5.064 | 1.00x (0.99 to 1.03) |
| 1% filter, Q=1 | 8T | 0.629 | 0.608 | 1.04x (1.02 to 1.04) |
| 1% filter, Q=8 | 8T | 0.146 | 0.140 | 1.04x (1.03 to 1.07) |
| 1% filter, Q=256 | 8T | 0.066 | 0.062 | 1.06x (1.04 to 1.09) |
| 1% filter, Q=1 | 8T / 8C | 0.422 | 0.405 | 1.04x (1.03 to 1.06) |
| no filter, Q=1, `threads=1` | 1T / 8C | 4.475 | 4.492 | 1.00x (0.99 to 1.00) |
| 1% filter, Q=1, `threads=1` | 1T / 8C | 0.426 | 0.392 | 1.08x (1.07 to 1.10) |

### Sparse and hybrid

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| scifact, sparse | 1T | 0.059 | 0.062 | 0.96x (0.95 to 0.98) |
| scifact, hybrid | 1T | 0.329 | 0.329 | 1.01x (0.96 to 1.02) |
| scifact, hybrid | 8T | 0.327 | 0.327 | 1.00x (0.96 to 1.01) |
| fiqa, sparse | 1T | 0.360 | 0.379 | 0.95x (0.91 to 0.98) |
| fiqa, hybrid | 1T | 1.460 | 1.468 | 1.00x (0.97 to 1.04) |
| fiqa, hybrid | 8T | 0.877 | 0.898 | 0.98x (0.96 to 0.99) |

### Tenant filters, arXiv 1M x 768

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| unfiltered, Q=1, insertion order | 8T | 5.382 | 5.389 | 1.00x (1.00 to 1.04) |
| unfiltered, Q=8, insertion order | 8T | 1.876 | 1.265 | 1.48x (1.47 to 1.49) |
| unfiltered, Q=1, insertion order | 8T / 8C | 5.062 | 5.087 | 0.99x (0.99 to 1.02) |
| tenant m~4096, Q=1, insertion order | 8T | 2.049 | 1.399 | 1.45x (1.42 to 1.50) |
| tenant m~4096, Q=8, insertion order | 8T | 0.129 | 0.126 | 1.02x (1.02 to 1.03) |
| tenant m~4096, Q=1, insertion order | 8T / 8C | 0.279 | 0.177 | 1.57x (1.57 to 1.59) |
| tenant AND cat < 10 m~4096, Q=1, insertion order | 8T | 0.261 | 0.217 | 1.20x (1.11 to 1.32) |
| tenant AND cat < 10 m~4096, Q=8, insertion order | 8T | 0.088 | 0.084 | 1.07x (1.03 to 1.12) |
| tenant AND cat < 10 m~4096, Q=1, insertion order | 8T / 8C | 0.034 | 0.034 | 1.02x (1.00 to 1.10) |
| tenant m~65536, Q=1, insertion order | 8T | 3.453 | 3.156 | 1.10x (1.07 to 1.11) |
| tenant m~65536, Q=8, insertion order | 8T | 0.603 | 0.581 | 1.04x (1.01 to 1.05) |
| tenant m~65536, Q=1, insertion order | 8T / 8C | 2.985 | 2.747 | 1.09x (1.07 to 1.10) |
| tenant AND cat < 10 m~65536, Q=1, insertion order | 8T | 2.581 | 1.803 | 1.46x (1.30 to 1.46) |
| tenant AND cat < 10 m~65536, Q=8, insertion order | 8T | 0.147 | 0.140 | 1.05x (1.01 to 1.09) |
| tenant AND cat < 10 m~65536, Q=1, insertion order | 8T / 8C | 0.394 | 0.219 | 1.79x (1.76 to 1.85) |
| tenant in {8 tenants}, Q=1, insertion order | 8T | 1.500 | 1.083 | 1.39x (1.33 to 1.40) |
| tenant in {8 tenants}, Q=8, insertion order | 8T | 0.136 | 0.131 | 1.04x (1.03 to 1.06) |
| tenant in {8 tenants}, Q=1, insertion order | 8T / 8C | 0.336 | 0.250 | 1.35x (1.34 to 1.37) |
| tenant in {8 tenants} AND cat < 10, Q=1, insertion order | 8T | 0.338 | 0.269 | 1.25x (1.22 to 1.27) |
| tenant in {8 tenants} AND cat < 10, Q=8, insertion order | 8T | 0.085 | 0.077 | 1.08x (1.04 to 1.11) |
| tenant in {8 tenants} AND cat < 10, Q=1, insertion order | 8T / 8C | 0.048 | 0.041 | 1.19x (1.15 to 1.27) |
| cat < 10 (no tenant), Q=1, insertion order | 8T | 4.867 | 4.712 | 1.03x (1.01 to 1.05) |
| cat < 10 (no tenant), Q=8, insertion order | 8T | 0.855 | 0.822 | 1.04x (1.03 to 1.06) |
| cat < 10 (no tenant), Q=1, insertion order | 8T / 8C | 4.051 | 3.962 | 1.03x (1.02 to 1.03) |
| unfiltered, Q=1, clustered | 8T | 5.482 | 5.383 | 1.01x (1.00 to 1.03) |
| unfiltered, Q=8, clustered | 8T | 1.870 | 1.263 | 1.48x (1.47 to 1.49) |
| unfiltered, Q=1, clustered | 8T / 8C | 5.161 | 5.073 | 1.01x (1.00 to 1.03) |
| tenant m~4096, Q=1, clustered | 8T | 0.183 | 0.182 | 1.01x (0.98 to 1.03) |
| tenant m~4096, Q=8, clustered | 8T | 0.056 | 0.055 | 1.02x (0.95 to 1.04) |
| tenant m~4096, Q=1, clustered | 8T / 8C | 0.024 | 0.024 | 1.01x (1.00 to 1.02) |
| tenant AND cat < 10 m~4096, Q=1, clustered | 8T | 0.138 | 0.134 | 1.03x (1.01 to 1.07) |
| tenant AND cat < 10 m~4096, Q=8, clustered | 8T | 0.066 | 0.061 | 1.08x (1.07 to 1.10) |
| tenant AND cat < 10 m~4096, Q=1, clustered | 8T / 8C | 0.024 | 0.026 | 0.93x (0.91 to 0.97) |
| tenant m~65536, Q=1, clustered | 8T | 0.530 | 0.510 | 1.03x (1.02 to 1.07) |
| tenant m~65536, Q=8, clustered | 8T | 0.203 | 0.179 | 1.14x (1.11 to 1.16) |
| tenant m~65536, Q=1, clustered | 8T / 8C | 0.310 | 0.295 | 1.05x (1.00 to 1.09) |
| tenant AND cat < 10 m~65536, Q=1, clustered | 8T | 1.173 | 1.147 | 1.02x (0.98 to 1.05) |
| tenant AND cat < 10 m~65536, Q=8, clustered | 8T | 0.115 | 0.108 | 1.07x (1.04 to 1.08) |
| tenant AND cat < 10 m~65536, Q=1, clustered | 8T / 8C | 0.146 | 0.139 | 1.05x (1.03 to 1.06) |
| tenant in {8 tenants}, Q=1, clustered | 8T | 0.172 | 0.164 | 1.04x (1.03 to 1.06) |
| tenant in {8 tenants}, Q=8, clustered | 8T | 0.078 | 0.070 | 1.10x (1.08 to 1.13) |
| tenant in {8 tenants}, Q=1, clustered | 8T / 8C | 0.039 | 0.039 | 1.00x (0.99 to 1.01) |
| tenant in {8 tenants} AND cat < 10, Q=1, clustered | 8T | 0.172 | 0.166 | 1.04x (1.03 to 1.05) |
| tenant in {8 tenants} AND cat < 10, Q=8, clustered | 8T | 0.063 | 0.058 | 1.08x (1.07 to 1.11) |
| tenant in {8 tenants} AND cat < 10, Q=1, clustered | 8T / 8C | 0.029 | 0.030 | 0.96x (0.93 to 0.98) |
| cat < 10 (no tenant), Q=1, clustered | 8T | 4.854 | 4.699 | 1.03x (1.03 to 1.04) |
| cat < 10 (no tenant), Q=8, clustered | 8T | 0.872 | 0.823 | 1.05x (1.05 to 1.07) |
| cat < 10 (no tenant), Q=1, clustered | 8T / 8C | 4.078 | 3.954 | 1.03x (1.03 to 1.04) |

## All searches on AMD

### 100k, no filter

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| arxiv_100k_768d, ultrafine Index (ord, mmap) | 1T | 2.574 | 1.955 | 1.32x (1.31 to 1.33) |
| arxiv_100k_768d, ultrafine Store (cosine, mmap) | 1T | 2.605 | 1.988 | 1.31x (1.30 to 1.33) |
| dbpedia_100k_1536d, ultrafine Index (ord, mmap) | 1T | 5.021 | 3.795 | 1.34x (1.31 to 1.35) |
| dbpedia_100k_1536d, ultrafine Store (cosine, mmap) | 1T | 5.004 | 3.814 | 1.31x (1.30 to 1.36) |
| arxiv_100k_768d, ultrafine Index (ord, mmap) | 4T | 1.355 | 1.311 | 1.03x (1.02 to 1.04) |
| arxiv_100k_768d, ultrafine Store (cosine, mmap) | 4T | 1.363 | 1.333 | 1.02x (1.00 to 1.03) |
| dbpedia_100k_1536d, ultrafine Index (ord, mmap) | 4T | 3.013 | 2.984 | 1.01x (1.00 to 1.06) |
| dbpedia_100k_1536d, ultrafine Store (cosine, mmap) | 4T | 3.042 | 3.000 | 1.02x (1.00 to 1.07) |

### 100k, filter selectivity

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| 0.1% of rows | 1T | 0.054 | 0.052 | 1.04x (1.02 to 1.04) |
| 1.0% of rows | 1T | 0.104 | 0.105 | 0.98x (0.98 to 0.99) |
| 10.0% of rows | 1T | 0.269 | 0.280 | 0.96x (0.95 to 0.97) |
| 100.0% of rows | 1T | 2.623 | 1.988 | 1.32x (1.28 to 1.33) |
| 0.1% of rows | 4T | 0.054 | 0.052 | 1.05x (1.05 to 1.06) |
| 1.0% of rows | 4T | 0.104 | 0.104 | 1.00x (0.99 to 1.00) |
| 10.0% of rows | 4T | 0.188 | 0.185 | 1.00x (0.97 to 1.06) |
| 100.0% of rows | 4T | 1.379 | 1.341 | 1.03x (1.01 to 1.04) |

### arXiv 1M x 768

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| no filter, Q=1 | 1T | 25.837 | 20.220 | 1.28x (1.26 to 1.29) |
| 1% filter, Q=1 | 1T | 3.516 | 2.387 | 1.47x (1.47 to 1.48) |
| no filter, Q=1 | 4T | 17.446 | 16.840 | 1.04x (1.03 to 1.04) |
| no filter, Q=8 | 4T | 2.736 | 2.380 | 1.15x (1.14 to 1.16) |
| no filter, Q=256 | 4T | 1.491 | 1.114 | 1.35x (1.32 to 1.36) |
| no filter, Q=1 | 4T / 4C | 17.309 | 16.646 | 1.04x (1.03 to 1.08) |
| 1% filter, Q=1 | 4T | 1.190 | 1.237 | 0.96x (0.94 to 0.98) |
| 1% filter, Q=8 | 4T | 0.225 | 0.221 | 1.01x (1.00 to 1.07) |
| 1% filter, Q=256 | 4T | 0.068 | 0.065 | 1.04x (1.03 to 1.08) |
| 1% filter, Q=1 | 4T / 4C | 0.981 | 1.038 | 0.94x (0.94 to 1.01) |
| no filter, Q=1, `threads=1` | 1T / 4C | 9.148 | 8.306 | 1.09x (1.06 to 1.15) |
| 1% filter, Q=1, `threads=1` | 1T / 4C | 1.178 | 0.687 | 1.71x (1.71 to 1.73) |

### Sparse and hybrid

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| scifact, sparse | 1T | 0.045 | 0.039 | 1.16x (1.15 to 1.17) |
| scifact, hybrid | 1T | 0.217 | 0.207 | 1.05x (1.05 to 1.05) |
| scifact, hybrid | 4T | 0.216 | 0.206 | 1.05x (1.04 to 1.05) |
| fiqa, sparse | 1T | 0.274 | 0.239 | 1.15x (1.11 to 1.16) |
| fiqa, hybrid | 1T | 1.096 | 1.018 | 1.08x (1.06 to 1.09) |
| fiqa, hybrid | 4T | 0.746 | 0.715 | 1.05x (1.02 to 1.06) |

### Tenant filters, arXiv 1M x 768

| Search | Threads / callers | 0.4.0 | 0.4.1 | Speed |
| :--- | :--- | ---: | ---: | ---: |
| unfiltered, Q=1, insertion order | 4T | 17.527 | 16.802 | 1.04x (1.04 to 1.05) |
| unfiltered, Q=8, insertion order | 4T | 2.745 | 2.378 | 1.15x (1.09 to 1.15) |
| unfiltered, Q=1, insertion order | 4T / 4C | 17.320 | 16.666 | 1.04x (1.01 to 1.04) |
| tenant m~4096, Q=1, insertion order | 4T | 1.433 | 1.011 | 1.41x (1.39 to 1.43) |
| tenant m~4096, Q=8, insertion order | 4T | 0.152 | 0.146 | 1.04x (0.99 to 1.07) |
| tenant m~4096, Q=1, insertion order | 4T / 4C | 0.464 | 0.342 | 1.35x (1.31 to 1.38) |
| tenant AND cat < 10 m~4096, Q=1, insertion order | 4T | 0.199 | 0.178 | 1.11x (0.97 to 1.14) |
| tenant AND cat < 10 m~4096, Q=8, insertion order | 4T | 0.073 | 0.070 | 1.05x (0.97 to 1.05) |
| tenant AND cat < 10 m~4096, Q=1, insertion order | 4T / 4C | 0.075 | 0.057 | 1.31x (1.16 to 1.36) |
| tenant m~65536, Q=1, insertion order | 4T | 6.736 | 6.779 | 0.98x (0.91 to 1.00) |
| tenant m~65536, Q=8, insertion order | 4T | 1.164 | 1.133 | 1.03x (0.95 to 1.07) |
| tenant m~65536, Q=1, insertion order | 4T / 4C | 6.389 | 6.592 | 0.96x (0.96 to 0.99) |
| tenant AND cat < 10 m~65536, Q=1, insertion order | 4T | 2.198 | 1.537 | 1.43x (1.42 to 1.45) |
| tenant AND cat < 10 m~65536, Q=8, insertion order | 4T | 0.203 | 0.197 | 1.03x (1.02 to 1.04) |
| tenant AND cat < 10 m~65536, Q=1, insertion order | 4T / 4C | 0.762 | 0.547 | 1.40x (1.36 to 1.41) |
| tenant in {8 tenants}, Q=1, insertion order | 4T | 1.225 | 0.970 | 1.26x (1.19 to 1.28) |
| tenant in {8 tenants}, Q=8, insertion order | 4T | 0.161 | 0.156 | 1.03x (0.97 to 1.06) |
| tenant in {8 tenants}, Q=1, insertion order | 4T / 4C | 0.577 | 0.557 | 1.03x (0.99 to 1.07) |
| tenant in {8 tenants} AND cat < 10, Q=1, insertion order | 4T | 0.261 | 0.228 | 1.14x (1.07 to 1.17) |
| tenant in {8 tenants} AND cat < 10, Q=8, insertion order | 4T | 0.072 | 0.070 | 1.03x (1.01 to 1.06) |
| tenant in {8 tenants} AND cat < 10, Q=1, insertion order | 4T / 4C | 0.090 | 0.071 | 1.28x (1.21 to 1.31) |
| cat < 10 (no tenant), Q=1, insertion order | 4T | 11.099 | 10.581 | 1.04x (1.01 to 1.07) |
| cat < 10 (no tenant), Q=8, insertion order | 4T | 1.823 | 1.710 | 1.06x (1.05 to 1.09) |
| cat < 10 (no tenant), Q=1, insertion order | 4T / 4C | 10.324 | 9.895 | 1.03x (1.02 to 1.06) |
| unfiltered, Q=1, clustered | 4T | 17.509 | 16.852 | 1.04x (1.00 to 1.04) |
| unfiltered, Q=8, clustered | 4T | 2.744 | 2.392 | 1.15x (1.13 to 1.15) |
| unfiltered, Q=1, clustered | 4T / 4C | 17.296 | 16.633 | 1.04x (1.00 to 1.04) |
| tenant m~4096, Q=1, clustered | 4T | 0.138 | 0.142 | 0.97x (0.93 to 0.99) |
| tenant m~4096, Q=8, clustered | 4T | 0.048 | 0.048 | 1.00x (0.98 to 1.01) |
| tenant m~4096, Q=1, clustered | 4T / 4C | 0.037 | 0.037 | 1.01x (0.96 to 1.02) |
| tenant AND cat < 10 m~4096, Q=1, clustered | 4T | 0.096 | 0.095 | 0.98x (0.88 to 1.03) |
| tenant AND cat < 10 m~4096, Q=8, clustered | 4T | 0.051 | 0.048 | 1.08x (1.00 to 1.08) |
| tenant AND cat < 10 m~4096, Q=1, clustered | 4T / 4C | 0.024 | 0.025 | 0.98x (0.89 to 0.99) |
| tenant m~65536, Q=1, clustered | 4T | 0.900 | 0.918 | 0.98x (0.96 to 0.99) |
| tenant m~65536, Q=8, clustered | 4T | 0.226 | 0.176 | 1.28x (1.20 to 1.29) |
| tenant m~65536, Q=1, clustered | 4T / 4C | 0.686 | 0.706 | 0.98x (0.97 to 1.06) |
| tenant AND cat < 10 m~65536, Q=1, clustered | 4T | 1.301 | 1.274 | 1.02x (1.00 to 1.13) |
| tenant AND cat < 10 m~65536, Q=8, clustered | 4T | 0.141 | 0.127 | 1.11x (1.09 to 1.12) |
| tenant AND cat < 10 m~65536, Q=1, clustered | 4T / 4C | 0.438 | 0.390 | 1.13x (1.12 to 1.14) |
| tenant in {8 tenants}, Q=1, clustered | 4T | 0.150 | 0.151 | 0.99x (0.98 to 1.10) |
| tenant in {8 tenants}, Q=8, clustered | 4T | 0.063 | 0.057 | 1.12x (1.10 to 1.14) |
| tenant in {8 tenants}, Q=1, clustered | 4T / 4C | 0.054 | 0.055 | 0.98x (0.96 to 1.06) |
| tenant in {8 tenants} AND cat < 10, Q=1, clustered | 4T | 0.110 | 0.118 | 0.94x (0.93 to 1.16) |
| tenant in {8 tenants} AND cat < 10, Q=8, clustered | 4T | 0.050 | 0.047 | 1.07x (1.06 to 1.17) |
| tenant in {8 tenants} AND cat < 10, Q=1, clustered | 4T / 4C | 0.034 | 0.034 | 0.98x (0.87 to 1.15) |
| cat < 10 (no tenant), Q=1, clustered | 4T | 10.957 | 10.437 | 1.05x (1.03 to 1.09) |
| cat < 10 (no tenant), Q=8, clustered | 4T | 1.830 | 1.691 | 1.09x (1.06 to 1.12) |
| cat < 10 (no tenant), Q=1, clustered | 4T / 4C | 10.247 | 9.781 | 1.05x (1.01 to 1.07) |
