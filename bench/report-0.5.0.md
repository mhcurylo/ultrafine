# ultrafine 0.5.0-rc.1 against 0.4.1

Both versions on one machine, measured on three Google Cloud types on 2026-12-28: `c4-standard-8` (Intel Xeon Platinum 8581C, 4 cores, SMT
off), `c4d-standard-8` (AMD EPYC 9B45, 4 cores, SMT off) and `c4a-standard-8` (arm Axion, Neoverse V2, 8 cores). Both versions were built on
the machine, 0.5.0-rc.1 from `b91602f`. Four rounds; in each, every step ran once per build, back to back, in an order that rotates by round,
in a fresh process with a fresh store. Script: [`cloud/run_release_ab.sh`](cloud/run_release_ab.sh).

- Times are the p50 of one call in ms (for sparse and hybrid search the p50 of one query), the median of the four rounds. Speed is 0.4.1
  time / 0.5.0-rc.1 time, the median of the per-round ratios. Above 1.00x, 0.5.0-rc.1 is faster.
- The published 0.4.1 wheel is level with the 0.4.1 built on the machine: median 1.00x on each machine.
- All 2,592 graded results equal INT16 brute force.
- The 1% filter of the arXiv 1M searches allows every 100th row.
- Not measured here: L2, dimensions other than 384, 768 and 1536, tenants on one thread, writes, and open-loop load.

| | Intel | AMD | arm |
| :--- | ---: | ---: | ---: |
| Searches | 78 | 78 | 78 |
| Median speed | 2.06x | 2.70x | 1.73x |
| At least 2% faster in every round | 67 | 69 | 73 |
| Slower in every round | 7 | 3 | 0 |

## Slower

Slower in all four rounds. Every one is a search without a filter over 1M rows; none on arm:

| Machine | Search | Threads | 0.4.1 | 0.5.0-rc.1 | Speed |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Intel | no filter, one query, insertion order | all cores | 13.6 | 13.8 | 0.98x (0.97 to 1.00) |
| Intel | no filter, one query, insertion order | all cores, one caller per core | 39.8 | 41.8 | 0.95x (0.94 to 0.97) |
| Intel | no filter, one query, clustered | all cores | 13.8 | 14.0 | 0.99x (0.97 to 0.99) |
| Intel | no filter, one query, clustered | all cores, one caller per core | 40.7 | 42.1 | 0.97x (0.94 to 0.98) |
| Intel | no filter, one query | all cores | 13.6 | 14.1 | 0.97x (0.96 to 0.97) |
| Intel | no filter, one query | all cores, one caller per core | 40.3 | 42.3 | 0.96x (0.94 to 0.96) |
| Intel | no filter, one query | 1 thread, one caller per core | 54.1 | 56.9 | 0.95x (0.95 to 0.96) |
| AMD | no filter, batch of 8, insertion order | all cores | 18.7 | 19.1 | 0.98x (0.98 to 0.98) |
| AMD | no filter, batch of 8, clustered | all cores | 18.8 | 19.0 | 0.99x (0.98 to 0.99) |
| AMD | no filter, batch of 8 | all cores | 18.8 | 19.0 | 0.99x (0.98 to 0.99) |

The searches named "insertion order" and "clustered" come from the tenant benchmark, which runs the same unfiltered scan on its own stores.

## All searches

Cells read 0.4.1 → 0.5.0-rc.1, then the speed.

### arXiv 1M

| Search | Threads | Intel | AMD | arm |
| :--- | :--- | ---: | ---: | ---: |
| no filter, one query | 1 thread, one caller per core | 54.1 → 56.9, 0.95x | 33.5 → 31.8, 1.05x | 36.2 → 34.9, 1.04x |
| 1% filter, one query | 1 thread, one caller per core | 3.69 → 0.679, 5.43x | 2.69 → 0.242, 11.11x | 2.86 → 0.474, 6.05x |
| no filter, one query | 1 thread | 52.1 → 51.8, 1.01x | 19.7 → 18.4, 1.07x | 34.1 → 25.1, 1.35x |
| 1% filter, one query | 1 thread | 2.99 → 0.523, 5.75x | 2.32 → 0.216, 10.70x | 2.72 → 0.425, 6.39x |
| no filter, one query | all cores | 13.6 → 14.1, 0.97x | 16.6 → 16.3, 1.02x | 5.29 → 4.22, 1.25x |
| no filter, batch of 8 | all cores | 23.1 → 20.5, 1.12x | 18.8 → 19.0, 0.99x | 9.87 → 8.44, 1.17x |
| no filter, batch of 256 | all cores | 526 → 446, 1.19x | 272 → 208, 1.31x | 302 → 256, 1.18x |
| no filter, one query | all cores, one caller per core | 40.3 → 42.3, 0.96x | 49.9 → 48.7, 1.02x | 15.7 → 12.5, 1.26x |
| 1% filter, one query | all cores | 1.06 → 0.306, 3.45x | 1.15 → 0.144, 7.98x | 0.642 → 0.192, 3.34x |
| 1% filter, batch of 8 | all cores | 1.69 → 0.516, 3.31x | 1.57 → 0.318, 4.93x | 1.13 → 0.441, 2.56x |
| 1% filter, batch of 256 | all cores | 18.1 → 9.31, 1.96x | 13.5 → 6.89, 1.98x | 13.0 → 7.17, 1.82x |
| 1% filter, one query | all cores, one caller per core | 3.76 → 0.817, 4.59x | 4.07 → 0.318, 12.80x | 3.38 → 0.657, 5.13x |

### Tenants, arXiv 1M

| Search | Threads | Intel | AMD | arm |
| :--- | :--- | ---: | ---: | ---: |
| no filter, one query, insertion order | all cores | 13.6 → 13.8, 0.98x | 16.7 → 16.3, 1.03x | 5.29 → 4.20, 1.26x |
| no filter, batch of 8, insertion order | all cores | 23.3 → 20.3, 1.14x | 18.7 → 19.1, 0.98x | 9.91 → 8.46, 1.17x |
| no filter, one query, insertion order | all cores, one caller per core | 39.8 → 41.8, 0.95x | 49.8 → 48.7, 1.02x | 16.1 → 12.5, 1.30x |
| tenant of 4k rows, one query, insertion order | all cores | 2.18 → 0.225, 9.85x | 0.975 → 0.147, 6.65x | 1.40 → 0.270, 5.19x |
| tenant of 4k rows, batch of 8, insertion order | all cores | 1.27 → 0.340, 3.75x | 0.977 → 0.313, 3.13x | 0.882 → 0.354, 2.49x |
| tenant of 4k rows, one query, insertion order | all cores, one caller per core | 2.28 → 0.283, 8.08x | 1.31 → 0.194, 6.76x | 1.38 → 0.264, 5.24x |
| tenant of 4k rows and `cat < 10`, one query, insertion order | all cores | 0.229 → 0.066, 3.45x | 0.166 → 0.036, 4.62x | 0.190 → 0.064, 2.90x |
| tenant of 4k rows and `cat < 10`, batch of 8, insertion order | all cores | 0.507 → 0.190, 2.64x | 0.497 → 0.124, 4.00x | 0.569 → 0.207, 2.69x |
| tenant of 4k rows and `cat < 10`, one query, insertion order | all cores, one caller per core | 0.276 → 0.082, 3.39x | 0.211 → 0.037, 5.71x | 0.230 → 0.139, 1.65x |
| tenant of 65k rows, one query, insertion order | all cores | 8.09 → 1.05, 7.70x | 6.66 → 1.21, 5.51x | 3.17 → 0.836, 3.80x |
| tenant of 65k rows, batch of 8, insertion order | all cores | 10.4 → 1.65, 6.30x | 8.38 → 1.86, 4.52x | 4.41 → 1.19, 3.71x |
| tenant of 65k rows, one query, insertion order | all cores, one caller per core | 30.6 → 3.63, 8.46x | 25.5 → 4.00, 6.39x | 16.3 → 3.66, 4.41x |
| tenant of 65k rows and `cat < 10`, one query, insertion order | all cores | 2.21 → 0.491, 4.48x | 1.50 → 0.232, 6.47x | 1.75 → 0.432, 4.02x |
| tenant of 65k rows and `cat < 10`, batch of 8, insertion order | all cores | 1.30 → 0.531, 2.45x | 1.31 → 0.316, 4.15x | 1.05 → 0.506, 2.07x |
| tenant of 65k rows and `cat < 10`, one query, insertion order | all cores, one caller per core | 2.59 → 0.556, 4.66x | 2.12 → 0.242, 8.83x | 1.92 → 0.450, 4.28x |
| 8 tenants, one query, insertion order | all cores | 1.58 → 0.222, 7.20x | 0.718 → 0.144, 4.98x | 1.01 → 0.240, 4.21x |
| 8 tenants, batch of 8, insertion order | all cores | 1.13 → 0.352, 3.20x | 0.896 → 0.305, 2.93x | 0.852 → 0.376, 2.27x |
| 8 tenants, one query, insertion order | all cores, one caller per core | 1.58 → 0.250, 6.35x | 1.10 → 0.174, 6.33x | 1.11 → 0.299, 3.72x |
| 8 tenants and `cat < 10`, one query, insertion order | all cores | 0.212 → 0.105, 2.04x | 0.175 → 0.060, 2.94x | 0.191 → 0.093, 2.04x |
| 8 tenants and `cat < 10`, batch of 8, insertion order | all cores | 0.468 → 0.226, 2.09x | 0.468 → 0.146, 3.19x | 0.512 → 0.233, 2.21x |
| 8 tenants and `cat < 10`, one query, insertion order | all cores, one caller per core | 0.250 → 0.115, 2.15x | 0.218 → 0.061, 3.58x | 0.232 → 0.135, 1.73x |
| `cat < 10`, one query, insertion order | all cores | 12.3 → 1.87, 6.59x | 10.2 → 2.31, 4.42x | 4.58 → 1.69, 2.72x |
| `cat < 10`, batch of 8, insertion order | all cores | 16.6 → 2.99, 5.60x | 13.2 → 3.31, 3.98x | 6.16 → 2.00, 3.08x |
| `cat < 10`, one query, insertion order | all cores, one caller per core | 45.2 → 5.67, 8.00x | 38.4 → 7.43, 5.16x | 27.1 → 8.17, 3.30x |
| no filter, one query, clustered | all cores | 13.8 → 14.0, 0.99x | 16.7 → 16.4, 1.01x | 5.32 → 4.19, 1.27x |
| no filter, batch of 8, clustered | all cores | 23.3 → 20.7, 1.13x | 18.8 → 19.0, 0.99x | 9.90 → 8.46, 1.17x |
| no filter, one query, clustered | all cores, one caller per core | 40.7 → 42.1, 0.97x | 49.8 → 49.2, 1.01x | 15.8 → 12.4, 1.27x |
| tenant of 4k rows, one query, clustered | all cores | 0.199 → 0.144, 1.39x | 0.128 → 0.071, 1.78x | 0.164 → 0.116, 1.40x |
| tenant of 4k rows, batch of 8, clustered | all cores | 0.457 → 0.241, 1.89x | 0.312 → 0.142, 2.21x | 0.369 → 0.253, 1.45x |
| tenant of 4k rows, one query, clustered | all cores, one caller per core | 0.209 → 0.138, 1.51x | 0.136 → 0.076, 1.80x | 0.182 → 0.176, 1.03x |
| tenant of 4k rows and `cat < 10`, one query, clustered | all cores | 0.151 → 0.048, 3.16x | 0.089 → 0.026, 3.48x | 0.117 → 0.043, 2.71x |
| tenant of 4k rows and `cat < 10`, batch of 8, clustered | all cores | 0.410 → 0.148, 2.79x | 0.338 → 0.106, 3.17x | 0.393 → 0.163, 2.44x |
| tenant of 4k rows and `cat < 10`, one query, clustered | all cores, one caller per core | 0.165 → 0.088, 1.87x | 0.092 → 0.029, 3.21x | 0.172 → 0.121, 1.41x |
| tenant of 65k rows, one query, clustered | all cores | 0.913 → 0.555, 1.64x | 0.870 → 0.588, 1.48x | 0.528 → 0.399, 1.32x |
| tenant of 65k rows, batch of 8, clustered | all cores | 1.80 → 1.19, 1.53x | 1.27 → 0.808, 1.58x | 1.31 → 0.885, 1.48x |
| tenant of 65k rows, one query, clustered | all cores, one caller per core | 2.54 → 1.77, 1.43x | 2.59 → 2.11, 1.23x | 1.88 → 1.41, 1.35x |
| tenant of 65k rows and `cat < 10`, one query, clustered | all cores | 1.38 → 0.495, 2.80x | 1.24 → 0.204, 6.04x | 1.11 → 0.355, 3.13x |
| tenant of 65k rows and `cat < 10`, batch of 8, clustered | all cores | 1.10 → 0.488, 2.27x | 0.866 → 0.284, 3.03x | 0.787 → 0.432, 1.82x |
| tenant of 65k rows and `cat < 10`, one query, clustered | all cores, one caller per core | 1.61 → 0.565, 2.86x | 1.51 → 0.208, 7.28x | 1.34 → 0.387, 3.46x |
| 8 tenants, one query, clustered | all cores | 0.161 → 0.120, 1.36x | 0.129 → 0.081, 1.60x | 0.144 → 0.114, 1.26x |
| 8 tenants, batch of 8, clustered | all cores | 0.490 → 0.272, 1.77x | 0.379 → 0.194, 1.95x | 0.462 → 0.295, 1.56x |
| 8 tenants, one query, clustered | all cores, one caller per core | 0.173 → 0.131, 1.32x | 0.132 → 0.088, 1.51x | 0.214 → 0.213, 1.00x |
| 8 tenants and `cat < 10`, one query, clustered | all cores | 0.122 → 0.051, 2.38x | 0.081 → 0.026, 3.15x | 0.110 → 0.046, 2.36x |
| 8 tenants and `cat < 10`, batch of 8, clustered | all cores | 0.375 → 0.158, 2.40x | 0.322 → 0.104, 3.10x | 0.361 → 0.162, 2.24x |
| 8 tenants and `cat < 10`, one query, clustered | all cores, one caller per core | 0.144 → 0.078, 1.86x | 0.095 → 0.030, 3.13x | 0.175 → 0.122, 1.43x |
| `cat < 10`, one query, clustered | all cores | 12.2 → 1.90, 6.47x | 10.3 → 2.24, 4.58x | 4.55 → 1.69, 2.70x |
| `cat < 10`, batch of 8, clustered | all cores | 16.6 → 3.04, 5.46x | 13.1 → 3.26, 4.03x | 6.17 → 1.99, 3.09x |
| `cat < 10`, one query, clustered | all cores, one caller per core | 44.8 → 5.72, 7.85x | 38.2 → 6.80, 5.56x | 27.3 → 7.95, 3.44x |

### Sparse and hybrid

| Search | Threads | Intel | AMD | arm |
| :--- | :--- | ---: | ---: | ---: |
| scifact, sparse | 1 thread | 0.051 → 0.050, 1.01x | 0.039 → 0.038, 1.01x | 0.062 → 0.060, 1.04x |
| scifact, hybrid | 1 thread | 0.309 → 0.265, 1.16x | 0.209 → 0.156, 1.35x | 0.329 → 0.277, 1.19x |
| fiqa, sparse | 1 thread | 0.324 → 0.319, 1.00x | 0.236 → 0.235, 1.01x | 0.381 → 0.381, 1.00x |
| fiqa, hybrid | 1 thread | 1.53 → 1.43, 1.06x | 1.01 → 0.895, 1.13x | 1.49 → 1.23, 1.21x |
| scifact, hybrid | all cores | 0.305 → 0.258, 1.18x | 0.208 → 0.154, 1.35x | 0.331 → 0.275, 1.22x |
| fiqa, hybrid | all cores | 0.956 → 0.879, 1.08x | 0.706 → 0.620, 1.14x | 0.918 → 0.865, 1.06x |

### arXiv 100k, runs of consecutive rows

| Search | Threads | Intel | AMD | arm |
| :--- | :--- | ---: | ---: | ---: |
| 0.1% of rows | 1 thread | 0.045 → 0.021, 2.17x | 0.043 → 0.016, 2.69x | 0.045 → 0.023, 1.96x |
| 1% of rows | 1 thread | 0.140 → 0.061, 2.27x | 0.095 → 0.052, 1.82x | 0.128 → 0.074, 1.73x |
| 10% of rows | 1 thread | 0.522 → 0.438, 1.19x | 0.267 → 0.190, 1.41x | 0.398 → 0.326, 1.22x |
| 100% of rows | 1 thread | 3.08 → 2.99, 1.03x | 1.92 → 1.69, 1.13x | 3.39 → 2.47, 1.38x |
| 0.1% of rows | all cores | 0.044 → 0.021, 2.14x | 0.043 → 0.016, 2.71x | 0.045 → 0.023, 1.97x |
| 1% of rows | all cores | 0.138 → 0.061, 2.25x | 0.094 → 0.052, 1.80x | 0.131 → 0.074, 1.77x |
| 10% of rows | all cores | 0.299 → 0.238, 1.25x | 0.180 → 0.123, 1.41x | 0.202 → 0.175, 1.16x |
| 100% of rows | all cores | 0.905 → 0.840, 1.08x | 1.29 → 1.25, 1.04x | 0.583 → 0.568, 1.03x |

### 100k rows, no filter

| Search | Threads | Intel | AMD | arm |
| :--- | :--- | ---: | ---: | ---: |
| arXiv, 768 dimensions | 1 thread | 3.06 → 2.99, 1.03x | 1.95 → 1.69, 1.14x | 3.37 → 2.50, 1.38x |
| dbpedia, 1536 dimensions | 1 thread | 8.03 → 6.71, 1.21x | 3.73 → 3.44, 1.08x | 6.84 → 5.25, 1.28x |
| arXiv, 768 dimensions | all cores | 0.922 → 0.886, 1.04x | 1.30 → 1.25, 1.04x | 0.582 → 0.573, 1.02x |
| dbpedia, 1536 dimensions | all cores | 2.10 → 1.81, 1.18x | 2.95 → 2.87, 1.03x | 1.12 → 0.973, 1.15x |
