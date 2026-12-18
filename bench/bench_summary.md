# Consolidated Benchmark Summary

- **Deduplication rule:** latest run timestamp per `(machine, core_budget, benchmark, workload, engine)`
- **Anonymization mode:** `target`
- **Runs ingested:** 9

## Hardware & Run Inventory

| Machine | Arch | CPU | Cores | RAM | OS | Cache | Runs | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Machine-A | aarch64 | aarch64 (8 cores) | 8 | 31 GB | Linux 7.0 | L2 16 MiB (8 instances), L3 80 MiB (1 instance) | R1, R4(dirty), R7 | No irregularities noted. |
| Machine-B | x86_64 | x86_64 (4 cores) | 4 | 30 GB | Linux 7.0 | L2 4 MiB (4 instances), L3 32 MiB (1 instance) | R2, R5(dirty), R8 | No irregularities noted. |
| Machine-C | x86_64 | x86_64 (4 cores) | 4 | 29 GB | Linux 7.0 | L2 8 MiB (4 instances), L3 260 MiB (1 instance) | R3, R6(dirty), R9 | No irregularities noted. |

## Machine-A (aarch64, 8 cores, 31 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.07 | 13.881 | 16.692 | 72 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 76.8 | 0.08 | 16.648 | 17.496 | 60 | 0.9890 | 0.890 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.08 | 17.027 | 19.699 | 60 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.08 | 16.880 | 19.946 | 60 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 384.0 | 8.00 | 0.375 | 0.495 | 2,658 | 0.9950 | 0.960 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 384.0 | 8.00 | 0.365 | 0.484 | 2,735 | 0.9580 | 0.640 | No (ANN+INT8) | R1 |
| Qdrant Edge exact (FP32) | 1T | 384.0 | 8.00 | 13.478 | 13.852 | 74 | 1.0000 | 1.000 | Exact FP32 | R1 |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.65 | 3.366 | 3.609 | 295 | 1.0000 | 1.000 | Formal exact | R7 |
| System-X VerifiedStore (cosine, mmap) | 1T | 88.0 | 1.23 | 3.540 | 3.728 | 281 | 1.0000 | 1.000 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 588.0 | 16.54 | 1.566 | 2.319 | 625 | 0.9950 | 0.960 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 588.0 | 16.54 | 0.383 | 0.694 | 2,480 | 0.8930 | 0.520 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 588.0 | 16.54 | 0.945 | 1.368 | 1,049 | 0.9850 | 0.890 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 185.4 | 5.40 | 0.748 | 1.070 | 1,333 | 0.8860 | 0.200 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 185.4 | 5.40 | 0.176 | 0.264 | 5,686 | 0.8170 | 0.130 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 185.4 | 5.40 | 0.445 | 0.645 | 2,229 | 0.8840 | 0.180 | No (ANN) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 384.0 | 7.12 | 1.699 | 1.970 | 584 | 0.9970 | 0.970 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 384.0 | 7.12 | 1.676 | 2.439 | 584 | 0.9520 | 0.560 | No (ANN+INT8) | R1 |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 384.0 | 7.12 | 14.917 | 18.069 | 67 | 1.0000 | 1.000 | Exact FP32 | R1 |
| pgvector HNSW (m=32, efS=128) | srv | 822.0 | 28.18 | 56.206 | 59.119 | 18 | 1.0000 | 1.000 | No (ANN) | R1 |
| pgvector HNSW (m=32, efS=64) | srv | 822.0 | 28.18 | 55.609 | 60.126 | 18 | 1.0000 | 1.000 | No (ANN) | R1 |
| pgvector exact (seq scan) | srv | 307.2 | 1.70 | 55.621 | 59.308 | 18 | 1.0000 | 1.000 | Exact FP32 | R1 |

**arxiv_1m_768d**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.74 | 138.206 | 141.794 | 7 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.84 | 156.957 | 160.370 | 6 | 0.9820 | 0.825 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.84 | 157.054 | 161.077 | 6 | 0.9995 | 0.995 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.84 | 157.019 | 160.811 | 6 | 0.9995 | 0.995 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 118.45 | 0.607 | 0.941 | 1,611 | 0.9840 | 0.890 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 3840.0 | 118.45 | 0.580 | 0.877 | 1,681 | 0.9380 | 0.510 | No (ANN+INT8) | R1 |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 6.94 | 34.546 | 37.152 | 29 | 0.9995 | 0.995 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4823.1 | 264.66 | 2.238 | 3.527 | 437 | 0.9885 | 0.915 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4823.1 | 264.66 | 0.523 | 0.946 | 1,818 | 0.8705 | 0.450 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4823.1 | 264.66 | 1.325 | 2.060 | 750 | 0.9755 | 0.855 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1601.8 | 115.20 | 1.299 | 2.095 | 755 | 0.8795 | 0.205 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1601.8 | 115.20 | 0.296 | 0.520 | 3,357 | 0.8110 | 0.145 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1601.8 | 115.20 | 0.768 | 1.218 | 1,300 | 0.8740 | 0.205 | No (ANN) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 86.99 | 2.748 | 3.806 | 357 | 0.9935 | 0.945 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 86.99 | 2.831 | 4.203 | 349 | 0.9375 | 0.460 | No (ANN+INT8) | R1 |

**dbpedia_100k_1536d**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.15 | 28.345 | 31.367 | 35 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 153.6 | 0.17 | 31.742 | 34.723 | 31 | 0.9940 | 0.940 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.17 | 31.836 | 35.027 | 31 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.17 | 31.897 | 34.679 | 31 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 768.0 | 19.71 | 1.106 | 1.445 | 924 | 0.9970 | 0.970 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 768.0 | 19.71 | 1.099 | 1.427 | 936 | 0.9840 | 0.840 | No (ANN+INT8) | R1 |
| Qdrant Edge exact (FP32) | 1T | 768.0 | 19.71 | 26.322 | 29.273 | 38 | 1.0000 | 1.000 | Exact FP32 | R1 |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 1.35 | 7.114 | 7.385 | 140 | 1.0000 | 1.000 | Formal exact | R7 |
| System-X VerifiedStore (cosine, mmap) | 1T | 174.4 | 2.40 | 7.450 | 7.773 | 134 | 1.0000 | 1.000 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1124.9 | 40.00 | 3.339 | 4.670 | 304 | 0.9950 | 0.970 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1124.9 | 40.00 | 0.683 | 0.957 | 1,460 | 0.9300 | 0.620 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1124.9 | 40.00 | 1.854 | 2.495 | 541 | 0.9900 | 0.930 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 319.6 | 10.78 | 1.137 | 1.514 | 887 | 0.9280 | 0.410 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 319.6 | 10.78 | 0.259 | 0.426 | 3,916 | 0.8730 | 0.270 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 319.6 | 10.78 | 0.672 | 0.909 | 1,532 | 0.9250 | 0.390 | No (ANN) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 768.0 | 15.91 | 4.137 | 5.239 | 242 | 0.9990 | 0.990 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 768.0 | 15.91 | 3.981 | 5.048 | 252 | 0.9820 | 0.820 | No (ANN+INT8) | R1 |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 768.0 | 15.91 | 28.123 | 31.075 | 35 | 1.0000 | 1.000 | Exact FP32 | R1 |

**dbpedia_500k_1536d**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.79 | 157.063 | 162.109 | 6 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.83 | 160.562 | 164.435 | 6 | 0.9960 | 0.960 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.83 | 160.608 | 164.460 | 6 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.83 | 160.376 | 164.064 | 6 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 111.75 | 1.350 | 1.969 | 745 | 0.9845 | 0.905 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 3840.0 | 111.75 | 1.341 | 1.821 | 771 | 0.9765 | 0.825 | No (ANN+INT8) | R1 |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 6.73 | 35.312 | 37.768 | 28 | 0.9995 | 0.995 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4550.6 | 239.48 | 3.495 | 4.855 | 295 | 0.9855 | 0.905 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4550.6 | 239.48 | 0.781 | 1.200 | 1,262 | 0.8940 | 0.560 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4550.6 | 239.48 | 2.059 | 3.135 | 495 | 0.9710 | 0.835 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1329.4 | 76.34 | 1.626 | 2.277 | 628 | 0.9300 | 0.435 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1329.4 | 76.34 | 0.355 | 0.545 | 2,774 | 0.8525 | 0.305 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1329.4 | 76.34 | 0.918 | 1.386 | 1,073 | 0.9200 | 0.425 | No (ANN) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 95.72 | 47.665 | 51.391 | 21 | 0.9945 | 0.955 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 95.72 | 48.243 | 52.339 | 21 | 0.9825 | 0.835 | No (ANN+INT8) | R1 |

**scifact_384d**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.264 | 0.289 | 3,779 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 2.0 | 0.01 | 0.422 | 0.450 | 2,362 | 0.9927 | 0.927 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.01 | 0.448 | 0.496 | 2,222 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.01 | 0.458 | 0.489 | 2,175 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 10.0 | 0.10 | 0.270 | 0.314 | 3,693 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 10.0 | 0.10 | 0.268 | 0.298 | 3,723 | 1.0000 | 1.000 | No (ANN+INT8) | R1 |
| Qdrant Edge exact (FP32) | 1T | 10.0 | 0.10 | 0.269 | 0.303 | 3,717 | 1.0000 | 1.000 | Exact FP32 | R1 |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.02 | 0.078 | 0.114 | 12,689 | 0.9990 | 0.990 | Formal exact | R7 |
| System-X VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.04 | 0.088 | 0.114 | 11,252 | 0.9990 | 0.990 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.19 | 0.380 | 0.504 | 2,616 | 0.9947 | 0.957 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.19 | 0.095 | 0.148 | 10,412 | 0.9453 | 0.667 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.19 | 0.237 | 0.332 | 4,203 | 0.9897 | 0.910 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.06 | 0.124 | 0.163 | 8,053 | 0.9287 | 0.417 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.06 | 0.033 | 0.059 | 29,331 | 0.8940 | 0.317 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.06 | 0.076 | 0.105 | 13,052 | 0.9253 | 0.403 | No (ANN) | R1 |
| USearch exact f32 | 1T | 8.0 | 0.00 | 1.417 | 1.462 | 704 | 1.0000 | 1.000 | Exact FP32 | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 10.0 | 0.16 | 0.957 | 1.056 | 1,042 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 10.0 | 0.16 | 0.951 | 1.069 | 1,043 | 1.0000 | 1.000 | No (ANN+INT8) | R1 |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 10.0 | 0.16 | 0.971 | 4.314 | 858 | 1.0000 | 1.000 | Exact FP32 | R1 |
| pgvector HNSW (m=32, efS=128) | srv | 19.7 | 1.49 | 1.258 | 1.329 | 792 | 1.0000 | 1.000 | No (ANN) | R1 |
| pgvector HNSW (m=32, efS=64) | srv | 19.7 | 1.49 | 1.254 | 1.349 | 794 | 1.0000 | 1.000 | No (ANN) | R1 |
| pgvector exact (seq scan) | srv | 8.0 | 0.05 | 1.258 | 1.449 | 785 | 1.0000 | 1.000 | Exact FP32 | R1 |

**sift_1m_128d_l2**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.12 | 23.051 | 26.059 | 43 | 0.9994 | 0.994 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 128.0 | 0.14 | 20.900 | 23.956 | 48 | 0.9848 | 0.854 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.14 | 20.946 | 24.037 | 47 | 0.9996 | 0.996 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.14 | 20.949 | 24.034 | 47 | 0.9992 | 0.992 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 640.0 | 34.35 | 0.234 | 0.287 | 4,358 | 0.9904 | 0.910 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 640.0 | 34.35 | 0.226 | 0.275 | 4,484 | 0.9690 | 0.708 | No (ANN+INT8) | R1 |
| System-X VerifiedStore (l2, mmap) | 1T | 156.0 | 2.86 | 8.862 | 9.332 | 113 | 0.9992 | 0.998 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1065.0 | 104.94 | 1.198 | 1.644 | 855 | 0.9886 | 0.904 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1065.0 | 104.94 | 0.260 | 0.416 | 3,853 | 0.8036 | 0.282 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1065.0 | 104.94 | 0.693 | 0.948 | 1,481 | 0.9694 | 0.768 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 796.5 | 29.63 | 0.441 | 0.571 | 2,323 | 0.9070 | 0.296 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 796.5 | 29.63 | 0.090 | 0.136 | 11,067 | 0.7790 | 0.108 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 796.5 | 29.63 | 0.250 | 0.327 | 4,107 | 0.8952 | 0.260 | No (ANN) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 640.0 | 33.44 | 1.365 | 1.528 | 740 | 0.9978 | 0.978 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 640.0 | 33.44 | 1.344 | 1.525 | 736 | 0.9680 | 0.694 | No (ANN+INT8) | R1 |
| pgvector HNSW (m=32, efS=128) | srv | 1621.5 | 171.06 | 4.812 | 7.088 | 211 | 0.9966 | 0.968 | No (ANN) | R1 |
| pgvector HNSW (m=32, efS=64) | srv | 1621.5 | 171.06 | 19.886 | 317.429 | 22 | 0.9870 | 0.902 | No (ANN) | R1 |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.320 | 0.344 | 0.321 | 3,120 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 2.491 | 2.788 | 0.314 | 3,185 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 77.229 | 77.422 | 0.302 | 3,317 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.612 | 0.879 | 0.623 | 1,605 | 0.080 | R1 |
| FAISS HNSW efS128 | 8 | 4.759 | 5.354 | 0.595 | 1,681 | 0.080 | R1 |
| FAISS HNSW efS128 | 256 | 149.436 | 152.306 | 0.585 | 1,709 | 0.080 | R1 |
| PDX IVF F32 all probes | 1 | 0.350 | 0.543 | 0.363 | 2,759 | 0.990 | R1 |
| PDX IVF F32 all probes | 8 | 2.874 | 3.171 | 0.361 | 2,767 | 0.990 | R1 |
| PDX IVF F32 all probes | 256 | 91.271 | 92.521 | 0.357 | 2,801 | 0.990 | R1 |
| PDX IVF SQ8 all probes | 1 | 0.265 | 0.366 | 0.273 | 3,659 | 0.850 | R1 |
| PDX IVF SQ8 all probes | 8 | 2.142 | 2.387 | 0.268 | 3,736 | 0.850 | R1 |
| PDX IVF SQ8 all probes | 256 | 68.437 | 68.603 | 0.267 | 3,739 | 0.850 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.115 | 0.143 | 0.118 | 8,442 | 1.000 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.810 | 0.875 | 0.101 | 9,862 | 1.000 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 24.004 | 24.268 | 0.094 | 10,655 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 1 | 0.164 | 0.187 | 0.168 | 5,943 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 1.088 | 1.159 | 0.136 | 7,326 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 30.672 | 33.104 | 0.122 | 8,183 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.909 | 1.005 | 0.913 | 1,095 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 4.198 | 4.582 | 0.528 | 1,895 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 107.714 | 137.683 | 0.449 | 2,229 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 1.083 | 4.139 | 1.237 | 809 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 4.432 | 4.799 | 0.557 | 1,795 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 111.888 | 142.451 | 0.467 | 2,142 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 0.243 | 0.333 | 0.249 | 4,010 | 0.990 | R7 |
| System-X VerifiedStore (mmap) | 8 | 0.678 | 0.769 | 0.085 | 11,765 | 0.990 | R7 |
| System-X VerifiedStore (mmap) | 256 | 14.608 | 14.639 | 0.057 | 17,527 | 0.990 | R7 |

**arxiv768_100k — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.275 | 0.300 | 0.274 | 3,645 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 2.063 | 2.237 | 0.260 | 3,845 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 65.736 | 68.545 | 0.259 | 3,859 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.613 | 0.867 | 0.621 | 1,611 | 0.110 | R1 |
| FAISS HNSW efS128 | 8 | 4.771 | 5.334 | 0.599 | 1,669 | 0.110 | R1 |
| FAISS HNSW efS128 | 256 | 149.870 | 150.296 | 0.585 | 1,708 | 0.110 | R1 |
| PDX IVF F32 all probes | 1 | 0.337 | 0.507 | 0.347 | 2,879 | 1.000 | R1 |
| PDX IVF F32 all probes | 8 | 2.778 | 3.036 | 0.345 | 2,895 | 1.000 | R1 |
| PDX IVF F32 all probes | 256 | 87.401 | 90.501 | 0.344 | 2,909 | 1.000 | R1 |
| PDX IVF SQ8 all probes | 1 | 0.258 | 0.348 | 0.263 | 3,797 | 0.920 | R1 |
| PDX IVF SQ8 all probes | 8 | 2.094 | 2.237 | 0.262 | 3,824 | 0.920 | R1 |
| PDX IVF SQ8 all probes | 256 | 66.937 | 67.174 | 0.261 | 3,826 | 0.920 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.096 | 0.114 | 0.099 | 10,146 | 1.000 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.699 | 0.766 | 0.088 | 11,402 | 1.000 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 21.340 | 21.390 | 0.083 | 11,999 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 1 | 0.123 | 0.157 | 0.126 | 7,941 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 0.923 | 0.990 | 0.116 | 8,634 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 28.398 | 28.767 | 0.111 | 8,985 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.844 | 0.929 | 0.849 | 1,178 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 3.983 | 4.392 | 0.502 | 1,992 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 104.562 | 133.118 | 0.434 | 2,302 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 0.879 | 1.254 | 0.892 | 1,121 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 4.100 | 4.528 | 0.517 | 1,936 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 109.595 | 139.765 | 0.456 | 2,191 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 0.062 | 0.092 | 0.063 | 15,886 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 8 | 0.427 | 0.462 | 0.054 | 18,689 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 256 | 13.237 | 13.353 | 0.052 | 19,334 | 1.000 | R7 |

**arxiv768_100k — filter: `none`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 13.860 | 16.134 | 13.911 | 72 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 110.524 | 113.169 | 13.849 | 72 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 527.377 | 529.017 | 2.061 | 485 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.606 | 0.878 | 0.617 | 1,620 | 0.980 | R1 |
| FAISS HNSW efS128 | 8 | 4.742 | 5.214 | 0.590 | 1,694 | 0.980 | R1 |
| FAISS HNSW efS128 | 256 | 148.739 | 150.081 | 0.581 | 1,720 | 0.980 | R1 |
| PDX IVF F32 all probes | 1 | 2.141 | 5.590 | 2.301 | 435 | 0.970 | R1 |
| PDX IVF F32 all probes | 8 | 18.091 | 24.327 | 2.296 | 436 | 0.970 | R1 |
| PDX IVF F32 all probes | 256 | 587.382 | 595.787 | 2.288 | 437 | 0.970 | R1 |
| PDX IVF SQ8 all probes | 1 | 0.795 | 1.855 | 0.849 | 1,178 | 0.790 | R1 |
| PDX IVF SQ8 all probes | 8 | 6.696 | 8.786 | 0.843 | 1,186 | 0.790 | R1 |
| PDX IVF SQ8 all probes | 256 | 218.156 | 220.961 | 0.848 | 1,179 | 0.790 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.777 | 0.894 | 0.771 | 1,297 | 0.990 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 6.046 | 6.424 | 0.758 | 1,319 | 0.990 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 189.531 | 191.993 | 0.743 | 1,346 | 0.990 | R1 |
| Qdrant Edge exact (FP32) | 1 | 13.555 | 15.787 | 13.595 | 74 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 75.196 | 77.890 | 9.428 | 106 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 2083.867 | 2084.558 | 8.140 | 123 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 2.630 | 3.212 | 2.648 | 378 | 0.990 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 15.732 | 17.575 | 1.960 | 510 | 0.990 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 438.181 | 467.705 | 1.739 | 575 | 0.990 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 14.968 | 21.704 | 15.430 | 65 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 79.980 | 82.459 | 10.029 | 100 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 2193.291 | 2220.639 | 8.593 | 116 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 3.992 | 6.080 | 4.086 | 245 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 8 | 12.339 | 14.047 | 1.542 | 649 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 256 | 285.075 | 286.710 | 1.113 | 898 | 1.000 | R7 |
| USearch HNSW f32 efS128 | 1 | 1.546 | 2.274 | 1.569 | 637 | 0.970 | R1 |
| USearch HNSW f32 efS128 | 8 | 11.981 | 13.858 | 1.504 | 665 | 0.970 | R1 |
| USearch HNSW f32 efS128 | 256 | 379.817 | 381.513 | 1.484 | 674 | 0.970 | R1 |

**arxiv768_1m — filter: `1%`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 3.976 | 4.419 | 3.980 | 251 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 31.365 | 33.635 | 3.905 | 256 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 983.922 | 998.205 | 3.842 | 260 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.887 | 1.457 | 0.902 | 1,109 | 0.046 | R1 |
| FAISS HNSW efS128 | 8 | 6.422 | 11.417 | 0.873 | 1,146 | 0.046 | R1 |
| FAISS HNSW efS128 | 256 | 198.703 | 207.661 | 0.783 | 1,278 | 0.046 | R1 |
| PDX IVF F32 all probes | 1 | 3.143 | 4.850 | 3.246 | 308 | 0.966 | R1 |
| PDX IVF F32 all probes | 8 | 25.786 | 30.329 | 3.247 | 308 | 0.966 | R1 |
| PDX IVF F32 all probes | 256 | 825.033 | 836.483 | 3.225 | 310 | 0.966 | R1 |
| PDX IVF SQ8 all probes | 1 | 2.537 | 3.588 | 2.593 | 386 | 0.824 | R1 |
| PDX IVF SQ8 all probes | 8 | 20.658 | 23.704 | 2.596 | 385 | 0.824 | R1 |
| PDX IVF SQ8 all probes | 256 | 661.948 | 672.750 | 2.590 | 386 | 0.824 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.832 | 1.017 | 0.830 | 1,204 | 0.996 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 6.535 | 7.331 | 0.819 | 1,221 | 0.996 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 203.335 | 206.631 | 0.795 | 1,258 | 0.996 | R1 |
| Qdrant Edge exact (FP32) | 1 | 2.237 | 3.304 | 2.289 | 437 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 11.003 | 12.696 | 1.381 | 724 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 238.116 | 240.609 | 0.932 | 1,073 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 2.182 | 2.866 | 2.205 | 454 | 0.999 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 9.637 | 11.485 | 1.209 | 827 | 0.999 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 246.153 | 280.785 | 0.994 | 1,006 | 0.999 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 6.236 | 9.560 | 6.434 | 155 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 14.752 | 16.540 | 1.851 | 540 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 325.283 | 359.183 | 1.301 | 768 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 2.940 | 3.346 | 2.953 | 339 | 0.995 | R7 |
| System-X VerifiedStore (mmap) | 8 | 4.650 | 5.177 | 0.584 | 1,711 | 0.995 | R7 |
| System-X VerifiedStore (mmap) | 256 | 50.884 | 51.621 | 0.199 | 5,033 | 0.995 | R7 |

**arxiv768_1m — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 2.725 | 2.960 | 2.755 | 363 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 21.718 | 24.520 | 2.758 | 363 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 702.496 | 727.040 | 2.752 | 363 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.871 | 1.354 | 0.887 | 1,128 | 0.039 | R1 |
| FAISS HNSW efS128 | 8 | 6.427 | 8.732 | 0.817 | 1,225 | 0.039 | R1 |
| FAISS HNSW efS128 | 256 | 225.072 | 235.757 | 0.877 | 1,141 | 0.039 | R1 |
| PDX IVF F32 all probes | 1 | 3.049 | 4.660 | 3.130 | 320 | 0.965 | R1 |
| PDX IVF F32 all probes | 8 | 24.895 | 28.950 | 3.127 | 320 | 0.965 | R1 |
| PDX IVF F32 all probes | 256 | 793.951 | 814.706 | 3.115 | 321 | 0.965 | R1 |
| PDX IVF SQ8 all probes | 1 | 2.433 | 3.578 | 2.489 | 402 | 0.812 | R1 |
| PDX IVF SQ8 all probes | 8 | 19.572 | 22.190 | 2.469 | 405 | 0.812 | R1 |
| PDX IVF SQ8 all probes | 256 | 630.180 | 639.229 | 2.469 | 405 | 0.812 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.768 | 0.894 | 0.768 | 1,301 | 0.995 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 6.056 | 6.707 | 0.762 | 1,313 | 0.995 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 190.114 | 191.723 | 0.741 | 1,350 | 0.995 | R1 |
| Qdrant Edge exact (FP32) | 1 | 1.252 | 1.370 | 1.258 | 795 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 7.955 | 8.236 | 0.997 | 1,003 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 215.433 | 217.591 | 0.843 | 1,186 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.745 | 1.964 | 1.751 | 571 | 0.999 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 8.276 | 8.786 | 1.037 | 965 | 0.999 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 215.918 | 254.142 | 0.880 | 1,137 | 0.999 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 2.418 | 4.405 | 2.496 | 401 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 11.693 | 13.461 | 1.467 | 682 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 301.010 | 340.046 | 1.213 | 825 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 0.283 | 0.332 | 0.288 | 3,475 | 0.997 | R7 |
| System-X VerifiedStore (mmap) | 8 | 1.428 | 1.513 | 0.178 | 5,608 | 0.997 | R7 |
| System-X VerifiedStore (mmap) | 256 | 42.946 | 43.020 | 0.168 | 5,967 | 0.997 | R7 |

**arxiv768_1m — filter: `none`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 138.168 | 141.110 | 138.405 | 7 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 1107.970 | 1115.394 | 138.577 | 7 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 5299.352 | 5300.961 | 20.700 | 48 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.858 | 1.348 | 0.876 | 1,141 | 0.927 | R1 |
| FAISS HNSW efS128 | 8 | 6.169 | 7.950 | 0.782 | 1,278 | 0.927 | R1 |
| FAISS HNSW efS128 | 256 | 197.734 | 203.644 | 0.773 | 1,293 | 0.927 | R1 |
| PDX IVF F32 all probes | 1 | 15.260 | 32.596 | 15.988 | 63 | 0.962 | R1 |
| PDX IVF F32 all probes | 8 | 124.629 | 162.796 | 15.983 | 63 | 0.962 | R1 |
| PDX IVF F32 all probes | 256 | 4101.408 | 4154.976 | 15.973 | 63 | 0.962 | R1 |
| PDX IVF SQ8 all probes | 1 | 6.708 | 11.910 | 6.902 | 145 | 0.791 | R1 |
| PDX IVF SQ8 all probes | 8 | 54.695 | 65.900 | 6.896 | 145 | 0.791 | R1 |
| PDX IVF SQ8 all probes | 256 | 1768.544 | 1784.044 | 6.891 | 145 | 0.791 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 1.221 | 1.743 | 1.221 | 819 | 0.959 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 9.350 | 11.190 | 1.175 | 851 | 0.959 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 300.953 | 301.302 | 1.169 | 856 | 0.959 | R1 |
| Qdrant Edge exact (FP32) | 1 | 136.433 | 147.042 | 137.803 | 7 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 774.244 | 781.715 | 96.816 | 10 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 20737.618 | 20742.938 | 81.009 | 12 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 8.669 | 33.330 | 11.026 | 91 | 0.979 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 27.402 | 30.003 | 3.428 | 292 | 0.979 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 786.587 | 820.659 | 3.104 | 322 | 0.979 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 142.160 | 147.372 | 142.229 | 7 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 756.608 | 760.997 | 94.557 | 11 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 21154.066 | 21195.731 | 82.667 | 12 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 34.629 | 37.281 | 34.761 | 29 | 0.993 | R7 |
| System-X VerifiedStore (mmap) | 8 | 103.394 | 107.344 | 12.929 | 77 | 0.993 | R7 |
| System-X VerifiedStore (mmap) | 256 | 2593.993 | 2597.264 | 10.135 | 99 | 0.993 | R7 |
| USearch HNSW f32 efS128 | 1 | 2.191 | 3.410 | 2.227 | 449 | 0.938 | R1 |
| USearch HNSW f32 efS128 | 8 | 17.530 | 21.343 | 2.170 | 461 | 0.938 | R1 |
| USearch HNSW f32 efS128 | 256 | 554.299 | 562.854 | 2.161 | 463 | 0.938 | R1 |

#### Filtered Search (Selectivity Sweep)

> **Mixed runs:** rows stitched across R1, R7.

| Selectivity | Engine | Threads | ms/q | QPS | Recall | ExSet | Exact Reads | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.628 | 1,592 | 0.743 | 0.100 | 0.0 | R1 |
| 1% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.363 | 2,753 | 0.555 | 0.010 | 0.0 | R1 |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.367 | 2,722 | 1.000 | 1.000 | 987.0 | R1 |
| 1% | LanceDB Flat (prefilter=True) | auto | 13.050 | 77 | 1.000 | 1.000 | 987.0 | R1 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 7.181 | 139 | 0.005 | 0.000 | 0.0 | R1 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 6.159 | 162 | 0.963 | 0.770 | 0.0 | R1 |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.836 | 1,196 | 1.000 | 1.000 | 0.0 | R1 |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.975 | 1,026 | 1.000 | 1.000 | 987.0 | R1 |
| 1% | System-X filtered (ord) | 1T | 0.250 | 3,997 | 1.000 | 1.000 | 36.8 | R7 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.621 | 1,611 | 0.933 | 0.600 | 0.0 | R1 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.366 | 2,732 | 0.844 | 0.280 | 0.0 | R1 |
| 5% | FAISS IndexFlatIP + IDSelector | 1T | 1.286 | 778 | 1.000 | 1.000 | 5110.0 | R1 |
| 5% | LanceDB Flat (prefilter=True) | auto | 55.006 | 18 | 1.000 | 1.000 | 5110.0 | R1 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.786 | 209 | 0.055 | 0.000 | 0.0 | R1 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 5.691 | 176 | 0.944 | 0.610 | 0.0 | R1 |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.273 | 785 | 1.000 | 1.000 | 0.0 | R1 |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 2.545 | 393 | 1.000 | 1.000 | 5110.0 | R1 |
| 5% | System-X filtered (ord) | 1T | 1.113 | 899 | 1.000 | 1.000 | 41.7 | R7 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.634 | 1,576 | 0.971 | 0.770 | 0.0 | R1 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.373 | 2,679 | 0.915 | 0.500 | 0.0 | R1 |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 2.839 | 352 | 1.000 | 1.000 | 10127.0 | R1 |
| 10% | LanceDB Flat (prefilter=True) | auto | 98.723 | 10 | 1.000 | 1.000 | 10127.0 | R1 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.809 | 208 | 0.108 | 0.000 | 0.0 | R1 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 5.619 | 178 | 0.931 | 0.550 | 0.0 | R1 |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.669 | 599 | 0.920 | 0.510 | 0.0 | R1 |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 4.514 | 222 | 1.000 | 1.000 | 10127.0 | R1 |
| 10% | System-X filtered (ord) | 1T | 2.072 | 483 | 1.000 | 1.000 | 40.3 | R7 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.656 | 1,525 | 0.992 | 0.940 | 0.0 | R1 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.386 | 2,594 | 0.970 | 0.790 | 0.0 | R1 |
| 25% | FAISS IndexFlatIP + IDSelector | 1T | 7.398 | 135 | 1.000 | 1.000 | 25109.0 | R1 |
| 25% | LanceDB Flat (prefilter=True) | auto | 181.640 | 6 | 1.000 | 1.000 | 25109.0 | R1 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.880 | 205 | 0.266 | 0.000 | 0.0 | R1 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 6.333 | 158 | 0.905 | 0.440 | 0.0 | R1 |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.679 | 596 | 0.947 | 0.660 | 0.0 | R1 |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 9.530 | 105 | 1.000 | 1.000 | 25109.0 | R1 |
| 25% | System-X filtered (ord) | 1T | 3.381 | 296 | 0.997 | 0.970 | 38.5 | R7 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.679 | 1,473 | 0.994 | 0.940 | 0.0 | R1 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.402 | 2,490 | 0.985 | 0.890 | 0.0 | R1 |
| 50% | FAISS IndexFlatIP + IDSelector | 1T | 12.808 | 78 | 1.000 | 1.000 | 50059.0 | R1 |
| 50% | LanceDB Flat (prefilter=True) | auto | 187.358 | 5 | 1.000 | 1.000 | 50059.0 | R1 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.906 | 204 | 0.505 | 0.000 | 0.0 | R1 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 7.001 | 143 | 0.872 | 0.350 | 0.0 | R1 |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 2.031 | 492 | 0.988 | 0.890 | 0.0 | R1 |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 17.048 | 59 | 1.000 | 1.000 | 50059.0 | R1 |
| 50% | System-X filtered (ord) | 1T | 3.501 | 286 | 1.000 | 1.000 | 39.3 | R7 |

#### Filter Selectivity Cliff (Systems)

> **Mixed runs:** rows stitched across R4(!), R7.

| Selectivity | Engine | p50 ms | p99 ms | QPS | Recall | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Chroma 1.5 HNSW (where) | 226.648 | 313.214 | 4 | 1.000 | 1.000 | R4(!) |
| 0.1% | FAISS HNSW + IDSelector (efS=128) | 0.582 | 0.775 | 1,704 | 0.227 | 0.000 | R4(!) |
| 0.1% | FAISS HNSW + IDSelector (efS=64) | 0.345 | 0.465 | 2,860 | 0.123 | 0.000 | R4(!) |
| 0.1% | FAISS IndexFlatIP + IDSelector (1T) | 0.017 | 0.027 | 58,018 | 1.000 | 1.000 | R4(!) |
| 0.1% | LanceDB Flat (SQL prefilter) | 5.818 | 6.394 | 171 | 1.000 | 1.000 | R4(!) |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | 5.616 | 9.376 | 169 | 0.935 | 0.610 | R4(!) |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.897 | 5.492 | 755 | 1.000 | 1.000 | R4(!) |
| 0.1% | Qdrant 1.20 exact=True (FP32) | 0.860 | 0.942 | 1,152 | 1.000 | 1.000 | R4(!) |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 0.064 | 0.100 | 14,734 | 1.000 | 1.000 | R4(!) |
| 0.1% | Qdrant Edge exact (FP32) | 0.062 | 0.079 | 15,742 | 1.000 | 1.000 | R4(!) |
| 0.1% | System-X VerifiedStore (1T) | 0.065 | 0.120 | 14,490 | 1.000 | 1.000 | R7 |
| 0.1% | pgvector HNSW (efS=128, iterative) | 0.143 | 0.347 | 6,282 | 1.000 | 1.000 | R4(!) |
| 0.1% | pgvector exact (FP32) | 0.153 | 0.403 | 5,855 | 1.000 | 1.000 | R4(!) |
| 0.1% | sqlite-vec (vec0 metadata, exact) | 114.419 | 118.310 | 9 | 1.000 | 1.000 | R4(!) |
| 1% | Chroma 1.5 HNSW (where) | 225.256 | 245.887 | 4 | 1.000 | 1.000 | R4(!) |
| 1% | FAISS HNSW + IDSelector (efS=128) | 0.588 | 0.790 | 1,682 | 0.749 | 0.090 | R4(!) |
| 1% | FAISS HNSW + IDSelector (efS=64) | 0.344 | 0.463 | 2,875 | 0.561 | 0.010 | R4(!) |
| 1% | FAISS IndexFlatIP + IDSelector (1T) | 0.115 | 0.133 | 8,480 | 1.000 | 1.000 | R4(!) |
| 1% | LanceDB Flat (SQL prefilter) | 6.297 | 6.682 | 158 | 1.000 | 1.000 | R4(!) |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | 5.931 | 6.359 | 168 | 0.970 | 0.820 | R4(!) |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | 1.032 | 2.524 | 849 | 1.000 | 1.000 | R4(!) |
| 1% | Qdrant 1.20 exact=True (FP32) | 1.005 | 1.134 | 981 | 1.000 | 1.000 | R4(!) |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 0.158 | 0.185 | 6,167 | 1.000 | 1.000 | R4(!) |
| 1% | Qdrant Edge exact (FP32) | 0.208 | 0.230 | 4,737 | 1.000 | 1.000 | R4(!) |
| 1% | System-X VerifiedStore (1T) | 0.121 | 0.166 | 8,119 | 0.998 | 0.980 | R7 |
| 1% | pgvector HNSW (efS=128, iterative) | 0.692 | 0.852 | 1,422 | 1.000 | 1.000 | R4(!) |
| 1% | pgvector exact (FP32) | 0.686 | 0.855 | 1,434 | 1.000 | 1.000 | R4(!) |
| 1% | sqlite-vec (vec0 metadata, exact) | 117.921 | 122.015 | 8 | 1.000 | 1.000 | R4(!) |
| 5% | Chroma 1.5 HNSW (where) | 220.874 | 229.074 | 5 | 1.000 | 1.000 | R4(!) |
| 5% | FAISS HNSW + IDSelector (efS=128) | 0.594 | 0.826 | 1,672 | 0.941 | 0.640 | R4(!) |
| 5% | FAISS HNSW + IDSelector (efS=64) | 0.347 | 0.489 | 2,859 | 0.854 | 0.320 | R4(!) |
| 5% | FAISS IndexFlatIP + IDSelector (1T) | 0.622 | 0.707 | 1,610 | 1.000 | 1.000 | R4(!) |
| 5% | LanceDB Flat (SQL prefilter) | 8.074 | 8.759 | 123 | 1.000 | 1.000 | R4(!) |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | 6.391 | 6.816 | 156 | 0.991 | 0.940 | R4(!) |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | 1.812 | 3.805 | 507 | 1.000 | 1.000 | R4(!) |
| 5% | Qdrant 1.20 exact=True (FP32) | 1.741 | 2.109 | 560 | 1.000 | 1.000 | R4(!) |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 0.578 | 2.685 | 1,566 | 0.999 | 0.990 | R4(!) |
| 5% | Qdrant Edge exact (FP32) | 0.876 | 0.966 | 1,139 | 1.000 | 1.000 | R4(!) |
| 5% | System-X VerifiedStore (1T) | 0.258 | 0.301 | 3,838 | 1.000 | 1.000 | R7 |
| 5% | pgvector HNSW (efS=128, iterative) | 6.550 | 12.021 | 144 | 0.990 | 0.920 | R4(!) |
| 5% | pgvector exact (FP32) | 3.633 | 4.252 | 272 | 1.000 | 1.000 | R4(!) |
| 5% | sqlite-vec (vec0 metadata, exact) | 119.906 | 123.139 | 8 | 1.000 | 1.000 | R4(!) |
| 10% | Chroma 1.5 HNSW (where) | 231.849 | 243.202 | 4 | 1.000 | 1.000 | R4(!) |
| 10% | FAISS HNSW + IDSelector (efS=128) | 0.588 | 0.817 | 1,670 | 0.981 | 0.840 | R4(!) |
| 10% | FAISS HNSW + IDSelector (efS=64) | 0.345 | 0.462 | 2,890 | 0.925 | 0.530 | R4(!) |
| 10% | FAISS IndexFlatIP + IDSelector (1T) | 1.201 | 1.265 | 829 | 1.000 | 1.000 | R4(!) |
| 10% | LanceDB Flat (SQL prefilter) | 10.433 | 12.046 | 95 | 1.000 | 1.000 | R4(!) |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | 14.677 | 17.781 | 69 | 0.992 | 0.930 | R4(!) |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | 2.355 | 4.036 | 405 | 1.000 | 1.000 | R4(!) |
| 10% | Qdrant 1.20 exact=True (FP32) | 3.343 | 3.993 | 297 | 1.000 | 1.000 | R4(!) |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 0.651 | 0.778 | 1,525 | 1.000 | 1.000 | R4(!) |
| 10% | Qdrant Edge exact (FP32) | 2.014 | 2.381 | 498 | 1.000 | 1.000 | R4(!) |
| 10% | System-X VerifiedStore (1T) | 0.396 | 0.446 | 2,519 | 0.999 | 0.990 | R7 |
| 10% | pgvector HNSW (efS=128, iterative) | 4.318 | 8.779 | 215 | 0.992 | 0.940 | R4(!) |
| 10% | pgvector exact (FP32) | 8.052 | 8.383 | 124 | 1.000 | 1.000 | R4(!) |
| 10% | sqlite-vec (vec0 metadata, exact) | 122.507 | 126.884 | 8 | 1.000 | 1.000 | R4(!) |
| 25% | Chroma 1.5 HNSW (where) | 280.767 | 291.076 | 4 | 0.999 | 0.990 | R4(!) |
| 25% | FAISS HNSW + IDSelector (efS=128) | 0.623 | 0.868 | 1,590 | 0.984 | 0.840 | R4(!) |
| 25% | FAISS HNSW + IDSelector (efS=64) | 0.366 | 0.555 | 2,667 | 0.954 | 0.680 | R4(!) |
| 25% | FAISS IndexFlatIP + IDSelector (1T) | 3.430 | 3.744 | 288 | 1.000 | 1.000 | R4(!) |
| 25% | LanceDB Flat (SQL prefilter) | 17.042 | 20.237 | 58 | 1.000 | 1.000 | R4(!) |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | 19.407 | 22.182 | 52 | 0.993 | 0.950 | R4(!) |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | 3.392 | 5.331 | 286 | 0.988 | 0.880 | R4(!) |
| 25% | Qdrant 1.20 exact=True (FP32) | 13.910 | 18.308 | 71 | 1.000 | 1.000 | R4(!) |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 0.899 | 1.168 | 1,107 | 0.998 | 0.980 | R4(!) |
| 25% | Qdrant Edge exact (FP32) | 6.964 | 7.471 | 144 | 1.000 | 1.000 | R4(!) |
| 25% | System-X VerifiedStore (1T) | 0.859 | 0.955 | 1,166 | 0.998 | 0.980 | R7 |
| 25% | pgvector HNSW (efS=128, iterative) | 3.904 | 5.899 | 252 | 0.999 | 0.990 | R4(!) |
| 25% | pgvector exact (FP32) | 20.282 | 23.469 | 49 | 1.000 | 1.000 | R4(!) |
| 25% | sqlite-vec (vec0 metadata, exact) | 129.462 | 135.465 | 8 | 1.000 | 1.000 | R4(!) |
| 50% | Chroma 1.5 HNSW (where) | 375.529 | 392.167 | 3 | 0.998 | 0.980 | R4(!) |
| 50% | FAISS HNSW + IDSelector (efS=128) | 0.632 | 0.860 | 1,562 | 0.992 | 0.920 | R4(!) |
| 50% | FAISS HNSW + IDSelector (efS=64) | 0.372 | 0.542 | 2,469 | 0.981 | 0.870 | R4(!) |
| 50% | FAISS IndexFlatIP + IDSelector (1T) | 6.921 | 7.126 | 144 | 1.000 | 1.000 | R4(!) |
| 50% | LanceDB Flat (SQL prefilter) | 28.541 | 32.949 | 35 | 1.000 | 1.000 | R4(!) |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | 17.098 | 17.761 | 59 | 0.997 | 0.970 | R4(!) |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | 4.011 | 6.642 | 238 | 0.996 | 0.960 | R4(!) |
| 50% | Qdrant 1.20 exact=True (FP32) | 20.468 | 28.265 | 48 | 1.000 | 1.000 | R4(!) |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 1.242 | 1.691 | 796 | 1.000 | 1.000 | R4(!) |
| 50% | Qdrant Edge exact (FP32) | 14.065 | 14.579 | 72 | 1.000 | 1.000 | R4(!) |
| 50% | System-X VerifiedStore (1T) | 1.804 | 1.978 | 559 | 0.998 | 0.980 | R7 |
| 50% | pgvector HNSW (efS=128, iterative) | 3.899 | 5.875 | 251 | 0.998 | 0.980 | R4(!) |
| 50% | pgvector exact (FP32) | 39.196 | 42.261 | 25 | 1.000 | 1.000 | R4(!) |
| 50% | sqlite-vec (vec0 metadata, exact) | 141.763 | 145.899 | 7 | 1.000 | 1.000 | R4(!) |
| 100% | Chroma 1.5 HNSW (where) | 2.805 | 3.856 | 352 | 0.997 | 0.970 | R4(!) |
| 100% | FAISS HNSW + IDSelector (efS=128) | 0.577 | 0.807 | 1,702 | 0.998 | 0.980 | R4(!) |
| 100% | FAISS HNSW + IDSelector (efS=64) | 0.346 | 0.460 | 2,897 | 0.988 | 0.920 | R4(!) |
| 100% | FAISS IndexFlatIP + IDSelector (1T) | 13.550 | 14.716 | 73 | 1.000 | 1.000 | R4(!) |
| 100% | LanceDB Flat (SQL prefilter) | 167.946 | 184.425 | 6 | 1.000 | 1.000 | R4(!) |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | 9.922 | 10.849 | 101 | 0.996 | 0.960 | R4(!) |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | 3.712 | 5.588 | 272 | 0.999 | 0.990 | R4(!) |
| 100% | Qdrant 1.20 exact=True (FP32) | 14.662 | 17.787 | 68 | 1.000 | 1.000 | R4(!) |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 0.756 | 0.874 | 1,329 | 0.999 | 0.990 | R4(!) |
| 100% | Qdrant Edge exact (FP32) | 13.191 | 16.142 | 75 | 1.000 | 1.000 | R4(!) |
| 100% | System-X VerifiedStore (1T) | 3.435 | 3.744 | 289 | 1.000 | 1.000 | R7 |
| 100% | pgvector HNSW (efS=128, iterative) | 3.841 | 6.014 | 253 | 0.999 | 0.990 | R4(!) |
| 100% | pgvector exact (FP32) | 56.266 | 59.298 | 18 | 1.000 | 1.000 | R4(!) |
| 100% | sqlite-vec (vec0 metadata, exact) | 100.491 | 103.809 | 10 | 1.000 | 1.000 | R4(!) |

#### Cold-Start & RSS (mmap)

> **Mixed runs:** rows stitched across R4(!), R7.

| Corpus | Engine | Load ms | First Q ms | RSS Load MB | RSS Query MB | Cache | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | System-X_index_mmap | 16.45 | 7.88 | 174.7 | 307.5 | warm page cache | R7 |
| 100k_1536d | System-X_store_mmap | 25.10 | 7.18 | 188.4 | 308.3 | warm page cache | R7 |
| 100k_1536d | chromadb | 43.25 | 357.57 | 16.3 | 676.8 | warm page cache | R4(!) |
| 100k_1536d | faiss_mmap | 1212.25 | 28.77 | 615.7 | 0.9 | warm page cache | R4(!) |
| 100k_1536d | faiss_ram | 1240.95 | 27.92 | 615.1 | 0.5 | warm page cache | R4(!) |
| 100k_1536d | lancedb | 2.54 | 658.94 | 16.2 | 510.5 | warm page cache | R4(!) |
| 100k_384d | System-X_index_mmap | 6.88 | 1.73 | 45.1 | 77.3 | warm page cache | R7 |
| 100k_384d | System-X_store_mmap | 15.24 | 1.81 | 58.8 | 78.1 | warm page cache | R7 |
| 100k_384d | chromadb | 42.83 | 140.69 | 16.2 | 216.1 | warm page cache | R4(!) |
| 100k_384d | faiss_mmap | 38.65 | 6.70 | 154.9 | 0.9 | warm page cache | R4(!) |
| 100k_384d | faiss_ram | 39.10 | 6.87 | 154.4 | 0.9 | warm page cache | R4(!) |
| 100k_384d | lancedb | 1.90 | 126.22 | 15.6 | 348.1 | warm page cache | R4(!) |
| 1M_128d_sift | System-X_store_mmap | 107.73 | 8.42 | 294.0 | 266.1 | warm page cache | R7 |
| 1M_128d_sift | faiss_mmap | 135.45 | 22.44 | 513.3 | 0.9 | warm page cache | R4(!) |
| 1M_128d_sift | faiss_ram | 134.74 | 22.67 | 512.8 | 0.9 | warm page cache | R4(!) |
| 1M_128d_sift | lancedb | 1.88 | 442.36 | 15.6 | 625.7 | warm page cache | R4(!) |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- |
| System-X (batched) | 102.5 | 0.680 | 0.008 | 0.008 | 0.002 |
| System-X (every_op) | 102.6 | 0.638 | 1.050 | 1.024 | 0.981 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Chroma 1.5 delete | 7.53 | 10.48 | 130.3 |
| FAISS HNSW delete (full rebuild) | 6186.33 | 6186.33 | — |
| FAISS IndexIDMap2(FlatIP) delete | 4.90 | 5.39 | 202.7 |
| Qdrant 1.20 delete (gRPC) | 1.20 | 3.98 | 759.1 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.80 | 35.05 | 60.1 | 69 | 99.32% |

#### Dimension Scaling & MMR

| Dim | Padded | RAM MB | FP32 MB | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 32 | 2.6 | 1.2 | 0.113 | 0.134 | 8,714 |
| 31 | 32 | 2.6 | 6.2 | 0.112 | 0.131 | 8,820 |
| 32 | 32 | 2.6 | 6.4 | 0.112 | 0.135 | 8,778 |
| 33 | 64 | 4.4 | 6.6 | 0.144 | 0.167 | 6,824 |
| 384 | 384 | 22.4 | 76.8 | 0.637 | 0.703 | 1,597 |
| 385 | 416 | 24.2 | 77.0 | 0.601 | 0.669 | 1,660 |
| 1024 | 1024 | 58.4 | 204.8 | 1.721 | 1.910 | 573 |
| 1536 | 1536 | 87.2 | 307.2 | 3.462 | 3.714 | 289 |
| 3072 | 3072 | 173.6 | 614.4 | 7.111 | 7.502 | 140 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 2.610 | 2.949 | 382 |
| rust_search_mmr | 1.498 | 1.669 | 666 |

#### Sparse & Hybrid (RRF)

> **Mixed runs:** rows stitched across R4(!), R7.

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 22.53 | 1.770 | 2.291 | 0.853 | 0.4019 | R4(!) |
| fiqa | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 22.53 | 6.168 | 8.432 | 0.981 | 0.4062 | R4(!) |
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 1T | 14.82 | 0.958 | 1.375 | 0.850 | 0.3975 | R4(!) |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 1T | 14.82 | 4.759 | 5.272 | 0.972 | 0.4075 | R4(!) |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.34 | 1.435 | 1.756 | 0.978 | 0.4075 | R7 |
| fiqa | sparse | Qdrant 1.20 sparse (inverted index) | srv | 22.53 | 1.179 | 1.601 | 1.000 | 0.3478 | R4(!) |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 1T | 14.82 | 0.609 | 1.016 | 1.000 | 0.3478 | R4(!) |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.34 | 0.347 | 0.556 | 0.992 | 0.3478 | R7 |
| scifact | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 0.75 | 1.296 | 1.506 | 0.983 | 0.7212 | R4(!) |
| scifact | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 0.75 | 1.328 | 1.489 | 0.977 | 0.7205 | R4(!) |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 1T | 1.01 | 0.355 | 0.441 | 0.987 | 0.7215 | R4(!) |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 1T | 1.01 | 0.467 | 0.569 | 0.983 | 0.7181 | R4(!) |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.24 | 0.318 | 0.401 | 0.997 | 0.7193 | R7 |
| scifact | sparse | Qdrant 1.20 sparse (inverted index) | srv | 0.75 | 0.675 | 0.774 | 1.000 | 0.7024 | R4(!) |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 1T | 1.01 | 0.100 | 0.164 | 1.000 | 0.7024 | R4(!) |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.24 | 0.056 | 0.102 | 1.000 | 0.7024 | R7 |

#### Concurrent Async Benchmark

> **Mixed runs:** rows stitched across R1, R7.

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat Max ms | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | System-X (async) (mmap, coal) | 0.24 | 0.29 | 4,093 | 0.990 | 1.18 | R7 |
| 1% | 1 | rig-core InMemory (BF) | 24.00 | 31.53 | 40 | 1.000 | 2480.40 | R1 |
| 1% | 1 | rig-lancedb Flat | 8.43 | 9.14 | 119 | 1.000 | 3.89 | R1 |
| 1% | 1 | rig-lancedb IVF_HNSW_SQ | 3.49 | 4.24 | 284 | 0.900 | 2.96 | R1 |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.39 | 0.45 | 2,524 | 1.000 | 1.65 | R1 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.49 | 0.58 | 1,977 | 1.000 | 1.60 | R1 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.67 | 0.77 | 9,894 | 0.990 | 1.12 | R7 |
| 1% | 8 | rig-core InMemory (BF) | 24.10 | 30.94 | 40 | 1.000 | 2494.22 | R1 |
| 1% | 8 | rig-lancedb Flat | 69.93 | 85.07 | 112 | 1.000 | 7.49 | R1 |
| 1% | 8 | rig-lancedb IVF_HNSW_SQ | 24.87 | 27.98 | 322 | 0.900 | 5.01 | R1 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 1.90 | 4.47 | 3,384 | 1.000 | 1.99 | R1 |
| 1% | 8 | rig-qdrant exact (FP32) | 2.91 | 6.91 | 2,484 | 1.000 | 2.04 | R1 |
| none | 1 | System-X (async) (mmap, coal) | 4.02 | 5.32 | 241 | 1.000 | 1.84 | R7 |
| none | 1 | rig-core InMemory (BF) | 87.85 | 131.46 | 11 | 1.000 | 8887.88 | R1 |
| none | 1 | rig-lancedb Flat | 152.57 | 177.35 | 7 | 1.000 | 94.83 | R1 |
| none | 1 | rig-lancedb IVF_HNSW_SQ | 5.93 | 57.51 | 130 | 0.770 | 8.04 | R1 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.97 | 1.13 | 1,012 | 0.990 | 2.66 | R1 |
| none | 1 | rig-qdrant exact (FP32) | 14.28 | 14.87 | 70 | 1.000 | 5.42 | R1 |
| none | 8 | System-X (async) (mmap, coal) | 11.83 | 14.54 | 656 | 1.000 | 1.67 | R7 |
| none | 8 | rig-core InMemory (BF) | 86.59 | 90.11 | 12 | 1.000 | 8665.76 | R1 |
| none | 8 | rig-lancedb Flat | 1268.09 | 1604.95 | 6 | 1.000 | 421.03 | R1 |
| none | 8 | rig-lancedb IVF_HNSW_SQ | 34.67 | 40.59 | 230 | 0.770 | 6.03 | R1 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 7.40 | 12.16 | 1,076 | 0.990 | 4.16 | R1 |
| none | 8 | rig-qdrant exact (FP32) | 113.56 | 201.51 | 70 | 1.000 | 6.08 | R1 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 4.04 | 5.68 | 4.04 | 240.7 | 21.8 | 1.000 |
| arxiv768_100k | 8 | 12.30 | 14.12 | 1.54 | 644.4 | 7.2 | 1.000 |
| arxiv768_1m | 1 | 37.62 | 48.29 | 37.62 | 25.4 | 23.4 | 1.000 |
| arxiv768_1m | 8 | 106.55 | 115.77 | 13.32 | 74.6 | 8.3 | 1.000 |

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.07 | 13.552 | 13.947 | 74 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 1T | 76.8 | 0.09 | 17.080 | 17.305 | 59 | 0.9890 | 0.890 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.09 | 17.196 | 17.401 | 58 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.09 | 17.119 | 17.608 | 59 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.40 | 3.387 | 3.626 | 294 | 1.0000 | 1.000 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 588.3 | 31.84 | 1.529 | 2.261 | 648 | 0.9970 | 0.970 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 588.3 | 31.84 | 0.365 | 0.649 | 2,757 | 0.8880 | 0.520 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 588.3 | 31.84 | 0.901 | 1.299 | 1,091 | 0.9860 | 0.890 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 185.6 | 10.50 | 0.710 | 1.003 | 1,409 | 0.8850 | 0.200 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 185.6 | 10.50 | 0.174 | 0.256 | 5,829 | 0.8300 | 0.150 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 185.6 | 10.50 | 0.418 | 0.598 | 2,366 | 0.8790 | 0.180 | No (ANN) | R4(!) |
| FAISS IndexFlatIP (FP32) | 4T | 307.2 | 0.07 | 7.022 | 7.164 | 142 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 4T | 76.8 | 0.09 | 17.173 | 17.962 | 58 | 0.9890 | 0.890 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 76.8 | 0.09 | 16.969 | 17.308 | 59 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 76.8 | 0.09 | 18.025 | 24.810 | 55 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 384.0 | 11.48 | 0.384 | 0.501 | 2,566 | 0.9960 | 0.970 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 384.0 | 11.48 | 0.375 | 0.494 | 2,667 | 0.9520 | 0.570 | No (ANN+INT8) | R4(!) |
| Qdrant Edge exact (FP32) | 4T | 384.0 | 11.48 | 13.256 | 13.519 | 75 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.40 | 0.928 | 1.032 | 1,072 | 1.0000 | 1.000 | Formal exact | R7 |
| System-X VerifiedStore (cosine, mmap) | 4T | 88.0 | 0.81 | 0.982 | 1.093 | 1,014 | 1.0000 | 1.000 | Formal exact | R7 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 384.0 | 17.11 | 0.976 | 1.118 | 1,025 | 0.9960 | 0.960 | No (heuristic) | R4(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 384.0 | 17.11 | 0.926 | 1.077 | 1,076 | 0.9460 | 0.500 | No (ANN+INT8) | R4(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 384.0 | 17.11 | 14.192 | 14.442 | 70 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| pgvector HNSW (m=32, efS=128) | srv | 822.0 | 49.19 | 25.650 | 26.370 | 39 | 1.0000 | 1.000 | No (ANN) | R4(!) |
| pgvector HNSW (m=32, efS=64) | srv | 822.0 | 49.19 | 25.596 | 26.192 | 39 | 1.0000 | 1.000 | No (ANN) | R4(!) |
| pgvector exact (seq scan) | srv | 307.2 | 1.69 | 25.671 | 27.384 | 39 | 1.0000 | 1.000 | Exact FP32 | R4(!) |

**arxiv_1m_768d**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.74 | 137.466 | 139.344 | 7 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.95 | 156.306 | 156.479 | 6 | 0.9820 | 0.825 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.95 | 156.415 | 156.656 | 6 | 0.9995 | 0.995 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.95 | 156.461 | 156.771 | 6 | 0.9995 | 0.995 | No (heuristic) | R4(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 4.35 | 34.572 | 35.279 | 29 | 0.9995 | 0.995 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4823.5 | 529.80 | 2.205 | 3.554 | 438 | 0.9905 | 0.935 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4823.5 | 529.80 | 0.529 | 0.905 | 1,867 | 0.8750 | 0.470 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4823.5 | 529.80 | 1.260 | 2.013 | 763 | 0.9700 | 0.825 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1602.2 | 238.93 | 1.274 | 2.017 | 780 | 0.8805 | 0.195 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1602.2 | 238.93 | 0.283 | 0.500 | 3,386 | 0.8180 | 0.135 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1602.2 | 238.93 | 0.718 | 1.093 | 1,391 | 0.8725 | 0.195 | No (ANN) | R4(!) |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 0.74 | 67.005 | 69.750 | 15 | 0.9995 | 0.995 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 4T | 768.0 | 0.95 | 156.322 | 157.080 | 6 | 0.9820 | 0.825 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 768.0 | 0.95 | 156.439 | 157.261 | 6 | 0.9995 | 0.995 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 768.0 | 0.95 | 156.470 | 156.774 | 6 | 0.9995 | 0.995 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 158.48 | 0.547 | 0.797 | 1,806 | 0.9905 | 0.930 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 3840.0 | 158.48 | 0.535 | 0.775 | 1,863 | 0.9415 | 0.505 | No (ANN+INT8) | R4(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 4.35 | 9.420 | 9.854 | 106 | 0.9995 | 0.995 | Formal exact | R7 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 140.64 | 1.555 | 2.028 | 640 | 0.9955 | 0.960 | No (heuristic) | R4(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 140.64 | 1.515 | 1.933 | 660 | 0.9380 | 0.465 | No (ANN+INT8) | R4(!) |

**dbpedia_100k_1536d**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.15 | 27.817 | 28.332 | 36 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 1T | 153.6 | 0.19 | 32.713 | 33.354 | 31 | 0.9940 | 0.940 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.19 | 32.534 | 33.252 | 31 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.19 | 32.338 | 32.916 | 31 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.83 | 7.124 | 7.356 | 141 | 1.0000 | 1.000 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1125.1 | 78.91 | 3.151 | 4.189 | 323 | 0.9950 | 0.970 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1125.1 | 78.91 | 0.674 | 0.986 | 1,493 | 0.9000 | 0.560 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1125.1 | 78.91 | 1.887 | 2.453 | 554 | 0.9840 | 0.900 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 319.8 | 21.04 | 1.062 | 1.442 | 950 | 0.9280 | 0.410 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 319.8 | 21.04 | 0.240 | 0.387 | 4,137 | 0.8670 | 0.270 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 319.8 | 21.04 | 0.628 | 0.834 | 1,628 | 0.9170 | 0.380 | No (ANN) | R4(!) |
| FAISS IndexFlatIP (FP32) | 4T | 614.4 | 0.15 | 13.350 | 14.514 | 75 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 4T | 153.6 | 0.19 | 32.768 | 33.598 | 31 | 0.9940 | 0.940 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 153.6 | 0.19 | 32.475 | 35.023 | 31 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 153.6 | 0.19 | 32.567 | 33.192 | 31 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 768.0 | 29.85 | 1.082 | 1.374 | 940 | 0.9950 | 0.970 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 768.0 | 29.85 | 1.032 | 1.351 | 968 | 0.9830 | 0.850 | No (ANN+INT8) | R4(!) |
| Qdrant Edge exact (FP32) | 4T | 768.0 | 29.85 | 25.759 | 26.281 | 39 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.83 | 1.982 | 2.705 | 502 | 1.0000 | 1.000 | Formal exact | R7 |
| System-X VerifiedStore (cosine, mmap) | 4T | 174.4 | 1.57 | 1.940 | 2.026 | 517 | 1.0000 | 1.000 | Formal exact | R7 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 768.0 | 41.78 | 1.700 | 2.036 | 600 | 0.9960 | 0.980 | No (heuristic) | R4(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 768.0 | 41.78 | 1.641 | 1.977 | 617 | 0.9810 | 0.830 | No (ANN+INT8) | R4(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 768.0 | 41.78 | 26.583 | 27.238 | 38 | 1.0000 | 1.000 | Exact FP32 | R4(!) |

**dbpedia_500k_1536d**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.72 | 138.743 | 140.831 | 7 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.94 | 157.087 | 158.482 | 6 | 0.9960 | 0.960 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.94 | 156.942 | 158.248 | 6 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.94 | 156.976 | 157.955 | 6 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 4.35 | 35.328 | 36.492 | 28 | 0.9995 | 0.995 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4550.8 | 466.11 | 3.444 | 4.960 | 296 | 0.9810 | 0.900 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4550.8 | 466.11 | 0.761 | 1.268 | 1,287 | 0.8760 | 0.475 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4550.8 | 466.11 | 1.978 | 2.945 | 505 | 0.9720 | 0.845 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1329.6 | 144.83 | 1.529 | 2.182 | 667 | 0.9215 | 0.425 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1329.6 | 144.83 | 0.315 | 0.572 | 3,061 | 0.8385 | 0.270 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1329.6 | 144.83 | 0.811 | 1.225 | 1,219 | 0.9125 | 0.415 | No (ANN) | R4(!) |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 0.72 | 65.071 | 68.466 | 15 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 4T | 768.0 | 0.94 | 156.962 | 157.804 | 6 | 0.9960 | 0.960 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 768.0 | 0.94 | 156.993 | 157.757 | 6 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 768.0 | 0.94 | 157.012 | 157.777 | 6 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 410.57 | 23.467 | 30.184 | 43 | 0.9880 | 0.930 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 3840.0 | 410.57 | 1.101 | 1.505 | 923 | 0.9770 | 0.825 | No (ANN+INT8) | R4(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 4.35 | 9.754 | 10.260 | 102 | 0.9995 | 0.995 | Formal exact | R7 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 178.94 | 2.951 | 3.812 | 350 | 0.9940 | 0.945 | No (heuristic) | R4(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 178.94 | 2.853 | 3.645 | 364 | 0.9835 | 0.840 | No (ANN+INT8) | R4(!) |

**scifact_384d**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.258 | 0.282 | 3,846 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 1T | 2.0 | 0.00 | 0.422 | 0.428 | 2,373 | 0.9927 | 0.927 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.00 | 0.449 | 0.460 | 2,228 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.00 | 0.459 | 0.471 | 2,179 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.01 | 0.080 | 0.115 | 12,443 | 0.9990 | 0.990 | Formal exact | R7 |
| System-X VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.03 | 0.089 | 0.118 | 11,059 | 0.9990 | 0.990 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.37 | 0.353 | 0.465 | 2,822 | 0.9987 | 0.987 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.37 | 0.087 | 0.129 | 11,272 | 0.9453 | 0.683 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.37 | 0.221 | 0.297 | 4,499 | 0.9937 | 0.947 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.11 | 0.122 | 0.155 | 8,128 | 0.9307 | 0.433 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.11 | 0.031 | 0.047 | 31,427 | 0.8960 | 0.300 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.11 | 0.074 | 0.106 | 13,303 | 0.9277 | 0.427 | No (ANN) | R4(!) |
| USearch exact f32 | 1T | 8.0 | 0.00 | 1.419 | 1.434 | 704 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 10.0 | 0.10 | 0.288 | 0.332 | 3,446 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 10.0 | 0.10 | 0.288 | 0.322 | 3,455 | 1.0000 | 1.000 | No (ANN+INT8) | R4(!) |
| Qdrant Edge exact (FP32) | 4T | 10.0 | 0.10 | 0.283 | 0.412 | 3,438 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 10.0 | 0.15 | 0.660 | 0.765 | 1,500 | 1.0000 | 1.000 | No (heuristic) | R4(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 10.0 | 0.15 | 0.660 | 0.726 | 1,508 | 1.0000 | 1.000 | No (ANN+INT8) | R4(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 10.0 | 0.15 | 0.676 | 0.808 | 1,463 | 1.0000 | 1.000 | Exact FP32 | R4(!) |
| pgvector HNSW (m=32, efS=128) | srv | 20.1 | 1.85 | 1.130 | 1.200 | 883 | 1.0000 | 1.000 | No (ANN) | R4(!) |
| pgvector HNSW (m=32, efS=64) | srv | 20.1 | 1.85 | 1.133 | 1.187 | 881 | 1.0000 | 1.000 | No (ANN) | R4(!) |
| pgvector exact (seq scan) | srv | 8.0 | 0.05 | 1.133 | 1.179 | 880 | 1.0000 | 1.000 | Exact FP32 | R4(!) |

**sift_1m_128d_l2**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.12 | 22.408 | 22.899 | 45 | 0.9994 | 0.994 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 1T | 128.0 | 0.16 | 20.809 | 20.867 | 48 | 0.9848 | 0.854 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.16 | 20.861 | 20.927 | 48 | 0.9996 | 0.996 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.16 | 20.870 | 20.937 | 48 | 0.9992 | 0.992 | No (heuristic) | R4(!) |
| System-X VerifiedStore (l2, mmap) | 1T | 156.0 | 2.21 | 8.174 | 9.210 | 121 | 0.9992 | 0.998 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1065.4 | 188.11 | 1.149 | 1.500 | 907 | 0.9924 | 0.934 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1065.4 | 188.11 | 0.258 | 0.378 | 3,890 | 0.8110 | 0.290 | No (ANN) | R4(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1065.4 | 188.11 | 0.676 | 0.924 | 1,517 | 0.9686 | 0.786 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 796.9 | 59.70 | 0.452 | 0.580 | 2,279 | 0.9078 | 0.302 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 796.9 | 59.70 | 0.088 | 0.137 | 11,336 | 0.7740 | 0.114 | No (ANN) | R4(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 796.9 | 59.70 | 0.250 | 0.331 | 4,073 | 0.8960 | 0.272 | No (ANN) | R4(!) |
| FAISS IndexFlatL2 (FP32) | 4T | 512.0 | 0.12 | 19.413 | 21.033 | 51 | 0.9994 | 0.994 | Exact FP32 | R4(!) |
| FAISS SQ8 (raw INT8) | 4T | 128.0 | 0.16 | 20.830 | 20.904 | 48 | 0.9848 | 0.854 | No | R4(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 128.0 | 0.16 | 20.871 | 20.937 | 48 | 0.9996 | 0.996 | No (heuristic) | R4(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 128.0 | 0.16 | 20.893 | 21.094 | 48 | 0.9992 | 0.992 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 640.0 | 55.77 | 0.240 | 0.301 | 4,204 | 0.9926 | 0.938 | No (heuristic) | R4(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 640.0 | 55.77 | 0.231 | 0.280 | 4,410 | 0.9694 | 0.716 | No (ANN+INT8) | R4(!) |
| System-X VerifiedStore (l2, mmap) | 4T | 156.0 | 2.21 | 2.265 | 2.458 | 440 | 0.9992 | 0.998 | Formal exact | R7 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 640.0 | 91.14 | 0.824 | 0.969 | 1,214 | 0.9910 | 0.926 | No (heuristic) | R4(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 640.0 | 91.14 | 0.829 | 0.947 | 1,208 | 0.9690 | 0.718 | No (ANN+INT8) | R4(!) |
| pgvector HNSW (m=32, efS=128) | srv | 1621.6 | 313.30 | 4.493 | 5.976 | 230 | 0.9966 | 0.968 | No (ANN) | R4(!) |
| pgvector HNSW (m=32, efS=64) | srv | 1621.6 | 313.30 | 2.702 | 3.434 | 387 | 0.9866 | 0.898 | No (ANN) | R4(!) |

#### Early-Termination Head-to-Head

**arxiv_100k_768d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 524.7 | 0.29 | 0.529 | 1.054 | 1,749 | 0.9800 | 0.870 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 524.7 | 0.29 | 1.920 | 4.929 | 488 | 0.9960 | 0.970 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 71.2 | 1.40 | 0.220 | 0.281 | 4,439 | 0.9560 | 0.720 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 71.2 | 1.40 | 0.645 | 0.760 | 1,532 | 0.9730 | 0.800 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 133.9 | 0.29 | 0.241 | 0.397 | 3,985 | 0.9620 | 0.690 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 133.9 | 0.29 | 0.689 | 1.420 | 1,355 | 0.9780 | 0.790 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 153.7 | 0.30 | 0.145 | 0.240 | 6,575 | 0.9240 | 0.540 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 153.7 | 0.30 | 0.183 | 0.313 | 5,237 | 0.9640 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.39 | 3.385 | 3.617 | 295 | 1.0000 | 1.000 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.39 | 0.954 | 1.075 | 1,045 | 1.0000 | 1.000 | Formal exact |

**arxiv_1m_768d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4248.6 | 4.77 | 1.214 | 1.911 | 811 | 0.9525 | 0.725 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 4248.6 | 4.77 | 14.153 | 29.706 | 66 | 0.9935 | 0.940 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 556.8 | 14.97 | 0.771 | 0.865 | 1,299 | 0.9245 | 0.565 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/4000, exh) | 1T | 556.8 | 14.97 | 6.501 | 7.436 | 153 | 0.9595 | 0.700 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1082.4 | 4.75 | 0.837 | 1.041 | 1,189 | 0.9375 | 0.590 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 1082.4 | 4.75 | 6.047 | 11.089 | 158 | 0.9725 | 0.740 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1132.2 | 4.66 | 0.293 | 0.464 | 3,397 | 0.9060 | 0.485 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1132.2 | 4.66 | 0.407 | 0.649 | 2,428 | 0.9375 | 0.590 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 4.34 | 34.934 | 36.057 | 29 | 0.9995 | 0.995 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 4.34 | 9.564 | 9.926 | 104 | 0.9995 | 0.995 | Formal exact |

**dbpedia_100k_1536d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 1073.7 | 0.51 | 0.804 | 1.430 | 1,226 | 0.9690 | 0.770 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 1073.7 | 0.51 | 3.063 | 6.589 | 305 | 0.9970 | 0.970 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 147.9 | 3.99 | 0.511 | 0.638 | 1,946 | 0.9500 | 0.630 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 147.9 | 3.99 | 0.966 | 1.404 | 983 | 0.9770 | 0.770 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 272.7 | 0.52 | 0.394 | 0.563 | 2,532 | 0.9620 | 0.700 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 272.7 | 0.52 | 1.069 | 2.066 | 891 | 0.9880 | 0.880 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 312.2 | 0.52 | 0.231 | 0.372 | 4,258 | 0.9230 | 0.540 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 312.2 | 0.52 | 0.286 | 0.469 | 3,272 | 0.9590 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.83 | 6.699 | 7.541 | 148 | 1.0000 | 1.000 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.83 | 1.971 | 2.107 | 508 | 1.0000 | 1.000 | Formal exact |

**dbpedia_500k_1536d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4992.0 | 3.62 | 1.598 | 2.528 | 602 | 0.9385 | 0.645 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/2829, exh) | 1T | 4992.0 | 3.62 | 14.705 | 26.871 | 65 | 0.9980 | 0.980 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 656.9 | 15.54 | 1.303 | 2.100 | 717 | 0.9200 | 0.505 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/2829, exh) | 1T | 656.9 | 15.54 | 4.986 | 7.253 | 191 | 0.9800 | 0.810 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1267.1 | 3.77 | 1.047 | 1.326 | 940 | 0.9350 | 0.610 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/2829, exh) | 1T | 1267.1 | 3.77 | 6.011 | 9.412 | 165 | 0.9910 | 0.910 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1350.9 | 3.75 | 0.381 | 0.574 | 2,629 | 0.8875 | 0.460 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1350.9 | 3.75 | 0.525 | 0.886 | 1,847 | 0.9330 | 0.615 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 4.34 | 41.155 | 54.557 | 24 | 0.9995 | 0.995 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 4.34 | 10.462 | 11.659 | 95 | 0.9995 | 0.995 | Formal exact |

**scifact_384d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 57.1 | 0.02 | 0.102 | 0.157 | 9,806 | 0.9910 | 0.930 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/144, exh) | 1T | 57.1 | 0.02 | 0.164 | 0.265 | 6,049 | 0.9983 | 0.983 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 8.1 | 0.46 | 0.057 | 0.078 | 17,214 | 0.9487 | 0.550 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/144, exh) | 1T | 8.1 | 0.46 | 0.083 | 0.107 | 11,819 | 0.9530 | 0.570 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 14.6 | 0.02 | 0.050 | 0.075 | 19,954 | 0.9760 | 0.780 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/144, exh) | 1T | 14.6 | 0.02 | 0.075 | 0.126 | 13,054 | 0.9830 | 0.830 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 19.4 | 0.02 | 0.034 | 0.059 | 29,252 | 0.9367 | 0.600 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 19.4 | 0.02 | 0.049 | 0.081 | 20,130 | 0.9517 | 0.657 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.01 | 0.080 | 0.118 | 12,359 | 0.9990 | 0.990 | Formal exact |

**sift_1m_128d_l2**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 695.1 | 1.30 | 0.412 | 0.553 | 2,453 | 0.9574 | 0.718 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 695.1 | 1.30 | 7.562 | 10.944 | 129 | 0.9982 | 0.984 | Prob (ADSampling) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 186.2 | 1.31 | 0.205 | 0.249 | 4,901 | 0.9354 | 0.520 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 186.2 | 1.31 | 2.981 | 4.079 | 333 | 0.9686 | 0.694 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 194.5 | 1.31 | 0.113 | 0.156 | 8,804 | 0.8806 | 0.358 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 194.5 | 1.31 | 0.169 | 0.227 | 5,929 | 0.9356 | 0.522 | No (IVF2-SQ8) |
| System-X VerifiedStore (ord, mmap) | 1T | 156.0 | 2.09 | 8.601 | 9.148 | 116 | 0.9992 | 0.992 | Formal exact |
| System-X VerifiedStore (ord, mmap) | 4T | 156.0 | 2.09 | 2.425 | 2.576 | 412 | 0.9992 | 0.992 | Formal exact |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.316 | 0.326 | 0.314 | 3,186 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 8 | 0.631 | 0.659 | 0.079 | 12,620 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 256 | 19.379 | 19.426 | 0.076 | 13,215 | 1.000 | R4(!) |
| FAISS HNSW efS128 | 1 | 0.597 | 0.873 | 0.610 | 1,640 | 0.080 | R4(!) |
| FAISS HNSW efS128 | 8 | 1.338 | 1.612 | 0.168 | 5,948 | 0.080 | R4(!) |
| FAISS HNSW efS128 | 256 | 36.784 | 36.900 | 0.144 | 6,967 | 0.080 | R4(!) |
| PDX IVF F32 all probes | 1 | 0.340 | 0.515 | 0.351 | 2,848 | 0.990 | R4(!) |
| PDX IVF F32 all probes | 8 | 2.787 | 3.086 | 0.349 | 2,868 | 0.990 | R4(!) |
| PDX IVF F32 all probes | 256 | 89.317 | 90.481 | 0.349 | 2,869 | 0.990 | R4(!) |
| PDX IVF SQ8 all probes | 1 | 0.258 | 0.349 | 0.264 | 3,783 | 0.850 | R4(!) |
| PDX IVF SQ8 all probes | 8 | 2.115 | 2.258 | 0.264 | 3,783 | 0.850 | R4(!) |
| PDX IVF SQ8 all probes | 256 | 67.806 | 68.000 | 0.264 | 3,784 | 0.850 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.133 | 0.150 | 0.135 | 7,406 | 1.000 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.812 | 0.862 | 0.102 | 9,838 | 1.000 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 24.062 | 24.230 | 0.094 | 10,627 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 1 | 0.183 | 0.200 | 0.185 | 5,402 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 8 | 1.110 | 1.181 | 0.139 | 7,187 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 256 | 30.696 | 30.814 | 0.120 | 8,336 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.755 | 0.881 | 0.758 | 1,319 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 3.732 | 4.167 | 0.467 | 2,140 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 94.238 | 123.533 | 0.395 | 2,529 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 1 | 0.838 | 3.606 | 0.976 | 1,025 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 8 | 4.029 | 4.558 | 0.507 | 1,970 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 256 | 95.519 | 123.571 | 0.400 | 2,501 | 1.000 | R4(!) |
| System-X VerifiedStore (mmap) | 1 | 0.218 | 0.259 | 0.222 | 4,501 | 0.990 | R7 |
| System-X VerifiedStore (mmap) | 8 | 0.526 | 0.586 | 0.066 | 15,186 | 0.990 | R7 |
| System-X VerifiedStore (mmap) | 256 | 8.833 | 8.907 | 0.034 | 29,024 | 0.990 | R7 |

**arxiv768_100k — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.265 | 0.288 | 0.267 | 3,751 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 8 | 0.525 | 1.349 | 0.074 | 13,536 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 256 | 16.288 | 16.953 | 0.064 | 15,559 | 1.000 | R4(!) |
| FAISS HNSW efS128 | 1 | 0.610 | 0.855 | 0.618 | 1,618 | 0.110 | R4(!) |
| FAISS HNSW efS128 | 8 | 1.367 | 1.620 | 0.172 | 5,813 | 0.110 | R4(!) |
| FAISS HNSW efS128 | 256 | 36.944 | 37.911 | 0.145 | 6,896 | 0.110 | R4(!) |
| PDX IVF F32 all probes | 1 | 0.334 | 0.498 | 0.343 | 2,914 | 1.000 | R4(!) |
| PDX IVF F32 all probes | 8 | 2.782 | 3.015 | 0.346 | 2,891 | 1.000 | R4(!) |
| PDX IVF F32 all probes | 256 | 87.434 | 88.201 | 0.342 | 2,926 | 1.000 | R4(!) |
| PDX IVF SQ8 all probes | 1 | 0.260 | 0.349 | 0.265 | 3,777 | 0.920 | R4(!) |
| PDX IVF SQ8 all probes | 8 | 2.096 | 2.267 | 0.262 | 3,819 | 0.920 | R4(!) |
| PDX IVF SQ8 all probes | 256 | 67.103 | 68.272 | 0.263 | 3,805 | 0.920 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.118 | 0.132 | 0.120 | 8,336 | 1.000 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.719 | 0.773 | 0.090 | 11,105 | 1.000 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 21.432 | 21.459 | 0.084 | 11,951 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 1 | 0.143 | 0.163 | 0.145 | 6,884 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 8 | 0.933 | 1.029 | 0.117 | 8,556 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 256 | 28.645 | 28.659 | 0.112 | 8,939 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.694 | 0.807 | 0.698 | 1,432 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 3.596 | 4.039 | 0.450 | 2,220 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 90.486 | 122.131 | 0.383 | 2,610 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 1 | 0.750 | 1.055 | 0.759 | 1,318 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 8 | 3.936 | 4.349 | 0.495 | 2,021 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 256 | 93.431 | 123.813 | 0.393 | 2,546 | 1.000 | R4(!) |
| System-X VerifiedStore (mmap) | 1 | 0.062 | 0.095 | 0.064 | 15,652 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 8 | 0.316 | 0.361 | 0.040 | 24,992 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 256 | 7.910 | 8.101 | 0.031 | 32,208 | 1.000 | R7 |

**arxiv768_100k — filter: `none`**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 7.090 | 7.368 | 7.112 | 141 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 8 | 9.516 | 9.695 | 1.192 | 839 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 256 | 134.222 | 134.243 | 0.524 | 1,908 | 1.000 | R4(!) |
| FAISS HNSW efS128 | 1 | 0.586 | 0.818 | 0.593 | 1,685 | 0.980 | R4(!) |
| FAISS HNSW efS128 | 8 | 1.329 | 1.583 | 0.167 | 6,003 | 0.980 | R4(!) |
| FAISS HNSW efS128 | 256 | 36.309 | 37.782 | 0.143 | 7,014 | 0.980 | R4(!) |
| PDX IVF F32 all probes | 1 | 2.064 | 5.444 | 2.208 | 453 | 0.970 | R4(!) |
| PDX IVF F32 all probes | 8 | 17.618 | 24.116 | 2.212 | 452 | 0.970 | R4(!) |
| PDX IVF F32 all probes | 256 | 559.578 | 574.400 | 2.190 | 457 | 0.970 | R4(!) |
| PDX IVF SQ8 all probes | 1 | 0.765 | 1.724 | 0.815 | 1,226 | 0.790 | R4(!) |
| PDX IVF SQ8 all probes | 8 | 6.422 | 8.334 | 0.814 | 1,229 | 0.790 | R4(!) |
| PDX IVF SQ8 all probes | 256 | 206.015 | 207.434 | 0.805 | 1,243 | 0.790 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.788 | 0.911 | 0.779 | 1,284 | 1.000 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 5.981 | 6.382 | 0.746 | 1,341 | 1.000 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 188.263 | 188.394 | 0.735 | 1,361 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 1 | 13.387 | 14.085 | 13.422 | 75 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 8 | 75.152 | 75.690 | 9.395 | 106 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 256 | 2077.438 | 2077.539 | 8.114 | 123 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.432 | 1.641 | 1.431 | 699 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 8.929 | 9.407 | 1.114 | 897 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 131.360 | 157.622 | 0.532 | 1,880 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 1 | 14.302 | 18.215 | 14.608 | 68 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 8 | 78.941 | 79.611 | 9.873 | 101 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 256 | 641.684 | 678.172 | 2.538 | 394 | 1.000 | R4(!) |
| System-X VerifiedStore (mmap) | 1 | 0.990 | 1.140 | 0.996 | 1,004 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 8 | 3.424 | 3.764 | 0.428 | 2,334 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 256 | 84.816 | 85.210 | 0.331 | 3,021 | 1.000 | R7 |
| USearch HNSW f32 efS128 | 1 | 1.477 | 2.222 | 1.499 | 667 | 0.970 | R4(!) |
| USearch HNSW f32 efS128 | 8 | 3.386 | 4.280 | 0.427 | 2,343 | 0.970 | R4(!) |
| USearch HNSW f32 efS128 | 256 | 88.138 | 89.735 | 0.345 | 2,897 | 0.970 | R4(!) |

**arxiv768_1m — filter: `1%`**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 3.552 | 3.921 | 3.567 | 280 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 8 | 5.950 | 7.644 | 0.753 | 1,327 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 256 | 189.998 | 192.454 | 0.742 | 1,347 | 1.000 | R4(!) |
| FAISS HNSW efS128 | 1 | 0.777 | 1.190 | 0.786 | 1,272 | 0.046 | R4(!) |
| FAISS HNSW efS128 | 8 | 1.820 | 2.253 | 0.228 | 4,384 | 0.046 | R4(!) |
| FAISS HNSW efS128 | 256 | 48.376 | 50.317 | 0.191 | 5,243 | 0.046 | R4(!) |
| PDX IVF F32 all probes | 1 | 2.830 | 4.368 | 2.914 | 343 | 0.966 | R4(!) |
| PDX IVF F32 all probes | 8 | 23.106 | 27.179 | 2.908 | 344 | 0.966 | R4(!) |
| PDX IVF F32 all probes | 256 | 763.393 | 782.301 | 2.988 | 335 | 0.966 | R4(!) |
| PDX IVF SQ8 all probes | 1 | 2.350 | 3.312 | 2.402 | 416 | 0.824 | R4(!) |
| PDX IVF SQ8 all probes | 8 | 18.953 | 22.865 | 2.383 | 420 | 0.824 | R4(!) |
| PDX IVF SQ8 all probes | 256 | 607.914 | 615.002 | 2.381 | 420 | 0.824 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.810 | 1.007 | 0.812 | 1,231 | 0.993 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 6.171 | 6.865 | 0.772 | 1,296 | 0.993 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 198.353 | 199.315 | 0.772 | 1,295 | 0.993 | R4(!) |
| Qdrant Edge exact (FP32) | 1 | 1.966 | 2.255 | 1.965 | 509 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 8 | 10.593 | 10.847 | 1.321 | 757 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 256 | 237.448 | 237.566 | 0.928 | 1,078 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.361 | 1.603 | 1.369 | 730 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 5.659 | 6.543 | 0.714 | 1,401 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 155.097 | 194.402 | 0.643 | 1,556 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 1 | 3.360 | 6.515 | 3.527 | 283 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 8 | 7.613 | 8.333 | 0.941 | 1,063 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 256 | 167.070 | 205.734 | 0.689 | 1,451 | 1.000 | R4(!) |
| System-X VerifiedStore (mmap) | 1 | 0.864 | 0.958 | 0.869 | 1,150 | 0.995 | R7 |
| System-X VerifiedStore (mmap) | 8 | 1.571 | 1.759 | 0.197 | 5,070 | 0.995 | R7 |
| System-X VerifiedStore (mmap) | 256 | 20.528 | 20.642 | 0.080 | 12,474 | 0.995 | R7 |

**arxiv768_1m — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 2.605 | 2.802 | 2.615 | 382 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 8 | 5.332 | 5.665 | 0.671 | 1,490 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 256 | 171.981 | 174.690 | 0.672 | 1,489 | 1.000 | R4(!) |
| FAISS HNSW efS128 | 1 | 0.775 | 1.178 | 0.785 | 1,273 | 0.039 | R4(!) |
| FAISS HNSW efS128 | 8 | 1.793 | 2.282 | 0.225 | 4,443 | 0.039 | R4(!) |
| FAISS HNSW efS128 | 256 | 47.812 | 48.402 | 0.187 | 5,354 | 0.039 | R4(!) |
| PDX IVF F32 all probes | 1 | 2.713 | 4.107 | 2.777 | 360 | 0.965 | R4(!) |
| PDX IVF F32 all probes | 8 | 21.945 | 24.631 | 2.771 | 361 | 0.965 | R4(!) |
| PDX IVF F32 all probes | 256 | 700.848 | 720.070 | 2.750 | 364 | 0.965 | R4(!) |
| PDX IVF SQ8 all probes | 1 | 2.231 | 3.169 | 2.279 | 439 | 0.812 | R4(!) |
| PDX IVF SQ8 all probes | 8 | 18.054 | 19.745 | 2.263 | 442 | 0.812 | R4(!) |
| PDX IVF SQ8 all probes | 256 | 586.934 | 589.007 | 2.287 | 437 | 0.812 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.776 | 0.902 | 0.772 | 1,295 | 0.999 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 5.724 | 6.184 | 0.719 | 1,391 | 0.999 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 182.836 | 187.357 | 0.717 | 1,394 | 0.999 | R4(!) |
| Qdrant Edge exact (FP32) | 1 | 1.192 | 1.318 | 1.199 | 834 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 8 | 7.820 | 8.046 | 0.975 | 1,025 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 256 | 215.324 | 215.395 | 0.841 | 1,189 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.228 | 1.390 | 1.230 | 813 | 0.997 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 5.734 | 6.251 | 0.718 | 1,393 | 0.997 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 159.657 | 195.424 | 0.658 | 1,519 | 0.997 | R4(!) |
| Qdrant exact (FP32, gRPC) | 1 | 1.945 | 3.578 | 2.024 | 494 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 8 | 10.937 | 11.484 | 1.368 | 731 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 256 | 297.387 | 334.430 | 1.197 | 835 | 1.000 | R4(!) |
| System-X VerifiedStore (mmap) | 1 | 0.165 | 0.207 | 0.166 | 6,012 | 0.997 | R7 |
| System-X VerifiedStore (mmap) | 8 | 0.707 | 0.764 | 0.088 | 11,316 | 0.997 | R7 |
| System-X VerifiedStore (mmap) | 256 | 18.411 | 18.601 | 0.072 | 13,914 | 0.997 | R7 |

**arxiv768_1m — filter: `none`**

> **Mixed runs:** rows stitched across R4(!), R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 66.955 | 68.343 | 67.035 | 15 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 8 | 90.895 | 92.700 | 11.383 | 88 | 1.000 | R4(!) |
| FAISS Flat (exact FP32) | 256 | 1333.404 | 1334.891 | 5.210 | 192 | 1.000 | R4(!) |
| FAISS HNSW efS128 | 1 | 0.794 | 1.261 | 0.806 | 1,241 | 0.927 | R4(!) |
| FAISS HNSW efS128 | 8 | 1.813 | 2.415 | 0.228 | 4,384 | 0.927 | R4(!) |
| FAISS HNSW efS128 | 256 | 48.571 | 49.009 | 0.190 | 5,273 | 0.927 | R4(!) |
| PDX IVF F32 all probes | 1 | 14.909 | 31.966 | 15.574 | 64 | 0.962 | R4(!) |
| PDX IVF F32 all probes | 8 | 121.888 | 159.351 | 15.593 | 64 | 0.962 | R4(!) |
| PDX IVF F32 all probes | 256 | 4023.645 | 4078.515 | 15.653 | 64 | 0.962 | R4(!) |
| PDX IVF SQ8 all probes | 1 | 6.362 | 11.776 | 6.567 | 152 | 0.791 | R4(!) |
| PDX IVF SQ8 all probes | 8 | 52.214 | 64.515 | 6.586 | 152 | 0.791 | R4(!) |
| PDX IVF SQ8 all probes | 256 | 1683.967 | 1693.342 | 6.539 | 153 | 0.791 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 1.225 | 1.393 | 1.213 | 824 | 0.963 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 9.314 | 10.091 | 1.163 | 860 | 0.963 | R4(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 296.181 | 299.415 | 1.158 | 864 | 0.963 | R4(!) |
| Qdrant Edge exact (FP32) | 1 | 130.409 | 132.497 | 135.263 | 7 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 8 | 750.071 | 751.917 | 93.767 | 11 | 1.000 | R4(!) |
| Qdrant Edge exact (FP32) | 256 | 20692.101 | 20737.759 | 80.873 | 12 | 1.000 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 2.729 | 3.398 | 2.657 | 376 | 0.991 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 13.949 | 16.765 | 1.702 | 587 | 0.991 | R4(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 335.502 | 375.823 | 1.348 | 742 | 0.991 | R4(!) |
| Qdrant exact (FP32, gRPC) | 1 | 52.060 | 60.184 | 52.445 | 19 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 8 | 258.009 | 262.705 | 32.265 | 31 | 1.000 | R4(!) |
| Qdrant exact (FP32, gRPC) | 256 | 7261.312 | 7290.036 | 28.383 | 35 | 1.000 | R4(!) |
| System-X VerifiedStore (mmap) | 1 | 9.524 | 10.030 | 9.536 | 105 | 0.993 | R7 |
| System-X VerifiedStore (mmap) | 8 | 27.110 | 28.224 | 3.397 | 294 | 0.993 | R7 |
| System-X VerifiedStore (mmap) | 256 | 670.973 | 675.037 | 2.624 | 381 | 0.993 | R7 |
| USearch HNSW f32 efS128 | 1 | 2.119 | 3.309 | 2.149 | 465 | 0.938 | R4(!) |
| USearch HNSW f32 efS128 | 8 | 4.815 | 6.091 | 0.603 | 1,660 | 0.938 | R4(!) |
| USearch HNSW f32 efS128 | 256 | 128.970 | 132.094 | 0.506 | 1,978 | 0.938 | R4(!) |

#### Filtered Search (Selectivity Sweep)

> **Mixed runs:** rows stitched across R4(!), R7.

| Selectivity | Engine | Threads | ms/q | QPS | Recall | ExSet | Exact Reads | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.577 | 1,732 | 0.743 | 0.100 | 0.0 | R4(!) |
| 1% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.355 | 2,821 | 0.555 | 0.010 | 0.0 | R4(!) |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.364 | 2,749 | 1.000 | 1.000 | 987.0 | R4(!) |
| 1% | FAISS IndexFlatIP + IDSelector | 4T | 0.358 | 2,794 | 1.000 | 1.000 | 987.0 | R4(!) |
| 1% | LanceDB Flat (prefilter=True) | auto | 10.679 | 94 | 1.000 | 1.000 | 987.0 | R4(!) |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.922 | 255 | 0.004 | 0.000 | 0.0 | R4(!) |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.764 | 266 | 0.949 | 0.720 | 0.0 | R4(!) |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.652 | 1,533 | 1.000 | 1.000 | 0.0 | R4(!) |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.792 | 1,263 | 1.000 | 1.000 | 987.0 | R4(!) |
| 1% | System-X filtered (ord) | 1T | 0.246 | 4,073 | 1.000 | 1.000 | 36.8 | R7 |
| 1% | System-X filtered (ord) | 4T | 0.236 | 4,246 | 1.000 | 1.000 | 36.8 | R7 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.592 | 1,689 | 0.933 | 0.600 | 0.0 | R4(!) |
| 5% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.346 | 2,892 | 0.844 | 0.280 | 0.0 | R4(!) |
| 5% | FAISS IndexFlatIP + IDSelector | 1T | 1.183 | 845 | 1.000 | 1.000 | 5110.0 | R4(!) |
| 5% | FAISS IndexFlatIP + IDSelector | 4T | 1.148 | 871 | 1.000 | 1.000 | 5110.0 | R4(!) |
| 5% | LanceDB Flat (prefilter=True) | auto | 41.375 | 24 | 1.000 | 1.000 | 5110.0 | R4(!) |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.997 | 250 | 0.058 | 0.000 | 0.0 | R4(!) |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.744 | 267 | 0.936 | 0.600 | 0.0 | R4(!) |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.931 | 1,074 | 0.999 | 0.990 | 0.0 | R4(!) |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 1.879 | 532 | 1.000 | 1.000 | 5110.0 | R4(!) |
| 5% | System-X filtered (ord) | 1T | 1.045 | 957 | 1.000 | 1.000 | 41.7 | R7 |
| 5% | System-X filtered (ord) | 4T | 1.069 | 936 | 1.000 | 1.000 | 41.7 | R7 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.594 | 1,684 | 0.971 | 0.770 | 0.0 | R4(!) |
| 10% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.353 | 2,833 | 0.915 | 0.500 | 0.0 | R4(!) |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 2.465 | 406 | 1.000 | 1.000 | 10127.0 | R4(!) |
| 10% | FAISS IndexFlatIP + IDSelector | 4T | 2.361 | 423 | 1.000 | 1.000 | 10127.0 | R4(!) |
| 10% | LanceDB Flat (prefilter=True) | auto | 70.951 | 14 | 1.000 | 1.000 | 10127.0 | R4(!) |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.063 | 246 | 0.105 | 0.000 | 0.0 | R4(!) |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.850 | 260 | 0.924 | 0.500 | 0.0 | R4(!) |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.027 | 974 | 0.999 | 0.990 | 0.0 | R4(!) |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 3.610 | 277 | 1.000 | 1.000 | 10127.0 | R4(!) |
| 10% | System-X filtered (ord) | 1T | 1.972 | 507 | 1.000 | 1.000 | 40.3 | R7 |
| 10% | System-X filtered (ord) | 4T | 0.575 | 1,738 | 1.000 | 1.000 | 40.3 | R7 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.624 | 1,603 | 0.992 | 0.940 | 0.0 | R4(!) |
| 25% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.372 | 2,685 | 0.970 | 0.790 | 0.0 | R4(!) |
| 25% | FAISS IndexFlatIP + IDSelector | 1T | 6.708 | 149 | 1.000 | 1.000 | 25109.0 | R4(!) |
| 25% | FAISS IndexFlatIP + IDSelector | 4T | 6.688 | 150 | 1.000 | 1.000 | 25109.0 | R4(!) |
| 25% | LanceDB Flat (prefilter=True) | auto | 118.791 | 8 | 1.000 | 1.000 | 25109.0 | R4(!) |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.174 | 240 | 0.255 | 0.000 | 0.0 | R4(!) |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.132 | 242 | 0.908 | 0.460 | 0.0 | R4(!) |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.169 | 855 | 0.998 | 0.980 | 0.0 | R4(!) |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 8.823 | 113 | 1.000 | 1.000 | 25109.0 | R4(!) |
| 25% | System-X filtered (ord) | 1T | 3.081 | 325 | 0.997 | 0.970 | 38.5 | R7 |
| 25% | System-X filtered (ord) | 4T | 0.920 | 1,087 | 0.997 | 0.970 | 38.5 | R7 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.654 | 1,529 | 0.994 | 0.940 | 0.0 | R4(!) |
| 50% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.382 | 2,615 | 0.985 | 0.890 | 0.0 | R4(!) |
| 50% | FAISS IndexFlatIP + IDSelector | 1T | 12.296 | 81 | 1.000 | 1.000 | 50059.0 | R4(!) |
| 50% | FAISS IndexFlatIP + IDSelector | 4T | 12.241 | 82 | 1.000 | 1.000 | 50059.0 | R4(!) |
| 50% | LanceDB Flat (prefilter=True) | auto | 116.231 | 9 | 1.000 | 1.000 | 50059.0 | R4(!) |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.181 | 239 | 0.515 | 0.000 | 0.0 | R4(!) |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.869 | 205 | 0.888 | 0.380 | 0.0 | R4(!) |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.358 | 736 | 0.997 | 0.970 | 0.0 | R4(!) |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 16.822 | 59 | 1.000 | 1.000 | 50059.0 | R4(!) |
| 50% | System-X filtered (ord) | 1T | 3.480 | 287 | 1.000 | 1.000 | 39.3 | R7 |
| 50% | System-X filtered (ord) | 4T | 1.006 | 994 | 1.000 | 1.000 | 39.3 | R7 |

#### Filter Selectivity Cliff (Systems)

> **Mixed runs:** rows stitched across R1, R7.

| Selectivity | Engine | p50 ms | p99 ms | QPS | Recall | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Chroma 1.5 HNSW (where) | 317.150 | 319.165 | 3 | 1.000 | 1.000 | R1 |
| 0.1% | FAISS HNSW + IDSelector (efS=128) | 0.602 | 0.836 | 1,633 | 0.227 | 0.000 | R1 |
| 0.1% | FAISS HNSW + IDSelector (efS=64) | 0.357 | 0.484 | 2,813 | 0.123 | 0.000 | R1 |
| 0.1% | FAISS IndexFlatIP + IDSelector (1T) | 0.017 | 0.028 | 57,111 | 1.000 | 1.000 | R1 |
| 0.1% | LanceDB Flat (SQL prefilter) | 5.590 | 6.185 | 178 | 1.000 | 1.000 | R1 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | 5.288 | 19.101 | 166 | 0.919 | 0.520 | R1 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.825 | 8.077 | 663 | 1.000 | 1.000 | R1 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | 0.771 | 0.888 | 1,287 | 1.000 | 1.000 | R1 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 0.082 | 0.096 | 11,945 | 1.000 | 1.000 | R1 |
| 0.1% | Qdrant Edge exact (FP32) | 0.081 | 0.096 | 12,259 | 1.000 | 1.000 | R1 |
| 0.1% | System-X VerifiedStore (1T) | 0.067 | 0.121 | 14,186 | 1.000 | 1.000 | R7 |
| 0.1% | System-X VerifiedStore (4T) | 0.071 | 0.102 | 13,573 | 1.000 | 1.000 | R7 |
| 0.1% | pgvector HNSW (efS=128, iterative) | 0.098 | 0.249 | 9,225 | 1.000 | 1.000 | R1 |
| 0.1% | pgvector exact (FP32) | 0.096 | 0.219 | 9,424 | 1.000 | 1.000 | R1 |
| 0.1% | sqlite-vec (vec0 metadata, exact) | 129.301 | 131.115 | 8 | 1.000 | 1.000 | R1 |
| 1% | Chroma 1.5 HNSW (where) | 326.885 | 341.152 | 3 | 1.000 | 1.000 | R1 |
| 1% | FAISS HNSW + IDSelector (efS=128) | 0.598 | 0.829 | 1,646 | 0.749 | 0.090 | R1 |
| 1% | FAISS HNSW + IDSelector (efS=64) | 0.363 | 0.491 | 2,717 | 0.561 | 0.010 | R1 |
| 1% | FAISS IndexFlatIP + IDSelector (1T) | 0.116 | 0.129 | 8,436 | 1.000 | 1.000 | R1 |
| 1% | LanceDB Flat (SQL prefilter) | 5.926 | 6.532 | 168 | 1.000 | 1.000 | R1 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | 5.321 | 5.541 | 188 | 0.978 | 0.860 | R1 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.867 | 2.521 | 790 | 1.000 | 1.000 | R1 |
| 1% | Qdrant 1.20 exact=True (FP32) | 0.866 | 0.967 | 1,147 | 1.000 | 1.000 | R1 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 0.172 | 0.187 | 5,750 | 1.000 | 1.000 | R1 |
| 1% | Qdrant Edge exact (FP32) | 0.220 | 0.239 | 4,493 | 1.000 | 1.000 | R1 |
| 1% | System-X VerifiedStore (1T) | 0.120 | 0.163 | 8,155 | 0.998 | 0.980 | R7 |
| 1% | System-X VerifiedStore (4T) | 0.120 | 0.151 | 8,113 | 0.998 | 0.980 | R7 |
| 1% | pgvector HNSW (efS=128, iterative) | 0.549 | 0.781 | 1,786 | 1.000 | 1.000 | R1 |
| 1% | pgvector exact (FP32) | 0.546 | 0.748 | 1,790 | 1.000 | 1.000 | R1 |
| 1% | sqlite-vec (vec0 metadata, exact) | 131.639 | 132.588 | 8 | 1.000 | 1.000 | R1 |
| 5% | Chroma 1.5 HNSW (where) | 319.198 | 328.297 | 3 | 1.000 | 1.000 | R1 |
| 5% | FAISS HNSW + IDSelector (efS=128) | 0.603 | 0.834 | 1,631 | 0.941 | 0.640 | R1 |
| 5% | FAISS HNSW + IDSelector (efS=64) | 0.355 | 0.488 | 2,792 | 0.854 | 0.320 | R1 |
| 5% | FAISS IndexFlatIP + IDSelector (1T) | 0.622 | 0.650 | 1,605 | 1.000 | 1.000 | R1 |
| 5% | LanceDB Flat (SQL prefilter) | 7.252 | 9.937 | 136 | 1.000 | 1.000 | R1 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | 5.581 | 5.871 | 179 | 0.993 | 0.950 | R1 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | 1.364 | 3.473 | 646 | 1.000 | 1.000 | R1 |
| 5% | Qdrant 1.20 exact=True (FP32) | 1.194 | 1.365 | 830 | 1.000 | 1.000 | R1 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 0.593 | 0.694 | 1,708 | 0.998 | 0.980 | R1 |
| 5% | Qdrant Edge exact (FP32) | 0.928 | 1.041 | 1,072 | 1.000 | 1.000 | R1 |
| 5% | System-X VerifiedStore (1T) | 0.269 | 0.308 | 3,696 | 1.000 | 1.000 | R7 |
| 5% | System-X VerifiedStore (4T) | 0.258 | 0.292 | 3,815 | 1.000 | 1.000 | R7 |
| 5% | pgvector HNSW (efS=128, iterative) | 90.165 | 557.939 | 8 | 0.991 | 0.930 | R1 |
| 5% | pgvector exact (FP32) | 3.316 | 3.633 | 301 | 1.000 | 1.000 | R1 |
| 5% | sqlite-vec (vec0 metadata, exact) | 134.155 | 134.941 | 7 | 1.000 | 1.000 | R1 |
| 10% | Chroma 1.5 HNSW (where) | 329.663 | 335.972 | 3 | 1.000 | 1.000 | R1 |
| 10% | FAISS HNSW + IDSelector (efS=128) | 0.616 | 0.826 | 1,619 | 0.981 | 0.840 | R1 |
| 10% | FAISS HNSW + IDSelector (efS=64) | 0.369 | 0.514 | 2,694 | 0.925 | 0.530 | R1 |
| 10% | FAISS IndexFlatIP + IDSelector (1T) | 1.260 | 1.337 | 791 | 1.000 | 1.000 | R1 |
| 10% | LanceDB Flat (SQL prefilter) | 8.592 | 10.581 | 115 | 1.000 | 1.000 | R1 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | 10.226 | 12.719 | 98 | 0.992 | 0.940 | R1 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | 1.917 | 3.421 | 486 | 1.000 | 1.000 | R1 |
| 10% | Qdrant 1.20 exact=True (FP32) | 1.609 | 1.898 | 614 | 1.000 | 1.000 | R1 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 0.677 | 0.825 | 1,473 | 1.000 | 1.000 | R1 |
| 10% | Qdrant Edge exact (FP32) | 2.327 | 2.645 | 429 | 1.000 | 1.000 | R1 |
| 10% | System-X VerifiedStore (1T) | 0.436 | 0.481 | 2,296 | 0.999 | 0.990 | R7 |
| 10% | System-X VerifiedStore (4T) | 0.240 | 0.285 | 4,140 | 0.999 | 0.990 | R7 |
| 10% | pgvector HNSW (efS=128, iterative) | 3.915 | 8.969 | 231 | 0.992 | 0.940 | R1 |
| 10% | pgvector exact (FP32) | 7.504 | 7.876 | 133 | 1.000 | 1.000 | R1 |
| 10% | sqlite-vec (vec0 metadata, exact) | 136.762 | 138.594 | 7 | 1.000 | 1.000 | R1 |
| 25% | Chroma 1.5 HNSW (where) | 375.658 | 382.429 | 3 | 0.999 | 0.990 | R1 |
| 25% | FAISS HNSW + IDSelector (efS=128) | 0.650 | 0.889 | 1,528 | 0.984 | 0.840 | R1 |
| 25% | FAISS HNSW + IDSelector (efS=64) | 0.387 | 0.525 | 2,598 | 0.954 | 0.680 | R1 |
| 25% | FAISS IndexFlatIP + IDSelector (1T) | 3.530 | 3.589 | 283 | 1.000 | 1.000 | R1 |
| 25% | LanceDB Flat (SQL prefilter) | 10.508 | 11.306 | 94 | 1.000 | 1.000 | R1 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | 11.021 | 12.099 | 91 | 0.994 | 0.940 | R1 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | 2.958 | 5.444 | 326 | 0.985 | 0.870 | R1 |
| 25% | Qdrant 1.20 exact=True (FP32) | 6.462 | 6.894 | 154 | 1.000 | 1.000 | R1 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 0.936 | 1.185 | 1,062 | 0.999 | 0.990 | R1 |
| 25% | Qdrant Edge exact (FP32) | 7.441 | 7.578 | 134 | 1.000 | 1.000 | R1 |
| 25% | System-X VerifiedStore (1T) | 0.865 | 0.955 | 1,148 | 0.998 | 0.980 | R7 |
| 25% | System-X VerifiedStore (4T) | 0.408 | 0.471 | 2,443 | 0.998 | 0.980 | R7 |
| 25% | pgvector HNSW (efS=128, iterative) | 3.670 | 5.690 | 268 | 0.999 | 0.990 | R1 |
| 25% | pgvector exact (FP32) | 20.291 | 20.623 | 49 | 1.000 | 1.000 | R1 |
| 25% | sqlite-vec (vec0 metadata, exact) | 143.910 | 146.493 | 7 | 1.000 | 1.000 | R1 |
| 50% | Chroma 1.5 HNSW (where) | 456.447 | 465.519 | 2 | 0.998 | 0.980 | R1 |
| 50% | FAISS HNSW + IDSelector (efS=128) | 0.674 | 0.919 | 1,473 | 0.992 | 0.920 | R1 |
| 50% | FAISS HNSW + IDSelector (efS=64) | 0.400 | 0.550 | 2,488 | 0.981 | 0.870 | R1 |
| 50% | FAISS IndexFlatIP + IDSelector (1T) | 7.044 | 7.169 | 142 | 1.000 | 1.000 | R1 |
| 50% | LanceDB Flat (SQL prefilter) | 15.152 | 16.796 | 65 | 1.000 | 1.000 | R1 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | 10.459 | 11.933 | 95 | 0.994 | 0.950 | R1 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | 3.487 | 6.317 | 276 | 0.997 | 0.970 | R1 |
| 50% | Qdrant 1.20 exact=True (FP32) | 9.203 | 9.431 | 109 | 1.000 | 1.000 | R1 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 1.268 | 1.672 | 785 | 0.998 | 0.980 | R1 |
| 50% | Qdrant Edge exact (FP32) | 14.630 | 14.871 | 68 | 1.000 | 1.000 | R1 |
| 50% | System-X VerifiedStore (1T) | 1.754 | 1.960 | 564 | 0.998 | 0.980 | R7 |
| 50% | System-X VerifiedStore (4T) | 0.713 | 0.911 | 1,386 | 0.998 | 0.980 | R7 |
| 50% | pgvector HNSW (efS=128, iterative) | 3.631 | 5.794 | 269 | 0.998 | 0.980 | R1 |
| 50% | pgvector exact (FP32) | 21.197 | 23.387 | 47 | 1.000 | 1.000 | R1 |
| 50% | sqlite-vec (vec0 metadata, exact) | 154.826 | 157.536 | 6 | 1.000 | 1.000 | R1 |
| 100% | Chroma 1.5 HNSW (where) | 2.852 | 3.927 | 346 | 0.997 | 0.970 | R1 |
| 100% | FAISS HNSW + IDSelector (efS=128) | 0.605 | 0.827 | 1,630 | 0.998 | 0.980 | R1 |
| 100% | FAISS HNSW + IDSelector (efS=64) | 0.348 | 0.470 | 2,854 | 0.988 | 0.920 | R1 |
| 100% | FAISS IndexFlatIP + IDSelector (1T) | 13.815 | 13.963 | 72 | 1.000 | 1.000 | R1 |
| 100% | LanceDB Flat (SQL prefilter) | 136.704 | 153.167 | 7 | 1.000 | 1.000 | R1 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | 5.706 | 6.254 | 176 | 0.996 | 0.960 | R1 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | 3.312 | 4.795 | 295 | 1.000 | 1.000 | R1 |
| 100% | Qdrant 1.20 exact=True (FP32) | 6.950 | 8.166 | 143 | 1.000 | 1.000 | R1 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 0.727 | 0.820 | 1,399 | 0.999 | 0.990 | R1 |
| 100% | Qdrant Edge exact (FP32) | 13.474 | 13.690 | 74 | 1.000 | 1.000 | R1 |
| 100% | System-X VerifiedStore (1T) | 3.486 | 3.696 | 286 | 1.000 | 1.000 | R7 |
| 100% | System-X VerifiedStore (4T) | 1.018 | 1.152 | 973 | 1.000 | 1.000 | R7 |
| 100% | pgvector HNSW (efS=128, iterative) | 3.648 | 5.793 | 268 | 0.999 | 0.990 | R1 |
| 100% | pgvector exact (FP32) | 24.184 | 24.989 | 41 | 1.000 | 1.000 | R1 |
| 100% | sqlite-vec (vec0 metadata, exact) | 112.954 | 113.907 | 9 | 1.000 | 1.000 | R1 |

#### Cold-Start & RSS (mmap)

> **Mixed runs:** rows stitched across R1, R7.

| Corpus | Engine | Load ms | First Q ms | RSS Load MB | RSS Query MB | Cache | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | System-X_index_mmap | 15.97 | 3.12 | 174.7 | 307.8 | warm page cache | R7 |
| 100k_1536d | System-X_store_mmap | 24.15 | 3.14 | 188.4 | 308.6 | warm page cache | R7 |
| 100k_1536d | chromadb | 43.81 | 340.77 | 16.2 | 677.4 | warm page cache | R1 |
| 100k_1536d | faiss_mmap | 155.62 | 14.01 | 615.0 | 1.1 | warm page cache | R1 |
| 100k_1536d | faiss_ram | 158.37 | 13.75 | 615.0 | 1.1 | warm page cache | R1 |
| 100k_1536d | lancedb | 2.73 | 1484.16 | 16.1 | 1313.5 | warm page cache | R1 |
| 100k_384d | System-X_index_mmap | 5.96 | 1.11 | 45.1 | 77.6 | warm page cache | R7 |
| 100k_384d | System-X_store_mmap | 14.50 | 1.16 | 58.8 | 78.4 | warm page cache | R7 |
| 100k_384d | chromadb | 43.28 | 130.45 | 16.3 | 215.5 | warm page cache | R1 |
| 100k_384d | faiss_mmap | 40.65 | 3.65 | 154.2 | 0.8 | warm page cache | R1 |
| 100k_384d | faiss_ram | 41.95 | 3.74 | 154.2 | 0.8 | warm page cache | R1 |
| 100k_384d | lancedb | 2.70 | 103.89 | 16.1 | 395.4 | warm page cache | R1 |
| 1M_128d_sift | System-X_store_mmap | 103.64 | 3.89 | 294.0 | 266.6 | warm page cache | R7 |
| 1M_128d_sift | faiss_mmap | 139.36 | 19.66 | 512.6 | 4.7 | warm page cache | R1 |
| 1M_128d_sift | faiss_ram | 134.25 | 19.42 | 512.6 | 4.7 | warm page cache | R1 |
| 1M_128d_sift | lancedb | 2.52 | 319.38 | 16.2 | 675.4 | warm page cache | R1 |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- |
| System-X (batched) | 106.5 | 0.223 | 0.009 | 0.008 | 0.002 |
| System-X (every_op) | 98.3 | 0.238 | 1.039 | 1.008 | 0.974 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Chroma 1.5 delete | 8.12 | 9.17 | 123.8 |
| FAISS HNSW delete (full rebuild) | 1506.13 | 1506.13 | — |
| FAISS IndexIDMap2(FlatIP) delete | 4.95 | 5.10 | 201.6 |
| Qdrant 1.20 delete (gRPC) | 1.18 | 3.40 | 764.5 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.80 | 35.05 | 60.1 | 69 | 99.32% |

#### Dimension Scaling & MMR

| Dim | Padded | RAM MB | FP32 MB | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 32 | 2.6 | 1.2 | 0.052 | 0.078 | 18,319 |
| 31 | 32 | 2.6 | 6.2 | 0.050 | 0.065 | 19,480 |
| 32 | 32 | 2.6 | 6.4 | 0.050 | 0.069 | 19,532 |
| 33 | 64 | 4.4 | 6.6 | 0.059 | 0.083 | 16,398 |
| 384 | 384 | 22.4 | 76.8 | 0.192 | 0.221 | 5,118 |
| 385 | 416 | 24.2 | 77.0 | 0.199 | 0.228 | 4,969 |
| 1024 | 1024 | 58.4 | 204.8 | 0.528 | 0.590 | 1,888 |
| 1536 | 1536 | 87.2 | 307.2 | 0.988 | 1.129 | 1,012 |
| 3072 | 3072 | 173.6 | 614.4 | 2.420 | 2.730 | 412 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 2.804 | 4.848 | 353 |
| rust_search_mmr | 0.559 | 0.693 | 1,780 |

#### Sparse & Hybrid (RRF)

> **Mixed runs:** rows stitched across R1, R7.

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 8.48 | 1.611 | 1.795 | 0.943 | 0.4039 | R1 |
| fiqa | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 8.48 | 3.342 | 3.607 | 0.977 | 0.4067 | R1 |
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 6.32 | 0.985 | 1.390 | 0.863 | 0.4011 | R1 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 6.32 | 4.912 | 5.383 | 0.975 | 0.4080 | R1 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.21 | 1.502 | 1.844 | 0.978 | 0.4075 | R7 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 4T | 2.21 | 0.953 | 1.259 | 0.978 | 0.4075 | R7 |
| fiqa | sparse | Qdrant 1.20 sparse (inverted index) | srv | 8.48 | 0.890 | 1.645 | 1.000 | 0.3478 | R1 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 4T | 6.32 | 0.623 | 1.017 | 1.000 | 0.3478 | R1 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.21 | 0.347 | 0.565 | 0.992 | 0.3478 | R7 |
| scifact | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 0.78 | 1.087 | 1.216 | 0.980 | 0.7192 | R1 |
| scifact | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 0.78 | 1.110 | 1.229 | 0.990 | 0.7240 | R1 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 0.64 | 0.379 | 0.454 | 0.987 | 0.7206 | R1 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 0.64 | 0.482 | 0.560 | 0.980 | 0.7227 | R1 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.23 | 0.320 | 0.396 | 0.997 | 0.7193 | R7 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 4T | 0.23 | 0.321 | 0.396 | 0.997 | 0.7193 | R7 |
| scifact | sparse | Qdrant 1.20 sparse (inverted index) | srv | 0.78 | 0.650 | 3.614 | 1.000 | 0.7024 | R1 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 4T | 0.64 | 0.109 | 0.179 | 1.000 | 0.7024 | R1 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.23 | 0.058 | 0.100 | 1.000 | 0.7024 | R7 |

#### Concurrent Async Benchmark

> **Mixed runs:** rows stitched across R1, R7.

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat Max ms | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | System-X (async) (mmap, coal) | 0.26 | 0.31 | 3,820 | 0.990 | 1.20 | R7 |
| 1% | 1 | rig-core InMemory (BF) | 23.84 | 24.43 | 42 | 1.000 | 1.12 | R1 |
| 1% | 1 | rig-lancedb Flat | 6.74 | 7.15 | 148 | 1.000 | 2.04 | R1 |
| 1% | 1 | rig-lancedb IVF_HNSW_SQ | 2.74 | 3.79 | 362 | 0.900 | 2.02 | R1 |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.35 | 0.40 | 2,843 | 1.000 | 1.19 | R1 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.49 | 0.63 | 2,027 | 1.000 | 1.97 | R1 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.85 | 1.30 | 8,637 | 0.990 | 1.71 | R7 |
| 1% | 8 | rig-core InMemory (BF) | 14.86 | 28.16 | 228 | 1.000 | 397.59 | R1 |
| 1% | 8 | rig-lancedb Flat | 32.61 | 38.88 | 242 | 1.000 | 2.96 | R1 |
| 1% | 8 | rig-lancedb IVF_HNSW_SQ | 6.42 | 10.27 | 1,140 | 0.900 | 3.22 | R1 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.65 | 1.25 | 10,364 | 1.000 | 1.92 | R1 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.86 | 1.63 | 8,015 | 1.000 | 1.32 | R1 |
| none | 1 | System-X (async) (mmap, coal) | 1.00 | 1.15 | 991 | 1.000 | 1.94 | R7 |
| none | 1 | rig-core InMemory (BF) | 85.42 | 86.25 | 12 | 1.000 | 1.13 | R1 |
| none | 1 | rig-lancedb Flat | 114.04 | 125.04 | 9 | 1.000 | 9.50 | R1 |
| none | 1 | rig-lancedb IVF_HNSW_SQ | 4.16 | 55.18 | 189 | 0.770 | 2.27 | R1 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.90 | 1.04 | 1,108 | 0.990 | 1.81 | R1 |
| none | 1 | rig-qdrant exact (FP32) | 13.91 | 14.27 | 72 | 1.000 | 1.83 | R1 |
| none | 8 | System-X (async) (mmap, coal) | 4.20 | 5.26 | 1,841 | 1.000 | 2.53 | R7 |
| none | 8 | rig-core InMemory (BF) | 81.90 | 82.99 | 47 | 1.000 | 1964.51 | R1 |
| none | 8 | rig-lancedb Flat | 388.71 | 643.81 | 20 | 1.000 | 147.76 | R1 |
| none | 8 | rig-lancedb IVF_HNSW_SQ | 8.74 | 14.76 | 859 | 0.770 | 3.76 | R1 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.76 | 4.56 | 3,794 | 0.990 | 1.32 | R1 |
| none | 8 | rig-qdrant exact (FP32) | 28.89 | 41.90 | 263 | 1.000 | 4.53 | R1 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 0.98 | 1.12 | 0.98 | 1007.2 | 89.4 | 1.000 |
| arxiv768_100k | 8 | 3.38 | 3.59 | 0.42 | 2357.4 | 26.1 | 1.000 |
| arxiv768_1m | 1 | 9.45 | 9.89 | 9.45 | 105.5 | 93.1 | 1.000 |
| arxiv768_1m | 8 | 27.01 | 27.80 | 3.38 | 294.8 | 32.6 | 1.000 |

### Core Budget: `t8`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.08 | 13.877 | 14.273 | 72 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 76.8 | 0.08 | 17.184 | 17.485 | 58 | 0.9890 | 0.890 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.08 | 17.309 | 17.567 | 58 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.08 | 17.237 | 18.247 | 58 | 1.0000 | 1.000 | No (heuristic) | R1 |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.35 | 3.599 | 3.787 | 280 | 1.0000 | 1.000 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 588.3 | 16.54 | 1.567 | 2.235 | 631 | 0.9950 | 0.960 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 588.3 | 16.54 | 0.367 | 0.523 | 2,741 | 0.8930 | 0.520 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 588.3 | 16.54 | 0.935 | 1.304 | 1,061 | 0.9850 | 0.890 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 185.6 | 5.40 | 0.706 | 1.007 | 1,394 | 0.8860 | 0.200 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 185.6 | 5.40 | 0.170 | 0.257 | 5,933 | 0.8170 | 0.130 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 185.6 | 5.40 | 0.424 | 0.584 | 2,347 | 0.8840 | 0.180 | No (ANN) | R1 |
| FAISS IndexFlatIP (FP32) | 8T | 307.2 | 0.08 | 3.805 | 7.031 | 256 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 8T | 76.8 | 0.08 | 17.204 | 18.126 | 58 | 0.9890 | 0.890 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 8T | 76.8 | 0.08 | 17.317 | 17.598 | 58 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 8T | 76.8 | 0.08 | 18.332 | 24.600 | 54 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 384.0 | 8.00 | 0.386 | 0.502 | 2,577 | 0.9950 | 0.960 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 384.0 | 8.00 | 0.369 | 0.491 | 2,686 | 0.9580 | 0.640 | No (ANN+INT8) | R1 |
| Qdrant Edge exact (FP32) | 8T | 384.0 | 8.00 | 13.592 | 13.821 | 73 | 1.0000 | 1.000 | Exact FP32 | R1 |
| System-X VerifiedIndex (ord, mmap) | 8T | 88.0 | 0.35 | 0.570 | 0.663 | 1,755 | 1.0000 | 1.000 | Formal exact | R7 |
| System-X VerifiedStore (cosine, mmap) | 8T | 88.0 | 0.73 | 0.589 | 0.681 | 1,691 | 1.0000 | 1.000 | Formal exact | R7 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 384.0 | 7.12 | 0.829 | 0.951 | 1,198 | 0.9970 | 0.970 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 384.0 | 7.12 | 0.819 | 0.970 | 1,216 | 0.9520 | 0.560 | No (ANN+INT8) | R1 |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 384.0 | 7.12 | 6.260 | 6.654 | 159 | 1.0000 | 1.000 | Exact FP32 | R1 |
| pgvector HNSW (m=32, efS=128) | srv | 822.0 | 28.18 | 22.518 | 22.901 | 44 | 1.0000 | 1.000 | No (ANN) | R1 |
| pgvector HNSW (m=32, efS=64) | srv | 822.0 | 28.18 | 22.601 | 22.937 | 44 | 1.0000 | 1.000 | No (ANN) | R1 |
| pgvector exact (seq scan) | srv | 307.2 | 1.70 | 22.673 | 24.529 | 44 | 1.0000 | 1.000 | Exact FP32 | R1 |

**arxiv_1m_768d**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.74 | 137.941 | 138.676 | 7 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.84 | 156.250 | 156.460 | 6 | 0.9820 | 0.825 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.84 | 156.391 | 156.577 | 6 | 0.9995 | 0.995 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.84 | 156.439 | 158.993 | 6 | 0.9995 | 0.995 | No (heuristic) | R1 |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 3.92 | 35.481 | 36.305 | 28 | 0.9995 | 0.995 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4823.5 | 264.66 | 2.170 | 3.510 | 451 | 0.9885 | 0.915 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4823.5 | 264.66 | 0.500 | 0.897 | 1,945 | 0.8705 | 0.450 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4823.5 | 264.66 | 1.292 | 1.948 | 772 | 0.9755 | 0.855 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1602.2 | 115.20 | 1.253 | 2.006 | 781 | 0.8795 | 0.205 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1602.2 | 115.20 | 0.286 | 0.477 | 3,470 | 0.8110 | 0.145 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1602.2 | 115.20 | 0.737 | 1.165 | 1,343 | 0.8740 | 0.205 | No (ANN) | R1 |
| FAISS IndexFlatIP (FP32) | 8T | 3072.0 | 0.74 | 34.796 | 38.244 | 29 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 8T | 768.0 | 0.84 | 156.273 | 156.470 | 6 | 0.9820 | 0.825 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 8T | 768.0 | 0.84 | 156.400 | 156.544 | 6 | 0.9995 | 0.995 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 8T | 768.0 | 0.84 | 156.480 | 157.328 | 6 | 0.9995 | 0.995 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 3840.0 | 118.45 | 0.576 | 1.266 | 1,673 | 0.9840 | 0.890 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 3840.0 | 118.45 | 0.547 | 0.800 | 1,800 | 0.9380 | 0.510 | No (ANN+INT8) | R1 |
| System-X VerifiedIndex (ord, mmap) | 8T | 880.0 | 3.92 | 5.349 | 6.015 | 186 | 0.9995 | 0.995 | Formal exact | R7 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 86.99 | 1.056 | 1.272 | 951 | 0.9935 | 0.945 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 86.99 | 1.040 | 1.292 | 964 | 0.9375 | 0.460 | No (ANN+INT8) | R1 |

**dbpedia_100k_1536d**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.15 | 28.487 | 28.812 | 35 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 153.6 | 0.17 | 32.704 | 33.306 | 31 | 0.9940 | 0.940 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.17 | 32.600 | 33.341 | 31 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.17 | 32.545 | 33.379 | 31 | 1.0000 | 1.000 | No (heuristic) | R1 |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.75 | 7.254 | 7.524 | 138 | 1.0000 | 1.000 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1125.1 | 40.00 | 3.199 | 4.363 | 310 | 0.9950 | 0.970 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1125.1 | 40.00 | 0.678 | 0.933 | 1,464 | 0.9300 | 0.620 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1125.1 | 40.00 | 1.808 | 2.362 | 562 | 0.9900 | 0.930 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 319.8 | 10.78 | 1.266 | 1.720 | 806 | 0.9280 | 0.410 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 319.8 | 10.78 | 0.274 | 0.399 | 3,690 | 0.8730 | 0.270 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 319.8 | 10.78 | 0.690 | 0.941 | 1,464 | 0.9250 | 0.390 | No (ANN) | R1 |
| FAISS IndexFlatIP (FP32) | 8T | 614.4 | 0.15 | 7.126 | 7.251 | 140 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 8T | 153.6 | 0.17 | 32.681 | 33.280 | 31 | 0.9940 | 0.940 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 8T | 153.6 | 0.17 | 34.681 | 35.606 | 29 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 8T | 153.6 | 0.17 | 34.734 | 35.747 | 29 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 768.0 | 19.71 | 1.145 | 1.444 | 914 | 0.9970 | 0.970 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 768.0 | 19.71 | 1.117 | 1.422 | 931 | 0.9840 | 0.840 | No (ANN+INT8) | R1 |
| Qdrant Edge exact (FP32) | 8T | 768.0 | 19.71 | 26.651 | 27.533 | 37 | 1.0000 | 1.000 | Exact FP32 | R1 |
| System-X VerifiedIndex (ord, mmap) | 8T | 174.4 | 0.75 | 1.100 | 1.176 | 907 | 1.0000 | 1.000 | Formal exact | R7 |
| System-X VerifiedStore (cosine, mmap) | 8T | 174.4 | 1.42 | 1.163 | 1.445 | 851 | 1.0000 | 1.000 | Formal exact | R7 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 768.0 | 15.91 | 1.714 | 2.024 | 588 | 0.9990 | 0.990 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 768.0 | 15.91 | 1.680 | 1.964 | 602 | 0.9820 | 0.820 | No (ANN+INT8) | R1 |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 768.0 | 15.91 | 13.642 | 14.127 | 73 | 1.0000 | 1.000 | Exact FP32 | R1 |

**dbpedia_500k_1536d**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.75 | 141.130 | 142.148 | 7 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.83 | 157.098 | 158.248 | 6 | 0.9960 | 0.960 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.83 | 157.008 | 158.261 | 6 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.83 | 156.921 | 158.224 | 6 | 1.0000 | 1.000 | No (heuristic) | R1 |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 3.92 | 34.965 | 37.778 | 29 | 0.9995 | 0.995 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4550.8 | 239.48 | 3.639 | 5.082 | 285 | 0.9855 | 0.905 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4550.8 | 239.48 | 0.789 | 1.211 | 1,248 | 0.8940 | 0.560 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4550.8 | 239.48 | 2.098 | 3.097 | 487 | 0.9710 | 0.835 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1329.6 | 76.34 | 1.507 | 2.093 | 678 | 0.9300 | 0.435 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1329.6 | 76.34 | 0.337 | 0.515 | 2,960 | 0.8525 | 0.305 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1329.6 | 76.34 | 0.884 | 1.202 | 1,158 | 0.9200 | 0.425 | No (ANN) | R1 |
| FAISS IndexFlatIP (FP32) | 8T | 3072.0 | 0.75 | 33.912 | 37.068 | 29 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 8T | 768.0 | 0.83 | 157.245 | 158.210 | 6 | 0.9960 | 0.960 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 8T | 768.0 | 0.83 | 157.138 | 160.354 | 6 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 8T | 768.0 | 0.83 | 157.149 | 158.381 | 6 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 3840.0 | 111.75 | 1.143 | 1.551 | 892 | 0.9845 | 0.905 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 3840.0 | 111.75 | 1.124 | 1.533 | 907 | 0.9765 | 0.825 | No (ANN+INT8) | R1 |
| System-X VerifiedIndex (ord, mmap) | 8T | 872.0 | 3.92 | 5.598 | 5.880 | 179 | 0.9995 | 0.995 | Formal exact | R7 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 95.72 | 1.968 | 2.470 | 518 | 0.9905 | 0.935 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 95.72 | 1.952 | 2.394 | 520 | 0.9765 | 0.795 | No (ANN+INT8) | R1 |

**scifact_384d**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.268 | 0.287 | 3,727 | 1.0000 | 1.000 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 2.0 | 0.01 | 0.422 | 0.435 | 2,371 | 0.9927 | 0.927 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.01 | 0.447 | 0.463 | 2,235 | 1.0000 | 1.000 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.01 | 0.457 | 0.490 | 2,183 | 1.0000 | 1.000 | No (heuristic) | R1 |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.01 | 0.082 | 0.118 | 11,999 | 0.9990 | 0.990 | Formal exact | R7 |
| System-X VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.03 | 0.095 | 0.134 | 10,381 | 0.9990 | 0.990 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.19 | 0.357 | 0.466 | 2,801 | 0.9947 | 0.957 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.19 | 0.088 | 0.135 | 11,271 | 0.9453 | 0.667 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.19 | 0.222 | 0.307 | 4,473 | 0.9897 | 0.910 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.06 | 0.121 | 0.157 | 8,237 | 0.9287 | 0.417 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.06 | 0.030 | 0.049 | 32,061 | 0.8940 | 0.317 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.06 | 0.073 | 0.102 | 13,502 | 0.9253 | 0.403 | No (ANN) | R1 |
| USearch exact f32 | 1T | 8.0 | 0.00 | 1.416 | 1.433 | 706 | 1.0000 | 1.000 | Exact FP32 | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 10.0 | 0.10 | 0.290 | 0.320 | 3,438 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 10.0 | 0.10 | 0.293 | 0.318 | 3,407 | 1.0000 | 1.000 | No (ANN+INT8) | R1 |
| Qdrant Edge exact (FP32) | 8T | 10.0 | 0.10 | 0.282 | 0.316 | 3,529 | 1.0000 | 1.000 | Exact FP32 | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 10.0 | 0.16 | 0.537 | 0.639 | 1,857 | 1.0000 | 1.000 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 10.0 | 0.16 | 0.541 | 0.694 | 1,801 | 1.0000 | 1.000 | No (ANN+INT8) | R1 |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 10.0 | 0.16 | 0.592 | 0.746 | 1,663 | 1.0000 | 1.000 | Exact FP32 | R1 |
| pgvector HNSW (m=32, efS=128) | srv | 20.1 | 1.49 | 1.173 | 1.252 | 851 | 1.0000 | 1.000 | No (ANN) | R1 |
| pgvector HNSW (m=32, efS=64) | srv | 20.1 | 1.49 | 1.186 | 1.232 | 843 | 1.0000 | 1.000 | No (ANN) | R1 |
| pgvector exact (seq scan) | srv | 8.0 | 0.05 | 1.181 | 1.239 | 844 | 1.0000 | 1.000 | Exact FP32 | R1 |

**sift_1m_128d_l2**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.13 | 23.640 | 24.547 | 42 | 0.9994 | 0.994 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 1T | 128.0 | 0.14 | 20.917 | 21.037 | 48 | 0.9848 | 0.854 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.14 | 20.966 | 21.059 | 48 | 0.9996 | 0.996 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.14 | 20.984 | 21.069 | 48 | 0.9992 | 0.992 | No (heuristic) | R1 |
| System-X VerifiedStore (l2, mmap) | 1T | 156.0 | 2.13 | 7.987 | 8.219 | 125 | 0.9992 | 0.998 | Formal exact | R7 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1065.4 | 104.94 | 1.243 | 1.662 | 834 | 0.9886 | 0.904 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1065.4 | 104.94 | 0.271 | 0.431 | 3,705 | 0.8036 | 0.282 | No (ANN) | R1 |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1065.4 | 104.94 | 0.708 | 0.939 | 1,437 | 0.9694 | 0.768 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 796.9 | 29.63 | 0.451 | 0.584 | 2,289 | 0.9070 | 0.296 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 796.9 | 29.63 | 0.090 | 0.130 | 11,164 | 0.7790 | 0.108 | No (ANN) | R1 |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 796.9 | 29.63 | 0.254 | 0.335 | 4,033 | 0.8952 | 0.260 | No (ANN) | R1 |
| FAISS IndexFlatL2 (FP32) | 8T | 512.0 | 0.13 | 10.541 | 12.903 | 94 | 0.9994 | 0.994 | Exact FP32 | R1 |
| FAISS SQ8 (raw INT8) | 8T | 128.0 | 0.14 | 20.962 | 21.038 | 48 | 0.9848 | 0.854 | No | R1 |
| FAISS SQ8 + 3x rescore (top-30) | 8T | 128.0 | 0.14 | 21.021 | 21.171 | 48 | 0.9996 | 0.996 | No (heuristic) | R1 |
| FAISS SQ8 + 5x rescore (top-50) | 8T | 128.0 | 0.14 | 21.034 | 21.182 | 48 | 0.9992 | 0.992 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 640.0 | 34.35 | 0.245 | 0.287 | 4,169 | 0.9904 | 0.910 | No (heuristic) | R1 |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 640.0 | 34.35 | 0.234 | 0.281 | 4,348 | 0.9690 | 0.708 | No (ANN+INT8) | R1 |
| System-X VerifiedStore (l2, mmap) | 8T | 156.0 | 2.13 | 1.326 | 1.536 | 748 | 0.9992 | 0.998 | Formal exact | R7 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 640.0 | 33.44 | 0.683 | 0.767 | 1,467 | 0.9980 | 0.980 | No (heuristic) | R1 |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 640.0 | 33.44 | 0.698 | 0.834 | 1,422 | 0.9682 | 0.696 | No (ANN+INT8) | R1 |
| pgvector HNSW (m=32, efS=128) | srv | 1621.5 | 171.06 | 4.564 | 6.116 | 226 | 0.9966 | 0.968 | No (ANN) | R1 |
| pgvector HNSW (m=32, efS=64) | srv | 1621.5 | 171.06 | 2.739 | 3.473 | 379 | 0.9870 | 0.902 | No (ANN) | R1 |

#### Early-Termination Head-to-Head

**arxiv_100k_768d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 524.7 | 0.29 | 0.535 | 1.005 | 1,784 | 0.9800 | 0.870 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 524.7 | 0.29 | 1.907 | 4.653 | 494 | 0.9960 | 0.970 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 71.2 | 1.40 | 0.222 | 0.276 | 4,412 | 0.9560 | 0.720 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 71.2 | 1.40 | 0.652 | 0.762 | 1,518 | 0.9730 | 0.800 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 133.9 | 0.29 | 0.263 | 0.413 | 3,672 | 0.9620 | 0.690 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 133.9 | 0.29 | 0.741 | 1.478 | 1,265 | 0.9780 | 0.790 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 153.7 | 0.30 | 0.146 | 0.237 | 6,563 | 0.9240 | 0.540 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 153.7 | 0.30 | 0.200 | 0.342 | 4,831 | 0.9640 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.35 | 3.428 | 3.627 | 290 | 1.0000 | 1.000 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 8T | 88.0 | 0.35 | 0.567 | 0.759 | 1,723 | 1.0000 | 1.000 | Formal exact |

**arxiv_1m_768d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4248.6 | 4.77 | 1.213 | 1.900 | 808 | 0.9525 | 0.725 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 4248.6 | 4.77 | 14.323 | 29.602 | 66 | 0.9935 | 0.940 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 556.8 | 14.97 | 0.785 | 0.910 | 1,275 | 0.9245 | 0.565 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/4000, exh) | 1T | 556.8 | 14.97 | 6.351 | 7.564 | 156 | 0.9595 | 0.700 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1082.4 | 4.75 | 0.795 | 1.015 | 1,254 | 0.9375 | 0.590 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 1082.4 | 4.75 | 5.940 | 10.630 | 162 | 0.9725 | 0.740 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1132.2 | 4.66 | 0.290 | 0.466 | 3,393 | 0.9060 | 0.485 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1132.2 | 4.66 | 0.409 | 0.670 | 2,382 | 0.9375 | 0.590 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 4.68 | 33.960 | 34.859 | 29 | 0.9995 | 0.995 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 8T | 880.0 | 4.68 | 5.413 | 6.560 | 182 | 0.9995 | 0.995 | Formal exact |

**dbpedia_100k_1536d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 1073.7 | 0.51 | 0.851 | 1.468 | 1,168 | 0.9690 | 0.770 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 1073.7 | 0.51 | 3.355 | 7.124 | 281 | 0.9970 | 0.970 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 147.9 | 3.99 | 0.535 | 0.664 | 1,869 | 0.9500 | 0.630 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 147.9 | 3.99 | 1.000 | 1.448 | 950 | 0.9770 | 0.770 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 272.7 | 0.52 | 0.394 | 0.584 | 2,509 | 0.9620 | 0.700 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 272.7 | 0.52 | 1.189 | 2.339 | 807 | 0.9880 | 0.880 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 312.2 | 0.52 | 0.237 | 0.389 | 4,111 | 0.9230 | 0.540 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 312.2 | 0.52 | 0.312 | 0.482 | 3,149 | 0.9590 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.75 | 7.054 | 7.325 | 141 | 1.0000 | 1.000 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 8T | 174.4 | 0.75 | 1.094 | 1.547 | 899 | 1.0000 | 1.000 | Formal exact |

**dbpedia_500k_1536d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4992.0 | 3.62 | 1.411 | 2.296 | 686 | 0.9385 | 0.645 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/2829, exh) | 1T | 4992.0 | 3.62 | 13.586 | 23.585 | 72 | 0.9980 | 0.980 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 656.9 | 15.54 | 1.171 | 1.392 | 848 | 0.9200 | 0.505 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/2829, exh) | 1T | 656.9 | 15.54 | 4.626 | 6.990 | 208 | 0.9800 | 0.810 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1267.1 | 3.77 | 1.015 | 1.320 | 974 | 0.9350 | 0.610 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/2829, exh) | 1T | 1267.1 | 3.77 | 5.369 | 8.738 | 182 | 0.9910 | 0.910 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1350.9 | 3.75 | 0.377 | 0.568 | 2,675 | 0.8875 | 0.460 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1350.9 | 3.75 | 0.510 | 0.872 | 1,902 | 0.9330 | 0.615 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 4.33 | 33.515 | 37.453 | 29 | 0.9995 | 0.995 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 8T | 872.0 | 4.33 | 5.171 | 5.665 | 192 | 0.9995 | 0.995 | Formal exact |

**scifact_384d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 57.1 | 0.02 | 0.098 | 0.149 | 10,015 | 0.9910 | 0.930 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/144, exh) | 1T | 57.1 | 0.02 | 0.161 | 0.262 | 6,127 | 0.9983 | 0.983 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 8.1 | 0.46 | 0.055 | 0.079 | 17,708 | 0.9487 | 0.550 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/144, exh) | 1T | 8.1 | 0.46 | 0.081 | 0.106 | 12,071 | 0.9530 | 0.570 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 14.6 | 0.02 | 0.050 | 0.078 | 19,845 | 0.9760 | 0.780 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/144, exh) | 1T | 14.6 | 0.02 | 0.076 | 0.125 | 12,793 | 0.9830 | 0.830 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 19.4 | 0.02 | 0.034 | 0.061 | 29,390 | 0.9367 | 0.600 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 19.4 | 0.02 | 0.049 | 0.083 | 19,955 | 0.9517 | 0.657 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.01 | 0.078 | 0.108 | 12,714 | 0.9990 | 0.990 | Formal exact |

**sift_1m_128d_l2**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 695.1 | 1.30 | 0.416 | 0.566 | 2,411 | 0.9574 | 0.718 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 695.1 | 1.30 | 7.726 | 11.025 | 127 | 0.9982 | 0.984 | Prob (ADSampling) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 186.2 | 1.31 | 0.197 | 0.239 | 5,082 | 0.9354 | 0.520 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 186.2 | 1.31 | 2.973 | 4.019 | 335 | 0.9686 | 0.694 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 194.5 | 1.31 | 0.113 | 0.151 | 8,853 | 0.8806 | 0.358 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 194.5 | 1.31 | 0.168 | 0.218 | 5,982 | 0.9356 | 0.522 | No (IVF2-SQ8) |
| System-X VerifiedStore (ord, mmap) | 1T | 156.0 | 2.05 | 7.979 | 8.233 | 125 | 0.9992 | 0.992 | Formal exact |
| System-X VerifiedStore (ord, mmap) | 8T | 156.0 | 2.05 | 1.347 | 1.673 | 733 | 0.9992 | 0.992 | Formal exact |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.315 | 0.330 | 0.313 | 3,196 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 0.332 | 0.372 | 0.042 | 24,009 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 9.978 | 10.198 | 0.039 | 25,536 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.590 | 0.812 | 0.599 | 1,670 | 0.080 | R1 |
| FAISS HNSW efS128 | 8 | 0.787 | 0.914 | 0.098 | 10,171 | 0.080 | R1 |
| FAISS HNSW efS128 | 256 | 19.487 | 19.873 | 0.076 | 13,093 | 0.080 | R1 |
| PDX IVF F32 all probes | 1 | 0.343 | 0.520 | 0.354 | 2,827 | 0.990 | R1 |
| PDX IVF F32 all probes | 8 | 2.816 | 3.091 | 0.352 | 2,841 | 0.990 | R1 |
| PDX IVF F32 all probes | 256 | 90.532 | 91.405 | 0.354 | 2,826 | 0.990 | R1 |
| PDX IVF SQ8 all probes | 1 | 0.263 | 0.359 | 0.268 | 3,725 | 0.850 | R1 |
| PDX IVF SQ8 all probes | 8 | 2.137 | 2.325 | 0.267 | 3,747 | 0.850 | R1 |
| PDX IVF SQ8 all probes | 256 | 68.364 | 69.233 | 0.268 | 3,738 | 0.850 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.135 | 0.152 | 0.137 | 7,300 | 1.000 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.818 | 0.885 | 0.102 | 9,773 | 1.000 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 23.966 | 24.021 | 0.094 | 10,681 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 1 | 0.190 | 0.208 | 0.192 | 5,208 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 1.106 | 1.170 | 0.139 | 7,220 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 30.722 | 30.767 | 0.120 | 8,332 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.713 | 0.820 | 0.718 | 1,392 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 3.448 | 3.812 | 0.433 | 2,311 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 89.217 | 118.368 | 0.376 | 2,661 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 0.786 | 3.357 | 0.913 | 1,095 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 3.599 | 4.078 | 0.451 | 2,216 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 90.362 | 121.182 | 0.383 | 2,614 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 0.233 | 0.284 | 0.238 | 4,199 | 0.990 | R7 |
| System-X VerifiedStore (mmap) | 8 | 0.514 | 0.592 | 0.064 | 15,592 | 0.990 | R7 |
| System-X VerifiedStore (mmap) | 256 | 8.122 | 8.276 | 0.032 | 31,418 | 0.990 | R7 |

**arxiv768_100k — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.265 | 0.282 | 0.265 | 3,775 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 0.277 | 0.323 | 0.035 | 28,661 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 8.565 | 8.602 | 0.033 | 29,923 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.607 | 0.844 | 0.616 | 1,623 | 0.110 | R1 |
| FAISS HNSW efS128 | 8 | 0.781 | 0.925 | 0.099 | 10,145 | 0.110 | R1 |
| FAISS HNSW efS128 | 256 | 19.365 | 19.671 | 0.076 | 13,189 | 0.110 | R1 |
| PDX IVF F32 all probes | 1 | 0.343 | 0.512 | 0.353 | 2,836 | 1.000 | R1 |
| PDX IVF F32 all probes | 8 | 2.827 | 3.052 | 0.351 | 2,850 | 1.000 | R1 |
| PDX IVF F32 all probes | 256 | 89.592 | 90.292 | 0.350 | 2,856 | 1.000 | R1 |
| PDX IVF SQ8 all probes | 1 | 0.263 | 0.363 | 0.270 | 3,707 | 0.920 | R1 |
| PDX IVF SQ8 all probes | 8 | 2.153 | 2.304 | 0.268 | 3,734 | 0.920 | R1 |
| PDX IVF SQ8 all probes | 256 | 68.205 | 68.784 | 0.267 | 3,748 | 0.920 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.117 | 0.131 | 0.118 | 8,466 | 1.000 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.708 | 0.771 | 0.089 | 11,274 | 1.000 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 21.327 | 21.364 | 0.083 | 12,005 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 1 | 0.145 | 0.160 | 0.147 | 6,816 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 0.939 | 0.997 | 0.118 | 8,506 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 28.522 | 28.540 | 0.111 | 8,976 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.685 | 0.776 | 0.689 | 1,452 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 3.344 | 3.786 | 0.420 | 2,380 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 88.782 | 121.500 | 0.378 | 2,647 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 0.685 | 1.065 | 0.698 | 1,433 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 3.446 | 3.865 | 0.432 | 2,313 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 88.264 | 120.110 | 0.375 | 2,668 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 0.062 | 0.095 | 0.063 | 15,816 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 8 | 0.286 | 0.368 | 0.037 | 27,177 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 256 | 7.422 | 7.542 | 0.029 | 34,389 | 1.000 | R7 |

**arxiv768_100k — filter: `none`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 3.794 | 5.251 | 3.831 | 261 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 5.018 | 8.161 | 0.644 | 1,554 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 68.678 | 72.703 | 0.271 | 3,690 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.580 | 0.813 | 0.588 | 1,702 | 0.980 | R1 |
| FAISS HNSW efS128 | 8 | 0.774 | 0.924 | 0.098 | 10,244 | 0.980 | R1 |
| FAISS HNSW efS128 | 256 | 19.167 | 20.011 | 0.076 | 13,222 | 0.980 | R1 |
| PDX IVF F32 all probes | 1 | 2.046 | 5.315 | 2.211 | 452 | 0.970 | R1 |
| PDX IVF F32 all probes | 8 | 17.408 | 23.571 | 2.202 | 454 | 0.970 | R1 |
| PDX IVF F32 all probes | 256 | 565.452 | 575.267 | 2.211 | 452 | 0.970 | R1 |
| PDX IVF SQ8 all probes | 1 | 0.756 | 1.678 | 0.807 | 1,239 | 0.790 | R1 |
| PDX IVF SQ8 all probes | 8 | 6.460 | 8.292 | 0.813 | 1,230 | 0.790 | R1 |
| PDX IVF SQ8 all probes | 256 | 205.164 | 209.007 | 0.802 | 1,246 | 0.790 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.794 | 0.901 | 0.784 | 1,275 | 0.990 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 6.117 | 6.446 | 0.761 | 1,314 | 0.990 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 196.014 | 196.377 | 0.766 | 1,306 | 0.990 | R1 |
| Qdrant Edge exact (FP32) | 1 | 13.467 | 13.744 | 13.480 | 74 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 75.286 | 75.510 | 9.411 | 106 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 2081.563 | 2082.081 | 8.131 | 123 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.367 | 1.590 | 1.373 | 728 | 0.990 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 8.086 | 8.539 | 1.010 | 990 | 0.990 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 134.249 | 165.006 | 0.550 | 1,819 | 0.990 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 7.271 | 11.079 | 7.557 | 132 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 37.315 | 37.869 | 4.668 | 214 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 402.561 | 433.849 | 1.600 | 625 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 0.595 | 0.743 | 0.604 | 1,657 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 8 | 1.974 | 2.316 | 0.248 | 4,024 | 1.000 | R7 |
| System-X VerifiedStore (mmap) | 256 | 47.011 | 47.586 | 0.184 | 5,432 | 1.000 | R7 |
| USearch HNSW f32 efS128 | 1 | 1.461 | 2.155 | 1.479 | 676 | 0.970 | R1 |
| USearch HNSW f32 efS128 | 8 | 2.008 | 2.257 | 0.253 | 3,954 | 0.970 | R1 |
| USearch HNSW f32 efS128 | 256 | 45.754 | 46.310 | 0.178 | 5,606 | 0.970 | R1 |

**arxiv768_1m — filter: `1%`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 3.756 | 4.209 | 3.785 | 264 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 3.023 | 3.888 | 0.385 | 2,595 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 96.570 | 98.339 | 0.378 | 2,649 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.835 | 1.351 | 0.850 | 1,176 | 0.046 | R1 |
| FAISS HNSW efS128 | 8 | 1.233 | 1.514 | 0.154 | 6,515 | 0.046 | R1 |
| FAISS HNSW efS128 | 256 | 28.178 | 29.597 | 0.111 | 9,014 | 0.046 | R1 |
| PDX IVF F32 all probes | 1 | 3.227 | 4.825 | 3.305 | 303 | 0.966 | R1 |
| PDX IVF F32 all probes | 8 | 26.133 | 29.860 | 3.273 | 306 | 0.966 | R1 |
| PDX IVF F32 all probes | 256 | 844.488 | 850.626 | 3.296 | 303 | 0.966 | R1 |
| PDX IVF SQ8 all probes | 1 | 2.613 | 3.659 | 2.653 | 377 | 0.824 | R1 |
| PDX IVF SQ8 all probes | 8 | 20.882 | 23.260 | 2.628 | 380 | 0.824 | R1 |
| PDX IVF SQ8 all probes | 256 | 665.318 | 673.629 | 2.603 | 384 | 0.824 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.907 | 1.107 | 0.905 | 1,105 | 0.996 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 6.903 | 7.432 | 0.865 | 1,156 | 0.996 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 217.703 | 218.402 | 0.850 | 1,177 | 0.996 | R1 |
| Qdrant Edge exact (FP32) | 1 | 2.203 | 2.369 | 2.204 | 454 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 10.856 | 10.987 | 1.357 | 737 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 237.651 | 237.705 | 0.928 | 1,077 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.510 | 1.751 | 1.516 | 660 | 0.999 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 6.351 | 6.930 | 0.792 | 1,263 | 0.999 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 113.390 | 151.382 | 0.476 | 2,100 | 0.999 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 3.899 | 6.923 | 4.050 | 247 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 9.260 | 9.950 | 1.160 | 862 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 128.939 | 166.765 | 0.540 | 1,852 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 0.640 | 0.883 | 0.650 | 1,539 | 0.995 | R7 |
| System-X VerifiedStore (mmap) | 8 | 1.163 | 1.563 | 0.149 | 6,701 | 0.995 | R7 |
| System-X VerifiedStore (mmap) | 256 | 16.730 | 16.767 | 0.065 | 15,329 | 0.995 | R7 |

**arxiv768_1m — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 2.682 | 2.784 | 2.683 | 373 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 2.829 | 3.121 | 0.357 | 2,804 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 84.192 | 85.448 | 0.329 | 3,041 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.885 | 1.346 | 0.887 | 1,127 | 0.039 | R1 |
| FAISS HNSW efS128 | 8 | 1.211 | 1.518 | 0.152 | 6,593 | 0.039 | R1 |
| FAISS HNSW efS128 | 256 | 27.680 | 29.071 | 0.109 | 9,166 | 0.039 | R1 |
| PDX IVF F32 all probes | 1 | 2.936 | 4.389 | 2.997 | 334 | 0.965 | R1 |
| PDX IVF F32 all probes | 8 | 23.924 | 26.814 | 2.992 | 334 | 0.965 | R1 |
| PDX IVF F32 all probes | 256 | 766.561 | 795.171 | 3.014 | 332 | 0.965 | R1 |
| PDX IVF SQ8 all probes | 1 | 2.385 | 3.370 | 2.431 | 411 | 0.812 | R1 |
| PDX IVF SQ8 all probes | 8 | 19.386 | 21.637 | 2.439 | 410 | 0.812 | R1 |
| PDX IVF SQ8 all probes | 256 | 631.385 | 634.969 | 2.464 | 406 | 0.812 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.833 | 0.955 | 0.831 | 1,204 | 0.995 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 6.372 | 6.916 | 0.796 | 1,257 | 0.995 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 200.307 | 200.934 | 0.782 | 1,278 | 0.995 | R1 |
| Qdrant Edge exact (FP32) | 1 | 1.248 | 1.380 | 1.253 | 798 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 8.023 | 8.113 | 1.003 | 998 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 215.674 | 215.686 | 0.842 | 1,187 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.162 | 1.323 | 1.168 | 856 | 0.999 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 5.383 | 6.054 | 0.674 | 1,483 | 0.999 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 108.469 | 149.947 | 0.462 | 2,166 | 0.999 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 1.346 | 3.466 | 1.435 | 697 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 7.204 | 7.878 | 0.903 | 1,107 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 120.045 | 156.846 | 0.502 | 1,992 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 0.155 | 0.206 | 0.157 | 6,370 | 0.997 | R7 |
| System-X VerifiedStore (mmap) | 8 | 0.642 | 0.696 | 0.080 | 12,465 | 0.997 | R7 |
| System-X VerifiedStore (mmap) | 256 | 15.114 | 15.297 | 0.059 | 16,913 | 0.997 | R7 |

**arxiv768_1m — filter: `none`**

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 34.849 | 37.209 | 34.990 | 29 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 8 | 46.551 | 54.082 | 5.864 | 171 | 1.000 | R1 |
| FAISS Flat (exact FP32) | 256 | 669.616 | 674.691 | 2.619 | 382 | 1.000 | R1 |
| FAISS HNSW efS128 | 1 | 0.826 | 1.324 | 0.840 | 1,191 | 0.927 | R1 |
| FAISS HNSW efS128 | 8 | 1.192 | 1.488 | 0.149 | 6,711 | 0.927 | R1 |
| FAISS HNSW efS128 | 256 | 27.289 | 27.568 | 0.106 | 9,428 | 0.927 | R1 |
| PDX IVF F32 all probes | 1 | 15.008 | 32.356 | 15.735 | 64 | 0.962 | R1 |
| PDX IVF F32 all probes | 8 | 122.590 | 161.014 | 15.672 | 64 | 0.962 | R1 |
| PDX IVF F32 all probes | 256 | 4027.496 | 4093.133 | 15.713 | 64 | 0.962 | R1 |
| PDX IVF SQ8 all probes | 1 | 6.572 | 11.685 | 6.774 | 148 | 0.791 | R1 |
| PDX IVF SQ8 all probes | 8 | 53.431 | 64.969 | 6.754 | 148 | 0.791 | R1 |
| PDX IVF SQ8 all probes | 256 | 1723.548 | 1745.616 | 6.721 | 149 | 0.791 | R1 |
| Qdrant Edge HNSW+INT8 3x | 1 | 1.338 | 1.472 | 1.322 | 757 | 0.959 | R1 |
| Qdrant Edge HNSW+INT8 3x | 8 | 10.229 | 10.754 | 1.275 | 784 | 0.959 | R1 |
| Qdrant Edge HNSW+INT8 3x | 256 | 321.836 | 325.988 | 1.259 | 794 | 0.959 | R1 |
| Qdrant Edge exact (FP32) | 1 | 135.445 | 136.898 | 135.494 | 7 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 8 | 750.207 | 755.898 | 93.832 | 11 | 1.000 | R1 |
| Qdrant Edge exact (FP32) | 256 | 20678.003 | 20678.303 | 80.770 | 12 | 1.000 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 2.074 | 2.709 | 2.074 | 482 | 0.979 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 12.731 | 13.381 | 1.592 | 628 | 0.979 | R1 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 188.727 | 225.709 | 0.770 | 1,299 | 0.979 | R1 |
| Qdrant exact (FP32, gRPC) | 1 | 80.280 | 82.522 | 80.263 | 12 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 8 | 417.952 | 428.196 | 52.380 | 19 | 1.000 | R1 |
| Qdrant exact (FP32, gRPC) | 256 | 3341.021 | 3385.876 | 13.091 | 76 | 1.000 | R1 |
| System-X VerifiedStore (mmap) | 1 | 5.419 | 6.150 | 5.468 | 183 | 0.993 | R7 |
| System-X VerifiedStore (mmap) | 8 | 14.577 | 16.354 | 1.831 | 546 | 0.993 | R7 |
| System-X VerifiedStore (mmap) | 256 | 353.335 | 354.866 | 1.380 | 724 | 0.993 | R7 |
| USearch HNSW f32 efS128 | 1 | 2.131 | 3.303 | 2.167 | 461 | 0.938 | R1 |
| USearch HNSW f32 efS128 | 8 | 2.945 | 4.124 | 0.372 | 2,692 | 0.938 | R1 |
| USearch HNSW f32 efS128 | 256 | 66.239 | 67.298 | 0.259 | 3,860 | 0.938 | R1 |

#### Filtered Search (Selectivity Sweep)

> **Mixed runs:** rows stitched across R1, R7.

| Selectivity | Engine | Threads | ms/q | QPS | Recall | ExSet | Exact Reads | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.636 | 1,573 | 0.743 | 0.100 | 0.0 | R1 |
| 1% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.368 | 2,718 | 0.555 | 0.010 | 0.0 | R1 |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.371 | 2,694 | 1.000 | 1.000 | 987.0 | R1 |
| 1% | FAISS IndexFlatIP + IDSelector | 8T | 0.367 | 2,727 | 1.000 | 1.000 | 987.0 | R1 |
| 1% | LanceDB Flat (prefilter=True) | auto | 9.935 | 101 | 1.000 | 1.000 | 987.0 | R1 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.569 | 280 | 0.005 | 0.000 | 0.0 | R1 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.517 | 284 | 0.963 | 0.770 | 0.0 | R1 |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.581 | 1,722 | 1.000 | 1.000 | 0.0 | R1 |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.662 | 1,511 | 1.000 | 1.000 | 987.0 | R1 |
| 1% | System-X filtered (ord) | 1T | 0.259 | 3,856 | 1.000 | 1.000 | 36.8 | R7 |
| 1% | System-X filtered (ord) | 8T | 0.247 | 4,053 | 1.000 | 1.000 | 36.8 | R7 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.613 | 1,632 | 0.933 | 0.600 | 0.0 | R1 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.361 | 2,768 | 0.844 | 0.280 | 0.0 | R1 |
| 5% | FAISS IndexFlatIP + IDSelector | 1T | 1.233 | 811 | 1.000 | 1.000 | 5110.0 | R1 |
| 5% | FAISS IndexFlatIP + IDSelector | 8T | 1.261 | 793 | 1.000 | 1.000 | 5110.0 | R1 |
| 5% | LanceDB Flat (prefilter=True) | auto | 38.570 | 26 | 1.000 | 1.000 | 5110.0 | R1 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.728 | 268 | 0.055 | 0.000 | 0.0 | R1 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.464 | 289 | 0.944 | 0.610 | 0.0 | R1 |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.731 | 1,369 | 1.000 | 1.000 | 0.0 | R1 |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 1.040 | 962 | 1.000 | 1.000 | 5110.0 | R1 |
| 5% | System-X filtered (ord) | 1T | 1.089 | 918 | 1.000 | 1.000 | 41.7 | R7 |
| 5% | System-X filtered (ord) | 8T | 1.074 | 931 | 1.000 | 1.000 | 41.7 | R7 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.641 | 1,560 | 0.971 | 0.770 | 0.0 | R1 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.388 | 2,576 | 0.915 | 0.500 | 0.0 | R1 |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 2.713 | 369 | 1.000 | 1.000 | 10127.0 | R1 |
| 10% | FAISS IndexFlatIP + IDSelector | 8T | 2.693 | 371 | 1.000 | 1.000 | 10127.0 | R1 |
| 10% | LanceDB Flat (prefilter=True) | auto | 66.517 | 15 | 1.000 | 1.000 | 10127.0 | R1 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.797 | 263 | 0.108 | 0.000 | 0.0 | R1 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.455 | 289 | 0.931 | 0.550 | 0.0 | R1 |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.858 | 1,165 | 0.920 | 0.510 | 0.0 | R1 |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 1.745 | 573 | 1.000 | 1.000 | 10127.0 | R1 |
| 10% | System-X filtered (ord) | 1T | 1.862 | 537 | 1.000 | 1.000 | 40.3 | R7 |
| 10% | System-X filtered (ord) | 8T | 0.442 | 2,260 | 1.000 | 1.000 | 40.3 | R7 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.680 | 1,470 | 0.992 | 0.940 | 0.0 | R1 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.412 | 2,425 | 0.970 | 0.790 | 0.0 | R1 |
| 25% | FAISS IndexFlatIP + IDSelector | 1T | 7.232 | 138 | 1.000 | 1.000 | 25109.0 | R1 |
| 25% | FAISS IndexFlatIP + IDSelector | 8T | 7.203 | 139 | 1.000 | 1.000 | 25109.0 | R1 |
| 25% | LanceDB Flat (prefilter=True) | auto | 110.041 | 9 | 1.000 | 1.000 | 25109.0 | R1 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.834 | 261 | 0.266 | 0.000 | 0.0 | R1 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.741 | 267 | 0.905 | 0.440 | 0.0 | R1 |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.761 | 1,314 | 0.947 | 0.660 | 0.0 | R1 |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 3.346 | 299 | 1.000 | 1.000 | 25109.0 | R1 |
| 25% | System-X filtered (ord) | 1T | 3.357 | 298 | 0.997 | 0.970 | 38.5 | R7 |
| 25% | System-X filtered (ord) | 8T | 0.590 | 1,695 | 0.997 | 0.970 | 38.5 | R7 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.708 | 1,413 | 0.994 | 0.940 | 0.0 | R1 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.420 | 2,379 | 0.985 | 0.890 | 0.0 | R1 |
| 50% | FAISS IndexFlatIP + IDSelector | 1T | 12.757 | 78 | 1.000 | 1.000 | 50059.0 | R1 |
| 50% | FAISS IndexFlatIP + IDSelector | 8T | 12.678 | 79 | 1.000 | 1.000 | 50059.0 | R1 |
| 50% | LanceDB Flat (prefilter=True) | auto | 100.543 | 10 | 1.000 | 1.000 | 50059.0 | R1 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.997 | 250 | 0.505 | 0.000 | 0.0 | R1 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.480 | 223 | 0.872 | 0.350 | 0.0 | R1 |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.885 | 1,131 | 0.988 | 0.890 | 0.0 | R1 |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 6.413 | 156 | 1.000 | 1.000 | 50059.0 | R1 |
| 50% | System-X filtered (ord) | 1T | 3.437 | 291 | 1.000 | 1.000 | 39.3 | R7 |
| 50% | System-X filtered (ord) | 8T | 0.622 | 1,608 | 1.000 | 1.000 | 39.3 | R7 |

#### Filter Selectivity Cliff (Systems)

> **Mixed runs:** rows stitched across R1, R7.

| Selectivity | Engine | p50 ms | p99 ms | QPS | Recall | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Chroma 1.5 HNSW (where) | 323.257 | 327.241 | 3 | 1.000 | 1.000 | R1 |
| 0.1% | FAISS HNSW + IDSelector (efS=128) | 0.596 | 0.821 | 1,658 | 0.227 | 0.000 | R1 |
| 0.1% | FAISS HNSW + IDSelector (efS=64) | 0.347 | 0.473 | 2,855 | 0.123 | 0.000 | R1 |
| 0.1% | FAISS IndexFlatIP + IDSelector (1T) | 0.016 | 0.032 | 58,003 | 1.000 | 1.000 | R1 |
| 0.1% | LanceDB Flat (SQL prefilter) | 5.646 | 6.009 | 176 | 1.000 | 1.000 | R1 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | 5.011 | 5.860 | 198 | 0.919 | 0.520 | R1 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.719 | 5.045 | 942 | 1.000 | 1.000 | R1 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | 0.687 | 0.789 | 1,475 | 1.000 | 1.000 | R1 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 0.082 | 0.113 | 11,946 | 1.000 | 1.000 | R1 |
| 0.1% | Qdrant Edge exact (FP32) | 0.080 | 0.093 | 12,411 | 1.000 | 1.000 | R1 |
| 0.1% | System-X VerifiedStore (1T) | 0.067 | 0.116 | 13,766 | 1.000 | 1.000 | R7 |
| 0.1% | System-X VerifiedStore (8T) | 0.070 | 0.108 | 13,711 | 1.000 | 1.000 | R7 |
| 0.1% | pgvector HNSW (efS=128, iterative) | 0.102 | 0.217 | 9,028 | 1.000 | 1.000 | R1 |
| 0.1% | pgvector exact (FP32) | 0.101 | 0.226 | 9,175 | 1.000 | 1.000 | R1 |
| 0.1% | sqlite-vec (vec0 metadata, exact) | 114.810 | 115.490 | 9 | 1.000 | 1.000 | R1 |
| 1% | Chroma 1.5 HNSW (where) | 332.216 | 349.592 | 3 | 1.000 | 1.000 | R1 |
| 1% | FAISS HNSW + IDSelector (efS=128) | 0.598 | 0.815 | 1,660 | 0.749 | 0.090 | R1 |
| 1% | FAISS HNSW + IDSelector (efS=64) | 0.358 | 0.484 | 2,783 | 0.561 | 0.010 | R1 |
| 1% | FAISS IndexFlatIP + IDSelector (1T) | 0.116 | 0.127 | 8,482 | 1.000 | 1.000 | R1 |
| 1% | LanceDB Flat (SQL prefilter) | 5.939 | 6.494 | 168 | 1.000 | 1.000 | R1 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | 5.065 | 5.327 | 197 | 0.978 | 0.860 | R1 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.787 | 1.543 | 1,086 | 1.000 | 1.000 | R1 |
| 1% | Qdrant 1.20 exact=True (FP32) | 0.764 | 0.948 | 1,292 | 1.000 | 1.000 | R1 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 0.173 | 0.189 | 5,723 | 1.000 | 1.000 | R1 |
| 1% | Qdrant Edge exact (FP32) | 0.221 | 0.238 | 4,446 | 1.000 | 1.000 | R1 |
| 1% | System-X VerifiedStore (1T) | 0.121 | 0.157 | 8,069 | 0.998 | 0.980 | R7 |
| 1% | System-X VerifiedStore (8T) | 0.123 | 0.158 | 7,945 | 0.998 | 0.980 | R7 |
| 1% | pgvector HNSW (efS=128, iterative) | 0.551 | 0.669 | 1,784 | 1.000 | 1.000 | R1 |
| 1% | pgvector exact (FP32) | 0.551 | 0.665 | 1,781 | 1.000 | 1.000 | R1 |
| 1% | sqlite-vec (vec0 metadata, exact) | 118.122 | 118.929 | 8 | 1.000 | 1.000 | R1 |
| 5% | Chroma 1.5 HNSW (where) | 324.271 | 331.848 | 3 | 1.000 | 1.000 | R1 |
| 5% | FAISS HNSW + IDSelector (efS=128) | 0.613 | 0.838 | 1,620 | 0.941 | 0.640 | R1 |
| 5% | FAISS HNSW + IDSelector (efS=64) | 0.352 | 0.485 | 2,833 | 0.854 | 0.320 | R1 |
| 5% | FAISS IndexFlatIP + IDSelector (1T) | 0.620 | 0.645 | 1,615 | 1.000 | 1.000 | R1 |
| 5% | LanceDB Flat (SQL prefilter) | 7.105 | 9.441 | 139 | 1.000 | 1.000 | R1 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | 5.252 | 5.611 | 190 | 0.993 | 0.950 | R1 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | 1.108 | 2.985 | 769 | 1.000 | 1.000 | R1 |
| 5% | Qdrant 1.20 exact=True (FP32) | 1.080 | 1.212 | 930 | 1.000 | 1.000 | R1 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 0.587 | 0.706 | 1,706 | 0.998 | 0.980 | R1 |
| 5% | Qdrant Edge exact (FP32) | 0.931 | 1.046 | 1,065 | 1.000 | 1.000 | R1 |
| 5% | System-X VerifiedStore (1T) | 0.260 | 0.295 | 3,790 | 1.000 | 1.000 | R7 |
| 5% | System-X VerifiedStore (8T) | 0.272 | 0.303 | 3,639 | 1.000 | 1.000 | R7 |
| 5% | pgvector HNSW (efS=128, iterative) | 6.419 | 12.746 | 147 | 0.991 | 0.930 | R1 |
| 5% | pgvector exact (FP32) | 3.199 | 3.561 | 311 | 1.000 | 1.000 | R1 |
| 5% | sqlite-vec (vec0 metadata, exact) | 120.222 | 121.280 | 8 | 1.000 | 1.000 | R1 |
| 10% | Chroma 1.5 HNSW (where) | 334.106 | 340.494 | 3 | 1.000 | 1.000 | R1 |
| 10% | FAISS HNSW + IDSelector (efS=128) | 0.612 | 0.821 | 1,617 | 0.981 | 0.840 | R1 |
| 10% | FAISS HNSW + IDSelector (efS=64) | 0.353 | 0.503 | 2,799 | 0.925 | 0.530 | R1 |
| 10% | FAISS IndexFlatIP + IDSelector (1T) | 1.224 | 1.288 | 815 | 1.000 | 1.000 | R1 |
| 10% | LanceDB Flat (SQL prefilter) | 8.271 | 10.411 | 119 | 1.000 | 1.000 | R1 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | 8.180 | 9.904 | 121 | 0.992 | 0.940 | R1 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | 1.577 | 3.171 | 599 | 1.000 | 1.000 | R1 |
| 10% | Qdrant 1.20 exact=True (FP32) | 1.493 | 1.690 | 667 | 1.000 | 1.000 | R1 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 0.684 | 0.825 | 1,466 | 1.000 | 1.000 | R1 |
| 10% | Qdrant Edge exact (FP32) | 2.251 | 2.537 | 440 | 1.000 | 1.000 | R1 |
| 10% | System-X VerifiedStore (1T) | 0.404 | 0.468 | 2,448 | 0.999 | 0.990 | R7 |
| 10% | System-X VerifiedStore (8T) | 0.211 | 0.250 | 4,708 | 0.999 | 0.990 | R7 |
| 10% | pgvector HNSW (efS=128, iterative) | 4.245 | 8.653 | 222 | 0.992 | 0.940 | R1 |
| 10% | pgvector exact (FP32) | 7.332 | 7.743 | 137 | 1.000 | 1.000 | R1 |
| 10% | sqlite-vec (vec0 metadata, exact) | 122.791 | 123.266 | 8 | 1.000 | 1.000 | R1 |
| 25% | Chroma 1.5 HNSW (where) | 372.496 | 377.885 | 3 | 0.999 | 0.990 | R1 |
| 25% | FAISS HNSW + IDSelector (efS=128) | 0.628 | 0.832 | 1,575 | 0.984 | 0.840 | R1 |
| 25% | FAISS HNSW + IDSelector (efS=64) | 0.377 | 0.513 | 2,612 | 0.954 | 0.680 | R1 |
| 25% | FAISS IndexFlatIP + IDSelector (1T) | 3.488 | 3.591 | 286 | 1.000 | 1.000 | R1 |
| 25% | LanceDB Flat (SQL prefilter) | 9.881 | 10.283 | 101 | 1.000 | 1.000 | R1 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | 9.017 | 9.851 | 112 | 0.994 | 0.940 | R1 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | 2.661 | 4.692 | 380 | 0.985 | 0.870 | R1 |
| 25% | Qdrant 1.20 exact=True (FP32) | 6.123 | 6.532 | 163 | 1.000 | 1.000 | R1 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 0.951 | 1.245 | 1,043 | 0.999 | 0.990 | R1 |
| 25% | Qdrant Edge exact (FP32) | 7.382 | 7.576 | 135 | 1.000 | 1.000 | R1 |
| 25% | System-X VerifiedStore (1T) | 0.919 | 0.973 | 1,102 | 0.998 | 0.980 | R7 |
| 25% | System-X VerifiedStore (8T) | 0.325 | 0.377 | 3,077 | 0.998 | 0.980 | R7 |
| 25% | pgvector HNSW (efS=128, iterative) | 3.790 | 5.717 | 257 | 0.999 | 0.990 | R1 |
| 25% | pgvector exact (FP32) | 20.416 | 20.746 | 49 | 1.000 | 1.000 | R1 |
| 25% | sqlite-vec (vec0 metadata, exact) | 129.866 | 130.650 | 8 | 1.000 | 1.000 | R1 |
| 50% | Chroma 1.5 HNSW (where) | 446.801 | 457.872 | 2 | 0.998 | 0.980 | R1 |
| 50% | FAISS HNSW + IDSelector (efS=128) | 0.661 | 0.904 | 1,493 | 0.992 | 0.920 | R1 |
| 50% | FAISS HNSW + IDSelector (efS=64) | 0.396 | 0.529 | 2,560 | 0.981 | 0.870 | R1 |
| 50% | FAISS IndexFlatIP + IDSelector (1T) | 7.042 | 7.225 | 142 | 1.000 | 1.000 | R1 |
| 50% | LanceDB Flat (SQL prefilter) | 11.904 | 12.474 | 84 | 1.000 | 1.000 | R1 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | 8.712 | 9.254 | 116 | 0.994 | 0.950 | R1 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | 3.017 | 4.782 | 325 | 0.997 | 0.970 | R1 |
| 50% | Qdrant 1.20 exact=True (FP32) | 8.803 | 9.240 | 113 | 1.000 | 1.000 | R1 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 1.298 | 1.696 | 772 | 0.998 | 0.980 | R1 |
| 50% | Qdrant Edge exact (FP32) | 14.641 | 14.946 | 68 | 1.000 | 1.000 | R1 |
| 50% | System-X VerifiedStore (1T) | 1.771 | 1.923 | 562 | 0.998 | 0.980 | R7 |
| 50% | System-X VerifiedStore (8T) | 0.568 | 0.687 | 1,747 | 0.998 | 0.980 | R7 |
| 50% | pgvector HNSW (efS=128, iterative) | 3.809 | 5.878 | 259 | 0.998 | 0.980 | R1 |
| 50% | pgvector exact (FP32) | 19.912 | 20.317 | 50 | 1.000 | 1.000 | R1 |
| 50% | sqlite-vec (vec0 metadata, exact) | 142.181 | 142.695 | 7 | 1.000 | 1.000 | R1 |
| 100% | Chroma 1.5 HNSW (where) | 2.695 | 3.597 | 366 | 0.997 | 0.970 | R1 |
| 100% | FAISS HNSW + IDSelector (efS=128) | 0.592 | 0.816 | 1,673 | 0.998 | 0.980 | R1 |
| 100% | FAISS HNSW + IDSelector (efS=64) | 0.346 | 0.468 | 2,866 | 0.988 | 0.920 | R1 |
| 100% | FAISS IndexFlatIP + IDSelector (1T) | 13.801 | 13.969 | 73 | 1.000 | 1.000 | R1 |
| 100% | LanceDB Flat (SQL prefilter) | 126.257 | 143.470 | 8 | 1.000 | 1.000 | R1 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | 4.448 | 4.831 | 226 | 0.996 | 0.960 | R1 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | 2.738 | 4.043 | 370 | 1.000 | 1.000 | R1 |
| 100% | Qdrant 1.20 exact=True (FP32) | 6.445 | 6.616 | 155 | 1.000 | 1.000 | R1 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 0.791 | 0.907 | 1,283 | 0.999 | 0.990 | R1 |
| 100% | Qdrant Edge exact (FP32) | 13.448 | 13.660 | 74 | 1.000 | 1.000 | R1 |
| 100% | System-X VerifiedStore (1T) | 3.550 | 3.749 | 282 | 1.000 | 1.000 | R7 |
| 100% | System-X VerifiedStore (8T) | 0.615 | 0.714 | 1,615 | 1.000 | 1.000 | R7 |
| 100% | pgvector HNSW (efS=128, iterative) | 3.767 | 5.750 | 260 | 0.999 | 0.990 | R1 |
| 100% | pgvector exact (FP32) | 22.433 | 22.814 | 45 | 1.000 | 1.000 | R1 |
| 100% | sqlite-vec (vec0 metadata, exact) | 100.837 | 101.158 | 10 | 1.000 | 1.000 | R1 |

#### Cold-Start & RSS (mmap)

> **Mixed runs:** rows stitched across R1, R7.

| Corpus | Engine | Load ms | First Q ms | RSS Load MB | RSS Query MB | Cache | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | System-X_index_mmap | 15.54 | 1.86 | 174.7 | 308.1 | warm page cache | R7 |
| 100k_1536d | System-X_store_mmap | 24.07 | 1.81 | 188.4 | 308.9 | warm page cache | R7 |
| 100k_1536d | chromadb | 43.12 | 344.33 | 16.4 | 676.4 | warm page cache | R1 |
| 100k_1536d | faiss_mmap | 152.24 | 7.34 | 615.1 | 1.9 | warm page cache | R1 |
| 100k_1536d | faiss_ram | 153.70 | 7.38 | 615.1 | 1.9 | warm page cache | R1 |
| 100k_1536d | lancedb | 2.29 | 396.30 | 16.2 | 811.9 | warm page cache | R1 |
| 100k_384d | System-X_index_mmap | 5.83 | 0.91 | 45.1 | 78.0 | warm page cache | R7 |
| 100k_384d | System-X_store_mmap | 14.07 | 0.98 | 58.8 | 78.8 | warm page cache | R7 |
| 100k_384d | chromadb | 42.14 | 126.18 | 16.4 | 216.6 | warm page cache | R1 |
| 100k_384d | faiss_mmap | 38.71 | 2.34 | 154.3 | 1.2 | warm page cache | R1 |
| 100k_384d | faiss_ram | 38.79 | 2.38 | 154.3 | 1.3 | warm page cache | R1 |
| 100k_384d | lancedb | 2.15 | 89.07 | 16.2 | 753.5 | warm page cache | R1 |
| 1M_128d_sift | System-X_store_mmap | 101.51 | 2.32 | 294.0 | 267.2 | warm page cache | R7 |
| 1M_128d_sift | faiss_mmap | 133.25 | 10.59 | 512.7 | 5.0 | warm page cache | R1 |
| 1M_128d_sift | faiss_ram | 131.30 | 10.92 | 512.7 | 5.0 | warm page cache | R1 |
| 1M_128d_sift | lancedb | 2.26 | 283.12 | 16.2 | 917.4 | warm page cache | R1 |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- |
| System-X (batched) | 97.2 | 0.177 | 0.008 | 0.008 | 0.002 |
| System-X (every_op) | 102.5 | 0.187 | 1.105 | 1.056 | 1.023 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Chroma 1.5 delete | 9.22 | 12.64 | 105.8 |
| FAISS HNSW delete (full rebuild) | 774.89 | 774.89 | — |
| FAISS IndexIDMap2(FlatIP) delete | 5.11 | 5.24 | 195.6 |
| Qdrant 1.20 delete (gRPC) | 1.26 | 3.97 | 657.4 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.80 | 35.05 | 60.1 | 69 | 99.32% |

#### Dimension Scaling & MMR

| Dim | Padded | RAM MB | FP32 MB | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 32 | 2.6 | 1.2 | 0.044 | 0.085 | 19,824 |
| 31 | 32 | 2.6 | 6.2 | 0.041 | 0.093 | 22,328 |
| 32 | 32 | 2.6 | 6.4 | 0.041 | 0.084 | 23,061 |
| 33 | 64 | 4.4 | 6.6 | 0.046 | 0.105 | 19,651 |
| 384 | 384 | 22.4 | 76.8 | 0.146 | 0.210 | 6,642 |
| 385 | 416 | 24.2 | 77.0 | 0.156 | 0.200 | 6,245 |
| 1024 | 1024 | 58.4 | 204.8 | 0.375 | 0.445 | 2,657 |
| 1536 | 1536 | 87.2 | 307.2 | 0.641 | 0.785 | 1,551 |
| 3072 | 3072 | 173.6 | 614.4 | 1.637 | 2.055 | 608 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 2.882 | 9.020 | 282 |
| rust_search_mmr | 0.445 | 0.575 | 2,227 |

#### Sparse & Hybrid (RRF)

> **Mixed runs:** rows stitched across R1, R7.

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 8.48 | 1.331 | 1.560 | 0.932 | 0.4049 | R1 |
| fiqa | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 8.48 | 3.111 | 3.430 | 0.977 | 0.4055 | R1 |
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 8T | 6.32 | 0.998 | 1.407 | 0.864 | 0.4011 | R1 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 8T | 6.32 | 4.991 | 5.452 | 0.975 | 0.4059 | R1 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.18 | 1.437 | 1.757 | 0.978 | 0.4075 | R7 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 8T | 2.18 | 0.881 | 1.151 | 0.978 | 0.4075 | R7 |
| fiqa | sparse | Qdrant 1.20 sparse (inverted index) | srv | 8.48 | 0.768 | 0.971 | 1.000 | 0.3478 | R1 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 8T | 6.32 | 0.629 | 1.028 | 1.000 | 0.3478 | R1 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.18 | 0.349 | 0.571 | 0.992 | 0.3478 | R7 |
| scifact | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 0.78 | 0.937 | 1.155 | 0.983 | 0.7190 | R1 |
| scifact | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 0.78 | 0.953 | 1.075 | 0.983 | 0.7226 | R1 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 8T | 0.64 | 0.382 | 0.458 | 0.993 | 0.7196 | R1 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 8T | 0.64 | 0.489 | 0.571 | 0.983 | 0.7206 | R1 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.23 | 0.326 | 0.395 | 0.997 | 0.7193 | R7 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 8T | 0.23 | 0.327 | 0.406 | 0.997 | 0.7193 | R7 |
| scifact | sparse | Qdrant 1.20 sparse (inverted index) | srv | 0.78 | 0.533 | 0.669 | 1.000 | 0.7024 | R1 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 8T | 0.64 | 0.110 | 0.174 | 1.000 | 0.7024 | R1 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.23 | 0.058 | 0.107 | 1.000 | 0.7024 | R7 |

#### Concurrent Async Benchmark

> **Mixed runs:** rows stitched across R1, R7.

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat Max ms | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | System-X (async) (mmap, coal) | 0.25 | 0.29 | 3,951 | 0.990 | 1.25 | R7 |
| 1% | 1 | rig-core InMemory (BF) | 23.55 | 24.49 | 42 | 1.000 | 1.12 | R1 |
| 1% | 1 | rig-lancedb Flat | 7.21 | 9.92 | 137 | 1.000 | 2.03 | R1 |
| 1% | 1 | rig-lancedb IVF_HNSW_SQ | 1.78 | 2.18 | 531 | 0.900 | 1.90 | R1 |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.30 | 0.38 | 3,274 | 1.000 | 1.36 | R1 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.38 | 0.48 | 2,568 | 1.000 | 1.67 | R1 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.81 | 1.19 | 9,164 | 0.990 | 1.46 | R7 |
| 1% | 8 | rig-core InMemory (BF) | 15.26 | 26.74 | 396 | 1.000 | 184.35 | R1 |
| 1% | 8 | rig-lancedb Flat | 31.16 | 40.56 | 238 | 1.000 | 1.86 | R1 |
| 1% | 8 | rig-lancedb IVF_HNSW_SQ | 3.65 | 5.74 | 2,061 | 0.900 | 1.53 | R1 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.56 | 1.01 | 13,145 | 1.000 | 1.90 | R1 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.65 | 1.12 | 11,345 | 1.000 | 1.36 | R1 |
| none | 1 | System-X (async) (mmap, coal) | 0.59 | 0.72 | 1,691 | 1.000 | 1.46 | R7 |
| none | 1 | rig-core InMemory (BF) | 86.63 | 87.65 | 12 | 1.000 | 1.89 | R1 |
| none | 1 | rig-lancedb Flat | 88.46 | 93.05 | 11 | 1.000 | 4.94 | R1 |
| none | 1 | rig-lancedb IVF_HNSW_SQ | 1.97 | 21.49 | 385 | 0.770 | 2.04 | R1 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.81 | 0.96 | 1,247 | 0.990 | 1.67 | R1 |
| none | 1 | rig-qdrant exact (FP32) | 9.23 | 9.56 | 108 | 1.000 | 2.00 | R1 |
| none | 8 | System-X (async) (mmap, coal) | 2.41 | 2.76 | 3,282 | 1.000 | 1.58 | R7 |
| none | 8 | rig-core InMemory (BF) | 81.31 | 82.86 | 95 | 1.000 | 975.17 | R1 |
| none | 8 | rig-lancedb Flat | 271.93 | 363.32 | 28 | 1.000 | 81.86 | R1 |
| none | 8 | rig-lancedb IVF_HNSW_SQ | 4.71 | 7.41 | 1,606 | 0.770 | 1.69 | R1 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.61 | 3.41 | 4,216 | 0.990 | 1.44 | R1 |
| none | 8 | rig-qdrant exact (FP32) | 15.34 | 23.10 | 476 | 1.000 | 3.78 | R1 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 0.56 | 0.68 | 0.56 | 1750.3 | 156.1 | 1.000 |
| arxiv768_100k | 8 | 1.89 | 2.20 | 0.24 | 4163.6 | 46.5 | 1.000 |
| arxiv768_1m | 1 | 5.35 | 5.75 | 5.35 | 186.0 | 164.5 | 1.000 |
| arxiv768_1m | 8 | 14.29 | 14.66 | 1.79 | 558.8 | 61.6 | 1.000 |

#### Memory Store Integration — Concurrent Churn

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Ops/s | Search p50 | Insert p50 | Update p50 | Delete p50 | Err/Resurr | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 76 | 86.65 | 69.91 | 95.44 | 80.10 | 0/0 | R1 |
| Mem0 FAISS (mutex O(N) rebuild) | 19 | 6.45 | 398.21 | 998.11 | 375.78 | 0/0 | R1 |
| Mem0 Qdrant (server) | 2,235 | 2.12 | 4.55 | 4.62 | 4.33 | 0/0 | R1 |
| System-X (MemStore) (every_op) | 1,640 | 1.43 | 2.38 | 3.13 | 2.77 | 0/0 | R7 |
| System-X (MemStore) (every_op, fsync off) | 10,455 | 0.76 | 0.68 | 0.63 | 0.60 | 0/0 | R7 |
| System-X (MemStore) (group_commit) | 5,781 | 0.23 | 2.19 | 2.36 | 2.35 | 0/0 | R7 |

#### Memory Store Integration — Temporal Filters

> **Mixed runs:** rows stitched across R1, R7.

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- |
| 10,000 | Mem0 ChromaDB | 25.962 | 26.916 | 39 | 1.000 | R1 |
| 10,000 | Mem0 Qdrant | 0.919 | 1.111 | 1,078 | 1.000 | R1 |
| 10,000 | System-X (MemStore) | 0.165 | 0.243 | 5,766 | 1.000 | R7 |
| 50,000 | Mem0 ChromaDB | 123.245 | 212.164 | 7 | 1.000 | R1 |
| 50,000 | Mem0 Qdrant | 4.977 | 17.056 | 177 | 1.000 | R1 |
| 50,000 | System-X (MemStore) | 0.444 | 0.614 | 2,212 | 1.000 | R7 |

#### Memory Store Integration — Batch Search

> **Mixed runs:** rows stitched across R1, R7.

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 12280.32 | 12261.66 | 122.617 | 1.00x | 1.000 | R1 |
| Mem0 Qdrant | 317.66 | 67.28 | 0.673 | 4.72x | 1.000 | R1 |
| System-X (MemStore) | 44.28 | 6.41 | 0.064 | 6.91x | 0.990 | R7 |

## Machine-B (x86_64, 4 cores, 30 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.06 | 8.669 | 9.052 | 115 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 76.8 | 0.07 | 2.900 | 3.246 | 348 | 0.9890 | 0.890 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.07 | 2.967 | 3.036 | 337 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.07 | 3.018 | 3.103 | 331 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 384.0 | 7.38 | 0.215 | 0.290 | 4,574 | 0.9980 | 0.980 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 384.0 | 7.38 | 0.209 | 0.262 | 4,770 | 0.9440 | 0.510 | No (ANN+INT8) | R5(!) |
| Qdrant Edge exact (FP32) | 1T | 384.0 | 7.38 | 7.657 | 8.049 | 130 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.92 | 2.433 | 2.580 | 410 | 1.0000 | 1.000 | Formal exact | R8 |
| System-X VerifiedStore (cosine, mmap) | 1T | 88.0 | 1.47 | 2.512 | 2.973 | 391 | 1.0000 | 1.000 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 588.0 | 20.79 | 0.998 | 1.469 | 1,001 | 0.9970 | 0.970 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 588.0 | 20.79 | 0.237 | 0.391 | 4,157 | 0.8900 | 0.520 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 588.0 | 20.79 | 0.604 | 1.090 | 1,595 | 0.9840 | 0.880 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 185.3 | 6.90 | 0.416 | 0.584 | 2,378 | 0.8820 | 0.190 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 185.3 | 6.90 | 0.106 | 0.209 | 9,044 | 0.8280 | 0.140 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 185.3 | 6.90 | 0.247 | 0.352 | 3,982 | 0.8790 | 0.180 | No (ANN) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 384.0 | 9.64 | 0.622 | 0.678 | 1,610 | 0.9970 | 0.970 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 384.0 | 9.64 | 0.617 | 0.685 | 1,629 | 0.9650 | 0.660 | No (ANN+INT8) | R5(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 384.0 | 9.64 | 8.202 | 10.328 | 121 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| pgvector HNSW (m=32, efS=128) | srv | 822.0 | 34.72 | 48.932 | 51.074 | 20 | 1.0000 | 1.000 | No (ANN) | R5(!) |
| pgvector HNSW (m=32, efS=64) | srv | 822.0 | 34.72 | 48.935 | 51.037 | 20 | 1.0000 | 1.000 | No (ANN) | R5(!) |
| pgvector exact (seq scan) | srv | 307.2 | 1.45 | 48.995 | 51.899 | 20 | 1.0000 | 1.000 | Exact FP32 | R5(!) |

**arxiv_1m_768d**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.60 | 70.902 | 73.369 | 14 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.67 | 26.885 | 28.858 | 37 | 0.9820 | 0.825 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.67 | 26.958 | 29.115 | 37 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.67 | 26.987 | 29.035 | 37 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 116.50 | 0.297 | 0.420 | 3,360 | 0.9910 | 0.940 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 3840.0 | 116.50 | 0.294 | 0.422 | 3,382 | 0.9455 | 0.515 | No (ANN+INT8) | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 10.49 | 24.631 | 26.599 | 40 | 0.9995 | 0.990 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4823.1 | 392.23 | 1.613 | 2.555 | 602 | 0.9900 | 0.935 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4823.1 | 392.23 | 0.374 | 0.703 | 2,654 | 0.8715 | 0.460 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4823.1 | 392.23 | 0.927 | 1.510 | 1,041 | 0.9700 | 0.825 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1601.8 | 168.63 | 0.739 | 1.206 | 1,336 | 0.8805 | 0.195 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1601.8 | 168.63 | 0.185 | 0.399 | 5,083 | 0.8185 | 0.140 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1601.8 | 168.63 | 0.437 | 0.706 | 2,247 | 0.8730 | 0.195 | No (ANN) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 101.07 | 1.212 | 1.454 | 811 | 0.9930 | 0.950 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 101.07 | 1.185 | 1.627 | 831 | 0.9415 | 0.490 | No (ANN+INT8) | R5(!) |

**dbpedia_100k_1536d**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.12 | 17.746 | 19.713 | 56 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 153.6 | 0.13 | 5.938 | 6.263 | 170 | 0.9940 | 0.940 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.13 | 6.082 | 6.385 | 166 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.13 | 6.069 | 6.341 | 167 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 768.0 | 15.51 | 0.409 | 0.638 | 2,485 | 0.9950 | 0.970 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 768.0 | 15.51 | 0.405 | 0.518 | 2,530 | 0.9830 | 0.850 | No (ANN+INT8) | R5(!) |
| Qdrant Edge exact (FP32) | 1T | 768.0 | 15.51 | 14.359 | 16.266 | 70 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 2.02 | 4.895 | 6.267 | 200 | 1.0000 | 1.000 | Formal exact | R8 |
| System-X VerifiedStore (cosine, mmap) | 1T | 174.4 | 3.26 | 4.902 | 5.576 | 203 | 1.0000 | 1.000 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1124.9 | 50.87 | 2.057 | 2.817 | 499 | 0.9940 | 0.960 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1124.9 | 50.87 | 0.453 | 0.685 | 2,242 | 0.8950 | 0.540 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1124.9 | 50.87 | 1.215 | 1.651 | 859 | 0.9820 | 0.890 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 319.6 | 15.60 | 0.745 | 1.016 | 1,365 | 0.9280 | 0.410 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 319.6 | 15.60 | 0.169 | 0.296 | 5,832 | 0.8710 | 0.250 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 319.6 | 15.60 | 0.437 | 0.586 | 2,327 | 0.9170 | 0.370 | No (ANN) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 768.0 | 21.82 | 0.845 | 1.047 | 1,139 | 0.9930 | 0.950 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 768.0 | 21.82 | 0.822 | 0.989 | 1,188 | 0.9820 | 0.840 | No (ANN+INT8) | R5(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 768.0 | 21.82 | 15.120 | 15.460 | 66 | 1.0000 | 1.000 | Exact FP32 | R5(!) |

**dbpedia_500k_1536d**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.60 | 82.057 | 86.555 | 12 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.67 | 32.384 | 34.244 | 31 | 0.9960 | 0.960 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.67 | 32.372 | 34.658 | 31 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.67 | 32.513 | 35.210 | 31 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 102.82 | 0.440 | 0.579 | 2,259 | 0.9825 | 0.890 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 3840.0 | 102.82 | 0.430 | 0.618 | 2,332 | 0.9695 | 0.760 | No (ANN+INT8) | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 11.16 | 24.124 | 26.986 | 41 | 0.9995 | 0.995 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4550.6 | 334.20 | 2.487 | 3.706 | 407 | 0.9860 | 0.905 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4550.6 | 334.20 | 0.520 | 0.874 | 1,901 | 0.8765 | 0.485 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4550.6 | 334.20 | 1.422 | 2.115 | 708 | 0.9720 | 0.845 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1329.4 | 117.74 | 0.890 | 1.287 | 1,130 | 0.9215 | 0.425 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1329.4 | 117.74 | 0.223 | 0.390 | 4,315 | 0.8420 | 0.280 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1329.4 | 117.74 | 0.544 | 0.855 | 1,808 | 0.9125 | 0.410 | No (ANN) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 85.43 | 20.465 | 22.113 | 49 | 0.9965 | 0.970 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 85.43 | 22.155 | 25.650 | 45 | 0.9840 | 0.850 | No (ANN+INT8) | R5(!) |

**scifact_384d**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.084 | 0.096 | 11,789 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 2.0 | 0.01 | 0.051 | 0.058 | 19,454 | 0.9927 | 0.927 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.01 | 0.068 | 0.079 | 12,826 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.01 | 0.075 | 0.083 | 13,243 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 10.0 | 0.07 | 0.154 | 0.165 | 6,487 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 10.0 | 0.07 | 0.158 | 0.166 | 6,432 | 1.0000 | 1.000 | No (ANN+INT8) | R5(!) |
| Qdrant Edge exact (FP32) | 1T | 10.0 | 0.07 | 0.150 | 0.167 | 6,518 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.03 | 0.053 | 0.067 | 18,777 | 0.9990 | 0.983 | Formal exact | R8 |
| System-X VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.05 | 0.058 | 0.067 | 17,301 | 0.9990 | 0.983 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.16 | 0.142 | 0.183 | 7,045 | 0.9973 | 0.973 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.16 | 0.034 | 0.067 | 28,378 | 0.9433 | 0.667 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.16 | 0.085 | 0.114 | 11,573 | 0.9923 | 0.933 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.08 | 0.079 | 0.099 | 12,738 | 0.9303 | 0.430 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.08 | 0.018 | 0.028 | 53,092 | 0.8917 | 0.307 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.08 | 0.047 | 0.064 | 21,204 | 0.9277 | 0.423 | No (ANN) | R5(!) |
| USearch exact f32 | 1T | 8.0 | 0.00 | 0.692 | 0.714 | 1,443 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 10.0 | 0.11 | 0.532 | 0.568 | 1,880 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 10.0 | 0.11 | 0.530 | 0.569 | 1,882 | 1.0000 | 1.000 | No (ANN+INT8) | R5(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 10.0 | 0.11 | 0.539 | 3.762 | 1,365 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| pgvector HNSW (m=32, efS=128) | srv | 19.7 | 1.20 | 0.754 | 0.768 | 1,314 | 1.0000 | 1.000 | No (ANN) | R5(!) |
| pgvector HNSW (m=32, efS=64) | srv | 19.7 | 1.20 | 0.754 | 0.779 | 1,324 | 1.0000 | 1.000 | No (ANN) | R5(!) |
| pgvector exact (seq scan) | srv | 8.0 | 0.04 | 0.752 | 0.862 | 1,317 | 1.0000 | 1.000 | Exact FP32 | R5(!) |

**sift_1m_128d_l2**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.10 | 12.937 | 15.057 | 77 | 0.9994 | 0.994 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 128.0 | 0.12 | 5.046 | 5.361 | 197 | 0.9848 | 0.854 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.12 | 5.088 | 6.067 | 196 | 0.9994 | 0.994 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.12 | 5.108 | 5.443 | 195 | 0.9994 | 0.994 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 640.0 | 45.74 | 0.154 | 0.178 | 6,594 | 0.9918 | 0.920 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 640.0 | 45.74 | 0.151 | 0.194 | 6,538 | 0.9700 | 0.716 | No (ANN+INT8) | R5(!) |
| System-X VerifiedStore (l2, mmap) | 1T | 156.0 | 2.90 | 5.105 | 5.934 | 193 | 0.9992 | 0.998 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1065.0 | 91.14 | 0.479 | 0.626 | 2,160 | 0.9932 | 0.938 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1065.0 | 91.14 | 0.107 | 0.167 | 9,336 | 0.8136 | 0.286 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1065.0 | 91.14 | 0.277 | 0.371 | 3,697 | 0.9692 | 0.786 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 796.5 | 43.65 | 0.258 | 0.331 | 3,958 | 0.9074 | 0.302 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 796.5 | 43.65 | 0.056 | 0.096 | 17,475 | 0.7774 | 0.116 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 796.5 | 43.65 | 0.147 | 0.195 | 6,901 | 0.8956 | 0.272 | No (ANN) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 640.0 | 78.12 | 0.551 | 0.605 | 1,807 | 0.9916 | 0.924 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 640.0 | 78.12 | 0.544 | 0.618 | 1,820 | 0.9648 | 0.664 | No (ANN+INT8) | R5(!) |
| pgvector HNSW (m=32, efS=128) | srv | 1621.4 | 235.90 | 2.737 | 4.747 | 362 | 0.9970 | 0.972 | No (ANN) | R5(!) |
| pgvector HNSW (m=32, efS=64) | srv | 1621.4 | 235.90 | 23.467 | 369.090 | 20 | 0.9878 | 0.908 | No (ANN) | R5(!) |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.249 | 0.259 | 0.251 | 3,984 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 8 | 1.971 | 2.122 | 0.247 | 4,045 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 256 | 67.284 | 67.733 | 0.259 | 3,856 | 1.000 | R5(!) |
| FAISS HNSW efS128 | 1 | 0.361 | 0.493 | 0.366 | 2,733 | 0.080 | R5(!) |
| FAISS HNSW efS128 | 8 | 2.879 | 3.172 | 0.359 | 2,782 | 0.080 | R5(!) |
| FAISS HNSW efS128 | 256 | 91.318 | 92.311 | 0.357 | 2,803 | 0.080 | R5(!) |
| PDX IVF F32 all probes | 1 | 0.188 | 0.274 | 0.192 | 5,202 | 0.990 | R5(!) |
| PDX IVF F32 all probes | 8 | 1.532 | 1.665 | 0.191 | 5,228 | 0.990 | R5(!) |
| PDX IVF F32 all probes | 256 | 49.056 | 49.303 | 0.192 | 5,218 | 0.990 | R5(!) |
| PDX IVF SQ8 all probes | 1 | 0.145 | 0.188 | 0.147 | 6,790 | 0.850 | R5(!) |
| PDX IVF SQ8 all probes | 8 | 1.178 | 1.247 | 0.147 | 6,786 | 0.850 | R5(!) |
| PDX IVF SQ8 all probes | 256 | 37.123 | 37.159 | 0.145 | 6,900 | 0.850 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.057 | 0.065 | 0.058 | 17,289 | 1.000 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.349 | 0.400 | 0.044 | 22,472 | 1.000 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 10.230 | 10.275 | 0.040 | 25,010 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 1 | 0.084 | 0.091 | 0.085 | 11,785 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 8 | 0.542 | 0.584 | 0.068 | 14,719 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 256 | 16.588 | 16.619 | 0.065 | 15,441 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.500 | 0.550 | 0.502 | 1,994 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 2.491 | 2.621 | 0.312 | 3,202 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 72.364 | 113.284 | 0.321 | 3,114 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 1 | 0.524 | 4.222 | 0.706 | 1,416 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 8 | 2.643 | 2.765 | 0.331 | 3,017 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 256 | 76.648 | 119.981 | 0.341 | 2,929 | 1.000 | R5(!) |
| System-X VerifiedStore (mmap) | 1 | 0.132 | 0.144 | 0.133 | 7,516 | 0.990 | R8 |
| System-X VerifiedStore (mmap) | 8 | 0.418 | 0.503 | 0.053 | 18,982 | 0.990 | R8 |
| System-X VerifiedStore (mmap) | 256 | 9.955 | 10.414 | 0.039 | 25,475 | 0.990 | R8 |

**arxiv768_100k — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.189 | 0.199 | 0.191 | 5,244 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 8 | 1.497 | 1.521 | 0.187 | 5,341 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 256 | 47.970 | 60.988 | 0.200 | 4,992 | 1.000 | R5(!) |
| FAISS HNSW efS128 | 1 | 0.356 | 0.488 | 0.359 | 2,785 | 0.110 | R5(!) |
| FAISS HNSW efS128 | 8 | 2.864 | 3.162 | 0.357 | 2,802 | 0.110 | R5(!) |
| FAISS HNSW efS128 | 256 | 90.358 | 91.965 | 0.354 | 2,825 | 0.110 | R5(!) |
| PDX IVF F32 all probes | 1 | 0.176 | 0.262 | 0.181 | 5,516 | 1.000 | R5(!) |
| PDX IVF F32 all probes | 8 | 1.444 | 1.596 | 0.180 | 5,545 | 1.000 | R5(!) |
| PDX IVF F32 all probes | 256 | 45.993 | 46.075 | 0.180 | 5,564 | 1.000 | R5(!) |
| PDX IVF SQ8 all probes | 1 | 0.133 | 0.177 | 0.137 | 7,307 | 0.920 | R5(!) |
| PDX IVF SQ8 all probes | 8 | 1.065 | 1.151 | 0.134 | 7,457 | 0.920 | R5(!) |
| PDX IVF SQ8 all probes | 256 | 34.161 | 34.190 | 0.133 | 7,496 | 0.920 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.047 | 0.054 | 0.048 | 20,917 | 1.000 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.303 | 0.347 | 0.038 | 26,194 | 1.000 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 8.994 | 9.025 | 0.035 | 28,487 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 1 | 0.072 | 0.079 | 0.073 | 13,789 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 8 | 0.488 | 0.506 | 0.061 | 16,400 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 256 | 15.046 | 15.063 | 0.059 | 17,026 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.479 | 0.515 | 0.481 | 2,080 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 2.406 | 2.528 | 0.302 | 3,311 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 69.307 | 109.805 | 0.311 | 3,218 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 1 | 0.505 | 0.650 | 0.517 | 1,933 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 8 | 2.580 | 2.736 | 0.323 | 3,091 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 256 | 75.653 | 117.499 | 0.336 | 2,980 | 1.000 | R5(!) |
| System-X VerifiedStore (mmap) | 1 | 0.045 | 0.053 | 0.046 | 21,875 | 1.000 | R8 |
| System-X VerifiedStore (mmap) | 8 | 0.299 | 0.331 | 0.038 | 26,665 | 1.000 | R8 |
| System-X VerifiedStore (mmap) | 256 | 9.299 | 9.379 | 0.036 | 27,475 | 1.000 | R8 |

**arxiv768_100k — filter: `none`**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 8.820 | 9.256 | 8.841 | 113 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 8 | 70.496 | 72.151 | 8.823 | 113 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 256 | 741.682 | 742.424 | 2.896 | 345 | 1.000 | R5(!) |
| FAISS HNSW efS128 | 1 | 0.341 | 0.463 | 0.344 | 2,909 | 0.980 | R5(!) |
| FAISS HNSW efS128 | 8 | 2.716 | 2.958 | 0.339 | 2,952 | 0.980 | R5(!) |
| FAISS HNSW efS128 | 256 | 86.199 | 87.706 | 0.338 | 2,959 | 0.980 | R5(!) |
| PDX IVF F32 all probes | 1 | 1.140 | 3.163 | 1.232 | 811 | 0.960 | R5(!) |
| PDX IVF F32 all probes | 8 | 9.735 | 13.255 | 1.226 | 816 | 0.960 | R5(!) |
| PDX IVF F32 all probes | 256 | 314.595 | 319.785 | 1.229 | 814 | 0.960 | R5(!) |
| PDX IVF SQ8 all probes | 1 | 0.428 | 1.077 | 0.468 | 2,135 | 0.780 | R5(!) |
| PDX IVF SQ8 all probes | 8 | 3.615 | 5.168 | 0.470 | 2,129 | 0.780 | R5(!) |
| PDX IVF SQ8 all probes | 256 | 119.464 | 121.473 | 0.467 | 2,142 | 0.780 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.452 | 0.517 | 0.451 | 2,220 | 0.990 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 3.565 | 3.747 | 0.445 | 2,247 | 0.990 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 112.567 | 113.596 | 0.440 | 2,272 | 0.990 | R5(!) |
| Qdrant Edge exact (FP32) | 1 | 7.671 | 8.008 | 7.695 | 130 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 8 | 36.225 | 37.826 | 4.541 | 220 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 256 | 1071.165 | 1071.379 | 4.183 | 239 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.925 | 1.030 | 0.926 | 1,080 | 0.990 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 5.966 | 6.208 | 0.746 | 1,340 | 0.990 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 169.114 | 210.450 | 0.699 | 1,430 | 0.990 | R5(!) |
| Qdrant exact (FP32, gRPC) | 1 | 8.510 | 15.220 | 8.970 | 111 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 8 | 36.949 | 38.526 | 4.628 | 216 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 256 | 1058.367 | 1100.026 | 4.174 | 240 | 1.000 | R5(!) |
| System-X VerifiedStore (mmap) | 1 | 2.502 | 2.695 | 2.514 | 398 | 1.000 | R8 |
| System-X VerifiedStore (mmap) | 8 | 7.648 | 8.227 | 0.963 | 1,038 | 1.000 | R8 |
| System-X VerifiedStore (mmap) | 256 | 158.891 | 159.965 | 0.621 | 1,610 | 1.000 | R8 |
| USearch HNSW f32 efS128 | 1 | 0.843 | 1.236 | 0.850 | 1,176 | 0.970 | R5(!) |
| USearch HNSW f32 efS128 | 8 | 6.744 | 7.571 | 0.842 | 1,188 | 0.970 | R5(!) |
| USearch HNSW f32 efS128 | 256 | 213.010 | 213.412 | 0.832 | 1,202 | 0.970 | R5(!) |

**arxiv768_1m — filter: `1%`**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 3.511 | 3.718 | 3.456 | 289 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 8 | 27.754 | 30.227 | 3.458 | 289 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 256 | 869.606 | 939.087 | 3.391 | 295 | 1.000 | R5(!) |
| FAISS HNSW efS128 | 1 | 0.484 | 0.694 | 0.490 | 2,041 | 0.046 | R5(!) |
| FAISS HNSW efS128 | 8 | 3.867 | 4.560 | 0.483 | 2,071 | 0.046 | R5(!) |
| FAISS HNSW efS128 | 256 | 123.820 | 124.792 | 0.483 | 2,069 | 0.046 | R5(!) |
| PDX IVF F32 all probes | 1 | 1.692 | 2.900 | 1.759 | 568 | 0.967 | R5(!) |
| PDX IVF F32 all probes | 8 | 13.856 | 16.557 | 1.759 | 568 | 0.967 | R5(!) |
| PDX IVF F32 all probes | 256 | 448.303 | 457.762 | 1.754 | 570 | 0.967 | R5(!) |
| PDX IVF SQ8 all probes | 1 | 1.239 | 1.739 | 1.264 | 791 | 0.822 | R5(!) |
| PDX IVF SQ8 all probes | 8 | 10.021 | 11.755 | 1.263 | 792 | 0.822 | R5(!) |
| PDX IVF SQ8 all probes | 256 | 322.050 | 327.299 | 1.262 | 792 | 0.822 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.372 | 0.926 | 0.388 | 2,579 | 0.990 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 2.891 | 3.998 | 0.367 | 2,727 | 0.990 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 93.045 | 98.572 | 0.369 | 2,711 | 0.990 | R5(!) |
| Qdrant Edge exact (FP32) | 1 | 1.048 | 1.194 | 1.061 | 942 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 8 | 4.581 | 5.110 | 0.579 | 1,726 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 256 | 126.862 | 127.262 | 0.496 | 2,017 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.448 | 1.726 | 1.450 | 690 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 6.153 | 7.426 | 0.774 | 1,292 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 172.060 | 223.206 | 0.721 | 1,387 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 1 | 3.262 | 7.782 | 3.545 | 282 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 8 | 6.860 | 7.562 | 0.861 | 1,162 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 256 | 185.701 | 239.914 | 0.779 | 1,284 | 1.000 | R5(!) |
| System-X VerifiedStore (mmap) | 1 | 3.329 | 3.704 | 3.356 | 298 | 0.987 | R8 |
| System-X VerifiedStore (mmap) | 8 | 4.655 | 5.034 | 0.585 | 1,710 | 0.987 | R8 |
| System-X VerifiedStore (mmap) | 256 | 33.426 | 33.754 | 0.131 | 7,660 | 0.987 | R8 |

**arxiv768_1m — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 1.831 | 2.430 | 1.864 | 537 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 8 | 14.555 | 15.918 | 1.825 | 548 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 256 | 465.985 | 466.872 | 1.820 | 549 | 1.000 | R5(!) |
| FAISS HNSW efS128 | 1 | 0.488 | 0.698 | 0.490 | 2,042 | 0.039 | R5(!) |
| FAISS HNSW efS128 | 8 | 3.905 | 4.547 | 0.485 | 2,062 | 0.039 | R5(!) |
| FAISS HNSW efS128 | 256 | 124.074 | 125.035 | 0.485 | 2,064 | 0.039 | R5(!) |
| PDX IVF F32 all probes | 1 | 1.560 | 2.724 | 1.628 | 614 | 0.968 | R5(!) |
| PDX IVF F32 all probes | 8 | 12.694 | 15.618 | 1.618 | 618 | 0.968 | R5(!) |
| PDX IVF F32 all probes | 256 | 415.294 | 434.350 | 1.636 | 611 | 0.968 | R5(!) |
| PDX IVF SQ8 all probes | 1 | 1.166 | 1.579 | 1.185 | 844 | 0.813 | R5(!) |
| PDX IVF SQ8 all probes | 8 | 9.425 | 11.076 | 1.189 | 841 | 0.813 | R5(!) |
| PDX IVF SQ8 all probes | 256 | 303.853 | 307.997 | 1.186 | 843 | 0.813 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.296 | 0.351 | 0.295 | 3,393 | 0.999 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 2.341 | 3.636 | 0.301 | 3,324 | 0.999 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 76.827 | 80.154 | 0.303 | 3,305 | 0.999 | R5(!) |
| Qdrant Edge exact (FP32) | 1 | 0.605 | 0.660 | 0.609 | 1,642 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 8 | 3.659 | 3.803 | 0.459 | 2,180 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 256 | 111.211 | 111.681 | 0.435 | 2,300 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.778 | 0.964 | 0.782 | 1,279 | 0.999 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 3.951 | 4.237 | 0.495 | 2,019 | 0.999 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 118.025 | 174.248 | 0.517 | 1,934 | 0.999 | R5(!) |
| Qdrant exact (FP32, gRPC) | 1 | 1.273 | 3.410 | 1.356 | 737 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 8 | 5.816 | 6.356 | 0.732 | 1,367 | 1.000 | R5(!) |
| Qdrant exact (FP32, gRPC) | 256 | 167.311 | 220.527 | 0.704 | 1,420 | 1.000 | R5(!) |
| System-X VerifiedStore (mmap) | 1 | 0.195 | 0.212 | 0.195 | 5,123 | 0.992 | R8 |
| System-X VerifiedStore (mmap) | 8 | 0.852 | 0.943 | 0.107 | 9,364 | 0.992 | R8 |
| System-X VerifiedStore (mmap) | 256 | 26.083 | 26.804 | 0.102 | 9,765 | 0.992 | R8 |

**arxiv768_1m — filter: `none`**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 66.712 | 68.532 | 66.822 | 15 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 8 | 534.937 | 537.195 | 66.868 | 15 | 1.000 | R5(!) |
| FAISS Flat (exact FP32) | 256 | 7374.224 | 7381.343 | 28.804 | 35 | 1.000 | R5(!) |
| FAISS HNSW efS128 | 1 | 0.462 | 0.667 | 0.465 | 2,151 | 0.926 | R5(!) |
| FAISS HNSW efS128 | 8 | 3.727 | 4.408 | 0.463 | 2,160 | 0.926 | R5(!) |
| FAISS HNSW efS128 | 256 | 117.288 | 117.958 | 0.457 | 2,186 | 0.926 | R5(!) |
| PDX IVF F32 all probes | 1 | 8.720 | 17.859 | 9.156 | 109 | 0.970 | R5(!) |
| PDX IVF F32 all probes | 8 | 72.455 | 93.014 | 9.168 | 109 | 0.970 | R5(!) |
| PDX IVF F32 all probes | 256 | 2364.865 | 2407.690 | 9.231 | 108 | 0.970 | R5(!) |
| PDX IVF SQ8 all probes | 1 | 5.098 | 9.388 | 5.239 | 191 | 0.792 | R5(!) |
| PDX IVF SQ8 all probes | 8 | 41.470 | 51.487 | 5.219 | 192 | 0.792 | R5(!) |
| PDX IVF SQ8 all probes | 256 | 1342.493 | 1355.620 | 5.228 | 191 | 0.792 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 1.764 | 6.241 | 2.027 | 493 | 0.964 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 4.465 | 4.914 | 0.561 | 1,782 | 0.964 | R5(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 144.139 | 146.453 | 0.563 | 1,777 | 0.964 | R5(!) |
| Qdrant Edge exact (FP32) | 1 | 77.299 | 79.124 | 76.821 | 13 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 8 | 361.351 | 363.146 | 45.187 | 22 | 1.000 | R5(!) |
| Qdrant Edge exact (FP32) | 256 | 10652.301 | 10659.334 | 41.611 | 24 | 1.000 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 3.682 | 35.629 | 7.460 | 134 | 0.988 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 16.895 | 18.220 | 2.107 | 474 | 0.988 | R5(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 447.115 | 498.445 | 1.798 | 556 | 0.988 | R5(!) |
| Qdrant exact (FP32, gRPC) | 1 | 83.421 | 89.924 | 83.446 | 12 | 0.999 | R5(!) |
| Qdrant exact (FP32, gRPC) | 8 | 348.102 | 350.012 | 43.548 | 23 | 0.999 | R5(!) |
| Qdrant exact (FP32, gRPC) | 256 | 9969.875 | 10042.212 | 38.981 | 26 | 0.999 | R5(!) |
| System-X VerifiedStore (mmap) | 1 | 24.752 | 27.084 | 24.943 | 40 | 0.989 | R8 |
| System-X VerifiedStore (mmap) | 8 | 59.343 | 61.017 | 7.433 | 135 | 0.989 | R8 |
| System-X VerifiedStore (mmap) | 256 | 1411.745 | 1418.291 | 5.519 | 181 | 0.989 | R8 |
| USearch HNSW f32 efS128 | 1 | 1.327 | 2.051 | 1.351 | 740 | 0.939 | R5(!) |
| USearch HNSW f32 efS128 | 8 | 10.747 | 13.118 | 1.336 | 749 | 0.939 | R5(!) |
| USearch HNSW f32 efS128 | 256 | 340.874 | 344.954 | 1.330 | 752 | 0.939 | R5(!) |

#### Filtered Search (Selectivity Sweep)

> **Mixed runs:** rows stitched across R5(!), R8.

| Selectivity | Engine | Threads | ms/q | QPS | Recall | ExSet | Exact Reads | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.357 | 2,805 | 0.743 | 0.100 | 0.0 | R5(!) |
| 1% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.207 | 4,838 | 0.555 | 0.010 | 0.0 | R5(!) |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.308 | 3,249 | 1.000 | 1.000 | 987.0 | R5(!) |
| 1% | LanceDB Flat (prefilter=True) | auto | 7.110 | 141 | 1.000 | 1.000 | 987.0 | R5(!) |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 5.164 | 194 | 0.003 | 0.000 | 0.0 | R5(!) |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.124 | 242 | 0.956 | 0.730 | 0.0 | R5(!) |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.465 | 2,151 | 1.000 | 1.000 | 0.0 | R5(!) |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.493 | 2,030 | 1.000 | 1.000 | 987.0 | R5(!) |
| 1% | System-X filtered (ord) | 1T | 0.123 | 8,147 | 1.000 | 1.000 | 36.8 | R8 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.357 | 2,799 | 0.933 | 0.600 | 0.0 | R5(!) |
| 5% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.208 | 4,809 | 0.844 | 0.280 | 0.0 | R5(!) |
| 5% | FAISS IndexFlatIP + IDSelector | 1T | 0.643 | 1,554 | 1.000 | 1.000 | 5110.0 | R5(!) |
| 5% | LanceDB Flat (prefilter=True) | auto | 34.860 | 29 | 1.000 | 1.000 | 5110.0 | R5(!) |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 2.482 | 403 | 0.050 | 0.000 | 0.0 | R5(!) |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.702 | 270 | 0.945 | 0.600 | 0.0 | R5(!) |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.646 | 1,549 | 0.997 | 0.970 | 0.0 | R5(!) |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 1.079 | 927 | 1.000 | 1.000 | 5110.0 | R5(!) |
| 5% | System-X filtered (ord) | 1T | 1.192 | 839 | 1.000 | 1.000 | 41.7 | R8 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.369 | 2,711 | 0.971 | 0.770 | 0.0 | R5(!) |
| 10% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.222 | 4,507 | 0.915 | 0.500 | 0.0 | R5(!) |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 1.552 | 644 | 1.000 | 1.000 | 10127.0 | R5(!) |
| 10% | LanceDB Flat (prefilter=True) | auto | 63.231 | 16 | 1.000 | 1.000 | 10127.0 | R5(!) |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 2.501 | 400 | 0.101 | 0.000 | 0.0 | R5(!) |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.502 | 286 | 0.922 | 0.490 | 0.0 | R5(!) |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.689 | 1,452 | 0.999 | 0.990 | 0.0 | R5(!) |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 2.290 | 437 | 1.000 | 1.000 | 10127.0 | R5(!) |
| 10% | System-X filtered (ord) | 1T | 2.245 | 445 | 1.000 | 1.000 | 40.3 | R8 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.386 | 2,589 | 0.992 | 0.940 | 0.0 | R5(!) |
| 25% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.231 | 4,328 | 0.970 | 0.790 | 0.0 | R5(!) |
| 25% | FAISS IndexFlatIP + IDSelector | 1T | 3.087 | 324 | 1.000 | 1.000 | 25109.0 | R5(!) |
| 25% | LanceDB Flat (prefilter=True) | auto | 120.620 | 8 | 1.000 | 1.000 | 25109.0 | R5(!) |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 2.457 | 407 | 0.254 | 0.000 | 0.0 | R5(!) |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.792 | 264 | 0.893 | 0.380 | 0.0 | R5(!) |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.787 | 1,270 | 0.999 | 0.990 | 0.0 | R5(!) |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 5.404 | 185 | 1.000 | 1.000 | 25109.0 | R5(!) |
| 25% | System-X filtered (ord) | 1T | 3.014 | 332 | 0.997 | 0.970 | 38.5 | R8 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.399 | 2,507 | 0.994 | 0.940 | 0.0 | R5(!) |
| 50% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.237 | 4,224 | 0.985 | 0.890 | 0.0 | R5(!) |
| 50% | FAISS IndexFlatIP + IDSelector | 1T | 5.442 | 184 | 1.000 | 1.000 | 50059.0 | R5(!) |
| 50% | LanceDB Flat (prefilter=True) | auto | 125.354 | 8 | 1.000 | 1.000 | 50059.0 | R5(!) |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 2.492 | 401 | 0.516 | 0.000 | 0.0 | R5(!) |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.272 | 234 | 0.881 | 0.320 | 0.0 | R5(!) |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.857 | 1,166 | 0.996 | 0.960 | 0.0 | R5(!) |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 10.258 | 97 | 1.000 | 1.000 | 50059.0 | R5(!) |
| 50% | System-X filtered (ord) | 1T | 2.515 | 398 | 1.000 | 1.000 | 39.3 | R8 |

#### Filter Selectivity Cliff (Systems)

> **Mixed runs:** rows stitched across R2, R8.

| Selectivity | Engine | p50 ms | p99 ms | QPS | Recall | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Chroma 1.5 HNSW (where) | 187.974 | 194.839 | 5 | 1.000 | 1.000 | R2 |
| 0.1% | FAISS HNSW + IDSelector (efS=128) | 0.364 | 0.490 | 2,751 | 0.227 | 0.000 | R2 |
| 0.1% | FAISS HNSW + IDSelector (efS=64) | 0.211 | 0.283 | 4,772 | 0.123 | 0.000 | R2 |
| 0.1% | FAISS IndexFlatIP + IDSelector (1T) | 0.008 | 0.013 | 123,914 | 1.000 | 1.000 | R2 |
| 0.1% | LanceDB Flat (SQL prefilter) | 3.333 | 5.356 | 295 | 1.000 | 1.000 | R2 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | 3.328 | 38.669 | 214 | 0.932 | 0.590 | R2 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.564 | 8.536 | 762 | 1.000 | 1.000 | R2 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | 0.554 | 0.603 | 1,800 | 1.000 | 1.000 | R2 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 0.040 | 0.054 | 24,397 | 1.000 | 1.000 | R2 |
| 0.1% | Qdrant Edge exact (FP32) | 0.038 | 0.047 | 26,048 | 1.000 | 1.000 | R2 |
| 0.1% | System-X VerifiedStore (1T) | 0.052 | 0.085 | 18,629 | 1.000 | 1.000 | R8 |
| 0.1% | pgvector HNSW (efS=128, iterative) | 0.062 | 0.193 | 14,011 | 1.000 | 1.000 | R2 |
| 0.1% | pgvector exact (FP32) | 0.062 | 0.184 | 14,106 | 1.000 | 1.000 | R2 |
| 0.1% | sqlite-vec (vec0 metadata, exact) | 73.904 | 76.147 | 14 | 1.000 | 1.000 | R2 |
| 1% | Chroma 1.5 HNSW (where) | 204.503 | 214.867 | 5 | 1.000 | 1.000 | R2 |
| 1% | FAISS HNSW + IDSelector (efS=128) | 0.358 | 0.478 | 2,797 | 0.749 | 0.090 | R2 |
| 1% | FAISS HNSW + IDSelector (efS=64) | 0.205 | 0.284 | 4,792 | 0.561 | 0.010 | R2 |
| 1% | FAISS IndexFlatIP + IDSelector (1T) | 0.048 | 0.071 | 20,549 | 1.000 | 1.000 | R2 |
| 1% | LanceDB Flat (SQL prefilter) | 3.525 | 3.696 | 283 | 1.000 | 1.000 | R2 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | 3.381 | 3.656 | 294 | 0.979 | 0.870 | R2 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.616 | 2.651 | 1,103 | 1.000 | 1.000 | R2 |
| 1% | Qdrant 1.20 exact=True (FP32) | 0.631 | 0.663 | 1,586 | 1.000 | 1.000 | R2 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 0.087 | 0.100 | 11,329 | 1.000 | 1.000 | R2 |
| 1% | Qdrant Edge exact (FP32) | 0.117 | 0.124 | 8,476 | 1.000 | 1.000 | R2 |
| 1% | System-X VerifiedStore (1T) | 0.085 | 0.100 | 11,686 | 0.998 | 0.980 | R8 |
| 1% | pgvector HNSW (efS=128, iterative) | 0.349 | 0.551 | 2,769 | 1.000 | 1.000 | R2 |
| 1% | pgvector exact (FP32) | 0.360 | 0.800 | 2,609 | 1.000 | 1.000 | R2 |
| 1% | sqlite-vec (vec0 metadata, exact) | 77.447 | 80.040 | 13 | 1.000 | 1.000 | R2 |
| 5% | Chroma 1.5 HNSW (where) | 204.011 | 212.317 | 5 | 1.000 | 1.000 | R2 |
| 5% | FAISS HNSW + IDSelector (efS=128) | 0.371 | 0.531 | 2,668 | 0.941 | 0.640 | R2 |
| 5% | FAISS HNSW + IDSelector (efS=64) | 0.216 | 0.309 | 4,201 | 0.854 | 0.320 | R2 |
| 5% | FAISS IndexFlatIP + IDSelector (1T) | 0.194 | 0.285 | 5,064 | 1.000 | 1.000 | R2 |
| 5% | LanceDB Flat (SQL prefilter) | 5.695 | 6.230 | 174 | 1.000 | 1.000 | R2 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | 3.691 | 3.845 | 271 | 0.993 | 0.940 | R2 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | 0.902 | 4.102 | 708 | 0.997 | 0.970 | R2 |
| 5% | Qdrant 1.20 exact=True (FP32) | 0.988 | 1.101 | 1,001 | 1.000 | 1.000 | R2 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 0.324 | 0.438 | 3,062 | 1.000 | 1.000 | R2 |
| 5% | Qdrant Edge exact (FP32) | 0.457 | 0.487 | 2,202 | 1.000 | 1.000 | R2 |
| 5% | System-X VerifiedStore (1T) | 0.167 | 0.183 | 5,958 | 1.000 | 1.000 | R8 |
| 5% | pgvector HNSW (efS=128, iterative) | 101.142 | 702.485 | 6 | 0.990 | 0.920 | R2 |
| 5% | pgvector exact (FP32) | 2.024 | 3.712 | 474 | 1.000 | 1.000 | R2 |
| 5% | sqlite-vec (vec0 metadata, exact) | 80.054 | 81.943 | 12 | 1.000 | 1.000 | R2 |
| 10% | Chroma 1.5 HNSW (where) | 214.328 | 221.934 | 5 | 1.000 | 1.000 | R2 |
| 10% | FAISS HNSW + IDSelector (efS=128) | 0.367 | 0.525 | 2,694 | 0.981 | 0.840 | R2 |
| 10% | FAISS HNSW + IDSelector (efS=64) | 0.214 | 0.278 | 4,710 | 0.925 | 0.530 | R2 |
| 10% | FAISS IndexFlatIP + IDSelector (1T) | 0.480 | 0.585 | 2,067 | 1.000 | 1.000 | R2 |
| 10% | LanceDB Flat (SQL prefilter) | 7.855 | 9.905 | 125 | 1.000 | 1.000 | R2 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | 14.790 | 17.902 | 70 | 0.993 | 0.930 | R2 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | 1.431 | 3.585 | 604 | 0.999 | 0.990 | R2 |
| 10% | Qdrant 1.20 exact=True (FP32) | 1.942 | 2.085 | 513 | 1.000 | 1.000 | R2 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 0.361 | 0.430 | 2,772 | 1.000 | 1.000 | R2 |
| 10% | Qdrant Edge exact (FP32) | 1.181 | 1.315 | 852 | 1.000 | 1.000 | R2 |
| 10% | System-X VerifiedStore (1T) | 0.256 | 0.272 | 3,896 | 0.999 | 0.990 | R8 |
| 10% | pgvector HNSW (efS=128, iterative) | 2.457 | 5.212 | 375 | 0.992 | 0.940 | R2 |
| 10% | pgvector exact (FP32) | 6.269 | 7.239 | 159 | 1.000 | 1.000 | R2 |
| 10% | sqlite-vec (vec0 metadata, exact) | 81.043 | 82.730 | 12 | 1.000 | 1.000 | R2 |
| 25% | Chroma 1.5 HNSW (where) | 250.872 | 261.371 | 4 | 0.999 | 0.990 | R2 |
| 25% | FAISS HNSW + IDSelector (efS=128) | 0.389 | 0.527 | 2,528 | 0.984 | 0.840 | R2 |
| 25% | FAISS HNSW + IDSelector (efS=64) | 0.228 | 0.302 | 4,321 | 0.954 | 0.680 | R2 |
| 25% | FAISS IndexFlatIP + IDSelector (1T) | 1.571 | 1.666 | 635 | 1.000 | 1.000 | R2 |
| 25% | LanceDB Flat (SQL prefilter) | 13.798 | 16.698 | 71 | 1.000 | 1.000 | R2 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | 14.366 | 15.469 | 70 | 0.996 | 0.960 | R2 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | 2.545 | 5.300 | 367 | 0.998 | 0.980 | R2 |
| 25% | Qdrant 1.20 exact=True (FP32) | 8.477 | 9.028 | 117 | 1.000 | 1.000 | R2 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 0.494 | 0.617 | 2,024 | 0.998 | 0.980 | R2 |
| 25% | Qdrant Edge exact (FP32) | 3.446 | 3.808 | 288 | 1.000 | 1.000 | R2 |
| 25% | System-X VerifiedStore (1T) | 0.542 | 0.680 | 1,812 | 0.998 | 0.980 | R8 |
| 25% | pgvector HNSW (efS=128, iterative) | 2.156 | 3.119 | 459 | 0.999 | 0.990 | R2 |
| 25% | pgvector exact (FP32) | 17.707 | 19.087 | 56 | 1.000 | 1.000 | R2 |
| 25% | sqlite-vec (vec0 metadata, exact) | 86.126 | 88.366 | 12 | 1.000 | 1.000 | R2 |
| 50% | Chroma 1.5 HNSW (where) | 309.721 | 320.576 | 3 | 0.998 | 0.980 | R2 |
| 50% | FAISS HNSW + IDSelector (efS=128) | 0.409 | 0.549 | 2,418 | 0.992 | 0.920 | R2 |
| 50% | FAISS HNSW + IDSelector (efS=64) | 0.239 | 0.354 | 4,129 | 0.981 | 0.870 | R2 |
| 50% | FAISS IndexFlatIP + IDSelector (1T) | 3.361 | 4.946 | 285 | 1.000 | 1.000 | R2 |
| 50% | LanceDB Flat (SQL prefilter) | 23.277 | 25.977 | 43 | 1.000 | 1.000 | R2 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | 11.580 | 12.487 | 86 | 0.996 | 0.960 | R2 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | 3.152 | 6.255 | 305 | 1.000 | 1.000 | R2 |
| 50% | Qdrant 1.20 exact=True (FP32) | 11.393 | 11.816 | 88 | 1.000 | 1.000 | R2 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 0.684 | 0.873 | 1,463 | 1.000 | 1.000 | R2 |
| 50% | Qdrant Edge exact (FP32) | 7.079 | 7.333 | 141 | 1.000 | 1.000 | R2 |
| 50% | System-X VerifiedStore (1T) | 1.630 | 1.730 | 611 | 0.998 | 0.980 | R8 |
| 50% | pgvector HNSW (efS=128, iterative) | 2.145 | 3.096 | 460 | 0.998 | 0.980 | R2 |
| 50% | pgvector exact (FP32) | 49.583 | 51.616 | 20 | 1.000 | 1.000 | R2 |
| 50% | sqlite-vec (vec0 metadata, exact) | 96.180 | 98.822 | 10 | 1.000 | 1.000 | R2 |
| 100% | Chroma 1.5 HNSW (where) | 1.070 | 1.363 | 926 | 0.996 | 0.960 | R2 |
| 100% | FAISS HNSW + IDSelector (efS=128) | 0.333 | 0.437 | 2,983 | 0.998 | 0.980 | R2 |
| 100% | FAISS HNSW + IDSelector (efS=64) | 0.197 | 0.267 | 5,036 | 0.988 | 0.920 | R2 |
| 100% | FAISS IndexFlatIP + IDSelector (1T) | 6.867 | 7.309 | 145 | 1.000 | 1.000 | R2 |
| 100% | LanceDB Flat (SQL prefilter) | 127.178 | 140.879 | 8 | 1.000 | 1.000 | R2 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | 5.770 | 6.510 | 173 | 0.998 | 0.980 | R2 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | 3.106 | 5.770 | 329 | 0.999 | 0.990 | R2 |
| 100% | Qdrant 1.20 exact=True (FP32) | 8.524 | 8.951 | 117 | 1.000 | 1.000 | R2 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 0.443 | 0.537 | 2,167 | 0.999 | 0.990 | R2 |
| 100% | Qdrant Edge exact (FP32) | 7.671 | 8.061 | 130 | 1.000 | 1.000 | R2 |
| 100% | System-X VerifiedStore (1T) | 2.497 | 2.757 | 396 | 1.000 | 1.000 | R8 |
| 100% | pgvector HNSW (efS=128, iterative) | 2.208 | 3.195 | 454 | 0.999 | 0.990 | R2 |
| 100% | pgvector exact (FP32) | 49.112 | 51.106 | 20 | 1.000 | 1.000 | R2 |
| 100% | sqlite-vec (vec0 metadata, exact) | 69.508 | 72.021 | 14 | 1.000 | 1.000 | R2 |

#### Cold-Start & RSS (mmap)

> **Mixed runs:** rows stitched across R2, R8.

| Corpus | Engine | Load ms | First Q ms | RSS Load MB | RSS Query MB | Cache | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | System-X_index_mmap | 19.37 | 5.22 | 174.8 | 307.7 | warm page cache | R8 |
| 100k_1536d | System-X_store_mmap | 26.91 | 5.23 | 188.8 | 308.4 | warm page cache | R8 |
| 100k_1536d | chromadb | 55.76 | 236.64 | 16.3 | 675.4 | warm page cache | R2 |
| 100k_1536d | faiss_mmap | 132.16 | 17.23 | 615.0 | 0.4 | warm page cache | R2 |
| 100k_1536d | faiss_ram | 129.86 | 13.15 | 615.0 | 0.4 | warm page cache | R2 |
| 100k_1536d | lancedb | 2.27 | 536.55 | 14.1 | 682.0 | warm page cache | R2 |
| 100k_384d | System-X_index_mmap | 6.75 | 1.62 | 45.2 | 77.5 | warm page cache | R8 |
| 100k_384d | System-X_store_mmap | 13.77 | 1.74 | 59.2 | 78.1 | warm page cache | R8 |
| 100k_384d | chromadb | 55.50 | 89.62 | 16.3 | 214.5 | warm page cache | R2 |
| 100k_384d | faiss_mmap | 33.18 | 3.20 | 154.2 | 0.4 | warm page cache | R2 |
| 100k_384d | faiss_ram | 33.35 | 4.19 | 154.2 | 0.4 | warm page cache | R2 |
| 100k_384d | lancedb | 1.68 | 107.93 | 14.1 | 261.1 | warm page cache | R2 |
| 1M_128d_sift | System-X_store_mmap | 89.22 | 6.79 | 294.4 | 266.2 | warm page cache | R8 |
| 1M_128d_sift | faiss_mmap | 114.33 | 11.93 | 512.6 | 0.5 | warm page cache | R2 |
| 1M_128d_sift | faiss_ram | 112.34 | 12.77 | 512.6 | 0.5 | warm page cache | R2 |
| 1M_128d_sift | lancedb | 1.69 | 329.24 | 14.1 | 757.2 | warm page cache | R2 |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- |
| System-X (batched) | 83.0 | 0.430 | 0.009 | 0.009 | 0.002 |
| System-X (every_op) | 84.4 | 0.549 | 1.057 | 1.036 | 0.993 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Chroma 1.5 delete | 7.84 | 9.48 | 127.4 |
| FAISS HNSW delete (full rebuild) | 3377.52 | 3377.52 | — |
| FAISS IndexIDMap2(FlatIP) delete | 3.32 | 3.76 | 297.3 |
| Qdrant 1.20 delete (gRPC) | 1.11 | 3.26 | 861.1 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.80 | 35.05 | 60.1 | 69 | 99.32% |

#### Dimension Scaling & MMR

| Dim | Padded | RAM MB | FP32 MB | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 32 | 2.6 | 1.2 | 0.090 | 0.100 | 11,065 |
| 31 | 32 | 2.6 | 6.2 | 0.088 | 0.095 | 11,316 |
| 32 | 32 | 2.6 | 6.4 | 0.087 | 0.097 | 11,408 |
| 33 | 64 | 4.4 | 6.6 | 0.102 | 0.113 | 9,684 |
| 384 | 384 | 22.4 | 76.8 | 0.354 | 0.667 | 2,700 |
| 385 | 416 | 24.2 | 77.0 | 0.424 | 0.664 | 2,295 |
| 1024 | 1024 | 58.4 | 204.8 | 1.634 | 1.825 | 610 |
| 1536 | 1536 | 87.2 | 307.2 | 2.532 | 2.828 | 392 |
| 3072 | 3072 | 173.6 | 614.4 | 5.536 | 6.508 | 179 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 2.144 | 2.315 | 463 |
| rust_search_mmr | 1.405 | 1.661 | 705 |

#### Sparse & Hybrid (RRF)

> **Mixed runs:** rows stitched across R2, R8.

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 9.56 | 1.205 | 1.509 | 0.849 | 0.3990 | R2 |
| fiqa | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 9.56 | 3.761 | 4.203 | 0.972 | 0.4050 | R2 |
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 1T | 4.71 | 0.631 | 0.885 | 0.866 | 0.4024 | R2 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 1T | 4.71 | 2.944 | 3.291 | 0.972 | 0.4055 | R2 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 1.93 | 1.122 | 1.444 | 0.978 | 0.4075 | R8 |
| fiqa | sparse | Qdrant 1.20 sparse (inverted index) | srv | 9.56 | 0.777 | 1.056 | 1.000 | 0.3478 | R2 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 1T | 4.71 | 0.396 | 0.641 | 1.000 | 0.3478 | R2 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 1.93 | 0.220 | 0.366 | 0.992 | 0.3478 | R8 |
| scifact | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 0.63 | 0.814 | 0.911 | 0.983 | 0.7212 | R2 |
| scifact | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 0.63 | 0.816 | 0.916 | 0.983 | 0.7218 | R2 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 1T | 0.53 | 0.164 | 0.202 | 0.987 | 0.7227 | R2 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 1T | 0.53 | 0.236 | 0.282 | 0.990 | 0.7234 | R2 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.19 | 0.209 | 0.269 | 0.997 | 0.7193 | R8 |
| scifact | sparse | Qdrant 1.20 sparse (inverted index) | srv | 0.63 | 0.430 | 3.676 | 1.000 | 0.7024 | R2 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 1T | 0.53 | 0.059 | 0.107 | 1.000 | 0.7024 | R2 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.19 | 0.038 | 0.064 | 1.000 | 0.7024 | R8 |

#### Concurrent Async Benchmark

> **Mixed runs:** rows stitched across R2, R8.

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat Max ms | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | System-X (async) (mmap, coal) | 0.14 | 0.29 | 6,900 | 0.990 | 1.29 | R8 |
| 1% | 1 | rig-core InMemory (BF) | 20.95 | 23.10 | 48 | 1.000 | 2077.09 | R2 |
| 1% | 1 | rig-lancedb Flat | 6.38 | 7.18 | 155 | 1.000 | 3.75 | R2 |
| 1% | 1 | rig-lancedb IVF_HNSW_SQ | 2.48 | 4.29 | 380 | 0.890 | 1.85 | R2 |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.13 | 0.19 | 7,439 | 1.000 | 1.21 | R2 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.14 | 0.39 | 6,483 | 1.000 | 1.91 | R2 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.46 | 0.61 | 15,203 | 0.990 | 1.60 | R8 |
| 1% | 8 | rig-core InMemory (BF) | 18.76 | 21.13 | 53 | 1.000 | 1895.87 | R2 |
| 1% | 8 | rig-lancedb Flat | 53.80 | 69.98 | 146 | 1.000 | 10.09 | R2 |
| 1% | 8 | rig-lancedb IVF_HNSW_SQ | 15.41 | 17.06 | 517 | 0.890 | 4.07 | R2 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.78 | 1.87 | 8,662 | 1.000 | 1.54 | R2 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.88 | 3.33 | 7,406 | 1.000 | 1.21 | R2 |
| none | 1 | System-X (async) (mmap, coal) | 2.51 | 2.69 | 398 | 1.000 | 1.66 | R8 |
| none | 1 | rig-core InMemory (BF) | 83.56 | 87.91 | 12 | 1.000 | 8403.45 | R2 |
| none | 1 | rig-lancedb Flat | 277.17 | 301.62 | 4 | 1.000 | 75.04 | R2 |
| none | 1 | rig-lancedb IVF_HNSW_SQ | 3.82 | 31.19 | 181 | 0.820 | 5.42 | R2 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.46 | 0.55 | 2,159 | 0.990 | 1.31 | R2 |
| none | 1 | rig-qdrant exact (FP32) | 7.82 | 8.21 | 128 | 1.000 | 3.54 | R2 |
| none | 8 | System-X (async) (mmap, coal) | 6.60 | 6.83 | 1,177 | 1.000 | 1.61 | R8 |
| none | 8 | rig-core InMemory (BF) | 83.58 | 86.36 | 12 | 1.000 | 6358.69 | R2 |
| none | 8 | rig-lancedb Flat | 2280.61 | 2545.82 | 4 | 1.000 | 188.12 | R2 |
| none | 8 | rig-lancedb IVF_HNSW_SQ | 14.91 | 16.98 | 535 | 0.820 | 2.45 | R2 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 3.64 | 5.17 | 2,190 | 0.990 | 2.44 | R2 |
| none | 8 | rig-qdrant exact (FP32) | 62.42 | 70.45 | 128 | 1.000 | 3.75 | R2 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 2.47 | 2.70 | 2.47 | 403.6 | 35.7 | 1.000 |
| arxiv768_100k | 8 | 6.59 | 7.07 | 0.82 | 1208.5 | 13.3 | 1.000 |
| arxiv768_1m | 1 | 24.29 | 26.40 | 24.29 | 41.1 | 36.2 | 1.000 |
| arxiv768_1m | 8 | 59.85 | 61.44 | 7.48 | 133.6 | 14.7 | 1.000 |

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.06 | 6.503 | 6.703 | 153 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 76.8 | 0.07 | 2.877 | 3.073 | 347 | 0.9890 | 0.890 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.07 | 3.000 | 3.176 | 332 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.07 | 3.002 | 3.129 | 333 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.38 | 2.456 | 2.636 | 406 | 1.0000 | 1.000 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 588.3 | 20.79 | 1.047 | 1.539 | 954 | 0.9970 | 0.970 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 588.3 | 20.79 | 0.246 | 0.370 | 4,065 | 0.8900 | 0.520 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 588.3 | 20.79 | 0.641 | 0.911 | 1,554 | 0.9840 | 0.880 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 185.6 | 6.90 | 0.432 | 0.592 | 2,295 | 0.8820 | 0.190 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 185.6 | 6.90 | 0.109 | 0.200 | 9,040 | 0.8280 | 0.140 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 185.6 | 6.90 | 0.248 | 0.368 | 3,924 | 0.8790 | 0.180 | No (ANN) | R5(!) |
| FAISS IndexFlatIP (FP32) | 4T | 307.2 | 0.06 | 7.117 | 7.757 | 139 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 4T | 76.8 | 0.07 | 2.962 | 3.098 | 340 | 0.9890 | 0.890 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 76.8 | 0.07 | 2.916 | 3.084 | 344 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 76.8 | 0.07 | 3.030 | 3.156 | 331 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 384.0 | 7.38 | 0.222 | 0.275 | 4,454 | 0.9980 | 0.980 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 384.0 | 7.38 | 0.224 | 0.301 | 4,485 | 0.9440 | 0.510 | No (ANN+INT8) | R5(!) |
| Qdrant Edge exact (FP32) | 4T | 384.0 | 7.38 | 7.608 | 7.864 | 131 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.38 | 1.308 | 1.501 | 755 | 1.0000 | 1.000 | Formal exact | R8 |
| System-X VerifiedStore (cosine, mmap) | 4T | 88.0 | 0.71 | 1.483 | 1.888 | 660 | 1.0000 | 1.000 | Formal exact | R8 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 384.0 | 9.64 | 0.472 | 0.593 | 2,105 | 0.9970 | 0.970 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 384.0 | 9.64 | 0.469 | 0.661 | 2,103 | 0.9650 | 0.660 | No (ANN+INT8) | R5(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 384.0 | 9.64 | 8.296 | 8.863 | 120 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| pgvector HNSW (m=32, efS=128) | srv | 822.0 | 34.72 | 21.686 | 22.819 | 46 | 1.0000 | 1.000 | No (ANN) | R5(!) |
| pgvector HNSW (m=32, efS=64) | srv | 822.0 | 34.72 | 21.555 | 22.477 | 46 | 1.0000 | 1.000 | No (ANN) | R5(!) |
| pgvector exact (seq scan) | srv | 307.2 | 1.45 | 21.337 | 23.810 | 46 | 1.0000 | 1.000 | Exact FP32 | R5(!) |

**arxiv_1m_768d**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.60 | 78.824 | 80.568 | 13 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.67 | 25.983 | 26.618 | 38 | 0.9820 | 0.825 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.67 | 26.000 | 26.632 | 38 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.67 | 26.031 | 26.837 | 38 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 5.05 | 24.662 | 26.342 | 40 | 0.9995 | 0.990 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4823.4 | 392.23 | 1.533 | 2.581 | 628 | 0.9900 | 0.935 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4823.4 | 392.23 | 0.374 | 0.706 | 2,658 | 0.8715 | 0.460 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4823.4 | 392.23 | 0.872 | 1.418 | 1,107 | 0.9700 | 0.825 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1602.2 | 168.63 | 0.745 | 1.238 | 1,309 | 0.8805 | 0.195 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1602.2 | 168.63 | 0.184 | 0.388 | 5,140 | 0.8185 | 0.140 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1602.2 | 168.63 | 0.463 | 0.746 | 2,132 | 0.8730 | 0.195 | No (ANN) | R5(!) |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 0.60 | 69.933 | 71.544 | 14 | 0.9995 | 0.995 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 4T | 768.0 | 0.67 | 31.992 | 32.994 | 32 | 0.9820 | 0.825 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 768.0 | 0.67 | 31.999 | 33.003 | 31 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 768.0 | 0.67 | 26.153 | 32.015 | 38 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 116.50 | 0.291 | 0.410 | 3,419 | 0.9910 | 0.940 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 3840.0 | 116.50 | 0.275 | 0.396 | 3,617 | 0.9455 | 0.515 | No (ANN+INT8) | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 5.05 | 17.515 | 19.509 | 57 | 0.9995 | 0.990 | Formal exact | R8 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 101.07 | 0.615 | 0.917 | 1,584 | 0.9930 | 0.950 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 101.07 | 0.639 | 0.939 | 1,523 | 0.9415 | 0.490 | No (ANN+INT8) | R5(!) |

**dbpedia_100k_1536d**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.12 | 12.938 | 13.580 | 77 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 153.6 | 0.13 | 5.973 | 6.228 | 168 | 0.9940 | 0.940 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.13 | 6.051 | 6.150 | 167 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.13 | 6.083 | 6.232 | 164 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.83 | 4.845 | 5.057 | 206 | 1.0000 | 1.000 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1125.1 | 50.87 | 2.062 | 2.888 | 491 | 0.9940 | 0.960 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1125.1 | 50.87 | 0.462 | 0.694 | 2,197 | 0.8950 | 0.540 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1125.1 | 50.87 | 1.252 | 1.654 | 830 | 0.9820 | 0.890 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 319.8 | 15.60 | 0.749 | 1.009 | 1,356 | 0.9280 | 0.410 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 319.8 | 15.60 | 0.166 | 0.268 | 6,037 | 0.8710 | 0.250 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 319.8 | 15.60 | 0.437 | 0.579 | 2,352 | 0.9170 | 0.370 | No (ANN) | R5(!) |
| FAISS IndexFlatIP (FP32) | 4T | 614.4 | 0.12 | 14.278 | 16.076 | 69 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 4T | 153.6 | 0.13 | 5.950 | 6.228 | 168 | 0.9940 | 0.940 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 153.6 | 0.13 | 6.038 | 6.149 | 166 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 153.6 | 0.13 | 6.047 | 7.996 | 166 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 768.0 | 15.51 | 0.424 | 0.533 | 2,394 | 0.9950 | 0.970 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 768.0 | 15.51 | 0.411 | 0.525 | 2,461 | 0.9830 | 0.850 | No (ANN+INT8) | R5(!) |
| Qdrant Edge exact (FP32) | 4T | 768.0 | 15.51 | 14.002 | 14.415 | 71 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.83 | 3.323 | 3.874 | 299 | 1.0000 | 1.000 | Formal exact | R8 |
| System-X VerifiedStore (cosine, mmap) | 4T | 174.4 | 1.67 | 3.549 | 4.688 | 274 | 1.0000 | 1.000 | Formal exact | R8 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 768.0 | 21.82 | 0.674 | 0.847 | 1,478 | 0.9930 | 0.950 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 768.0 | 21.82 | 0.688 | 0.963 | 1,459 | 0.9820 | 0.840 | No (ANN+INT8) | R5(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 768.0 | 21.82 | 14.868 | 15.525 | 67 | 1.0000 | 1.000 | Exact FP32 | R5(!) |

**dbpedia_500k_1536d**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.61 | 87.439 | 88.557 | 11 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.67 | 27.849 | 28.554 | 36 | 0.9960 | 0.960 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.67 | 27.997 | 28.845 | 36 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.67 | 27.445 | 28.362 | 36 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 5.19 | 24.095 | 26.389 | 41 | 0.9995 | 0.995 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4550.8 | 334.20 | 2.527 | 3.640 | 403 | 0.9860 | 0.905 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4550.8 | 334.20 | 0.528 | 0.906 | 1,858 | 0.8765 | 0.485 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4550.8 | 334.20 | 1.435 | 2.170 | 696 | 0.9720 | 0.845 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1329.6 | 117.74 | 1.044 | 1.479 | 974 | 0.9215 | 0.425 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1329.6 | 117.74 | 0.227 | 0.399 | 4,250 | 0.8420 | 0.280 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1329.6 | 117.74 | 0.590 | 0.892 | 1,684 | 0.9125 | 0.410 | No (ANN) | R5(!) |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 0.61 | 70.954 | 72.596 | 14 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 4T | 768.0 | 0.67 | 27.523 | 32.994 | 36 | 0.9960 | 0.960 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 768.0 | 0.67 | 27.494 | 33.998 | 36 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 768.0 | 0.67 | 27.503 | 28.363 | 36 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 102.82 | 0.452 | 0.595 | 2,241 | 0.9825 | 0.890 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 3840.0 | 102.82 | 0.442 | 0.606 | 2,303 | 0.9695 | 0.760 | No (ANN+INT8) | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 5.19 | 16.699 | 18.475 | 60 | 0.9995 | 0.995 | Formal exact | R8 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 85.43 | 1.231 | 1.484 | 836 | 0.9935 | 0.955 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 85.43 | 1.210 | 1.570 | 842 | 0.9805 | 0.830 | No (ANN+INT8) | R5(!) |

**scifact_384d**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.088 | 0.106 | 11,164 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 2.0 | 0.01 | 0.055 | 0.062 | 18,249 | 0.9927 | 0.927 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.01 | 0.069 | 0.077 | 12,869 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.01 | 0.077 | 0.085 | 12,938 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.01 | 0.054 | 0.073 | 18,395 | 0.9990 | 0.983 | Formal exact | R8 |
| System-X VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.03 | 0.060 | 0.073 | 16,417 | 0.9990 | 0.983 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.16 | 0.141 | 0.181 | 7,092 | 0.9973 | 0.973 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.16 | 0.033 | 0.050 | 29,796 | 0.9433 | 0.667 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.16 | 0.086 | 0.115 | 11,503 | 0.9923 | 0.933 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.08 | 0.079 | 0.103 | 12,560 | 0.9303 | 0.430 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.08 | 0.018 | 0.026 | 54,502 | 0.8917 | 0.307 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.08 | 0.047 | 0.061 | 21,105 | 0.9277 | 0.423 | No (ANN) | R5(!) |
| USearch exact f32 | 1T | 8.0 | 0.00 | 0.694 | 0.703 | 1,442 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 10.0 | 0.07 | 0.173 | 0.183 | 5,752 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 10.0 | 0.07 | 0.174 | 0.181 | 5,732 | 1.0000 | 1.000 | No (ANN+INT8) | R5(!) |
| Qdrant Edge exact (FP32) | 4T | 10.0 | 0.07 | 0.173 | 0.182 | 5,743 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 10.0 | 0.11 | 0.292 | 0.429 | 3,304 | 1.0000 | 1.000 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 10.0 | 0.11 | 0.325 | 0.402 | 3,096 | 1.0000 | 1.000 | No (ANN+INT8) | R5(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 10.0 | 0.11 | 0.292 | 0.399 | 3,364 | 1.0000 | 1.000 | Exact FP32 | R5(!) |
| pgvector HNSW (m=32, efS=128) | srv | 20.1 | 1.20 | 0.750 | 0.799 | 1,331 | 1.0000 | 1.000 | No (ANN) | R5(!) |
| pgvector HNSW (m=32, efS=64) | srv | 20.1 | 1.20 | 0.751 | 0.758 | 1,332 | 1.0000 | 1.000 | No (ANN) | R5(!) |
| pgvector exact (seq scan) | srv | 8.0 | 0.04 | 0.749 | 0.786 | 1,331 | 1.0000 | 1.000 | Exact FP32 | R5(!) |

**sift_1m_128d_l2**

> **Mixed runs:** rows stitched across R5(!), R8.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.10 | 13.503 | 13.819 | 74 | 0.9994 | 0.994 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 1T | 128.0 | 0.12 | 5.161 | 5.215 | 194 | 0.9848 | 0.854 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.12 | 5.213 | 5.249 | 192 | 0.9994 | 0.994 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.12 | 5.237 | 5.264 | 191 | 0.9994 | 0.994 | No (heuristic) | R5(!) |
| System-X VerifiedStore (l2, mmap) | 1T | 156.0 | 1.97 | 5.482 | 5.909 | 182 | 0.9992 | 0.998 | Formal exact | R8 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1065.4 | 91.14 | 0.511 | 0.670 | 2,019 | 0.9932 | 0.938 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1065.4 | 91.14 | 0.110 | 0.168 | 9,103 | 0.8136 | 0.286 | No (ANN) | R5(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1065.4 | 91.14 | 0.293 | 0.393 | 3,497 | 0.9692 | 0.786 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 796.9 | 43.65 | 0.272 | 0.348 | 3,782 | 0.9074 | 0.302 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 796.9 | 43.65 | 0.061 | 0.100 | 16,137 | 0.7774 | 0.116 | No (ANN) | R5(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 796.9 | 43.65 | 0.156 | 0.202 | 6,568 | 0.8956 | 0.272 | No (ANN) | R5(!) |
| FAISS IndexFlatL2 (FP32) | 4T | 512.0 | 0.10 | 20.166 | 22.888 | 49 | 0.9994 | 0.994 | Exact FP32 | R5(!) |
| FAISS SQ8 (raw INT8) | 4T | 128.0 | 0.12 | 5.165 | 5.225 | 193 | 0.9848 | 0.854 | No | R5(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 128.0 | 0.12 | 5.221 | 5.289 | 191 | 0.9994 | 0.994 | No (heuristic) | R5(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 128.0 | 0.12 | 5.239 | 5.303 | 190 | 0.9994 | 0.994 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 640.0 | 45.74 | 0.163 | 0.196 | 6,079 | 0.9918 | 0.920 | No (heuristic) | R5(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 640.0 | 45.74 | 0.159 | 0.190 | 6,355 | 0.9700 | 0.716 | No (ANN+INT8) | R5(!) |
| System-X VerifiedStore (l2, mmap) | 4T | 156.0 | 1.97 | 3.596 | 4.216 | 277 | 0.9992 | 0.998 | Formal exact | R8 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 640.0 | 78.12 | 0.378 | 0.446 | 2,637 | 0.9916 | 0.924 | No (heuristic) | R5(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 640.0 | 78.12 | 0.377 | 0.504 | 2,621 | 0.9648 | 0.664 | No (ANN+INT8) | R5(!) |
| pgvector HNSW (m=32, efS=128) | srv | 1621.4 | 235.90 | 2.437 | 3.231 | 420 | 0.9970 | 0.972 | No (ANN) | R5(!) |
| pgvector HNSW (m=32, efS=64) | srv | 1621.4 | 235.90 | 1.478 | 2.020 | 693 | 0.9878 | 0.908 | No (ANN) | R5(!) |

#### Early-Termination Head-to-Head

**arxiv_100k_768d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 526.0 | 0.31 | 0.302 | 0.581 | 3,161 | 0.9750 | 0.830 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 526.0 | 0.31 | 1.161 | 2.901 | 800 | 0.9960 | 0.960 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 71.4 | 1.08 | 0.093 | 0.139 | 10,339 | 0.9550 | 0.720 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 71.4 | 1.08 | 0.233 | 0.406 | 4,144 | 0.9750 | 0.820 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 134.2 | 0.31 | 0.150 | 0.267 | 6,537 | 0.9570 | 0.650 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 134.2 | 0.31 | 0.437 | 1.032 | 2,082 | 0.9780 | 0.780 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 154.0 | 0.31 | 0.121 | 0.201 | 8,037 | 0.9140 | 0.490 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 154.0 | 0.31 | 0.156 | 0.277 | 6,145 | 0.9580 | 0.660 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.39 | 2.494 | 3.310 | 394 | 1.0000 | 1.000 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.39 | 1.393 | 1.952 | 681 | 1.0000 | 1.000 | Formal exact |

**arxiv_1m_768d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4248.9 | 4.83 | 0.573 | 0.958 | 1,707 | 0.9480 | 0.715 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 4248.9 | 4.83 | 8.663 | 16.901 | 110 | 0.9935 | 0.940 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 557.5 | 11.76 | 0.287 | 0.363 | 3,476 | 0.9295 | 0.550 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/4000, exh) | 1T | 557.5 | 11.76 | 3.924 | 4.704 | 252 | 0.9595 | 0.710 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1082.4 | 4.82 | 0.354 | 0.511 | 2,794 | 0.9330 | 0.575 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 1082.4 | 4.82 | 4.925 | 8.658 | 194 | 0.9730 | 0.745 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1132.3 | 4.76 | 0.215 | 0.343 | 4,656 | 0.9040 | 0.485 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1132.3 | 4.76 | 0.295 | 0.498 | 3,316 | 0.9330 | 0.575 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 6.06 | 24.788 | 27.325 | 40 | 0.9995 | 0.995 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 6.06 | 17.170 | 19.029 | 58 | 0.9995 | 0.995 | Formal exact |

**dbpedia_100k_1536d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 1073.8 | 0.58 | 0.446 | 0.809 | 2,198 | 0.9690 | 0.770 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 1073.8 | 0.58 | 1.986 | 4.122 | 482 | 0.9970 | 0.970 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 147.2 | 2.53 | 0.246 | 0.313 | 4,035 | 0.9500 | 0.630 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 147.2 | 2.53 | 0.446 | 0.727 | 2,098 | 0.9810 | 0.810 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 272.7 | 0.56 | 0.230 | 0.388 | 4,186 | 0.9620 | 0.700 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 272.7 | 0.56 | 0.787 | 1.604 | 1,211 | 0.9880 | 0.880 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 312.2 | 0.57 | 0.174 | 0.287 | 5,536 | 0.9230 | 0.540 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 312.2 | 0.57 | 0.232 | 0.400 | 4,155 | 0.9590 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.84 | 4.732 | 5.435 | 209 | 1.0000 | 1.000 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.84 | 2.951 | 3.377 | 335 | 1.0000 | 1.000 | Formal exact |

**dbpedia_500k_1536d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4989.3 | 4.02 | 0.636 | 1.146 | 1,507 | 0.9390 | 0.650 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/2829, exh) | 1T | 4989.3 | 4.02 | 7.724 | 13.353 | 127 | 0.9980 | 0.980 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 658.2 | 11.58 | 0.501 | 0.673 | 1,961 | 0.9155 | 0.485 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/2829, exh) | 1T | 658.2 | 11.58 | 2.791 | 4.365 | 341 | 0.9780 | 0.800 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1266.4 | 3.90 | 0.432 | 0.634 | 2,272 | 0.9350 | 0.615 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/2829, exh) | 1T | 1266.4 | 3.90 | 4.404 | 6.698 | 227 | 0.9910 | 0.910 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1350.2 | 3.80 | 0.255 | 0.413 | 3,847 | 0.8875 | 0.465 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1350.2 | 3.80 | 0.361 | 0.559 | 2,710 | 0.9330 | 0.620 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 5.52 | 23.638 | 26.464 | 42 | 0.9995 | 0.995 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 5.52 | 16.733 | 18.674 | 59 | 0.9995 | 0.995 | Formal exact |

**scifact_384d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 57.1 | 0.02 | 0.058 | 0.079 | 17,348 | 0.9910 | 0.930 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/144, exh) | 1T | 57.1 | 0.02 | 0.096 | 0.162 | 10,244 | 0.9983 | 0.983 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 8.1 | 0.40 | 0.028 | 0.037 | 35,118 | 0.9477 | 0.543 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/144, exh) | 1T | 8.1 | 0.40 | 0.038 | 0.049 | 25,640 | 0.9527 | 0.570 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 14.6 | 0.01 | 0.036 | 0.047 | 27,697 | 0.9760 | 0.780 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/144, exh) | 1T | 14.6 | 0.01 | 0.056 | 0.085 | 17,428 | 0.9830 | 0.830 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 19.4 | 0.01 | 0.025 | 0.035 | 39,606 | 0.9367 | 0.600 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 19.4 | 0.01 | 0.037 | 0.050 | 26,935 | 0.9517 | 0.657 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.02 | 0.053 | 0.062 | 17,943 | 0.9990 | 0.990 | Formal exact |

**sift_1m_128d_l2**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 694.3 | 1.26 | 0.233 | 0.298 | 4,322 | 0.9578 | 0.716 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 694.3 | 1.26 | 5.301 | 6.950 | 185 | 0.9984 | 0.986 | Prob (ADSampling) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 185.9 | 1.25 | 0.136 | 0.174 | 7,380 | 0.9358 | 0.518 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 185.9 | 1.25 | 2.278 | 3.525 | 427 | 0.9688 | 0.696 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 194.3 | 1.26 | 0.082 | 0.109 | 12,091 | 0.8790 | 0.354 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 194.3 | 1.26 | 0.125 | 0.159 | 8,080 | 0.9358 | 0.518 | No (IVF2-SQ8) |
| System-X VerifiedStore (ord, mmap) | 1T | 156.0 | 1.89 | 5.332 | 6.020 | 186 | 0.9992 | 0.992 | Formal exact |
| System-X VerifiedStore (ord, mmap) | 4T | 156.0 | 1.89 | 3.267 | 3.933 | 303 | 0.9992 | 0.992 | Formal exact |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

> **Mixed runs:** rows stitched across R2, R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.251 | 0.260 | 0.253 | 3,960 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 8 | 0.533 | 0.583 | 0.067 | 14,958 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 256 | 16.079 | 16.221 | 0.063 | 15,904 | 1.000 | R2 |
| FAISS HNSW efS128 | 1 | 0.353 | 0.483 | 0.356 | 2,810 | 0.080 | R2 |
| FAISS HNSW efS128 | 8 | 1.252 | 1.429 | 0.157 | 6,366 | 0.080 | R2 |
| FAISS HNSW efS128 | 256 | 37.153 | 37.692 | 0.146 | 6,866 | 0.080 | R2 |
| PDX IVF F32 all probes | 1 | 0.189 | 0.283 | 0.195 | 5,140 | 0.990 | R2 |
| PDX IVF F32 all probes | 8 | 1.561 | 1.688 | 0.194 | 5,142 | 0.990 | R2 |
| PDX IVF F32 all probes | 256 | 49.853 | 50.027 | 0.195 | 5,138 | 0.990 | R2 |
| PDX IVF SQ8 all probes | 1 | 0.148 | 0.189 | 0.150 | 6,667 | 0.850 | R2 |
| PDX IVF SQ8 all probes | 8 | 1.197 | 1.260 | 0.148 | 6,739 | 0.850 | R2 |
| PDX IVF SQ8 all probes | 256 | 37.909 | 38.358 | 0.148 | 6,735 | 0.850 | R2 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.056 | 0.063 | 0.057 | 17,662 | 1.000 | R2 |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.353 | 0.391 | 0.044 | 22,588 | 1.000 | R2 |
| Qdrant Edge HNSW+INT8 3x | 256 | 10.558 | 10.733 | 0.041 | 24,241 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 1 | 0.085 | 0.093 | 0.086 | 11,629 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 8 | 0.533 | 0.584 | 0.067 | 14,941 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 256 | 16.520 | 16.609 | 0.065 | 15,497 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.317 | 0.453 | 0.324 | 3,085 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 2.299 | 2.621 | 0.290 | 3,454 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 67.578 | 110.469 | 0.306 | 3,264 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 1 | 0.378 | 3.267 | 0.542 | 1,844 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 8 | 2.449 | 2.748 | 0.308 | 3,245 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 256 | 70.447 | 118.217 | 0.322 | 3,109 | 1.000 | R2 |
| System-X VerifiedStore (mmap) | 1 | 0.115 | 0.126 | 0.115 | 8,685 | 0.990 | R8 |
| System-X VerifiedStore (mmap) | 8 | 0.324 | 0.394 | 0.041 | 24,412 | 0.990 | R8 |
| System-X VerifiedStore (mmap) | 256 | 6.535 | 6.662 | 0.026 | 39,076 | 0.990 | R8 |

**arxiv768_100k — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R2, R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.193 | 0.200 | 0.194 | 5,167 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 8 | 0.385 | 0.465 | 0.049 | 20,557 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 256 | 12.169 | 12.237 | 0.048 | 21,017 | 1.000 | R2 |
| FAISS HNSW efS128 | 1 | 0.353 | 0.492 | 0.356 | 2,809 | 0.110 | R2 |
| FAISS HNSW efS128 | 8 | 1.251 | 1.412 | 0.156 | 6,397 | 0.110 | R2 |
| FAISS HNSW efS128 | 256 | 37.624 | 37.818 | 0.147 | 6,819 | 0.110 | R2 |
| PDX IVF F32 all probes | 1 | 0.176 | 0.261 | 0.180 | 5,550 | 1.000 | R2 |
| PDX IVF F32 all probes | 8 | 1.443 | 1.558 | 0.180 | 5,560 | 1.000 | R2 |
| PDX IVF F32 all probes | 256 | 45.964 | 46.065 | 0.179 | 5,573 | 1.000 | R2 |
| PDX IVF SQ8 all probes | 1 | 0.142 | 0.180 | 0.143 | 6,989 | 0.920 | R2 |
| PDX IVF SQ8 all probes | 8 | 1.128 | 1.206 | 0.142 | 7,050 | 0.920 | R2 |
| PDX IVF SQ8 all probes | 256 | 36.340 | 36.419 | 0.142 | 7,043 | 0.920 | R2 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.050 | 0.056 | 0.051 | 19,782 | 1.000 | R2 |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.308 | 0.317 | 0.039 | 25,918 | 1.000 | R2 |
| Qdrant Edge HNSW+INT8 3x | 256 | 8.985 | 9.148 | 0.035 | 28,367 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 1 | 0.076 | 0.084 | 0.077 | 13,057 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 8 | 0.486 | 0.520 | 0.061 | 16,439 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 256 | 15.069 | 15.269 | 0.059 | 16,938 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.300 | 0.379 | 0.305 | 3,282 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 2.242 | 2.501 | 0.282 | 3,545 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 68.518 | 117.373 | 0.314 | 3,180 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 1 | 0.316 | 0.521 | 0.328 | 3,050 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 8 | 2.385 | 2.651 | 0.301 | 3,317 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 256 | 69.234 | 115.032 | 0.314 | 3,182 | 1.000 | R2 |
| System-X VerifiedStore (mmap) | 1 | 0.045 | 0.054 | 0.046 | 21,804 | 1.000 | R8 |
| System-X VerifiedStore (mmap) | 8 | 0.203 | 0.233 | 0.026 | 38,856 | 1.000 | R8 |
| System-X VerifiedStore (mmap) | 256 | 6.017 | 6.030 | 0.023 | 42,615 | 1.000 | R8 |

**arxiv768_100k — filter: `none`**

> **Mixed runs:** rows stitched across R2, R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 7.061 | 8.000 | 7.112 | 141 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 8 | 10.340 | 12.003 | 1.302 | 768 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 256 | 186.913 | 187.126 | 0.730 | 1,370 | 1.000 | R2 |
| FAISS HNSW efS128 | 1 | 0.339 | 0.464 | 0.341 | 2,929 | 0.980 | R2 |
| FAISS HNSW efS128 | 8 | 1.197 | 1.344 | 0.150 | 6,672 | 0.980 | R2 |
| FAISS HNSW efS128 | 256 | 35.800 | 36.116 | 0.140 | 7,153 | 0.980 | R2 |
| PDX IVF F32 all probes | 1 | 1.120 | 3.015 | 1.221 | 819 | 0.960 | R2 |
| PDX IVF F32 all probes | 8 | 9.543 | 13.478 | 1.210 | 826 | 0.960 | R2 |
| PDX IVF F32 all probes | 256 | 315.747 | 324.420 | 1.235 | 810 | 0.960 | R2 |
| PDX IVF SQ8 all probes | 1 | 0.462 | 1.182 | 0.504 | 1,983 | 0.780 | R2 |
| PDX IVF SQ8 all probes | 8 | 3.926 | 5.724 | 0.502 | 1,993 | 0.780 | R2 |
| PDX IVF SQ8 all probes | 256 | 129.126 | 134.310 | 0.505 | 1,980 | 0.780 | R2 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.449 | 0.514 | 0.446 | 2,245 | 1.000 | R2 |
| Qdrant Edge HNSW+INT8 3x | 8 | 3.550 | 3.756 | 0.442 | 2,263 | 1.000 | R2 |
| Qdrant Edge HNSW+INT8 3x | 256 | 109.839 | 110.974 | 0.430 | 2,326 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 1 | 7.729 | 8.060 | 7.689 | 130 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 8 | 36.156 | 36.371 | 4.520 | 221 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 256 | 1060.463 | 1062.304 | 4.144 | 241 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.749 | 0.915 | 0.751 | 1,331 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 5.830 | 6.205 | 0.729 | 1,372 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 96.890 | 139.110 | 0.419 | 2,389 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 1 | 8.336 | 13.678 | 8.718 | 115 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 8 | 36.936 | 37.565 | 4.619 | 216 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 256 | 330.685 | 373.496 | 1.330 | 752 | 1.000 | R2 |
| System-X VerifiedStore (mmap) | 1 | 1.354 | 1.688 | 1.370 | 730 | 1.000 | R8 |
| System-X VerifiedStore (mmap) | 8 | 2.353 | 2.873 | 0.301 | 3,318 | 1.000 | R8 |
| System-X VerifiedStore (mmap) | 256 | 51.108 | 51.610 | 0.200 | 4,998 | 1.000 | R8 |
| USearch HNSW f32 efS128 | 1 | 0.881 | 1.315 | 0.895 | 1,117 | 0.970 | R2 |
| USearch HNSW f32 efS128 | 8 | 2.219 | 2.734 | 0.280 | 3,570 | 0.970 | R2 |
| USearch HNSW f32 efS128 | 256 | 60.243 | 61.189 | 0.235 | 4,248 | 0.970 | R2 |

**arxiv768_1m — filter: `1%`**

> **Mixed runs:** rows stitched across R2, R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 3.119 | 3.569 | 3.138 | 319 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 8 | 7.775 | 8.163 | 0.965 | 1,037 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 256 | 248.486 | 254.575 | 0.974 | 1,027 | 1.000 | R2 |
| FAISS HNSW efS128 | 1 | 0.494 | 0.707 | 0.497 | 2,012 | 0.046 | R2 |
| FAISS HNSW efS128 | 8 | 1.897 | 2.203 | 0.235 | 4,260 | 0.046 | R2 |
| FAISS HNSW efS128 | 256 | 55.099 | 55.272 | 0.214 | 4,665 | 0.046 | R2 |
| PDX IVF F32 all probes | 1 | 2.029 | 3.241 | 2.097 | 477 | 0.967 | R2 |
| PDX IVF F32 all probes | 8 | 15.821 | 19.632 | 1.991 | 502 | 0.967 | R2 |
| PDX IVF F32 all probes | 256 | 535.854 | 546.865 | 2.094 | 478 | 0.967 | R2 |
| PDX IVF SQ8 all probes | 1 | 1.406 | 2.228 | 1.457 | 686 | 0.822 | R2 |
| PDX IVF SQ8 all probes | 8 | 11.822 | 15.689 | 1.498 | 668 | 0.822 | R2 |
| PDX IVF SQ8 all probes | 256 | 384.153 | 424.746 | 1.535 | 651 | 0.822 | R2 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.517 | 0.659 | 0.517 | 1,933 | 0.995 | R2 |
| Qdrant Edge HNSW+INT8 3x | 8 | 3.816 | 4.885 | 0.486 | 2,057 | 0.995 | R2 |
| Qdrant Edge HNSW+INT8 3x | 256 | 123.707 | 132.737 | 0.487 | 2,052 | 0.995 | R2 |
| Qdrant Edge exact (FP32) | 1 | 1.037 | 1.203 | 1.049 | 953 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 8 | 4.743 | 5.203 | 0.596 | 1,679 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 256 | 126.928 | 127.029 | 0.496 | 2,017 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.916 | 1.101 | 0.920 | 1,087 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 4.281 | 4.914 | 0.540 | 1,852 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 118.689 | 182.747 | 0.525 | 1,906 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 1 | 2.797 | 6.052 | 2.954 | 339 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 8 | 4.364 | 5.216 | 0.548 | 1,825 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 256 | 112.959 | 179.239 | 0.505 | 1,979 | 1.000 | R2 |
| System-X VerifiedStore (mmap) | 1 | 1.030 | 1.801 | 1.067 | 937 | 0.987 | R8 |
| System-X VerifiedStore (mmap) | 8 | 1.608 | 2.496 | 0.210 | 4,757 | 0.987 | R8 |
| System-X VerifiedStore (mmap) | 256 | 15.756 | 16.180 | 0.062 | 16,146 | 0.987 | R8 |

**arxiv768_1m — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R2, R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 2.037 | 2.114 | 2.037 | 491 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 8 | 4.233 | 4.528 | 0.532 | 1,881 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 256 | 133.935 | 135.310 | 0.524 | 1,909 | 1.000 | R2 |
| FAISS HNSW efS128 | 1 | 0.481 | 0.695 | 0.486 | 2,057 | 0.039 | R2 |
| FAISS HNSW efS128 | 8 | 1.889 | 2.265 | 0.236 | 4,244 | 0.039 | R2 |
| FAISS HNSW efS128 | 256 | 55.418 | 58.409 | 0.219 | 4,565 | 0.039 | R2 |
| PDX IVF F32 all probes | 1 | 1.883 | 3.155 | 1.940 | 516 | 0.968 | R2 |
| PDX IVF F32 all probes | 8 | 15.913 | 19.137 | 1.999 | 500 | 0.968 | R2 |
| PDX IVF F32 all probes | 256 | 512.541 | 550.849 | 2.018 | 495 | 0.968 | R2 |
| PDX IVF SQ8 all probes | 1 | 1.261 | 2.005 | 1.303 | 768 | 0.813 | R2 |
| PDX IVF SQ8 all probes | 8 | 10.279 | 12.898 | 1.289 | 776 | 0.813 | R2 |
| PDX IVF SQ8 all probes | 256 | 335.781 | 346.746 | 1.310 | 763 | 0.813 | R2 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.437 | 0.571 | 0.441 | 2,270 | 0.998 | R2 |
| Qdrant Edge HNSW+INT8 3x | 8 | 3.780 | 4.443 | 0.476 | 2,100 | 0.998 | R2 |
| Qdrant Edge HNSW+INT8 3x | 256 | 120.356 | 125.623 | 0.472 | 2,119 | 0.998 | R2 |
| Qdrant Edge exact (FP32) | 1 | 0.678 | 0.743 | 0.679 | 1,473 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 8 | 3.790 | 4.015 | 0.475 | 2,106 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 256 | 111.390 | 111.828 | 0.436 | 2,296 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.622 | 0.952 | 0.636 | 1,573 | 0.998 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 3.692 | 4.199 | 0.464 | 2,153 | 0.998 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 111.747 | 176.389 | 0.501 | 1,997 | 0.998 | R2 |
| Qdrant exact (FP32, gRPC) | 1 | 1.188 | 2.864 | 1.260 | 793 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 8 | 5.751 | 6.518 | 0.725 | 1,379 | 1.000 | R2 |
| Qdrant exact (FP32, gRPC) | 256 | 164.256 | 215.925 | 0.693 | 1,444 | 1.000 | R2 |
| System-X VerifiedStore (mmap) | 1 | 0.112 | 0.153 | 0.114 | 8,784 | 0.992 | R8 |
| System-X VerifiedStore (mmap) | 8 | 0.458 | 0.612 | 0.060 | 16,594 | 0.992 | R8 |
| System-X VerifiedStore (mmap) | 256 | 13.109 | 13.820 | 0.052 | 19,285 | 0.992 | R8 |

**arxiv768_1m — filter: `none`**

> **Mixed runs:** rows stitched across R2, R8.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 72.489 | 77.035 | 72.646 | 14 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 8 | 101.053 | 107.390 | 12.689 | 79 | 1.000 | R2 |
| FAISS Flat (exact FP32) | 256 | 1862.755 | 2043.435 | 7.457 | 134 | 1.000 | R2 |
| FAISS HNSW efS128 | 1 | 0.477 | 0.685 | 0.481 | 2,080 | 0.926 | R2 |
| FAISS HNSW efS128 | 8 | 1.837 | 2.184 | 0.228 | 4,382 | 0.926 | R2 |
| FAISS HNSW efS128 | 256 | 54.513 | 55.721 | 0.214 | 4,682 | 0.926 | R2 |
| PDX IVF F32 all probes | 1 | 8.942 | 18.464 | 9.321 | 107 | 0.970 | R2 |
| PDX IVF F32 all probes | 8 | 71.845 | 92.327 | 9.119 | 110 | 0.970 | R2 |
| PDX IVF F32 all probes | 256 | 2322.482 | 2370.234 | 9.077 | 110 | 0.970 | R2 |
| PDX IVF SQ8 all probes | 1 | 5.087 | 9.060 | 5.212 | 192 | 0.792 | R2 |
| PDX IVF SQ8 all probes | 8 | 41.571 | 51.201 | 5.217 | 192 | 0.792 | R2 |
| PDX IVF SQ8 all probes | 256 | 1339.428 | 1347.298 | 5.214 | 192 | 0.792 | R2 |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.589 | 0.650 | 0.583 | 1,715 | 0.959 | R2 |
| Qdrant Edge HNSW+INT8 3x | 8 | 4.566 | 5.190 | 0.581 | 1,720 | 0.959 | R2 |
| Qdrant Edge HNSW+INT8 3x | 256 | 142.250 | 145.773 | 0.557 | 1,795 | 0.959 | R2 |
| Qdrant Edge exact (FP32) | 1 | 72.587 | 74.377 | 72.673 | 14 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 8 | 360.973 | 366.590 | 45.149 | 22 | 1.000 | R2 |
| Qdrant Edge exact (FP32) | 256 | 10561.285 | 10565.606 | 41.256 | 24 | 1.000 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.578 | 1.936 | 1.559 | 641 | 0.993 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 9.797 | 11.414 | 1.233 | 811 | 0.993 | R2 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 270.948 | 329.731 | 1.114 | 898 | 0.993 | R2 |
| Qdrant exact (FP32, gRPC) | 1 | 67.597 | 71.059 | 67.638 | 15 | 0.999 | R2 |
| Qdrant exact (FP32, gRPC) | 8 | 121.617 | 135.047 | 15.271 | 65 | 0.999 | R2 |
| Qdrant exact (FP32, gRPC) | 256 | 3420.899 | 3489.627 | 13.420 | 75 | 0.999 | R2 |
| System-X VerifiedStore (mmap) | 1 | 17.178 | 19.296 | 17.338 | 58 | 0.989 | R8 |
| System-X VerifiedStore (mmap) | 8 | 21.680 | 23.239 | 2.727 | 367 | 0.989 | R8 |
| System-X VerifiedStore (mmap) | 256 | 377.762 | 379.490 | 1.475 | 678 | 0.989 | R8 |
| USearch HNSW f32 efS128 | 1 | 1.377 | 2.136 | 1.398 | 715 | 0.934 | R2 |
| USearch HNSW f32 efS128 | 8 | 3.575 | 4.530 | 0.448 | 2,230 | 0.934 | R2 |
| USearch HNSW f32 efS128 | 256 | 97.751 | 100.209 | 0.383 | 2,614 | 0.934 | R2 |

#### Filtered Search (Selectivity Sweep)

> **Mixed runs:** rows stitched across R5(!), R8.

| Selectivity | Engine | Threads | ms/q | QPS | Recall | ExSet | Exact Reads | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.373 | 2,684 | 0.743 | 0.100 | 0.0 | R5(!) |
| 1% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.218 | 4,578 | 0.555 | 0.010 | 0.0 | R5(!) |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.317 | 3,157 | 1.000 | 1.000 | 987.0 | R5(!) |
| 1% | FAISS IndexFlatIP + IDSelector | 4T | 0.312 | 3,201 | 1.000 | 1.000 | 987.0 | R5(!) |
| 1% | LanceDB Flat (prefilter=True) | auto | 3.935 | 254 | 1.000 | 1.000 | 987.0 | R5(!) |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 2.009 | 498 | 0.003 | 0.000 | 0.0 | R5(!) |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 1.954 | 512 | 0.956 | 0.730 | 0.0 | R5(!) |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.302 | 3,308 | 1.000 | 1.000 | 0.0 | R5(!) |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.349 | 2,866 | 1.000 | 1.000 | 987.0 | R5(!) |
| 1% | System-X filtered (ord) | 1T | 0.124 | 8,068 | 1.000 | 1.000 | 36.8 | R8 |
| 1% | System-X filtered (ord) | 4T | 0.113 | 8,864 | 1.000 | 1.000 | 36.8 | R8 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.370 | 2,700 | 0.933 | 0.600 | 0.0 | R5(!) |
| 5% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.216 | 4,630 | 0.844 | 0.280 | 0.0 | R5(!) |
| 5% | FAISS IndexFlatIP + IDSelector | 1T | 0.674 | 1,483 | 1.000 | 1.000 | 5110.0 | R5(!) |
| 5% | FAISS IndexFlatIP + IDSelector | 4T | 0.661 | 1,512 | 1.000 | 1.000 | 5110.0 | R5(!) |
| 5% | LanceDB Flat (prefilter=True) | auto | 16.831 | 59 | 1.000 | 1.000 | 5110.0 | R5(!) |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 2.071 | 483 | 0.050 | 0.000 | 0.0 | R5(!) |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 1.952 | 512 | 0.945 | 0.600 | 0.0 | R5(!) |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.515 | 1,943 | 0.997 | 0.970 | 0.0 | R5(!) |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.884 | 1,131 | 1.000 | 1.000 | 5110.0 | R5(!) |
| 5% | System-X filtered (ord) | 1T | 1.150 | 870 | 1.000 | 1.000 | 41.7 | R8 |
| 5% | System-X filtered (ord) | 4T | 1.113 | 899 | 1.000 | 1.000 | 41.7 | R8 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.384 | 2,601 | 0.971 | 0.770 | 0.0 | R5(!) |
| 10% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.225 | 4,441 | 0.915 | 0.500 | 0.0 | R5(!) |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 1.644 | 608 | 1.000 | 1.000 | 10127.0 | R5(!) |
| 10% | FAISS IndexFlatIP + IDSelector | 4T | 1.647 | 607 | 1.000 | 1.000 | 10127.0 | R5(!) |
| 10% | LanceDB Flat (prefilter=True) | auto | 28.189 | 35 | 1.000 | 1.000 | 10127.0 | R5(!) |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 2.107 | 475 | 0.101 | 0.000 | 0.0 | R5(!) |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 1.995 | 501 | 0.921 | 0.490 | 0.0 | R5(!) |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.527 | 1,896 | 0.999 | 0.990 | 0.0 | R5(!) |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 2.152 | 465 | 1.000 | 1.000 | 10127.0 | R5(!) |
| 10% | System-X filtered (ord) | 1T | 2.218 | 451 | 1.000 | 1.000 | 40.3 | R8 |
| 10% | System-X filtered (ord) | 4T | 0.753 | 1,328 | 1.000 | 1.000 | 40.3 | R8 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.392 | 2,554 | 0.992 | 0.940 | 0.0 | R5(!) |
| 25% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.230 | 4,350 | 0.970 | 0.790 | 0.0 | R5(!) |
| 25% | FAISS IndexFlatIP + IDSelector | 1T | 3.273 | 306 | 1.000 | 1.000 | 25109.0 | R5(!) |
| 25% | FAISS IndexFlatIP + IDSelector | 4T | 3.271 | 306 | 1.000 | 1.000 | 25109.0 | R5(!) |
| 25% | LanceDB Flat (prefilter=True) | auto | 48.315 | 21 | 1.000 | 1.000 | 25109.0 | R5(!) |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 2.127 | 470 | 0.254 | 0.000 | 0.0 | R5(!) |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 2.223 | 450 | 0.893 | 0.380 | 0.0 | R5(!) |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.627 | 1,594 | 0.999 | 0.990 | 0.0 | R5(!) |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 5.172 | 193 | 1.000 | 1.000 | 25109.0 | R5(!) |
| 25% | System-X filtered (ord) | 1T | 3.074 | 325 | 0.997 | 0.970 | 38.5 | R8 |
| 25% | System-X filtered (ord) | 4T | 1.299 | 770 | 0.997 | 0.970 | 38.5 | R8 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.421 | 2,375 | 0.994 | 0.940 | 0.0 | R5(!) |
| 50% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.246 | 4,069 | 0.985 | 0.890 | 0.0 | R5(!) |
| 50% | FAISS IndexFlatIP + IDSelector | 1T | 5.826 | 172 | 1.000 | 1.000 | 50059.0 | R5(!) |
| 50% | FAISS IndexFlatIP + IDSelector | 4T | 5.784 | 173 | 1.000 | 1.000 | 50059.0 | R5(!) |
| 50% | LanceDB Flat (prefilter=True) | auto | 55.219 | 18 | 1.000 | 1.000 | 50059.0 | R5(!) |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 2.148 | 466 | 0.516 | 0.000 | 0.0 | R5(!) |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 2.671 | 374 | 0.881 | 0.320 | 0.0 | R5(!) |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.694 | 1,442 | 0.996 | 0.960 | 0.0 | R5(!) |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 10.021 | 100 | 1.000 | 1.000 | 50059.0 | R5(!) |
| 50% | System-X filtered (ord) | 1T | 2.518 | 397 | 1.000 | 1.000 | 39.3 | R8 |
| 50% | System-X filtered (ord) | 4T | 1.404 | 712 | 1.000 | 1.000 | 39.3 | R8 |

#### Filter Selectivity Cliff (Systems)

> **Mixed runs:** rows stitched across R2, R8.

| Selectivity | Engine | p50 ms | p99 ms | QPS | Recall | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Chroma 1.5 HNSW (where) | 199.998 | 206.296 | 5 | 1.000 | 1.000 | R2 |
| 0.1% | FAISS HNSW + IDSelector (efS=128) | 0.356 | 0.471 | 2,807 | 0.227 | 0.000 | R2 |
| 0.1% | FAISS HNSW + IDSelector (efS=64) | 0.212 | 0.281 | 4,816 | 0.123 | 0.000 | R2 |
| 0.1% | FAISS IndexFlatIP + IDSelector (1T) | 0.008 | 0.015 | 116,782 | 1.000 | 1.000 | R2 |
| 0.1% | LanceDB Flat (SQL prefilter) | 3.088 | 3.901 | 320 | 1.000 | 1.000 | R2 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | 2.983 | 4.580 | 326 | 0.932 | 0.590 | R2 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.371 | 4.972 | 1,214 | 1.000 | 1.000 | R2 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | 0.355 | 0.469 | 2,747 | 1.000 | 1.000 | R2 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 0.039 | 0.088 | 24,353 | 1.000 | 1.000 | R2 |
| 0.1% | Qdrant Edge exact (FP32) | 0.036 | 0.065 | 27,002 | 1.000 | 1.000 | R2 |
| 0.1% | System-X VerifiedStore (1T) | 0.053 | 0.084 | 18,097 | 1.000 | 1.000 | R8 |
| 0.1% | System-X VerifiedStore (4T) | 0.054 | 0.094 | 17,714 | 1.000 | 1.000 | R8 |
| 0.1% | pgvector HNSW (efS=128, iterative) | 0.057 | 0.158 | 15,623 | 1.000 | 1.000 | R2 |
| 0.1% | pgvector exact (FP32) | 0.057 | 0.144 | 15,953 | 1.000 | 1.000 | R2 |
| 0.1% | sqlite-vec (vec0 metadata, exact) | 71.514 | 72.122 | 14 | 1.000 | 1.000 | R2 |
| 1% | Chroma 1.5 HNSW (where) | 208.495 | 220.676 | 5 | 1.000 | 1.000 | R2 |
| 1% | FAISS HNSW + IDSelector (efS=128) | 0.351 | 0.469 | 2,821 | 0.749 | 0.090 | R2 |
| 1% | FAISS HNSW + IDSelector (efS=64) | 0.204 | 0.275 | 4,872 | 0.561 | 0.010 | R2 |
| 1% | FAISS IndexFlatIP + IDSelector (1T) | 0.054 | 0.075 | 18,047 | 1.000 | 1.000 | R2 |
| 1% | LanceDB Flat (SQL prefilter) | 3.382 | 3.740 | 294 | 1.000 | 1.000 | R2 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | 3.007 | 3.194 | 332 | 0.979 | 0.870 | R2 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.423 | 1.491 | 1,784 | 1.000 | 1.000 | R2 |
| 1% | Qdrant 1.20 exact=True (FP32) | 0.431 | 0.529 | 2,292 | 1.000 | 1.000 | R2 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 0.081 | 0.090 | 12,184 | 1.000 | 1.000 | R2 |
| 1% | Qdrant Edge exact (FP32) | 0.108 | 0.128 | 9,136 | 1.000 | 1.000 | R2 |
| 1% | System-X VerifiedStore (1T) | 0.086 | 0.099 | 11,578 | 0.998 | 0.980 | R8 |
| 1% | System-X VerifiedStore (4T) | 0.087 | 0.104 | 11,412 | 0.998 | 0.980 | R8 |
| 1% | pgvector HNSW (efS=128, iterative) | 0.355 | 0.586 | 2,731 | 1.000 | 1.000 | R2 |
| 1% | pgvector exact (FP32) | 0.357 | 0.417 | 2,762 | 1.000 | 1.000 | R2 |
| 1% | sqlite-vec (vec0 metadata, exact) | 75.026 | 75.700 | 13 | 1.000 | 1.000 | R2 |
| 5% | Chroma 1.5 HNSW (where) | 208.427 | 217.662 | 5 | 1.000 | 1.000 | R2 |
| 5% | FAISS HNSW + IDSelector (efS=128) | 0.354 | 0.463 | 2,828 | 0.941 | 0.640 | R2 |
| 5% | FAISS HNSW + IDSelector (efS=64) | 0.211 | 0.293 | 4,741 | 0.854 | 0.320 | R2 |
| 5% | FAISS IndexFlatIP + IDSelector (1T) | 0.248 | 0.347 | 3,986 | 1.000 | 1.000 | R2 |
| 5% | LanceDB Flat (SQL prefilter) | 5.255 | 5.532 | 191 | 1.000 | 1.000 | R2 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | 3.167 | 3.480 | 314 | 0.993 | 0.940 | R2 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | 0.753 | 3.529 | 846 | 0.997 | 0.970 | R2 |
| 5% | Qdrant 1.20 exact=True (FP32) | 0.918 | 1.037 | 1,084 | 1.000 | 1.000 | R2 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 0.315 | 0.420 | 3,166 | 1.000 | 1.000 | R2 |
| 5% | Qdrant Edge exact (FP32) | 0.409 | 0.559 | 2,406 | 1.000 | 1.000 | R2 |
| 5% | System-X VerifiedStore (1T) | 0.170 | 0.183 | 5,909 | 1.000 | 1.000 | R8 |
| 5% | System-X VerifiedStore (4T) | 0.173 | 0.187 | 5,779 | 1.000 | 1.000 | R8 |
| 5% | pgvector HNSW (efS=128, iterative) | 4.194 | 7.594 | 228 | 0.990 | 0.920 | R2 |
| 5% | pgvector exact (FP32) | 2.059 | 3.361 | 457 | 1.000 | 1.000 | R2 |
| 5% | sqlite-vec (vec0 metadata, exact) | 76.387 | 76.929 | 13 | 1.000 | 1.000 | R2 |
| 10% | Chroma 1.5 HNSW (where) | 212.825 | 221.836 | 5 | 1.000 | 1.000 | R2 |
| 10% | FAISS HNSW + IDSelector (efS=128) | 0.363 | 0.492 | 2,732 | 0.981 | 0.840 | R2 |
| 10% | FAISS HNSW + IDSelector (efS=64) | 0.209 | 0.285 | 4,809 | 0.925 | 0.530 | R2 |
| 10% | FAISS IndexFlatIP + IDSelector (1T) | 0.618 | 0.734 | 1,614 | 1.000 | 1.000 | R2 |
| 10% | LanceDB Flat (SQL prefilter) | 6.988 | 7.348 | 143 | 1.000 | 1.000 | R2 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | 8.658 | 10.765 | 114 | 0.993 | 0.930 | R2 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | 1.214 | 2.712 | 750 | 0.999 | 0.990 | R2 |
| 10% | Qdrant 1.20 exact=True (FP32) | 1.789 | 1.995 | 555 | 1.000 | 1.000 | R2 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 0.354 | 0.424 | 2,828 | 1.000 | 1.000 | R2 |
| 10% | Qdrant Edge exact (FP32) | 1.164 | 1.366 | 847 | 1.000 | 1.000 | R2 |
| 10% | System-X VerifiedStore (1T) | 0.264 | 0.275 | 3,793 | 0.999 | 0.990 | R8 |
| 10% | System-X VerifiedStore (4T) | 0.160 | 0.191 | 6,199 | 0.999 | 0.990 | R8 |
| 10% | pgvector HNSW (efS=128, iterative) | 2.530 | 5.111 | 369 | 0.992 | 0.940 | R2 |
| 10% | pgvector exact (FP32) | 6.120 | 7.316 | 162 | 1.000 | 1.000 | R2 |
| 10% | sqlite-vec (vec0 metadata, exact) | 78.662 | 79.426 | 13 | 1.000 | 1.000 | R2 |
| 25% | Chroma 1.5 HNSW (where) | 243.412 | 256.766 | 4 | 0.999 | 0.990 | R2 |
| 25% | FAISS HNSW + IDSelector (efS=128) | 0.403 | 0.548 | 2,457 | 0.984 | 0.840 | R2 |
| 25% | FAISS HNSW + IDSelector (efS=64) | 0.248 | 0.335 | 4,025 | 0.954 | 0.680 | R2 |
| 25% | FAISS IndexFlatIP + IDSelector (1T) | 1.932 | 1.994 | 518 | 1.000 | 1.000 | R2 |
| 25% | LanceDB Flat (SQL prefilter) | 11.840 | 12.337 | 84 | 1.000 | 1.000 | R2 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | 8.183 | 9.645 | 123 | 0.996 | 0.960 | R2 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | 2.337 | 4.457 | 421 | 0.998 | 0.980 | R2 |
| 25% | Qdrant 1.20 exact=True (FP32) | 8.483 | 9.400 | 117 | 1.000 | 1.000 | R2 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 0.484 | 0.606 | 2,061 | 0.998 | 0.980 | R2 |
| 25% | Qdrant Edge exact (FP32) | 3.665 | 3.912 | 274 | 1.000 | 1.000 | R2 |
| 25% | System-X VerifiedStore (1T) | 0.559 | 0.620 | 1,769 | 0.998 | 0.980 | R8 |
| 25% | System-X VerifiedStore (4T) | 0.297 | 0.362 | 3,368 | 0.998 | 0.980 | R8 |
| 25% | pgvector HNSW (efS=128, iterative) | 2.281 | 3.488 | 425 | 0.999 | 0.990 | R2 |
| 25% | pgvector exact (FP32) | 17.739 | 18.664 | 56 | 1.000 | 1.000 | R2 |
| 25% | sqlite-vec (vec0 metadata, exact) | 83.689 | 84.376 | 12 | 1.000 | 1.000 | R2 |
| 50% | Chroma 1.5 HNSW (where) | 291.764 | 302.929 | 3 | 0.998 | 0.980 | R2 |
| 50% | FAISS HNSW + IDSelector (efS=128) | 0.436 | 0.577 | 2,281 | 0.992 | 0.920 | R2 |
| 50% | FAISS HNSW + IDSelector (efS=64) | 0.252 | 0.333 | 3,934 | 0.981 | 0.870 | R2 |
| 50% | FAISS IndexFlatIP + IDSelector (1T) | 3.945 | 4.079 | 253 | 1.000 | 1.000 | R2 |
| 50% | LanceDB Flat (SQL prefilter) | 19.944 | 20.503 | 50 | 1.000 | 1.000 | R2 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | 7.202 | 8.160 | 139 | 0.996 | 0.960 | R2 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | 2.949 | 5.083 | 337 | 1.000 | 1.000 | R2 |
| 50% | Qdrant 1.20 exact=True (FP32) | 11.452 | 12.372 | 87 | 1.000 | 1.000 | R2 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 0.670 | 0.894 | 1,483 | 1.000 | 1.000 | R2 |
| 50% | Qdrant Edge exact (FP32) | 7.517 | 8.044 | 133 | 1.000 | 1.000 | R2 |
| 50% | System-X VerifiedStore (1T) | 1.656 | 1.728 | 604 | 0.998 | 0.980 | R8 |
| 50% | System-X VerifiedStore (4T) | 0.767 | 0.880 | 1,292 | 0.998 | 0.980 | R8 |
| 50% | pgvector HNSW (efS=128, iterative) | 2.273 | 3.291 | 433 | 0.998 | 0.980 | R2 |
| 50% | pgvector exact (FP32) | 19.607 | 21.289 | 51 | 1.000 | 1.000 | R2 |
| 50% | sqlite-vec (vec0 metadata, exact) | 93.152 | 93.749 | 11 | 1.000 | 1.000 | R2 |
| 100% | Chroma 1.5 HNSW (where) | 1.039 | 1.349 | 968 | 0.996 | 0.960 | R2 |
| 100% | FAISS HNSW + IDSelector (efS=128) | 0.346 | 0.457 | 2,898 | 0.998 | 0.980 | R2 |
| 100% | FAISS HNSW + IDSelector (efS=64) | 0.200 | 0.273 | 4,952 | 0.988 | 0.920 | R2 |
| 100% | FAISS IndexFlatIP + IDSelector (1T) | 8.807 | 9.104 | 113 | 1.000 | 1.000 | R2 |
| 100% | LanceDB Flat (SQL prefilter) | 101.691 | 117.952 | 10 | 1.000 | 1.000 | R2 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | 3.365 | 3.992 | 295 | 0.998 | 0.980 | R2 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | 2.722 | 4.483 | 369 | 0.999 | 0.990 | R2 |
| 100% | Qdrant 1.20 exact=True (FP32) | 8.363 | 8.947 | 119 | 1.000 | 1.000 | R2 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 0.456 | 0.527 | 2,229 | 0.999 | 0.990 | R2 |
| 100% | Qdrant Edge exact (FP32) | 7.515 | 8.692 | 131 | 1.000 | 1.000 | R2 |
| 100% | System-X VerifiedStore (1T) | 2.460 | 2.714 | 401 | 1.000 | 1.000 | R8 |
| 100% | System-X VerifiedStore (4T) | 1.342 | 1.514 | 740 | 1.000 | 1.000 | R8 |
| 100% | pgvector HNSW (efS=128, iterative) | 2.292 | 3.458 | 433 | 0.999 | 0.990 | R2 |
| 100% | pgvector exact (FP32) | 21.282 | 21.898 | 47 | 1.000 | 1.000 | R2 |
| 100% | sqlite-vec (vec0 metadata, exact) | 66.863 | 67.468 | 15 | 1.000 | 1.000 | R2 |

#### Cold-Start & RSS (mmap)

> **Mixed runs:** rows stitched across R2, R8.

| Corpus | Engine | Load ms | First Q ms | RSS Load MB | RSS Query MB | Cache | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | System-X_index_mmap | 19.33 | 3.81 | 174.8 | 308.0 | warm page cache | R8 |
| 100k_1536d | System-X_store_mmap | 25.66 | 3.90 | 188.8 | 308.7 | warm page cache | R8 |
| 100k_1536d | chromadb | 54.24 | 220.96 | 16.3 | 675.7 | warm page cache | R2 |
| 100k_1536d | faiss_mmap | 127.50 | 14.76 | 615.0 | 2.1 | warm page cache | R2 |
| 100k_1536d | faiss_ram | 128.17 | 14.80 | 615.0 | 2.1 | warm page cache | R2 |
| 100k_1536d | lancedb | 1.78 | 294.46 | 14.5 | 724.0 | warm page cache | R2 |
| 100k_384d | System-X_index_mmap | 6.30 | 1.19 | 45.2 | 77.9 | warm page cache | R8 |
| 100k_384d | System-X_store_mmap | 12.48 | 1.45 | 59.2 | 78.5 | warm page cache | R8 |
| 100k_384d | chromadb | 54.94 | 84.07 | 16.3 | 213.8 | warm page cache | R2 |
| 100k_384d | faiss_mmap | 33.08 | 3.89 | 154.2 | 1.8 | warm page cache | R2 |
| 100k_384d | faiss_ram | 33.49 | 3.78 | 154.2 | 1.8 | warm page cache | R2 |
| 100k_384d | lancedb | 1.92 | 80.44 | 14.3 | 511.1 | warm page cache | R2 |
| 1M_128d_sift | System-X_store_mmap | 86.37 | 4.87 | 294.4 | 266.6 | warm page cache | R8 |
| 1M_128d_sift | faiss_mmap | 107.79 | 20.90 | 512.6 | 5.4 | warm page cache | R2 |
| 1M_128d_sift | faiss_ram | 108.10 | 21.21 | 512.6 | 5.4 | warm page cache | R2 |
| 1M_128d_sift | lancedb | 1.76 | 220.63 | 14.3 | 328.7 | warm page cache | R2 |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- |
| System-X (batched) | 76.7 | 0.139 | 0.009 | 0.009 | 0.001 |
| System-X (every_op) | 78.2 | 0.142 | 1.061 | 1.041 | 0.988 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Chroma 1.5 delete | 7.57 | 13.55 | 129.2 |
| FAISS HNSW delete (full rebuild) | 913.90 | 913.90 | — |
| FAISS IndexIDMap2(FlatIP) delete | 3.36 | 3.66 | 295.0 |
| Qdrant 1.20 delete (gRPC) | 1.03 | 3.47 | 680.5 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.80 | 35.05 | 60.1 | 69 | 99.32% |

#### Dimension Scaling & MMR

| Dim | Padded | RAM MB | FP32 MB | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 32 | 2.6 | 1.2 | 0.036 | 0.045 | 27,795 |
| 31 | 32 | 2.6 | 6.2 | 0.035 | 0.042 | 28,469 |
| 32 | 32 | 2.6 | 6.4 | 0.035 | 0.042 | 28,493 |
| 33 | 64 | 4.4 | 6.6 | 0.040 | 0.046 | 24,866 |
| 384 | 384 | 22.4 | 76.8 | 0.118 | 0.190 | 7,883 |
| 385 | 416 | 24.2 | 77.0 | 0.129 | 0.185 | 7,600 |
| 1024 | 1024 | 58.4 | 204.8 | 0.716 | 0.840 | 1,373 |
| 1536 | 1536 | 87.2 | 307.2 | 1.376 | 1.536 | 722 |
| 3072 | 3072 | 173.6 | 614.4 | 3.644 | 4.250 | 271 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 1.408 | 1.724 | 702 |
| rust_search_mmr | 0.644 | 0.899 | 1,539 |

#### Sparse & Hybrid (RRF)

> **Mixed runs:** rows stitched across R2, R8.

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 9.56 | 1.022 | 1.344 | 0.841 | 0.3991 | R2 |
| fiqa | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 9.56 | 3.483 | 4.024 | 0.975 | 0.4075 | R2 |
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 4.71 | 0.608 | 0.860 | 0.860 | 0.4034 | R2 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 4.71 | 2.820 | 3.166 | 0.974 | 0.4066 | R2 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 1.62 | 1.008 | 1.256 | 0.978 | 0.4075 | R8 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 4T | 1.62 | 0.688 | 0.942 | 0.978 | 0.4075 | R8 |
| fiqa | sparse | Qdrant 1.20 sparse (inverted index) | srv | 9.56 | 0.619 | 0.886 | 1.000 | 0.3478 | R2 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 4T | 4.71 | 0.388 | 0.611 | 1.000 | 0.3478 | R2 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 1.62 | 0.222 | 0.384 | 0.992 | 0.3478 | R8 |
| scifact | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 0.63 | 0.533 | 0.622 | 0.987 | 0.7211 | R2 |
| scifact | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 0.63 | 0.544 | 0.693 | 0.990 | 0.7224 | R2 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 0.53 | 0.168 | 0.211 | 0.977 | 0.7210 | R2 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 0.53 | 0.231 | 0.266 | 0.980 | 0.7231 | R2 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.17 | 0.205 | 0.244 | 0.997 | 0.7193 | R8 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 4T | 0.17 | 0.204 | 0.246 | 0.997 | 0.7193 | R8 |
| scifact | sparse | Qdrant 1.20 sparse (inverted index) | srv | 0.63 | 0.266 | 0.428 | 1.000 | 0.7024 | R2 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 4T | 0.53 | 0.061 | 0.108 | 1.000 | 0.7024 | R2 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.17 | 0.044 | 0.076 | 1.000 | 0.7024 | R8 |

#### Concurrent Async Benchmark

> **Mixed runs:** rows stitched across R2, R8.

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat Max ms | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | System-X (async) (mmap, coal) | 0.15 | 0.36 | 6,156 | 0.990 | 1.53 | R8 |
| 1% | 1 | rig-core InMemory (BF) | 20.53 | 22.68 | 48 | 1.000 | 1.13 | R2 |
| 1% | 1 | rig-lancedb Flat | 4.48 | 4.69 | 223 | 1.000 | 1.97 | R2 |
| 1% | 1 | rig-lancedb IVF_HNSW_SQ | 1.34 | 1.55 | 742 | 0.890 | 1.82 | R2 |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.12 | 0.20 | 7,823 | 1.000 | 1.42 | R2 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.15 | 0.27 | 6,424 | 1.000 | 1.20 | R2 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.43 | 0.79 | 16,734 | 0.990 | 1.79 | R8 |
| 1% | 8 | rig-core InMemory (BF) | 22.38 | 23.40 | 172 | 1.000 | 538.11 | R2 |
| 1% | 8 | rig-lancedb Flat | 17.80 | 23.61 | 438 | 1.000 | 3.80 | R2 |
| 1% | 8 | rig-lancedb IVF_HNSW_SQ | 4.18 | 6.89 | 1,778 | 0.890 | 1.96 | R2 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.28 | 0.48 | 25,765 | 1.000 | 1.80 | R2 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.34 | 0.80 | 20,293 | 1.000 | 1.90 | R2 |
| none | 1 | System-X (async) (mmap, coal) | 1.35 | 1.88 | 721 | 1.000 | 2.37 | R8 |
| none | 1 | rig-core InMemory (BF) | 89.13 | 91.26 | 11 | 1.000 | 1.31 | R2 |
| none | 1 | rig-lancedb Flat | 128.64 | 133.45 | 8 | 1.000 | 6.63 | R2 |
| none | 1 | rig-lancedb IVF_HNSW_SQ | 1.38 | 11.10 | 535 | 0.820 | 2.00 | R2 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.46 | 0.53 | 2,173 | 0.990 | 1.33 | R2 |
| none | 1 | rig-qdrant exact (FP32) | 7.81 | 8.17 | 128 | 1.000 | 1.89 | R2 |
| none | 8 | System-X (async) (mmap, coal) | 3.42 | 4.03 | 2,245 | 1.000 | 2.50 | R8 |
| none | 8 | rig-core InMemory (BF) | 91.52 | 93.39 | 42 | 1.000 | 2199.97 | R2 |
| none | 8 | rig-lancedb Flat | 673.26 | 845.74 | 12 | 1.000 | 102.75 | R2 |
| none | 8 | rig-lancedb IVF_HNSW_SQ | 4.52 | 6.70 | 1,724 | 0.820 | 1.87 | R2 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.11 | 2.91 | 6,082 | 0.990 | 1.39 | R2 |
| none | 8 | rig-qdrant exact (FP32) | 37.14 | 51.11 | 209 | 1.000 | 3.75 | R2 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 1.31 | 1.73 | 1.31 | 749.2 | 67.4 | 1.000 |
| arxiv768_100k | 8 | 2.18 | 2.68 | 0.27 | 3621.1 | 40.4 | 1.000 |
| arxiv768_1m | 1 | 17.15 | 18.77 | 17.15 | 57.9 | 51.3 | 1.000 |
| arxiv768_1m | 8 | 21.34 | 24.01 | 2.67 | 371.2 | 41.2 | 1.000 |

#### Memory Store Integration — Concurrent Churn

> **Mixed runs:** rows stitched across R2, R8.

| Engine | Ops/s | Search p50 | Insert p50 | Update p50 | Delete p50 | Err/Resurr | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 113 | 21.97 | 25.18 | 25.21 | 19.45 | 0/0 | R2 |
| Mem0 FAISS (mutex O(N) rebuild) | 22 | 3.14 | 181.49 | 400.60 | 68.62 | 0/0 | R2 |
| Mem0 Qdrant (server) | 1,816 | 0.75 | 2.81 | 2.91 | 2.85 | 0/0 | R2 |
| System-X (MemStore) (every_op) | 1,656 | 0.25 | 2.79 | 3.25 | 1.02 | 0/0 | R8 |
| System-X (MemStore) (every_op, fsync off) | 15,010 | 0.24 | 0.20 | 0.21 | 0.23 | 0/0 | R8 |
| System-X (MemStore) (group_commit) | 4,435 | 0.14 | 1.70 | 1.36 | 1.25 | 0/0 | R8 |

#### Memory Store Integration — Temporal Filters

> **Mixed runs:** rows stitched across R2, R8.

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- |
| 10,000 | Mem0 ChromaDB | 18.043 | 19.545 | 55 | 0.975 | R2 |
| 10,000 | Mem0 Qdrant | 0.624 | 0.969 | 1,530 | 1.000 | R2 |
| 10,000 | System-X (MemStore) | 0.120 | 0.195 | 7,932 | 1.000 | R8 |
| 50,000 | Mem0 ChromaDB | 90.784 | 132.008 | 10 | 1.000 | R2 |
| 50,000 | Mem0 Qdrant | 2.638 | 8.499 | 343 | 1.000 | R2 |
| 50,000 | System-X (MemStore) | 0.290 | 0.786 | 2,933 | 1.000 | R8 |

#### Memory Store Integration — Batch Search

> **Mixed runs:** rows stitched across R2, R8.

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 9008.66 | 9000.02 | 90.000 | 1.00x | 1.000 | R2 |
| Mem0 Qdrant | 243.39 | 64.09 | 0.641 | 3.80x | 1.000 | R2 |
| System-X (MemStore) | 28.06 | 6.71 | 0.067 | 4.18x | 0.990 | R8 |

## Machine-C (x86_64, 4 cores, 29 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.13 | 19.146 | 20.793 | 52 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 76.8 | 0.13 | 2.974 | 5.881 | 322 | 0.9890 | 0.890 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.13 | 3.014 | 3.132 | 328 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.13 | 3.024 | 3.421 | 329 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 384.0 | 8.56 | 0.254 | 0.321 | 3,902 | 0.9980 | 0.980 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 384.0 | 8.56 | 0.278 | 0.436 | 3,462 | 0.9590 | 0.610 | No (ANN+INT8) | R6(!) |
| Qdrant Edge exact (FP32) | 1T | 384.0 | 8.56 | 23.669 | 25.942 | 42 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 1.11 | 3.944 | 6.640 | 247 | 1.0000 | 1.000 | Formal exact | R9 |
| System-X VerifiedStore (cosine, mmap) | 1T | 88.0 | 1.84 | 4.057 | 5.633 | 242 | 1.0000 | 1.000 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 588.0 | 20.35 | 1.007 | 1.408 | 982 | 0.9970 | 0.970 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 588.0 | 20.35 | 0.311 | 0.563 | 3,110 | 0.8900 | 0.530 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 588.0 | 20.35 | 0.627 | 0.917 | 1,609 | 0.9860 | 0.890 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 185.3 | 7.63 | 0.368 | 0.547 | 2,522 | 0.8820 | 0.190 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 185.3 | 7.63 | 0.134 | 0.251 | 7,179 | 0.8330 | 0.150 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 185.3 | 7.63 | 0.254 | 0.389 | 3,992 | 0.8810 | 0.180 | No (ANN) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 384.0 | 11.78 | 0.904 | 1.037 | 1,115 | 0.9940 | 0.970 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 384.0 | 11.78 | 0.870 | 1.011 | 1,148 | 0.9600 | 0.650 | No (ANN+INT8) | R6(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 384.0 | 11.78 | 24.365 | 27.023 | 41 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| pgvector HNSW (m=32, efS=128) | srv | 822.0 | 36.00 | 62.455 | 65.247 | 16 | 1.0000 | 1.000 | No (ANN) | R6(!) |
| pgvector HNSW (m=32, efS=64) | srv | 822.0 | 36.00 | 62.671 | 66.642 | 16 | 1.0000 | 1.000 | No (ANN) | R6(!) |
| pgvector exact (seq scan) | srv | 307.2 | 1.65 | 63.256 | 71.705 | 16 | 1.0000 | 1.000 | Exact FP32 | R6(!) |

**arxiv_1m_768d**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 1.41 | 200.847 | 204.085 | 5 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 1.28 | 117.625 | 121.983 | 8 | 0.9820 | 0.825 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 1.28 | 117.058 | 120.009 | 9 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 1.28 | 117.381 | 120.728 | 9 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 123.46 | 0.396 | 0.539 | 2,517 | 0.9865 | 0.915 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 3840.0 | 123.46 | 0.405 | 0.639 | 2,425 | 0.9390 | 0.495 | No (ANN+INT8) | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 12.46 | 74.436 | 87.433 | 13 | 0.9995 | 0.990 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4823.1 | 437.32 | 1.885 | 2.943 | 516 | 0.9885 | 0.935 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4823.1 | 437.32 | 0.473 | 0.949 | 2,060 | 0.8650 | 0.455 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4823.1 | 437.32 | 1.123 | 1.795 | 871 | 0.9685 | 0.815 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1601.8 | 185.92 | 0.906 | 1.415 | 1,085 | 0.8800 | 0.190 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1601.8 | 185.92 | 0.243 | 0.504 | 3,807 | 0.8210 | 0.135 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1601.8 | 185.92 | 0.536 | 0.880 | 1,817 | 0.8720 | 0.195 | No (ANN) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 102.79 | 2.078 | 2.597 | 477 | 0.9945 | 0.950 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 102.79 | 2.141 | 2.772 | 461 | 0.9340 | 0.450 | No (ANN+INT8) | R6(!) |

**dbpedia_100k_1536d**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.27 | 38.974 | 41.666 | 26 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 153.6 | 0.25 | 9.485 | 21.370 | 100 | 0.9940 | 0.940 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.25 | 9.666 | 12.938 | 102 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.25 | 9.625 | 12.308 | 101 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 768.0 | 16.66 | 0.455 | 0.586 | 2,225 | 0.9950 | 0.970 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 768.0 | 16.66 | 0.455 | 0.716 | 2,180 | 0.9790 | 0.810 | No (ANN+INT8) | R6(!) |
| Qdrant Edge exact (FP32) | 1T | 768.0 | 16.66 | 46.691 | 49.410 | 21 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 2.33 | 13.634 | 15.284 | 73 | 1.0000 | 1.000 | Formal exact | R9 |
| System-X VerifiedStore (cosine, mmap) | 1T | 174.4 | 3.76 | 13.518 | 15.447 | 74 | 1.0000 | 1.000 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1124.9 | 61.18 | 2.721 | 3.816 | 371 | 0.9930 | 0.950 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1124.9 | 61.18 | 0.647 | 1.033 | 1,535 | 0.8950 | 0.530 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1124.9 | 61.18 | 1.591 | 2.244 | 630 | 0.9800 | 0.870 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 319.6 | 15.82 | 0.715 | 1.013 | 1,417 | 0.9270 | 0.410 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 319.6 | 15.82 | 0.262 | 0.455 | 3,776 | 0.8760 | 0.250 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 319.6 | 15.82 | 0.520 | 0.721 | 1,950 | 0.9160 | 0.370 | No (ANN) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 768.0 | 25.87 | 1.016 | 1.195 | 938 | 0.9950 | 0.970 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 768.0 | 25.87 | 1.063 | 1.333 | 942 | 0.9740 | 0.760 | No (ANN+INT8) | R6(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 768.0 | 25.87 | 47.422 | 50.262 | 21 | 1.0000 | 1.000 | Exact FP32 | R6(!) |

**dbpedia_500k_1536d**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 1.40 | 199.154 | 202.526 | 5 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 1.33 | 112.670 | 115.342 | 9 | 0.9960 | 0.960 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 1.33 | 111.871 | 115.061 | 9 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 1.33 | 111.755 | 114.862 | 9 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 325.33 | 0.628 | 0.824 | 1,622 | 0.9875 | 0.920 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 3840.0 | 325.33 | 0.633 | 0.893 | 1,598 | 0.9760 | 0.815 | No (ANN+INT8) | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 12.72 | 75.566 | 100.380 | 13 | 0.9995 | 0.995 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4550.6 | 419.91 | 3.323 | 4.766 | 308 | 0.9790 | 0.895 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4550.6 | 419.91 | 0.761 | 1.163 | 1,286 | 0.8810 | 0.480 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4550.6 | 419.91 | 1.966 | 2.985 | 513 | 0.9700 | 0.840 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1329.4 | 157.62 | 1.477 | 2.170 | 684 | 0.9195 | 0.415 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1329.4 | 157.62 | 0.365 | 0.633 | 2,660 | 0.8370 | 0.255 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1329.4 | 157.62 | 0.842 | 1.310 | 1,182 | 0.9125 | 0.400 | No (ANN) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 83.29 | 38.272 | 40.613 | 26 | 0.9975 | 0.980 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 83.29 | 39.767 | 44.344 | 25 | 0.9860 | 0.865 | No (ANN+INT8) | R6(!) |

**scifact_384d**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.212 | 0.227 | 4,681 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 2.0 | 0.01 | 0.073 | 0.090 | 13,476 | 0.9927 | 0.927 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.01 | 0.096 | 0.118 | 9,278 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.01 | 0.105 | 0.124 | 9,370 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 10.0 | 0.09 | 0.298 | 0.325 | 3,325 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 10.0 | 0.09 | 0.299 | 0.359 | 3,223 | 1.0000 | 1.000 | No (ANN+INT8) | R6(!) |
| Qdrant Edge exact (FP32) | 1T | 10.0 | 0.09 | 0.321 | 0.358 | 3,075 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.03 | 0.101 | 0.130 | 9,721 | 0.9990 | 0.983 | Formal exact | R9 |
| System-X VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.07 | 0.116 | 0.146 | 8,522 | 0.9990 | 0.983 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.22 | 0.196 | 0.255 | 5,125 | 0.9980 | 0.983 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.22 | 0.050 | 0.120 | 15,866 | 0.9423 | 0.673 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.22 | 0.118 | 0.163 | 8,473 | 0.9930 | 0.943 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.11 | 0.093 | 0.120 | 10,784 | 0.9307 | 0.430 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.11 | 0.022 | 0.035 | 43,547 | 0.8967 | 0.307 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.11 | 0.055 | 0.077 | 17,821 | 0.9280 | 0.427 | No (ANN) | R6(!) |
| USearch exact f32 | 1T | 8.0 | 0.00 | 0.749 | 0.956 | 1,287 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 10.0 | 0.14 | 0.844 | 0.980 | 1,177 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 10.0 | 0.14 | 0.846 | 0.909 | 1,166 | 1.0000 | 1.000 | No (ANN+INT8) | R6(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 10.0 | 0.14 | 0.853 | 3.322 | 971 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| pgvector HNSW (m=32, efS=128) | srv | 19.7 | 1.95 | 0.958 | 1.105 | 1,031 | 1.0000 | 1.000 | No (ANN) | R6(!) |
| pgvector HNSW (m=32, efS=64) | srv | 19.7 | 1.95 | 0.957 | 0.993 | 1,035 | 1.0000 | 1.000 | No (ANN) | R6(!) |
| pgvector exact (seq scan) | srv | 8.0 | 0.05 | 0.959 | 1.252 | 1,021 | 1.0000 | 1.000 | Exact FP32 | R6(!) |

**sift_1m_128d_l2**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.23 | 37.324 | 40.417 | 27 | 0.9994 | 0.994 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 128.0 | 0.22 | 9.594 | 12.069 | 103 | 0.9848 | 0.854 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.22 | 9.969 | 12.477 | 97 | 0.9994 | 0.994 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.22 | 10.286 | 13.135 | 95 | 0.9994 | 0.994 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 640.0 | 47.77 | 0.161 | 0.207 | 6,241 | 0.9910 | 0.922 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 640.0 | 47.77 | 0.192 | 0.262 | 5,236 | 0.9668 | 0.694 | No (ANN+INT8) | R6(!) |
| System-X VerifiedStore (l2, mmap) | 1T | 156.0 | 3.62 | 15.193 | 19.885 | 65 | 0.9992 | 0.998 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1065.0 | 84.16 | 0.500 | 0.673 | 2,018 | 0.9918 | 0.932 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1065.0 | 84.16 | 0.122 | 0.199 | 8,118 | 0.8114 | 0.294 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1065.0 | 84.16 | 0.296 | 0.391 | 3,457 | 0.9684 | 0.782 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 796.5 | 32.67 | 0.191 | 0.252 | 5,328 | 0.9076 | 0.302 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 796.5 | 32.67 | 0.061 | 0.101 | 16,056 | 0.7748 | 0.110 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 796.5 | 32.67 | 0.125 | 0.168 | 8,135 | 0.8960 | 0.272 | No (ANN) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 640.0 | 80.38 | 0.774 | 0.892 | 1,281 | 0.9934 | 0.938 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 640.0 | 80.38 | 0.798 | 0.984 | 1,214 | 0.9672 | 0.688 | No (ANN+INT8) | R6(!) |
| pgvector HNSW (m=32, efS=128) | srv | 1621.6 | 250.28 | 3.124 | 4.881 | 323 | 0.9970 | 0.972 | No (ANN) | R6(!) |
| pgvector HNSW (m=32, efS=64) | srv | 1621.6 | 250.28 | 17.721 | 377.338 | 22 | 0.9882 | 0.908 | No (ANN) | R6(!) |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.325 | 0.405 | 0.332 | 3,015 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 2.479 | 2.595 | 0.312 | 3,203 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 79.079 | 79.486 | 0.309 | 3,237 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.493 | 0.671 | 0.504 | 1,983 | 0.080 | R6(!) |
| FAISS HNSW efS128 | 8 | 3.892 | 4.485 | 0.489 | 2,043 | 0.080 | R6(!) |
| FAISS HNSW efS128 | 256 | 126.979 | 132.611 | 0.499 | 2,006 | 0.080 | R6(!) |
| PDX IVF F32 all probes | 1 | 0.272 | 0.389 | 0.279 | 3,586 | 0.990 | R6(!) |
| PDX IVF F32 all probes | 8 | 2.198 | 2.713 | 0.276 | 3,617 | 0.990 | R6(!) |
| PDX IVF F32 all probes | 256 | 70.256 | 72.838 | 0.276 | 3,626 | 0.990 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 0.225 | 0.305 | 0.230 | 4,343 | 0.850 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 1.807 | 2.156 | 0.228 | 4,384 | 0.850 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 56.943 | 59.232 | 0.225 | 4,451 | 0.850 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.077 | 0.095 | 0.079 | 12,695 | 1.000 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.457 | 0.490 | 0.057 | 17,479 | 1.000 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 12.047 | 12.112 | 0.047 | 21,235 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 0.157 | 0.183 | 0.162 | 6,176 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 0.707 | 0.736 | 0.088 | 11,324 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 19.324 | 19.552 | 0.076 | 13,223 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.718 | 0.899 | 0.729 | 1,372 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 2.873 | 3.593 | 0.363 | 2,752 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 80.225 | 105.517 | 0.332 | 3,014 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 0.794 | 3.415 | 0.938 | 1,066 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 3.121 | 3.923 | 0.395 | 2,529 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 85.146 | 112.862 | 0.355 | 2,813 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 0.407 | 0.446 | 0.411 | 2,435 | 0.990 | R9 |
| System-X VerifiedStore (mmap) | 8 | 0.823 | 0.958 | 0.104 | 9,660 | 0.990 | R9 |
| System-X VerifiedStore (mmap) | 256 | 13.784 | 14.609 | 0.054 | 18,359 | 0.990 | R9 |

**arxiv768_100k — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.283 | 0.360 | 0.283 | 3,533 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 2.192 | 2.658 | 0.275 | 3,631 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 71.655 | 73.442 | 0.280 | 3,572 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.491 | 0.657 | 0.499 | 2,005 | 0.110 | R6(!) |
| FAISS HNSW efS128 | 8 | 3.891 | 4.289 | 0.489 | 2,044 | 0.110 | R6(!) |
| FAISS HNSW efS128 | 256 | 123.822 | 124.448 | 0.484 | 2,067 | 0.110 | R6(!) |
| PDX IVF F32 all probes | 1 | 0.260 | 0.374 | 0.266 | 3,759 | 1.000 | R6(!) |
| PDX IVF F32 all probes | 8 | 2.094 | 2.289 | 0.265 | 3,780 | 1.000 | R6(!) |
| PDX IVF F32 all probes | 256 | 67.000 | 67.046 | 0.262 | 3,823 | 1.000 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 0.213 | 0.287 | 0.217 | 4,610 | 0.920 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 1.747 | 2.104 | 0.220 | 4,536 | 0.920 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 54.777 | 56.284 | 0.215 | 4,645 | 0.920 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.054 | 0.065 | 0.055 | 18,187 | 1.000 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.358 | 0.402 | 0.045 | 22,164 | 1.000 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 10.474 | 10.514 | 0.041 | 24,454 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 0.128 | 0.168 | 0.134 | 7,480 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 0.657 | 0.709 | 0.082 | 12,130 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 18.970 | 19.354 | 0.074 | 13,441 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.666 | 0.800 | 0.671 | 1,489 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 2.766 | 3.479 | 0.352 | 2,841 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 75.690 | 102.171 | 0.317 | 3,150 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 0.739 | 0.931 | 0.755 | 1,325 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 3.053 | 3.849 | 0.389 | 2,572 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 87.091 | 112.918 | 0.360 | 2,774 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 0.064 | 0.086 | 0.066 | 15,237 | 1.000 | R9 |
| System-X VerifiedStore (mmap) | 8 | 0.410 | 0.466 | 0.051 | 19,473 | 1.000 | R9 |
| System-X VerifiedStore (mmap) | 256 | 12.799 | 14.958 | 0.052 | 19,205 | 1.000 | R9 |

**arxiv768_100k — filter: `none`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 17.433 | 19.226 | 17.516 | 57 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 139.713 | 142.387 | 17.488 | 57 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 927.708 | 929.908 | 3.624 | 276 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.470 | 0.634 | 0.482 | 2,074 | 0.980 | R6(!) |
| FAISS HNSW efS128 | 8 | 3.769 | 4.177 | 0.472 | 2,120 | 0.980 | R6(!) |
| FAISS HNSW efS128 | 256 | 119.510 | 120.322 | 0.467 | 2,141 | 0.980 | R6(!) |
| PDX IVF F32 all probes | 1 | 1.252 | 3.842 | 1.395 | 717 | 0.960 | R6(!) |
| PDX IVF F32 all probes | 8 | 10.959 | 15.551 | 1.394 | 717 | 0.960 | R6(!) |
| PDX IVF F32 all probes | 256 | 361.655 | 369.401 | 1.407 | 711 | 0.960 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 0.515 | 1.067 | 0.539 | 1,856 | 0.780 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 4.242 | 5.172 | 0.533 | 1,877 | 0.780 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 135.987 | 137.360 | 0.531 | 1,885 | 0.780 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.531 | 0.655 | 0.529 | 1,890 | 0.990 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 4.072 | 4.350 | 0.511 | 1,956 | 0.990 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 130.135 | 130.809 | 0.508 | 1,969 | 0.990 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 21.793 | 24.239 | 22.012 | 45 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 60.785 | 67.449 | 7.656 | 131 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 1416.904 | 1422.689 | 5.538 | 181 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.153 | 1.270 | 1.151 | 869 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 6.397 | 8.267 | 0.811 | 1,233 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 196.796 | 228.837 | 0.794 | 1,259 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 22.866 | 31.731 | 23.488 | 43 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 61.310 | 66.908 | 7.733 | 129 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 1412.812 | 1440.981 | 5.531 | 181 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 4.164 | 7.078 | 4.308 | 232 | 1.000 | R9 |
| System-X VerifiedStore (mmap) | 8 | 11.855 | 13.278 | 1.473 | 679 | 1.000 | R9 |
| System-X VerifiedStore (mmap) | 256 | 277.252 | 278.589 | 1.083 | 923 | 1.000 | R9 |
| USearch HNSW f32 efS128 | 1 | 0.906 | 1.317 | 0.926 | 1,080 | 0.950 | R6(!) |
| USearch HNSW f32 efS128 | 8 | 7.213 | 8.102 | 0.904 | 1,107 | 0.950 | R6(!) |
| USearch HNSW f32 efS128 | 256 | 228.900 | 230.510 | 0.893 | 1,119 | 0.950 | R6(!) |

**arxiv768_1m — filter: `1%`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 3.388 | 4.145 | 3.442 | 291 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 26.932 | 29.936 | 3.407 | 294 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 874.790 | 886.894 | 3.424 | 292 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.764 | 1.110 | 0.768 | 1,302 | 0.046 | R6(!) |
| FAISS HNSW efS128 | 8 | 6.004 | 7.196 | 0.753 | 1,329 | 0.046 | R6(!) |
| FAISS HNSW efS128 | 256 | 192.404 | 198.785 | 0.755 | 1,324 | 0.046 | R6(!) |
| PDX IVF F32 all probes | 1 | 1.759 | 2.436 | 1.797 | 557 | 0.967 | R6(!) |
| PDX IVF F32 all probes | 8 | 14.114 | 16.080 | 1.792 | 558 | 0.967 | R6(!) |
| PDX IVF F32 all probes | 256 | 466.999 | 474.191 | 1.825 | 548 | 0.967 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 1.614 | 2.182 | 1.654 | 605 | 0.821 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 12.962 | 15.641 | 1.638 | 611 | 0.821 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 409.549 | 420.248 | 1.600 | 625 | 0.821 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.393 | 0.504 | 0.392 | 2,554 | 0.995 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 2.962 | 3.513 | 0.372 | 2,690 | 0.995 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 94.385 | 94.940 | 0.368 | 2,714 | 0.995 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 1.318 | 1.598 | 1.340 | 746 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 5.375 | 6.416 | 0.682 | 1,467 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 149.929 | 150.478 | 0.584 | 1,712 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.490 | 1.855 | 1.510 | 662 | 0.998 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 6.043 | 7.146 | 0.766 | 1,305 | 0.998 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 171.950 | 211.235 | 0.704 | 1,420 | 0.998 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 3.343 | 6.533 | 3.550 | 282 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 7.978 | 9.665 | 1.024 | 977 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 218.904 | 258.951 | 0.894 | 1,119 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 3.941 | 7.703 | 4.044 | 247 | 0.987 | R9 |
| System-X VerifiedStore (mmap) | 8 | 5.718 | 6.979 | 0.720 | 1,390 | 0.987 | R9 |
| System-X VerifiedStore (mmap) | 256 | 51.685 | 53.406 | 0.203 | 4,932 | 0.987 | R9 |

**arxiv768_1m — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 2.782 | 3.332 | 2.798 | 357 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 22.108 | 25.916 | 2.806 | 356 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 720.689 | 724.981 | 2.810 | 356 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.766 | 1.103 | 0.768 | 1,302 | 0.039 | R6(!) |
| FAISS HNSW efS128 | 8 | 6.027 | 7.150 | 0.753 | 1,328 | 0.039 | R6(!) |
| FAISS HNSW efS128 | 256 | 194.262 | 197.172 | 0.758 | 1,320 | 0.039 | R6(!) |
| PDX IVF F32 all probes | 1 | 1.718 | 2.400 | 1.761 | 568 | 0.966 | R6(!) |
| PDX IVF F32 all probes | 8 | 13.598 | 15.567 | 1.717 | 582 | 0.966 | R6(!) |
| PDX IVF F32 all probes | 256 | 444.048 | 452.728 | 1.736 | 576 | 0.966 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 1.555 | 2.008 | 1.578 | 634 | 0.812 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 12.648 | 15.203 | 1.619 | 618 | 0.812 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 400.996 | 410.380 | 1.560 | 641 | 0.812 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.380 | 0.474 | 0.381 | 2,624 | 0.999 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 2.882 | 3.443 | 0.363 | 2,757 | 0.999 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 92.374 | 94.873 | 0.362 | 2,765 | 0.999 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 1.011 | 1.226 | 1.035 | 967 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 4.984 | 5.892 | 0.624 | 1,603 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 146.742 | 149.363 | 0.575 | 1,740 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.032 | 1.259 | 1.041 | 961 | 0.999 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 4.833 | 6.105 | 0.613 | 1,631 | 0.999 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 138.885 | 183.957 | 0.585 | 1,710 | 0.999 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 1.667 | 3.198 | 1.763 | 567 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 7.247 | 8.877 | 0.923 | 1,083 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 207.368 | 251.290 | 0.849 | 1,178 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 0.464 | 0.516 | 0.465 | 2,151 | 0.992 | R9 |
| System-X VerifiedStore (mmap) | 8 | 1.427 | 1.531 | 0.179 | 5,600 | 0.992 | R9 |
| System-X VerifiedStore (mmap) | 256 | 41.420 | 42.823 | 0.163 | 6,141 | 0.992 | R9 |

**arxiv768_1m — filter: `none`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 198.731 | 201.754 | 198.999 | 5 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 1598.413 | 1619.954 | 200.151 | 5 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 9376.050 | 9543.053 | 36.756 | 27 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.758 | 1.103 | 0.764 | 1,308 | 0.926 | R6(!) |
| FAISS HNSW efS128 | 8 | 5.958 | 7.056 | 0.746 | 1,341 | 0.926 | R6(!) |
| FAISS HNSW efS128 | 256 | 194.048 | 198.068 | 0.757 | 1,322 | 0.926 | R6(!) |
| PDX IVF F32 all probes | 1 | 14.977 | 43.468 | 16.398 | 61 | 0.970 | R6(!) |
| PDX IVF F32 all probes | 8 | 126.509 | 194.359 | 16.318 | 61 | 0.970 | R6(!) |
| PDX IVF F32 all probes | 256 | 4174.332 | 4283.637 | 16.269 | 61 | 0.970 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 4.060 | 11.062 | 4.430 | 226 | 0.792 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 34.675 | 49.740 | 4.426 | 226 | 0.792 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 1140.946 | 1148.898 | 4.408 | 227 | 0.792 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.859 | 1.494 | 0.866 | 1,154 | 0.958 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 6.532 | 7.225 | 0.818 | 1,222 | 0.958 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 209.236 | 212.415 | 0.818 | 1,222 | 0.958 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 244.253 | 247.891 | 244.563 | 4 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 629.942 | 649.423 | 78.865 | 13 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 14328.282 | 14521.820 | 56.114 | 18 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 4.575 | 20.345 | 6.148 | 163 | 0.990 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 27.060 | 29.014 | 3.383 | 296 | 0.990 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 730.338 | 770.488 | 2.880 | 347 | 0.990 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 252.468 | 257.294 | 252.534 | 4 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 613.840 | 629.727 | 76.855 | 13 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 13570.246 | 13649.943 | 53.059 | 19 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 74.820 | 86.607 | 75.271 | 13 | 0.989 | R9 |
| System-X VerifiedStore (mmap) | 8 | 132.857 | 156.865 | 16.717 | 60 | 0.989 | R9 |
| System-X VerifiedStore (mmap) | 256 | 2511.497 | 2515.670 | 9.809 | 102 | 0.989 | R9 |
| USearch HNSW f32 efS128 | 1 | 1.685 | 2.564 | 1.708 | 586 | 0.936 | R6(!) |
| USearch HNSW f32 efS128 | 8 | 13.635 | 16.645 | 1.696 | 590 | 0.936 | R6(!) |
| USearch HNSW f32 efS128 | 256 | 431.612 | 440.042 | 1.685 | 594 | 0.936 | R6(!) |

#### Filtered Search (Selectivity Sweep)

> **Mixed runs:** rows stitched across R6(!), R9.

| Selectivity | Engine | Threads | ms/q | QPS | Recall | ExSet | Exact Reads | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.502 | 1,991 | 0.743 | 0.100 | 0.0 | R6(!) |
| 1% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.353 | 2,833 | 0.555 | 0.010 | 0.0 | R6(!) |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.402 | 2,488 | 1.000 | 1.000 | 987.0 | R6(!) |
| 1% | LanceDB Flat (prefilter=True) | auto | 8.402 | 119 | 1.000 | 1.000 | 987.0 | R6(!) |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 5.374 | 186 | 0.004 | 0.000 | 0.0 | R6(!) |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.790 | 209 | 0.947 | 0.690 | 0.0 | R6(!) |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.661 | 1,513 | 1.000 | 1.000 | 0.0 | R6(!) |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.742 | 1,347 | 1.000 | 1.000 | 987.0 | R6(!) |
| 1% | System-X filtered (ord) | 1T | 0.383 | 2,608 | 1.000 | 1.000 | 36.8 | R9 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.502 | 1,993 | 0.933 | 0.600 | 0.0 | R6(!) |
| 5% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.338 | 2,959 | 0.844 | 0.280 | 0.0 | R6(!) |
| 5% | FAISS IndexFlatIP + IDSelector | 1T | 0.845 | 1,184 | 1.000 | 1.000 | 5110.0 | R6(!) |
| 5% | LanceDB Flat (prefilter=True) | auto | 36.288 | 28 | 1.000 | 1.000 | 5110.0 | R6(!) |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.259 | 307 | 0.053 | 0.000 | 0.0 | R6(!) |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.354 | 230 | 0.948 | 0.660 | 0.0 | R6(!) |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.899 | 1,112 | 1.000 | 1.000 | 0.0 | R6(!) |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 1.339 | 747 | 1.000 | 1.000 | 5110.0 | R6(!) |
| 5% | System-X filtered (ord) | 1T | 1.456 | 687 | 1.000 | 1.000 | 41.7 | R9 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.509 | 1,963 | 0.971 | 0.770 | 0.0 | R6(!) |
| 10% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.349 | 2,869 | 0.915 | 0.500 | 0.0 | R6(!) |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 1.438 | 696 | 1.000 | 1.000 | 10127.0 | R6(!) |
| 10% | LanceDB Flat (prefilter=True) | auto | 68.675 | 15 | 1.000 | 1.000 | 10127.0 | R6(!) |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.351 | 298 | 0.102 | 0.000 | 0.0 | R6(!) |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.211 | 237 | 0.930 | 0.540 | 0.0 | R6(!) |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.970 | 1,031 | 1.000 | 1.000 | 0.0 | R6(!) |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 2.022 | 495 | 1.000 | 1.000 | 10127.0 | R6(!) |
| 10% | System-X filtered (ord) | 1T | 2.318 | 431 | 1.000 | 1.000 | 40.3 | R9 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.524 | 1,910 | 0.992 | 0.940 | 0.0 | R6(!) |
| 25% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.340 | 2,938 | 0.970 | 0.790 | 0.0 | R6(!) |
| 25% | FAISS IndexFlatIP + IDSelector | 1T | 3.005 | 333 | 1.000 | 1.000 | 25109.0 | R6(!) |
| 25% | LanceDB Flat (prefilter=True) | auto | 138.684 | 7 | 1.000 | 1.000 | 25109.0 | R6(!) |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.363 | 297 | 0.266 | 0.000 | 0.0 | R6(!) |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.690 | 213 | 0.910 | 0.420 | 0.0 | R6(!) |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.083 | 923 | 1.000 | 1.000 | 0.0 | R6(!) |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 4.178 | 239 | 1.000 | 1.000 | 25109.0 | R6(!) |
| 25% | System-X filtered (ord) | 1T | 3.642 | 275 | 0.997 | 0.970 | 38.5 | R9 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.569 | 1,759 | 0.994 | 0.940 | 0.0 | R6(!) |
| 50% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.366 | 2,729 | 0.985 | 0.890 | 0.0 | R6(!) |
| 50% | FAISS IndexFlatIP + IDSelector | 1T | 8.252 | 121 | 1.000 | 1.000 | 50059.0 | R6(!) |
| 50% | LanceDB Flat (prefilter=True) | auto | 162.524 | 6 | 1.000 | 1.000 | 50059.0 | R6(!) |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.401 | 294 | 0.511 | 0.000 | 0.0 | R6(!) |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 5.046 | 198 | 0.874 | 0.310 | 0.0 | R6(!) |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.096 | 912 | 0.998 | 0.980 | 0.0 | R6(!) |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 11.493 | 87 | 1.000 | 1.000 | 50059.0 | R6(!) |
| 50% | System-X filtered (ord) | 1T | 5.269 | 190 | 1.000 | 1.000 | 39.3 | R9 |

#### Filter Selectivity Cliff (Systems)

> **Mixed runs:** rows stitched across R3, R9.

| Selectivity | Engine | p50 ms | p99 ms | QPS | Recall | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Chroma 1.5 HNSW (where) | 271.912 | 280.541 | 4 | 1.000 | 1.000 | R3 |
| 0.1% | FAISS HNSW + IDSelector (efS=128) | 0.611 | 0.850 | 1,615 | 0.227 | 0.000 | R3 |
| 0.1% | FAISS HNSW + IDSelector (efS=64) | 0.366 | 0.502 | 2,764 | 0.123 | 0.000 | R3 |
| 0.1% | FAISS IndexFlatIP + IDSelector (1T) | 0.010 | 0.020 | 94,334 | 1.000 | 1.000 | R3 |
| 0.1% | LanceDB Flat (SQL prefilter) | 4.221 | 5.418 | 229 | 1.000 | 1.000 | R3 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | 4.290 | 34.636 | 167 | 0.935 | 0.610 | R3 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.810 | 8.667 | 669 | 1.000 | 1.000 | R3 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | 0.805 | 0.940 | 1,212 | 1.000 | 1.000 | R3 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 0.050 | 0.074 | 19,427 | 1.000 | 1.000 | R3 |
| 0.1% | Qdrant Edge exact (FP32) | 0.047 | 0.059 | 20,964 | 1.000 | 1.000 | R3 |
| 0.1% | System-X VerifiedStore (1T) | 0.063 | 0.120 | 15,228 | 1.000 | 1.000 | R9 |
| 0.1% | pgvector HNSW (efS=128, iterative) | 0.083 | 0.229 | 10,389 | 1.000 | 1.000 | R3 |
| 0.1% | pgvector exact (FP32) | 0.083 | 0.249 | 10,180 | 1.000 | 1.000 | R3 |
| 0.1% | sqlite-vec (vec0 metadata, exact) | 114.784 | 117.152 | 9 | 1.000 | 1.000 | R3 |
| 1% | Chroma 1.5 HNSW (where) | 285.993 | 300.843 | 4 | 1.000 | 1.000 | R3 |
| 1% | FAISS HNSW + IDSelector (efS=128) | 0.623 | 0.835 | 1,576 | 0.749 | 0.090 | R3 |
| 1% | FAISS HNSW + IDSelector (efS=64) | 0.344 | 0.460 | 2,876 | 0.561 | 0.010 | R3 |
| 1% | FAISS IndexFlatIP + IDSelector (1T) | 0.088 | 0.103 | 11,056 | 1.000 | 1.000 | R3 |
| 1% | LanceDB Flat (SQL prefilter) | 4.726 | 5.698 | 210 | 1.000 | 1.000 | R3 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | 4.759 | 6.615 | 206 | 0.977 | 0.850 | R3 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.890 | 2.375 | 890 | 1.000 | 1.000 | R3 |
| 1% | Qdrant 1.20 exact=True (FP32) | 0.950 | 1.083 | 1,040 | 1.000 | 1.000 | R3 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 0.117 | 0.140 | 8,666 | 1.000 | 1.000 | R3 |
| 1% | Qdrant Edge exact (FP32) | 0.184 | 0.214 | 5,364 | 1.000 | 1.000 | R3 |
| 1% | System-X VerifiedStore (1T) | 0.166 | 0.203 | 5,911 | 0.998 | 0.980 | R9 |
| 1% | pgvector HNSW (efS=128, iterative) | 0.532 | 0.872 | 1,764 | 1.000 | 1.000 | R3 |
| 1% | pgvector exact (FP32) | 0.561 | 1.055 | 1,673 | 1.000 | 1.000 | R3 |
| 1% | sqlite-vec (vec0 metadata, exact) | 120.740 | 123.409 | 8 | 1.000 | 1.000 | R3 |
| 5% | Chroma 1.5 HNSW (where) | 285.010 | 294.896 | 4 | 1.000 | 1.000 | R3 |
| 5% | FAISS HNSW + IDSelector (efS=128) | 0.593 | 0.812 | 1,658 | 0.941 | 0.640 | R3 |
| 5% | FAISS HNSW + IDSelector (efS=64) | 0.372 | 0.567 | 2,517 | 0.854 | 0.320 | R3 |
| 5% | FAISS IndexFlatIP + IDSelector (1T) | 0.497 | 0.550 | 2,051 | 1.000 | 1.000 | R3 |
| 5% | LanceDB Flat (SQL prefilter) | 7.751 | 9.825 | 127 | 1.000 | 1.000 | R3 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | 5.470 | 6.645 | 180 | 0.998 | 0.980 | R3 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | 1.335 | 3.280 | 583 | 1.000 | 1.000 | R3 |
| 5% | Qdrant 1.20 exact=True (FP32) | 1.510 | 1.806 | 654 | 1.000 | 1.000 | R3 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 0.455 | 0.553 | 2,202 | 1.000 | 1.000 | R3 |
| 5% | Qdrant Edge exact (FP32) | 0.716 | 1.063 | 1,350 | 1.000 | 1.000 | R3 |
| 5% | System-X VerifiedStore (1T) | 0.382 | 0.420 | 2,602 | 1.000 | 1.000 | R9 |
| 5% | pgvector HNSW (efS=128, iterative) | 87.718 | 715.012 | 7 | 0.990 | 0.920 | R3 |
| 5% | pgvector exact (FP32) | 2.625 | 4.941 | 363 | 1.000 | 1.000 | R3 |
| 5% | sqlite-vec (vec0 metadata, exact) | 122.692 | 125.567 | 8 | 1.000 | 1.000 | R3 |
| 10% | Chroma 1.5 HNSW (where) | 298.879 | 310.216 | 3 | 1.000 | 1.000 | R3 |
| 10% | FAISS HNSW + IDSelector (efS=128) | 0.620 | 0.961 | 1,527 | 0.981 | 0.840 | R3 |
| 10% | FAISS HNSW + IDSelector (efS=64) | 0.374 | 0.520 | 2,682 | 0.925 | 0.530 | R3 |
| 10% | FAISS IndexFlatIP + IDSelector (1T) | 0.839 | 1.119 | 1,162 | 1.000 | 1.000 | R3 |
| 10% | LanceDB Flat (SQL prefilter) | 14.283 | 17.626 | 69 | 1.000 | 1.000 | R3 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | 15.889 | 21.327 | 62 | 0.995 | 0.950 | R3 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | 1.787 | 3.460 | 514 | 1.000 | 1.000 | R3 |
| 10% | Qdrant 1.20 exact=True (FP32) | 2.212 | 3.043 | 442 | 1.000 | 1.000 | R3 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 0.506 | 0.616 | 1,962 | 1.000 | 1.000 | R3 |
| 10% | Qdrant Edge exact (FP32) | 1.357 | 1.983 | 719 | 1.000 | 1.000 | R3 |
| 10% | System-X VerifiedStore (1T) | 0.595 | 0.663 | 1,669 | 0.999 | 0.990 | R9 |
| 10% | pgvector HNSW (efS=128, iterative) | 3.447 | 7.174 | 267 | 0.992 | 0.940 | R3 |
| 10% | pgvector exact (FP32) | 5.890 | 9.964 | 164 | 1.000 | 1.000 | R3 |
| 10% | sqlite-vec (vec0 metadata, exact) | 124.413 | 130.443 | 8 | 1.000 | 1.000 | R3 |
| 25% | Chroma 1.5 HNSW (where) | 345.939 | 358.988 | 3 | 0.999 | 0.990 | R3 |
| 25% | FAISS HNSW + IDSelector (efS=128) | 0.636 | 0.838 | 1,588 | 0.984 | 0.840 | R3 |
| 25% | FAISS HNSW + IDSelector (efS=64) | 0.389 | 0.532 | 2,580 | 0.954 | 0.680 | R3 |
| 25% | FAISS IndexFlatIP + IDSelector (1T) | 2.493 | 4.916 | 383 | 1.000 | 1.000 | R3 |
| 25% | LanceDB Flat (SQL prefilter) | 32.383 | 39.361 | 30 | 1.000 | 1.000 | R3 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | 19.216 | 21.827 | 52 | 0.999 | 0.990 | R3 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | 2.899 | 6.152 | 329 | 0.999 | 0.990 | R3 |
| 25% | Qdrant 1.20 exact=True (FP32) | 13.029 | 14.152 | 76 | 1.000 | 1.000 | R3 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 0.680 | 0.853 | 1,460 | 0.998 | 0.980 | R3 |
| 25% | Qdrant Edge exact (FP32) | 4.782 | 6.010 | 207 | 1.000 | 1.000 | R3 |
| 25% | System-X VerifiedStore (1T) | 1.215 | 1.819 | 806 | 0.998 | 0.980 | R9 |
| 25% | pgvector HNSW (efS=128, iterative) | 3.189 | 4.584 | 309 | 0.999 | 0.990 | R3 |
| 25% | pgvector exact (FP32) | 24.595 | 27.422 | 40 | 1.000 | 1.000 | R3 |
| 25% | sqlite-vec (vec0 metadata, exact) | 132.035 | 134.454 | 8 | 1.000 | 1.000 | R3 |
| 50% | Chroma 1.5 HNSW (where) | 424.836 | 436.997 | 2 | 0.998 | 0.980 | R3 |
| 50% | FAISS HNSW + IDSelector (efS=128) | 0.634 | 0.842 | 1,553 | 0.992 | 0.920 | R3 |
| 50% | FAISS HNSW + IDSelector (efS=64) | 0.389 | 0.555 | 2,560 | 0.981 | 0.870 | R3 |
| 50% | FAISS IndexFlatIP + IDSelector (1T) | 9.475 | 10.172 | 105 | 1.000 | 1.000 | R3 |
| 50% | LanceDB Flat (SQL prefilter) | 58.508 | 64.780 | 17 | 1.000 | 1.000 | R3 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | 15.005 | 16.784 | 67 | 0.996 | 0.960 | R3 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | 3.326 | 7.661 | 290 | 0.997 | 0.980 | R3 |
| 50% | Qdrant 1.20 exact=True (FP32) | 20.672 | 22.838 | 48 | 1.000 | 1.000 | R3 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 0.859 | 1.092 | 1,158 | 1.000 | 1.000 | R3 |
| 50% | Qdrant Edge exact (FP32) | 15.706 | 16.936 | 63 | 1.000 | 1.000 | R3 |
| 50% | System-X VerifiedStore (1T) | 2.245 | 2.558 | 442 | 0.998 | 0.980 | R9 |
| 50% | pgvector HNSW (efS=128, iterative) | 3.134 | 4.688 | 314 | 0.998 | 0.980 | R3 |
| 50% | pgvector exact (FP32) | 65.016 | 68.350 | 15 | 1.000 | 1.000 | R3 |
| 50% | sqlite-vec (vec0 metadata, exact) | 143.438 | 148.793 | 7 | 1.000 | 1.000 | R3 |
| 100% | Chroma 1.5 HNSW (where) | 1.728 | 2.246 | 574 | 0.996 | 0.960 | R3 |
| 100% | FAISS HNSW + IDSelector (efS=128) | 0.573 | 0.797 | 1,688 | 0.998 | 0.980 | R3 |
| 100% | FAISS HNSW + IDSelector (efS=64) | 0.354 | 0.487 | 2,799 | 0.988 | 0.920 | R3 |
| 100% | FAISS IndexFlatIP + IDSelector (1T) | 20.231 | 22.376 | 49 | 1.000 | 1.000 | R3 |
| 100% | LanceDB Flat (SQL prefilter) | 322.921 | 344.860 | 3 | 1.000 | 1.000 | R3 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | 7.422 | 8.980 | 134 | 0.997 | 0.970 | R3 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | 3.271 | 5.587 | 304 | 0.998 | 0.980 | R3 |
| 100% | Qdrant 1.20 exact=True (FP32) | 26.463 | 29.081 | 38 | 1.000 | 1.000 | R3 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 0.593 | 0.754 | 1,689 | 1.000 | 1.000 | R3 |
| 100% | Qdrant Edge exact (FP32) | 24.743 | 27.410 | 40 | 1.000 | 1.000 | R3 |
| 100% | System-X VerifiedStore (1T) | 3.918 | 5.068 | 251 | 1.000 | 1.000 | R9 |
| 100% | pgvector HNSW (efS=128, iterative) | 3.086 | 4.503 | 322 | 0.999 | 0.990 | R3 |
| 100% | pgvector exact (FP32) | 76.578 | 79.336 | 13 | 1.000 | 1.000 | R3 |
| 100% | sqlite-vec (vec0 metadata, exact) | 110.466 | 116.966 | 9 | 1.000 | 1.000 | R3 |

#### Cold-Start & RSS (mmap)

> **Mixed runs:** rows stitched across R3, R9.

| Corpus | Engine | Load ms | First Q ms | RSS Load MB | RSS Query MB | Cache | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | System-X_index_mmap | 52.85 | 14.40 | 174.8 | 307.7 | warm page cache | R9 |
| 100k_1536d | System-X_store_mmap | 64.32 | 14.63 | 188.8 | 308.4 | warm page cache | R9 |
| 100k_1536d | chromadb | 61.57 | 442.75 | 16.3 | 675.3 | warm page cache | R3 |
| 100k_1536d | faiss_mmap | 348.28 | 41.06 | 615.0 | 0.4 | warm page cache | R3 |
| 100k_1536d | faiss_ram | 346.42 | 43.49 | 615.0 | 0.4 | warm page cache | R3 |
| 100k_1536d | lancedb | 2.09 | 1166.21 | 14.1 | 889.6 | warm page cache | R3 |
| 100k_384d | System-X_index_mmap | 17.04 | 3.60 | 45.2 | 77.5 | warm page cache | R9 |
| 100k_384d | System-X_store_mmap | 27.96 | 3.72 | 59.2 | 78.1 | warm page cache | R9 |
| 100k_384d | chromadb | 62.14 | 172.26 | 16.3 | 214.2 | warm page cache | R3 |
| 100k_384d | faiss_mmap | 88.46 | 10.32 | 154.2 | 0.4 | warm page cache | R3 |
| 100k_384d | faiss_ram | 87.56 | 10.40 | 154.2 | 0.4 | warm page cache | R3 |
| 100k_384d | lancedb | 2.06 | 242.55 | 14.1 | 416.7 | warm page cache | R3 |
| 1M_128d_sift | System-X_store_mmap | 173.80 | 16.97 | 294.4 | 266.2 | warm page cache | R9 |
| 1M_128d_sift | faiss_mmap | 284.39 | 40.26 | 512.6 | 0.5 | warm page cache | R3 |
| 1M_128d_sift | faiss_ram | 282.16 | 42.26 | 512.6 | 0.5 | warm page cache | R3 |
| 1M_128d_sift | lancedb | 2.66 | 1244.67 | 14.2 | 806.6 | warm page cache | R3 |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- |
| System-X (batched) | 94.4 | 0.997 | 0.011 | 0.011 | 0.003 |
| System-X (every_op) | 95.3 | 1.006 | 1.089 | 1.039 | 0.993 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Chroma 1.5 delete | 7.57 | 9.88 | 129.5 |
| FAISS HNSW delete (full rebuild) | 4192.50 | 4192.50 | — |
| FAISS IndexIDMap2(FlatIP) delete | 4.42 | 6.42 | 222.3 |
| Qdrant 1.20 delete (gRPC) | 1.22 | 3.65 | 765.9 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.80 | 35.05 | 60.1 | 69 | 99.32% |

#### Dimension Scaling & MMR

| Dim | Padded | RAM MB | FP32 MB | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 32 | 2.6 | 1.2 | 0.123 | 0.152 | 7,905 |
| 31 | 32 | 2.6 | 6.2 | 0.119 | 0.146 | 8,262 |
| 32 | 32 | 2.6 | 6.4 | 0.115 | 0.141 | 8,478 |
| 33 | 64 | 4.4 | 6.6 | 0.196 | 0.226 | 4,973 |
| 384 | 384 | 22.4 | 76.8 | 0.928 | 1.786 | 1,046 |
| 385 | 416 | 24.2 | 77.0 | 0.994 | 1.090 | 996 |
| 1024 | 1024 | 58.4 | 204.8 | 2.449 | 4.593 | 398 |
| 1536 | 1536 | 87.2 | 307.2 | 4.136 | 7.832 | 235 |
| 3072 | 3072 | 173.6 | 614.4 | 14.536 | 24.294 | 64 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 2.815 | 3.024 | 354 |
| rust_search_mmr | 2.021 | 3.907 | 482 |

#### Sparse & Hybrid (RRF)

> **Mixed runs:** rows stitched across R3, R9.

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 12.07 | 1.714 | 2.161 | 0.849 | 0.4005 | R3 |
| fiqa | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 12.07 | 8.848 | 9.896 | 0.971 | 0.4070 | R3 |
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 1T | 6.77 | 0.791 | 1.122 | 0.864 | 0.4010 | R3 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 1T | 6.77 | 7.337 | 8.539 | 0.975 | 0.4054 | R3 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.41 | 1.720 | 2.026 | 0.978 | 0.4075 | R9 |
| fiqa | sparse | Qdrant 1.20 sparse (inverted index) | srv | 12.07 | 1.104 | 1.493 | 1.000 | 0.3478 | R3 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 1T | 6.77 | 0.471 | 0.769 | 1.000 | 0.3478 | R3 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.41 | 0.330 | 0.541 | 0.992 | 0.3478 | R9 |
| scifact | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 0.86 | 1.347 | 1.593 | 0.973 | 0.7200 | R3 |
| scifact | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 0.86 | 1.347 | 1.774 | 0.983 | 0.7188 | R3 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 1T | 0.65 | 0.260 | 0.339 | 0.977 | 0.7229 | R3 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 1T | 0.65 | 0.428 | 0.677 | 0.980 | 0.7256 | R3 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.26 | 0.342 | 0.412 | 0.997 | 0.7193 | R9 |
| scifact | sparse | Qdrant 1.20 sparse (inverted index) | srv | 0.86 | 0.672 | 2.868 | 1.000 | 0.7024 | R3 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 1T | 0.65 | 0.071 | 0.129 | 1.000 | 0.7024 | R3 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.26 | 0.053 | 0.098 | 1.000 | 0.7024 | R9 |

#### Concurrent Async Benchmark

> **Mixed runs:** rows stitched across R3, R9.

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat Max ms | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | System-X (async) (mmap, coal) | 0.41 | 0.44 | 2,427 | 0.990 | 1.30 | R9 |
| 1% | 1 | rig-core InMemory (BF) | 32.58 | 34.15 | 31 | 1.000 | 3263.24 | R3 |
| 1% | 1 | rig-lancedb Flat | 8.40 | 9.64 | 118 | 1.000 | 5.39 | R3 |
| 1% | 1 | rig-lancedb IVF_HNSW_SQ | 3.16 | 4.64 | 306 | 0.900 | 2.42 | R3 |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.26 | 0.32 | 3,766 | 1.000 | 1.20 | R3 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.34 | 0.49 | 2,839 | 1.000 | 1.19 | R3 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.87 | 1.20 | 7,578 | 0.990 | 1.60 | R9 |
| 1% | 8 | rig-core InMemory (BF) | 31.87 | 34.37 | 31 | 1.000 | 3196.25 | R3 |
| 1% | 8 | rig-lancedb Flat | 75.99 | 95.64 | 106 | 1.000 | 9.42 | R3 |
| 1% | 8 | rig-lancedb IVF_HNSW_SQ | 21.21 | 25.87 | 375 | 0.900 | 3.90 | R3 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 1.56 | 3.76 | 4,400 | 1.000 | 1.89 | R3 |
| 1% | 8 | rig-qdrant exact (FP32) | 2.35 | 5.32 | 3,088 | 1.000 | 2.17 | R3 |
| none | 1 | System-X (async) (mmap, coal) | 4.15 | 5.62 | 236 | 1.000 | 2.04 | R9 |
| none | 1 | rig-core InMemory (BF) | 125.03 | 129.43 | 8 | 1.000 | 12471.59 | R3 |
| none | 1 | rig-lancedb Flat | 472.51 | 522.09 | 2 | 1.000 | 136.62 | R3 |
| none | 1 | rig-lancedb IVF_HNSW_SQ | 4.58 | 36.90 | 144 | 0.820 | 9.32 | R3 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.76 | 0.98 | 1,323 | 0.990 | 1.48 | R3 |
| none | 1 | rig-qdrant exact (FP32) | 26.07 | 27.86 | 38 | 1.000 | 4.55 | R3 |
| none | 8 | System-X (async) (mmap, coal) | 12.78 | 20.64 | 578 | 1.000 | 1.52 | R9 |
| none | 8 | rig-core InMemory (BF) | 126.05 | 129.53 | 8 | 1.000 | 12582.69 | R3 |
| none | 8 | rig-lancedb Flat | 3977.37 | 4868.41 | 2 | 1.000 | 359.91 | R3 |
| none | 8 | rig-lancedb IVF_HNSW_SQ | 21.05 | 24.34 | 375 | 0.820 | 3.15 | R3 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 5.62 | 9.29 | 1,425 | 0.990 | 2.69 | R3 |
| none | 8 | rig-qdrant exact (FP32) | 208.98 | 239.90 | 38 | 1.000 | 4.41 | R3 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 4.02 | 4.86 | 4.02 | 245.5 | 21.9 | 1.000 |
| arxiv768_100k | 8 | 11.02 | 14.73 | 1.38 | 717.7 | 8.0 | 1.000 |
| arxiv768_1m | 1 | 71.82 | 74.50 | 71.82 | 13.9 | 12.3 | 1.000 |
| arxiv768_1m | 8 | 130.55 | 133.72 | 16.32 | 61.0 | 6.7 | 1.000 |

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.14 | 19.059 | 19.967 | 52 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 76.8 | 0.13 | 2.995 | 3.486 | 330 | 0.9890 | 0.890 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.13 | 3.029 | 3.059 | 330 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.13 | 3.041 | 3.073 | 329 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.45 | 3.762 | 6.518 | 255 | 1.0000 | 1.000 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 588.3 | 20.35 | 1.035 | 1.457 | 955 | 0.9970 | 0.970 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 588.3 | 20.35 | 0.261 | 0.428 | 3,781 | 0.8900 | 0.530 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 588.3 | 20.35 | 0.611 | 0.873 | 1,635 | 0.9860 | 0.890 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 185.6 | 7.63 | 0.346 | 0.485 | 2,861 | 0.8820 | 0.190 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 185.6 | 7.63 | 0.081 | 0.143 | 12,200 | 0.8330 | 0.150 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 185.6 | 7.63 | 0.205 | 0.291 | 4,855 | 0.8810 | 0.180 | No (ANN) | R6(!) |
| FAISS IndexFlatIP (FP32) | 4T | 307.2 | 0.14 | 9.789 | 10.271 | 102 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 4T | 76.8 | 0.13 | 2.993 | 3.473 | 330 | 0.9890 | 0.890 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 76.8 | 0.13 | 3.031 | 3.165 | 328 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 76.8 | 0.13 | 3.044 | 3.191 | 327 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 384.0 | 8.56 | 0.260 | 0.328 | 3,821 | 0.9980 | 0.980 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 384.0 | 8.56 | 0.289 | 0.420 | 3,456 | 0.9590 | 0.610 | No (ANN+INT8) | R6(!) |
| Qdrant Edge exact (FP32) | 4T | 384.0 | 8.56 | 23.530 | 24.726 | 42 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.45 | 1.115 | 1.729 | 846 | 1.0000 | 1.000 | Formal exact | R9 |
| System-X VerifiedStore (cosine, mmap) | 4T | 88.0 | 0.94 | 1.076 | 1.741 | 867 | 1.0000 | 1.000 | Formal exact | R9 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 384.0 | 11.78 | 0.649 | 0.759 | 1,532 | 0.9940 | 0.970 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 384.0 | 11.78 | 0.684 | 0.875 | 1,448 | 0.9600 | 0.650 | No (ANN+INT8) | R6(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 384.0 | 11.78 | 24.269 | 25.968 | 41 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| pgvector HNSW (m=32, efS=128) | srv | 822.0 | 36.00 | 23.792 | 30.555 | 41 | 1.0000 | 1.000 | No (ANN) | R6(!) |
| pgvector HNSW (m=32, efS=64) | srv | 822.0 | 36.00 | 23.381 | 24.737 | 43 | 1.0000 | 1.000 | No (ANN) | R6(!) |
| pgvector exact (seq scan) | srv | 307.2 | 1.65 | 23.895 | 26.995 | 42 | 1.0000 | 1.000 | Exact FP32 | R6(!) |

**arxiv_1m_768d**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 1.37 | 200.683 | 201.926 | 5 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 1.28 | 117.716 | 119.607 | 8 | 0.9820 | 0.825 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 1.28 | 117.798 | 118.925 | 8 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 1.28 | 117.710 | 119.296 | 8 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 5.89 | 72.685 | 105.050 | 14 | 0.9995 | 0.990 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4823.4 | 437.32 | 1.867 | 2.927 | 524 | 0.9885 | 0.935 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4823.4 | 437.32 | 0.468 | 0.867 | 2,089 | 0.8650 | 0.455 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4823.4 | 437.32 | 1.102 | 1.755 | 884 | 0.9685 | 0.815 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1602.2 | 185.92 | 0.884 | 1.363 | 1,117 | 0.8800 | 0.190 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1602.2 | 185.92 | 0.212 | 0.391 | 4,481 | 0.8210 | 0.135 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1602.2 | 185.92 | 0.520 | 0.806 | 1,902 | 0.8720 | 0.195 | No (ANN) | R6(!) |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 1.37 | 105.306 | 109.662 | 9 | 0.9995 | 0.995 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 4T | 768.0 | 1.28 | 118.181 | 119.853 | 8 | 0.9820 | 0.825 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 768.0 | 1.28 | 117.718 | 120.017 | 8 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 768.0 | 1.28 | 117.594 | 118.727 | 8 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 123.46 | 0.384 | 0.520 | 2,598 | 0.9865 | 0.915 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 3840.0 | 123.46 | 0.397 | 0.625 | 2,458 | 0.9390 | 0.495 | No (ANN+INT8) | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 5.89 | 19.417 | 20.281 | 52 | 0.9995 | 0.990 | Formal exact | R9 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 102.79 | 1.219 | 1.448 | 826 | 0.9940 | 0.945 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 102.79 | 1.212 | 1.490 | 833 | 0.9340 | 0.450 | No (ANN+INT8) | R6(!) |

**dbpedia_100k_1536d**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.27 | 38.550 | 40.839 | 26 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 153.6 | 0.25 | 11.762 | 20.516 | 83 | 0.9940 | 0.940 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.25 | 11.385 | 13.366 | 87 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.25 | 11.279 | 12.393 | 88 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.99 | 13.000 | 15.052 | 76 | 1.0000 | 1.000 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1125.1 | 61.18 | 2.791 | 3.778 | 363 | 0.9930 | 0.950 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1125.1 | 61.18 | 0.624 | 0.911 | 1,655 | 0.8950 | 0.530 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1125.1 | 61.18 | 1.585 | 2.082 | 648 | 0.9800 | 0.870 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 319.8 | 15.82 | 0.751 | 0.993 | 1,341 | 0.9270 | 0.410 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 319.8 | 15.82 | 0.211 | 0.325 | 4,735 | 0.8760 | 0.250 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 319.8 | 15.82 | 0.466 | 0.607 | 2,174 | 0.9160 | 0.370 | No (ANN) | R6(!) |
| FAISS IndexFlatIP (FP32) | 4T | 614.4 | 0.27 | 21.518 | 22.825 | 46 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 4T | 153.6 | 0.25 | 11.545 | 14.638 | 85 | 0.9940 | 0.940 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 153.6 | 0.25 | 12.024 | 12.938 | 83 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 153.6 | 0.25 | 11.666 | 14.897 | 85 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 768.0 | 16.66 | 0.414 | 0.505 | 2,476 | 0.9950 | 0.970 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 768.0 | 16.66 | 0.463 | 0.703 | 2,166 | 0.9790 | 0.810 | No (ANN+INT8) | R6(!) |
| Qdrant Edge exact (FP32) | 4T | 768.0 | 16.66 | 46.396 | 48.012 | 21 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.99 | 3.015 | 3.781 | 324 | 1.0000 | 1.000 | Formal exact | R9 |
| System-X VerifiedStore (cosine, mmap) | 4T | 174.4 | 1.98 | 3.060 | 3.681 | 322 | 1.0000 | 1.000 | Formal exact | R9 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 768.0 | 25.87 | 0.863 | 1.033 | 1,158 | 0.9950 | 0.970 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 768.0 | 25.87 | 0.884 | 1.182 | 1,115 | 0.9740 | 0.760 | No (ANN+INT8) | R6(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 768.0 | 25.87 | 47.647 | 49.495 | 21 | 1.0000 | 1.000 | Exact FP32 | R6(!) |

**dbpedia_500k_1536d**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 1.35 | 197.524 | 198.420 | 5 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 1.33 | 111.849 | 113.985 | 9 | 0.9960 | 0.960 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 1.33 | 111.692 | 112.874 | 9 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 1.33 | 111.947 | 113.046 | 9 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 5.93 | 73.813 | 76.304 | 13 | 0.9995 | 0.995 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4550.8 | 419.91 | 3.336 | 4.782 | 307 | 0.9790 | 0.895 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4550.8 | 419.91 | 0.765 | 1.174 | 1,284 | 0.8810 | 0.480 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4550.8 | 419.91 | 1.950 | 2.904 | 515 | 0.9700 | 0.840 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1329.6 | 157.62 | 1.514 | 2.223 | 677 | 0.9195 | 0.415 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1329.6 | 157.62 | 0.341 | 0.597 | 2,820 | 0.8370 | 0.255 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1329.6 | 157.62 | 0.845 | 1.258 | 1,177 | 0.9125 | 0.400 | No (ANN) | R6(!) |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 1.35 | 106.050 | 153.348 | 9 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 4T | 768.0 | 1.33 | 111.924 | 113.521 | 9 | 0.9960 | 0.960 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 768.0 | 1.33 | 112.134 | 113.517 | 9 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 768.0 | 1.33 | 112.299 | 113.799 | 9 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 325.33 | 0.626 | 0.814 | 1,622 | 0.9875 | 0.920 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 3840.0 | 325.33 | 0.624 | 0.878 | 1,612 | 0.9760 | 0.815 | No (ANN+INT8) | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 5.93 | 19.816 | 33.106 | 49 | 0.9995 | 0.995 | Formal exact | R9 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 83.29 | 1.710 | 1.996 | 601 | 0.9975 | 0.980 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 83.29 | 1.707 | 2.134 | 597 | 0.9850 | 0.855 | No (ANN+INT8) | R6(!) |

**scifact_384d**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.237 | 0.250 | 4,181 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 2.0 | 0.01 | 0.080 | 0.094 | 12,337 | 0.9927 | 0.927 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.01 | 0.101 | 0.125 | 8,973 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.01 | 0.131 | 0.154 | 7,917 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.02 | 0.090 | 0.117 | 10,934 | 0.9990 | 0.983 | Formal exact | R9 |
| System-X VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.04 | 0.101 | 0.131 | 9,778 | 0.9990 | 0.983 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.22 | 0.214 | 0.276 | 4,689 | 0.9980 | 0.983 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.22 | 0.049 | 0.077 | 20,176 | 0.9423 | 0.673 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.22 | 0.128 | 0.178 | 7,793 | 0.9930 | 0.943 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.11 | 0.094 | 0.121 | 10,593 | 0.9307 | 0.430 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.11 | 0.024 | 0.035 | 39,944 | 0.8967 | 0.307 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.11 | 0.068 | 0.096 | 14,630 | 0.9280 | 0.427 | No (ANN) | R6(!) |
| USearch exact f32 | 1T | 8.0 | 0.00 | 0.764 | 0.797 | 1,310 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 10.0 | 0.09 | 0.310 | 0.329 | 3,199 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 10.0 | 0.09 | 0.310 | 0.324 | 3,200 | 1.0000 | 1.000 | No (ANN+INT8) | R6(!) |
| Qdrant Edge exact (FP32) | 4T | 10.0 | 0.09 | 0.311 | 0.330 | 3,176 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 10.0 | 0.14 | 0.632 | 0.723 | 1,602 | 1.0000 | 1.000 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 10.0 | 0.14 | 0.599 | 0.709 | 1,647 | 1.0000 | 1.000 | No (ANN+INT8) | R6(!) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 10.0 | 0.14 | 0.601 | 0.812 | 1,631 | 1.0000 | 1.000 | Exact FP32 | R6(!) |
| pgvector HNSW (m=32, efS=128) | srv | 20.1 | 1.95 | 0.939 | 1.015 | 1,062 | 1.0000 | 1.000 | No (ANN) | R6(!) |
| pgvector HNSW (m=32, efS=64) | srv | 20.1 | 1.95 | 0.940 | 0.984 | 1,062 | 1.0000 | 1.000 | No (ANN) | R6(!) |
| pgvector exact (seq scan) | srv | 8.0 | 0.05 | 0.932 | 1.131 | 1,056 | 1.0000 | 1.000 | Exact FP32 | R6(!) |

**sift_1m_128d_l2**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.23 | 37.849 | 39.576 | 26 | 0.9994 | 0.994 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 1T | 128.0 | 0.22 | 10.711 | 12.997 | 92 | 0.9848 | 0.854 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.22 | 10.746 | 12.994 | 92 | 0.9994 | 0.994 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.22 | 10.709 | 12.813 | 92 | 0.9994 | 0.994 | No (heuristic) | R6(!) |
| System-X VerifiedStore (l2, mmap) | 1T | 156.0 | 2.47 | 14.091 | 15.057 | 71 | 0.9992 | 0.998 | Formal exact | R9 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1065.4 | 84.16 | 0.504 | 0.662 | 2,038 | 0.9918 | 0.932 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1065.4 | 84.16 | 0.116 | 0.178 | 8,559 | 0.8114 | 0.294 | No (ANN) | R6(!) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1065.4 | 84.16 | 0.282 | 0.369 | 3,628 | 0.9684 | 0.782 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 796.9 | 32.67 | 0.190 | 0.246 | 5,367 | 0.9076 | 0.302 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 796.9 | 32.67 | 0.052 | 0.084 | 18,854 | 0.7748 | 0.110 | No (ANN) | R6(!) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 796.9 | 32.67 | 0.116 | 0.159 | 8,702 | 0.8960 | 0.272 | No (ANN) | R6(!) |
| FAISS IndexFlatL2 (FP32) | 4T | 512.0 | 0.23 | 26.140 | 28.281 | 38 | 0.9994 | 0.994 | Exact FP32 | R6(!) |
| FAISS SQ8 (raw INT8) | 4T | 128.0 | 0.22 | 10.903 | 13.291 | 91 | 0.9848 | 0.854 | No | R6(!) |
| FAISS SQ8 + 3x rescore (top-30) | 4T | 128.0 | 0.22 | 10.851 | 14.453 | 91 | 0.9994 | 0.994 | No (heuristic) | R6(!) |
| FAISS SQ8 + 5x rescore (top-50) | 4T | 128.0 | 0.22 | 10.883 | 16.990 | 90 | 0.9994 | 0.994 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 640.0 | 47.77 | 0.175 | 0.207 | 5,797 | 0.9910 | 0.922 | No (heuristic) | R6(!) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 640.0 | 47.77 | 0.192 | 0.272 | 5,191 | 0.9668 | 0.694 | No (ANN+INT8) | R6(!) |
| System-X VerifiedStore (l2, mmap) | 4T | 156.0 | 2.47 | 3.484 | 4.078 | 285 | 0.9992 | 0.998 | Formal exact | R9 |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 640.0 | 80.38 | 0.568 | 0.697 | 1,756 | 0.9934 | 0.938 | No (heuristic) | R6(!) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 640.0 | 80.38 | 0.602 | 0.850 | 1,613 | 0.9672 | 0.688 | No (ANN+INT8) | R6(!) |
| pgvector HNSW (m=32, efS=128) | srv | 1621.6 | 250.28 | 2.652 | 3.521 | 385 | 0.9970 | 0.972 | No (ANN) | R6(!) |
| pgvector HNSW (m=32, efS=64) | srv | 1621.6 | 250.28 | 1.633 | 2.444 | 624 | 0.9882 | 0.908 | No (ANN) | R6(!) |

#### Early-Termination Head-to-Head

**arxiv_100k_768d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 526.0 | 0.49 | 0.553 | 1.195 | 1,677 | 0.9750 | 0.830 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 526.0 | 0.49 | 1.638 | 5.461 | 523 | 0.9960 | 0.960 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 71.4 | 1.44 | 0.191 | 0.226 | 5,165 | 0.9540 | 0.690 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 71.4 | 1.44 | 0.458 | 0.530 | 2,157 | 0.9730 | 0.800 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 134.2 | 0.50 | 0.229 | 0.377 | 4,189 | 0.9570 | 0.650 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 134.2 | 0.50 | 0.674 | 1.474 | 1,357 | 0.9780 | 0.780 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 154.0 | 0.51 | 0.237 | 0.411 | 4,074 | 0.9140 | 0.490 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 154.0 | 0.51 | 0.263 | 0.495 | 3,639 | 0.9580 | 0.660 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.45 | 3.966 | 6.429 | 246 | 1.0000 | 1.000 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.45 | 1.126 | 1.656 | 836 | 1.0000 | 1.000 | Formal exact |

**arxiv_1m_768d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4249.0 | 7.74 | 1.354 | 2.549 | 718 | 0.9470 | 0.705 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 4249.0 | 7.74 | 18.597 | 42.700 | 50 | 0.9925 | 0.930 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 556.9 | 17.36 | 0.674 | 0.776 | 1,474 | 0.9235 | 0.530 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/4000, exh) | 1T | 556.9 | 17.36 | 4.420 | 5.924 | 222 | 0.9580 | 0.695 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1082.5 | 7.83 | 0.817 | 1.231 | 1,211 | 0.9310 | 0.565 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 1082.5 | 7.83 | 5.686 | 13.526 | 161 | 0.9725 | 0.740 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1132.3 | 7.71 | 0.434 | 0.814 | 2,231 | 0.9030 | 0.475 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1132.3 | 7.71 | 0.544 | 0.991 | 1,759 | 0.9310 | 0.565 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 6.39 | 72.086 | 75.383 | 14 | 0.9995 | 0.995 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 6.39 | 19.495 | 20.782 | 51 | 0.9995 | 0.995 | Formal exact |

**dbpedia_100k_1536d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 1073.8 | 0.94 | 0.970 | 2.074 | 996 | 0.9690 | 0.770 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 1073.8 | 0.94 | 3.017 | 9.751 | 283 | 0.9970 | 0.970 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 147.9 | 3.95 | 0.555 | 0.653 | 1,803 | 0.9500 | 0.610 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 147.9 | 3.95 | 0.865 | 1.166 | 1,111 | 0.9770 | 0.770 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 272.7 | 0.99 | 0.396 | 0.753 | 2,395 | 0.9620 | 0.700 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 272.7 | 0.99 | 1.113 | 2.529 | 844 | 0.9880 | 0.880 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 312.2 | 0.97 | 0.390 | 0.668 | 2,490 | 0.9230 | 0.540 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 312.2 | 0.97 | 0.451 | 0.805 | 2,132 | 0.9590 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.98 | 13.265 | 14.699 | 74 | 1.0000 | 1.000 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.98 | 3.120 | 3.788 | 320 | 1.0000 | 1.000 | Formal exact |

**dbpedia_500k_1536d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4989.3 | 6.14 | 1.641 | 3.163 | 578 | 0.9390 | 0.650 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/2829, exh) | 1T | 4989.3 | 6.14 | 19.213 | 36.670 | 50 | 0.9980 | 0.980 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 660.0 | 17.27 | 1.142 | 1.358 | 867 | 0.9180 | 0.505 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/2829, exh) | 1T | 660.0 | 17.27 | 3.131 | 5.188 | 302 | 0.9785 | 0.805 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1266.4 | 6.17 | 0.992 | 1.519 | 982 | 0.9350 | 0.615 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/2829, exh) | 1T | 1266.4 | 6.17 | 5.004 | 10.246 | 186 | 0.9910 | 0.910 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1350.2 | 6.21 | 0.557 | 0.959 | 1,778 | 0.8875 | 0.465 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1350.2 | 6.21 | 0.708 | 1.244 | 1,352 | 0.9330 | 0.620 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 6.35 | 73.856 | 85.826 | 13 | 0.9995 | 0.995 | Formal exact |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 6.35 | 19.847 | 20.674 | 50 | 0.9995 | 0.995 | Formal exact |

**scifact_384d**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 57.1 | 0.03 | 0.143 | 0.205 | 6,988 | 0.9910 | 0.930 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/144, exh) | 1T | 57.1 | 0.03 | 0.261 | 0.400 | 3,849 | 0.9983 | 0.983 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 8.1 | 0.42 | 0.036 | 0.056 | 27,293 | 0.9447 | 0.537 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/144, exh) | 1T | 8.1 | 0.42 | 0.048 | 0.075 | 19,975 | 0.9490 | 0.557 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 14.6 | 0.02 | 0.052 | 0.083 | 19,219 | 0.9760 | 0.780 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/144, exh) | 1T | 14.6 | 0.02 | 0.082 | 0.152 | 11,916 | 0.9830 | 0.830 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 19.4 | 0.02 | 0.039 | 0.065 | 25,635 | 0.9367 | 0.600 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 19.4 | 0.02 | 0.056 | 0.087 | 17,714 | 0.9517 | 0.657 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.02 | 0.091 | 0.118 | 10,854 | 0.9990 | 0.990 | Formal exact |

**sift_1m_128d_l2**

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Recall | ExSet | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 694.3 | 2.04 | 0.532 | 0.766 | 1,889 | 0.9578 | 0.716 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 694.3 | 2.04 | 7.627 | 12.992 | 126 | 0.9984 | 0.986 | Prob (ADSampling) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 185.9 | 2.10 | 0.246 | 0.314 | 4,108 | 0.9358 | 0.518 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 185.9 | 2.10 | 2.598 | 4.443 | 365 | 0.9688 | 0.696 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 194.3 | 2.07 | 0.151 | 0.209 | 6,574 | 0.8790 | 0.354 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 194.3 | 2.07 | 0.202 | 0.290 | 4,940 | 0.9358 | 0.518 | No (IVF2-SQ8) |
| System-X VerifiedStore (ord, mmap) | 1T | 156.0 | 2.43 | 12.888 | 17.349 | 77 | 0.9992 | 0.992 | Formal exact |
| System-X VerifiedStore (ord, mmap) | 4T | 156.0 | 2.43 | 3.271 | 3.837 | 303 | 0.9992 | 0.992 | Formal exact |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.331 | 0.385 | 0.333 | 3,007 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 0.713 | 0.760 | 0.090 | 11,150 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 22.287 | 22.356 | 0.087 | 11,483 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.481 | 0.648 | 0.491 | 2,038 | 0.080 | R6(!) |
| FAISS HNSW efS128 | 8 | 1.074 | 1.292 | 0.135 | 7,412 | 0.080 | R6(!) |
| FAISS HNSW efS128 | 256 | 31.003 | 31.164 | 0.121 | 8,283 | 0.080 | R6(!) |
| PDX IVF F32 all probes | 1 | 0.271 | 0.388 | 0.277 | 3,605 | 0.990 | R6(!) |
| PDX IVF F32 all probes | 8 | 2.230 | 2.745 | 0.287 | 3,480 | 0.990 | R6(!) |
| PDX IVF F32 all probes | 256 | 69.605 | 69.743 | 0.272 | 3,681 | 0.990 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 0.227 | 0.303 | 0.232 | 4,306 | 0.850 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 1.820 | 1.912 | 0.226 | 4,420 | 0.850 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 58.585 | 59.454 | 0.229 | 4,371 | 0.850 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.090 | 0.100 | 0.091 | 11,003 | 1.000 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.446 | 0.470 | 0.056 | 17,930 | 1.000 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 12.516 | 12.863 | 0.049 | 20,375 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 0.164 | 0.178 | 0.166 | 6,022 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 0.698 | 0.741 | 0.088 | 11,413 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 19.825 | 20.006 | 0.078 | 12,897 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.550 | 0.741 | 0.554 | 1,806 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 2.756 | 3.298 | 0.346 | 2,890 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 71.972 | 99.676 | 0.307 | 3,260 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 0.679 | 3.117 | 0.792 | 1,263 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 2.994 | 3.221 | 0.374 | 2,672 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 77.266 | 108.786 | 0.330 | 3,028 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 0.359 | 0.396 | 0.362 | 2,761 | 0.990 | R9 |
| System-X VerifiedStore (mmap) | 8 | 0.609 | 0.790 | 0.077 | 12,985 | 0.990 | R9 |
| System-X VerifiedStore (mmap) | 256 | 10.050 | 10.593 | 0.040 | 25,237 | 0.990 | R9 |

**arxiv768_100k — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 0.282 | 0.292 | 0.278 | 3,598 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 0.596 | 0.632 | 0.075 | 13,376 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 18.430 | 18.500 | 0.072 | 13,883 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.477 | 0.648 | 0.486 | 2,057 | 0.110 | R6(!) |
| FAISS HNSW efS128 | 8 | 1.060 | 1.307 | 0.136 | 7,354 | 0.110 | R6(!) |
| FAISS HNSW efS128 | 256 | 30.654 | 30.882 | 0.120 | 8,357 | 0.110 | R6(!) |
| PDX IVF F32 all probes | 1 | 0.270 | 0.389 | 0.276 | 3,618 | 1.000 | R6(!) |
| PDX IVF F32 all probes | 8 | 2.160 | 2.335 | 0.271 | 3,687 | 1.000 | R6(!) |
| PDX IVF F32 all probes | 256 | 68.082 | 69.767 | 0.266 | 3,756 | 1.000 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 0.221 | 0.291 | 0.224 | 4,457 | 0.920 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 1.751 | 1.878 | 0.219 | 4,564 | 0.920 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 55.351 | 60.341 | 0.220 | 4,537 | 0.920 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.079 | 0.087 | 0.080 | 12,539 | 1.000 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 0.366 | 0.399 | 0.046 | 21,797 | 1.000 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 11.029 | 11.178 | 0.043 | 23,427 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 0.138 | 0.149 | 0.138 | 7,222 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 0.657 | 0.709 | 0.082 | 12,167 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 19.683 | 19.715 | 0.077 | 13,039 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.504 | 0.654 | 0.511 | 1,956 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 2.655 | 2.931 | 0.332 | 3,008 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 71.358 | 103.400 | 0.309 | 3,236 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 0.656 | 0.906 | 0.655 | 1,526 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 2.951 | 3.651 | 0.373 | 2,684 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 75.722 | 106.389 | 0.323 | 3,093 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 0.065 | 0.086 | 0.066 | 15,136 | 1.000 | R9 |
| System-X VerifiedStore (mmap) | 8 | 0.327 | 0.414 | 0.042 | 23,662 | 1.000 | R9 |
| System-X VerifiedStore (mmap) | 256 | 9.154 | 9.220 | 0.036 | 27,970 | 1.000 | R9 |

**arxiv768_100k — filter: `none`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 9.634 | 11.586 | 9.721 | 103 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 15.394 | 17.122 | 1.930 | 518 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 235.063 | 239.085 | 0.920 | 1,087 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.469 | 0.632 | 0.477 | 2,095 | 0.980 | R6(!) |
| FAISS HNSW efS128 | 8 | 1.055 | 1.281 | 0.133 | 7,524 | 0.980 | R6(!) |
| FAISS HNSW efS128 | 256 | 29.842 | 30.279 | 0.117 | 8,548 | 0.980 | R6(!) |
| PDX IVF F32 all probes | 1 | 1.245 | 3.942 | 1.385 | 722 | 0.960 | R6(!) |
| PDX IVF F32 all probes | 8 | 10.843 | 15.645 | 1.389 | 720 | 0.960 | R6(!) |
| PDX IVF F32 all probes | 256 | 353.634 | 360.708 | 1.382 | 723 | 0.960 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 0.515 | 1.034 | 0.537 | 1,861 | 0.780 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 4.248 | 5.207 | 0.531 | 1,882 | 0.780 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 135.937 | 137.292 | 0.531 | 1,885 | 0.780 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.541 | 0.743 | 0.541 | 1,850 | 0.990 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 4.098 | 5.335 | 0.515 | 1,941 | 0.990 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 129.171 | 130.483 | 0.506 | 1,978 | 0.990 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 21.854 | 24.357 | 22.060 | 45 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 60.219 | 63.499 | 7.543 | 133 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 1410.119 | 1412.586 | 5.510 | 181 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.070 | 1.278 | 1.070 | 934 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 5.934 | 6.845 | 0.751 | 1,331 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 107.220 | 133.715 | 0.438 | 2,283 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 22.974 | 26.440 | 23.261 | 43 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 61.272 | 64.632 | 7.693 | 130 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 481.375 | 513.099 | 1.909 | 524 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 1.107 | 1.420 | 1.128 | 887 | 1.000 | R9 |
| System-X VerifiedStore (mmap) | 8 | 3.056 | 3.952 | 0.388 | 2,577 | 1.000 | R9 |
| System-X VerifiedStore (mmap) | 256 | 86.251 | 86.382 | 0.337 | 2,971 | 1.000 | R9 |
| USearch HNSW f32 efS128 | 1 | 0.911 | 1.311 | 0.925 | 1,081 | 0.950 | R6(!) |
| USearch HNSW f32 efS128 | 8 | 2.082 | 2.603 | 0.266 | 3,757 | 0.950 | R6(!) |
| USearch HNSW f32 efS128 | 256 | 59.688 | 60.964 | 0.234 | 4,272 | 0.950 | R6(!) |

**arxiv768_1m — filter: `1%`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 3.348 | 3.489 | 3.354 | 298 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 7.389 | 7.840 | 0.927 | 1,079 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 236.753 | 237.333 | 0.925 | 1,081 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.776 | 1.121 | 0.777 | 1,287 | 0.046 | R6(!) |
| FAISS HNSW efS128 | 8 | 1.805 | 2.205 | 0.229 | 4,372 | 0.046 | R6(!) |
| FAISS HNSW efS128 | 256 | 50.590 | 52.112 | 0.198 | 5,042 | 0.046 | R6(!) |
| PDX IVF F32 all probes | 1 | 1.852 | 2.609 | 1.892 | 529 | 0.967 | R6(!) |
| PDX IVF F32 all probes | 8 | 14.994 | 16.473 | 1.887 | 530 | 0.967 | R6(!) |
| PDX IVF F32 all probes | 256 | 485.689 | 489.676 | 1.893 | 528 | 0.967 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 1.638 | 2.132 | 1.663 | 601 | 0.821 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 13.072 | 14.141 | 1.643 | 609 | 0.821 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 422.323 | 424.318 | 1.651 | 606 | 0.821 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.420 | 0.493 | 0.417 | 2,401 | 0.995 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 3.155 | 3.391 | 0.393 | 2,543 | 0.995 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 100.872 | 102.928 | 0.395 | 2,530 | 0.995 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 1.485 | 1.645 | 1.423 | 703 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 5.388 | 5.725 | 0.676 | 1,479 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 148.871 | 149.803 | 0.582 | 1,718 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 1.006 | 1.267 | 1.020 | 980 | 0.998 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 4.370 | 5.009 | 0.549 | 1,821 | 0.998 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 130.404 | 180.637 | 0.555 | 1,802 | 0.998 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 2.443 | 5.503 | 2.596 | 385 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 4.590 | 5.984 | 0.580 | 1,725 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 129.628 | 177.065 | 0.544 | 1,839 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 1.332 | 2.456 | 1.419 | 705 | 0.987 | R9 |
| System-X VerifiedStore (mmap) | 8 | 1.901 | 2.689 | 0.249 | 4,023 | 0.987 | R9 |
| System-X VerifiedStore (mmap) | 256 | 22.692 | 23.248 | 0.088 | 11,320 | 0.987 | R9 |

**arxiv768_1m — filter: `1% clustered`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 2.660 | 2.840 | 2.674 | 374 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 5.805 | 6.020 | 0.727 | 1,375 | 1.000 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 184.443 | 184.717 | 0.721 | 1,388 | 1.000 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.785 | 1.127 | 0.787 | 1,270 | 0.039 | R6(!) |
| FAISS HNSW efS128 | 8 | 1.814 | 3.142 | 0.233 | 4,283 | 0.039 | R6(!) |
| FAISS HNSW efS128 | 256 | 51.152 | 52.282 | 0.200 | 5,006 | 0.039 | R6(!) |
| PDX IVF F32 all probes | 1 | 1.691 | 2.299 | 1.722 | 581 | 0.966 | R6(!) |
| PDX IVF F32 all probes | 8 | 13.593 | 15.196 | 1.710 | 585 | 0.966 | R6(!) |
| PDX IVF F32 all probes | 256 | 438.018 | 441.807 | 1.713 | 584 | 0.966 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 1.500 | 1.938 | 1.522 | 657 | 0.812 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 11.994 | 14.890 | 1.528 | 655 | 0.812 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 392.696 | 394.730 | 1.535 | 651 | 0.812 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.413 | 0.479 | 0.411 | 2,433 | 0.999 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 3.126 | 3.859 | 0.394 | 2,540 | 0.999 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 100.184 | 103.492 | 0.393 | 2,542 | 0.999 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 0.980 | 1.208 | 0.994 | 1,006 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 4.958 | 5.755 | 0.623 | 1,605 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 145.234 | 146.690 | 0.568 | 1,759 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 0.947 | 1.263 | 0.966 | 1,036 | 0.999 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 4.638 | 5.685 | 0.587 | 1,703 | 0.999 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 138.279 | 188.229 | 0.587 | 1,704 | 0.999 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 1.559 | 3.290 | 1.639 | 610 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 7.125 | 8.384 | 0.898 | 1,114 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 209.476 | 250.146 | 0.854 | 1,171 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 0.235 | 0.307 | 0.238 | 4,195 | 0.992 | R9 |
| System-X VerifiedStore (mmap) | 8 | 0.787 | 1.067 | 0.101 | 9,907 | 0.992 | R9 |
| System-X VerifiedStore (mmap) | 256 | 19.415 | 20.221 | 0.076 | 13,114 | 0.992 | R9 |

**arxiv768_1m — filter: `none`**

> **Mixed runs:** rows stitched across R6(!), R9.

| Engine | Q | Batch p50 ms | Batch p99 ms | ms/q | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | 104.445 | 108.668 | 104.779 | 10 | 0.999 | R6(!) |
| FAISS Flat (exact FP32) | 8 | 161.162 | 167.430 | 20.240 | 49 | 0.999 | R6(!) |
| FAISS Flat (exact FP32) | 256 | 2340.367 | 2341.795 | 9.142 | 109 | 0.999 | R6(!) |
| FAISS HNSW efS128 | 1 | 0.747 | 1.085 | 0.749 | 1,335 | 0.926 | R6(!) |
| FAISS HNSW efS128 | 8 | 1.742 | 2.089 | 0.218 | 4,580 | 0.926 | R6(!) |
| FAISS HNSW efS128 | 256 | 49.259 | 49.862 | 0.193 | 5,193 | 0.926 | R6(!) |
| PDX IVF F32 all probes | 1 | 14.905 | 43.333 | 16.409 | 61 | 0.970 | R6(!) |
| PDX IVF F32 all probes | 8 | 126.632 | 200.454 | 16.400 | 61 | 0.970 | R6(!) |
| PDX IVF F32 all probes | 256 | 4204.213 | 4325.190 | 16.384 | 61 | 0.970 | R6(!) |
| PDX IVF SQ8 all probes | 1 | 4.109 | 11.172 | 4.507 | 222 | 0.792 | R6(!) |
| PDX IVF SQ8 all probes | 8 | 35.708 | 50.736 | 4.506 | 222 | 0.792 | R6(!) |
| PDX IVF SQ8 all probes | 256 | 1170.813 | 1178.974 | 4.519 | 221 | 0.792 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 1 | 0.893 | 1.066 | 0.891 | 1,122 | 0.958 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 8 | 6.599 | 7.363 | 0.824 | 1,213 | 0.958 | R6(!) |
| Qdrant Edge HNSW+INT8 3x | 256 | 212.874 | 214.984 | 0.829 | 1,207 | 0.958 | R6(!) |
| Qdrant Edge exact (FP32) | 1 | 244.858 | 251.105 | 251.366 | 4 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 8 | 627.439 | 639.408 | 78.480 | 13 | 1.000 | R6(!) |
| Qdrant Edge exact (FP32) | 256 | 14081.473 | 14114.194 | 55.014 | 18 | 1.000 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | 2.129 | 2.665 | 2.096 | 477 | 0.990 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | 10.752 | 12.902 | 1.327 | 753 | 0.990 | R6(!) |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | 285.633 | 327.728 | 1.155 | 866 | 0.990 | R6(!) |
| Qdrant exact (FP32, gRPC) | 1 | 92.254 | 97.203 | 92.464 | 11 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 8 | 211.176 | 218.470 | 26.463 | 38 | 1.000 | R6(!) |
| Qdrant exact (FP32, gRPC) | 256 | 4625.794 | 4668.925 | 18.098 | 55 | 1.000 | R6(!) |
| System-X VerifiedStore (mmap) | 1 | 19.600 | 21.553 | 19.712 | 51 | 0.989 | R9 |
| System-X VerifiedStore (mmap) | 8 | 35.803 | 52.170 | 4.556 | 219 | 0.989 | R9 |
| System-X VerifiedStore (mmap) | 256 | 673.414 | 680.521 | 2.635 | 380 | 0.989 | R9 |
| USearch HNSW f32 efS128 | 1 | 1.680 | 2.567 | 1.703 | 587 | 0.936 | R6(!) |
| USearch HNSW f32 efS128 | 8 | 3.991 | 4.871 | 0.501 | 1,994 | 0.936 | R6(!) |
| USearch HNSW f32 efS128 | 256 | 107.942 | 111.704 | 0.423 | 2,364 | 0.936 | R6(!) |

#### Filtered Search (Selectivity Sweep)

> **Mixed runs:** rows stitched across R6(!), R9.

| Selectivity | Engine | Threads | ms/q | QPS | Recall | ExSet | Exact Reads | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.525 | 1,904 | 0.743 | 0.100 | 0.0 | R6(!) |
| 1% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.345 | 2,895 | 0.555 | 0.010 | 0.0 | R6(!) |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.413 | 2,419 | 1.000 | 1.000 | 987.0 | R6(!) |
| 1% | FAISS IndexFlatIP + IDSelector | 4T | 0.411 | 2,435 | 1.000 | 1.000 | 987.0 | R6(!) |
| 1% | LanceDB Flat (prefilter=True) | auto | 7.687 | 130 | 1.000 | 1.000 | 987.0 | R6(!) |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.218 | 311 | 0.004 | 0.000 | 0.0 | R6(!) |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.291 | 304 | 0.947 | 0.690 | 0.0 | R6(!) |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.460 | 2,174 | 1.000 | 1.000 | 0.0 | R6(!) |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.553 | 1,809 | 1.000 | 1.000 | 987.0 | R6(!) |
| 1% | System-X filtered (ord) | 1T | 0.365 | 2,739 | 1.000 | 1.000 | 36.8 | R9 |
| 1% | System-X filtered (ord) | 4T | 0.362 | 2,764 | 1.000 | 1.000 | 36.8 | R9 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.507 | 1,973 | 0.933 | 0.600 | 0.0 | R6(!) |
| 5% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.350 | 2,855 | 0.844 | 0.280 | 0.0 | R6(!) |
| 5% | FAISS IndexFlatIP + IDSelector | 1T | 0.823 | 1,216 | 1.000 | 1.000 | 5110.0 | R6(!) |
| 5% | FAISS IndexFlatIP + IDSelector | 4T | 0.809 | 1,236 | 1.000 | 1.000 | 5110.0 | R6(!) |
| 5% | LanceDB Flat (prefilter=True) | auto | 30.127 | 33 | 1.000 | 1.000 | 5110.0 | R6(!) |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.336 | 300 | 0.053 | 0.000 | 0.0 | R6(!) |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.307 | 302 | 0.948 | 0.660 | 0.0 | R6(!) |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.753 | 1,327 | 1.000 | 1.000 | 0.0 | R6(!) |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 1.178 | 849 | 1.000 | 1.000 | 5110.0 | R6(!) |
| 5% | System-X filtered (ord) | 1T | 1.396 | 717 | 1.000 | 1.000 | 41.7 | R9 |
| 5% | System-X filtered (ord) | 4T | 1.382 | 724 | 1.000 | 1.000 | 41.7 | R9 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.511 | 1,956 | 0.971 | 0.770 | 0.0 | R6(!) |
| 10% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.339 | 2,953 | 0.915 | 0.500 | 0.0 | R6(!) |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 1.460 | 685 | 1.000 | 1.000 | 10127.0 | R6(!) |
| 10% | FAISS IndexFlatIP + IDSelector | 4T | 1.412 | 708 | 1.000 | 1.000 | 10127.0 | R6(!) |
| 10% | LanceDB Flat (prefilter=True) | auto | 55.258 | 18 | 1.000 | 1.000 | 10127.0 | R6(!) |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.363 | 297 | 0.102 | 0.000 | 0.0 | R6(!) |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.203 | 312 | 0.930 | 0.540 | 0.0 | R6(!) |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.734 | 1,362 | 1.000 | 1.000 | 0.0 | R6(!) |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 1.823 | 548 | 1.000 | 1.000 | 10127.0 | R6(!) |
| 10% | System-X filtered (ord) | 1T | 2.180 | 459 | 1.000 | 1.000 | 40.3 | R9 |
| 10% | System-X filtered (ord) | 4T | 0.884 | 1,132 | 1.000 | 1.000 | 40.3 | R9 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.519 | 1,926 | 0.992 | 0.940 | 0.0 | R6(!) |
| 25% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.344 | 2,911 | 0.970 | 0.790 | 0.0 | R6(!) |
| 25% | FAISS IndexFlatIP + IDSelector | 1T | 2.969 | 337 | 1.000 | 1.000 | 25109.0 | R6(!) |
| 25% | FAISS IndexFlatIP + IDSelector | 4T | 2.941 | 340 | 1.000 | 1.000 | 25109.0 | R6(!) |
| 25% | LanceDB Flat (prefilter=True) | auto | 95.037 | 11 | 1.000 | 1.000 | 25109.0 | R6(!) |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.444 | 290 | 0.265 | 0.000 | 0.0 | R6(!) |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.429 | 292 | 0.910 | 0.420 | 0.0 | R6(!) |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.851 | 1,176 | 1.000 | 1.000 | 0.0 | R6(!) |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 4.102 | 244 | 1.000 | 1.000 | 25109.0 | R6(!) |
| 25% | System-X filtered (ord) | 1T | 3.226 | 310 | 0.997 | 0.970 | 38.5 | R9 |
| 25% | System-X filtered (ord) | 4T | 1.170 | 855 | 0.997 | 0.970 | 38.5 | R9 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.534 | 1,873 | 0.994 | 0.940 | 0.0 | R6(!) |
| 50% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.352 | 2,843 | 0.985 | 0.890 | 0.0 | R6(!) |
| 50% | FAISS IndexFlatIP + IDSelector | 1T | 8.305 | 120 | 1.000 | 1.000 | 50059.0 | R6(!) |
| 50% | FAISS IndexFlatIP + IDSelector | 4T | 8.453 | 118 | 1.000 | 1.000 | 50059.0 | R6(!) |
| 50% | LanceDB Flat (prefilter=True) | auto | 96.408 | 10 | 1.000 | 1.000 | 50059.0 | R6(!) |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.481 | 287 | 0.510 | 0.000 | 0.0 | R6(!) |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.939 | 254 | 0.874 | 0.310 | 0.0 | R6(!) |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.874 | 1,144 | 0.998 | 0.980 | 0.0 | R6(!) |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 12.756 | 78 | 1.000 | 1.000 | 50059.0 | R6(!) |
| 50% | System-X filtered (ord) | 1T | 3.832 | 261 | 1.000 | 1.000 | 39.3 | R9 |
| 50% | System-X filtered (ord) | 4T | 1.250 | 800 | 1.000 | 1.000 | 39.3 | R9 |

#### Filter Selectivity Cliff (Systems)

> **Mixed runs:** rows stitched across R3, R9.

| Selectivity | Engine | p50 ms | p99 ms | QPS | Recall | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Chroma 1.5 HNSW (where) | 290.113 | 304.074 | 3 | 1.000 | 1.000 | R3 |
| 0.1% | FAISS HNSW + IDSelector (efS=128) | 0.633 | 0.854 | 1,565 | 0.227 | 0.000 | R3 |
| 0.1% | FAISS HNSW + IDSelector (efS=64) | 0.388 | 0.516 | 2,571 | 0.123 | 0.000 | R3 |
| 0.1% | FAISS IndexFlatIP + IDSelector (1T) | 0.010 | 0.019 | 97,711 | 1.000 | 1.000 | R3 |
| 0.1% | LanceDB Flat (SQL prefilter) | 5.200 | 5.996 | 193 | 1.000 | 1.000 | R3 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | 4.971 | 8.488 | 198 | 0.935 | 0.610 | R3 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.712 | 4.773 | 914 | 1.000 | 1.000 | R3 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | 0.702 | 0.840 | 1,411 | 1.000 | 1.000 | R3 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 0.075 | 0.160 | 12,295 | 1.000 | 1.000 | R3 |
| 0.1% | Qdrant Edge exact (FP32) | 0.074 | 0.108 | 13,257 | 1.000 | 1.000 | R3 |
| 0.1% | System-X VerifiedStore (1T) | 0.065 | 0.131 | 14,175 | 1.000 | 1.000 | R9 |
| 0.1% | System-X VerifiedStore (4T) | 0.062 | 0.089 | 15,523 | 1.000 | 1.000 | R9 |
| 0.1% | pgvector HNSW (efS=128, iterative) | 0.095 | 0.210 | 9,862 | 1.000 | 1.000 | R3 |
| 0.1% | pgvector exact (FP32) | 0.097 | 0.190 | 9,698 | 1.000 | 1.000 | R3 |
| 0.1% | sqlite-vec (vec0 metadata, exact) | 114.768 | 119.298 | 9 | 1.000 | 1.000 | R3 |
| 1% | Chroma 1.5 HNSW (where) | 301.164 | 317.832 | 3 | 1.000 | 1.000 | R3 |
| 1% | FAISS HNSW + IDSelector (efS=128) | 0.646 | 0.868 | 1,548 | 0.749 | 0.090 | R3 |
| 1% | FAISS HNSW + IDSelector (efS=64) | 0.379 | 0.488 | 2,643 | 0.561 | 0.010 | R3 |
| 1% | FAISS IndexFlatIP + IDSelector (1T) | 0.091 | 0.111 | 10,754 | 1.000 | 1.000 | R3 |
| 1% | LanceDB Flat (SQL prefilter) | 6.014 | 6.428 | 168 | 1.000 | 1.000 | R3 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | 5.048 | 5.441 | 200 | 0.977 | 0.850 | R3 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | 0.808 | 2.175 | 1,073 | 1.000 | 1.000 | R3 |
| 1% | Qdrant 1.20 exact=True (FP32) | 0.836 | 1.016 | 1,184 | 1.000 | 1.000 | R3 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 0.141 | 0.160 | 6,952 | 1.000 | 1.000 | R3 |
| 1% | Qdrant Edge exact (FP32) | 0.207 | 0.234 | 4,813 | 1.000 | 1.000 | R3 |
| 1% | System-X VerifiedStore (1T) | 0.159 | 0.204 | 6,119 | 0.998 | 0.980 | R9 |
| 1% | System-X VerifiedStore (4T) | 0.160 | 0.210 | 6,141 | 0.998 | 0.980 | R9 |
| 1% | pgvector HNSW (efS=128, iterative) | 0.572 | 1.136 | 1,737 | 1.000 | 1.000 | R3 |
| 1% | pgvector exact (FP32) | 0.574 | 0.842 | 1,735 | 1.000 | 1.000 | R3 |
| 1% | sqlite-vec (vec0 metadata, exact) | 120.999 | 124.524 | 8 | 1.000 | 1.000 | R3 |
| 5% | Chroma 1.5 HNSW (where) | 299.295 | 310.750 | 3 | 1.000 | 1.000 | R3 |
| 5% | FAISS HNSW + IDSelector (efS=128) | 0.641 | 0.859 | 1,539 | 0.941 | 0.640 | R3 |
| 5% | FAISS HNSW + IDSelector (efS=64) | 0.385 | 0.520 | 2,577 | 0.854 | 0.320 | R3 |
| 5% | FAISS IndexFlatIP + IDSelector (1T) | 0.460 | 0.531 | 2,138 | 1.000 | 1.000 | R3 |
| 5% | LanceDB Flat (SQL prefilter) | 9.536 | 10.334 | 104 | 1.000 | 1.000 | R3 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | 5.320 | 5.676 | 190 | 0.998 | 0.980 | R3 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | 1.357 | 3.880 | 614 | 1.000 | 1.000 | R3 |
| 5% | Qdrant 1.20 exact=True (FP32) | 1.459 | 1.763 | 680 | 1.000 | 1.000 | R3 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 0.487 | 0.605 | 2,039 | 1.000 | 1.000 | R3 |
| 5% | Qdrant Edge exact (FP32) | 0.786 | 0.965 | 1,291 | 1.000 | 1.000 | R3 |
| 5% | System-X VerifiedStore (1T) | 0.364 | 0.410 | 2,731 | 1.000 | 1.000 | R9 |
| 5% | System-X VerifiedStore (4T) | 0.359 | 0.406 | 2,768 | 1.000 | 1.000 | R9 |
| 5% | pgvector HNSW (efS=128, iterative) | 6.213 | 11.231 | 154 | 0.990 | 0.920 | R3 |
| 5% | pgvector exact (FP32) | 2.705 | 3.469 | 362 | 1.000 | 1.000 | R3 |
| 5% | sqlite-vec (vec0 metadata, exact) | 122.162 | 129.173 | 8 | 1.000 | 1.000 | R3 |
| 10% | Chroma 1.5 HNSW (where) | 310.302 | 325.957 | 3 | 1.000 | 1.000 | R3 |
| 10% | FAISS HNSW + IDSelector (efS=128) | 0.632 | 0.847 | 1,562 | 0.981 | 0.840 | R3 |
| 10% | FAISS HNSW + IDSelector (efS=64) | 0.391 | 0.517 | 2,538 | 0.925 | 0.530 | R3 |
| 10% | FAISS IndexFlatIP + IDSelector (1T) | 0.903 | 1.261 | 1,071 | 1.000 | 1.000 | R3 |
| 10% | LanceDB Flat (SQL prefilter) | 12.937 | 14.014 | 77 | 1.000 | 1.000 | R3 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | 12.311 | 15.698 | 84 | 0.995 | 0.950 | R3 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | 1.665 | 3.445 | 548 | 1.000 | 1.000 | R3 |
| 10% | Qdrant 1.20 exact=True (FP32) | 2.343 | 2.846 | 426 | 1.000 | 1.000 | R3 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 0.569 | 0.700 | 1,761 | 1.000 | 1.000 | R3 |
| 10% | Qdrant Edge exact (FP32) | 1.519 | 1.947 | 660 | 1.000 | 1.000 | R3 |
| 10% | System-X VerifiedStore (1T) | 0.557 | 0.602 | 1,784 | 0.999 | 0.990 | R9 |
| 10% | System-X VerifiedStore (4T) | 0.450 | 0.903 | 2,007 | 0.999 | 0.990 | R9 |
| 10% | pgvector HNSW (efS=128, iterative) | 3.923 | 8.155 | 240 | 0.992 | 0.940 | R3 |
| 10% | pgvector exact (FP32) | 7.907 | 9.290 | 125 | 1.000 | 1.000 | R3 |
| 10% | sqlite-vec (vec0 metadata, exact) | 123.749 | 128.648 | 8 | 1.000 | 1.000 | R3 |
| 25% | Chroma 1.5 HNSW (where) | 353.571 | 363.201 | 3 | 0.999 | 0.990 | R3 |
| 25% | FAISS HNSW + IDSelector (efS=128) | 0.650 | 0.874 | 1,498 | 0.984 | 0.840 | R3 |
| 25% | FAISS HNSW + IDSelector (efS=64) | 0.397 | 0.537 | 2,517 | 0.954 | 0.680 | R3 |
| 25% | FAISS IndexFlatIP + IDSelector (1T) | 3.148 | 5.134 | 305 | 1.000 | 1.000 | R3 |
| 25% | LanceDB Flat (SQL prefilter) | 17.004 | 19.541 | 58 | 1.000 | 1.000 | R3 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | 10.905 | 12.986 | 92 | 0.999 | 0.990 | R3 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | 2.589 | 4.463 | 365 | 0.999 | 0.990 | R3 |
| 25% | Qdrant 1.20 exact=True (FP32) | 14.675 | 15.563 | 68 | 1.000 | 1.000 | R3 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 0.735 | 0.928 | 1,341 | 0.998 | 0.980 | R3 |
| 25% | Qdrant Edge exact (FP32) | 6.613 | 7.220 | 151 | 1.000 | 1.000 | R3 |
| 25% | System-X VerifiedStore (1T) | 1.116 | 1.215 | 889 | 0.998 | 0.980 | R9 |
| 25% | System-X VerifiedStore (4T) | 0.565 | 0.834 | 1,725 | 0.998 | 0.980 | R9 |
| 25% | pgvector HNSW (efS=128, iterative) | 3.477 | 5.292 | 278 | 0.999 | 0.990 | R3 |
| 25% | pgvector exact (FP32) | 24.956 | 26.240 | 40 | 1.000 | 1.000 | R3 |
| 25% | sqlite-vec (vec0 metadata, exact) | 131.652 | 134.392 | 8 | 1.000 | 1.000 | R3 |
| 50% | Chroma 1.5 HNSW (where) | 422.555 | 437.079 | 2 | 0.998 | 0.980 | R3 |
| 50% | FAISS HNSW + IDSelector (efS=128) | 0.663 | 0.902 | 1,489 | 0.992 | 0.920 | R3 |
| 50% | FAISS HNSW + IDSelector (efS=64) | 0.416 | 0.563 | 2,399 | 0.981 | 0.870 | R3 |
| 50% | FAISS IndexFlatIP + IDSelector (1T) | 9.880 | 10.621 | 101 | 1.000 | 1.000 | R3 |
| 50% | LanceDB Flat (SQL prefilter) | 29.104 | 41.850 | 33 | 1.000 | 1.000 | R3 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | 9.552 | 11.225 | 105 | 0.996 | 0.960 | R3 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | 3.160 | 5.629 | 308 | 0.997 | 0.980 | R3 |
| 50% | Qdrant 1.20 exact=True (FP32) | 21.826 | 22.864 | 46 | 1.000 | 1.000 | R3 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 0.978 | 1.291 | 1,023 | 1.000 | 1.000 | R3 |
| 50% | Qdrant Edge exact (FP32) | 16.497 | 17.388 | 61 | 1.000 | 1.000 | R3 |
| 50% | System-X VerifiedStore (1T) | 2.057 | 2.709 | 481 | 0.998 | 0.980 | R9 |
| 50% | System-X VerifiedStore (4T) | 0.918 | 1.096 | 1,076 | 0.998 | 0.980 | R9 |
| 50% | pgvector HNSW (efS=128, iterative) | 3.545 | 5.085 | 281 | 0.998 | 0.980 | R3 |
| 50% | pgvector exact (FP32) | 25.599 | 27.629 | 39 | 1.000 | 1.000 | R3 |
| 50% | sqlite-vec (vec0 metadata, exact) | 144.638 | 150.032 | 7 | 1.000 | 1.000 | R3 |
| 100% | Chroma 1.5 HNSW (where) | 1.957 | 2.627 | 511 | 0.996 | 0.960 | R3 |
| 100% | FAISS HNSW + IDSelector (efS=128) | 0.621 | 0.861 | 1,572 | 0.998 | 0.980 | R3 |
| 100% | FAISS HNSW + IDSelector (efS=64) | 0.379 | 0.513 | 2,641 | 0.988 | 0.920 | R3 |
| 100% | FAISS IndexFlatIP + IDSelector (1T) | 20.569 | 21.429 | 48 | 1.000 | 1.000 | R3 |
| 100% | LanceDB Flat (SQL prefilter) | 256.459 | 278.301 | 4 | 1.000 | 1.000 | R3 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | 4.490 | 5.101 | 223 | 0.997 | 0.970 | R3 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | 3.109 | 5.208 | 318 | 0.998 | 0.980 | R3 |
| 100% | Qdrant 1.20 exact=True (FP32) | 27.164 | 28.624 | 37 | 1.000 | 1.000 | R3 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 0.682 | 0.787 | 1,483 | 1.000 | 1.000 | R3 |
| 100% | Qdrant Edge exact (FP32) | 25.490 | 27.512 | 39 | 1.000 | 1.000 | R3 |
| 100% | System-X VerifiedStore (1T) | 3.479 | 4.813 | 283 | 1.000 | 1.000 | R9 |
| 100% | System-X VerifiedStore (4T) | 1.061 | 1.460 | 925 | 1.000 | 1.000 | R9 |
| 100% | pgvector HNSW (efS=128, iterative) | 3.461 | 5.316 | 281 | 0.999 | 0.990 | R3 |
| 100% | pgvector exact (FP32) | 29.505 | 31.144 | 34 | 1.000 | 1.000 | R3 |
| 100% | sqlite-vec (vec0 metadata, exact) | 110.302 | 113.072 | 9 | 1.000 | 1.000 | R3 |

#### Cold-Start & RSS (mmap)

> **Mixed runs:** rows stitched across R3, R9.

| Corpus | Engine | Load ms | First Q ms | RSS Load MB | RSS Query MB | Cache | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | System-X_index_mmap | 51.33 | 4.84 | 174.8 | 308.1 | warm page cache | R9 |
| 100k_1536d | System-X_store_mmap | 62.53 | 5.92 | 188.8 | 308.7 | warm page cache | R9 |
| 100k_1536d | chromadb | 60.99 | 429.54 | 16.3 | 674.6 | warm page cache | R3 |
| 100k_1536d | faiss_mmap | 343.51 | 24.07 | 615.0 | 1.5 | warm page cache | R3 |
| 100k_1536d | faiss_ram | 342.66 | 23.25 | 615.0 | 1.5 | warm page cache | R3 |
| 100k_1536d | lancedb | 2.87 | 657.39 | 14.3 | 1089.6 | warm page cache | R3 |
| 100k_384d | System-X_index_mmap | 16.45 | 1.84 | 45.2 | 77.9 | warm page cache | R9 |
| 100k_384d | System-X_store_mmap | 27.46 | 1.42 | 59.2 | 78.5 | warm page cache | R9 |
| 100k_384d | chromadb | 63.52 | 173.44 | 16.3 | 214.0 | warm page cache | R3 |
| 100k_384d | faiss_mmap | 85.79 | 6.93 | 154.2 | 1.5 | warm page cache | R3 |
| 100k_384d | faiss_ram | 85.00 | 6.86 | 154.2 | 1.5 | warm page cache | R3 |
| 100k_384d | lancedb | 2.95 | 173.82 | 14.3 | 510.7 | warm page cache | R3 |
| 1M_128d_sift | System-X_store_mmap | 173.00 | 5.36 | 294.4 | 266.7 | warm page cache | R9 |
| 1M_128d_sift | faiss_mmap | 277.88 | 30.81 | 512.6 | 5.6 | warm page cache | R3 |
| 1M_128d_sift | faiss_ram | 278.60 | 31.00 | 512.6 | 5.6 | warm page cache | R3 |
| 1M_128d_sift | lancedb | 2.70 | 486.55 | 14.3 | 353.0 | warm page cache | R3 |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- |
| System-X (batched) | 87.5 | 0.351 | 0.011 | 0.011 | 0.003 |
| System-X (every_op) | 88.9 | 0.356 | 1.090 | 1.040 | 1.000 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Chroma 1.5 delete | 8.28 | 10.21 | 120.1 |
| FAISS HNSW delete (full rebuild) | 1217.06 | 1217.06 | — |
| FAISS IndexIDMap2(FlatIP) delete | 5.90 | 7.03 | 167.0 |
| Qdrant 1.20 delete (gRPC) | 1.15 | 5.32 | 683.3 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.80 | 35.05 | 60.1 | 69 | 99.32% |

#### Dimension Scaling & MMR

| Dim | Padded | RAM MB | FP32 MB | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 32 | 2.6 | 1.2 | 0.060 | 0.099 | 16,039 |
| 31 | 32 | 2.6 | 6.2 | 0.054 | 0.085 | 17,194 |
| 32 | 32 | 2.6 | 6.4 | 0.052 | 0.085 | 18,359 |
| 33 | 64 | 4.4 | 6.6 | 0.077 | 0.108 | 12,653 |
| 384 | 384 | 22.4 | 76.8 | 0.313 | 0.564 | 3,083 |
| 385 | 416 | 24.2 | 77.0 | 0.339 | 0.535 | 2,881 |
| 1024 | 1024 | 58.4 | 204.8 | 0.768 | 1.609 | 1,210 |
| 1536 | 1536 | 87.2 | 307.2 | 1.163 | 2.171 | 827 |
| 3072 | 3072 | 173.6 | 614.4 | 4.131 | 5.471 | 238 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 1.592 | 1.798 | 622 |
| rust_search_mmr | 0.787 | 1.259 | 1,242 |

#### Sparse & Hybrid (RRF)

> **Mixed runs:** rows stitched across R3, R9.

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 12.07 | 1.636 | 2.153 | 0.847 | 0.3995 | R3 |
| fiqa | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 12.07 | 9.547 | 10.794 | 0.978 | 0.4071 | R3 |
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 6.77 | 0.870 | 1.233 | 0.866 | 0.4027 | R3 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 6.77 | 8.436 | 9.514 | 0.975 | 0.4057 | R3 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.12 | 1.726 | 1.999 | 0.978 | 0.4075 | R9 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 4T | 2.12 | 1.023 | 1.288 | 0.978 | 0.4075 | R9 |
| fiqa | sparse | Qdrant 1.20 sparse (inverted index) | srv | 12.07 | 1.009 | 1.406 | 1.000 | 0.3478 | R3 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 4T | 6.77 | 0.532 | 0.860 | 1.000 | 0.3478 | R3 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.12 | 0.336 | 0.551 | 0.992 | 0.3478 | R9 |
| scifact | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 0.86 | 1.056 | 1.227 | 0.983 | 0.7209 | R3 |
| scifact | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 0.86 | 1.071 | 1.344 | 0.987 | 0.7228 | R3 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 0.65 | 0.275 | 0.347 | 0.987 | 0.7185 | R3 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 0.65 | 0.461 | 0.548 | 0.987 | 0.7184 | R3 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.23 | 0.322 | 0.398 | 0.997 | 0.7193 | R9 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 4T | 0.23 | 0.315 | 0.379 | 0.997 | 0.7193 | R9 |
| scifact | sparse | Qdrant 1.20 sparse (inverted index) | srv | 0.86 | 0.487 | 0.713 | 1.000 | 0.7024 | R3 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 4T | 0.65 | 0.096 | 0.156 | 1.000 | 0.7024 | R3 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.23 | 0.051 | 0.091 | 1.000 | 0.7024 | R9 |

#### Concurrent Async Benchmark

> **Mixed runs:** rows stitched across R3, R9.

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat Max ms | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | System-X (async) (mmap, coal) | 0.47 | 0.50 | 2,123 | 0.990 | 1.43 | R9 |
| 1% | 1 | rig-core InMemory (BF) | 31.40 | 32.53 | 32 | 1.000 | 1.16 | R3 |
| 1% | 1 | rig-lancedb Flat | 8.13 | 9.10 | 122 | 1.000 | 2.03 | R3 |
| 1% | 1 | rig-lancedb IVF_HNSW_SQ | 2.40 | 2.69 | 418 | 0.900 | 1.95 | R3 |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.29 | 0.40 | 3,328 | 1.000 | 2.00 | R3 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.36 | 0.59 | 2,628 | 1.000 | 1.19 | R3 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.94 | 1.18 | 8,021 | 0.990 | 1.66 | R9 |
| 1% | 8 | rig-core InMemory (BF) | 19.45 | 31.08 | 190 | 1.000 | 485.47 | R3 |
| 1% | 8 | rig-lancedb Flat | 35.35 | 41.17 | 225 | 1.000 | 8.80 | R3 |
| 1% | 8 | rig-lancedb IVF_HNSW_SQ | 7.14 | 11.78 | 1,045 | 0.900 | 3.24 | R3 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.53 | 1.14 | 12,799 | 1.000 | 1.71 | R3 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.78 | 1.59 | 9,455 | 1.000 | 1.66 | R3 |
| none | 1 | System-X (async) (mmap, coal) | 1.12 | 2.01 | 868 | 1.000 | 1.50 | R9 |
| none | 1 | rig-core InMemory (BF) | 121.68 | 124.39 | 8 | 1.000 | 1.27 | R3 |
| none | 1 | rig-lancedb Flat | 250.47 | 263.63 | 4 | 1.000 | 7.43 | R3 |
| none | 1 | rig-lancedb IVF_HNSW_SQ | 2.25 | 14.97 | 339 | 0.820 | 1.96 | R3 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.78 | 1.14 | 1,245 | 0.990 | 1.43 | R3 |
| none | 1 | rig-qdrant exact (FP32) | 25.73 | 26.54 | 39 | 1.000 | 1.78 | R3 |
| none | 8 | System-X (async) (mmap, coal) | 4.69 | 8.79 | 1,520 | 1.000 | 2.67 | R9 |
| none | 8 | rig-core InMemory (BF) | 127.95 | 129.52 | 30 | 1.000 | 3072.72 | R3 |
| none | 8 | rig-lancedb Flat | 1102.90 | 1509.58 | 7 | 1.000 | 200.37 | R3 |
| none | 8 | rig-lancedb IVF_HNSW_SQ | 6.71 | 10.42 | 1,137 | 0.820 | 3.34 | R3 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.47 | 3.38 | 4,634 | 0.990 | 1.43 | R3 |
| none | 8 | rig-qdrant exact (FP32) | 54.37 | 82.15 | 147 | 1.000 | 5.07 | R3 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 1.09 | 1.28 | 1.09 | 911.3 | 81.1 | 1.000 |
| arxiv768_100k | 8 | 2.99 | 3.71 | 0.37 | 2639.8 | 29.5 | 1.000 |
| arxiv768_1m | 1 | 18.90 | 19.83 | 18.90 | 52.9 | 46.6 | 1.000 |
| arxiv768_1m | 8 | 35.53 | 36.45 | 4.44 | 225.0 | 24.8 | 1.000 |

#### Memory Store Integration — Concurrent Churn

> **Mixed runs:** rows stitched across R3, R9.

| Engine | Ops/s | Search p50 | Insert p50 | Update p50 | Delete p50 | Err/Resurr | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 85 | 40.45 | 38.47 | 39.29 | 32.12 | 0/0 | R3 |
| Mem0 FAISS (mutex O(N) rebuild) | 20 | 9.34 | 57.79 | 149.16 | 92.98 | 0/0 | R3 |
| Mem0 Qdrant (server) | 1,497 | 1.59 | 2.75 | 2.87 | 2.78 | 0/0 | R3 |
| System-X (MemStore) (every_op) | 1,552 | 0.47 | 2.99 | 3.48 | 2.85 | 0/0 | R9 |
| System-X (MemStore) (every_op, fsync off) | 5,931 | 0.61 | 0.50 | 0.54 | 0.58 | 0/0 | R9 |
| System-X (MemStore) (group_commit) | 3,394 | 0.34 | 1.80 | 1.54 | 1.50 | 0/0 | R9 |

#### Memory Store Integration — Temporal Filters

> **Mixed runs:** rows stitched across R3, R9.

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- |
| 10,000 | Mem0 ChromaDB | 26.911 | 29.312 | 37 | 1.000 | R3 |
| 10,000 | Mem0 Qdrant | 1.154 | 1.689 | 837 | 1.000 | R3 |
| 10,000 | System-X (MemStore) | 0.243 | 0.331 | 4,032 | 1.000 | R9 |
| 50,000 | Mem0 ChromaDB | 130.811 | 189.818 | 7 | 1.000 | R3 |
| 50,000 | Mem0 Qdrant | 2.733 | 7.137 | 328 | 1.000 | R3 |
| 50,000 | System-X (MemStore) | 0.680 | 1.159 | 1,423 | 1.000 | R9 |

#### Memory Store Integration — Batch Search

> **Mixed runs:** rows stitched across R3, R9.

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet | Run |
| --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 12851.74 | 12955.66 | 129.557 | 0.99x | 1.000 | R3 |
| Mem0 Qdrant | 197.02 | 68.49 | 0.685 | 2.88x | 1.000 | R3 |
| System-X (MemStore) | 68.50 | 8.25 | 0.083 | 8.30x | 0.990 | R9 |
