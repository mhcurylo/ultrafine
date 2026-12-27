# The math in plain English

Paths are relative to `rust/src/` unless they start with `rust/`, `python/`, `crates/` or `lean/`. Line numbers are those of the sources at `0dbf988`.

A search answers a question about integers: rank the stored `i16` rows by an exact integer key, and break ties by `RecordId`. Floats become integers once, on the way in (`quant.rs:161`). "Exact" below means exact for those integers, not for the caller's floats.

## 1. Length and direction are stored apart

A vector `x` is split into its length and its direction (`quant.rs:164`):

| Part | Stored as | Rule | Citation |
|---|---|---|---|
| Direction `u` | `i16` per dimension | `round(x / length * 32767)`, ties to even | `quant.rs:161`, `types.rs:13` |
| Length `N` | integer in units of `2^-20` | Below `2^40`; `0` only for the zero vector | `quant.rs:91`, `quant.rs:93` |

One integer dot product `D = u_q . u_d` then serves all metrics. `U_d` is the row's dot product with itself, stored beside its codes (`engine/rows.rs:50`).

| Metric | Ranks by (larger is better) | Why this gives the right order | Citation |
|---|---|---|---|
| Cosine | `D` | Lengths do not matter | `store/search.rs:648` |
| Dot | `N_d * D` | The query's length multiplies every score alike, so it can be left out | `engine/metric.rs:274` |
| L2 | `2 N_q N_d D - N_d^2 U_d` | This is `N_q^2 U_q`, the same for every row, minus the squared distance | `engine/metric.rs:275` |
| Hybrid | `w_d D + c S`, `S` the exact sparse dot | A weighted sum of two integers | `engine/metric.rs:755` |

The keys are computed in `i128` with nothing rounded. The score a caller sees comes from the key after ranking, rounded towards the worse side, so a hit passes a threshold exactly when its shown score does (`store/search.rs:84`).

## 2. A cheap score with a guaranteed error

Pass 1 does not read the `i16` rows. It uses a coarser copy of both sides:

| Side | Coarse copy | Citation |
|---|---|---|
| Row `d` | Per block of 32 dimensions a minimum, a step and one `u8` per dimension: `d^ = minimum + step * code` | `simd/quantize/scalar.rs:15`, `simd/quantize/scalar.rs:47` |
| Query `q` | Per block a scale and one `i8` per dimension: `q^ = scale * code` | `simd/quantize/scalar.rs:79` |

The dot product of the copies is `v = q^ . d^`, computed exactly. The kernels on arm64 and x86 multiply signed by signed or signed by unsigned bytes; where codes are moved by 128 to fit, the same constant times the block's query sum is added back, so `v` does not change (`lean/Ultrafine/Guard/Vertical.lean:233`).

How far can `v` be from the true `D = q . d`? Write the difference as two parts:

```
q.d - q^.d^  =  (q - q^).d^  +  q.(d - d^)
```

A dot product is never larger than the product of the two lengths. So

```
|D - v|  <=  e  =  |q - q^| * |d^|  +  |q| * |d - d^|
```

| Length | Known when | Citation |
|---|---|---|
| `q` and `q - q^` | Once per query | `engine/query.rs:97` |
| `d - d^` and `d^` | Once per row, at ingest | `engine/rows.rs:215` |

Each length is a square root rounded up to an integer (`engine/mod.rs:81`), so `e` can be too large but not too small (`engine/query.rs:84`). The true `D` is in `[v - e, v + e]`.

The other metrics move that interval, they do not guess again. For Dot and L2 the key grows with `D`, so the ends map to ends. If the result is too wide for `i64` it is divided by a power of two, rounded down, and the radius gets 2 more units to cover the rounding (`engine/metric.rs:278`). Ranking uses the undivided key.

If more than 64 rows remain undecided, they are scored again with the full `i16` query against the same row copy. The first part of `e` disappears and the intervals shrink (`engine/finish.rs:54`, `engine/query.rs:67`).

Why pruning never drops a true top-k row:

1. During the scan the store keeps a cutoff that is at most the `k`-th best lower end seen so far (`engine/certify.rs:292`).
2. A row is dropped only if its upper end is below the cutoff (`engine/certify.rs:272`).
3. So at least `k` rows have a lower end above this row's upper end, and their true keys are above its true key.
4. It is therefore outside every top `k`, by a strict margin: no tie is involved.

Rows and tiles skipped before their error is computed are held to the same test with a larger error, so they are rows that step 2 would drop too (`engine/certify.rs:231`). Threads share the cutoff. A stale value is lower and only prunes less (`engine/certify.rs:249`).

## 3. Sure, undecided, out

After the scan two numbers sort the rows into three classes (`engine/certify.rs:333`):

- `tau`, the `k`-th largest lower end
- `sigma`, the `(k+1)`-th largest upper end

| Class | Test | What is certain |
|---|---|---|
| Sure winners `W_sure` | lower end above `sigma` | At most `k` rows, itself included, score as high or higher |
| Out `L_sure` | upper end below `tau` | At least `k` rows score strictly higher |
| Boundary `B` | the rest | Nothing yet |

Example, with intervals A = 9..11, B = 6..10, C = 2..4:

| `k` | `tau` | `sigma` | Sure | Boundary | Out |
|---|---|---|---|---|---|
| 1 | 9 | 10 | none | A, B | C |
| 2 | 6 | 4 | A, B | none | C |

Pass 2 reads the `i16` rows of the boundary, computes their exact keys and fills the places the sure winners leave (`engine/finish.rs:150`). It reads the sure winners too, but only to order them and report their scores (`engine/finish.rs:98`).

Ties: suppose rows ranked `k` and `k+1` have the same exact key. Neither can be a sure winner, because more than `k` rows score as high. Neither can be out, because fewer than `k` score strictly higher. Both are in the boundary, both get an exact key, and only then does the smaller `RecordId` win (`engine/finish.rs:132`, `store/search.rs:142`). Pass 1 never settles a tie (`engine/certify.rs:5`), so insertion order, compaction and thread count cannot show in a result.

## From claim to proof to code

Spec files restate each theorem with its hypotheses, and are the ones to read. Guard and Wal files hold the proofs.

| Claim | Lean theorem | Rust |
|---|---|---|
| Two-part error bound for `v` | `dot_l2_enclosure_both` `lean/Ultrafine/Spec/Dot.lean:176` | `engine/query.rs:84` |
| Bound with the exact query | `dot_l2_enclosure` `lean/Ultrafine/Spec/Dot.lean:167` | `engine/query.rs:56` |
| Shifted byte codes give the same `v` | `shifted_block_dot_exact` `lean/Ultrafine/Spec/Dot.lean:195` | `simd/rows/mod.rs:1` |
| Sums that wrap in 32 bits come out exact when the total fits | `wrap32_exact` `lean/Ultrafine/Spec/Dot.lean:217` | `simd/rows/mod.rs:61` |
| The larger L2 key is the nearer row | `l2_key_orders_by_distance` `lean/Ultrafine/Spec/Metric.lean:403` | `engine/metric.rs:275` |
| Divided intervals still contain the key | `dot_shifted_encloses`, `l2_shifted_encloses`, `hybrid_shifted_encloses` `lean/Ultrafine/Spec/Metric.lean:57`, `lean/Ultrafine/Spec/Metric.lean:66`, `lean/Ultrafine/Spec/Metric.lean:77` | `engine/metric.rs:278` |
| A sure winner is in every top `k` | `topk_winners_sound` `lean/Ultrafine/Spec/TopK.lean:245` | `engine/certify.rs:361` |
| A pruned row is in no top `k` | `topk_pruned_sound` `lean/Ultrafine/Spec/TopK.lean:254` | `engine/certify.rs:363` |
| A tie across place `k` is in the boundary | `topk_tie_class_survives` `lean/Ultrafine/Spec/TopK.lean:303` | `engine/finish.rs:154` |
| The scan in pieces gives the certificate of the whole | `streaming_certificate` `lean/Ultrafine/Spec/Streaming.lean:170` | `engine/certify.rs:306` |
| Early skips drop only what the full test drops | `block_drop_is_push`, `cosine_lazy_skip_is_push` `lean/Ultrafine/Spec/Streaming.lean:185`, `lean/Ultrafine/Spec/Streaming.lean:195` | `engine/certify.rs:236`, `engine/metric.rs:608` |
| Search equals brute force, ties and order included | `cosine_search_exact`, `metric_search_exact` `lean/Ultrafine/Spec/Exact.lean:263`, `lean/Ultrafine/Spec/Exact.lean:272` | `engine/finish.rs:29` |
| The ranking does not depend on history | `ranking_history_independent` `lean/Ultrafine/Spec/Exact.lean:116` | `store/search.rs:126` |

A proof is about the Lean function. Rust is tied to it by comparing outputs with the `ultrafine-guard` program (`lean/Ultrafine/Spec.lean:49`). Outside that:

| Gap | Citation |
|---|---|
| Choice of the divisor and the Cosine `i64` range: proved, not compared with Rust | `lean/Ultrafine/Spec.lean:115` |
| Bounds on `U_d` and on the largest error, and the check that keys fit `i128`: no Lean model | `lean/Ultrafine/Spec.lean:116` |
| A shared cutoff read by another thread is a value some thread held: assumed | `lean/Ultrafine/Spec.lean:121` |
| Float to integer, SIMD against scalar code, files, threads: outside Lean, tested in Rust | `lean/Ultrafine/Spec.lean:124` |
