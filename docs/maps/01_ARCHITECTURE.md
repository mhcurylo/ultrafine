# Architecture

Paths are relative to `rust/src/` unless they start with `rust/`, `python/`, `crates/` or `lean/`. Line numbers are those of the sources at `0dbf988`.

## Five layers, outside in

```
 Python VerifiedStore, StoreView       rig-ultrafine       Rust callers
 python/src/store.rs:60                crates/rig-ultrafine/src/lib.rs:95
 python/src/reads.rs:335                        |                |
        +---------------------------------------+----------------+
                                                v
 1  CONTRACT      VerifiedStore store/mod.rs:50 | StoreView store/view.rs:334 | StoreManager store/manager.rs:66
                                                |
 2  STABILIZE     float vector -> (unit i16 codes, norm Q20.20)   quant.rs:164, quant.rs:95
                                                |                 integers from here on
 3  RETRIEVE      candidates store/search.rs:290 -> INT8 intervals engine/scan.rs:372
                  -> i16 query refinement, exact INT16 rows engine/finish.rs:29
                                                |
 4  SIDE LAYERS   payload indexes filter/index/layers.rs:123 | TTL ttl.rs:243 | sparse sparse/layers.rs:26
                                                |
 5  DURABILITY    WAL disk/wal/writer.rs:13 | checkpoints and folds store/chunks.rs:134
                  | manifest swap disk/manifest.rs:185 | directory lock disk/wal/lock.rs:10
```

| Layer | Owns | Must hold | Maintainer reads | Black box behind an oracle |
|---|---|---|---|---|
| 1 Contract | Same live records, query and options give the same hits, order and score bits (`store/mod.rs:47`) | Reads run on one published version (`store/mod.rs:51`) | `store/version.rs`, `store/view.rs`, `store/options.rs` | `python/src/to_py.rs`, `python/src/convert.rs` |
| 2 Stabilization | The one float-to-integer rule for stored and query vectors (`quant.rs:161`) | `f32` input and its `f64` widening give the same codes (`quant.rs:152`) | `quant.rs` | `simd/quantize/` |
| 3 Retrieval | Candidate set, intervals, certificate, exact ranking | A pruned row has `k` rows strictly above it (`engine/certify.rs:5`) | `engine/scan.rs`, `engine/certify.rs`, `engine/finish.rs`, `engine/metric.rs` | `simd/rows/`, `simd/dot/` |
| 4 Side layers | Which slots pass a filter, are expired, or have sparse weights | An index is an access path, not state (`store/version.rs:171`) | `filter/index/layers.rs`, `ttl.rs`, `sparse/layers.rs` | `filter/index/ordered.rs`, `filter/index/keyword.rs` |
| 5 Durability | What survives a crash | Memory is never ahead of the log (`store/version.rs:207`) | `store/lifecycle.rs`, `store/chunks.rs`, `disk/manifest.rs`, `disk/wal/` | `disk/checksum.rs`, `disk/segment.rs` |

The engine type `VerifiedIndex` (`engine/mod.rs:108`) is internal. The module `engine` is private in the shipped build (`lib.rs:77`) and `pub` only with the feature `__internals` (`lib.rs:75`), which the crate's own tests and benchmarks use. A store holds it inside `Vectors` (`store/vectors.rs:96`).

## Where floats end

| Boundary | Float side | Integer side | Citation |
|---|---|---|---|
| Vector ingest and query | `x / norm` in `f64`, rounded ties to even | `i16` codes in `[-32767, 32767]`, norm below `2^40` in Q20.20 | `quant.rs:161`, `quant.rs:91` |
| Sparse weights | `f64` weight times the collection's scale | `u16` | `sparse/vector.rs:101` |
| Score thresholds | the caller's `f64` | compared with the exact score, not with a rounded one | `threshold.rs:66`, `threshold.rs:142` |
| Returned scores | rounded once, after ranking | exact key | `store/search.rs:453` |

## State of a store in memory

A `StoreInner` (`store/inner.rs:38`) is one version. The handle publishes it as `Mutex<Arc<StoreInner>>` (`store/mod.rs:53`).

```
            upsert / delete / update
                     | store/version.rs:228
                     v
   +-- vectors ------------------+   +-- ids, payload indexes, TTL, sparse ----+
   | Main part | Delta parts     |   | Main | frozen Delta | active Delta      |
   | store/vectors.rs:96         |   | store/ids.rs:293  filter/index/layers.rs:123 |
   +-----------------------------+   | ttl.rs:243        sparse/layers.rs:26   |
        | tail parts merge           +-----------------------------------------+
        | store/vectors.rs:301           | Delta reaches its fold size store/inner.rs:260
        |                                v
        |                            fold_deltas store/lifecycle.rs:205
        |                            freeze -> build with no lock -> install
        v
   compact: live rows gathered into one Main, slots renumbered, new layout epoch
   store/inner.rs:874, store/inner.rs:981
```

| Layer | Fold starts at | Citation |
|---|---|---|
| ids | Delta reaches the Main size, clamped to 1,024..65,536 slots | `store/inner.rs:263`, `store/inner.rs:99` |
| payload indexes, TTL, sparse | Delta reaches the live count, clamped to 1,024..16,384 slots | `store/inner.rs:269`, `store/inner.rs:106` |

## State of a store on disk

```
 (no manifest)
      | first checkpoint: store/options.rs:347, or the first write: store/inner.rs:723
      v
 gen_N + wal_N  <-----------------------------------------------+
      | checkpoint, Main has >= 1,024 slots                     | checkpoint without a chunk plan
      | store/chunks.rs:134                                     | store/inner.rs:593
      v                                                         | compact store/inner.rs:907
 gen_N + delta_N+1 .. delta_M + wal_M  -------------------------+
      | chunk rows and patches > min(Main slots, 65,536)
      | store/chunks.rs:176
      v
 .fold_gen_M  (written with the writer mutex released: store/chunks.rs:341)
      | rename store/chunks.rs:403, manifest swap store/lifecycle.rs:190
      v
 gen_M + chunks written meanwhile + the current WAL
```

Every arrow into a new disk state ends in the same commit: sync the new files, sync a temporary manifest, sync the directory, rename the manifest, sync the directory (`disk/manifest.rs:213`, `disk/manifest.rs:240`).

## Global invariants

| # | Invariant | Kept by | If it breaks |
|---|---|---|---|
| 1 | No rayon work runs under the writer mutex or `fold_io` | `WriterLock` holds a `NoFanOut` (`store/version.rs:108`); debug assertion `threads.rs:62` | Deadlock: a waiting rayon thread can pick up a task that waits for the same lock (`threads.rs:29`) |
| 2 | `dim.is_some()` implies `vectors.is_some()` | Set together in `store/inner.rs:333`; checked at load in `store/chunks.rs:475` | Panic at the `expect` in `store/search.rs:482` |
| 3 | Equal exact keys rank by `RecordId`, never by slot | `ById` in `store/search.rs:142` | Results depend on insertion order and compaction |
| 4 | A published version that a reader holds does not change | `Arc::get_mut` decides between in place and copy (`store/version.rs:141`) | A search sees half a write |
| 5 | Validation, then log, then apply | `store/version.rs:235`, `store/version.rs:253`, `store/version.rs:264` | A crash loses a visible write, or a refused write is in the log |
| 6 | The manifest rename is the only commit point; old files are removed after it | `disk/manifest.rs:243`, `store/inner.rs:636`, `store/chunks.rs:292` | A crash leaves a manifest that names missing files |
| 7 | Error bounds round up and only integers decide membership and order | `engine/mod.rs:79`, `engine/query.rs:84`, `engine/finish.rs:132` | A true top-k row is pruned |

Lock order is `fold_io`, `writer`, `inner` (`store/mod.rs:54`, `store/mod.rs:61`). `fold` is only tried, never waited for (`store/mod.rs:58`). A failure from the commit on poisons the handle; an earlier one leaves it usable (`store/lifecycle.rs:77`).

## Where parallel work runs

| Work | Condition | Citation |
|---|---|---|
| Quantize a write batch | 256 rows or more, before the writer mutex is taken | `store/write.rs:189`, `store/write.rs:243` |
| First-pass scan | enough rows for the thread budget (`SCAN_PAR_MIN_DOCS` = 8,192) | `engine/scan.rs:87`, `engine/scan.rs:452` |
| Finish a query batch | 4,096 candidates or more | `engine/finish.rs:15` |
| Compaction, checkpoint, folds, sparse search | never: they run on the calling thread | `store/inner.rs:911`, `store/lifecycle.rs:134`, `store/query.rs:157` |

There is no background thread for maintenance: a write that makes a checkpoint, compaction or fold due runs it before it returns (`store/version.rs:281`, `store/version.rs:303`, `store/version.rs:306`).
