# Storage map

Paths are relative to `rust/src/` unless they start with `rust/`, `python/`, `crates/` or `lean/`. Line numbers are those of the sources at `5afa49d`.

## A store directory

```
store/
  .lock               advisory lock, one writer or many readers    disk/wal/lock.rs:10
  manifest.json       names every live file below                  disk/manifest.rs:39
  wal_<gen>.bin       calls since the last checkpoint               disk/manifest.rs:94
  gen_<n>/            Main: a full generation                      disk/manifest.rs:79
  delta_<n>/          one chunk per incremental checkpoint         disk/manifest.rs:74
  .fold_gen_<n>/      a fold being written, never live             store/chunks.rs:299
```

`gen_<n>/` and `delta_<n>/` are segments with the same five files and a checksum table. A chunk holds the rows appended since the checkpoint before it, plus changes to older slots (`store/chunks.rs:1`).

## RAM and disk side by side

| Data | In RAM | On disk | Read at open | Rebuilt, not stored |
|---|---|---|---|---|
| INT8 codes and error bounds | `Vectors`, parts of at most 65,536 rows after Main, `store/vectors.rs:97`, `store/vectors.rs:27`; row columns `engine/rows.rs:39` | `index.ufv`, magic `UFV3`, format 5 `engine/ufv.rs:28`, `engine/ufv.rs:30` | Every block CRC checked `store/persist.rs:69`, then mapped or copied | |
| Exact INT16 rows | `ExactStore`, mapped or owned `engine/exact.rs:214` | `exact_i16.bin` | Read into memory: every block CRC checked. Mapped: its length; its blocks when rows are copied `engine/exact.rs:410` | |
| Record ids, doc ids, norms, tombstones, expiry | `StoreInner` columns `store/inner.rs:54`, `store/inner.rs:61`, `store/inner.rs:64` | `segment.bin`, magic `UFG1` `disk/segment.rs:37` | Read whole | |
| Id to slot | Main hash and Delta shards `store/ids.rs:293` | none | | Lazily, by the first use `store/open.rs:258` |
| Payloads | Spans into the maps, plus a Delta of changed slots `payload.rs:115`; or all in memory `payload.rs:189` | `payloads.bin`, magic `UFP1` `payload.rs:1` | Spans only | |
| Payload indexes | Roaring keyword sets `filter/index/keyword.rs:99`; ordered keys, `BTreeMap` in the Delta `filter/index/ordered.rs:61`, sorted array in Main `filter/index/ordered.rs:174` | Field names and kinds, in `segment.bin` `disk/segment.rs:50` | | From payloads `store/open.rs:153` |
| TTL | `ExpiryLayers` `ttl.rs:243` | Expiry times, in `segment.bin` `disk/segment.rs:58` | | Order by time |
| Sparse vectors | `SparseLayers`, postings and rows `sparse/layers.rs:31` | `sparse.bin`, magic `UFS1` `sparse/index.rs:19`, only if there are terms `store/persist.rs:30` | Read whole, every block CRC checked `store/persist.rs:89` | |
| Calls since the checkpoint | Applied to the Delta | `wal_<gen>.bin`, magic `UFW1` `disk/wal/frame.rs:24` | Scanned and replayed `store/open.rs:143` | |
| Block CRCs of the files above | none | `checksums.bin`, magic `UFC1`, 64 KiB blocks `disk/checksum.rs:128`, `disk/checksum.rs:130` | Read per segment `store/persist.rs:67` | |
| Name, metric, scale, metadata, generation, chunks, last seq | `StoreInner` | `manifest.json` `disk/manifest.rs:39` | Read first | |

Version 5 of `index.ufv` stores each document's codes together, in groups of four 32-dimension blocks (`simd/rows/mod.rs:1`). A scan drops documents in tiles of 16 (`simd/mod.rs:20`), which are not stored as such. Format 4 interleaved the codes of each tile; it is still read, into rows, but not written (`engine/ufv.rs:33`).

Mapped files are never changed in place: a new version is a new file, put in place by a rename (`engine/exact.rs:232`).

## Commit protocol

```
first generation only: create .manifest.json.creating, sync the directory   disk/manifest.rs:295
claim: remove leftovers, own the names   disk/manifest.rs:310
  -> write segment files and checksums.bin, sync each, sync the directory   store/persist.rs:24
  -> write an empty wal_<gen>.bin                                            store/inner.rs:552
  -> write manifest temp file, sync it, sync the store directory             disk/manifest.rs:320
  -> COMMIT: rename onto manifest.json, sync the directory                   disk/manifest.rs:353
  -> swap the version in memory, then delete files the manifest no longer names
```

The first manifest of a store takes the name `.manifest.json.creating` before the last sync ahead of the commit, and the commit renames that file: the marker is gone once the store exists.

If the process fails before the commit, the staged files are removed on drop (`disk/manifest.rs:362`). After a power cut the next writable open removes them (`disk/manifest.rs:397`).

## Power cut: what the next open finds

| Cut during | On disk | Next writable open | Acknowledged data lost |
|---|---|---|---|
| WAL append, before the sync | A prefix of the call, or a mix of old and new sectors | The first bad frame ends the log; a call without its call-end frame is dropped `disk/wal/replay.rs:101`, `disk/wal/replay.rs:182`; the whole calls go to a new file that replaces the log `disk/wal/replay.rs:247` | None with `EveryOp`, which syncs before the call is visible `store/version.rs:307`, or with `GroupCommit`, which returns after the sync `store/version.rs:352`. With `Batched` and `None`, calls since the last sync `disk/config.rs:16` |
| First save, before the rename | `.manifest.json.creating` and unnamed files, no `manifest.json` | `open_or_create` and `create` accept the directory `store/options.rs:239`, and the next first save replaces the files; `load` and `open_readonly` find no store | None: the save had not returned |
| Checkpoint, before the rename | Old manifest, generation and WAL; new files unnamed | Old state and WAL replay; new files removed `store/open.rs:148` | None beyond the row above |
| Checkpoint, after the rename | New manifest, chunk or generation, empty WAL; old files may remain | New state; old files removed `store/open.rs:148` | None |
| Fold, while it is written | `.fold_gen_<n>`, partial `store/chunks.rs:343` | Old Main, chunks and WAL; the fold is removed `disk/manifest.rs:418` | None: a fold does not touch the WAL `store/chunks.rs:425` |
| Fold, renamed but not committed | `gen_<n>` that no manifest names `store/chunks.rs:402` | Same; the directory is removed | None |
| Compaction, before the rename | A new generation that no manifest names `store/inner.rs:922` | Old state with its tombstones, then WAL replay | None beyond the first row |
| Compaction, after the rename | The compacted generation and an empty WAL | The compacted state, with new slots and the same records | None |
| `backup` | A directory without `manifest.json` `store/lifecycle.rs:434` | Not openable as a store | None in the source |
| Any point, `Durability::Manual` | The last committed state | That state | Everything since the last `checkpoint` or `save` `store/inner.rs:761` |

Compaction writes files only for a WAL or mmap store; other stores swap it in RAM (`store/inner.rs:920`). A sync covers what the drive reports as written; a drive that lies about it is outside every row above.

| Damage found later | Open | Way out |
|---|---|---|
| A WAL frame is bad and a later intact frame proves that it was synced | `CorruptWal`, and no file is changed `disk/wal/replay.rs:56`, `store/open.rs:144` | `open_readonly_at` the named seq, then `backup` to a new directory `store/lifecycle.rs:439` |
| The WAL is shorter than its header, or a frame is missing | `CorruptWal` `disk/wal/frame.rs:122`, `disk/wal/replay.rs:166` | A backup |
| `manifest.json` is missing, without `.manifest.json.creating` | `open_or_create` refuses the directory `disk/manifest.rs:181` | Restore the manifest, or a backup |
| A bad frame without such proof | Read as a crash and cut `disk/wal/replay.rs:108` | None: the loss of synced frames at the end of the log is not detectable |
| `index.ufv` or `sparse.bin` differs from its CRCs | Refused `store/persist.rs:69` | A backup |
| `exact_i16.bin` changed, length unchanged | Opens if mapped, refused with `mmap(false)`. A checkpoint, fold, compaction or copy that reads the block is refused `engine/exact.rs:410` | Found by `verify` or `scrub`; then a backup |

In a running process a failed WAL append or sync, and any failure from the commit on, poisons the handle (`store/inner.rs:181`, `disk/wal/sync.rs:89`, `store/lifecycle.rs:143`). A failure before the commit leaves it usable (`store/maintenance.rs:91`).

## `verify()` and `verify_dir()`

Both run `verify_dir_unlocked`, which never writes (`store/integrity.rs:97`). `verify()` runs it on the open store under the writer mutex, so writes wait and searches do not (`store/admin.rs:116`). `verify_dir()` takes the shared directory lock of a store that no writer has open (`store/admin.rs:152`). `scrub()` checks block CRCs in steps with a byte budget and restarts when the generation changes (`store/admin.rs:171`, `store/admin.rs:213`).

| Checked | Citation |
|---|---|
| The manifest parses and has a supported format | `store/integrity.rs:118`, `store/integrity.rs:133` |
| Segments decode, and each starts where the one before ends | `store/integrity.rs:209` |
| Payload frames: CRC32 and JSON | `store/integrity.rs:251` |
| `index.ufv` header and row count; a segment with rows has one | `store/integrity.rs:271`, `store/integrity.rs:294` |
| Block CRCs of every file in `checksums.bin`, `exact_i16.bin` included | `store/integrity.rs:302`, `disk/checksum.rs:130` |
| WAL frames, synced or not (the writer has no buffer of its own, `disk/wal/writer.rs:174`); a torn tail is reported and is not an error | `store/integrity.rs:159`, `store/integrity.rs:168` |

| Not checked, or not checkable | Why |
|---|---|
| Codes in `index.ufv` against `exact_i16.bin` | Not recomputed. A bound too small for its row prunes wrongly, and only a checksum finds it `engine/ufv.rs:289` |
| Content that was wrong before its checksum was computed | The CRC covers the bytes as written `disk/checksum.rs:68` |
| Damage to the last synced frames of the WAL | Reads as a torn tail: `wal_torn_tail` is set and `is_ok` stays true `store/admin.rs:122` |
| The state in RAM | Only files are read `store/integrity.rs:100` |
