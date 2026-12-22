# ultrafine-migrate

Converts a store written by `ultrafine-vec` 0.2.x or 0.3.x to the on-disk format of 0.4.0, which does not open older stores.

Not published on crates.io or PyPI. Install it from a clone:

```sh
git clone https://github.com/mhcurylo/ultrafine
cargo install --locked --path ultrafine/crates/ultrafine-migrate
ultrafine-migrate SRC DST
```

`SRC` is opened read-only and never modified. `DST` must be missing or empty. It appears only after every record was read back and compared with `SRC`; an interrupted run leaves a hidden `.DST.migrating` directory next to it, which can be deleted. Linux and macOS.

Exit status: 0 done, 1 the comparison failed, 2 anything else.

## Ids

0.4.0 ids are numbers or UUIDs; older ids are strings.

- The exact text of a number below 2^64 or of a lowercase hyphenated UUID becomes that id.
- Any other string `s` becomes `record_id_from_name(s)` (Rust `RecordId::from_name`). The same call finds the record later. The LangChain, LlamaIndex and mem0 adapters do this for you.

The way back from a renamed id to its string is in two places:

- The key map, `DST.ids.jsonl` or `--key-map FILE`, has one line per renamed record: `{"id":"15b8a0b0-a69b-561a-8ef0-11f0b40290e9","name":"doc#3"}`.
- The payload, under `__ultrafine_id__`, for records without a `doc_id`. The LangChain and mem0 adapters read it from there.

## Payloads

0.4.0 stores JSON objects only. A source with other payloads, such as Rig documents that were plain strings, is refused with their number and first ids. `--wrap-payloads` stores such a payload `p` as `{"value": p}`. A payload that already uses the key `__ultrafine_id__` is refused.

## What carries over

Kept: vectors as stored (`INT16` codes and norms, no requantization), payloads, `doc_id`s, sparse parts, expired records that were not purged, record order, name, dimension, metric, sparse scale, metadata, payload indexes and the cluster key.

Not kept: sequence numbers and the write-ahead log, so `open_readonly_at` reaches no state before the migration. `state_hash` changes.

`rig-ultrafine` before 0.4.0 stored a document with an integer `id` under a random one. Inserting that document again after a migration adds a second copy.

## Memory

The new store is built in memory. 300,000 records of 768 dimensions with 500-byte payloads (854 MB on disk) peaked at 2.4 GB resident, memory-mapped source pages included.

## Collections

A `StoreManager` directory holds one store per collection. Migrate each to a directory of the same name:

```sh
mkdir new; for c in old/*/; do ultrafine-migrate "$c" "new/$(basename "$c")"; done
```

This also puts the key maps next to the collections; pass `--key-map` to put them elsewhere.
