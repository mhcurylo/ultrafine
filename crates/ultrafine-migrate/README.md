# ultrafine-migrate

Converts a store written by `ultrafine-vec` 0.2.x or 0.3.x to the on-disk format of the `ultrafine-vec` release with the same version number. `ultrafine-vec` 0.4.0 and later do not open those older stores. A store written by 0.4.0 or later needs no conversion; `ultrafine-migrate` refuses it.

It also converts a directory written by `VerifiedIndex.save` of any release up to 0.4.x to a store: see [Saved indexes](#saved-indexes).

Install from PyPI (prebuilt binary wheels for Linux and macOS, `x86_64` and `arm64`):

```sh
uvx ultrafine-migrate SRC DST
# or:
pip install ultrafine-migrate
ultrafine-migrate SRC DST
```

Or build from crates.io (Rust 1.89 or later):

```sh
cargo install --locked ultrafine-migrate
ultrafine-migrate SRC DST
```

`SRC` is opened read-only and never modified. `DST` must be missing or empty. It appears only after every record was read back and compared with `SRC`. Linux and macOS.

Exit status: 0 done, 1 the comparison failed, 2 anything else.

A killed run can leave `.DST.migrating` and `.DST.ids.jsonl.migrating` next to `DST`, and, if it was at its last step, `DST.ids.jsonl` without `DST`. The next run names what it finds; delete it and run again. With `--key-map FILE`, the last two are `.FILE.migrating` and `FILE`.

## Damaged sources

A source that fails a checksum is refused. So is one whose write-ahead log cannot be read to its end: either a crash cut the last write, or the file is damaged and later writes are lost. 0.3.2 opens such a store without them. The message gives the last readable sequence number. To migrate what is readable, open a copy of the store for writing with 0.3.2, which removes the rest of the log, and migrate the copy:

```sh
cp -R SRC COPY
uv run --no-project --with ultrafine-vec==0.3.2 python -c \
  'import sys, ultrafine_vec as u; u.VerifiedStore.load(sys.argv[1], auto_persist=True).close()' COPY
ultrafine-migrate COPY DST
```

## Ids

0.4.0 ids are numbers or UUIDs; older ids are strings.

- The exact text of a number below 2^64 or of a lowercase hyphenated UUID becomes that id.
- Any other string `s` becomes `record_id_from_name(s)` (Rust `RecordId::from_name`). The same call finds the record later. The LangChain, LlamaIndex and mem0 adapters do this for you.

The way back from a renamed id to its string is in two places:

- The key map, `DST.ids.jsonl` or `--key-map FILE`, has one line per renamed record: `{"id":"15b8a0b0-a69b-561a-8ef0-11f0b40290e9","name":"doc#3"}`.
- The payload, under `__ultrafine_id__`, for records without a `doc_id`. The LangChain and mem0 adapters read it from there.

## Payloads

0.4.0 stores JSON objects only. A null payload becomes `{}`, and any other payload `p` that is not an object becomes `{"value": p}`. The tool prints how many of each it changed. A source with a payload that already uses the key `__ultrafine_id__` is refused.

Rig documents that were plain strings are wrapped too. Read them with a struct that has a `value: String` field.

## What carries over

Kept: vectors as stored (`INT16` codes and norms, no requantization), payloads (see above), `doc_id`s, sparse parts, expired records that were not purged, record order, name, dimension, metric, sparse scale, metadata, payload indexes and the cluster key.

A source with a record whose `expires_at_ms` is 0 is refused, because the 0.3.2 API cannot list that record. To migrate the rest, run `purge_expired()` on a copy with 0.3.2, which deletes every expired record, and migrate the copy.

Not kept: sequence numbers and the write-ahead log, so `open_readonly_at` reaches no state before the migration. `state_hash` changes.

`rig-ultrafine` before 0.4.0 stored a document with an integer `id` under a random one. Inserting that document again after a migration adds a second copy.

## Saved indexes

A directory with an `index.ufv` and an `exact_i16.bin`, written by `VerifiedIndex.save` (Rust `VerifiedIndex::save`), becomes a store with the `cosine` metric:

- The id of a record is its row number in the index, and its payload is `{}`.
- The `INT16` codes are copied without requantization, so a search returns the same rows in the same order. The score of the index is the `raw_score` of a hit, limited to `[-1, 1]`; `score` is `(1 + raw_score) / 2`.
- The index did not keep the lengths of the vectors. Every record has norm 1, or 0 for a zero vector, so vectors read back from the store are unit vectors.

An index of 0.3.0 or earlier holds vectors as they were given. If a row is not a unit vector, the index did not rank by cosine, and the tool refuses it: build a store from the original vectors.

`exact_i16.bin` has no checksum. The tool compares the squared norm of every row with the one in `index.ufv` and refuses the index if one differs. An `index.ufv` of 0.4.x has a checksum, which is checked; an older one has none.

## Memory

The new store is built in memory. 300,000 records of 768 dimensions with 500-byte payloads (854 MB on disk) peaked at 2.4 GB resident, memory-mapped source pages included.

## Collections

A `StoreManager` directory holds one store per collection. Migrate each to a directory of the same name:

```sh
mkdir new; for c in old/*/; do ultrafine-migrate "$c" "new/$(basename "$c")"; done
```

This also puts the key maps next to the collections; pass `--key-map` to put them elsewhere.
