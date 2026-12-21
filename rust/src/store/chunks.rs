//! Delta chunks. A checkpoint of a store whose Main has at least `DELTA_MIN` slots writes
//! only what changed since the last checkpoint into `delta_NNNNNN/` next to Main's
//! `gen_NNNNNN/`: the rows appended, the payloads of older live slots replaced, and the
//! deletion bitmap of every slot. Checkpoint I/O is then `O(rows + patches since the last
//! checkpoint)` plus `slots / 8` bitmap bytes.
//!
//! Chunks merge like a binary counter: a new chunk absorbs the chunk before it while that one
//! is at most twice its size, so `O(log cap)` chunks exist and a row is rewritten
//! `O(log cap)` times. Once the chunks hold more than `min(main slots, DELTA_CAP)` rows and
//! patches, a disk fold writes the checkpointed state as a new Main (`gen_<last chunk id>`)
//! with the writer mutex released, then swaps the manifest to it plus the chunks written
//! meanwhile: Main at least doubles while it is below the cap, and is rewritten once per
//! `DELTA_CAP` rows after that.
//!
//! Recovery reads Main, then each chunk in manifest order (rows extend the columns, patches
//! replace payloads), then the last chunk's bitmap, then replays the WAL. Deletion only ever
//! sets bits between full generations (clear and compaction write one), so each bitmap is a
//! superset of the deletions every earlier file records.

use super::inner::{DELTA_CAP, DELTA_MIN, StoreInner};
use super::persist::{PersistedStoreState, load_state_and_index};
use super::vectors::{VectorPart, Vectors};
use crate::disk::checksum;
use crate::disk::manifest::delta_dir_name;
use crate::disk::manifest::{
    Manifest, cleanup_orphaned_files, gen_dir_name, read_manifest, sync_dir, wal_file_name,
    write_manifest_atomic,
};
use crate::disk::state_file::{DeltaState, read_delta, write_delta};
use crate::disk::wal::WalWriter;
use crate::engine::VerifiedIndex;
use crate::error::{Result, UltrafineError};
use crate::payload::{FileSpan, PayloadFile};
use crate::payload::{PayloadSpan, PayloadStore};
use crate::quant::NORM_Q20_LIMIT;
use crate::sparse::{SPARSE_FILE, SparseIndex};
use crate::threads::INLINE;
use crate::util::bitset::ChunkedBitset;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// One delta chunk on disk.
#[derive(Clone, Debug)]
pub(super) struct Chunk {
    pub(super) id: u64,
    pub(super) from: usize,
    pub(super) rows: usize,
    /// Live slots below `from` whose payload this chunk holds, ascending.
    pub(super) patches: Arc<[u32]>,
    /// This chunk's payload file in the payload store's file table.
    pub(super) file: u32,
}

impl Chunk {
    fn size(&self) -> usize {
        self.rows + self.patches.len()
    }
}

/// The persisted layout this version extends: Main plus chunks, covering slots `0..slots`.
#[derive(Clone, Debug, Default)]
pub(super) struct DiskLayout {
    pub(super) main_gen: u64,
    pub(super) main_slots: usize,
    pub(super) chunks: Vec<Chunk>,
    pub(super) slots: usize,
    /// `layout_epoch` of the version the layout was written from. A different epoch (clear,
    /// compaction) means slots were renumbered or dropped, so only a full checkpoint applies.
    pub(super) epoch: u64,
    /// Main's payload file in the payload store's file table.
    pub(super) main_file: u32,
    /// The manifest's `last_seq`: the WAL replays from here.
    pub(super) ckpt_seq: u64,
    /// Leading chunks a running disk fold is turning into the next Main; merges keep off them.
    pub(super) folding: usize,
}

impl DiskLayout {
    /// A layout of one full generation of `slots` slots.
    pub(super) fn full(main_gen: u64, slots: usize, epoch: u64, ckpt_seq: u64) -> Self {
        Self {
            main_gen,
            main_slots: slots,
            chunks: Vec::new(),
            slots,
            epoch,
            main_file: 0,
            ckpt_seq,
            folding: 0,
        }
    }

    fn chunk_size(&self) -> usize {
        self.chunks.iter().map(Chunk::size).sum()
    }

    /// Main's directory name, then each chunk's.
    pub(super) fn dir_names(&self) -> Vec<String> {
        std::iter::once(gen_dir_name(self.main_gen))
            .chain(self.chunks.iter().map(|c| delta_dir_name(c.id)))
            .collect()
    }

    pub(super) fn chunk_ids(&self) -> Vec<u64> {
        self.chunks.iter().map(|c| c.id).collect()
    }
}

/// What the next delta chunk covers: it replaces chunks `keep..` and starts at slot `from`.
pub(super) struct ChunkPlan {
    keep: usize,
    from: usize,
    patches: Vec<u32>,
}

/// A chunk written by [`StoreInner::write_chunk`], not yet live in memory.
pub(super) struct WrittenChunk {
    chunk: Chunk,
    keep: usize,
    file: PayloadFile,
    spans: Vec<(usize, PayloadSpan)>,
    manifest: Manifest,
    wal: WalWriter,
}

impl StoreInner {
    /// The delta chunk the next checkpoint writes, or `None` when it must write a full
    /// generation: Main below `DELTA_MIN` slots, slots renumbered since the layout was written,
    /// or payloads not file-backed.
    pub(super) fn chunk_plan(&self) -> Option<ChunkPlan> {
        let d = &self.disk;
        let n = self.slot_to_id.len();
        if d.epoch != self.layout_epoch
            || d.main_slots < DELTA_MIN
            || n < d.slots
            || self.vectors.is_none()
            || !self.payloads.is_disk_backed()
        {
            return None;
        }
        let dirty = self.payloads.dirty_slots();
        let new_patches = dirty.partition_point(|&s| s < d.slots);
        let mut acc = (n - d.slots) + new_patches;
        // Only a WAL store folds off the writer mutex; others rewrite Main in the checkpoint.
        if (self.wal.is_none() || !self.wal_durable())
            && acc + d.chunk_size() > d.main_slots.min(DELTA_CAP)
        {
            return None;
        }
        let mut keep = d.chunks.len();
        while keep > d.folding && d.chunks[keep - 1].size() <= 2 * acc {
            keep -= 1;
            acc += d.chunks[keep].size();
        }
        let from = d.chunks.get(keep).map_or(d.slots, |c| c.from);
        let mut patches: Vec<u32> = d.chunks[keep..]
            .iter()
            .flat_map(|c| c.patches.iter().copied())
            .chain(dirty[..new_patches].iter().map(|&s| s as u32))
            .filter(|&s| (s as usize) < from && !self.tombstones.get(s as usize))
            .collect();
        patches.sort_unstable();
        patches.dedup();
        Some(ChunkPlan {
            keep,
            from,
            patches,
        })
    }

    /// The chunks hold more than `min(main slots, DELTA_CAP)` rows and patches and no fold runs.
    pub(super) fn disk_fold_due(&self) -> bool {
        let d = &self.disk;
        d.folding == 0
            && !d.chunks.is_empty()
            && d.epoch == self.layout_epoch
            && d.chunk_size() > d.main_slots.min(DELTA_CAP)
    }

    /// Write the chunk `plan` describes, a fresh WAL and the manifest naming them into `dir`
    /// (the store's own directory). Reads only; [`Self::install_chunk`] makes it live.
    pub(super) fn write_chunk(&self, dir: &Path, plan: ChunkPlan) -> Result<WrittenChunk> {
        let ChunkPlan {
            keep,
            from,
            patches,
        } = plan;
        let n = self.slot_to_id.len();
        let next = self.gen_id + 1;
        let cdir = dir.join(delta_dir_name(next));
        if cdir.exists() {
            fs::remove_dir_all(&cdir)?;
        }
        fs::create_dir(&cdir)?;
        let rows = from..n;
        if !rows.is_empty() {
            let vectors = self.vectors.as_ref().expect("a plan requires vectors");
            vectors.range_index(rows.clone(), INLINE)?.save(&cdir)?;
        }
        let mut write: Vec<Option<usize>> = rows
            .clone()
            .map(|s| (!self.tombstones.get(s)).then_some(s))
            .collect();
        write.extend(patches.iter().map(|&s| Some(s as usize)));
        let all = self
            .payloads
            .write_generation(&write, &cdir.join("payloads.bin"))?;
        let (row_spans, patch_spans) = all.split_at(rows.len());
        let mut sparse = SparseIndex::with_empty_rows(0);
        for s in rows.clone() {
            sparse.push_row(self.sparse.row(s).as_ref());
        }
        if sparse.nnz() > 0 {
            sparse.write(&cdir.join(SPARSE_FILE))?;
        }
        let expiries = rows
            .clone()
            .chain(patches.iter().map(|&s| s as usize))
            .filter_map(|s| self.expiry.get(s).map(|at| (s as u32, at)))
            .collect();
        let patch_entries: Vec<(u32, PayloadSpan)> = patches
            .iter()
            .zip(patch_spans)
            .map(|(&s, sp)| (s, sp.expect("patched slots are live")))
            .collect();
        let state = DeltaState {
            from: from as u64,
            dim: self.dim,
            sparse_nnz: sparse.nnz() as u64,
            indexed_fields: self.meta_index.schema(),
            slot_to_id: rows.clone().map(|s| self.slot_to_id[s].clone()).collect(),
            slot_to_doc_id: rows
                .clone()
                .map(|s| self.slot_to_doc_id[s].clone())
                .collect(),
            payload_spans: row_spans.to_vec(),
            doc_norms_q20: rows.clone().map(|s| self.doc_norms_q20[s]).collect(),
            patches: patch_entries.clone(),
            expiries,
            tombstone_words: self.tombstones.words(),
            n_total: n as u64,
        };
        write_delta(&cdir, &state)?;
        checksum::write_checksums_of(&cdir, &checksum::CHUNK_FILES)?;
        sync_dir(&cdir)?;
        let file = PayloadFile::open(&cdir.join("payloads.bin"))?;
        let spans = rows
            .zip(row_spans)
            .filter_map(|(s, sp)| sp.map(|sp| (s, sp)))
            .chain(patch_entries.iter().map(|&(s, sp)| (s as usize, sp)))
            .collect();

        let wal = WalWriter::create_new(
            &dir.join(wal_file_name(next)),
            next,
            self.last_seq,
            self.config.fsync_policy,
        )?;
        let mut chunk_ids = self.disk.chunk_ids();
        chunk_ids.truncate(keep);
        chunk_ids.push(next);
        let manifest = self.manifest(next, self.disk.main_gen, chunk_ids);
        write_manifest_atomic(dir, &manifest)?;
        Ok(WrittenChunk {
            chunk: Chunk {
                id: next,
                from,
                rows: n - from,
                patches: patches.into(),
                file: 0,
            },
            keep,
            file,
            spans,
            manifest,
            wal,
        })
    }

    /// Switch to the chunk `w` wrote; requires that no write landed since it was written.
    pub(super) fn install_chunk(&mut self, dir: &Path, w: WrittenChunk) -> Result<()> {
        let WrittenChunk {
            mut chunk,
            keep,
            file,
            spans,
            manifest,
            wal,
        } = w;
        let unmapped: Vec<u32> = self.disk.chunks[keep..].iter().map(|c| c.file).collect();
        chunk.file = self.payloads.install_file(file, &spans, &unmapped)?;
        self.disk.chunks.truncate(keep);
        self.disk.chunks.push(chunk);
        self.disk.slots = self.slot_to_id.len();
        self.disk.ckpt_seq = manifest.last_seq;
        self.gen_id = manifest.gen_id;
        self.install_wal(wal)?;
        let _ = cleanup_orphaned_files(dir, &manifest);
        Ok(())
    }
}

fn fold_dir_name(id: u64) -> String {
    format!(".fold_{}", gen_dir_name(id))
}

/// A new Main written by [`StoreInner::fold_write`] from a checkpointed version, not yet live.
pub(super) struct FoldedMain {
    /// Generation id of the new Main (the last chunk it folds).
    main_id: u64,
    /// The layout it replaces: Main generation and the ids of the chunks it folds.
    from_main: u64,
    from_chunks: Vec<u64>,
    epoch: u64,
    slots: usize,
    /// The new Main as a vector part (mmap stores only).
    main_part: Option<VectorPart>,
    spans: Vec<Option<PayloadSpan>>,
    file: PayloadFile,
}

impl StoreInner {
    /// Write this version, which must equal its persisted layout (`last_seq == ckpt_seq`, every
    /// chunk marked folding), as Main generation `gen_<last chunk id>`. Reads only.
    pub(super) fn fold_write(&self, dir: &Path) -> Result<FoldedMain> {
        let d = &self.disk;
        debug_assert_eq!(d.folding, d.chunks.len());
        let main_id = d.chunks.last().map_or(d.main_gen, |c| c.id);
        // Written under a name cleanup leaves alone, renamed into place by the install.
        let gen_dir = dir.join(fold_dir_name(main_id));
        if gen_dir.exists() {
            fs::remove_dir_all(&gen_dir)?;
        }
        let spans = self.save_gen_files(&gen_dir)?;
        let file = PayloadFile::open(&gen_dir.join("payloads.bin"))?;
        let slots = self.slot_to_id.len();
        let main_part = match self.vectors.as_ref() {
            Some(v) if self.use_mmap => {
                Some(v.part_of(VerifiedIndex::load(&gen_dir, true)?, slots)?)
            }
            _ => None,
        };
        Ok(FoldedMain {
            main_id,
            from_main: d.main_gen,
            from_chunks: d.chunk_ids(),
            epoch: d.epoch,
            slots,
            main_part,
            spans,
            file,
        })
    }

    /// Switch Main to `f` and keep the chunks written since it was built; `false` (and the
    /// files removed) when the layout it replaces is gone (a compaction, clear or full
    /// checkpoint ran meanwhile).
    pub(super) fn fold_install(&mut self, dir: &Path, f: FoldedMain) -> Result<bool> {
        let d = &self.disk;
        let k = f.from_chunks.len();
        // The rows are renumbered (clear, compaction) once `layout_epoch` moves, even before
        // a checkpoint writes the new layout.
        if d.main_gen != f.from_main
            || d.epoch != f.epoch
            || self.layout_epoch != f.epoch
            || d.folding != k
            || d.chunks.len() < k
            || d.chunks[..k]
                .iter()
                .map(|c| c.id)
                .ne(f.from_chunks.iter().copied())
        {
            let _ = fs::remove_dir_all(dir.join(fold_dir_name(f.main_id)));
            if self.disk.folding == k {
                self.disk.folding = 0;
            }
            return Ok(false);
        }
        fs::rename(
            dir.join(fold_dir_name(f.main_id)),
            dir.join(gen_dir_name(f.main_id)),
        )?;
        let mut manifest = read_manifest(dir)?;
        manifest.main_gen = (f.main_id != manifest.gen_id).then_some(f.main_id);
        manifest.chunks = d.chunks[k..].iter().map(|c| c.id).collect();
        write_manifest_atomic(dir, &manifest)?;
        let unmapped: Vec<u32> = std::iter::once(d.main_file)
            .chain(d.chunks[..k].iter().map(|c| c.file))
            .collect();
        let main_file = self.payloads.rebase_files(f.file, &f.spans, &unmapped)?;
        if let (Some(part), Some(v)) = (f.main_part, self.vectors.as_mut()) {
            v.rebase(part, INLINE)?;
        }
        self.disk.chunks.drain(..k);
        self.disk.main_gen = f.main_id;
        self.disk.main_slots = f.slots;
        self.disk.main_file = main_file;
        self.disk.folding = 0;
        let _ = cleanup_orphaned_files(dir, &manifest);
        Ok(true)
    }
}

/// A persisted store read from disk: Main plus every chunk, with the last bitmap applied.
pub(super) struct Loaded {
    /// Every slot's columns; `payload_spans` is empty (see `payloads`).
    pub(super) state: PersistedStoreState,
    pub(super) vectors: Option<Vectors>,
    pub(super) payloads: PayloadStore,
    pub(super) sparse: SparseIndex,
    /// `epoch` is 0; the caller sets it.
    pub(super) disk: DiskLayout,
}

fn corrupt_chunk(id: u64, why: impl std::fmt::Display) -> UltrafineError {
    UltrafineError::CorruptIndex(format!("{}: {why}", delta_dir_name(id)))
}

/// Read the layout `manifest` names in `dir`.
pub(super) fn load_layout(dir: &Path, manifest: &Manifest, use_mmap: bool) -> Result<Loaded> {
    let main_gen = manifest.main_gen();
    let main_dir = dir.join(gen_dir_name(main_gen));
    let (mut state, index, mut sparse) = load_state_and_index(&main_dir, use_mmap)?;
    let main_slots = state.slot_to_id.len();
    let main_payloads = main_dir.join("payloads.bin");
    if manifest.chunks.is_empty() {
        let spans = std::mem::take(&mut state.payload_spans);
        let payloads = PayloadStore::open_disk(&main_payloads, spans)?;
        let vectors = index
            .map(|ix| Vectors::new(ix, &state.doc_norms_q20))
            .transpose()?;
        return Ok(Loaded {
            state,
            vectors,
            payloads,
            sparse,
            disk: DiskLayout::full(main_gen, main_slots, 0, manifest.last_seq),
        });
    }
    if index.is_none() {
        return Err(UltrafineError::CorruptIndex(
            "delta chunks on top of a Main without vectors".to_string(),
        ));
    }
    let mut spans: Vec<Option<FileSpan>> = std::mem::take(&mut state.payload_spans)
        .into_iter()
        .map(|s| s.map(|s| FileSpan::new(0, s)))
        .collect();
    let mut paths = vec![main_payloads];
    let mut chunks = Vec::with_capacity(manifest.chunks.len());
    let mut parts: Vec<(VerifiedIndex, usize)> = Vec::new();
    let mut expiry: HashMap<u32, u64> = state.expiries.drain(..).collect();
    let mut bitmap = Vec::new();
    let main_file = 0;
    for (k, &id) in manifest.chunks.iter().enumerate() {
        let cdir = dir.join(delta_dir_name(id));
        let d = read_delta(&cdir)?;
        let from = state.slot_to_id.len();
        if d.from != from as u64 {
            return Err(corrupt_chunk(
                id,
                format!(
                    "starts at slot {} but the chunks before end at {from}",
                    d.from
                ),
            ));
        }
        let rows = d.slot_to_id.len();
        if d.dim != state.dim {
            return Err(corrupt_chunk(
                id,
                format!("dim {:?} != Main dim {:?}", d.dim, state.dim),
            ));
        }
        if let Some(q) = d.doc_norms_q20.iter().find(|&&q| q >= NORM_Q20_LIMIT) {
            return Err(corrupt_chunk(id, format!("norm_q20 {q} is not below 2^40")));
        }
        if rows > 0 {
            let table = checksum::read_checksums(&cdir)?;
            let expected = table.as_ref().and_then(|t| {
                t.files
                    .iter()
                    .find(|f| f.name == "index.ufv")
                    .map(|f| (f, t.block_bytes))
            });
            let idx = VerifiedIndex::load_checked(&cdir, use_mmap, expected)?;
            if idx.len() != rows || Some(idx.dim()) != state.dim {
                return Err(corrupt_chunk(
                    id,
                    format!(
                        "index has {} rows of dim {}, delta.bin {rows}",
                        idx.len(),
                        idx.dim()
                    ),
                ));
            }
            parts.push((idx, from));
        }
        let file = u32::try_from(k + 1).expect("chunk count fits u32");
        state.slot_to_id.extend(d.slot_to_id);
        state.slot_to_doc_id.extend(d.slot_to_doc_id);
        state.doc_norms_q20.extend(d.doc_norms_q20);
        state.tombstones.resize(from + rows, false);
        spans.extend(
            d.payload_spans
                .into_iter()
                .map(|s| s.map(|s| FileSpan::new(file, s))),
        );
        for &(slot, span) in &d.patches {
            spans[slot as usize] = Some(FileSpan::new(file, span));
            expiry.remove(&slot);
        }
        for &(slot, at) in &d.expiries {
            expiry.insert(slot, at);
        }
        if d.sparse_nnz > 0 {
            let sp = SparseIndex::read(&cdir.join(SPARSE_FILE), rows)?;
            if sp.nnz() as u64 != d.sparse_nnz {
                return Err(corrupt_chunk(
                    id,
                    format!("sparse_nnz {} != sparse.bin nnz {}", d.sparse_nnz, sp.nnz()),
                ));
            }
            for i in 0..rows {
                sparse.push_row(sp.row(i).as_ref());
            }
        } else {
            for _ in 0..rows {
                sparse.push_row(None);
            }
        }
        state.indexed_fields = d.indexed_fields;
        state.sparse_nnz += d.sparse_nnz;
        paths.push(cdir.join("payloads.bin"));
        chunks.push(Chunk {
            id,
            from,
            rows,
            patches: d.patches.iter().map(|&(s, _)| s).collect(),
            file,
        });
        bitmap = d.tombstone_words;
    }
    let n = state.slot_to_id.len();
    let dead = ChunkedBitset::from_words(&bitmap, n);
    for s in 0..n {
        let is_dead = dead.get(s);
        if state.tombstones[s] && !is_dead {
            return Err(UltrafineError::CorruptIndex(format!(
                "slot {s} is deleted in Main but live in the last chunk's bitmap"
            )));
        }
        if is_dead {
            state.tombstones[s] = true;
            state.slot_to_id[s] = None;
            state.slot_to_doc_id[s] = None;
            spans[s] = None;
            expiry.remove(&(s as u32));
        } else if state.slot_to_id[s].is_none() || spans[s].is_none() {
            return Err(UltrafineError::CorruptIndex(format!(
                "slot {s} is live but has no id or payload"
            )));
        }
    }
    let mut expiries: Vec<(u32, u64)> = expiry.into_iter().collect();
    expiries.sort_unstable();
    state.expiries = expiries;

    let path_refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let payloads = PayloadStore::open_disk_files(&path_refs, spans)?;
    let norms = &state.doc_norms_q20;
    let vectors = Vectors::from_parts(
        index.expect("checked above"),
        &norms[..main_slots],
        parts
            .into_iter()
            .map(|(ix, from)| {
                let len = ix.len();
                (ix, &norms[from..from + len])
            })
            .collect(),
    )?;
    let disk = DiskLayout {
        main_gen,
        main_slots,
        chunks,
        slots: n,
        epoch: 0,
        main_file,
        ckpt_seq: manifest.last_seq,
        folding: 0,
    };
    Ok(Loaded {
        state,
        vectors: Some(vectors),
        payloads,
        sparse,
        disk,
    })
}
