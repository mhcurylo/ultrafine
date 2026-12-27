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
//! Main and the chunks are segments of one format ([`crate::disk::segment`]). Recovery reads them
//! in manifest order (rows extend the columns, patches replace payloads), applies the last
//! bitmap, then replays the WAL. Deletion only ever
//! sets bits between full generations (clear and compaction write one), so each bitmap is a
//! superset of the deletions every earlier file records.

use super::inner::{DELTA_CAP, DELTA_MIN, StoreInner};
use super::persist::{in_segment, map_written, read_segment, write_segment};
use super::vectors::{VectorPart, Vectors};
use crate::disk::durable::rename;
use crate::disk::manifest::delta_dir_name;
use crate::disk::manifest::{
    FORMAT_VERSION, Manifest, Staging, gen_dir_name, next_gen_id, read_manifest,
};
use crate::disk::segment::Segment;
use crate::disk::wal::WalWriter;
use crate::engine::VerifiedIndex;
use crate::error::{Result, UltrafineError};
use crate::filter::index::FieldIndexType;
use crate::payload::{FileSpan, PayloadFile};
use crate::payload::{PayloadSpan, PayloadStore};
use crate::record_id::RecordId;
use crate::sparse::SparseIndex;
use crate::util::bitset::ChunkedBitset;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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

    /// Write the chunk `plan` describes, a fresh WAL and the manifest naming them into `staging`
    /// (of the store's own directory), ready to commit. Reads only.
    pub(super) fn write_chunk(
        &self,
        staging: &mut Staging,
        plan: ChunkPlan,
    ) -> Result<WrittenChunk> {
        let ChunkPlan {
            keep,
            from,
            patches,
        } = plan;
        let n = self.slot_to_id.len();
        let next = next_gen_id(self.gen_id)?;
        let cdir = staging.claim(&delta_dir_name(next))?;
        fs::create_dir(&cdir)?;
        let rows = from..n;
        let mut files = Vec::with_capacity(5);
        if !rows.is_empty() {
            let vectors = self.vectors.as_ref().expect("a plan requires vectors");
            files.extend(vectors.save_range(rows.clone(), &cdir)?);
        }
        let mut write: Vec<Option<usize>> = rows
            .clone()
            .map(|s| (!self.tombstones.get(s)).then_some(s))
            .collect();
        write.extend(patches.iter().map(|&s| Some(s as usize)));
        let (all, payload_crcs) =
            self.payloads
                .write_generation_hashed(&write, &cdir.join("payloads.bin"), |s| {
                    self.slot_to_id[s]
                })?;
        files.push(payload_crcs);
        let (row_spans, patch_spans) = all.split_at(rows.len());
        let mut sparse = SparseIndex::with_empty_rows(0);
        for s in rows.clone() {
            sparse.push_row(self.sparse.row(s).as_ref());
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
        let segment = Segment {
            from: from as u64,
            dim: self.dim,
            sparse_nnz: sparse.nnz() as u64,
            indexed_fields: self.meta_index.schema(),
            ids: rows.clone().map(|s| self.slot_to_id[s]).collect(),
            doc_ids: rows
                .clone()
                .map(|s| self.slot_to_doc_id[s].clone())
                .collect(),
            payload_spans: row_spans.to_vec(),
            doc_norms_q20: rows.clone().map(|s| self.doc_norms_q20[s]).collect(),
            patches: patch_entries.clone(),
            expiries,
            tombstone_words: self.tombstones.words(),
        };
        write_segment(&cdir, &segment, files, |path| sparse.write_hashed(path))?;
        let file = PayloadFile::open(&cdir.join("payloads.bin"))?;
        let spans = rows
            .zip(row_spans)
            .filter_map(|(s, sp)| sp.map(|sp| (s, sp)))
            .chain(patch_entries.iter().map(|&(s, sp)| (s as usize, sp)))
            .collect();

        let wal = self.stage_wal(staging, next)?;
        let mut chunk_ids = self.disk.chunk_ids();
        chunk_ids.truncate(keep);
        chunk_ids.push(next);
        let manifest = self.manifest(next, self.disk.main_gen, chunk_ids);
        staging.ready(&manifest)?;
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

    /// Switch to the committed chunk `w`; requires that no write landed since it was written.
    /// Returns the committed manifest for orphan cleanup after the version is published.
    pub(super) fn install_chunk(&mut self, w: WrittenChunk) -> Result<Manifest> {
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
        Ok(manifest)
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
    /// Last, so that an uncommitted Main is unmapped before its files are removed.
    staging: Staging,
}

/// A [`FoldedMain`] whose manifest is written: commit `staging`, then
/// [`StoreInner::fold_install`] `main`.
pub(super) struct StagedFold {
    pub(super) main: CommittedMain,
    pub(super) staging: Staging,
}

/// What [`StoreInner::fold_install`] swaps in.
pub(super) struct CommittedMain {
    main_id: u64,
    /// Chunks the new Main replaces.
    folded: usize,
    slots: usize,
    main_part: Option<VectorPart>,
    spans: Vec<Option<PayloadSpan>>,
    file: PayloadFile,
    manifest: Manifest,
}

impl StoreInner {
    /// Write this version, which must equal its persisted layout (`last_seq == ckpt_seq`, every
    /// chunk marked folding), as Main generation `gen_<last chunk id>`. Reads only. `StoreClosed`,
    /// with the files removed, once `cancel` is seen set between two files.
    pub(super) fn fold_write(&self, dir: &Path, cancel: &AtomicBool) -> Result<FoldedMain> {
        let d = &self.disk;
        debug_assert_eq!(d.folding, d.chunks.len());
        let main_id = d.chunks.last().map_or(d.main_gen, |c| c.id);
        // Written under a name cleanup leaves alone, renamed into place by `fold_stage`.
        let mut staging = Staging::new(dir);
        let gen_dir = staging.claim(&fold_dir_name(main_id))?;
        let (spans, table) = self.save_gen_files(&gen_dir, || {
            if cancel.load(Ordering::Acquire) {
                return Err(UltrafineError::StoreClosed {
                    name: self.name.clone(),
                });
            }
            Ok(())
        })?;
        let file = PayloadFile::open(&gen_dir.join("payloads.bin"))?;
        let slots = self.slot_to_id.len();
        let main_part = match self.vectors.as_ref() {
            Some(v) if self.use_mmap => Some(v.part_of(map_written(&gen_dir, &table)?, slots)?),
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
            staging,
        })
    }

    /// Move `f` to its final name and write the manifest that names it plus the chunks written
    /// since it was built, ready to commit; the caller holds the writer mutex, and has held
    /// `fold_io` since before `f` was written. `None` (and the files removed) when the layout it
    /// replaces is gone: a compaction, clear or full checkpoint ran meanwhile.
    pub(super) fn fold_stage(&self, dir: &Path, f: FoldedMain) -> Result<Option<StagedFold>> {
        debug_assert!(!self.closed, "close() waits for the fold");
        self.wal_sync.check()?;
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
            return Ok(None);
        }
        let mut staging = f.staging;
        let gen_dir = staging.claim(&gen_dir_name(f.main_id))?;
        rename(&dir.join(fold_dir_name(f.main_id)), &gen_dir)?;
        let mut manifest = read_manifest(dir)?;
        // The fold wrote its files in this version.
        manifest.format_version = FORMAT_VERSION;
        manifest.main_gen = f.main_id;
        manifest.chunks = d.chunks[k..].iter().map(|c| c.id).collect();
        staging.ready(&manifest)?;
        Ok(Some(StagedFold {
            main: CommittedMain {
                main_id: f.main_id,
                folded: k,
                slots: f.slots,
                main_part: f.main_part,
                spans: f.spans,
                file: f.file,
                manifest,
            },
            staging,
        }))
    }

    /// Switch Main to the committed `m` and keep the chunks written since it was built. Returns
    /// the committed manifest for orphan cleanup after the version is published.
    pub(super) fn fold_install(&mut self, m: CommittedMain) -> Result<Manifest> {
        let d = &self.disk;
        let unmapped: Vec<u32> = std::iter::once(d.main_file)
            .chain(d.chunks[..m.folded].iter().map(|c| c.file))
            .collect();
        let main_file = self.payloads.rebase_files(m.file, &m.spans, &unmapped)?;
        if let (Some(part), Some(v)) = (m.main_part, self.vectors.as_mut()) {
            v.rebase(part)?;
        }
        self.disk.chunks.drain(..m.folded);
        self.disk.main_gen = m.main_id;
        self.disk.main_slots = m.slots;
        self.disk.main_file = main_file;
        self.disk.folding = 0;
        Ok(m.manifest)
    }
}

/// A persisted store read from disk: Main plus every chunk, with the last bitmap applied. The
/// columns have one entry per slot.
pub(super) struct Loaded {
    pub(super) ids: Vec<RecordId>,
    pub(super) doc_ids: Vec<Option<String>>,
    pub(super) norms: Vec<u64>,
    pub(super) tombstones: ChunkedBitset,
    /// `(slot, expires_at_ms)` of live slots, ascending.
    pub(super) expiries: Vec<(u32, u64)>,
    pub(super) indexed_fields: Vec<(String, FieldIndexType)>,
    pub(super) vectors: Option<Vectors>,
    pub(super) payloads: PayloadStore,
    pub(super) sparse: SparseIndex,
    /// `epoch` is 0; the caller sets it.
    pub(super) disk: DiskLayout,
}

/// Append `src`, taking its buffer when `dst` is empty (the only segment of most stores).
fn append<T>(dst: &mut Vec<T>, src: Vec<T>) {
    if dst.is_empty() {
        *dst = src;
    } else {
        dst.extend(src);
    }
}

/// Read the segments `manifest` names in `dir`.
pub(super) fn load_layout(dir: &Path, manifest: &Manifest, use_mmap: bool) -> Result<Loaded> {
    let main_dir = dir.join(gen_dir_name(manifest.main_gen));
    let (main, main_index, mut sparse) =
        read_segment(&main_dir, use_mmap).map_err(|e| in_segment(&main_dir, e))?;
    // `dim` and the vectors are set together, so a Main with one has an index, also without rows.
    if main.dim.is_some() && main_index.is_none() {
        let e = UltrafineError::CorruptIndex("segment.bin has a dimension but no index.ufv".into());
        return Err(in_segment(&main_dir, e));
    }
    let main_slots = main.ids.len();
    let mut paths = vec![main_dir.join("payloads.bin")];
    let mut chunks = Vec::with_capacity(manifest.chunks.len());
    let mut parts: Vec<(VerifiedIndex, usize)> = Vec::new();
    let mut ids = Vec::new();
    let mut doc_ids = Vec::new();
    let mut norms = Vec::new();
    let mut spans: Vec<Option<FileSpan>> = Vec::new();
    let mut expiries = Vec::new();
    let mut indexed_fields = Vec::new();
    let mut deleted: Vec<u64> = Vec::new();
    let mut add = |seg_dir: &Path, file: u32, s: Segment| -> Result<Arc<[u32]>> {
        let from = ids.len();
        let bad = |why: String| Err(in_segment(seg_dir, UltrafineError::CorruptIndex(why)));
        if s.from != from as u64 {
            return bad(format!(
                "starts at slot {} but the segments before end at {from}",
                s.from
            ));
        }
        if s.dim != manifest.dim {
            return bad(format!(
                "dim {:?} != manifest dim {:?}",
                s.dim, manifest.dim
            ));
        }
        if deleted
            .iter()
            .zip(&s.tombstone_words)
            .any(|(before, now)| before & !now != 0)
        {
            return bad("a slot deleted in an earlier segment is live".to_string());
        }
        append(&mut ids, s.ids);
        append(&mut doc_ids, s.doc_ids);
        append(&mut norms, s.doc_norms_q20);
        spans.extend(
            s.payload_spans
                .into_iter()
                .map(|sp| sp.map(|sp| FileSpan::new(file, sp))),
        );
        let patched: Arc<[u32]> = s.patches.iter().map(|&(slot, _)| slot).collect();
        for &(slot, span) in &s.patches {
            spans[slot as usize] = Some(FileSpan::new(file, span));
        }
        // A patched slot's expiry is the one this segment gives it, if any.
        expiries.retain(|(slot, _)| patched.binary_search(slot).is_err());
        append(&mut expiries, s.expiries);
        indexed_fields = s.indexed_fields;
        deleted = s.tombstone_words;
        Ok(patched)
    };
    add(&main_dir, 0, main)?;
    for (file, &id) in (1u32..).zip(&manifest.chunks) {
        let cdir = dir.join(delta_dir_name(id));
        let (s, index, rows) = read_segment(&cdir, use_mmap).map_err(|e| in_segment(&cdir, e))?;
        let (from, n) = (s.from as usize, s.ids.len());
        let patches = add(&cdir, file, s)?;
        parts.extend(index.map(|ix| (ix, from)));
        for i in 0..n {
            sparse.push_row(rows.row(i).as_ref());
        }
        paths.push(cdir.join("payloads.bin"));
        chunks.push(Chunk {
            id,
            from,
            rows: n,
            patches,
            file,
        });
    }
    let slots = ids.len();
    let tombstones = ChunkedBitset::from_words(&deleted, slots);
    if !chunks.is_empty() {
        // Later segments delete slots of earlier ones.
        for slot in (0..slots).filter(|&s| tombstones.get(s)) {
            doc_ids[slot] = None;
            spans[slot] = None;
        }
        expiries.retain(|&(slot, _)| !tombstones.get(slot as usize));
        expiries.sort_unstable();
    }
    let path_refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let payloads = PayloadStore::open_disk_files(&path_refs, spans)?;
    let vectors = match main_index {
        Some(main) => {
            let parts = parts
                .into_iter()
                .map(|(ix, from)| {
                    let len = ix.len();
                    (ix, &norms[from..from + len])
                })
                .collect();
            Some(Vectors::from_parts(main, &norms[..main_slots], parts)?)
        }
        None if parts.is_empty() => None,
        None => {
            return Err(UltrafineError::CorruptIndex(
                "delta chunks on top of a Main without vectors".to_string(),
            ));
        }
    };
    Ok(Loaded {
        ids,
        doc_ids,
        norms,
        tombstones,
        expiries,
        indexed_fields,
        vectors,
        payloads,
        sparse,
        disk: DiskLayout {
            chunks,
            slots,
            ..DiskLayout::full(manifest.main_gen, main_slots, 0, manifest.last_seq)
        },
    })
}
