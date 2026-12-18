//! `StoreInner`: the state behind the store lock, and its mutation / persistence path.

use super::*;

pub(super) struct StoreInner {
    pub(super) name: String,
    pub(super) metric: Metric,
    pub(super) dim: Option<usize>,
    pub(super) index: Option<VerifiedIndex>,
    pub(super) slot_to_id: Vec<Option<String>>,
    pub(super) slot_to_doc_id: Vec<Option<String>>,
    /// id / doc id → slots, built on first use.
    pub(super) ids: LazyIds,
    pub(super) payloads: PayloadStore,
    pub(super) meta_index: MetadataIndex,
    /// Q20.20 norms: the persisted integer truth.
    pub(super) doc_norms_q20: Vec<u64>,
    /// Runtime `{N_d, U_d}` stream of the integer Dot / L2 map (built from `doc_norms_q20` and
    /// the index's persisted `u_sq`; never persisted itself).
    pub(super) doc_recs: Vec<DocRec>,
    /// Running maximum of `doc_norms_q20` (an upper bound after deletes; exact after reloads).
    pub(super) max_norm_q20: u64,
    pub(super) tombstones: ChunkedBitset,
    pub(super) live_count: usize,
    pub(super) persist_dir: Option<PathBuf>,
    pub(super) auto_persist: bool,
    pub(super) use_mmap: bool,
    pub(super) config: StoreConfig,
    pub(super) gen_id: u64,
    pub(super) last_seq: u64,
    /// Appended with no store lock held; the writer mutex serializes appends.
    pub(super) wal: Option<Arc<Mutex<WalWriter>>>,
    pub(super) dir_lock: Option<DirLock>,
    pub(super) closed: bool,
    pub(super) read_only: bool,
    pub(super) metadata: BTreeMap<String, String>,
    /// Slot-layout identity for [`ListCursor`]: fresh at construction/open and re-drawn
    /// whenever slots are renumbered (`compact`, `clear`).
    pub(super) layout_epoch: u64,
    /// Records carrying the reserved `expires_at_ms` payload key (TTL as data).
    pub(super) expiry: ExpiryIndex,
    pub(super) clock: Arc<dyn Clock>,
    /// Read-only handles: bytes of the generation WAL reflected in memory (header + applied
    /// frames), i.e. the prefix `backup` copies. `None` for writers (they flush and copy the
    /// whole file).
    pub(super) applied_wal_len: Option<u64>,
    /// Per-slot sparse rows (empty rows for slots without one) and their postings.
    pub(super) sparse: SparseIndex,
    /// The collection's float → `u16` sparse weight scale, persisted in the manifest.
    pub(super) sparse_scale: Option<u32>,
    /// WAL durability shared outside the lock: group-commit leader sync and poisoning.
    pub(super) wal_sync: Arc<WalSync>,
    /// `GroupCommit`, or `Batched` with a sync due: the last seq this call appended, to be made
    /// durable after unlocking.
    pub(super) pending_sync: Option<u64>,
    /// The auto-compaction threshold was crossed by this call: compact after releasing the
    /// write lock (`VerifiedStore::mutate`).
    pub(super) compact_due: bool,
}

/// A compacted generation built from a shared view of the store by
/// [`StoreInner::compact_build`] and swapped in by [`StoreInner::compact_install`]. Valid only
/// while no write lands in between (the caller holds the store's writer mutex throughout).
pub(super) struct Compacted {
    live_slots: Vec<usize>,
    n_slots: usize,
    index: VerifiedIndex,
    payloads: PayloadStore,
    slot_to_id: Vec<Option<String>>,
    slot_to_doc_id: Vec<Option<String>>,
    norms: Vec<u64>,
    tombstones: ChunkedBitset,
    expiry: ExpiryIndex,
    sparse: SparseIndex,
    unique_doc_ids: Option<bool>,
    /// Persisted stores: the generation written to disk (everything but its WAL and manifest).
    disk: Option<CompactedGen>,
}

/// One call's frames, appended before the call is applied ([`append_frames`]).
pub(super) struct Appended {
    pub(super) last_seq: u64,
    /// `Batched`: the append made a sync due, run after the writer mutex is released.
    pub(super) sync_due: bool,
    pub(super) checkpoint_due: bool,
}

/// Append one call's frames with no store lock held; the caller holds the writer mutex. A
/// failed write poisons the store (a torn frame would hide every later one from replay).
pub(super) fn append_frames(
    wal: &Mutex<WalWriter>,
    sync: &WalSync,
    config: &StoreConfig,
    ops: &[WalOp],
) -> Result<Appended> {
    sync.check()?;
    let mut wal = wal.lock().unwrap_or_else(PoisonError::into_inner);
    let last_seq = wal.append_batch(ops).map_err(|e| sync.poison(e))?;
    sync.note_appended(last_seq);
    Ok(Appended {
        last_seq,
        sync_due: wal.take_sync_due(),
        checkpoint_due: wal.should_checkpoint(config),
    })
}

struct CompactedGen {
    dir: PathBuf,
    old_gen: u64,
    next_gen: u64,
}

/// One store slot's map record. Store rows are quantized unit vectors, so
/// `U_d <= u_sq_bound(dim) < 2^32` (ingest guarantees it, `upsert_exact` enforces it).
///
/// # Errors
/// `CorruptIndex` when a loaded `u_sq` exceeds `u_sq_bound(dim)`: the integer Dot / L2 map sizes
/// its shift and its 32-bit record field from that bound.
pub(super) fn doc_rec(norm_q20: u64, u_sq: u64, dim: usize) -> Result<DocRec> {
    if u_sq > u_sq_bound(dim) {
        return Err(UltrafineError::CorruptIndex(format!(
            "u_sq {u_sq} exceeds the unit-vector bound {} for dim {dim}",
            u_sq_bound(dim)
        )));
    }
    let u_sq = u32::try_from(u_sq).map_err(|_| {
        UltrafineError::CorruptIndex(format!("u_sq {u_sq} does not fit the 32-bit record"))
    })?;
    Ok(DocRec { norm_q20, u_sq })
}

/// The runtime `DocRec` stream and norm maximum for persisted norms over `index`.
pub(super) fn doc_recs(q20: &[u64], index: Option<&VerifiedIndex>) -> Result<(Vec<DocRec>, u64)> {
    let recs = match index {
        Some(idx) => q20
            .iter()
            .enumerate()
            .map(|(slot, &n)| doc_rec(n, idx.u_sq(slot), idx.dim()))
            .collect::<Result<_>>()?,
        None => Vec::new(),
    };
    Ok((recs, q20.iter().copied().max().unwrap_or(0)))
}

pub(super) fn validate_exact_vector(codes: &[i16], norm_q20: u64) -> Result<()> {
    if norm_q20 >= NORM_Q20_LIMIT {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector norm_q20 must be < 2^40, got {norm_q20}"
        )));
    }
    if let Some(&c) = codes.iter().find(|&&c| i64::from(c).abs() > S_REF) {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector code {c} outside [-{S_REF}, {S_REF}]"
        )));
    }
    // Ingest contract: the row is a quantized unit vector, so its squared norm obeys the same
    // bound as ingest (the integer Dot / L2 map sizes its shift and its 32-bit record field from it).
    let u_sq: u64 = codes
        .iter()
        .map(|&c| (i64::from(c) * i64::from(c)) as u64)
        .sum();
    if u_sq > u_sq_bound(codes.len()) {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector squared norm {u_sq} exceeds the unit-vector bound {} for dim {}",
            u_sq_bound(codes.len()),
            codes.len()
        )));
    }
    // Ingest contract: `norm_q20 == 0` exactly for the zero vector, whose codes are all zero
    // (a nonzero vector always has a code of magnitude >= S_REF / sqrt(dim) > 0.5).
    if (norm_q20 == 0) != codes.iter().all(|&c| c == 0) {
        return Err(UltrafineError::InvalidParameter(format!(
            "exact vector norm_q20 must be 0 exactly when all codes are 0, got norm_q20 {norm_q20}"
        )));
    }
    Ok(())
}

impl StoreInner {
    /// Install compacted norms; `self.index` must already be the matching index.
    pub(super) fn set_norms(&mut self, q20: Vec<u64>) -> Result<()> {
        (self.doc_recs, self.max_norm_q20) = doc_recs(&q20, self.index.as_ref())?;
        self.doc_norms_q20 = q20;
        Ok(())
    }

    /// Exact stored vector of a live `slot` (unpadded codes + norm).
    pub(super) fn exact_vector(&self, slot: usize, scratch: &mut Vec<i16>) -> ExactVector {
        let idx = self.index.as_ref().expect("live slot implies an index");
        let dim = self.dim.expect("live slot implies a dimension");
        scratch.resize(idx.padded_dim(), 0);
        let codes = idx.exact_doc_slice(slot, scratch)[..dim].to_vec();
        ExactVector {
            codes,
            norm_q20: self.doc_norms_q20[slot],
        }
    }

    /// Single choke point for every mutation: rejects writes once the store is closed.
    /// Also rejects writes on stores opened with [`VerifiedStore::open_readonly`].
    /// Slot of `id` if it is live and not expired at the store clock's `now`.
    pub(super) fn visible_slot(&self, id: &str) -> Option<usize> {
        let slot = self.slot_of(id)?;
        (!self.expiry.is_expired(slot, self.clock.now_ms())).then_some(slot)
    }

    pub(super) fn visible_count(&self) -> usize {
        self.live_count - self.expiry.expired_count(self.clock.now_ms())
    }

    /// Expired-but-unpurged slots at `now`, or `None` when none (the fast path).
    pub(super) fn expired_now(&self) -> Option<RoaringBitmap> {
        self.expiry.expired_bitmap(self.clock.now_ms())
    }

    pub(super) fn ensure_writable(&self) -> Result<()> {
        self.wal_sync.check()?;
        if self.closed {
            return Err(UltrafineError::StoreClosed {
                name: self.name.clone(),
            });
        }
        if self.read_only {
            return Err(UltrafineError::ReadOnlyStore {
                name: self.name.clone(),
            });
        }
        Ok(())
    }

    pub(super) fn ensure_dim_and_index(&mut self, dim: usize) -> Result<()> {
        if self.dim.is_some() {
            return Ok(());
        }
        let _ = padded_dim_for(dim)?;
        let idx = if self.use_mmap && !self.read_only {
            if let Some(ref dir) = self.persist_dir {
                fs::create_dir_all(dir)?;
                VerifiedIndex::from_f32_mmap(dim, &[], &dir.join("exact_i16.bin"))?
            } else {
                VerifiedIndex::empty(dim)?
            }
        } else {
            VerifiedIndex::empty(dim)?
        };
        self.dim = Some(dim);
        self.index = Some(idx);
        Ok(())
    }

    fn id_index(&self) -> &IdIndex {
        self.ids
            .get(&self.slot_to_id, &self.slot_to_doc_id, &self.tombstones)
    }

    /// Live slot of `id` (expired or not).
    pub(super) fn slot_of(&self, id: &str) -> Option<usize> {
        self.id_index().slot(id, &self.slot_to_id)
    }

    /// Live slots sharing `doc_id`, in insertion order.
    pub(super) fn doc_slots_of(&self, doc_id: &str) -> &[u32] {
        self.id_index()
            .doc_slots(doc_id, &self.slot_to_doc_id)
            .unwrap_or_default()
    }

    pub(super) fn tombstone_slot(&mut self, slot: usize) -> Result<()> {
        debug_assert!(!self.tombstones.get(slot));
        self.ids
            .get_mut(&self.slot_to_id, &self.slot_to_doc_id, &self.tombstones)
            .remove(slot, &self.slot_to_id, &self.slot_to_doc_id);
        let old_payload = if self.meta_index.has_fields() {
            Some(self.payloads.read_value(slot)?)
        } else {
            None
        };
        self.meta_index.remove_slot(slot, old_payload.as_ref());
        self.expiry.remove(slot);
        self.tombstones.set(slot, true);
        self.live_count -= 1;
        self.payloads.clear_slot(slot);
        self.slot_to_id[slot] = None;
        self.slot_to_doc_id[slot] = None;
        Ok(())
    }

    pub(super) fn check_slot_capacity(&self, add: usize) -> Result<()> {
        // Slots are u32 throughout (id index, payload and expiry bitmaps).
        if self.slot_to_id.len().saturating_add(add) > u32::MAX as usize {
            return Err(UltrafineError::InvalidParameter(
                "store is full: at most 2^32 - 1 slots (compact to reclaim deleted ones)".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn precheck_overwrite_payloads(&self, ids: &[String]) -> Result<()> {
        self.precheck_slot_payloads(ids.iter().filter_map(|id| self.slot_of(id)))
    }

    /// Read the disk payloads that tombstoning `slots` reads for payload-index maintenance, so a
    /// damaged frame fails the plan, before anything is logged or applied.
    pub(super) fn precheck_slot_payloads(
        &self,
        slots: impl IntoIterator<Item = usize>,
    ) -> Result<()> {
        if self.meta_index.has_fields() && self.payloads.is_disk_backed() {
            for slot in slots {
                let _ = self.payloads.read_value(slot)?;
            }
        }
        Ok(())
    }

    pub(super) fn reserve_slots(&mut self, add: usize) {
        self.slot_to_id.reserve(add);
        self.slot_to_doc_id.reserve(add);
        self.payloads.reserve(add);
        self.doc_norms_q20.reserve(add);
        self.doc_recs.reserve(add);
        self.tombstones.reserve(add);
    }

    pub(super) fn register_pushed_slot(
        &mut self,
        slot: usize,
        id: String,
        doc_id: Option<String>,
        norm_q20: u64,
        payload: Value,
        sparse: Option<&SparseVector>,
    ) -> Result<()> {
        if let Some(old_slot) = self.slot_of(&id) {
            self.tombstone_slot(old_slot)?;
        }
        let idx = self.index.as_ref().expect("index initialized");
        let rec = doc_rec(norm_q20, idx.u_sq(slot), idx.dim())?;
        self.slot_to_id.push(Some(id));
        self.slot_to_doc_id.push(doc_id);
        self.ids
            .get_mut(&self.slot_to_id, &self.slot_to_doc_id, &self.tombstones)
            .insert(slot, &self.slot_to_id, &self.slot_to_doc_id);
        self.meta_index.insert_slot(slot, &payload);
        self.expiry.set(slot, expiry_of(&payload));
        self.payloads.push(payload);
        self.max_norm_q20 = self.max_norm_q20.max(norm_q20);
        self.doc_norms_q20.push(norm_q20);
        self.doc_recs.push(rec);
        self.tombstones.push(false);
        self.sparse.push_row(sparse);
        self.live_count += 1;
        Ok(())
    }

    pub(super) fn insert_slot(
        &mut self,
        id: String,
        doc_id: Option<String>,
        padded_i16: &[i16],
        norm_q20: u64,
        payload: Value,
        sparse: Option<&SparseVector>,
    ) -> Result<()> {
        self.check_slot_capacity(1)?;
        self.precheck_overwrite_payloads(std::slice::from_ref(&id))?;
        let slot = self
            .index
            .as_mut()
            .expect("index initialized")
            .push_i16_padded(padded_i16);
        self.register_pushed_slot(slot, id, doc_id, norm_q20, payload, sparse)
    }

    pub(super) fn save_gen_files(&self, gen_dir: &Path) -> Result<Vec<Option<PayloadSpan>>> {
        fs::create_dir_all(gen_dir)?;
        if let Some(ref idx) = self.index {
            idx.save(gen_dir)?;
        }
        let slots_to_write: Vec<Option<usize>> = (0..self.tombstones.len())
            .map(|s| (!self.tombstones.get(s)).then_some(s))
            .collect();
        let spans = self
            .payloads
            .write_generation(&slots_to_write, &gen_dir.join("payloads.bin"))?;
        let indexed_fields = self.meta_index.schema();
        write_store_state(
            gen_dir,
            &self.name,
            self.metric,
            self.dim,
            &self.slot_to_id,
            &self.slot_to_doc_id,
            &spans,
            &self.doc_norms_q20,
            &self.tombstones.to_bools(),
            &indexed_fields,
            &self.expiry.entries(),
            &self.sparse,
        )?;
        checksum::write_checksums(gen_dir)?;
        sync_dir(gen_dir)?;
        Ok(spans)
    }

    pub(super) fn write_generation_snapshot(
        &self,
        dir: &Path,
        old_gen: u64,
    ) -> Result<(u64, Vec<Option<PayloadSpan>>, WalWriter)> {
        fs::create_dir_all(dir)?;
        let next_gen = old_gen + 1;
        let gen_dir = dir.join(gen_dir_name(next_gen));
        let spans = self.save_gen_files(&gen_dir)?;

        let wal_name = wal_file_name(next_gen);
        let new_wal = WalWriter::create_new(
            &dir.join(&wal_name),
            next_gen,
            self.last_seq,
            self.config.fsync_policy,
        )?;

        let manifest = Manifest {
            format_version: MANIFEST_FORMAT_VERSION,
            gen_id: next_gen,
            wal_file: wal_name,
            dim: self.dim,
            metric: self.metric,
            last_seq: self.last_seq,
            metadata: self.metadata.clone(),
            sparse_scale: self.sparse_scale,
            unique_doc_ids: self.ids.doc_ids_unique_if_known(),
        };
        write_manifest_atomic(dir, &manifest)?;
        Ok((next_gen, spans, new_wal))
    }

    pub(super) fn checkpoint_to_dir(&mut self, dir: &Path, is_primary_dir: bool) -> Result<()> {
        let old_gen = if is_primary_dir {
            self.gen_id
        } else if dir.join("manifest.json").exists() {
            read_manifest(dir)?.gen_id
        } else {
            0
        };
        let (next_gen, spans, new_wal) = self.write_generation_snapshot(dir, old_gen)?;
        let gen_dir = dir.join(gen_dir_name(next_gen));

        if is_primary_dir {
            if self.use_mmap && self.index.is_some() {
                drop(self.index.take());
                self.index = Some(VerifiedIndex::load(&gen_dir, true)?);
            }
            self.payloads = PayloadStore::open_disk(&gen_dir.join("payloads.bin"), spans)?;
            self.gen_id = next_gen;
            self.install_wal(new_wal)?;
        }

        cleanup_previous_gen(dir, old_gen);
        Ok(())
    }

    pub(super) fn checkpoint_inner(&mut self) -> Result<()> {
        self.ensure_writable()?;
        let Some(dir) = self.persist_dir.clone() else {
            return Ok(());
        };
        // A failed checkpoint may have switched the manifest but not the writer: poison.
        self.checkpoint_to_dir(&dir, true)
            .map_err(|e| self.wal_sync.poison(e))
    }

    /// Sync the WAL now (any policy), poisoning the store on failure. The caller holds the
    /// writer mutex, so every appended frame is applied and `last_seq` covers it.
    pub(super) fn sync_wal(&self) -> Result<()> {
        let Some(mut wal) = self.wal_lock() else {
            return Ok(());
        };
        if let Err(e) = wal.flush() {
            return Err(self.wal_sync.poison(e));
        }
        self.wal_sync.mark_durable(self.last_seq);
        Ok(())
    }

    /// Start appending to `wal` (everything up to `last_seq` is durable: a fresh generation
    /// or a synced replay). `GroupCommit` and `Batched` keep a second handle for syncing
    /// outside the lock.
    pub(super) fn install_wal(&mut self, mut wal: WalWriter) -> Result<()> {
        let file = match self.config.fsync_policy {
            FsyncPolicy::GroupCommit => Some(wal.try_clone_file()?),
            FsyncPolicy::EveryOp | FsyncPolicy::Batched { .. } => {
                wal.defer_sync();
                Some(wal.try_clone_file()?)
            }
            FsyncPolicy::None => None,
        };
        self.wal_sync.reset(file, self.last_seq);
        self.wal = Some(Arc::new(Mutex::new(wal)));
        Ok(())
    }

    /// Persist `self.metadata` per the rule documented on `VerifiedStore::set_metadata`.
    pub(super) fn persist_metadata(&mut self) -> Result<()> {
        let Some(dir) = self.persist_dir.clone() else {
            return Ok(());
        };
        if dir.join("manifest.json").exists() {
            let mut manifest = read_manifest(&dir)?;
            manifest.metadata = self.metadata.clone();
            return write_manifest_atomic(&dir, &manifest);
        }
        if self.auto_persist {
            self.checkpoint_inner()
        } else {
            Ok(())
        }
    }

    /// After a write was applied: record its appended frames (`last_seq`, the sync it leaves
    /// to the caller) and run a checkpoint it made due. An `auto_persist` store that has no
    /// WAL yet writes its first generation instead.
    pub(super) fn finish_applied(&mut self, appended: Option<Appended>) -> Result<()> {
        if !self.auto_persist || self.persist_dir.is_none() {
            return Ok(());
        }
        if self.wal.is_none() {
            return self.checkpoint_inner();
        }
        let Some(a) = appended else {
            return Ok(());
        };
        self.last_seq = a.last_seq;
        match self.config.fsync_policy {
            FsyncPolicy::GroupCommit => self.pending_sync = Some(a.last_seq),
            FsyncPolicy::Batched { .. } if a.sync_due => self.pending_sync = Some(a.last_seq),
            FsyncPolicy::EveryOp | FsyncPolicy::Batched { .. } | FsyncPolicy::None => {}
        }
        if a.checkpoint_due {
            self.checkpoint_inner()?;
        }
        Ok(())
    }

    /// Whether writes are logged: an `auto_persist` store with an open WAL.
    pub(super) fn logs_to_wal(&self) -> bool {
        self.auto_persist && self.persist_dir.is_some() && self.wal.is_some()
    }

    /// The WAL writer, locked (`None` without a WAL).
    pub(super) fn wal_lock(&self) -> Option<MutexGuard<'_, WalWriter>> {
        self.wal
            .as_deref()
            .map(|w| w.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Replace the payload of live `slot`, keeping payload indexes and TTL in step. `old` is the
    /// current payload when the caller has already read it.
    pub(super) fn replace_payload(
        &mut self,
        slot: usize,
        new: Value,
        old: Option<Value>,
    ) -> Result<()> {
        if self.meta_index.has_fields() {
            let old = match old {
                Some(v) => v,
                None => self.payloads.read_value(slot)?,
            };
            self.meta_index.update_slot(slot, &old, &new);
        }
        self.expiry.set(slot, expiry_of(&new));
        self.payloads.set(slot, new);
        Ok(())
    }

    /// Tombstone `slots` (live, distinct) and flag an auto-compaction if one is due.
    pub(super) fn tombstone_slots(&mut self, slots: &[usize]) -> Result<usize> {
        for &slot in slots {
            self.tombstone_slot(slot)?;
        }
        self.maybe_auto_compact();
        Ok(slots.len())
    }

    /// Flag a compaction once tombstones reach `auto_compact_tombstone_ratio`; the calling
    /// write runs it after releasing the write lock.
    pub(super) fn maybe_auto_compact(&mut self) {
        let Some(ratio) = self.config.auto_compact_tombstone_ratio else {
            return;
        };
        let total = self.tombstones.len();
        let dead = total.saturating_sub(self.live_count);
        if total > 0 && (dead as f64 / total as f64) >= ratio {
            self.compact_due = true;
        }
    }

    pub(super) fn apply_wal_op(&mut self, op: WalOp) -> Result<()> {
        match op {
            WalOp::Upsert {
                id,
                doc_id,
                vec,
                payload_json,
                sparse,
            } => {
                let payload: Value = serde_json::from_slice(&payload_json).map_err(|e| {
                    UltrafineError::CorruptWal(format!("invalid WAL payload JSON: {e}"))
                })?;
                let raw_dim = vec.dim();
                if let Some(d) = self.dim
                    && raw_dim != d
                {
                    return Err(UltrafineError::CorruptWal(format!(
                        "WAL upsert dim mismatch: expected {d}, got {raw_dim}"
                    )));
                }
                let padded_dim = padded_dim_for(raw_dim)?;
                validate_exact_vector(&vec.codes, vec.norm_q20)
                    .map_err(|e| UltrafineError::CorruptWal(e.to_string()))?;
                let mut padded_i16 = vec![0i16; padded_dim];
                padded_i16[..raw_dim].copy_from_slice(&vec.codes);
                let norm = vec.norm_q20;
                self.ensure_dim_and_index(raw_dim)?;
                self.insert_slot(id, doc_id, &padded_i16, norm, payload, sparse.as_ref())?;
            }
            WalOp::Delete { id } => {
                if let Some(slot) = self.slot_of(&id) {
                    self.tombstone_slot(slot)?;
                }
            }
            WalOp::UpdatePayload { id, payload_json } => {
                let payload: Value = serde_json::from_slice(&payload_json).map_err(|e| {
                    UltrafineError::CorruptWal(format!("invalid WAL payload JSON: {e}"))
                })?;
                if let Some(slot) = self.slot_of(&id) {
                    self.replace_payload(slot, payload, None)?;
                }
            }
            WalOp::Clear => self.clear_state()?,
        }
        Ok(())
    }

    /// Drop every record (keeping `dim`, metric, schema and metadata).
    pub(super) fn clear_state(&mut self) -> Result<()> {
        let dim = self.dim;
        self.index = None;
        self.slot_to_id.clear();
        self.slot_to_doc_id.clear();
        self.ids.reset(Some(true));
        self.payloads.clear();
        self.meta_index.clear_data();
        self.expiry.clear();
        self.doc_recs.clear();
        self.doc_norms_q20.clear();
        self.max_norm_q20 = 0;
        self.tombstones.clear();
        self.sparse.clear();
        self.layout_epoch = fresh_layout_epoch();
        self.live_count = 0;
        self.dim = None;
        if let Some(d) = dim {
            self.ensure_dim_and_index(d)?;
        }
        Ok(())
    }

    /// Build the compacted generation from a shared view: the slow part of `compact()` (index
    /// rewrite, payloads, state file, checksums, directory sync), so readers keep running.
    /// `None` when the store has no index. On a persisted store the new generation directory is
    /// complete on return but not live: no manifest names it yet.
    pub(super) fn compact_build(&self, threads: &ThreadBudget) -> Result<Option<Compacted>> {
        let Some(old_idx) = self.index.as_ref() else {
            return Ok(None);
        };
        let n_slots = old_idx.len();
        let mut live_slots = Vec::with_capacity(self.live_count);
        let mut slot_to_id = Vec::with_capacity(self.live_count);
        let mut slot_to_doc_id = Vec::with_capacity(self.live_count);
        let mut norms = Vec::with_capacity(self.live_count);
        for old_slot in 0..n_slots {
            if self.tombstones.get(old_slot) {
                continue;
            }
            live_slots.push(old_slot);
            let id = self.slot_to_id[old_slot]
                .clone()
                .expect("live slot must have id");
            slot_to_id.push(Some(id));
            slot_to_doc_id.push(self.slot_to_doc_id[old_slot].clone());
            norms.push(self.doc_norms_q20[old_slot]);
        }
        let tombstones = vec![false; self.live_count];
        let expiry = self.expiry.remapped(&live_slots);
        let sparse = self.sparse.compacted(&live_slots);
        let unique_doc_ids = self.ids.doc_ids_unique_if_known();

        let (index, payloads, disk) = if let Some(dir) = self
            .persist_dir
            .clone()
            .filter(|_| self.use_mmap || self.auto_persist)
        {
            let next_gen = self.gen_id + 1;
            let gen_dir = dir.join(gen_dir_name(next_gen));
            let index = threads.run(None, |t| {
                old_idx.compact_streaming_to_dir_with(&live_slots, &gen_dir, self.use_mmap, t)
            })?;
            let opt_slots: Vec<Option<usize>> = live_slots.iter().copied().map(Some).collect();
            let payload_path = gen_dir.join("payloads.bin");
            let spans = self.payloads.write_generation(&opt_slots, &payload_path)?;
            write_store_state(
                &gen_dir,
                &self.name,
                self.metric,
                self.dim,
                &slot_to_id,
                &slot_to_doc_id,
                &spans,
                &norms,
                &tombstones,
                &self.meta_index.schema(),
                &expiry.entries(),
                &sparse,
            )?;
            checksum::write_checksums(&gen_dir)?;
            sync_dir(&gen_dir)?;
            let payloads = PayloadStore::open_disk(&payload_path, spans)?;
            let disk = CompactedGen {
                dir,
                old_gen: self.gen_id,
                next_gen,
            };
            (index, payloads, Some(disk))
        } else {
            let index = threads.run(None, |t| old_idx.compact_in_memory_with(&live_slots, t))?;
            let mut vals = Vec::with_capacity(self.live_count);
            for &old_slot in &live_slots {
                vals.push(Some(self.payloads.read_value(old_slot)?));
            }
            (index, PayloadStore::from_memory_values(vals), None)
        };
        Ok(Some(Compacted {
            live_slots,
            n_slots,
            index,
            payloads,
            slot_to_id,
            slot_to_doc_id,
            norms,
            tombstones: ChunkedBitset::from_bools(&tombstones),
            expiry,
            sparse,
            unique_doc_ids,
            disk,
        }))
    }

    /// Make `c` live: on a persisted store write its WAL and the manifest naming it, then swap
    /// it in and delete the previous generation. Requires that no write landed since
    /// [`Self::compact_build`] (same `last_seq`, slots, payload index schema).
    pub(super) fn compact_install(&mut self, c: Compacted) -> Result<()> {
        let Compacted {
            live_slots,
            n_slots,
            index,
            payloads,
            slot_to_id,
            slot_to_doc_id,
            norms,
            tombstones,
            expiry,
            sparse,
            unique_doc_ids,
            disk,
        } = c;
        let new_wal = match &disk {
            Some(d) => {
                let wal_name = wal_file_name(d.next_gen);
                let wal = WalWriter::create_new(
                    &d.dir.join(&wal_name),
                    d.next_gen,
                    self.last_seq,
                    self.config.fsync_policy,
                )?;
                let manifest = Manifest {
                    format_version: MANIFEST_FORMAT_VERSION,
                    gen_id: d.next_gen,
                    wal_file: wal_name,
                    dim: self.dim,
                    metric: self.metric,
                    last_seq: self.last_seq,
                    metadata: self.metadata.clone(),
                    sparse_scale: self.sparse_scale,
                    unique_doc_ids,
                };
                write_manifest_atomic(&d.dir, &manifest)?;
                Some(wal)
            }
            None => None,
        };
        self.layout_epoch = fresh_layout_epoch();
        // Drops the old index, which maps files of the previous generation.
        self.index = Some(index);
        self.payloads = payloads;
        self.meta_index.remap(&live_slots, n_slots);
        self.slot_to_id = slot_to_id;
        self.slot_to_doc_id = slot_to_doc_id;
        // Slots are renumbered: rebuild on the next id use.
        self.ids.reset(unique_doc_ids);
        self.set_norms(norms)?;
        self.tombstones = tombstones;
        self.expiry = expiry;
        self.sparse = sparse;
        if let (Some(d), Some(wal)) = (disk, new_wal) {
            self.gen_id = d.next_gen;
            self.install_wal(wal)?;
            cleanup_previous_gen(&d.dir, d.old_gen);
        }
        Ok(())
    }
}
