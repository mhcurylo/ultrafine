//! Persisted generation state: `store_state.json`, loading and generation cleanup.

use super::*;

pub(super) static STATE_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(super) fn fresh_layout_epoch() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    h.finish()
}

#[derive(Serialize)]
pub(super) struct PersistedStoreStateRef<'a> {
    pub(super) name: &'a str,
    pub(super) metric: Metric,
    pub(super) dim: Option<usize>,
    pub(super) slot_to_id: &'a [Option<String>],
    pub(super) slot_to_doc_id: &'a [Option<String>],
    pub(super) payload_spans: &'a [Option<PayloadSpan>],
    pub(super) doc_norms_q20: &'a [u64],
    pub(super) tombstones: &'a [bool],
    pub(super) indexed_fields: &'a [(String, FieldIndexType)],
    pub(super) expiries: &'a [(u32, u64)],
    /// Terms in `sparse.bin` (absent file and field when 0).
    #[serde(skip_serializing_if = "is_zero_u64")]
    pub(super) sparse_nnz: u64,
}

#[derive(Deserialize)]
pub(super) struct PersistedStoreState {
    pub(super) name: String,
    pub(super) metric: Metric,
    pub(super) dim: Option<usize>,
    pub(super) slot_to_id: Vec<Option<String>>,
    pub(super) slot_to_doc_id: Vec<Option<String>>,
    pub(super) payload_spans: Vec<Option<PayloadSpan>>,
    pub(super) doc_norms_q20: Vec<u64>,
    pub(super) tombstones: Vec<bool>,
    #[serde(default)]
    pub(super) indexed_fields: Vec<(String, FieldIndexType)>,
    /// `(slot, expires_at_ms)` for live slots; `None` in pre-TTL states (rebuilt by a scan).
    #[serde(default)]
    pub(super) expiries: Option<Vec<(u32, u64)>>,
    #[serde(default)]
    pub(super) sparse_nnz: u64,
}

pub(super) fn is_zero_u64(x: &u64) -> bool {
    *x == 0
}

pub(super) fn temp_state_path(target: &Path) -> PathBuf {
    let id = STATE_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    target.with_file_name(format!(".store_state.json.tmp.{pid}.{id}"))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_store_state_json(
    gen_dir: &Path,
    name: &str,
    metric: Metric,
    dim: Option<usize>,
    slot_to_id: &[Option<String>],
    slot_to_doc_id: &[Option<String>],
    payload_spans: &[Option<PayloadSpan>],
    doc_norms_q20: &[u64],
    tombstones: &[bool],
    indexed_fields: &[(String, FieldIndexType)],
    expiries: &[(u32, u64)],
    sparse: &SparseIndex,
) -> Result<()> {
    let sparse_path = gen_dir.join(SPARSE_FILE);
    if sparse.nnz() > 0 {
        sparse.write(&sparse_path)?;
    } else if sparse_path.exists() {
        fs::remove_file(&sparse_path)?;
    }
    let state = PersistedStoreStateRef {
        name,
        metric,
        dim,
        slot_to_id,
        slot_to_doc_id,
        payload_spans,
        doc_norms_q20,
        tombstones,
        indexed_fields,
        expiries,
        sparse_nnz: sparse.nnz() as u64,
    };
    let state_path = gen_dir.join("store_state.json");
    let tmp_path = temp_state_path(&state_path);
    {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        let mut w = BufWriter::new(file);
        // A serde_json error here can only come from the writer (I/O); keep it an I/O error.
        serde_json::to_writer(&mut w, &state).map_err(std::io::Error::from)?;
        w.flush()?;
        crate::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
    }
    fs::rename(&tmp_path, &state_path)?;
    Ok(())
}

/// Parse `store_state.json` and check that its per-slot arrays agree in length.
pub(super) fn read_store_state(state_dir: &Path) -> Result<PersistedStoreState> {
    let state_file = File::open(state_dir.join("store_state.json"))?;
    let state: PersistedStoreState = serde_json::from_reader(BufReader::new(state_file))
        .map_err(|e| UltrafineError::CorruptIndex(format!("corrupt store_state.json: {e}")))?;

    let n_slots = state.slot_to_id.len();
    if state.slot_to_doc_id.len() != n_slots
        || state.doc_norms_q20.len() != n_slots
        || state.tombstones.len() != n_slots
        || state.payload_spans.len() != n_slots
    {
        return Err(UltrafineError::CorruptIndex(
            "store_state.json array length mismatch".to_string(),
        ));
    }
    if let Some(q) = state.doc_norms_q20.iter().find(|&&q| q >= NORM_Q20_LIMIT) {
        return Err(UltrafineError::CorruptIndex(format!(
            "store_state.json norm_q20 {q} is not below 2^40"
        )));
    }
    Ok(state)
}

pub(super) fn load_state_and_index(
    state_dir: &Path,
    use_mmap: bool,
) -> Result<(
    PersistedStoreState,
    Option<VerifiedIndex>,
    PayloadStore,
    SparseIndex,
)> {
    let state = read_store_state(state_dir)?;
    let n_slots = state.slot_to_id.len();

    let payloads =
        PayloadStore::open_disk(&state_dir.join("payloads.bin"), state.payload_spans.clone())?;

    let index = if state.dim.is_some() && state_dir.join("index.ufv").exists() {
        let idx = VerifiedIndex::load(state_dir, use_mmap)?;
        if idx.len() != n_slots {
            return Err(UltrafineError::CorruptIndex(format!(
                "store_state slot count {n_slots} != index len {}",
                idx.len()
            )));
        }
        Some(idx)
    } else {
        if n_slots > 0 {
            return Err(UltrafineError::CorruptIndex(
                "store_state has slots without index.ufv".to_string(),
            ));
        }
        None
    };

    let sparse = if state.sparse_nnz > 0 {
        let sp = SparseIndex::read(&state_dir.join(SPARSE_FILE), n_slots)?;
        if sp.nnz() as u64 != state.sparse_nnz {
            return Err(UltrafineError::CorruptIndex(format!(
                "store_state sparse_nnz {} != sparse.bin nnz {}",
                state.sparse_nnz,
                sp.nnz()
            )));
        }
        sp
    } else {
        SparseIndex::with_empty_rows(n_slots)
    };

    Ok((state, index, payloads, sparse))
}

pub(super) type LoadedSlotMaps = (
    HashMap<String, usize>,
    HashMap<String, Vec<usize>>,
    MetadataIndex,
    usize,
    ExpiryIndex,
);

pub(super) fn build_loaded_slot_maps(
    state: &PersistedStoreState,
    payloads: &PayloadStore,
) -> Result<LoadedSlotMaps> {
    let mut id_to_slot = HashMap::new();
    let mut doc_id_to_slots: HashMap<String, Vec<usize>> = HashMap::new();
    let mut meta_index = MetadataIndex::new();
    for (field, kind) in &state.indexed_fields {
        meta_index.create_empty_field(field.clone(), *kind);
    }
    let has_indexed = meta_index.has_fields();
    let n_slots = state.slot_to_id.len();
    let mut expiry = match state.expiries {
        Some(ref entries) => {
            if entries
                .iter()
                .any(|&(slot, _)| slot as usize >= n_slots || state.tombstones[slot as usize])
            {
                return Err(UltrafineError::CorruptIndex(
                    "store_state.json expiries reference a dead slot".to_string(),
                ));
            }
            ExpiryIndex::from_entries(entries)
        }
        None => ExpiryIndex::default(),
    };
    let scan_expiry = state.expiries.is_none();
    let mut live_count = 0usize;
    for slot in 0..state.slot_to_id.len() {
        if state.tombstones[slot] {
            continue;
        }
        live_count += 1;
        if let Some(ref id) = state.slot_to_id[slot] {
            id_to_slot.insert(id.clone(), slot);
        }
        if let Some(ref did) = state.slot_to_doc_id[slot] {
            doc_id_to_slots.entry(did.clone()).or_default().push(slot);
        }
        if has_indexed || scan_expiry {
            payloads.with_value(slot, |payload| {
                if has_indexed {
                    meta_index.insert_slot(slot, payload);
                } else {
                    meta_index.mark_live_only(slot);
                }
                expiry.set(slot, expiry_of(payload));
            })?;
        } else {
            meta_index.mark_live_only(slot);
        }
    }
    Ok((id_to_slot, doc_id_to_slots, meta_index, live_count, expiry))
}

pub(super) fn cleanup_previous_gen(dir: &Path, old_gen: u64) {
    if old_gen > 0 {
        let old_gen_dir = dir.join(gen_dir_name(old_gen));
        if old_gen_dir.exists() {
            let _ = fs::remove_dir_all(old_gen_dir);
        }
        let old_wal = dir.join(wal_file_name(old_gen));
        if old_wal.exists() {
            let _ = fs::remove_file(old_wal);
        }
    }
}
