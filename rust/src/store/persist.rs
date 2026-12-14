//! Persisted generation state: `store_state.bin`, loading and generation cleanup.

use super::*;

pub(super) fn fresh_layout_epoch() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    h.finish()
}

pub(super) use crate::state_file::StoreState as PersistedStoreState;

/// Write a generation's `sparse.bin` (or remove it when empty), then its `store_state.bin`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_store_state(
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
    crate::state_file::write(
        gen_dir,
        &crate::state_file::StoreStateRef {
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
        },
    )
}

/// Read `store_state.bin` (columns agree in length by construction) and check its norms.
pub(super) fn read_store_state(state_dir: &Path) -> Result<PersistedStoreState> {
    let state = crate::state_file::read(state_dir)?;
    if let Some(q) = state.doc_norms_q20.iter().find(|&&q| q >= NORM_Q20_LIMIT) {
        return Err(UltrafineError::CorruptIndex(format!(
            "store_state.bin norm_q20 {q} is not below 2^40"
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
    let n_slots = state.slot_to_id.len();
    let live = state.tombstones.iter().filter(|&&t| !t).count();
    let mut id_to_slot = HashMap::with_capacity(live);
    let mut doc_id_to_slots: HashMap<String, Vec<usize>> = HashMap::with_capacity(
        state
            .slot_to_doc_id
            .iter()
            .zip(&state.tombstones)
            .filter(|(d, &t)| d.is_some() && !t)
            .count(),
    );
    let mut meta_index = MetadataIndex::new();
    for (field, kind) in &state.indexed_fields {
        meta_index.create_empty_field(field.clone(), *kind);
    }
    let has_indexed = meta_index.has_fields();
    if state
        .expiries
        .iter()
        .any(|&(slot, _)| slot as usize >= n_slots || state.tombstones[slot as usize])
    {
        return Err(UltrafineError::CorruptIndex(
            "store_state.bin expiries reference a dead slot".to_string(),
        ));
    }
    let expiry = ExpiryIndex::from_entries(&state.expiries);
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
        if has_indexed {
            payloads.with_value(slot, |payload| meta_index.insert_slot(slot, payload))?;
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
