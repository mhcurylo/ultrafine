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

/// Read `store_state.bin` (columns agree in length by construction) and check what the store
/// relies on: norms below 2^40, an id on exactly the live slots, and no doc id or payload on
/// a dead one.
pub(super) fn read_store_state(state_dir: &Path) -> Result<PersistedStoreState> {
    let state = crate::state_file::read(state_dir)?;
    if let Some(q) = state.doc_norms_q20.iter().find(|&&q| q >= NORM_Q20_LIMIT) {
        return Err(UltrafineError::CorruptIndex(format!(
            "store_state.bin norm_q20 {q} is not below 2^40"
        )));
    }
    let bad_slot = (0..state.tombstones.len()).find(|&s| {
        let dead = state.tombstones[s];
        dead == state.slot_to_id[s].is_some()
            || (dead && (state.slot_to_doc_id[s].is_some() || state.payload_spans[s].is_some()))
    });
    if let Some(s) = bad_slot {
        return Err(UltrafineError::CorruptIndex(format!(
            "store_state.bin slot {s}: id, doc id or payload disagrees with its tombstone"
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
        let table = checksum::read_checksums(state_dir)?;
        let expected = table.as_ref().and_then(|t| {
            t.files
                .iter()
                .find(|f| f.name == "index.ufv")
                .map(|f| (f, t.block_bytes))
        });
        let idx = VerifiedIndex::load_checked(state_dir, use_mmap, expected)?;
        if state.dim != Some(idx.dim()) {
            return Err(UltrafineError::CorruptIndex(format!(
                "store_state dim {:?} != index dim {}",
                state.dim,
                idx.dim()
            )));
        }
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

/// Payload metadata index, live count, `Some(doc_id)` count and expiries of a loaded generation.
/// The id index is not built here: it is built on first use (`StoreInner::ids`).
pub(super) fn build_loaded_slot_maps(
    state: &PersistedStoreState,
    payloads: &PayloadStore,
) -> Result<(MetadataIndex, usize, usize, ExpiryIndex)> {
    let n_slots = state.slot_to_id.len();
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
    let mut some_doc_id_count = 0usize;
    for (slot, _) in state
        .tombstones
        .iter()
        .enumerate()
        .filter(|&(_, &dead)| !dead)
    {
        live_count += 1;
        if state.slot_to_doc_id[slot].is_some() {
            some_doc_id_count += 1;
        }
        if has_indexed {
            payloads.with_value(slot, |payload| meta_index.insert_slot(slot, payload))?;
        } else {
            meta_index.mark_live_only(slot);
        }
    }
    Ok((meta_index, live_count, some_doc_id_count, expiry))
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
