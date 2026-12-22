//! Upsert, update, delete, payload-index and clear operations of `VerifiedStore`.

use super::VerifiedStore;
use super::inner::validate_exact_vector;
#[cfg(doc)]
use super::options::Durability;
#[cfg(doc)]
use super::types::ExactVector;
use super::types::{ExactRecord, UpsertRecord};
use super::version::{Planned, Update, plan_tombstones};
use crate::disk::wal::{WalOp, WalVector};
use crate::engine::{BULK_PAR_MIN_DOCS, padded_dim_for};
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::filter::index::FieldIndexType;
use crate::quant::FloatElem;
use crate::record_id::RecordId;
use crate::threads::fan_out;
use crate::ttl::validate_expiry;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelIterator,
    ParallelSlice, ParallelSliceMut,
};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::sync::Arc;

/// The stored scale wins; a different requested one is an error (it would silently change the
/// meaning of every stored weight). A store without one adopts the requested scale.
pub(super) fn resolve_sparse_scale(
    stored: Option<u32>,
    requested: Option<u32>,
) -> Result<Option<u32>> {
    match (stored, requested) {
        (Some(a), Some(b)) if a != b => Err(UltrafineError::InvalidParameter(format!(
            "sparse_scale {b} conflicts with the store's persisted scale {a}"
        ))),
        (Some(a), _) => Ok(Some(a)),
        (None, r) => Ok(r),
    }
}

/// One upsert's record and id, with its padded codes and Q20.20 norm.
type OpInput<'a, T> = ((&'a UpsertRecord<T>, &'a RecordId), (&'a [i16], &'a u64));

/// Set every key of `patch` in `dst`; where both hold an object, merge those instead.
fn merge_json_patch(dst: &mut Map<String, Value>, patch: Map<String, Value>) {
    for (key, value) in patch {
        match (dst.get_mut(&key), value) {
            (Some(Value::Object(old)), Value::Object(new)) => merge_json_patch(old, new),
            (_, value) => {
                dst.insert(key, value);
            }
        }
    }
}

/// A payload must be a JSON object with a valid reserved expiry key.
fn validate_payload(payload: &Value) -> Result<()> {
    if !payload.is_object() {
        return Err(UltrafineError::InvalidParameter(
            "a payload must be a JSON object".to_string(),
        ));
    }
    validate_expiry(payload)
}

fn encode_payload_json(payload: &Value) -> Vec<u8> {
    serde_json::to_vec(payload).expect("serde_json::Value serialization is infallible")
}

impl VerifiedStore {
    /// Idempotent upsert: creates new records (a UUID v4 id when `id` is `None`) and overwrites
    /// existing ids, returning the ids in input order. `f32` and `f64` records holding the same
    /// values store the same codes.
    ///
    /// # Errors
    /// `DimMismatch` when a vector's length differs from the store's dimension (or, on an empty
    /// store, from the first record's); `NonFiniteVector`, `NormOutOfRange`; `InvalidParameter`
    /// for a payload that is not an object or has a bad expiry, or a record of 4 GiB or more
    /// (with [`Durability::Manual`], only at the checkpoint); `Io` / `CorruptIndex` when a
    /// replaced record's payload cannot be read. Nothing is written on error.
    ///
    /// Every write also fails with `ReadOnlyStore`, `StoreClosed` or `StorePoisoned` on a
    /// handle that cannot write, and with `Io` when the WAL append or sync fails, which poisons
    /// the handle. A compaction or checkpoint that a write makes due and that fails without
    /// harming the store does not fail the write: see [`StoreStats::maintenance_error`].
    ///
    /// [`StoreStats::maintenance_error`]: crate::StoreStats::maintenance_error
    pub fn upsert<T: FloatElem>(&self, records: Vec<UpsertRecord<T>>) -> Result<Vec<RecordId>> {
        self.write_records(&HashSet::new(), records)
    }

    /// Replace the documents `doc_ids`: [`Self::upsert`] `records` and delete every other record
    /// of those documents, as one write. Searches and a store reopened after a crash see all of
    /// it or none, and on an error nothing is deleted or written. A document without a record in
    /// `records` is deleted. Returns the ids of `records` in input order.
    ///
    /// Use it to store a new version of a document split into several records:
    /// [`Self::upsert`] alone keeps the old records whose ids are not written again.
    ///
    /// # Errors
    /// `InvalidParameter` for a record whose `doc_id` is not in `doc_ids`; otherwise those of
    /// [`Self::upsert`].
    ///
    /// # Example
    ///
    /// ```
    /// use ultrafine_vec::{Metric, UpsertRecord, VerifiedStore};
    ///
    /// # fn main() -> ultrafine_vec::Result<()> {
    /// let store = VerifiedStore::in_memory(Some(2), Metric::Cosine)?;
    /// let chunk = |x: f32| UpsertRecord::new(vec![x, 1.0]).with_doc_id("a");
    /// store.upsert(vec![chunk(1.0), chunk(2.0), chunk(3.0)])?;
    /// store.replace_documents(&["a"], vec![chunk(4.0)])?;
    /// assert_eq!(store.len(), 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn replace_documents<T: FloatElem>(
        &self,
        doc_ids: &[impl AsRef<str>],
        records: Vec<UpsertRecord<T>>,
    ) -> Result<Vec<RecordId>> {
        let doc_ids: HashSet<&str> = doc_ids.iter().map(AsRef::as_ref).collect();
        for rec in &records {
            if !rec.doc_id.as_deref().is_some_and(|d| doc_ids.contains(d)) {
                return Err(UltrafineError::InvalidParameter(format!(
                    "a record's doc_id must be one of the replaced documents, got {:?}",
                    rec.doc_id
                )));
            }
        }
        self.write_records(&doc_ids, records)
    }

    /// Upsert `records` and delete the other records of `doc_ids`, as one write.
    fn write_records<T: FloatElem>(
        &self,
        doc_ids: &HashSet<&str>,
        records: Vec<UpsertRecord<T>>,
    ) -> Result<Vec<RecordId>> {
        if records.is_empty() && !doc_ids.is_empty() {
            self.mutate(
                |guard| {
                    guard.ensure_writable()?;
                    plan_tombstones(guard, guard.doc_slots_except(doc_ids, &[]))
                },
                |guard, slots| guard.tombstone_slots(&slots),
            )?;
            return Ok(Vec::new());
        }
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let n = records.len();
                if n == 0 {
                    return Ok(Planned::Done(Vec::new()));
                }
                let first_dim = guard.dim.unwrap_or_else(|| records[0].vector.len());
                let padded_dim = padded_dim_for(first_dim)?;
                guard.check_slot_capacity(n)?;
                for rec in &records {
                    if rec.vector.len() != first_dim {
                        return Err(UltrafineError::DimMismatch {
                            expected: first_dim,
                            got: rec.vector.len(),
                        });
                    }
                    validate_payload(&rec.payload)?;
                }

                let mut padded_all = vec![0i16; n * padded_dim];
                let mut norms = vec![0u64; n];
                self.threads.run(None, |t| {
                    if n >= BULK_PAR_MIN_DOCS
                        && let Some(nw) = fan_out(t)
                    {
                        let min_len = n.div_ceil(nw * 4).max(1);
                        records
                            .par_iter()
                            .zip(padded_all.par_chunks_mut(padded_dim))
                            .zip(norms.par_iter_mut())
                            .with_min_len(min_len)
                            .try_for_each(|((rec, dst), norm_out)| {
                                *norm_out = T::prepare_unit_into(&rec.vector, dst)?;
                                Ok::<(), UltrafineError>(())
                            })
                    } else {
                        for ((rec, dst), norm_out) in records
                            .iter()
                            .zip(padded_all.chunks_mut(padded_dim))
                            .zip(norms.iter_mut())
                        {
                            *norm_out = T::prepare_unit_into(&rec.vector, dst)?;
                        }
                        Ok(())
                    }
                })?;

                let ids: Vec<RecordId> = records
                    .iter()
                    .map(|rec| rec.id.unwrap_or_else(RecordId::random))
                    .collect();
                guard.precheck_overwrite_payloads(&ids)?;
                let stale = guard.doc_slots_except(doc_ids, &ids);
                guard.precheck_slot_payloads(stale.iter().copied())?;

                let mut wal_ops: Vec<WalOp> = if guard.logs_to_wal() {
                    let build_op = |((rec, &id), (padded, &norm)): OpInput<'_, T>| WalOp::Upsert {
                        id,
                        doc_id: rec.doc_id.clone(),
                        vec: WalVector {
                            codes: padded[..first_dim].to_vec(),
                            norm_q20: norm,
                        },
                        payload_json: encode_payload_json(&rec.payload),
                        sparse: rec.sparse.as_ref().filter(|v| v.nnz() > 0).cloned(),
                    };
                    self.threads.run(None, |t| {
                        if n >= BULK_PAR_MIN_DOCS
                            && let Some(nw) = fan_out(t)
                        {
                            let min_len = n.div_ceil(nw * 4).max(1);
                            records
                                .par_iter()
                                .zip(ids.par_iter())
                                .zip(padded_all.par_chunks(padded_dim).zip(norms.par_iter()))
                                .with_min_len(min_len)
                                .map(build_op)
                                .collect()
                        } else {
                            records
                                .iter()
                                .zip(ids.iter())
                                .zip(padded_all.chunks(padded_dim).zip(norms.iter()))
                                .map(build_op)
                                .collect()
                        }
                    })
                } else {
                    Vec::new()
                };
                if guard.logs_to_wal() {
                    wal_ops.extend(stale.iter().map(|&slot| WalOp::Delete {
                        id: guard.slot_to_id[slot],
                    }));
                }
                Ok(Planned::Apply {
                    ops: wal_ops,
                    change: (first_dim, padded_all, norms, records, ids, stale),
                })
            },
            |guard, (first_dim, padded_all, norms, records, ids, stale)| {
                let n = records.len();
                guard.ensure_dim_and_index(first_dim)?;
                let vectors = guard.vectors.as_mut().expect("vectors initialized");
                let start_slot = self
                    .threads
                    .run(None, |t| vectors.push_batch(&padded_all, &norms, t))?;
                guard.reserve_slots(n);
                for (i, ((rec, &id), &norm)) in records
                    .into_iter()
                    .zip(ids.iter())
                    .zip(norms.iter())
                    .enumerate()
                {
                    let UpsertRecord {
                        doc_id,
                        payload,
                        sparse,
                        ..
                    } = rec;
                    let sparse = sparse.filter(|v| v.nnz() > 0);
                    guard.register_pushed_slot(
                        start_slot + i,
                        id,
                        doc_id,
                        norm,
                        payload,
                        sparse.as_ref(),
                    )?;
                }
                guard.tombstone_slots(&stale)?;
                Ok(ids)
            },
        )
    }

    /// Idempotent upsert of already-quantized [`ExactVector`]s (the lossless import side of
    /// [`Self::list_page`] with vectors): the codes and norm are stored as given, so an export →
    /// `upsert_exact` round trip is bit-identical, including search scores and certificates.
    ///
    /// # Errors
    /// `DimMismatch`; `InvalidParameter` for a code outside `[-S_REF, S_REF]`, a norm outside the
    /// Q20.20 range, or a payload that is not an object or has a bad expiry; the read and write
    /// errors listed on [`Self::upsert`]. Nothing is written for an invalid record.
    pub fn upsert_exact(&self, records: Vec<ExactRecord>) -> Result<Vec<RecordId>> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let n = records.len();
                if n == 0 {
                    return Ok(Planned::Done(Vec::new()));
                }
                let first_dim = guard.dim.unwrap_or(records[0].vector.codes.len());
                let padded_dim = padded_dim_for(first_dim)?;
                guard.check_slot_capacity(n)?;
                for rec in &records {
                    if rec.vector.codes.len() != first_dim {
                        return Err(UltrafineError::DimMismatch {
                            expected: first_dim,
                            got: rec.vector.codes.len(),
                        });
                    }
                    validate_exact_vector(&rec.vector.codes, rec.vector.norm_q20)?;
                    validate_payload(&rec.payload)?;
                }
                let ids: Vec<RecordId> = records.iter().map(|rec| rec.id).collect();
                guard.precheck_overwrite_payloads(&ids)?;
                let wal_ops: Vec<WalOp> = if guard.logs_to_wal() {
                    records
                        .iter()
                        .map(|rec| WalOp::Upsert {
                            id: rec.id,
                            doc_id: rec.doc_id.clone(),
                            vec: WalVector {
                                codes: rec.vector.codes.clone(),
                                norm_q20: rec.vector.norm_q20,
                            },
                            payload_json: encode_payload_json(&rec.payload),
                            sparse: rec.sparse.clone().filter(|v| v.nnz() > 0),
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let mut padded_all = vec![0i16; n * padded_dim];
                for (rec, dst) in records.iter().zip(padded_all.chunks_mut(padded_dim)) {
                    dst[..first_dim].copy_from_slice(&rec.vector.codes);
                }
                Ok(Planned::Apply {
                    ops: wal_ops,
                    change: (first_dim, padded_all, records, ids),
                })
            },
            |guard, (first_dim, padded_all, records, ids)| {
                let n = records.len();
                guard.ensure_dim_and_index(first_dim)?;
                let norms: Vec<u64> = records.iter().map(|r| r.vector.norm_q20).collect();
                let vectors = guard.vectors.as_mut().expect("vectors initialized");
                let start_slot = self
                    .threads
                    .run(None, |t| vectors.push_batch(&padded_all, &norms, t))?;
                guard.reserve_slots(n);
                for (i, rec) in records.into_iter().enumerate() {
                    guard.register_pushed_slot(
                        start_slot + i,
                        rec.id,
                        rec.doc_id,
                        rec.vector.norm_q20,
                        rec.payload,
                        rec.sparse.as_ref().filter(|v| v.nnz() > 0),
                    )?;
                }
                guard.maybe_auto_compact();
                Ok(ids)
            },
        )
    }

    /// Strict update-only: replaces the vector (keeping the payload when `payload` is `None`)
    /// and/or the payload of `id`. Returns `Ok(false)` if `id` does not exist, was deleted or
    /// has expired; never creates or resurrects a record. [`Self::replace_payload`] is the
    /// payload-only form, which needs no vector type.
    ///
    /// # Errors
    /// `DimMismatch`, `NonFiniteVector`, `NormOutOfRange` for the vector; `InvalidParameter`
    /// for a payload that is not an object or has a bad expiry; `Io` / `CorruptIndex` when the
    /// old payload cannot be read; the write errors listed on [`Self::upsert`].
    pub fn update<T: FloatElem>(
        &self,
        id: impl Into<RecordId>,
        vector: Option<&[T]>,
        payload: Option<Value>,
    ) -> Result<bool> {
        let id = id.into();
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let Some(slot) = guard.visible_slot(id) else {
                    return Ok(Planned::Done(false));
                };
                if let Some(ref p) = payload {
                    validate_payload(p)?;
                }
                let need_wal = guard.logs_to_wal();
                if let Some(vec) = vector {
                    let dim = guard.dim.expect("dim set for existing record");
                    if vec.len() != dim {
                        return Err(UltrafineError::DimMismatch {
                            expected: dim,
                            got: vec.len(),
                        });
                    }
                    let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
                    let (padded_i16, norm) = T::prepare_unit_padded(vec, padded_dim)?;
                    // The new vector takes a fresh slot and tombstones `slot`.
                    guard.check_slot_capacity(1)?;
                    guard.precheck_slot_payloads([slot])?;
                    let doc_id = guard.slot_to_doc_id[slot].clone();
                    let new_payload = match payload {
                        Some(p) => p,
                        None => guard.payloads.read_value(slot)?,
                    };
                    let sparse = guard.sparse.row(slot);
                    let ops = if need_wal {
                        vec![WalOp::Upsert {
                            id,
                            doc_id: doc_id.clone(),
                            vec: WalVector {
                                codes: padded_i16[..dim].to_vec(),
                                norm_q20: norm,
                            },
                            payload_json: encode_payload_json(&new_payload),
                            sparse: sparse.clone(),
                        }]
                    } else {
                        Vec::new()
                    };
                    let change = Update::Vector {
                        doc_id,
                        padded_i16,
                        norm,
                        payload: new_payload,
                        sparse,
                    };
                    Ok(Planned::Apply { ops, change })
                } else if let Some(new_payload) = payload {
                    let ops = if need_wal {
                        vec![WalOp::UpdatePayload {
                            id,
                            payload_json: encode_payload_json(&new_payload),
                        }]
                    } else {
                        Vec::new()
                    };
                    let old = if guard.meta_index.has_fields() {
                        Some(guard.payloads.read_value(slot)?)
                    } else {
                        None
                    };
                    let change = Update::Payload {
                        slot,
                        payload: new_payload,
                        old,
                    };
                    Ok(Planned::Apply { ops, change })
                } else {
                    Ok(Planned::Done(true))
                }
            },
            |guard, change| {
                match change {
                    Update::Vector {
                        doc_id,
                        padded_i16,
                        norm,
                        payload,
                        sparse,
                    } => {
                        guard.insert_slot(
                            id,
                            doc_id,
                            &padded_i16,
                            norm,
                            payload,
                            sparse.as_ref(),
                        )?;
                        guard.maybe_auto_compact();
                    }
                    Update::Payload { slot, payload, old } => {
                        guard.replace_payload(slot, payload, old)?;
                    }
                }
                Ok(true)
            },
        )
    }

    /// Strict payload replacement: [`Self::update`] with no vector. Returns `Ok(false)` if `id`
    /// does not exist, was deleted or has expired.
    ///
    /// # Errors
    /// Those of [`Self::update`] for the payload.
    pub fn replace_payload(&self, id: impl Into<RecordId>, payload: Value) -> Result<bool> {
        self.update::<f32>(id, None, Some(payload))
    }

    /// Strict partial payload merge (`patch` must be a JSON object): deep-merges keys into the
    /// existing payload for `id`. Returns `Ok(false)` if `id` is missing or deleted.
    ///
    /// # Errors
    /// `InvalidParameter` when `patch` is not an object or the merged payload has a bad expiry;
    /// `Io` / `CorruptIndex` when the old payload cannot be read; the write errors listed on
    /// [`Self::upsert`].
    pub fn patch_payload(&self, id: impl Into<RecordId>, patch: Value) -> Result<bool> {
        let id = id.into();
        let Value::Object(patch) = patch else {
            return Err(UltrafineError::InvalidParameter(
                "patch_payload requires a JSON object".to_string(),
            ));
        };
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let Some(slot) = guard.visible_slot(id) else {
                    return Ok(Planned::Done(false));
                };
                let old_payload = guard.payloads.read_value(slot)?;
                let mut new_payload = old_payload.clone();
                if let Value::Object(fields) = &mut new_payload {
                    merge_json_patch(fields, patch);
                }
                validate_expiry(&new_payload)?;
                let ops = if guard.logs_to_wal() {
                    vec![WalOp::UpdatePayload {
                        id,
                        payload_json: encode_payload_json(&new_payload),
                    }]
                } else {
                    Vec::new()
                };
                Ok(Planned::Apply {
                    ops,
                    change: (slot, old_payload, new_payload),
                })
            },
            |guard, (slot, old, new)| {
                guard.replace_payload(slot, new, Some(old))?;
                Ok(true)
            },
        )
    }

    /// Create (or rebuild) an opt-in metadata index on `field` (supports dotted nested keys).
    ///
    /// # Errors
    /// `InvalidParameter` for an empty `field`; `Io` / `CorruptIndex` when a payload cannot be
    /// read; the write errors listed on
    /// [`Self::upsert`]. A WAL-durable store checkpoints to record the index; if that fails the
    /// handle is poisoned.
    pub fn create_payload_index(&self, field: &str, kind: FieldIndexType) -> Result<()> {
        if field.is_empty() {
            return Err(UltrafineError::InvalidParameter(
                "indexed field name must be non-empty".to_string(),
            ));
        }
        let mut guard = self.write_lock();
        guard.ensure_writable()?;
        guard.build_payload_index(field, kind)?;
        if guard.wal_durable() {
            guard.checkpoint_inner()?;
            self.checkpoint_succeeded(&guard);
        }
        Ok(())
    }

    /// Drop an opt-in metadata index by field name, returning `true` if it existed.
    ///
    /// # Errors
    /// As [`Self::create_payload_index`], without the `field` check.
    pub fn drop_payload_index(&self, field: &str) -> Result<bool> {
        let mut guard = self.write_lock();
        guard.ensure_writable()?;
        let removed = Arc::make_mut(&mut guard.meta_index).drop_field(field);
        if removed && guard.wal_durable() {
            guard.checkpoint_inner()?;
            self.checkpoint_succeeded(&guard);
        }
        Ok(removed)
    }

    /// List configured opt-in metadata indexes (`(field, FieldIndexType)` sorted by field name).
    #[must_use]
    pub fn list_payload_indexes(&self) -> Vec<(String, FieldIndexType)> {
        self.read_inner().meta_index.schema()
    }

    /// Delete records by id (silent on missing IDs). Returns count deleted.
    ///
    /// # Errors
    /// The write errors listed on [`Self::upsert`].
    pub fn delete(&self, ids: &[RecordId]) -> Result<usize> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let mut seen = HashSet::new();
                let slots: Vec<usize> = ids
                    .iter()
                    .filter_map(|&id| guard.slot_of(id))
                    .filter(|&slot| seen.insert(slot))
                    .collect();
                plan_tombstones(guard, slots)
            },
            |guard, slots| guard.tombstone_slots(&slots),
        )
    }

    /// Cascade delete all slots sharing `doc_id`. Returns count deleted.
    ///
    /// # Errors
    /// The write errors listed on [`Self::upsert`].
    pub fn delete_by_doc_id(&self, doc_id: &str) -> Result<usize> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let slots = guard
                    .doc_slots_of(doc_id)
                    .into_iter()
                    .map(|s| s as usize)
                    .collect();
                plan_tombstones(guard, slots)
            },
            |guard, slots| guard.tombstone_slots(&slots),
        )
    }

    /// Delete all live records matching `filter`. Returns count deleted.
    ///
    /// # Errors
    /// `Io` / `CorruptIndex` when `filter` needs a payload that cannot be read; the write errors
    /// listed on [`Self::upsert`].
    pub fn delete_by_filter(&self, filter: &FilterExpr) -> Result<usize> {
        let writer = self.lock_writer();
        let missing = !self
            .read_inner()
            .meta_index
            .missing_indexes(filter)
            .is_empty();
        if missing {
            let mut guard = self.write_inner();
            guard.ensure_writable()?;
            guard.build_missing_indexes(filter)?;
        }
        self.mutate_holding_writer(
            writer,
            |guard| {
                guard.ensure_writable()?;
                let matching = guard.eval_filter_bitmap(filter, None)?;
                let slots = matching.iter().map(|s| s as usize).collect();
                plan_tombstones(guard, slots)
            },
            |guard, slots| guard.tombstone_slots(&slots),
        )
    }

    /// Physically delete every record whose `expires_at_ms <= now` (store clock), as ordinary
    /// `Delete` WAL ops. Returns the number purged.
    ///
    /// Reads already hide expired records, so a purge at `t` is unobservable to any read at
    /// `t' >= t` (Lean `purge_sound` (`Wal/Model.lean`)); it only reclaims space. If the wall clock steps
    /// backwards past `t`, records purged at `t` stay gone although they would be visible again.
    ///
    /// # Errors
    /// The write errors listed on [`Self::upsert`].
    pub fn purge_expired(&self) -> Result<usize> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let Some(expired) = guard.expired_now() else {
                    return Ok(Planned::Done(0));
                };
                let slots = expired.iter().map(|s| s as usize).collect();
                plan_tombstones(guard, slots)
            },
            |guard, slots| guard.tombstone_slots(&slots),
        )
    }

    /// Remove all records from the store (retaining configured `dim`, `metric`, and payload indexes).
    ///
    /// # Errors
    /// The write errors listed on [`Self::upsert`].
    pub fn clear(&self) -> Result<()> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                Ok(Planned::Apply {
                    ops: vec![WalOp::Clear],
                    change: (),
                })
            },
            |guard, ()| guard.clear_state(),
        )
    }
}
