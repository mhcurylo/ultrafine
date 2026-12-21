//! Upsert, update, delete, payload-index and clear operations of `VerifiedStore`.

use super::VerifiedStore;
use super::inner::validate_exact_vector;
use super::query::PaddedQuery;
#[cfg(doc)]
use super::types::ExactVector;
use super::types::{ExactRecord, UpsertRecord, UpsertRecordF64};
use super::version::{Planned, Update, plan_tombstones};
use crate::disk::wal::{WalOp, WalVector};
use crate::engine::{BULK_PAR_MIN_DOCS, padded_dim_for};
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::filter::index::FieldIndexType;
use crate::quant::{
    prepare_unit_f32_into, prepare_unit_f32_padded, prepare_unit_f64_into, prepare_unit_f64_padded,
};
use crate::sparse::SparseVector;
use crate::threads::fan_out;
use crate::ttl::validate_expiry;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelIterator,
    ParallelSlice, ParallelSliceMut,
};
use serde_json::Value;
use std::collections::HashSet;
use std::sync::Arc;
use uuid::Uuid;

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

trait FloatRecord: Sync {
    fn vector_len(&self) -> usize;
    fn payload(&self) -> &Value;
    fn doc_id(&self) -> Option<&str>;
    fn sparse(&self) -> Option<&SparseVector>;
    fn take_id(&mut self) -> Option<String>;
    fn into_parts(self) -> (Option<String>, Value, Option<SparseVector>);
    fn prepare_into(&self, dst: &mut [i16]) -> Result<u64>;
}

impl FloatRecord for UpsertRecord {
    fn vector_len(&self) -> usize {
        self.vector.len()
    }
    fn payload(&self) -> &Value {
        &self.payload
    }
    fn doc_id(&self) -> Option<&str> {
        self.doc_id.as_deref()
    }
    fn sparse(&self) -> Option<&SparseVector> {
        self.sparse.as_ref()
    }
    fn take_id(&mut self) -> Option<String> {
        self.id.take()
    }
    fn into_parts(self) -> (Option<String>, Value, Option<SparseVector>) {
        (self.doc_id, self.payload, self.sparse)
    }
    fn prepare_into(&self, dst: &mut [i16]) -> Result<u64> {
        prepare_unit_f32_into(&self.vector, dst)
    }
}

impl FloatRecord for UpsertRecordF64 {
    fn vector_len(&self) -> usize {
        self.vector.len()
    }
    fn payload(&self) -> &Value {
        &self.payload
    }
    fn doc_id(&self) -> Option<&str> {
        self.doc_id.as_deref()
    }
    fn sparse(&self) -> Option<&SparseVector> {
        self.sparse.as_ref()
    }
    fn take_id(&mut self) -> Option<String> {
        self.id.take()
    }
    fn into_parts(self) -> (Option<String>, Value, Option<SparseVector>) {
        (self.doc_id, self.payload, self.sparse)
    }
    fn prepare_into(&self, dst: &mut [i16]) -> Result<u64> {
        prepare_unit_f64_into(&self.vector, dst)
    }
}

fn merge_json_patch(existing: &Value, patch: &Value) -> Value {
    match (existing, patch) {
        (Value::Object(dst), Value::Object(src)) => {
            let mut merged = dst.clone();
            for (k, v) in src {
                let next = match merged.get(k) {
                    Some(prev @ Value::Object(_)) if v.is_object() => merge_json_patch(prev, v),
                    _ => v.clone(),
                };
                merged.insert(k.clone(), next);
            }
            Value::Object(merged)
        }
        _ => patch.clone(),
    }
}

fn encode_payload_json(payload: &Value) -> Vec<u8> {
    serde_json::to_vec(payload).expect("serde_json::Value serialization is infallible")
}

impl VerifiedStore {
    /// Idempotent upsert (`f32` vectors): creates new records (auto-UUID if `id` is `None`) and
    /// overwrites existing IDs.
    pub fn upsert(&self, records: Vec<UpsertRecord>) -> Result<Vec<String>> {
        self.upsert_float(records)
    }

    fn upsert_float<R: FloatRecord>(&self, mut records: Vec<R>) -> Result<Vec<String>> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let n = records.len();
                if n == 0 {
                    return Ok(Planned::Done(Vec::new()));
                }
                let first_dim = guard.dim.unwrap_or_else(|| records[0].vector_len());
                let padded_dim = padded_dim_for(first_dim)?;
                guard.check_slot_capacity(n)?;
                for rec in &records {
                    if rec.vector_len() != first_dim {
                        return Err(UltrafineError::DimMismatch {
                            expected: first_dim,
                            got: rec.vector_len(),
                        });
                    }
                    validate_expiry(rec.payload())?;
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
                                *norm_out = rec.prepare_into(dst)?;
                                Ok::<(), UltrafineError>(())
                            })
                    } else {
                        for ((rec, dst), norm_out) in records
                            .iter()
                            .zip(padded_all.chunks_mut(padded_dim))
                            .zip(norms.iter_mut())
                        {
                            *norm_out = rec.prepare_into(dst)?;
                        }
                        Ok(())
                    }
                })?;

                let ids: Vec<String> = records
                    .iter_mut()
                    .map(|rec| rec.take_id().unwrap_or_else(|| Uuid::new_v4().to_string()))
                    .collect();
                guard.precheck_overwrite_payloads(&ids)?;

                let wal_ops: Vec<WalOp> = if guard.logs_to_wal() {
                    let build_op =
                        |((rec, id), (padded, &norm)): ((&R, &String), (&[i16], &u64))| {
                            WalOp::Upsert {
                                id: id.clone(),
                                doc_id: rec.doc_id().map(str::to_string),
                                vec: WalVector {
                                    codes: padded[..first_dim].to_vec(),
                                    norm_q20: norm,
                                },
                                payload_json: encode_payload_json(rec.payload()),
                                sparse: rec.sparse().filter(|v| v.nnz() > 0).cloned(),
                            }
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
                Ok(Planned::Apply {
                    ops: wal_ops,
                    change: (first_dim, padded_all, norms, records, ids),
                })
            },
            |guard, (first_dim, padded_all, norms, records, ids)| {
                let n = records.len();
                guard.ensure_dim_and_index(first_dim)?;
                let vectors = guard.vectors.as_mut().expect("vectors initialized");
                let start_slot = self
                    .threads
                    .run(None, |t| vectors.push_batch(&padded_all, &norms, t))?;
                guard.reserve_slots(n);
                for (i, ((rec, id), &norm)) in records
                    .into_iter()
                    .zip(ids.iter())
                    .zip(norms.iter())
                    .enumerate()
                {
                    let (doc_id, payload, sparse) = rec.into_parts();
                    let sparse = sparse.filter(|v| v.nnz() > 0);
                    guard.register_pushed_slot(
                        start_slot + i,
                        id.clone(),
                        doc_id,
                        norm,
                        payload,
                        sparse.as_ref(),
                    )?;
                }
                guard.maybe_auto_compact();
                Ok(ids)
            },
        )
    }

    /// Idempotent upsert of already-quantized [`ExactVector`]s (the lossless import side of
    /// [`Self::list_page`] with vectors): the codes and norm are stored as given, so an export →
    /// `upsert_exact` round trip is bit-identical, including search scores and certificates.
    ///
    /// # Errors
    /// `DimMismatch`; `InvalidParameter` for a code outside `[-S_REF, S_REF]` or a negative /
    /// non-finite norm (nothing is written then).
    pub fn upsert_exact(&self, records: Vec<ExactRecord>) -> Result<Vec<String>> {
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
                    validate_expiry(&rec.payload)?;
                }
                let ids: Vec<String> = records.iter().map(|rec| rec.id.clone()).collect();
                guard.precheck_overwrite_payloads(&ids)?;
                let wal_ops: Vec<WalOp> = if guard.logs_to_wal() {
                    records
                        .iter()
                        .map(|rec| WalOp::Upsert {
                            id: rec.id.clone(),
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

    /// Idempotent upsert (`f64` vectors).
    pub fn upsert_f64(&self, records: Vec<UpsertRecordF64>) -> Result<Vec<String>> {
        self.upsert_float(records)
    }

    /// Strict update-only (`f32`): returns `Ok(false)` if `id` does not exist or was deleted.
    /// Never creates or resurrects a record.
    pub fn update(&self, id: &str, vector: Option<&[f32]>, payload: Option<Value>) -> Result<bool> {
        self.update_with(id, vector, payload, prepare_unit_f32_padded)
    }

    /// [`Self::update`] with an `f64` vector (same codes as `f32` for the same values).
    pub fn update_f64(
        &self,
        id: &str,
        vector: Option<&[f64]>,
        payload: Option<Value>,
    ) -> Result<bool> {
        self.update_with(id, vector, payload, prepare_unit_f64_padded)
    }

    fn update_with<T>(
        &self,
        id: &str,
        vector: Option<&[T]>,
        payload: Option<Value>,
        prepare: fn(&[T], usize) -> Result<PaddedQuery>,
    ) -> Result<bool> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let Some(slot) = guard.visible_slot(id) else {
                    return Ok(Planned::Done(false));
                };
                if let Some(ref p) = payload {
                    validate_expiry(p)?;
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
                    let (padded_i16, norm) = prepare(vec, padded_dim)?;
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
                            id: id.to_string(),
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
                            id: id.to_string(),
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
                            id.to_string(),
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

    /// Strict partial payload merge (`patch` must be a JSON object): deep-merges keys into the
    /// existing payload for `id`. Returns `Ok(false)` if `id` is missing or deleted.
    pub fn patch_payload(&self, id: &str, patch: Value) -> Result<bool> {
        if !patch.is_object() {
            return Err(UltrafineError::InvalidParameter(
                "patch_payload requires a JSON object".to_string(),
            ));
        }
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let Some(slot) = guard.visible_slot(id) else {
                    return Ok(Planned::Done(false));
                };
                let old_payload = guard.payloads.read_value(slot)?;
                let new_payload = merge_json_patch(&old_payload, &patch);
                validate_expiry(&new_payload)?;
                let ops = if guard.logs_to_wal() {
                    vec![WalOp::UpdatePayload {
                        id: id.to_string(),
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
        }
        Ok(())
    }

    /// Drop an opt-in metadata index by field name, returning `true` if it existed.
    pub fn drop_payload_index(&self, field: &str) -> Result<bool> {
        let mut guard = self.write_lock();
        guard.ensure_writable()?;
        let removed = Arc::make_mut(&mut guard.meta_index).drop_field(field);
        if removed && guard.wal_durable() {
            guard.checkpoint_inner()?;
        }
        Ok(removed)
    }

    /// List configured opt-in metadata indexes (`(field, FieldIndexType)` sorted by field name).
    #[must_use]
    pub fn list_payload_indexes(&self) -> Vec<(String, FieldIndexType)> {
        self.read_inner().meta_index.schema()
    }

    /// Delete records by external ID (silent on missing IDs). Returns count deleted.
    pub fn delete(&self, ids: &[String]) -> Result<usize> {
        self.mutate(
            |guard| {
                guard.ensure_writable()?;
                let mut seen = HashSet::new();
                let slots: Vec<usize> = ids
                    .iter()
                    .filter_map(|id| guard.slot_of(id))
                    .filter(|&slot| seen.insert(slot))
                    .collect();
                plan_tombstones(guard, slots)
            },
            |guard, slots| guard.tombstone_slots(&slots),
        )
    }

    /// Cascade delete all slots sharing `doc_id`. Returns count deleted.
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
