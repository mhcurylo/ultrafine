//! Point lookups, listing, counting and state hashing of `VerifiedStore`.

#[cfg(doc)]
use super::types::ExactVector;
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::payload::PayloadStore;
use crate::sparse::SparseVector;
use super::state_hash::StateHasher;
use serde_json::Value;
use super::VerifiedStore;
use super::types::{ListCursor, ListPage, StoredRecord};

/// Read one payload; `strict == false` (the non-`try_` getters) maps a corrupt frame to `null`.
fn read_payload(payloads: &PayloadStore, slot: usize, strict: bool) -> Result<Value> {
    match payloads.read_value(slot) {
        Ok(v) => Ok(v),
        Err(e) if strict => Err(e),
        Err(_) => Ok(Value::Null),
    }
}

impl VerifiedStore {
    /// Fetch one record by ID (`None` if missing or deleted), propagating disk payload errors.
    pub fn try_get(&self, id: &str) -> Result<Option<StoredRecord>> {
        let guard = self.read_healthy()?;
        let Some(slot) = guard.visible_slot(id) else {
            return Ok(None);
        };
        let payload = guard.payloads.read_value(slot)?;
        Ok(Some(StoredRecord {
            id: id.to_string(),
            doc_id: guard.slot_to_doc_id[slot].clone(),
            payload,
        }))
    }

    /// Fetch one record by ID (`None` if missing or deleted). A corrupt on-disk payload also
    /// yields `None`; use [`Self::try_get`] to surface it.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<StoredRecord> {
        self.try_get(id).ok().flatten()
    }

    /// Fetch multiple records by ID (silent on missing IDs, preserves found input order).
    ///
    /// A payload that fails its on-disk CRC32/JSON check is returned as `null`; use
    /// [`Self::try_get_many`] to surface the corruption instead.
    #[must_use]
    pub fn get_many(&self, ids: &[String]) -> Vec<StoredRecord> {
        // Lenient: only a poisoned store errors here, and it yields nothing (see `try_get_many`).
        self.get_many_impl(ids, false).unwrap_or_default()
    }

    /// Like [`Self::get_many`], but a corrupt on-disk payload is an error, not `null`.
    pub fn try_get_many(&self, ids: &[String]) -> Result<Vec<StoredRecord>> {
        self.get_many_impl(ids, true)
    }

    fn get_many_impl(&self, ids: &[String], strict: bool) -> Result<Vec<StoredRecord>> {
        let guard = self.read_healthy()?;
        let mut out = Vec::new();
        for id in ids {
            if let Some(slot) = guard.visible_slot(id) {
                let payload = read_payload(&guard.payloads, slot, strict)?;
                out.push(StoredRecord {
                    id: id.clone(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    payload,
                });
            }
        }
        Ok(out)
    }

    /// List live records matching optional `filter`, capped at optional `limit`.
    ///
    /// A payload that fails its on-disk CRC32/JSON check is returned as `null` (and can then
    /// fail to match a filter); use [`Self::try_list`] to surface the corruption instead.
    #[must_use]
    pub fn list(&self, filter: Option<&FilterExpr>, limit: Option<usize>) -> Vec<StoredRecord> {
        // Lenient: only a poisoned store errors here, and it yields nothing (see `try_list`).
        self.list_impl(filter, limit, false).unwrap_or_default()
    }

    /// Like [`Self::list`], but a corrupt on-disk payload is an error, not `null`.
    pub fn try_list(
        &self,
        filter: Option<&FilterExpr>,
        limit: Option<usize>,
    ) -> Result<Vec<StoredRecord>> {
        self.list_impl(filter, limit, true)
    }

    /// Cursor-paginated listing in slot order, optionally with each record's [`ExactVector`].
    ///
    /// Pass `cursor = None` for the first page and the returned `next` for the following ones.
    /// Every page costs `O(limit)` work plus skipped tombstones/non-matches, not `O(n)`.
    /// Within one layout epoch, records alive and unmodified for the whole walk appear exactly
    /// once, in the same order as [`Self::list`]; a record re-upserted mid-walk moves to a
    /// new, later slot and may appear again. With a filter, `next` points at the next
    /// candidate slot, so the final page can be empty. Corrupt payloads are errors (strict).
    ///
    /// # Errors
    /// `InvalidParameter` for `limit == 0` or a stale cursor (see [`ListCursor`]); disk payload
    /// read errors.
    pub fn list_page(
        &self,
        filter: Option<&FilterExpr>,
        limit: usize,
        cursor: Option<ListCursor>,
        with_vectors: bool,
    ) -> Result<ListPage> {
        if limit == 0 {
            return Err(UltrafineError::InvalidParameter(
                "list_page limit must be > 0".to_string(),
            ));
        }
        let guard = self.read_filtered(filter)?;
        let n_slots = guard.tombstones.len();
        let start = match cursor {
            None => 0,
            Some(c) if c.epoch == guard.layout_epoch => {
                usize::try_from(c.slot).unwrap_or(usize::MAX).min(n_slots)
            }
            Some(_) => {
                return Err(UltrafineError::InvalidParameter(
                    "stale list cursor: slots were renumbered by compact()/clear() or the store \
                     was reopened; restart from the first page"
                        .to_string(),
                ));
            }
        };
        let mut picked: Vec<(usize, Value)> = Vec::new();
        let expired = guard.expired_now().unwrap_or_default();
        let next_slot = if let Some(f) = filter {
            let plan = guard.meta_index.evaluate(f);
            let mut candidates = &plan.definite | &plan.uncertain;
            candidates -= &expired;
            candidates.remove_range(..u32::try_from(start).unwrap_or(u32::MAX));
            let mut it = candidates.iter();
            while picked.len() < limit {
                let Some(slot_u32) = it.next() else { break };
                let slot = slot_u32 as usize;
                let payload = guard.payloads.read_value(slot)?;
                if plan.definite.contains(slot_u32) || f.matches(&payload) {
                    picked.push((slot, payload));
                }
            }
            it.next().map(|s| s as usize)
        } else {
            let mut live = (start..n_slots)
                .filter(|&slot| !guard.tombstones.get(slot) && !expired.contains(slot as u32));
            while picked.len() < limit {
                let Some(slot) = live.next() else { break };
                picked.push((slot, guard.payloads.read_value(slot)?));
            }
            live.next()
        };
        let mut scratch = Vec::new();
        let vectors = with_vectors.then(|| {
            picked
                .iter()
                .map(|&(slot, _)| guard.exact_vector(slot, &mut scratch))
                .collect()
        });
        let sparse = with_vectors.then(|| {
            picked
                .iter()
                .map(|&(slot, _)| guard.sparse.row(slot))
                .collect()
        });
        let records = picked
            .into_iter()
            .map(|(slot, payload)| StoredRecord {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                payload,
            })
            .collect();
        Ok(ListPage {
            records,
            vectors,
            sparse,
            next: next_slot.map(|slot| ListCursor {
                epoch: guard.layout_epoch,
                slot: slot as u64,
            }),
        })
    }

    fn list_impl(
        &self,
        filter: Option<&FilterExpr>,
        limit: Option<usize>,
        strict: bool,
    ) -> Result<Vec<StoredRecord>> {
        let guard = self.read_filtered(filter)?;
        let mut out = Vec::new();
        let cap = limit.unwrap_or(usize::MAX);
        if cap == 0 {
            return Ok(out);
        }
        let expired = guard.expired_now().unwrap_or_default();
        if let Some(f) = filter {
            let plan = guard.meta_index.evaluate(f);
            for slot_u32 in &(&plan.definite | &plan.uncertain) - &expired {
                let slot = slot_u32 as usize;
                let payload = read_payload(&guard.payloads, slot, strict)?;
                if !plan.definite.contains(slot_u32) && !f.matches(&payload) {
                    continue;
                }
                out.push(StoredRecord {
                    id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    payload,
                });
                if out.len() >= cap {
                    break;
                }
            }
        } else {
            for slot in guard.meta_index.live_slots_vec() {
                if expired.contains(slot as u32) {
                    continue;
                }
                let payload = read_payload(&guard.payloads, slot, strict)?;
                out.push(StoredRecord {
                    id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                    doc_id: guard.slot_to_doc_id[slot].clone(),
                    payload,
                });
                if out.len() >= cap {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Count live, unexpired records, optionally matching `filter` (zero disk payload reads when
    /// covered by opt-in metadata indexes).
    pub fn count(&self, filter: Option<&FilterExpr>) -> Result<usize> {
        let guard = self.read_filtered(filter)?;
        let expired = guard.expired_now();
        match filter {
            None => Ok(guard.visible_count()),
            Some(expr) => {
                let mut matching = guard.eval_filter_bitmap(expr, None)?;
                if let Some(e) = expired {
                    matching -= e;
                }
                Ok(matching.len() as usize)
            }
        }
    }

    /// BLAKE3 fingerprint of the logical live state: equal iff the stores hold
    /// the same visible records, independent of upsert order, tombstones, `compact()`,
    /// generations, WAL vs checkpoint and mmap vs memory. Records expired at `now_ms`
    /// (default: the store clock) are excluded, so replicas compare at one shared instant.
    ///
    /// Encoding (all integers LE, variable fields length-prefixed): domain tag, `metric`,
    /// tagged `dim`, record count, then per record sorted by `id`: `id`, tagged `doc_id`, the
    /// exact `i16` reference row at logical `dim`, the Q20.20 norm, and the canonical payload.
    /// Payload indexes are access paths, not state, so they are excluded.
    pub fn state_hash(&self, now_ms: Option<u64>) -> Result<[u8; 32]> {
        let guard = self.read_healthy()?;
        let now = now_ms.unwrap_or_else(|| guard.clock.now_ms());
        let expired = guard.expiry.expired_bitmap(now).unwrap_or_default();
        let mut live: Vec<(&str, usize)> = guard
            .slot_to_id
            .iter()
            .enumerate()
            .filter(|&(slot, _)| !guard.tombstones.get(slot) && !expired.contains(slot as u32))
            .map(|(slot, id)| (id.as_deref().expect("live slot has an id"), slot))
            .collect();
        live.sort_unstable_by(|a, b| a.0.cmp(b.0));

        let mut h = StateHasher::new();
        h.bytes(guard.metric.as_str().as_bytes());
        match guard.dim {
            None => h.u8(0),
            Some(d) => {
                h.u8(1);
                h.u64(d as u64);
            }
        }
        h.u64(live.len() as u64);
        let mut scratch = Vec::new();
        for &(id, slot) in &live {
            h.bytes(id.as_bytes());
            h.opt_str(guard.slot_to_doc_id[slot].as_deref());
            let v = guard.exact_vector(slot, &mut scratch);
            h.i16s(&v.codes);
            h.u64(v.norm_q20);
            h.json(&guard.payloads.read_value(slot)?);
        }
        // Sparse section, appended (after the length-prefixed record section) only when a
        // visible record has a sparse part, so sparse-free states hash as before. Rows are
        // canonical, hence history-independent.
        if live.iter().any(|&(_, s)| guard.sparse.row_nnz(s) > 0) {
            h.u8(b'S');
            for &(_, slot) in &live {
                let (dims, ws) = guard.sparse.row_parts(slot);
                h.u64(dims.len() as u64);
                for (&d, &w) in dims.iter().zip(ws) {
                    h.u64((u64::from(d) << 16) | u64::from(w));
                }
            }
        }
        Ok(h.finalize())
    }

    /// The sparse part of a visible record (`None` if absent, expired or without one).
    #[must_use]
    pub fn get_sparse(&self, id: &str) -> Option<SparseVector> {
        let guard = self.read_inner();
        let slot = guard.visible_slot(id)?;
        guard.sparse.row(slot)
    }
}
