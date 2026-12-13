//! Verifiable search receipts (D-053).
//!
//! A receipt binds one search to the state it ran on: `{seq, now_ms, state_hash, query_hash,
//! options, hits (ids and score bits), certificate}`, plus a BLAKE3 `digest` over all of it.
//! Anyone holding the store's directory (or a store with the same state) and the query can
//! re-run the search and check every bit: [`VerifiedStore::verify_receipt_at`] reopens the
//! store at `seq` with the clock frozen at `now_ms`.
//!
//! - `query_hash` is over the quantized `i16` query and its norm (what the search reads), so
//!   an `f32` query and its exact `f64` widening hash equal.
//! - `now_ms` pins TTL visibility: the search is retried if a record expired while it ran, so
//!   the set visible at `now_ms` is exactly the set searched.
//! - `state_hash` is [`VerifiedStore::state_hash`] at `now_ms`, cached per store version and
//!   expired count, so a stream of receipts on an unchanged store hashes it once.
//! - Threads are not part of the receipt: results are bit-identical for every thread count.

use serde::{Deserialize, Serialize};

use super::{StoreInner, StoreSearchResult, VerifiedStore};
use crate::engine::SearchCertificate;
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::quant::{
    prepare_unit_f32_padded, prepare_unit_f64_padded, validate_finite_f32, validate_finite_f64,
};
use crate::state_hash::StateHasher;
use crate::store::search::empty_cert;
use crate::store::SearchOptions;
use crate::ttl::ManualClock;

const RECEIPT_DOMAIN: &[u8] = b"ultrafine-vec/receipt/v1";
const QUERY_DOMAIN: &[u8] = b"ultrafine-vec/receipt-query/v1";

/// The result-shaping [`SearchOptions`] (everything except `threads`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReceiptOptions {
    pub k: usize,
    pub filter: Option<FilterExpr>,
    pub allowed_ids: Option<Vec<String>>,
    pub allowed_doc_ids: Option<Vec<String>>,
    /// `f64` bits, so the threshold round-trips exactly.
    pub score_threshold_bits: Option<u64>,
    pub threshold_on_raw: bool,
    pub dedup_by_doc_id: bool,
    pub with_ties: bool,
    pub max_results: Option<usize>,
}

impl From<&SearchOptions> for ReceiptOptions {
    fn from(o: &SearchOptions) -> Self {
        Self {
            k: o.k,
            filter: o.filter.clone(),
            allowed_ids: o.allowed_ids.clone(),
            allowed_doc_ids: o.allowed_doc_ids.clone(),
            score_threshold_bits: o.score_threshold.map(f64::to_bits),
            threshold_on_raw: o.threshold_on_raw,
            dedup_by_doc_id: o.dedup_by_doc_id,
            with_ties: o.with_ties,
            max_results: o.max_results,
        }
    }
}

impl ReceiptOptions {
    /// The options to re-run the search with (whole thread budget).
    #[must_use]
    pub fn to_search_options(&self) -> SearchOptions {
        SearchOptions {
            k: self.k,
            filter: self.filter.clone(),
            allowed_ids: self.allowed_ids.clone(),
            allowed_doc_ids: self.allowed_doc_ids.clone(),
            score_threshold: self.score_threshold_bits.map(f64::from_bits),
            threshold_on_raw: self.threshold_on_raw,
            dedup_by_doc_id: self.dedup_by_doc_id,
            threads: None,
            with_ties: self.with_ties,
            max_results: self.max_results,
        }
    }
}

/// One hit as the receipt records it: identity and exact score bits (payloads are covered by
/// `state_hash`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptHit {
    pub id: String,
    pub doc_id: Option<String>,
    pub score_bits: u64,
    pub raw_score_bits: u64,
}

/// See the [module docs](self).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchReceipt {
    /// The last applied WAL sequence number (reopen point for [`VerifiedStore::verify_receipt_at`]).
    pub seq: u64,
    /// The instant TTL visibility was evaluated at (Unix ms, store clock).
    pub now_ms: u64,
    #[serde(with = "hex32")]
    pub state_hash: [u8; 32],
    #[serde(with = "hex32")]
    pub query_hash: [u8; 32],
    pub options: ReceiptOptions,
    pub hits: Vec<ReceiptHit>,
    pub cert: SearchCertificate,
    /// BLAKE3 over every field above; [`Self::check_digest`] recomputes it.
    #[serde(with = "hex32")]
    pub digest: [u8; 32],
}

/// The outcome of a verification, first difference found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiptVerdict {
    /// Same state, same query, and the re-run returned the recorded hits and certificate.
    Valid,
    /// The receipt's fields do not match its `digest` (edited or corrupted).
    DigestMismatch,
    /// The store's state at `now_ms` is not the one the receipt was issued on.
    StateDiffers,
    /// The query given is not the one the receipt was issued for.
    QueryDiffers,
    /// Same state and query, different hits or certificate.
    ResultsDiffer,
}

impl ReceiptVerdict {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Valid => "valid",
            Self::DigestMismatch => "digest_mismatch",
            Self::StateDiffers => "state_differs",
            Self::QueryDiffers => "query_differs",
            Self::ResultsDiffer => "results_differ",
        }
    }
}

impl SearchReceipt {
    fn compute_digest(&self) -> [u8; 32] {
        let mut h = StateHasher::with_domain(RECEIPT_DOMAIN);
        h.u64(self.seq);
        h.u64(self.now_ms);
        h.bytes(&self.state_hash);
        h.bytes(&self.query_hash);
        let o = &self.options;
        h.u64(o.k as u64);
        match &o.filter {
            None => h.u8(0),
            Some(f) => {
                h.u8(1);
                h.json(&serde_json::to_value(f).expect("FilterExpr serializes"));
            }
        }
        for list in [&o.allowed_ids, &o.allowed_doc_ids] {
            match list {
                None => h.u8(0),
                Some(ids) => {
                    h.u8(1);
                    h.u64(ids.len() as u64);
                    for id in ids {
                        h.bytes(id.as_bytes());
                    }
                }
            }
        }
        for opt in [o.score_threshold_bits, o.max_results.map(|m| m as u64)] {
            match opt {
                None => h.u8(0),
                Some(v) => {
                    h.u8(1);
                    h.u64(v);
                }
            }
        }
        h.u8(u8::from(o.threshold_on_raw));
        h.u8(u8::from(o.dedup_by_doc_id));
        h.u8(u8::from(o.with_ties));
        h.u64(self.hits.len() as u64);
        for hit in &self.hits {
            h.bytes(hit.id.as_bytes());
            h.opt_str(hit.doc_id.as_deref());
            h.u64(hit.score_bits);
            h.u64(hit.raw_score_bits);
        }
        let c = &self.cert;
        for v in [
            c.k,
            c.total_docs,
            c.sure_winners_count,
            c.boundary_rescore_count,
            c.exact_reads_performed,
            c.pruned_count,
            c.ties_beyond_k,
        ] {
            h.u64(v as u64);
        }
        h.u8(u8::from(c.boundary_empty));
        h.u64(c.tau as u64);
        h.u64(c.sigma as u64);
        h.finalize()
    }

    /// Recompute `digest` from the fields. The digest detects accidental change, not forgery:
    /// anyone can reseal. What a receipt proves comes from re-running it
    /// ([`VerifiedStore::verify_receipt_at`]) against a `state_hash` the verifier trusts.
    pub fn seal(&mut self) {
        self.digest = self.compute_digest();
    }

    /// The fields still hash to `digest`.
    #[must_use]
    pub fn check_digest(&self) -> bool {
        self.compute_digest() == self.digest
    }

    /// Canonical JSON (hashes as hex, scores as `f64` bits).
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("receipt serializes")
    }

    /// # Errors
    /// `InvalidParameter` if `s` is not a receipt.
    pub fn from_json(s: &str) -> Result<Self> {
        serde_json::from_str(s)
            .map_err(|e| UltrafineError::InvalidParameter(format!("not a search receipt: {e}")))
    }
}

fn query_hash(padded: Option<(&[i16], u64)>, len: usize) -> [u8; 32] {
    let mut h = StateHasher::with_domain(QUERY_DOMAIN);
    match padded {
        // A store without a dimension yet: the search is empty whatever the values.
        None => {
            h.u8(0);
            h.u64(len as u64);
        }
        Some((codes, norm)) => {
            h.u8(1);
            h.i16s(codes);
            h.u64(norm);
        }
    }
    h.finalize()
}

type Prepare<T> = fn(&[T], usize) -> Result<(Vec<i16>, u64)>;

impl VerifiedStore {
    /// [`Self::search`] plus a [`SearchReceipt`] for it.
    ///
    /// # Errors
    /// Every error of [`Self::search`].
    pub fn search_with_receipt(
        &self,
        query: &[f32],
        opts: &SearchOptions,
    ) -> Result<(StoreSearchResult, SearchReceipt)> {
        self.receipt_search(
            query,
            opts,
            None,
            validate_finite_f32,
            prepare_unit_f32_padded,
        )
    }

    /// [`Self::search_f64`] plus a [`SearchReceipt`] for it.
    ///
    /// # Errors
    /// Every error of [`Self::search_f64`].
    pub fn search_f64_with_receipt(
        &self,
        query: &[f64],
        opts: &SearchOptions,
    ) -> Result<(StoreSearchResult, SearchReceipt)> {
        self.receipt_search(
            query,
            opts,
            None,
            validate_finite_f64,
            prepare_unit_f64_padded,
        )
    }

    /// Re-run `receipt`'s search for `query` on this store and compare every bit. The store
    /// must hold the receipt's state; its clock may differ from `now_ms` only while no record's
    /// visibility changes in between (else use [`Self::verify_receipt_at`]). An `f32` query is
    /// verified with its exact `f64` widening.
    ///
    /// # Errors
    /// `InvalidParameter` if a record's TTL visibility differs between `now_ms` and this store's
    /// clock; every error of [`Self::search_f64`].
    pub fn verify_receipt(&self, receipt: &SearchReceipt, query: &[f64]) -> Result<ReceiptVerdict> {
        if !receipt.check_digest() {
            return Ok(ReceiptVerdict::DigestMismatch);
        }
        let opts = receipt.options.to_search_options();
        let (_, fresh) = self.receipt_search(
            query,
            &opts,
            Some(receipt.now_ms),
            validate_finite_f64,
            prepare_unit_f64_padded,
        )?;
        Ok(if fresh.state_hash != receipt.state_hash {
            ReceiptVerdict::StateDiffers
        } else if fresh.query_hash != receipt.query_hash {
            ReceiptVerdict::QueryDiffers
        } else if fresh.hits != receipt.hits || fresh.cert != receipt.cert {
            ReceiptVerdict::ResultsDiffer
        } else {
            ReceiptVerdict::Valid
        })
    }

    /// Verify `receipt` against the store in `dir` as it was at the receipt's `seq`: a
    /// read-only point-in-time open ([`Self::open_readonly_at`]) with the clock frozen at
    /// `now_ms`, then [`Self::verify_receipt`]. Like every read-only open, it needs the
    /// directory's writer closed (an auditor verifies a closed store or a copy of it).
    ///
    /// # Errors
    /// `InvalidParameter` if `seq` is no longer reachable (before the last checkpoint or
    /// compaction); every error of [`Self::open_readonly_at`] and [`Self::verify_receipt`].
    pub fn verify_receipt_at(
        dir: impl AsRef<std::path::Path>,
        use_mmap: bool,
        receipt: &SearchReceipt,
        query: &[f64],
    ) -> Result<ReceiptVerdict> {
        if !receipt.check_digest() {
            return Ok(ReceiptVerdict::DigestMismatch);
        }
        let store = Self::open_readonly_at(dir, use_mmap, receipt.seq)?;
        store.set_clock(std::sync::Arc::new(ManualClock::new(receipt.now_ms)));
        store.verify_receipt(receipt, query)
    }

    /// One search and its receipt under a single read lock. `at`: evaluate visibility at this
    /// instant (verification), which must agree with the store clock.
    fn receipt_search<T>(
        &self,
        query: &[T],
        opts: &SearchOptions,
        at: Option<u64>,
        validate: fn(&[T]) -> Result<()>,
        prepare: Prepare<T>,
    ) -> Result<(StoreSearchResult, SearchReceipt)> {
        opts.tie_policy()?;
        loop {
            let guard = self.read_filtered(opts.filter.as_ref())?;
            let before = guard.clock.now_ms();
            let now = at.unwrap_or(before);
            let expired = guard.expiry.expired_count(now);
            if at.is_some() && guard.expiry.expired_count(before) != expired {
                return Err(UltrafineError::InvalidParameter(
                    "TTL visibility at the receipt's now_ms differs from this store's clock; \
                     verify with verify_receipt_at"
                        .to_string(),
                ));
            }
            let (res, q_hash) = match guard.dim {
                None => {
                    validate(query)?;
                    let res = StoreSearchResult {
                        hits: Vec::new(),
                        cert: empty_cert(opts.k, 0),
                    };
                    (res, query_hash(None, query.len()))
                }
                Some(dim) => {
                    if query.len() != dim {
                        return Err(UltrafineError::DimMismatch {
                            expected: dim,
                            got: query.len(),
                        });
                    }
                    let padded_dim = guard.index.as_ref().unwrap().padded_dim();
                    let (q, n) = prepare(query, padded_dim)?;
                    let res = self
                        .threads
                        .run(opts.threads, |t| guard.search_padded(&q, n, opts, t))?;
                    (res, query_hash(Some((&q, n)), query.len()))
                }
            };
            // A record expired mid-search: the visible set was not fixed; search again.
            if guard.expiry.expired_count(guard.clock.now_ms()) != expired {
                if at.is_some() {
                    return Err(UltrafineError::InvalidParameter(
                        "a record's TTL visibility changed during verification; verify with \
                         verify_receipt_at"
                            .to_string(),
                    ));
                }
                continue;
            }
            self.telemetry.record(&res.cert);
            let state_hash = self.cached_state_hash(&guard, now, expired)?;
            let mut receipt = SearchReceipt {
                seq: guard.last_seq,
                now_ms: now,
                state_hash,
                query_hash: q_hash,
                options: ReceiptOptions::from(opts),
                hits: res
                    .hits
                    .iter()
                    .map(|h| ReceiptHit {
                        id: h.id.clone(),
                        doc_id: h.doc_id.clone(),
                        score_bits: h.score.to_bits(),
                        raw_score_bits: h.raw_score.to_bits(),
                    })
                    .collect(),
                cert: res.cert.clone(),
                digest: [0; 32],
            };
            receipt.seal();
            return Ok((res, receipt));
        }
    }

    /// `state_hash` at `now`, from the cache when neither the store (version) nor the expired
    /// set (its size: expiry is monotone in time) changed since it was computed.
    fn cached_state_hash(&self, guard: &StoreInner, now: u64, expired: usize) -> Result<[u8; 32]> {
        let key = (guard.version, expired);
        let mut cache = self
            .receipt_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((v, e, h)) = *cache {
            if (v, e) == key {
                return Ok(h);
            }
        }
        let h = Self::state_hash_locked(guard, now)?;
        *cache = Some((key.0, key.1, h));
        Ok(h)
    }
}

/// `[u8; 32]` as lowercase hex in serde.
mod hex32 {
    use serde::{de::Error, Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(b: &[u8; 32], s: S) -> Result<S::Ok, S::Error> {
        let mut out = String::with_capacity(64);
        for x in b {
            out.push_str(&format!("{x:02x}"));
        }
        s.serialize_str(&out)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 32], D::Error> {
        let s = String::deserialize(d)?;
        let bytes = s.as_bytes();
        if bytes.len() != 64 {
            return Err(D::Error::custom("expected 64 hex digits"));
        }
        let mut out = [0u8; 32];
        let digit = |c: u8| {
            char::from(c)
                .to_digit(16)
                .ok_or_else(|| D::Error::custom("not a hex digit"))
        };
        for (o, &[hi, lo]) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *o = (digit(hi)? * 16 + digit(lo)?) as u8;
        }
        Ok(out)
    }
}
