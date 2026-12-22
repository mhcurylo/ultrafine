//! `VerifiedStore` Python class and the process-wide open-store registry.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::convert::{
    Rows, Vectors2D, arg, extract_vector_f32_or_f64, extract_vectors_2d, object_to_json,
    parse_filter, parse_fsync_policy, payloads_from_py, string_map,
};
use crate::errors::{DetachChecked, to_py_err, value_err};
use crate::ids::{GivenId, PyId, py_ids, record_ids, returned_ids};
use crate::to_py::{
    hybrid_result_to_py, info_to_py, list_page_to_py, payload_indexes_to_py, record_to_py,
    records_to_py, scrub_to_py, search_result_to_py, sparse_result_to_py, sparse_to_py,
    stats_to_py, verify_report_to_py,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};
use ultrafine_vec::FieldIndexType;
use ultrafine_vec::SparseVector;
use ultrafine_vec::{DEFAULT_WAL_MAX_BYTES, DEFAULT_WAL_MAX_OPS};
use ultrafine_vec::{Durability, FsyncPolicy, StoreOptions, ThreadBudget, threads_from};
use ultrafine_vec::{
    ExactRecord, ExactVector, FloatElem, HybridSearchOptions, ListCursor, Metric, RecordId,
    ScrubCursor, SearchOptions, SparseSearchOptions, UpsertRecord, VerifiedStore as RustStore,
};

/// One record per row of `rows`, zipped with the per-row columns (all of length `rows.n`).
fn upsert_records<T: Copy>(
    rows: Rows<T>,
    payloads: Vec<serde_json::Value>,
    ids: Vec<Option<RecordId>>,
    doc_ids: Vec<Option<String>>,
    sparse: Vec<Option<SparseVector>>,
) -> Vec<UpsertRecord<T>> {
    rows.into_rows()
        .into_iter()
        .zip(payloads)
        .zip(ids)
        .zip(doc_ids)
        .zip(sparse)
        .map(|((((vector, payload), id), doc_id), sparse)| {
            let mut r = UpsertRecord::new(vector)
                .with_payload(payload)
                .with_sparse(sparse);
            r.id = id;
            r.doc_id = doc_id;
            r
        })
        .collect()
}

#[doc = stub_doc!("VerifiedStore")]
#[pyclass(name = "VerifiedStore")]
pub struct PyVerifiedStore {
    inner: Arc<RustStore>,
}

/// Open stores of this process, closed (synced) by an `atexit` hook: CPython does not promise to
/// finalize objects at interpreter exit, so `Drop`'s best-effort sync alone could be skipped.
/// Each entry records the opening pid, so a `fork()`ed child never closes its parent's stores.
static OPEN_STORES: Mutex<Vec<(u32, Weak<RustStore>)>> = Mutex::new(Vec::new());

impl PyVerifiedStore {
    fn registered(store: RustStore) -> Self {
        let inner = Arc::new(store);
        let mut reg = OPEN_STORES.lock().unwrap_or_else(PoisonError::into_inner);
        reg.retain(|(_, w)| w.strong_count() > 0);
        reg.push((std::process::id(), Arc::downgrade(&inner)));
        Self { inner }
    }
}

// Errors are ignored; a poisoned store closes without syncing. `try_lock`: a child forked while
// another thread held the registry must not deadlock at exit.
#[doc = stub_doc!("_close_open_stores")]
#[pyfunction]
pub(super) fn _close_open_stores(py: Python<'_>) {
    let Ok(mut reg) = OPEN_STORES.try_lock() else {
        return;
    };
    let pid = std::process::id();
    let stores: Vec<Arc<RustStore>> = reg
        .drain(..)
        .filter(|(p, _)| *p == pid)
        .filter_map(|(_, w)| w.upgrade())
        .collect();
    drop(reg);
    py.detach(|| {
        for s in stores {
            let _ = s.close();
        }
    });
}

/// A sparse vector from Python: `(indices, weights)`.
type PySparse = (Vec<u32>, Vec<f64>);

impl PyVerifiedStore {
    /// Float weights are quantized with the store's `sparse_scale`; without one (or for
    /// `raw` = already-stored integers, as `list_page` exports them) each weight must be an
    /// integer in `0..=65535`.
    fn sparse_vector(
        &self,
        indices: Vec<u32>,
        weights: &[f64],
        raw: bool,
    ) -> PyResult<SparseVector> {
        match self.inner.sparse_scale().filter(|_| !raw) {
            Some(scale) => ultrafine_vec::quantize_weights(indices, weights, scale),
            None => {
                let mut ws = Vec::with_capacity(weights.len());
                for &w in weights {
                    if !(0.0..=65535.0).contains(&w) || w.fract() != 0.0 {
                        return Err(value_err(format!(
                            "sparse weight {w} must be an integer in 0..=65535 (set sparse_scale \
                             to pass float weights)"
                        )));
                    }
                    ws.push(w as u16);
                }
                SparseVector::new(indices, ws)
            }
        }
        .map_err(to_py_err)
    }

    fn sparse_rows(
        &self,
        rows: Option<Vec<Option<PySparse>>>,
        n: usize,
        raw: bool,
    ) -> PyResult<Vec<Option<SparseVector>>> {
        let Some(rows) = rows else {
            return Ok(vec![None; n]);
        };
        if rows.len() != n {
            return Err(value_err(format!(
                "sparse length ({}) != number of records ({n})",
                rows.len()
            )));
        }
        rows.into_iter()
            .map(|r| r.map(|(i, w)| self.sparse_vector(i, &w, raw)).transpose())
            .collect()
    }

    /// Write one record per row of `vectors`; with `replaced`, also delete the other records of
    /// those documents.
    #[allow(clippy::too_many_arguments)]
    fn write_rows(
        &self,
        py: Python<'_>,
        vectors: &Bound<'_, PyAny>,
        payloads: Option<Vec<Option<Bound<'_, PyAny>>>>,
        ids: Option<Vec<Option<GivenId>>>,
        doc_ids: Option<Vec<Option<String>>>,
        sparse: Option<Vec<Option<PySparse>>>,
        replaced: Option<&[String]>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let rows = extract_vectors_2d(vectors)?;
        let n = rows.len();
        let sparse_list = self.sparse_rows(sparse, n, false)?;

        let json_payloads = payloads_from_py(payloads, n)?;

        let (id_list, given): (Vec<_>, Vec<_>) = column_or_none("ids", ids, n, "vectors length")?
            .into_iter()
            .map(|g| g.map_or((None, None), |g| (Some(g.id), g.obj)))
            .unzip();
        let doc_id_list = column_or_none("doc_ids", doc_ids, n, "vectors length")?;

        py.detach_checked(|| match rows {
            Vectors2D::F32(rows) => self.write_records(
                upsert_records(rows, json_payloads, id_list, doc_id_list, sparse_list),
                replaced,
            ),
            Vectors2D::F64(rows) => self.write_records(
                upsert_records(rows, json_payloads, id_list, doc_id_list, sparse_list),
                replaced,
            ),
        })
        .map_err(to_py_err)
        .and_then(|ids| returned_ids(py, ids, given))
    }

    fn write_records<T: FloatElem>(
        &self,
        records: Vec<UpsertRecord<T>>,
        replaced: Option<&[String]>,
    ) -> ultrafine_vec::Result<Vec<RecordId>> {
        match replaced {
            Some(doc_ids) => self.inner.replace_documents(doc_ids, records),
            None => self.inner.upsert(records),
        }
    }
}

/// An optional per-record column of `n` entries; a missing column is `n` `None`s. A wrong length is
/// a `ValueError` reading `"{name} length (L) != {against} ({n})"`.
fn column_or_none<T>(
    name: &str,
    col: Option<Vec<Option<T>>>,
    n: usize,
    against: &str,
) -> PyResult<Vec<Option<T>>> {
    match col {
        Some(v) if v.len() != n => Err(value_err(format!(
            "{name} length ({}) != {against} ({n})",
            v.len()
        ))),
        Some(v) => Ok(v),
        None => Ok(std::iter::repeat_with(|| None).take(n).collect()),
    }
}

/// A store's thread budget from Python's `threads=` (`None`, or `>= 1`; `0` is a `ValueError`).
fn thread_budget(threads: Option<usize>) -> PyResult<ThreadBudget> {
    ThreadBudget::new(threads_from(threads).map_err(to_py_err)?).map_err(to_py_err)
}

/// Directory options shared by the writable constructors.
fn store_options(
    durability: &str,
    mmap: bool,
    fsync_policy: FsyncPolicy,
    threads: Option<usize>,
) -> PyResult<StoreOptions> {
    Ok(RustStore::options()
        .durability(durability.parse::<Durability>().map_err(to_py_err)?)
        .mmap(mmap)
        .fsync_policy(fsync_policy)
        .threads(thread_budget(threads)?))
}

#[pymethods]
impl PyVerifiedStore {
    #[new]
    #[pyo3(signature = (
        *,
        path=None,
        name="default",
        dim=None,
        metric="cosine",
        durability="wal",
        mmap=true,
        fsync_policy="every_op",
        fsync_batch_size=None,
        fsync_batch_ms=None,
        wal_max_bytes=DEFAULT_WAL_MAX_BYTES,
        wal_max_ops=DEFAULT_WAL_MAX_OPS,
        auto_compact_tombstone_ratio=None,
        sparse_scale=None,
        threads=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        path: Option<PathBuf>,
        name: &str,
        #[pyo3(from_py_with = arg)] dim: Option<usize>,
        metric: &str,
        durability: &str,
        mmap: bool,
        fsync_policy: &str,
        #[pyo3(from_py_with = arg)] fsync_batch_size: Option<usize>,
        #[pyo3(from_py_with = arg)] fsync_batch_ms: Option<u64>,
        #[pyo3(from_py_with = arg)] wal_max_bytes: u64,
        #[pyo3(from_py_with = arg)] wal_max_ops: usize,
        #[pyo3(from_py_with = arg)] auto_compact_tombstone_ratio: Option<f64>,
        #[pyo3(from_py_with = arg)] sparse_scale: Option<u32>,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Self> {
        let policy = parse_fsync_policy(fsync_policy, fsync_batch_size, fsync_batch_ms)?;
        let opts = store_options(durability, mmap, policy, threads)?
            .wal_max_bytes(wal_max_bytes)
            .wal_max_ops(wal_max_ops)
            .auto_compact_tombstone_ratio(auto_compact_tombstone_ratio)
            .sparse_scale(sparse_scale)
            .name(name)
            .dim(dim)
            .metric(metric.parse::<Metric>().map_err(to_py_err)?);
        let inner = match path {
            Some(dir) => py.detach_checked(|| opts.create(&dir)),
            None => opts.in_memory(),
        }
        .map_err(to_py_err)?;
        Ok(Self::registered(inner))
    }

    #[staticmethod]
    #[pyo3(signature = (
        path,
        /,
        *,
        mmap=true,
        durability="wal",
        fsync_policy="every_op",
        fsync_batch_size=None,
        fsync_batch_ms=None,
        wal_max_bytes=DEFAULT_WAL_MAX_BYTES,
        wal_max_ops=DEFAULT_WAL_MAX_OPS,
        auto_compact_tombstone_ratio=None,
        sparse_scale=None,
        threads=None
    ))]
    #[doc = stub_doc!("VerifiedStore.load")]
    #[allow(clippy::too_many_arguments)]
    fn load(
        py: Python<'_>,
        path: PathBuf,
        mmap: bool,
        durability: &str,
        fsync_policy: &str,
        #[pyo3(from_py_with = arg)] fsync_batch_size: Option<usize>,
        #[pyo3(from_py_with = arg)] fsync_batch_ms: Option<u64>,
        #[pyo3(from_py_with = arg)] wal_max_bytes: u64,
        #[pyo3(from_py_with = arg)] wal_max_ops: usize,
        #[pyo3(from_py_with = arg)] auto_compact_tombstone_ratio: Option<f64>,
        #[pyo3(from_py_with = arg)] sparse_scale: Option<u32>,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Self> {
        let policy = parse_fsync_policy(fsync_policy, fsync_batch_size, fsync_batch_ms)?;
        let opts = store_options(durability, mmap, policy, threads)?
            .wal_max_bytes(wal_max_bytes)
            .wal_max_ops(wal_max_ops)
            .auto_compact_tombstone_ratio(auto_compact_tombstone_ratio)
            .sparse_scale(sparse_scale);
        let inner = py.detach_checked(|| opts.load(&path)).map_err(to_py_err)?;
        Ok(Self::registered(inner))
    }

    #[doc = stub_doc!("VerifiedStore.in_memory")]
    #[staticmethod]
    #[pyo3(signature = (*, name="memory", dim=None, metric="cosine", threads=None))]
    fn in_memory(
        name: &str,
        #[pyo3(from_py_with = arg)] dim: Option<usize>,
        metric: &str,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Self> {
        let inner = RustStore::options()
            .name(name)
            .dim(dim)
            .metric(metric.parse::<Metric>().map_err(to_py_err)?)
            .threads(thread_budget(threads)?)
            .in_memory()
            .map_err(to_py_err)?;
        Ok(Self::registered(inner))
    }

    #[doc = stub_doc!("VerifiedStore.open_readonly")]
    #[staticmethod]
    #[pyo3(signature = (path, /, *, mmap=true, at_seq=None, threads=None))]
    fn open_readonly(
        py: Python<'_>,
        path: PathBuf,
        mmap: bool,
        #[pyo3(from_py_with = arg)] at_seq: Option<u64>,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Self> {
        let opts = RustStore::options()
            .mmap(mmap)
            .threads(thread_budget(threads)?);
        let inner = py
            .detach_checked(|| match at_seq {
                Some(n) => opts.open_readonly_at(&path, n),
                None => opts.open_readonly(&path),
            })
            .map_err(to_py_err)?;
        Ok(Self::registered(inner))
    }

    #[staticmethod]
    #[pyo3(signature = (
        path,
        /,
        *,
        name="default",
        dim=None,
        metric=None,
        durability="wal",
        mmap=true,
        fsync_policy="every_op",
        fsync_batch_size=None,
        fsync_batch_ms=None,
        wal_max_bytes=DEFAULT_WAL_MAX_BYTES,
        wal_max_ops=DEFAULT_WAL_MAX_OPS,
        auto_compact_tombstone_ratio=None,
        sparse_scale=None,
        threads=None
    ))]
    #[doc = stub_doc!("VerifiedStore.open_or_create")]
    #[allow(clippy::too_many_arguments)]
    fn open_or_create(
        py: Python<'_>,
        path: PathBuf,
        name: &str,
        #[pyo3(from_py_with = arg)] dim: Option<usize>,
        metric: Option<&str>,
        durability: &str,
        mmap: bool,
        fsync_policy: &str,
        #[pyo3(from_py_with = arg)] fsync_batch_size: Option<usize>,
        #[pyo3(from_py_with = arg)] fsync_batch_ms: Option<u64>,
        #[pyo3(from_py_with = arg)] wal_max_bytes: u64,
        #[pyo3(from_py_with = arg)] wal_max_ops: usize,
        #[pyo3(from_py_with = arg)] auto_compact_tombstone_ratio: Option<f64>,
        #[pyo3(from_py_with = arg)] sparse_scale: Option<u32>,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Self> {
        let policy = parse_fsync_policy(fsync_policy, fsync_batch_size, fsync_batch_ms)?;
        let mut opts = store_options(durability, mmap, policy, threads)?
            .wal_max_bytes(wal_max_bytes)
            .wal_max_ops(wal_max_ops)
            .auto_compact_tombstone_ratio(auto_compact_tombstone_ratio)
            .sparse_scale(sparse_scale)
            .name(name)
            .dim(dim);
        if let Some(m) = metric {
            opts = opts.metric(m.parse::<Metric>().map_err(to_py_err)?);
        }
        let inner = py
            .detach_checked(|| opts.open_or_create(&path))
            .map_err(to_py_err)?;
        Ok(Self::registered(inner))
    }

    #[doc = stub_doc!("VerifiedStore.upsert")]
    #[pyo3(signature = (vectors, /, *, payloads=None, ids=None, doc_ids=None, sparse=None))]
    fn upsert(
        &self,
        py: Python<'_>,
        vectors: &Bound<'_, PyAny>,
        payloads: Option<Vec<Option<Bound<'_, PyAny>>>>,
        ids: Option<Vec<Option<GivenId>>>,
        doc_ids: Option<Vec<Option<String>>>,
        #[pyo3(from_py_with = arg)] sparse: Option<Vec<Option<PySparse>>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        self.write_rows(py, vectors, payloads, ids, doc_ids, sparse, None)
    }

    #[doc = stub_doc!("VerifiedStore.replace_documents")]
    #[pyo3(signature = (vectors, /, *, doc_ids, payloads=None, ids=None, sparse=None))]
    fn replace_documents(
        &self,
        py: Python<'_>,
        vectors: &Bound<'_, PyAny>,
        doc_ids: Vec<String>,
        payloads: Option<Vec<Option<Bound<'_, PyAny>>>>,
        ids: Option<Vec<Option<GivenId>>>,
        #[pyo3(from_py_with = arg)] sparse: Option<Vec<Option<PySparse>>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let column = doc_ids.iter().cloned().map(Some).collect();
        self.write_rows(
            py,
            vectors,
            payloads,
            ids,
            Some(column),
            sparse,
            Some(&doc_ids),
        )
    }

    #[doc = stub_doc!("VerifiedStore.update")]
    #[pyo3(signature = (id, /, *, vector=None, payload=None))]
    fn update(
        &self,
        py: Python<'_>,
        id: PyId,
        vector: Option<&Bound<'_, PyAny>>,
        payload: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        // Kept as `f64`: narrowing to `f32` would round the values a second time.
        let vec: Option<Vec<f64>> = vector.map(extract_vector_f32_or_f64).transpose()?;
        let json_payload = match payload {
            Some(obj) if !obj.is_none() => Some(object_to_json(obj)?),
            _ => None,
        };
        py.detach_checked(|| self.inner.update(id.0, vec.as_deref(), json_payload))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.delete")]
    #[pyo3(signature = (ids, /))]
    fn delete(&self, py: Python<'_>, ids: Vec<PyId>) -> PyResult<usize> {
        let ids = record_ids(ids);
        py.detach_checked(|| self.inner.delete(&ids))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.purge_expired")]
    fn purge_expired(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach_checked(|| self.inner.purge_expired())
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.set_clock")]
    #[pyo3(signature = (*, now_ms=None))]
    fn set_clock(&self, #[pyo3(from_py_with = arg)] now_ms: Option<u64>) {
        let clock: std::sync::Arc<dyn ultrafine_vec::Clock> = match now_ms {
            Some(ms) => std::sync::Arc::new(ultrafine_vec::ManualClock::new(ms)),
            None => std::sync::Arc::new(ultrafine_vec::SystemClock),
        };
        self.inner.set_clock(clock);
    }

    #[doc = stub_doc!("VerifiedStore.now_ms")]
    fn now_ms(&self) -> u64 {
        self.inner.now_ms()
    }

    #[doc = stub_doc!("VerifiedStore.delete_by_doc_id")]
    #[pyo3(signature = (doc_id, /))]
    fn delete_by_doc_id(&self, py: Python<'_>, doc_id: String) -> PyResult<usize> {
        py.detach_checked(|| self.inner.delete_by_doc_id(&doc_id))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.delete_by_filter")]
    #[pyo3(signature = (filter, /))]
    fn delete_by_filter(&self, py: Python<'_>, filter: &Bound<'_, PyAny>) -> PyResult<usize> {
        let filter = parse_filter(Some(filter))?
            .ok_or_else(|| PyTypeError::new_err("delete_by_filter needs a filter, not None"))?;
        py.detach_checked(|| self.inner.delete_by_filter(&filter))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.get")]
    #[pyo3(signature = (id, /))]
    fn get(&self, py: Python<'_>, id: PyId) -> PyResult<Option<Py<PyAny>>> {
        let rec = py
            .detach_checked(|| self.inner.get(id.0))
            .map_err(to_py_err)?;
        rec.map(|r| record_to_py(py, &r)).transpose()
    }

    #[doc = stub_doc!("VerifiedStore.get_many")]
    #[pyo3(signature = (ids, /))]
    fn get_many(&self, py: Python<'_>, ids: Vec<PyId>) -> PyResult<Vec<Py<PyAny>>> {
        let ids = record_ids(ids);
        let recs = py
            .detach_checked(|| self.inner.get_many(&ids))
            .map_err(to_py_err)?;
        records_to_py(py, &recs)
    }

    #[doc = stub_doc!("VerifiedStore.list")]
    #[pyo3(signature = (*, filter=None, limit=None))]
    fn list(
        &self,
        py: Python<'_>,
        filter: Option<Bound<'_, PyAny>>,
        #[pyo3(from_py_with = arg)] limit: Option<usize>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let filter = parse_filter(filter.as_ref())?;
        let recs = py
            .detach_checked(|| self.inner.list(filter.as_ref(), limit))
            .map_err(to_py_err)?;
        records_to_py(py, &recs)
    }

    #[doc = stub_doc!("VerifiedStore.list_page")]
    #[pyo3(signature = (*, filter=None, limit=1000, cursor=None, with_vectors=false))]
    fn list_page(
        &self,
        py: Python<'_>,
        filter: Option<Bound<'_, PyAny>>,
        #[pyo3(from_py_with = arg)] limit: usize,
        #[pyo3(from_py_with = arg)] cursor: Option<(u64, u64)>,
        with_vectors: bool,
    ) -> PyResult<Py<PyAny>> {
        let filter = parse_filter(filter.as_ref())?;
        let cursor = cursor.map(|(epoch, slot)| ListCursor { epoch, slot });
        let page = py
            .detach_checked(|| {
                self.inner
                    .list_page(filter.as_ref(), limit, cursor, with_vectors)
            })
            .map_err(to_py_err)?;
        list_page_to_py(py, page, self.inner.dim().unwrap_or(0))
    }

    #[doc = stub_doc!("VerifiedStore.upsert_exact")]
    #[pyo3(signature = (codes, norms_q20, ids, /, *, payloads=None, doc_ids=None, sparse=None))]
    #[allow(clippy::too_many_arguments)]
    fn upsert_exact(
        &self,
        py: Python<'_>,
        codes: PyReadonlyArray2<'_, i16>,
        norms_q20: PyReadonlyArray1<'_, u64>,
        ids: Vec<PyId>,
        payloads: Option<Vec<Option<Bound<'_, PyAny>>>>,
        doc_ids: Option<Vec<Option<String>>>,
        #[pyo3(from_py_with = arg)] sparse: Option<Vec<Option<PySparse>>>,
    ) -> PyResult<Vec<PyId>> {
        let codes = codes.as_array();
        let norms = norms_q20.as_slice().map_err(|e| value_err(e.to_string()))?;
        let n = codes.nrows();
        if norms.len() != n || ids.len() != n {
            return Err(value_err(format!(
                "codes rows ({n}), norms_q20 ({}) and ids ({}) must have equal length",
                norms.len(),
                ids.len()
            )));
        }
        let payloads = payloads_from_py(payloads, n)?;
        let doc_ids = column_or_none("doc_ids", doc_ids, n, "codes rows")?;
        let sparse = self.sparse_rows(sparse, n, true)?;
        let records: Vec<ExactRecord> = codes
            .outer_iter()
            .zip(norms)
            .zip(ids)
            .zip(payloads)
            .zip(doc_ids)
            .zip(sparse)
            .map(|(((((row, &norm_q20), id), payload), doc_id), sparse)| {
                let vector = ExactVector {
                    codes: row.to_vec(),
                    norm_q20,
                };
                let mut r = ExactRecord::new(id.0, vector)
                    .with_payload(payload)
                    .with_sparse(sparse);
                r.doc_id = doc_id;
                r
            })
            .collect();
        py.detach_checked(|| self.inner.upsert_exact(records))
            .map(py_ids)
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.search")]
    #[pyo3(signature = (query, /, *, k=10, filter=None, allowed_ids=None, allowed_doc_ids=None, score_threshold=None, threshold_on_raw=false, dedup_by_doc_id=false, threads=None, with_ties=false, max_results=None))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = arg)] k: usize,
        filter: Option<Bound<'_, PyAny>>,
        allowed_ids: Option<Vec<PyId>>,
        allowed_doc_ids: Option<Vec<String>>,
        #[pyo3(from_py_with = arg)] score_threshold: Option<f64>,
        threshold_on_raw: bool,
        dedup_by_doc_id: bool,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
        with_ties: bool,
        #[pyo3(from_py_with = arg)] max_results: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let q = extract_vector_f32_or_f64(query)?;
        let filter = parse_filter(filter.as_ref())?;
        let mut opts = SearchOptions::default()
            .with_k(k)
            .with_filter(filter)
            .with_score_threshold(score_threshold)
            .with_threshold_on_raw(threshold_on_raw)
            .with_dedup_by_doc_id(dedup_by_doc_id)
            .with_threads(threads_from(threads).map_err(to_py_err)?)
            .with_ties(with_ties)
            .with_max_results(max_results);
        opts.allowed_ids = allowed_ids.map(record_ids);
        opts.allowed_doc_ids = allowed_doc_ids;
        let res = py
            .detach_checked(|| self.inner.search(&q, &opts))
            .map_err(to_py_err)?;
        search_result_to_py(py, res)
    }

    #[doc = stub_doc!("VerifiedStore.search_batch")]
    #[pyo3(signature = (queries, /, *, k=10, filter=None, filters=None, allowed_ids=None, allowed_doc_ids=None, score_threshold=None, threshold_on_raw=false, dedup_by_doc_id=false, threads=None, with_ties=false, max_results=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_batch(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = arg)] k: usize,
        filter: Option<Bound<'_, PyAny>>,
        filters: Option<Vec<Option<Bound<'_, PyAny>>>>,
        allowed_ids: Option<Vec<PyId>>,
        allowed_doc_ids: Option<Vec<String>>,
        #[pyo3(from_py_with = arg)] score_threshold: Option<f64>,
        threshold_on_raw: bool,
        dedup_by_doc_id: bool,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
        with_ties: bool,
        #[pyo3(from_py_with = arg)] max_results: Option<usize>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let rows = extract_vectors_2d(queries)?;
        if rows.len() > 0 && rows.dim() == 0 {
            return Err(value_err("query rows must not be empty"));
        }
        let filter = parse_filter(filter.as_ref())?;
        let per_query = filters
            .map(|fs| {
                fs.iter()
                    .map(|f| parse_filter(f.as_ref()))
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;
        let mut opts = SearchOptions::default()
            .with_k(k)
            .with_filter(filter)
            .with_score_threshold(score_threshold)
            .with_threshold_on_raw(threshold_on_raw)
            .with_dedup_by_doc_id(dedup_by_doc_id)
            .with_threads(threads_from(threads).map_err(to_py_err)?)
            .with_ties(with_ties)
            .with_max_results(max_results);
        opts.allowed_ids = allowed_ids.map(record_ids);
        opts.allowed_doc_ids = allowed_doc_ids;
        let results = py
            .detach_checked(|| match (&rows, &per_query) {
                (Vectors2D::F32(q), Some(fs)) => {
                    self.inner.search_batch_filters(&q.data, q.dim, fs, &opts)
                }
                (Vectors2D::F32(q), None) => self.inner.search_batch(&q.data, q.dim, &opts),
                (Vectors2D::F64(q), Some(fs)) => {
                    self.inner.search_batch_filters(&q.data, q.dim, fs, &opts)
                }
                (Vectors2D::F64(q), None) => self.inner.search_batch(&q.data, q.dim, &opts),
            })
            .map_err(to_py_err)?;
        results
            .into_iter()
            .map(|res| search_result_to_py(py, res))
            .collect()
    }

    #[doc = stub_doc!("VerifiedStore.search_mmr")]
    #[pyo3(signature = (query, /, *, k=10, fetch_k=20, lambda_mult=0.5, filter=None, allowed_ids=None, allowed_doc_ids=None, score_threshold=None, threshold_on_raw=false, dedup_by_doc_id=false, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_mmr(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] fetch_k: usize,
        #[pyo3(from_py_with = arg)] lambda_mult: f32,
        filter: Option<Bound<'_, PyAny>>,
        allowed_ids: Option<Vec<PyId>>,
        allowed_doc_ids: Option<Vec<String>>,
        #[pyo3(from_py_with = arg)] score_threshold: Option<f64>,
        threshold_on_raw: bool,
        dedup_by_doc_id: bool,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let q = extract_vector_f32_or_f64(query)?;
        let filter = parse_filter(filter.as_ref())?;
        let mut opts = SearchOptions::default()
            .with_k(k)
            .with_filter(filter)
            .with_score_threshold(score_threshold)
            .with_threshold_on_raw(threshold_on_raw)
            .with_dedup_by_doc_id(dedup_by_doc_id)
            .with_threads(threads_from(threads).map_err(to_py_err)?);
        opts.allowed_ids = allowed_ids.map(record_ids);
        opts.allowed_doc_ids = allowed_doc_ids;
        let res = py
            .detach_checked(|| self.inner.search_mmr(&q, fetch_k, lambda_mult, &opts))
            .map_err(to_py_err)?;
        search_result_to_py(py, res)
    }

    #[doc = stub_doc!("VerifiedStore.clear")]
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        py.detach_checked(|| self.inner.clear()).map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.compact")]
    fn compact(&self, py: Python<'_>) -> PyResult<()> {
        py.detach_checked(|| self.inner.compact())
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.cluster_by")]
    #[pyo3(signature = (field, /))]
    fn cluster_by(&self, py: Python<'_>, field: Option<String>) -> PyResult<()> {
        py.detach_checked(|| self.inner.cluster_by(field.as_deref()))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.cluster_key")]
    #[getter]
    fn cluster_key(&self) -> Option<String> {
        self.inner.cluster_key()
    }

    #[doc = stub_doc!("VerifiedStore.save")]
    #[pyo3(signature = (path, /))]
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach_checked(|| self.inner.save(&path))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.snapshot")]
    #[pyo3(signature = (path, /))]
    fn snapshot(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach_checked(|| self.inner.snapshot(&path))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.backup")]
    #[pyo3(signature = (path, /))]
    fn backup(&self, py: Python<'_>, path: PathBuf) -> PyResult<u64> {
        py.detach_checked(|| self.inner.backup(&path))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.patch_payload")]
    #[pyo3(signature = (id, patch, /))]
    fn patch_payload(&self, py: Python<'_>, id: PyId, patch: &Bound<'_, PyAny>) -> PyResult<bool> {
        let json_patch = object_to_json(patch)?;
        py.detach_checked(|| self.inner.patch_payload(id.0, json_patch))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.create_payload_index")]
    #[pyo3(signature = (field, kind, /))]
    fn create_payload_index(&self, py: Python<'_>, field: String, kind: &str) -> PyResult<()> {
        let idx_type = kind.parse::<FieldIndexType>().map_err(to_py_err)?;
        py.detach_checked(|| self.inner.create_payload_index(&field, idx_type))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.drop_payload_index")]
    #[pyo3(signature = (field, /))]
    fn drop_payload_index(&self, py: Python<'_>, field: String) -> PyResult<bool> {
        py.detach_checked(|| self.inner.drop_payload_index(&field))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.list_payload_indexes")]
    fn list_payload_indexes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let schema = py.detach_infallible(|| self.inner.list_payload_indexes())?;
        payload_indexes_to_py(py, schema)
    }

    #[doc = stub_doc!("VerifiedStore.count")]
    #[pyo3(signature = (*, filter=None))]
    fn count(&self, py: Python<'_>, filter: Option<Bound<'_, PyAny>>) -> PyResult<usize> {
        let filter = parse_filter(filter.as_ref())?;
        py.detach_checked(|| self.inner.count(filter.as_ref()))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.sparse_scale")]
    #[getter]
    fn sparse_scale(&self) -> Option<u32> {
        self.inner.sparse_scale()
    }

    #[doc = stub_doc!("VerifiedStore.search_sparse")]
    #[pyo3(signature = (query, /, *, k=10, filter=None, allowed_ids=None, allowed_doc_ids=None, with_ties=false, max_results=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_sparse(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = arg)] query: PySparse,
        #[pyo3(from_py_with = arg)] k: usize,
        filter: Option<Bound<'_, PyAny>>,
        allowed_ids: Option<Vec<PyId>>,
        allowed_doc_ids: Option<Vec<String>>,
        with_ties: bool,
        #[pyo3(from_py_with = arg)] max_results: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let (indices, weights) = query;
        let q = self.sparse_vector(indices, &weights, false)?;
        let mut opts = SparseSearchOptions::default()
            .with_k(k)
            .with_filter(parse_filter(filter.as_ref())?)
            .with_ties(with_ties)
            .with_max_results(max_results);
        opts.allowed_ids = allowed_ids.map(record_ids);
        opts.allowed_doc_ids = allowed_doc_ids;
        let res = py
            .detach_checked(|| self.inner.search_sparse(&q, &opts))
            .map_err(to_py_err)?;
        sparse_result_to_py(py, &res)
    }

    #[doc = stub_doc!("VerifiedStore.search_hybrid")]
    #[pyo3(signature = (query, sparse, /, *, k=10, w_dense=1, w_sparse=1, filter=None, allowed_ids=None, allowed_doc_ids=None, threads=None, with_ties=false, max_results=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_hybrid(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = arg)] sparse: PySparse,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] w_dense: u32,
        #[pyo3(from_py_with = arg)] w_sparse: u32,
        filter: Option<Bound<'_, PyAny>>,
        allowed_ids: Option<Vec<PyId>>,
        allowed_doc_ids: Option<Vec<String>>,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
        with_ties: bool,
        #[pyo3(from_py_with = arg)] max_results: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let q = extract_vector_f32_or_f64(query)?;
        let (indices, weights) = sparse;
        let sq = self.sparse_vector(indices, &weights, false)?;
        let mut opts = HybridSearchOptions::default()
            .with_k(k)
            .with_filter(parse_filter(filter.as_ref())?)
            .with_weights(w_dense, w_sparse)
            .with_threads(threads_from(threads).map_err(to_py_err)?)
            .with_ties(with_ties)
            .with_max_results(max_results);
        opts.allowed_ids = allowed_ids.map(record_ids);
        opts.allowed_doc_ids = allowed_doc_ids;
        let res = py
            .detach_checked(|| self.inner.search_hybrid(&q, &sq, &opts))
            .map_err(to_py_err)?;
        hybrid_result_to_py(py, res)
    }

    #[doc = stub_doc!("VerifiedStore.get_sparse")]
    #[pyo3(signature = (id, /))]
    fn get_sparse(&self, id: PyId) -> PyResult<Option<(Vec<u32>, Vec<u16>)>> {
        let row = self.inner.get_sparse(id.0).map_err(to_py_err)?;
        Ok(row.as_ref().map(sparse_to_py))
    }

    #[doc = stub_doc!("VerifiedStore.state_hash")]
    #[pyo3(signature = (*, now_ms=None))]
    fn state_hash<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = arg)] now_ms: Option<u64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let h = py
            .detach_checked(|| self.inner.state_hash(now_ms))
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &h))
    }

    #[doc = stub_doc!("VerifiedStore.stats")]
    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let st = py.detach_infallible(|| self.inner.stats())?;
        stats_to_py(py, &st)
    }

    #[doc = stub_doc!("VerifiedStore.verify")]
    fn verify(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let rep = py
            .detach_checked(|| self.inner.verify())
            .map_err(to_py_err)?;
        verify_report_to_py(py, &rep)
    }

    #[doc = stub_doc!("VerifiedStore.scrub")]
    #[pyo3(signature = (*, cursor=None, max_bytes=64 * 1024 * 1024))]
    fn scrub(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = arg)] cursor: Option<(u64, u64, usize, usize)>,
        #[pyo3(from_py_with = arg)] max_bytes: u64,
    ) -> PyResult<Py<PyAny>> {
        let cursor = cursor.map(|(gen_id, chunk, file, block)| ScrubCursor {
            gen_id,
            chunk,
            file,
            block,
        });
        let p = py
            .detach_checked(|| self.inner.scrub(cursor, max_bytes))
            .map_err(to_py_err)?;
        scrub_to_py(py, &p)
    }

    #[doc = stub_doc!("VerifiedStore.verify_dir")]
    #[staticmethod]
    #[pyo3(signature = (path, /))]
    fn verify_dir(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyAny>> {
        let rep = py
            .detach_checked(|| RustStore::verify_dir(&path))
            .map_err(to_py_err)?;
        verify_report_to_py(py, &rep)
    }

    #[doc = stub_doc!("VerifiedStore.checkpoint")]
    fn checkpoint(&self, py: Python<'_>) -> PyResult<()> {
        py.detach_checked(|| self.inner.checkpoint())
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.flush")]
    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        py.detach_checked(|| self.inner.flush()).map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.close")]
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach_checked(|| self.inner.close()).map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedStore.closed")]
    #[getter]
    fn closed(&self) -> bool {
        self.inner.is_closed()
    }

    #[doc = stub_doc!("VerifiedStore.read_only")]
    #[getter]
    fn read_only(&self) -> bool {
        self.inner.is_read_only()
    }

    #[doc = stub_doc!("VerifiedStore.metadata")]
    #[getter]
    fn metadata(&self) -> std::collections::BTreeMap<String, String> {
        self.inner.metadata()
    }

    #[doc = stub_doc!("VerifiedStore.set_metadata")]
    #[pyo3(signature = (metadata, /))]
    fn set_metadata(&self, py: Python<'_>, metadata: &Bound<'_, PyAny>) -> PyResult<()> {
        let metadata = string_map(metadata)?;
        py.detach_checked(|| self.inner.set_metadata(metadata))
            .map_err(to_py_err)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (exc_type=None, exc_val=None, exc_tb=None, /))]
    fn __exit__(
        &self,
        py: Python<'_>,
        exc_type: Option<&Bound<'_, PyAny>>,
        exc_val: Option<&Bound<'_, PyAny>>,
        exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let _ = (exc_type, exc_val, exc_tb);
        self.close(py)?;
        Ok(false)
    }

    #[doc = stub_doc!("VerifiedStore.info")]
    fn info(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let info = py.detach_infallible(|| self.inner.info())?;
        info_to_py(py, &info)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let (info, path, read_only, closed) = py.detach_infallible(|| {
            (
                self.inner.info(),
                self.inner.persist_dir(),
                self.inner.is_read_only(),
                self.inner.is_closed(),
            )
        })?;
        let py_repr =
            |s: &str| -> PyResult<String> { Ok(PyString::new(py, s).repr()?.to_string()) };
        let path = match path {
            Some(p) => py_repr(&p.to_string_lossy())?,
            None => "None".to_string(),
        };
        let dim = info
            .dim
            .map_or_else(|| "None".to_string(), |d| d.to_string());
        let mut out = format!(
            "VerifiedStore({}, path={path}, count={}, dim={dim}, metric={}, mmap={}",
            py_repr(&info.name)?,
            info.count,
            py_repr(info.metric.as_str())?,
            if info.is_mmap { "True" } else { "False" },
        );
        if read_only {
            out.push_str(", read_only=True");
        }
        if closed {
            out.push_str(", closed=True");
        }
        out.push(')');
        Ok(out)
    }

    #[doc = stub_doc!("VerifiedStore.dim")]
    #[getter]
    fn dim(&self) -> Option<usize> {
        self.inner.dim()
    }

    #[doc = stub_doc!("VerifiedStore.metric")]
    #[getter]
    fn metric(&self) -> &'static str {
        self.inner.metric().as_str()
    }

    #[doc = stub_doc!("VerifiedStore.is_mmap_backed")]
    #[getter]
    fn is_mmap_backed(&self) -> bool {
        self.inner.info().is_mmap
    }

    #[doc = stub_doc!("VerifiedStore.gen_id")]
    #[getter]
    fn gen_id(&self) -> u64 {
        self.inner.gen_id()
    }

    #[doc = stub_doc!("VerifiedStore.last_seq")]
    #[getter]
    fn last_seq(&self) -> u64 {
        self.inner.last_seq()
    }

    #[doc = stub_doc!("VerifiedStore.is_payload_disk_backed")]
    #[getter]
    fn is_payload_disk_backed(&self) -> bool {
        self.inner.is_payload_disk_backed()
    }
}
