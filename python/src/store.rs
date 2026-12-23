//! `VerifiedStore` Python class and the process-wide open-store registry.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::coalesce::Coalescer;
use crate::convert::{
    Rows, Vectors2D, arg, extract_vector_f32_or_f64, extract_vectors_2d, named, object_to_json,
    parse_filter, parse_fsync_policy, payloads_from_py, string_map,
};
use crate::errors::{DetachChecked, to_py_err, value_err};
use crate::ids::{GivenId, PyId, py_ids, record_ids, returned_ids};
use crate::reads::PyStoreView;
use crate::to_py::{
    info_to_py, payload_indexes_to_py, scrub_to_py, stats_to_py, verify_report_to_py,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyString;
use ultrafine_vec::FieldIndexType;
use ultrafine_vec::SparseVector;
use ultrafine_vec::UltrafineError;
use ultrafine_vec::{DEFAULT_WAL_MAX_BYTES, DEFAULT_WAL_MAX_OPS};
use ultrafine_vec::{Durability, FsyncPolicy, INLINE, StoreOptions, ThreadBudget, threads_from};
use ultrafine_vec::{
    ExactRecord, ExactVector, FloatElem, Metric, Payload, RecordId, ScrubCursor, UpsertRecord,
    VerifiedStore as RustStore,
};
use ultrafine_vec::{SearchOptions, StoreSearchResult};

/// One record per row of `rows`, zipped with the per-row columns (all of length `rows.n`).
fn upsert_records<T: Copy>(
    rows: Rows<T>,
    payloads: Vec<Payload>,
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
    coalescer: Coalescer,
}

/// Scans of fewer candidates run on the calling thread (the engine's fan-out threshold): callers
/// do not queue for the pool, and sharing would only serialize them.
const SHARE_MIN_DOCS: usize = 8192;

/// Open stores of this process, closed (synced) by an `atexit` hook: CPython does not promise to
/// finalize objects at interpreter exit, so `Drop`'s best-effort sync alone could be skipped.
/// Each entry records the opening pid, so a `fork()`ed child never closes its parent's stores.
static OPEN_STORES: Mutex<Vec<(u32, Weak<RustStore>)>> = Mutex::new(Vec::new());

impl PyVerifiedStore {
    /// What the reads of [`crate::reads`] run on.
    pub(super) fn reads(&self) -> PyResult<&RustStore> {
        Ok(&self.inner)
    }

    /// `store.search`. Without `threads`, on a store that has a pool, an unfiltered search shares
    /// its scan with concurrent ones, and a filtered search takes one thread while such a scan has
    /// the pool.
    pub(super) fn run_search(
        &self,
        store: &RustStore,
        q: Vec<f64>,
        mut opts: SearchOptions,
    ) -> ultrafine_vec::Result<StoreSearchResult> {
        if opts.threads.is_some() || matches!(store.thread_budget(), ThreadBudget::Inline) {
            return store.search(&q, &opts);
        }
        if opts.filter.is_some() || opts.allowed_ids.is_some() || opts.allowed_doc_ids.is_some() {
            if self.coalescer.is_active() {
                opts.threads = INLINE;
            }
            return store.search(&q, &opts);
        }
        // A query that no scan can answer fails here, on its own.
        let valid = store.dim() == Some(q.len()) && q.iter().all(|x| x.is_finite());
        if !valid || store.len() < SHARE_MIN_DOCS {
            return store.search(&q, &opts);
        }
        self.coalescer.search(store, q, opts)
    }

    fn registered(store: RustStore) -> Self {
        let inner = Arc::new(store);
        let mut reg = OPEN_STORES.lock().unwrap_or_else(PoisonError::into_inner);
        reg.retain(|(_, w)| w.strong_count() > 0);
        reg.push((std::process::id(), Arc::downgrade(&inner)));
        Self {
            inner,
            coalescer: Coalescer::new(),
        }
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
pub(super) type PySparse = (Vec<u32>, Vec<f64>);

/// Float weights are quantized with `scale`; without one each weight must be an integer in
/// `0..=65535`.
pub(super) fn sparse_vector(
    scale: Option<u32>,
    indices: Vec<u32>,
    weights: &[f64],
) -> PyResult<SparseVector> {
    match scale {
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

impl PyVerifiedStore {
    /// `raw`: the weights are stored integers, as `list_page` exports them.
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
        let scale = self.inner.sparse_scale().filter(|_| !raw);
        rows.into_iter()
            .map(|r| r.map(|(i, w)| sparse_vector(scale, i, &w)).transpose())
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
        .durability(named::<Durability>(durability)?)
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
        durability=None,
        mmap=None,
        fsync_policy=None,
        fsync_batch_size=None,
        fsync_batch_ms=None,
        wal_max_bytes=None,
        wal_max_ops=None,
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
        durability: Option<&str>,
        mmap: Option<bool>,
        fsync_policy: Option<&str>,
        #[pyo3(from_py_with = arg)] fsync_batch_size: Option<usize>,
        #[pyo3(from_py_with = arg)] fsync_batch_ms: Option<u64>,
        #[pyo3(from_py_with = arg)] wal_max_bytes: Option<u64>,
        #[pyo3(from_py_with = arg)] wal_max_ops: Option<usize>,
        #[pyo3(from_py_with = arg)] auto_compact_tombstone_ratio: Option<f64>,
        #[pyo3(from_py_with = arg)] sparse_scale: Option<u32>,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Self> {
        if path.is_none() {
            let given = [
                ("durability", durability.is_some()),
                ("mmap", mmap.is_some()),
                ("fsync_policy", fsync_policy.is_some()),
                ("fsync_batch_size", fsync_batch_size.is_some()),
                ("fsync_batch_ms", fsync_batch_ms.is_some()),
                ("wal_max_bytes", wal_max_bytes.is_some()),
                ("wal_max_ops", wal_max_ops.is_some()),
            ];
            if let Some((name, _)) = given.iter().find(|(_, given)| *given) {
                return Err(value_err(format!(
                    "{name} needs path: a store without a directory has no files and no WAL"
                )));
            }
        }
        let policy = parse_fsync_policy(
            fsync_policy.unwrap_or("every_op"),
            fsync_batch_size,
            fsync_batch_ms,
        )?;
        let opts = store_options(
            durability.unwrap_or("wal"),
            mmap.unwrap_or(true),
            policy,
            threads,
        )?
        .wal_max_bytes(wal_max_bytes.unwrap_or(DEFAULT_WAL_MAX_BYTES))
        .wal_max_ops(wal_max_ops.unwrap_or(DEFAULT_WAL_MAX_OPS))
        .auto_compact_tombstone_ratio(auto_compact_tombstone_ratio)
        .sparse_scale(sparse_scale)
        .name(name)
        .dim(dim)
        .metric(named::<Metric>(metric)?);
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
            .metric(named::<Metric>(metric)?)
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
            opts = opts.metric(named::<Metric>(m)?);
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
        let payload = payload.map(object_to_json).transpose()?;
        py.detach_checked(|| match (vec, payload) {
            (Some(v), Some(p)) => self.inner.update(id.0, &v, p),
            (Some(v), None) => self.inner.update_vector(id.0, &v),
            (None, Some(p)) => self.inner.update_payload(id.0, p),
            (None, None) => Err(UltrafineError::InvalidParameter(
                "update needs a vector, a payload or both".to_string(),
            )),
        })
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

    #[doc = stub_doc!("VerifiedStore.view")]
    fn view(&self, py: Python<'_>) -> PyResult<PyStoreView> {
        let view = py.detach_checked(|| self.inner.view()).map_err(to_py_err)?;
        Ok(PyStoreView::new(self.inner.info().name, view))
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
        let idx_type = named::<FieldIndexType>(kind)?;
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

    #[doc = stub_doc!("VerifiedStore.sparse_scale")]
    #[getter]
    fn sparse_scale(&self) -> Option<u32> {
        self.inner.sparse_scale()
    }

    #[doc = stub_doc!("VerifiedStore.stats")]
    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let st = py.detach_infallible(|| self.inner.stats())?;
        stats_to_py(py, &st)
    }

    #[doc = stub_doc!("VerifiedStore._shared_scans")]
    fn _shared_scans(&self) -> (u64, u64) {
        self.coalescer.stats()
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
        let cursor = cursor.map(ScrubCursor::from);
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
