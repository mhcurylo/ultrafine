//! PyO3 + NumPy Python bindings for `ultrafine-vec`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use pyo3::sync::GILOnceCell;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType};
use serde_json::{Map, Number, Value};

use crate::engine::{
    quantize_f32_to_i16_padded, SearchCertificate as RustCert, VerifiedIndex as RustIndex,
    BLOCK_SIZE, S_REF,
};
use crate::error::UltrafineError;
use crate::filter::FilterExpr;
use crate::meta_index::FieldIndexType;
use crate::sparse::SparseVector;
use crate::store::{
    CheckStatus, ExactRecord, ExactVector, ListCursor, Metric, ScrubCursor, SearchOptions,
    StoreSearchHit, UpsertRecord, UpsertRecordF64, VerifiedStore as RustStore, VerifyReport,
};
use crate::wal::{FsyncPolicy, StoreConfig, DEFAULT_WAL_MAX_BYTES, DEFAULT_WAL_MAX_OPS};

mod exc {
    pyo3::create_exception!(
        ultrafine_vec,
        UltrafineError,
        pyo3::exceptions::PyException,
        "Base class of every error raised by ultrafine-vec."
    );
}

/// Exception classes that multiply inherit from `UltrafineError` and a builtin.
/// `create_exception!` supports a single base only, so these are built with `type()`.
macro_rules! mixed_exception {
    ($cell:ident, $getter:ident, $name:literal, $builtin:literal, $doc:literal) => {
        static $cell: GILOnceCell<Py<PyType>> = GILOnceCell::new();

        fn $getter(py: Python<'_>) -> PyResult<&Bound<'_, PyType>> {
            Ok($cell
                .get_or_try_init(py, || -> PyResult<Py<PyType>> {
                    let builtins = py.import("builtins")?;
                    let bases = PyTuple::new(
                        py,
                        [
                            py.get_type::<exc::UltrafineError>().into_any(),
                            builtins.getattr($builtin)?,
                        ],
                    )?;
                    let ns = PyDict::new(py);
                    ns.set_item("__module__", "ultrafine_vec")?;
                    ns.set_item("__doc__", $doc)?;
                    let ty = builtins.getattr("type")?.call1(($name, bases, ns))?;
                    Ok(ty.downcast_into::<PyType>()?.unbind())
                })?
                .bind(py))
        }
    };
}

mixed_exception!(
    VALUE_ERROR_TY,
    ultrafine_value_error,
    "UltrafineValueError",
    "ValueError",
    "Invalid argument or data; also a `ValueError`."
);
mixed_exception!(
    INDEX_ERROR_TY,
    ultrafine_index_error,
    "UltrafineIndexError",
    "IndexError",
    "Document id out of range; also an `IndexError`."
);
mixed_exception!(
    LOCKED_ERROR_TY,
    store_locked_error,
    "StoreLockedError",
    "BlockingIOError",
    "Store directory is locked by another writer; also a `BlockingIOError`."
);
mixed_exception!(
    CLOSED_ERROR_TY,
    store_closed_error,
    "StoreClosedError",
    "ValueError",
    "Mutation attempted on a closed store; also a `ValueError`."
);
mixed_exception!(
    READONLY_ERROR_TY,
    read_only_store_error,
    "ReadOnlyStoreError",
    "PermissionError",
    "Mutation attempted on a read-only store; also a `PermissionError`."
);
mixed_exception!(
    POISONED_ERROR_TY,
    store_poisoned_error,
    "StorePoisonedError",
    "OSError",
    "An earlier WAL write, sync or checkpoint failed; reopen the store. Also an `OSError`."
);
mixed_exception!(
    CORRUPT_ERROR_TY,
    corrupt_index_error,
    "CorruptIndexError",
    "OSError",
    "Index or WAL data on disk is corrupt; also an `OSError`."
);

fn raise(
    getter: for<'py> fn(Python<'py>) -> PyResult<&'py Bound<'py, PyType>>,
    msg: String,
) -> PyErr {
    Python::with_gil(|py| match getter(py) {
        Ok(ty) => PyErr::from_type(ty.clone(), msg),
        Err(e) => e,
    })
}

/// `ultrafine_vec.UltrafineValueError` (subclass of `ValueError`).
pub(crate) fn value_err(msg: impl Into<String>) -> PyErr {
    raise(ultrafine_value_error, msg.into())
}

/// Releases the GIL like `Python::allow_threads`, but converts a panic in the closure
/// into `UltrafineError::Internal` instead of a `PanicException`.
/// `catch_unwind` costs nothing on the non-panicking path (table-based unwinding).
trait AllowThreadsChecked {
    fn allow_threads_checked<T, F>(self, f: F) -> Result<T, UltrafineError>
    where
        F: FnOnce() -> Result<T, UltrafineError> + Send,
        T: Send;

    fn allow_threads_infallible<T, F>(self, f: F) -> PyResult<T>
    where
        F: FnOnce() -> T + Send,
        T: Send;
}

fn verify_report_to_py(py: Python<'_>, rep: &VerifyReport) -> PyResult<PyObject> {
    let d = PyDict::new(py);
    d.set_item("ok", rep.is_ok())?;
    d.set_item("format_version", rep.format_version)?;
    d.set_item("gen_id", rep.gen_id)?;
    d.set_item("payload_frames_checked", rep.payload_frames_checked)?;
    d.set_item("blocks_checked", rep.blocks_checked)?;
    d.set_item("wal_frames", rep.wal_frames)?;
    d.set_item("wal_torn_tail", rep.wal_torn_tail)?;
    let checks = PyList::empty(py);
    for c in &rep.checks {
        let cd = PyDict::new(py);
        cd.set_item("file", &c.file)?;
        cd.set_item(
            "status",
            match c.status {
                CheckStatus::Ok => "ok",
                CheckStatus::Corrupt => "corrupt",
                CheckStatus::Missing => "missing",
                CheckStatus::Unchecked => "unchecked",
            },
        )?;
        cd.set_item("detail", &c.detail)?;
        checks.append(cd)?;
    }
    d.set_item("checks", checks)?;
    Ok(d.into_any().unbind())
}

fn panic_to_error(payload: Box<dyn std::any::Any + Send>) -> UltrafineError {
    let msg = payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_owned());
    UltrafineError::Internal(msg)
}

impl AllowThreadsChecked for Python<'_> {
    fn allow_threads_checked<T, F>(self, f: F) -> Result<T, UltrafineError>
    where
        F: FnOnce() -> Result<T, UltrafineError> + Send,
        T: Send,
    {
        self.allow_threads(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                .unwrap_or_else(|p| Err(panic_to_error(p)))
        })
    }

    fn allow_threads_infallible<T, F>(self, f: F) -> PyResult<T>
    where
        F: FnOnce() -> T + Send,
        T: Send,
    {
        self.allow_threads(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)))
            .map_err(|p| to_py_err(panic_to_error(p)))
    }
}

pub(crate) fn to_py_err(err: UltrafineError) -> PyErr {
    use UltrafineError as E;
    let msg = err.to_string();
    match err {
        E::InvalidDim { .. }
        | E::DimMismatch { .. }
        | E::NonFiniteVector { .. }
        | E::InvalidParameter(_)
        | E::NormOutOfRange { .. }
        | E::BufferLengthMismatch { .. }
        | E::MaskLengthMismatch { .. }
        | E::DuplicateAllowedId { .. }
        | E::FilterError(_)
        | E::CollectionError(_) => value_err(msg),
        E::OutOfBoundsId { .. } => raise(ultrafine_index_error, msg),
        E::StoreLocked { .. } => raise(store_locked_error, msg),
        E::StoreClosed { .. } => raise(store_closed_error, msg),
        E::ReadOnlyStore { .. } => raise(read_only_store_error, msg),
        E::CorruptIndex(_) | E::CorruptWal(_) => raise(corrupt_index_error, msg),
        E::StorePoisoned { .. } => raise(store_poisoned_error, msg),
        E::Internal(_) => PyErr::new::<exc::UltrafineError, _>(msg),
        E::Io(e) => match e.raw_os_error() {
            Some(code) => PyOSError::new_err((code, e.to_string())),
            None => PyOSError::new_err(e.to_string()),
        },
    }
}

fn build_store_config(
    fsync_policy: &str,
    fsync_batch_size: usize,
    fsync_batch_ms: Option<u64>,
    wal_max_bytes: u64,
    wal_max_ops: usize,
    auto_compact_tombstone_ratio: Option<f64>,
    sparse_scale: Option<u32>,
) -> PyResult<StoreConfig> {
    let policy = FsyncPolicy::from_str_name(fsync_policy, fsync_batch_size, fsync_batch_ms)
        .map_err(to_py_err)?;
    let cfg = StoreConfig {
        fsync_policy: policy,
        wal_max_bytes,
        wal_max_ops,
        auto_compact_tombstone_ratio,
        sparse_scale,
    };
    cfg.validate().map_err(to_py_err)?;
    Ok(cfg)
}

fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.downcast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if let Ok(i) = obj.downcast::<PyInt>() {
        if let Ok(v) = i.extract::<i64>() {
            return Ok(Value::Number(Number::from(v)));
        }
        let v = i.extract::<u64>()?;
        return Ok(Value::Number(Number::from(v)));
    }
    if let Ok(f) = obj.downcast::<PyFloat>() {
        let v = f.value();
        let n = Number::from_f64(v)
            .ok_or_else(|| value_err("non-finite float (NaN/Inf) not allowed in JSON payload"))?;
        return Ok(Value::Number(n));
    }
    if let Ok(s) = obj.downcast::<PyString>() {
        return Ok(Value::String(s.to_str()?.to_string()));
    }
    if let Ok(list) = obj.downcast::<PyList>() {
        let mut arr = Vec::with_capacity(list.len());
        for item in list.iter() {
            arr.push(py_to_json(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    if let Ok(dict) = obj.downcast::<PyDict>() {
        let mut map = Map::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let ks = k.extract::<String>()?;
            map.insert(ks, py_to_json(&v)?);
        }
        return Ok(Value::Object(map));
    }
    if let Ok(seq) = obj.extract::<Vec<Bound<'_, PyAny>>>() {
        let mut arr = Vec::with_capacity(seq.len());
        for item in seq {
            arr.push(py_to_json(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    Err(value_err(format!(
        "unsupported metadata value type: {}",
        obj.get_type().name()?
    )))
}

fn json_to_py(py: Python<'_>, val: &Value) -> PyResult<PyObject> {
    match val {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else {
                let f = n.as_f64().unwrap_or(0.0);
                Ok(f.into_pyobject(py)?.into_any().unbind())
            }
        }
        Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

fn extract_vector_f32_or_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        let s = arr
            .as_slice()
            .map_err(|_| value_err("query/vector must be contiguous"))?;
        return Ok(s.iter().map(|&x| x as f64).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let s = arr
            .as_slice()
            .map_err(|_| value_err("query/vector must be contiguous"))?;
        return Ok(s.to_vec());
    }
    obj.extract::<Vec<f64>>()
}

fn extract_vectors_2d(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<Vec<f64>>, bool)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let shape = arr.shape();
        let n = shape[0];
        let d = shape[1];
        let s = arr
            .as_slice()
            .map_err(|_| value_err("vectors must be C-contiguous float32"))?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(s[i * d..(i + 1) * d].iter().map(|&x| x as f64).collect());
        }
        return Ok((out, true));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        let n = shape[0];
        let d = shape[1];
        let s = arr
            .as_slice()
            .map_err(|_| value_err("vectors must be C-contiguous float64"))?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(s[i * d..(i + 1) * d].to_vec());
        }
        return Ok((out, false));
    }
    let rows = obj.extract::<Vec<Vec<f64>>>()?;
    Ok((rows, false))
}

fn hit_to_py_dict(py: Python<'_>, hit: &StoreSearchHit) -> PyResult<PyObject> {
    let d = PyDict::new(py);
    d.set_item("id", &hit.id)?;
    d.set_item("doc_id", hit.doc_id.as_deref())?;
    d.set_item("score", hit.score)?;
    d.set_item("raw_score", hit.raw_score)?;
    d.set_item("payload", json_to_py(py, &hit.payload)?)?;
    Ok(d.into_any().unbind())
}

/// Per-row payloads (`None` entries and a missing list become `{}`), length-checked against `n`.
fn payloads_from_py(payloads: Option<&Bound<'_, PyList>>, n: usize) -> PyResult<Vec<Value>> {
    let Some(list) = payloads else {
        return Ok(vec![Value::Object(Map::new()); n]);
    };
    if list.len() != n {
        return Err(value_err(format!(
            "payloads length ({}) != vectors length ({n})",
            list.len()
        )));
    }
    list.iter()
        .map(|item| {
            if item.is_none() {
                Ok(Value::Object(Map::new()))
            } else {
                py_to_json(&item)
            }
        })
        .collect()
}

fn parse_filter_opt(filter_json: Option<&str>) -> PyResult<Option<FilterExpr>> {
    match filter_json {
        Some(s) => Ok(Some(FilterExpr::from_json(s).map_err(to_py_err)?)),
        None => Ok(None),
    }
}

#[pyclass(name = "SearchCertificate", frozen)]
#[derive(Clone)]
pub struct PySearchCertificate {
    #[pyo3(get)]
    pub k: usize,
    #[pyo3(get)]
    pub total_docs: usize,
    #[pyo3(get)]
    pub sure_winners_count: usize,
    #[pyo3(get)]
    pub boundary_rescore_count: usize,
    #[pyo3(get)]
    pub exact_reads_performed: usize,
    #[pyo3(get)]
    pub pruned_count: usize,
    #[pyo3(get)]
    pub certified_zero_read: bool,
    #[pyo3(get)]
    pub tau: i64,
    #[pyo3(get)]
    pub sigma: i64,
    /// Candidates tied with the `k`-th returned key but not returned (16d).
    #[pyo3(get)]
    pub ties_beyond_k: usize,
}

impl From<RustCert> for PySearchCertificate {
    fn from(c: RustCert) -> Self {
        Self {
            k: c.k,
            total_docs: c.total_docs,
            sure_winners_count: c.sure_winners_count,
            boundary_rescore_count: c.boundary_rescore_count,
            exact_reads_performed: c.exact_reads_performed,
            pruned_count: c.pruned_count,
            certified_zero_read: c.certified_zero_read,
            tau: c.tau,
            sigma: c.sigma,
            ties_beyond_k: c.ties_beyond_k,
        }
    }
}

#[pymethods]
impl PySearchCertificate {
    #[getter]
    fn pruning_rate(&self) -> f64 {
        if self.total_docs == 0 {
            1.0
        } else {
            self.pruned_count as f64 / self.total_docs as f64
        }
    }

    #[getter]
    fn exact_read_savings(&self) -> f64 {
        if self.total_docs == 0 {
            1.0
        } else {
            1.0 - (self.exact_reads_performed as f64 / self.total_docs as f64)
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "SearchCertificate(k={}, total={}, sure_winners={}, boundary={}, exact_reads={}, pruned={} [{:.2}%], zero_read={}, ties_beyond_k={})",
            self.k,
            self.total_docs,
            self.sure_winners_count,
            self.boundary_rescore_count,
            self.exact_reads_performed,
            self.pruned_count,
            self.pruning_rate() * 100.0,
            self.certified_zero_read,
            self.ties_beyond_k
        )
    }
}

#[pyclass(name = "VerifiedIndex")]
pub struct PyVerifiedIndex {
    inner: RustIndex,
}

#[pymethods]
impl PyVerifiedIndex {
    /// Build a verified index from a 2D float32 NumPy array `(N, dim)`.
    #[staticmethod]
    #[pyo3(signature = (embeddings, mmap_path=None))]
    fn from_numpy(
        py: Python<'_>,
        embeddings: PyReadonlyArray2<'_, f32>,
        mmap_path: Option<String>,
    ) -> PyResult<Self> {
        let shape = embeddings.shape();
        let dim = shape[1];
        if dim == 0 {
            return Err(value_err("embedding dim must be >= 1"));
        }
        let slice = embeddings.as_slice().map_err(|_| {
            value_err("embeddings must be a C-contiguous float32 array (use np.ascontiguousarray)")
        })?;

        let inner = py
            .allow_threads_checked(|| match mmap_path {
                Some(ref p) => RustIndex::from_f32_mmap(dim, slice, Path::new(p)),
                None => RustIndex::from_f32_in_memory(dim, slice),
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Persist `index.ufv` and `exact_i16.bin` to `dir_path`.
    fn save(&self, py: Python<'_>, dir_path: String) -> PyResult<()> {
        py.allow_threads_checked(|| self.inner.save(Path::new(&dir_path)))
            .map_err(to_py_err)
    }

    /// Load a persisted index from `dir_path` (`index.ufv` + `exact_i16.bin`).
    #[staticmethod]
    #[pyo3(signature = (dir_path, mmap=true))]
    fn load(py: Python<'_>, dir_path: String, mmap: bool) -> PyResult<Self> {
        let inner = py
            .allow_threads_checked(|| RustIndex::load(Path::new(&dir_path), mmap))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[getter]
    fn padded_dim(&self) -> usize {
        self.inner.padded_dim()
    }

    #[getter]
    fn quantized_ram_bytes(&self) -> usize {
        self.inner.quantized_ram_bytes()
    }

    #[getter]
    fn exact_store_bytes(&self) -> usize {
        self.inner.exact_store_bytes()
    }

    #[getter]
    fn is_mmap_backed(&self) -> bool {
        self.inner.is_mmap_backed()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Certified 100%-exact Top-k search for a single float32 query vector `(dim,)`.
    #[pyo3(signature = (query, k=10, parallel=true))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        k: usize,
        parallel: bool,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f32>>,
        PySearchCertificate,
    )> {
        let q_slice = query
            .as_slice()
            .map_err(|_| value_err("query must be a contiguous 1D float32 array"))?;
        let res = py
            .allow_threads_checked(|| self.inner.search_f32(q_slice, k, parallel))
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(|i| i as i64).collect();
        Ok((
            idx_i64.into_pyarray(py),
            res.scores.into_pyarray(py),
            PySearchCertificate::from(res.cert),
        ))
    }

    /// `search` plus wall time per pass in nanoseconds (benchmarking aid; same result).
    #[pyo3(signature = (query, k=10, parallel=true))]
    fn search_timed<'py>(
        &self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        k: usize,
        parallel: bool,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f32>>,
        PySearchCertificate,
        std::collections::BTreeMap<&'static str, u64>,
    )> {
        let q_slice = query
            .as_slice()
            .map_err(|_| value_err("query must be a contiguous 1D float32 array"))?;
        let (res, t) = py
            .allow_threads_checked(|| self.inner.search_f32_timed(q_slice, k, parallel))
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(|i| i as i64).collect();
        let timings = std::collections::BTreeMap::from([
            ("prepare_ns", t.prepare_ns),
            ("scan_ns", t.scan_ns),
            ("refine_ns", t.refine_ns),
            ("exact_ns", t.exact_ns),
            ("total_ns", t.total_ns),
        ]);
        Ok((
            idx_i64.into_pyarray(py),
            res.scores.into_pyarray(py),
            PySearchCertificate::from(res.cert),
            timings,
        ))
    }

    /// Certified 100%-exact Top-k search for a batch of float32 queries `(Q, dim)`.
    #[pyo3(signature = (queries, k=10, parallel=true))]
    fn search_batch<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f32>,
        k: usize,
        parallel: bool,
    ) -> PyResult<(
        Bound<'py, PyArray2<i64>>,
        Bound<'py, PyArray2<f32>>,
        Vec<PySearchCertificate>,
    )> {
        let shape = queries.shape();
        let n_q = shape[0];
        let dim = shape[1];
        if dim != self.inner.dim() {
            return Err(value_err(format!(
                "query dim {dim} does not match index dim {}",
                self.inner.dim()
            )));
        }
        let q_slice = queries
            .as_slice()
            .map_err(|_| value_err("queries must be a C-contiguous float32 2D array"))?;
        let eff_k = k.min(self.inner.len());

        let (all_idx, all_scores, certs) = py
            .allow_threads_checked(
                || -> Result<(Vec<i64>, Vec<f32>, Vec<PySearchCertificate>), UltrafineError> {
                    let mut all_idx = Vec::with_capacity(n_q * eff_k);
                    let mut all_scores = Vec::with_capacity(n_q * eff_k);
                    let mut certs = Vec::with_capacity(n_q);
                    // One batched pass-1 scan over the codes (identical to per-query search).
                    for res in self.inner.search_batch_f32(q_slice, eff_k, parallel)? {
                        for i in res.indices {
                            all_idx.push(i as i64);
                        }
                        all_scores.extend_from_slice(&res.scores);
                        certs.push(PySearchCertificate::from(res.cert));
                    }
                    Ok((all_idx, all_scores, certs))
                },
            )
            .map_err(to_py_err)?;

        let idx_arr = PyArray1::from_vec(py, all_idx)
            .reshape([n_q, eff_k])
            .map_err(|e| value_err(e.to_string()))?;
        let sc_arr = PyArray1::from_vec(py, all_scores)
            .reshape([n_q, eff_k])
            .map_err(|e| value_err(e.to_string()))?;
        Ok((idx_arr, sc_arr, certs))
    }

    /// Batched [`Self::search_filtered`]: `(Q, dim)` float32 queries sharing one `allowed_ids`.
    #[pyo3(signature = (queries, allowed_ids, k=10, parallel=true))]
    fn search_batch_filtered<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f32>,
        allowed_ids: PyReadonlyArray1<'py, i64>,
        k: usize,
        parallel: bool,
    ) -> PyResult<(
        Bound<'py, PyArray2<i64>>,
        Bound<'py, PyArray2<f32>>,
        Vec<PySearchCertificate>,
    )> {
        let shape = queries.shape();
        let (n_q, dim) = (shape[0], shape[1]);
        if dim != self.inner.dim() {
            return Err(value_err(format!(
                "query dim {dim} does not match index dim {}",
                self.inner.dim()
            )));
        }
        let q_slice = queries
            .as_slice()
            .map_err(|_| value_err("queries must be a C-contiguous float32 2D array"))?;
        let ids_i64 = allowed_ids
            .as_slice()
            .map_err(|_| value_err("allowed_ids must be a contiguous 1D int64 array"))?;
        let n_docs = self.inner.len();
        let mut ids_usize = Vec::with_capacity(ids_i64.len());
        for &id in ids_i64 {
            if id < 0 || (id as usize) >= n_docs {
                return Err(raise(
                    ultrafine_index_error,
                    format!("allowed_id {id} out of range [0, {n_docs})"),
                ));
            }
            ids_usize.push(id as usize);
        }
        let results = py
            .allow_threads_checked(|| {
                self.inner
                    .search_batch_filtered_f32(q_slice, &ids_usize, k, parallel)
            })
            .map_err(to_py_err)?;
        let eff_k = results.first().map_or(0, |r| r.indices.len());
        let mut all_idx = Vec::with_capacity(n_q * eff_k);
        let mut all_scores = Vec::with_capacity(n_q * eff_k);
        let mut certs = Vec::with_capacity(n_q);
        for res in results {
            all_idx.extend(res.indices.into_iter().map(|i| i as i64));
            all_scores.extend_from_slice(&res.scores);
            certs.push(PySearchCertificate::from(res.cert));
        }
        let idx_arr = PyArray1::from_vec(py, all_idx)
            .reshape([n_q, eff_k])
            .map_err(|e| value_err(e.to_string()))?;
        let sc_arr = PyArray1::from_vec(py, all_scores)
            .reshape([n_q, eff_k])
            .map_err(|e| value_err(e.to_string()))?;
        Ok((idx_arr, sc_arr, certs))
    }

    /// Certified 100%-exact Top-k search restricted to `allowed_ids` (1D int64 array).
    #[pyo3(signature = (query, allowed_ids, k=10, parallel=true))]
    fn search_filtered<'py>(
        &self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        allowed_ids: PyReadonlyArray1<'py, i64>,
        k: usize,
        parallel: bool,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f32>>,
        PySearchCertificate,
    )> {
        let q_slice = query
            .as_slice()
            .map_err(|_| value_err("query must be a contiguous 1D float32 array"))?;
        let ids_i64 = allowed_ids
            .as_slice()
            .map_err(|_| value_err("allowed_ids must be a contiguous 1D int64 array"))?;
        let n_docs = self.inner.len();
        let mut ids_usize = Vec::with_capacity(ids_i64.len());
        for &id in ids_i64 {
            if id < 0 || (id as usize) >= n_docs {
                return Err(raise(
                    ultrafine_index_error,
                    format!("allowed_id {id} out of range [0, {n_docs})"),
                ));
            }
            ids_usize.push(id as usize);
        }
        let res = py
            .allow_threads_checked(|| {
                self.inner
                    .search_filtered_f32(q_slice, &ids_usize, k, parallel)
            })
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(|i| i as i64).collect();
        Ok((
            idx_i64.into_pyarray(py),
            res.scores.into_pyarray(py),
            PySearchCertificate::from(res.cert),
        ))
    }

    /// Certified 100%-exact Top-k search restricted to a 1D boolean mask of length `len(index)`.
    #[pyo3(signature = (query, mask, k=10, parallel=true))]
    fn search_filtered_mask<'py>(
        &self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        mask: PyReadonlyArray1<'py, bool>,
        k: usize,
        parallel: bool,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f32>>,
        PySearchCertificate,
    )> {
        let q_slice = query
            .as_slice()
            .map_err(|_| value_err("query must be a contiguous 1D float32 array"))?;
        let mask_slice = mask
            .as_slice()
            .map_err(|_| value_err("mask must be a contiguous 1D bool array"))?;
        let res = py
            .allow_threads_checked(|| {
                self.inner
                    .search_filtered_mask_f32(q_slice, mask_slice, k, parallel)
            })
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(|i| i as i64).collect();
        Ok((
            idx_i64.into_pyarray(py),
            res.scores.into_pyarray(py),
            PySearchCertificate::from(res.cert),
        ))
    }

    /// Exact brute-force `INT16`-ref Top-k search (ground-truth oracle for verification/benchmarking).
    #[pyo3(signature = (query, k=10))]
    fn exact_brute_force<'py>(
        &self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        k: usize,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f32>>)> {
        let q_slice = query
            .as_slice()
            .map_err(|_| value_err("query must be a contiguous 1D float32 array"))?;
        if q_slice.len() != self.inner.dim() {
            return Err(value_err(format!(
                "query dim {} does not match index dim {}",
                q_slice.len(),
                self.inner.dim()
            )));
        }
        let pairs = py
            .allow_threads_checked(|| -> Result<Vec<(usize, i64)>, UltrafineError> {
                let mut q_i16 = vec![0i16; self.inner.dim()];
                quantize_f32_to_i16_padded(q_slice, &mut q_i16)?;
                self.inner.exact_brute_force_i16(&q_i16, k)
            })
            .map_err(to_py_err)?;
        let inv_scale_sq = 1.0f64 / ((S_REF as f64) * (S_REF as f64));
        let idxs: Vec<i64> = pairs.iter().map(|&(i, _)| i as i64).collect();
        let scs: Vec<f32> = pairs
            .iter()
            .map(|&(_, s)| (s as f64 * inv_scale_sq) as f32)
            .collect();
        Ok((idxs.into_pyarray(py), scs.into_pyarray(py)))
    }
}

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

/// `atexit` hook: close every still-open store this process opened (errors are ignored; a
/// poisoned store closes without syncing). `try_lock`: a child forked while another thread held
/// the registry must not deadlock at exit.
#[pyfunction]
fn _close_open_stores(py: Python<'_>) {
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
    py.allow_threads(|| {
        for s in stores {
            let _ = s.close();
        }
    });
}

/// A sparse vector from Python: `(indices, weights)`.
type PySparse = (Vec<u32>, Vec<f64>);

fn sparse_to_py(v: &SparseVector) -> (Vec<u32>, Vec<u16>) {
    (v.indices().to_vec(), v.weights().to_vec())
}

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
            Some(scale) => crate::sparse::quantize_weights(indices, weights, scale),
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
}

#[pymethods]
impl PyVerifiedStore {
    #[new]
    #[pyo3(signature = (
        name="default",
        dim=None,
        metric="cosine",
        persist_dir=None,
        auto_persist=false,
        use_mmap=false,
        fsync_policy="every_op",
        fsync_batch_size=64,
        fsync_batch_ms=None,
        wal_max_bytes=DEFAULT_WAL_MAX_BYTES,
        wal_max_ops=DEFAULT_WAL_MAX_OPS,
        auto_compact_tombstone_ratio=None,
        sparse_scale=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: &str,
        dim: Option<usize>,
        metric: &str,
        persist_dir: Option<String>,
        auto_persist: bool,
        use_mmap: bool,
        fsync_policy: &str,
        fsync_batch_size: usize,
        fsync_batch_ms: Option<u64>,
        wal_max_bytes: u64,
        wal_max_ops: usize,
        auto_compact_tombstone_ratio: Option<f64>,
        sparse_scale: Option<u32>,
    ) -> PyResult<Self> {
        let m = Metric::from_str_name(metric).map_err(to_py_err)?;
        let cfg = build_store_config(
            fsync_policy,
            fsync_batch_size,
            fsync_batch_ms,
            wal_max_bytes,
            wal_max_ops,
            auto_compact_tombstone_ratio,
            sparse_scale,
        )?;
        let p = persist_dir.map(PathBuf::from);
        let inner = RustStore::new_with_config(name, dim, m, p, auto_persist, use_mmap, cfg)
            .map_err(to_py_err)?;
        Ok(Self::registered(inner))
    }

    #[staticmethod]
    #[pyo3(signature = (
        dir_path,
        mmap=true,
        auto_persist=false,
        fsync_policy="every_op",
        fsync_batch_size=64,
        fsync_batch_ms=None,
        wal_max_bytes=DEFAULT_WAL_MAX_BYTES,
        wal_max_ops=DEFAULT_WAL_MAX_OPS,
        auto_compact_tombstone_ratio=None,
        sparse_scale=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn load(
        py: Python<'_>,
        dir_path: String,
        mmap: bool,
        auto_persist: bool,
        fsync_policy: &str,
        fsync_batch_size: usize,
        fsync_batch_ms: Option<u64>,
        wal_max_bytes: u64,
        wal_max_ops: usize,
        auto_compact_tombstone_ratio: Option<f64>,
        sparse_scale: Option<u32>,
    ) -> PyResult<Self> {
        let cfg = build_store_config(
            fsync_policy,
            fsync_batch_size,
            fsync_batch_ms,
            wal_max_bytes,
            wal_max_ops,
            auto_compact_tombstone_ratio,
            sparse_scale,
        )?;
        let inner = py
            .allow_threads_checked(|| {
                RustStore::load_with_config(Path::new(&dir_path), mmap, auto_persist, cfg)
            })
            .map_err(to_py_err)?;
        Ok(Self::registered(inner))
    }

    #[staticmethod]
    #[pyo3(signature = (dim=None, metric="cosine", name="memory"))]
    fn in_memory(dim: Option<usize>, metric: &str, name: &str) -> PyResult<Self> {
        let m = Metric::from_str_name(metric).map_err(to_py_err)?;
        let inner = RustStore::new(name, dim, m, None, false, false).map_err(to_py_err)?;
        Ok(Self::registered(inner))
    }

    #[staticmethod]
    #[pyo3(signature = (dir_path, mmap=true, at_seq=None))]
    fn open_readonly(
        py: Python<'_>,
        dir_path: String,
        mmap: bool,
        at_seq: Option<u64>,
    ) -> PyResult<Self> {
        let inner = py
            .allow_threads_checked(|| match at_seq {
                Some(n) => RustStore::open_readonly_at(Path::new(&dir_path), mmap, n),
                None => RustStore::open_readonly(Path::new(&dir_path), mmap),
            })
            .map_err(to_py_err)?;
        Ok(Self::registered(inner))
    }

    #[staticmethod]
    #[pyo3(signature = (
        name,
        dir_path,
        dim=None,
        metric="cosine",
        auto_persist=true,
        use_mmap=false,
        fsync_policy="every_op",
        fsync_batch_size=64,
        fsync_batch_ms=None,
        wal_max_bytes=DEFAULT_WAL_MAX_BYTES,
        wal_max_ops=DEFAULT_WAL_MAX_OPS,
        auto_compact_tombstone_ratio=None,
        sparse_scale=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn open_or_create(
        py: Python<'_>,
        name: String,
        dir_path: String,
        dim: Option<usize>,
        metric: &str,
        auto_persist: bool,
        use_mmap: bool,
        fsync_policy: &str,
        fsync_batch_size: usize,
        fsync_batch_ms: Option<u64>,
        wal_max_bytes: u64,
        wal_max_ops: usize,
        auto_compact_tombstone_ratio: Option<f64>,
        sparse_scale: Option<u32>,
    ) -> PyResult<Self> {
        let m = Metric::from_str_name(metric).map_err(to_py_err)?;
        let cfg = build_store_config(
            fsync_policy,
            fsync_batch_size,
            fsync_batch_ms,
            wal_max_bytes,
            wal_max_ops,
            auto_compact_tombstone_ratio,
            sparse_scale,
        )?;
        let inner = py
            .allow_threads_checked(|| {
                RustStore::open_or_create_with_config(
                    name,
                    Path::new(&dir_path),
                    dim,
                    m,
                    auto_persist,
                    use_mmap,
                    cfg,
                )
            })
            .map_err(to_py_err)?;
        Ok(Self::registered(inner))
    }

    #[pyo3(signature = (vectors, payloads=None, ids=None, doc_ids=None, sparse=None))]
    fn upsert(
        &self,
        py: Python<'_>,
        vectors: &Bound<'_, PyAny>,
        payloads: Option<&Bound<'_, PyList>>,
        ids: Option<Vec<Option<String>>>,
        doc_ids: Option<Vec<Option<String>>>,
        sparse: Option<Vec<Option<PySparse>>>,
    ) -> PyResult<Vec<String>> {
        let (rows, is_f32) = extract_vectors_2d(vectors)?;
        let n = rows.len();
        let sparse_list = self.sparse_rows(sparse, n, false)?;

        let json_payloads = payloads_from_py(payloads, n)?;

        let id_list = match ids {
            Some(v) => {
                if v.len() != n {
                    return Err(value_err(format!(
                        "ids length ({}) != vectors length ({n})",
                        v.len()
                    )));
                }
                v
            }
            None => vec![None; n],
        };

        let doc_id_list = match doc_ids {
            Some(v) => {
                if v.len() != n {
                    return Err(value_err(format!(
                        "doc_ids length ({}) != vectors length ({n})",
                        v.len()
                    )));
                }
                v
            }
            None => vec![None; n],
        };

        py.allow_threads_checked(|| {
            if is_f32 {
                let records = rows
                    .into_iter()
                    .zip(json_payloads)
                    .zip(id_list)
                    .zip(doc_id_list)
                    .zip(sparse_list)
                    .map(|((((vec, payload), id), doc_id), sparse)| UpsertRecord {
                        id,
                        doc_id,
                        vector: vec.into_iter().map(|x| x as f32).collect(),
                        payload,
                        sparse,
                    })
                    .collect();
                self.inner.upsert(records)
            } else {
                let records = rows
                    .into_iter()
                    .zip(json_payloads)
                    .zip(id_list)
                    .zip(doc_id_list)
                    .zip(sparse_list)
                    .map(
                        |((((vector, payload), id), doc_id), sparse)| UpsertRecordF64 {
                            id,
                            doc_id,
                            vector,
                            payload,
                            sparse,
                        },
                    )
                    .collect();
                self.inner.upsert_f64(records)
            }
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (id, vector=None, payload=None))]
    fn update(
        &self,
        py: Python<'_>,
        id: String,
        vector: Option<&Bound<'_, PyAny>>,
        payload: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let vec_f32: Option<Vec<f32>> = match vector {
            Some(obj) => Some(
                extract_vector_f32_or_f64(obj)?
                    .into_iter()
                    .map(|x| x as f32)
                    .collect(),
            ),
            None => None,
        };
        let json_payload = match payload {
            Some(obj) if !obj.is_none() => Some(py_to_json(obj)?),
            _ => None,
        };
        py.allow_threads_checked(|| self.inner.update(&id, vec_f32.as_deref(), json_payload))
            .map_err(to_py_err)
    }

    fn delete(&self, py: Python<'_>, ids: Vec<String>) -> PyResult<usize> {
        py.allow_threads_checked(|| self.inner.delete(&ids))
            .map_err(to_py_err)
    }

    fn purge_expired(&self, py: Python<'_>) -> PyResult<usize> {
        py.allow_threads_checked(|| self.inner.purge_expired())
            .map_err(to_py_err)
    }

    /// Freeze the TTL clock at `now_ms` (Unix ms), or restore the system clock with `None`.
    #[pyo3(signature = (now_ms=None))]
    fn set_clock(&self, now_ms: Option<u64>) {
        let clock: std::sync::Arc<dyn crate::ttl::Clock> = match now_ms {
            Some(ms) => std::sync::Arc::new(crate::ttl::ManualClock::new(ms)),
            None => std::sync::Arc::new(crate::ttl::SystemClock),
        };
        self.inner.set_clock(clock);
    }

    fn now_ms(&self) -> u64 {
        self.inner.now_ms()
    }

    fn delete_by_doc_id(&self, py: Python<'_>, doc_id: String) -> PyResult<usize> {
        py.allow_threads_checked(|| self.inner.delete_by_doc_id(&doc_id))
            .map_err(to_py_err)
    }

    fn delete_by_filter(&self, py: Python<'_>, filter_json: String) -> PyResult<usize> {
        let filter = FilterExpr::from_json(&filter_json).map_err(to_py_err)?;
        py.allow_threads_checked(|| self.inner.delete_by_filter(&filter))
            .map_err(to_py_err)
    }

    fn get(&self, py: Python<'_>, id: String) -> PyResult<Option<PyObject>> {
        let rec = py
            .allow_threads_checked(|| self.inner.try_get(&id))
            .map_err(to_py_err)?;
        match rec {
            Some(r) => {
                let d = PyDict::new(py);
                d.set_item("id", &r.id)?;
                d.set_item("doc_id", r.doc_id.as_deref())?;
                d.set_item("payload", json_to_py(py, &r.payload)?)?;
                Ok(Some(d.into_any().unbind()))
            }
            None => Ok(None),
        }
    }

    fn get_many(&self, py: Python<'_>, ids: Vec<String>) -> PyResult<Vec<PyObject>> {
        let recs = py
            .allow_threads_checked(|| self.inner.try_get_many(&ids))
            .map_err(to_py_err)?;
        let mut out = Vec::with_capacity(recs.len());
        for r in recs {
            let d = PyDict::new(py);
            d.set_item("id", &r.id)?;
            d.set_item("doc_id", r.doc_id.as_deref())?;
            d.set_item("payload", json_to_py(py, &r.payload)?)?;
            out.push(d.into_any().unbind());
        }
        Ok(out)
    }

    #[pyo3(signature = (filter_json=None, limit=None))]
    fn list(
        &self,
        py: Python<'_>,
        filter_json: Option<String>,
        limit: Option<usize>,
    ) -> PyResult<Vec<PyObject>> {
        let filter = parse_filter_opt(filter_json.as_deref())?;
        let recs = py
            .allow_threads_checked(|| self.inner.try_list(filter.as_ref(), limit))
            .map_err(to_py_err)?;
        let mut out = Vec::with_capacity(recs.len());
        for r in recs {
            let d = PyDict::new(py);
            d.set_item("id", &r.id)?;
            d.set_item("doc_id", r.doc_id.as_deref())?;
            d.set_item("payload", json_to_py(py, &r.payload)?)?;
            out.push(d.into_any().unbind());
        }
        Ok(out)
    }

    #[pyo3(signature = (filter_json=None, limit=1000, cursor=None, with_vectors=false))]
    fn list_page(
        &self,
        py: Python<'_>,
        filter_json: Option<String>,
        limit: usize,
        cursor: Option<(u64, u64)>,
        with_vectors: bool,
    ) -> PyResult<PyObject> {
        let filter = parse_filter_opt(filter_json.as_deref())?;
        let cursor = cursor.map(|(epoch, slot)| ListCursor { epoch, slot });
        let page = py
            .allow_threads_checked(|| {
                self.inner
                    .list_page(filter.as_ref(), limit, cursor, with_vectors)
            })
            .map_err(to_py_err)?;
        let d = PyDict::new(py);
        let records = PyList::empty(py);
        for r in &page.records {
            let rd = PyDict::new(py);
            rd.set_item("id", &r.id)?;
            rd.set_item("doc_id", r.doc_id.as_deref())?;
            rd.set_item("payload", json_to_py(py, &r.payload)?)?;
            records.append(rd)?;
        }
        d.set_item("records", records)?;
        match page.vectors {
            Some(vs) => {
                let n = vs.len();
                let dim = self.inner.dim().unwrap_or(0);
                let mut codes = Vec::with_capacity(n * dim);
                let mut norms = Vec::with_capacity(n);
                for v in vs {
                    codes.extend_from_slice(&v.codes);
                    norms.push(v.norm_q20);
                }
                let codes = PyArray1::from_vec(py, codes)
                    .reshape([n, dim])
                    .map_err(|e| value_err(e.to_string()))?;
                d.set_item("codes", codes)?;
                d.set_item("norms_q20", norms.into_pyarray(py))?;
            }
            None => {
                d.set_item("codes", py.None())?;
                d.set_item("norms_q20", py.None())?;
            }
        }
        d.set_item(
            "sparse",
            page.sparse.map(|rows| {
                rows.iter()
                    .map(|r| r.as_ref().map(sparse_to_py))
                    .collect::<Vec<_>>()
            }),
        )?;
        d.set_item("next", page.next.map(|c| (c.epoch, c.slot)))?;
        Ok(d.into_any().unbind())
    }

    #[pyo3(signature = (codes, norms_q20, ids, payloads=None, doc_ids=None, sparse=None))]
    #[allow(clippy::too_many_arguments)]
    fn upsert_exact(
        &self,
        py: Python<'_>,
        codes: PyReadonlyArray2<'_, i16>,
        norms_q20: PyReadonlyArray1<'_, u64>,
        ids: Vec<String>,
        payloads: Option<&Bound<'_, PyList>>,
        doc_ids: Option<Vec<Option<String>>>,
        sparse: Option<Vec<Option<PySparse>>>,
    ) -> PyResult<Vec<String>> {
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
        let doc_ids = match doc_ids {
            Some(v) if v.len() != n => {
                return Err(value_err(format!(
                    "doc_ids length ({}) != codes rows ({n})",
                    v.len()
                )));
            }
            Some(v) => v,
            None => vec![None; n],
        };
        let sparse = self.sparse_rows(sparse, n, true)?;
        let records: Vec<ExactRecord> = codes
            .outer_iter()
            .zip(norms)
            .zip(ids)
            .zip(payloads)
            .zip(doc_ids)
            .zip(sparse)
            .map(
                |(((((row, &norm_q20), id), payload), doc_id), sparse)| ExactRecord {
                    id,
                    doc_id,
                    vector: ExactVector {
                        codes: row.to_vec(),
                        norm_q20,
                    },
                    payload,
                    sparse,
                },
            )
            .collect();
        py.allow_threads_checked(|| self.inner.upsert_exact(records))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (query, k=10, filter_json=None, allowed_ids=None, allowed_doc_ids=None, score_threshold=None, threshold_on_raw=false, dedup_by_doc_id=false, parallel=true, with_ties=false, max_results=None))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        k: usize,
        filter_json: Option<String>,
        allowed_ids: Option<Vec<String>>,
        allowed_doc_ids: Option<Vec<String>>,
        score_threshold: Option<f64>,
        threshold_on_raw: bool,
        dedup_by_doc_id: bool,
        parallel: bool,
        with_ties: bool,
        max_results: Option<usize>,
    ) -> PyResult<(Vec<PyObject>, PySearchCertificate)> {
        let q = extract_vector_f32_or_f64(query)?;
        let filter = parse_filter_opt(filter_json.as_deref())?;
        let opts = SearchOptions {
            k,
            filter,
            allowed_ids,
            allowed_doc_ids,
            score_threshold,
            threshold_on_raw,
            dedup_by_doc_id,
            parallel,
            with_ties,
            max_results,
        };
        let res = py
            .allow_threads_checked(|| self.inner.search_f64(&q, &opts))
            .map_err(to_py_err)?;
        let mut py_hits = Vec::with_capacity(res.hits.len());
        for hit in &res.hits {
            py_hits.push(hit_to_py_dict(py, hit)?);
        }
        Ok((py_hits, PySearchCertificate::from(res.cert)))
    }

    #[pyo3(signature = (queries, k=10, filter_json=None, score_threshold=None, parallel=true, with_ties=false, max_results=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_batch(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyAny>,
        k: usize,
        filter_json: Option<String>,
        score_threshold: Option<f64>,
        parallel: bool,
        with_ties: bool,
        max_results: Option<usize>,
    ) -> PyResult<Vec<(Vec<PyObject>, PySearchCertificate)>> {
        let (rows, _) = extract_vectors_2d(queries)?;
        let rows_f32: Vec<Vec<f32>> = rows
            .into_iter()
            .map(|r| r.into_iter().map(|x| x as f32).collect())
            .collect();
        let filter = parse_filter_opt(filter_json.as_deref())?;
        let opts = SearchOptions {
            k,
            filter,
            score_threshold,
            parallel,
            with_ties,
            max_results,
            ..Default::default()
        };
        let results = py
            .allow_threads_checked(|| self.inner.search_batch(&rows_f32, &opts))
            .map_err(to_py_err)?;
        let mut out = Vec::with_capacity(results.len());
        for res in results {
            let mut py_hits = Vec::with_capacity(res.hits.len());
            for hit in &res.hits {
                py_hits.push(hit_to_py_dict(py, hit)?);
            }
            out.push((py_hits, PySearchCertificate::from(res.cert)));
        }
        Ok(out)
    }

    #[pyo3(signature = (query, k=10, fetch_k=20, lambda_mult=0.5, filter_json=None, allowed_ids=None, allowed_doc_ids=None, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn search_mmr(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        filter_json: Option<String>,
        allowed_ids: Option<Vec<String>>,
        allowed_doc_ids: Option<Vec<String>>,
        parallel: bool,
    ) -> PyResult<(Vec<PyObject>, PySearchCertificate)> {
        let q: Vec<f32> = extract_vector_f32_or_f64(query)?
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let filter = parse_filter_opt(filter_json.as_deref())?;
        let opts = SearchOptions {
            k,
            filter,
            allowed_ids,
            allowed_doc_ids,
            parallel,
            ..Default::default()
        };
        let res = py
            .allow_threads_checked(|| self.inner.search_mmr(&q, fetch_k, lambda_mult, &opts))
            .map_err(to_py_err)?;
        let mut py_hits = Vec::with_capacity(res.hits.len());
        for hit in &res.hits {
            py_hits.push(hit_to_py_dict(py, hit)?);
        }
        Ok((py_hits, PySearchCertificate::from(res.cert)))
    }

    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads_checked(|| self.inner.clear())
            .map_err(to_py_err)
    }

    fn compact(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads_checked(|| self.inner.compact())
            .map_err(to_py_err)
    }

    fn save(&self, py: Python<'_>, dir_path: String) -> PyResult<()> {
        py.allow_threads_checked(|| self.inner.save(Path::new(&dir_path)))
            .map_err(to_py_err)
    }

    fn snapshot(&self, py: Python<'_>, dir_path: String) -> PyResult<()> {
        py.allow_threads_checked(|| self.inner.snapshot(Path::new(&dir_path)))
            .map_err(to_py_err)
    }

    fn backup(&self, py: Python<'_>, dest: String) -> PyResult<u64> {
        py.allow_threads_checked(|| self.inner.backup(Path::new(&dest)))
            .map_err(to_py_err)
    }

    fn patch_payload(
        &self,
        py: Python<'_>,
        id: String,
        patch: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let json_patch = py_to_json(patch)?;
        py.allow_threads_checked(|| self.inner.patch_payload(&id, json_patch))
            .map_err(to_py_err)
    }

    fn create_payload_index(&self, py: Python<'_>, field: String, kind: &str) -> PyResult<()> {
        let idx_type = FieldIndexType::from_str_name(kind).map_err(to_py_err)?;
        py.allow_threads_checked(|| self.inner.create_payload_index(&field, idx_type))
            .map_err(to_py_err)
    }

    fn drop_payload_index(&self, py: Python<'_>, field: String) -> PyResult<bool> {
        py.allow_threads_checked(|| self.inner.drop_payload_index(&field))
            .map_err(to_py_err)
    }

    fn list_payload_indexes(&self, py: Python<'_>) -> PyResult<PyObject> {
        let schema = py.allow_threads_infallible(|| self.inner.list_payload_indexes())?;
        let d = PyDict::new(py);
        for (field, kind) in schema {
            d.set_item(field, kind.as_str())?;
        }
        Ok(d.into_any().unbind())
    }

    #[pyo3(signature = (filter_json=None))]
    fn count(&self, py: Python<'_>, filter_json: Option<String>) -> PyResult<usize> {
        let filter = parse_filter_opt(filter_json.as_deref())?;
        py.allow_threads_checked(|| self.inner.count(filter.as_ref()))
            .map_err(to_py_err)
    }

    /// The collection's float → integer sparse weight scale (`None`: integer weights only).
    #[getter]
    fn sparse_scale(&self) -> Option<u32> {
        self.inner.sparse_scale()
    }

    /// Exact sparse top-k: `(hits, stats)`, hits ordered by (score desc, id asc).
    #[pyo3(signature = (indices, weights, k=10, filter_json=None, allowed_ids=None, allowed_doc_ids=None, with_ties=false, max_results=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_sparse(
        &self,
        py: Python<'_>,
        indices: Vec<u32>,
        weights: Vec<f64>,
        k: usize,
        filter_json: Option<String>,
        allowed_ids: Option<Vec<String>>,
        allowed_doc_ids: Option<Vec<String>>,
        with_ties: bool,
        max_results: Option<usize>,
    ) -> PyResult<(Vec<PyObject>, PyObject)> {
        let q = self.sparse_vector(indices, &weights, false)?;
        let opts = SearchOptions {
            k,
            filter: parse_filter_opt(filter_json.as_deref())?,
            allowed_ids,
            allowed_doc_ids,
            with_ties,
            max_results,
            ..SearchOptions::default()
        };
        let res = py
            .allow_threads_checked(|| self.inner.search_sparse(&q, &opts))
            .map_err(to_py_err)?;
        let mut hits = Vec::with_capacity(res.hits.len());
        for h in &res.hits {
            let d = PyDict::new(py);
            d.set_item("id", &h.id)?;
            d.set_item("doc_id", h.doc_id.as_deref())?;
            d.set_item("score", h.score)?;
            d.set_item("payload", json_to_py(py, &h.payload)?)?;
            hits.push(d.into_any().unbind());
        }
        let st = PyDict::new(py);
        st.set_item("windows_touched", res.stats.windows_touched)?;
        st.set_item("windows_scored", res.stats.windows_scored)?;
        st.set_item("postings_scored", res.stats.postings_scored)?;
        st.set_item("ties_beyond_k", res.stats.ties_beyond_k)?;
        Ok((hits, st.into_any().unbind()))
    }

    /// The stored (integer) sparse part of a visible record, or `None`.
    fn get_sparse(&self, id: &str) -> Option<(Vec<u32>, Vec<u16>)> {
        self.inner.get_sparse(id).as_ref().map(sparse_to_py)
    }

    #[pyo3(signature = (now_ms=None))]
    fn state_hash<'py>(
        &self,
        py: Python<'py>,
        now_ms: Option<u64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let h = py
            .allow_threads_checked(|| self.inner.state_hash(now_ms))
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &h))
    }

    fn stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let st = py.allow_threads_infallible(|| self.inner.stats())?;
        let d = PyDict::new(py);
        d.set_item("name", &st.name)?;
        d.set_item("count", st.count)?;
        d.set_item("total_slots", st.total_slots)?;
        d.set_item("tombstones", st.tombstones)?;
        d.set_item("tombstone_ratio", st.tombstone_ratio)?;
        d.set_item("dim", st.dim)?;
        d.set_item("metric", st.metric.as_str())?;
        d.set_item("gen_id", st.gen_id)?;
        d.set_item("last_seq", st.last_seq)?;
        d.set_item("wal_bytes", st.wal_bytes)?;
        d.set_item("wal_ops", st.wal_ops)?;
        d.set_item("is_mmap", st.is_mmap)?;
        d.set_item("is_payload_disk_backed", st.is_payload_disk_backed)?;
        d.set_item("quantized_ram_bytes", st.quantized_ram_bytes)?;
        d.set_item("exact_store_bytes", st.exact_store_bytes)?;
        d.set_item("payload_disk_bytes", st.payload_disk_bytes)?;
        let idx_dict = PyDict::new(py);
        for (field, kind) in &st.indexed_fields {
            idx_dict.set_item(field, kind.as_str())?;
        }
        d.set_item("indexed_fields", idx_dict)?;
        d.set_item("total_queries", st.total_queries)?;
        d.set_item("total_candidates_scanned", st.total_candidates_scanned)?;
        d.set_item("total_exact_reads", st.total_exact_reads)?;
        d.set_item("total_pruned", st.total_pruned)?;
        d.set_item("overall_pruning_ratio", st.overall_pruning_ratio)?;
        d.set_item("ttl_records", st.ttl_records)?;
        d.set_item("expired_unpurged", st.expired_unpurged)?;
        Ok(d.into_any().unbind())
    }

    fn verify(&self, py: Python<'_>) -> PyResult<PyObject> {
        let rep = py
            .allow_threads_checked(|| self.inner.verify())
            .map_err(to_py_err)?;
        verify_report_to_py(py, &rep)
    }

    #[pyo3(signature = (cursor=None, max_bytes=64 * 1024 * 1024))]
    fn scrub(
        &self,
        py: Python<'_>,
        cursor: Option<(u64, usize, usize)>,
        max_bytes: u64,
    ) -> PyResult<PyObject> {
        let cursor = cursor.map(|(gen_id, file, block)| ScrubCursor {
            gen_id,
            file,
            block,
        });
        let p = py
            .allow_threads_checked(|| self.inner.scrub(cursor, max_bytes))
            .map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("gen_id", p.gen_id)?;
        d.set_item("has_checksums", p.has_checksums)?;
        d.set_item("restarted", p.restarted)?;
        d.set_item("blocks_checked", p.blocks_checked)?;
        d.set_item("bytes_checked", p.bytes_checked)?;
        let issues = PyList::empty(py);
        for i in &p.issues {
            let id = PyDict::new(py);
            id.set_item("file", &i.file)?;
            id.set_item("block", i.block)?;
            id.set_item("detail", &i.detail)?;
            issues.append(id)?;
        }
        d.set_item("issues", issues)?;
        d.set_item("next", p.next.map(|c| (c.gen_id, c.file, c.block)))?;
        Ok(d.into_any().unbind())
    }

    #[staticmethod]
    fn verify_dir(py: Python<'_>, dir_path: String) -> PyResult<PyObject> {
        let rep = py
            .allow_threads_checked(|| RustStore::verify_dir(&dir_path))
            .map_err(to_py_err)?;
        verify_report_to_py(py, &rep)
    }

    fn checkpoint(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads_checked(|| self.inner.checkpoint())
            .map_err(to_py_err)
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads_checked(|| self.inner.flush())
            .map_err(to_py_err)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads_checked(|| self.inner.close())
            .map_err(to_py_err)
    }

    #[getter]
    fn closed(&self) -> bool {
        self.inner.is_closed()
    }

    #[getter]
    fn read_only(&self) -> bool {
        self.inner.is_read_only()
    }

    #[getter]
    fn metadata(&self) -> std::collections::BTreeMap<String, String> {
        self.inner.metadata()
    }

    fn set_metadata(
        &self,
        py: Python<'_>,
        mapping: std::collections::BTreeMap<String, String>,
    ) -> PyResult<()> {
        py.allow_threads_checked(|| self.inner.set_metadata(mapping))
            .map_err(to_py_err)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.close(py)?;
        Ok(false)
    }

    fn info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let info = py.allow_threads_infallible(|| self.inner.info())?;
        let d = PyDict::new(py);
        d.set_item("name", &info.name)?;
        d.set_item("count", info.count)?;
        d.set_item("dim", info.dim)?;
        d.set_item("metric", info.metric.as_str())?;
        d.set_item("tombstones", info.tombstones)?;
        d.set_item("is_mmap", info.is_mmap)?;
        Ok(d.into_any().unbind())
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// `VerifiedStore('name', path='/dir', count=N, dim=D, metric='cosine', mmap=False)`,
    /// with `read_only=True` / `closed=True` appended only when set. Strings use Python
    /// `repr()` quoting.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let (info, path, read_only, closed) = py.allow_threads_infallible(|| {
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

    #[getter]
    fn dim(&self) -> Option<usize> {
        self.inner.dim()
    }

    #[getter]
    fn metric(&self) -> &'static str {
        self.inner.metric().as_str()
    }

    #[getter]
    fn is_mmap_backed(&self) -> bool {
        self.inner.info().is_mmap
    }

    #[getter]
    fn gen_id(&self) -> u64 {
        self.inner.gen_id()
    }

    #[getter]
    fn last_seq(&self) -> u64 {
        self.inner.last_seq()
    }

    #[getter]
    fn is_payload_disk_backed(&self) -> bool {
        self.inner.is_payload_disk_backed()
    }
}

/// Enable (default) or disable every fsync / fdatasync barrier, process-wide.
#[pyfunction]
fn set_fsync_enabled(enabled: bool) {
    crate::durable::set_fsync_enabled(enabled);
}

/// Exact weighted Reciprocal Rank Fusion of ranked id lists (best first).
#[pyfunction]
#[pyo3(signature = (lists, k=60, weights=None, limit=None))]
fn rrf_fuse(
    py: Python<'_>,
    lists: Vec<Vec<String>>,
    k: u32,
    weights: Option<Vec<u32>>,
    limit: Option<usize>,
) -> PyResult<Vec<PyObject>> {
    let weights = match weights {
        Some(w) if w.len() != lists.len() => {
            return Err(value_err(format!(
                "weights length ({}) != number of lists ({})",
                w.len(),
                lists.len()
            )));
        }
        Some(w) => w,
        None => vec![1; lists.len()],
    };
    let lists: Vec<crate::rrf::RankedList> = lists
        .into_iter()
        .zip(weights)
        .map(|(ids, weight)| crate::rrf::RankedList { ids, weight })
        .collect();
    let hits = crate::rrf::rrf_fuse(&lists, k, limit.unwrap_or(usize::MAX)).map_err(to_py_err)?;
    hits.iter()
        .map(|h| {
            let d = PyDict::new(py);
            d.set_item("id", &h.id)?;
            d.set_item("num", h.num)?;
            d.set_item("den", h.den)?;
            d.set_item("score", h.score())?;
            d.set_item("ranks", &h.ranks)?;
            Ok(d.into_any().unbind())
        })
        .collect()
}

/// Whether durability barriers are currently issued.
#[pyfunction]
fn fsync_enabled() -> bool {
    crate::durable::fsync_enabled()
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("UltrafineError", py.get_type::<exc::UltrafineError>())?;
    m.add("UltrafineValueError", ultrafine_value_error(py)?)?;
    m.add("UltrafineIndexError", ultrafine_index_error(py)?)?;
    m.add("StoreLockedError", store_locked_error(py)?)?;
    m.add("StoreClosedError", store_closed_error(py)?)?;
    m.add("StorePoisonedError", store_poisoned_error(py)?)?;
    let close_hook = wrap_pyfunction!(_close_open_stores, m)?;
    m.add_function(close_hook.clone())?;
    py.import("atexit")?
        .call_method1("register", (close_hook,))?;
    m.add("ReadOnlyStoreError", read_only_store_error(py)?)?;
    m.add("CorruptIndexError", corrupt_index_error(py)?)?;
    m.add_class::<PyVerifiedIndex>()?;
    m.add_class::<PyVerifiedStore>()?;
    m.add_class::<PySearchCertificate>()?;
    m.add("BLOCK_SIZE", BLOCK_SIZE)?;
    m.add("S_REF", S_REF)?;
    m.add_function(wrap_pyfunction!(set_fsync_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(fsync_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(rrf_fuse, m)?)?;
    Ok(())
}
