//! PyO3 + NumPy Python bindings for `ultrafine-vec`.

mod certificate;
mod convert;
mod errors;
mod index;
mod store;

use certificate::*;
use convert::*;
use errors::*;
use index::*;
use store::*;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType};
use serde_json::{Map, Number, Value};

use ultrafine_vec::engine::{
    BLOCK_SIZE, S_REF, SearchCertificate as RustCert, VerifiedIndex as RustIndex,
    quantize_f32_to_i16_padded,
};
use ultrafine_vec::error::UltrafineError;
use ultrafine_vec::filter::FilterExpr;
use ultrafine_vec::meta_index::FieldIndexType;
use ultrafine_vec::sparse::SparseVector;
use ultrafine_vec::store::{
    CheckStatus, ExactRecord, ExactVector, ListCursor, Metric, ScrubCursor, SearchOptions,
    StoreSearchHit, UpsertRecord, UpsertRecordF64, VerifiedStore as RustStore, VerifyReport,
};
use ultrafine_vec::threads::{ThreadBudget, threads_from};
use ultrafine_vec::wal::{DEFAULT_WAL_MAX_BYTES, DEFAULT_WAL_MAX_OPS, FsyncPolicy, StoreConfig};

/// Enable (default) or disable every fsync / fdatasync barrier, process-wide.
#[pyfunction]
fn set_fsync_enabled(enabled: bool) {
    ultrafine_vec::durable::set_fsync_enabled(enabled);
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
) -> PyResult<Vec<Py<PyAny>>> {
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
    let lists: Vec<ultrafine_vec::rrf::RankedList> = lists
        .into_iter()
        .zip(weights)
        .map(|(ids, weight)| ultrafine_vec::rrf::RankedList { ids, weight })
        .collect();
    let hits =
        ultrafine_vec::rrf::rrf_fuse(&lists, k, limit.unwrap_or(usize::MAX)).map_err(to_py_err)?;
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
    ultrafine_vec::durable::fsync_enabled()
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
