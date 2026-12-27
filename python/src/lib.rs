//! PyO3 + NumPy Python bindings for `ultrafine-vec`.

// `stub_doc!("Class.member")`: the docstring of that member in `_native.pyi` (see `build.rs`).
include!(concat!(env!("OUT_DIR"), "/stub_doc.rs"));

mod certificate;
mod convert;
mod errors;
mod ids;
mod index;
mod reads;
mod results;
mod store;
mod to_py;

use crate::certificate::{_restore_certificate, PySearchCertificate};
use crate::convert::arg;
use crate::errors::{
    corrupt_index_error, exc, read_only_store_error, store_closed_error, store_locked_error,
    store_poisoned_error, to_py_err, ultrafine_index_error, ultrafine_value_error,
    unsupported_format_error, value_err,
};
use crate::ids::{PyId, record_id_from_name, record_ids};
use crate::index::PyVerifiedIndex;
use crate::reads::PyStoreView;
use crate::store::{_close_open_stores, PyVerifiedStore};

use pyo3::prelude::*;
use pyo3::types::PyDict;

use ultrafine_vec::{BLOCK_SIZE, S_REF};

#[doc = stub_doc!("set_fsync_enabled")]
#[pyfunction]
#[pyo3(signature = (enabled, /))]
fn set_fsync_enabled(enabled: bool) {
    ultrafine_vec::set_fsync_enabled(enabled);
}

#[doc = stub_doc!("rrf_fuse")]
#[pyfunction]
#[pyo3(signature = (lists, /, *, k=60, weights=None, limit=None))]
fn rrf_fuse(
    py: Python<'_>,
    lists: Vec<Vec<PyId>>,
    #[pyo3(from_py_with = arg)] k: u32,
    #[pyo3(from_py_with = arg)] weights: Option<Vec<u32>>,
    #[pyo3(from_py_with = arg)] limit: Option<usize>,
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
    let lists: Vec<ultrafine_vec::RankedList> = lists
        .into_iter()
        .zip(weights)
        .map(|(ids, weight)| ultrafine_vec::RankedList {
            ids: record_ids(ids),
            weight,
        })
        .collect();
    let hits =
        ultrafine_vec::rrf_fuse(&lists, k, limit.unwrap_or(usize::MAX)).map_err(to_py_err)?;
    hits.iter()
        .map(|h| {
            let d = PyDict::new(py);
            d.set_item("id", PyId(h.id))?;
            d.set_item("num", h.num)?;
            d.set_item("den", h.den)?;
            d.set_item("score", h.score())?;
            d.set_item("ranks", &h.ranks)?;
            Ok(d.into_any().unbind())
        })
        .collect()
}

#[doc = stub_doc!("fsync_enabled")]
#[pyfunction]
fn fsync_enabled() -> bool {
    ultrafine_vec::fsync_enabled()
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
    m.add("UnsupportedFormatError", unsupported_format_error(py)?)?;
    m.add_class::<PyVerifiedIndex>()?;
    m.add_class::<PyVerifiedStore>()?;
    m.add_class::<PyStoreView>()?;
    m.add_class::<PySearchCertificate>()?;
    m.add("SearchResult", results::search_result_type(py)?)?;
    m.add("SparseSearchResult", results::sparse_result_type(py)?)?;
    m.add("HybridSearchResult", results::hybrid_result_type(py)?)?;
    m.add("BLOCK_SIZE", BLOCK_SIZE)?;
    m.add("S_REF", S_REF)?;
    m.add_function(wrap_pyfunction!(set_fsync_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(fsync_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(rrf_fuse, m)?)?;
    m.add_function(wrap_pyfunction!(record_id_from_name, m)?)?;
    m.add_function(wrap_pyfunction!(_restore_certificate, m)?)?;
    Ok(())
}
