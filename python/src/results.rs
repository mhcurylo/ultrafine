//! NamedTuple result types of the `VerifiedStore` searches. Built with `collections.namedtuple`,
//! so they unpack, index and compare as plain tuples.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyType};

macro_rules! named_tuple {
    ($cell:ident, $getter:ident, $name:literal, [$($field:literal),+], $doc:literal) => {
        static $cell: PyOnceLock<Py<PyType>> = PyOnceLock::new();

        pub(crate) fn $getter(py: Python<'_>) -> PyResult<&Bound<'_, PyType>> {
            Ok($cell
                .get_or_try_init(py, || -> PyResult<Py<PyType>> {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("module", "ultrafine_vec")?;
                    let ty = py
                        .import("collections")?
                        .getattr("namedtuple")?
                        .call(($name, [$($field),+]), Some(&kwargs))?;
                    ty.setattr("__doc__", $doc)?;
                    Ok(ty.cast_into::<PyType>()?.unbind())
                })?
                .bind(py))
        }
    };
}

named_tuple!(
    SEARCH_RESULT_TY,
    search_result_type,
    "SearchResult",
    ["hits", "certificate"],
    "Hits and certificate of `search`, `search_mmr` and each row of `search_batch`."
);
named_tuple!(
    SPARSE_RESULT_TY,
    sparse_result_type,
    "SparseSearchResult",
    ["hits", "stats"],
    "Hits and posting statistics of `search_sparse`."
);
named_tuple!(
    HYBRID_RESULT_TY,
    hybrid_result_type,
    "HybridSearchResult",
    ["hits", "certificate"],
    "Hits and certificate of `search_hybrid`; `certificate.postings_scored` is set."
);
