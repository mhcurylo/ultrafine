//! `StoreView` Python class, and the read methods it shares with `VerifiedStore`.

use std::sync::{Arc, Mutex, PoisonError};

use crate::convert::{
    Vectors2D, arg, extract_vector_f32_or_f64, extract_vectors_2d, parse_filter, tie_policy,
};
use crate::errors::{DetachChecked, to_py_err, value_err};
use crate::ids::{PyId, record_ids};
use crate::store::{PySparse, PyVerifiedStore, sparse_vector};
use crate::to_py::{
    hybrid_result_to_py, list_page_to_py, record_to_py, records_to_py, search_result_to_py,
    sparse_result_to_py, sparse_to_py,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};
use ultrafine_vec::{
    HybridSearchOptions, ListCursor, MmrSearchOptions, SearchOptions, SparseSearchOptions,
    StoreSearchResult, StoreView, UltrafineError, threads_from,
};

/// The read methods of `$ty`, whose `reads()` gives the Rust store or view to call.
macro_rules! read_methods {
    ($ty:ty, $class:tt) => {
        #[pymethods]
        impl $ty {
            #[doc = stub_doc!($class, "get")]
            #[pyo3(signature = (id, /))]
            fn get(&self, py: Python<'_>, id: PyId) -> PyResult<Option<Py<PyAny>>> {
                let source = self.reads()?;
                let rec = py
                    .detach_checked(|| source.get(id.0))
                    .map_err(to_py_err)?;
                rec.map(|r| record_to_py(py, &r)).transpose()
            }

            #[doc = stub_doc!($class, "get_many")]
            #[pyo3(signature = (ids, /))]
            fn get_many(&self, py: Python<'_>, ids: Vec<PyId>) -> PyResult<Vec<Py<PyAny>>> {
                let source = self.reads()?;
                let ids = record_ids(ids);
                let recs = py
                    .detach_checked(|| source.get_many(&ids))
                    .map_err(to_py_err)?;
                records_to_py(py, &recs)
            }

            #[doc = stub_doc!($class, "list")]
            #[pyo3(signature = (*, filter=None, limit=None))]
            fn list(
                &self,
                py: Python<'_>,
                filter: Option<Bound<'_, PyAny>>,
                #[pyo3(from_py_with = arg)] limit: Option<usize>,
            ) -> PyResult<Vec<Py<PyAny>>> {
                let source = self.reads()?;
                let filter = parse_filter(filter.as_ref())?;
                let recs = py
                    .detach_checked(|| source.list(filter.as_ref(), limit))
                    .map_err(to_py_err)?;
                records_to_py(py, &recs)
            }

            #[doc = stub_doc!($class, "list_page")]
            #[pyo3(signature = (*, filter=None, limit=1000, cursor=None, with_vectors=false))]
            fn list_page(
                &self,
                py: Python<'_>,
                filter: Option<Bound<'_, PyAny>>,
                #[pyo3(from_py_with = arg)] limit: usize,
                #[pyo3(from_py_with = arg)] cursor: Option<(u64, u64)>,
                with_vectors: bool,
            ) -> PyResult<Py<PyAny>> {
                let source = self.reads()?;
                let filter = parse_filter(filter.as_ref())?;
                let cursor = cursor.map(ListCursor::from);
                let page = py
                    .detach_checked(|| {
                        source
                            .list_page(filter.as_ref(), limit, cursor, with_vectors)
                    })
                    .map_err(to_py_err)?;
                list_page_to_py(py, page, source.dim().unwrap_or(0))
            }

            #[doc = stub_doc!($class, "search")]
            #[pyo3(signature = (query, /, *, k=10, filter=None, allowed_ids=None, allowed_doc_ids=None, score_threshold=None, threshold_on_raw=false, dedup_by_doc_id=false, threads=None, with_ties=false, max_results=None, with_payload=true))]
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
                with_payload: bool,
            ) -> PyResult<Py<PyAny>> {
                let source = self.reads()?;
                let q = extract_vector_f32_or_f64(query)?;
                let filter = parse_filter(filter.as_ref())?;
                let mut opts = SearchOptions::default()
                    .with_k(k)
                    .with_filter(filter)
                    .with_score_threshold(score_threshold)
                    .with_threshold_on_raw(threshold_on_raw)
                    .with_dedup_by_doc_id(dedup_by_doc_id)
                    .with_threads(threads_from(threads).map_err(to_py_err)?)
                    .with_ties(tie_policy(with_ties, max_results)?)
                    .with_payload(with_payload);
                opts.allowed_ids = allowed_ids.map(record_ids);
                opts.allowed_doc_ids = allowed_doc_ids;
                let res = py
                    .detach_checked(|| self.run_search(&source, q, opts))
                    .map_err(to_py_err)?;
                search_result_to_py(py, res)
            }

            #[doc = stub_doc!($class, "search_batch")]
            #[pyo3(signature = (queries, /, *, k=10, filter=None, filters=None, allowed_ids=None, allowed_doc_ids=None, score_threshold=None, threshold_on_raw=false, dedup_by_doc_id=false, threads=None, with_ties=false, max_results=None, with_payload=true))]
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
                with_payload: bool,
            ) -> PyResult<Vec<Py<PyAny>>> {
                let source = self.reads()?;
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
                    .with_ties(tie_policy(with_ties, max_results)?)
                    .with_payload(with_payload);
                opts.allowed_ids = allowed_ids.map(record_ids);
                opts.allowed_doc_ids = allowed_doc_ids;
                let results = py
                    .detach_checked(|| match (&rows, &per_query) {
                        (Vectors2D::F32(q), Some(fs)) => {
                            source.search_batch_filters(&q.data, q.dim, fs, &opts)
                        }
                        (Vectors2D::F32(q), None) => source.search_batch(&q.data, q.dim, &opts),
                        (Vectors2D::F64(q), Some(fs)) => {
                            source.search_batch_filters(&q.data, q.dim, fs, &opts)
                        }
                        (Vectors2D::F64(q), None) => source.search_batch(&q.data, q.dim, &opts),
                    })
                    .map_err(to_py_err)?;
                results
                    .into_iter()
                    .map(|res| search_result_to_py(py, res))
                    .collect()
            }

            #[doc = stub_doc!($class, "search_mmr")]
            #[pyo3(signature = (query, /, *, k=10, fetch_k=20, lambda_mult=0.5, filter=None, allowed_ids=None, allowed_doc_ids=None, score_threshold=None, threshold_on_raw=false, dedup_by_doc_id=false, threads=None, with_payload=true))]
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
                with_payload: bool,
            ) -> PyResult<Py<PyAny>> {
                let source = self.reads()?;
                let q = extract_vector_f32_or_f64(query)?;
                let filter = parse_filter(filter.as_ref())?;
                let mut opts = MmrSearchOptions::default()
                    .with_k(k)
                    .with_fetch_k(fetch_k)
                    .with_lambda_mult(lambda_mult)
                    .with_filter(filter)
                    .with_score_threshold(score_threshold)
                    .with_threshold_on_raw(threshold_on_raw)
                    .with_dedup_by_doc_id(dedup_by_doc_id)
                    .with_threads(threads_from(threads).map_err(to_py_err)?)
                    .with_payload(with_payload);
                opts.allowed_ids = allowed_ids.map(record_ids);
                opts.allowed_doc_ids = allowed_doc_ids;
                let res = py
                    .detach_checked(|| source.search_mmr(&q, &opts))
                    .map_err(to_py_err)?;
                search_result_to_py(py, res)
            }

            #[doc = stub_doc!($class, "count")]
            #[pyo3(signature = (*, filter=None))]
            fn count(&self, py: Python<'_>, filter: Option<Bound<'_, PyAny>>) -> PyResult<usize> {
                let source = self.reads()?;
                let filter = parse_filter(filter.as_ref())?;
                py.detach_checked(|| source.count(filter.as_ref()))
                    .map_err(to_py_err)
            }

            #[doc = stub_doc!($class, "search_sparse")]
            #[pyo3(signature = (query, /, *, k=10, filter=None, allowed_ids=None, allowed_doc_ids=None, with_ties=false, max_results=None, with_payload=true))]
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
                with_payload: bool,
            ) -> PyResult<Py<PyAny>> {
                let source = self.reads()?;
                let (indices, weights) = query;
                let q = sparse_vector(source.sparse_scale(), indices, &weights)?;
                let mut opts = SparseSearchOptions::default()
                    .with_k(k)
                    .with_filter(parse_filter(filter.as_ref())?)
                    .with_ties(tie_policy(with_ties, max_results)?)
                    .with_payload(with_payload);
                opts.allowed_ids = allowed_ids.map(record_ids);
                opts.allowed_doc_ids = allowed_doc_ids;
                let res = py
                    .detach_checked(|| source.search_sparse(&q, &opts))
                    .map_err(to_py_err)?;
                sparse_result_to_py(py, &res)
            }

            #[doc = stub_doc!($class, "search_hybrid")]
            #[pyo3(signature = (query, sparse, /, *, k=10, w_dense=1, w_sparse=1, filter=None, allowed_ids=None, allowed_doc_ids=None, threads=None, with_ties=false, max_results=None, with_payload=true))]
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
                with_payload: bool,
            ) -> PyResult<Py<PyAny>> {
                let source = self.reads()?;
                let q = extract_vector_f32_or_f64(query)?;
                let (indices, weights) = sparse;
                let sq = sparse_vector(source.sparse_scale(), indices, &weights)?;
                let mut opts = HybridSearchOptions::default()
                    .with_k(k)
                    .with_filter(parse_filter(filter.as_ref())?)
                    .with_weights(w_dense, w_sparse)
                    .with_threads(threads_from(threads).map_err(to_py_err)?)
                    .with_ties(tie_policy(with_ties, max_results)?)
                    .with_payload(with_payload);
                opts.allowed_ids = allowed_ids.map(record_ids);
                opts.allowed_doc_ids = allowed_doc_ids;
                let res = py
                    .detach_checked(|| source.search_hybrid(&q, &sq, &opts))
                    .map_err(to_py_err)?;
                hybrid_result_to_py(py, res)
            }

            #[doc = stub_doc!($class, "get_sparse")]
            #[pyo3(signature = (id, /))]
            fn get_sparse(&self, id: PyId) -> PyResult<Option<(Vec<u32>, Vec<u16>)>> {
                let source = self.reads()?;
                let row = source.get_sparse(id.0).map_err(to_py_err)?;
                Ok(row.as_ref().map(sparse_to_py))
            }

            #[doc = stub_doc!($class, "state_hash")]
            #[pyo3(signature = (*, now_ms=None))]
            fn state_hash<'py>(
                &self,
                py: Python<'py>,
                #[pyo3(from_py_with = arg)] now_ms: Option<u64>,
            ) -> PyResult<Bound<'py, PyBytes>> {
                let source = self.reads()?;
                let h = py
                    .detach_checked(|| source.state_hash(now_ms))
                    .map_err(to_py_err)?;
                Ok(PyBytes::new(py, &h))
            }
        }
    };
}

read_methods!(PyVerifiedStore, "VerifiedStore");
read_methods!(PyStoreView, "StoreView");

#[doc = stub_doc!("StoreView")]
#[pyclass(name = "StoreView", module = "ultrafine_vec", frozen)]
pub(super) struct PyStoreView {
    /// The store's name, for `StoreClosedError`.
    name: String,
    /// `None` once closed.
    view: Mutex<Option<Arc<StoreView>>>,
}

impl PyStoreView {
    pub(super) fn new(name: String, view: StoreView) -> Self {
        Self {
            name,
            view: Mutex::new(Some(Arc::new(view))),
        }
    }

    fn open_view(&self) -> Option<Arc<StoreView>> {
        self.view
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    #[allow(clippy::unused_self)]
    fn run_search(
        &self,
        view: &StoreView,
        q: Vec<f64>,
        opts: SearchOptions,
    ) -> Result<StoreSearchResult, UltrafineError> {
        view.search(&q, &opts)
    }

    fn reads(&self) -> PyResult<Arc<StoreView>> {
        self.open_view().ok_or_else(|| {
            to_py_err(UltrafineError::StoreClosed {
                name: self.name.clone(),
            })
        })
    }
}

#[pymethods]
impl PyStoreView {
    #[doc = stub_doc!("StoreView.close")]
    fn close(&self, py: Python<'_>) {
        let view = self
            .view
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        // The last owner of an old index frees it here.
        py.detach(|| drop(view));
    }

    #[doc = stub_doc!("StoreView.closed")]
    #[getter]
    fn closed(&self) -> bool {
        self.open_view().is_none()
    }

    #[doc = stub_doc!("StoreView.dim")]
    #[getter]
    fn dim(&self) -> PyResult<Option<usize>> {
        Ok(self.reads()?.dim())
    }

    #[doc = stub_doc!("StoreView.metric")]
    #[getter]
    fn metric(&self) -> PyResult<&'static str> {
        Ok(self.reads()?.metric().as_str())
    }

    #[doc = stub_doc!("StoreView.last_seq")]
    #[getter]
    fn last_seq(&self) -> PyResult<u64> {
        Ok(self.reads()?.last_seq())
    }

    #[doc = stub_doc!("StoreView.now_ms")]
    fn now_ms(&self) -> PyResult<u64> {
        Ok(self.reads()?.now_ms())
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.reads()?.len())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let name = PyString::new(py, &self.name).repr()?.to_string();
        Ok(match self.open_view() {
            Some(v) => format!(
                "StoreView({name}, count={}, last_seq={})",
                v.len(),
                v.last_seq()
            ),
            None => format!("StoreView({name}, closed=True)"),
        })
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
    ) -> bool {
        let _ = (exc_type, exc_val, exc_tb);
        self.close(py);
        false
    }
}
