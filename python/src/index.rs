//! `VerifiedIndex` Python class.

use std::path::PathBuf;

use crate::certificate::PySearchCertificate;
use crate::convert::arg;
use crate::errors::{DetachChecked, raise, to_py_err, ultrafine_index_error, value_err};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use ultrafine_vec::UltrafineError;
use ultrafine_vec::threads_from;
use ultrafine_vec::{S_REF, VerifiedIndex as RustIndex, quantize_f32_to_i16_padded};

/// `(ids, scores)` of one query.
type Ranked<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f32>>);
/// `(ids, scores, certificate)` of one query.
type Search1<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
    PySearchCertificate,
);
/// [`Search1`] plus per-pass counters.
type SearchWithStats<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
    PySearchCertificate,
    std::collections::BTreeMap<&'static str, u64>,
);
/// `(ids, scores, certificates)` of a query batch, one row per query.
type SearchBatch<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f32>>,
    Vec<PySearchCertificate>,
);
/// Row-major ids, scores and certificates of a batch before conversion to NumPy.
type BatchRaw = (Vec<i64>, Vec<f32>, Vec<PySearchCertificate>);

#[doc = stub_doc!("VerifiedIndex")]
#[pyclass(name = "VerifiedIndex")]
pub struct PyVerifiedIndex {
    inner: RustIndex,
}

#[pymethods]
impl PyVerifiedIndex {
    #[doc = stub_doc!("VerifiedIndex.from_numpy")]
    #[staticmethod]
    #[pyo3(signature = (embeddings, /, *, mmap_path=None))]
    fn from_numpy(
        py: Python<'_>,
        embeddings: PyReadonlyArray2<'_, f32>,
        mmap_path: Option<PathBuf>,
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
            .detach_checked(|| match mmap_path {
                Some(ref p) => RustIndex::from_f32_mmap(dim, slice, p),
                None => RustIndex::from_f32_in_memory(dim, slice),
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[doc = stub_doc!("VerifiedIndex.save")]
    #[pyo3(signature = (path, /))]
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach_checked(|| self.inner.save(&path))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("VerifiedIndex.load")]
    #[staticmethod]
    #[pyo3(signature = (path, /, *, mmap=true))]
    fn load(py: Python<'_>, path: PathBuf, mmap: bool) -> PyResult<Self> {
        let inner = py
            .detach_checked(|| RustIndex::load(&path, mmap))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[doc = stub_doc!("VerifiedIndex.dim")]
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[doc = stub_doc!("VerifiedIndex.padded_dim")]
    #[getter]
    fn padded_dim(&self) -> usize {
        self.inner.padded_dim()
    }

    #[doc = stub_doc!("VerifiedIndex.quantized_ram_bytes")]
    #[getter]
    fn quantized_ram_bytes(&self) -> usize {
        self.inner.quantized_ram_bytes()
    }

    #[doc = stub_doc!("VerifiedIndex.exact_store_bytes")]
    #[getter]
    fn exact_store_bytes(&self) -> usize {
        self.inner.exact_store_bytes()
    }

    #[doc = stub_doc!("VerifiedIndex.is_mmap_backed")]
    #[getter]
    fn is_mmap_backed(&self) -> bool {
        self.inner.is_mmap_backed()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[doc = stub_doc!("VerifiedIndex.search")]
    #[pyo3(signature = (query, /, *, k=10, threads=None))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Search1<'py>> {
        let threads = threads_from(threads).map_err(to_py_err)?;
        let q_slice = query
            .as_slice()
            .map_err(|_| value_err("query must be a contiguous 1D float32 array"))?;
        let res = py
            .detach_checked(|| self.inner.search_f32(q_slice, k, threads))
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(|i| i as i64).collect();
        Ok((
            idx_i64.into_pyarray(py),
            res.scores.into_pyarray(py),
            PySearchCertificate::from(res.cert),
        ))
    }

    #[doc = stub_doc!("VerifiedIndex.search_timed")]
    #[pyo3(signature = (query, /, *, k=10, threads=None))]
    fn search_timed<'py>(
        &self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<SearchWithStats<'py>> {
        let threads = threads_from(threads).map_err(to_py_err)?;
        let q_slice = query
            .as_slice()
            .map_err(|_| value_err("query must be a contiguous 1D float32 array"))?;
        let (res, t) = py
            .detach_checked(|| self.inner.search_f32_timed(q_slice, k, threads))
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

    #[doc = stub_doc!("VerifiedIndex.search_batch")]
    #[pyo3(signature = (queries, /, *, k=10, threads=None))]
    fn search_batch<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f32>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<SearchBatch<'py>> {
        let threads = threads_from(threads).map_err(to_py_err)?;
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
            .detach_checked(|| -> Result<BatchRaw, UltrafineError> {
                let mut all_idx = Vec::with_capacity(n_q * eff_k);
                let mut all_scores = Vec::with_capacity(n_q * eff_k);
                let mut certs = Vec::with_capacity(n_q);
                // One batched pass-1 scan over the codes (identical to per-query search).
                for res in self.inner.search_batch_f32(q_slice, eff_k, threads)? {
                    for i in res.indices {
                        all_idx.push(i as i64);
                    }
                    all_scores.extend_from_slice(&res.scores);
                    certs.push(PySearchCertificate::from(res.cert));
                }
                Ok((all_idx, all_scores, certs))
            })
            .map_err(to_py_err)?;

        let idx_arr = PyArray1::from_vec(py, all_idx)
            .reshape([n_q, eff_k])
            .map_err(|e| value_err(e.to_string()))?;
        let sc_arr = PyArray1::from_vec(py, all_scores)
            .reshape([n_q, eff_k])
            .map_err(|e| value_err(e.to_string()))?;
        Ok((idx_arr, sc_arr, certs))
    }

    #[doc = stub_doc!("VerifiedIndex.search_batch_filtered")]
    #[pyo3(signature = (queries, allowed_ids, /, *, k=10, threads=None))]
    fn search_batch_filtered<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f32>,
        allowed_ids: PyReadonlyArray1<'py, i64>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<SearchBatch<'py>> {
        let threads = threads_from(threads).map_err(to_py_err)?;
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
            .detach_checked(|| {
                self.inner
                    .search_batch_filtered_f32(q_slice, &ids_usize, k, threads)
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

    #[doc = stub_doc!("VerifiedIndex.search_filtered")]
    #[pyo3(signature = (query, allowed_ids, /, *, k=10, threads=None))]
    fn search_filtered<'py>(
        &self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        allowed_ids: PyReadonlyArray1<'py, i64>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Search1<'py>> {
        let threads = threads_from(threads).map_err(to_py_err)?;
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
            .detach_checked(|| {
                self.inner
                    .search_filtered_f32(q_slice, &ids_usize, k, threads)
            })
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(|i| i as i64).collect();
        Ok((
            idx_i64.into_pyarray(py),
            res.scores.into_pyarray(py),
            PySearchCertificate::from(res.cert),
        ))
    }

    #[doc = stub_doc!("VerifiedIndex.search_filtered_mask")]
    #[pyo3(signature = (query, mask, /, *, k=10, threads=None))]
    fn search_filtered_mask<'py>(
        &self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        mask: PyReadonlyArray1<'py, bool>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Search1<'py>> {
        let threads = threads_from(threads).map_err(to_py_err)?;
        let q_slice = query
            .as_slice()
            .map_err(|_| value_err("query must be a contiguous 1D float32 array"))?;
        let mask_slice = mask
            .as_slice()
            .map_err(|_| value_err("mask must be a contiguous 1D bool array"))?;
        let res = py
            .detach_checked(|| {
                self.inner
                    .search_filtered_mask_f32(q_slice, mask_slice, k, threads)
            })
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(|i| i as i64).collect();
        Ok((
            idx_i64.into_pyarray(py),
            res.scores.into_pyarray(py),
            PySearchCertificate::from(res.cert),
        ))
    }

    #[doc = stub_doc!("VerifiedIndex.exact_brute_force")]
    #[pyo3(signature = (query, /, *, k=10))]
    fn exact_brute_force<'py>(
        &self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        #[pyo3(from_py_with = arg)] k: usize,
    ) -> PyResult<Ranked<'py>> {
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
            .detach_checked(|| -> Result<Vec<(usize, i64)>, UltrafineError> {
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
