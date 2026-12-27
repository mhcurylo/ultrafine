//! `_native._VerifiedIndex`: the engine without a store, for this project's tests and benchmarks.
//! Not part of the Python API.

use std::path::{Path, PathBuf};

use crate::certificate::PySearchCertificate;
use crate::convert::{FloatArray, arg, c_slice};
use crate::errors::{DetachChecked, raise, to_py_err, ultrafine_index_error, value_err};
use numpy::ndarray::{Ix1, Ix2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray, PyReadonlyArray1};
use pyo3::prelude::*;
use ultrafine_vec::__engine::{VerifiedIndex as RustIndex, VerifiedIndexBuilder};
use ultrafine_vec::threads_from;
use ultrafine_vec::{
    MAX_DIM, S_REF, UltrafineError, quantize_f32_to_i16_padded, quantize_f64_to_i16_padded,
};

/// Target byte budget for the reusable float staging buffer in `_VerifiedIndex.from_numpy`.
/// At 768d `f32`, this gives 4096 rows (256 tiles) per chunk — ~12 MiB peak copy overhead.
const FROM_NUMPY_SCRATCH_BUDGET_BYTES: usize = 12 * 1024 * 1024;

fn build_from_numpy_chunked<T: numpy::Element + Copy + Default + Send + Sync>(
    py: Python<'_>,
    arr: &PyReadonlyArray<'_, T, Ix2>,
    n_docs: usize,
    dim: usize,
    mmap_path: Option<&Path>,
    push: fn(&mut VerifiedIndexBuilder, &[T]) -> ultrafine_vec::Result<()>,
) -> PyResult<RustIndex> {
    // Validate C-contiguity up front while holding the GIL (even when `n_docs == 0`).
    let _ = c_slice(arr, "embeddings")?;

    let chunk_rows = VerifiedIndexBuilder::chunk_rows_for_budget(
        n_docs,
        dim,
        std::mem::size_of::<T>(),
        FROM_NUMPY_SCRATCH_BUDGET_BYTES,
    );
    let (mut builder, mut scratch) = py
        .detach_checked(|| -> ultrafine_vec::Result<_> {
            let builder = match mmap_path {
                Some(p) => VerifiedIndexBuilder::mmap(dim, n_docs, p)?,
                None => VerifiedIndexBuilder::in_memory(dim, n_docs)?,
            };
            let scratch = vec![T::default(); chunk_rows * dim];
            Ok((builder, scratch))
        })
        .map_err(to_py_err)?;

    let mut start = 0usize;
    while start < n_docs {
        let end = (start + chunk_rows).min(n_docs);
        let elems = (end - start) * dim;
        {
            // GIL is held: copy whole rows out of Python-owned memory so no row can be torn
            // and no slice into the NumPy buffer survives into `detach_checked`.
            let src = c_slice(arr, "embeddings")?;
            let chunk_src = src.get(start * dim..end * dim).ok_or_else(|| {
                value_err("embeddings array was resized concurrently during from_numpy")
            })?;
            scratch[..elems].copy_from_slice(chunk_src);
        }
        py.detach_checked(|| push(&mut builder, &scratch[..elems]))
            .map_err(to_py_err)?;
        start = end;
    }

    py.detach_checked(|| builder.finish()).map_err(to_py_err)
}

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

/// `$f32` or `$f64` with `$s` bound to the contiguous values of `$array`, a [`FloatArray`];
/// `UltrafineValueError` naming the array as `$what` if they are not in row-major order.
macro_rules! by_dtype {
    ($array:expr, $what:literal, |$s:ident| $f32:expr, $f64:expr) => {
        match &$array {
            FloatArray::F32(a) => {
                let $s = c_slice(a, $what)?;
                $f32
            }
            FloatArray::F64(a) => {
                let $s = c_slice(a, $what)?;
                $f64
            }
        }
    };
}

/// Like [`by_dtype!`], copying the contiguous slice into an owned `Vec` while the GIL is held
/// so the body may safely call `py.detach_checked` without aliasing Python-owned memory.
macro_rules! by_dtype_owned {
    ($array:expr, $what:literal, |$s:ident| $f32:expr, $f64:expr) => {
        match &$array {
            FloatArray::F32(a) => {
                let $s = c_slice(a, $what)?.to_vec();
                $f32
            }
            FloatArray::F64(a) => {
                let $s = c_slice(a, $what)?.to_vec();
                $f64
            }
        }
    };
}

#[doc = stub_doc!("_VerifiedIndex")]
#[pyclass(name = "_VerifiedIndex", module = "ultrafine_vec._native")]
pub struct PyVerifiedIndex {
    inner: RustIndex,
}

#[pymethods]
impl PyVerifiedIndex {
    #[doc = stub_doc!("_VerifiedIndex.from_numpy")]
    #[staticmethod]
    #[pyo3(signature = (embeddings, /, *, mmap_path=None))]
    fn from_numpy(
        py: Python<'_>,
        embeddings: FloatArray<'_, Ix2>,
        mmap_path: Option<PathBuf>,
    ) -> PyResult<Self> {
        let shape = embeddings.shape();
        let (n_docs, dim) = (shape[0], shape[1]);
        if dim == 0 || dim > MAX_DIM {
            return Err(to_py_err(UltrafineError::InvalidDim { dim }));
        }
        let inner = match &embeddings {
            FloatArray::F32(a) => build_from_numpy_chunked(
                py,
                a,
                n_docs,
                dim,
                mmap_path.as_deref(),
                VerifiedIndexBuilder::push_f32,
            )?,
            FloatArray::F64(a) => build_from_numpy_chunked(
                py,
                a,
                n_docs,
                dim,
                mmap_path.as_deref(),
                VerifiedIndexBuilder::push_f64,
            )?,
        };
        Ok(Self { inner })
    }

    #[doc = stub_doc!("_VerifiedIndex.save")]
    #[pyo3(signature = (path, /))]
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach_checked(|| self.inner.save(&path))
            .map_err(to_py_err)
    }

    #[doc = stub_doc!("_VerifiedIndex.load")]
    #[staticmethod]
    #[pyo3(signature = (path, /, *, mmap=true))]
    fn load(py: Python<'_>, path: PathBuf, mmap: bool) -> PyResult<Self> {
        let inner = py
            .detach_checked(|| RustIndex::load(&path, mmap))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[doc = stub_doc!("_VerifiedIndex.dim")]
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[doc = stub_doc!("_VerifiedIndex.padded_dim")]
    #[getter]
    fn padded_dim(&self) -> usize {
        self.inner.padded_dim()
    }

    #[doc = stub_doc!("_VerifiedIndex.quantized_ram_bytes")]
    #[getter]
    fn quantized_ram_bytes(&self) -> usize {
        self.inner.quantized_ram_bytes()
    }

    #[doc = stub_doc!("_VerifiedIndex.exact_store_bytes")]
    #[getter]
    fn exact_store_bytes(&self) -> usize {
        self.inner.exact_store_bytes()
    }

    #[doc = stub_doc!("_VerifiedIndex.is_mmap_backed")]
    #[getter]
    fn is_mmap_backed(&self) -> bool {
        self.inner.is_mmap_backed()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[doc = stub_doc!("_VerifiedIndex.search")]
    #[pyo3(signature = (query, /, *, k=10, threads=None))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        query: FloatArray<'py, Ix1>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Search1<'py>> {
        let threads = threads_from(threads).map_err(to_py_err)?;
        let res = by_dtype_owned!(
            query,
            "query",
            |q| py.detach_checked(|| self.inner.search_f32(&q, k, threads)),
            py.detach_checked(|| self.inner.search_f64(&q, k, threads))
        )
        .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(|i| i as i64).collect();
        Ok((
            idx_i64.into_pyarray(py),
            res.scores.into_pyarray(py),
            PySearchCertificate::from(res.cert),
        ))
    }

    #[doc = stub_doc!("_VerifiedIndex.search_timed")]
    #[pyo3(signature = (query, /, *, k=10, threads=None))]
    fn search_timed<'py>(
        &self,
        py: Python<'py>,
        query: FloatArray<'py, Ix1>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<SearchWithStats<'py>> {
        let threads = threads_from(threads).map_err(to_py_err)?;
        let (res, t) = by_dtype_owned!(
            query,
            "query",
            |q| py.detach_checked(|| self.inner.search_f32_timed(&q, k, threads)),
            py.detach_checked(|| self.inner.search_f64_timed(&q, k, threads))
        )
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

    #[doc = stub_doc!("_VerifiedIndex.search_batch")]
    #[pyo3(signature = (queries, /, *, k=10, threads=None))]
    fn search_batch<'py>(
        &self,
        py: Python<'py>,
        queries: FloatArray<'py, Ix2>,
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
        let eff_k = k.min(self.inner.len());

        // One batched pass-1 scan over the codes (identical to per-query search).
        let results = by_dtype_owned!(
            queries,
            "queries",
            |q| py.detach_checked(|| self.inner.search_batch_f32(&q, eff_k, threads)),
            py.detach_checked(|| self.inner.search_batch_f64(&q, eff_k, threads))
        )
        .map_err(to_py_err)?;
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

    #[doc = stub_doc!("_VerifiedIndex.search_batch_filtered")]
    #[pyo3(signature = (queries, allowed_ids, /, *, k=10, threads=None))]
    fn search_batch_filtered<'py>(
        &self,
        py: Python<'py>,
        queries: FloatArray<'py, Ix2>,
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
        let results = by_dtype_owned!(
            queries,
            "queries",
            |q| py.detach_checked(|| self
                .inner
                .search_batch_filtered_f32(&q, &ids_usize, k, threads)),
            py.detach_checked(|| self
                .inner
                .search_batch_filtered_f64(&q, &ids_usize, k, threads))
        )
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

    #[doc = stub_doc!("_VerifiedIndex.search_filtered")]
    #[pyo3(signature = (query, allowed_ids, /, *, k=10, threads=None))]
    fn search_filtered<'py>(
        &self,
        py: Python<'py>,
        query: FloatArray<'py, Ix1>,
        allowed_ids: PyReadonlyArray1<'py, i64>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Search1<'py>> {
        let threads = threads_from(threads).map_err(to_py_err)?;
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
        let res = by_dtype_owned!(
            query,
            "query",
            |q| py.detach_checked(|| self.inner.search_filtered_f32(&q, &ids_usize, k, threads)),
            py.detach_checked(|| self.inner.search_filtered_f64(&q, &ids_usize, k, threads))
        )
        .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(|i| i as i64).collect();
        Ok((
            idx_i64.into_pyarray(py),
            res.scores.into_pyarray(py),
            PySearchCertificate::from(res.cert),
        ))
    }

    #[doc = stub_doc!("_VerifiedIndex.search_filtered_mask")]
    #[pyo3(signature = (query, mask, /, *, k=10, threads=None))]
    fn search_filtered_mask<'py>(
        &self,
        py: Python<'py>,
        query: FloatArray<'py, Ix1>,
        mask: PyReadonlyArray1<'py, bool>,
        #[pyo3(from_py_with = arg)] k: usize,
        #[pyo3(from_py_with = arg)] threads: Option<usize>,
    ) -> PyResult<Search1<'py>> {
        let threads = threads_from(threads).map_err(to_py_err)?;
        let mask_owned = mask
            .as_slice()
            .map_err(|_| value_err("mask must be a contiguous 1D bool array"))?
            .to_vec();
        let res = by_dtype_owned!(
            query,
            "query",
            |q| py.detach_checked(|| self.inner.search_filtered_mask_f32(
                &q,
                &mask_owned,
                k,
                threads
            )),
            py.detach_checked(|| self
                .inner
                .search_filtered_mask_f64(&q, &mask_owned, k, threads))
        )
        .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(|i| i as i64).collect();
        Ok((
            idx_i64.into_pyarray(py),
            res.scores.into_pyarray(py),
            PySearchCertificate::from(res.cert),
        ))
    }

    #[doc = stub_doc!("_VerifiedIndex.exact_brute_force")]
    #[pyo3(signature = (query, /, *, k=10))]
    fn exact_brute_force<'py>(
        &self,
        py: Python<'py>,
        query: FloatArray<'py, Ix1>,
        #[pyo3(from_py_with = arg)] k: usize,
    ) -> PyResult<Ranked<'py>> {
        let dim = self.inner.dim();
        if query.shape()[0] != dim {
            return Err(value_err(format!(
                "query dim {} does not match index dim {dim}",
                query.shape()[0]
            )));
        }
        let mut q_i16 = vec![0i16; dim];
        by_dtype!(
            query,
            "query",
            |q| quantize_f32_to_i16_padded(q, &mut q_i16),
            quantize_f64_to_i16_padded(q, &mut q_i16)
        )
        .map_err(to_py_err)?;
        let pairs = py
            .detach_checked(|| self.inner.exact_brute_force_i16(&q_i16, k))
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
