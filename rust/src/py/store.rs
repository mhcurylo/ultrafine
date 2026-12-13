//! `VerifiedStore` Python class and the process-wide open-store registry.

use super::*;

#[pyclass(name = "VerifiedStore")]
pub struct PyVerifiedStore {
    inner: Arc<RustStore>,
}

/// Open stores of this process, closed (synced) by an `atexit` hook: CPython does not promise to
/// finalize objects at interpreter exit, so `Drop`'s best-effort sync alone could be skipped.
/// Each entry records the opening pid, so a `fork()`ed child never closes its parent's stores.
pub(super) static OPEN_STORES: Mutex<Vec<(u32, Weak<RustStore>)>> = Mutex::new(Vec::new());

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
    py.allow_threads(|| {
        for s in stores {
            let _ = s.close();
        }
    });
}

/// A sparse vector from Python: `(indices, weights)`.
pub(super) type PySparse = (Vec<u32>, Vec<f64>);

pub(super) fn sparse_to_py(v: &SparseVector) -> (Vec<u32>, Vec<u16>) {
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

/// A store's thread budget from Python's `threads=` (`None`, or `>= 1`; `0` is a `ValueError`).
fn thread_budget(threads: Option<usize>) -> PyResult<ThreadBudget> {
    ThreadBudget::new(threads_from(threads).map_err(to_py_err)?).map_err(to_py_err)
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
        sparse_scale=None,
        threads=None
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
        threads: Option<usize>,
    ) -> PyResult<Self> {
        let budget = thread_budget(threads)?;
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
        Ok(Self::registered(inner.with_threads(budget)))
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
        sparse_scale=None,
        threads=None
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
        threads: Option<usize>,
    ) -> PyResult<Self> {
        let budget = thread_budget(threads)?;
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
        Ok(Self::registered(inner.with_threads(budget)))
    }

    #[staticmethod]
    #[pyo3(signature = (dim=None, metric="cosine", name="memory", threads=None))]
    fn in_memory(
        dim: Option<usize>,
        metric: &str,
        name: &str,
        threads: Option<usize>,
    ) -> PyResult<Self> {
        let budget = thread_budget(threads)?;
        let m = Metric::from_str_name(metric).map_err(to_py_err)?;
        let inner = RustStore::new(name, dim, m, None, false, false).map_err(to_py_err)?;
        Ok(Self::registered(inner.with_threads(budget)))
    }

    #[staticmethod]
    #[pyo3(signature = (dir_path, mmap=true, at_seq=None, threads=None))]
    fn open_readonly(
        py: Python<'_>,
        dir_path: String,
        mmap: bool,
        at_seq: Option<u64>,
        threads: Option<usize>,
    ) -> PyResult<Self> {
        let budget = thread_budget(threads)?;
        let inner = py
            .allow_threads_checked(|| match at_seq {
                Some(n) => RustStore::open_readonly_at(Path::new(&dir_path), mmap, n),
                None => RustStore::open_readonly(Path::new(&dir_path), mmap),
            })
            .map_err(to_py_err)?;
        Ok(Self::registered(inner.with_threads(budget)))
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
        sparse_scale=None,
        threads=None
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
        threads: Option<usize>,
    ) -> PyResult<Self> {
        let budget = thread_budget(threads)?;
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
        Ok(Self::registered(inner.with_threads(budget)))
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

    #[pyo3(signature = (query, k=10, filter_json=None, allowed_ids=None, allowed_doc_ids=None, score_threshold=None, threshold_on_raw=false, dedup_by_doc_id=false, threads=None, with_ties=false, max_results=None))]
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
        threads: Option<usize>,
        with_ties: bool,
        max_results: Option<usize>,
    ) -> PyResult<(Vec<PyObject>, PySearchCertificate)> {
        let q = extract_vector_f32_or_f64(query)?;
        let opts = search_opts(
            k,
            filter_json,
            allowed_ids,
            allowed_doc_ids,
            score_threshold,
            threshold_on_raw,
            dedup_by_doc_id,
            threads,
            with_ties,
            max_results,
        )?;
        let res = py
            .allow_threads_checked(|| self.inner.search_f64(&q, &opts))
            .map_err(to_py_err)?;
        let mut py_hits = Vec::with_capacity(res.hits.len());
        for hit in &res.hits {
            py_hits.push(hit_to_py_dict(py, hit)?);
        }
        Ok((py_hits, PySearchCertificate::from(res.cert)))
    }

    /// `search` plus a verifiable receipt (canonical JSON, D-053).
    #[pyo3(signature = (query, k=10, filter_json=None, allowed_ids=None, allowed_doc_ids=None, score_threshold=None, threshold_on_raw=false, dedup_by_doc_id=false, threads=None, with_ties=false, max_results=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_with_receipt(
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
        threads: Option<usize>,
        with_ties: bool,
        max_results: Option<usize>,
    ) -> PyResult<(Vec<PyObject>, PySearchCertificate, String)> {
        let q = extract_vector_f32_or_f64(query)?;
        let opts = search_opts(
            k,
            filter_json,
            allowed_ids,
            allowed_doc_ids,
            score_threshold,
            threshold_on_raw,
            dedup_by_doc_id,
            threads,
            with_ties,
            max_results,
        )?;
        let (res, receipt) = py
            .allow_threads_checked(|| self.inner.search_f64_with_receipt(&q, &opts))
            .map_err(to_py_err)?;
        let mut py_hits = Vec::with_capacity(res.hits.len());
        for hit in &res.hits {
            py_hits.push(hit_to_py_dict(py, hit)?);
        }
        Ok((
            py_hits,
            PySearchCertificate::from(res.cert),
            receipt.to_json(),
        ))
    }

    /// Re-run a receipt's search on this store; returns the verdict name.
    fn verify_receipt(
        &self,
        py: Python<'_>,
        receipt_json: &str,
        query: &Bound<'_, PyAny>,
    ) -> PyResult<&'static str> {
        let q = extract_vector_f32_or_f64(query)?;
        let receipt = SearchReceipt::from_json(receipt_json).map_err(to_py_err)?;
        py.allow_threads_checked(|| self.inner.verify_receipt(&receipt, &q))
            .map(ReceiptVerdict::as_str)
            .map_err(to_py_err)
    }

    /// Verify a receipt against `dir_path` reopened read-only at the receipt's `seq`.
    #[staticmethod]
    #[pyo3(signature = (dir_path, receipt_json, query, mmap=true))]
    fn verify_receipt_at(
        py: Python<'_>,
        dir_path: String,
        receipt_json: &str,
        query: &Bound<'_, PyAny>,
        mmap: bool,
    ) -> PyResult<&'static str> {
        let q = extract_vector_f32_or_f64(query)?;
        let receipt = SearchReceipt::from_json(receipt_json).map_err(to_py_err)?;
        py.allow_threads_checked(|| RustStore::verify_receipt_at(&dir_path, mmap, &receipt, &q))
            .map(ReceiptVerdict::as_str)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (queries, k=10, filter_json=None, score_threshold=None, threads=None, with_ties=false, max_results=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_batch(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyAny>,
        k: usize,
        filter_json: Option<String>,
        score_threshold: Option<f64>,
        threads: Option<usize>,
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
            threads: threads_from(threads).map_err(to_py_err)?,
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

    #[pyo3(signature = (query, k=10, fetch_k=20, lambda_mult=0.5, filter_json=None, allowed_ids=None, allowed_doc_ids=None, threads=None))]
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
        threads: Option<usize>,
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
            threads: threads_from(threads).map_err(to_py_err)?,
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
        st.set_item("postings_scored", res.stats.postings_scored)?;
        st.set_item("ties_beyond_k", res.stats.ties_beyond_k)?;
        Ok((hits, st.into_any().unbind()))
    }

    /// Exact linear hybrid top-k: `(hits, cert, postings_scored)`, hits ordered by
    /// (`w_dense·cos + w_sparse·sparse` desc, id asc).
    #[pyo3(signature = (query, indices, weights, w_dense=1, w_sparse=1, k=10, filter_json=None, allowed_ids=None, allowed_doc_ids=None, threads=None, with_ties=false, max_results=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_hybrid(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        indices: Vec<u32>,
        weights: Vec<f64>,
        w_dense: u32,
        w_sparse: u32,
        k: usize,
        filter_json: Option<String>,
        allowed_ids: Option<Vec<String>>,
        allowed_doc_ids: Option<Vec<String>>,
        threads: Option<usize>,
        with_ties: bool,
        max_results: Option<usize>,
    ) -> PyResult<(Vec<PyObject>, PySearchCertificate, usize)> {
        let q = extract_vector_f32_or_f64(query)?;
        let sq = self.sparse_vector(indices, &weights, false)?;
        let opts = SearchOptions {
            k,
            filter: parse_filter_opt(filter_json.as_deref())?,
            allowed_ids,
            allowed_doc_ids,
            threads: threads_from(threads).map_err(to_py_err)?,
            with_ties,
            max_results,
            ..SearchOptions::default()
        };
        let res = py
            .allow_threads_checked(|| {
                self.inner
                    .search_hybrid_f64(&q, &sq, w_dense, w_sparse, &opts)
            })
            .map_err(to_py_err)?;
        let mut hits = Vec::with_capacity(res.hits.len());
        for h in &res.hits {
            let d = PyDict::new(py);
            d.set_item("id", &h.id)?;
            d.set_item("doc_id", h.doc_id.as_deref())?;
            d.set_item("score", h.score)?;
            d.set_item("dense_score", h.dense_score)?;
            d.set_item("sparse_score", h.sparse_score)?;
            d.set_item("payload", json_to_py(py, &h.payload)?)?;
            hits.push(d.into_any().unbind());
        }
        Ok((
            hits,
            PySearchCertificate::from(res.cert),
            res.postings_scored,
        ))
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

/// The dense search options of `search` / `search_with_receipt`.
#[allow(clippy::too_many_arguments)]
fn search_opts(
    k: usize,
    filter_json: Option<String>,
    allowed_ids: Option<Vec<String>>,
    allowed_doc_ids: Option<Vec<String>>,
    score_threshold: Option<f64>,
    threshold_on_raw: bool,
    dedup_by_doc_id: bool,
    threads: Option<usize>,
    with_ties: bool,
    max_results: Option<usize>,
) -> PyResult<SearchOptions> {
    Ok(SearchOptions {
        k,
        filter: parse_filter_opt(filter_json.as_deref())?,
        allowed_ids,
        allowed_doc_ids,
        score_threshold,
        threshold_on_raw,
        dedup_by_doc_id,
        threads: threads_from(threads).map_err(to_py_err)?,
        with_ties,
        max_results,
    })
}
