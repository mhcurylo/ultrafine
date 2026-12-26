//! Rust result types -> Python `dict` / `list` builders for `VerifiedStore`.

use crate::certificate::PySearchCertificate;
use crate::convert::object_to_py;
use crate::errors::value_err;
use crate::ids::PyId;
use crate::results::{hybrid_result_type, search_result_type, sparse_result_type};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use ultrafine_vec::{
    CheckStatus, CollectionInfo, FieldIndexType, HybridSearchResult, ListPage, Payload,
    ScrubProgress, SparseSearchResult, SparseVector, StoreSearchHit, StoreSearchResult, StoreStats,
    StoredRecord, VerifyReport,
};

pub(crate) fn verify_report_to_py(py: Python<'_>, rep: &VerifyReport) -> PyResult<Py<PyAny>> {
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
                _ => return Err(value_err("unknown check status")),
            },
        )?;
        cd.set_item("detail", &c.detail)?;
        checks.append(cd)?;
    }
    d.set_item("checks", checks)?;
    Ok(d.into_any().unbind())
}

/// A hit's payload; `None` for a search without `with_payload`.
fn payload_to_py(py: Python<'_>, payload: Option<&Payload>) -> PyResult<Option<Py<PyAny>>> {
    payload.map(|p| object_to_py(py, p)).transpose()
}

pub(crate) fn hit_to_py_dict(py: Python<'_>, hit: &StoreSearchHit) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item(intern!(py, "id"), PyId(hit.id))?;
    d.set_item(intern!(py, "doc_id"), hit.doc_id.as_deref())?;
    d.set_item(intern!(py, "score"), hit.score)?;
    d.set_item(intern!(py, "raw_score"), hit.raw_score)?;
    d.set_item(
        intern!(py, "payload"),
        payload_to_py(py, hit.payload.as_ref())?,
    )?;
    Ok(d.into_any().unbind())
}

/// `{id, doc_id, payload}`.
pub(crate) fn record_to_py(py: Python<'_>, r: &StoredRecord) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item(intern!(py, "id"), PyId(r.id))?;
    d.set_item(intern!(py, "doc_id"), r.doc_id.as_deref())?;
    d.set_item(intern!(py, "payload"), object_to_py(py, &r.payload)?)?;
    Ok(d.into_any().unbind())
}

pub(crate) fn records_to_py(py: Python<'_>, recs: &[StoredRecord]) -> PyResult<Vec<Py<PyAny>>> {
    recs.iter().map(|r| record_to_py(py, r)).collect()
}

/// `SearchResult(hits, certificate)` of a dense search.
pub(crate) fn search_result_to_py(py: Python<'_>, res: StoreSearchResult) -> PyResult<Py<PyAny>> {
    let mut hits = Vec::with_capacity(res.hits.len());
    for hit in &res.hits {
        hits.push(hit_to_py_dict(py, hit)?);
    }
    let cert = Py::new(py, PySearchCertificate::from(res.cert))?;
    Ok(search_result_type(py)?.call1((hits, cert))?.unbind())
}

/// `SparseSearchResult(hits, stats)` of a sparse search.
pub(crate) fn sparse_result_to_py(py: Python<'_>, res: &SparseSearchResult) -> PyResult<Py<PyAny>> {
    let mut hits = Vec::with_capacity(res.hits.len());
    for h in &res.hits {
        let d = PyDict::new(py);
        d.set_item(intern!(py, "id"), PyId(h.id))?;
        d.set_item(intern!(py, "doc_id"), h.doc_id.as_deref())?;
        d.set_item(intern!(py, "score"), h.score)?;
        d.set_item(
            intern!(py, "payload"),
            payload_to_py(py, h.payload.as_ref())?,
        )?;
        hits.push(d.into_any().unbind());
    }
    let st = PyDict::new(py);
    st.set_item("postings_scored", res.stats.postings_scored)?;
    st.set_item("ties_beyond_k", res.stats.ties_beyond_k)?;
    Ok(sparse_result_type(py)?.call1((hits, st))?.unbind())
}

/// `HybridSearchResult(hits, certificate)` of a hybrid search, `postings_scored` on the certificate.
pub(crate) fn hybrid_result_to_py(py: Python<'_>, res: HybridSearchResult) -> PyResult<Py<PyAny>> {
    let mut hits = Vec::with_capacity(res.hits.len());
    for h in &res.hits {
        let d = PyDict::new(py);
        d.set_item(intern!(py, "id"), PyId(h.id))?;
        d.set_item(intern!(py, "doc_id"), h.doc_id.as_deref())?;
        d.set_item(intern!(py, "score"), h.score)?;
        d.set_item(intern!(py, "dense_score"), h.dense_score)?;
        d.set_item(intern!(py, "sparse_score"), h.sparse_score)?;
        d.set_item(
            intern!(py, "payload"),
            payload_to_py(py, h.payload.as_ref())?,
        )?;
        hits.push(d.into_any().unbind());
    }
    let mut cert = PySearchCertificate::from(res.cert);
    cert.postings_scored = Some(res.postings_scored);
    let cert = Py::new(py, cert)?;
    Ok(hybrid_result_type(py)?.call1((hits, cert))?.unbind())
}

/// `(indices, weights)` of a stored sparse row.
pub(crate) fn sparse_to_py(v: &SparseVector) -> (Vec<u32>, Vec<u16>) {
    (v.indices().to_vec(), v.weights().to_vec())
}

/// One `list_page` result; `dim` shapes the exported code matrix.
pub(crate) fn list_page_to_py(py: Python<'_>, page: ListPage, dim: usize) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    let records = PyList::empty(py);
    for r in &page.records {
        records.append(record_to_py(py, r)?)?;
    }
    d.set_item("records", records)?;
    match page.vectors {
        Some(vs) => {
            let n = vs.len();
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
    d.set_item("next", page.next.map(<(u64, u64)>::from))?;
    Ok(d.into_any().unbind())
}

/// `{field: kind}`.
pub(crate) fn payload_indexes_to_py(
    py: Python<'_>,
    schema: Vec<(String, FieldIndexType)>,
) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    for (field, kind) in schema {
        d.set_item(field, kind.as_str())?;
    }
    Ok(d.into_any().unbind())
}

pub(crate) fn stats_to_py(py: Python<'_>, st: &StoreStats) -> PyResult<Py<PyAny>> {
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
    d.set_item("maintenance_error", &st.maintenance_error)?;
    Ok(d.into_any().unbind())
}

pub(crate) fn info_to_py(py: Python<'_>, info: &CollectionInfo) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", &info.name)?;
    d.set_item("count", info.count)?;
    d.set_item("dim", info.dim)?;
    d.set_item("metric", info.metric.as_str())?;
    d.set_item("tombstones", info.tombstones)?;
    d.set_item("is_mmap", info.is_mmap)?;
    Ok(d.into_any().unbind())
}

pub(crate) fn scrub_to_py(py: Python<'_>, p: &ScrubProgress) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("gen_id", p.gen_id)?;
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
    let next = p.next.map(<(u64, u64, usize, usize)>::from);
    d.set_item("next", next)?;
    Ok(d.into_any().unbind())
}
