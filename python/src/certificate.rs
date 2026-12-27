//! `SearchCertificate` Python class.

use pyo3::prelude::*;
use ultrafine_vec::SearchCertificate as RustCert;

#[doc = stub_doc!("SearchCertificate")]
#[pyclass(name = "SearchCertificate", module = "ultrafine_vec", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PySearchCertificate {
    #[doc = stub_doc!("SearchCertificate.k")]
    #[pyo3(get)]
    pub k: usize,
    #[doc = stub_doc!("SearchCertificate.total_docs")]
    #[pyo3(get)]
    pub total_docs: usize,
    #[doc = stub_doc!("SearchCertificate.sure_winners_count")]
    #[pyo3(get)]
    pub sure_winners_count: usize,
    #[doc = stub_doc!("SearchCertificate.boundary_rescore_count")]
    #[pyo3(get)]
    pub boundary_rescore_count: usize,
    #[doc = stub_doc!("SearchCertificate.exact_reads_performed")]
    #[pyo3(get)]
    pub exact_reads_performed: usize,
    #[doc = stub_doc!("SearchCertificate.pruned_count")]
    #[pyo3(get)]
    pub pruned_count: usize,
    #[doc = stub_doc!("SearchCertificate.boundary_empty")]
    #[pyo3(get)]
    pub boundary_empty: bool,
    #[doc = stub_doc!("SearchCertificate.tau")]
    #[pyo3(get)]
    pub tau: i64,
    #[doc = stub_doc!("SearchCertificate.sigma")]
    #[pyo3(get)]
    pub sigma: i64,
    #[doc = stub_doc!("SearchCertificate.ties_beyond_k")]
    #[pyo3(get)]
    pub ties_beyond_k: usize,
    #[doc = stub_doc!("SearchCertificate.postings_scored")]
    #[pyo3(get)]
    pub postings_scored: Option<usize>,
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
            boundary_empty: c.boundary_empty,
            tau: c.tau,
            sigma: c.sigma,
            ties_beyond_k: c.ties_beyond_k,
            postings_scored: None,
        }
    }
}

/// The fields of a [`PySearchCertificate`] in declaration order, as pickled.
type Fields = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    bool,
    i64,
    i64,
    usize,
    Option<usize>,
);

#[doc = stub_doc!("_restore_certificate")]
#[pyfunction]
#[pyo3(signature = (fields, /))]
pub(crate) fn _restore_certificate(fields: Fields) -> PySearchCertificate {
    let (
        k,
        total_docs,
        sure_winners_count,
        boundary_rescore_count,
        exact_reads_performed,
        pruned_count,
        boundary_empty,
        tau,
        sigma,
        ties_beyond_k,
        postings_scored,
    ) = fields;
    PySearchCertificate {
        k,
        total_docs,
        sure_winners_count,
        boundary_rescore_count,
        exact_reads_performed,
        pruned_count,
        boundary_empty,
        tau,
        sigma,
        ties_beyond_k,
        postings_scored,
    }
}

#[pymethods]
impl PySearchCertificate {
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Fields,))> {
        let restore = py
            .import("ultrafine_vec._native")?
            .getattr("_restore_certificate")?;
        let fields = (
            self.k,
            self.total_docs,
            self.sure_winners_count,
            self.boundary_rescore_count,
            self.exact_reads_performed,
            self.pruned_count,
            self.boundary_empty,
            self.tau,
            self.sigma,
            self.ties_beyond_k,
            self.postings_scored,
        );
        Ok((restore, (fields,)))
    }

    #[doc = stub_doc!("SearchCertificate.pruning_rate")]
    #[getter]
    fn pruning_rate(&self) -> f64 {
        if self.total_docs == 0 {
            1.0
        } else {
            self.pruned_count as f64 / self.total_docs as f64
        }
    }

    #[doc = stub_doc!("SearchCertificate.exact_read_savings")]
    #[getter]
    fn exact_read_savings(&self) -> f64 {
        if self.total_docs == 0 {
            1.0
        } else {
            1.0 - (self.exact_reads_performed as f64 / self.total_docs as f64)
        }
    }

    fn __repr__(&self) -> String {
        let postings = self
            .postings_scored
            .map_or(String::new(), |n| format!(", postings_scored={n}"));
        format!(
            "SearchCertificate(k={}, total={}, sure_winners={}, boundary={}, exact_reads={}, pruned={} [{:.2}%], boundary_empty={}, ties_beyond_k={}{postings})",
            self.k,
            self.total_docs,
            self.sure_winners_count,
            self.boundary_rescore_count,
            self.exact_reads_performed,
            self.pruned_count,
            self.pruning_rate() * 100.0,
            self.boundary_empty,
            self.ties_beyond_k
        )
    }
}
