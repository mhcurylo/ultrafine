//! `SearchCertificate` Python class.

use pyo3::prelude::*;
use ultrafine_vec::SearchCertificate as RustCert;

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
    pub boundary_empty: bool,
    #[pyo3(get)]
    pub tau: i64,
    #[pyo3(get)]
    pub sigma: i64,
    #[pyo3(get)]
    pub ties_beyond_k: usize,
    /// Sparse postings scored by `search_hybrid`; `None` for the dense searches.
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
