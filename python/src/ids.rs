//! Record ids between Python and Rust.

use crate::errors::value_err;
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt, PyString};
use ultrafine_vec::{RecordId, Uuid};

/// A record id argument: an integer in `0..2**64`, a `uuid.UUID`, or either one's exact text.
#[derive(Clone, Copy)]
pub(crate) struct PyId(pub(crate) RecordId);

impl<'py> FromPyObject<'_, 'py> for PyId {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(s) = obj.cast::<PyString>() {
            let s = s.to_str()?;
            return s.parse().map(Self).map_err(|_| {
                value_err(format!(
                    "record id {s:?} is neither a hyphenated UUID nor a decimal below 2**64; map \
                     other names with record_id_from_name()"
                ))
            });
        }
        if let Ok(u) = obj.extract::<Uuid>() {
            return Ok(Self(u.into()));
        }
        if !obj.is_instance_of::<PyBool>() {
            match obj.extract::<u64>() {
                Ok(n) => return Ok(Self(n.into())),
                Err(e) if e.is_instance_of::<PyOverflowError>(obj.py()) => {
                    return Err(value_err(format!(
                        "record id {} is outside 0..2**64",
                        obj.str()?
                    )));
                }
                Err(_) => {}
            }
        }
        Err(PyTypeError::new_err(format!(
            "record id must be an int, uuid.UUID or str, not {}",
            obj.get_type().name()?
        )))
    }
}

impl<'py> IntoPyObject<'py> for PyId {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    /// `int` for a number, else `uuid.UUID`.
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self.0.as_uuid() {
            Some(u) => Ok(u.into_pyobject(py)?.into_any()),
            None => Ok(self.0.as_u64().into_pyobject(py)?.into_any()),
        }
    }
}

/// A record id argument and the object it came from, if [`PyId`] converts back to an equal
/// object of that type. Returning that object saves building a `uuid.UUID`.
pub(crate) struct GivenId {
    pub(crate) id: RecordId,
    pub(crate) obj: Option<Py<PyAny>>,
}

impl<'py> FromPyObject<'_, 'py> for GivenId {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let PyId(id) = obj.extract()?;
        // The nil UUID is the number 0, and other integer types convert back to `int`.
        let same = if id.as_uuid().is_some() {
            !obj.is_instance_of::<PyString>()
        } else {
            obj.is_exact_instance_of::<PyInt>()
        };
        Ok(Self {
            id,
            obj: same.then(|| obj.to_owned().unbind()),
        })
    }
}

/// `ids` for Python, reusing the object `given` for the same position.
pub(crate) fn returned_ids(
    py: Python<'_>,
    ids: Vec<RecordId>,
    given: Vec<Option<Py<PyAny>>>,
) -> PyResult<Vec<Py<PyAny>>> {
    ids.into_iter()
        .zip(given)
        .map(|(id, obj)| match obj {
            Some(obj) => Ok(obj),
            None => Ok(PyId(id).into_pyobject(py)?.unbind()),
        })
        .collect()
}

pub(crate) fn record_ids(ids: Vec<PyId>) -> Vec<RecordId> {
    ids.into_iter().map(|id| id.0).collect()
}

pub(crate) fn py_ids(ids: Vec<RecordId>) -> Vec<PyId> {
    ids.into_iter().map(PyId).collect()
}

#[doc = stub_doc!("record_id_from_name")]
#[pyfunction]
#[pyo3(signature = (name, /))]
pub(crate) fn record_id_from_name(name: &str) -> PyId {
    PyId(RecordId::from_name(name))
}
