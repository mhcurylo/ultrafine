//! Python <-> Rust value conversion helpers.

use crate::errors::{to_py_err, value_err};
use numpy::ndarray::{Dimension, Ix1, Ix2};
use numpy::{
    PyArrayDescrMethods, PyReadonlyArray, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PyMapping, PyMemoryView, PyString,
};
use serde_json::{Map, Number, Value};
use std::collections::BTreeMap;
use std::str::FromStr;
use ultrafine_vec::{
    FilterExpr, FsyncPolicy, MAX_PAYLOAD_DEPTH, Payload, TiePolicy, UltrafineError, widen_f32,
};

/// Nested containers of a filter given as a mapping: what `serde_json` parses of one given as a
/// string.
const MAX_FILTER_DEPTH: usize = 127;

/// Records per sync of `fsync_policy="batched"` when `fsync_batch_size` is not given.
const DEFAULT_FSYNC_BATCH_SIZE: usize = 64;

/// The option `s` names, spelled as `Display` writes it: `UltrafineValueError` for an unknown name
/// and for the other spellings `FromStr` takes.
pub(super) fn named<T>(s: &str) -> PyResult<T>
where
    T: FromStr<Err = UltrafineError> + ToString,
{
    let v = s.parse::<T>().map_err(to_py_err)?;
    let name = v.to_string();
    if name == s {
        Ok(v)
    } else {
        Err(value_err(format!("unknown name {s:?}, use {name:?}")))
    }
}

pub(super) fn parse_fsync_policy(
    fsync_policy: &str,
    fsync_batch_size: Option<usize>,
    fsync_batch_ms: Option<u64>,
) -> PyResult<FsyncPolicy> {
    if fsync_policy == "batched" {
        let max_ops = fsync_batch_size.unwrap_or(DEFAULT_FSYNC_BATCH_SIZE);
        if max_ops == 0 {
            return Err(value_err(
                "fsync_batch_size must be >= 1 for batched policy",
            ));
        }
        return Ok(FsyncPolicy::Batched {
            max_ops,
            max_ms: fsync_batch_ms,
        });
    }
    let policy = match fsync_policy {
        "every_op" => FsyncPolicy::EveryOp,
        "group_commit" => FsyncPolicy::GroupCommit,
        "none" => FsyncPolicy::None,
        _ => {
            return Err(value_err(format!(
                "unknown fsync_policy {fsync_policy:?}, use \"every_op\", \"group_commit\", \
                 \"batched\" (with fsync_batch_size and fsync_batch_ms) or \"none\""
            )));
        }
    };
    if fsync_batch_size.is_some() || fsync_batch_ms.is_some() {
        return Err(value_err(format!(
            "fsync_batch_size and fsync_batch_ms need fsync_policy=\"batched\", not \
             {fsync_policy:?}"
        )));
    }
    Ok(policy)
}

/// What happens to the hits tied with the `k`-th.
pub(super) fn tie_policy(with_ties: bool, max_results: Option<usize>) -> PyResult<TiePolicy> {
    match (with_ties, max_results) {
        (false, None) => Ok(TiePolicy::Cut),
        (true, None) => Ok(TiePolicy::IncludeAll),
        (true, Some(m)) => Ok(TiePolicy::IncludeUpTo(m)),
        (false, Some(_)) => Err(value_err(
            "max_results requires with_ties=True (without ties the cap is k)",
        )),
    }
}

/// `bytes`, `bytearray` or `memoryview`: sequences of integers to Python, never meant as one here.
fn is_binary(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
        || obj.is_instance_of::<PyMemoryView>()
}

fn reject_bool_or_binary(obj: &Bound<'_, PyAny>) -> PyResult<()> {
    if obj.is_instance_of::<PyBool>() || is_binary(obj) {
        return Err(PyTypeError::new_err(format!(
            "expected a number, not {}",
            obj.get_type().name()?
        )));
    }
    Ok(())
}

fn extract_scalar<'py, T: FromPyObjectOwned<'py>>(obj: &Bound<'py, PyAny>) -> PyResult<T> {
    reject_bool_or_binary(obj)?;
    T::extract(obj.as_borrowed()).map_err(|e| {
        let e: PyErr = e.into();
        if !e.is_instance_of::<PyOverflowError>(obj.py()) {
            return e;
        }
        match obj.cast::<PyInt>().ok().and_then(|n| n.str().ok()) {
            Some(n) => value_err(format!("{n} is out of range for this argument")),
            None => value_err("a number is out of range for this argument"),
        }
    })
}

/// Recursive `from_py_with` extractor for numeric arguments and containers of them.
pub(super) trait FromPyArg<'py>: Sized {
    fn from_py_arg(obj: &Bound<'py, PyAny>) -> PyResult<Self>;
}

macro_rules! impl_scalar_arg {
    ($($t:ty),+ $(,)?) => {
        $(
            impl<'py> FromPyArg<'py> for $t {
                fn from_py_arg(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
                    extract_scalar(obj)
                }
            }
        )+
    };
}

impl_scalar_arg!(usize, u32, u64, f32, f64);

impl<'py, T: FromPyArg<'py>> FromPyArg<'py> for Option<T> {
    fn from_py_arg(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if obj.is_none() {
            return Ok(None);
        }
        T::from_py_arg(obj).map(Some)
    }
}

impl<'py, T: FromPyArg<'py>> FromPyArg<'py> for Vec<T> {
    fn from_py_arg(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        reject_bool_or_binary(obj)?;
        if obj
            .cast::<PyUntypedArray>()
            .is_ok_and(|a| a.dtype().is_equiv_to(&numpy::dtype::<bool>(obj.py())))
        {
            return Err(PyTypeError::new_err(
                "expected numeric values, not a bool array",
            ));
        }
        let items: Vec<Bound<'py, PyAny>> = obj.extract()?;
        items.iter().map(T::from_py_arg).collect()
    }
}

impl<'py, A: FromPyArg<'py>, B: FromPyArg<'py>> FromPyArg<'py> for (A, B) {
    fn from_py_arg(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        reject_bool_or_binary(obj)?;
        let (a, b): (Bound<'py, PyAny>, Bound<'py, PyAny>) = obj.extract()?;
        Ok((A::from_py_arg(&a)?, B::from_py_arg(&b)?))
    }
}

impl<'py, A: FromPyArg<'py>, B: FromPyArg<'py>, C: FromPyArg<'py>, D: FromPyArg<'py>> FromPyArg<'py>
    for (A, B, C, D)
{
    fn from_py_arg(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        reject_bool_or_binary(obj)?;
        let (a, b, c, d): (
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
        ) = obj.extract()?;
        Ok((
            A::from_py_arg(&a)?,
            B::from_py_arg(&b)?,
            C::from_py_arg(&c)?,
            D::from_py_arg(&d)?,
        ))
    }
}

/// `from_py_with` of every argument that holds a number (or container of numbers): `TypeError`
/// for a `bool` or binary data at any nesting level, and `UltrafineValueError` in place of
/// `OverflowError` for a number the Rust type cannot hold.
pub(super) fn arg<'py, T: FromPyArg<'py>>(obj: &Bound<'py, PyAny>) -> PyResult<T> {
    T::from_py_arg(obj)
}

/// A payload or payload patch: any mapping; `TypeError` for anything else.
pub(super) fn object_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Payload> {
    if !is_mapping(obj) {
        return Err(PyTypeError::new_err(format!(
            "a payload must be a dict or another mapping, not {}",
            obj.get_type().name()?
        )));
    }
    Payload::try_from(py_to_json(obj, MAX_PAYLOAD_DEPTH)?).map_err(to_py_err)
}

fn is_mapping(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyDict>().is_ok() || obj.cast::<PyMapping>().is_ok()
}

/// `obj` as JSON; `UltrafineValueError` if more than `depth` containers enclose one another in it.
/// Recurses at most `depth` deep, also into a list that contains itself.
fn py_to_json(obj: &Bound<'_, PyAny>, depth: usize) -> PyResult<Value> {
    let inner = |item: &Bound<'_, PyAny>| match depth.checked_sub(1) {
        Some(left) => py_to_json(item, left),
        None => Err(value_err(format!(
            "nested too deeply: a payload may nest at most {MAX_PAYLOAD_DEPTH} containers, itself \
             included, and a filter {MAX_FILTER_DEPTH}"
        ))),
    };
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.cast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if let Ok(i) = obj.cast::<PyInt>() {
        if let Ok(v) = i.extract::<i64>() {
            return Ok(Value::Number(Number::from(v)));
        }
        let v = i
            .extract::<u64>()
            .map_err(|_| value_err("an integer in JSON must lie in -2**63..2**64"))?;
        return Ok(Value::Number(Number::from(v)));
    }
    if let Ok(f) = obj.cast::<PyFloat>() {
        let v = f.value();
        let n = Number::from_f64(v)
            .ok_or_else(|| value_err("non-finite float (NaN/Inf) not allowed in JSON payload"))?;
        return Ok(Value::Number(n));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Value::String(s.to_str()?.to_string()));
    }
    if let Ok(list) = obj.cast::<PyList>() {
        let mut arr = Vec::with_capacity(list.len());
        for item in list.iter() {
            arr.push(inner(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut map = Map::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let ks = k.extract::<String>()?;
            map.insert(ks, inner(&v)?);
        }
        return Ok(Value::Object(map));
    }
    if let Ok(mapping) = obj.cast::<PyMapping>() {
        let items = mapping.items()?;
        let mut map = Map::with_capacity(items.len());
        for item in items.iter() {
            let (k, v): (String, Bound<'_, PyAny>) = item.extract()?;
            map.insert(k, inner(&v)?);
        }
        return Ok(Value::Object(map));
    }
    if is_binary(obj) {
        return Err(PyTypeError::new_err(format!(
            "{} is not a JSON value; decode it to a str or pass a list of integers",
            obj.get_type().name()?
        )));
    }
    if let Ok(seq) = obj.extract::<Vec<Bound<'_, PyAny>>>() {
        let mut arr = Vec::with_capacity(seq.len());
        for item in seq {
            arr.push(inner(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    Err(value_err(format!(
        "unsupported metadata value type: {}",
        obj.get_type().name()?
    )))
}

pub(super) fn object_to_py(py: Python<'_>, map: &Map<String, Value>) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    for (k, v) in map {
        dict.set_item(k, json_to_py(py, v)?)?;
    }
    Ok(dict.into_any().unbind())
}

fn json_to_py(py: Python<'_>, val: &Value) -> PyResult<Py<PyAny>> {
    match val {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else {
                let f = n.as_f64().unwrap_or(0.0);
                Ok(f.into_pyobject(py)?.into_any().unbind())
            }
        }
        Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => object_to_py(py, map),
    }
}

/// A `float32` or `float64` NumPy array; `TypeError` for anything else.
pub(super) enum FloatArray<'py, D: Dimension> {
    F32(PyReadonlyArray<'py, f32, D>),
    F64(PyReadonlyArray<'py, f64, D>),
}

impl<D: Dimension> FloatArray<'_, D> {
    pub(super) fn shape(&self) -> &[usize] {
        match self {
            Self::F32(a) => a.shape(),
            Self::F64(a) => a.shape(),
        }
    }
}

impl<'py, D: Dimension + 'static> FromPyObject<'_, 'py> for FloatArray<'py, D> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(a) = obj.extract() {
            return Ok(Self::F32(a));
        }
        if let Ok(a) = obj.extract() {
            return Ok(Self::F64(a));
        }
        let want = D::NDIM.map_or_else(String::new, |n| format!("{n}-D "));
        Err(PyTypeError::new_err(match obj.cast::<PyUntypedArray>() {
            Ok(a) => format!(
                "expected a {want}float32 or float64 array, not a {}-D {} array",
                a.ndim(),
                a.dtype()
            ),
            Err(_) => format!(
                "expected a {want}float32 or float64 array, not {}",
                obj.get_type().name()?
            ),
        }))
    }
}

/// A 1-D `float32` / `float64` array (contiguous) or a sequence of numbers.
pub(super) fn extract_vector_f32_or_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if !obj.is_instance_of::<PyUntypedArray>() {
        return arg(obj);
    }
    Ok(match obj.extract::<FloatArray<'_, Ix1>>()? {
        FloatArray::F32(a) => {
            let s = c_slice(&a, "query/vector")?;
            s.iter().map(|&x| widen_f32(x)).collect()
        }
        FloatArray::F64(a) => c_slice(&a, "query/vector")?.to_vec(),
    })
}

/// A row-major batch of `n` rows of width `dim` (`data.len() == n * dim`).
pub(super) struct Rows<T> {
    pub(super) data: Vec<T>,
    pub(super) n: usize,
    pub(super) dim: usize,
}

impl<T: Copy> Rows<T> {
    /// One owned vector per row.
    pub(super) fn into_rows(self) -> Vec<Vec<T>> {
        if self.dim == 0 {
            return vec![Vec::new(); self.n];
        }
        self.data
            .chunks_exact(self.dim)
            .map(<[T]>::to_vec)
            .collect()
    }
}

pub(super) enum Vectors2D {
    F32(Rows<f32>),
    F64(Rows<f64>),
}

impl Vectors2D {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::F32(r) => r.n,
            Self::F64(r) => r.n,
        }
    }

    pub(super) fn dim(&self) -> usize {
        match self {
            Self::F32(r) => r.dim,
            Self::F64(r) => r.dim,
        }
    }
}

/// The values of `arr` in row-major order; `UltrafineValueError` naming the array as `what` unless
/// they are laid out that way. `as_slice` alone also takes a Fortran-ordered matrix, in column order.
pub(super) fn c_slice<'a, T: numpy::Element, D: Dimension>(
    arr: &'a PyReadonlyArray<'_, T, D>,
    what: &str,
) -> PyResult<&'a [T]> {
    let refused = || {
        value_err(format!(
            "{what} must be C-contiguous: use np.ascontiguousarray"
        ))
    };
    if !arr.is_c_contiguous() {
        return Err(refused());
    }
    arr.as_slice().map_err(|_| refused())
}

fn extract_rows_contiguous<T: Copy + numpy::Element>(
    arr: &PyReadonlyArray2<'_, T>,
) -> PyResult<Rows<T>> {
    let shape = arr.shape();
    let s = c_slice(arr, "vectors")?;
    Ok(Rows {
        data: s.to_vec(),
        n: shape[0],
        dim: shape[1],
    })
}

/// A 2-D `float32` / `float64` array (C-contiguous) or a sequence of equal-length vectors, each as
/// [`extract_vector_f32_or_f64`] takes it; `DimMismatch` for rows of different lengths.
pub(super) fn extract_vectors_2d(obj: &Bound<'_, PyAny>) -> PyResult<Vectors2D> {
    if obj.is_instance_of::<PyUntypedArray>() {
        return Ok(match obj.extract::<FloatArray<'_, Ix2>>()? {
            FloatArray::F32(a) => Vectors2D::F32(extract_rows_contiguous(&a)?),
            FloatArray::F64(a) => Vectors2D::F64(extract_rows_contiguous(&a)?),
        });
    }
    reject_bool_or_binary(obj)?;
    let rows = obj
        .extract::<Vec<Bound<'_, PyAny>>>()?
        .iter()
        .map(extract_vector_f32_or_f64)
        .collect::<PyResult<Vec<_>>>()?;
    let dim = rows.first().map_or(0, Vec::len);
    if let Some(bad) = rows.iter().find(|r| r.len() != dim) {
        return Err(to_py_err(UltrafineError::DimMismatch {
            expected: dim,
            got: bad.len(),
        }));
    }
    Ok(Vectors2D::F64(Rows {
        n: rows.len(),
        data: rows.concat(),
        dim,
    }))
}

/// Per-row payloads (`None` entries and a missing list become `{}`), length-checked against `n`.
pub(super) fn payloads_from_py(
    payloads: Option<Vec<Option<Bound<'_, PyAny>>>>,
    n: usize,
) -> PyResult<Vec<Payload>> {
    let Some(list) = payloads else {
        return Ok(vec![Payload::new(); n]);
    };
    if list.len() != n {
        return Err(value_err(format!(
            "payloads length ({}) != vectors length ({n})",
            list.len()
        )));
    }
    list.iter()
        .map(|item| {
            item.as_ref()
                .map_or_else(|| Ok(Payload::new()), object_to_json)
        })
        .collect()
}

/// A filter given as `None`, a JSON string, or a mapping of the same shape.
///
/// `UltrafineValueError` (`FilterError`) when it does not parse; `TypeError` for any other type.
pub(super) fn parse_filter(filter: Option<&Bound<'_, PyAny>>) -> PyResult<Option<FilterExpr>> {
    let Some(obj) = filter.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    if let Ok(s) = obj.cast::<PyString>() {
        return FilterExpr::from_json(s.to_str()?)
            .map(Some)
            .map_err(to_py_err);
    }
    if !is_mapping(obj) {
        return Err(PyTypeError::new_err(format!(
            "filter must be a dict, a JSON string or None, not {}",
            obj.get_type().name()?
        )));
    }
    serde_json::from_value(py_to_json(obj, MAX_FILTER_DEPTH)?)
        .map(Some)
        .map_err(|e| to_py_err(UltrafineError::FilterError(e.to_string())))
}

/// A `Mapping[str, str]`; `TypeError` for anything else.
pub(super) fn string_map(obj: &Bound<'_, PyAny>) -> PyResult<BTreeMap<String, String>> {
    obj.cast::<PyMapping>()?
        .items()?
        .iter()
        .map(|item| item.extract())
        .collect()
}
