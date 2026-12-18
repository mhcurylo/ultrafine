//! Python <-> Rust value conversion helpers.

use crate::errors::{to_py_err, value_err};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};
use serde_json::{Map, Number, Value};
use ultrafine_vec::FilterExpr;
use ultrafine_vec::widen_f32;
use ultrafine_vec::{CheckStatus, StoreSearchHit, VerifyReport};
use ultrafine_vec::{FsyncPolicy, StoreConfig};

pub(super) fn verify_report_to_py(py: Python<'_>, rep: &VerifyReport) -> PyResult<Py<PyAny>> {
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
            },
        )?;
        cd.set_item("detail", &c.detail)?;
        checks.append(cd)?;
    }
    d.set_item("checks", checks)?;
    Ok(d.into_any().unbind())
}

pub(super) fn build_store_config(
    fsync_policy: &str,
    fsync_batch_size: usize,
    fsync_batch_ms: Option<u64>,
    wal_max_bytes: u64,
    wal_max_ops: usize,
    auto_compact_tombstone_ratio: Option<f64>,
    sparse_scale: Option<u32>,
) -> PyResult<StoreConfig> {
    let policy = FsyncPolicy::from_str_name(fsync_policy, fsync_batch_size, fsync_batch_ms)
        .map_err(to_py_err)?;
    let mut cfg = StoreConfig::default()
        .with_fsync_policy(policy)
        .with_wal_max_bytes(wal_max_bytes)
        .with_wal_max_ops(wal_max_ops);
    if let Some(ratio) = auto_compact_tombstone_ratio {
        cfg = cfg.with_auto_compact(ratio);
    }
    if let Some(scale) = sparse_scale {
        cfg = cfg.with_sparse_scale(scale);
    }
    cfg.validate().map_err(to_py_err)?;
    Ok(cfg)
}

pub(super) fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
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
        let v = i.extract::<u64>()?;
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
            arr.push(py_to_json(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut map = Map::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let ks = k.extract::<String>()?;
            map.insert(ks, py_to_json(&v)?);
        }
        return Ok(Value::Object(map));
    }
    if let Ok(seq) = obj.extract::<Vec<Bound<'_, PyAny>>>() {
        let mut arr = Vec::with_capacity(seq.len());
        for item in seq {
            arr.push(py_to_json(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    Err(value_err(format!(
        "unsupported metadata value type: {}",
        obj.get_type().name()?
    )))
}

pub(super) fn json_to_py(py: Python<'_>, val: &Value) -> PyResult<Py<PyAny>> {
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
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

pub(super) fn extract_vector_f32_or_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        let s = arr
            .as_slice()
            .map_err(|_| value_err("query/vector must be contiguous"))?;
        return Ok(s.iter().map(|&x| widen_f32(x)).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let s = arr
            .as_slice()
            .map_err(|_| value_err("query/vector must be contiguous"))?;
        return Ok(s.to_vec());
    }
    obj.extract::<Vec<f64>>()
}

pub(super) enum Vectors2D {
    F32(Vec<Vec<f32>>),
    F64(Vec<Vec<f64>>),
}

impl Vectors2D {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }
}

fn extract_rows_contiguous<T: Copy + numpy::Element>(
    arr: &PyReadonlyArray2<'_, T>,
    err_msg: &str,
) -> PyResult<Vec<Vec<T>>> {
    let shape = arr.shape();
    let n = shape[0];
    let d = shape[1];
    let s = arr.as_slice().map_err(|_| value_err(err_msg))?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(s[i * d..(i + 1) * d].to_vec());
    }
    Ok(out)
}

pub(super) fn extract_vectors_2d(obj: &Bound<'_, PyAny>) -> PyResult<Vectors2D> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        return Ok(Vectors2D::F32(extract_rows_contiguous(
            &arr,
            "vectors must be C-contiguous float32",
        )?));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        return Ok(Vectors2D::F64(extract_rows_contiguous(
            &arr,
            "vectors must be C-contiguous float64",
        )?));
    }
    let rows = obj.extract::<Vec<Vec<f64>>>()?;
    Ok(Vectors2D::F64(rows))
}

pub(super) fn hit_to_py_dict(py: Python<'_>, hit: &StoreSearchHit) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("id", &hit.id)?;
    d.set_item("doc_id", hit.doc_id.as_deref())?;
    d.set_item("score", hit.score)?;
    d.set_item("raw_score", hit.raw_score)?;
    d.set_item("payload", json_to_py(py, &hit.payload)?)?;
    Ok(d.into_any().unbind())
}

/// Per-row payloads (`None` entries and a missing list become `{}`), length-checked against `n`.
pub(super) fn payloads_from_py(
    payloads: Option<&Bound<'_, PyList>>,
    n: usize,
) -> PyResult<Vec<Value>> {
    let Some(list) = payloads else {
        return Ok(vec![Value::Object(Map::new()); n]);
    };
    if list.len() != n {
        return Err(value_err(format!(
            "payloads length ({}) != vectors length ({n})",
            list.len()
        )));
    }
    list.iter()
        .map(|item| {
            if item.is_none() {
                Ok(Value::Object(Map::new()))
            } else {
                py_to_json(&item)
            }
        })
        .collect()
}

pub(super) fn parse_filter_opt(filter_json: Option<&str>) -> PyResult<Option<FilterExpr>> {
    match filter_json {
        Some(s) => Ok(Some(FilterExpr::from_json(s).map_err(to_py_err)?)),
        None => Ok(None),
    }
}
