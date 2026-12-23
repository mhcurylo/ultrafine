//! Python exception types and the `UltrafineError` -> `PyErr` mapping.

use pyo3::exceptions::{PyFileExistsError, PyFileNotFoundError, PyOSError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyTuple, PyType};
use ultrafine_vec::UltrafineError;

pub(super) mod exc {
    pyo3::create_exception!(
        ultrafine_vec,
        UltrafineError,
        pyo3::exceptions::PyException,
        "Base class of every error raised by ultrafine-vec."
    );
}

/// Exception classes that multiply inherit from `UltrafineError` and a builtin.
/// `create_exception!` supports a single base only, so these are built with `type()`.
macro_rules! mixed_exception {
    ($cell:ident, $getter:ident, $name:literal, $builtin:literal, $doc:literal) => {
        static $cell: PyOnceLock<Py<PyType>> = PyOnceLock::new();

        pub(super) fn $getter(py: Python<'_>) -> PyResult<&Bound<'_, PyType>> {
            Ok($cell
                .get_or_try_init(py, || -> PyResult<Py<PyType>> {
                    let builtins = py.import("builtins")?;
                    let bases = PyTuple::new(
                        py,
                        [
                            py.get_type::<exc::UltrafineError>().into_any(),
                            builtins.getattr($builtin)?,
                        ],
                    )?;
                    let ns = PyDict::new(py);
                    ns.set_item("__module__", "ultrafine_vec")?;
                    ns.set_item("__doc__", $doc)?;
                    let ty = builtins.getattr("type")?.call1(($name, bases, ns))?;
                    Ok(ty.cast_into::<PyType>()?.unbind())
                })?
                .bind(py))
        }
    };
}

mixed_exception!(
    VALUE_ERROR_TY,
    ultrafine_value_error,
    "UltrafineValueError",
    "ValueError",
    "Invalid argument or data; also a `ValueError`."
);
mixed_exception!(
    INDEX_ERROR_TY,
    ultrafine_index_error,
    "UltrafineIndexError",
    "IndexError",
    "Document id out of range; also an `IndexError`."
);
mixed_exception!(
    LOCKED_ERROR_TY,
    store_locked_error,
    "StoreLockedError",
    "BlockingIOError",
    "Store directory is locked by another writer; also a `BlockingIOError`."
);
mixed_exception!(
    CLOSED_ERROR_TY,
    store_closed_error,
    "StoreClosedError",
    "ValueError",
    "A write to a closed store, or a read of a closed view; also a `ValueError`."
);
mixed_exception!(
    READONLY_ERROR_TY,
    read_only_store_error,
    "ReadOnlyStoreError",
    "PermissionError",
    "Mutation attempted on a read-only store; also a `PermissionError`."
);
mixed_exception!(
    POISONED_ERROR_TY,
    store_poisoned_error,
    "StorePoisonedError",
    "OSError",
    "An earlier WAL write, sync or checkpoint failed; reopen the store. Also an `OSError`."
);
mixed_exception!(
    CORRUPT_ERROR_TY,
    corrupt_index_error,
    "CorruptIndexError",
    "OSError",
    "Index or WAL data on disk is corrupt; also an `OSError`."
);

mixed_exception!(
    UNSUPPORTED_FORMAT_TY,
    unsupported_format_error,
    "UnsupportedFormatError",
    "OSError",
    "The store directory has another on-disk format version; also an `OSError`."
);

pub(super) fn raise(
    getter: for<'py> fn(Python<'py>) -> PyResult<&'py Bound<'py, PyType>>,
    msg: String,
) -> PyErr {
    Python::attach(|py| match getter(py) {
        Ok(ty) => PyErr::from_type(ty.clone(), msg),
        Err(e) => e,
    })
}

/// `ultrafine_vec.UltrafineValueError` (subclass of `ValueError`).
pub(crate) fn value_err(msg: impl Into<String>) -> PyErr {
    raise(ultrafine_value_error, msg.into())
}

/// Releases the GIL like `Python::detach`, but converts a panic in the closure
/// into `UltrafineError::Internal` instead of a `PanicException`.
/// `catch_unwind` costs nothing on the non-panicking path (table-based unwinding).
pub(super) trait DetachChecked {
    fn detach_checked<T, F>(self, f: F) -> Result<T, UltrafineError>
    where
        F: FnOnce() -> Result<T, UltrafineError> + Send,
        T: Send;

    fn detach_infallible<T, F>(self, f: F) -> PyResult<T>
    where
        F: FnOnce() -> T + Send,
        T: Send;
}

pub(super) fn panic_to_error(payload: Box<dyn std::any::Any + Send>) -> UltrafineError {
    let msg = payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_owned());
    UltrafineError::Internal(msg)
}

impl DetachChecked for Python<'_> {
    fn detach_checked<T, F>(self, f: F) -> Result<T, UltrafineError>
    where
        F: FnOnce() -> Result<T, UltrafineError> + Send,
        T: Send,
    {
        self.detach(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                .unwrap_or_else(|p| Err(panic_to_error(p)))
        })
    }

    fn detach_infallible<T, F>(self, f: F) -> PyResult<T>
    where
        F: FnOnce() -> T + Send,
        T: Send,
    {
        self.detach(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)))
            .map_err(|p| to_py_err(panic_to_error(p)))
    }
}

pub(crate) fn to_py_err(err: UltrafineError) -> PyErr {
    use UltrafineError as E;
    let msg = err.to_string();
    match err {
        E::InvalidDim { .. }
        | E::DimMismatch { .. }
        | E::NonFiniteVector { .. }
        | E::InvalidParameter(_)
        | E::NormOutOfRange { .. }
        | E::BufferLengthMismatch { .. }
        | E::MaskLengthMismatch { .. }
        | E::DuplicateAllowedId { .. }
        | E::FilterError(_)
        | E::CollectionError(_) => value_err(msg),
        E::OutOfBoundsId { .. } => raise(ultrafine_index_error, msg),
        E::StoreLocked { .. } => raise(store_locked_error, msg),
        E::StoreClosed { .. } => raise(store_closed_error, msg),
        E::ReadOnlyStore { .. } => raise(read_only_store_error, msg),
        E::CorruptIndex(_) | E::CorruptWal(_) => raise(corrupt_index_error, msg),
        E::UnsupportedFormat { .. } => raise(unsupported_format_error, msg),
        E::StorePoisoned { .. } => raise(store_poisoned_error, msg),
        E::Internal(_) => PyErr::new::<exc::UltrafineError, _>(msg),
        E::Io(e) => match (e.raw_os_error(), e.kind()) {
            (Some(code), _) => PyOSError::new_err((code, e.to_string())),
            (None, std::io::ErrorKind::AlreadyExists) => PyFileExistsError::new_err(e.to_string()),
            (None, std::io::ErrorKind::NotFound) => PyFileNotFoundError::new_err(e.to_string()),
            (None, _) => PyOSError::new_err(e.to_string()),
        },
        _ => PyErr::new::<exc::UltrafineError, _>(msg),
    }
}
