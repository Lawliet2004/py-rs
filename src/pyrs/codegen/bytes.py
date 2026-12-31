"""Rust code for `bytes` and `bytearray`, see `_runtime/bytes.rs`."""

from __future__ import annotations

from typing import Any

from pyrs.ir import CallExpr

_FALLIBLE = frozenset("byte from_items zeros index has split join replace to_int of_int".split())

BYTES_SUPPORT = """\
    #[derive(PartialEq, Eq, Hash, Clone)]
    struct PyByteString(Vec<i64>);

    impl<'a, 'py> FromPyObject<'a, 'py> for PyByteString {
        type Error = PyErr;

        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            let found = ob.cast::<pyo3::types::PyBytes>()?;
            Ok(PyByteString(found.as_bytes().iter().map(|b| i64::from(*b)).collect()))
        }
    }

    impl<'py> IntoPyObject<'py> for PyByteString {
        type Target = pyo3::types::PyBytes;
        type Output = Bound<'py, pyo3::types::PyBytes>;
        type Error = std::convert::Infallible;

        fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
            Ok(pyo3::types::PyBytes::new(py, &core_impl::bytes::raw(&self.0)))
        }
    }

    #[derive(PartialEq, Eq, Hash, Clone)]
    struct PyByteList(Vec<i64>);

    impl<'a, 'py> FromPyObject<'a, 'py> for PyByteList {
        type Error = PyErr;

        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            let found = ob.cast::<pyo3::types::PyByteArray>()?;
            Ok(PyByteList(found.to_vec().into_iter().map(i64::from).collect()))
        }
    }

    impl<'py> IntoPyObject<'py> for PyByteList {
        type Target = pyo3::types::PyByteArray;
        type Output = Bound<'py, pyo3::types::PyByteArray>;
        type Error = std::convert::Infallible;

        fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
            Ok(pyo3::types::PyByteArray::new(py, &core_impl::bytes::raw(&self.0)))
        }
    }"""


class _BytesMixin:
    _emit_expr: Any
    _emit_ref_expr: Any
    _prop: Any
    _use_helper: Any
    _next_tmp: Any

    def _emit_bytes_op(self, expr: CallExpr, *, checked: bool) -> str:
        self._use_helper("bytes")
        name = expr.func_name.removeprefix("bytes:")
        args = ", ".join(
            self._emit_expr(a, checked=checked)
            if a.ty.is_copy
            else self._emit_ref_expr(a, checked=checked)
            for a in expr.args
        )
        if name == "decode":
            # Python itself reports what is wrong with the bytes.
            self._use_helper("python_error")
            call = self._use_helper("py_call_python")
            data = self._next_tmp("data")
            read = "|__v| Ok(pyo3::types::PyAnyMethods::extract::<String>(__v)?)"
            failed = f'{call}("codecs", "decode", (bytes::raw({data}), "utf-8"), {read})'
            return (
                f"{{ let {data}: &[i64] = {args}; match bytes::text({data}) "
                f"{{ Some(__s) => __s, None => {self._prop(failed)} }} }}"
            )
        code = f"bytes::{name}({args})"
        return self._prop(code) if name in _FALLIBLE else code
