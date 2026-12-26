"""Rust identifier escaping, runtime helper templates, and exception maps."""

from __future__ import annotations

import math

from pyrs.ir import RUST_TYPE_NAMES

RUST_KEYWORDS = frozenset(
    {
        "as",
        "async",
        "await",
        "break",
        "const",
        "continue",
        "dyn",
        "else",
        "enum",
        "extern",
        "false",
        "fn",
        "for",
        "gen",
        "if",
        "impl",
        "in",
        "let",
        "loop",
        "match",
        "mod",
        "move",
        "mut",
        "pub",
        "ref",
        "return",
        "static",
        "struct",
        "trait",
        "true",
        "type",
        "unsafe",
        "use",
        "where",
        "while",
        "abstract",
        "become",
        "box",
        "do",
        "final",
        "macro",
        "override",
        "priv",
        "try",
        "typeof",
        "unsized",
        "virtual",
        "yield",
    }
)


def _rust_ident(name: str) -> str:
    if name in RUST_TYPE_NAMES:
        return f"{name}_"
    return f"r#{name}" if name in RUST_KEYWORDS else name


def _strip_outer_parens(code: str) -> str:
    """Remove redundant matching outermost parentheses (e.g., `(a < b)` -> `a < b`)."""
    while len(code) >= 2 and code[0] == "(" and code[-1] == ")":
        depth = 0
        matched_end = False
        in_string = False
        skip = False
        for idx, ch in enumerate(code):
            if skip:
                skip = False
            elif in_string and ch == "\\":
                skip = True
            elif ch == '"':
                in_string = not in_string
            elif in_string:
                continue
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    matched_end = idx == len(code) - 1
                    break
        if matched_end:
            code = code[1:-1]
        else:
            break
    return code


def _rust_str(value: str) -> str:
    """Quote `value` as a Rust `&str` literal."""
    out: list[str] = []
    for ch in value:
        if ch in '\\"':
            out.append("\\" + ch)
        elif ch.isprintable():
            out.append(ch)
        else:
            out.append(f"\\u{{{ord(ch):x}}}")
    return '"' + "".join(out) + '"'


def _rust_string_literal(value: str) -> str:
    return f"{_rust_str(value)}.to_string()"


def _rust_float_literal(value: float) -> str:
    if math.isnan(value):
        return "f64::NAN"
    if math.isinf(value):
        return "f64::INFINITY" if value > 0 else "f64::NEG_INFINITY"
    text = repr(float(value))
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}_f64"


# NumPy helpers depend on `ndarray`, which only array modules link against, so they are emitted
# inline instead of living in the runtime crate.
ARRAY_HELPER_DEFS: dict[str, str] = {
    "py_print": """\
    thread_local! {
        static PYTHON_ERROR: std::cell::RefCell<Option<pyo3::PyErr>> =
            const { std::cell::RefCell::new(None) };
    }

    /// The exception behind the most recent `CoreError::Python` on this thread.
    pub fn take_python_error() -> Option<pyo3::PyErr> {
        PYTHON_ERROR.with_borrow_mut(Option::take)
    }

    /// Write text through Python's own `print`, so that redirecting `sys.stdout` works.
    fn py_print(text: &str, flush: bool) -> Result<(), CoreError> {
        use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};
        pyo3::Python::attach(|py| {
            let options = PyDict::new(py);
            options.set_item("end", "")?;
            options.set_item("flush", flush)?;
            let print = pyo3::types::PyModule::import(py, "builtins")?.getattr("print")?;
            print.call((text,), Some(&options)).map(|_| ())
        })
        .map_err(|err: pyo3::PyErr| {
            let message = err.to_string();
            PYTHON_ERROR.set(Some(err));
            CoreError::Python(message)
        })
    }""",
    "py_arr1_get": """\
    #[inline]
    fn py_arr1_get<T: Copy>(a: ndarray::ArrayView1<'_, T>, idx: i64) -> Result<T, CoreError> {
        let len = a.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("array index out of range".to_string()));
        }
        Ok(a[norm as usize])
    }""",
    "py_arr1_set": """\
    #[inline]
    fn py_arr1_set<T>(
        mut a: ndarray::ArrayViewMut1<'_, T>,
        idx: i64,
        val: T,
    ) -> Result<(), CoreError> {
        let len = a.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("array assignment index out of range".to_string()));
        }
        a[norm as usize] = val;
        Ok(())
    }""",
    "py_arr2_get": """\
    #[inline]
    fn py_arr2_get<T: Copy>(
        a: ndarray::ArrayView2<'_, T>,
        i: i64,
        j: i64,
    ) -> Result<T, CoreError> {
        let (rows, cols) = (a.nrows() as i64, a.ncols() as i64);
        let ri = if i < 0 { i + rows } else { i };
        let cj = if j < 0 { j + cols } else { j };
        if ri < 0 || ri >= rows || cj < 0 || cj >= cols {
            return Err(CoreError::Index("2D array index out of range".to_string()));
        }
        Ok(a[[ri as usize, cj as usize]])
    }""",
    "py_arr2_set": """\
    #[inline]
    fn py_arr2_set<T>(
        mut a: ndarray::ArrayViewMut2<'_, T>,
        i: i64,
        j: i64,
        val: T,
    ) -> Result<(), CoreError> {
        let (rows, cols) = (a.nrows() as i64, a.ncols() as i64);
        let ri = if i < 0 { i + rows } else { i };
        let cj = if j < 0 { j + cols } else { j };
        if ri < 0 || ri >= rows || cj < 0 || cj >= cols {
            return Err(CoreError::Index("2D array assignment index out of range".to_string()));
        }
        a[[ri as usize, cj as usize]] = val;
        Ok(())
    }""",
}

# Builtin exception hierarchy between the raisable leaves and `Exception`.
EXC_PARENTS: dict[str, str] = {
    "IndexError": "LookupError",
    "KeyError": "LookupError",
    "ZeroDivisionError": "ArithmeticError",
    "OverflowError": "ArithmeticError",
    "NotImplementedError": "RuntimeError",
    "RecursionError": "RuntimeError",
}

EXC_TO_VARIANT: dict[str, str] = {
    "ZeroDivisionError": "ZeroDivision",
    "ValueError": "Value",
    "OverflowError": "Overflow",
    "IndexError": "Index",
    "KeyError": "Key",
    "TypeError": "Type",
    "RuntimeError": "Runtime",
    "RecursionError": "Recursion",
    "AssertionError": "Assertion",
    "NotImplementedError": "NotImplemented",
    "Exception": "Exception",
    "LookupError": "Lookup",
    "ArithmeticError": "Arithmetic",
}

EXC_TO_PYO3: dict[str, str] = {
    "Exception": "pyo3::exceptions::PyException",
    "ZeroDivisionError": "pyo3::exceptions::PyZeroDivisionError",
    "ValueError": "pyo3::exceptions::PyValueError",
    "OverflowError": "pyo3::exceptions::PyOverflowError",
    "IndexError": "pyo3::exceptions::PyIndexError",
    "KeyError": "pyo3::exceptions::PyKeyError",
    "TypeError": "pyo3::exceptions::PyTypeError",
    "RuntimeError": "pyo3::exceptions::PyRuntimeError",
    "RecursionError": "pyo3::exceptions::PyRecursionError",
    "AssertionError": "pyo3::exceptions::PyAssertionError",
    "NotImplementedError": "pyo3::exceptions::PyNotImplementedError",
    "LookupError": "pyo3::exceptions::PyLookupError",
    "ArithmeticError": "pyo3::exceptions::PyArithmeticError",
}
