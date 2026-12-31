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


# Functions that generated code calls or defines. The user's functions of such a name get
# another one in Rust.
SUPPORT_FUNCTIONS = frozenset(
    {
        "py", "drop", "map_err", "check_distinct", "fill_set", "inexact", "kept_order", "mismatch",
        "reaches", "set_parts", "set_table", "write_rows", "np_call", "python_error",
        "python_error_is", "take_python_error", "hash_unordered", "set_python_version",
        "take_interrupt",
    }
)  # fmt: skip


def _rust_ident(name: str) -> str:
    if name == "self":
        return "__self"
    if name in RUST_TYPE_NAMES:
        return f"{name}_"
    return f"r#{name}" if name in RUST_KEYWORDS else name


def _rust_char(char: str) -> str:
    """The Rust literal of one character."""
    if char.isascii() and char.isprintable() and char not in "'\\":
        return f"'{char}'"
    return f"'\\u{{{ord(char):x}}}'"


_STEPS = "__pyrs_steps"  # those that loops may take before they look for signals
_STACK = "__pyrs_stack"


def _deep_ident(name: str) -> str:
    """The version of a recursive function that also takes the `PyStack` of its caller."""
    return f"__pyrs_deep_{name}"


def _function_ident(name: str) -> str:
    if name in SUPPORT_FUNCTIONS or name.startswith("py_"):
        return f"{name}_"
    return _rust_ident(name)


def _mut(name: str, changes: bool) -> str:
    return "mut " if changes and name != "_" else ""


def _const_ident(name: str) -> str:
    """A name of its own: in Rust, `let n` does not hide a constant `n`."""
    return f"C_{name}"


def _is_tuple(code: str) -> bool:
    """Whether the outermost parentheses may be those of a tuple."""
    depth = 0
    in_string = skip = False
    for ch in code if code.startswith("(") else "":
        if skip:
            skip = False
        elif in_string:
            skip = ch == "\\"
            in_string = ch != '"'
        elif ch == '"':
            in_string = True
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 1:
            return True
    return False


def _strip_outer_parens(code: str) -> str:
    """Remove redundant matching outermost parentheses (e.g., `(a < b)` -> `a < b`)."""
    if _is_tuple(code):
        return code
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


# `tuple[T, ...]` is a list in compiled code and becomes a tuple again for Python.
ARRAY_VALUE_SUPPORT = """\
    /// An array inside of another value; Python always gets, and gives, a copy.
    #[derive(Clone)]
    struct PyArrayValue<A>(A);

    impl<'py, T, D> pyo3::IntoPyObject<'py> for PyArrayValue<ndarray::Array<T, D>>
    where
        T: numpy::Element,
        D: ndarray::Dimension,
    {
        type Target = numpy::PyArray<T, D>;
        type Output = pyo3::Bound<'py, Self::Target>;
        type Error = std::convert::Infallible;

        fn into_pyobject(self, py: pyo3::Python<'py>) -> Result<Self::Output, Self::Error> {
            Ok(numpy::IntoPyArray::into_pyarray(self.0, py))
        }
    }

    impl<'a, 'py, T, D> pyo3::FromPyObject<'a, 'py> for PyArrayValue<ndarray::Array<T, D>>
    where
        T: numpy::Element + Clone,
        D: ndarray::Dimension + 'static,
    {
        type Error = pyo3::PyErr;

        fn extract(value: pyo3::Borrowed<'a, 'py, pyo3::PyAny>) -> Result<Self, Self::Error> {
            let found = value.extract::<numpy::PyReadonlyArray<'py, T, D>>()?;
            Ok(PyArrayValue(found.as_array().to_owned()))
        }
    }"""

FROZEN_SET_SUPPORT = """\
    #[derive(PartialEq, Eq, Clone)]
    struct PyFrozenValue<T: Eq + std::hash::Hash>(core_impl::SetTable<T>);

    impl<T: Eq + std::hash::Hash> std::hash::Hash for PyFrozenValue<T> {
        fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
            core_impl::hash_unordered(&self.0, state);
        }
    }

    impl<'a, 'py, T> FromPyObject<'a, 'py> for PyFrozenValue<T>
    where
        T: pyo3::conversion::FromPyObjectOwned<'py> + Eq + std::hash::Hash,
    {
        type Error = PyErr;

        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            let items = ob.cast::<pyo3::types::PyFrozenSet>()?;
            let read = items.iter().map(|x| x.extract::<T>().map_err(Into::into));
            Ok(PyFrozenValue(set_table(&ob, read.collect::<PyResult<_>>()?)?.0))
        }
    }

    impl<'py, T> IntoPyObject<'py> for PyFrozenValue<T>
    where
        T: IntoPyObject<'py> + Eq + std::hash::Hash,
    {
        type Target = pyo3::types::PyFrozenSet;
        type Output = Bound<'py, pyo3::types::PyFrozenSet>;
        type Error = PyErr;

        fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
            let (slots, count) = (self.0.slots(), self.0.len());
            let parts = set_parts(py, self.0, false)?;
            let class = py.get_type::<pyo3::types::PyFrozenSet>();
            // The size of the new table follows from how many elements each step adds.
            let made = if count >= 5 && count >= slots / 4 {
                let made = class.call1((parts.keys,))?;
                if parts.rest.is_empty() {
                    return Ok(made.cast_into()?);
                }
                made.call_method1("union", (parts.rest,))?
            } else if slots > 8 && (count * 2 + 3).next_power_of_two() == slots {
                let first = parts.keys.keys().get_slice(0, 1);
                class.call1((first,))?.call_method1("union", (parts.keys,))?
            } else {
                class.call1((parts.keys.keys(),))?
            };
            Ok(made.cast_into()?)
        }
    }"""

SET_SUPPORT = """\
    /// A `set` on its way from or to Python, which keeps its order.
    #[derive(PartialEq, Eq, Clone)]
    struct PySetValue<T: Eq + std::hash::Hash>(core_impl::SetTable<T>);

    impl<'a, 'py, T> FromPyObject<'a, 'py> for PySetValue<T>
    where
        T: pyo3::conversion::FromPyObjectOwned<'py> + Eq + std::hash::Hash,
    {
        type Error = PyErr;

        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            if !ob.is_instance_of::<pyo3::types::PyFrozenSet>() {
                ob.cast::<pyo3::types::PySet>()?;
            }
            let read = ob.try_iter()?.map(|x| x?.extract::<T>().map_err(Into::into));
            Ok(PySetValue(set_table(&ob, read.collect::<PyResult<_>>()?)?.0))
        }
    }

    impl<'py, T> IntoPyObject<'py> for PySetValue<T>
    where
        T: IntoPyObject<'py> + Eq + std::hash::Hash,
    {
        type Target = pyo3::types::PySet;
        type Output = Bound<'py, pyo3::types::PySet>;
        type Error = PyErr;

        fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
            let made = pyo3::types::PySet::empty(py)?;
            fill_set(&made, self.0)?;
            Ok(made)
        }
    }"""

SET_ORDER = """\
    /// The elements of a Python set in a table of the same size, and so in the same order.
    fn set_table<T: Eq + std::hash::Hash>(
        ob: &Bound<'_, PyAny>,
        items: Vec<T>,
    ) -> PyResult<(core_impl::SetTable<T>, bool)> {
        let mut slots = 0;
        if !items.is_empty() {
            // A set with more than 8 slots keeps them outside of the object, 16 bytes for each.
            let whole: usize = ob.call_method0("__sizeof__")?.extract()?;
            let object: usize = ob.get_type().getattr("__basicsize__")?.extract()?;
            slots = whole.saturating_sub(object) / 16;
        }
        Ok(core_impl::SetTable::with_slots(items, slots))
    }

    /// The elements for a new Python set of `slots` slots. The first are the keys of a dict,
    /// because `set.update` makes room for all of them at once: twice their number, rounded up.
    struct SetParts<'py> {
        keys: Bound<'py, pyo3::types::PyDict>,
        rest: Vec<Bound<'py, PyAny>>,
        fillers: Vec<Bound<'py, PyAny>>,
    }

    fn set_parts<'py, T: IntoPyObject<'py> + Eq + std::hash::Hash>(
        py: Python<'py>,
        items: core_impl::SetTable<T>,
        may_remove: bool,
    ) -> PyResult<SetParts<'py>> {
        use pyo3::IntoPyObjectExt;
        let slots = items.slots();
        let (gone, items) = items.into_additions();
        let mut fillers = Vec::new();
        if may_remove {
            // No number is equal to a complex one, and the hash of `x + 1j` is x + 1000003.
            for at in gone {
                let real = (at + 1_000_003_usize.next_multiple_of(slots) - 1_000_003) as f64;
                fillers.push(pyo3::types::PyComplex::from_doubles(py, real, 1.0).into_any());
            }
        }
        let mut all = fillers.clone();
        for x in items {
            all.push(x.into_bound_py_any(py)?);
        }
        let keys = pyo3::types::PyDict::new(py);
        let rest = all.split_off(all.len().min((slots / 2 - 1).max(4)));
        all.iter().try_for_each(|x| keys.set_item(x, true))?;
        if may_remove && slots > 8 {
            for i in all.len()..(slots / 4).max(5) {
                let filler = pyo3::types::PyComplex::from_doubles(py, i as f64, 2.0).into_any();
                keys.set_item(&filler, true)?;
                fillers.push(filler);
            }
        }
        Ok(SetParts { keys, rest, fillers })
    }

    /// Put `items` into an empty Python set, in the same order.
    fn fill_set<'py, T: IntoPyObject<'py> + Eq + std::hash::Hash>(
        set: &Bound<'py, pyo3::types::PySet>,
        items: core_impl::SetTable<T>,
    ) -> PyResult<()> {
        let parts = set_parts(set.py(), items, true)?;
        set.call_method1("update", (parts.keys,))?;
        parts.rest.into_iter().try_for_each(|x| set.add(x))?;
        parts.fillers.into_iter().try_for_each(|x| set.discard(x).map(drop))
    }"""

VAR_TUPLE_SUPPORT = """\
    #[derive(PartialEq, Eq, Hash, Clone)]
    struct PyVarTuple<T>(Vec<T>);

    impl<'a, 'py, T> FromPyObject<'a, 'py> for PyVarTuple<T>
    where
        T: pyo3::conversion::FromPyObjectOwned<'py>,
    {
        type Error = PyErr;

        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            let items = ob.cast::<pyo3::types::PyTuple>()?;
            let read = items.iter().map(|x| x.extract::<T>().map_err(Into::into));
            Ok(PyVarTuple(read.collect::<PyResult<Vec<T>>>()?))
        }
    }

    impl<'py, T: IntoPyObject<'py>> IntoPyObject<'py> for PyVarTuple<T> {
        type Target = pyo3::types::PyTuple;
        type Output = Bound<'py, pyo3::types::PyTuple>;
        type Error = PyErr;

        fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
            use pyo3::IntoPyObjectExt;
            let made = self.0.into_iter().map(|x| x.into_bound_py_any(py));
            pyo3::types::PyTuple::new(py, made.collect::<PyResult<Vec<_>>>()?)
        }
    }"""

# NumPy helpers depend on `ndarray`, which only array modules link against, so they are emitted
# inline instead of living in the runtime crate.
# Reading containers out of Python and writing them back into the same object.
IN_PLACE_SUPPORT = """\
    /// A value that is read exactly, so that writing it back leaves unchanged elements unchanged.
    trait InPlace: Sized {
        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self>;

        fn write(self, _ob: &Bound<'_, PyAny>) -> PyResult<()> {
            Ok(())
        }
    }

    fn inexact(expected: &str, ob: &Bound<'_, PyAny>) -> PyErr {
        let found = ob.get_type().name().map(|n| n.to_string()).unwrap_or_default();
        PyTypeError::new_err(format!(
            "a container that is changed in place must hold exactly '{expected}', got '{found}'"
        ))
    }

    macro_rules! exact_scalar {
        ($($rust:ty, $py:ty, $name:literal;)*) => {$(
            impl InPlace for $rust {
                fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {
                    if !ob.is_exact_instance_of::<$py>() {
                        return Err(inexact($name, ob));
                    }
                    ob.extract()
                }
            }
        )*};
    }
    exact_scalar! {
        i64, pyo3::types::PyInt, "int";
        f64, pyo3::types::PyFloat, "float";
        bool, pyo3::types::PyBool, "bool";
        String, pyo3::types::PyString, "str";
    }

    macro_rules! exact_tuple {
        ($($len:literal: $($t:ident $i:tt),+;)*) => {$(
            impl<$($t: InPlace),+> InPlace for ($($t,)+) {
                fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {
                    let items = ob
                        .cast_exact::<pyo3::types::PyTuple>()
                        .map_err(|_| inexact("tuple", ob))?;
                    if items.len() != $len {
                        return Err(PyTypeError::new_err("tuple has the wrong length"));
                    }
                    Ok(($($t::read(&items.get_item($i)?)?,)+))
                }
            }
        )*};
    }
    exact_tuple! {
        1: A 0;
        2: A 0, B 1;
        3: A 0, B 1, C 2;
        4: A 0, B 1, C 2, D 3;
        5: A 0, B 1, C 2, D 3, E 4;
        6: A 0, B 1, C 2, D 3, E 4, F 5;
    }

    impl<T: InPlace> InPlace for Option<T> {
        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {
            if ob.is_none() { Ok(None) } else { T::read(ob).map(Some) }
        }
    }

    impl<T: InPlace + for<'py> IntoPyObject<'py>> InPlace for Vec<T> {
        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {
            let list = ob.cast_exact::<pyo3::types::PyList>().map_err(|_| inexact("list", ob))?;
            list.iter().map(|x| T::read(&x)).collect()
        }

        fn write(self, ob: &Bound<'_, PyAny>) -> PyResult<()> {
            let list = ob.cast::<pyo3::types::PyList>()?;
            let new = pyo3::types::PyList::new(ob.py(), self)?;
            list.set_slice(0, list.len(), new.as_any())
        }
    }

    impl<K, V> InPlace for PyDictMap<K, V>
    where
        K: InPlace + Eq + std::hash::Hash + for<'py> IntoPyObject<'py>,
        V: InPlace + for<'py> IntoPyObject<'py>,
    {
        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {
            let dict = ob.cast_exact::<pyo3::types::PyDict>().map_err(|_| inexact("dict", ob))?;
            dict.iter().map(|(k, v)| Ok((K::read(&k)?, V::read(&v)?))).collect()
        }

        fn write(self, ob: &Bound<'_, PyAny>) -> PyResult<()> {
            let dict = ob.cast::<pyo3::types::PyDict>()?;
            dict.clear();
            self.into_iter().try_for_each(|(k, v)| dict.set_item(k, v))
        }
    }

    /// Write back a list of lists whose rows are the same objects as before.
    fn write_rows<T: InPlace + for<'py> IntoPyObject<'py>>(
        rows: Vec<Vec<T>>,
        ob: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let list = ob.cast::<pyo3::types::PyList>()?;
        list.iter().zip(rows).try_for_each(|(old, row)| row.write(&old))
    }

    fn reaches(ob: &Bound<'_, PyAny>, seen: &std::collections::HashSet<usize>) -> PyResult<bool> {
        if seen.contains(&(ob.as_ptr() as usize)) {
            return Ok(true);
        }
        let items = if let Ok(dict) = ob.cast::<pyo3::types::PyDict>() {
            dict.values().into_any()
        } else {
            ob.clone()
        };
        if !(items.is_instance_of::<pyo3::types::PyList>()
            || items.is_instance_of::<pyo3::types::PyTuple>())
        {
            return Ok(false);
        }
        for item in items.try_iter()? {
            let item = item?;
            if item.is_exact_instance_of::<pyo3::types::PyInt>()
                || item.is_exact_instance_of::<pyo3::types::PyString>()
                || item.is_exact_instance_of::<pyo3::types::PyFloat>()
            {
                continue;
            }
            if reaches(&item, seen)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Fail if a changed container is also reachable through another argument.
    fn check_distinct(changed: &[&Bound<'_, PyAny>], others: &[&Bound<'_, PyAny>]) -> PyResult<()> {
        let mut seen = std::collections::HashSet::new();
        let mut unique = true;
        for ob in changed {
            unique &= seen.insert(ob.as_ptr() as usize);
            if let Ok(list) = ob.cast::<pyo3::types::PyList>() {
                for row in list.iter().filter(|x| x.is_instance_of::<pyo3::types::PyList>()) {
                    unique &= seen.insert(row.as_ptr() as usize);
                }
            }
        }
        for ob in others {
            unique &= !reaches(ob, &seen)?;
        }
        if unique {
            Ok(())
        } else {
            Err(PyTypeError::new_err("a container that is changed in place was passed twice"))
        }
    }"""

# Arguments of functions whose Python version runs instead if an argument does not fit.
EXACT_SUPPORT = """\
    /// An argument read exactly: compiled code would turn an `int` in place of a `float` into
    /// `1.0`, and a `defaultdict` into a `dict`.
    struct Exact<T>(T);

    impl<'a, 'py, T: InPlace> FromPyObject<'a, 'py> for Exact<T> {
        type Error = PyErr;

        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            T::read(&ob).map(Exact).map_err(|e| mismatch(ob.py(), e))
        }
    }

    /// An argument read as usual.
    struct Fitting<T>(T);

    impl<'a, 'py, T: FromPyObject<'a, 'py>> FromPyObject<'a, 'py> for Fitting<T> {
        type Error = PyErr;

        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            T::extract(ob).map(Fitting).map_err(|e| mismatch(ob.py(), e.into()))
        }
    }

    /// The error after which the call goes to the Python function.
    fn mismatch(py: Python<'_>, error: PyErr) -> PyErr {
        let made = py
            .import("pyrs.errors")
            .and_then(|m| m.getattr("ArgumentMismatch"))
            .and_then(|c| c.call1((error.to_string(),)));
        match made {
            Ok(made) => PyErr::from_value(made),
            Err(_) => error,
        }
    }"""


KEPT_ORDER = """\
    fn kept_order<T>(read: (core_impl::SetTable<T>, bool)) -> PyResult<core_impl::SetTable<T>> {
        match read {
            (table, true) => Ok(table),
            _ => Err(PyTypeError::new_err("the order of this set cannot be kept")),
        }
    }"""

SET_IN_PLACE = """\
    impl<T> InPlace for core_impl::SetTable<T>
    where
        T: InPlace + Eq + std::hash::Hash + for<'py> IntoPyObject<'py>,
    {
        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {
            let set = ob.cast_exact::<pyo3::types::PySet>().map_err(|_| inexact("set", ob))?;
            let read = set.iter().map(|x| T::read(&x)).collect::<PyResult<_>>()?;
            kept_order(set_table(ob, read)?)
        }

        fn write(self, ob: &Bound<'_, PyAny>) -> PyResult<()> {
            let set = ob.cast::<pyo3::types::PySet>()?;
            set.clear();
            fill_set(set, self)
        }
    }

    impl<T> InPlace for PySetValue<T>
    where
        T: InPlace + Eq + std::hash::Hash + for<'py> IntoPyObject<'py>,
    {
        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {
            InPlace::read(ob).map(PySetValue)
        }

        fn write(self, ob: &Bound<'_, PyAny>) -> PyResult<()> {
            self.0.write(ob)
        }
    }"""


def exact_container(name: str) -> str:
    """How `Exact` reads one of the containers that cannot change."""
    bound, kind, end = {
        "PyVarTuple": ("InPlace", "PyTuple", "made.map(PyVarTuple)"),
        "PyFrozenValue": (
            "InPlace + Eq + std::hash::Hash",
            "PyFrozenSet",
            "kept_order(set_table(ob, made?)?).map(PyFrozenValue)",
        ),
    }[name]
    return f"""\
    impl<T: {bound}> InPlace for {name}<T> {{
        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {{
            let kind = "{kind.removeprefix("Py").lower()}";
            let items = ob.cast_exact::<pyo3::types::{kind}>().map_err(|_| inexact(kind, ob))?;
            let made: PyResult<Vec<_>> = items.iter().map(|x| T::read(&x)).collect();
            {end}
        }}
    }}"""


ARRAY_HELPER_DEFS: dict[str, str] = {
    "np_call": """\
    /// Call a function of NumPy.
    fn np_call<T>(
        module: &str,
        name: &str,
        args: impl for<'py> FnOnce(
            pyo3::Python<'py>,
        ) -> pyo3::PyResult<pyo3::Bound<'py, pyo3::types::PyTuple>>,
        read: impl Fn(&pyo3::Bound<'_, pyo3::PyAny>) -> pyo3::PyResult<T>,
    ) -> Result<T, CoreError> {
        use pyo3::types::PyAnyMethods;
        pyo3::Python::attach(|py| {
            let function = pyo3::types::PyModule::import(py, module)?.getattr(name)?;
            read(&function.call1(args(py)?)?)
        })
        .map_err(python_error)
    }""",
    "python_error": """\
    thread_local! {
        static PYTHON_ERROR: std::cell::RefCell<Option<pyo3::PyErr>> =
            const { std::cell::RefCell::new(None) };
    }

    /// The exception behind the most recent `CoreError::Python` on this thread.
    pub fn take_python_error() -> Option<pyo3::PyErr> {
        PYTHON_ERROR.with_borrow_mut(Option::take)
    }

    /// Keep an exception raised by Python code until it is caught or leaves the function.
    fn python_error(err: pyo3::PyErr) -> CoreError {
        let message = pyo3::Python::attach(|py| err.value(py).to_string());
        PYTHON_ERROR.set(Some(err));
        CoreError::Python(message)
    }""",
    "python_error_is": """\
    /// Whether `err` is a Python exception of one of these builtin classes.
    fn python_error_is(err: &CoreError, classes: &[&str]) -> bool {
        use pyo3::types::PyAnyMethods;
        let CoreError::Python(_) = err else {
            return false;
        };
        PYTHON_ERROR.with_borrow(|raised| {
            pyo3::Python::attach(|py| {
                let Ok(builtins) = pyo3::types::PyModule::import(py, "builtins") else {
                    return false;
                };
                raised.as_ref().is_some_and(|raised| {
                    classes.iter().any(|name| {
                        let class = builtins.getattr(*name);
                        class.is_ok_and(|class| raised.matches(py, class).unwrap_or(false))
                    })
                })
            })
        })
    }""",
    "py_call_python": """\
    /// Call a function of Python's standard library.
    fn py_call_python<T>(
        module: &str,
        name: &str,
        args: impl for<'py> pyo3::call::PyCallArgs<'py>,
        read: impl Fn(&pyo3::Bound<'_, pyo3::PyAny>) -> pyo3::PyResult<T>,
    ) -> Result<T, CoreError> {
        use pyo3::types::PyAnyMethods;
        pyo3::Python::attach(|py| {
            let function = pyo3::types::PyModule::import(py, module)?.getattr(name)?;
            function.call1(args)
                .map(|found| read(&found).map_err(|err| CoreError::Limit(err.to_string())))
        })
        .map_err(python_error)?
    }""",
    "py_print": """\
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
        .map_err(python_error)
    }""",
    "py_check_signals": """\
    thread_local! {
        /// When this thread last looked for signals, and whether Python handles them on it.
        static SIGNALS: std::cell::Cell<(Option<std::time::Instant>, Option<bool>)> =
            const { std::cell::Cell::new((None, None)) };
        static INTERRUPT: std::cell::RefCell<Option<pyo3::PyErr>> =
            const { std::cell::RefCell::new(None) };
    }

    /// The exception that a signal handler raised while compiled code ran.
    pub fn take_interrupt() -> Option<pyo3::PyErr> {
        INTERRUPT.with_borrow_mut(Option::take)
    }

    /// Let Python handle Ctrl-C and other signals. Loops call this every few thousand steps.
    #[cold]
    #[inline(never)]
    fn py_check_signals() -> Result<(), Box<CoreError>> {
        use pyo3::types::PyAnyMethods;
        const PAUSE: std::time::Duration = std::time::Duration::from_millis(100);
        let (last, mut main) = SIGNALS.get();
        if main == Some(false) {
            return Ok(());
        }
        let now = std::time::Instant::now();
        let Some(last) = last else {
            SIGNALS.set((Some(now), main));
            return Ok(());
        };
        if now.duration_since(last) < PAUSE {
            return Ok(());
        }
        let handled = pyo3::Python::attach(|py| {
            if main.is_none() {
                let threading = pyo3::types::PyModule::import(py, "threading")?;
                let first = threading.call_method0("main_thread")?.getattr("ident")?;
                main = Some(threading.call_method0("get_ident")?.eq(first)?);
            }
            py.check_signals()
        });
        SIGNALS.set((Some(std::time::Instant::now()), main));
        handled.map_err(|err| {
            INTERRUPT.set(Some(err));
            Box::new(CoreError::Interrupt(String::new()))
        })
    }""",
    # The accessors below leave the check of the bounds to ndarray, and ask this one only for the
    # error: a second check before each access makes kernels such as convolutions 3 times slower.
    "py_arr_at": """\
    #[inline]
    fn py_arr_at(idx: i64, len: usize, axis: usize) -> Result<usize, Box<CoreError>> {
        let at = if idx < 0 { idx + len as i64 } else { idx };
        if at < 0 || at >= len as i64 {
            return Err(Box::new(CoreError::Index(format!(
                "index {idx} is out of bounds for axis {axis} with size {len}"
            ))));
        }
        Ok(at as usize)
    }""",
    "py_arr1_get": """\
    #[inline]
    fn py_arr1_get<T: Copy>(a: ndarray::ArrayView1<'_, T>, idx: i64) -> Result<T, Box<CoreError>> {
        let at = if idx < 0 { idx + a.len() as i64 } else { idx };
        match a.get(usize::try_from(at).unwrap_or(usize::MAX)) {
            Some(found) => Ok(*found),
            None => {
                py_arr_at(idx, a.len(), 0)?;
                Err(Box::new(CoreError::Index(String::new())))
            }
        }
    }""",
    "py_arr1_set": """\
    #[inline]
    fn py_arr1_set<T>(
        mut a: ndarray::ArrayViewMut1<'_, T>,
        idx: i64,
        val: T,
    ) -> Result<(), Box<CoreError>> {
        let len = a.len();
        let at = if idx < 0 { idx + len as i64 } else { idx };
        match a.get_mut(usize::try_from(at).unwrap_or(usize::MAX)) {
            Some(slot) => {
                *slot = val;
                Ok(())
            }
            None => {
                py_arr_at(idx, len, 0)?;
                Err(Box::new(CoreError::Index(String::new())))
            }
        }
    }""",
    "py_arr2_get": """\
    #[inline]
    fn py_arr2_get<T: Copy>(
        a: ndarray::ArrayView2<'_, T>,
        i: i64,
        j: i64,
    ) -> Result<T, Box<CoreError>> {
        let (rows, cols) = (a.nrows(), a.ncols());
        let ri = if i < 0 { i + rows as i64 } else { i };
        let cj = if j < 0 { j + cols as i64 } else { j };
        let [ri, cj] = [ri, cj].map(|at| usize::try_from(at).unwrap_or(usize::MAX));
        match a.get([ri, cj]) {
            Some(found) => Ok(*found),
            None => {
                py_arr_at(i, rows, 0)?;
                py_arr_at(j, cols, 1)?;
                Err(Box::new(CoreError::Index(String::new())))
            }
        }
    }""",
    "py_arr2_set": """\
    #[inline]
    fn py_arr2_set<T>(
        mut a: ndarray::ArrayViewMut2<'_, T>,
        i: i64,
        j: i64,
        val: T,
    ) -> Result<(), Box<CoreError>> {
        let (rows, cols) = (a.nrows(), a.ncols());
        let ri = if i < 0 { i + rows as i64 } else { i };
        let cj = if j < 0 { j + cols as i64 } else { j };
        let [ri, cj] = [ri, cj].map(|at| usize::try_from(at).unwrap_or(usize::MAX));
        match a.get_mut([ri, cj]) {
            Some(slot) => {
                *slot = val;
                Ok(())
            }
            None => {
                py_arr_at(i, rows, 0)?;
                py_arr_at(j, cols, 1)?;
                Err(Box::new(CoreError::Index(String::new())))
            }
        }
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
    "AttributeError": "Attribute",
    "StopIteration": "StopIteration",
    "MemoryError": "Memory",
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
    "AttributeError": "pyo3::exceptions::PyAttributeError",
    "StopIteration": "pyo3::exceptions::PyStopIteration",
    "MemoryError": "pyo3::exceptions::PyMemoryError",
}

# An exception whose class lives in a Python module, looked up there as `raise` would.
PYTHON_ERROR = """    fn python_error(module: &str, name: &str, msg: String) -> PyErr {
        Python::attach(|py| {
            let class = py.import(module).and_then(|m| m.getattr(name));
            match class.and_then(|c| c.call1((msg,))) {
                Ok(error) => PyErr::from_value(error),
                Err(error) => error,
            }
        })
    }"""
