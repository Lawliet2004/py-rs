"""How the objects of Python's own classes are read, made and changed, see frontend/mirrors.py."""

from __future__ import annotations

from pyrs.codegen.helpers import _rust_ident, _rust_str
from pyrs.frontend.mirrors import classes_in, is_recursive, written_fields
from pyrs.ir import (
    BytesType,
    ClassIR,
    ClassType,
    DictType,
    FrozenSetType,
    ListType,
    OptionalType,
    PyrsType,
    SetType,
    TupleType,
    UnionType,
)

# An opaque Python object passed through compiled code without copying or inspecting its type.
PYVAL_CORE = """\
    #[derive(Clone)]
    pub struct PyVal {
        pub obj: std::sync::Arc<pyo3::Py<pyo3::PyAny>>,
        pub is_none: bool,
    }

    impl PyVal {
        #[allow(dead_code)]
        #[inline]
        pub fn same(&self, other: &Self) -> bool {
            self.obj.as_ptr() == other.obj.as_ptr()
        }
    }

    impl std::fmt::Debug for PyVal {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("<PyVal>")
        }
    }"""

PYVAL_PY = """\
    impl<'a, 'py> FromPyObject<'a, 'py> for core_impl::PyVal {
        type Error = PyErr;

        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            Ok(Self {
                is_none: ob.is_none(),
                obj: std::sync::Arc::new(ob.to_owned().unbind()),
            })
        }
    }

    impl<'py> IntoPyObject<'py> for core_impl::PyVal {
        type Target = PyAny;
        type Output = Bound<'py, PyAny>;
        type Error = PyErr;

        fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            Ok(self.obj.bind(py).clone())
        }
    }"""

PYVAL_IN_PLACE = """\
    impl InPlace for core_impl::PyVal {
        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {
            Ok(Self {
                is_none: ob.is_none(),
                obj: std::sync::Arc::new(ob.clone().unbind()),
            })
        }
    }"""


# The Python object that a struct was read from. It is no part of its value.
ORIGIN = """\
    #[derive(Clone, Default)]
    pub struct Origin(pub Option<std::sync::Arc<pyo3::Py<pyo3::PyAny>>>);

    impl std::fmt::Debug for Origin {
        fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            Ok(())
        }
    }

    impl PartialEq for Origin {
        fn eq(&self, _: &Self) -> bool {
            true
        }
    }

    impl Eq for Origin {}

    impl PartialOrd for Origin {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for Origin {
        fn cmp(&self, _: &Self) -> std::cmp::Ordering {
            std::cmp::Ordering::Equal
        }
    }

    impl std::hash::Hash for Origin {
        fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
    }"""

MIRROR_SUPPORT = """\
    /// A class of a Python module, looked up when it is first needed.
    struct Mirror {
        module: &'static str,
        name: &'static str,
        found: std::sync::RwLock<Option<Py<pyo3::types::PyType>>>,
    }

    impl Mirror {
        const fn new(module: &'static str, name: &'static str) -> Self {
            Self { module, name, found: std::sync::RwLock::new(None) }
        }

        fn class<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyType>> {
            let known = self.found.read().ok().and_then(|c| c.as_ref().map(|c| c.clone_ref(py)));
            if let Some(class) = known {
                return Ok(class.into_bound(py));
            }
            let class = py.import(self.module)?.getattr(self.name)?;
            let class = class.cast_into::<pyo3::types::PyType>()?;
            if let Ok(mut found) = self.found.write() {
                *found = Some(class.clone().unbind());
            }
            Ok(class)
        }

        /// Whether `ob` belongs to this very class; subclasses may do anything differently.
        fn check(&self, ob: &Bound<'_, PyAny>) -> PyResult<()> {
            if ob.get_type().is(&self.class(ob.py())?) {
                return Ok(());
            }
            let found = ob.get_type().name().map(|n| n.to_string()).unwrap_or_default();
            Err(PyTypeError::new_err(format!("expected '{}', got '{found}'", self.name)))
        }

        fn forget(&self) {
            if let Ok(mut found) = self.found.write() {
                *found = None;
            }
        }
    }"""

# Reading objects that can be shared: by several names, or by themselves in a cycle.
READING_SUPPORT = """\
    #[derive(Default)]
    struct Seen {
        depth: usize,
        strict: bool,
        repeats: usize,
        objects: std::collections::HashSet<usize>,
    }

    thread_local! {
        static SEEN: std::cell::RefCell<Seen> = std::cell::RefCell::default();
    }

    /// Notes the objects that are being read, until the outermost one is complete.
    struct Reading;

    impl Reading {
        /// Read all arguments of a function that changes objects; none may occur twice.
        #[allow(dead_code)]
        fn strictly() -> Self {
            SEEN.with_borrow_mut(|s| {
                s.depth += 1;
                s.strict = true;
            });
            Self
        }

        fn object(ob: &Bound<'_, PyAny>) -> PyResult<Self> {
            let fits = SEEN.with_borrow_mut(|s| {
                s.depth += 1;
                if !s.objects.insert(ob.as_ptr() as usize) {
                    s.repeats += 1;
                }
                s.repeats <= if s.strict { 0 } else { 10_000 }
            });
            let reading = Self;
            if !fits {
                return Err(PyTypeError::new_err("an object occurs more than once"));
            }
            core_impl::PyStack::here().check().map_err(map_err)?;
            Ok(reading)
        }
    }

    impl Drop for Reading {
        fn drop(&mut self) {
            SEEN.with_borrow_mut(|s| {
                s.depth -= 1;
                if s.depth == 0 {
                    *s = Seen::default();
                }
            });
        }
    }"""


# Building objects in Python has the same limits; the call is repeated there.
LIMIT_REACHED = """\
    fn limit_reached(_: Box<CoreError>) -> PyErr {
        map_err(CoreError::Limit("objects are nested too deeply".to_string()))
    }"""


class _MirrorsMixin:
    """Part of `_RustEmitter`."""

    def _mirrors(self) -> list[ClassIR]:
        return [c for c in self.module.classes if c.home is not None]

    def _emit_mirror(self, cls: ClassIR, *, tracked: bool) -> str:
        """`FromPyObject`, `IntoPyObject` and `InPlace` for the struct of a Python class."""
        assert cls.home is not None
        module, name = cls.home
        core = f"core_impl::{_rust_ident(cls.name)}"
        class_ = f"CLASS_{cls.name}"
        exact = self.module.exact_arguments
        lines = [
            "    #[allow(non_upper_case_globals)]",
            f"    static {class_}: Mirror = Mirror::new({_rust_str(module)}, {_rust_str(name)});",
            "",
        ]
        reads = [_rust_str(f.name) for f in cls.fields]
        fields: list[str] = []
        for f, key in zip(cls.fields, reads, strict=True):
            got = f"ob.getattr(pyo3::intern!(ob.py(), {key}))?"
            ty = self._py_rust_type(f.ty)
            if exact and self._has_exact_form(f.ty):
                value = f"<{ty} as InPlace>::read(&{got})?"
            else:
                value = f"{got}.extract::<{ty}>().map_err(PyErr::from)?"
            value = self._py_to_core(f.ty, value)
            if f.is_boxed:
                value = f"core_impl::{self._boxed(f.ty)}::new({value})"
            fields.append(f"                {_rust_ident(f.name)}: {value},")
        if cls.keeps_origin:
            origin = "Some(std::sync::Arc::new(ob.clone().unbind()))"
            fields.append(f"                __origin: core_impl::Origin({origin}),")
        track = ["            let _reading = Reading::object(ob)?;"] if tracked else []
        lines += [
            f"    impl {core} {{",
            "        fn from_mirror(ob: &Bound<'_, PyAny>) -> PyResult<Self> {",
            f"            {class_}.check(ob)?;",
            *track,
            "            Ok(Self {",
            *fields,
            "            })",
            "        }",
            "    }",
            "",
            f"    impl<'a, 'py> FromPyObject<'a, 'py> for {core} {{",
            "        type Error = PyErr;",
            "",
            "        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {",
            "            Self::from_mirror(&ob)",
            "        }",
            "    }",
            "",
            *self._emit_mirror_result(cls, core, class_),
        ]
        if self._writes_back or self._reads_exactly:
            written = written_fields(cls, self.module)
            lines += [
                "",
                f"    impl InPlace for {core} {{",
                "        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {",
                "            Self::from_mirror(ob)",
                "        }",
            ]
            if written:
                lines += [
                    "",
                    "        fn write(self, ob: &Bound<'_, PyAny>) -> PyResult<()> {",
                ]
                for f in cls.fields:
                    if f.name in written:
                        value = self._core_to_py(f.ty, f"self.{_rust_ident(f.name)}")
                        key = f"pyo3::intern!(ob.py(), {_rust_str(f.name)})"
                        lines.append(f"            ob.setattr({key}, {value})?;")
                lines += ["            Ok(())", "        }"]
            lines.append("    }")
        return "\n".join(lines)

    def _emit_mirror_result(self, cls: ClassIR, core: str, class_: str) -> list[str]:
        lines = [
            f"    impl<'py> IntoPyObject<'py> for {core} {{",
            "        type Target = PyAny;",
            "        type Output = Bound<'py, PyAny>;",
            "        type Error = PyErr;",
            "",
            "        fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {",
        ]
        if cls.members:
            return [
                *lines,
                f"            {class_}.class(py)?.getattr(self.name.as_str())",
                "        }",
                "    }",
            ]
        if cls.keeps_origin:
            lines += [
                "            if let Some(origin) = &self.__origin.0 {",
                "                return Ok(origin.bind(py).clone());",
                "            }",
            ]
        if any(f.is_boxed for f in cls.fields):
            lines.append("            core_impl::PyStack::here().check().map_err(limit_reached)?;")
        values = {}
        for f in cls.fields:
            value = f"self.{_rust_ident(f.name)}"
            if f.is_boxed:
                value = f"{value}.into_inner()"
            values[f.name] = self._core_to_py(f.ty, value)
        if cls.like_tuple:
            args = "".join(f"{v}.into_pyobject(py)?.into_any(), " for v in values.values())
            made = f"pyo3::types::PyTuple::new(py, [{args.rstrip(', ')}])?"
            if self._plain_values(cls):
                made = f"({''.join(f'{v}, ' for v in values.values())})"
            return [*lines, f"            {class_}.class(py)?.call1({made})", "        }", "    }"]
        lines += [
            f"            let class = {class_}.class(py)?;",
            '            let made = class.call_method1(pyo3::intern!(py, "__new__"), (&class,))?;',
        ]
        if cls.frozen:
            lines += [
                "            let object = py.get_type::<PyAny>();",
                '            let set = object.getattr(pyo3::intern!(py, "__setattr__"))?;',
            ]
        for name, value in values.items():
            key = f"pyo3::intern!(py, {_rust_str(name)})"
            lines.append(
                f"            set.call1((&made, {key}, {value}))?;"
                if cls.frozen
                else f"            made.setattr({key}, {value})?;"
            )
        return [*lines, "            Ok(made)", "        }", "    }"]

    @staticmethod
    def _plain_values(cls: ClassIR) -> bool:
        return 0 < len(cls.fields) <= 12

    def _emit_forget(self) -> list[str]:
        """Lets `accelerate()` start over after a module was loaded again."""
        return [
            "",
            "    #[pyfunction]",
            "    fn __pyrs_forget_classes() {",
            *(f"        CLASS_{c.name}.forget();" for c in self._mirrors()),
            "    }",
        ]

    def _is_tracked(self, cls: ClassIR, strict: bool) -> bool:
        """Whether reading must notice an object that occurs more than once."""
        if cls.members:
            return False
        return is_recursive(cls, self._class_map) or (strict and not cls.frozen)

    # -----------------------------------------------------------------------
    # copy.copy() and copy.deepcopy() make objects that Python has not seen
    # -----------------------------------------------------------------------

    def _emit_new_copy(self, made: str, ty: PyrsType, *, deep: bool) -> str:
        """The copy `made` as an object, or as objects, that Python has not seen."""
        if deep:
            clear = self._forget_origins(ty, "__new")
        else:
            is_kept = isinstance(ty, ClassType) and self._class_map[ty.name].keeps_origin
            clear = "__new.__origin = Origin::default();" if is_kept else ""
        return f"{{ let mut __new = {made}; {clear} __new }}" if clear else made

    def _emit_fresh_method(self, cls: ClassIR) -> list[str]:
        """Clears the origins in an object and everything it holds."""
        if not self._has_origins(ClassType(cls.name)):
            return []
        lines = ["", f"    impl {_rust_ident(cls.name)} {{", "        #[allow(dead_code)]"]
        lines.append("        pub fn __pyrs_fresh(&mut self) {")
        if cls.keeps_origin:
            lines.append("            self.__origin = Origin::default();")
        for f in cls.fields:
            place = f"self.{_rust_ident(f.name)}"
            made = self._forget_origins(f.ty, f"(*{place})" if f.is_boxed else place)
            if made:
                lines.append(f"            {made}")
        return [*lines, "        }", "    }"]

    def _has_origins(self, ty: PyrsType) -> bool:
        return any(self._class_map[n].keeps_origin for n in classes_in(ty, self._class_map))

    def _forget_origins(self, ty: PyrsType, place: str) -> str:
        """A statement that clears the origins in `place`, or nothing if there are none."""
        if not self._has_origins(ty):
            return ""
        if isinstance(ty, ClassType):
            return f"{place}.__pyrs_fresh();"
        each = "for __v in "
        if isinstance(ty, OptionalType):
            return (
                f"if let Some(__v) = {place}.as_mut() {{ {self._forget_origins(ty.inner, '__v')} }}"
            )
        if isinstance(ty, (SetType, FrozenSetType, BytesType)):
            return ""  # what they hold cannot change, and is equal
        if isinstance(ty, ListType):
            return f"{each}{place}.iter_mut() {{ {self._forget_origins(ty.elem, '__v')} }}"
        if isinstance(ty, DictType):
            inner = self._forget_origins(ty.value, "__v")
            return f"{each}{place}.values_mut() {{ {inner} }}" if inner else ""
        if isinstance(ty, TupleType):
            parts = (self._forget_origins(e, f"{place}.{i}") for i, e in enumerate(ty.elems))
            return " ".join(p for p in parts if p)
        if isinstance(ty, UnionType):
            arms = [
                f"{ty.enum_name}::{ty.variant_name(v)}(__v) => "
                f"{{ {self._forget_origins(v, '__v')} }}"
                for v in ty.variants
                if self._has_origins(v)
            ]
            rest = [] if len(arms) == len(ty.variants) else ["_ => {}"]
            return f"match &mut {place} {{ {', '.join([*arms, *rest])} }}"
        return ""
