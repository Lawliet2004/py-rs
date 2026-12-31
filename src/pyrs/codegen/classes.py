"""Dataclass core and PyO3 code emission mixin."""

from __future__ import annotations

from dataclasses import replace

from pyrs.codegen.helpers import (
    _function_ident,
    _rust_ident,
)
from pyrs.frontend.classes import SETTER_PREFIX
from pyrs.ir import (
    RUNS_PYTHON,
    ArrayType,
    CallExpr,
    ClassIR,
    ClassType,
    ConstExpr,
    ConstructExpr,
    DequeType,
    Expr,
    ListType,
    MethodCallExpr,
    MethodIR,
    NoneExpr,
    OptionalType,
    ParamMode,
    PyrsType,
    Type,
    contains_any,
    element_types,
    py_class_ident,
    walk,
)


def _opaque_repr(ty: PyrsType) -> bool:
    if isinstance(ty, ArrayType) or ty == Type.ANY:
        return True
    return any(_opaque_repr(t) for t in element_types(ty))


# Methods that Python code does not see: it has its own way of calling them, which differs.
_COMPILED_ONLY = frozenset(
    "__eq__ __enter__ __exit__ __iadd__ __isub__ __imul__ __itruediv__ __pow__ __rpow__".split()
)
_ORDER_METHODS = frozenset({"__lt__", "__le__", "__gt__", "__ge__"})


class _ClassesMixin:
    """Dataclass core and PyO3 code emission mixin."""

    def _emit_core_class(self, cls: ClassIR) -> str:
        own_eq = any(m.name == "__eq__" for m in cls.methods)
        derives = ["Debug", "Clone"]
        derives += ["Eq"] if cls.hashable or cls.ordered else []
        derives += ["Hash"] if cls.hashable else []
        derives += ["Ord"] if cls.ordered else []
        if self._is_comparable(cls) and not own_eq:
            derives.append("PartialEq")
        if cls.order:
            derives.append("PartialOrd")
        cname = _rust_ident(cls.name)
        lines: list[str] = [
            f"    #[derive({', '.join(derives)})]",
            f"    pub struct {cname} {{",
        ]
        for fld in cls.fields:
            fname = _rust_ident(fld.name)
            if fld.is_boxed:
                inner = fld.ty.inner if isinstance(fld.ty, OptionalType) else fld.ty
                rty = f"{self._boxed(fld.ty)}<{inner.rust_type()}>"
            else:
                rty = fld.ty.rust_type()
            lines.append(f"        pub {fname}: {rty},")
        if cls.keeps_origin:
            lines.append("        pub __origin: Origin,")
        lines.append("    }")
        lines += self._emit_fresh_method(cls)

        if cls.methods:
            lines.append("")
            lines.append(f"    impl {cname} {{")
            for m in cls.methods:
                lines.append(self._emit_core_method(m))
            lines.append("    }")
        if own_eq:
            lines += [
                "",
                f"    impl PartialEq for {cname} {{",
                "        fn eq(&self, other: &Self) -> bool {",
                "            self.__eq__(other.clone()).unwrap_or(false)",
                "        }",
                "    }",
            ]
        lines += self._emit_core_repr(cls)
        return "\n".join(lines)

    def _boxed(self, ty: PyrsType) -> str:
        """Runtime type of a field that contains its own class."""
        return self._use_helper("Link" if isinstance(ty, OptionalType) else "Boxed")

    def _is_comparable(self, cls: ClassIR, seen: frozenset[str] = frozenset()) -> bool:
        """Whether `==` on instances compares values; other classes get no `PartialEq`."""
        if any(m.name == "__eq__" for m in cls.methods):
            return True
        if cls.identity:
            return False
        inner = [n for f in cls.fields for n in walk(f.ty) if isinstance(n, ClassType)]
        seen |= {cls.name}
        others = {n.name for n in inner} - seen
        if any(
            contains_any(f.ty) or any(isinstance(t, ArrayType) for t in walk(f.ty))
            for f in cls.fields
        ):
            return False
        return all(self._is_comparable(self._class_map[n], seen) for n in others)

    def _compares_like_tuple(self, cls: ClassIR) -> bool:
        """A NamedTuple is equal to a plain tuple, and has an order with it."""
        own = any(m.name in ("__eq__", *_ORDER_METHODS) for m in cls.methods)
        return cls.like_tuple and self._is_comparable(cls) and not own

    def _is_hashed_by_fields(self, cls: ClassIR) -> bool:
        """Whether CPython hashes an instance like the tuple of its fields."""
        own = any(m.name in ("__eq__", "__hash__") for m in cls.methods)
        hidden = any(isinstance(t, DequeType) for f in cls.fields for t in walk(f.ty))
        if own or hidden or cls.members or cls.identity:
            return False
        return cls.frozen and self._is_comparable(cls)

    def _emit_constructor(self, cls: ClassIR) -> list[str]:
        """`#[new]` for a class whose instances are built by a compiled function."""
        fn = self._func_map[cls.init]
        params = ["__py: Python<'_>"]
        args: list[str] = []
        for p in fn.params:
            ident = _rust_ident(p.name)
            params.append(f"{ident}: {self._py_rust_type(p.ty)}")
            value = self._py_to_core(p.ty, ident)
            args.append(f"&{value}" if p.mode == ParamMode.BORROW else value)
        signature = [f"    {line}" for line in self._py_signature(fn.params)]
        checks = [
            f"            if {_rust_ident(p.name)}.is_some() {{ return Err(PyTypeError::new_err("
            f"\"{cls.name}() changes its argument '{p.name}' in place, which compiled code cannot "
            f'do; leave it out")); }}'
            for p in fn.params
            if p.name in fn.unshared
        ]
        call = f"core_impl::{_function_ident(fn.name)}({', '.join(args)})"
        return [
            "        #[new]",
            *signature,
            f"        fn new({', '.join(params)}) -> PyResult<Self> {{",
            *checks,
            f"            let inner = __py.detach(|| {call}).map_err(map_err)?;",
            "            Ok(Self { inner })",
            "        }",
        ]

    def _emit_outside(self, value: Expr) -> str:
        """A default value, for code outside of `core_impl`."""
        code = self._emit_expr(value, checked=False)
        return f"core_impl::{code}" if isinstance(value, ConstructExpr) else code

    def _emit_class_attributes(self, cls: ClassIR) -> list[str]:
        """What Python code can read from the class itself, and tuple access for NamedTuple."""

        def literal(value: object) -> str:
            ty = {int: Type.INT, float: Type.FLOAT, str: Type.STR, bool: Type.BOOL}[type(value)]
            return self._emit_expr(ConstExpr(value, ty), checked=False)

        lines: list[str] = []
        attr = ["        #[classattr]", "        #[allow(non_snake_case)]"]
        for name, value in cls.constants:
            rust = {int: "i64", float: "f64", str: "String", bool: "bool"}[type(value)]
            lines += [
                *attr,
                f'        #[pyo3(name = "{name}")]',
                f"        fn __const_{name}() -> {rust} {{ {literal(value)} }}",
            ]
        for name, values in cls.members:
            shown, value = map(literal, values)
            inner = f"core_impl::{_rust_ident(cls.name)} {{ name: {shown}, value: {value} }}"
            lines += [
                *attr,
                f'        #[pyo3(name = "{name}")]',
                f"        fn __member_{name}() -> Self {{ Self {{ inner: {inner} }} }}",
            ]
        if cls.like_tuple:
            names = [f.name for f in cls.fields]
            values = [f'slf.getattr("{n}")?' for n in names]
            shown_type = f"({', '.join(["&'static str"] * len(names))},)"
            shown_names = "(" + " ".join(f'"{n}",' for n in names) + ")"
            lines += [
                "        fn __pyrs_tuple<'py>(slf: &Bound<'py, Self>) "
                "-> PyResult<Bound<'py, pyo3::types::PyTuple>> {",
                f"            pyo3::types::PyTuple::new(slf.py(), [{', '.join(values)}])",
                "        }",
                "        fn __iter__<'py>(slf: &Bound<'py, Self>) "
                "-> PyResult<Bound<'py, pyo3::types::PyIterator>> {",
                "            Self::__pyrs_tuple(slf)?.try_iter()",
                "        }",
                f"        fn __len__(&self) -> usize {{ {len(cls.fields)} }}",
                "        fn __getitem__<'py>(slf: &Bound<'py, Self>, index: &Bound<'py, PyAny>) "
                "-> PyResult<Bound<'py, PyAny>> {",
                "            Self::__pyrs_tuple(slf)?.as_any().get_item(index)",
                "        }",
                "        fn _asdict<'py>(slf: &Bound<'py, Self>) "
                "-> PyResult<Bound<'py, pyo3::types::PyDict>> {",
                "            let made = pyo3::types::PyDict::new(slf.py());",
                *(f'            made.set_item("{n}", slf.getattr("{n}")?)?;' for n in names),
                "            Ok(made)",
                "        }",
                "        #[pyo3(signature = (**changes))]",
                "        fn _replace<'py>(slf: &Bound<'py, Self>, "
                "changes: Option<&Bound<'py, pyo3::types::PyDict>>) "
                "-> PyResult<Bound<'py, PyAny>> {",
                "            let fields = Self::_asdict(slf)?;",
                "            if let Some(changes) = changes {",
                "                fields.update(changes.as_mapping())?;",
                "            }",
                "            slf.get_type().call((), Some(&fields))",
                "        }",
                *attr,
                f"        fn _fields() -> {shown_type} {{ {shown_names} }}",
            ]
        return lines

    def _emit_core_method(self, m: MethodIR) -> str:
        """The entry through which Python and the trait implementations call a method."""
        fn = self._func_map[m.function]
        params: list[str] = []
        args: list[str] = []
        if m.kind != "staticmethod" and not any(p.name == "self" for p in fn.params):
            params.append("&self")  # see drop_unused_self
        for p in fn.params:
            if p.name == "self":
                params.append("&mut self" if p.mode == ParamMode.BORROW_MUT else "&self")
                args.append("self.clone()" if p.mode == ParamMode.OWNED else "self")
                continue
            ident = _rust_ident(p.name)
            if p.name == "__pyrs_out":  # see _emit_py_generator
                params.append(f"{ident}: &mut {p.ty.rust_type()}")
                args.append(ident)
                continue
            changes = p.mode == ParamMode.BORROW_MUT
            params.append(f"{'mut ' if changes else ''}{ident}: {p.ty.rust_type()}")
            if isinstance(p.ty, ArrayType):
                views = {ParamMode.BORROW: ".view()", ParamMode.BORROW_MUT: ".view_mut()"}
                args.append(ident + views.get(p.mode, ""))
            else:
                refs = {ParamMode.BORROW: "&", ParamMode.BORROW_MUT: "&mut "}
                args.append(refs.get(p.mode, "") + ident)
        return (
            f"        pub fn {_rust_ident(m.name)}({', '.join(params)}) "
            f"-> Result<{m.return_ty.rust_type()}, Box<CoreError>> {{\n"
            f"            {_function_ident(fn.name)}({', '.join(args)})\n"
            "        }"
        )

    def _changed_arguments(self, m: MethodIR, title: str) -> list[str]:
        """Refuse calls from Python whose argument would have to change in place."""
        fn = self._func_map[m.function]
        return [
            "            return Err(PyTypeError::new_err("
            f"\"{title}() changes its argument '{p.name}' in place, "
            'which only works when compiled code calls it"));'
            for p in fn.params
            if p.name not in ("self", "__pyrs_out")
            and (p.mode == ParamMode.BORROW_MUT or p.name in fn.unshared)
        ][:1]

    def _emit_py_generator(self, cls: ClassIR, m: MethodIR) -> list[str]:
        """A generator method for Python: all values are computed when it is called."""
        out, *params = m.params
        shown = replace(m, params=tuple(params))
        given = ["&mut self" if m.self_mut else "&self", "__py: Python<'_>"]
        given += [f"{_rust_ident(p.name)}: {self._py_rust_type(p.ty)}" for p in params]
        title = f"{cls.name}.{m.name}"
        why = ""
        if m.iterator == "endless":
            why = "never ends"
        elif m.self_mut:
            why = "changes the object while it runs"
        elif RUNS_PYTHON & self._builtins_used(m.function):
            why = "prints while it runs"
        lines = [
            *self._py_signature(shown.params, "        "),
            f"        fn {_rust_ident(m.name)}({', '.join(given)}) -> PyResult<PyrsGenerator> {{",
        ]
        if why or (refuses := self._changed_arguments(shown, title)):
            text = f"the generator {title}() {why}, so only compiled code can use it"
            error = f'            return Err(PyTypeError::new_err("{text}"));'
            return [*lines, *([error] if why else refuses), "        }"]
        args = [self._py_to_core(p.ty, _rust_ident(p.name)) for p in params]
        call = f"self.inner.{_rust_ident(m.name)}({', '.join(['&mut __out', *args])})"
        assert isinstance(out.ty, ListType)
        return [
            *lines,
            f"            let mut __out: {out.ty.rust_type()} = Vec::new();",
            f"            let __end = __py.detach(|| {call}).map_err(map_err).err();",
            f"            let __all = {self._core_to_py(out.ty, '__out')};",
            "            let __list = pyo3::types::PyList::new(__py, __all)?;",
            "            let values = __list.try_iter()?.unbind();",
            "            Ok(PyrsGenerator { values, end: __end })",
            "        }",
        ]

    def _builtins_used(self, function: str) -> set[str]:
        """Built-in operations of a compiled function and of everything it calls."""
        used: set[str] = set()
        seen: set[str] = set()
        todo = [function]
        while todo:
            name = todo.pop()
            if name in seen or name not in self._func_map:
                continue
            seen.add(name)
            for n in walk(self._func_map[name].body):
                if isinstance(n, CallExpr):
                    (used.add if n.is_builtin else todo.append)(n.func_name)
                elif isinstance(n, MethodCallExpr) and isinstance(n.receiver.ty, ClassType):
                    todo += [
                        x.function
                        for c in self.module.classes
                        if c.name == n.receiver.ty.name
                        for x in c.methods
                        if x.name == n.method
                    ]
        return used

    def _emit_core_repr(self, cls: ClassIR) -> list[str]:
        """`impl PyRepr`, so that a dataclass prints like CPython's even inside containers."""
        self._use_helper("PyRepr")
        parts: list[str] = []
        for fld in cls.fields:
            value = f"self.{_rust_ident(fld.name)}"
            shown = (
                f'format!("{{:?}}", {value})'
                if _opaque_repr(fld.ty)
                else self._repr_of(fld.ty, f"&{value}")
            )
            if fld.is_boxed:
                shown = f"{self._use_helper('py_boxed_repr')}(&*{value})"
            parts.append(f'format!("{fld.name}={{}}", {shown})')
        if any(m.name == "__repr__" for m in cls.methods):
            body = "self.__repr__().unwrap_or_default()"
        elif not cls.shows_fields:
            body = f'"<{cls.shown or cls.name} object>".to_string()'
        elif parts:
            body = f'format!("{cls.shown or cls.name}({{}})", [{", ".join(parts)}].join(", "))'
        else:
            body = f'"{cls.shown or cls.name}()".to_string()'
        return [
            "",
            f"    impl PyRepr for {_rust_ident(cls.name)} {{",
            "        fn py_repr(&self) -> String {",
            f"            {body}",
            "        }",
            "    }",
            "",
            f"    impl {_rust_ident(cls.name)} {{",
            "        pub fn __pyrs_repr(&self) -> String {",
            "            self.py_repr()",
            "        }",
            "    }",
        ]

    def _emit_py_class(self, cls: ClassIR) -> str:
        py_name = py_class_ident(cls.name)
        cname = _rust_ident(cls.name)
        # `eq` generates the whole comparison slot, so it cannot be combined with own methods.
        own_order = cls.python_order or any(m.name in _ORDER_METHODS for m in cls.methods)
        as_tuple = self._compares_like_tuple(cls)
        comparable = self._is_comparable(cls)
        pyclass_attrs = [f'name = "{cls.name}"']
        if comparable and not own_order and not as_tuple:
            pyclass_attrs.append("eq")
        if cls.order and not as_tuple:
            pyclass_attrs.append("ord")
        pyclass_attrs.append("from_py_object")
        py_derives = ["Clone", "PartialEq"] if comparable else ["Clone"]
        hashed_by_fields = self._is_hashed_by_fields(cls)
        if cls.hashable:
            pyclass_attrs += ["frozen"] if hashed_by_fields else ["frozen", "hash"]
            py_derives += ["Eq", "Hash"]
        if cls.order:
            py_derives.append("PartialOrd")
        lines: list[str] = [
            f"    #[pyclass({', '.join(pyclass_attrs)})]",
            f"    #[derive({', '.join(py_derives)})]",
            f"    struct {py_name} {{",
            f"        inner: core_impl::{cname},",
            "    }",
            "",
        ]
        if hashed_by_fields or cls.python_order:
            made = [f"self.{_rust_ident(f.name)}().into_bound_py_any(py)?" for f in cls.fields]
            kind = f"[Bound<'py, PyAny>; {len(made)}]"
            lines += [
                f"    impl {py_name} {{",
                "        fn __pyrs_fields<'py>(&self, py: Python<'py>) "
                "-> PyResult<Bound<'py, pyo3::types::PyTuple>> {",
                "            #[allow(unused_imports)]",
                "            use pyo3::IntoPyObjectExt;",
                f"            let fields: {kind} = [{', '.join(made)}];",
                "            pyo3::types::PyTuple::new(py, fields)",
                "        }",
                "    }",
                "",
            ]
        lines += [
            "    #[pymethods]",
            f"    impl {py_name} {{",
        ]

        # #[new] constructor with signature for default values
        sig_parts: list[str] = []
        new_params: list[str] = []
        field_inits: list[str] = []
        has_defaults = any(
            f.default is not None or f.default_factory is not None for f in cls.fields
        )
        for fld in cls.fields:
            fname = _rust_ident(fld.name)
            py_ty = self._py_rust_type(fld.ty)
            if fld.default is not None or fld.default_factory is not None:
                sig_parts.append(f"{fname}=None")
                # If field is already OptionalType, still accept Option<PyInner> = None
                if isinstance(fld.ty, OptionalType):
                    new_params.append(f"{fname}: {py_ty}")
                    val_core = self._py_to_core(fld.ty, fname)
                    if fld.default is not None and not isinstance(fld.default, NoneExpr):
                        def_code = self._emit_outside(fld.default)
                        val_core = f"({val_core}).or_else(|| {def_code})"
                else:
                    new_params.append(f"{fname}: Option<{py_ty}>")
                    if fld.default_factory == "list":
                        def_code = "Vec::new()"
                    elif fld.default_factory == "dict":
                        def_code = "PyDictMap::default()"
                    elif fld.default_factory == "set":
                        def_code = "core_impl::SetTable::new()"
                    else:
                        assert fld.default is not None
                        def_code = self._emit_outside(fld.default)
                    conv = self._py_to_core(fld.ty, "__v")
                    val_core = f"{fname}.map(|__v| {conv}).unwrap_or_else(|| {def_code})"
            else:
                sig_parts.append(fname)
                new_params.append(f"{fname}: {py_ty}")
                val_core = self._py_to_core(fld.ty, fname)

            if fld.is_boxed:
                field_inits.append(f"{fname}: core_impl::{self._boxed(fld.ty)}::new({val_core})")
            elif val_core == fname:
                field_inits.append(fname)
            else:
                field_inits.append(f"{fname}: {val_core}")

        if cls.init is not None:
            lines += self._emit_constructor(cls)
        else:
            lines.append("        #[new]")
            if has_defaults:
                lines.append(f"        #[pyo3(signature = ({', '.join(sig_parts)}))]")
            lines.append(f"        fn new({', '.join(new_params)}) -> Self {{")
            lines.append(
                f"            Self {{ inner: core_impl::{cname} {{ {', '.join(field_inits)} }} }}"
            )
            lines.append("        }")
        if as_tuple:
            lines += [
                "        fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, "
                "op: pyo3::pyclass::CompareOp) -> PyResult<Bound<'py, PyAny>> {",
                "            let left = Self::__pyrs_tuple(slf)?;",
                "            let right = match other.cast::<Self>() {",
                "                Ok(same) => Self::__pyrs_tuple(same)?.into_any(),",
                "                Err(_) => other.clone(),",
                "            };",
                "            if !right.is_instance_of::<pyo3::types::PyTuple>() {",
                "                return Ok(slf.py().NotImplemented().into_bound(slf.py()));",
                "            }",
                "            left.rich_compare(right, op)",
                "        }",
            ]
        elif comparable and own_order:
            lines.append("        fn __eq__(&self, other: &Self) -> bool {")
            lines.append("            self == other")
            lines.append("        }")

        if hashed_by_fields:
            lines += [
                "        fn __hash__(&self, __py: Python<'_>) -> PyResult<isize> {",
                "            self.__pyrs_fields(__py)?.hash()",
                "        }",
            ]
        for op in ("lt", "le", "gt", "ge") if cls.python_order and not as_tuple else ():
            lines += [
                f"        fn __{op}__(&self, __py: Python<'_>, other: &Self) -> PyResult<bool> {{",
                f"            self.__pyrs_fields(__py)?.{op}(other.__pyrs_fields(__py)?)",
                "        }",
            ]

        lines += self._emit_class_attributes(cls)

        # Getters and setters
        for fld in cls.fields:
            if any(isinstance(t, DequeType) for t in walk(fld.ty)):
                continue  # not visible from Python
            fname = _rust_ident(fld.name)
            py_ty = self._py_rust_type(fld.ty)
            if fld.is_boxed:
                core_val = f"(*self.inner.{fname}).clone()"
            elif fld.ty.is_copy:
                core_val = f"self.inner.{fname}"
            else:
                core_val = f"self.inner.{fname}.clone()"
            ret_expr = self._core_to_py(fld.ty, core_val)
            lines.append("        #[getter]")
            lines.append(f"        fn {fname}(&self) -> {py_ty} {{")
            lines.append(f"            {ret_expr}")
            lines.append("        }")
            if not cls.frozen:
                conv_in = self._py_to_core(fld.ty, "value")
                assign_val = (
                    f"core_impl::{self._boxed(fld.ty)}::new({conv_in})" if fld.is_boxed else conv_in
                )
                lines.append(f"        #[setter({fld.name})]")
                lines.append(f"        fn set_{fld.name}(&mut self, value: {py_ty}) {{")
                lines.append(f"            self.inner.{fname} = {assign_val};")
                lines.append("        }")

        # Auto __repr__ unless user defined __repr__
        user_methods = {m.name for m in cls.methods}
        if "__repr__" not in user_methods and cls.shows_fields:
            lines.append("        fn __repr__(&self) -> String {")
            lines.append("            self.inner.__pyrs_repr()")
            lines.append("        }")

        if cls.own_iterator:
            itself = "PyRef<'_, Self>"
            lines += [
                f"        fn __iter__(slf: {itself}) -> {itself} {{",
                "            slf",
                "        }",
            ]

        # User-defined methods
        for m in cls.methods:
            mname = _rust_ident(m.name)
            ret_rust = self._py_rust_type(m.return_ty)
            if m.name in _COMPILED_ONLY:
                continue
            if m.name.startswith(SETTER_PREFIX):
                field = m.name.removeprefix(SETTER_PREFIX)
                value = m.params[0]
                core = self._py_to_core(value.ty, "value")
                lines += [
                    f"        #[setter({field})]",
                    f"        fn set_{field}(&mut self, __py: Python<'_>, "
                    f"value: {self._py_rust_type(value.ty)}) -> PyResult<()> {{",
                    f"            let value = {core};",
                    f"            __py.detach(|| self.inner.{mname}(value)).map_err(map_err)",
                    "        }",
                ]
                continue
            if m.name == "__len__":
                lines += [
                    "        fn __len__(&self) -> PyResult<usize> {",
                    "            let n = self.inner.__len__().map_err(map_err)?;",
                    "            usize::try_from(n).map_err(|_| {",
                    '                PyValueError::new_err("__len__() should return >= 0")',
                    "            })",
                    "        }",
                ]
                continue
            if m.iterator:
                lines += self._emit_py_generator(cls, m)
                continue
            if m.kind == "property":
                lines.append("        #[getter]")
                lines.append(
                    f"        fn {mname}(&self, __py: Python<'_>) -> PyResult<{ret_rust}> {{"
                )
                call = f"__py.detach(|| self.inner.{mname}()).map_err(map_err)"
                if self._contains_class(m.return_ty):
                    wrapped = self._core_to_py(m.return_ty, "__res")
                    lines.append(f"            let __res = {call}?;")
                    lines.append(f"            Ok({wrapped})")
                else:
                    lines.append(f"            {call}")
                lines.append("        }")
            elif m.kind == "staticmethod":
                lines.append("        #[staticmethod]")
                lines += self._py_signature(m.params, "        ")
                p_sig = ", ".join(
                    ["__py: Python<'_>"]
                    + [f"{_rust_ident(p.name)}: {self._py_rust_type(p.ty)}" for p in m.params]
                )
                c_args = ", ".join(self._py_to_core(p.ty, _rust_ident(p.name)) for p in m.params)
                lines.append(f"        fn {mname}({p_sig}) -> PyResult<{ret_rust}> {{")
                if refuses := self._changed_arguments(m, f"{cls.name}.{m.name}"):
                    lines += [*refuses, "        }"]
                    continue
                call = f"__py.detach(|| core_impl::{cname}::{mname}({c_args})).map_err(map_err)"
                if self._contains_class(m.return_ty):
                    wrapped = self._core_to_py(m.return_ty, "__res")
                    lines.append(f"            let __res = {call}?;")
                    lines.append(f"            Ok({wrapped})")
                else:
                    lines.append(f"            {call}")
                lines.append("        }")
            else:
                lines += self._py_signature(m.params, "        ")
                self_sig = "&mut self" if m.self_mut else "&self"
                p_list = [self_sig, "__py: Python<'_>"] + [
                    f"{_rust_ident(p.name)}: {self._py_rust_type(p.ty)}" for p in m.params
                ]
                c_args = ", ".join(self._py_to_core(p.ty, _rust_ident(p.name)) for p in m.params)
                given = ", ".join(p_list)
                lines.append(f"        fn {mname}({given}) -> PyResult<{ret_rust}> {{")
                if refuses := self._changed_arguments(m, f"{cls.name}.{m.name}"):
                    lines += [*refuses, "        }"]
                    continue
                call = f"__py.detach(|| self.inner.{mname}({c_args})).map_err(map_err)"
                if self._contains_class(m.return_ty):
                    wrapped = self._core_to_py(m.return_ty, "__res")
                    lines.append(f"            let __res = {call}?;")
                    lines.append(f"            Ok({wrapped})")
                else:
                    lines.append(f"            {call}")
                lines.append("        }")

        lines.append("    }")
        return "\n".join(lines)


GENERATOR_CLASS = """
    #[pyclass(name = "generator")]
    struct PyrsGenerator {
        values: Py<pyo3::types::PyIterator>,
        end: Option<PyErr>,
    }

    #[pymethods]
    impl PyrsGenerator {
        fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }
        fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
            match self.values.bind(py).clone().next() {
                Some(value) => value.map(|v| Some(v.unbind())),
                None => self.end.take().map_or(Ok(None), Err),
            }
        }
    }"""
