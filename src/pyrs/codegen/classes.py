"""Dataclass core and PyO3 code emission mixin."""

from __future__ import annotations

from pyrs.codegen.helpers import (
    _rust_ident,
)
from pyrs.ir import (
    ClassIR,
    ClassType,
    MethodIR,
    NoneExpr,
    OptionalType,
    ParamMode,
    PyrsType,
    ReturnStmt,
    Type,
)


class _ClassesMixin:
    """Dataclass core and PyO3 code emission mixin."""

    def _emit_core_class(self, cls: ClassIR) -> str:
        derives = ["Debug", "Clone", "PartialEq"]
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
                assert isinstance(fld.ty, OptionalType)
                rty = f"Option<Box<{fld.ty.inner.rust_type()}>>"
            else:
                rty = fld.ty.rust_type()
            lines.append(f"        pub {fname}: {rty},")
        lines.append("    }")

        if cls.methods:
            lines.append("")
            lines.append(f"    impl {cname} {{")
            for m in cls.methods:
                lines.append(self._emit_core_method(cls, m))
            lines.append("    }")
        return "\n".join(lines)

    def _emit_core_method(self, cls: ClassIR, m: MethodIR) -> str:
        self._cur_param_modes = {p.name: p.mode for p in m.params}
        param_parts: list[str] = []
        if m.kind in ("instance", "property"):
            self._cur_param_modes["self"] = ParamMode.BORROW_MUT if m.self_mut else ParamMode.BORROW
            param_parts.append("&mut self" if m.self_mut else "&self")
        for p in m.params:
            ident = _rust_ident(p.name)
            rty = p.ty.rust_type()
            mut_kw = "mut " if p.is_mut else ""
            param_parts.append(f"{mut_kw}{ident}: {rty}")
        params_sig = ", ".join(param_parts)
        ret_rust = m.return_ty.rust_type()
        mname = _rust_ident(m.name)
        body_lines: list[str] = []
        for idx, stmt in enumerate(m.body):
            is_tail = idx == len(m.body) - 1 and isinstance(stmt, ReturnStmt)
            if is_tail:
                assert isinstance(stmt, ReturnStmt)
                body_lines.extend(
                    self._emit_tail_return(stmt, indent=12, checked=m.checked_overflow)
                )
            else:
                body_lines.extend(self._emit_stmt(stmt, indent=12, checked=m.checked_overflow))
        if m.return_ty == Type.VOID and (not m.body or not isinstance(m.body[-1], ReturnStmt)):
            body_lines.append("            Ok(())")
        header = f"        pub fn {mname}({params_sig}) -> Result<{ret_rust}, CoreError> {{"
        if not body_lines:
            return f"{header}\n            Ok(())\n        }}"
        return f"{header}\n" + "\n".join(body_lines) + "\n        }"

    def _emit_py_repr_field(self, var_expr: str, ty: PyrsType) -> str:
        if ty == Type.STR:
            return f"format!(\"'{{}}'\", {var_expr})"
        if ty == Type.BOOL:
            return f'(if {var_expr} {{ "True".to_string() }} else {{ "False".to_string() }})'
        if ty == Type.FLOAT:
            return (
                f'{{ let __s = format!("{{}}", {var_expr}); '
                "if __s.contains('.') || __s.contains('e') { __s } else { format!(\"{__s}.0\") } }"
            )
        if isinstance(ty, ClassType):
            return f"Py{ty.name} {{ inner: ({var_expr}).clone() }}.__repr__()"
        if isinstance(ty, OptionalType):
            inner_r = self._emit_py_repr_field("__v", ty.inner)
            return f'match &{var_expr} {{ Some(__v) => {inner_r}, None => "None".to_string() }}'
        return f'format!("{{:?}}", {var_expr})'

    def _emit_py_class(self, cls: ClassIR) -> str:
        py_name = f"Py{cls.name}"
        cname = _rust_ident(cls.name)
        pyclass_attrs = [f'name = "{cls.name}"', "eq"]
        if cls.order:
            pyclass_attrs.append("ord")
        pyclass_attrs.append("from_py_object")
        py_derives = ["Clone", "PartialEq"]
        if cls.order:
            py_derives.append("PartialOrd")
        lines: list[str] = [
            f"    #[pyclass({', '.join(pyclass_attrs)})]",
            f"    #[derive({', '.join(py_derives)})]",
            f"    struct {py_name} {{",
            f"        inner: core_impl::{cname},",
            "    }",
            "",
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
                        def_code = self._emit_expr(fld.default, checked=False)
                        val_core = f"({val_core}).or_else(|| {def_code})"
                else:
                    new_params.append(f"{fname}: Option<{py_ty}>")
                    if fld.default_factory == "list":
                        def_code = "Vec::new()"
                    elif fld.default_factory == "dict":
                        def_code = "std::collections::HashMap::new()"
                    elif fld.default_factory == "set":
                        def_code = "std::collections::HashSet::new()"
                    else:
                        assert fld.default is not None
                        def_code = self._emit_expr(fld.default, checked=False)
                    conv = self._py_to_core(fld.ty, "__v")
                    val_core = f"{fname}.map(|__v| {conv}).unwrap_or_else(|| {def_code})"
            else:
                sig_parts.append(fname)
                new_params.append(f"{fname}: {py_ty}")
                val_core = self._py_to_core(fld.ty, fname)

            if fld.is_boxed:
                field_inits.append(f"{fname}: ({val_core}).map(Box::new)")
            elif val_core == fname:
                field_inits.append(fname)
            else:
                field_inits.append(f"{fname}: {val_core}")

        lines.append("        #[new]")
        if has_defaults:
            lines.append(f"        #[pyo3(signature = ({', '.join(sig_parts)}))]")
        lines.append(f"        fn new({', '.join(new_params)}) -> Self {{")
        lines.append(
            f"            Self {{ inner: core_impl::{cname} {{ {', '.join(field_inits)} }} }}"
        )
        lines.append("        }")

        # Getters and setters
        for fld in cls.fields:
            fname = _rust_ident(fld.name)
            py_ty = self._py_rust_type(fld.ty)
            if fld.is_boxed:
                core_val = f"self.inner.{fname}.as_deref().cloned()"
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
                assign_val = f"({conv_in}).map(Box::new)" if fld.is_boxed else conv_in
                lines.append(f"        #[setter({fld.name})]")
                lines.append(f"        fn set_{fld.name}(&mut self, value: {py_ty}) {{")
                lines.append(f"            self.inner.{fname} = {assign_val};")
                lines.append("        }")

        # Auto __repr__ unless user defined __repr__
        user_methods = {m.name for m in cls.methods}
        if "__repr__" not in user_methods:
            repr_parts: list[str] = []
            for fld in cls.fields:
                fname = _rust_ident(fld.name)
                if fld.is_boxed:
                    acc = f"self.inner.{fname}.as_deref().cloned()"
                else:
                    acc = f"self.inner.{fname}"
                r_expr = self._emit_py_repr_field(acc, fld.ty)
                repr_parts.append(f'format!("{fld.name}={{}}", {r_expr})')
            joined = ", ".join(repr_parts)
            lines.append("        fn __repr__(&self) -> String {")
            if repr_parts:
                lines.append(f'            format!("{cls.name}({{}})", [{joined}].join(", "))')
            else:
                lines.append(f'            "{cls.name}()".to_string()')
            lines.append("        }")

        # User-defined methods
        for m in cls.methods:
            mname = _rust_ident(m.name)
            ret_rust = self._py_rust_type(m.return_ty)
            if m.name == "__len__":
                lines.append("        fn __len__(&self) -> PyResult<usize> {")
                lines.append(
                    "            self.inner.__len__().map(|v| v as usize).map_err(map_err)"
                )
                lines.append("        }")
                continue
            if m.kind == "property":
                lines.append("        #[getter]")
                lines.append(
                    f"        fn {mname}(&self, py: Python<'_>) -> PyResult<{ret_rust}> {{"
                )
                call = f"py.detach(|| self.inner.{mname}()).map_err(map_err)"
                if self._contains_class(m.return_ty):
                    wrapped = self._core_to_py(m.return_ty, "__res")
                    lines.append(f"            let __res = {call}?;")
                    lines.append(f"            Ok({wrapped})")
                else:
                    lines.append(f"            {call}")
                lines.append("        }")
            elif m.kind == "staticmethod":
                lines.append("        #[staticmethod]")
                p_sig = ", ".join(
                    ["py: Python<'_>"]
                    + [f"{_rust_ident(p.name)}: {self._py_rust_type(p.ty)}" for p in m.params]
                )
                c_args = ", ".join(self._py_to_core(p.ty, _rust_ident(p.name)) for p in m.params)
                lines.append(f"        fn {mname}({p_sig}) -> PyResult<{ret_rust}> {{")
                call = f"py.detach(|| core_impl::{cname}::{mname}({c_args})).map_err(map_err)"
                if self._contains_class(m.return_ty):
                    wrapped = self._core_to_py(m.return_ty, "__res")
                    lines.append(f"            let __res = {call}?;")
                    lines.append(f"            Ok({wrapped})")
                else:
                    lines.append(f"            {call}")
                lines.append("        }")
            else:
                self_sig = "&mut self" if m.self_mut else "&self"
                p_list = [self_sig, "py: Python<'_>"] + [
                    f"{_rust_ident(p.name)}: {self._py_rust_type(p.ty)}" for p in m.params
                ]
                c_args = ", ".join(self._py_to_core(p.ty, _rust_ident(p.name)) for p in m.params)
                lines.append(f"        fn {mname}({', '.join(p_list)}) -> PyResult<{ret_rust}> {{")
                call = f"py.detach(|| self.inner.{mname}({c_args})).map_err(map_err)"
                if self._contains_class(m.return_ty):
                    wrapped = self._core_to_py(m.return_ty, "__res")
                    lines.append(f"            let __res = {call}?;")
                    lines.append(f"            Ok({wrapped})")
                else:
                    lines.append(f"            {call}")
                lines.append("        }")

        lines.append("    }")
        return "\n".join(lines)
