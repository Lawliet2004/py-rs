"""Emit safe Rust 2024 + PyO3 0.30 code from py-rs Typed IR."""

from __future__ import annotations

from pyrs.codegen.builtins import _BuiltinsMixin
from pyrs.codegen.classes import _ClassesMixin
from pyrs.codegen.exprs import _ExprsMixin
from pyrs.codegen.helpers import (
    EXC_TO_PYO3,
    EXC_TO_VARIANT,
    HELPER_DEFS,
    INDEX_ERROR_HELPERS,
    _rust_ident,
    _strip_outer_parens,
)
from pyrs.codegen.methods import _MethodsMixin
from pyrs.codegen.stmts import _StmtsMixin
from pyrs.ir import (
    ArrayType,
    ClassIR,
    ClassType,
    DictType,
    Expr,
    FunctionIR,
    ListType,
    ModuleIR,
    OptionalType,
    ParamMode,
    PyrsType,
    ReturnStmt,
    SetType,
    Stmt,
    TupleLitExpr,
    TupleType,
    Type,
    UnionType,
    VarExpr,
)


class _RustEmitter(
    _ClassesMixin,
    _StmtsMixin,
    _ExprsMixin,
    _MethodsMixin,
    _BuiltinsMixin,
):
    """Emit safe Rust 2024 + PyO3 0.30 code from a ModuleIR."""

    def __init__(
        self,
        module: ModuleIR,
        *,
        use_runtime_crate: bool = False,
        source_locations: bool = False,
    ) -> None:
        self.module = module
        self._use_runtime_crate = use_runtime_crate
        self._source_locations = source_locations
        self._func_map: dict[str, FunctionIR] = {fn.name: fn for fn in module.functions}
        self._exc_map = {e.name: e for e in module.exceptions}
        self._class_map: dict[str, ClassIR] = {c.name: c for c in module.classes}
        self._union_types: dict[str, UnionType] = {}
        self._cur_param_modes: dict[str, ParamMode] = {}
        self._loop_break_flag: str | None = None
        self._loop_label: str | None = None
        self._loop_depth: int = 0
        self._try_label: str | None = None
        self._active_exc_var: str | None = None
        self._finally_stack: list[tuple[tuple[Stmt, ...], int]] = []
        self._helpers: list[str] = []
        self._helper_set: set[str] = set()
        self._tmp_counter = 0
        self._uses_index_error = False
        self._uses_key_error = False
        self._uses_type_error = False
        self._uses_runtime_error = False
        self._uses_assertion_error = False
        self._uses_not_implemented_error = False
        self._uses_error_message = False

    def _use_helper(self, name: str) -> str:
        if name in INDEX_ERROR_HELPERS:
            self._uses_index_error = True
        if name not in self._helper_set:
            self._helper_set.add(name)
            self._helpers.append(name)
        return name

    def _mark_exc_used(self, exc_name: str) -> None:
        if exc_name == "IndexError":
            self._uses_index_error = True
        elif exc_name == "KeyError":
            self._uses_key_error = True
        elif exc_name == "TypeError":
            self._uses_type_error = True
        elif exc_name == "RuntimeError":
            self._uses_runtime_error = True
        elif exc_name == "AssertionError":
            self._uses_assertion_error = True
        elif exc_name == "NotImplementedError":
            self._uses_not_implemented_error = True
        elif exc_name == "LookupError":
            self._uses_index_error = True
            self._uses_key_error = True

    def _prop(self, expr_code: str) -> str:
        """Propagate a Result: `?` outside try, or `break 'try_N Err(e)` inside try."""
        if self._try_label is None:
            return f"{expr_code}?"
        return (
            f"match {expr_code} {{ Ok(__v) => __v, Err(__e) => break '{self._try_label} Err(__e) }}"
        )

    def _raise_err_expr(self, err_code: str, *, pad: str, indent: int, checked: bool) -> list[str]:
        if self._try_label is not None:
            return [f"{pad}break '{self._try_label} Err({err_code});"]
        lines: list[str] = []
        if self._finally_stack:
            tmp = self._next_tmp("err")
            lines.append(f"{pad}let {tmp} = {err_code};")
            saved_f = self._finally_stack
            self._finally_stack = []
            try:
                for fb in reversed(saved_f):
                    for s in fb:
                        lines.extend(self._emit_stmt(s, indent=indent, checked=checked))
            finally:
                self._finally_stack = saved_f
            lines.append(f"{pad}return Err({tmp});")
            return lines
        return [f"{pad}return Err({err_code});"]

    def _exc_ancestors(self, exc_name: str) -> set[str]:
        out = {exc_name}
        cur = exc_name
        while cur in self._exc_map:
            cur = self._exc_map[cur].base
            out.add(cur)
        if cur in ("IndexError", "KeyError"):
            out.add("LookupError")
        if cur in ("ZeroDivisionError", "OverflowError"):
            out.add("ArithmeticError")
        out.add("Exception")
        return out

    def _matching_patterns(self, exc_names: tuple[str, ...]) -> str:
        if not exc_names or "Exception" in exc_names:
            return "_"
        pats: list[str] = []
        target_set = set(exc_names)
        for ename in target_set:
            self._mark_exc_used(ename)
        for bname, variant in EXC_TO_VARIANT.items():
            if self._exc_ancestors(bname) & target_set:
                self._mark_exc_used(bname)
                pats.append(f"CoreError::{variant}(_)")
        for ce in self.module.exceptions:
            if self._exc_ancestors(ce.name) & target_set:
                pats.append(f"CoreError::Custom({ce.exc_id}_u32, _)")
        return " | ".join(pats) if pats else "_"

    def _next_tmp(self, prefix: str = "tmp") -> str:
        idx = self._tmp_counter
        self._tmp_counter += 1
        return f"__pyrs_{prefix}_{idx}"

    def _register_type(self, ty: PyrsType) -> None:
        if isinstance(ty, UnionType):
            if ty.enum_name not in self._union_types:
                self._union_types[ty.enum_name] = ty
            for v in ty.variants:
                self._register_type(v)
        elif isinstance(ty, (ListType, SetType)):
            self._register_type(ty.elem)
        elif isinstance(ty, OptionalType):
            self._register_type(ty.inner)
        elif isinstance(ty, DictType):
            self._register_type(ty.key)
            self._register_type(ty.value)
        elif isinstance(ty, TupleType):
            for e in ty.elems:
                self._register_type(e)

    def _collect_all_unions(self) -> None:
        for cls in self.module.classes:
            for fld in cls.fields:
                self._register_type(fld.ty)
            for m in cls.methods:
                for p in m.params:
                    self._register_type(p.ty)
                self._register_type(m.return_ty)
        for fn in self.module.functions:
            for p in fn.params:
                self._register_type(p.ty)
            self._register_type(fn.return_ty)

    def _emit_core_union(self, uty: UnionType) -> str:
        lines = [
            "    #[allow(non_camel_case_types, dead_code)]",
            "    #[derive(Debug, Clone, PartialEq)]",
            f"    pub enum {uty.enum_name} {{",
        ]
        for v in uty.variants:
            lines.append(f"        {uty.variant_name(v)}({v.rust_type()}),")
        lines.append("    }")
        return "\n".join(lines)

    def _emit_py_union(self, uty: UnionType) -> str:
        py_name = f"Py{uty.enum_name}"
        lines = [
            "    #[allow(non_camel_case_types)]",
            "    #[derive(FromPyObject, IntoPyObject, Clone)]",
            f"    enum {py_name} {{",
        ]
        for v in uty.variants:
            lines.append(f"        {uty.variant_name(v)}({self._py_rust_type(v)}),")
        lines.append("    }")
        lines.append(f"    impl From<{py_name}> for core_impl::{uty.enum_name} {{")
        lines.append(f"        fn from(val: {py_name}) -> Self {{")
        lines.append("            match val {")
        for v in uty.variants:
            vn = uty.variant_name(v)
            conv = self._py_to_core(v, "__v")
            lines.append(f"                {py_name}::{vn}(__v) => Self::{vn}({conv}),")
        lines.append("            }")
        lines.append("        }")
        lines.append("    }")
        lines.append(f"    impl From<core_impl::{uty.enum_name}> for {py_name} {{")
        lines.append(f"        fn from(val: core_impl::{uty.enum_name}) -> Self {{")
        lines.append("            match val {")
        for v in uty.variants:
            vn = uty.variant_name(v)
            conv = self._core_to_py(v, "__v")
            lines.append(
                f"                core_impl::{uty.enum_name}::{vn}(__v) => Self::{vn}({conv}),"
            )
        lines.append("            }")
        lines.append("        }")
        lines.append("    }")
        return "\n".join(lines)

    def _contains_class(self, ty: PyrsType) -> bool:
        if isinstance(ty, (ClassType, UnionType)):
            return True
        if isinstance(ty, (ListType, SetType)):
            return self._contains_class(ty.elem)
        if isinstance(ty, OptionalType):
            return self._contains_class(ty.inner)
        if isinstance(ty, DictType):
            return self._contains_class(ty.key) or self._contains_class(ty.value)
        if isinstance(ty, TupleType):
            return any(self._contains_class(e) for e in ty.elems)
        return False

    def _py_rust_type(self, ty: PyrsType) -> str:
        if isinstance(ty, ClassType):
            return f"Py{ty.name}"
        if isinstance(ty, UnionType):
            return f"Py{ty.enum_name}"
        if isinstance(ty, ListType):
            return f"Vec<{self._py_rust_type(ty.elem)}>"
        if isinstance(ty, SetType):
            return f"std::collections::HashSet<{self._py_rust_type(ty.elem)}>"
        if isinstance(ty, DictType):
            return (
                f"std::collections::HashMap<{self._py_rust_type(ty.key)}, "
                f"{self._py_rust_type(ty.value)}>"
            )
        if isinstance(ty, OptionalType):
            return f"Option<{self._py_rust_type(ty.inner)}>"
        if isinstance(ty, TupleType):
            if len(ty.elems) == 1:
                return f"({self._py_rust_type(ty.elems[0])},)"
            return "(" + ", ".join(self._py_rust_type(e) for e in ty.elems) + ")"
        return ty.rust_type()

    def _py_to_core(self, ty: PyrsType, expr: str) -> str:
        if not self._contains_class(ty):
            return expr
        if isinstance(ty, ClassType):
            return f"({expr}).inner"
        if isinstance(ty, UnionType):
            return f"({expr}).into()"
        if isinstance(ty, ListType):
            inner = self._py_to_core(ty.elem, "__v")
            return f"({expr}).into_iter().map(|__v| {inner}).collect::<Vec<_>>()"
        if isinstance(ty, OptionalType):
            inner = self._py_to_core(ty.inner, "__v")
            return f"({expr}).map(|__v| {inner})"
        if isinstance(ty, DictType):
            kc = self._py_to_core(ty.key, "__k")
            vc = self._py_to_core(ty.value, "__v")
            return (
                f"({expr}).into_iter().map(|(__k, __v)| ({kc}, {vc}))"
                ".collect::<std::collections::HashMap<_, _>>()"
            )
        if isinstance(ty, TupleType):
            parts = ", ".join(self._py_to_core(e, f"__t.{i}") for i, e in enumerate(ty.elems))
            if len(ty.elems) == 1:
                parts += ","
            return f"{{ let __t = {expr}; ({parts}) }}"
        return expr

    def _core_to_py(self, ty: PyrsType, expr: str) -> str:
        if not self._contains_class(ty):
            return expr
        if isinstance(ty, ClassType):
            return f"Py{ty.name} {{ inner: {expr} }}"
        if isinstance(ty, UnionType):
            return f"Py{ty.enum_name}::from({expr})"
        if isinstance(ty, ListType):
            inner = self._core_to_py(ty.elem, "__v")
            return f"({expr}).into_iter().map(|__v| {inner}).collect::<Vec<_>>()"
        if isinstance(ty, OptionalType):
            inner = self._core_to_py(ty.inner, "__v")
            return f"({expr}).map(|__v| {inner})"
        if isinstance(ty, DictType):
            kc = self._core_to_py(ty.key, "__k")
            vc = self._core_to_py(ty.value, "__v")
            return (
                f"({expr}).into_iter().map(|(__k, __v)| ({kc}, {vc}))"
                ".collect::<std::collections::HashMap<_, _>>()"
            )
        if isinstance(ty, TupleType):
            parts = ", ".join(self._core_to_py(e, f"__t.{i}") for i, e in enumerate(ty.elems))
            if len(ty.elems) == 1:
                parts += ","
            return f"{{ let __t = {expr}; ({parts}) }}"
        return expr

    def emit(self) -> str:
        self._collect_all_unions()
        class_blocks = [self._emit_core_class(cls) for cls in self.module.classes]
        func_blocks = [self._emit_core_function(fn) for fn in self.module.functions]

        core_error_variants = [
            "        ZeroDivision(String),",
            "        Value(String),",
            "        Overflow(String),",
        ]
        if self._uses_index_error:
            core_error_variants.append("        Index(String),")
        if self._uses_key_error:
            core_error_variants.append("        Key(String),")
        if self._uses_type_error:
            core_error_variants.append("        Type(String),")
        if self._uses_runtime_error:
            core_error_variants.append("        Runtime(String),")
        if self._uses_assertion_error:
            core_error_variants.append("        Assertion(String),")
        if self._uses_not_implemented_error:
            core_error_variants.append("        NotImplemented(String),")
        if self.module.exceptions:
            core_error_variants.append("        Custom(u32, String),")

        lines: list[str] = [
            "// Generated by py-rs. Do not edit manually.",
            "",
            "mod core_impl {",
            "    #![forbid(unsafe_code)]",
            "",
        ]
        if self._use_runtime_crate:
            lines.append("    #[allow(unused_imports)]")
            lines.append("    pub use pyrs_rt::*;")
        else:
            lines.extend(
                [
                    "    #[allow(dead_code)]",
                    "    #[derive(Debug, Clone, PartialEq, Eq)]",
                    "    pub enum CoreError {",
                    *core_error_variants,
                    "    }",
                ]
            )

        if self._uses_error_message and not self._use_runtime_crate:
            msg_arms = [
                "                CoreError::ZeroDivision(m) => m.clone(),",
                "                CoreError::Value(m) => m.clone(),",
                "                CoreError::Overflow(m) => m.clone(),",
            ]
            if self._uses_index_error:
                msg_arms.append("                CoreError::Index(m) => m.clone(),")
            if self._uses_key_error:
                msg_arms.append("                CoreError::Key(m) => m.clone(),")
            if self._uses_type_error:
                msg_arms.append("                CoreError::Type(m) => m.clone(),")
            if self._uses_runtime_error:
                msg_arms.append("                CoreError::Runtime(m) => m.clone(),")
            if self._uses_assertion_error:
                msg_arms.append("                CoreError::Assertion(m) => m.clone(),")
            if self._uses_not_implemented_error:
                msg_arms.append("                CoreError::NotImplemented(m) => m.clone(),")
            if self.module.exceptions:
                msg_arms.append("                CoreError::Custom(_, m) => m.clone(),")
            lines.extend(
                [
                    "",
                    "    impl CoreError {",
                    "        #[allow(dead_code)]",
                    "        pub fn message(&self) -> String {",
                    "            match self {",
                    *msg_arms,
                    "            }",
                    "        }",
                    "    }",
                ]
            )

        for c in self.module.constants:
            cname = _rust_ident(c.name)
            if c.ty == Type.STR:
                assert isinstance(c.value.value, str)
                esc = (
                    c.value.value.replace("\\", "\\\\")
                    .replace('"', '\\"')
                    .replace("\n", "\\n")
                    .replace("\r", "\\r")
                    .replace("\t", "\\t")
                )
                lines.append(f'    pub const {cname}: &str = "{esc}";')
            else:
                lit = self._emit_expr(c.value, checked=False)
                lines.append(f"    pub const {cname}: {c.ty.rust_type()} = {lit};")

        # Emit any helpers not provided by pyrs_rt (e.g. numpy ndarray helpers).
        if not self._use_runtime_crate:
            for helper_name in self._helpers:
                lines.append("")
                lines.append(HELPER_DEFS[helper_name])
        else:
            for helper_name in self._helpers:
                if helper_name in ("py_arr1_get", "py_arr1_set", "py_arr2_get", "py_arr2_set"):
                    lines.append("")
                    lines.append(HELPER_DEFS[helper_name])

        for uty in self._union_types.values():
            lines.append("")
            lines.append(self._emit_core_union(uty))

        for block in class_blocks:
            lines.append("")
            lines.append(block)

        for block in func_blocks:
            lines.append("")
            lines.append(block)

        if self._use_runtime_crate:
            exc_imports = [
                "PyAssertionError",
                "PyIndexError",
                "PyKeyError",
                "PyNotImplementedError",
                "PyOverflowError",
                "PyRuntimeError",
                "PyTypeError",
                "PyValueError",
                "PyZeroDivisionError",
            ]
            map_err_arms = [
                "            CoreError::ZeroDivision(msg) => PyZeroDivisionError::new_err(msg),",
                "            CoreError::Value(msg) => PyValueError::new_err(msg),",
                "            CoreError::Overflow(msg) => PyOverflowError::new_err(msg),",
                "            CoreError::Index(msg) => PyIndexError::new_err(msg),",
                "            CoreError::Key(msg) => PyKeyError::new_err(msg),",
                "            CoreError::Type(msg) => PyTypeError::new_err(msg),",
                "            CoreError::Runtime(msg) => PyRuntimeError::new_err(msg),",
                "            CoreError::Assertion(msg) => PyAssertionError::new_err(msg),",
                "            CoreError::NotImplemented(msg) => "
                "PyNotImplementedError::new_err(msg),",
            ]
            for ce in self.module.exceptions:
                map_err_arms.append(
                    f"            CoreError::Custom({ce.exc_id}_u32, msg) => "
                    f"super::{_rust_ident(ce.name)}::new_err(msg),"
                )
            map_err_arms.append(
                "            CoreError::Custom(_, msg) => "
                "pyo3::exceptions::PyException::new_err(msg),"
            )
        else:
            exc_imports = ["PyOverflowError", "PyValueError", "PyZeroDivisionError"]
            if self._uses_index_error:
                exc_imports.append("PyIndexError")
            if self._uses_key_error:
                exc_imports.append("PyKeyError")
            if self._uses_type_error:
                exc_imports.append("PyTypeError")
            if self._uses_runtime_error:
                exc_imports.append("PyRuntimeError")
            if self._uses_assertion_error:
                exc_imports.append("PyAssertionError")
            if self._uses_not_implemented_error:
                exc_imports.append("PyNotImplementedError")
            exc_imports.sort()

            map_err_arms = [
                "            CoreError::ZeroDivision(msg) => PyZeroDivisionError::new_err(msg),",
                "            CoreError::Value(msg) => PyValueError::new_err(msg),",
                "            CoreError::Overflow(msg) => PyOverflowError::new_err(msg),",
            ]
            if self._uses_index_error:
                map_err_arms.append(
                    "            CoreError::Index(msg) => PyIndexError::new_err(msg),"
                )
            if self._uses_key_error:
                map_err_arms.append("            CoreError::Key(msg) => PyKeyError::new_err(msg),")
            if self._uses_type_error:
                map_err_arms.append(
                    "            CoreError::Type(msg) => PyTypeError::new_err(msg),"
                )
            if self._uses_runtime_error:
                map_err_arms.append(
                    "            CoreError::Runtime(msg) => PyRuntimeError::new_err(msg),"
                )
            if self._uses_assertion_error:
                map_err_arms.append(
                    "            CoreError::Assertion(msg) => PyAssertionError::new_err(msg),"
                )
            if self._uses_not_implemented_error:
                map_err_arms.append(
                    "            CoreError::NotImplemented(msg) => "
                    "PyNotImplementedError::new_err(msg),"
                )
            for ce in self.module.exceptions:
                map_err_arms.append(
                    f"            CoreError::Custom({ce.exc_id}_u32, msg) => "
                    f"super::{_rust_ident(ce.name)}::new_err(msg),"
                )
            if self.module.exceptions:
                map_err_arms.append(
                    "            CoreError::Custom(_, msg) => "
                    "pyo3::exceptions::PyException::new_err(msg),"
                )

        lines.append("}")
        if self.module.exceptions:
            lines.append("")
            for ce in self.module.exceptions:
                base_rust = EXC_TO_PYO3.get(ce.base, _rust_ident(ce.base))
                lines.append(
                    f"pyo3::create_exception!({_rust_ident(self.module.name)}, "
                    f"{_rust_ident(ce.name)}, {base_rust});"
                )

        lines.extend(
            [
                "",
                "#[pyo3::pymodule]",
                f"mod {_rust_ident(self.module.name)} {{",
                "    use super::core_impl::{self, CoreError};",
                f"    use pyo3::exceptions::{{{', '.join(exc_imports)}}};",
                "    use pyo3::prelude::*;",
            ]
        )
        if self.module.uses_numpy:
            lines.append("    use numpy::IntoPyArray;")
        for ce in self.module.exceptions:
            lines.append("    #[pymodule_export]")
            lines.append(f"    use super::{_rust_ident(ce.name)};")
        if self.module.constants:
            lines.extend(
                [
                    "",
                    "    #[pymodule_init]",
                    "    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {",
                ]
            )
            for c in self.module.constants:
                cname = _rust_ident(c.name)
                lines.append(f'        m.add("{c.name}", core_impl::{cname})?;')
            lines.extend(["        Ok(())", "    }"])
        lines.extend(
            [
                "",
                "    fn map_err(err: CoreError) -> PyErr {",
                "        match err {",
                *map_err_arms,
                "        }",
                "    }",
            ]
        )

        for cls in self.module.classes:
            lines.append("")
            lines.append(self._emit_py_class(cls))

        for uty in self._union_types.values():
            lines.append("")
            lines.append(self._emit_py_union(uty))

        for fn in self.module.functions:
            if fn.is_private:
                continue
            lines.append("")
            lines.append(self._emit_py_wrapper(fn))

        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    def _emit_py_wrapper(self, fn: FunctionIR) -> str:
        has_array = any(isinstance(p.ty, ArrayType) for p in fn.params) or isinstance(
            fn.return_ty, ArrayType
        )
        lt = "<'py>" if has_array else ""
        py_lt = "'py" if has_array else "'_"
        py_params = [f"py: Python<{py_lt}>"]
        pre_lines: list[str] = []
        call_arg_list: list[str] = []
        for p in fn.params:
            ident = _rust_ident(p.name)
            if isinstance(p.ty, ArrayType):
                if p.mode == ParamMode.BORROW_MUT:
                    py_params.append(f"mut {ident}: {p.ty.py_param_type(mutable=True)}")
                    c_var = f"__v_{p.name}"
                    pre_lines.append(f"        let {c_var} = {ident}.as_array_mut();")
                    call_arg_list.append(c_var)
                elif p.mode == ParamMode.BORROW:
                    py_params.append(f"{ident}: {p.ty.py_param_type(mutable=False)}")
                    c_var = f"__v_{p.name}"
                    pre_lines.append(f"        let {c_var} = {ident}.as_array();")
                    call_arg_list.append(c_var)
                else:
                    py_params.append(f"{ident}: {p.ty.py_param_type(mutable=False)}")
                    c_var = f"__v_{p.name}"
                    pre_lines.append(f"        let {c_var} = {ident}.as_array().to_owned();")
                    call_arg_list.append(c_var)
            else:
                py_params.append(f"{ident}: {self._py_rust_type(p.ty)}")
                if self._contains_class(p.ty):
                    conv = self._py_to_core(p.ty, ident)
                    c_var = f"__c_{p.name}"
                    pre_lines.append(f"        let {c_var} = {conv};")
                    call_arg_list.append(f"&{c_var}" if p.mode == ParamMode.BORROW else c_var)
                else:
                    call_arg_list.append(f"&{ident}" if p.mode == ParamMode.BORROW else ident)

        params_sig = ", ".join(py_params)
        call_args = ", ".join(call_arg_list)
        ret_rust = (
            fn.return_ty.py_return_type()
            if isinstance(fn.return_ty, ArrayType)
            else self._py_rust_type(fn.return_ty)
        )
        fname = _rust_ident(fn.name)
        call_expr = f"py.detach(|| core_impl::{fname}({call_args})).map_err(map_err)"
        if isinstance(fn.return_ty, ArrayType):
            body = "\n".join(
                [
                    *pre_lines,
                    f"        let __res = {call_expr}?;",
                    "        Ok(__res.into_pyarray(py))",
                ]
            )
        elif self._contains_class(fn.return_ty):
            wrapped = self._core_to_py(fn.return_ty, "__res")
            body = "\n".join(
                [
                    *pre_lines,
                    f"        let __res = {call_expr}?;",
                    f"        Ok({wrapped})",
                ]
            )
        else:
            body = "\n".join([*pre_lines, f"        {call_expr}"])
        return (
            "    #[pyfunction]\n"
            f"    fn {fname}{lt}({params_sig}) -> PyResult<{ret_rust}> {{\n"
            f"{body}\n"
            "    }"
        )

    def _emit_core_function(self, fn: FunctionIR) -> str:
        self._cur_param_modes = {p.name: p.mode for p in fn.params}
        param_parts: list[str] = []
        for p in fn.params:
            ident = _rust_ident(p.name)
            if isinstance(p.ty, ArrayType):
                if p.mode == ParamMode.BORROW:
                    param_parts.append(f"{ident}: {p.ty.rust_view_type(mutable=False)}")
                elif p.mode == ParamMode.BORROW_MUT:
                    param_parts.append(f"mut {ident}: {p.ty.rust_view_type(mutable=True)}")
                else:
                    mut_kw = "mut " if p.is_mut else ""
                    param_parts.append(f"{mut_kw}{ident}: {p.ty.rust_type()}")
            else:
                rty = p.ty.rust_type()
                if p.mode == ParamMode.BORROW:
                    param_parts.append(f"{ident}: &{rty}")
                elif p.mode == ParamMode.BORROW_MUT:
                    param_parts.append(f"{ident}: &mut {rty}")
                else:
                    mut_kw = "mut " if p.is_mut else ""
                    param_parts.append(f"{mut_kw}{ident}: {rty}")
        params_sig = ", ".join(param_parts)
        ret_rust = fn.return_ty.rust_type()
        fname = _rust_ident(fn.name)
        body_lines: list[str] = []
        for idx, stmt in enumerate(fn.body):
            is_tail = idx == len(fn.body) - 1 and isinstance(stmt, ReturnStmt)
            if is_tail:
                assert isinstance(stmt, ReturnStmt)
                body_lines.extend(
                    self._emit_tail_return(stmt, indent=8, checked=fn.checked_overflow)
                )
            else:
                body_lines.extend(self._emit_stmt(stmt, indent=8, checked=fn.checked_overflow))

        if fn.return_ty == Type.VOID and (not fn.body or not isinstance(fn.body[-1], ReturnStmt)):
            body_lines.append("        Ok(())")

        header = f"    pub fn {fname}({params_sig}) -> Result<{ret_rust}, CoreError> {{"
        if not body_lines:
            return f"{header}\n        Ok(())\n    }}"
        return f"{header}\n" + "\n".join(body_lines) + "\n    }"

    def _emit_tail_return(self, stmt: ReturnStmt, *, indent: int, checked: bool) -> list[str]:
        pad = " " * indent
        if stmt.value is None:
            return [f"{pad}Ok(())"]
        val_code = self._emit_expr(stmt.value, checked=checked)
        if not isinstance(stmt.value, TupleLitExpr):
            val_code = _strip_outer_parens(val_code)
        return [f"{pad}Ok({val_code})"]

    def _emit_ref_expr(self, expr: Expr, *, checked: bool) -> str:
        """Emit a borrowed reference (`&expr`) without unnecessary cloning for VarExpr."""
        if isinstance(expr, VarExpr):
            mode = self._cur_param_modes.get(expr.name)
            ident = _rust_ident(expr.name)
            if mode in (ParamMode.BORROW, ParamMode.BORROW_MUT):
                return ident
            return f"&{ident}"
        return f"&({self._emit_expr(expr, checked=checked)})"

    def _emit_mut_ref_var(self, name: str) -> str:
        ident = _rust_ident(name)
        if self._cur_param_modes.get(name) == ParamMode.BORROW_MUT:
            return ident
        return f"&mut {ident}"


def emit_module(
    module: ModuleIR,
    *,
    use_runtime_crate: bool = False,
    source_locations: bool = False,
) -> str:
    """Emit complete safe Rust + PyO3 source code for a typed ModuleIR."""
    return _RustEmitter(
        module,
        use_runtime_crate=use_runtime_crate,
        source_locations=source_locations,
    ).emit()
