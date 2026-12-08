"""Emit safe Rust 2024 + PyO3 0.29 code from py-rs Typed IR."""

from __future__ import annotations

import math

from pyrs.ir import (
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BinOpKind,
    BoolOpExpr,
    BoolOpKind,
    BreakStmt,
    CallExpr,
    CmpOpKind,
    CompareExpr,
    ConstExpr,
    ContinueStmt,
    DeclLocalStmt,
    DictLitExpr,
    DictType,
    Expr,
    ExprStmt,
    ForDictItemsStmt,
    ForEachStmt,
    ForRangeStmt,
    FunctionIR,
    IfExpExpr,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    ListLitExpr,
    ListType,
    MathCallExpr,
    MathConstExpr,
    MethodCallExpr,
    ModuleIR,
    PassStmt,
    PyrsType,
    ReturnStmt,
    SliceExpr,
    Stmt,
    TupleLitExpr,
    TupleType,
    TupleUnpackStmt,
    Type,
    UnaryOpExpr,
    UnaryOpKind,
    VarExpr,
    WhileStmt,
)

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
    return f"r#{name}" if name in RUST_KEYWORDS else name


def _strip_outer_parens(code: str) -> str:
    """Remove redundant matching outermost parentheses (e.g., `(a < b)` -> `a < b`)."""
    while len(code) >= 2 and code[0] == "(" and code[-1] == ")":
        depth = 0
        matched_end = False
        for idx, ch in enumerate(code):
            if ch == "(":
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


def _rust_string_literal(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace("\0", "\\0")
    )
    return f'"{escaped}".to_string()'


def _rust_float_literal(value: float) -> str:
    if math.isnan(value):
        return "f64::NAN"
    if math.isinf(value):
        return "f64::INFINITY" if value > 0 else "f64::NEG_INFINITY"
    text = repr(float(value))
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}_f64"


HELPER_DEFS: dict[str, str] = {
    "py_floor_div_i64": """\
    #[inline]
    fn py_floor_div_i64(a: i64, b: i64) -> Result<i64, CoreError> {
        if b == 0 {
            return Err(CoreError::ZeroDivision("integer division or modulo by zero"));
        }
        if a == i64::MIN && b == -1 {
            return Err(CoreError::Overflow("integer overflow in floor division"));
        }
        let q = a / b;
        let r = a % b;
        if r != 0 && (r < 0) != (b < 0) {
            Ok(q - 1)
        } else {
            Ok(q)
        }
    }""",
    "py_mod_i64": """\
    #[inline]
    fn py_mod_i64(a: i64, b: i64) -> Result<i64, CoreError> {
        if b == 0 {
            return Err(CoreError::ZeroDivision("integer modulo by zero"));
        }
        if a == i64::MIN && b == -1 {
            return Ok(0);
        }
        let r = a % b;
        if r != 0 && (r < 0) != (b < 0) {
            Ok(r + b)
        } else {
            Ok(r)
        }
    }""",
    "py_div_f64": """\
    #[inline]
    fn py_div_f64(a: f64, b: f64) -> Result<f64, CoreError> {
        if b == 0.0 {
            return Err(CoreError::ZeroDivision("float division by zero"));
        }
        Ok(a / b)
    }""",
    "py_floor_div_f64": """\
    #[inline]
    fn py_floor_div_f64(a: f64, b: f64) -> Result<f64, CoreError> {
        if b == 0.0 {
            return Err(CoreError::ZeroDivision("float floor division by zero"));
        }
        Ok((a / b).floor())
    }""",
    "py_mod_f64": """\
    #[inline]
    fn py_mod_f64(a: f64, b: f64) -> Result<f64, CoreError> {
        if b == 0.0 {
            return Err(CoreError::ZeroDivision("float modulo by zero"));
        }
        let r = a % b;
        if r != 0.0 && (r < 0.0) != (b < 0.0) {
            Ok(r + b)
        } else {
            Ok(r)
        }
    }""",
    "py_pow_i64": """\
    #[inline]
    fn py_pow_i64(base: i64, exp: i64) -> Result<i64, CoreError> {
        if exp < 0 {
            return Err(CoreError::Value(
                "negative exponent requires float operands in py-rs",
            ));
        }
        let exp_u32 = u32::try_from(exp)
            .map_err(|_| CoreError::Overflow("exponent out of range for i64"))?;
        base.checked_pow(exp_u32)
            .ok_or(CoreError::Overflow("integer overflow in exponentiation"))
    }""",
    "py_lshift_i64": """\
    #[inline]
    fn py_lshift_i64(a: i64, b: i64) -> Result<i64, CoreError> {
        if b < 0 {
            return Err(CoreError::Value("negative shift count"));
        }
        let shift = u32::try_from(b)
            .map_err(|_| CoreError::Overflow("shift count out of range for i64"))?;
        a.checked_shl(shift)
            .ok_or(CoreError::Overflow("shift count out of range for i64"))
    }""",
    "py_rshift_i64": """\
    #[inline]
    fn py_rshift_i64(a: i64, b: i64) -> Result<i64, CoreError> {
        if b < 0 {
            return Err(CoreError::Value("negative shift count"));
        }
        if b >= 64 {
            return Ok(if a < 0 { -1 } else { 0 });
        }
        Ok(a >> (b as u32))
    }""",
    "py_abs_i64": """\
    #[inline]
    fn py_abs_i64(a: i64) -> Result<i64, CoreError> {
        a.checked_abs()
            .ok_or(CoreError::Overflow("integer overflow in abs()"))
    }""",
    "py_checked_add": """\
    #[inline]
    fn py_checked_add(a: i64, b: i64) -> Result<i64, CoreError> {
        a.checked_add(b)
            .ok_or(CoreError::Overflow("integer overflow in addition"))
    }""",
    "py_checked_sub": """\
    #[inline]
    fn py_checked_sub(a: i64, b: i64) -> Result<i64, CoreError> {
        a.checked_sub(b)
            .ok_or(CoreError::Overflow("integer overflow in subtraction"))
    }""",
    "py_checked_mul": """\
    #[inline]
    fn py_checked_mul(a: i64, b: i64) -> Result<i64, CoreError> {
        a.checked_mul(b)
            .ok_or(CoreError::Overflow("integer overflow in multiplication"))
    }""",
    "py_checked_neg": """\
    #[inline]
    fn py_checked_neg(a: i64) -> Result<i64, CoreError> {
        a.checked_neg()
            .ok_or(CoreError::Overflow("integer overflow in negation"))
    }""",
    "py_list_get": """\
    #[inline]
    fn py_list_get<T: Clone>(xs: &[T], idx: i64) -> Result<T, CoreError> {
        let len = xs.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("list index out of range"));
        }
        Ok(xs[norm as usize].clone())
    }""",
    "py_list_set": """\
    #[inline]
    fn py_list_set<T>(xs: &mut [T], idx: i64, val: T) -> Result<(), CoreError> {
        let len = xs.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("list assignment index out of range"));
        }
        xs[norm as usize] = val;
        Ok(())
    }""",
    "py_list_pop": """\
    #[inline]
    fn py_list_pop<T>(xs: &mut Vec<T>) -> Result<T, CoreError> {
        xs.pop().ok_or(CoreError::Index("pop from empty list"))
    }""",
    "py_list_slice": """\
    #[inline]
    fn py_list_slice<T: Clone>(xs: &[T], start: Option<i64>, stop: Option<i64>) -> Vec<T> {
        let len = xs.len() as i64;
        let clamp = |v: i64| -> usize {
            let norm = if v < 0 { v + len } else { v };
            if norm < 0 {
                0
            } else if norm > len {
                len as usize
            } else {
                norm as usize
            }
        };
        let lo = start.map(clamp).unwrap_or(0);
        let hi = stop.map(clamp).unwrap_or(xs.len());
        if lo >= hi {
            Vec::new()
        } else {
            xs[lo..hi].to_vec()
        }
    }""",
    "py_str_get": """\
    #[inline]
    fn py_str_get(s: &str, idx: i64) -> Result<String, CoreError> {
        let chars: Vec<char> = s.chars().collect();
        let len = chars.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("string index out of range"));
        }
        Ok(chars[norm as usize].to_string())
    }""",
    "py_str_slice": """\
    #[inline]
    fn py_str_slice(s: &str, start: Option<i64>, stop: Option<i64>) -> String {
        let chars: Vec<char> = s.chars().collect();
        let len = chars.len() as i64;
        let clamp = |v: i64| -> usize {
            let norm = if v < 0 { v + len } else { v };
            if norm < 0 {
                0
            } else if norm > len {
                len as usize
            } else {
                norm as usize
            }
        };
        let lo = start.map(clamp).unwrap_or(0);
        let hi = stop.map(clamp).unwrap_or(chars.len());
        if lo >= hi {
            String::new()
        } else {
            chars[lo..hi].iter().collect()
        }
    }""",
    "py_str_split": """\
    #[inline]
    fn py_str_split(s: &str, sep: &str) -> Result<Vec<String>, CoreError> {
        if sep.is_empty() {
            return Err(CoreError::Value("empty separator"));
        }
        Ok(s.split(sep).map(|part| part.to_string()).collect())
    }""",
    "py_math_sqrt": """\
    #[inline]
    fn py_math_sqrt(x: f64) -> Result<f64, CoreError> {
        if x < 0.0 {
            return Err(CoreError::Value("math domain error"));
        }
        Ok(x.sqrt())
    }""",
    "py_math_log": """\
    #[inline]
    fn py_math_log(x: f64) -> Result<f64, CoreError> {
        if x <= 0.0 {
            return Err(CoreError::Value("math domain error"));
        }
        Ok(x.ln())
    }""",
    "py_math_log10": """\
    #[inline]
    fn py_math_log10(x: f64) -> Result<f64, CoreError> {
        if x <= 0.0 {
            return Err(CoreError::Value("math domain error"));
        }
        Ok(x.log10())
    }""",
    "PyRange": """\
    struct PyRange {
        current: i64,
        stop: i64,
        step: i64,
    }

    impl PyRange {
        #[inline]
        fn new(start: i64, stop: i64, step: i64) -> Result<Self, CoreError> {
            if step == 0 {
                return Err(CoreError::Value("range() arg 3 must not be zero"));
            }
            Ok(Self {
                current: start,
                stop,
                step,
            })
        }
    }

    impl Iterator for PyRange {
        type Item = i64;

        #[inline]
        fn next(&mut self) -> Option<i64> {
            if (self.step > 0 && self.current < self.stop)
                || (self.step < 0 && self.current > self.stop)
            {
                let val = self.current;
                self.current = self.current.wrapping_add(self.step);
                Some(val)
            } else {
                None
            }
        }
    }""",
}

INDEX_ERROR_HELPERS = frozenset({"py_list_get", "py_list_set", "py_list_pop", "py_str_get"})


class _RustEmitter:
    def __init__(self, module: ModuleIR) -> None:
        self.module = module
        self._helpers: list[str] = []
        self._helper_set: set[str] = set()
        self._tmp_counter = 0
        self._uses_index_error = False
        self._uses_key_error = False

    def _use_helper(self, name: str) -> str:
        if name in INDEX_ERROR_HELPERS:
            self._uses_index_error = True
        if name not in self._helper_set:
            self._helper_set.add(name)
            self._helpers.append(name)
        return name

    def _next_tmp(self, prefix: str = "tmp") -> str:
        idx = self._tmp_counter
        self._tmp_counter += 1
        return f"__pyrs_{prefix}_{idx}"

    def emit(self) -> str:
        func_blocks = [self._emit_core_function(fn) for fn in self.module.functions]

        core_error_variants = [
            "        ZeroDivision(&'static str),",
            "        Value(&'static str),",
            "        Overflow(&'static str),",
        ]
        if self._uses_index_error:
            core_error_variants.append("        Index(&'static str),")
        if self._uses_key_error:
            core_error_variants.append("        Key(&'static str),")

        lines: list[str] = [
            "// Generated by py-rs. Do not edit manually.",
            "",
            "mod core_impl {",
            "    #![forbid(unsafe_code)]",
            "",
            "    #[allow(dead_code)]",
            "    #[derive(Debug, Clone, PartialEq, Eq)]",
            "    pub enum CoreError {",
            *core_error_variants,
            "    }",
        ]

        for helper_name in self._helpers:
            lines.append("")
            lines.append(HELPER_DEFS[helper_name])

        for block in func_blocks:
            lines.append("")
            lines.append(block)

        exc_imports = ["PyOverflowError", "PyValueError", "PyZeroDivisionError"]
        if self._uses_index_error:
            exc_imports.append("PyIndexError")
        if self._uses_key_error:
            exc_imports.append("PyKeyError")
        exc_imports.sort()

        map_err_arms = [
            "            CoreError::ZeroDivision(msg) => PyZeroDivisionError::new_err(msg),",
            "            CoreError::Value(msg) => PyValueError::new_err(msg),",
            "            CoreError::Overflow(msg) => PyOverflowError::new_err(msg),",
        ]
        if self._uses_index_error:
            map_err_arms.append("            CoreError::Index(msg) => PyIndexError::new_err(msg),")
        if self._uses_key_error:
            map_err_arms.append("            CoreError::Key(msg) => PyKeyError::new_err(msg),")

        lines.extend(
            [
                "}",
                "",
                "#[pyo3::pymodule]",
                f"mod {_rust_ident(self.module.name)} {{",
                "    use super::core_impl::{self, CoreError};",
                f"    use pyo3::exceptions::{{{', '.join(exc_imports)}}};",
                "    use pyo3::prelude::*;",
                "",
                "    fn map_err(err: CoreError) -> PyErr {",
                "        match err {",
                *map_err_arms,
                "        }",
                "    }",
            ]
        )

        for fn in self.module.functions:
            lines.append("")
            lines.append(self._emit_py_wrapper(fn))

        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    def _emit_py_wrapper(self, fn: FunctionIR) -> str:
        params_sig = ", ".join(f"{_rust_ident(p.name)}: {p.ty.rust_type()}" for p in fn.params)
        call_args = ", ".join(_rust_ident(p.name) for p in fn.params)
        ret_rust = fn.return_ty.rust_type()
        fname = _rust_ident(fn.name)
        return (
            "    #[pyfunction]\n"
            f"    fn {fname}({params_sig}) -> PyResult<{ret_rust}> {{\n"
            f"        core_impl::{fname}({call_args}).map_err(map_err)\n"
            "    }"
        )

    def _emit_core_function(self, fn: FunctionIR) -> str:
        params_sig = ", ".join(
            f"{'mut ' if p.is_mut else ''}{_rust_ident(p.name)}: {p.ty.rust_type()}"
            for p in fn.params
        )
        ret_rust = fn.return_ty.rust_type()
        fname = _rust_ident(fn.name)
        body_lines: list[str] = []
        for stmt in fn.body:
            body_lines.extend(self._emit_stmt(stmt, indent=8, checked=fn.checked_overflow))

        if fn.return_ty == Type.VOID and (not fn.body or not isinstance(fn.body[-1], ReturnStmt)):
            body_lines.append("        Ok(())")

        header = f"    pub fn {fname}({params_sig}) -> Result<{ret_rust}, CoreError> {{"
        if not body_lines:
            return f"{header}\n        Ok(())\n    }}"
        return f"{header}\n" + "\n".join(body_lines) + "\n    }"

    def _emit_ref_expr(self, expr: Expr, *, checked: bool) -> str:
        """Emit a borrowed reference (`&expr`) without unnecessary cloning for VarExpr."""
        if isinstance(expr, VarExpr):
            return f"&{_rust_ident(expr.name)}"
        return f"&({self._emit_expr(expr, checked=checked)})"

    def _emit_stmt(self, stmt: Stmt, *, indent: int, checked: bool) -> list[str]:
        pad = " " * indent

        if isinstance(stmt, DeclLocalStmt):
            mut_kw = "mut " if stmt.is_mut else ""
            return [f"{pad}let {mut_kw}{_rust_ident(stmt.name)}: {stmt.ty.rust_type()};"]

        if isinstance(stmt, AssignStmt):
            val_code = self._emit_expr(stmt.value, checked=checked)
            ident = _rust_ident(stmt.target)
            if stmt.is_declaration:
                mut_kw = "mut " if stmt.is_mut else ""
                return [f"{pad}let {mut_kw}{ident}: {stmt.target_ty.rust_type()} = {val_code};"]
            return [f"{pad}{ident} = {val_code};"]

        if isinstance(stmt, IndexAssignStmt):
            ident = _rust_ident(stmt.target)
            idx_code = _strip_outer_parens(self._emit_expr(stmt.index, checked=checked))
            val_code = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            tmp_val = self._next_tmp("val")
            if isinstance(stmt.container_ty, ListType):
                helper = self._use_helper("py_list_set")
                return [
                    f"{pad}let {tmp_val} = {val_code};",
                    f"{pad}{helper}(&mut {ident}, {idx_code}, {tmp_val})?;",
                ]
            if isinstance(stmt.container_ty, DictType):
                return [
                    f"{pad}let {tmp_val} = {val_code};",
                    f"{pad}{ident}.insert({idx_code}, {tmp_val});",
                ]
            raise AssertionError(f"Unsupported index assignment container: {stmt.container_ty!r}")

        if isinstance(stmt, TupleUnpackStmt):
            tmp = self._next_tmp("unpack")
            val_code = self._emit_expr(stmt.value, checked=checked)
            lines = [f"{pad}let {tmp} = {val_code};"]
            for idx, (target, ty, is_decl, is_mut) in enumerate(
                zip(
                    stmt.targets,
                    stmt.target_tys,
                    stmt.is_declarations,
                    stmt.is_muts,
                    strict=True,
                )
            ):
                ident = _rust_ident(target)
                field_access = f"{tmp}.{idx}"
                if is_decl:
                    mut_kw = "mut " if is_mut else ""
                    lines.append(f"{pad}let {mut_kw}{ident}: {ty.rust_type()} = {field_access};")
                else:
                    lines.append(f"{pad}{ident} = {field_access};")
            return lines

        if isinstance(stmt, AugAssignStmt):
            ident = _rust_ident(stmt.target)
            rhs = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            if stmt.target_ty == Type.STR and stmt.op == BinOpKind.ADD:
                return [f"{pad}{ident}.push_str(&({rhs}));"]
            if (
                not checked
                and stmt.target_ty == Type.INT
                and stmt.op
                in (
                    BinOpKind.ADD,
                    BinOpKind.SUB,
                    BinOpKind.MULT,
                    BinOpKind.BIT_AND,
                    BinOpKind.BIT_OR,
                    BinOpKind.BIT_XOR,
                )
            ):
                return [f"{pad}{ident} {stmt.op.value}= {rhs};"]
            if stmt.target_ty == Type.FLOAT and stmt.op in (
                BinOpKind.ADD,
                BinOpKind.SUB,
                BinOpKind.MULT,
            ):
                rhs_f = f"({rhs} as f64)" if stmt.value.ty == Type.INT else rhs
                return [f"{pad}{ident} {stmt.op.value}= {rhs_f};"]
            synthetic = BinOpExpr(
                op=stmt.op,
                left=VarExpr(stmt.target, stmt.target_ty),
                right=stmt.value,
                ty=stmt.target_ty,
            )
            val_code = self._emit_expr(synthetic, checked=checked)
            return [f"{pad}{ident} = {val_code};"]

        if isinstance(stmt, IfStmt):
            cond = _strip_outer_parens(self._emit_expr(stmt.test, checked=checked))
            lines = [f"{pad}if {cond} {{"]
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            if stmt.orelse:
                if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], IfStmt):
                    elif_lines = self._emit_stmt(stmt.orelse[0], indent=indent, checked=checked)
                    elif_lines[0] = f"{pad}}} else {elif_lines[0].lstrip()}"
                    lines.extend(elif_lines)
                    return lines
                lines.append(f"{pad}}} else {{")
                for s in stmt.orelse:
                    lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            lines.append(f"{pad}}}")
            return lines

        if isinstance(stmt, WhileStmt):
            cond = _strip_outer_parens(self._emit_expr(stmt.test, checked=checked))
            lines = [f"{pad}while {cond} {{"]
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            lines.append(f"{pad}}}")
            return lines

        if isinstance(stmt, ForRangeStmt):
            target = _rust_ident(stmt.target)
            mut_kw = "mut " if stmt.is_mut else ""
            start_code = self._emit_expr(stmt.start, checked=checked)
            stop_code = self._emit_expr(stmt.stop, checked=checked)
            if stmt.step is None:
                iter_code = f"{start_code}..{stop_code}"
            elif (
                isinstance(stmt.step, ConstExpr)
                and isinstance(stmt.step.value, int)
                and stmt.step.value > 0
            ):
                iter_code = f"({start_code}..{stop_code}).step_by({stmt.step.value}usize)"
            else:
                self._use_helper("PyRange")
                step_code = self._emit_expr(stmt.step, checked=checked)
                iter_code = f"PyRange::new({start_code}, {stop_code}, {step_code})?"

            lines = [f"{pad}for {mut_kw}{target} in {iter_code} {{"]
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            lines.append(f"{pad}}}")
            return lines

        if isinstance(stmt, ForEachStmt):
            target = _rust_ident(stmt.target)
            mut_kw = "mut " if stmt.is_mut else ""
            iter_ref = self._emit_ref_expr(stmt.iterable, checked=checked)
            if isinstance(stmt.iterable.ty, ListType):
                iter_code = f"({iter_ref}).iter().cloned()"
            elif isinstance(stmt.iterable.ty, DictType):
                iter_code = f"({iter_ref}).keys().cloned()"
            else:
                raise AssertionError(f"Unsupported ForEachStmt iterable: {stmt.iterable.ty!r}")
            lines = [f"{pad}for {mut_kw}{target} in {iter_code} {{"]
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            lines.append(f"{pad}}}")
            return lines

        if isinstance(stmt, ForDictItemsStmt):
            k_ident = _rust_ident(stmt.key_target)
            v_ident = _rust_ident(stmt.val_target)
            k_mut = "mut " if stmt.key_is_mut else ""
            v_mut = "mut " if stmt.val_is_mut else ""
            dict_ref = self._emit_ref_expr(stmt.dict_expr, checked=checked)
            iter_code = f"({dict_ref}).iter().map(|(k, v)| (k.clone(), v.clone()))"
            lines = [f"{pad}for ({k_mut}{k_ident}, {v_mut}{v_ident}) in {iter_code} {{"]
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            lines.append(f"{pad}}}")
            return lines

        if isinstance(stmt, ReturnStmt):
            if stmt.value is None:
                return [f"{pad}return Ok(());"]
            val_code = self._emit_expr(stmt.value, checked=checked)
            if not isinstance(stmt.value, TupleLitExpr):
                val_code = _strip_outer_parens(val_code)
            return [f"{pad}return Ok({val_code});"]

        if isinstance(stmt, BreakStmt):
            return [f"{pad}break;"]

        if isinstance(stmt, ContinueStmt):
            return [f"{pad}continue;"]

        if isinstance(stmt, PassStmt):
            return []

        if isinstance(stmt, ExprStmt):
            if isinstance(stmt.value, MethodCallExpr) and stmt.value.ty == Type.VOID:
                return [f"{pad}{self._emit_method_call(stmt.value, checked=checked)};"]
            expr_code = self._emit_expr(stmt.value, checked=checked)
            return [f"{pad}let _ = {expr_code};"]

        raise AssertionError(f"Unhandled statement node: {stmt!r}")

    def _as_float(self, expr: Expr, *, checked: bool) -> str:
        code = self._emit_expr(expr, checked=checked)
        if expr.ty == Type.INT:
            return f"({code} as f64)"
        return code

    def _emit_expr(self, expr: Expr, *, checked: bool) -> str:
        if isinstance(expr, ConstExpr):
            if expr.ty == Type.INT:
                assert isinstance(expr.value, int)
                if expr.value == -(2**63):
                    return "i64::MIN"
                return f"{expr.value}_i64"
            if expr.ty == Type.FLOAT:
                assert isinstance(expr.value, (int, float))
                return _rust_float_literal(float(expr.value))
            if expr.ty == Type.BOOL:
                return "true" if expr.value else "false"
            if expr.ty == Type.STR:
                assert isinstance(expr.value, str)
                return _rust_string_literal(expr.value)
            return "()"

        if isinstance(expr, VarExpr):
            ident = _rust_ident(expr.name)
            if not expr.ty.is_copy:
                return f"{ident}.clone()"
            return ident

        if isinstance(expr, ListLitExpr):
            if not expr.elements:
                return "Vec::new()"
            elems = ", ".join(self._emit_expr(e, checked=checked) for e in expr.elements)
            return f"vec![{elems}]"

        if isinstance(expr, TupleLitExpr):
            elems = [
                (
                    self._emit_expr(e, checked=checked)
                    if isinstance(e, TupleLitExpr)
                    else _strip_outer_parens(self._emit_expr(e, checked=checked))
                )
                for e in expr.elements
            ]
            if len(elems) == 1:
                return f"({elems[0]},)"
            return "(" + ", ".join(elems) + ")"

        if isinstance(expr, DictLitExpr):
            if not expr.keys:
                return "std::collections::HashMap::new()"
            tmp = self._next_tmp("dict")
            insert_parts = [
                f"{tmp}.insert({self._emit_expr(k, checked=checked)}, "
                f"{self._emit_expr(v, checked=checked)})"
                for k, v in zip(expr.keys, expr.values, strict=True)
            ]
            inserts = "; ".join(insert_parts)
            return f"{{ let mut {tmp} = std::collections::HashMap::new(); {inserts}; {tmp} }}"

        if isinstance(expr, IndexExpr):
            if isinstance(expr.value.ty, ListType):
                helper = self._use_helper("py_list_get")
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                idx = self._emit_expr(expr.index, checked=checked)
                return f"{helper}({ref_val}, {idx})?"
            if isinstance(expr.value.ty, DictType):
                self._uses_key_error = True
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                k = self._emit_ref_expr(expr.index, checked=checked)
                return f'({ref_val}).get({k}).cloned().ok_or(CoreError::Key("key not found"))?'
            if isinstance(expr.value.ty, TupleType):
                assert isinstance(expr.index, ConstExpr) and isinstance(expr.index.value, int)
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                suffix = "" if expr.ty.is_copy else ".clone()"
                return f"({ref_val}).{expr.index.value}{suffix}"
            if expr.value.ty == Type.STR:
                helper = self._use_helper("py_str_get")
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                idx = self._emit_expr(expr.index, checked=checked)
                return f"{helper}({ref_val}, {idx})?"

        if isinstance(expr, SliceExpr):
            start_code = (
                f"Some({self._emit_expr(expr.start, checked=checked)})"
                if expr.start is not None
                else "None"
            )
            stop_code = (
                f"Some({self._emit_expr(expr.stop, checked=checked)})"
                if expr.stop is not None
                else "None"
            )
            ref_val = self._emit_ref_expr(expr.value, checked=checked)
            if isinstance(expr.value.ty, ListType):
                helper = self._use_helper("py_list_slice")
                return f"{helper}({ref_val}, {start_code}, {stop_code})"
            if expr.value.ty == Type.STR:
                helper = self._use_helper("py_str_slice")
                return f"{helper}({ref_val}, {start_code}, {stop_code})"

        if isinstance(expr, MethodCallExpr):
            return self._emit_method_call(expr, checked=checked)

        if isinstance(expr, MathConstExpr):
            return {
                "pi": "std::f64::consts::PI",
                "e": "std::f64::consts::E",
                "inf": "f64::INFINITY",
            }[expr.name]

        if isinstance(expr, MathCallExpr):
            return self._emit_math_call(expr, checked=checked)

        if isinstance(expr, UnaryOpExpr):
            inner = self._emit_expr(expr.operand, checked=checked)
            if expr.op == UnaryOpKind.NEG:
                if checked and expr.ty == Type.INT:
                    return f"{self._use_helper('py_checked_neg')}({inner})?"
                return f"(-{inner})"
            if expr.op == UnaryOpKind.POS:
                return inner
            if expr.op == UnaryOpKind.NOT:
                return f"(!({inner}))"
            if expr.op == UnaryOpKind.INVERT:
                return f"(!({inner}))"

        if isinstance(expr, BinOpExpr):
            return self._emit_binop(expr, checked=checked)

        if isinstance(expr, BoolOpExpr):
            joiner = " && " if expr.op == BoolOpKind.AND else " || "
            parts = [f"({self._emit_expr(v, checked=checked)})" for v in expr.values]
            return f"({joiner.join(parts)})"

        if isinstance(expr, CompareExpr):
            return self._emit_compare(expr, checked=checked)

        if isinstance(expr, IfExpExpr):
            test = self._emit_expr(expr.test, checked=checked)
            body = (
                self._as_float(expr.body, checked=checked)
                if expr.ty == Type.FLOAT
                else self._emit_expr(expr.body, checked=checked)
            )
            orelse = (
                self._as_float(expr.orelse, checked=checked)
                if expr.ty == Type.FLOAT
                else self._emit_expr(expr.orelse, checked=checked)
            )
            return f"(if {test} {{ {body} }} else {{ {orelse} }})"

        if isinstance(expr, CallExpr):
            return self._emit_call(expr, checked=checked)

        raise AssertionError(f"Unhandled expression node: {expr!r}")

    def _emit_math_call(self, expr: MathCallExpr, *, checked: bool) -> str:
        name = expr.name
        if name == "pow":
            a0 = self._as_float(expr.args[0], checked=checked)
            a1 = self._as_float(expr.args[1], checked=checked)
            return f"({a0}).powf({a1})"
        a0 = self._as_float(expr.args[0], checked=checked)
        if name == "sqrt":
            return f"{self._use_helper('py_math_sqrt')}({a0})?"
        if name == "log":
            return f"{self._use_helper('py_math_log')}({a0})?"
        if name == "log10":
            return f"{self._use_helper('py_math_log10')}({a0})?"
        if name == "floor":
            return f"(({a0}).floor() as i64)"
        if name == "ceil":
            return f"(({a0}).ceil() as i64)"
        if name == "fabs":
            return f"({a0}).abs()"
        if name == "isnan":
            return f"({a0}).is_nan()"
        if name == "isinf":
            return f"({a0}).is_infinite()"
        # sin, cos, tan, exp
        return f"({a0}).{name}()"

    def _emit_method_call(self, expr: MethodCallExpr, *, checked: bool) -> str:
        method = expr.method
        if isinstance(expr.receiver.ty, ListType):
            assert isinstance(expr.receiver, VarExpr)
            ident = _rust_ident(expr.receiver.name)
            if method == "append":
                arg = _strip_outer_parens(self._emit_expr(expr.args[0], checked=checked))
                return f"{ident}.push({arg})"
            if method == "pop":
                helper = self._use_helper("py_list_pop")
                return f"{helper}(&mut {ident})?"

        if expr.receiver.ty == Type.STR:
            ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
            if method == "strip":
                return f"({ref_s}).trim().to_string()"
            if method == "lstrip":
                return f"({ref_s}).trim_start().to_string()"
            if method == "rstrip":
                return f"({ref_s}).trim_end().to_string()"
            if method == "lower":
                return f"({ref_s}).to_lowercase()"
            if method == "upper":
                return f"({ref_s}).to_uppercase()"
            if method == "startswith":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_s}).starts_with(({arg_ref}).as_str())"
            if method == "endswith":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_s}).ends_with(({arg_ref}).as_str())"
            if method == "split_whitespace":
                return (
                    f"({ref_s}).split_whitespace().map(|s| s.to_string()).collect::<Vec<String>>()"
                )
            if method == "split":
                helper = self._use_helper("py_str_split")
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {arg_ref})?"
            if method == "join":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({arg_ref}).join(({ref_s}).as_str())"

        if isinstance(expr.receiver.ty, DictType):
            if method == "get":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                k_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                default_code = self._emit_expr(expr.args[1], checked=checked)
                return f"({ref_d}).get({k_ref}).cloned().unwrap_or_else(|| {default_code})"

        raise AssertionError(f"Unhandled method call: {expr!r}")

    def _emit_binop(self, expr: BinOpExpr, *, checked: bool) -> str:
        op = expr.op
        if expr.ty == Type.STR and op == BinOpKind.ADD:
            l_code = self._emit_expr(expr.left, checked=checked)
            r_code = self._emit_expr(expr.right, checked=checked)
            return f'format!("{{}}{{}}", {l_code}, {r_code})'

        if expr.ty == Type.FLOAT:
            l_code = self._as_float(expr.left, checked=checked)
            r_code = self._as_float(expr.right, checked=checked)
            if op == BinOpKind.DIV:
                return f"{self._use_helper('py_div_f64')}({l_code}, {r_code})?"
            if op == BinOpKind.FLOOR_DIV:
                return f"{self._use_helper('py_floor_div_f64')}({l_code}, {r_code})?"
            if op == BinOpKind.MOD:
                return f"{self._use_helper('py_mod_f64')}({l_code}, {r_code})?"
            if op == BinOpKind.POW:
                return f"({l_code}).powf({r_code})"
            return f"({l_code} {op.value} {r_code})"

        l_code = self._emit_expr(expr.left, checked=checked)
        r_code = self._emit_expr(expr.right, checked=checked)
        if op == BinOpKind.FLOOR_DIV:
            return f"{self._use_helper('py_floor_div_i64')}({l_code}, {r_code})?"
        if op == BinOpKind.MOD:
            return f"{self._use_helper('py_mod_i64')}({l_code}, {r_code})?"
        if op == BinOpKind.POW:
            return f"{self._use_helper('py_pow_i64')}({l_code}, {r_code})?"
        if op == BinOpKind.LSHIFT:
            return f"{self._use_helper('py_lshift_i64')}({l_code}, {r_code})?"
        if op == BinOpKind.RSHIFT:
            return f"{self._use_helper('py_rshift_i64')}({l_code}, {r_code})?"

        if checked:
            if op == BinOpKind.ADD:
                return f"{self._use_helper('py_checked_add')}({l_code}, {r_code})?"
            if op == BinOpKind.SUB:
                return f"{self._use_helper('py_checked_sub')}({l_code}, {r_code})?"
            if op == BinOpKind.MULT:
                return f"{self._use_helper('py_checked_mul')}({l_code}, {r_code})?"

        return f"({l_code} {op.value} {r_code})"

    def _emit_compare_pair(
        self,
        op: CmpOpKind,
        left_code: str,
        left_ty: PyrsType,
        right_code: str,
        right_ty: PyrsType,
    ) -> str:
        if op in (CmpOpKind.IN, CmpOpKind.NOT_IN):
            neg = "!" if op == CmpOpKind.NOT_IN else ""
            if right_ty == Type.STR:
                return f"({neg}({right_code}).contains(({left_code}).as_str()))"
            if isinstance(right_ty, ListType):
                if left_ty == Type.INT and right_ty.elem == Type.FLOAT:
                    left_code = f"&({left_code} as f64)"
                return f"({neg}({right_code}).contains({left_code}))"
            if isinstance(right_ty, DictType):
                return f"({neg}({right_code}).contains_key({left_code}))"

        if left_ty == Type.INT and right_ty == Type.FLOAT:
            left_code = f"({left_code} as f64)"
        elif left_ty == Type.FLOAT and right_ty == Type.INT:
            right_code = f"({right_code} as f64)"
        return f"({left_code} {op.value} {right_code})"

    def _emit_compare(self, expr: CompareExpr, *, checked: bool) -> str:
        if len(expr.ops) == 1:
            op = expr.ops[0]
            if op in (CmpOpKind.IN, CmpOpKind.NOT_IN):
                comp = expr.comparators[0]
                if (
                    isinstance(comp.ty, ListType)
                    and expr.left.ty == Type.INT
                    and comp.ty.elem == Type.FLOAT
                ):
                    l_code = self._emit_expr(expr.left, checked=checked)
                else:
                    l_code = self._emit_ref_expr(expr.left, checked=checked)
                r_code = self._emit_ref_expr(comp, checked=checked)
                return self._emit_compare_pair(op, l_code, expr.left.ty, r_code, comp.ty)
            l_code = self._emit_expr(expr.left, checked=checked)
            r_code = self._emit_expr(expr.comparators[0], checked=checked)
            return self._emit_compare_pair(op, l_code, expr.left.ty, r_code, expr.comparators[0].ty)

        # Chained comparison: bind each operand once in short-circuiting nested blocks.
        operands: list[Expr] = [expr.left, *expr.comparators]
        first_tmp = self._next_tmp("cmp")
        first_val = self._emit_expr(operands[0], checked=checked)

        def build_chain(idx: int, prev_tmp: str, prev_ty: PyrsType) -> str:
            cur_tmp = self._next_tmp("cmp")
            cur_val = self._emit_expr(operands[idx + 1], checked=checked)
            cur_ty = operands[idx + 1].ty
            cmp_expr = self._emit_compare_pair(expr.ops[idx], prev_tmp, prev_ty, cur_tmp, cur_ty)
            if idx == len(expr.ops) - 1:
                return f"{{ let {cur_tmp} = {cur_val}; {_strip_outer_parens(cmp_expr)} }}"
            rest = build_chain(idx + 1, cur_tmp, cur_ty)
            return f"{{ let {cur_tmp} = {cur_val}; {cmp_expr} && {rest} }}"

        inner = build_chain(0, first_tmp, operands[0].ty)
        return f"{{ let {first_tmp} = {first_val}; {inner} }}"

    def _emit_call(self, expr: CallExpr, *, checked: bool) -> str:
        if not expr.is_builtin:
            args_code = ", ".join(self._emit_expr(a, checked=checked) for a in expr.args)
            return f"{_rust_ident(expr.func_name)}({args_code})?"

        name = expr.func_name
        if name == "len":
            arg = expr.args[0]
            if isinstance(arg.ty, TupleType):
                return f"{len(arg.ty.elems)}_i64"
            ref_a = self._emit_ref_expr(arg, checked=checked)
            if arg.ty == Type.STR:
                return f"(({ref_a}).chars().count() as i64)"
            return f"(({ref_a}).len() as i64)"
        if name == "int":
            arg = expr.args[0]
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.INT:
                return code
            if arg.ty == Type.FLOAT:
                return f"({code} as i64)"
            if arg.ty == Type.BOOL:
                return f"(if {code} {{ 1_i64 }} else {{ 0_i64 }})"
        if name == "float":
            arg = expr.args[0]
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.FLOAT:
                return code
            if arg.ty == Type.INT:
                return f"({code} as f64)"
            if arg.ty == Type.BOOL:
                return f"(if {code} {{ 1.0_f64 }} else {{ 0.0_f64 }})"
        if name == "bool":
            arg = expr.args[0]
            if arg.ty == Type.STR or isinstance(arg.ty, (ListType, DictType)):
                ref_a = self._emit_ref_expr(arg, checked=checked)
                return f"(!({ref_a}).is_empty())"
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.BOOL:
                return code
            if arg.ty == Type.INT:
                return f"({code} != 0_i64)"
            if arg.ty == Type.FLOAT:
                return f"({code} != 0.0_f64)"
        if name == "abs":
            arg = expr.args[0]
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.INT:
                return f"{self._use_helper('py_abs_i64')}({code})?"
            return f"({code}).abs()"
        if name in ("min", "max"):
            a0, a1 = expr.args
            if expr.ty == Type.INT:
                c0 = self._emit_expr(a0, checked=checked)
                c1 = self._emit_expr(a1, checked=checked)
                return f"({c0}).{name}({c1})"
            c0 = self._as_float(a0, checked=checked)
            c1 = self._as_float(a1, checked=checked)
            return f"({c0}).{name}({c1})"

        raise AssertionError(f"Unhandled builtin call: {expr!r}")


def emit_module(module: ModuleIR) -> str:
    """Emit complete safe Rust + PyO3 source code for a typed ModuleIR."""
    return _RustEmitter(module).emit()
