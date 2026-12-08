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
    Expr,
    ExprStmt,
    ForRangeStmt,
    FunctionIR,
    IfExpExpr,
    IfStmt,
    ModuleIR,
    PassStmt,
    ReturnStmt,
    Stmt,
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


class _RustEmitter:
    def __init__(self, module: ModuleIR) -> None:
        self.module = module
        self._helpers: list[str] = []
        self._helper_set: set[str] = set()
        self._tmp_counter = 0

    def _use_helper(self, name: str) -> str:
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

        lines: list[str] = [
            "// Generated by py-rs. Do not edit manually.",
            "",
            "mod core_impl {",
            "    #![forbid(unsafe_code)]",
            "",
            "    #[allow(dead_code)]",
            "    #[derive(Debug, Clone, PartialEq, Eq)]",
            "    pub enum CoreError {",
            "        ZeroDivision(&'static str),",
            "        Value(&'static str),",
            "        Overflow(&'static str),",
            "    }",
        ]

        for helper_name in self._helpers:
            lines.append("")
            lines.append(HELPER_DEFS[helper_name])

        for block in func_blocks:
            lines.append("")
            lines.append(block)

        lines.extend(
            [
                "}",
                "",
                "#[pyo3::pymodule]",
                f"mod {_rust_ident(self.module.name)} {{",
                "    use super::core_impl::{self, CoreError};",
                "    use pyo3::exceptions::{PyOverflowError, PyValueError, PyZeroDivisionError};",
                "    use pyo3::prelude::*;",
                "",
                "    fn map_err(err: CoreError) -> PyErr {",
                "        match err {",
                "            CoreError::ZeroDivision(msg) => PyZeroDivisionError::new_err(msg),",
                "            CoreError::Value(msg) => PyValueError::new_err(msg),",
                "            CoreError::Overflow(msg) => PyOverflowError::new_err(msg),",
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

        if fn.return_ty == Type.VOID and (
            not fn.body or not isinstance(fn.body[-1], ReturnStmt)
        ):
            body_lines.append("        Ok(())")

        header = f"    pub fn {fname}({params_sig}) -> Result<{ret_rust}, CoreError> {{"
        if not body_lines:
            return f"{header}\n        Ok(())\n    }}"
        return f"{header}\n" + "\n".join(body_lines) + "\n    }"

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

        if isinstance(stmt, AugAssignStmt):
            ident = _rust_ident(stmt.target)
            rhs = self._emit_expr(stmt.value, checked=checked)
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
            if (
                stmt.target_ty == Type.FLOAT
                and stmt.op in (BinOpKind.ADD, BinOpKind.SUB, BinOpKind.MULT)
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

        if isinstance(stmt, ReturnStmt):
            if stmt.value is None:
                return [f"{pad}return Ok(());"]
            val_code = self._emit_expr(stmt.value, checked=checked)
            return [f"{pad}return Ok({val_code});"]

        if isinstance(stmt, BreakStmt):
            return [f"{pad}break;"]

        if isinstance(stmt, ContinueStmt):
            return [f"{pad}continue;"]

        if isinstance(stmt, PassStmt):
            return []

        if isinstance(stmt, ExprStmt):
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
            if expr.ty == Type.STR:
                return f"{ident}.clone()"
            return ident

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

        # Integer binary operations.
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
        left_ty: Type,
        right_code: str,
        right_ty: Type,
    ) -> str:
        if left_ty == Type.INT and right_ty == Type.FLOAT:
            left_code = f"({left_code} as f64)"
        elif left_ty == Type.FLOAT and right_ty == Type.INT:
            right_code = f"({right_code} as f64)"
        return f"({left_code} {op.value} {right_code})"

    def _emit_compare(self, expr: CompareExpr, *, checked: bool) -> str:
        if len(expr.ops) == 1:
            l_code = self._emit_expr(expr.left, checked=checked)
            r_code = self._emit_expr(expr.comparators[0], checked=checked)
            return self._emit_compare_pair(
                expr.ops[0], l_code, expr.left.ty, r_code, expr.comparators[0].ty
            )

        # Chained comparison: bind each operand once in short-circuiting nested blocks.
        operands: list[Expr] = [expr.left, *expr.comparators]
        first_tmp = self._next_tmp("cmp")
        first_val = self._emit_expr(operands[0], checked=checked)

        def build_chain(idx: int, prev_tmp: str, prev_ty: Type) -> str:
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
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.BOOL:
                return code
            if arg.ty == Type.INT:
                return f"({code} != 0_i64)"
            if arg.ty == Type.FLOAT:
                return f"({code} != 0.0_f64)"
            if arg.ty == Type.STR:
                return f"(!({code}).is_empty())"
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
