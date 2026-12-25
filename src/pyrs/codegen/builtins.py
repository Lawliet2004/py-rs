"""Builtin, math, sorted, and generator reduction emission mixin."""

from __future__ import annotations

from pyrs.codegen.helpers import (
    _rust_ident,
    _strip_outer_parens,
)
from pyrs.ir import (
    ArrayType,
    CallExpr,
    DictType,
    GenReduceExpr,
    ListType,
    MathCallExpr,
    OptionalType,
    ParamMode,
    SetType,
    SortedCallExpr,
    TupleType,
    Type,
    VarExpr,
)


class _BuiltinsMixin:
    """Builtin, math, sorted, and generator reduction emission mixin."""

    def _emit_math_call(self, expr: MathCallExpr, *, checked: bool) -> str:
        name = expr.name
        if name == "pow":
            a0 = self._as_float(expr.args[0], checked=checked)
            a1 = self._as_float(expr.args[1], checked=checked)
            return f"({a0}).powf({a1})"
        a0 = _strip_outer_parens(self._as_float(expr.args[0], checked=checked))
        if name == "sqrt":
            return self._prop(f"{self._use_helper('py_math_sqrt')}({a0})")
        if name == "log":
            return self._prop(f"{self._use_helper('py_math_log')}({a0})")
        if name == "log10":
            return self._prop(f"{self._use_helper('py_math_log10')}({a0})")
        if name == "floor":
            return self._prop(f"{self._use_helper('py_math_floor')}({a0})")
        if name == "ceil":
            return self._prop(f"{self._use_helper('py_math_ceil')}({a0})")
        if name == "fabs":
            return f"({a0}).abs()"
        if name == "isnan":
            return f"({a0}).is_nan()"
        if name == "isinf":
            return f"({a0}).is_infinite()"
        # sin, cos, tan, exp
        return f"({a0}).{name}()"

    def _emit_sorted_call(self, expr: SortedCallExpr, *, checked: bool) -> str:
        tmp = self._next_tmp("sorted")
        it_ref = self._emit_ref_expr(expr.iterable, checked=checked)
        if expr.key_body is not None and expr.key_param is not None:
            kp = _rust_ident(expr.key_param)
            kty = expr.key_body.ty
            kcode = self._emit_expr(expr.key_body, checked=checked)
            # Pair each element with its computed key, sort by key, unwrap elements.
            ktmp = self._next_tmp("keyed")
            cmp = "a.0.total_cmp(&b.0)" if kty == Type.FLOAT else "a.0.cmp(&b.0)"
            rev_stmt = ""
            if expr.reverse is not None:
                rc = self._emit_expr(expr.reverse, checked=checked)
                rev_stmt = f" if {rc} {{ {ktmp}.reverse(); }}"
            return (
                f"{{ let mut {ktmp}: Vec<({kty.rust_type()}, {expr.ty.elem.rust_type()})> = "
                f"Vec::new(); "
                f"for {kp} in ({it_ref}).iter().cloned() {{ "
                f"let __k = {kcode}; {ktmp}.push((__k, {kp})); }} "
                f"{ktmp}.sort_by(|a, b| {cmp});{rev_stmt} "
                f"{ktmp}.into_iter().map(|(_, v)| v).collect::<{expr.ty.rust_type()}>() }}"
            )
        elem_ty = expr.ty.elem
        cmp = "|a, b| a.total_cmp(b)" if elem_ty == Type.FLOAT else "|a, b| a.cmp(b)"
        rev_stmt = ""
        if expr.reverse is not None:
            rc = self._emit_expr(expr.reverse, checked=checked)
            rev_stmt = f" if {rc} {{ {tmp}.reverse(); }}"
        return f"{{ let mut {tmp} = (*({it_ref})).clone(); {tmp}.sort_by({cmp});{rev_stmt} {tmp} }}"

    def _emit_gen_reduce(self, expr: GenReduceExpr, *, checked: bool) -> str:
        target = _rust_ident(expr.target)
        src = self._emit_comp_iter_source(expr.iterable, checked=checked)
        elt_code = self._emit_expr(expr.elt, checked=checked)
        acc = self._next_tmp("red")
        if expr.func == "any":
            step = f"if {elt_code} {{ {acc} = true; break; }}"
            if expr.cond is not None:
                cc = _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
                step = f"if {cc} {{ {step} }}"
            return f"{{ let mut {acc}: bool = false; for {target} in {src} {{ {step} }} {acc} }}"
        if expr.func == "all":
            step = f"if !({elt_code}) {{ {acc} = false; break; }}"
            if expr.cond is not None:
                cc = _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
                step = f"if {cc} {{ {step} }}"
            return f"{{ let mut {acc}: bool = true; for {target} in {src} {{ {step} }} {acc} }}"
        # sum
        zero = "0.0_f64" if expr.ty == Type.FLOAT else "0_i64"
        if checked and expr.ty == Type.INT:
            helper = self._use_helper("py_checked_add")
            step = f"{acc} = {self._prop(f'{helper}({acc}, {elt_code})')};"
        else:
            step = f"{acc} += {elt_code};"
        if expr.cond is not None:
            cc = _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
            step = f"if {cc} {{ {step} }}"
        return (
            f"{{ let mut {acc}: {expr.ty.rust_type()} = {zero}; "
            f"for {target} in {src} {{ {step} }} {acc} }}"
        )

    def _emit_call(self, expr: CallExpr, *, checked: bool) -> str:
        if not expr.is_builtin:
            callee = self._func_map.get(expr.func_name)
            arg_strs: list[str] = []
            for idx, a in enumerate(expr.args):
                mode = callee.params[idx].mode if callee is not None else ParamMode.OWNED
                if isinstance(a.ty, ArrayType):
                    if mode == ParamMode.BORROW:
                        arg_strs.append(f"({self._emit_ref_expr(a, checked=checked)}).view()")
                    elif mode == ParamMode.BORROW_MUT and isinstance(a, VarExpr):
                        arg_strs.append(f"{_rust_ident(a.name)}.view_mut()")
                    else:
                        arg_strs.append(self._emit_expr(a, checked=checked))
                elif mode == ParamMode.BORROW:
                    arg_strs.append(self._emit_ref_expr(a, checked=checked))
                elif mode == ParamMode.BORROW_MUT and isinstance(a, VarExpr):
                    arg_strs.append(self._emit_mut_ref_var(a.name))
                else:
                    arg_strs.append(self._emit_expr(a, checked=checked))
            args_code = ", ".join(arg_strs)
            return self._prop(f"{_rust_ident(expr.func_name)}({args_code})")

        name = expr.func_name
        if name == "len":
            arg = expr.args[0]
            if isinstance(arg.ty, TupleType):
                return f"{len(arg.ty.elems)}_i64"
            if isinstance(arg, VarExpr):
                recv = _rust_ident(arg.name)
            else:
                recv = f"({self._emit_ref_expr(arg, checked=checked)})"
            if isinstance(arg.ty, ArrayType):
                return f"({recv}.shape()[0] as i64)"
            if arg.ty == Type.STR:
                return f"({recv}.chars().count() as i64)"
            return f"({recv}.len() as i64)"
        if name == "set":
            arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"({arg_ref}).iter().cloned().collect::<std::collections::HashSet<_>>()"
        if name == "int":
            if not expr.args:
                return "0_i64"
            arg = expr.args[0]
            if arg.ty == Type.STR:
                helper = self._use_helper("py_parse_int")
                s_ref = self._emit_ref_expr(arg, checked=checked)
                base = (
                    self._emit_expr(expr.args[1], checked=checked)
                    if len(expr.args) == 2
                    else "10_i64"
                )
                return self._prop(f"{helper}({s_ref}, {base})")
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.INT:
                return code
            if arg.ty == Type.FLOAT:
                helper = self._use_helper("py_float_to_i64")
                return self._prop(f"{helper}({code})")
            if arg.ty == Type.BOOL:
                return f"(if {code} {{ 1_i64 }} else {{ 0_i64 }})"
        if name == "float":
            if not expr.args:
                return "0.0_f64"
            arg = expr.args[0]
            if arg.ty == Type.STR:
                helper = self._use_helper("py_parse_float")
                s_ref = self._emit_ref_expr(arg, checked=checked)
                return self._prop(f"{helper}({s_ref})")
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.FLOAT:
                return code
            if arg.ty == Type.INT:
                return f"({code} as f64)"
            if arg.ty == Type.BOOL:
                return f"(if {code} {{ 1.0_f64 }} else {{ 0.0_f64 }})"
        if name == "str":
            if not expr.args:
                return "String::new()"
            arg = expr.args[0]
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.STR:
                return code
            if arg.ty == Type.INT:
                return f"({code}).to_string()"
            if arg.ty == Type.FLOAT:
                helper = self._use_helper("py_float_str")
                return f"{helper}({code})"
            if arg.ty == Type.BOOL:
                return f'(if {code} {{ "True".to_string() }} else {{ "False".to_string() }})'
        if name == "bool":
            if not expr.args:
                return "false"
            arg = expr.args[0]
            if arg.ty == Type.STR or isinstance(arg.ty, (ListType, DictType, SetType)):
                ref_a = self._emit_ref_expr(arg, checked=checked)
                return f"(!({ref_a}).is_empty())"
            if isinstance(arg.ty, OptionalType):
                ref_a = self._emit_ref_expr(arg, checked=checked)
                return f"({ref_a}).is_some()"
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.BOOL:
                return code
            if arg.ty == Type.INT:
                return f"({code} != 0_i64)"
            if arg.ty == Type.FLOAT:
                return f"({code} != 0.0_f64)"
        if name == "list":
            if not expr.args:
                return "Vec::new()"
            arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"({arg_ref}).iter().cloned().collect::<Vec<_>>()"
        if name == "dict":
            if not expr.args:
                return "std::collections::HashMap::new()"
            arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"(*({arg_ref})).clone()"
        if name == "ord":
            helper = self._use_helper("py_ord")
            s_ref = self._emit_ref_expr(expr.args[0], checked=checked)
            return self._prop(f"{helper}({s_ref})")
        if name == "chr":
            helper = self._use_helper("py_chr")
            code = self._emit_expr(expr.args[0], checked=checked)
            return self._prop(f"{helper}({code})")
        if name in ("hex", "oct", "bin"):
            helper = self._use_helper(f"py_{name}")
            code = self._emit_expr(expr.args[0], checked=checked)
            return f"{helper}({code})"
        if name == "repr":
            arg = expr.args[0]
            if arg.ty == Type.STR:
                helper = self._use_helper("py_str_repr")
                return f"{helper}({self._emit_ref_expr(arg, checked=checked)})"
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.INT:
                return f"({code}).to_string()"
            if arg.ty == Type.FLOAT:
                helper = self._use_helper("py_float_str")
                return f"{helper}({code})"
            if arg.ty == Type.BOOL:
                return f'(if {code} {{ "True".to_string() }} else {{ "False".to_string() }})'
        if name == "abs":
            arg = expr.args[0]
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.INT:
                return self._prop(f"{self._use_helper('py_abs_i64')}({code})")
            return f"({code}).abs()"
        if name == "round":
            if len(expr.args) == 1:
                if expr.args[0].ty == Type.INT:
                    return self._emit_expr(expr.args[0], checked=checked)
                helper = self._use_helper("py_round_i64")
                a0 = _strip_outer_parens(self._as_float(expr.args[0], checked=checked))
                return self._prop(f"{helper}({a0})")
            helper = self._use_helper("py_round_ndigits")
            a0 = self._as_float(expr.args[0], checked=checked)
            a1 = self._emit_expr(expr.args[1], checked=checked)
            return f"{helper}({a0}, {a1})"
        if name == "divmod":
            helper = self._use_helper("py_divmod_i64")
            a0 = self._emit_expr(expr.args[0], checked=checked)
            a1 = self._emit_expr(expr.args[1], checked=checked)
            return self._prop(f"{helper}({a0}, {a1})")
        if name == "pow":
            if len(expr.args) == 3:
                helper = self._use_helper("py_pow_mod_i64")
                a0 = self._emit_expr(expr.args[0], checked=checked)
                a1 = self._emit_expr(expr.args[1], checked=checked)
                a2 = self._emit_expr(expr.args[2], checked=checked)
                return self._prop(f"{helper}({a0}, {a1}, {a2})")
            if expr.ty == Type.INT:
                helper = self._use_helper("py_pow_i64")
                a0 = self._emit_expr(expr.args[0], checked=checked)
                a1 = self._emit_expr(expr.args[1], checked=checked)
                return self._prop(f"{helper}({a0}, {a1})")
            a0 = self._as_float(expr.args[0], checked=checked)
            a1 = self._as_float(expr.args[1], checked=checked)
            return f"({a0}).powf({a1})"
        if name == "sum":
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            acc = self._next_tmp("sum")
            if len(expr.args) == 2:
                init = (
                    self._as_float(expr.args[1], checked=checked)
                    if expr.ty == Type.FLOAT
                    else self._emit_expr(expr.args[1], checked=checked)
                )
            else:
                init = "0.0_f64" if expr.ty == Type.FLOAT else "0_i64"
            elem_ty = expr.args[0].ty.elem  # type: ignore[union-attr]
            cast = " as f64" if (expr.ty == Type.FLOAT and elem_ty == Type.INT) else ""
            if checked and expr.ty == Type.INT:
                helper = self._use_helper("py_checked_add")
                step = f"{acc} = {self._prop(f'{helper}({acc}, *__x{cast})')};"
            else:
                step = f"{acc} += *__x{cast};"
            return (
                f"{{ let mut {acc}: {expr.ty.rust_type()} = {init}; "
                f"for __x in ({ref_it}).iter() {{ {step} }} {acc} }}"
            )
        if name == "any":
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"({ref_it}).iter().any(|&b| b)"
        if name == "all":
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"({ref_it}).iter().all(|&b| b)"
        if name in ("min_iter", "max_iter"):
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            is_min = name == "min_iter"
            op_name = "min" if is_min else "max"
            fn_m = "min_by" if is_min else "max_by"
            cmp = "|a, b| a.total_cmp(b)" if expr.ty == Type.FLOAT else "|a, b| a.cmp(b)"
            return self._prop(
                f"({ref_it}).iter().{fn_m}({cmp}).cloned()"
                f'.ok_or_else(|| CoreError::Value("{op_name}() iterable argument is empty"'
                ".to_string()))"
            )
        if name in ("min", "max"):
            if expr.ty == Type.STR:
                acc = self._emit_expr(expr.args[0], checked=checked)
                for a in expr.args[1:]:
                    c = self._emit_expr(a, checked=checked)
                    acc = f"({acc}).{name}({c})"
                return acc
            if expr.ty == Type.INT:
                acc = self._emit_expr(expr.args[0], checked=checked)
                for a in expr.args[1:]:
                    c = self._emit_expr(a, checked=checked)
                    acc = f"({acc}).{name}({c})"
                return acc
            acc = self._as_float(expr.args[0], checked=checked)
            for a in expr.args[1:]:
                c = self._as_float(a, checked=checked)
                acc = f"({acc}).{name}({c})"
            return acc

        raise AssertionError(f"Unhandled builtin call: {expr!r}")
