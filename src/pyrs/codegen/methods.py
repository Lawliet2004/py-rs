"""Method call code emission mixin."""

from __future__ import annotations

from pyrs.codegen.helpers import (
    _rust_ident,
    _strip_outer_parens,
)
from pyrs.ir import (
    ClassType,
    DictType,
    IndexExpr,
    ListType,
    MethodCallExpr,
    SetType,
    Type,
    VarExpr,
)


class _MethodsMixin:
    """Method call code emission mixin."""

    def _emit_method_call(self, expr: MethodCallExpr, *, checked: bool) -> str:
        method = expr.method
        if isinstance(expr.receiver.ty, ListType):
            if method == "copy":
                ref_xs = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"(*({ref_xs})).clone()"
            if method == "index":
                helper = self._use_helper("py_list_index")
                ref_xs = self._emit_ref_expr(expr.receiver, checked=checked)
                val_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_xs}, {val_ref})")
            if method == "count":
                ref_xs = self._emit_ref_expr(expr.receiver, checked=checked)
                val_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"(({ref_xs}).iter().filter(|x| *x == {val_ref}).count() as i64)"
            if isinstance(expr.receiver, IndexExpr) and isinstance(expr.receiver.value, VarExpr):
                helper_mut = self._use_helper("py_list_get_mut")
                mut_ref = self._emit_mut_ref_var(expr.receiver.value.name)
                idx_c = _strip_outer_parens(self._emit_expr(expr.receiver.index, checked=checked))
                elem_mut = self._prop(f"{helper_mut}({mut_ref}, {idx_c})")
                if method == "append":
                    arg = _strip_outer_parens(self._emit_expr(expr.args[0], checked=checked))
                    return f"({elem_mut}).push({arg})"
                if method == "pop":
                    if not expr.args:
                        helper = self._use_helper("py_list_pop")
                        return self._prop(f"{helper}({elem_mut})")
                    helper = self._use_helper("py_list_pop_at")
                    idx = self._emit_expr(expr.args[0], checked=checked)
                    return self._prop(f"{helper}({elem_mut}, {idx})")
            assert isinstance(expr.receiver, VarExpr)
            ident = _rust_ident(expr.receiver.name)
            if method == "append":
                arg = _strip_outer_parens(self._emit_expr(expr.args[0], checked=checked))
                return f"{ident}.push({arg})"
            if method == "remove":
                helper = self._use_helper("py_list_remove")
                mut_ref = self._emit_mut_ref_var(expr.receiver.name)
                val_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({mut_ref}, {val_ref})")
            if method == "pop":
                mut_ref = self._emit_mut_ref_var(expr.receiver.name)
                if not expr.args:
                    helper = self._use_helper("py_list_pop")
                    return self._prop(f"{helper}({mut_ref})")
                helper = self._use_helper("py_list_pop_at")
                idx = self._emit_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({mut_ref}, {idx})")
            if method == "extend":
                other_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"{ident}.extend(({other_ref}).iter().cloned())"
            if method == "insert":
                helper = self._use_helper("py_list_insert")
                mut_ref = self._emit_mut_ref_var(expr.receiver.name)
                idx = self._emit_expr(expr.args[0], checked=checked)
                val = self._emit_expr(expr.args[1], checked=checked)
                return f"{helper}({mut_ref}, {idx}, {val})"
            if method == "sort":
                elem_ty = expr.receiver.ty.elem
                cmp_fn = "|a, b| a.total_cmp(b)" if elem_ty == Type.FLOAT else "|a, b| a.cmp(b)"
                if expr.args:
                    rev = self._emit_expr(expr.args[0], checked=checked)
                    return f"{{ {ident}.sort_by({cmp_fn}); if {rev} {{ {ident}.reverse(); }} }}"
                return f"{ident}.sort_by({cmp_fn})"
            if method == "reverse":
                return f"{ident}.reverse()"
            if method == "clear":
                return f"{ident}.clear()"

        if isinstance(expr.receiver.ty, SetType):
            if method == "copy":
                ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"(*({ref_s})).clone()"
            if method in ("union", "intersection", "difference", "symmetric_difference"):
                ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
                ref_o = self._emit_ref_expr(expr.args[0], checked=checked)
                return (
                    f"({ref_s}).{method}({ref_o}).cloned()"
                    ".collect::<std::collections::HashSet<_>>()"
                )
            if method == "issubset":
                ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
                ref_o = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_s}).is_subset({ref_o})"
            if method == "issuperset":
                ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
                ref_o = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_s}).is_superset({ref_o})"
            if method == "isdisjoint":
                ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
                ref_o = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_s}).is_disjoint({ref_o})"
            assert isinstance(expr.receiver, VarExpr)
            ident = _rust_ident(expr.receiver.name)
            if method == "pop":
                helper = self._use_helper("py_set_pop")
                self._uses_key_error = True
                mut_ref = self._emit_mut_ref_var(expr.receiver.name)
                return self._prop(f"{helper}({mut_ref})")
            if method == "update":
                ref_o = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"{ident}.extend(({ref_o}).iter().cloned())"
            if method == "add":
                arg = _strip_outer_parens(self._emit_expr(expr.args[0], checked=checked))
                return f"let _ = {ident}.insert({arg})"
            if method == "discard":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"let _ = {ident}.remove({arg_ref})"
            if method == "remove":
                self._uses_key_error = True
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                raise_code = (
                    f'break \'{self._try_label} Err(CoreError::Key("key not in set".to_string()))'
                    if self._try_label is not None
                    else 'return Err(CoreError::Key("key not in set".to_string()))'
                )
                return f"if !{ident}.remove({arg_ref}) {{ {raise_code}; }}"
            if method == "clear":
                return f"{ident}.clear()"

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
            if method == "isdigit":
                helper = self._use_helper("py_str_isdigit")
                return f"{helper}({ref_s})"
            if method == "isalnum":
                helper = self._use_helper("py_str_isalnum")
                return f"{helper}({ref_s})"
            if method == "islower":
                helper = self._use_helper("py_str_islower")
                return f"{helper}({ref_s})"
            if method == "isupper":
                helper = self._use_helper("py_str_isupper")
                return f"{helper}({ref_s})"
            if method == "title":
                helper = self._use_helper("py_str_title")
                return f"{helper}({ref_s})"
            if method == "capitalize":
                helper = self._use_helper("py_str_capitalize")
                return f"{helper}({ref_s})"
            if method == "swapcase":
                helper = self._use_helper("py_str_swapcase")
                return f"{helper}({ref_s})"
            if method == "removeprefix":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return (
                    f"({ref_s}).strip_prefix(({arg_ref}).as_str())"
                    f".unwrap_or(({ref_s}).as_str()).to_string()"
                )
            if method == "removesuffix":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return (
                    f"({ref_s}).strip_suffix(({arg_ref}).as_str())"
                    f".unwrap_or(({ref_s}).as_str()).to_string()"
                )
            if method == "rfind":
                helper = self._use_helper("py_str_rfind")
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {arg_ref})"
            if method in ("index", "rindex"):
                helper = self._use_helper(f"py_str_{method}")
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {arg_ref})")
            if method == "center":
                helper = self._use_helper("py_str_center")
                w = self._emit_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {w})"
            if method == "rpartition":
                helper = self._use_helper("py_str_rpartition")
                sep_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {sep_ref})")
            if method == "rsplit":
                helper = self._use_helper("py_str_rsplit")
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {arg_ref})")
            if method == "isalpha":
                return f"(!({ref_s}).is_empty() && ({ref_s}).chars().all(|c| c.is_alphabetic()))"
            if method == "isspace":
                return f"(!({ref_s}).is_empty() && ({ref_s}).chars().all(|c| c.is_whitespace()))"
            if method == "splitlines":
                helper = self._use_helper("py_str_splitlines")
                return f"{helper}({ref_s})"
            if method == "startswith":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_s}).starts_with(({arg_ref}).as_str())"
            if method == "endswith":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_s}).ends_with(({arg_ref}).as_str())"
            if method == "find":
                helper = self._use_helper("py_str_find")
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {arg_ref})"
            if method == "count":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"(({ref_s}).matches(({arg_ref}).as_str()).count() as i64)"
            if method == "replace":
                a0_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                a1_ref = self._emit_ref_expr(expr.args[1], checked=checked)
                return f"({ref_s}).replace(({a0_ref}).as_str(), ({a1_ref}).as_str())"
            if method == "zfill":
                helper = self._use_helper("py_str_zfill")
                w = self._emit_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {w})"
            if method == "ljust":
                helper = self._use_helper("py_str_ljust")
                w = self._emit_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {w})"
            if method == "rjust":
                helper = self._use_helper("py_str_rjust")
                w = self._emit_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {w})"
            if method == "partition":
                helper = self._use_helper("py_str_partition")
                sep_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {sep_ref})")
            if method == "split_whitespace":
                return (
                    f"({ref_s}).split_whitespace().map(|s| s.to_string()).collect::<Vec<String>>()"
                )
            if method == "split":
                helper = self._use_helper("py_str_split")
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {arg_ref})")
            if method == "join":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({arg_ref}).join(({ref_s}).as_str())"

        if isinstance(expr.receiver.ty, DictType):
            if method == "copy":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"(*({ref_d})).clone()"
            if method == "get_opt":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                k_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_d}).get({k_ref}).cloned()"
            if method == "get":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                k_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                default_code = self._emit_expr(expr.args[1], checked=checked)
                return f"({ref_d}).get({k_ref}).cloned().unwrap_or_else(|| {default_code})"
            if method == "keys":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"({ref_d}).keys().cloned().collect::<Vec<_>>()"
            if method == "values":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"({ref_d}).values().cloned().collect::<Vec<_>>()"
            assert isinstance(expr.receiver, VarExpr)
            ident = _rust_ident(expr.receiver.name)
            if method == "setdefault":
                k_code = self._emit_expr(expr.args[0], checked=checked)
                d_code = self._emit_expr(expr.args[1], checked=checked)
                return f"{ident}.entry({k_code}).or_insert_with(|| {d_code}).clone()"
            if method == "pop":
                k_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                if len(expr.args) == 2:
                    d_code = self._emit_expr(expr.args[1], checked=checked)
                    return f"{ident}.remove({k_ref}).unwrap_or_else(|| {d_code})"
                self._uses_key_error = True
                return self._prop(
                    f"{ident}.remove({k_ref})"
                    '.ok_or_else(|| CoreError::Key("key not found".to_string()))'
                )
            if method == "update":
                other_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"{ident}.extend(({other_ref}).iter().map(|(k, v)| (k.clone(), v.clone())))"
            if method == "clear":
                return f"{ident}.clear()"

        if expr.receiver.ty == Type.INT:
            code = self._emit_expr(expr.receiver, checked=checked)
            if method == "bit_length":
                helper = self._use_helper("py_int_bit_length")
                return f"{helper}({code})"
            if method == "bit_count":
                helper = self._use_helper("py_int_bit_count")
                return f"{helper}({code})"

        if expr.receiver.ty == Type.FLOAT and method == "is_integer":
            code = self._emit_expr(expr.receiver, checked=checked)
            return f"({code}.is_finite() && {code}.fract() == 0.0)"

        if isinstance(expr.receiver.ty, ClassType):
            if method == "copy":
                ref_c = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"(*({ref_c})).clone()"
            mname = _rust_ident(method)
            args_c = ", ".join(self._emit_expr(a, checked=checked) for a in expr.args)
            if isinstance(expr.receiver, VarExpr):
                recv_code = _rust_ident(expr.receiver.name)
            else:
                recv_code = f"({self._emit_expr(expr.receiver, checked=checked)})"
            return self._prop(f"{recv_code}.{mname}({args_c})")

        raise AssertionError(f"Unhandled method call: {expr!r}")
