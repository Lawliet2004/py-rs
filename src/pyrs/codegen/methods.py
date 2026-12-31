"""Method call code emission mixin."""

from __future__ import annotations

from dataclasses import replace

from pyrs.codegen.helpers import (
    _rust_ident,
    _rust_str,
)
from pyrs.ir import (
    ClassType,
    ConstExpr,
    DequeType,
    DictType,
    Expr,
    FrozenSetType,
    ListType,
    MethodCallExpr,
    NoneExpr,
    OptionalType,
    SetType,
    Type,
    VarExpr,
    VarTupleType,
    place_root,
)

# Methods of texts that only need a `&str`.
_TAKE_STR = {
    "lower",
    "upper",
    "isdigit",
    "isalnum",
    "islower",
    "isupper",
    "isalpha",
    "isdecimal",
    "isnumeric",
    "isascii",
}


_OF_CHARS = {
    "isdigit",
    "isdecimal",
    "isnumeric",
    "isalpha",
    "isalnum",
    "islower",
    "isupper",
}


class _MethodsMixin:
    """Method call code emission mixin."""

    @staticmethod
    def _block(prefix: str, code: str) -> str:
        return f"{{ {prefix}{code} }}" if prefix or code.startswith("let ") else code

    def _hoist_other(self, expr: MethodCallExpr, *, checked: bool) -> tuple[str, str]:
        """Reference to the argument of extend/update, copied when it is the receiver itself."""
        other = expr.args[0]
        if place_root(other) is not None and place_root(other) == place_root(expr.receiver):
            tmp = self._next_tmp("other")
            ref = self._emit_ref_expr(other, checked=checked)
            return f"let {tmp} = (*({ref})).clone(); ", f"&{tmp}"
        return self._hoist_ref(other, checked=checked)

    def _emit_list_mutation(self, expr: MethodCallExpr, *, checked: bool) -> str:
        assert isinstance(expr.receiver.ty, ListType)
        method = expr.method
        place = self._emit_place_mut(expr.receiver, checked=checked)
        if method in ("reverse", "clear"):
            return f"({place}).{method}()"
        if method == "__swap":
            pre_a, i = self._hoist(expr.args[0], checked=checked)
            pre_b, j = self._hoist(expr.args[1], checked=checked)
            return self._block(
                pre_a + pre_b,
                self._prop(f"{self._use_helper('py_list_swap')}({place}, {i}, {j})"),
            )
        if method == "append":
            pre, arg = self._hoist(expr.args[0], checked=checked)
            if isinstance(expr.receiver, VarExpr):
                return self._block(pre, f"{_rust_ident(expr.receiver.name)}.push({arg})")
            return self._block(pre, f"({place}).push({arg})")
        if method == "extend":
            pre, other = self._hoist_other(expr, checked=checked)
            return self._block(pre, f"({place}).extend(({other}).iter().cloned())")
        if method == "set_byte":
            self._use_helper("bytes")
            pre_i, idx = self._hoist(expr.args[0], checked=checked)
            pre_v, val = self._hoist(expr.args[1], checked=checked)
            return self._block(pre_i + pre_v, self._prop(f"bytes::set({place}, {idx}, {val})"))
        if method == "pop_byte":
            empty = 'CoreError::Index("pop from empty bytearray".to_string())'
            return self._prop(f"({place}).pop().ok_or_else(|| {empty})")
        if method == "remove":
            pre, arg = self._hoist_ref(expr.args[0], checked=checked)
            return self._block(
                pre, self._prop(f"{self._use_helper('py_list_remove')}({place}, {arg})")
            )
        if method == "pop":
            if not expr.args:
                return self._prop(f"{self._use_helper('py_list_pop')}({place})")
            pre, idx = self._hoist(expr.args[0], checked=checked)
            return self._block(
                pre, self._prop(f"{self._use_helper('py_list_pop_at')}({place}, {idx})")
            )
        if method == "del_at":
            pre, idx = self._hoist(expr.args[0], checked=checked)
            return self._block(
                pre, self._prop(f"{self._use_helper('py_list_del')}({place}, {idx})")
            )
        if method == "insert":
            pre_i, idx = self._hoist(expr.args[0], checked=checked)
            pre_v, val = self._hoist(expr.args[1], checked=checked)
            return self._block(
                pre_i + pre_v, f"{self._use_helper('py_list_insert')}({place}, {idx}, {val})"
            )
        if method == "set_slice":
            pre_a, start = self._hoist_bound(expr.args[0], checked=checked)
            pre_b, stop = self._hoist_bound(expr.args[1], checked=checked)
            pre_v, val = self._hoist(expr.args[2], checked=checked)
            helper = self._use_helper("py_list_set_slice")
            return self._block(pre_v + pre_a + pre_b, f"{helper}({place}, {start}, {stop}, {val})")
        if method == "reorder":
            pre_v, val = self._hoist(expr.args[0], checked=checked)
            return self._block(pre_v, f"*({place}) = {val}")
        if method == "sort":
            rev = expr.args[0] if expr.args else None
            return self._emit_sort_in_place(
                f"({place})", expr.receiver.ty.elem, rev, checked=checked
            )
        raise AssertionError(f"Unhandled list method: {expr!r}")

    def _emit_str_search(self, method: str, ref_s: str, expr: MethodCallExpr, checked: bool) -> str:
        """`find`, `count`, `startswith` and friends restricted to `[start, stop)`."""
        sub = self._emit_str_view(expr.args[0], checked=checked)
        start = self._emit_expr(expr.args[1], checked=checked)
        stop = (
            f"Some({self._emit_expr(expr.args[2], checked=checked)})"
            if len(expr.args) == 3
            else "None"
        )
        name = {"index": "find", "rindex": "rfind"}.get(method, method)
        call = f"{self._use_helper(f'py_str_{name}_in')}({ref_s}, {sub}, {start}, {stop})"
        if method in ("index", "rindex"):
            return self._prop(f"{self._use_helper('py_str_found')}({call})")
        return call

    def _emit_list_index(self, expr: MethodCallExpr, *, checked: bool) -> str:
        assert isinstance(expr.receiver.ty, ListType)
        ref_xs = self._emit_ref_expr(expr.receiver, checked=checked)
        tmp = self._next_tmp("wanted")
        val_ref = self._emit_ref_expr(expr.args[0], checked=checked)
        start = self._emit_expr(expr.args[1], checked=checked) if len(expr.args) > 1 else "0_i64"
        stop = "None"
        if len(expr.args) == 3:
            stop = f"Some({self._emit_expr(expr.args[2], checked=checked)})"
        if isinstance(expr.receiver.ty, VarTupleType) or expr.method == "tuple_index":
            message = '"tuple.index(x): x not in tuple".to_string()'
        elif self._index_error_names_value:
            self._use_helper("PyRepr")
            shown = self._repr_of(expr.args[0].ty, tmp)
            message = f'format!("{{}} is not in list", {shown})'
        else:
            message = '"list.index(x): x not in list".to_string()'
        call = (
            f"{self._use_helper('py_list_index')}({ref_xs}, {tmp}, {start}, {stop})"
            f".ok_or_else(|| CoreError::Value({message}))"
        )
        return self._prop(f"(match {val_ref} {{ {tmp} => {call} }})")

    def _hoist_bound(self, expr: Expr, *, checked: bool) -> tuple[str, str]:
        if isinstance(expr, NoneExpr):
            return "", "None"
        pre, val = self._hoist(expr, checked=checked)
        return pre, f"Some({val})"

    def _emit_deque_method(self, expr: MethodCallExpr, *, checked: bool) -> str:
        method = expr.method
        if method == "copy":
            return f"(*({self._emit_ref_expr(expr.receiver, checked=checked)})).clone()"
        if method == "count":
            ref_q = self._emit_ref_expr(expr.receiver, checked=checked)
            val_ref = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"(({ref_q}).iter().filter(|__x| *__x == {val_ref}).count() as i64)"
        place = self._emit_place_mut(expr.receiver, checked=checked)
        if method == "clear":
            return f"({place}).clear()"
        if method == "reverse":
            return f"({place}).make_contiguous().reverse()"
        if method in ("pop", "popleft"):
            end = "back" if method == "pop" else "front"
            error = 'CoreError::Index("pop from an empty deque".to_string())'
            return self._prop(f"({place}).pop_{end}().ok_or_else(|| {error})")
        if method in ("extend", "extendleft"):
            pre, other = self._hoist_other(expr, checked=checked)
            if method == "extend":
                return self._block(pre, f"({place}).extend(({other}).iter().cloned())")
            each = f"({place}).push_front(__x.clone());"
            return self._block(pre, f"for __x in ({other}).iter() {{ {each} }}")
        pre, arg = self._hoist(expr.args[0], checked=checked)
        if method == "del_at":
            return self._block(
                pre, self._prop(f"{self._use_helper('py_deque_del')}({place}, {arg})")
            )
        if method == "rotate":
            return self._block(pre, f"{self._use_helper('py_deque_rotate')}({place}, {arg})")
        if method in ("append", "appendleft"):
            end = "back" if method == "append" else "front"
            return self._block(pre, f"({place}).push_{end}({arg})")
        raise AssertionError(f"Unhandled deque method: {expr!r}")

    def _emit_method_call(self, expr: MethodCallExpr, *, checked: bool) -> str:
        method = expr.method
        if method == "__np_store":
            return self._emit_array_store(expr, checked=checked)
        if isinstance(expr.receiver.ty, DequeType):
            return self._emit_deque_method(expr, checked=checked)
        if isinstance(expr.receiver.ty, ListType):
            if method == "copy":
                ref_xs = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"(*({ref_xs})).clone()"
            if method in ("index", "index_in", "tuple_index"):
                return self._emit_list_index(expr, checked=checked)
            if method == "count":
                ref_xs = self._emit_ref_expr(expr.receiver, checked=checked)
                val_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"(({ref_xs}).iter().filter(|__x| *__x == {val_ref}).count() as i64)"
            return self._emit_list_mutation(expr, checked=checked)

        if isinstance(expr.receiver.ty, SetType):
            if method == "copy":
                ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
                if isinstance(expr.receiver.ty, FrozenSetType):
                    return f"({ref_s}).clone()"  # CPython returns the same object
                return f"({ref_s}).copied()"
            combines = method in ("union", "intersection", "difference", "symmetric_difference")
            if combines and isinstance(expr.ty, FrozenSetType):
                plain = replace(expr, ty=SetType(expr.ty.elem))
                return self._frozen(self._emit_method_call(plain, checked=checked))
            if combines:
                ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
                ref_o = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_s}).{method}({ref_o})"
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
            place = self._emit_place_mut(expr.receiver, checked=checked)
            if method == "pop":
                return self._prop(f"{self._use_helper('py_set_pop')}({place})")
            if method == "clear":
                return f"({place}).clear()"
            if method == "update" or method.endswith("_update"):
                pre, other = self._hoist_other(expr, checked=checked)
                return self._block(pre, f"({place}).{method}({other})")
            if method == "add":
                pre, arg = self._hoist(expr.args[0], checked=checked)
                return self._block(pre, f"let _ = ({place}).insert({arg});")
            if method == "discard":
                pre, arg = self._hoist_ref(expr.args[0], checked=checked)
                return self._block(pre, f"let _ = ({place}).remove({arg});")
            if method == "remove":
                tmp = self._next_tmp("key")
                val = self._emit_expr(expr.args[0], checked=checked)
                with self._shadowing(tmp):
                    err = self._key_error(VarExpr(tmp, expr.args[0].ty), checked=checked)
                return (
                    f"{{ let {tmp} = {val}; "
                    f"if !({place}).remove(&{tmp}) {{ {self._bail(err)}; }} }}"
                )

        if expr.receiver.ty == Type.STR:
            if method in _OF_CHARS and self._is_char(expr.receiver):
                char = self._char_of(expr.receiver, checked=checked)
                return f"{self._use_helper(f'py_char_{method}')}({char})"
            if method in _TAKE_STR:
                ref_s = self._emit_str_arg(expr.receiver, checked=checked)
            else:
                ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
            if method in ("strip", "lstrip", "rstrip"):
                helper = self._use_helper("py_str_strip")
                chars = "None"
                if expr.args:
                    chars = f"Some({self._emit_str_view(expr.args[0], checked=checked)})"
                left = "false" if method == "rstrip" else "true"
                right = "false" if method == "lstrip" else "true"
                return f"{helper}({ref_s}, {chars}, {left}, {right})"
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
                return self._prop(f"{helper}({ref_s}, {w})")
            if method == "rpartition":
                helper = self._use_helper("py_str_rpartition")
                sep_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {sep_ref})")
            if method == "rsplit":
                helper = self._use_helper("py_str_rsplit")
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {arg_ref})")
            if method in ("isalpha", "isdecimal", "isnumeric"):
                return f"{self._use_helper(f'py_str_{method}')}({ref_s})"
            if method == "isascii":
                return f"({ref_s}).is_ascii()"
            if method.endswith("__in"):
                return self._emit_str_search(method.removesuffix("__in"), ref_s, expr, checked)
            if method == "replacen":
                old, new = (self._emit_str_view(a, checked=checked) for a in expr.args[:2])
                count = self._emit_expr(expr.args[2], checked=checked)
                helper = self._use_helper("py_str_replacen")
                return self._prop(f"{helper}({ref_s}, {old}, {new}, {count})")
            if method.startswith("pad"):
                width = self._emit_expr(expr.args[0], checked=checked)
                fill = self._emit_str_view(expr.args[1], checked=checked)
                helper = self._use_helper("py_str_pad")
                return self._prop(f"{helper}({ref_s}, {width}, {fill}, '{method[3:]}')")
            if method == "rsplitn":
                sep = self._emit_str_view(expr.args[0], checked=checked)
                limit = self._emit_expr(expr.args[1], checked=checked)
                return self._prop(f"{self._use_helper('py_str_rsplitn')}({ref_s}, {sep}, {limit})")
            if method in ("splitn_ws", "expandtabs"):
                n = self._emit_expr(expr.args[0], checked=checked)
                call = f"{self._use_helper(f'py_str_{method}')}({ref_s}, {n})"
                return call if method == "splitn_ws" else self._prop(call)
            if method == "isspace":
                helper = self._use_helper("py_is_space")
                if self._is_char(expr.receiver):
                    return f"{helper}({self._char_of(expr.receiver, checked=checked)})"
                return f"(!({ref_s}).is_empty() && ({ref_s}).chars().all({helper}))"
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
                helper = self._use_helper("py_str_replace")
                return self._prop(f"{helper}({ref_s}, {a0_ref}, {a1_ref})")
            if method == "zfill":
                helper = self._use_helper("py_str_zfill")
                w = self._emit_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {w})")
            if method == "ljust":
                helper = self._use_helper("py_str_ljust")
                w = self._emit_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {w})")
            if method == "rjust":
                helper = self._use_helper("py_str_rjust")
                w = self._emit_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {w})")
            if method == "partition":
                helper = self._use_helper("py_str_partition")
                sep_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {sep_ref})")
            if method == "split_whitespace":
                return f"{self._use_helper('py_str_split_ws')}({ref_s})"
            if method == "splitn":
                sep = self._emit_str_view(expr.args[0], checked=checked)
                limit = self._emit_expr(expr.args[1], checked=checked)
                return self._prop(f"{self._use_helper('py_str_splitn')}({ref_s}, {sep}, {limit})")
            if method == "split":
                helper = self._use_helper("py_str_split")
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {arg_ref})")
            if method == "join":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{self._use_helper('py_str_join')}({ref_s}, {arg_ref})")

        if isinstance(expr.receiver.ty, DictType):
            if method == "copy":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"(*({ref_d})).clone()"
            if method == "get_opt":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                k_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                found = f"({ref_d}).get({k_ref}).cloned()"
                nested = isinstance(expr.receiver.ty.value, OptionalType)
                return f"{found}.flatten()" if nested else found
            if method == "get":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                pre, k_ref = "", self._emit_ref_expr(expr.args[0], checked=checked)
                if isinstance(expr.args[0], ConstExpr) and isinstance(expr.args[0].value, str):
                    k_ref = _rust_str(expr.args[0].value)
                elif not isinstance(expr.args[1], (ConstExpr, VarExpr)):  # the key runs first
                    key = self._next_tmp("key")
                    pre, k_ref = f"let {key} = {k_ref}; ", key
                tmp = self._next_tmp("default")
                default = self._emit_copied(expr.args[1], checked=checked)
                found = f"({ref_d}).get({k_ref}).cloned().unwrap_or({tmp})"
                return f"{{ {pre}let {tmp}: {expr.ty.rust_type()} = {default}; {found} }}"
            if method == "keys":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"({ref_d}).keys().cloned().collect::<Vec<_>>()"
            if method == "values":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"({ref_d}).values().cloned().collect::<Vec<_>>()"
            if method == "items":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"({ref_d}).iter().map(|(k, v)| (k.clone(), v.clone())).collect::<Vec<_>>()"
            place = self._emit_place_mut(expr.receiver, checked=checked)
            if method == "clear":
                return f"({place}).clear()"
            if method == "pop_opt":
                pre, key = self._hoist_ref(expr.args[0], checked=checked)
                return self._block(pre, f"({place}).shift_remove({key})")
            if method == "popitem":
                return self._prop(
                    f"({place}).pop().ok_or_else(|| "
                    'CoreError::Key("popitem(): dictionary is empty".to_string()))'
                )
            if method == "update":
                pre, other = self._hoist_other(expr, checked=checked)
                items = f"({other}).iter().map(|(k, v)| (k.clone(), v.clone()))"
                return self._block(pre, f"({place}).extend({items})")
            if method in ("setdefault", "setdefault_append"):
                # Evaluate key and default before borrowing the dict, as Python does.
                pre_k, key = self._hoist(expr.args[0], checked=checked)
                pre_d, default = self._hoist(expr.args[1], checked=checked)
                slot = f"({place}).entry({key}).or_insert({default})"
                if method == "setdefault":
                    return self._block(pre_k + pre_d, f"{slot}.clone()")
                pre_v, val = self._hoist(expr.args[2], checked=checked)
                assert isinstance(expr.receiver.ty, DictType)
                if isinstance(expr.receiver.ty.value, SetType):
                    return self._block(pre_k + pre_d + pre_v, f"let _ = {slot}.insert({val});")
                return self._block(pre_k + pre_d + pre_v, f"{slot}.push({val})")
            if method == "pop":
                if len(expr.args) == 2:
                    pre_k, key = self._hoist_ref(expr.args[0], checked=checked)
                    pre_d, default = self._hoist(expr.args[1], checked=checked)
                    return self._block(
                        pre_k + pre_d, f"({place}).shift_remove({key}).unwrap_or({default})"
                    )
                return self._emit_dict_lookup(
                    f"({place}).shift_remove(__PYRS_KEY__)", expr.args[0], checked=checked
                )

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

        if expr.receiver.ty == Type.RE_MATCH and method in ("group", "start", "end", "span"):
            recv = self._emit_ref_expr(expr.receiver, checked=checked)
            arg = self._emit_expr(expr.args[0], checked=checked)
            return self._prop(f"({recv}).{method}({arg})")

        if isinstance(expr.receiver.ty, ClassType):
            if method == "copy":
                ref_c = self._emit_ref_expr(expr.receiver, checked=checked)
                return self._emit_new_copy(f"(*({ref_c})).clone()", expr.ty, deep=False)
            mname = _rust_ident(method)
            args_c = ", ".join(self._emit_expr(a, checked=checked) for a in expr.args)
            if self._is_self_mut(expr.receiver.ty.name, method):
                hoisted = [self._hoist(a, checked=checked) for a in expr.args]
                recv = self._emit_place_mut(expr.receiver, checked=checked)
                call = self._prop(f"({recv}).{mname}({', '.join(v for _, v in hoisted)})")
                return self._block("".join(pre for pre, _ in hoisted), call)
            if isinstance(expr.receiver, VarExpr):
                recv_code = _rust_ident(expr.receiver.name)
            else:
                recv_code = f"({self._emit_expr(expr.receiver, checked=checked)})"
            return self._prop(f"{recv_code}.{mname}({args_c})")

        raise AssertionError(f"Unhandled method call: {expr!r}")
