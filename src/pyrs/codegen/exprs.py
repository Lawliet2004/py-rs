"""Expression, operator, and comprehension code emission mixin."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TypeGuard

from pyrs.codegen.helpers import (
    _const_ident,
    _mut,
    _rust_char,
    _rust_float_literal,
    _rust_ident,
    _rust_str,
    _rust_string_literal,
    _strip_outer_parens,
)
from pyrs.ir import (
    ArrayAllocExpr,
    ArrayAttrExpr,
    ArrayType,
    BinOpExpr,
    BinOpKind,
    BoolOpExpr,
    BoolOpKind,
    ByteArrayType,
    BytesType,
    CallExpr,
    CmpOpKind,
    CompareExpr,
    ConstExpr,
    ConstRefExpr,
    ConstructExpr,
    DequeType,
    DictCompExpr,
    DictLitExpr,
    DictType,
    Expr,
    FieldAccessExpr,
    FrozenSetType,
    FStringExpr,
    GenReduceExpr,
    IfExpExpr,
    IndexExpr,
    IsInstanceExpr,
    ListCompExpr,
    ListLitExpr,
    ListType,
    MathCallExpr,
    MathConstExpr,
    MethodCallExpr,
    NoneExpr,
    OptionalType,
    ParamMode,
    PositionExpr,
    PyrsType,
    SetCompExpr,
    SetLitExpr,
    SetType,
    SliceExpr,
    SomeExpr,
    SortedCallExpr,
    StaticMethodCallExpr,
    TupleLitExpr,
    TupleType,
    Type,
    UnaryOpExpr,
    UnaryOpKind,
    UnionType,
    UnionUnwrapExpr,
    UnionWrapExpr,
    UnwrapOptExpr,
    VarExpr,
    VarTupleType,
    walk,
)

_MIRRORED_CMP = {
    CmpOpKind.LT: CmpOpKind.GT,
    CmpOpKind.LT_E: CmpOpKind.GT_E,
    CmpOpKind.GT: CmpOpKind.LT,
    CmpOpKind.GT_E: CmpOpKind.LT_E,
}

# Integer literals this short convert to f64 exactly.
_SMALL_INT_LITERAL = re.compile(r"-?\d{1,15}_i64")


def _is_char_list(expr: Expr) -> TypeGuard[CallExpr]:
    """`list(some_str)`, which loops can walk without building the list."""
    return (
        isinstance(expr, CallExpr)
        and expr.is_builtin
        and expr.func_name == "list"
        and len(expr.args) == 1
        and expr.args[0].ty == Type.STR
    )


def _is_constant(expr: Expr) -> bool:
    if isinstance(expr, UnaryOpExpr):
        return _is_constant(expr.operand)
    if isinstance(expr, TupleLitExpr):
        return all(map(_is_constant, expr.elements))
    return isinstance(expr, ConstExpr)


class _ExprsMixin:
    """Expression, operator, and comprehension code emission mixin."""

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

        if isinstance(expr, ConstRefExpr):
            cname = _const_ident(expr.name)
            if expr.ty == Type.STR:
                return f"{cname}.to_string()"
            if not isinstance(expr.ty, Type):
                return f"(*{cname})" if expr.ty.is_copy else f"(*{cname}).clone()"
            return cname

        if isinstance(expr, SomeExpr):
            return f"Some({self._emit_expr(expr.value, checked=checked)})"

        if isinstance(expr, NoneExpr):
            return "None"

        if isinstance(expr, UnionWrapExpr):
            self._register_type(expr.ty)
            val_code = self._emit_expr(expr.value, checked=checked)
            return f"{expr.ty.enum_name}::{expr.variant_name}({val_code})"

        if isinstance(expr, UnionUnwrapExpr):
            assert isinstance(expr.value.ty, UnionType)
            self._register_type(expr.value.ty)
            ref_v = self._emit_ref_expr(expr.value, checked=checked)
            ret = "*__v" if expr.ty.is_copy else "__v.clone()"
            bail = self._bail('CoreError::Type("unexpected union member".to_string())')
            return (
                f"(match &*({ref_v}) {{ "
                f"{expr.value.ty.enum_name}::{expr.variant_name}(__v) => {ret}, "
                f"_ => {bail} }})"
            )

        if isinstance(expr, IsInstanceExpr):
            if isinstance(expr.value.ty, UnionType):
                self._register_type(expr.value.ty)
                ref_v = self._emit_ref_expr(expr.value, checked=checked)
                pats = [
                    f"{expr.value.ty.enum_name}::{expr.value.ty.variant_name(t)}(_)"
                    for t in expr.target_tys
                    if t in expr.value.ty.variants
                ]
                if not pats:
                    return self._known("false", ref_v)
                return f"matches!({ref_v}, {' | '.join(pats)})"
            fits = "true" if expr.value.ty in expr.target_tys else "false"
            return self._known(fits, self._emit_ref_expr(expr.value, checked=checked))

        if isinstance(expr, UnwrapOptExpr):
            ref_v = self._emit_ref_expr(expr.value, checked=checked)
            inner = self._prop(f"({ref_v}).as_ref().ok_or_else(|| {self._none_error(expr)})")
            return f"(*({inner}))" if expr.ty.is_copy else f"({inner}).clone()"

        if isinstance(expr, SetLitExpr) and isinstance(expr.ty, FrozenSetType):
            plain = SetLitExpr(expr.elements, SetType(expr.ty.elem))
            return self._frozen(self._emit_expr(plain, checked=checked))
        if isinstance(expr, SetLitExpr):
            if not expr.elements:
                return "crate::core_impl::SetTable::new()"
            tmp = self._next_tmp("set")
            inserts = "; ".join(
                f"{tmp}.insert({self._emit_expr(e, checked=checked)})" for e in expr.elements
            )
            # CPython makes such a set from a constant `frozenset`, in a table of another size.
            copied = len(expr.elements) > 2 and all(map(_is_constant, expr.elements))
            made = f"{tmp}.copied()" if copied else tmp
            return f"{{ let mut {tmp} = crate::core_impl::SetTable::new(); {inserts}; {made} }}"

        if isinstance(expr, FStringExpr):
            return self._emit_fstring(expr, checked=checked)

        if isinstance(expr, ListCompExpr):
            return self._emit_seq_comp(expr, checked=checked)

        if isinstance(expr, SetCompExpr):
            return self._emit_seq_comp(expr, checked=checked)

        if isinstance(expr, DictCompExpr):
            return self._emit_dict_comp(expr, checked=checked)

        if isinstance(expr, SortedCallExpr):
            return self._emit_sorted_call(expr, checked=checked)

        if isinstance(expr, GenReduceExpr):
            return self._emit_gen_reduce(expr, checked=checked)

        if isinstance(expr, ConstructExpr):
            cls_ir = self._class_map[expr.class_name]
            cname = _rust_ident(expr.class_name)
            parts: list[str] = []
            for fld, arg_e in zip(cls_ir.fields, expr.args, strict=True):
                acode = _strip_outer_parens(self._emit_expr(arg_e, checked=checked))
                if fld.is_boxed:
                    parts.append(f"{_rust_ident(fld.name)}: {self._boxed(fld.ty)}::new({acode})")
                else:
                    parts.append(f"{_rust_ident(fld.name)}: {acode}")
            if cls_ir.keeps_origin:
                parts.append("__origin: Default::default()")
            return f"{cname} {{ {', '.join(parts)} }}"

        if isinstance(expr, FieldAccessExpr):
            fname = _rust_ident(expr.field_name)
            if isinstance(expr.receiver, VarExpr):
                recv = _rust_ident(expr.receiver.name)
            elif self._can_borrow(expr.receiver, briefly=True):
                recv = f"({self._emit_brief_ref(expr.receiver, checked=checked)})"
            else:
                recv = f"({self._emit_expr(expr.receiver, checked=checked)})"
            if expr.is_property:
                return self._prop(f"{recv}.{fname}()")
            if expr.is_boxed:
                return f"(*{recv}.{fname}).clone()"
            suffix = "" if expr.ty.is_copy else ".clone()"
            return f"{recv}.{fname}{suffix}"

        if isinstance(expr, ArrayAllocExpr):
            dt = expr.ty.dtype
            if expr.kind == "from_list":
                list_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                if dt in ("f32", "i32") or (
                    dt == "f64"
                    and isinstance(expr.args[0].ty, ListType)
                    and expr.args[0].ty.elem == Type.INT
                ):
                    return (
                        f"ndarray::Array1::<{dt}>::from_iter("
                        f"({list_ref}).iter().map(|&__x| __x as {dt}))"
                    )
                return f"ndarray::Array1::<{dt}>::from_vec((*({list_ref})).clone())"
            self._use_helper("arrays")
            sizes = ", ".join(
                self._prop(f"arrays::size({self._emit_expr(a, checked=checked)})")
                for a in expr.args
            )
            one = expr.kind == "ones"
            value = str(one).lower() if dt == "bool" else f"{int(one)}_{dt}"
            return self._prop(f"arrays::full(ndarray::Ix{expr.ty.ndim}({sizes}), {value})")

        if isinstance(expr, ArrayAttrExpr):
            arr_ref = self._emit_ref_expr(expr.array, checked=checked)
            assert isinstance(expr.array.ty, ArrayType)
            if expr.attr == "size":
                return f"(({arr_ref}).len() as i64)"
            if expr.array.ty.ndim == 1:
                return f"((({arr_ref}).shape()[0] as i64),)"
            return f"((({arr_ref}).shape()[0] as i64), (({arr_ref}).shape()[1] as i64))"

        if isinstance(expr, StaticMethodCallExpr):
            cname = _rust_ident(expr.class_name)
            mname = _rust_ident(expr.method)
            args_c = ", ".join(self._emit_expr(a, checked=checked) for a in expr.args)
            return self._prop(f"{cname}::{mname}({args_c})")

        if isinstance(expr, VarExpr):
            ident = _rust_ident(expr.name)
            if expr.name in self._fn_globals:
                g = f"__g_{ident}"
                return f"(*{g})" if expr.ty.is_copy else f"(*{g}).clone()"
            if expr.name in self._chars:
                return f"{ident}.to_string()"
            if expr.name in self._cursors:
                return f"(*{ident}).clone()"
            if expr.name in self._clones and not expr.ty.is_copy:
                return f"{ident}.clone()"
            if expr.ty.is_copy or expr.ty.is_move_type:
                return ident
            mode = self._cur_param_modes.get(expr.name)
            if isinstance(expr.ty, ArrayType) and mode in (ParamMode.BORROW, ParamMode.BORROW_MUT):
                self._use_helper("arrays")
                return self._prop(f"arrays::map({ident}.view(), |__x| __x)")
            if mode == ParamMode.BORROW:
                return f"(*{ident}).clone()"
            return f"{ident}.clone()"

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
                return "PyDictMap::default()"
            tmp = self._next_tmp("dict")
            insert_parts = [
                f"{tmp}.insert({self._emit_expr(k, checked=checked)}, "
                f"{self._emit_expr(v, checked=checked)})"
                for k, v in zip(expr.keys, expr.values, strict=True)
            ]
            inserts = "; ".join(insert_parts)
            return f"{{ let mut {tmp} = PyDictMap::default(); {inserts}; {tmp} }}"

        if isinstance(expr, IndexExpr):
            if isinstance(expr.value.ty, ListType):
                element = self._row_element(expr.value, expr.index)
                if element is not None:
                    return element
                is_deque = isinstance(expr.value.ty, DequeType)
                helper = "py_deque_get" if is_deque else "py_list_get"
                if isinstance(expr.value.ty, VarTupleType):
                    helper = "py_tuple_get"
                helper = self._use_helper(helper)
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                idx = self._emit_expr(expr.index, checked=checked)
                if isinstance(expr.value.ty, BytesType):
                    self._use_helper("bytes")
                    kind = "bytearray " if isinstance(expr.value.ty, ByteArrayType) else ""
                    return self._prop(f'bytes::get({ref_val}, {idx}, "{kind}index out of range")')
                return self._prop(f"{helper}({ref_val}, {idx})")
            if isinstance(expr.index, PositionExpr):
                found = self._emit_borrow(expr, checked=checked)
                return f"*{found}" if expr.ty.is_copy else f"({found}).clone()"
            if isinstance(expr.value.ty, DictType):
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                return self._emit_dict_lookup(
                    f"({ref_val}).get(__PYRS_KEY__).cloned()", expr.index, checked=checked
                )
            if isinstance(expr.value.ty, TupleType):
                assert isinstance(expr.index, ConstExpr) and isinstance(expr.index.value, int)
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                suffix = "" if expr.ty.is_copy else ".clone()"
                return f"({ref_val}).{expr.index.value}{suffix}"
            if expr.value.ty == Type.STR:
                char = self._char_of(expr, checked=checked)
                if char is not None:
                    return f"{char}.to_string()"
                helper = self._use_helper("py_str_get")
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                idx = self._emit_expr(expr.index, checked=checked)
                return self._prop(f"{helper}({ref_val}, {idx})")
            if isinstance(expr.value.ty, ArrayType):
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                if expr.value.ty.ndim == 1:
                    helper = self._use_helper("py_arr1_get")
                    idx = self._emit_expr(expr.index, checked=checked)
                    raw = self._prop(f"{helper}(({ref_val}).view(), {idx})")
                else:
                    assert isinstance(expr.index, TupleLitExpr) and len(expr.index.elements) == 2
                    helper = self._use_helper("py_arr2_get")
                    i0 = self._emit_expr(expr.index.elements[0], checked=checked)
                    i1 = self._emit_expr(expr.index.elements[1], checked=checked)
                    raw = self._prop(f"{helper}(({ref_val}).view(), {i0}, {i1})")
                if expr.value.ty.dtype == "f32":
                    return f"(({raw}) as f64)"
                if expr.value.ty.dtype == "i32":
                    return f"(({raw}) as i64)"
                return raw

        if isinstance(expr, SliceExpr):
            view = self._text_view(expr, checked=checked)
            if view is not None:
                return f"({view}).to_string()"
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
            if expr.step is not None:
                step_code = self._emit_expr(expr.step, checked=checked)
                if isinstance(expr.value.ty, ListType):
                    helper = self._use_helper("py_list_slice_step")
                    return self._prop(
                        f"{helper}({ref_val}, {start_code}, {stop_code}, {step_code})"
                    )
                if expr.value.ty == Type.STR:
                    helper = self._use_helper("py_str_slice_step")
                    return self._prop(
                        f"{helper}({ref_val}, {start_code}, {stop_code}, {step_code})"
                    )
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
                "tau": "std::f64::consts::TAU",
                "inf": "f64::INFINITY",
                "nan": "f64::NAN",
            }[expr.name]

        if isinstance(expr, MathCallExpr):
            return self._emit_math_call(expr, checked=checked)

        if isinstance(expr, UnaryOpExpr):
            inner = self._emit_expr(expr.operand, checked=checked)
            if expr.op == UnaryOpKind.NEG:
                if checked and expr.ty == Type.INT:
                    return self._prop(f"{self._use_helper('py_checked_neg')}({inner})")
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

    def _emit_dict_lookup(self, lookup: str, key: Expr, *, checked: bool) -> str:
        """Run `lookup` (an `Option` expression using `__PYRS_KEY__`) or raise KeyError(key)."""
        if isinstance(key, VarExpr) and not self._is_char(key):
            ref = self._emit_ref_expr(key, checked=checked)
            err = self._key_error(key, checked=checked)
            return self._prop(f"{lookup.replace('__PYRS_KEY__', ref)}.ok_or_else(|| {err})")
        # Evaluate a computed key exactly once.
        tmp = self._next_tmp("key")
        view = pre = None
        if isinstance(key, ConstExpr):
            view = _rust_str(key.value) if isinstance(key.value, str) else None
        elif self._is_char(key):
            pre = f"let mut {tmp}_buf = [0_u8; 4]; "
            view = f"&*{self._char_of(key, checked=checked)}.encode_utf8(&mut {tmp}_buf)"
        else:
            view = self._text_view(key, checked=checked)
        if view is not None:
            err = f"CoreError::Key({tmp}.to_string())"
            found = f"{lookup.replace('__PYRS_KEY__', tmp)}.ok_or_else(|| {err})"
            return f"{{ {pre or ''}let {tmp} = {view}; {self._prop(found)} }}"
        val = self._emit_expr(key, checked=checked)
        with self._shadowing(tmp):
            err = self._key_error(VarExpr(tmp, key.ty), checked=checked)
        found = f"{lookup.replace('__PYRS_KEY__', f'&{tmp}')}.ok_or_else(|| {err})"
        return f"{{ let {tmp} = {val}; {self._prop(found)} }}"

    def _emit_str_of(self, expr: Expr, *, checked: bool, is_repr: bool = False) -> str:
        """`str(expr)` or `repr(expr)` as an owned Rust String."""
        if expr.ty == Type.STR and not is_repr:
            return self._emit_expr(expr, checked=checked)
        if expr.ty == Type.STR:
            ref = self._emit_ref_expr(expr, checked=checked)
            return f"{self._use_helper('py_str_repr')}({ref})"
        code = self._emit_expr(expr, checked=checked) if expr.ty.is_copy else ""
        if expr.ty == Type.INT:
            return f"({code}).to_string()"
        if expr.ty == Type.FLOAT:
            return f"{self._use_helper('py_float_str')}({code})"
        if expr.ty == Type.BOOL:
            return f'(if {code} {{ "True".to_string() }} else {{ "False".to_string() }})'
        return self._repr_of(expr.ty, self._emit_ref_expr(expr, checked=checked))

    def _frozen(self, code: str) -> str:
        self._use_helper("FrozenSet")
        return f"crate::core_impl::FrozenSet({code})"

    def _emit_fstring(self, expr: FStringExpr, *, checked: bool) -> str:
        if all(isinstance(part, str) for part in expr.parts):
            return _rust_string_literal("".join(p for p in expr.parts if isinstance(p, str)))
        template: list[str] = []
        args: list[str] = []
        for part in expr.parts:
            if isinstance(part, str):
                template.append(part.replace("{", "{{").replace("}", "}}"))
                continue
            template.append("{}")
            if part.spec is None and not part.is_repr:
                args.append(self._shown(part.expr, checked=checked))
                continue
            if part.spec is None:
                args.append(self._emit_str_of(part.expr, checked=checked, is_repr=True))
                continue
            spec = self._emit_ref_expr(part.spec, checked=checked)
            if part.is_repr or part.expr.ty == Type.STR:
                text = self._emit_str_of(part.expr, checked=checked, is_repr=part.is_repr)
                call = f"{self._use_helper('py_format_str')}(&({text}), {spec})"
            elif part.expr.ty == Type.FLOAT:
                val = self._emit_expr(part.expr, checked=checked)
                call = f"{self._use_helper('py_format_f64')}({val}, {spec})"
            else:
                val = self._emit_expr(part.expr, checked=checked)
                if part.expr.ty == Type.BOOL:
                    val = f"i64::from({val})"
                call = f"{self._use_helper('py_format_i64')}({val}, {spec})"
            args.append(self._prop(call))
        return f"format!({_rust_str(''.join(template))}, {', '.join(args)})"

    def _emit_binop(self, expr: BinOpExpr, *, checked: bool) -> str:
        op = expr.op
        if isinstance(expr.ty, DictType) and op == BinOpKind.BIT_OR:
            helper = self._use_helper("py_dict_merge")
            l_ref = self._emit_ref_expr(expr.left, checked=checked)
            r_ref = self._emit_ref_expr(expr.right, checked=checked)
            return f"{helper}({l_ref}, {r_ref})"
        if isinstance(expr.ty, ListType):
            if op == BinOpKind.ADD:
                l_ref = self._emit_ref_expr(expr.left, checked=checked)
                r_ref = self._emit_ref_expr(expr.right, checked=checked)
                return (
                    f"{{ let mut __v = (*({l_ref})).clone(); "
                    f"__v.extend(({r_ref}).iter().cloned()); __v }}"
                )
            if op == BinOpKind.MULT:
                helper = self._use_helper("py_list_repeat")
                if isinstance(expr.left.ty, ListType):
                    l_ref = self._emit_ref_expr(expr.left, checked=checked)
                    n_c = self._emit_expr(expr.right, checked=checked)
                else:
                    n_c = self._emit_expr(expr.left, checked=checked)
                    l_ref = self._emit_ref_expr(expr.right, checked=checked)
                return self._prop(f"{helper}({l_ref}, {n_c})")
        if isinstance(expr.ty, FrozenSetType):
            plain = replace(expr, ty=SetType(expr.ty.elem))
            return self._frozen(self._emit_binop(plain, checked=checked))
        if isinstance(expr.ty, SetType):
            l_ref = self._emit_ref_expr(expr.left, checked=checked)
            r_ref = self._emit_ref_expr(expr.right, checked=checked)
            if op == BinOpKind.BIT_OR:
                return f"({l_ref}).union({r_ref})"
            if op == BinOpKind.BIT_AND:
                return f"({l_ref}).intersection({r_ref})"
            if op == BinOpKind.SUB:
                return f"({l_ref}).difference({r_ref})"
            if op == BinOpKind.BIT_XOR:
                return f"({l_ref}).symmetric_difference({r_ref})"
        if expr.ty == Type.STR and op == BinOpKind.ADD:
            parts: list[Expr] = [expr.right]
            left = expr.left
            while isinstance(left, BinOpExpr) and left.ty == Type.STR and left.op == op:
                parts.append(left.right)
                left = left.left
            pieces = [*reversed([*parts, left])]
            template, shown = "", []
            for piece in pieces:
                if isinstance(piece, ConstExpr) and isinstance(piece.value, str):
                    template += piece.value.replace("{", "{{").replace("}", "}}")
                else:
                    template += "{}"
                    shown.append(self._shown(piece, checked=checked))
            return f"format!({', '.join([_rust_str(template), *shown])})"
        if expr.ty == Type.STR and op == BinOpKind.MULT:
            helper = self._use_helper("py_str_repeat")
            if expr.left.ty == Type.STR:
                s_ref = self._emit_ref_expr(expr.left, checked=checked)
                n_c = self._emit_expr(expr.right, checked=checked)
            else:
                n_c = self._emit_expr(expr.left, checked=checked)
                s_ref = self._emit_ref_expr(expr.right, checked=checked)
            return self._prop(f"{helper}({s_ref}, {n_c})")

        if op == BinOpKind.DIV and expr.left.ty == Type.INT and expr.right.ty == Type.INT:
            l_code = _strip_outer_parens(self._emit_expr(expr.left, checked=checked))
            r_code = _strip_outer_parens(self._emit_expr(expr.right, checked=checked))
            return self._prop(f"{self._use_helper('py_div_i64')}({l_code}, {r_code})")

        if expr.ty == Type.FLOAT:
            l_code = self._as_float(expr.left, checked=checked)
            r_code = self._as_float(expr.right, checked=checked)
            if op == BinOpKind.DIV:
                return self._prop(
                    f"{self._use_helper('py_div_f64')}"
                    f"({_strip_outer_parens(l_code)}, {_strip_outer_parens(r_code)})"
                )
            if op == BinOpKind.FLOOR_DIV:
                return self._prop(f"{self._use_helper('py_floor_div_f64')}({l_code}, {r_code})")
            if op == BinOpKind.MOD:
                return self._prop(f"{self._use_helper('py_mod_f64')}({l_code}, {r_code})")
            if op == BinOpKind.POW:
                return self._prop(f"{self._use_helper('py_pow_f64')}({l_code}, {r_code})")
            return f"({l_code} {op.value} {r_code})"

        l_code = self._emit_expr(expr.left, checked=checked)
        r_code = self._emit_expr(expr.right, checked=checked)
        if (
            op in (BinOpKind.FLOOR_DIV, BinOpKind.MOD)
            and isinstance(expr.right, ConstExpr)
            and type(by := expr.right.value) is int
            and by > 0
        ):
            # With a positive divisor, nothing can fail and Euclidean division is the one of Python.
            whole = op == BinOpKind.FLOOR_DIV
            if by & (by - 1) == 0:
                return f"({l_code} >> {by.bit_length() - 1})" if whole else f"({l_code} & {by - 1})"
            return f"i64::{'div' if whole else 'rem'}_euclid({l_code}, {by})"
        if op == BinOpKind.FLOOR_DIV:
            return self._prop(f"{self._use_helper('py_floor_div_i64')}({l_code}, {r_code})")
        if op == BinOpKind.MOD:
            return self._prop(f"{self._use_helper('py_mod_i64')}({l_code}, {r_code})")
        if op == BinOpKind.POW:
            return self._prop(f"{self._use_helper('py_pow_i64')}({l_code}, {r_code})")
        if op == BinOpKind.LSHIFT:
            return self._prop(f"{self._use_helper('py_lshift_i64')}({l_code}, {r_code})")
        if op == BinOpKind.RSHIFT:
            return self._prop(f"{self._use_helper('py_rshift_i64')}({l_code}, {r_code})")

        if checked and op in (BinOpKind.ADD, BinOpKind.SUB, BinOpKind.MULT):
            if self._ranges is not None and self._ranges.fits(expr):
                return f"({l_code} {op.value} {r_code})"
            if op == BinOpKind.ADD:
                return self._prop(f"{self._use_helper('py_checked_add')}({l_code}, {r_code})")
            if op == BinOpKind.SUB:
                return self._prop(f"{self._use_helper('py_checked_sub')}({l_code}, {r_code})")
            if op == BinOpKind.MULT:
                return self._prop(f"{self._use_helper('py_checked_mul')}({l_code}, {r_code})")

        return f"({l_code} {op.value} {r_code})"

    def _emit_compare_pair(
        self,
        op: CmpOpKind,
        left_code: str,
        left_ty: PyrsType,
        right_code: str,
        right_ty: PyrsType,
    ) -> str:
        if op in (CmpOpKind.IS, CmpOpKind.IS_NOT):
            if isinstance(left_ty, OptionalType):
                method = "is_none()" if op == CmpOpKind.IS else "is_some()"
                return f"({left_code}).{method}"
            if isinstance(right_ty, OptionalType):
                method = "is_none()" if op == CmpOpKind.IS else "is_some()"
                return f"({right_code}).{method}"
            if left_ty == Type.ANY and right_ty == Type.ANY:
                neg = "!" if op == CmpOpKind.IS_NOT else ""
                return f"({neg}({left_code}).same({right_code}))"
            if left_ty == Type.ANY and right_ty == Type.VOID:
                neg = "!" if op == CmpOpKind.IS_NOT else ""
                return f"({neg}({left_code}).is_none)"
            if right_ty == Type.ANY and left_ty == Type.VOID:
                neg = "!" if op == CmpOpKind.IS_NOT else ""
                return f"({neg}({right_code}).is_none)"
            answer = "true" if op == CmpOpKind.IS else "false"
            return self._known(answer, left_code, right_code)
        if op in (CmpOpKind.IN, CmpOpKind.NOT_IN):
            neg = "!" if op == CmpOpKind.NOT_IN else ""
            if right_ty == Type.STR:
                return f"({neg}({right_code}).contains(({left_code}).as_str()))"
            if isinstance(right_ty, (ListType, SetType)):
                if (
                    isinstance(right_ty, ListType)
                    and left_ty == Type.INT
                    and right_ty.elem == Type.FLOAT
                ):
                    left_code = f"&({left_code} as f64)"
                return f"({neg}({right_code}).contains({left_code}))"
            if isinstance(right_ty, DictType):
                return f"({neg}({right_code}).contains_key({left_code}))"

        if left_ty == Type.FLOAT and right_ty == Type.INT:
            left_code, right_code = right_code, left_code
            left_ty, right_ty = right_ty, left_ty
            op = _MIRRORED_CMP.get(op, op)
        if left_ty == Type.INT and right_ty == Type.FLOAT:
            if _SMALL_INT_LITERAL.fullmatch(left_code):
                return f"(({left_code} as f64) {op.value} {right_code})"
            helper = self._use_helper("py_cmp_i64_f64")
            cmp = f"{helper}({left_code}, {right_code})"
            if op == CmpOpKind.EQ:
                return f"({cmp} == Some(std::cmp::Ordering::Equal))"
            if op == CmpOpKind.NOT_EQ:
                return f"({cmp} != Some(std::cmp::Ordering::Equal))"
            method = {
                CmpOpKind.LT: "is_lt",
                CmpOpKind.LT_E: "is_le",
                CmpOpKind.GT: "is_gt",
                CmpOpKind.GT_E: "is_ge",
            }[op]
            return f"{cmp}.is_some_and(std::cmp::Ordering::{method})"
        return f"({left_code} {op.value} {right_code})"

    def _is_char(self, expr: Expr) -> bool:
        if isinstance(expr, ConstExpr):
            return isinstance(expr.value, str) and len(expr.value) == 1
        if isinstance(expr, VarExpr):
            return expr.name in self._chars
        return (
            isinstance(expr, IndexExpr)
            and isinstance(expr.value, VarExpr)
            and expr.value.name in self._texts
        )

    def _char_of(self, expr: Expr, *, checked: bool) -> str | None:
        """A text of one character as a Rust `char`, if it is known to be one."""
        if isinstance(expr, ConstExpr):
            one = isinstance(expr.value, str) and len(expr.value) == 1
            return _rust_char(expr.value) if one else None
        if isinstance(expr, VarExpr):
            return _rust_ident(expr.name) if expr.name in self._chars else None
        if isinstance(expr, IndexExpr) and expr.value.ty == Type.STR:
            byte = self._row_element(expr.value, expr.index)
            if byte is not None:
                # The text is ASCII. The mask tells rustc too.
                return f"char::from({byte} & 0x7f)"
            if isinstance(expr.value, VarExpr) and expr.value.name in self._texts:
                text = self._texts[expr.value.name]
                ref = self._emit_ref_expr(expr.value, checked=checked)
                idx = _strip_outer_parens(self._emit_expr(expr.index, checked=checked))
                return self._prop(f"{text}.at({ref}, {idx})")
            helper = self._use_helper("py_str_char")
            ref = self._emit_ref_expr(expr.value, checked=checked)
            idx = _strip_outer_parens(self._emit_expr(expr.index, checked=checked))
            return self._prop(f"{helper}({ref}, {idx})")
        return None

    def _text_view(self, expr: Expr, *, checked: bool, brief: bool = True) -> str | None:
        """`&str` of a text that exists already or fits on the stack. In the second case it lives
        only as long as the expression around it, which `brief` allows."""
        if (
            isinstance(expr, SliceExpr)
            and expr.step is None
            and isinstance(expr.value, VarExpr)
            and expr.value.name in self._texts
        ):
            text = self._texts[expr.value.name]
            ref = self._emit_ref_expr(expr.value, checked=checked)
            start, stop = (
                "None" if at is None else f"Some({self._emit_expr(at, checked=checked)})"
                for at in (expr.start, expr.stop)
            )
            return f"{text}.slice({ref}, {start}, {stop})"
        if brief and not isinstance(expr, ConstExpr):
            char = self._char_of(expr, checked=checked)
            if char is not None:
                return f"(&*{char}.encode_utf8(&mut [0_u8; 4]))"
        return None

    def _shown(self, expr: Expr, *, checked: bool) -> str:
        """`str(expr)` as something that `format!` can write, without a copy where possible."""
        while (
            isinstance(expr, CallExpr)
            and expr.is_builtin
            and expr.func_name == "str"
            and len(expr.args) == 1
            and expr.args[0].ty in (Type.INT, Type.STR)
        ):
            expr = expr.args[0]
        if expr.ty == Type.INT:
            return self._emit_expr(expr, checked=checked)
        if expr.ty != Type.STR:
            return self._emit_str_of(expr, checked=checked)
        found = self._char_of(expr, checked=checked) or self._text_view(expr, checked=checked)
        return found or self._emit_ref_expr(expr, checked=checked)

    def _emit_str_arg(self, expr: Expr, *, checked: bool, brief: bool = True) -> str:
        """Argument for a `&str` parameter, without a copy where that is possible."""
        view = self._text_view(expr, checked=checked, brief=brief)
        return view if view is not None else self._emit_ref_expr(expr, checked=checked)

    def _emit_str_view(self, expr: Expr, *, checked: bool) -> str:
        if isinstance(expr, ConstExpr):
            assert isinstance(expr.value, str)
            return _rust_str(expr.value)
        view = self._text_view(expr, checked=checked)
        if view is not None:
            return view
        return f"({self._emit_ref_expr(expr, checked=checked)}).as_str()"

    def _emit_compare(self, expr: CompareExpr, *, checked: bool) -> str:
        if len(expr.ops) == 1:
            op = expr.ops[0]
            if op in (CmpOpKind.IN, CmpOpKind.NOT_IN):
                comp = expr.comparators[0]
                if comp.ty == Type.STR:
                    char = self._char_of(expr.left, checked=checked)
                    neg = "!" if op == CmpOpKind.NOT_IN else ""
                    if isinstance(comp, ConstExpr) and char is not None and comp.value:
                        assert isinstance(comp.value, str)
                        options = " | ".join(map(_rust_char, dict.fromkeys(comp.value)))
                        return f"({neg}matches!({char}, {options}))"
                    if char is not None:
                        text = self._emit_str_view(comp, checked=checked)
                        return f"({neg}{text}.contains({char}))"
                    text = self._emit_str_view(comp, checked=checked)
                    part = self._emit_str_view(expr.left, checked=checked)
                    return f"({neg}{text}.contains({part}))"
                if (
                    isinstance(comp.ty, ListType)
                    and expr.left.ty == Type.INT
                    and comp.ty.elem == Type.FLOAT
                ):
                    l_code = self._emit_expr(expr.left, checked=checked)
                else:
                    l_code = self._emit_ref_expr(expr.left, checked=checked)
                if isinstance(comp.ty, DictType) and isinstance(expr.left, ConstExpr):
                    if isinstance(expr.left.value, str):
                        l_code = _rust_str(expr.left.value)
                r_code = self._emit_ref_expr(comp, checked=checked)
                return self._emit_compare_pair(op, l_code, expr.left.ty, r_code, comp.ty)
            if op in (CmpOpKind.IS, CmpOpKind.IS_NOT):
                l_code = self._emit_ref_expr(expr.left, checked=checked)
                r_code = self._emit_ref_expr(expr.comparators[0], checked=checked)
                return self._emit_compare_pair(
                    op, l_code, expr.left.ty, r_code, expr.comparators[0].ty
                )
            if expr.left.ty == Type.STR and expr.comparators[0].ty == Type.STR:
                # Compare characters or &str, so that nothing is allocated.
                chars = [
                    self._char_of(e, checked=checked) for e in (expr.left, expr.comparators[0])
                ]
                if None not in chars:
                    return f"({chars[0]} {op.value} {chars[1]})"
                l_code = self._emit_str_view(expr.left, checked=checked)
                r_code = self._emit_str_view(expr.comparators[0], checked=checked)
                return f"({l_code} {op.value} {r_code})"
            if not expr.left.ty.is_copy or not expr.comparators[0].ty.is_copy:
                l_code = self._emit_ref_expr(expr.left, checked=checked)
                r_code = self._emit_ref_expr(expr.comparators[0], checked=checked)
            else:
                l_code = self._emit_expr(expr.left, checked=checked)
                r_code = self._emit_expr(expr.comparators[0], checked=checked)
            return self._emit_compare_pair(op, l_code, expr.left.ty, r_code, expr.comparators[0].ty)

        # Chained comparison: bind each operand once in short-circuiting nested blocks.
        operands: list[Expr] = [expr.left, *expr.comparators]
        ordered = not {CmpOpKind.IN, CmpOpKind.NOT_IN, CmpOpKind.IS, CmpOpKind.IS_NOT} & {*expr.ops}
        texts = ordered and all(o.ty == Type.STR for o in operands)
        chars = texts and all(self._is_char(o) for o in operands)

        def operand(op: Expr) -> str:
            if op.ty.is_copy:
                return self._emit_expr(op, checked=checked)
            if chars:
                return self._char_of(op, checked=checked) or ""
            if not texts:
                return self._emit_ref_expr(op, checked=checked)
            if isinstance(op, ConstExpr):
                return self._emit_str_view(op, checked=checked)
            return self._emit_str_arg(op, checked=checked, brief=False)

        kind = ": &str" if texts and not chars else ""
        first_tmp = self._next_tmp("cmp")
        first_val = operand(operands[0])

        def build_chain(idx: int, prev_tmp: str, prev_ty: PyrsType) -> str:
            cur_tmp = self._next_tmp("cmp")
            cur_op = operands[idx + 1]
            cur_val = operand(cur_op)
            cur_ty = cur_op.ty
            cmp_expr = self._emit_compare_pair(expr.ops[idx], prev_tmp, prev_ty, cur_tmp, cur_ty)
            if idx == len(expr.ops) - 1:
                return f"{{ let {cur_tmp}{kind} = {cur_val}; {_strip_outer_parens(cmp_expr)} }}"
            rest = build_chain(idx + 1, cur_tmp, cur_ty)
            return f"{{ let {cur_tmp}{kind} = {cur_val}; {cmp_expr} && {rest} }}"

        inner = build_chain(0, first_tmp, operands[0].ty)
        return f"{{ let {first_tmp}{kind} = {first_val}; {inner} }}"

    def _emit_comp_iter_source(self, iterable: Expr, *, checked: bool, borrow: bool = False) -> str:
        """What a comprehension goes through; `borrow` asks for references to the elements."""
        if (
            isinstance(iterable, CallExpr)
            and iterable.is_builtin
            and iterable.func_name == "__range"
        ):
            r_args = iterable.args
            if len(r_args) == 1:
                stop = self._emit_expr(r_args[0], checked=checked)
                return f"(0_i64..{stop})"
            if len(r_args) == 2:
                start = self._emit_expr(r_args[0], checked=checked)
                stop = self._emit_expr(r_args[1], checked=checked)
                return f"({start}..{stop})"
            self._use_helper("PyRange")
            s0 = self._emit_expr(r_args[0], checked=checked)
            s1 = self._emit_expr(r_args[1], checked=checked)
            s2 = self._emit_expr(r_args[2], checked=checked)
            return self._prop(f"PyRange::new({s0}, {s1}, {s2})")
        if _is_char_list(iterable):
            ref = self._emit_ref_expr(iterable.args[0], checked=checked)
            return f"({ref}).chars()" + ("" if borrow else ".map(|__c| __c.to_string())")
        it_ref = self._emit_ref_expr(iterable, checked=checked)
        if iterable.ty == Type.STR:
            return f"({it_ref}).chars()" + ("" if borrow else ".map(|__c| __c.to_string())")
        if isinstance(iterable.ty, (ListType, SetType)):
            return f"({it_ref}).iter()" + ("" if borrow else ".cloned()")
        if isinstance(iterable.ty, DictType):
            return f"({it_ref}).keys().cloned()"
        raise AssertionError(f"Unsupported comprehension iterable: {iterable.ty!r}")

    def _mut_if_changed(self, name: str, body: object) -> str:
        """`mut ` for the variable of a comprehension that changes it."""
        return _mut(name, self._changed_in(body, VarExpr(name, Type.INT)))

    def _emit_seq_comp(self, expr: ListCompExpr | SetCompExpr, *, checked: bool) -> str:
        out_tmp = self._next_tmp("comp")
        target = _rust_ident(expr.target)
        borrow = self._only_reads(expr.target, expr.target_ty, expr.iterable, (expr.elt, expr.cond))
        char = self._binds_char(expr.target, expr.iterable)
        src = self._emit_comp_iter_source(expr.iterable, checked=checked, borrow=borrow or char)
        with self._shadowing(expr.target, borrowed=borrow, char=char):
            elt_code = self._emit_expr(expr.elt, checked=checked)
            cond_code = (
                _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
                if expr.cond is not None
                else None
            )
        if isinstance(expr, ListCompExpr):
            if cond_code is None:
                return self._emit_full_comp(expr, out_tmp, src, elt_code, checked=checked)
            init = f"let mut {out_tmp}: {expr.ty.rust_type()} = Vec::new();"
            push = f"{out_tmp}.push({elt_code});"
        else:
            init = f"let mut {out_tmp}: {expr.ty.rust_type()} = SetTable::new();"
            push = f"{out_tmp}.insert({elt_code});"
        if cond_code is not None:
            body = f"if {cond_code} {{ {push} }}"
        else:
            body = push
        mut = self._mut_if_changed(expr.target, (expr.elt, expr.cond))
        body = self._poll(expr) + body
        return f"{{ {init} for {mut}{target} in {src} {{ {body} }} {out_tmp} }}"

    def _emit_full_comp(
        self, expr: ListCompExpr, out: str, src: str, elt: str, *, checked: bool
    ) -> str:
        """A list comprehension without `if`, whose length is known before."""
        target = self._mut_if_changed(expr.target, expr.elt) + _rust_ident(expr.target)
        ty = expr.ty.rust_type()
        poll = self._poll(expr)
        simple_range = (
            isinstance(expr.iterable, CallExpr)
            and expr.iterable.is_builtin
            and expr.iterable.func_name == "__range"
            and len(expr.iterable.args) < 3
        )
        if simple_range and poll and not any(map(self._calls_function, walk(expr))):
            part = self._next_tmp("part")
            poll = self._poll(expr, by=f"({part}.end - {part}.start) as u32")
            plain = (VarExpr, ConstExpr, BinOpExpr, UnaryOpExpr, CompareExpr, BoolOpExpr, IfExpExpr)
            if "?" in elt or not all(isinstance(n, plain) for n in walk(expr.elt)):
                fill = f"{out}.reserve({part}.clone().count()); "
                fill += f"for {target} in {part} {{ {out}.push({elt}); }}"
            else:
                fill = f"{out}.extend({part}.map(|{target}| {elt}));"
            parts = self._use_helper("PyParts")
            codes = [self._emit_expr(arg, checked=checked) for arg in expr.iterable.args]
            ends = ", ".join(codes if len(codes) == 2 else ["0_i64", *codes])
            return (
                f"{{ let mut {out}: {ty} = Vec::new(); "
                f"for {part} in {parts}::new({ends}) {{ {poll}{fill} }} {out} }}"
            )
        given = self._next_tmp("given")
        room = f"Vec::with_capacity({given}.size_hint().0.min(1 << 16))"
        return (
            # `match` keeps what `src` borrows from until the end.
            f"match {src} {{ {given} => {{ let mut {out}: {ty} = {room}; "
            f"for {target} in {given} {{ {poll}{out}.push({elt}); }} {out} }} }}"
        )

    def _emit_dict_comp(self, expr: DictCompExpr, *, checked: bool) -> str:
        out_tmp = self._next_tmp("dcomp")
        init = f"let mut {out_tmp}: {expr.ty.rust_type()} = PyDictMap::default();"
        with self._shadowing(expr.key_target, expr.val_target or expr.key_target):
            k_code = self._emit_expr(expr.key_expr, checked=checked)
            v_code = self._emit_expr(expr.val_expr, checked=checked)
            cond_code = (
                _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
                if expr.cond is not None
                else None
            )
        ins = f"{out_tmp}.insert({k_code}, {v_code});"
        parts = (expr.key_expr, expr.val_expr, expr.cond)
        if cond_code is not None:
            body = f"if {cond_code} {{ {ins} }}"
        else:
            body = ins
        body = self._poll(expr) + body
        if expr.val_target is not None:
            kt = self._mut_if_changed(expr.key_target, parts) + _rust_ident(expr.key_target)
            vt = self._mut_if_changed(expr.val_target, parts) + _rust_ident(expr.val_target)
            d_ref = self._emit_ref_expr(expr.iterable, checked=checked)
            src = f"({d_ref}).iter().map(|(k, v)| (k.clone(), v.clone()))"
            return f"{{ {init} for ({kt}, {vt}) in {src} {{ {body} }} {out_tmp} }}"
        kt = self._mut_if_changed(expr.key_target, parts) + _rust_ident(expr.key_target)
        src = self._emit_comp_iter_source(expr.iterable, checked=checked)
        return f"{{ {init} for {kt} in {src} {{ {body} }} {out_tmp} }}"
