"""Expression, operator, and comprehension code emission mixin."""

from __future__ import annotations

from pyrs.codegen.helpers import (
    _rust_float_literal,
    _rust_ident,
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
    CallExpr,
    CmpOpKind,
    CompareExpr,
    ConstExpr,
    ConstRefExpr,
    ConstructExpr,
    DictCompExpr,
    DictLitExpr,
    DictType,
    Expr,
    FieldAccessExpr,
    FStringExpr,
    FStringPart,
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
)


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
            cname = _rust_ident(expr.name)
            if expr.ty == Type.STR:
                return f"{cname}.to_string()"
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
            return (
                f"match &*({ref_v}) {{ "
                f"{expr.value.ty.enum_name}::{expr.variant_name}(__v) => {ret}, "
                "_ => unreachable!() }"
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
                    return "false"
                return f"matches!({ref_v}, {' | '.join(pats)})"
            return "true" if expr.value.ty in expr.target_tys else "false"

        if isinstance(expr, UnwrapOptExpr):
            ref_v = self._emit_ref_expr(expr.value, checked=checked)
            if expr.ty.is_copy:
                return f"(*({ref_v}).as_ref().unwrap())"
            return f"({ref_v}).as_ref().unwrap().clone()"

        if isinstance(expr, SetLitExpr):
            if not expr.elements:
                return "std::collections::HashSet::new()"
            tmp = self._next_tmp("set")
            inserts = "; ".join(
                f"{tmp}.insert({self._emit_expr(e, checked=checked)})" for e in expr.elements
            )
            return f"{{ let mut {tmp} = std::collections::HashSet::new(); {inserts}; {tmp} }}"

        if isinstance(expr, FStringExpr):
            fmt_pieces: list[str] = []
            arg_pieces: list[str] = []
            for part in expr.parts:
                if isinstance(part, str):
                    esc = (
                        part.replace("\\", "\\\\")
                        .replace('"', '\\"')
                        .replace("\n", "\\n")
                        .replace("\r", "\\r")
                        .replace("\t", "\\t")
                        .replace("{", "{{")
                        .replace("}", "}}")
                    )
                    fmt_pieces.append(esc)
                elif isinstance(part, FStringPart):
                    fmt_pieces.append(f"{{{part.rust_fmt}}}")
                    val_code = self._emit_expr(part.expr, checked=checked)
                    if part.is_repr and part.expr.ty == Type.STR:
                        helper = self._use_helper("py_str_repr")
                        arg_pieces.append(f"{helper}(&({val_code}))")
                    elif part.expr.ty == Type.BOOL and not part.rust_fmt:
                        arg_pieces.append(f'(if {val_code} {{ "True" }} else {{ "False" }})')
                    elif part.expr.ty == Type.FLOAT and not part.rust_fmt:
                        helper = self._use_helper("py_float_str")
                        arg_pieces.append(f"{helper}({val_code})")
                    else:
                        arg_pieces.append(val_code)
            fmt_str = "".join(fmt_pieces)
            if not arg_pieces:
                return f'"{fmt_str}".to_string()'
            return f'format!("{fmt_str}", {", ".join(arg_pieces)})'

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
                    parts.append(f"{_rust_ident(fld.name)}: ({acode}).map(Box::new)")
                else:
                    parts.append(f"{_rust_ident(fld.name)}: {acode}")
            return f"{cname} {{ {', '.join(parts)} }}"

        if isinstance(expr, FieldAccessExpr):
            fname = _rust_ident(expr.field_name)
            if isinstance(expr.receiver, VarExpr):
                recv = _rust_ident(expr.receiver.name)
            else:
                recv = f"({self._emit_expr(expr.receiver, checked=checked)})"
            if expr.is_property:
                return self._prop(f"{recv}.{fname}()")
            if expr.is_boxed:
                return f"{recv}.{fname}.as_deref().cloned()"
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
            if expr.ty.ndim == 1:
                n = self._emit_expr(expr.args[0], checked=checked)
                dim_n = self._prop(
                    f"{{ let __d = {n}; if __d < 0 {{ "
                    'Err(CoreError::Value("negative dimensions are not allowed".to_string())) '
                    "} else { Ok(__d as usize) } }"
                )
                shape_code = f"({dim_n},)"
            else:
                r = self._emit_expr(expr.args[0], checked=checked)
                c = self._emit_expr(expr.args[1], checked=checked)
                dim_r = self._prop(
                    f"{{ let __d = {r}; if __d < 0 {{ "
                    'Err(CoreError::Value("negative dimensions are not allowed".to_string())) '
                    "} else { Ok(__d as usize) } }"
                )
                dim_c = self._prop(
                    f"{{ let __d = {c}; if __d < 0 {{ "
                    'Err(CoreError::Value("negative dimensions are not allowed".to_string())) '
                    "} else { Ok(__d as usize) } }"
                )
                shape_code = f"({dim_r}, {dim_c})"
            if dt == "bool":
                fill = "true" if expr.kind == "ones" else "false"
                return f"ndarray::Array{expr.ty.ndim}::<bool>::from_elem({shape_code}, {fill})"
            ctor = "ones" if expr.kind == "ones" else "zeros"
            return f"ndarray::Array{expr.ty.ndim}::<{dt}>::{ctor}({shape_code})"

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
            if expr.ty.is_copy or expr.ty.is_move_type:
                return ident
            if self._cur_param_modes.get(expr.name) == ParamMode.BORROW:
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
                return self._prop(f"{helper}({ref_val}, {idx})")
            if isinstance(expr.value.ty, DictType):
                self._uses_key_error = True
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                k = self._emit_ref_expr(expr.index, checked=checked)
                return self._prop(
                    f"({ref_val}).get({k}).cloned()"
                    '.ok_or_else(|| CoreError::Key("key not found".to_string()))'
                )
            if isinstance(expr.value.ty, TupleType):
                assert isinstance(expr.index, ConstExpr) and isinstance(expr.index.value, int)
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                suffix = "" if expr.ty.is_copy else ".clone()"
                return f"({ref_val}).{expr.index.value}{suffix}"
            if expr.value.ty == Type.STR:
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
                "inf": "f64::INFINITY",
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
                return f"{helper}({l_ref}, {n_c})"
        if isinstance(expr.ty, SetType):
            l_ref = self._emit_ref_expr(expr.left, checked=checked)
            r_ref = self._emit_ref_expr(expr.right, checked=checked)
            if op == BinOpKind.BIT_OR:
                return (
                    f"({l_ref}).union({r_ref}).cloned().collect::<std::collections::HashSet<_>>()"
                )
            if op == BinOpKind.BIT_AND:
                return (
                    f"({l_ref}).intersection({r_ref}).cloned()"
                    ".collect::<std::collections::HashSet<_>>()"
                )
            if op == BinOpKind.SUB:
                return (
                    f"({l_ref}).difference({r_ref}).cloned()"
                    ".collect::<std::collections::HashSet<_>>()"
                )
            if op == BinOpKind.BIT_XOR:
                return (
                    f"({l_ref}).symmetric_difference({r_ref}).cloned()"
                    ".collect::<std::collections::HashSet<_>>()"
                )
        if expr.ty == Type.STR and op == BinOpKind.ADD:
            l_code = self._emit_expr(expr.left, checked=checked)
            r_code = self._emit_expr(expr.right, checked=checked)
            return f'format!("{{}}{{}}", {l_code}, {r_code})'
        if expr.ty == Type.STR and op == BinOpKind.MULT:
            helper = self._use_helper("py_str_repeat")
            if expr.left.ty == Type.STR:
                s_ref = self._emit_ref_expr(expr.left, checked=checked)
                n_c = self._emit_expr(expr.right, checked=checked)
            else:
                n_c = self._emit_expr(expr.left, checked=checked)
                s_ref = self._emit_ref_expr(expr.right, checked=checked)
            return f"{helper}({s_ref}, {n_c})"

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
                return f"({l_code}).powf({r_code})"
            return f"({l_code} {op.value} {r_code})"

        l_code = self._emit_expr(expr.left, checked=checked)
        r_code = self._emit_expr(expr.right, checked=checked)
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

        if checked:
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
            return "true" if op == CmpOpKind.IS else "false"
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
            if op in (CmpOpKind.IS, CmpOpKind.IS_NOT):
                l_code = self._emit_ref_expr(expr.left, checked=checked)
                r_code = self._emit_ref_expr(expr.comparators[0], checked=checked)
                return self._emit_compare_pair(
                    op, l_code, expr.left.ty, r_code, expr.comparators[0].ty
                )
            if not expr.left.ty.is_copy or not expr.comparators[0].ty.is_copy:
                l_code = self._emit_ref_expr(expr.left, checked=checked)
                r_code = self._emit_ref_expr(expr.comparators[0], checked=checked)
            else:
                l_code = self._emit_expr(expr.left, checked=checked)
                r_code = self._emit_expr(expr.comparators[0], checked=checked)
            return self._emit_compare_pair(op, l_code, expr.left.ty, r_code, expr.comparators[0].ty)

        # Chained comparison: bind each operand once in short-circuiting nested blocks.
        operands: list[Expr] = [expr.left, *expr.comparators]
        first_tmp = self._next_tmp("cmp")
        first_is_copy = operands[0].ty.is_copy
        first_val = (
            self._emit_expr(operands[0], checked=checked)
            if first_is_copy
            else self._emit_ref_expr(operands[0], checked=checked)
        )

        def build_chain(idx: int, prev_tmp: str, prev_ty: PyrsType) -> str:
            cur_tmp = self._next_tmp("cmp")
            cur_op = operands[idx + 1]
            cur_val = (
                self._emit_expr(cur_op, checked=checked)
                if cur_op.ty.is_copy
                else self._emit_ref_expr(cur_op, checked=checked)
            )
            cur_ty = cur_op.ty
            cmp_expr = self._emit_compare_pair(expr.ops[idx], prev_tmp, prev_ty, cur_tmp, cur_ty)
            if idx == len(expr.ops) - 1:
                return f"{{ let {cur_tmp} = {cur_val}; {_strip_outer_parens(cmp_expr)} }}"
            rest = build_chain(idx + 1, cur_tmp, cur_ty)
            return f"{{ let {cur_tmp} = {cur_val}; {cmp_expr} && {rest} }}"

        inner = build_chain(0, first_tmp, operands[0].ty)
        return f"{{ let {first_tmp} = {first_val}; {inner} }}"

    def _emit_comp_iter_source(self, iterable: Expr, *, checked: bool) -> str:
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
        it_ref = self._emit_ref_expr(iterable, checked=checked)
        if isinstance(iterable.ty, (ListType, SetType)):
            return f"({it_ref}).iter().cloned()"
        if isinstance(iterable.ty, DictType):
            return f"({it_ref}).keys().cloned()"
        raise AssertionError(f"Unsupported comprehension iterable: {iterable.ty!r}")

    def _emit_seq_comp(self, expr: ListCompExpr | SetCompExpr, *, checked: bool) -> str:
        out_tmp = self._next_tmp("comp")
        target = _rust_ident(expr.target)
        src = self._emit_comp_iter_source(expr.iterable, checked=checked)
        elt_code = self._emit_expr(expr.elt, checked=checked)
        if isinstance(expr, ListCompExpr):
            init = f"let mut {out_tmp}: {expr.ty.rust_type()} = Vec::new();"
            push = f"{out_tmp}.push({elt_code});"
        else:
            init = f"let mut {out_tmp}: {expr.ty.rust_type()} = std::collections::HashSet::new();"
            push = f"{out_tmp}.insert({elt_code});"
        if expr.cond is not None:
            cond_code = _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
            body = f"if {cond_code} {{ {push} }}"
        else:
            body = push
        return f"{{ {init} for {target} in {src} {{ {body} }} {out_tmp} }}"

    def _emit_dict_comp(self, expr: DictCompExpr, *, checked: bool) -> str:
        out_tmp = self._next_tmp("dcomp")
        init = f"let mut {out_tmp}: {expr.ty.rust_type()} = std::collections::HashMap::new();"
        k_code = self._emit_expr(expr.key_expr, checked=checked)
        v_code = self._emit_expr(expr.val_expr, checked=checked)
        ins = f"{out_tmp}.insert({k_code}, {v_code});"
        if expr.cond is not None:
            cond_code = _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
            body = f"if {cond_code} {{ {ins} }}"
        else:
            body = ins
        if expr.val_target is not None:
            kt = _rust_ident(expr.key_target)
            vt = _rust_ident(expr.val_target)
            d_ref = self._emit_ref_expr(expr.iterable, checked=checked)
            src = f"({d_ref}).iter().map(|(k, v)| (k.clone(), v.clone()))"
            return f"{{ {init} for ({kt}, {vt}) in {src} {{ {body} }} {out_tmp} }}"
        kt = _rust_ident(expr.key_target)
        src = self._emit_comp_iter_source(expr.iterable, checked=checked)
        return f"{{ {init} for {kt} in {src} {{ {body} }} {out_tmp} }}"
