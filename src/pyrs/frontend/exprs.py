"""Expression and coercion lowering mixin for _FunctionLowerer."""

from __future__ import annotations

import ast

from pyrs.frontend.fstring import translate_format_spec
from pyrs.frontend.types import (
    BINOP_MAP,
    CMPOP_MAP,
    MATH_CONSTANTS,
    UNARYOP_MAP,
)
from pyrs.ir import (
    ArrayAttrExpr,
    ArrayType,
    BinOpExpr,
    BinOpKind,
    BoolOpExpr,
    BoolOpKind,
    CallExpr,
    ClassType,
    CmpOpKind,
    CompareExpr,
    ConstExpr,
    ConstRefExpr,
    DictCompExpr,
    DictLitExpr,
    DictType,
    Expr,
    FieldAccessExpr,
    FStringExpr,
    FStringPart,
    IfExpExpr,
    IndexExpr,
    ListCompExpr,
    ListLitExpr,
    ListType,
    MathConstExpr,
    NoneExpr,
    OptionalType,
    PyrsType,
    SetCompExpr,
    SetLitExpr,
    SetType,
    SliceExpr,
    SomeExpr,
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
    """Expression and coercion lowering mixin for _FunctionLowerer."""

    def _lower_array_index(
        self, slice_node: ast.expr, arr_ty: ArrayType, cur_init: set[str]
    ) -> Expr:
        if arr_ty.ndim == 1:
            idx = self._lower_expr(slice_node, cur_init)
            if idx.ty != Type.INT:
                raise self._err(slice_node, f"1D array index must be 'int', got '{idx.ty}'")
            return idx
        if isinstance(slice_node, ast.Tuple) and len(slice_node.elts) == 2:
            i0 = self._lower_expr(slice_node.elts[0], cur_init)
            i1 = self._lower_expr(slice_node.elts[1], cur_init)
            if i0.ty != Type.INT or i1.ty != Type.INT:
                raise self._err(slice_node, "2D array indices must be (int, int)")
            return TupleLitExpr(elements=(i0, i1), ty=TupleType((Type.INT, Type.INT)))
        raise self._err(slice_node, "2D array requires a 2-tuple index: a[i, j]")

    def _lower_bool_condition(self, node: ast.expr, cur_init: set[str]) -> Expr:
        expr = self._lower_expr(node, cur_init)
        if expr.ty == Type.BOOL:
            return expr
        if expr.ty == Type.INT:
            return CompareExpr(expr, (CmpOpKind.NOT_EQ,), (ConstExpr(0, Type.INT),), Type.BOOL)
        if expr.ty == Type.FLOAT:
            return CompareExpr(expr, (CmpOpKind.NOT_EQ,), (ConstExpr(0.0, Type.FLOAT),), Type.BOOL)
        if expr.ty == Type.STR or isinstance(expr.ty, (ListType, DictType, SetType, OptionalType)):
            return CallExpr("bool", (expr,), Type.BOOL, is_builtin=True)
        raise self._err(node, f"Cannot use '{expr.ty}' as a boolean condition")

    def _lower_expr(
        self,
        node: ast.expr,
        cur_init: set[str],
        *,
        expected_ty: PyrsType | None = None,
    ) -> Expr:
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool):
                return ConstExpr(val, Type.BOOL)
            if isinstance(val, int):
                if not (-(2**63) <= val <= 2**63 - 1):
                    raise self._err(
                        node,
                        f"Integer literal {val} overflows 64-bit signed integer (i64)",
                        hint="py-rs integers map to i64",
                    )
                return ConstExpr(val, Type.INT)
            if isinstance(val, float):
                return ConstExpr(val, Type.FLOAT)
            if isinstance(val, str):
                return ConstExpr(val, Type.STR)
            if val is None:
                return ConstExpr(None, Type.VOID)
            raise self._err(node, f"Unsupported constant literal type '{type(val).__name__}'")

        if isinstance(node, ast.Name):
            name = node.id
            if name in cur_init and name in self.var_types:
                base_ty = self.var_types[name]
                raw_var: Expr = VarExpr(name=name, ty=base_ty, lineno=node.lineno)
                if name in self.narrowed:
                    target_n = self.narrowed[name]
                    if isinstance(base_ty, OptionalType):
                        unwrapped: Expr = UnwrapOptExpr(value=raw_var, ty=base_ty.inner)
                        if (
                            isinstance(base_ty.inner, UnionType)
                            and target_n in base_ty.inner.variants
                        ):
                            return UnionUnwrapExpr(
                                value=unwrapped,
                                variant_name=base_ty.inner.variant_name(target_n),
                                ty=target_n,
                            )
                        return unwrapped
                    if isinstance(base_ty, UnionType) and target_n in base_ty.variants:
                        return UnionUnwrapExpr(
                            value=raw_var,
                            variant_name=base_ty.variant_name(target_n),
                            ty=target_n,
                        )
                return raw_var
            if name in self.var_types:
                raise self._err(
                    node,
                    f"Variable '{name}' may be uninitialized when read here",
                    hint=f"Initialize '{name}' before the branch or loop",
                )
            if name in self.module_consts:
                c = self.module_consts[name]
                return ConstRefExpr(name=name, ty=c.ty)
            direct_math = self.math_imports.resolve_direct(name)
            if direct_math in MATH_CONSTANTS:
                return MathConstExpr(name=direct_math, ty=Type.FLOAT)
            raise self._err(node, f"Undefined variable '{name}'")

        if isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in self.math_imports.module_aliases
                and node.value.id not in self.var_types
            ):
                if node.attr in MATH_CONSTANTS:
                    return MathConstExpr(name=node.attr, ty=Type.FLOAT)
                raise self._err(
                    node,
                    f"Unsupported math attribute 'math.{node.attr}'",
                    hint=f"Supported math constants: {', '.join(sorted(MATH_CONSTANTS))}",
                )
            recv = self._lower_expr(node.value, cur_init)
            if isinstance(recv.ty, ArrayType):
                self.uses_numpy = True
                if node.attr == "shape":
                    shape_ty = TupleType(tuple(Type.INT for _ in range(recv.ty.ndim)))
                    return ArrayAttrExpr(array=recv, attr="shape", ty=shape_ty)
                if node.attr == "size":
                    return ArrayAttrExpr(array=recv, attr="size", ty=Type.INT)
                raise self._err(
                    node,
                    f"Unsupported NumPy array attribute '.{node.attr}'",
                    hint="Supported array attributes: .shape, .size",
                )
            if isinstance(recv.ty, ClassType) and recv.ty.name in self.module_classes:
                cls_meta = self.module_classes[recv.ty.name]
                fld = cls_meta.field_by_name(node.attr)
                if fld is not None:
                    return FieldAccessExpr(
                        receiver=recv,
                        field_name=fld.name,
                        ty=fld.ty,
                        is_boxed=fld.is_boxed,
                        is_property=False,
                    )
                msig = cls_meta.methods.get(node.attr)
                if msig is not None and msig.kind == "property":
                    return FieldAccessExpr(
                        receiver=recv,
                        field_name=msig.name,
                        ty=msig.return_ty,
                        is_boxed=False,
                        is_property=True,
                    )
                raise self._err(
                    node,
                    f"Dataclass '{cls_meta.name}' has no field or property '{node.attr}'",
                )
            raise self._err(
                node,
                f"Unsupported attribute access '{ast.unparse(node)}'",
            )

        if isinstance(node, ast.List):
            if not node.elts:
                if isinstance(expected_ty, ListType):
                    return ListLitExpr(elements=(), ty=expected_ty)
                raise self._err(
                    node,
                    "Empty list literal '[]' requires an explicit type annotation",
                    hint="Annotate the variable, e.g. 'items: list[int] = []'",
                )
            elem_expected = expected_ty.elem if isinstance(expected_ty, ListType) else None
            elems = [self._lower_expr(e, cur_init, expected_ty=elem_expected) for e in node.elts]
            elem_ty = elems[0].ty
            if elem_ty == Type.VOID:
                raise self._err(node, "List elements cannot have type None")
            coerced: list[Expr] = []
            # Allow int + float -> float widening inside numeric list literals.
            if all(e.ty.is_numeric for e in elems) and any(e.ty == Type.FLOAT for e in elems):
                elem_ty = Type.FLOAT
            elif elem_expected == Type.FLOAT and all(e.ty.is_numeric for e in elems):
                elem_ty = Type.FLOAT
            for raw_e, e in zip(node.elts, elems, strict=True):
                coerced.append(self._coerce_assign(e, elem_ty, raw_e))
            return ListLitExpr(elements=tuple(coerced), ty=ListType(elem_ty))

        if isinstance(node, ast.Tuple):
            if not node.elts:
                raise self._err(node, "Empty tuple '()' is not supported")
            exp_elems = (
                expected_ty.elems
                if isinstance(expected_ty, TupleType) and len(expected_ty.elems) == len(node.elts)
                else None
            )
            elems_out: list[Expr] = []
            for idx, raw_e in enumerate(node.elts):
                exp_i = exp_elems[idx] if exp_elems is not None else None
                e = self._lower_expr(raw_e, cur_init, expected_ty=exp_i)
                if e.ty == Type.VOID:
                    raise self._err(raw_e, "Tuple elements cannot have type None")
                if exp_i is not None:
                    e = self._coerce_assign(e, exp_i, raw_e)
                elems_out.append(e)
            return TupleLitExpr(
                elements=tuple(elems_out), ty=TupleType(tuple(e.ty for e in elems_out))
            )

        if isinstance(node, ast.Dict):
            if not node.keys:
                if isinstance(expected_ty, DictType):
                    return DictLitExpr(keys=(), values=(), ty=expected_ty)
                raise self._err(
                    node,
                    "Empty dict literal '{}' requires an explicit type annotation",
                    hint="Annotate the variable, e.g. 'counts: dict[str, int] = {}'",
                )
            exp_k = expected_ty.key if isinstance(expected_ty, DictType) else None
            exp_v = expected_ty.value if isinstance(expected_ty, DictType) else None
            raw_keys: list[ast.expr] = []
            for k in node.keys:
                if k is None:
                    raise self._err(node, "Dict unpacking (**d) is not supported")
                raw_keys.append(k)
            keys = [self._lower_expr(k, cur_init, expected_ty=exp_k) for k in raw_keys]
            vals = [self._lower_expr(v, cur_init, expected_ty=exp_v) for v in node.values]
            key_ty = exp_k or keys[0].ty
            if not key_ty.is_hashable:
                raise self._err(
                    raw_keys[0],
                    f"Dictionary key type '{key_ty}' is not hashable",
                    hint="Use int, bool, str, or tuples of hashable types as dict keys",
                )
            val_ty = exp_v or vals[0].ty
            if all(v.ty.is_numeric for v in vals) and any(v.ty == Type.FLOAT for v in vals):
                val_ty = Type.FLOAT
            coerced_keys = tuple(
                self._coerce_assign(k, key_ty, rk) for rk, k in zip(raw_keys, keys, strict=True)
            )
            coerced_vals = tuple(
                self._coerce_assign(v, val_ty, rv) for rv, v in zip(node.values, vals, strict=True)
            )
            return DictLitExpr(keys=coerced_keys, values=coerced_vals, ty=DictType(key_ty, val_ty))

        if isinstance(node, ast.Set):
            exp_elem = expected_ty.elem if isinstance(expected_ty, SetType) else None
            elems = [self._lower_expr(e, cur_init, expected_ty=exp_elem) for e in node.elts]
            elem_ty = exp_elem or elems[0].ty
            if not elem_ty.is_hashable:
                raise self._err(
                    node,
                    f"Set element type '{elem_ty}' is not hashable",
                    hint="Use int, bool, str, or tuples of hashable types as set elements",
                )
            coerced = tuple(
                self._coerce_assign(e, elem_ty, raw_e)
                for raw_e, e in zip(node.elts, elems, strict=True)
            )
            return SetLitExpr(elements=coerced, ty=SetType(elem_ty))

        if isinstance(node, ast.JoinedStr):
            parts: list[str | FStringPart] = []
            for v in node.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    parts.append(v.value)
                elif isinstance(v, ast.FormattedValue):
                    expr_ir = self._lower_expr(v.value, cur_init)
                    if expr_ir.ty not in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR):
                        raise self._err(
                            v.value,
                            f"f-string formatting of '{expr_ir.ty}' is not supported",
                            hint="Format int, float, bool, or str values",
                        )
                    is_repr = v.conversion == ord("r")
                    if v.conversion not in (-1, ord("r"), ord("s")):
                        raise self._err(v, "Unsupported f-string conversion (only !r and !s)")
                    spec_str = ""
                    if v.format_spec is not None:
                        if (
                            isinstance(v.format_spec, ast.JoinedStr)
                            and len(v.format_spec.values) == 1
                            and isinstance(v.format_spec.values[0], ast.Constant)
                            and isinstance(v.format_spec.values[0].value, str)
                        ):
                            spec_str = v.format_spec.values[0].value
                        else:
                            raise self._err(v.format_spec, "Dynamic f-string specs not supported")
                    rust_fmt = translate_format_spec(spec_str, expr_ir.ty)
                    if rust_fmt is None:
                        raise self._err(
                            v,
                            f"Unsupported f-string format spec '{spec_str}' for '{expr_ir.ty}'",
                        )
                    parts.append(FStringPart(expr=expr_ir, rust_fmt=rust_fmt, is_repr=is_repr))
                else:
                    raise self._err(v, "Unsupported f-string component")
            return FStringExpr(parts=tuple(parts), ty=Type.STR)

        if isinstance(node, (ast.ListComp, ast.SetComp)):
            return self._lower_seq_comp(node, cur_init, expected_ty=expected_ty)

        if isinstance(node, ast.DictComp):
            return self._lower_dict_comp(node, cur_init, expected_ty=expected_ty)

        if isinstance(node, ast.Subscript):
            return self._lower_subscript(node, cur_init)

        if isinstance(node, ast.UnaryOp):
            if (
                isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)
                and type(node.operand.value) is int
                and node.operand.value == 2**63
            ):
                return ConstExpr(-(2**63), Type.INT)
            op_type = type(node.op)
            if op_type not in UNARYOP_MAP:
                raise self._err(node, f"Unsupported unary operator '{op_type.__name__}'")
            op = UNARYOP_MAP[op_type]
            operand = self._lower_expr(node.operand, cur_init)
            if op == UnaryOpKind.NOT:
                cond = self._lower_bool_condition(node.operand, cur_init)
                return UnaryOpExpr(op=op, operand=cond, ty=Type.BOOL)
            if op in (UnaryOpKind.NEG, UnaryOpKind.POS):
                if not operand.ty.is_numeric:
                    raise self._err(
                        node,
                        f"Unary '{op.value}' requires numeric operand, got '{operand.ty}'",
                    )
                return UnaryOpExpr(op=op, operand=operand, ty=operand.ty)
            if op == UnaryOpKind.INVERT:
                if operand.ty != Type.INT:
                    raise self._err(node, f"Bitwise '~' requires 'int', got '{operand.ty}'")
                return UnaryOpExpr(op=op, operand=operand, ty=Type.INT)

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in BINOP_MAP:
                raise self._err(node, f"Unsupported binary operator '{op_type.__name__}'")
            op = BINOP_MAP[op_type]
            left = self._lower_expr(node.left, cur_init)
            right = self._lower_expr(node.right, cur_init)
            result_ty = self._check_binop_types(op, left.ty, right.ty, node)
            return BinOpExpr(op=op, left=left, right=right, ty=result_ty)

        if isinstance(node, ast.BoolOp):
            op = BoolOpKind.AND if isinstance(node.op, ast.And) else BoolOpKind.OR
            values = tuple(self._lower_bool_condition(v, cur_init) for v in node.values)
            return BoolOpExpr(op=op, values=values, ty=Type.BOOL)

        if isinstance(node, ast.Compare):
            # Special-case `x is None` / `x is not None` so narrowed Optional vars work cleanly.
            if (
                len(node.ops) == 1
                and isinstance(node.ops[0], (ast.Is, ast.IsNot))
                and (
                    (
                        isinstance(node.comparators[0], ast.Constant)
                        and node.comparators[0].value is None
                    )
                    or (isinstance(node.left, ast.Constant) and node.left.value is None)
                )
            ):
                cmp_op = CMPOP_MAP[type(node.ops[0])]
                saved = self.narrowed
                self.narrowed = {}
                try:
                    left = self._lower_expr(node.left, cur_init)
                    comp = self._lower_expr(node.comparators[0], cur_init)
                finally:
                    self.narrowed = saved
                self._check_cmp_types(cmp_op, left.ty, comp.ty, node)
                return CompareExpr(left=left, ops=(cmp_op,), comparators=(comp,), ty=Type.BOOL)

            left = self._lower_expr(node.left, cur_init)
            ops: list[CmpOpKind] = []
            comps: list[Expr] = []
            prev_ty = left.ty
            for raw_op, raw_comp in zip(node.ops, node.comparators, strict=True):
                if type(raw_op) not in CMPOP_MAP:
                    raise self._err(
                        node, f"Unsupported comparison operator '{type(raw_op).__name__}'"
                    )
                cmp_op = CMPOP_MAP[type(raw_op)]
                comp = self._lower_expr(raw_comp, cur_init)
                self._check_cmp_types(cmp_op, prev_ty, comp.ty, node)
                ops.append(cmp_op)
                comps.append(comp)
                prev_ty = comp.ty
            return CompareExpr(left=left, ops=tuple(ops), comparators=tuple(comps), ty=Type.BOOL)

        if isinstance(node, ast.IfExp):
            test = self._lower_bool_condition(node.test, cur_init)
            body = self._lower_expr(node.body, cur_init, expected_ty=expected_ty)
            orelse = self._lower_expr(node.orelse, cur_init, expected_ty=expected_ty)
            if body.ty == orelse.ty:
                return IfExpExpr(test=test, body=body, orelse=orelse, ty=body.ty)
            if body.ty.is_numeric and orelse.ty.is_numeric:
                return IfExpExpr(test=test, body=body, orelse=orelse, ty=Type.FLOAT)
            raise self._err(
                node,
                f"Ternary branches must have compatible types, got '{body.ty}' and '{orelse.ty}'",
            )

        if isinstance(node, ast.Call):
            return self._lower_call(node, cur_init, expected_ty=expected_ty)

        raise self._err(
            node,
            f"Unsupported expression '{type(node).__name__}'",
            hint=(
                "Use typed primitives, collections, arithmetic/comparisons, or supported built-ins"
            ),
        )

    def _lower_subscript(self, node: ast.Subscript, cur_init: set[str]) -> IndexExpr | SliceExpr:
        container = self._lower_expr(node.value, cur_init)

        # Slicing: xs[start:stop:step] or s[start:stop:step]
        if isinstance(node.slice, ast.Slice):
            if not isinstance(container.ty, ListType) and container.ty != Type.STR:
                raise self._err(
                    node, f"Slicing is only supported on list and str, got '{container.ty}'"
                )
            start_ir: Expr | None = None
            stop_ir: Expr | None = None
            step_ir: Expr | None = None
            if node.slice.lower is not None:
                start_ir = self._lower_expr(node.slice.lower, cur_init)
                if start_ir.ty != Type.INT:
                    raise self._err(
                        node.slice.lower, f"Slice start must be 'int', got '{start_ir.ty}'"
                    )
            if node.slice.upper is not None:
                stop_ir = self._lower_expr(node.slice.upper, cur_init)
                if stop_ir.ty != Type.INT:
                    raise self._err(
                        node.slice.upper, f"Slice stop must be 'int', got '{stop_ir.ty}'"
                    )
            if node.slice.step is not None:
                step_ir = self._lower_expr(node.slice.step, cur_init)
                if step_ir.ty != Type.INT:
                    raise self._err(
                        node.slice.step, f"Slice step must be 'int', got '{step_ir.ty}'"
                    )
            return SliceExpr(
                value=container, start=start_ir, stop=stop_ir, ty=container.ty, step=step_ir
            )

        # Indexing
        if isinstance(container.ty, ListType):
            idx = self._lower_expr(node.slice, cur_init)
            if idx.ty != Type.INT:
                raise self._err(node.slice, f"List index must be 'int', got '{idx.ty}'")
            return IndexExpr(value=container, index=idx, ty=container.ty.elem)

        if isinstance(container.ty, DictType):
            idx = self._lower_expr(node.slice, cur_init, expected_ty=container.ty.key)
            idx = self._coerce_assign(idx, container.ty.key, node.slice)
            return IndexExpr(value=container, index=idx, ty=container.ty.value)

        if isinstance(container.ty, TupleType):
            raw_idx: int | None = None
            if isinstance(node.slice, ast.Constant) and type(node.slice.value) is int:
                raw_idx = node.slice.value
            elif (
                isinstance(node.slice, ast.UnaryOp)
                and isinstance(node.slice.op, ast.USub)
                and isinstance(node.slice.operand, ast.Constant)
                and type(node.slice.operand.value) is int
            ):
                raw_idx = -node.slice.operand.value
            n_elems = len(container.ty.elems)
            if raw_idx is None:
                raise self._err(
                    node.slice,
                    f"Tuple index must be a constant integer in -{n_elems}..{n_elems - 1}",
                )
            idx_val = raw_idx + n_elems if raw_idx < 0 else raw_idx
            if not (0 <= idx_val < n_elems):
                raise self._err(
                    node.slice,
                    f"Tuple index {raw_idx} out of range for tuple of length {n_elems}",
                )
            return IndexExpr(
                value=container,
                index=ConstExpr(idx_val, Type.INT),
                ty=container.ty.elems[idx_val],
            )

        if container.ty == Type.STR:
            idx = self._lower_expr(node.slice, cur_init)
            if idx.ty != Type.INT:
                raise self._err(node.slice, f"String index must be 'int', got '{idx.ty}'")
            return IndexExpr(value=container, index=idx, ty=Type.STR)

        if isinstance(container.ty, ArrayType):
            self.uses_numpy = True
            idx_ir = self._lower_array_index(node.slice, container.ty, cur_init)
            return IndexExpr(value=container, index=idx_ir, ty=container.ty.elem_py_type)

        raise self._err(node, f"Type '{container.ty}' is not subscriptable")

    def _lower_comp_iterable(
        self, iter_node: ast.expr, cur_init: set[str]
    ) -> tuple[Expr, PyrsType]:
        # Support range(...) in comprehensions by lowering to a synthetic CallExpr("__range", ...)
        if (
            isinstance(iter_node, ast.Call)
            and isinstance(iter_node.func, ast.Name)
            and iter_node.func.id == "range"
            and not iter_node.keywords
        ):
            if not (1 <= len(iter_node.args) <= 3):
                raise self._err(iter_node, "range() expects 1 to 3 arguments")
            r_args = tuple(self._lower_expr(a, cur_init) for a in iter_node.args)
            for idx, a in enumerate(r_args):
                if a.ty != Type.INT:
                    raise self._err(iter_node.args[idx], "range() arguments must be 'int'")
            return CallExpr("__range", r_args, ListType(Type.INT), is_builtin=True), Type.INT
        it = self._lower_expr(iter_node, cur_init)
        if isinstance(it.ty, (ListType, SetType)):
            return it, it.ty.elem
        if isinstance(it.ty, DictType):
            return it, it.ty.key
        raise self._err(iter_node, f"Cannot iterate over '{it.ty}' in comprehension")

    def _lower_seq_comp(
        self,
        node: ast.ListComp | ast.SetComp,
        cur_init: set[str],
        *,
        expected_ty: PyrsType | None = None,
    ) -> ListCompExpr | SetCompExpr:
        if len(node.generators) != 1:
            raise self._err(node, "Only single-generator comprehensions are supported")
        gen = node.generators[0]
        if gen.is_async or len(gen.ifs) > 1:
            raise self._err(node, "Comprehensions support at most one 'if' filter")
        if not isinstance(gen.target, ast.Name):
            raise self._err(gen.target, "Comprehension target must be a simple variable name")
        target = gen.target.id
        self._validate_ident(target, gen.target)
        it_expr, elem_ty = self._lower_comp_iterable(gen.iter, cur_init)

        prev_ty = self.var_types.get(target)
        self.var_types[target] = elem_ty
        comp_init = cur_init | {target}
        try:
            cond_ir = self._lower_bool_condition(gen.ifs[0], comp_init) if gen.ifs else None
            elt_expected = (
                expected_ty.elem if isinstance(expected_ty, (ListType, SetType)) else None
            )
            elt_ir = self._lower_expr(node.elt, comp_init, expected_ty=elt_expected)
            if elt_expected is not None:
                elt_ir = self._coerce_assign(elt_ir, elt_expected, node.elt)
        finally:
            if prev_ty is None:
                self.var_types.pop(target, None)
            else:
                self.var_types[target] = prev_ty

        if isinstance(node, ast.SetComp):
            if not elt_ir.ty.is_hashable:
                raise self._err(node.elt, f"Set element type '{elt_ir.ty}' is not hashable")
            return SetCompExpr(
                target=target,
                target_ty=elem_ty,
                iterable=it_expr,
                elt=elt_ir,
                cond=cond_ir,
                ty=SetType(elt_ir.ty),
            )
        return ListCompExpr(
            target=target,
            target_ty=elem_ty,
            iterable=it_expr,
            elt=elt_ir,
            cond=cond_ir,
            ty=ListType(elt_ir.ty),
        )

    def _lower_dict_comp(
        self,
        node: ast.DictComp,
        cur_init: set[str],
        *,
        expected_ty: PyrsType | None = None,
    ) -> DictCompExpr:
        if len(node.generators) != 1:
            raise self._err(node, "Only single-generator dict comprehensions are supported")
        gen = node.generators[0]
        if gen.is_async or len(gen.ifs) > 1:
            raise self._err(node, "Dict comprehensions support at most one 'if' filter")

        # Support `for k, v in d.items()` or `for x in xs`
        val_target: str | None = None
        val_target_ty: PyrsType | None = None
        if (
            isinstance(gen.iter, ast.Call)
            and isinstance(gen.iter.func, ast.Attribute)
            and gen.iter.func.attr == "items"
            and not gen.iter.args
        ):
            it_expr = self._lower_expr(gen.iter.func.value, cur_init)
            if not isinstance(it_expr.ty, DictType):
                raise self._err(gen.iter, "'.items()' requires a dict")
            if (
                not isinstance(gen.target, (ast.Tuple, ast.List))
                or len(gen.target.elts) != 2
                or not all(isinstance(e, ast.Name) for e in gen.target.elts)
            ):
                raise self._err(gen.target, "Expected 'k, v' target for dict.items()")
            k_node, v_node = gen.target.elts
            assert isinstance(k_node, ast.Name) and isinstance(v_node, ast.Name)
            key_target, val_target = k_node.id, v_node.id
            key_target_ty, val_target_ty = it_expr.ty.key, it_expr.ty.value
            self._validate_ident(key_target, k_node)
            self._validate_ident(val_target, v_node)
        else:
            if not isinstance(gen.target, ast.Name):
                raise self._err(gen.target, "Dict comprehension target must be a variable name")
            key_target = gen.target.id
            self._validate_ident(key_target, gen.target)
            it_expr, key_target_ty = self._lower_comp_iterable(gen.iter, cur_init)

        prev_k = self.var_types.get(key_target)
        prev_v = self.var_types.get(val_target) if val_target is not None else None
        self.var_types[key_target] = key_target_ty
        comp_init = cur_init | {key_target}
        if val_target is not None and val_target_ty is not None:
            self.var_types[val_target] = val_target_ty
            comp_init.add(val_target)
        try:
            cond_ir = self._lower_bool_condition(gen.ifs[0], comp_init) if gen.ifs else None
            exp_k = expected_ty.key if isinstance(expected_ty, DictType) else None
            exp_v = expected_ty.value if isinstance(expected_ty, DictType) else None
            k_ir = self._lower_expr(node.key, comp_init, expected_ty=exp_k)
            v_ir = self._lower_expr(node.value, comp_init, expected_ty=exp_v)
            if exp_k is not None:
                k_ir = self._coerce_assign(k_ir, exp_k, node.key)
            if exp_v is not None:
                v_ir = self._coerce_assign(v_ir, exp_v, node.value)
        finally:
            if prev_k is None:
                self.var_types.pop(key_target, None)
            else:
                self.var_types[key_target] = prev_k
            if val_target is not None:
                if prev_v is None:
                    self.var_types.pop(val_target, None)
                else:
                    self.var_types[val_target] = prev_v

        if not k_ir.ty.is_hashable:
            raise self._err(node.key, f"Dictionary key type '{k_ir.ty}' is not hashable")
        return DictCompExpr(
            key_target=key_target,
            val_target=val_target,
            key_target_ty=key_target_ty,
            val_target_ty=val_target_ty,
            iterable=it_expr,
            key_expr=k_ir,
            val_expr=v_ir,
            cond=cond_ir,
            ty=DictType(k_ir.ty, v_ir.ty),
        )

    def _coerce_assign(self, val: Expr, target_ty: PyrsType, node: ast.AST) -> Expr:
        if val.ty == target_ty:
            return val
        if target_ty == Type.FLOAT and val.ty == Type.INT:
            return CallExpr("float", (val,), Type.FLOAT, is_builtin=True)
        if isinstance(target_ty, UnionType):
            if val.ty in target_ty.variants:
                return UnionWrapExpr(
                    value=val, variant_name=target_ty.variant_name(val.ty), ty=target_ty
                )
        if isinstance(target_ty, OptionalType):
            if val.ty == Type.VOID:
                return NoneExpr(ty=target_ty)
            if val.ty == target_ty.inner:
                return SomeExpr(value=val, ty=target_ty)
            if isinstance(target_ty.inner, UnionType) and val.ty in target_ty.inner.variants:
                wrapped = UnionWrapExpr(
                    value=val,
                    variant_name=target_ty.inner.variant_name(val.ty),
                    ty=target_ty.inner,
                )
                return SomeExpr(value=wrapped, ty=target_ty)
            if target_ty.inner == Type.FLOAT and val.ty == Type.INT:
                return SomeExpr(
                    value=CallExpr("float", (val,), Type.FLOAT, is_builtin=True), ty=target_ty
                )
        raise self._err(
            node,
            f"Type mismatch: expected '{target_ty}', got '{val.ty}'",
            hint="Variables keep one static type across a function in py-rs",
        )

    def _check_binop_types(
        self, op: BinOpKind, left: PyrsType, right: PyrsType, node: ast.AST
    ) -> PyrsType:
        if op == BinOpKind.ADD and left == Type.STR and right == Type.STR:
            return Type.STR
        if op == BinOpKind.MULT and (
            (left == Type.STR and right == Type.INT) or (left == Type.INT and right == Type.STR)
        ):
            return Type.STR
        if op == BinOpKind.ADD and isinstance(left, ListType) and left == right:
            return left
        if op == BinOpKind.MULT and (
            (isinstance(left, ListType) and right == Type.INT)
            or (left == Type.INT and isinstance(right, ListType))
        ):
            return left if isinstance(left, ListType) else right
        if op == BinOpKind.BIT_OR and isinstance(left, DictType) and left == right:
            return left
        if (
            isinstance(left, SetType)
            and left == right
            and op in (BinOpKind.BIT_OR, BinOpKind.BIT_AND, BinOpKind.SUB, BinOpKind.BIT_XOR)
        ):
            return left
        if op in (
            BinOpKind.BIT_AND,
            BinOpKind.BIT_OR,
            BinOpKind.BIT_XOR,
            BinOpKind.LSHIFT,
            BinOpKind.RSHIFT,
        ):
            if left == Type.INT and right == Type.INT:
                return Type.INT
            raise self._err(
                node,
                f"Bitwise operator '{op.value}' requires 'int' operands, "
                f"got '{left}' and '{right}'",
            )
        if not (left.is_numeric and right.is_numeric):
            raise self._err(
                node,
                f"Operator '{op.value}' is not supported for '{left}' and '{right}'",
            )
        if op == BinOpKind.DIV:
            return Type.FLOAT
        if left == Type.FLOAT or right == Type.FLOAT:
            return Type.FLOAT
        return Type.INT

    def _check_cmp_types(
        self, op: CmpOpKind, left: PyrsType, right: PyrsType, node: ast.AST
    ) -> None:
        if op in (CmpOpKind.IS, CmpOpKind.IS_NOT):
            if (isinstance(left, OptionalType) and right == Type.VOID) or (
                left == Type.VOID and isinstance(right, OptionalType)
            ):
                return
            if left == Type.VOID and right == Type.VOID:
                return
            raise self._err(
                node,
                f"'{op.value}' is only supported for Optional/None checks, "
                f"got '{left}' and '{right}'",
            )
        if op in (CmpOpKind.IN, CmpOpKind.NOT_IN):
            if right == Type.STR and left == Type.STR:
                return
            if isinstance(right, ListType) and (
                left == right.elem or (left.is_numeric and right.elem.is_numeric)
            ):
                return
            if isinstance(right, SetType) and left == right.elem:
                return
            if isinstance(right, DictType) and left == right.key:
                return
            raise self._err(
                node,
                f"Operator '{op.value}' is not supported for '{left}' and '{right}'",
            )
        if left.is_numeric and right.is_numeric:
            return
        if left == right and left in (Type.BOOL, Type.STR):
            if left == Type.BOOL and op not in (CmpOpKind.EQ, CmpOpKind.NOT_EQ):
                raise self._err(node, f"Ordered comparison '{op.value}' on bool is not allowed")
            return
        if left == right and isinstance(left, ClassType):
            if op in (CmpOpKind.EQ, CmpOpKind.NOT_EQ):
                return
            cls_meta = self.module_classes.get(left.name)
            if cls_meta is not None and (cls_meta.order or "__lt__" in cls_meta.methods):
                return
            raise self._err(
                node,
                f"Ordered comparison '{op.value}' on '{left}' requires @dataclass(order=True)",
            )
        if left == right and isinstance(
            left, (ListType, TupleType, DictType, SetType, OptionalType, UnionType)
        ):
            if op in (CmpOpKind.EQ, CmpOpKind.NOT_EQ):
                return
            raise self._err(node, f"Ordered comparison '{op.value}' on '{left}' is not supported")
        raise self._err(
            node,
            f"Cannot compare '{left}' and '{right}' with '{op.value}'",
        )
