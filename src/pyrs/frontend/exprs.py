"""Expression and coercion lowering mixin for _FunctionLowerer."""

from __future__ import annotations

import ast
import math
from dataclasses import replace

from pyrs.frontend.bytes import is_bytes
from pyrs.frontend.fstring import format_spec_error
from pyrs.frontend.generators import UsesGenerator
from pyrs.frontend.methods import same_elements
from pyrs.frontend.narrowing import place_key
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
    DequeType,
    DictCompExpr,
    DictLitExpr,
    DictType,
    Expr,
    FieldAccessExpr,
    FStringExpr,
    FStringPart,
    IfExpExpr,
    IndexExpr,
    IsInstanceExpr,
    ListCompExpr,
    ListLitExpr,
    ListType,
    MathConstExpr,
    MethodCallExpr,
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
    VarTupleType,
    element_types,
    has_unknown,
    is_mutable,
    is_orderable,
    place_root,
    walk,
)


def _list_or_none(ty: PyrsType | None) -> PyrsType | None:
    """Operand type hint, useful only for empty container literals such as `xs + []`."""
    return ty if isinstance(ty, (ListType, DictType, SetType)) and not has_unknown(ty) else None


_TRUE = ConstExpr(True, Type.BOOL)


def _is_simple_place(expr: Expr) -> bool:
    """A variable, or a part of one, that can be read again without running anything."""
    return place_root(expr) is not None and not any(
        isinstance(n, (CallExpr, MethodCallExpr)) for n in walk(expr)
    )


def _with_none(types: list[PyrsType]) -> PyrsType | None:
    """`T | None` for the types of values of which some are `None` and the others `T`."""
    others = [t for t in types if t != Type.VOID]
    if len(others) == len(types) or not others:
        return None
    found = others[0]
    if all(t.is_numeric for t in others) and Type.FLOAT in others:
        found = Type.FLOAT
    return found if isinstance(found, OptionalType) else OptionalType(found)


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
        if isinstance(node, ast.BoolOp):
            return self._lower_bool_op(node, cur_init)
        expr = self._lower_expr(node, cur_init)
        if expr.ty == Type.BOOL:
            return expr
        if isinstance(expr.ty, ArrayType):
            raise self._truth_of_array(node)
        if expr.ty == Type.INT:
            return CompareExpr(expr, (CmpOpKind.NOT_EQ,), (ConstExpr(0, Type.INT),), Type.BOOL)
        if expr.ty == Type.FLOAT:
            return CompareExpr(expr, (CmpOpKind.NOT_EQ,), (ConstExpr(0.0, Type.FLOAT),), Type.BOOL)
        if isinstance(expr.ty, OptionalType) and isinstance(
            expr.ty.inner, (ClassType, UnionType, ArrayType)
        ):
            if isinstance(expr.ty.inner, ClassType) and not self._defines_len(expr.ty.inner):
                return CallExpr("bool", (expr,), Type.BOOL, is_builtin=True)
            raise self._err(
                node, f"Truth value of '{expr.ty}' is not supported", hint="Compare with 'is None'"
            )
        if self._special_method(expr.ty, "__bool__") is not None:
            return self._call_special(expr, "__bool__", (), node)
        if self._special_method(expr.ty, "__len__") is not None:
            size = self._call_special(expr, "__len__", (), node)
            return CompareExpr(size, (CmpOpKind.NOT_EQ,), (ConstExpr(0, Type.INT),), Type.BOOL)
        if isinstance(expr.ty, ClassType):
            raise self._err(node, f"Instances of '{expr.ty}' are always true")
        if expr.ty == Type.STR or isinstance(expr.ty, (ListType, DictType, SetType, OptionalType)):
            return CallExpr("bool", (expr,), Type.BOOL, is_builtin=True)
        if isinstance(expr.ty, TupleType):
            return CallExpr("bool", (expr,), Type.BOOL, is_builtin=True)
        raise self._err(node, f"Cannot use '{expr.ty}' as a boolean condition")

    def _defines_len(self, ty: ClassType) -> bool:
        meta = self.module_classes.get(ty.name)
        return meta is not None and not meta.methods.keys().isdisjoint({"__len__", "__bool__"})

    def _lower_bool_op(self, node: ast.BoolOp, cur_init: set[str]) -> Expr:
        """Boolean `and`/`or`; later operands see the None-checks made by earlier ones."""
        saved = dict(self.narrowed)
        is_and = isinstance(node.op, ast.And)
        values: list[Expr] = []
        for v in node.values:
            values.append(self._lower_bool_condition(v, cur_init))
            if values[-1] == ConstExpr(not is_and, Type.BOOL):
                break  # what follows never runs, and may not even make sense
            when_true, when_false = self._facts(v)
            self._learn(when_true if is_and else when_false)
        self.narrowed = saved
        if any(isinstance(v, ConstExpr) for v in values):
            decides = ConstExpr(not is_and, Type.BOOL)  # `False and …`, `True or …`
            if values[0] == decides:
                return decides
            values = [v for v in values if v != ConstExpr(is_and, Type.BOOL)] or [
                ConstExpr(is_and, Type.BOOL)
            ]
            if len(values) == 1:
                return values[0]
        op = BoolOpKind.AND if is_and else BoolOpKind.OR
        return BoolOpExpr(op=op, values=tuple(values), ty=Type.BOOL)

    def _lower_value_bool_op(
        self, node: ast.BoolOp, cur_init: set[str], expected_ty: PyrsType | None
    ) -> Expr:
        """`a or b` / `a and b` used for their value, as in `name or "default"`."""
        is_and = isinstance(node.op, ast.And)
        saved = dict(self.narrowed)
        values: list[Expr] = []
        for v in node.values:
            inner_expected = expected_ty if expected_ty != Type.VOID else None
            if (
                inner_expected is not None
                and values
                and isinstance(values[0].ty, OptionalType)
                and not isinstance(inner_expected, OptionalType)
            ):
                inner_expected = values[0].ty.inner
            values.append(self._lower_expr(v, cur_init, expected_ty=inner_expected))
            when_true, when_false = self._facts(v)
            self._learn(when_true if is_and else when_false)
        self.narrowed = saved
        if all(v.ty == Type.BOOL for v in values):
            op = BoolOpKind.AND if is_and else BoolOpKind.OR
            return BoolOpExpr(op=op, values=tuple(values), ty=Type.BOOL)
        out = values[-1]
        for left in reversed(values[:-1]):
            ty = out.ty
            unwraps = not is_and and isinstance(left.ty, OptionalType) and left.ty.inner == ty
            if is_mutable(ty) and (left.ty == ty or unwraps) and _is_simple_place(left):
                # Which of the objects it is matters, as in `a if a else b`.
                assert not is_and or left.ty == ty
                test = self._truth_of(left, node)
                value = UnwrapOptExpr(value=left, ty=ty) if unwraps else left
                yes, no = (out, left) if is_and else (value, out)
                out = IfExpExpr(test=test, body=yes, orelse=no, ty=ty)
                continue
            if (left.ty != ty and not unwraps) or is_mutable(ty) or ty == Type.VOID:
                raise self._err(
                    node,
                    f"'{'and' if is_and else 'or'}' must combine values of one type, "
                    f"got '{left.ty}' and '{ty}'",
                    hint="Use a conditional expression: a if a else b",
                )
            out = CallExpr("__and" if is_and else "__or", (left, out), ty, is_builtin=True)
        return out

    def _truth_of(self, value: Expr, node: ast.expr) -> Expr:
        ty = value.ty.inner if isinstance(value.ty, OptionalType) else value.ty
        always_true = isinstance(ty, ClassType) and ty == value.ty
        if always_true or (isinstance(ty, ClassType) and self._defines_len(ty)):
            raise self._err(node, f"Truth value of '{value.ty}' is not supported here")
        return CallExpr("bool", (value,), Type.BOOL, is_builtin=True)

    def _lower_sequence(self, node: ast.expr, cur_init: set[str]) -> Expr:
        """Lower `node`, viewing a tuple of same-typed values as a list."""
        if isinstance(node, ast.Tuple) and node.elts:
            node = ast.copy_location(ast.List(elts=node.elts, ctx=ast.Load()), node)
        it = self._lower_expr(node, cur_init)
        function = self._generator_method(it.ty, "__iter__")
        if function is not None:
            raise UsesGenerator(node, function)
        return self._tuple_as_list(it)

    def _generator_method(self, ty: PyrsType, name: str) -> str | None:
        meta = self.module_classes.get(ty.name) if isinstance(ty, ClassType) else None
        return meta.generators.get(name) if meta is not None else None

    def _tuple_as_list(self, it: Expr) -> Expr:
        if (
            isinstance(it.ty, TupleType)
            and len(set(it.ty.elems)) == 1
            and (place_root(it) is not None or isinstance(it, ConstRefExpr))
            and not any(isinstance(n, (CallExpr, MethodCallExpr)) for n in walk(it))
        ):
            elem = it.ty.elems[0]
            items = tuple(
                IndexExpr(it, ConstExpr(i, Type.INT), elem) for i in range(len(it.ty.elems))
            )
            return ListLitExpr(elements=items, ty=ListType(elem))
        return it

    def _lower_iterable(self, node: ast.expr, cur_init: set[str]) -> Expr:
        """Lower any supported iterable to a list-typed expression."""
        it = self._as_list(self._lower_sequence(node, cur_init))
        if isinstance(it.ty, ListType):
            return it
        if it.ty == Type.STR:
            return CallExpr("list", (it,), ListType(Type.STR), is_builtin=True)
        if isinstance(it.ty, SetType):
            return CallExpr("list", (it,), ListType(it.ty.elem), is_builtin=True)
        if isinstance(it.ty, DictType):
            return CallExpr("list", (it,), ListType(it.ty.key), is_builtin=True)
        raise self._err(node, f"Cannot iterate over '{it.ty}'")

    def _spread_tuple(self, node: ast.Starred, cur_init: set[str]) -> list[Expr]:
        """The elements of `*t` inside a tuple; `t` must be a variable holding a tuple."""
        source = self._lower_expr(node.value, cur_init)
        if not isinstance(source.ty, TupleType) or place_root(source) is None:
            raise self._err(node, "Only a tuple variable can be unpacked inside a tuple")
        return [
            IndexExpr(source, ConstExpr(i, Type.INT), ty) for i, ty in enumerate(source.ty.elems)
        ]

    def _as_list(self, expr: Expr) -> Expr:
        """A deque or an array is read by most operations as a list of its elements."""
        if isinstance(expr.ty, ArrayType) and expr.ty.ndim == 1:
            return self._to_list(expr)
        if isinstance(expr.ty, DequeType):
            return CallExpr("__deque_list", (expr,), ListType(expr.ty.elem), is_builtin=True)
        return expr

    def _as_int(self, expr: Expr) -> Expr:
        """bool operands take part in arithmetic as 0 and 1."""
        if expr.ty == Type.BOOL:
            return CallExpr("int", (expr,), Type.INT, is_builtin=True)
        return expr

    def _as_narrowed(self, place: Expr, key: str | None) -> Expr:
        """Read a variable or field as the type it is known to have at this point."""
        found = None if key is None else self.narrowed.get(key)
        if found is None:
            return place
        if isinstance(place.ty, OptionalType) and not isinstance(found, OptionalType):
            place = UnwrapOptExpr(value=place, ty=place.ty.inner)
        if isinstance(place.ty, UnionType) and found in place.ty.variants:
            return UnionUnwrapExpr(value=place, variant_name=place.ty.variant_name(found), ty=found)
        return place

    def _lower_expr(
        self,
        node: ast.expr,
        cur_init: set[str],
        *,
        expected_ty: PyrsType | None = None,
    ) -> Expr:
        if isinstance(expected_ty, OptionalType) and not isinstance(
            node, (ast.IfExp, ast.BoolOp, ast.Constant)
        ):
            expected_ty = expected_ty.inner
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
            if isinstance(val, bytes):
                return self._bytes_constant(val)
            if val is None:
                return ConstExpr(None, Type.VOID)
            raise self._err(node, f"Unsupported constant literal type '{type(val).__name__}'")

        if isinstance(node, ast.Name):
            name = node.id
            if name in cur_init and name in self.var_types:
                base_ty = self.var_types[name]
                return self._as_narrowed(VarExpr(name=name, ty=base_ty, lineno=node.lineno), name)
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
            const = self._library_constant(node)
            if const is not None:
                return const
            if name in {*self.nested, *self.module_sigs, *self.generics, *self.func_values}:
                raise self._err(
                    node,
                    f"Function '{name}' can only be called, not used as a value",
                    hint="Call it directly, or pass it to a function with a Callable parameter",
                )
            raise self._err(node, f"Undefined variable '{name}'")

        if isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in self.numpy_aliases
                and node.value.id not in self.var_types
                and node.attr in ("pi", "e", "inf", "nan")
            ):
                return ConstExpr(getattr(math, node.attr), Type.FLOAT)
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
            const = self._library_constant(node)
            if const is not None:
                return const
            if node.attr == "__name__":
                named = self._class_name(node.value, cur_init)
                if named is not None:
                    return named
            recv = self._lower_expr(node.value, cur_init)
            if isinstance(recv.ty, OptionalType):
                recv = UnwrapOptExpr(value=recv, ty=recv.ty.inner, attr=node.attr)
            chosen = self._dispatch_attribute(recv, node.attr, node)
            if chosen is not None:
                return chosen
            if isinstance(recv.ty, ArrayType):
                self.uses_numpy = True
                on_array = self._array_attribute(recv, node.attr, node)
                if on_array is not None:
                    return on_array
                if node.attr == "shape":
                    shape_ty = TupleType(tuple(Type.INT for _ in range(recv.ty.ndim)))
                    return ArrayAttrExpr(array=recv, attr="shape", ty=shape_ty)
                if node.attr == "size":
                    return ArrayAttrExpr(array=recv, attr="size", ty=Type.INT)
                raise self._err(
                    node,
                    f"Unsupported NumPy array attribute '.{node.attr}'",
                    hint="Supported array attributes: .shape, .size, .ndim, .T",
                )
            if isinstance(recv.ty, ClassType) and recv.ty.name in self.module_classes:
                cls_meta = self.module_classes[recv.ty.name]
                if node.attr.startswith("__match_arg_"):
                    at = int(node.attr.removeprefix("__match_arg_"))
                    if not cls_meta.shows_fields or at >= len(cls_meta.fields):
                        raise self._err(node, f"'{cls_meta.name}' takes no such positional pattern")
                    node = ast.copy_location(
                        ast.Attribute(node.value, cls_meta.fields[at].name, node.ctx), node
                    )
                fld = cls_meta.field_by_name(node.attr)
                if fld is not None:
                    field = FieldAccessExpr(
                        receiver=recv,
                        field_name=fld.name,
                        ty=fld.ty,
                        is_boxed=fld.is_boxed,
                        is_property=False,
                    )
                    return self._as_narrowed(field, place_key(node))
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
                if self.infer_empty:
                    return ListLitExpr(elements=(), ty=ListType(Type.UNKNOWN))
                raise self._err(
                    node,
                    "Empty list literal '[]' requires an explicit type annotation",
                    hint="Annotate the variable, e.g. 'items: list[int] = []'",
                )
            elem_expected = expected_ty.elem if isinstance(expected_ty, ListType) else None
            elems = [self._lower_expr(e, cur_init, expected_ty=elem_expected) for e in node.elts]
            elem_ty = elems[0].ty
            if all(e.ty == Type.VOID for e in elems):
                raise self._err(node, "List elements cannot have type None")
            coerced: list[Expr] = []
            # Allow int + float -> float widening inside numeric list literals.
            if all(e.ty.is_numeric for e in elems) and any(e.ty == Type.FLOAT for e in elems):
                elem_ty = Type.FLOAT
            elif elem_expected == Type.FLOAT and all(e.ty.is_numeric for e in elems):
                elem_ty = Type.FLOAT
            if isinstance(elem_expected, UnionType):
                elem_ty = elem_expected
            elif (either := _with_none([e.ty for e in elems])) is not None:
                elem_ty = either
            elif any(e.ty != elem_ty for e in elems):
                elem_ty = self._shared_union([e.ty for e in elems]) or elem_ty
            for raw_e, e in zip(node.elts, elems, strict=True):
                coerced.append(self._coerce_assign(e, elem_ty, raw_e))
            return ListLitExpr(elements=tuple(coerced), ty=ListType(elem_ty))

        if isinstance(node, ast.Tuple):
            if isinstance(expected_ty, VarTupleType) and not any(
                isinstance(e, ast.Starred) for e in node.elts
            ):
                same = [
                    self._coerce_assign(
                        self._lower_expr(e, cur_init, expected_ty=expected_ty.elem),
                        expected_ty.elem,
                        e,
                    )
                    for e in node.elts
                ]
                return ListLitExpr(elements=tuple(same), ty=expected_ty)
            if not node.elts:
                raise self._err(
                    node,
                    "Empty tuple '()' requires an explicit type annotation",
                    hint="Annotate the variable, e.g. 'items: tuple[int, ...] = ()'",
                )
            exp_elems = (
                expected_ty.elems
                if isinstance(expected_ty, TupleType) and len(expected_ty.elems) == len(node.elts)
                else None
            )
            elems_out: list[Expr] = []
            for idx, raw_e in enumerate(node.elts):
                if isinstance(raw_e, ast.Starred):
                    elems_out.extend(self._spread_tuple(raw_e, cur_init))
                    continue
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
                if self.infer_empty:
                    return DictLitExpr(keys=(), values=(), ty=DictType(Type.UNKNOWN, Type.UNKNOWN))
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
            elif exp_v is None:
                val_ty = _with_none([v.ty for v in vals]) or val_ty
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
                    if v.conversion not in (-1, ord("r"), ord("s")):
                        raise self._err(v, "Unsupported f-string conversion (only !r and !s)")
                    parts.append(self._lower_format(expr_ir, v, cur_init))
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
            on_array = self._array_unary(op, operand, node)
            if on_array is not None:
                return on_array
            if op == UnaryOpKind.NOT:
                cond = self._lower_bool_condition(node.operand, cur_init)
                return UnaryOpExpr(op=op, operand=cond, ty=Type.BOOL)
            if isinstance(operand.ty, ClassType):
                name = {UnaryOpKind.NEG: "neg", UnaryOpKind.POS: "pos"}.get(op, "invert")
                return self._call_special(operand, f"__{name}__", (), node)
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
            if op_type is ast.MatMult:
                return self._matmul(node, cur_init)
            if op_type not in BINOP_MAP:
                raise self._err(node, f"Unsupported binary operator '{op_type.__name__}'")
            op = BINOP_MAP[op_type]
            left = self._lower_expr(node.left, cur_init, expected_ty=_list_or_none(expected_ty))
            right = self._lower_expr(node.right, cur_init, expected_ty=_list_or_none(left.ty))
            on_array = self._array_binop(op, left, right, node)
            if on_array is not None:
                return on_array
            bitwise = op in (BinOpKind.BIT_AND, BinOpKind.BIT_OR, BinOpKind.BIT_XOR)
            if bitwise and left.ty == right.ty == Type.BOOL:
                return BinOpExpr(op=op, left=left, right=right, ty=Type.BOOL)
            special = self._class_binop(op, left, right, node)
            if special is not None:
                return special
            left, right = self._as_int(left), self._as_int(right)
            if isinstance(left.ty, VarTupleType) and isinstance(right.ty, TupleType):
                right = self._coerce_assign(right, left.ty, node)
            elif isinstance(right.ty, VarTupleType) and isinstance(left.ty, TupleType):
                left = self._coerce_assign(left, right.ty, node)
            if op == BinOpKind.MULT and any(
                isinstance(e.ty, ListType) and is_mutable(e.ty.elem) for e in (left, right)
            ):
                raise self._err(
                    node,
                    "Repeating a list of mutable values makes every copy the same object",
                    hint="Use a comprehension, e.g. [[0] * m for _ in range(n)]",
                )
            result_ty = self._check_binop_types(op, left.ty, right.ty, node)
            return BinOpExpr(op=op, left=left, right=right, ty=result_ty)

        if isinstance(node, ast.BoolOp):
            return self._lower_value_bool_op(node, cur_init, expected_ty)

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
                if cmp_op in (CmpOpKind.IN, CmpOpKind.NOT_IN) and isinstance(raw_comp, ast.Tuple):
                    # Membership in a literal tuple is membership in the same list.
                    as_list = ast.List(elts=raw_comp.elts, ctx=ast.Load())
                    raw_comp = ast.copy_location(as_list, raw_comp)
                comp = self._lower_expr(raw_comp, cur_init)
                if cmp_op in (CmpOpKind.IN, CmpOpKind.NOT_IN):
                    comp = self._tuple_as_list(comp)
                if cmp_op in (CmpOpKind.IN, CmpOpKind.NOT_IN) and has_unknown(comp.ty):
                    # `x in seen` tells what an unannotated empty `seen` will hold.
                    if isinstance(comp.ty, DictType):
                        self._refine(raw_comp, DictType(prev_ty, Type.UNKNOWN))
                    elif isinstance(comp.ty, SetType):
                        self._refine(raw_comp, SetType(prev_ty))
                    elif isinstance(comp.ty, ListType):
                        self._refine(raw_comp, ListType(prev_ty))
                if len(node.ops) == 1:
                    on_array = self._array_compare(cmp_op, left, comp, node)
                    if on_array is not None:
                        return on_array
                    if cmp_op in (CmpOpKind.IN, CmpOpKind.NOT_IN) and is_bytes(comp.ty):
                        found = self._in_bytes(left, comp, node)
                        if cmp_op == CmpOpKind.IN:
                            return found
                        return UnaryOpExpr(UnaryOpKind.NOT, found, Type.BOOL)
                    on_sets = self._set_compare(cmp_op, left, comp)
                    if on_sets is not None:
                        return on_sets
                    special = self._class_compare(cmp_op, left, comp, node)
                    if special is not None:
                        return special
                    if cmp_op in (CmpOpKind.EQ, CmpOpKind.NOT_EQ) and prev_ty != comp.ty:
                        mixed = self._mixed_equality(cmp_op, left, comp, node)
                        if mixed is not None:
                            return mixed
                if Type.BOOL in (prev_ty, comp.ty) and prev_ty != comp.ty:
                    if prev_ty == Type.BOOL and comp.ty.is_numeric and not ops:
                        left, prev_ty = self._as_int(left), Type.INT
                    elif prev_ty.is_numeric:
                        comp = self._as_int(comp)
                if prev_ty == comp.ty == Type.BOOL:
                    # There is one True and one False.
                    same = {CmpOpKind.IS: CmpOpKind.EQ, CmpOpKind.IS_NOT: CmpOpKind.NOT_EQ}
                    cmp_op = same.get(cmp_op, cmp_op)
                self._check_cmp_types(cmp_op, prev_ty, comp.ty, node)
                ops.append(cmp_op)
                comps.append(comp)
                prev_ty = comp.ty
            return CompareExpr(left=left, ops=tuple(ops), comparators=tuple(comps), ty=Type.BOOL)

        if isinstance(node, ast.IfExp):
            test = self._lower_bool_condition(node.test, cur_init)
            when_true, when_false = self._facts(node.test)
            saved = dict(self.narrowed)
            self._learn(when_true)
            body = self._lower_expr(node.body, cur_init, expected_ty=expected_ty)
            self.narrowed = dict(saved)
            self._learn(when_false)
            orelse = self._lower_expr(node.orelse, cur_init, expected_ty=expected_ty)
            self.narrowed = saved
            if expected_ty is not None and body.ty != orelse.ty and expected_ty != Type.VOID:
                body = self._coerce_assign(body, expected_ty, node.body)
                orelse = self._coerce_assign(orelse, expected_ty, node.orelse)
            shared = None if body.ty == orelse.ty else self._shared_union([body.ty, orelse.ty])
            if shared is not None:
                body = self._coerce_assign(body, shared, node.body)
                orelse = self._coerce_assign(orelse, shared, node.orelse)
            if body.ty == orelse.ty:
                return IfExpExpr(test=test, body=body, orelse=orelse, ty=body.ty)
            sides = (body.ty, orelse.ty)
            if Type.VOID in sides and expected_ty is None:
                other = sides[1] if sides[0] == Type.VOID else sides[0]
                either = other if isinstance(other, OptionalType) else OptionalType(other)
                body = self._coerce_assign(body, either, node.body)
                orelse = self._coerce_assign(orelse, either, node.orelse)
                return IfExpExpr(test=test, body=body, orelse=orelse, ty=either)
            if body.ty.is_numeric and orelse.ty.is_numeric:
                self._require_same_number(
                    *((body, node.body) if body.ty == Type.INT else (orelse, node.orelse))
                )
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

    def _lower_format(
        self, value: Expr, node: ast.FormattedValue, cur_init: set[str]
    ) -> FStringPart:
        """Lower `{value!conv:spec}`; the spec may itself contain replacement fields."""
        is_repr = node.conversion == ord("r")
        shown = self._shown(value, node.value, is_repr=is_repr)
        if shown is not value:
            value, is_repr = shown, False
        shown_ty = Type.STR if node.conversion != -1 else value.ty
        if node.conversion == ord("s") and value.ty != Type.STR:
            value = CallExpr("str", (value,), Type.STR, is_builtin=True)
        spec_node = node.format_spec
        if spec_node is None:
            return FStringPart(expr=value, is_repr=is_repr)
        assert isinstance(spec_node, ast.JoinedStr)
        if all(isinstance(v, ast.Constant) for v in spec_node.values):
            text = "".join(str(v.value) for v in spec_node.values if isinstance(v, ast.Constant))
            if not text:
                return FStringPart(expr=value, is_repr=is_repr)
            problem = format_spec_error(text, shown_ty)
            if problem is not None:
                raise self._err(
                    node, f"Unsupported f-string format spec '{text}' for '{shown_ty}': {problem}"
                )
            return FStringPart(expr=value, spec=ConstExpr(text, Type.STR), is_repr=is_repr)
        if shown_ty not in (Type.INT, Type.FLOAT, Type.STR):
            raise self._err(node, f"Dynamic format spec on '{shown_ty}' is not supported")
        return FStringPart(expr=value, spec=self._lower_expr(spec_node, cur_init), is_repr=is_repr)

    def _require_printable(
        self, ty: PyrsType, node: ast.AST, seen: frozenset[PyrsType] = frozenset()
    ) -> None:
        """Reject values whose str()/repr() py-rs cannot reproduce exactly."""
        if ty in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR) or ty in seen:
            return
        inner: tuple[PyrsType, ...] | None = None
        if isinstance(ty, UnionType):
            inner = ty.variants
        elif isinstance(ty, (ListType, OptionalType, DictType, SetType)):
            inner = element_types(ty)
        elif isinstance(ty, TupleType) and len(ty.elems) <= 8:
            inner = ty.elems
        if inner is not None:
            for e in inner:
                self._require_printable(e, node, seen)
            return
        if isinstance(ty, ClassType) and ty.name in self.module_classes:
            meta = self.module_classes[ty.name]
            if "__repr__" in meta.methods:
                return
            if meta.shows_fields:
                for f in meta.fields:
                    self._require_printable(f.ty, node, seen | {ty})
                return
            raise self._err(
                node, f"'{ty}' has no __repr__, so its text would contain a memory address"
            )
        raise self._err(
            node,
            f"Converting '{ty}' to text is not supported",
            hint="Format int, float, bool, str, or lists, tuples, sets and dicts of them",
        )

    def _lower_subscript(self, node: ast.Subscript, cur_init: set[str]) -> Expr:
        container = self._lower_expr(node.value, cur_init)
        part = self._named_tuple_part(node, container, cur_init)
        if part is not None:
            return part
        if isinstance(container.ty, ClassType) and not isinstance(node.slice, ast.Slice):
            index = self._lower_expr(node.slice, cur_init)
            return self._call_special(container, "__getitem__", ((index, node.slice),), node)
        arity = getattr(node.value, "pyrs_arity", None)
        if arity is not None and (
            not isinstance(container.ty, TupleType) or len(container.ty.elems) != arity
        ):
            raise self._err(
                node.value, f"Cannot unpack '{container.ty}' into {arity} variables here"
            )

        # Slicing: xs[start:stop:step] or s[start:stop:step]
        if isinstance(node.slice, ast.Slice) and not isinstance(container.ty, ArrayType):
            if isinstance(container.ty, DequeType) or (
                not isinstance(container.ty, ListType) and container.ty != Type.STR
            ):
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
            if container.ty.key == Type.UNKNOWN:
                self._refine(node.value, DictType(idx.ty, Type.UNKNOWN))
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
            part = self._array_part(container, node.slice, cur_init)
            if part is not None:
                return part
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
        it = self._as_list(self._lower_sequence(iter_node, cur_init))
        if isinstance(it.ty, (ListType, SetType)):
            return it, it.ty.elem
        if isinstance(it.ty, DictType):
            return it, it.ty.key
        if it.ty == Type.STR:
            chars = CallExpr("list", (it,), ListType(Type.STR), is_builtin=True)
            return chars, Type.STR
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
        prev_narrowed = self.narrowed.pop(target, None)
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
            if prev_narrowed is not None:
                self.narrowed[target] = prev_narrowed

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

    def _class_name(self, node: ast.expr, cur_init: set[str]) -> Expr | None:
        """`type(x).__name__` or `x.__class__.__name__`"""
        value = None
        if isinstance(node, ast.Attribute) and node.attr == "__class__":
            value = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "type" and len(node.args) == 1 and not node.keywords:
                value = node.args[0]
        if value is None:
            return None
        shown = self._lower_expr(value, cur_init)
        if isinstance(shown.ty, ClassType) and place_root(shown) is not None:
            return ConstExpr(self._shown_name(shown.ty.name), Type.STR)
        return self._dispatch_class_name(shown, node)

    def _require_same_number(self, val: Expr, node: ast.AST) -> None:
        """Refuse to turn an `int` into a `float` where the caller expects what CPython returns."""
        if not self.exact_numbers:
            return
        written = val.value if isinstance(val, ConstExpr) else None
        raise self._err(
            node,
            "This 'int' becomes a 'float' in compiled code, but stays an 'int' in Python",
            hint=f"Write '{written}.0'" if written is not None else "Convert it with float()",
        )

    def _coerce_assign(self, val: Expr, target_ty: PyrsType, node: ast.AST) -> Expr:
        if val.ty == target_ty:
            return val
        if isinstance(target_ty, VarTupleType) and isinstance(val.ty, TupleType):
            parts = val.elements if isinstance(val, TupleLitExpr) else None
            if parts is None and place_root(val) is not None:
                parts = tuple(
                    IndexExpr(val, ConstExpr(i, Type.INT), ty) for i, ty in enumerate(val.ty.elems)
                )
            if parts is not None:
                same = tuple(self._coerce_assign(p, target_ty.elem, node) for p in parts)
                return ListLitExpr(elements=same, ty=target_ty)
        if isinstance(val, VarExpr) and has_unknown(val.ty):
            self._refine(ast.Name(id=val.name, ctx=ast.Load()), target_ty)
        if isinstance(val.ty, (ListType, DictType, SetType)) and has_unknown(val.ty):
            if isinstance(val, ListLitExpr) and isinstance(target_ty, ListType):
                return replace(val, ty=target_ty)
            if isinstance(val, DictLitExpr) and isinstance(target_ty, DictType):
                return replace(val, ty=target_ty)
            if isinstance(val, SetLitExpr) and type(target_ty) is SetType:
                return replace(val, ty=target_ty)
        if target_ty == Type.FLOAT and val.ty == Type.INT:
            self._require_same_number(val, node)
            return CallExpr("float", (val,), Type.FLOAT, is_builtin=True)
        if isinstance(target_ty, UnionType):
            wide = self._converted_union(val, target_ty, node)
            if wide is not None:
                return wide
            if val.ty in target_ty.variants:
                return UnionWrapExpr(
                    value=val, variant_name=target_ty.variant_name(val.ty), ty=target_ty
                )
        if isinstance(target_ty, OptionalType):
            if isinstance(val, UnwrapOptExpr) and val.value.ty == target_ty:
                return val.value
            if val.ty == Type.VOID:
                return NoneExpr(ty=target_ty)
            if val.ty == target_ty.inner:
                return SomeExpr(value=val, ty=target_ty)
            if isinstance(target_ty.inner, UnionType):
                wide = self._converted_union(val, target_ty.inner, node)
                if wide is not None:
                    return SomeExpr(value=wide, ty=target_ty)
            if isinstance(target_ty.inner, UnionType) and val.ty in target_ty.inner.variants:
                wrapped = UnionWrapExpr(
                    value=val,
                    variant_name=target_ty.inner.variant_name(val.ty),
                    ty=target_ty.inner,
                )
                return SomeExpr(value=wrapped, ty=target_ty)
            if target_ty.inner == Type.FLOAT and val.ty == Type.INT:
                self._require_same_number(val, node)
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
        if isinstance(left, DequeType) or isinstance(right, DequeType):
            raise self._err(node, f"Operator '{op.value}' is not supported on a deque")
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
            and isinstance(right, SetType)
            and left.elem == right.elem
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

    @staticmethod
    def _set_compare(op: CmpOpKind, left: Expr, right: Expr) -> Expr | None:
        """`a <= b` for sets asks whether `a` is a subset; a `frozenset` can equal a `set`."""
        if not same_elements(left.ty, right.ty):
            return None
        if op in (CmpOpKind.EQ, CmpOpKind.NOT_EQ) and left.ty == right.ty:
            return None
        if op in (CmpOpKind.GT, CmpOpKind.GT_E):
            left, right = right, left
            op = CmpOpKind.LT if op == CmpOpKind.GT else CmpOpKind.LT_E
        if op not in (CmpOpKind.LT, CmpOpKind.LT_E, CmpOpKind.EQ, CmpOpKind.NOT_EQ):
            return None
        subset: Expr = MethodCallExpr(left, "issubset", (right,), Type.BOOL)
        if op == CmpOpKind.LT_E:
            return subset
        sizes = tuple(CallExpr("len", (e,), Type.INT, is_builtin=True) for e in (left, right))
        same = CmpOpKind.NOT_EQ if op == CmpOpKind.LT else CmpOpKind.EQ
        size = CompareExpr(sizes[0], (same,), (sizes[1],), Type.BOOL)
        both = CallExpr("__and", (subset, size), Type.BOOL, is_builtin=True)
        return UnaryOpExpr(UnaryOpKind.NOT, both, Type.BOOL) if op == CmpOpKind.NOT_EQ else both

    def _mixed_equality(
        self, op: CmpOpKind, left: Expr, right: Expr, node: ast.Compare
    ) -> Expr | None:
        """`==` where a side may be None or one of several types; None if neither is."""
        if not any(isinstance(e.ty, (OptionalType, UnionType)) for e in (left, right)):
            return None
        if left.ty == right.ty:
            return None
        for a, b in ((left, right), (right, left)):
            if isinstance(a.ty, OptionalType) and a.ty.inner == b.ty:
                self._require_equality(b.ty, node)
                b = SomeExpr(value=b, ty=a.ty)
                return CompareExpr(left=a, ops=(op,), comparators=(b,), ty=Type.BOOL)
        for side in (left, right):
            simple = isinstance(side, (ConstExpr, ConstRefExpr)) or place_root(side) is not None
            if not simple:
                raise self._err(
                    node,
                    f"Cannot compare '{left.ty}' and '{right.ty}' with '{op.value}'",
                    hint="Store the value in a variable first",
                )
        options: list[Expr] = []
        for tests_a, a in self._possible(left):
            for tests_b, b in self._possible(right):
                same = self._same_value(a, b, node)
                if same is not None:
                    parts = (*tests_a, *tests_b, *((same,) if same != _TRUE else ()))
                    options.append(BoolOpExpr(BoolOpKind.AND, parts, Type.BOOL) if parts else _TRUE)
        equal: Expr = BoolOpExpr(BoolOpKind.OR, tuple(options), Type.BOOL)
        if len(options) < 2:
            equal = options[0] if options else ConstExpr(False, Type.BOOL)
        if op == CmpOpKind.EQ:
            return equal
        return UnaryOpExpr(op=UnaryOpKind.NOT, operand=equal, ty=Type.BOOL)

    def _possible(self, value: Expr) -> list[tuple[tuple[Expr, ...], Expr]]:
        """(conditions, value) for every type that `value` may have when it runs."""
        none = ConstExpr(None, Type.VOID)
        if isinstance(value.ty, OptionalType):
            inner = UnwrapOptExpr(value=value, ty=value.ty.inner)
            there = CompareExpr(value, (CmpOpKind.IS_NOT,), (none,), Type.BOOL)
            missing = CompareExpr(value, (CmpOpKind.IS,), (none,), Type.BOOL)
            return [
                ((missing,), none),
                *(((there, *tests), v) for tests, v in self._possible(inner)),
            ]
        if isinstance(value.ty, UnionType):
            return [
                (
                    (IsInstanceExpr(value=value, target_tys=(t,), ty=Type.BOOL),),
                    UnionUnwrapExpr(value=value, variant_name=value.ty.variant_name(t), ty=t),
                )
                for t in value.ty.variants
            ]
        return [((), value)]

    def _same_value(self, a: Expr, b: Expr, node: ast.Compare) -> Expr | None:
        """`a == b` for two values of known type, or None if they are never equal."""
        if a.ty == b.ty == Type.VOID:
            return _TRUE
        number = (Type.INT, Type.FLOAT, Type.BOOL)
        if a.ty != b.ty:
            if a.ty not in number or b.ty not in number:
                return None
            a, b = self._as_int(a), self._as_int(b)
        self._require_equality(a.ty, node)
        return CompareExpr(left=a, ops=(CmpOpKind.EQ,), comparators=(b,), ty=Type.BOOL)

    def _check_cmp_types(
        self, op: CmpOpKind, left: PyrsType, right: PyrsType, node: ast.AST
    ) -> None:
        if op in (CmpOpKind.IS, CmpOpKind.IS_NOT):
            if (isinstance(left, OptionalType) and right == Type.VOID) or (
                left == Type.VOID and isinstance(right, OptionalType)
            ):
                return
            if (left == Type.ANY and right in (Type.ANY, Type.VOID)) or (
                right == Type.ANY and left == Type.VOID
            ):
                return
            if left == Type.VOID and right == Type.VOID:
                return
            raise self._err(
                node,
                f"'{op.value}' is only supported for Optional/None checks, "
                f"got '{left}' and '{right}'",
            )
        if op in (CmpOpKind.EQ, CmpOpKind.NOT_EQ, CmpOpKind.IN, CmpOpKind.NOT_IN):
            self._require_equality(left, node)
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
            if cls_meta is not None and cls_meta.order:
                return
            raise self._err(
                node,
                f"Ordered comparison '{op.value}' on '{left}' requires @dataclass(order=True)",
                hint="Its fields must have an order too: None, sets, dicts and unions have none",
            )
        if left == right and isinstance(
            left, (ListType, TupleType, DictType, SetType, OptionalType, UnionType)
        ):
            if op in (CmpOpKind.EQ, CmpOpKind.NOT_EQ) or is_orderable(left):
                return
            raise self._err(node, f"Ordered comparison '{op.value}' on '{left}' is not supported")
        raise self._err(
            node,
            f"Cannot compare '{left}' and '{right}' with '{op.value}'",
        )
