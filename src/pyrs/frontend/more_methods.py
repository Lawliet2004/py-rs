"""Method calls with optional arguments, and rewrites into simpler method calls."""

from __future__ import annotations

import ast

from pyrs.frontend.methods import same_elements
from pyrs.ir import (
    BoolOpExpr,
    BoolOpKind,
    CallExpr,
    ConstExpr,
    DictType,
    Expr,
    ListType,
    MethodCallExpr,
    SetType,
    TupleType,
    Type,
)

_SEARCH = {
    "find": Type.INT,
    "rfind": Type.INT,
    "index": Type.INT,
    "rindex": Type.INT,
    "count": Type.INT,
    "startswith": Type.BOOL,
    "endswith": Type.BOOL,
}
_PAD = {"ljust": "pad<", "rjust": "pad>", "center": "pad^"}
_SET_OPERATORS = {
    "union": "union",
    "intersection": "intersection",
    "difference": "difference",
    "symmetric_difference": "symmetric_difference",
    "update": "update",
    "difference_update": "difference_update",
    "intersection_update": "intersection_update",
    "symmetric_difference_update": "symmetric_difference_update",
    "issubset": "issubset",
    "issuperset": "issuperset",
    "isdisjoint": "isdisjoint",
}


class _MoreMethodsMixin:
    """Less common argument forms of container and string methods."""

    def _lower_optional_method(
        self, receiver: Expr, node: ast.Call, cur_init: set[str]
    ) -> Expr | None:
        """Lower `node` if it uses a form handled here; None leaves it to the main table."""
        assert isinstance(node.func, ast.Attribute)
        method = node.func.attr
        if receiver.ty == Type.STR:
            return self._lower_str_form(receiver, method, node, cur_init)
        if isinstance(receiver.ty, ListType) and method == "index" and len(node.args) in (2, 3):
            value = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.elem)
            value = self._coerce_assign(value, receiver.ty.elem, node.args[0])
            bounds = self._typed_args(node.args[1:], Type.INT, "list.index()", cur_init)
            return MethodCallExpr(receiver, "index_in", (value, *bounds), Type.INT)
        if isinstance(receiver.ty, TupleType) and method in ("index", "count"):
            items = self._lower_sequence(node.func.value, cur_init)
            if isinstance(items.ty, ListType) and len(node.args) == 1:
                value = self._lower_expr(node.args[0], cur_init, expected_ty=items.ty.elem)
                value = self._coerce_assign(value, items.ty.elem, node.args[0])
                name = "tuple_index" if method == "index" else method
                return MethodCallExpr(items, name, (value,), Type.INT)
        if isinstance(receiver.ty, SetType) and method in _SET_OPERATORS and node.args:
            return self._lower_set_operator(receiver, method, node, cur_init)
        if isinstance(receiver.ty, DictType) and method == "update" and node.keywords:
            if not node.args and all(k.arg is not None for k in node.keywords):
                pairs = ast.Dict(
                    keys=[ast.Constant(k.arg) for k in node.keywords],
                    values=[k.value for k in node.keywords],
                )
                ast.fix_missing_locations(ast.copy_location(pairs, node))
                call = ast.copy_location(ast.Call(func=node.func, args=[pairs], keywords=[]), node)
                return self._lower_method_call(call, cur_init)
        return None

    def _typed_args(
        self, nodes: list[ast.expr], ty: Type, where: str, cur_init: set[str]
    ) -> tuple[Expr, ...]:
        out = []
        for n in nodes:
            value = self._lower_expr(n, cur_init)
            if value.ty != ty:
                raise self._err(n, f"{where} expects '{ty}' here, got '{value.ty}'")
            out.append(value)
        return tuple(out)

    def _lower_str_form(
        self, receiver: Expr, method: str, node: ast.Call, cur_init: set[str]
    ) -> Expr | None:
        args = node.args
        where = f"str.{method}()"
        strings = ListType(Type.STR)
        if method in _SEARCH and len(args) in (2, 3) and not isinstance(args[0], ast.Tuple):
            sub = self._typed_args(args[:1], Type.STR, where, cur_init)
            bounds = self._typed_args(args[1:], Type.INT, where, cur_init)
            return MethodCallExpr(receiver, f"{method}__in", (*sub, *bounds), _SEARCH[method])
        if method in ("startswith", "endswith") and args and isinstance(args[0], ast.Tuple):
            options = [
                ast.copy_location(ast.Call(func=node.func, args=[o, *args[1:]], keywords=[]), node)
                for o in args[0].elts
            ]
            if not options:
                return None
            checks = tuple(self._lower_method_call(o, cur_init) for o in options)
            pure = not any(
                isinstance(n, ast.Call) for n in ast.walk(node) if n not in (node, node.func)
            )
            if len(checks) > 1 and not pure:
                raise self._err(node, "Store the string in a variable before testing several cases")
            return checks[0] if len(checks) == 1 else BoolOpExpr(BoolOpKind.OR, checks)
        if method == "replace" and (len(args) == 3 or node.keywords):
            count = args[2] if len(args) == 3 else None
            for kw in node.keywords:
                if kw.arg != "count" or count is not None:
                    raise self._err(kw, f"Unsupported str.replace() keyword '{kw.arg}'")
                count = kw.value
            old_new = self._typed_args(args[:2], Type.STR, where, cur_init)
            assert count is not None
            limit = self._typed_args([count], Type.INT, where, cur_init)
            return MethodCallExpr(receiver, "replacen", (*old_new, *limit), Type.STR)
        if method in _PAD and len(args) == 2:
            width = self._typed_args(args[:1], Type.INT, where, cur_init)
            fill = self._typed_args(args[1:], Type.STR, where, cur_init)
            return MethodCallExpr(receiver, _PAD[method], (*width, *fill), Type.STR)
        if method in ("isdecimal", "isnumeric", "isascii") and not args:
            return MethodCallExpr(receiver, method, (), Type.BOOL)
        if method == "expandtabs" and len(args) <= 1:
            size = self._typed_args(args, Type.INT, where, cur_init) or (ConstExpr(8, Type.INT),)
            return MethodCallExpr(receiver, "expandtabs", size, Type.STR)
        if method in ("split", "rsplit") and (len(args) == 2 or node.keywords):
            given = dict(zip(("sep", "maxsplit"), args, strict=False))
            for kw in node.keywords:
                if kw.arg not in ("sep", "maxsplit") or kw.arg in given:
                    raise self._err(kw, f"Unsupported {where} keyword '{kw.arg}'")
                given[kw.arg] = kw.value
            sep = given.get("sep")
            if isinstance(sep, ast.Constant) and sep.value is None:
                sep = None
            limit = self._typed_args(
                [given["maxsplit"]] if "maxsplit" in given else [], Type.INT, where, cur_init
            ) or (ConstExpr(-1, Type.INT),)
            if sep is None:
                if method == "rsplit" and "maxsplit" in given:
                    raise self._err(node, "str.rsplit(None, maxsplit) is not supported")
                return MethodCallExpr(receiver, "splitn_ws", limit, strings)
            by = self._typed_args([sep], Type.STR, where, cur_init)
            name = "splitn" if method == "split" else "rsplitn"
            return MethodCallExpr(receiver, name, (*by, *limit), strings)
        if method == "split" and args and isinstance(args[0], ast.Constant):
            if args[0].value is None:
                return MethodCallExpr(receiver, "split_whitespace", (), strings)
        return None

    def _lower_set_operator(
        self, receiver: Expr, method: str, node: ast.Call, cur_init: set[str]
    ) -> Expr | None:
        """Set methods accept any iterable, and most accept several of them."""
        assert isinstance(node.func, ast.Attribute) and isinstance(receiver.ty, SetType)
        if len(node.args) > 1:
            if method not in ("union", "intersection", "difference"):
                raise self._err(node, f"set.{method}() expects 1 argument in py-rs")
            chained: ast.expr = node.func.value
            for a in node.args:
                attr = ast.Attribute(value=chained, attr=method, ctx=ast.Load())
                chained = ast.Call(func=attr, args=[a], keywords=[])
                ast.fix_missing_locations(ast.copy_location(chained, node))
            return self._lower_expr(chained, cur_init)
        raw = node.args[0]
        other = self._lower_expr(raw, cur_init, expected_ty=receiver.ty)
        in_place = method.endswith("_update")
        if isinstance(other.ty, SetType) and not in_place:
            return None
        if not isinstance(other.ty, SetType):
            items = self._lower_iterable(raw, cur_init)
            assert isinstance(items.ty, ListType)
            if not items.ty.elem.is_hashable:
                raise self._err(raw, f"Set element type '{items.ty.elem}' is not hashable")
            other = CallExpr("set", (items,), SetType(items.ty.elem), is_builtin=True)
        self._refine(node.func.value, other.ty)
        if not same_elements(other.ty, receiver.ty):
            raise self._err(raw, f"set.{method}() expects '{receiver.ty}', got '{other.ty}'")
        if method == "update" or in_place:
            self._lower_place(node.func.value, cur_init)
            return MethodCallExpr(receiver, method, (other,), Type.VOID)
        result = Type.BOOL if method.startswith("is") else receiver.ty
        return MethodCallExpr(receiver, method, (other,), result)
