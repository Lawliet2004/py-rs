"""Calls into user-defined classes: method arguments, operators and text conversion."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from pyrs.ir import (
    BinOpKind,
    ClassType,
    CmpOpKind,
    DictType,
    Expr,
    ListType,
    MethodCallExpr,
    OptionalType,
    PyrsType,
    SetType,
    TupleType,
    Type,
    UnaryOpExpr,
    UnaryOpKind,
    UnionType,
)

if TYPE_CHECKING:
    from pyrs.frontend.types import MethodSig

_BINARY = {
    BinOpKind.ADD: "add",
    BinOpKind.SUB: "sub",
    BinOpKind.MULT: "mul",
    BinOpKind.DIV: "truediv",
    BinOpKind.FLOOR_DIV: "floordiv",
    BinOpKind.MOD: "mod",
    BinOpKind.BIT_AND: "and",
    BinOpKind.BIT_OR: "or",
    BinOpKind.BIT_XOR: "xor",
}
# operator -> (method on the left operand, method on the right operand with sides swapped)
_ORDERING = {
    CmpOpKind.LT: ("__lt__", "__gt__"),
    CmpOpKind.GT: ("__gt__", "__lt__"),
    CmpOpKind.LT_E: ("__le__", "__ge__"),
    CmpOpKind.GT_E: ("__ge__", "__le__"),
}


class _ObjectsMixin:
    """Support for instances of classes defined in the module."""

    def _bind_method_args(
        self, owner: str, msig: MethodSig, node: ast.Call, cur_init: set[str]
    ) -> tuple[Expr, ...]:
        """Bind positional, keyword and default arguments of a method call."""
        names = [n for n, _ in msig.params]
        types = dict(msig.params)
        if len(node.args) > len(names):
            raise self._err(
                node,
                f"{owner}.{msig.name}() expects {len(names)} argument(s), got {len(node.args)}",
            )
        given: dict[str, ast.expr] = dict(zip(names, node.args, strict=False))
        for kw in node.keywords:
            if kw.arg is None or kw.arg not in types:
                raise self._err(kw, f"{owner}.{msig.name}() has no parameter '{kw.arg}'")
            if kw.arg in given:
                raise self._err(kw, f"{owner}.{msig.name}() got '{kw.arg}' twice")
            given[kw.arg] = kw.value
        out: list[Expr] = []
        for name in names:
            raw = given.get(name)
            if raw is None:
                default = msig.defaults.get(name)
                if default is None:
                    raise self._err(
                        node,
                        f"{owner}.{msig.name}() expects {len(names)} argument(s), got {len(given)}",
                    )
                out.append(default)
                continue
            value = self._lower_expr(raw, cur_init, expected_ty=types[name])
            out.append(self._coerce_assign(value, types[name], raw))
        return tuple(out)

    def _special_method(self, ty: PyrsType, name: str) -> MethodSig | None:
        if not isinstance(ty, ClassType):
            return None
        meta = self.module_classes.get(ty.name)
        return None if meta is None else meta.methods.get(name)

    def _call_special(
        self, receiver: Expr, name: str, args: tuple[tuple[Expr, ast.AST], ...], node: ast.AST
    ) -> Expr:
        """`receiver.__name__(*args)` for an operator applied to an instance."""
        msig = self._special_method(receiver.ty, name)
        if msig is None or len(msig.params) != len(args):
            raise self._err(node, f"'{receiver.ty}' does not define {name}")
        bound = tuple(
            self._coerce_assign(value, ty, raw)
            for (value, raw), (_n, ty) in zip(args, msig.params, strict=True)
        )
        if msig.self_mut:
            raise self._err(node, f"{name} changes 'self', which operators may not do in py-rs")
        return MethodCallExpr(receiver=receiver, method=name, args=bound, ty=msig.return_ty)

    def _class_binop(self, op: BinOpKind, left: Expr, right: Expr, node: ast.BinOp) -> Expr | None:
        """`a + b` where one side is an instance; None if neither is."""
        name = _BINARY.get(op)
        if isinstance(left.ty, ClassType) and name is not None:
            msig = self._special_method(left.ty, f"__{name}__")
            if msig is not None:
                return self._call_special(left, f"__{name}__", ((right, node.right),), node)
        if isinstance(right.ty, ClassType) and name is not None:
            if self._special_method(right.ty, f"__r{name}__") is not None:
                return self._call_special(right, f"__r{name}__", ((left, node.left),), node)
        if isinstance(left.ty, ClassType) or isinstance(right.ty, ClassType):
            raise self._err(
                node, f"Operator '{op.value}' is not defined for '{left.ty}' and '{right.ty}'"
            )
        return None

    def _class_compare(
        self, op: CmpOpKind, left: Expr, right: Expr, node: ast.Compare
    ) -> Expr | None:
        """An ordering or membership test that a class defines itself."""
        if op in (CmpOpKind.IN, CmpOpKind.NOT_IN) and isinstance(right.ty, ClassType):
            found = self._call_special(right, "__contains__", ((left, node.left),), node)
            if op == CmpOpKind.IN:
                return found
            return UnaryOpExpr(op=UnaryOpKind.NOT, operand=found, ty=Type.BOOL)
        if op not in _ORDERING or not isinstance(left.ty, ClassType) or left.ty != right.ty:
            return None
        direct, swapped = _ORDERING[op]
        if self._special_method(left.ty, direct) is not None:
            return self._call_special(left, direct, ((right, node.comparators[0]),), node)
        if self._special_method(right.ty, swapped) is not None:
            return self._call_special(right, swapped, ((left, node.left),), node)
        return None

    def _compares_identity(self, ty: PyrsType) -> str | None:
        """Name of a class inside `ty` whose instances are equal only to themselves."""
        if isinstance(ty, ClassType):
            meta = self.module_classes.get(ty.name)
            return ty.name if meta is not None and meta.identity else None
        inner: tuple[PyrsType, ...] = ()
        if isinstance(ty, (ListType, SetType)):
            inner = (ty.elem,)
        elif isinstance(ty, DictType):
            inner = (ty.key, ty.value)
        elif isinstance(ty, OptionalType):
            inner = (ty.inner,)
        elif isinstance(ty, TupleType):
            inner = ty.elems
        elif isinstance(ty, UnionType):
            inner = ty.variants
        return next((n for t in inner if (n := self._compares_identity(t)) is not None), None)

    def _require_equality(self, ty: PyrsType, node: ast.AST) -> None:
        name = self._compares_identity(ty)
        if name is not None:
            raise self._err(
                node,
                f"'{name}' has no __eq__, so CPython compares its instances by identity",
                hint=f"Define __eq__ on '{name}' or compare a field that identifies it",
            )

    def _shown(self, value: Expr, node: ast.AST, *, is_repr: bool = False) -> Expr:
        """`value` prepared for str(): user-defined `__str__` and `__repr__` are called here."""
        for name in ("__repr__",) if is_repr else ("__str__", "__repr__"):
            if self._special_method(value.ty, name) is not None:
                return self._call_special(value, name, (), node)
        self._require_printable(value.ty, node)
        return value
