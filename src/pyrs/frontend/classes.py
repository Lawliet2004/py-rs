"""Dataclass decorator, field default, and self-mutation helpers."""

from __future__ import annotations

import ast

from pyrs.frontend.parser import ParsedSource
from pyrs.frontend.types import (
    _make_compile_error,
)
from pyrs.ir import (
    ConstExpr,
    DictType,
    Expr,
    ListType,
    NoneExpr,
    OptionalType,
    PyrsType,
    SetType,
    SomeExpr,
    Type,
)

ALLOWED_DUNDERS = frozenset({"__eq__", "__lt__", "__repr__", "__len__"})

def _parse_dataclass_decorator(
    node: ast.ClassDef, parsed: ParsedSource
) -> tuple[bool, bool] | None:
    """If `node` is decorated with `@dataclass(...)`, return (frozen, order); else None."""
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "dataclass":
            return (False, False)
        if isinstance(dec, ast.Attribute) and dec.attr == "dataclass":
            return (False, False)
        if isinstance(dec, ast.Call):
            fn = dec.func
            is_dc = (isinstance(fn, ast.Name) and fn.id == "dataclass") or (
                isinstance(fn, ast.Attribute) and fn.attr == "dataclass"
            )
            if is_dc:
                frozen = False
                order = False
                for kw in dec.keywords:
                    if (
                        kw.arg == "frozen"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, bool)
                    ):
                        frozen = kw.value.value
                    elif (
                        kw.arg == "order"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, bool)
                    ):
                        order = kw.value.value
                    elif kw.arg == "slots":
                        raise _make_compile_error(
                            parsed, kw, "@dataclass(slots=...) is not supported in py-rs"
                        )
                    else:
                        raise _make_compile_error(
                            parsed, kw, f"Unsupported @dataclass option '{kw.arg}'"
                        )
                return (frozen, order)
    return None

def _parse_field_default(
    val_node: ast.expr,
    fty: PyrsType,
    parsed: ParsedSource,
) -> tuple[Expr | None, str | None]:
    """Parse an immutable field default or `field(default_factory=...)`."""
    if isinstance(val_node, ast.Call):
        fn = val_node.func
        is_field = (isinstance(fn, ast.Name) and fn.id == "field") or (
            isinstance(fn, ast.Attribute) and fn.attr == "field"
        )
        if is_field:
            for kw in val_node.keywords:
                if kw.arg == "default_factory" and isinstance(kw.value, ast.Name):
                    fac = kw.value.id
                    if fac == "list" and isinstance(fty, ListType):
                        return None, "list"
                    if fac == "dict" and isinstance(fty, DictType):
                        return None, "dict"
                    if fac == "set" and isinstance(fty, SetType):
                        return None, "set"
                    raise _make_compile_error(
                        parsed,
                        kw,
                        f"default_factory={fac} does not match field type '{fty}'",
                    )
            raise _make_compile_error(
                parsed,
                val_node,
                "field() only supports default_factory=list|dict|set in py-rs",
            )
    neg = False
    inner = val_node
    if isinstance(inner, ast.UnaryOp) and isinstance(inner.op, ast.USub):
        neg = True
        inner = inner.operand
    if isinstance(inner, ast.Constant):
        v = inner.value
        if v is None and isinstance(fty, OptionalType):
            return NoneExpr(ty=fty), None
        if isinstance(v, bool) and fty == Type.BOOL and not neg:
            return ConstExpr(v, Type.BOOL), None
        if isinstance(v, int) and not isinstance(v, bool):
            iv = -v if neg else v
            if fty == Type.INT:
                return ConstExpr(iv, Type.INT), None
            if fty == Type.FLOAT:
                return ConstExpr(float(iv), Type.FLOAT), None
            if isinstance(fty, OptionalType) and fty.inner == Type.INT:
                return SomeExpr(ConstExpr(iv, Type.INT), fty), None
        if isinstance(v, float):
            fv = -v if neg else v
            if fty == Type.FLOAT:
                return ConstExpr(fv, Type.FLOAT), None
            if isinstance(fty, OptionalType) and fty.inner == Type.FLOAT:
                return SomeExpr(ConstExpr(fv, Type.FLOAT), fty), None
        if isinstance(v, str) and not neg:
            if fty == Type.STR:
                return ConstExpr(v, Type.STR), None
            if isinstance(fty, OptionalType) and fty.inner == Type.STR:
                return SomeExpr(ConstExpr(v, Type.STR), fty), None
    raise _make_compile_error(
        parsed,
        val_node,
        f"Dataclass field default must be an immutable literal matching '{fty}' or "
        "field(default_factory=...)",
    )

def _method_mutates_self(func: ast.FunctionDef) -> bool:
    """Quick AST scan to determine if an instance method mutates `self`."""
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                ):
                    return True
        if isinstance(node, ast.AugAssign):
            if (
                isinstance(node.target, ast.Attribute)
                and isinstance(node.target.value, ast.Name)
                and node.target.value.id == "self"
            ):
                return True
    return False
