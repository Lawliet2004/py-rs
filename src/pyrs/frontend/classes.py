"""Dataclass decorator, field default, and self-mutation helpers."""

from __future__ import annotations

import ast
from typing import TypeGuard

from pyrs.frontend.constants import EXACT_NUMBERS, NotConstant, evaluate, infer_type, literal
from pyrs.frontend.parser import ParsedSource
from pyrs.frontend.types import (
    _make_compile_error,
)
from pyrs.ir import (
    MUTATING_METHODS,
    BytesType,
    ClassType,
    ConstExpr,
    ConstructExpr,
    DictType,
    Expr,
    FrozenSetType,
    ListLitExpr,
    ListType,
    NoneExpr,
    OptionalType,
    PyrsType,
    SetType,
    SomeExpr,
    TupleLitExpr,
    TupleType,
    Type,
    VarTupleType,
)

ALLOWED_DUNDERS = frozenset(
    "__next__ __eq__ __lt__ __le__ __gt__ __ge__ __repr__ __str__ __len__ __bool__ __contains__ "
    "__getitem__ __setitem__ __add__ __radd__ __sub__ __rsub__ __mul__ __rmul__ __truediv__ "
    "__floordiv__ __mod__ __and__ __or__ __xor__ __neg__ __hash__ __call__ __post_init__ "
    "__rtruediv__ __rfloordiv__ __rmod__ __rand__ __ror__ __rxor__ __pow__ __rpow__ __matmul__ "
    "__rmatmul__ __pos__ __invert__ __abs__ __int__ __float__ __delitem__ __iter__ __enter__ "
    "__exit__ __iadd__ __isub__ __imul__ __itruediv__ __ne__".split()
)
SETTER_PREFIX = "__set_"  # the method behind `obj.name = value` for a property `name`


def returns_self(func: ast.FunctionDef) -> bool:
    """Whether the only thing `func` ever returns is `self`."""
    returns = [n for n in ast.walk(func) if isinstance(n, ast.Return)]
    return bool(returns) and all(
        isinstance(r.value, ast.Name) and r.value.id == "self" for r in returns
    )


def _parse_dataclass_decorator(
    node: ast.ClassDef, parsed: ParsedSource
) -> tuple[bool, bool] | None:
    """If `node` is decorated with `@dataclass(...)`, return (frozen, order); else None."""
    flags = getattr(node, "pyrs_flags", None)
    if flags is not None:
        return (flags["frozen"], flags["order"])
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


def _is_enum_member(node: ast.expr, ty: ClassType) -> TypeGuard[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == ty.name
        and len(node.args) == 2
        and all(isinstance(a, ast.Constant) for a in node.args)
        and not node.keywords
    )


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
    if isinstance(fty, ClassType) and _is_enum_member(val_node, fty):
        # A member is a constructor call of literals by now, see plain_classes.py.
        parts = tuple(
            _parse_field_default(a, infer_type(a.value) or Type.STR, parsed)[0]
            for a in val_node.args
        )
        return ConstructExpr(fty.name, tuple(p for p in parts if p), fty), None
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
                if EXACT_NUMBERS.get():
                    raise _make_compile_error(
                        parsed,
                        val_node,
                        "This 'int' default becomes a 'float' in compiled code, but stays an "
                        "'int' in Python",
                        hint=f"Write '{iv}.0'",
                    )
                return ConstExpr(float(iv), Type.FLOAT), None
            if isinstance(fty, OptionalType) and fty.inner == Type.INT:
                return SomeExpr(ConstExpr(iv, Type.INT), fty), None
        if isinstance(v, float):
            fv = -v if neg else v
            if fty == Type.FLOAT:
                return ConstExpr(fv, Type.FLOAT), None
            if isinstance(fty, OptionalType) and fty.inner == Type.FLOAT:
                return SomeExpr(ConstExpr(fv, Type.FLOAT), fty), None
        if isinstance(v, bytes) and fty == BytesType(Type.INT):
            return ListLitExpr(tuple(ConstExpr(b, Type.INT) for b in v), fty), None
        if isinstance(v, str) and not neg:
            if fty == Type.STR:
                return ConstExpr(v, Type.STR), None
            if isinstance(fty, OptionalType) and fty.inner == Type.STR:
                return SomeExpr(ConstExpr(v, Type.STR), fty), None
    if isinstance(inner, ast.Tuple) and not neg:
        types: tuple[PyrsType, ...] = ()
        if isinstance(fty, VarTupleType):
            types = (fty.elem,) * len(inner.elts)
        elif isinstance(fty, TupleType) and len(fty.elems) == len(inner.elts):
            types = fty.elems
        parts = tuple(
            _parse_field_default(e, ty, parsed)[0] for e, ty in zip(inner.elts, types, strict=False)
        )
        if isinstance(fty, VarTupleType):
            return ListLitExpr(tuple(p for p in parts if p), fty), None
        if types and all(parts):
            return TupleLitExpr(tuple(p for p in parts if p), fty), None
    if isinstance(fty, FrozenSetType):
        try:
            made = literal(evaluate(val_node, {}, {}), fty)
        except NotConstant:
            made = None
        if made is not None:
            return made, None
    raise _make_compile_error(
        parsed,
        val_node,
        f"Dataclass field default must be an immutable literal matching '{fty}' or "
        "field(default_factory=...)",
    )


def _self_mutating_methods(cls_node: ast.ClassDef) -> set[str]:
    """Names of methods that change `self`, directly or through other methods of the class."""

    def based_on_self(node: ast.expr) -> bool:
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        return isinstance(node, ast.Name) and node.id == "self"

    methods = [m for m in cls_node.body if isinstance(m, ast.FunctionDef)]
    names = {m.name for m in methods}
    mutating: set[str] = set()

    def mutates(func: ast.FunctionDef) -> bool:
        for n in ast.walk(func):
            if (
                isinstance(n, (ast.Attribute, ast.Subscript))
                and isinstance(n.ctx, (ast.Store, ast.Del))
                and based_on_self(n)
            ):
                return True
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                receiver = n.func.value
                if isinstance(receiver, ast.Name) and receiver.id == "self":
                    if n.func.attr in mutating:
                        return True
                elif n.func.attr in MUTATING_METHODS - names and based_on_self(receiver):
                    return True
        return False

    while True:
        found = {m.name for m in methods if m.name not in mutating and mutates(m)}
        if not found:
            return mutating
        mutating |= found
