"""Module-level constants, evaluated while compiling.

A constant such as `REVERSE = {v: k for k, v in CODES.items()}` is computed by CPython itself, from
a small set of pure operations, and stored in the generated module as a literal. Containers become
read-only statics: any use that could change one, or hand out a reference to it, is rejected.
"""

from __future__ import annotations

import ast
import builtins
import copy
import math
import string
import sys
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from typing import Any

from pyrs.ir import (
    BytesType,
    ConstExpr,
    DictLitExpr,
    DictType,
    Expr,
    FrozenSetType,
    ListLitExpr,
    ListType,
    NoneExpr,
    OptionalType,
    PyrsType,
    SetLitExpr,
    SetType,
    SomeExpr,
    TupleLitExpr,
    TupleType,
    Type,
    VarTupleType,
    has_unknown,
    is_mutable,
)

_MAX_STEPS = 200_000
_MAX_ITEMS = 5_000

_FUNCTIONS = {
    name: getattr(builtins, name)
    for name in (
        "abs all any bin bool bytes chr dict divmod enumerate float frozenset hex int len list max "
        "min oct ord "
        "reversed round set sorted str sum tuple zip"
    ).split()
}
_METHODS = frozenset(
    "split upper lower join strip lstrip rstrip replace items keys values get copy title "
    "union intersection difference zfill".split()
)
_MODULES: dict[str, Any] = {"math": math, "string": string}
_NODES = (
    ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp, ast.SetComp, ast.DictComp,
    ast.GeneratorExp, ast.comprehension, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.IfExp, ast.Subscript, ast.Slice, ast.Call, ast.Name, ast.Attribute, ast.Starred,
    ast.JoinedStr, ast.FormattedValue, ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
    ast.expr_context,
)  # fmt: skip


class NotConstant(Exception):
    """The expression cannot be evaluated while compiling."""


class _Guard(ast.NodeTransformer):
    """Route operations whose cost is unbounded through checked helpers."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        self.generic_visit(node)
        helper = {ast.Mult: "__mul", ast.Pow: "__pow", ast.LShift: "__shl"}.get(type(node.op))
        if helper is None:
            return node
        return ast.Call(ast.Name(helper, ast.Load()), [node.left, node.right], [])

    def visit_comprehension(self, node: ast.comprehension) -> ast.comprehension:
        self.generic_visit(node)
        node.iter = ast.Call(ast.Name("__iter", ast.Load()), [node.iter], [])
        return node


def evaluate(node: ast.expr, env: Mapping[str, Any], modules: Mapping[str, str]) -> Any:
    """Value of a pure expression over literals and the constants in `env`.

    `modules` maps the names of imported modules (`math`, `string`, `sys`) to what they stand for.
    """
    steps = 0

    def charge(n: int) -> None:
        nonlocal steps
        steps += max(n, 1)
        if steps > _MAX_STEPS:
            raise NotConstant

    def mul(a: Any, b: Any) -> Any:
        for seq, times in ((a, b), (b, a)):
            if isinstance(seq, (str, list, tuple)) and isinstance(times, int):
                charge(len(seq) * max(times, 0))
        return a * b

    def power(a: Any, b: Any) -> Any:
        if isinstance(b, int) and abs(b) > 4096:
            raise NotConstant
        return a**b

    def shift(a: Any, b: Any) -> Any:
        if b > 4096:
            raise NotConstant
        return a << b

    def iterate(xs: Any) -> Any:
        items = list(xs) if not isinstance(xs, range) else xs
        charge(len(items))
        return items

    def span(*args: int) -> range:
        r = range(*args)
        charge(len(r))
        return r

    names: dict[str, Any] = {**_FUNCTIONS, "range": span}
    names |= {"__mul": mul, "__pow": power, "__shl": shift, "__iter": iterate}
    names |= {k: _MODULES[v] for k, v in modules.items() if v in _MODULES}
    names |= {k: copy.deepcopy(v) for k, v in env.items()}
    bound = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and _is_store(n)}
    for n in ast.walk(node):
        if not isinstance(n, _NODES):
            raise NotConstant
        if isinstance(n, ast.Name) and n.id.startswith("__"):
            raise NotConstant
        if isinstance(n, ast.Name) and n.id not in names and n.id not in bound:
            if modules.get(n.id) != "sys":
                raise NotConstant
        if isinstance(n, ast.Attribute) and not _allowed_attribute(n, modules):
            raise NotConstant
    guarded = _Guard().visit(copy.deepcopy(node))
    # `sys.maxsize` is the only thing reachable through sys.
    guarded = _SysMaxsize(modules).visit(guarded)
    code = ast.fix_missing_locations(ast.Expression(guarded))
    try:
        value = eval(compile(code, "<constant>", "eval"), {"__builtins__": {}} | names)
    except Exception as exc:
        raise NotConstant from exc
    return value


def _is_store(n: ast.Name) -> bool:
    return isinstance(n.ctx, ast.Store)


def _allowed_attribute(node: ast.Attribute, modules: Mapping[str, str]) -> bool:
    if isinstance(node.value, ast.Name) and node.value.id in modules:
        module = modules[node.value.id]
        if module == "sys":
            return node.attr == "maxsize"
        return not node.attr.startswith("_") and (
            module == "math" or isinstance(getattr(string, node.attr, None), str)
        )
    return node.attr in _METHODS


class _SysMaxsize(ast.NodeTransformer):
    def __init__(self, modules: Mapping[str, str]) -> None:
        self.modules = modules

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and self.modules.get(node.value.id) == "sys":
            return ast.Constant(sys.maxsize)
        return node


def infer_type(value: Any) -> PyrsType | None:
    """Type of a constant without an annotation; None if its elements have no common type."""
    ty = _infer(value)
    return None if ty is None or has_unknown(ty) else ty


def _infer(value: Any) -> PyrsType | None:
    """Like `infer_type`, with UNKNOWN standing for the elements of empty containers."""
    scalars = {bool: Type.BOOL, int: Type.INT, float: Type.FLOAT, str: Type.STR}
    if type(value) in scalars:
        return scalars[type(value)]
    if type(value) is bytes:
        return BytesType(Type.INT)
    if type(value) is frozenset:
        common = _common(value)
        return None if common is None else FrozenSetType(common)
    if type(value) is tuple:
        elems = [_infer(v) for v in value]
        if not elems or None in elems:
            return None
        return TupleType(tuple(e for e in elems if e is not None))
    if type(value) in (list, set):
        elem = _common(value)
        if elem is None:
            return None
        return ListType(elem) if type(value) is list else SetType(elem)
    if type(value) is dict:
        key, val = _common(value), _common(value.values())
        return DictType(key, val) if key is not None and val is not None else None
    return None


def _common(values: Iterable[Any]) -> PyrsType | None:
    found: PyrsType = Type.UNKNOWN
    optional = False
    for v in values:
        if v is None:
            optional = True
            continue
        ty = _infer(v)
        merged = None if ty is None else _merge(found, ty)
        if merged is None:
            return None
        found = merged
    return OptionalType(found) if optional else found


def _merge(a: PyrsType, b: PyrsType) -> PyrsType | None:
    if a == b or b == Type.UNKNOWN:
        return a
    if a == Type.UNKNOWN:
        return b
    if isinstance(a, OptionalType) or isinstance(b, OptionalType):
        inner = _merge(
            a.inner if isinstance(a, OptionalType) else a,
            b.inner if isinstance(b, OptionalType) else b,
        )
        return None if inner is None else OptionalType(inner)
    if isinstance(a, (ListType, SetType)) and type(a) is type(b):
        elem = _merge(a.elem, b.elem)  # type: ignore[union-attr]
        return None if elem is None else type(a)(elem)
    if isinstance(a, DictType) and isinstance(b, DictType):
        key, val = _merge(a.key, b.key), _merge(a.value, b.value)
        return None if key is None or val is None else DictType(key, val)
    if isinstance(a, TupleType) and isinstance(b, TupleType) and len(a.elems) == len(b.elems):
        elems = [_merge(x, y) for x, y in zip(a.elems, b.elems, strict=True)]
        return None if None in elems else TupleType(tuple(e for e in elems if e is not None))
    return None


# Set while compiling for callers that expect the results of CPython: there, an `int` stays an
# `int` where a `float` is declared.
EXACT_NUMBERS: ContextVar[bool] = ContextVar("EXACT_NUMBERS", default=False)


def literal(value: Any, ty: PyrsType) -> Expr | None:
    """`value` as an expression of type `ty`, or None if it does not have that type."""
    if isinstance(ty, OptionalType):
        if value is None:
            return NoneExpr(ty=ty)
        inner = literal(value, ty.inner)
        return None if inner is None else SomeExpr(inner, ty)
    if ty == Type.FLOAT and type(value) is int and EXACT_NUMBERS.get():
        return None
    if ty == Type.FLOAT and type(value) in (int, float):
        return ConstExpr(float(value), Type.FLOAT)
    expected = {Type.BOOL: bool, Type.INT: int, Type.STR: str}
    if isinstance(ty, Type):
        if type(value) is not expected.get(ty) or (
            ty == Type.INT and not -(2**63) <= value < 2**63
        ):
            return None
        return ConstExpr(value, ty)
    if isinstance(ty, TupleType) and type(value) is tuple and len(value) == len(ty.elems):
        elems = [literal(v, t) for v, t in zip(value, ty.elems, strict=True)]
        return None if None in elems else TupleLitExpr(tuple(e for e in elems if e), ty)
    if isinstance(ty, BytesType) or type(value) is bytes:
        if ty != BytesType(Type.INT) or type(value) is not bytes:
            return None
        return ListLitExpr(tuple(ConstExpr(b, Type.INT) for b in value), ty)
    if isinstance(ty, (ListType, SetType)) and type(value) in (list, tuple, set, frozenset):
        kind = {FrozenSetType: frozenset, SetType: set}.get(type(ty))
        if (type(value) if type(value) in (set, frozenset) else None) is not kind:
            return None
        items = [literal(v, ty.elem) for v in value]
        if None in items:
            return None
        made = tuple(e for e in items if e)
        return ListLitExpr(made, ty) if isinstance(ty, ListType) else SetLitExpr(made, ty)
    if isinstance(ty, DictType) and type(value) is dict:
        keys = [literal(k, ty.key) for k in value]
        vals = [literal(v, ty.value) for v in value.values()]
        if None in keys or None in vals:
            return None
        return DictLitExpr(tuple(k for k in keys if k), tuple(v for v in vals if v), ty)
    return None


def item_count(value: Any) -> int:
    if isinstance(value, dict):
        return sum(1 + item_count(v) for v in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return sum(1 + item_count(v) for v in value)
    return 0


def is_small(value: Any) -> bool:
    return item_count(value) <= _MAX_ITEMS


# ---------------------------------------------------------------------------
# Read-only uses
# ---------------------------------------------------------------------------

_MUTATORS = frozenset(
    "append extend insert pop remove clear sort reverse add discard update setdefault popitem "
    "difference_update intersection_update symmetric_difference_update".split()
)
# Builtins that never keep a reference to their argument, or only to its elements.
_WHOLE = frozenset({"len", "str", "repr", "print", "bool"})
_ELEMENTS = frozenset(
    "sum min max sorted enumerate zip set list tuple dict any all reversed map filter "
    "iter next".split()
) - {"iter", "next"}


def is_immutable(ty: PyrsType) -> bool:
    if isinstance(ty, OptionalType):
        return is_immutable(ty.inner)
    if isinstance(ty, (VarTupleType, FrozenSetType)):
        return not is_mutable(ty)
    return isinstance(ty, Type) or isinstance(ty, TupleType) and all(map(is_immutable, ty.elems))


def _element(ty: PyrsType) -> PyrsType | None:
    if isinstance(ty, (ListType, SetType)):
        return ty.elem
    if isinstance(ty, DictType):
        return ty.value
    return None


def unsafe_use(
    tree: ast.AST, name: str, ty: PyrsType, hides: Callable[[ast.AST], bool]
) -> ast.expr | None:
    """First use of constant `name` in `tree` that could change it or keep a reference to it.

    `hides(node)` tells whether a function has a local variable of the same name.
    """
    if is_immutable(ty):
        return None
    parents: dict[ast.AST, ast.AST] = {}
    uses: list[ast.Name] = []
    todo = [tree]
    while todo:
        cur = todo.pop()
        if isinstance(cur, ast.Name) and cur.id == name:
            uses.append(cur)
        for child in ast.iter_child_nodes(cur):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and hides(child):
                continue
            parents[child] = cur
            todo.append(child)
    for use in uses:
        if not _is_read_only(use, ty, parents):
            return use
    return None


def _is_read_only(use: ast.expr, ty: PyrsType, parents: dict[ast.AST, ast.AST]) -> bool:
    node: ast.AST = use
    if isinstance(use, ast.Name) and not isinstance(use.ctx, ast.Load):
        return False
    while not is_immutable(ty):
        elem = _element(ty)
        plain = elem is not None and is_immutable(elem)
        parent = parents.get(node)
        if isinstance(parent, ast.Subscript) and parent.value is node:
            if not isinstance(parent.ctx, ast.Load):
                return False
            if isinstance(ty, TupleType):
                return False
            if not isinstance(parent.slice, ast.Slice):
                assert elem is not None
                ty = elem
            elif plain:
                return True
            node = parent
            continue
        if isinstance(parent, ast.Attribute):
            call = parents.get(parent)
            called = isinstance(call, ast.Call) and call.func is parent
            return called and parent.attr not in _MUTATORS and (plain or parent.attr == "keys")
        if isinstance(parent, (ast.Compare, ast.FormattedValue)):
            return True
        if isinstance(parent, (ast.If, ast.While, ast.IfExp)):
            return parent.test is node
        if isinstance(parent, ast.UnaryOp):
            return True
        if isinstance(parent, (ast.For, ast.comprehension)):
            return parent.iter is node and (plain or isinstance(ty, DictType))
        if isinstance(parent, (ast.Starred, ast.BinOp)):
            return plain
        if isinstance(parent, ast.Call) and node in parent.args:
            func = parent.func
            if isinstance(func, ast.Name):
                return func.id in _WHOLE or (plain and func.id in _ELEMENTS)
            return isinstance(func, ast.Attribute) and func.attr == "join"
        return False
    return True
