"""Functions whose result takes the place of an argument: `node.left = insert(node.left, x)`.

Handing the subtree over and back would copy it, or hide the change from other references. For
such calls the function is compiled a second time, with the argument as a place to update: every
`return value` stores the value there, and `return node` does nothing.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from pyrs.frontend.lift import rewrite
from pyrs.ir import (
    AssignStmt,
    BinOpExpr,
    CallExpr,
    ClassType,
    ConstExpr,
    Expr,
    ExprStmt,
    FieldAccessExpr,
    FieldAssignStmt,
    FunctionIR,
    ModuleIR,
    OptionalType,
    PlaceAssignStmt,
    PyrsType,
    ReplaceStmt,
    ReturnStmt,
    SomeExpr,
    Stmt,
    TryStmt,
    Type,
    UnwrapOptExpr,
    VarExpr,
    find_mutations,
    place_root,
    walk,
)


def _is_tree(ty: PyrsType) -> bool:
    return isinstance(ty.inner if isinstance(ty, OptionalType) else ty, ClassType)


def _same_place(a: Expr, b: Expr) -> bool:
    if isinstance(a, VarExpr) and isinstance(b, VarExpr):
        return a.name == b.name
    if isinstance(a, FieldAccessExpr) and isinstance(b, FieldAccessExpr):
        return a.field_name == b.field_name and _same_place(a.receiver, b.receiver)
    if isinstance(a, UnwrapOptExpr) and isinstance(b, UnwrapOptExpr):
        return _same_place(a.value, b.value)
    return False


def _assigned_place(stmt: Stmt) -> tuple[Expr, Expr] | None:
    """(place, value) of an assignment to a variable or attribute."""
    if isinstance(stmt, AssignStmt) and not stmt.is_declaration:
        return VarExpr(stmt.target, stmt.target_ty), stmt.value
    if isinstance(stmt, FieldAssignStmt):
        for n in walk(stmt.value):
            if (
                isinstance(n, FieldAccessExpr)
                and n.field_name == stmt.field_name
                and isinstance(n.receiver, VarExpr)
                and n.receiver.name == stmt.target
            ):
                return n, stmt.value
    if isinstance(stmt, PlaceAssignStmt) and isinstance(stmt.place, FieldAccessExpr):
        return stmt.place, stmt.value
    return None


def _reads_scalars(arg: Expr) -> bool:
    """Arguments such as `node.key + 1`, which may be read before or after the others."""
    kinds = (VarExpr, ConstExpr, FieldAccessExpr, UnwrapOptExpr, BinOpExpr)
    return arg.ty in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR) and all(
        isinstance(n, kinds) for n in walk(arg) if hasattr(n, "ty")
    )


def updated_argument(stmt: Stmt) -> tuple[CallExpr, int] | None:
    """The call in `place = f(..., place, ...)`, and which argument the result replaces."""
    found = _assigned_place(stmt)
    if found is None:
        return None
    place, value = found
    call = value.value if isinstance(value, SomeExpr) else value
    if not isinstance(call, CallExpr) or call.is_builtin or not _is_tree(call.ty):
        return None
    root = place_root(place)
    matches = []
    for i, arg in enumerate(call.args):
        plain = arg
        if isinstance(arg, UnwrapOptExpr) and isinstance(value, SomeExpr):
            plain = arg.value
        if _same_place(plain, place):
            matches.append(i)
    if len(matches) != 1:
        return None
    for i, arg in enumerate(call.args):
        if i != matches[0] and any(isinstance(n, VarExpr) and n.name == root for n in walk(arg)):
            if not _reads_scalars(arg):
                return None
    return call, matches[0]


def _is_param(expr: Expr | None, name: str) -> bool:
    while isinstance(expr, (SomeExpr, UnwrapOptExpr)):
        expr = expr.value
    return isinstance(expr, VarExpr) and expr.name == name


def _updating_version(fn: FunctionIR, index: int) -> FunctionIR | None:
    param = fn.params[index]
    name, ty = param.name, param.ty
    if not _is_tree(ty) or ty not in (fn.return_ty, OptionalType(fn.return_ty)):
        return None
    if any(isinstance(n, TryStmt) for n in walk(fn.body)) or fn.cached:
        return None
    if any(
        m.root == name and m.kind == "rebind"
        for m in find_mutations(fn.body, call_modes=lambda _: (), self_mut=lambda *_: False)
    ):
        return None

    possible = True

    def only_read(value: Expr) -> bool:
        """Whether `name` only occurs as the start of a longer place, as in `name.left`."""
        whole = value.value if isinstance(value, SomeExpr) else value
        if isinstance(whole, VarExpr) and whole.name in {p.name for p in fn.params}:
            return False  # the result is one of several arguments
        parts = [n for n in walk(value) if isinstance(n, VarExpr) and n.name == name]
        starts = 0
        for n in walk(value):
            inner = n.receiver if isinstance(n, FieldAccessExpr) else None
            starts += _is_param(inner, name)
        return len(parts) == starts

    def change(node: Any) -> Any:
        nonlocal possible
        if isinstance(node, tuple) and any(isinstance(s, ReturnStmt) for s in node):
            out: list[Any] = []
            for s in node:
                if not isinstance(s, ReturnStmt) or s.value is None:
                    out.append(s)
                    continue
                if not _is_param(s.value, name):
                    possible = possible and only_read(s.value)
                    value = s.value if s.value.ty == ty else SomeExpr(s.value, ty)
                    out.append(ReplaceStmt(name, ty, value))
                out.append(ReturnStmt(None))
            return tuple(out)
        return node

    body = _rewrite_blocks(fn.body, change)
    if not possible:
        return None
    return replace(
        fn,
        name=f"{fn.name}__update{index or ''}",
        body=body,
        return_ty=Type.VOID,
        is_private=True,
        from_python=False,
        method=None,
    )


def _rewrite_blocks(body: tuple[Any, ...], change: Any) -> tuple[Any, ...]:
    """Apply `change` to `body` and every block nested in it."""
    out = []
    for stmt in body:
        nested = {
            part: _rewrite_blocks(getattr(stmt, part), change)
            for part in ("body", "orelse", "finalbody")
            if getattr(stmt, part, None)
        }
        if isinstance(stmt, TryStmt):
            nested["handlers"] = tuple(
                replace(h, body=_rewrite_blocks(h.body, change)) for h in stmt.handlers
            )
        out.append(replace(stmt, **nested) if nested else stmt)
    done: tuple[Any, ...] = change(tuple(out))
    return done


def drop_unused_self(module: ModuleIR) -> ModuleIR:
    """Helper methods that never look at `self` do not need it, which leaves its fields free."""
    methods = {f.name: f for f in module.functions if f.params and f.params[0].name == "self"}
    calls = [
        n
        for f in module.functions
        for n in walk(f.body)
        if isinstance(n, CallExpr) and n.func_name in methods
    ]
    unused = {
        name
        for name in methods
        if all(isinstance(c.args[0], VarExpr) for c in calls if c.func_name == name)
    }
    while True:
        needed = set()
        for name in unused:
            seen = sum(
                isinstance(n, VarExpr) and n.name == "self" for n in walk(methods[name].body)
            )
            passed = sum(
                isinstance(n, CallExpr)
                and n.func_name in unused
                and isinstance(n.args[0], VarExpr)
                and n.args[0].name == "self"
                for n in walk(methods[name].body)
            )
            others = any(
                getattr(n, "target", None) == "self" or getattr(n, "name", None) == "self"
                for n in walk(methods[name].body)
                if not isinstance(n, VarExpr)
            )
            if seen != passed or others:
                needed.add(name)
        if not needed:
            break
        unused -= needed
    if not unused:
        return module

    def change(node: Any) -> Any:
        if isinstance(node, CallExpr) and node.func_name in unused:
            return replace(node, args=node.args[1:])
        return node

    functions = []
    for f in module.functions:
        f = replace(f, body=rewrite(f.body, change))
        functions.append(replace(f, params=f.params[1:]) if f.name in unused else f)
    return replace(module, functions=tuple(functions))


class NotUpdatable(Exception):
    """A function whose argument is also given away, so that it cannot be updated in place."""


def update_in_place(module: ModuleIR, without: frozenset[str] = frozenset()) -> ModuleIR:
    """Use an updating version of the called function wherever a call allows it."""
    excluded = without | {c.init for c in module.classes}
    functions = {f.name: f for f in module.functions if f.name not in excluded}
    made: dict[tuple[str, int], FunctionIR | None] = {}

    def change(owner: FunctionIR) -> Any:
        params = {p.name for p in owner.params}

        def statement(block: tuple[Any, ...]) -> tuple[Any, ...]:
            out = []
            for stmt in block:
                found = updated_argument(stmt)
                if found is None or (isinstance(stmt, AssignStmt) and stmt.target in params):
                    out.append(stmt)
                    continue
                call, index = found
                key = (call.func_name, index)
                if key not in made and call.func_name in functions:
                    made[key] = _updating_version(functions[call.func_name], index)
                version = made.get(key)
                if version is None:
                    out.append(stmt)
                    continue
                out.append(ExprStmt(CallExpr(version.name, call.args, Type.VOID)))
            return tuple(out)

        return statement

    bodies = {f.name: _rewrite_blocks(f.body, change(f)) for f in module.functions}
    versions: list[FunctionIR] = []
    done: set[tuple[str, int]] = set()
    while True:
        todo = [k for k, v in made.items() if v is not None and k not in done]
        if not todo:
            break
        for key in todo:
            done.add(key)
            version = made[key]
            assert version is not None
            versions.append(replace(version, body=_rewrite_blocks(version.body, change(version))))
    if not versions:
        return module
    replaced = {name for name, _ in done}
    kept = [
        replace(f, body=bodies[f.name])
        for f in module.functions
        if not (
            f.name in replaced
            and f.is_private
            and f.method is None
            and not _called_elsewhere(f.name, bodies, versions)
        )
    ]
    return replace(module, functions=(*kept, *versions))


def _called_elsewhere(
    name: str, bodies: dict[str, tuple[Any, ...]], versions: list[FunctionIR]
) -> bool:
    others = [b for n, b in bodies.items() if n != name] + [v.body for v in versions]
    return any(
        isinstance(n, CallExpr) and n.func_name == name for body in others for n in walk(body)
    )
