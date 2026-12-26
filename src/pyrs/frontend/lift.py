"""Turn methods into functions that take `self` as their first parameter.

Everything that is worked out for functions (which parameters are borrowed, changed in place or
given away, what shares objects with what, which calls are recursive) then holds for methods too.
The class keeps a stub per method, through which Python and the Rust traits reach the function.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import fields, is_dataclass, replace
from typing import Any

from pyrs.ir import (
    CallExpr,
    ClassType,
    FieldAccessExpr,
    FunctionIR,
    MethodCallExpr,
    ModuleIR,
    ParamIR,
    StaticMethodCallExpr,
)


def rewrite(node: Any, change: Callable[[Any], Any]) -> Any:
    """Apply `change` to every IR node in `node`, innermost first."""
    if isinstance(node, tuple):
        items = tuple(rewrite(n, change) for n in node)
        return node if all(a is b for a, b in zip(items, node, strict=True)) else items
    if not is_dataclass(node) or isinstance(node, type):
        return node
    changed = {}
    for f in fields(node):
        old = getattr(node, f.name)
        new = rewrite(old, change)
        if new is not old:
            changed[f.name] = new
    return change(replace(node, **changed) if changed else node)  # type: ignore[type-var]


def lift_methods(module: ModuleIR) -> ModuleIR:
    taken = {fn.name for fn in module.functions} | {c.name for c in module.classes}
    names: dict[tuple[str, str], str] = {}
    for cls in module.classes:
        for m in cls.methods:
            owner = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", cls.name).lower()
            name = f"{owner}_{m.name.strip('_')}"
            while name in taken:
                name += "_"
            taken.add(name)
            names[cls.name, m.name] = name
    if not names:
        return module

    def change(node: Any) -> Any:
        if isinstance(node, MethodCallExpr) and isinstance(node.receiver.ty, ClassType):
            name = names.get((node.receiver.ty.name, node.method))
            if name is not None:
                return CallExpr(name, (node.receiver, *node.args), node.ty)
        elif isinstance(node, StaticMethodCallExpr):
            return CallExpr(names[node.class_name, node.method], node.args, node.ty)
        elif isinstance(node, FieldAccessExpr) and node.is_property:
            assert isinstance(node.receiver.ty, ClassType)
            name = names[node.receiver.ty.name, node.field_name]
            return CallExpr(name, (node.receiver,), node.ty)
        return node

    functions = [replace(fn, body=rewrite(fn.body, change)) for fn in module.functions]
    classes = []
    for cls in module.classes:
        stubs = []
        for m in cls.methods:
            own: tuple[ParamIR, ...] = m.params
            if m.kind != "staticmethod":
                ty = ClassType(cls.name, cls.frozen, cls.hashable, cls.ordered)
                own = (ParamIR("self", ty), *own)
            functions.append(
                FunctionIR(
                    name=names[cls.name, m.name],
                    params=own,
                    return_ty=m.return_ty,
                    body=rewrite(m.body, change),
                    checked_overflow=m.checked_overflow,
                    is_private=True,
                    method=f"{cls.name}.{m.name}",
                    from_python=cls.exported,
                )
            )
            stubs.append(replace(m, body=(), function=names[cls.name, m.name]))
        classes.append(replace(cls, methods=tuple(stubs)))
    return replace(module, functions=tuple(functions), classes=tuple(classes))
