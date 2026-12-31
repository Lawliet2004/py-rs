"""Containers that a public function changes in place.

The wrapper around such a function copies the container out of Python, lets compiled code change
the copy, and writes the result back into the same Python object. That is only faithful when the
elements are immutable, or when a list of lists keeps its rows and changes only what they hold.
"""

from __future__ import annotations

from collections.abc import Callable

from pyrs.frontend.constants import is_immutable
from pyrs.ir import (
    ArrayType,
    CallExpr,
    DictType,
    ExceptHandlerIR,
    ForDictItemsStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForRangeStmt,
    ForZipStmt,
    FunctionIR,
    ListType,
    ParamMode,
    PyrsType,
    ReturnStmt,
    SetType,
    VarExpr,
    find_mutations,
    walk,
)

CallModes = Callable[[CallExpr], tuple[ParamMode, ...]]


def is_writable(ty: PyrsType) -> bool:
    """Containers that can be written back as a whole."""
    if isinstance(ty, (ListType, SetType)):
        return is_immutable(ty.elem)
    return isinstance(ty, DictType) and is_immutable(ty.key) and is_immutable(ty.value)


def is_rows(ty: PyrsType) -> bool:
    return isinstance(ty, ListType) and isinstance(ty.elem, ListType) and is_immutable(ty.elem.elem)


def fixed_params(fn: FunctionIR, objects: Callable[[PyrsType], bool]) -> frozenset[str]:
    """Parameters that always name the object the caller passed, if it can be written back.

    `objects` tells whether that is so for the objects of a class.
    """
    names = {
        p.name
        for p in fn.params
        if is_writable(p.ty) or is_rows(p.ty) or isinstance(p.ty, ArrayType) or objects(p.ty)
    }
    for m in find_mutations(fn.body, call_modes=lambda _: (), self_mut=lambda *_: False):
        if m.kind == "rebind":
            names.discard(m.root)
    for n in walk(fn.body):
        if isinstance(n, (ForRangeStmt, ForEachStmt)):
            names.discard(n.target)
        elif isinstance(n, ForEnumerateStmt):
            names -= {n.idx_target, n.val_target}
        elif isinstance(n, ForDictItemsStmt):
            names -= {n.key_target, n.val_target}
        elif isinstance(n, ForZipStmt):
            names -= set(n.targets)
        elif isinstance(n, ExceptHandlerIR) and n.bind_name is not None:
            names.discard(n.bind_name)
    return frozenset(names)


def reshaped_params(
    functions: tuple[FunctionIR, ...], call_modes: CallModes
) -> set[tuple[str, str]]:
    """(function, parameter) pairs where the outer list itself gains, loses or swaps elements."""
    params = {f.name: [p.name for p in f.params] for f in functions}
    found: set[tuple[str, str]] = set()
    while True:
        size = len(found)
        for fn in functions:
            own = set(params[fn.name])
            for m in find_mutations(fn.body, call_modes=call_modes, self_mut=lambda *_: True):
                if m.root in own and m.kind != "call" and not m.deep:
                    found.add((fn.name, m.root))
            for n in walk(fn.body):
                if isinstance(n, CallExpr) and n.func_name in params:
                    for arg, name in zip(n.args, params[n.func_name], strict=False):
                        if isinstance(arg, VarExpr) and (n.func_name, name) in found:
                            if arg.name in own:
                                found.add((fn.name, arg.name))
        if len(found) == size:
            return found


def returned_param(fn: FunctionIR) -> str | None:
    """The changed parameter that every `return` gives back, if there is one."""
    names = {n.gives_param for n in walk(fn.body) if isinstance(n, ReturnStmt)}
    return names.pop() if len(names) == 1 else None
