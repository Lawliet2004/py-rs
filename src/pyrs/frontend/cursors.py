"""Find variables that only look into other data, so that they can be references.

`node = self.head` followed by `node = node.next` would copy the rest of the list at every step
if `node` were a value. It can be a reference instead when `node` itself is never changed and
everything it is ever set to is part of data that stays put for the rest of the function.
"""

from __future__ import annotations

from collections.abc import Callable

from pyrs.ir import (
    ArrayType,
    AssignStmt,
    CallExpr,
    DequeType,
    DictType,
    Expr,
    FieldAccessExpr,
    FunctionIR,
    IfExpExpr,
    IndexExpr,
    ListType,
    NoneExpr,
    ParamMode,
    TupleType,
    UnionUnwrapExpr,
    UnwrapOptExpr,
    VarExpr,
    find_mutations,
    walk,
)

# Fields through which statements and expressions bind or change a variable by name.
_BINDERS = ("target", "targets", "key_target", "val_target", "name", "param")


def _roots(value: Expr) -> set[str] | None:
    """Variables that `value` refers into, or None if evaluating it builds something new."""
    if isinstance(value, NoneExpr):
        return set()
    if isinstance(value, IfExpExpr):
        body, orelse = _roots(value.body), _roots(value.orelse)
        return None if body is None or orelse is None else body | orelse
    while not isinstance(value, VarExpr):
        if isinstance(value, FieldAccessExpr) and not value.is_property:
            value = value.receiver
        elif isinstance(value, IndexExpr):
            value = value.value
            if isinstance(value.ty, DequeType) or not isinstance(
                value.ty, (ListType, DictType, TupleType)
            ):
                return None
        elif isinstance(value, (UnwrapOptExpr, UnionUnwrapExpr)):
            value = value.value
        else:
            return None
    return {value.name}


def find_cursors(
    fn: FunctionIR,
    modes: dict[str, ParamMode],
    call_modes: Callable[[CallExpr], tuple[ParamMode, ...]],
    moved: set[str],
) -> frozenset[str]:
    """Variables of `fn` that can be references, given what is known about the functions it calls.

    `moved` names the variables whose value is given away somewhere.
    """
    assigned: dict[str, list[AssignStmt]] = {}
    otherwise: set[str] = set()
    for n in walk(fn.body):
        if isinstance(n, AssignStmt):
            assigned.setdefault(n.target, []).append(n)
        elif not isinstance(n, VarExpr):
            for field in _BINDERS:
                bound = getattr(n, field, ())
                otherwise.update((bound,) if isinstance(bound, str) else bound or ())
    if not assigned:
        return frozenset()
    otherwise |= {
        m.root
        for m in find_mutations(fn.body, call_modes=call_modes, self_mut=lambda *_: False)
        if m.kind != "rebind"
    }
    params = {p.name for p in fn.params}
    top = {id(s) for s in fn.body}

    found: dict[str, set[str]] = {}
    for name, stmts in assigned.items():
        ty = stmts[0].target_ty
        if name in otherwise or ty.is_copy or any(isinstance(t, ArrayType) for t in walk(ty)):
            continue
        if name in moved and all(isinstance(s.value, (VarExpr, NoneExpr)) for s in stmts):
            continue  # another name for a value that is given away: move it along
        roots = [_roots(s.value) for s in stmts]
        if all(r is not None for r in roots) and not all(
            isinstance(s.value, NoneExpr) for s in stmts
        ):
            found[name] = set().union(*(r for r in roots if r is not None))

    def stays(name: str) -> bool:
        if name in found:
            return True
        if name in otherwise:
            return False
        if name in params:
            return name not in assigned and modes.get(name) == ParamMode.BORROW
        stmts = assigned.get(name, [])
        return len(stmts) == 1 and id(stmts[0]) in top and name not in moved

    while True:
        bad = {n for n, roots in found.items() if not all(stays(r) for r in roots)}
        # Without a borrowed parameter or a local to look into, there is nothing to gain.
        bad |= {n for n, roots in found.items() if not roots - {n} and n not in params}
        if not bad:
            return frozenset(found)
        for n in bad:
            del found[n]
