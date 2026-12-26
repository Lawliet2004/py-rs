"""Which fields of an object a compiled function reads, replaces and changes.

A method takes its whole object, but usually touches a few fields only. Knowing them allows
`for x in self.items: self.handle(x)` and `self.update(self.items)` as long as the method leaves
`items` alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pyrs.ir import (
    CallExpr,
    ClassType,
    ConstExpr,
    DequeType,
    DictType,
    Expr,
    FieldAccessExpr,
    FieldAssignStmt,
    FunctionIR,
    IndexExpr,
    ListType,
    MethodCallExpr,
    Mutation,
    OptionalType,
    ParamMode,
    PlaceAssignStmt,
    PyrsType,
    SetType,
    Type,
    UnionUnwrapExpr,
    UnwrapOptExpr,
    VarExpr,
    find_mutations,
    place_root,
    walk,
)

CallModes = Callable[[CallExpr], tuple[ParamMode, ...]]
Fields = frozenset[str] | None  # None: any of them


@dataclass(frozen=True)
class FieldEffects:
    reads: Fields = frozenset()
    replaces: Fields = frozenset()  # hold another object afterwards
    changes: Fields = frozenset()  # hold the same object, changed in place

    def touches(self, field: str) -> bool:
        return any(f is None or field in f for f in (self.reads, self.replaces, self.changes))

    def __or__(self, other: FieldEffects) -> FieldEffects:
        return FieldEffects(
            _union(self.reads, other.reads),
            _union(self.replaces, other.replaces),
            _union(self.changes, other.changes),
        )


ANYTHING = FieldEffects(None, None, None)
Effects = dict[tuple[str, int], FieldEffects]  # by function and position of the parameter


def _union(a: Fields, b: Fields) -> Fields:
    return None if a is None or b is None else a | b


def root_field(place: Expr) -> tuple[str, str | None] | None:
    """The variable a place is in, and which of its fields; None for the variable as a whole."""
    field: str | None = None
    while not isinstance(place, VarExpr):
        if isinstance(place, FieldAccessExpr) and not place.is_property:
            field, place = place.field_name, place.receiver
        elif isinstance(place, IndexExpr):
            field, place = None, place.value
        elif isinstance(place, (UnwrapOptExpr, UnionUnwrapExpr)):
            place = place.value
        else:
            return None
    return place.name, field


def _is_whole(place: Expr) -> bool:
    while isinstance(place, (UnwrapOptExpr, UnionUnwrapExpr)):
        place = place.value
    return isinstance(place, VarExpr)


def _holds_fields(ty: PyrsType) -> bool:
    return isinstance(ty.inner if isinstance(ty, OptionalType) else ty, ClassType)


def _direct(name: str, effects: Effects, fn: FunctionIR, call_modes: CallModes) -> FieldEffects:
    """Effects of `fn` on its parameter `name`, given what is known about the called functions."""
    found = FieldEffects()
    passed: set[int] = set()  # uses of the variable that are accounted for elsewhere
    for n in walk(fn.body):
        if isinstance(n, FieldAccessExpr) and not n.is_property and _is_whole(n.receiver):
            place = root_field(n)
            if place is not None and place[0] == name:
                found |= FieldEffects(reads=frozenset((n.field_name,)))
                passed |= {id(m) for m in walk(n.receiver)}
        elif isinstance(n, CallExpr) and not n.is_builtin:
            for i, a in enumerate(n.args):
                if isinstance(a, VarExpr) and a.name == name:
                    inner = effects.get((n.func_name, i))
                    if inner is not None:
                        found |= inner
                        passed.add(id(a))
    uses = (n for n in walk(fn.body) if isinstance(n, VarExpr) and n.name == name)
    if any(id(n) not in passed for n in uses):
        found |= FieldEffects(reads=None)
    for m in find_mutations(fn.body, call_modes=call_modes, self_mut=lambda *_: True):
        if m.root == name:
            found |= _of_mutation(m, name)
    return found


def _of_mutation(m: Mutation, name: str) -> FieldEffects:
    n = m.node
    everything = FieldEffects(replaces=None, changes=None)
    if isinstance(n, FieldAssignStmt):
        return FieldEffects(replaces=frozenset((n.field_name,)))
    if isinstance(n, PlaceAssignStmt):
        place = root_field(n.place)
        if place is None or place[1] is None:
            return everything
        field = frozenset((place[1],))
        exact = isinstance(n.place, FieldAccessExpr) and _is_whole(n.place.receiver)
        return FieldEffects(replaces=field) if exact else FieldEffects(changes=field)
    changed: list[Expr] = []
    if isinstance(n, MethodCallExpr) and not isinstance(n.receiver.ty, ClassType):
        changed = [n.receiver]
    elif isinstance(n, CallExpr):
        # Passing the whole variable has been counted already.
        changed = [a for a in n.args if not (isinstance(a, VarExpr) and a.name == name)]
        changed = [a for a in changed if (root_field(a) or ("",))[0] == name]
        if not changed:
            return FieldEffects()
    found = FieldEffects()
    for place in changed:
        at = root_field(place)
        if at is None or at[1] is None:
            return everything
        found |= FieldEffects(changes=frozenset((at[1],)))
    return found if changed else everything


def field_effects(functions: tuple[FunctionIR, ...], call_modes: CallModes) -> Effects:
    known: Effects = {
        (fn.name, i): FieldEffects()
        for fn in functions
        for i, p in enumerate(fn.params)
        if _holds_fields(p.ty)
    }
    by_name = {fn.name: fn for fn in functions}
    while True:
        updated = {
            (name, i): _direct(by_name[name].params[i].name, known, by_name[name], call_modes)
            for name, i in known
        }
        if updated == known:
            return known
        known = updated


def can_be_taken(ty: PyrsType) -> bool:
    """Whether a field can be left empty while a call uses its value."""
    return ty == Type.STR or isinstance(ty, (ListType, DictType, SetType, DequeType, OptionalType))


def _may_read(expr: Expr, root: str, field: str | None) -> bool:
    """Whether evaluating or using `expr` involves the given field of a variable."""
    at = root_field(expr)
    if at is not None and at[0] == root and at[1] not in (None, field):
        expr = expr.index if isinstance(expr, IndexExpr) else ConstExpr(0, Type.INT)
    return any(isinstance(n, VarExpr) and n.name == root for n in walk(expr))


def are_apart(call: CallExpr, i: int, j: int, effects: Effects) -> bool:
    """Whether two arguments are separate parts of one variable for the called function."""
    a, b = root_field(call.args[i]), root_field(call.args[j])
    if a is None or b is None or a[0] != b[0]:
        return False
    if a[1] is not None and b[1] is not None:
        return a[1] != b[1]
    for (whole, k), (part, m) in (((a, i), (b, j)), ((b, j), (a, i))):
        arg = call.args[m]
        if whole[1] is None and part[1] is not None and isinstance(call.args[k], VarExpr):
            return (
                isinstance(arg, FieldAccessExpr)
                and isinstance(arg.receiver, VarExpr)
                and not arg.is_boxed
                and can_be_taken(arg.ty)
                and not any(
                    _may_read(other, *part)
                    for n, other in enumerate(call.args)
                    if n not in (i, j) and not other.ty.is_copy  # those are computed first
                )
                and not effects.get((call.func_name, k), ANYTHING).touches(part[1])
            )
    return False


def _field_below(owner: Expr, place: Expr) -> tuple[str, bool] | None:
    """The field of `owner` that `place` is in, and whether it is that field exactly."""
    exact = True
    while True:
        while isinstance(place, (UnwrapOptExpr, UnionUnwrapExpr)):
            place = place.value
        if isinstance(place, FieldAccessExpr):
            above = place.receiver
            while above != owner and isinstance(above, (UnwrapOptExpr, UnionUnwrapExpr)):
                above = above.value
            if above == owner:
                return place.field_name, exact
            place = place.receiver
        elif isinstance(place, IndexExpr):
            place = place.value
        else:
            return None
        exact = False


def _call_changes(
    call: CallExpr, place: Expr, at: tuple[str, str], call_modes: CallModes, effects: Effects
) -> IterationChanges:
    """How a call affects the list in a field of a variable that is passed to it."""
    replaced = in_place = False
    for i, (arg, mode) in enumerate(zip(call.args, call_modes(call), strict=False)):
        part = root_field(arg)
        if mode != ParamMode.BORROW_MUT or part is None or part[0] != at[0]:
            continue
        inside = _field_below(arg, place)
        if inside is not None:
            field, exact = inside
            known = effects.get((call.func_name, i), ANYTHING)
            swapped = known.replaces is None or field in known.replaces
            changed = known.changes is None or field in known.changes
            replaced |= swapped or (changed and not exact)
            in_place |= changed or (swapped and not exact)
        elif part[1] in (None, at[1]):
            replaced |= arg != place
            in_place = True
    return IterationChanges(replaced, in_place)


@dataclass(frozen=True)
class IterationChanges:
    """How a loop body affects the list it iterates over."""

    replaced: bool  # the place may hold a different list afterwards
    in_place: bool  # the iterated list itself may change


def iteration_changes(
    body: object,
    place: Expr,
    *,
    call_modes: Callable[[CallExpr], tuple[ParamMode, ...]],
    self_mut: Callable[[str, str], bool],
    effects: Effects,
) -> IterationChanges:
    root = place_root(place)
    while isinstance(place, (UnwrapOptExpr, UnionUnwrapExpr)):
        place = place.value
    replaced = in_place = False
    if root is None:
        return IterationChanges(False, False)
    at = root_field(place)
    owner = place.value if isinstance(place, IndexExpr) else getattr(place, "receiver", None)
    for m in find_mutations(body, call_modes=call_modes, self_mut=self_mut):
        if m.root != root:
            continue
        if isinstance(place, VarExpr):
            replaced |= m.kind == "rebind"
            in_place |= m.kind != "rebind"
        elif m.kind == "rebind":
            replaced = True
        elif (
            isinstance(place, FieldAccessExpr)
            and isinstance(m.node, FieldAssignStmt)
            and m.node.field_name != place.field_name
        ):
            continue
        elif isinstance(m.node, CallExpr) and at is not None and at[1] is not None:
            found = _call_changes(m.node, place, (at[0], at[1]), call_modes, effects)
            replaced |= found.replaced
            in_place |= found.in_place
        elif m.kind == "call" or not isinstance(owner, VarExpr):
            replaced = in_place = True
        elif isinstance(owner.ty, ClassType) and not m.deep and isinstance(m.node, MethodCallExpr):
            replaced = in_place = True  # a method of the owner may do anything to its fields
        else:
            replaced |= not m.deep
            in_place |= m.deep
    return IterationChanges(replaced, in_place)
