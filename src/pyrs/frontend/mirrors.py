"""Classes whose objects stay Python's own when they go to and from compiled functions.

`accelerate()` and `@rust` compile functions, not the classes of the module. Compiled code works
with a struct that has the same fields. At the boundary, the fields of an object are read, an
object that the function made becomes an instance of the Python class, and an object that came from
Python and is given back is that very object.

A function may also assign to the fields of an argument. The fields that compiled code assigns
somewhere are written back into the same Python object.
"""

from __future__ import annotations

from dataclasses import replace

from pyrs.ir import (
    ArrayType,
    CallExpr,
    ClassIR,
    ClassType,
    DequeType,
    DictType,
    FieldAccessExpr,
    FieldAssignStmt,
    FunctionIR,
    IndexFieldAssignStmt,
    ListType,
    MethodCallExpr,
    ModuleIR,
    PlaceAssignStmt,
    PyrsType,
    SetType,
    contains_any,
    is_mutable,
    walk,
)

_CONTAINERS = (ListType, DictType, SetType, ArrayType)


def classes_in(ty: object, classes: dict[str, ClassIR]) -> set[str]:
    """Classes whose objects a value of this type can hold, at any depth."""
    found: set[str] = set()
    todo: list[object] = [ty]
    while todo:
        for t in walk(todo.pop()):
            if isinstance(t, ClassType) and t.name in classes and t.name not in found:
                found.add(t.name)
                todo += [f.ty for f in classes[t.name].fields]
    return found


def mark_mirrors(
    classes: list[ClassIR],
    functions: list[FunctionIR],
    homes: dict[str, tuple[str, str]],
) -> list[ClassIR]:
    """Leave the classes in `homes` (their module and name there) to Python where possible."""
    by_name = {c.name: c for c in classes}
    public = [f for f in functions if not f.is_private]
    used: set[str] = set()
    kept: set[str] = set()
    for fn in public:
        given = set().union(*(classes_in(p.ty, by_name) for p in fn.params))
        made = classes_in(fn.return_ty, by_name)
        used |= given | made
        kept |= given & made

    def is_readable(cls: ClassIR) -> bool:
        return not any(
            f.name.startswith("__") or any(isinstance(t, DequeType) for t in walk(f.ty))
            for f in cls.fields
        )

    readable = {n for n in used & homes.keys() if is_readable(by_name[n])}
    # An object cannot be read if one of its parts cannot.
    readable = {
        n for n in readable if all(classes_in(f.ty, by_name) <= readable for f in by_name[n].fields)
    }
    return [
        replace(
            c, exported=False, home=homes[c.name], keeps_origin=c.name in kept and not c.members
        )
        if c.name in readable
        else c
        for c in classes
    ]


def is_recursive(cls: ClassIR, classes: dict[str, ClassIR]) -> bool:
    """Whether an object can hold others of its own class."""
    return any(cls.name in classes_in(f.ty, classes) for f in cls.fields)


def _changed_fields(functions: tuple[FunctionIR, ...]) -> tuple[set[str], set[str]]:
    """Names of fields that get another value somewhere, and of those changed in place."""
    assigned: set[str] = set()
    inside: set[str] = set()

    def through(place: object) -> None:
        inside.update(n.field_name for n in walk(place) if isinstance(n, FieldAccessExpr))

    for n in walk(tuple(f.body for f in functions)):
        if isinstance(n, FieldAssignStmt):
            assigned.add(n.field_name)
        elif isinstance(n, IndexFieldAssignStmt):
            assigned.add(n.field_name)
        elif isinstance(n, PlaceAssignStmt):
            if isinstance(n.place, FieldAccessExpr):
                assigned.add(n.place.field_name)
                through(n.place.receiver)
            else:
                through(n.place.value)
        elif isinstance(n, MethodCallExpr):
            through(n.receiver)
        elif isinstance(n, CallExpr) and not n.is_builtin:
            for a in n.args:
                through(a)
    return assigned, inside


def written_fields(cls: ClassIR, module: ModuleIR) -> tuple[str, ...] | None:
    """The fields to write back into a changed object, or None if that is not possible.

    Values that cannot change are written. A container or another object would be replaced by a
    copy, so none of those may change.
    """
    if cls.home is None or cls.frozen or cls.members or cls.like_tuple:
        return None
    if any(m.name.startswith("__set_") for m in cls.methods):
        return None
    assigned, inside = _changed_fields(module.functions)
    written: list[str] = []
    for f in cls.fields:
        if not is_mutable(f.ty):
            if f.name in assigned:
                written.append(f.name)
        elif f.name in assigned | inside:
            return None
    return tuple(written)


def mirrored(ty: PyrsType, module: ModuleIR) -> ClassIR | None:
    """The class of an object, or of the objects in a list, that stays Python's own."""
    inner = ty.elem if type(ty) is ListType else ty
    if not isinstance(inner, ClassType):
        return None
    return next((c for c in module.classes if c.name == inner.name and c.home), None)


def is_writable_object(ty: PyrsType, module: ModuleIR) -> bool:
    """An argument whose objects a public function can change."""
    cls = mirrored(ty, module)
    return cls is not None and written_fields(cls, module) is not None


def holds_containers(ty: PyrsType, module: ModuleIR) -> bool:
    """Whether objects in a value have lists or the like, which other arguments could share."""
    if contains_any(ty):
        return True
    by_name = {c.name: c for c in module.classes if c.home is not None}
    return any(
        contains_any(f.ty) or any(isinstance(t, _CONTAINERS) for t in walk(f.ty))
        for n in classes_in(ty, by_name)
        for f in by_name[n].fields
    )
