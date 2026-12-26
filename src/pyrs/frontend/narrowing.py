"""Flow-sensitive type narrowing helpers.

Facts are kept per place: a variable (`node`) or a field reached from one (`node.left`). A field
fact ends when the variable is rebound or when something that may assign the field runs.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping

from pyrs.frontend.classes import SETTER_PREFIX
from pyrs.frontend.generic_classes import GenericClass
from pyrs.frontend.types import (
    TYPE_MAP,
)
from pyrs.ir import (
    ClassType,
    OptionalType,
    PyrsType,
    Type,
    UnionType,
)


def place_key(node: ast.AST) -> str | None:
    """`a.b.c` for a variable or a field reached from one."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = place_key(node.value)
        return None if owner is None else f"{owner}.{node.attr}"
    return None


def assigned_attributes(functions: Iterable[ast.FunctionDef]) -> dict[str, frozenset[str]]:
    """For each function or method name, the attributes that calling it may assign."""
    own: dict[str, set[str]] = {}
    uses: dict[str, set[str]] = {}
    for func in functions:
        stored = own.setdefault(func.name, set())
        used = uses.setdefault(func.name, set())
        for n in ast.walk(func):
            if isinstance(n, ast.Attribute):
                (used if isinstance(n.ctx, ast.Load) else stored).add(n.attr)
                used.add(SETTER_PREFIX + n.attr)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                used.add(n.id)
    changed = True
    while changed:
        changed = False
        for name, stored in own.items():
            size = len(stored)
            for other in uses[name] & own.keys():
                stored |= own[other]
            changed |= len(stored) != size
    return {name: frozenset(stored) for name, stored in own.items() if stored}


def _member_test(test: ast.expr) -> tuple[ast.expr, frozenset[str]] | None:
    """The place and the enum members of `x == Color.RED or x == Color.BLUE`, in the form that
    plain_classes.py gives them."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        parts = [_member_test(v) for v in test.values]
        if None in parts or len({ast.dump(p[0]) for p in parts if p is not None}) != 1:
            return None
        found = [p for p in parts if p is not None]
        return found[0][0], frozenset().union(*(p[1] for p in found))
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
        return None
    member = test.comparators[0]
    if (
        isinstance(test.ops[0], ast.Eq)
        and isinstance(member, ast.Call)
        and len(member.args) == 2
        and all(isinstance(a, ast.Constant) for a in member.args)
    ):
        return test.left, frozenset((ast.dump(member),))
    return None


class _NarrowingMixin:
    """Flow-sensitive type narrowing helpers."""

    narrowed: dict[str, PyrsType]
    attribute_writes: Mapping[str, frozenset[str]]

    def _declared_type(self, node: ast.AST) -> PyrsType | None:
        """Type of a variable or field before narrowing, if `node` is one."""
        if isinstance(node, ast.Name):
            return self.var_types.get(node.id)
        if not isinstance(node, ast.Attribute):
            return None
        owner = self._declared_type(node.value)
        if isinstance(owner, OptionalType):
            owner = owner.inner
        if isinstance(owner, UnionType):
            key = place_key(node.value)
            owner = self.narrowed.get(key, owner) if key is not None else owner
        if not isinstance(owner, ClassType) or owner.name not in self.module_classes:
            return None
        field = self.module_classes[owner.name].field_by_name(node.attr)
        return None if field is None else field.ty

    def _facts(self, test: ast.expr) -> tuple[dict[str, PyrsType], dict[str, PyrsType]]:
        """Types that places are known to have when `test` is (true, false)."""
        if isinstance(test, ast.BoolOp):
            is_and = isinstance(test.op, ast.And)
            known: dict[str, PyrsType] = {}
            saved = dict(self.narrowed)
            for value in test.values:  # each operand is evaluated knowing the ones before it
                facts = self._facts(value)[0 if is_and else 1]
                known |= facts
                self.narrowed.update(facts)
            self.narrowed = saved
            return (known, {}) if is_and else ({}, known)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            when_true, when_false = self._facts(test.operand)
            return when_false, when_true
        if isinstance(test, ast.NamedExpr):
            return self._facts(test.target)
        if isinstance(test, ast.Call):
            return self._isinstance_facts(test)
        if isinstance(test, ast.Compare):
            if len(test.ops) != 1:
                return {}, {}
            op, left, right = test.ops[0], test.left, test.comparators[0]
            if isinstance(left, ast.Constant):
                left, right = right, left
            if isinstance(right, ast.Constant) and right.value is None:
                known = self._non_none(left)
                if isinstance(op, (ast.IsNot, ast.NotEq)):
                    return known, {}
                if isinstance(op, (ast.Is, ast.Eq)):
                    return {}, known
            return {}, {}
        return self._non_none(test), {}  # a truthy Optional is not None

    def _non_none(self, place: ast.AST) -> dict[str, PyrsType]:
        key, ty = place_key(place), self._declared_type(place)
        if key is None or key in self.narrowed or not isinstance(ty, OptionalType):
            return {}
        return {key: ty.inner}

    def _isinstance_facts(self, test: ast.Call) -> tuple[dict[str, PyrsType], dict[str, PyrsType]]:
        """`isinstance(x, T)` or `isinstance(x, (A, B))` on a variable or field."""
        if not (
            isinstance(test.func, ast.Name) and test.func.id == "isinstance" and len(test.args) == 2
        ):
            return {}, {}
        key = place_key(test.args[0])
        declared = self._declared_type(test.args[0])
        if key is None or declared is None:
            return {}, {}
        ty = self.narrowed.get(key, declared)
        maybe_none = isinstance(ty, OptionalType)
        if isinstance(ty, OptionalType):
            ty = ty.inner
        wanted = test.args[1]
        names = wanted.elts if isinstance(wanted, ast.Tuple) else [wanted]
        targets: set[PyrsType | None] = set()
        for n in names:
            generic = self.known_class_types.get(n.id) if isinstance(n, ast.Name) else None
            if isinstance(generic, GenericClass):
                targets |= set(self._copies_in(generic, ty))
            else:
                targets.add(self._named_type(n))
        if Type.INT in targets:
            targets.add(Type.BOOL)  # bool is a subclass of int
        variants = ty.variants if isinstance(ty, UnionType) else (ty,)
        when_true = tuple(v for v in variants if v in targets)
        when_false = tuple(v for v in variants if v not in targets)
        if None in targets:
            return {}, {}

        def known(found: tuple[PyrsType, ...]) -> dict[str, PyrsType]:
            if not found:
                return {}
            return {key: found[0] if len(found) == 1 else UnionType(found)}

        # Without a None check, a value that is none of these types may still be None.
        return known(when_true), {} if maybe_none else known(when_false)

    def _covers_the_rest(self, test: ast.expr) -> bool:
        """Whether the last test of an if/elif chain holds because all others were ruled out."""
        if isinstance(test, ast.Call):
            when_true, _ = self._isinstance_facts(test)
            if not when_true:
                return False
            ((key, found),) = when_true.items()
            left = self.narrowed.get(key) or self._declared_type(test.args[0])
            return found == left
        seen = _member_test(test)
        if seen is None:
            return False
        place, members = seen
        ty = self._declared_type(place)
        if not isinstance(ty, ClassType) or ty.name not in self.module_classes:
            return False
        key = place_key(place)
        others = getattr(test, "pyrs_ruled_out", {}).get(key, frozenset())
        return len(others | members) == self.module_classes[ty.name].members > 0

    def _note_member(self, node: ast.If) -> None:
        """Tell an `elif` which enum members the tests before it have ruled out."""
        seen = _member_test(node.test)
        rest = node.orelse[0] if len(node.orelse) == 1 else None
        if not isinstance(rest, ast.If):
            return
        ruled_out = dict(getattr(node.test, "pyrs_ruled_out", {}))
        if seen is not None and (key := place_key(seen[0])) is not None:
            ruled_out[key] = ruled_out.get(key, frozenset()) | seen[1]
        rest.test.pyrs_ruled_out = ruled_out  # type: ignore[attr-defined]

    @staticmethod
    def _copies_in(generic: GenericClass, ty: PyrsType) -> list[PyrsType]:
        """The types that `Stack` in isinstance(x, Stack) can be, for `x` of type `ty`."""
        if isinstance(ty, OptionalType):
            ty = ty.inner
        variants = ty.variants if isinstance(ty, UnionType) else (ty,)
        return [v for v in variants if str(v) in generic.args]

    def _named_type(self, node: ast.expr) -> PyrsType | None:
        if isinstance(node, ast.Name):
            found = TYPE_MAP.get(node.id)
            if found is not None and found != Type.VOID:
                return found
            return self.known_class_types.get(node.id)
        return None

    def _learn(self, facts: dict[str, PyrsType]) -> None:
        self.narrowed.update(facts)

    def _forget_narrowing(self, body: list[ast.stmt]) -> None:
        """Drop facts about places that a loop body changes before a later iteration."""
        for s in body:
            for n in ast.walk(s):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    self.narrowed.pop(n.id, None)
            self._forget_fields(s)

    def _forget_fields(self, changed_by: ast.AST) -> None:
        """Drop facts about fields that running `changed_by` may assign."""
        if not any("." in key for key in self.narrowed):
            return
        names: set[str] = set()
        fields: set[str] = set()
        for n in ast.walk(changed_by):
            if isinstance(n, ast.Name):
                if isinstance(n.ctx, ast.Load):
                    fields |= self.attribute_writes.get(n.id, frozenset())
                else:
                    names.add(n.id)
            elif isinstance(n, ast.Attribute):
                if isinstance(n.ctx, ast.Load):
                    fields |= self.attribute_writes.get(n.attr, frozenset())
                else:
                    fields.add(n.attr)
                    fields |= self.attribute_writes.get(SETTER_PREFIX + n.attr, frozenset())
        for key in list(self.narrowed):
            root, *path = key.split(".")
            if path and (root in names or not fields.isdisjoint(path)):
                del self.narrowed[key]

    def _learn_assigned(self, node: ast.stmt) -> None:
        """`self.root = Node(1)`: the field is not None from here on."""
        self._forget_fields(node)
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Attribute):
            self._learn(self._non_none(node.target))  # no operator returns None here
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Attribute) and self._never_none(node.value):
                self._learn(self._non_none(target))

    def _never_none(self, value: ast.expr) -> bool:
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            return value.func.id in self.known_class_types
        if isinstance(value, (ast.BinOp, ast.List, ast.Dict, ast.Set, ast.Tuple, ast.JoinedStr)):
            return True
        if isinstance(value, (ast.ListComp, ast.DictComp, ast.SetComp, ast.Compare)):
            return True
        key = place_key(value)
        if key is not None:
            ty = self._declared_type(value)
            return key in self.narrowed or (ty is not None and not isinstance(ty, OptionalType))
        return isinstance(value, ast.Constant) and value.value is not None
