"""Base classes used as types: a `list[Shape]` holds instances of any subclass of `Shape`.

All classes of a program are known while compiling, so `Shape` in an annotation is short for the
union of its concrete subclasses. For a `Protocol` it is the union of the classes that have its
methods. Calls on such a union choose the method at run time, see dispatch.py.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Iterator

_PROTOCOL = ("Protocol",)


def _base_names(node: ast.ClassDef) -> list[str]:
    names = []
    for b in node.bases:
        b = b.value if isinstance(b, ast.Subscript) else b
        names.append(b.attr if isinstance(b, ast.Attribute) else getattr(b, "id", ""))
    return names


def is_protocol(node: ast.ClassDef) -> bool:
    return "Protocol" in _base_names(node)


def _methods(node: ast.ClassDef) -> Iterator[tuple[str, bool]]:
    """Names of the methods, and whether they are abstract."""
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            marks = {ast.unparse(d).rpartition(".")[2] for d in item.decorator_list}
            yield item.name, "abstractmethod" in marks


class Families:
    """Which classes of a module a base class or protocol stands for."""

    def __init__(self, body: list[ast.stmt], *, every: bool) -> None:
        """Unless `every` is set, a base class that has instances itself means only those."""
        self.nodes = {n.name: n for n in body if isinstance(n, ast.ClassDef)}
        self.members: dict[str, tuple[str, ...]] = {}
        self.optional = False  # whether `every` would make a difference
        concrete = [n for n in self.nodes if self._is_concrete(n)]
        for name, node in self.nodes.items():
            if is_protocol(node):
                wanted = {m for m, _ in _methods(node)}
                found = [c for c in concrete if wanted <= self._all_methods(c)]
            else:
                found = [c for c in concrete if name in self.ancestors(c)]
                if name in concrete:
                    if not found:
                        continue
                    self.optional = True
                    if not every:
                        continue
                    found = [c for c in concrete if c == name or c in found]
            if found:
                self.members[name] = tuple(found)

    def ancestors(self, name: str) -> list[str]:
        """Base classes defined in the module, nearest first."""
        out: list[str] = []
        todo = [name]
        while todo:
            node = self.nodes.get(todo.pop(0))
            for base in _base_names(node) if node else []:
                if base in self.nodes and base not in out and base != name:
                    out.append(base)
                    todo.append(base)
        return out

    def _is_concrete(self, name: str) -> bool:
        node = self.nodes[name]
        if is_protocol(node):
            return False
        kinds = {b for c in [name, *self.ancestors(name)] for b in _base_names(self.nodes[c])}
        if kinds - self.nodes.keys() - {"ABC", "object", "Protocol", "Generic"}:
            return False  # an exception, an enum, or something else with rules of its own
        abstract: set[str] = set()
        for c in reversed([name, *self.ancestors(name)]):
            if is_protocol(self.nodes[c]):
                continue
            for method, is_abstract in _methods(self.nodes[c]):
                (abstract.add if is_abstract else abstract.discard)(method)
        return not abstract

    def _all_methods(self, name: str) -> set[str]:
        chain = [self.nodes[c] for c in [name, *self.ancestors(name)]]
        return {m for node in chain if not is_protocol(node) for m, _ in _methods(node)}

    def of(self, name: str) -> tuple[str, ...]:
        """The base classes and protocols that `name` is an instance of."""
        return tuple(b for b, members in self.members.items() if name in members)

    def aliases(self) -> dict[str, ast.expr]:
        """What each base class means in an annotation."""
        out: dict[str, ast.expr] = {}
        for base, members in self.members.items():
            union: ast.expr = ast.Name(members[0], ast.Load())
            for m in members[1:]:
                union = ast.BinOp(union, ast.BitOr(), ast.Name(m, ast.Load()))
            out[base] = union
        return out

    def rewrite_tests(self, node: ast.stmt) -> ast.stmt:
        """Replace base classes in `isinstance(x, Shape)` and `case Shape():`."""
        return _Tests(self).visit(node)  # type: ignore[no-any-return]


class _Tests(ast.NodeTransformer):
    def __init__(self, families: Families) -> None:
        self.families = families

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "isinstance" and len(node.args) == 2:
            kinds = node.args[1]
            parts = kinds.elts if isinstance(kinds, ast.Tuple) else [kinds]
            names: list[ast.expr] = []
            for p in parts:
                members = self.families.members.get(p.id) if isinstance(p, ast.Name) else None
                names += [p] if members is None else [ast.Name(m, ast.Load()) for m in members]
            if any(n not in parts for n in names):
                new = names[0] if len(names) == 1 else ast.Tuple(names, ast.Load())
                node.args[1] = ast.fix_missing_locations(ast.copy_location(new, kinds))
        return node

    def visit_MatchClass(self, node: ast.MatchClass) -> ast.AST:
        self.generic_visit(node)
        members = self.families.members.get(getattr(node.cls, "id", ""))
        if members is None:
            return node
        cases: list[ast.pattern] = []
        for m in members:
            case = copy.deepcopy(node)
            case.cls = ast.copy_location(ast.Name(m, ast.Load()), node.cls)
            cases.append(case)
        return cases[0] if len(cases) == 1 else ast.copy_location(ast.MatchOr(cases), node)
