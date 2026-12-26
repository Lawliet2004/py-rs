"""`deque(maxlen=n)`: an ordinary deque that every addition cuts back to its longest length.

This works on the syntax tree, for a local variable or an attribute that is only used in ways
where the limit cannot be noticed otherwise. Anything else keeps its `maxlen=`, which the type
checker then refuses.
"""

from __future__ import annotations

import ast
import copy

from pyrs.frontend.import_names import full_name, imported_names

_READS = frozenset({"popleft", "pop", "clear", "count", "index", "remove", "rotate", "reverse"})
_ADDS = {"append": "popleft", "appendleft": "pop"}
_BUILTINS = frozenset(
    "len list tuple set sorted sum min max any all enumerate zip reversed bool dict".split()
)


def _place(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return f"self.{node.attr}"
    return None


class _Limits:
    """Finds the bounded deques of one function or class."""

    def __init__(self, scope: ast.AST, imported: dict[str, str]) -> None:
        self.imported = imported
        self.parents: dict[int, ast.AST] = {}
        for n in ast.walk(scope):
            for child in ast.iter_child_nodes(n):
                self.parents[id(child)] = n
        made: dict[str, ast.Call] = {}
        assigned: list[str] = []
        for n in ast.walk(scope):
            place = _place(n)
            if place is None or not isinstance(n.ctx, ast.Store):  # type: ignore[attr-defined]
                continue
            assigned.append(place)
            call = getattr(self.parents[id(n)], "value", None)
            if self.limit(call) is not None:
                made[place] = call
        self.found = {
            p: c
            for p, c in made.items()
            if assigned.count(p) == 1
            and all(self.harmless(n) for n in ast.walk(scope) if _place(n) == p)
        }

    def limit(self, call: ast.AST | None) -> ast.expr | None:
        if not isinstance(call, ast.Call):
            return None
        if full_name(call.func, self.imported) != "collections.deque" or len(call.args) > 1:
            return None
        if [k.arg for k in call.keywords] != ["maxlen"]:
            return None
        return call.keywords[0].value

    def harmless(self, node: ast.AST) -> bool:
        """Whether this use of the deque does not show, share or exceed its limit."""
        parent = self.parents[id(node)]
        if isinstance(node.ctx, ast.Store):  # type: ignore[attr-defined]
            return isinstance(parent, ast.Assign | ast.AnnAssign)
        if isinstance(parent, ast.Attribute):
            call = self.parents[id(parent)]
            if not isinstance(call, ast.Call) or call.func is not parent:
                return False
            if parent.attr in _READS:
                return True
            statement = isinstance(self.parents[id(call)], ast.Expr)
            return statement and parent.attr in (*_ADDS, "extend") and len(call.args) == 1
        if isinstance(parent, ast.Call):
            func = parent.func
            if isinstance(func, ast.Attribute):
                return func.attr in ("join", "extend", "update") and func.value is not node
            return isinstance(func, ast.Name) and func.id in _BUILTINS
        if isinstance(parent, ast.Subscript):
            return parent.value is node and isinstance(parent.ctx, ast.Load)
        if isinstance(parent, ast.For | ast.comprehension):
            return parent.iter is node
        if isinstance(parent, ast.Compare):
            return all(isinstance(op, ast.In | ast.NotIn) for op in parent.ops)
        return isinstance(parent, ast.If | ast.While | ast.IfExp | ast.BoolOp | ast.UnaryOp) and (
            isinstance(parent, ast.BoolOp | ast.UnaryOp) or parent.test is node
        )


class _Bounded(ast.NodeTransformer):
    def __init__(self, limits: _Limits) -> None:
        self.limits = limits

    def _names(self, place: str) -> tuple[ast.expr, ast.expr, ast.expr]:
        """The deque, and its limit to store and to read."""
        attr = place.removeprefix("self.")
        if attr == place:
            limit = f"__pyrs_max_{place}"
            return (
                ast.Name(place, ast.Load()),
                ast.Name(limit, ast.Store()),
                ast.Name(limit, ast.Load()),
            )
        me = ast.Name("self", ast.Load())
        return (
            ast.Attribute(me, attr, ast.Load()),
            ast.Attribute(me, f"_{attr}_maxlen", ast.Store()),
            ast.Attribute(me, f"_{attr}_maxlen", ast.Load()),
        )

    def _cut(self, place: str, drop: str, *, many: bool = False) -> ast.stmt:
        items, _, limit = self._names(place)
        size = ast.Call(ast.Name("len", ast.Load()), [items], [])
        test = ast.Compare(size, [ast.Gt()], [limit])
        call = ast.Call(ast.Attribute(copy.deepcopy(items), drop, ast.Load()), [], [])
        return (ast.While if many else ast.If)(test, [ast.Expr(call)], [])

    @staticmethod
    def _located(made: list[ast.stmt], node: ast.stmt) -> list[ast.stmt]:
        for s in made:
            for n in ast.walk(s):
                if isinstance(n, ast.expr | ast.stmt) and not hasattr(n, "lineno"):
                    ast.copy_location(n, node)
        return made

    def _assignment(self, node: ast.Assign | ast.AnnAssign) -> ast.stmt | list[ast.stmt]:
        target = node.targets[0] if isinstance(node, ast.Assign) else node.target
        place = _place(target)
        if place is None or self.limits.found.get(place) is not node.value:
            return node
        assert isinstance(node.value, ast.Call)
        limit = node.value.keywords.pop().value
        _, store, load = self._names(place)
        message = ast.Constant("maxlen must be non-negative")
        error = ast.Call(ast.Name("ValueError", ast.Load()), [message], [])
        made: list[ast.stmt] = [
            ast.Assign([store], limit),
            ast.If(ast.Compare(load, [ast.Lt()], [ast.Constant(0)]), [ast.Raise(error)], []),
            node,
        ]
        if node.value.args:
            made.append(self._cut(place, "popleft", many=True))
        return self._located(made, node)

    visit_Assign = visit_AnnAssign = _assignment

    def visit_Expr(self, node: ast.Expr) -> ast.stmt | list[ast.stmt]:
        call = node.value
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            return node
        place = _place(call.func.value)
        if place not in self.limits.found or place is None:
            return node
        if call.func.attr in _ADDS:
            return self._located([node, self._cut(place, _ADDS[call.func.attr])], node)
        if call.func.attr != "extend":
            return node
        item = "__pyrs_added"
        call.func.attr = "append"
        items, call.args = call.args[0], [ast.Name(item, ast.Load())]
        body = [node, self._cut(place, "popleft")]
        return self._located([ast.For(ast.Name(item, ast.Store()), items, body, [])], node)


def _rewrite(scope: ast.ClassDef | ast.FunctionDef, imported: dict[str, str]) -> None:
    limits = _Limits(scope, imported)
    own = isinstance(scope, ast.ClassDef)
    limits.found = {p: c for p, c in limits.found.items() if p.startswith("self.") == own}
    if limits.found:
        _Bounded(limits).visit(scope)


def bound_deques(func: ast.FunctionDef, imported: dict[str, str]) -> None:
    """Rewrite the bounded deques in the local variables of `func` in place."""
    if any(isinstance(n, ast.keyword) and n.arg == "maxlen" for n in ast.walk(func)):
        _rewrite(func, imported)


def bound_attributes(module: ast.Module) -> None:
    """Rewrite the bounded deques that methods keep in attributes of `self`."""
    if any(isinstance(n, ast.keyword) and n.arg == "maxlen" for n in ast.walk(module)):
        imported = imported_names(module)
        for node in module.body:
            if isinstance(node, ast.ClassDef):
                _rewrite(node, imported)
