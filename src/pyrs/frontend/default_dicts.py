"""Rewrite `defaultdict` and `Counter` variables into plain dict operations.

`d[k].append(x)` on a defaultdict becomes `if k not in d: d[k] = []` followed by the plain
statement. `c[k]` on a Counter becomes `c.get(k, 0)`. A variable used in any other way (returned,
passed on, printed) stays an error, because CPython would hand over a different kind of object.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Callable
from dataclasses import dataclass

from pyrs.frontend.import_names import full_name
from pyrs.ir import MUTATING_METHODS

_KINDS = {"defaultdict", "Counter"}
_EMPTY = {"int": "0", "float": "0.0", "str": "''", "bool": "False", "list": "[]", "dict": "{}"}
_READS = frozenset({"items", "keys", "values", "get", "pop", "clear", "setdefault", "most_common"})
_BUILTINS = frozenset({"len", "sorted", "sum", "max", "min", "dict", "list", "set", "any", "all"})

Fail = Callable[[ast.AST, str, str | None], Exception]


@dataclass
class _Variable:
    kind: str
    default: ast.expr


def _parse(source: str) -> ast.expr:
    return ast.parse(source, mode="eval").body


def rewrite_default_dicts(func: ast.FunctionDef, imported: dict[str, str], fail: Fail) -> None:
    """Rewrite every `defaultdict` and `Counter` of one function, nested functions included."""

    def _kind_of(node: ast.AST | None) -> str | None:
        if isinstance(node, ast.Subscript):
            node = node.value
        name = full_name(node, imported) if node is not None else None
        module, _, kind = (name or "").rpartition(".")
        return kind if module == "collections" and kind in _KINDS else None

    if not any(_kind_of(n) for n in ast.walk(func)):
        return
    found: dict[str, _Variable] = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        kind = _kind_of(value.func) if isinstance(value, ast.Call) else None
        if kind is None:
            continue
        assert isinstance(value, ast.Call)
        if not isinstance(target, ast.Name):
            raise fail(node, f"{kind}() must be assigned to a variable", None)
        new = _Variable(kind, _default(kind, value, fail))
        known = found.get(target.id)
        if known is not None and ast.dump(known.default) != ast.dump(new.default):
            raise fail(node, f"'{target.id}' is given two kinds of default value", None)
        found[target.id] = new
        node.value = _start(kind, value, fail)
        if isinstance(node, ast.AnnAssign):
            node.annotation = _plain_annotation(node.annotation, _kind_of(node.annotation))
    func.body = _Uses(found, _kind_of, fail).block(func.body)


def _default(kind: str, call: ast.Call, fail: Fail) -> ast.expr:
    if kind == "Counter":
        return ast.Constant(0)
    if len(call.args) not in (1, 2) or call.keywords:
        raise fail(call, "defaultdict() needs a function that makes the default value", None)
    factory = call.args[0]
    if isinstance(factory, ast.Name) and factory.id in _EMPTY:
        return _parse(_EMPTY[factory.id])
    if isinstance(factory, ast.Name) and factory.id == "set":
        return _parse("set()")
    if isinstance(factory, ast.Lambda) and not factory.args.args:
        names = {n.id for n in ast.walk(factory.body) if isinstance(n, ast.Name)}
        if not names - {"float", "int", "set", "list", "dict"}:
            return factory.body
    raise fail(
        call, "defaultdict() supports int, float, str, bool, list, dict, set or a lambda", None
    )


def _start(kind: str, call: ast.Call, fail: Fail) -> ast.expr:
    if call.keywords:
        raise fail(call, f"{kind}() does not support keyword arguments here", None)
    given = call.args[1:] if kind == "defaultdict" else call.args
    if not given:
        return _parse("{}")
    if kind == "defaultdict":
        return ast.Call(func=ast.Name("dict", ast.Load()), args=given, keywords=[])
    if isinstance(given[0], ast.Dict):
        return given[0]
    return ast.Call(func=ast.Name("__pyrs_count", ast.Load()), args=given, keywords=[])


def _plain_annotation(node: ast.expr, kind: str | None) -> ast.expr:
    """`defaultdict[K, V]` as `dict[K, V]` and `Counter[K]` as `dict[K, int]`."""
    if kind is None or not isinstance(node, ast.Subscript):
        return node
    parts = node.slice
    if kind == "Counter":
        parts = ast.Tuple([node.slice, ast.Name("int", ast.Load())], ast.Load())
    return ast.Subscript(ast.Name("dict", ast.Load()), parts, ast.Load())


def _simple(node: ast.expr) -> bool:
    """Whether evaluating `node` twice is safe and cheap."""
    return all(
        isinstance(
            n,
            (ast.Name, ast.Constant, ast.Tuple, ast.Attribute, ast.Subscript, ast.BinOp)
            + (ast.UnaryOp, ast.operator, ast.unaryop, ast.expr_context),
        )
        for n in ast.walk(node)
    )


class _Uses(ast.NodeTransformer):
    def __init__(
        self,
        found: dict[str, _Variable],
        kind_of: Callable[[ast.AST | None], str | None],
        fail: Fail,
    ) -> None:
        self.found = found
        self.kind_of = kind_of
        self.fail = fail
        self.pre: list[ast.stmt] = []
        self.count = 0
        self.lazy = 0  # inside an expression that may not run, or runs repeatedly
        self.present: set[tuple[str, str]] = set()  # (dict, key) pairs a loop guarantees

    def variable(self, node: ast.AST) -> _Variable | None:
        return self.found.get(node.id) if isinstance(node, ast.Name) else None

    # --- statements ---

    def block(self, body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in body:
            outer, self.pre = self.pre, []
            made = self.visit(stmt)
            for s in [*self.pre, made]:
                for n in ast.walk(s):
                    if isinstance(n, (ast.expr, ast.stmt)) and not hasattr(n, "lineno"):
                        ast.copy_location(n, stmt)
                out.append(s)
            self.pre = outer
        return out

    def generic_visit(self, node: ast.AST) -> ast.AST:
        for name, value in ast.iter_fields(node):
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                setattr(node, name, self.block(value))
            elif isinstance(value, list):
                value[:] = [self.visit(v) if isinstance(v, ast.AST) else v for v in value]
            elif isinstance(value, ast.AST):
                setattr(node, name, self.visit(value))
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.lazy += 1
        node.test = self.visit(node.test)
        self.lazy -= 1
        node.body, node.orelse = self.block(node.body), self.block(node.orelse)
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        node.value = self.visit(node.value)
        node.targets = [self.target(t) for t in node.targets]
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        if node.value is not None:
            node.value = self.visit(node.value)
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        node.value = self.visit(node.value)
        target = node.target
        if isinstance(target, ast.Subscript):
            target.slice = self.visit(target.slice)
            if self.variable(target.value) is not None:
                self.ensure(target)
            else:
                target.value = self.place(target.value)
        elif self.variable(target) is not None:
            raise self.misuse(target)
        return node

    def visit_Delete(self, node: ast.Delete) -> ast.AST:
        for target in node.targets:
            var = self.variable(target.value) if isinstance(target, ast.Subscript) else None
            gone: ast.stmt = ast.Delete([self.target(target)])
            if var is not None and var.kind == "Counter":
                # A Counter does not mind if the key is missing.
                assert isinstance(target, ast.Subscript)
                drop = ast.Attribute(target.value, "pop", ast.Load())
                gone = ast.Expr(ast.Call(drop, [target.slice, ast.Constant(0)], []))
            self.pre.append(gone)
        return self.pre.pop()

    def visit_For(self, node: ast.For) -> ast.AST:
        pair = self.looped_key(node.iter, node.target, node.body)
        node.iter = self.iterable(node.iter)
        outer = self.present
        self.present = outer | pair
        node.body = self.block(node.body)
        self.present = outer
        node.orelse = self.block(node.orelse)
        return node

    def looped_key(
        self, source: ast.expr, target: ast.expr, body: list[ast.stmt] | list[ast.expr]
    ) -> set[tuple[str, str]]:
        """{(d, k)} for `for k in d` and its variants, unless the body could remove the key."""
        first = target
        if isinstance(source, ast.Call) and isinstance(source.func, ast.Name) and source.args:
            if source.func.id not in ("sorted", "list"):
                return set()
            source = source.args[0]
        if isinstance(source, ast.Call) and isinstance(source.func, ast.Attribute):
            if source.func.attr == "items" and isinstance(target, ast.Tuple) and target.elts:
                first = target.elts[0]
            elif source.func.attr != "keys":
                return set()
            source = source.func.value
        if self.variable(source) is None or not isinstance(first, ast.Name):
            return set()
        assert isinstance(source, ast.Name)
        for stmt in body:
            for n in ast.walk(stmt):
                if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                    if n.id in (first.id, source.id):
                        return set()
                if isinstance(n, ast.Delete) or (
                    isinstance(n, ast.Attribute) and n.attr in ("pop", "clear")
                ):
                    return set()
        return {(source.id, first.id)}

    def is_present(self, node: ast.Subscript) -> bool:
        key = node.slice
        return (
            isinstance(node.value, ast.Name)
            and isinstance(key, ast.Name)
            and (node.value.id, key.id) in self.present
        )

    def visit_comprehension(self, node: ast.comprehension) -> ast.AST:
        node.iter = self.iterable(node.iter)
        node.ifs = [self.visit(i) for i in node.ifs]
        return node

    def _repeated(self, node: ast.AST) -> ast.AST:
        outer = self.present
        gens = getattr(node, "generators", [])
        for gen in gens:
            parts = [v for v in ast.iter_child_nodes(node) if isinstance(v, ast.expr)]
            self.present = self.present | self.looped_key(gen.iter, gen.target, parts)
        self.lazy += 1
        node = self.generic_visit(node)
        self.lazy -= 1
        self.present = outer
        return node

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _repeated
    visit_Lambda = visit_IfExp = visit_BoolOp = _repeated

    # --- expressions ---

    def iterable(self, node: ast.expr) -> ast.expr:
        return node if self.variable(node) is not None else self.visit(node)

    def target(self, node: ast.expr) -> ast.expr:
        if isinstance(node, ast.Name):
            return node
        if isinstance(node, (ast.Tuple, ast.List)):
            node.elts = [self.target(e) for e in node.elts]
        elif isinstance(node, ast.Subscript):
            node.slice = self.visit(node.slice)
            if self.variable(node.value) is None:
                node.value = self.place(node.value)
        elif isinstance(node, ast.Attribute):
            node.value = self.place(node.value)
        return node

    def place(self, node: ast.expr) -> ast.expr:
        """An object that is about to be changed: `d[k]` must exist in the dict first."""
        if isinstance(node, ast.Subscript):
            node.slice = self.visit(node.slice)
            if self.variable(node.value) is not None:
                self.ensure(node)
            else:
                node.value = self.place(node.value)
            return node
        if isinstance(node, ast.Attribute):
            node.value = self.place(node.value)
            return node
        return self.visit(node)

    def ensure(self, node: ast.Subscript) -> None:
        """Insert the default value for `d[k]` before the current statement."""
        if self.is_present(node):
            return
        var = self.variable(node.value)
        assert var is not None and isinstance(node.value, ast.Name)
        if self.lazy:
            raise self.fail(
                node, "This use of a default value inside an expression is not supported", None
            )
        if not _simple(node.slice):
            self.count += 1
            name = f"__pyrs_key{self.count}"
            store = ast.Assign([ast.Name(name, ast.Store())], node.slice)
            self.pre.append(store)
            node.slice = ast.Name(name, ast.Load())
        missing = ast.Compare(
            copy.deepcopy(node.slice), [ast.NotIn()], [ast.Name(node.value.id, ast.Load())]
        )
        slot = ast.Subscript(
            ast.Name(node.value.id, ast.Load()), copy.deepcopy(node.slice), ast.Store()
        )
        fill = ast.Assign([slot], copy.deepcopy(var.default))
        self.pre.append(ast.If(test=missing, body=[fill], orelse=[]))

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        var = self.variable(node.value)
        direct = self.counted(node.value)
        if direct is not None:
            node.value, var = direct, _Variable("Counter", ast.Constant(0))
        if var is None:
            node.value, node.slice = self.visit(node.value), self.visit(node.slice)
            return node
        node.slice = self.visit(node.slice)
        if self.is_present(node):
            return node
        method = "setdefault" if var.kind == "defaultdict" else "get"
        return ast.Call(
            func=ast.Attribute(node.value, method, ast.Load()),
            args=[node.slice, copy.deepcopy(var.default)],
            keywords=[],
        )

    def counted(self, node: ast.expr, name: str = "__pyrs_count") -> ast.expr | None:
        """The plain dict for a `Counter(items)` that is not kept in a variable."""
        if not isinstance(node, ast.Call) or self.kind_of(node.func) != "Counter":
            return None
        if len(node.args) != 1 or node.keywords:
            return None
        return ast.Call(ast.Name(name, ast.Load()), [self.visit(node.args[0])], [])

    def visit_Call(self, node: ast.Call) -> ast.expr:
        func = node.func
        if isinstance(func, ast.Attribute):
            direct = self.counted(func.value)
            if direct is not None:
                func.value = direct
                return self.method(_Variable("Counter", ast.Constant(0)), func, node)
        if isinstance(func, ast.Name) and func.id in _BUILTINS:
            node.args = [self.counted(a) or a for a in node.args]
        if isinstance(func, ast.Attribute):
            var = self.variable(func.value)
            if var is not None:
                return self.method(var, func, node)
            changes = func.attr in MUTATING_METHODS or not self.lazy
            place = changes and self._holds(func.value)
            func.value = (self.place if place else self.visit)(func.value)
        if isinstance(func, ast.Name) and func.id in _BUILTINS:
            node.args = [self.iterable(a) for a in node.args]
        else:
            node.args = [self.visit(a) for a in node.args]
        for kw in node.keywords:
            kw.value = self.visit(kw.value)
        return node

    def _holds(self, node: ast.expr) -> bool:
        """Whether `node` is reached through one of the variables, as in `d[k].items`."""
        while isinstance(node, (ast.Subscript, ast.Attribute)):
            node = node.value
        return self.variable(node) is not None

    def method(self, var: _Variable, func: ast.Attribute, node: ast.Call) -> ast.expr:
        node.args = [self.visit(a) for a in node.args]
        if var.kind == "Counter":
            helper = {"most_common": "__pyrs_most_common", "update": "__pyrs_count_into"}
            if func.attr in helper:
                called = ast.Name(helper[func.attr], ast.Load())
                return ast.Call(called, [func.value, *node.args], [])
        if func.attr not in _READS or func.attr == "most_common":
            raise self.fail(node, f"Unsupported {var.kind} method '{func.attr}'", None)
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            # Zero counts are ignored by Counter.__eq__; counting items never makes one.
            left = self.counted(node.left, "__pyrs_count_items")
            right = self.counted(node.comparators[0], "__pyrs_count_items")
            if left is not None and right is not None:
                return ast.Compare(left, node.ops, [right])
        node.left = self.visit(node.left)
        for i, (op, right) in enumerate(zip(node.ops, node.comparators, strict=True)):
            if not isinstance(op, (ast.In, ast.NotIn)) or self.variable(right) is None:
                node.comparators[i] = self.visit(right)
        return node

    def visit_If(self, node: ast.If) -> ast.AST:
        if self.variable(node.test) is None:
            node.test = self.visit(node.test)
        node.body, node.orelse = self.block(node.body), self.block(node.orelse)
        return node

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if self.variable(node) is not None and isinstance(node.ctx, ast.Load):
            raise self.misuse(node)
        return node

    def misuse(self, node: ast.expr) -> Exception:
        assert isinstance(node, ast.Name)
        kind = self.found[node.id].kind
        return self.fail(
            node,
            f"The {kind} '{node.id}' can only be used by key, iterated or searched here",
            f"Use dict({node.id}) to pass it on as a plain dict",
        )
