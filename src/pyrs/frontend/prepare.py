"""Rewrite a module's top level into the forms the compiler proper understands.

Resolves type aliases and `TypeVar` declarations, and evaluates module-level constants.
"""

from __future__ import annotations

import ast
import copy
import math
from dataclasses import dataclass, field
from typing import Any

from pyrs.frontend.constants import NotConstant, evaluate, is_small
from pyrs.frontend.generators import Generators, compile_generators
from pyrs.frontend.library import LIBRARY_CONSTANTS
from pyrs.frontend.plain_classes import (
    ClassRewriter,
    Fail,
    is_type_of,
    replace_class_constants,
)

_TYPE_NAMES = frozenset(
    "Callable int float bool str bytes None list dict set tuple List Dict Set Tuple Optional Union "
    "Sequence Iterable Mapping MutableSequence Collection".split()
)


@dataclass(frozen=True)
class ConstantValue:
    """A module-level constant whose value is known while compiling."""

    node: ast.stmt
    annotation: ast.expr | None
    value: Any


@dataclass
class Prepared:
    body: list[ast.stmt]
    constants: dict[str, ConstantValue] = field(default_factory=dict)
    generators: Generators | None = None


def _is_type_expr(node: ast.expr, known: set[str]) -> bool:
    """`list[int]`, `tuple[Node, float]` or `int | None`: an expression that names a type."""
    if isinstance(node, ast.Subscript):
        base = node.value
        named = isinstance(base, ast.Name) and base.id in _TYPE_NAMES | known
        qualified = isinstance(base, ast.Attribute) and base.attr in _TYPE_NAMES
        return named or qualified
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        sides = (node.left, node.right)
        return all(
            _is_type_expr(s, known)
            or (isinstance(s, ast.Name) and s.id in _TYPE_NAMES | known)
            or (isinstance(s, ast.Constant) and s.value is None)
            for s in sides
        )
    return False


class _Annotations(ast.NodeTransformer):
    """Replace type aliases, but only where a type is expected."""

    def __init__(self, aliases: dict[str, ast.expr]) -> None:
        self.aliases = aliases
        self.used: set[str] = set()

    def resolve(self, node: ast.expr | None) -> ast.expr | None:
        if node is None:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                node = ast.copy_location(ast.parse(node.value, mode="eval").body, node)
            except SyntaxError:
                return node
        return _Substitution(self).visit(copy.deepcopy(node))  # type: ignore[no-any-return]

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.annotation = self.resolve(node.annotation)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        self.generic_visit(node)
        annotation = self.resolve(node.annotation)
        assert annotation is not None
        node.annotation = annotation
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        self.generic_visit(node)
        node.returns = self.resolve(node.returns)
        return node


class _Substitution(ast.NodeTransformer):
    def __init__(self, owner: _Annotations) -> None:
        self.owner = owner

    def visit_Name(self, node: ast.Name) -> ast.expr:
        self.owner.used.add(node.id)
        found = self.owner.aliases.get(node.id)
        if found is None:
            return node
        out = copy.deepcopy(found)
        for n in ast.walk(out):
            if isinstance(n, ast.expr):
                ast.copy_location(n, node)
        return out


def _type_variable(value: ast.expr | None) -> bool:
    return (
        isinstance(value, ast.Call)
        and (
            isinstance(value.func, ast.Name)
            and value.func.id == "TypeVar"
            or isinstance(value.func, ast.Attribute)
            and value.func.attr == "TypeVar"
        )
        and not any(k.arg == "bound" for k in value.keywords)
    )


def _imported_modules(body: list[ast.stmt]) -> tuple[dict[str, str], dict[str, Any]]:
    modules: dict[str, str] = {}
    names: dict[str, Any] = {}
    for node in body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in ("math", "string", "sys"):
                    modules[a.asname or a.name] = a.name
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                found = LIBRARY_CONSTANTS.get(node.module or "", {}).get(a.name)
                if found is not None:
                    names[a.asname or a.name] = found
                elif node.module == "math" and a.name in ("pi", "e", "tau", "inf"):
                    names[a.asname or a.name] = getattr(math, a.name)
    return modules, names


def prepare(body: list[ast.stmt], fail: Fail | None = None) -> Prepared:
    """Prepare the statements of one module; statements it cannot handle are left unchanged.

    Classes are only rewritten when `fail`, which makes the error for a source node, is given.
    """
    bound: dict[str, int] = {}
    for n in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(n, ast.Global):
            bound.update(dict.fromkeys(n.names, 2))
    for node in body:
        for name in _top_level_targets(node):
            bound[name] = bound.get(name, 0) + 1

    modules, env = _imported_modules(body)
    modules = {k: v for k, v in modules.items() if bound.get(k, 0) == 0}
    aliases: dict[str, ast.expr] = {}
    variables: set[str] = set()
    out = Prepared([])
    kept: list[ast.stmt] = []
    classes = {n.name for n in body if isinstance(n, ast.ClassDef)}
    for node in body:
        name, annotation, value = _assignment(node)
        if name is None or value is None or bound.get(name) != 1 or name.startswith("__"):
            if isinstance(node, ast.TypeAlias) and not node.type_params:
                aliases[node.name.id] = _Annotations(aliases).resolve(node.value) or node.value
                continue
            kept.append(node)
            continue
        if _type_variable(value):
            variables.add(name)
            continue
        if annotation is None and _is_type_expr(value, classes | aliases.keys()):
            aliases[name] = _Annotations(aliases).resolve(value) or value
            continue
        try:
            result = evaluate(value, env, modules)
        except NotConstant:
            kept.append(node)
            continue
        if not is_small(result):
            kept.append(node)
            continue
        env[name] = result
        out.constants[name] = ConstantValue(node, annotation, result)
    for node in kept:
        if (aliases or variables) and isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            rewriter = _Annotations(aliases)
            node = rewriter.visit(copy.deepcopy(node))
            used = sorted(rewriter.used & variables)
            if used and isinstance(node, ast.FunctionDef):
                node.type_params = [*node.type_params, *(ast.TypeVar(name=v) for v in used)]
        out.body.append(node)
    if fail is not None:
        out.body, out.generators = compile_generators(_rewrite_classes(out.body, fail), fail)
    return out


def _rewrite_classes(body: list[ast.stmt], fail: Fail) -> list[ast.stmt]:
    rewriter = ClassRewriter(body, fail)
    out: list[ast.stmt] = []
    for node in body:
        if isinstance(node, ast.ClassDef) and _needs_rewriting(node) and rewriter.handles(node):
            out += rewriter.rewrite(node)
        else:
            out.append(node)
    if rewriter.constants:
        out = [
            replace_class_constants(n, rewriter) if isinstance(n, ast.FunctionDef) else n
            for n in out
        ]
    return out


_REWRITTEN_METHODS = frozenset(
    "__post_init__ __eq__ __enter__ __exit__ __iadd__ __isub__ __imul__ __itruediv__".split()
)


def _needs_rewriting(node: ast.ClassDef) -> bool:
    """Dataclasses with nothing but fields and ordinary methods are understood as they are."""
    if not node.decorator_list or node.bases:
        return True
    options = [k.arg for d in node.decorator_list if isinstance(d, ast.Call) for k in d.keywords]
    if set(options) - {"frozen", "order"}:
        return True
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            if any(is_type_of(n, "self") for n in ast.walk(item)):
                return True
            marks = {ast.unparse(d) for d in item.decorator_list}
            if item.name in _REWRITTEN_METHODS:
                return True
            if marks & {"classmethod", "override"} or any(m.endswith(".setter") for m in marks):
                return True
            if any(isinstance(n, ast.Constant) and n.value == node.name for n in ast.walk(item)):
                return True
        if isinstance(item, ast.AnnAssign) and "ClassVar" in ast.unparse(item.annotation):
            return True
        if isinstance(item, ast.Assign):
            return True
    return False


def _top_level_targets(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return []
    return [n.id for n in ast.walk(node) if isinstance(n, ast.Name) and _stores(n)]


def _stores(n: ast.Name) -> bool:
    return isinstance(n.ctx, (ast.Store, ast.Del))


def _assignment(node: ast.stmt) -> tuple[str | None, ast.expr | None, ast.expr | None]:
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        if isinstance(target, ast.Name):
            return target.id, None, node.value
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id, node.annotation, node.value
    return None, None, None
