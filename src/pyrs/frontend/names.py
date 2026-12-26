"""Which module-level names a statement binds and uses."""

from __future__ import annotations

import ast
import builtins
import copy
import re
from dataclasses import replace

from pyrs.errors import PyrsCompileError
from pyrs.frontend.constants import unsafe_use
from pyrs.frontend.parser import ParsedSource
from pyrs.frontend.prepare import ConstantValue
from pyrs.frontend.scopes import local_names
from pyrs.frontend.typecheck import lower_module

DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def bound_names(node: ast.stmt) -> set[str]:
    """Module-level names that `node` may bind."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split(".")[0] for a in node.names}
    return {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    } | {n.name for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def split_import(node: ast.stmt) -> list[ast.stmt]:
    """One statement for each name, so that one unsupported import does not hide the others."""
    if isinstance(node, ast.Import):
        return [ast.copy_location(ast.Import(names=[a]), node) for a in node.names]
    if isinstance(node, ast.ImportFrom):
        return [
            ast.copy_location(ast.ImportFrom(module=node.module, names=[a], level=node.level), node)
            for a in node.names
        ]
    return [node]


def reads(node: ast.AST) -> set[str]:
    """Names used in a definition, including those in quoted annotations."""
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    for ann in _annotations(node):
        for n in ast.walk(ann):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                names |= set(re.findall(r"[^\W\d]\w*", n.value))
    return names


def _annotations(node: ast.AST) -> list[ast.expr]:
    found: list[ast.expr | None] = []
    for n in ast.walk(node):
        if isinstance(n, (ast.arg, ast.AnnAssign)):
            found.append(n.annotation)
        elif isinstance(n, ast.FunctionDef):
            found.append(n.returns)
    return [a for a in found if a is not None]


def _locals(fn: ast.FunctionDef) -> set[str]:
    args = fn.args
    names = {a.arg for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg] if a}
    return names | {
        n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def uses(node: ast.FunctionDef | ast.ClassDef) -> set[str]:
    """Module-level names a function or class depends on."""
    if isinstance(node, ast.FunctionDef):
        return reads(node) - _locals(node)
    inside: set[str] = set()
    names: set[str] = set()
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            names |= reads(item) - _locals(item)
        else:
            names |= reads(item)
            inside |= bound_names(item)
    for part in (*node.bases, *node.decorator_list):
        names |= reads(part)
    return names - inside - {node.name}


def is_exception(node: ast.ClassDef, classes: dict[str, ast.ClassDef]) -> bool:
    for base in node.bases:
        name = ast.unparse(base)
        if name in classes and name != node.name and is_exception(classes[name], classes):
            return True
        known = getattr(builtins, name, None)
        if isinstance(known, type) and issubclass(known, BaseException):
            return True
    return False


def as_literal(const: ConstantValue) -> ast.stmt:
    """The constant with its value written out, so that it does not depend on other constants."""
    try:
        value = ast.parse(repr(const.value), mode="eval").body
    except (SyntaxError, RecursionError):
        return const.node
    if any(isinstance(n, ast.Name) and n.id in ("inf", "nan") for n in ast.walk(value)):
        return const.node
    for n in ast.walk(value):
        if isinstance(n, ast.expr):
            ast.copy_location(n, const.node)
    node = copy.copy(const.node)
    assert isinstance(node, (ast.Assign, ast.AnnAssign))
    node.value = value
    return node


def constant_is_safe(parsed: ParsedSource, name: str, node: ast.stmt, probe: ast.stmt) -> bool:
    """Whether compiled code may keep its own copy of a module-level constant."""
    module = ast.Module(body=[node, probe], type_ignores=[])
    try:
        ir = lower_module(replace(parsed, module=module), module_name="pyrs_probe")
    except PyrsCompileError:
        return False
    found = next((c for c in ir.constants if c.name == name), None)
    if found is None:
        return False

    def hides(fn: ast.AST) -> bool:
        return isinstance(fn, ast.FunctionDef) and name in local_names(fn)

    # The defining statement binds the name; every other statement may only read it.
    rest = [n for n in parsed.module.body if name not in bound_names(n) or _is_function(n)]
    body = ast.Module(body=rest, type_ignores=[])
    return unsafe_use(body, name, found.ty, hides) is None


def _is_function(node: ast.stmt) -> bool:
    return isinstance(node, DEFINITIONS)
