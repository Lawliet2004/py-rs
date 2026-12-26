"""The parts of a module that one of its functions depends on.

`@rust` compiles a single function. The imports, constants, classes and helper functions it uses
come from the file that defines it, with the helpers compiled in as private functions.
"""

from __future__ import annotations

import ast
import copy
import functools
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import FunctionType
from typing import Any

from pyrs.errors import PyrsCompileError
from pyrs.frontend.decorators import cache_mark, cache_of
from pyrs.frontend.library import full_name, imported_names
from pyrs.frontend.parser import ParsedSource, parse_file, parse_function
from pyrs.frontend.prepare import Prepared, prepare
from pyrs.hybrid import (
    as_literal,
    bound_names,
    constant_is_safe,
    is_exception,
    reads,
    split_import,
    uses,
)
from pyrs.ir import ModuleIR

_RUST = ("pyrs.rust", "pyrs.decorator.rust")


def undecorated(fn: Callable[..., Any]) -> tuple[FunctionType, list[ast.expr]]:
    """The plain function behind `fn`, and the decorators that compiled code has to apply."""
    marks: list[ast.expr] = []
    if isinstance(fn, functools._lru_cache_wrapper):
        marks.append(cache_mark(fn.cache_parameters()["maxsize"]))
        fn = fn.__wrapped__
    if not isinstance(fn, FunctionType) or hasattr(fn, "__wrapped__"):
        name = getattr(fn, "__name__", repr(fn))
        raise PyrsCompileError(
            f"@rust cannot compile '{name}' because another decorator has replaced it",
            hint="Put @rust below the other decorators, next to the function",
        )
    return fn, marks


@functools.lru_cache(maxsize=8)
def _parsed_file(path: str, mtime: int) -> tuple[ParsedSource, Prepared] | None:
    try:
        file = parse_file(path)
    except (OSError, PyrsCompileError):
        return None
    return file, prepare(file.module.body)


def parse_decorated(fn: Callable[..., Any]) -> tuple[ParsedSource, str]:
    """Parse the function given to `@rust` with everything in its file that it needs."""
    plain, marks = undecorated(fn)
    parsed = parse_function(plain)
    node = parsed.module.body[0]
    assert isinstance(node, ast.FunctionDef)
    try:
        path = Path(parsed.filename)
        file = _parsed_file(str(path), path.stat().st_mtime_ns)
    except OSError:
        file = None  # typed at a prompt
    marks += _outer_caches(node, imported_names(file[0].module) if file else {}, parsed)
    node.decorator_list = [ast.fix_missing_locations(ast.copy_location(m, node)) for m in marks[:1]]
    if file is None:
        return parsed, plain.__name__
    needed = _needed(*file, node, frozenset(plain.__code__.co_freevars))
    if not needed:
        return parsed, plain.__name__
    ast.increment_lineno(node, parsed.line_offset)
    module = ast.Module(body=[*needed, node], type_ignores=[])
    return replace(file[0], module=module), plain.__name__


def _outer_caches(
    node: ast.FunctionDef, imported: dict[str, str], parsed: ParsedSource
) -> list[ast.expr]:
    """Caches above `@rust`. A function that calls itself goes through them in CPython."""
    names = [
        full_name(d.func if isinstance(d, ast.Call) else d, imported) for d in node.decorator_list
    ]
    above = names[: next((i for i, name in enumerate(names) if name in _RUST), 0)]
    if not above or node.name not in reads(node):
        return []

    def fail(at: ast.AST, message: str, hint: str | None) -> Exception:
        return PyrsCompileError(
            f"'{node.name}' calls itself, and a decorator above @rust changes what that means",
            filename=parsed.filename,
            lineno=node.lineno + parsed.line_offset,
            hint=hint,
        )

    outer = copy.copy(node)
    outer.decorator_list = node.decorator_list[: len(above)]
    cache = cache_of(outer, imported, fail)
    return [] if cache is None else [cache_mark(cache.limit)]


def _needed(
    file: ParsedSource,
    prepared: Prepared,
    function: ast.FunctionDef,
    captured: frozenset[str],
) -> list[ast.stmt]:
    """Module-level statements that `function` depends on, in their original order."""
    body = [part for node in file.module.body for part in split_import(node)]
    defined: dict[str, list[ast.stmt]] = {}
    for stmt in body:
        for name in bound_names(stmt):
            defined.setdefault(name, []).append(stmt)
    changing = {
        name for n in ast.walk(file.module) if isinstance(n, ast.Global) for name in n.names
    }
    classes = {n.name: n for n in body if isinstance(n, ast.ClassDef)}
    imported = imported_names(file.module)
    unknown = {name for node in prepared.body for name in bound_names(node)}
    probe = ast.parse("def pyrs_probe() -> None:\n    pass").body[0]
    kept: dict[int, ast.stmt] = {}
    seen = {function.name, *captured}
    todo = [*(uses(function) - captured)]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        found = defined.get(name, [])
        if len(found) != 1 or name in changing:
            continue
        stmt = found[0]
        if isinstance(stmt, ast.FunctionDef):
            helper = copy.copy(stmt)
            helper.decorator_list = [
                d
                for d in stmt.decorator_list
                if full_name(d.func if isinstance(d, ast.Call) else d, imported) not in _RUST
            ]
            kept[id(stmt)] = helper
            todo += uses(helper)
        elif isinstance(stmt, ast.ClassDef):
            if not is_exception(stmt, classes):
                kept[id(stmt)] = stmt
                todo += uses(stmt)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            kept[id(stmt)] = stmt
        elif name in prepared.constants:
            literal = as_literal(prepared.constants[name])
            if constant_is_safe(file, name, literal, probe):
                kept[id(stmt)] = literal
        elif name not in unknown:  # an alias for a type
            kept[id(stmt)] = stmt
            todo += reads(stmt)
    return [kept[id(stmt)] for stmt in body if id(stmt) in kept]


def check_classes(module: ModuleIR, name: str, filename: str) -> None:
    """Instances made by Python's own class are not instances of the compiled copy."""
    outer = next((c.name for c in module.classes if c.exported), None)
    if outer is not None:
        raise PyrsCompileError(
            f"'{name}' takes or returns '{outer}' objects, which Python creates",
            filename=filename,
            hint="Pass plain values, or compile the whole file with 'pyrs build'",
        )
