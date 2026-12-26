"""The parts of a module that one of its functions depends on.

`@rust` compiles a single function. The imports, constants, classes and helper functions it uses
come from the file that defines it, with the helpers compiled in as private functions.
"""

from __future__ import annotations

import ast
import copy
import functools
from collections.abc import Callable
from pathlib import Path
from types import FunctionType
from typing import Any

from pyrs.errors import PyrsCompileError
from pyrs.frontend.decorators import cache_mark, cache_of
from pyrs.frontend.import_names import full_name
from pyrs.frontend.linker import Linker
from pyrs.frontend.names import reads
from pyrs.frontend.parser import ParsedSource, parse_file, parse_function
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


def parse_decorated(fn: Callable[..., Any]) -> tuple[ParsedSource, str]:
    """Parse the function given to `@rust` with everything in its file that it needs."""
    plain, marks = undecorated(fn)
    parsed = parse_function(plain)
    node = parsed.module.body[0]
    assert isinstance(node, ast.FunctionDef)
    path = Path(parsed.filename)
    try:
        linker = Linker(parse_file(path), path.resolve())
    except (OSError, PyrsCompileError):  # typed at a prompt
        linker = None
    marks += _outer_caches(node, linker.main.imported if linker else {}, parsed)
    node.decorator_list = [ast.fix_missing_locations(ast.copy_location(m, node)) for m in marks[:1]]
    if linker is None:
        return parsed, plain.__name__
    ast.increment_lineno(node, parsed.line_offset)
    return linker.around(node, frozenset(plain.__code__.co_freevars)), plain.__name__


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


def check_classes(module: ModuleIR, name: str, filename: str) -> None:
    """Instances made by Python's own class are not instances of the compiled copy."""
    outer = next((c.name for c in module.classes if c.exported), None)
    if outer is not None:
        raise PyrsCompileError(
            f"'{name}' takes or returns '{outer}' objects, which Python creates",
            filename=filename,
            hint="Pass plain values, or compile the whole file with 'pyrs build'",
        )
