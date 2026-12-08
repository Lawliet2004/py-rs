"""Python source extraction and AST parsing."""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyrs.errors import PyrsCompileError


@dataclass(frozen=True)
class ParsedSource:
    """Parsed Python AST alongside normalized source metadata."""

    module: ast.Module
    source: str
    filename: str
    line_offset: int = 0


def parse_source(source: str, *, filename: str = "<string>", line_offset: int = 0) -> ParsedSource:
    """Parse Python source string into an AST module."""
    dedented = textwrap.dedent(source)
    try:
        tree = ast.parse(dedented, filename=filename)
    except SyntaxError as exc:
        src_line: str | None = None
        if exc.lineno is not None:
            lines = dedented.splitlines()
            if 1 <= exc.lineno <= len(lines):
                src_line = lines[exc.lineno - 1]
        raise PyrsCompileError(
            f"Python syntax error: {exc.msg}",
            filename=filename,
            lineno=(exc.lineno + line_offset) if exc.lineno is not None else None,
            col_offset=(exc.offset - 1) if exc.offset is not None and exc.offset > 0 else None,
            source_line=src_line,
        ) from exc
    return ParsedSource(module=tree, source=dedented, filename=filename, line_offset=line_offset)


def parse_file(path: str | Path) -> ParsedSource:
    """Read and parse a Python file from disk."""
    file_path = Path(path)
    source = file_path.read_text(encoding="utf-8")
    return parse_source(source, filename=str(file_path), line_offset=0)


def parse_function(fn: Callable[..., Any]) -> ParsedSource:
    """Extract and parse the AST of a live Python function, stripping decorators."""
    try:
        lines, start_line = inspect.getsourcelines(fn)
    except (OSError, TypeError) as exc:
        raise PyrsCompileError(
            f"Cannot retrieve source code for function '{getattr(fn, '__name__', repr(fn))}'",
            hint="Define the function in a .py file rather than dynamically via exec/REPL",
        ) from exc

    filename = inspect.getsourcefile(fn) or "<unknown>"
    parsed = parse_source("".join(lines), filename=filename, line_offset=start_line - 1)

    if len(parsed.module.body) != 1 or not isinstance(parsed.module.body[0], ast.FunctionDef):
        raise PyrsCompileError(
            "Expected a single top-level function definition",
            filename=filename,
            lineno=start_line,
        )

    # Strip decorators so hashing and lowering operate solely on the function definition.
    func_node = parsed.module.body[0]
    func_node.decorator_list = []
    return parsed
