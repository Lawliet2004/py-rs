"""Bring in functions, classes and constants from other files of the same project.

`from .geometry import area` makes `area`, with everything it needs, part of the compiled module.
A definition keeps its name unless that name already means something else here; one that cannot be
brought in is left to the caller, which reports it or keeps the code that uses it in Python.
"""

from __future__ import annotations

import ast
import copy
import functools
from dataclasses import dataclass, field, replace
from pathlib import Path

from pyrs.errors import PyrsCompileError
from pyrs.frontend.decorators import cache_mark, cache_of
from pyrs.frontend.import_names import imported_names
from pyrs.frontend.library import exported_names, library_modules
from pyrs.frontend.names import (
    as_literal,
    bound_names,
    constant_is_safe,
    split_import,
    uses,
)
from pyrs.frontend.parser import ParsedSource, parse_file
from pyrs.frontend.prepare import Prepared, prepare
from pyrs.frontend.scopes import local_names

# Modules the compiler knows by name are never looked up as files.
KNOWN_MODULES = {"__future__", "math", "numpy", "typing", "dataclasses", "enum", "pyrs", "builtins"}


@dataclass(frozen=True)
class Origin:
    """Where a linked definition comes from."""

    path: Path
    name: str
    line: int
    value: object = None  # of a constant


@dataclass
class _File:
    path: Path
    parsed: ParsedSource
    prepared: Prepared
    statements: dict[str, list[ast.stmt]] = field(default_factory=dict)
    changing: set[str] = field(default_factory=set)
    symbols: dict[str, tuple[Path, str]] = field(default_factory=dict)
    modules: dict[str, Path] = field(default_factory=dict)
    imported: dict[str, str] = field(default_factory=dict)


def origin_of(node: ast.AST) -> Origin | None:
    return getattr(node, "pyrs_origin", None)


def find_module(importer: Path, module: str, level: int = 0) -> Path | None:
    """The file of a project module, seen from the file that imports it."""
    if level:
        root = importer.parent
        for _ in range(level - 1):
            root = root.parent
    else:
        if module.split(".")[0] in KNOWN_MODULES | library_modules():
            return None
        root = importer.parent
        while (root / "__init__.py").is_file():
            root = root.parent
    base = root.joinpath(*module.split(".")) if module else root
    for path in (base.with_name(f"{base.name}.py") if module else None, base / "__init__.py"):
        if path is not None and path.is_file():
            return path.resolve()
    return None


@functools.lru_cache(maxsize=256)
def _load(path: Path, mtime: int) -> _File | None:
    try:
        parsed = parse_file(path)
    except (OSError, PyrsCompileError, UnicodeDecodeError):
        return None
    return _describe(path, parsed)


def _describe(path: Path, parsed: ParsedSource) -> _File:
    file = _File(path, parsed, prepare(parsed.module.body), imported=imported_names(parsed.module))
    for node in parsed.module.body:
        for part in split_import(node):
            for name in bound_names(part):
                file.statements.setdefault(name, []).append(part)
            _describe_import(file, part)
    for n in ast.walk(parsed.module):
        if isinstance(n, ast.Global):
            file.changing.update(n.names)
        # `Config.LIMIT = 5` makes the definition of the class misleading.
        elif isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load):
            file.changing.add(ast.unparse(n.value))
    return file


def _describe_import(file: _File, node: ast.stmt) -> None:
    if isinstance(node, ast.ImportFrom):
        alias, module = node.names[0], node.module or ""
        name = alias.asname or alias.name
        source = find_module(file.path, module, node.level)
        inner = f"{module}.{alias.name}" if module else alias.name
        as_module = find_module(file.path, inner, node.level)
        if source is not None and not (as_module and _defines(source, alias.name) is False):
            file.symbols[name] = (source, alias.name)
        elif as_module is not None:
            file.modules[name] = as_module
    elif isinstance(node, ast.Import):
        alias = node.names[0]
        found = find_module(file.path, alias.name)
        if found is not None:
            file.modules[alias.asname or alias.name] = found


def _defines(path: Path, name: str) -> bool | None:
    """Whether a file binds `name`; None while two files that import each other are being read."""
    try:
        parsed = parse_file(path)
    except (OSError, PyrsCompileError, UnicodeDecodeError):
        return None
    return any(name in bound_names(node) for node in parsed.module.body)


_PROBE = ast.parse("def pyrs_probe() -> None:\n    pass").body[0]


class Linker:
    """Collects the definitions that one compilation needs from the files of a project."""

    def __init__(
        self, parsed: ParsedSource, path: Path, unusable: frozenset[tuple[Path, str]] = frozenset()
    ) -> None:
        self.main = _describe(path, parsed)
        self.unusable = unusable
        self.whole = False  # whether the main file is compiled as it is, instead of one function
        self.names: dict[tuple[Path, str], str | None] = {}
        self.taken = {
            name
            for n in ast.walk(parsed.module)
            for name in (getattr(n, "id", None), getattr(n, "name", None), getattr(n, "arg", None))
            if isinstance(name, str)
        }
        self.taken |= self.main.statements.keys()
        # `from geometry import area` does not stand in the way of `area` itself.
        self.taken -= {alias for alias, (_, name) in self.main.symbols.items() if alias == name}
        self.added: list[ast.stmt] = []

    def file(self, path: Path) -> _File | None:
        if path == self.main.path:
            return self.main
        try:
            return _load(path, path.stat().st_mtime_ns)
        except OSError:
            return None

    # --- finding definitions ---

    def need(self, path: Path, name: str) -> str | None:
        """Bring in `name` from the file at `path`; its name here, or None if it cannot be used."""
        key = (path, name)
        if key in self.names:
            return self.names[key]
        if key in self.unusable:
            return None
        file = self.file(path)
        if file is None:
            return None
        if name in file.symbols and len(file.statements.get(name, [])) == 1:
            self.names[key] = None
            self.names[key] = self.need(*file.symbols[name])
            return self.names[key]
        stmt = self._definition(file, name)
        if stmt is None:
            self.names[key] = None
            return None
        if file is self.main and self.whole:
            self.names[key] = name
            return name
        if self._has_import(name, stmt):
            self.names[key] = name
            return name
        final = self._free_name(file, name, stmt)
        self.names[key] = final
        if final is None:
            return None
        before = len(self.added)
        stmt = copy.deepcopy(stmt)
        if not self._prepare_definition(file, stmt) or not self._rewrite(file, stmt):
            self.names[key] = None
            del self.added[before:]
            return None
        self._rename(stmt, name, final)
        constant = file.prepared.constants.get(name)
        stmt.pyrs_origin = Origin(  # type: ignore[attr-defined]
            path, name, first_line(stmt), constant.value if constant else None
        )
        if isinstance(stmt, ast.ClassDef) and file is not self.main:
            stmt.pyrs_module = _dotted_name(path)  # type: ignore[attr-defined]
            stmt.pyrs_name = name  # type: ignore[attr-defined]
        for n in ast.walk(stmt):
            n.pyrs_file = file.parsed  # type: ignore[attr-defined]
        self.added.append(stmt)
        return final

    def _definition(self, file: _File, name: str) -> ast.stmt | None:
        """The one statement that defines `name`, if compiled code can rely on it."""
        found = file.statements.get(name, [])
        if len(found) != 1 or name in file.changing:
            return None
        stmt = found[0]
        if isinstance(stmt, ast.FunctionDef):
            return stmt
        if isinstance(stmt, ast.ClassDef):
            return stmt
        if isinstance(stmt, ast.ImportFrom):
            known = stmt.module in KNOWN_MODULES or stmt.names[0].name in (
                exported_names(stmt.module) if stmt.module in library_modules() else ()
            )
            return stmt if known and not stmt.level else None
        if isinstance(stmt, ast.Import):
            root = stmt.names[0].name
            return stmt if root in KNOWN_MODULES | library_modules() else None
        if name in file.prepared.constants:
            literal = as_literal(file.prepared.constants[name])
            return literal if constant_is_safe(file.parsed, name, literal, _PROBE) else None
        unknown = {b for node in file.prepared.body for b in bound_names(node)}
        return None if name in unknown else stmt  # an alias for a type

    def _has_import(self, name: str, stmt: ast.stmt) -> bool:
        """Whether the very same import is already there."""
        if not isinstance(stmt, (ast.Import, ast.ImportFrom)):
            return False
        known = self.main.statements.get(name, []) if self.whole else []
        return ast.dump(stmt) in map(ast.dump, [*known, *self.added])

    def _free_name(self, file: _File, name: str, stmt: ast.stmt) -> str | None:
        if file is self.main:
            return name
        if name not in self.taken:
            self.taken.add(name)
            return name
        if isinstance(stmt, ast.ClassDef):
            return None  # its name is visible in repr()
        base, n = f"{name}_from_{file.path.stem}", 1
        while base in self.taken:
            n += 1
            base = f"{name}_from_{file.path.stem}{n}"
        self.taken.add(base)
        return base

    def _prepare_definition(self, file: _File, stmt: ast.stmt) -> bool:
        if not isinstance(stmt, ast.FunctionDef) or not stmt.decorator_list:
            return True

        def fail(node: ast.AST, message: str, hint: str | None) -> Exception:
            return PyrsCompileError(message)

        first = first_line(stmt)
        try:
            cache = cache_of(stmt, file.imported, fail)
        except PyrsCompileError:
            return False
        marks = [] if cache is None else [cache_mark(cache.limit)]
        for mark in marks:
            mark.lineno = first
            ast.fix_missing_locations(mark)
        stmt.decorator_list = marks
        return True

    # --- rewriting references ---

    def _rename(self, stmt: ast.stmt, name: str, final: str) -> None:
        if name == final:
            return
        if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
            stmt.name = final
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            stmt.names[0].asname = final
        else:
            for n in ast.walk(stmt):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name:
                    n.id = final

    def _rewrite(self, file: _File, stmt: ast.stmt) -> bool:
        """Point the references in `stmt` at their names here; False if one has no meaning here."""
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            return True
        rewriter = _References(self, file)
        rewriter.visit(stmt)
        if rewriter.failed:
            return False
        if file is not self.main:
            # A builtin such as `max` must not be something else in the main file.
            free = uses(stmt) if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)) else set()
            other = {n for n in free - rewriter.known if n not in file.statements}
            if other & self.main.statements.keys():
                return False
        return True

    # --- the main file ---

    def link(self) -> ParsedSource:
        """The main file with everything it imports from the project brought in."""
        file = self.main
        self.whole = True
        if not file.symbols and not file.modules:
            return file.parsed
        body: list[ast.stmt] = []
        for node in copy.deepcopy(file.parsed.module.body):
            rewriter = _References(self, file, foreign_only=True)
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                node = rewriter.visit(node)
            body.append(node)
        # An import stays only for the names that could not be brought in.
        used = {n.id for s in body for n in ast.walk(s) if isinstance(n, ast.Name)}
        kept: list[ast.stmt] = []
        for node in body:
            for part in split_import(node):
                names = bound_names(part) if isinstance(part, (ast.Import, ast.ImportFrom)) else ()
                linked = names and all(n in file.symbols or n in file.modules for n in names)
                if not (linked and self._replaced(names, used)):
                    kept.append(part)
        module = ast.Module(body=_after_future(kept, self.added), type_ignores=[])
        return self.finish(module)

    def around(self, function: ast.FunctionDef, captured: frozenset[str]) -> ParsedSource:
        """One function of the main file with the definitions it uses, wherever they are."""
        self.names[self.main.path, function.name] = function.name
        rewriter = _References(self, self.main)
        rewriter.hidden = set(captured)
        node = rewriter.visit(function)
        return self.finish(ast.Module(body=[*self.added, node], type_ignores=[]))

    def _replaced(self, names: set[str], used: set[str]) -> bool:
        for name in names:
            if name in self.main.symbols:
                if self.names.get(self.main.symbols[name], None) is None and name in used:
                    return False
            elif name in used:
                return False
        return True

    def finish(self, module: ast.Module) -> ParsedSource:
        """Errors in a linked definition refer to its own file but resolve names in `module`."""
        sources: dict[int, ParsedSource] = {}
        for stmt in module.body:
            for n in ast.walk(stmt):
                own = getattr(n, "pyrs_file", None)
                if own is not None:
                    linked = sources.setdefault(id(own), replace(own, module=module))
                    n.pyrs_source = linked  # type: ignore[attr-defined]
                    del n.pyrs_file  # type: ignore[attr-defined]
        return replace(self.main.parsed, module=module)


class _References(ast.NodeTransformer):
    """Replace references to module-level names by the names those have in the main file."""

    def __init__(self, linker: Linker, file: _File, *, foreign_only: bool = False) -> None:
        self.linker = linker
        self.file = file
        self.foreign_only = foreign_only
        self.hidden: set[str] = set()
        self.known: set[str] = set()
        self.failed = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        outer = self.hidden
        self.hidden = outer | local_names(node)
        node.args = self.visit(node.args)
        node.body = [self.visit(s) for s in node.body]
        if node.returns is not None:
            node.returns = self.annotation(node.returns)
        self.hidden = outer
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        outer = self.hidden
        self.hidden = outer | {a.arg for a in node.args.args}
        self.generic_visit(node)
        self.hidden = outer
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        if node.annotation is not None:
            node.annotation = self.annotation(node.annotation)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        self.generic_visit(node)
        node.annotation = self.annotation(node.annotation)
        return node

    def annotation(self, node: ast.expr) -> ast.expr:
        """Quoted annotations refer to names too."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                parsed = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return node
            for n in ast.walk(parsed):
                ast.copy_location(n, node)
            node = parsed
        new = self.visit(node)
        assert isinstance(new, ast.expr)
        return new

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        path = _dotted(node.value)
        if path in self.file.modules and path.split(".")[0] not in self.hidden:
            final = self.linker.need(self.file.modules[path], node.attr)
            if final is not None and final not in self.hidden:
                self.known.add(final)
                return ast.copy_location(ast.Name(final, node.ctx), node)
            self.failed = True
            return node
        node.value = self.visit(node.value)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        name = node.id
        if name in self.hidden or not isinstance(node.ctx, ast.Load):
            return node
        if name in self.file.symbols:
            final = self.linker.need(*self.file.symbols[name])
        elif self.foreign_only or name not in self.file.statements:
            return node
        else:
            final = self.linker.need(self.file.path, name)
        if final is None or final in self.hidden:
            self.failed = True
            return node
        self.known.add(final)
        return ast.copy_location(ast.Name(final, node.ctx), node)


def _dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = _dotted(node.value)
        return f"{owner}.{node.attr}" if owner else ""
    return ""


def _dotted_name(path: Path) -> str:
    """The name under which Python imports a file."""
    parts = [] if path.stem == "__init__" else [path.stem]
    folder = path.parent
    while (folder / "__init__.py").is_file():
        parts.insert(0, folder.name)
        folder = folder.parent
    return ".".join(parts)


def first_line(stmt: ast.stmt) -> int:
    decorators = getattr(stmt, "decorator_list", [])
    return min([stmt.lineno, *(d.lineno for d in decorators)])


def _after_future(body: list[ast.stmt], added: list[ast.stmt]) -> list[ast.stmt]:
    first = [n for n in body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    return [*first, *added, *(n for n in body if n not in first)]


def load_project_file(path: str | Path) -> ParsedSource:
    """Parse a file together with everything it uses from other files of its project."""
    return Linker(parse_file(path), Path(path).resolve()).link()
