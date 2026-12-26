"""Hybrid execution: compile what can be compiled and leave everything else on CPython.

Code that calls PyTorch, TensorFlow, Matplotlib or any other library cannot become Rust, and does
not need to: those libraries already run native kernels. What benefits is the typed pure-Python
code around them. This module finds those functions, compiles them, and keeps the original Python
function behind each one for inputs that compiled code cannot represent.
"""

from __future__ import annotations

import ast
import builtins
import copy
import functools
import inspect
import re
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import FunctionType, ModuleType
from typing import Any

from pyrs.errors import PyrsBuildError, PyrsCompileError
from pyrs.frontend.constants import unsafe_use
from pyrs.frontend.decorators import cache_of
from pyrs.frontend.library import imported_names
from pyrs.frontend.parser import ParsedSource, parse_file
from pyrs.frontend.prepare import ConstantValue, prepare
from pyrs.frontend.scopes import local_names
from pyrs.frontend.typecheck import lower_module
from pyrs.ir import ArrayType, CallExpr, FunctionIR, ModuleIR, ParamMode, walk


@dataclass(frozen=True)
class FunctionReport:
    """Whether one top-level function can be compiled, and why not if it cannot."""

    name: str
    lineno: int
    compiled: bool
    reason: str | None = None


@dataclass(frozen=True)
class AccelerationReport:
    """Result of analysing or accelerating one module."""

    filename: str
    functions: tuple[FunctionReport, ...]

    @property
    def compiled(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.functions if f.compiled)

    @property
    def skipped(self) -> dict[str, str]:
        return {f.name: f.reason or "" for f in self.functions if not f.compiled}

    def __str__(self) -> str:
        lines = [
            f"{self.filename}: {len(self.compiled)} of {len(self.functions)} "
            "top-level functions compile to Rust"
        ]
        width = max((len(f.name) for f in self.functions), default=0)
        for f in self.functions:
            status = "rust   " if f.compiled else "python "
            detail = f"  {f.reason}" if f.reason else ""
            lines.append(f"  {status}{f.name:<{width}}  line {f.lineno}{detail}".rstrip())
        return "\n".join(lines)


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


def _lower(
    parsed: ParsedSource, body: list[ast.stmt], exports: frozenset[str] | None = None
) -> ModuleIR | str:
    """The compiled form of `body` as a module, or the reason it does not compile."""
    module = ast.Module(body=body, type_ignores=[])
    try:
        return lower_module(
            replace(parsed, module=module), module_name="pyrs_probe", exports=exports
        )
    except PyrsCompileError as exc:
        return exc.message
    except RecursionError:
        return "Function is nested too deeply to analyse"


def _accepts(parsed: ParsedSource, body: list[ast.stmt]) -> str | None:
    """Return None if `body` compiles as a module, else the reason it does not."""
    result = _lower(parsed, body)
    return result if isinstance(result, str) else None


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


@dataclass(frozen=True)
class _Plan:
    report: AccelerationReport
    shared: list[ast.stmt]
    # Compiled definitions. Those in `inner` can be used by others, but not from Python.
    functions: dict[str, ast.FunctionDef | ast.ClassDef]
    constants: dict[str, Any] = field(default_factory=dict)
    inner: dict[str, str] = field(default_factory=dict)
    skipped_classes: dict[str, str] = field(default_factory=dict)

    def closure(self, name: str) -> list[ast.stmt]:
        """`name` with every compiled definition it needs, plus shared constants and imports."""
        needed: set[str] = set()
        todo = [name]
        while todo:
            cur = todo.pop()
            if cur not in needed:
                needed.add(cur)
                todo += reads(self.functions[cur]) & self.functions.keys()
        # Constants and generic functions are only worth analysing where they are used.
        used = {name for f in needed for name in reads(self.functions[f])}
        for node in reversed(self.shared):
            if isinstance(node, ast.FunctionDef) and node.name in used:
                used |= reads(node)
        shared = [
            node
            for node in self.shared
            if isinstance(node, (ast.Import, ast.ImportFrom)) or bound_names(node) & used
        ]
        return [*shared, *(f for n, f in self.functions.items() if n in needed)]


def _plan(parsed: ParsedSource, stale: frozenset[str] = frozenset()) -> _Plan:
    prepared = prepare(parsed.module.body)
    body = [part for node in prepared.body for part in split_import(node)]
    times_bound: dict[str, int] = {}
    for node in body:
        for name in bound_names(node):
            times_bound[name] = times_bound.get(name, 0) + 1
    rebound = {n for n, count in times_bound.items() if count > 1}
    rebound |= {g for n in ast.walk(parsed.module) if isinstance(n, ast.Global) for g in n.names}

    # A module needs at least one function to be compiled.
    probe = ast.parse("def pyrs_probe() -> None:\n    pass").body[0]
    shared: list[ast.stmt] = []
    constants: dict[str, Any] = {}
    opaque: set[str] = set(rebound)
    for name, const in prepared.constants.items():
        node = as_literal(const)
        if name not in stale and constant_is_safe(parsed, name, node, probe):
            shared.append(node)
            constants[name] = const.value
        else:
            opaque.add(name)
    all_functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    classes = {n.name: n for n in body if isinstance(n, ast.ClassDef)}
    # `Config.LIMIT = 5` anywhere makes the definition of the class misleading.
    patched = {
        n.value.id
        for n in ast.walk(parsed.module)
        if isinstance(n, ast.Attribute)
        and isinstance(n.ctx, (ast.Store, ast.Del))
        and isinstance(n.value, ast.Name)
    }
    usable_classes = {
        name
        for name, n in classes.items()
        if name not in rebound | patched and not is_exception(n, classes)
    }
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if isinstance(node, ast.FunctionDef) and node.type_params and node.name not in rebound:
                shared.append(node)
            all_functions.append(node)
            continue
        if isinstance(node, ast.ClassDef) and node.name in usable_classes:
            continue
        names = bound_names(node)
        usable = (
            isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign))
            and not names & rebound
            and _accepts(parsed, [node, probe]) is None
        )
        if usable:
            shared.append(node)
        else:
            # Exceptions stay in Python: a compiled copy would be a different type.
            opaque |= names

    imported = imported_names(parsed.module)
    # `f.cache_info()` counts calls that compiled code makes without Python noticing.
    inspected = {
        ast.unparse(n.value)
        for n in ast.walk(parsed.module)
        if isinstance(n, ast.Attribute) and n.attr in ("cache_info", "cache_clear")
    }
    reasons: dict[str, str] = {}
    candidates: dict[str, ast.FunctionDef | ast.ClassDef] = {}
    for fn in all_functions:
        if fn.name in rebound:
            reasons[fn.name] = "The name is bound more than once in the module"
        elif isinstance(fn, ast.AsyncFunctionDef):
            reasons[fn.name] = "Async functions are not supported"
        elif "*" in times_bound:
            reasons[fn.name] = "A star import may redefine any name in this module"
        elif fn.type_params:
            reasons[fn.name] = "Generic: compiled into the functions that call it"
        elif fn.decorator_list and not _is_cached(fn, imported):
            reasons[fn.name] = "Decorated functions are left unchanged"
        elif fn.name in inspected:
            reasons[fn.name] = "The module inspects or clears the cache of this function"
        else:
            candidates[fn.name] = fn

    generic = {n.name for n in shared if isinstance(n, ast.FunctionDef)}
    if "*" not in times_bound:
        order = {n.name: i for i, n in enumerate(body) if isinstance(n, (*_DEFINITIONS,))}
        candidates |= {n: classes[n] for n in usable_classes}
        candidates = dict(sorted(candidates.items(), key=lambda item: order[item[0]]))
    plan = _Plan(AccelerationReport(parsed.filename, ()), shared, candidates)
    changed = True
    while changed:
        changed = False
        unavailable = opaque | (reasons.keys() - generic)
        for name, node in list(candidates.items()):
            blocked = sorted(uses(node) & unavailable)
            if blocked:
                reason = f"Uses '{blocked[0]}', which stays in Python"
                if blocked[0] in classes and blocked[0] in reasons:
                    reason += f" ({reasons[blocked[0]]})"
            else:
                body = plan.closure(name)
                found = _accepts(parsed, [*body, probe] if name in classes else body)
                if found is None:
                    continue
                reason = found
            reasons[name] = reason
            del candidates[name]
            changed = True
            break
    for name in candidates:
        if name in classes:
            plan.inner[name] = "Classes stay in Python"
            continue
        ir = _lower(parsed, plan.closure(name), frozenset({name}))
        if isinstance(ir, str):
            plan.inner[name] = ir
        elif outer := next((c.name for c in ir.classes if c.exported), None):
            plan.inner[name] = (
                f"Takes or returns '{outer}' objects, which Python creates "
                "(compiled where other compiled functions call it)"
            )
    # A combined build must compile too; interprocedural inference sees all callers there.
    functions = tuple(
        FunctionReport(
            f.name,
            f.lineno,
            f.name in candidates and f.name not in plan.inner,
            reasons.get(f.name) or plan.inner.get(f.name),
        )
        for f in all_functions
    )
    report = AccelerationReport(parsed.filename, functions)
    skipped = {name: reason for name, reason in reasons.items() if name in classes}
    return replace(plan, report=report, constants=constants, skipped_classes=skipped)


def _is_cached(fn: ast.FunctionDef, imported: dict[str, str]) -> bool:
    """Whether the only decorators are `functools.cache` and `functools.lru_cache`."""

    def fail(node: ast.AST, message: str, hint: str | None) -> Exception:
        return PyrsCompileError(message)

    try:
        return cache_of(fn, imported, fail) is not None
    except PyrsCompileError:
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


_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _is_function(node: ast.stmt) -> bool:
    return isinstance(node, _DEFINITIONS)


def _is_unchanged(live: object, node: ast.FunctionDef | ast.ClassDef, module: str) -> bool:
    """Whether a function or class is still the one in the source file, not a replacement."""
    if isinstance(node, ast.FunctionDef):
        if node.decorator_list and isinstance(live, functools._lru_cache_wrapper):
            live = live.__wrapped__
        return (
            isinstance(live, FunctionType)
            and live.__module__ == module
            and live.__code__.co_firstlineno
            == min([node.lineno, *(d.lineno for d in node.decorator_list)])
        )
    if not isinstance(live, type) or live.__module__ != module:
        return False
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            method = inspect.getattr_static(live, item.name, None)
            method = getattr(method, "__func__", getattr(method, "fget", method))
            first = min([item.lineno, *(d.lineno for d in item.decorator_list)])
            if not isinstance(method, FunctionType) or method.__code__.co_firstlineno != first:
                return False
    return True


def _locals(fn: ast.FunctionDef) -> set[str]:
    args = fn.args
    names = {a.arg for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]}
    return names | {
        n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def analyze_file(path: str | Path) -> AccelerationReport:
    """Report which top-level functions of a Python file can be compiled."""
    return _plan(parse_file(path)).report


def with_fallback(
    compiled: Callable[..., Any],
    original: Callable[..., Any],
    fn_ir: FunctionIR,
    *,
    has_output: bool = False,
) -> Callable[..., Any]:
    """Call `compiled`, repeating the call in Python for inputs that Rust cannot represent.

    Compiled functions have no side effects other than writing to NumPy arguments and printing
    (`has_output`), so a call that failed can be repeated safely unless it does one of these.
    """
    writes = has_output or any(
        isinstance(p.ty, ArrayType) and p.mode == ParamMode.BORROW_MUT for p in fn_ir.params
    )
    if writes:

        @functools.wraps(original)
        def direct(*args: Any, **kwargs: Any) -> Any:
            return compiled(*args, **kwargs)

        result: Any = direct
    else:

        @functools.wraps(original)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            try:
                return compiled(*args, **kwargs)
            except (OverflowError, TypeError):
                pass
            return original(*args, **kwargs)

        result = guarded
    result.__pyrs_compiled__ = compiled
    return result  # type: ignore[no-any-return]


def functions_with_output(module_ir: ModuleIR) -> set[str]:
    """Functions that may print, directly or through the functions they call."""
    calls = {
        f.name: {n.func_name for n in walk(f) if isinstance(n, CallExpr)}
        for f in module_ir.functions
    }
    if any(isinstance(n, CallExpr) and n.func_name == "__print" for n in walk(module_ir.classes)):
        return set(calls)
    found = {name for name, used in calls.items() if "__print" in used}
    while more := {n for n, used in calls.items() if used & found} - found:
        found |= more
    return found


def _same(live: object, value: object) -> bool:
    """Equality that also tells 1 from 1.0 and True, at any depth."""
    if type(live) is not type(value):
        return False
    if isinstance(live, dict) and isinstance(value, dict):
        return _same(list(live.items()), list(value.items()))
    if isinstance(live, (list, tuple)) and isinstance(value, (list, tuple)):
        return len(live) == len(value) and all(map(_same, live, value))
    if isinstance(live, set):
        return live == value and {type(x) for x in live} == {type(x) for x in value}  # type: ignore[attr-defined]
    return repr(live) == repr(value)


def accelerate(
    target: ModuleType | str | None = None,
    *,
    cache_dir: str | Path | None = None,
    strict: bool = False,
) -> AccelerationReport:
    """Replace every compilable function of a module with a native version.

    Pass a module, a module name, or nothing to accelerate the calling module (put the call at the
    end of the file). Functions that use libraries or unsupported syntax are left untouched.
    With `strict=False`, a missing Rust toolchain only produces a warning.
    """
    from pyrs.decorator import build_parsed

    if target is None:
        target = sys._getframe(1).f_globals["__name__"]
    module = sys.modules[target] if isinstance(target, str) else target
    filename = getattr(module, "__file__", None)
    if filename is None or not filename.endswith(".py"):
        raise PyrsCompileError(f"Module '{module.__name__}' has no Python source file")

    parsed = parse_file(filename)
    plan = _plan(parsed)
    stale = {n for n, v in plan.constants.items() if not _same(getattr(module, n, None), v)}
    if stale:
        # Something changed these constants after they were defined.
        plan = _plan(parsed, frozenset(stale))
    # Skip functions that were replaced at runtime, for example by monkeypatching.
    replaced = {
        name
        for name, node in plan.functions.items()
        if not _is_unchanged(getattr(module, name, None), node, module.__name__)
    }
    while more := {
        n for n, node in plan.functions.items() if n not in replaced and uses(node) & replaced
    }:
        replaced |= more
    kept = {n: node for n, node in plan.functions.items() if n not in replaced}
    plan = replace(plan, functions=kept)
    live = {name: getattr(module, name) for name in kept if name not in plan.inner}
    if not live:
        return plan.report

    everything: list[ast.stmt] = [*plan.shared, *kept.values()]
    bodies = [(everything, list(live))]
    failures: dict[str, str] = {}
    while bodies:
        body, names = bodies.pop()
        unit = replace(parsed, module=ast.Module(body=body, type_ignores=[]))
        try:
            native, module_ir = build_parsed(unit, exports=frozenset(names), cache_dir=cache_dir)
        except (PyrsCompileError, PyrsBuildError, OSError) as exc:
            if strict:
                raise
            if len(names) > 1 and not isinstance(exc, OSError):
                # One function should not cost the others their native version.
                bodies += [(plan.closure(n), [n]) for n in names]
                continue
            reason = getattr(exc, "message", None) or str(exc).splitlines()[0]
            failures.update(dict.fromkeys(names, reason))
            warnings.warn(
                f"pyrs: {', '.join(names)} stay in Python: {exc}", RuntimeWarning, stacklevel=2
            )
            continue
        by_name = {f.name: f for f in module_ir.functions}
        printing = functions_with_output(module_ir)
        for name in names:
            original = live[name]
            cached = isinstance(original, functools._lru_cache_wrapper)
            wrapped = with_fallback(
                getattr(native, name),
                original.__wrapped__ if cached else original,
                by_name[name],
                has_output=name in printing,
            )
            if cached:  # keeps cache_info() and the other attributes
                wrapped = functools.lru_cache(**original.cache_parameters())(wrapped)
            setattr(module, name, wrapped)

    functions = []
    for f in plan.report.functions:
        if f.compiled and f.name not in live:
            f = replace(f, compiled=False, reason="The function was replaced at runtime")
        elif f.name in failures:
            f = replace(f, compiled=False, reason=failures[f.name])
        functions.append(f)
    return AccelerationReport(plan.report.filename, tuple(functions))
