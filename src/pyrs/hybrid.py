"""Hybrid execution: compile what can be compiled and leave everything else on CPython.

Code that calls PyTorch, TensorFlow, Matplotlib or any other library cannot become Rust, and does
not need to: those libraries already run native kernels. What benefits is the typed pure-Python
code around them. This module finds those functions, compiles them, and keeps the original Python
function behind each one for inputs that compiled code cannot represent.
"""

from __future__ import annotations

import ast
import functools
import inspect
import random
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import FunctionType, ModuleType
from typing import Any

from pyrs.errors import ArgumentMismatch, PyrsBuildError, PyrsCompileError
from pyrs.frontend.decorators import cache_of
from pyrs.frontend.function_values import callable_aliases
from pyrs.frontend.import_names import imported_names
from pyrs.frontend.library import is_template
from pyrs.frontend.linker import Linker, Origin, first_line, origin_of
from pyrs.frontend.names import (
    DEFINITIONS,
    as_literal,
    bound_names,
    constant_is_safe,
    is_exception,
    reads,
    split_import,
    uses,
)
from pyrs.frontend.parser import ParsedSource, parse_file
from pyrs.frontend.prepare import prepare
from pyrs.frontend.typecheck import lower_module
from pyrs.ir import (
    ArrayType,
    CallExpr,
    ConstExpr,
    DictCompExpr,
    ForDictItemsStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForRangeStmt,
    ForZipStmt,
    FunctionIR,
    ListCompExpr,
    ModuleIR,
    ParamMode,
    SetCompExpr,
    WhileStmt,
    walk,
)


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


def _lower(
    parsed: ParsedSource, body: list[ast.stmt], exports: frozenset[str] | None = None
) -> ModuleIR | str:
    """The compiled form of `body` as a module, or the reason it does not compile."""
    module = ast.Module(body=body, type_ignores=[])
    if exports is None and any(origin_of(node) for node in body):
        # Definitions from other files are not callable from Python.
        exports = frozenset(
            node.name
            for node in body
            if isinstance(node, ast.FunctionDef)
            and origin_of(node) is None
            and not node.name.startswith("_")
        )
    try:
        return lower_module(
            replace(parsed, module=module),
            module_name="pyrs_probe",
            exports=exports,
            home="pyrs_probe" if exports is not None else None,
            exact_numbers=True,
        )
    except PyrsCompileError as exc:
        return exc.message
    except RecursionError:
        return "Function is nested too deeply to analyse"


def _accepts(parsed: ParsedSource, body: list[ast.stmt], name: str | None = None) -> str | None:
    """Return None if `body` compiles as a module, else the reason it does not.

    A module that only gives away the function `name` can do more with objects of its classes.
    """
    result = _lower(parsed, body)
    if isinstance(result, str) and name is not None:
        result = _lower(parsed, body, frozenset({name}))
    return result if isinstance(result, str) else None


@dataclass(frozen=True)
class _Plan:
    report: AccelerationReport
    shared: list[ast.stmt]
    # Compiled definitions. Those in `inner` can be used by others, but not from Python.
    functions: dict[str, ast.FunctionDef | ast.ClassDef]
    constants: dict[str, Any] = field(default_factory=dict)
    inner: dict[str, str] = field(default_factory=dict)
    skipped_classes: dict[str, str] = field(default_factory=dict)
    # What names of the module and definitions from other files stand for, to compare with reality.
    aliases: dict[str, tuple[Path, str]] = field(default_factory=dict)
    linked: list[ast.stmt] = field(default_factory=list)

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
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in used:
                used |= reads(node)
        shared = [
            node
            for node in self.shared
            if isinstance(node, (ast.Import, ast.ImportFrom)) or bound_names(node) & used
        ]
        return [*shared, *(f for n, f in self.functions.items() if n in needed)]


def _plan(
    parsed: ParsedSource,
    stale: frozenset[str] = frozenset(),
    unusable: frozenset[tuple[Path, str]] = frozenset(),
) -> _Plan:
    linker = Linker(parsed, Path(parsed.filename).resolve(), unusable)
    parsed = linker.link()
    prepared = prepare(parsed.module.body)
    body = [part for node in prepared.body for part in split_import(node)]
    times_bound: dict[str, int] = {}
    for node in body:
        for name in bound_names(node):
            times_bound[name] = times_bound.get(name, 0) + 1
    rebound_top = {n for n, count in times_bound.items() if count > 1}
    global_names = {
        g for n in ast.walk(parsed.module) if isinstance(n, ast.Global) for g in n.names
    }
    rebound = rebound_top | global_names
    mutable_globals: set[str] = set()
    for node in body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in global_names and node.target.id not in rebound_top:
                mutable_globals.add(node.target.id)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in global_names
            and node.targets[0].id not in rebound_top
            and isinstance(node.value, (ast.Constant, ast.UnaryOp))
        ):
            mutable_globals.add(node.targets[0].id)

    # A module needs at least one function to be compiled.
    probe = ast.parse("def pyrs_probe() -> None:\n    pass").body[0]
    shared: list[ast.stmt] = []
    constants: dict[str, Any] = {}
    opaque: set[str] = set(rebound - mutable_globals)
    for name, const in prepared.constants.items():
        node = as_literal(const)
        if name not in stale and constant_is_safe(parsed, name, node, probe):
            shared.append(node)
            if origin_of(const.node) is None:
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
    exceptions: list[ast.stmt] = []
    aliases = callable_aliases(body)
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                isinstance(node, ast.FunctionDef)
                and is_template(node, aliases)
                and node.name not in rebound
            ):
                shared.append(node)
            all_functions.append(node)
            continue
        if isinstance(node, ast.ClassDef) and node.name in usable_classes:
            continue
        names = bound_names(node)
        is_mut_global = bool(names) and names <= mutable_globals and not names & patched
        usable = isinstance(
            node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.ClassDef)
        ) and (
            (
                not names & (rebound | patched)
                and _accepts(parsed, [*exceptions, node, probe]) is None
            )
            or (
                is_mut_global and _accepts(parsed, [*exceptions, node, probe], "pyrs_probe") is None
            )
        )
        if usable:
            shared.append(node)
            if isinstance(node, ast.ClassDef):
                exceptions.append(node)
        else:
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
        elif is_template(fn, aliases):
            reasons[fn.name] = "Compiled into the functions that call it"
        elif fn.decorator_list and not _is_cached(fn, imported):
            reasons[fn.name] = "Decorated functions are left unchanged"
        elif fn.name in inspected:
            reasons[fn.name] = "The module inspects or clears the cache of this function"
        else:
            candidates[fn.name] = fn

    generic = {n.name for n in shared if isinstance(n, ast.FunctionDef)}
    if "*" not in times_bound:
        order = {n.name: i for i, n in enumerate(body) if isinstance(n, DEFINITIONS)}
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
                found = (
                    _accepts(parsed, [*body, probe])
                    if name in classes
                    else _accepts(parsed, body, name)
                )
                if found is None:
                    continue
                reason = found
            reasons[name] = reason
            del candidates[name]
            changed = True
            break
    for name in candidates:
        if name in classes or origin_of(candidates[name]) is not None:
            plan.inner[name] = "Stays in Python"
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
        if origin_of(f) is None
    )
    report = AccelerationReport(parsed.filename, functions)
    skipped = {name: reason for name, reason in reasons.items() if name in classes}
    return replace(
        plan,
        report=report,
        constants=constants,
        skipped_classes=skipped,
        aliases=linker.main.symbols,
        linked=[node for node in parsed.module.body if origin_of(node) is not None],
    )


def _is_cached(fn: ast.FunctionDef, imported: dict[str, str]) -> bool:
    """Whether the only decorators are `functools.cache` and `functools.lru_cache`."""

    def fail(node: ast.AST, message: str, hint: str | None) -> Exception:
        return PyrsCompileError(message)

    try:
        return cache_of(fn, imported, fail) is not None
    except PyrsCompileError:
        return False


def _changed_links(plan: _Plan, module: ModuleType) -> set[tuple[Path, str]]:
    """Definitions from other files that are no longer what their files say."""
    homes = {
        Path(m.__file__).resolve(): m
        for m in list(sys.modules.values())
        if isinstance(m, ModuleType) and isinstance(getattr(m, "__file__", None), str)
    }
    missing = object()

    def is_changed(node: ast.stmt, origin: Origin) -> bool:
        home = homes.get(origin.path)
        live = getattr(home, origin.name, missing)
        if home is None or live is missing:
            return True
        if getattr(node, "pyrs_module", home.__name__) != home.__name__:
            return True
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            return not _is_unchanged(live, node, home.__name__)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False
        return origin.value is not None and not _same(live, origin.value)

    changed = {
        (origin.path, origin.name)
        for node in plan.linked
        if (origin := origin_of(node)) and is_changed(node, origin)
    }
    for alias, (path, name) in plan.aliases.items():
        live = _original(getattr(module, alias, missing))
        if path in homes and live is not _original(getattr(homes[path], name, missing)):
            changed.add((path, name))
    return changed


def _original(live: Any) -> Any:
    """The function behind the cache or compiled version that stands for it."""
    while hasattr(live, "__pyrs_compiled__") or isinstance(live, functools._lru_cache_wrapper):
        live = live.__wrapped__
    return live


def _is_unchanged(live: object, node: ast.FunctionDef | ast.ClassDef, module: str) -> bool:
    """Whether a function or class is still the one in the source file, not a replacement."""
    if isinstance(node, ast.FunctionDef):
        live = _original(live)
        return (
            isinstance(live, FunctionType)
            and live.__module__ == module
            and live.__code__.co_firstlineno == first_line(node)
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


def analyze_file(path: str | Path) -> AccelerationReport:
    """Report which top-level functions of a Python file can be compiled."""
    return _plan(parse_file(path)).report


def with_fallback(
    compiled: Callable[..., Any],
    original: Callable[..., Any],
    fn_ir: FunctionIR,
    *,
    has_output: bool = False,
    uses_random: bool = False,
) -> Callable[..., Any]:
    """Call `compiled`, repeating the call in Python for inputs that Rust cannot represent.

    Compiled functions have no side effects other than writing to NumPy arguments, printing
    (`has_output`) and drawing random numbers, so a call that failed can be repeated safely unless
    it does one of the first two. Arguments that do not fit are found before anything runs.
    """
    writes = has_output or any(
        isinstance(p.ty, ArrayType) and p.mode == ParamMode.BORROW_MUT for p in fn_ir.params
    )
    if writes:

        @functools.wraps(original)
        def direct(*args: Any, **kwargs: Any) -> Any:
            try:
                return compiled(*args, **kwargs)
            except ArgumentMismatch:
                pass
            return original(*args, **kwargs)

        result: Any = direct
    elif uses_random:

        @functools.wraps(original)
        def replayed(*args: Any, **kwargs: Any) -> Any:
            state = random.getstate()
            try:
                return compiled(*args, **kwargs)
            except (OverflowError, TypeError):
                random.setstate(state)
            return original(*args, **kwargs)

        result = replayed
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


def _functions_with(module_ir: ModuleIR, wanted: Callable[[object], bool]) -> set[str]:
    """Functions that contain such a node, directly or through functions they call."""
    if any(map(wanted, walk(module_ir.classes))):
        return {f.name for f in module_ir.functions}
    calls = {
        f.name: {n.func_name for n in walk(f) if isinstance(n, CallExpr)}
        for f in module_ir.functions
    }
    found = {f.name for f in module_ir.functions if any(map(wanted, walk(f)))}
    while more := {name for name, used in calls.items() if used & found} - found:
        found |= more
    return found


def functions_with_output(module_ir: ModuleIR) -> set[str]:
    """Functions that print, or wait: repeating them would show."""
    return _functions_with(
        module_ir,
        lambda n: (
            (isinstance(n, CallExpr) and n.func_name == "__print")
            or _python_function(n) == "time.sleep"
        ),
    )


def functions_with_random(module_ir: ModuleIR) -> set[str]:
    """Functions that change the state of Python's random numbers."""
    return _functions_with(module_ir, lambda n: _python_function(n).startswith("random."))


_LOOPS = (WhileStmt, ForRangeStmt, ForEachStmt, ForEnumerateStmt, ForZipStmt, ForDictItemsStmt)
_LOOPS += (ListCompExpr, SetCompExpr, DictCompExpr)  # type: ignore[assignment]


def functions_with_loops(module_ir: ModuleIR) -> set[str]:
    return _functions_with(module_ir, lambda n: isinstance(n, _LOOPS))


def _python_function(node: object) -> str:
    """The function that a `__python` node calls, such as `random.random`."""
    if not isinstance(node, CallExpr) or node.func_name != "__python":
        return ""
    name = node.args[0]
    return str(name.value) if isinstance(name, ConstExpr) else ""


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
    nogil_arrays: bool = False,
) -> AccelerationReport:
    """Replace every compilable function of a module with a native version.

    Pass a module, a module name, or nothing to accelerate the calling module (put the call at the
    end of the file). Functions that use libraries or unsupported syntax are left untouched.
    With `strict=False`, a missing Rust toolchain only produces a warning. `nogil_arrays` is
    explained at `rust`.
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
    unusable: frozenset[tuple[Path, str]] = frozenset()
    while changed := _changed_links(plan, module) - unusable:
        unusable |= changed
        plan = _plan(parsed, frozenset(stale), unusable)
    # Skip functions that were replaced at runtime, for example by monkeypatching.
    replaced = {
        name
        for name, node in plan.functions.items()
        if origin_of(node) is None
        and not _is_unchanged(getattr(module, name, None), node, module.__name__)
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
            native, module_ir = build_parsed(
                unit,
                exports=frozenset(names),
                cache_dir=cache_dir,
                home=module.__name__,
                nogil_arrays=nogil_arrays,
            )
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
        drawing = functions_with_random(module_ir)
        looping = functions_with_loops(module_ir)
        for name in names:
            if name in drawing - looping:
                failures[name] = "Random numbers come from Python, so compiling gains nothing here"
                continue
            original = live[name]
            cached = isinstance(original, functools._lru_cache_wrapper)
            wrapped = with_fallback(
                getattr(native, name),
                original.__wrapped__ if cached else original,
                by_name[name],
                has_output=name in printing,
                uses_random=name in drawing,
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
