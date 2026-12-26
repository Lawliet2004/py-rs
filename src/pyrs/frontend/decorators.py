"""Function decorators: `@rust` marks a function, `functools.cache` and `lru_cache` memoize it."""

from __future__ import annotations

import ast
import copy
from collections.abc import Callable
from dataclasses import dataclass

from pyrs.frontend.import_names import full_name
from pyrs.ir import MUTATING_METHODS

CACHE_MARK = "__pyrs_cache"  # `@__pyrs_cache(size)`: written by `@rust` for a cached function
Fail = Callable[[ast.AST, str, str | None], Exception]


@dataclass(frozen=True)
class Cache:
    """A memoized function that keeps the last `limit` results, or all of them."""

    limit: int | None


def cache_mark(limit: int | None) -> ast.expr:
    return ast.Call(ast.Name(CACHE_MARK, ast.Load()), [ast.Constant(limit)], [])


def cache_of(node: ast.FunctionDef, imported: dict[str, str], fail: Fail) -> Cache | None:
    """The cache that the decorators of `node` ask for; other decorators are errors."""
    found: Cache | None = None
    for dec in node.decorator_list:
        call = dec if isinstance(dec, ast.Call) else None
        name = full_name(call.func if call else dec, imported)
        if name in ("pyrs.rust", "pyrs.decorator.rust"):
            continue
        if name == "functools.cache" and call is None:
            found = Cache(None)
        elif name in ("functools.lru_cache", CACHE_MARK):
            found = Cache(_limit(call, fail) if call else 128)
        else:
            raise fail(
                dec,
                f"Unsupported decorator '@{ast.unparse(dec)}'",
                "Only @rust, @functools.cache and @functools.lru_cache are supported",
            )
    return found


def _limit(call: ast.Call, fail: Fail) -> int | None:
    values: dict[str | None, ast.expr] = {k.arg: k.value for k in call.keywords}
    values |= dict(zip(("maxsize", "typed"), call.args, strict=False))
    size = values.pop("maxsize", ast.Constant(128))
    values.pop("typed", None)  # parameters have one type here, so this changes nothing
    if values or not isinstance(size, ast.Constant) or type(size.value) not in (int, type(None)):
        raise fail(call, "lru_cache() needs a literal maxsize", None)
    return None if size.value is None else max(int(size.value), 0)  # type: ignore[call-overload]


def rewrite_nested_caches(func: ast.FunctionDef, imported: dict[str, str], fail: Fail) -> None:
    """Give every cached nested function a dict of results that lives as long as its closure."""
    for owner in ast.walk(func):
        if not isinstance(owner, ast.FunctionDef):
            continue
        body: list[ast.stmt] = []
        for node in owner.body:
            if isinstance(node, ast.FunctionDef) and node.decorator_list:
                cache = cache_of(node, imported, fail)
                node.decorator_list = []
                if cache is not None and cache.limit != 0:
                    if cache.limit is not None and (what := _side_effect(node)):
                        raise fail(
                            node,
                            f"A cached function with a size limit cannot {what}",
                            "Use @functools.cache",
                        )
                    body += _memoized(node, fail)
                    continue
            body.append(node)
        owner.body = body


def _side_effect(func: ast.FunctionDef) -> str | None:
    """What would show which results a full cache has dropped."""
    for n in ast.walk(func):
        if isinstance(n, ast.Nonlocal):
            return "rebind outer variables"
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print":
            return "print"
        changes = isinstance(n, ast.Subscript) and not isinstance(n.ctx, ast.Load)
        if changes or isinstance(n, ast.Attribute) and n.attr in MUTATING_METHODS:
            return "change objects in place"
    return None


def _memoized(func: ast.FunctionDef, fail: Fail) -> list[ast.stmt]:
    args = [*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs]
    types = [a.annotation for a in args]
    if func.returns is None or any(t is None for t in types):
        raise fail(func, f"Cached function '{func.name}' needs type annotations", None)
    inner, memo = f"__pyrs_uncached_{func.name}", f"__pyrs_memo_{func.name}"
    key_type = "bool"
    if types:
        shown = ", ".join(ast.unparse(t) for t in types if t is not None)
        key_type = shown if len(types) == 1 else f"tuple[{shown}]"
    names = ", ".join(a.arg for a in args)
    key = "True" if not args else names if len(args) == 1 else f"({names})"
    passed = ", ".join(
        [a.arg for a in args if a not in func.args.kwonlyargs]
        + [f"{a.arg}={a.arg}" for a in func.args.kwonlyargs]
    )
    source = f"""
{memo}: dict[{key_type}, {ast.unparse(func.returns)}] = {{}}
def {func.name}():
    if {key} in {memo}:
        return {memo}[{key}]
    __pyrs_result = {inner}({passed})
    {memo}[{key}] = __pyrs_result
    return __pyrs_result
"""
    start, wrapper = ast.parse(source).body
    assert isinstance(wrapper, ast.FunctionDef)
    for node in (start, wrapper):
        for n in ast.walk(node):
            if isinstance(n, (ast.expr, ast.stmt)):
                ast.copy_location(n, func)
    wrapper.args, wrapper.returns = copy.deepcopy(func.args), copy.deepcopy(func.returns)
    func.name = inner
    wrapper.pyrs_checked = True  # type: ignore[attr-defined]
    return [start, func, wrapper]
