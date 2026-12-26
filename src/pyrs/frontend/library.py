"""Library functions that are themselves written in typed Python and compiled on demand.

`stdlib/<module>.py` holds generic functions such as `def heappush[T](heap: list[T], item: T)`.
A call instantiates the function for the argument types, so it costs nothing when unused. The
files are ordinary Python, which lets the tests compare them with the real standard library.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

from pyrs.frontend.function_values import callable_params
from pyrs.frontend.generators import is_generator
from pyrs.frontend.generic_classes import GenericClassType, TypeVarType
from pyrs.frontend.parser import ParsedSource, parse_file
from pyrs.ir import (
    DictType,
    ListType,
    OptionalType,
    PyrsType,
    SetType,
    TupleType,
    Type,
    VarTupleType,
    has_unknown,
)

STDLIB_DIR = Path(__file__).parent / "stdlib"


@dataclass(frozen=True)
class Generic:
    """A function whose signature mentions type parameters."""

    node: ast.FunctionDef
    parsed: ParsedSource
    module: str  # "" for functions defined by the user

    @property
    def type_params(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.node.type_params if isinstance(p, ast.TypeVar))


@cache
def load_library(module: str) -> dict[str, Generic]:
    """Functions available from the compiled version of a standard library module."""
    path = STDLIB_DIR / f"{module.replace('.', '_')}.py"
    if not path.is_file():
        return {}
    parsed = parse_file(path)
    return {
        n.name: Generic(n, parsed, module)
        for n in parsed.module.body
        if isinstance(n, ast.FunctionDef)
    }


# Constants of otherwise unsupported modules.
LIBRARY_CONSTANTS: dict[str, dict[str, int | float | str]] = {
    "string": {
        "ascii_lowercase": "abcdefghijklmnopqrstuvwxyz",
        "ascii_uppercase": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "ascii_letters": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "digits": "0123456789",
        "hexdigits": "0123456789abcdefABCDEF",
        "octdigits": "01234567",
        "punctuation": "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
        "whitespace": " \t\n\r\x0b\x0c",
        "printable": "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ \t\n\r\x0b\x0c",
    },
    "sys": {"maxsize": 2**63 - 1},
}

# Modules whose supported names come from the compiler itself.
SPECIAL_NAMES: dict[str, frozenset[str]] = {
    "functools": frozenset({"cache", "lru_cache"}),
    "collections": frozenset({"deque", "defaultdict", "Counter"}),
    "itertools": frozenset(
        {"chain", "product", "combinations", "permutations", "combinations_with_replacement"}
    ),
}


def library_modules() -> frozenset[str]:
    files = {p.stem for p in STDLIB_DIR.glob("*.py")}
    return frozenset(files | LIBRARY_CONSTANTS.keys() | SPECIAL_NAMES.keys())


def exported_names(module: str) -> set[str]:
    names = {n for n in load_library(module) if not n.startswith("_")}
    names |= LIBRARY_CONSTANTS.get(module, {}).keys()
    return names | SPECIAL_NAMES.get(module, frozenset())


def imported_names(module: ast.Module) -> dict[str, str]:
    """How a file spells what it imports, for example `{"lru_cache": "functools.lru_cache"}`."""
    found: dict[str, str] = {}
    for n in ast.walk(module):
        if isinstance(n, ast.ImportFrom) and n.module and not n.level:
            found.update({a.asname or a.name: f"{n.module}.{a.name}" for a in n.names})
        elif isinstance(n, ast.Import):
            found.update({a.asname: a.name for a in n.names if a.asname})
            found.update({p: p for a in n.names if not a.asname for p in [a.name.split(".")[0]]})
    return found


def full_name(node: ast.AST, imported: dict[str, str]) -> str | None:
    """`functools.lru_cache` for whichever way `node` refers to it."""
    if isinstance(node, ast.Name):
        return imported.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        owner = full_name(node.value, imported)
        return owner and f"{owner}.{node.attr}"
    return None


def is_template(node: ast.FunctionDef, aliases: frozenset[str] = frozenset()) -> bool:
    """Whether `node` is compiled anew for the types and functions each call gives it."""
    return bool(node.type_params or callable_params(node, aliases)) or is_generator(node)


def substitute(ty: PyrsType, env: dict[str, PyrsType]) -> PyrsType | None:
    """`ty` with its type parameters filled in, or None while one of them is not known."""
    if isinstance(ty, TypeVarType):
        return env.get(ty.name)
    if isinstance(ty, GenericClassType):
        args = [substitute(a, env) for a in ty.args]
        return ty.generic.of(tuple(a for a in args if a)) if all(args) else None
    if isinstance(ty, (ListType, SetType)):
        elem = substitute(ty.elem, env)
        return elem and replace(ty, elem=elem)
    if isinstance(ty, OptionalType):
        inner = substitute(ty.inner, env)
        return inner and replace(ty, inner=inner)
    if isinstance(ty, DictType):
        key, value = substitute(ty.key, env), substitute(ty.value, env)
        return DictType(key, value) if key and value else None
    if isinstance(ty, TupleType):
        elems = [substitute(e, env) for e in ty.elems]
        return TupleType(tuple(e for e in elems if e)) if all(elems) else None
    return ty


def unify(pattern: PyrsType, actual: PyrsType, env: dict[str, PyrsType]) -> None:
    """Learn type parameters by matching a parameter type against an argument type."""
    if isinstance(pattern, TypeVarType):
        known = env.get(pattern.name)
        if actual == Type.UNKNOWN:
            return
        if known is None or (has_unknown(known) and not has_unknown(actual)):
            env[pattern.name] = actual
        elif {known, actual} == {Type.INT, Type.FLOAT}:
            env[pattern.name] = Type.FLOAT
        return
    if isinstance(pattern, GenericClassType):
        for p, a in zip(pattern.args, pattern.matched(actual) or (), strict=False):
            unify(p, a, env)
    elif isinstance(pattern, VarTupleType) and isinstance(actual, TupleType):
        for a in actual.elems:
            unify(pattern.elem, a, env)
    elif isinstance(pattern, ListType) and isinstance(actual, (ListType, SetType)):
        unify(pattern.elem, actual.elem, env)
    elif isinstance(pattern, SetType) and isinstance(actual, SetType):
        unify(pattern.elem, actual.elem, env)
    elif isinstance(pattern, DictType) and isinstance(actual, DictType):
        unify(pattern.key, actual.key, env)
        unify(pattern.value, actual.value, env)
    elif isinstance(pattern, OptionalType):
        if actual != Type.VOID:
            unify(pattern.inner, actual.inner if isinstance(actual, OptionalType) else actual, env)
    elif isinstance(pattern, TupleType) and isinstance(actual, TupleType):
        for p, a in zip(pattern.elems, actual.elems, strict=False):
            unify(p, a, env)
    elif isinstance(pattern, ListType) and isinstance(actual, DictType):
        unify(pattern.elem, actual.key, env)
    elif isinstance(pattern, ListType) and actual == Type.STR:
        unify(pattern.elem, Type.STR, env)
