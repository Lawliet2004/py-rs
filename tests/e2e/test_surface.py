"""Compile many small programs in one module and compare every result with CPython."""

from __future__ import annotations

import copy
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

from pyrs.builder.loader import load_extension
from pyrs.decorator import build_file

PROGRAMS = Path(__file__).parent / "programs"
CALLS: list[tuple[str, tuple[Any, ...]]] = runpy.run_path(str(PROGRAMS / "surface_calls.py"))[
    "CALLS"
]


def _outcome(fn: Any, args: tuple[Any, ...]) -> tuple[str, Any]:
    try:
        return "ok", fn(*copy.deepcopy(args))
    except Exception as exc:
        return "raises", type(exc).__name__


def _exact(value: Any) -> Any:
    """Distinguish 1 from 1.0 and True, keep dict order, ignore set order."""
    if isinstance(value, dict):
        return "dict", [(_exact(k), _exact(v)) for k, v in value.items()]
    if isinstance(value, set):
        return "set", sorted(map(repr, value))
    if isinstance(value, (list, tuple)):
        return type(value).__name__, [_exact(v) for v in value]
    return type(value).__name__, repr(value)


@pytest.fixture(scope="module")
def modules(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Any]:
    out = tmp_path_factory.mktemp("surface")
    artifact = build_file(PROGRAMS / "surface.py", output_dir=out, cache_dir=out / "cache")
    native = load_extension(artifact.module_name, artifact.so_path)
    return runpy.run_path(str(PROGRAMS / "surface.py")), native


@pytest.mark.skipif(sys.version_info < (3, 12), reason="float sum() changed in Python 3.12")
@pytest.mark.parametrize(
    ("name", "args"), CALLS, ids=[f"{n}-{i}" for i, (n, _) in enumerate(CALLS)]
)
def test_matches_cpython(
    modules: tuple[dict[str, Any], Any], name: str, args: tuple[Any, ...]
) -> None:
    python, native = modules
    expected = _outcome(python[name], args)
    actual = _outcome(getattr(native, name), args)
    assert (actual[0], _exact(actual[1])) == (expected[0], _exact(expected[1]))
