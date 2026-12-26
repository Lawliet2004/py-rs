"""Compile feature programs and compare every call with CPython.

`programs/NAME.py` is compiled as it is; `programs/NAME_calls.py` lists the calls. Result, exception
type and text, printed output and changes to the arguments must all be the same.
"""

from __future__ import annotations

import contextlib
import copy
import io
import runpy
from pathlib import Path
from typing import Any

import pytest

from pyrs.builder.loader import load_extension
from pyrs.decorator import build_file

PROGRAMS = Path(__file__).parent / "programs"
NAMES = sorted(
    p.stem.removesuffix("_calls") for p in PROGRAMS.glob("*_calls.py") if p.stem != "surface_calls"
)


def shown(value: Any) -> str:
    """`repr`, with the elements of sets in a fixed order: Python's own order changes each run."""
    if isinstance(value, (set, frozenset)):
        return f"{type(value).__name__}({sorted(map(shown, value))})"
    if type(value) in (list, tuple):
        return f"{type(value).__name__}[{', '.join(map(shown, value))}]"
    if type(value) is dict:
        return "{" + ", ".join(f"{shown(k)}: {shown(v)}" for k, v in value.items()) + "}"
    return repr(value)


def _run(fn: Any, args: tuple[Any, ...]) -> dict[str, Any]:
    args = copy.deepcopy(args)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        try:
            result = shown(fn(*args))
        except Exception as exc:
            result = f"{type(exc).__name__}: {exc}"
    return {"result": result, "printed": printed.getvalue(), "arguments": shown(args)}


@pytest.mark.parametrize("name", NAMES)
def test_program_matches_cpython(name: str, tmp_path: Path) -> None:
    source = PROGRAMS / f"{name}.py"
    calls = runpy.run_path(str(PROGRAMS / f"{name}_calls.py"))["CALLS"]
    artifact = build_file(source, output_dir=tmp_path)
    compiled = load_extension(artifact.module_name, artifact.so_path)
    original = runpy.run_path(str(source))
    assert calls
    for fn, args in calls:
        expected = _run(original[fn], args)
        assert _run(getattr(compiled, fn), args) == expected, f"{fn}{args!r}"


def test_assert_location_with_special_characters_in_path(tmp_path: Path) -> None:
    folder = tmp_path / 'we"ird {x} \\ dir'
    try:
        folder.mkdir()
    except OSError:
        pytest.skip("this file system does not allow such a name")
    source = folder / "loc.py"
    source.write_text("def f(xs: list[int]) -> int:\n    return xs[5]\n", encoding="utf-8")
    artifact = build_file(source, output_dir=tmp_path / "out")
    compiled = load_extension(artifact.module_name, artifact.so_path)
    with pytest.raises(IndexError, match="list index out of range"):
        compiled.f([1])
