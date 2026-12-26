"""Compile programs that work with whole NumPy arrays and compare every call with NumPy.

Results must be the same bit for bit: element type, shape, values, errors, changes to the
arguments, and whether the result is one of the arguments.
"""

from __future__ import annotations

import runpy
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyrs.builder.loader import load_extension
from pyrs.decorator import build_file

PROGRAMS = Path(__file__).parent / "arrays"
NAMES = sorted(p.stem.removesuffix("_calls") for p in PROGRAMS.glob("*_calls.py"))


def _exact(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        numbers = [_exact(x) for x in value.flatten().tolist()]
        return ("array", value.dtype.str, value.shape, numbers)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return ("float", value.hex())
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [_exact(x) for x in value])
    return (type(value).__name__, repr(value))


def _run(fn: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = fn(*args)
        except Exception as exc:
            return (type(exc).__name__, str(exc), [_exact(a) for a in args])
    return (_exact(result), [result is a for a in args], [_exact(a) for a in args])


@pytest.mark.parametrize("name", NAMES)
def test_arrays_match_numpy(name: str, tmp_path: Path) -> None:
    source = PROGRAMS / f"{name}.py"
    artifact = build_file(source, output_dir=tmp_path)
    compiled = load_extension(artifact.module_name, artifact.so_path)
    original = runpy.run_path(str(source))
    calls = runpy.run_path(str(PROGRAMS / f"{name}_calls.py"))["CALLS"]
    assert calls
    for call in calls:
        fn, args = call()
        expected = _run(original[fn], args)
        assert _run(getattr(compiled, fn), call()[1]) == expected, f"{fn}{args!r}"
