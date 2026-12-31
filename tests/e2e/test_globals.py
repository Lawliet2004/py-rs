"""Mutable module-level globals (`global`) synced with the Python module."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import pyrs

SOURCE = """
COUNT: int = 0
LABEL: str = "init"
SCALE: float = 1.5
OPT: int | None = None


def bump(n: int) -> int:
    global COUNT
    COUNT += n
    return COUNT


def current() -> int:
    return COUNT


def _add_one() -> None:
    global COUNT
    COUNT += 1


def bump_via_helper(times: int) -> int:
    for _ in range(times):
        _add_one()
    return COUNT


def append_label(suffix: str) -> str:
    global LABEL
    LABEL += suffix
    return LABEL


def set_scale(v: float) -> None:
    global SCALE
    SCALE = v


def scale_count() -> float:
    return COUNT * SCALE


def set_opt(v: int | None) -> int:
    global OPT
    OPT = v
    return 0 if OPT is None else OPT


def bump_then_fail(n: int) -> int:
    global COUNT
    COUNT += n
    if n < 0:
        raise ValueError("negative")
    return COUNT
"""


def _load(folder: Path, name: str, source: str) -> ModuleType:
    path = folder / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod(tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    folder = tmp_path_factory.mktemp("globals_mod")
    m = _load(folder, "globals_rust", SOURCE)
    report = pyrs.accelerate(m, strict=True)
    assert report.skipped == {}, str(report)
    return m


def _native(m: ModuleType, name: str, *args: Any) -> Any:
    return getattr(m, name).__pyrs_compiled__(*args)


def test_global_read_write_and_python_visibility(mod: ModuleType) -> None:
    mod.COUNT = 0
    assert _native(mod, "bump", 5) == 5
    assert mod.COUNT == 5
    assert _native(mod, "current") == 5

    # Python mutates the global between calls; compiled code sees it immediately.
    mod.COUNT = 100
    assert _native(mod, "current") == 100
    assert _native(mod, "bump_via_helper", 3) == 103
    assert mod.COUNT == 103

    mod.SCALE = 2.0
    assert _native(mod, "scale_count") == 206.0
    _native(mod, "set_scale", 3.0)
    assert mod.SCALE == 3.0
    assert _native(mod, "scale_count") == 309.0


def test_global_str_and_optional(mod: ModuleType) -> None:
    mod.LABEL = "hi"
    assert _native(mod, "append_label", "!") == "hi!"
    assert mod.LABEL == "hi!"

    assert _native(mod, "set_opt", 42) == 42
    assert mod.OPT == 42
    assert _native(mod, "set_opt", None) == 0
    assert mod.OPT is None


def test_global_writes_back_before_user_exception(mod: ModuleType) -> None:
    mod.COUNT = 10
    with pytest.raises(ValueError, match="negative"):
        _native(mod, "bump_then_fail", -3)
    assert mod.COUNT == 7


def test_global_wrong_type_falls_back_to_python(mod: ModuleType) -> None:
    mod.COUNT = 2**70  # too big for i64 -> falls back to CPython
    assert mod.bump(5) == 2**70 + 5
    assert mod.COUNT == 2**70 + 5
    mod.COUNT = 0
