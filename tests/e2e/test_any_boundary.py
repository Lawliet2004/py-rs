"""Values of `Any` type passed through compiled functions and containers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import pyrs

SOURCE = """
from dataclasses import dataclass
from typing import Any


@dataclass
class Tagged:
    score: int
    payload: Any


def same(x: Any) -> Any:
    return x


def is_same(a: Any, b: Any) -> bool:
    return a is b


def not_none(xs: list[Any]) -> list[Any]:
    return [x for x in xs if x is not None]


def lookup(d: dict[str, Any], key: str, default: Any) -> Any:
    return d.get(key, default)


def swap_pair(p: tuple[int, Any]) -> tuple[Any, int]:
    return (p[1], p[0])


def top_payload(items: list[Tagged], fallback: Any) -> Any:
    best_score = -1
    best = fallback
    for item in items:
        if item.score > best_score:
            best_score = item.score
            best = item.payload
    return best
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
    folder = tmp_path_factory.mktemp("any_mod")
    m = _load(folder, "any_boundary_rust", SOURCE)
    report = pyrs.accelerate(m, strict=True)
    assert report.skipped == {}, str(report)
    return m


def _native(m: ModuleType, name: str, *args: Any) -> Any:
    return getattr(m, name).__pyrs_compiled__(*args)


def test_any_preserves_exact_identity(mod: ModuleType) -> None:
    sentinel = object()
    fn = lambda v: v + 1  # noqa: E731
    for obj in (sentinel, None, 42, "hello", [1, 2], {"a": 1}, fn):
        assert _native(mod, "same", obj) is obj
    assert _native(mod, "is_same", sentinel, sentinel) is True
    assert _native(mod, "is_same", sentinel, object()) is False


def test_any_in_containers_and_classes(mod: ModuleType) -> None:
    a, b = object(), object()
    got = _native(mod, "not_none", [None, a, None, b])
    assert len(got) == 2 and got[0] is a and got[1] is b

    fallback = object()
    assert _native(mod, "lookup", {"k": a}, "k", fallback) is a
    assert _native(mod, "lookup", {"k": a}, "missing", fallback) is fallback

    swapped = _native(mod, "swap_pair", (7, b))
    assert swapped[0] is b and swapped[1] == 7

    items = [mod.Tagged(1, a), mod.Tagged(10, b), mod.Tagged(5, None)]
    assert _native(mod, "top_payload", items, fallback) is b
    assert _native(mod, "top_payload", [], fallback) is fallback


def test_any_unsupported_ops_refused(tmp_path: Path) -> None:
    source = """
from typing import Any

def eq_any(a: Any, b: Any) -> bool:
    return a == b
"""
    m = _load(tmp_path, "any_refused", source)
    report = pyrs.accelerate(m)
    assert "eq_any" in report.skipped
    assert m.eq_any(1, 1) is True
