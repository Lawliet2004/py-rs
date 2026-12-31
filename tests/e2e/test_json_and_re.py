"""End-to-end CPython equivalence tests for `json.dumps` and literal-pattern `re`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import pyrs

SOURCE = """
import json
import re


def dump_dict(d: dict[str, int]) -> str:
    return json.dumps(d)


def dump_sorted(d: dict[str, list[int | None]]) -> str:
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def dump_unicode(s: str, ascii_only: bool) -> str:
    return json.dumps(s, ensure_ascii=ascii_only)


def dump_floats(xs: list[float]) -> str:
    return json.dumps(xs)


def dump_tuple(t: tuple[int, str, bool, int | None]) -> str:
    return json.dumps(t)


def has_digits(s: str) -> bool:
    return re.search(r"\\d+", s) is not None


def first_kv(s: str) -> tuple[str, str]:
    m = re.search(r"([a-zA-Z_]+)\\s*=\\s*(\\d+)", s)
    if m is None:
        return ("", "")
    return (m.group(1), m.group(2))


def match_span(s: str) -> tuple[int, int]:
    m = re.match(r"hello\\s+\\w+", s, re.IGNORECASE)
    if m is None:
        return (-1, -1)
    return m.span()


def is_iso_date(s: str) -> bool:
    return re.fullmatch(r"\\d{4}-\\d{2}-\\d{2}", s) is not None


def all_words(s: str) -> list[str]:
    return re.findall(r"[a-zA-Z]+", s)


def all_pairs(s: str) -> list[tuple[str, str]]:
    return re.findall(r"(\\w+):(\\d+)", s)


def normalize_ws(s: str) -> str:
    return re.sub(r"\\s+", " ", s)


def swap_kv(s: str) -> str:
    return re.sub(r"(\\w+)=(\\d+)", r"\\2:\\1", s, count=2)


def split_fields(s: str) -> list[str]:
    return re.split(r"[,;]\\s*", s)


def multiline_heads(s: str) -> list[str]:
    return re.findall(r"^\\w+", s, re.MULTILINE)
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
def mods(tmp_path_factory: pytest.TempPathFactory) -> tuple[ModuleType, ModuleType]:
    folder = tmp_path_factory.mktemp("json_re")
    py_mod = _load(folder, "json_re_py", SOURCE)
    rs_mod = _load(folder, "json_re_rs", SOURCE)
    report = pyrs.accelerate(rs_mod, strict=True)
    assert report.skipped == {}, str(report)
    return py_mod, rs_mod


def _check(mods: tuple[ModuleType, ModuleType], name: str, *args: Any) -> Any:
    py_res = getattr(mods[0], name)(*args)
    rs_res = getattr(mods[1], name).__pyrs_compiled__(*args)
    assert rs_res == py_res, f"{name}{args!r}: rust={rs_res!r} != py={py_res!r}"
    return rs_res


def test_json_dumps_matches_cpython(mods: tuple[ModuleType, ModuleType]) -> None:
    _check(mods, "dump_dict", {"b": 2, "a": 1})
    _check(mods, "dump_dict", {})
    _check(mods, "dump_sorted", {"z": [1, None, 3], "a": []})
    _check(mods, "dump_unicode", 'hi "there"\n\t\\\x01 café 😀', True)
    _check(mods, "dump_unicode", 'hi "there"\n\t\\\x01 café 😀', False)
    _check(mods, "dump_floats", [0.0, -0.0, 1.5, float("inf"), float("-inf"), float("nan")])
    _check(mods, "dump_tuple", (42, "ok", True, None))


def test_re_matches_cpython(mods: tuple[ModuleType, ModuleType]) -> None:
    _check(mods, "has_digits", "abc123def")
    _check(mods, "has_digits", "abcdef")
    _check(mods, "first_kv", "foo = 42, bar = 99")
    _check(mods, "first_kv", "no match here")
    _check(mods, "match_span", "HeLLo   World!")
    _check(mods, "match_span", "say hello world")
    _check(mods, "is_iso_date", "2026-12-31")
    _check(mods, "is_iso_date", "2026-12-31 extra")
    _check(mods, "all_words", "one, two; three 456!")
    _check(mods, "all_pairs", "a:1 b:22 c:333")
    _check(mods, "normalize_ws", "a   b\t\nc  d")
    _check(mods, "swap_kv", "x=1 y=2 z=3")
    _check(mods, "split_fields", "a, b;  c,d")
    _check(mods, "multiline_heads", "alpha 1\nbeta 2\ngamma 3")


def test_unsupported_re_falls_back_to_cpython(tmp_path: Path) -> None:
    source = """
import re

def lookahead(s: str) -> bool:
    return re.search(r"foo(?=bar)", s) is not None

def dynamic_pat(p: str, s: str) -> bool:
    return re.search(p, s) is not None
"""
    m = _load(tmp_path, "re_fallback", source)
    report = pyrs.accelerate(m)
    assert "lookahead" in report.skipped
    assert "dynamic_pat" in report.skipped
    assert m.lookahead("foobar") is True
    assert m.dynamic_pat(r"\d+", "a1b") is True
