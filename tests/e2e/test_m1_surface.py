"""Differential end-to-end tests for Milestone 1: CPython vs compiled Rust."""

from __future__ import annotations

import math

import pytest

from pyrs import build_file
from pyrs.builder.loader import load_extension

M1_MODULE_SRC = """
from typing import Final, Optional

SCALE: Final = 10
TAG: Final[str] = "pyrs"


def opt_add(x: int | None, y: Optional[int]) -> int:
    if x is None:
        return 0
    if y is not None:
        return x + y
    return x * SCALE


def set_ops(a: list[int], b: list[int]) -> tuple[int, int, int, bool]:
    sa: set[int] = set(a)
    sb: set[int] = set(b)
    sa.add(99)
    sa.discard(999)
    u = sa | sb
    inter = sa & sb
    diff = sa - sb
    return len(u), len(inter), len(diff), 99 in u


def comprehensions(n: int) -> tuple[list[int], set[int], dict[int, int]]:
    evens = [i * i for i in range(n) if i % 2 == 0]
    mods = {i % 3 for i in range(n)}
    sq = {i: i * i for i in range(n) if i > 0}
    return evens, mods, sq


def format_report(name: str, val: float, count: int) -> str:
    return f"{TAG}:{name!r} val={val:.3f} n={count:04d} hex={count:x}"


def iter_helpers(xs: list[int], ys: list[int]) -> tuple[int, list[int]]:
    acc = 0
    for i, x in enumerate(xs, 1):
        acc += i * x
    paired: list[int] = []
    for a, b in zip(xs, ys):
        paired.append(a + b)
    rev_sum = 0
    for v in reversed(xs):
        rev_sum = rev_sum * 10 + v
    return acc + rev_sum, paired


def sorting_and_builtins(xs: list[int], fs: list[float]) -> tuple[list[int], list[str], int, float]:
    s1 = sorted(xs, reverse=True)
    words = ["banana", "fig", "apple", "kiwi"]
    s2 = sorted(words, key=lambda w: len(w))
    q, r = divmod(-7, 3)
    p = pow(2, 10, 1000)
    ok = any(x > 4 for x in xs) and all(x > 0 for x in xs)
    tot = sum(xs) + q + r + p + (1 if ok else 0) + round(2.5) + round(3.5)
    f_res = round(sum(fs, 0.5), 2)
    return s1, s2, tot, f_res


def parse_and_str(s: str) -> tuple[int, float, int, str, tuple[str, str, str]]:
    n = int(s)
    f = float(" 3.25 ")
    idx = "hello world".find("world")
    z = "-42".zfill(5)
    part = "a=b=c".partition("=")
    return n, f, idx, z, part


def loop_else_and_assert(xs: list[int], target: int) -> int:
    assert target >= 0, "target must be non-negative"
    found = -1
    for i, x in enumerate(xs):
        if x == target:
            found = i
            break
    else:
        found = -99
    return found


def list_dict_extended() -> tuple[list[int], int | None, int]:
    xs: list[int] = [3, 1, 2]
    xs.extend([5, 4])
    xs.insert(0, 0)
    xs.sort()
    idx = xs.index(4)
    d: dict[str, int] = {"a": 1}
    d.update({"b": 2})
    v1 = d.get("missing")
    v2 = d.setdefault("c", 10)
    popped = d.pop("a")
    return xs, v1, idx + v2 + popped
"""


def test_m1_differential_against_cpython(tmp_path):
    mod_file = tmp_path / "m1_diff.py"
    mod_file.write_text(M1_MODULE_SRC, encoding="utf-8")
    artifact = build_file(mod_file, output_dir=tmp_path)
    rs_mod = load_extension(artifact.module_name, artifact.so_path)

    py_ns: dict = {}
    exec(M1_MODULE_SRC, py_ns)

    assert rs_mod.opt_add(None, 5) == py_ns["opt_add"](None, 5) == 0
    assert rs_mod.opt_add(3, 4) == py_ns["opt_add"](3, 4) == 7
    assert rs_mod.opt_add(3, None) == py_ns["opt_add"](3, None) == 30

    assert rs_mod.set_ops([1, 2, 3], [2, 3, 4]) == py_ns["set_ops"]([1, 2, 3], [2, 3, 4])
    assert rs_mod.comprehensions(6) == py_ns["comprehensions"](6)
    assert rs_mod.format_report("hi", 3.14159, 15) == py_ns["format_report"]("hi", 3.14159, 15)
    assert rs_mod.iter_helpers([1, 2, 3], [10, 20]) == py_ns["iter_helpers"]([1, 2, 3], [10, 20])

    r1 = rs_mod.sorting_and_builtins([3, 1, 5, 2], [1.1, 2.2])
    p1 = py_ns["sorting_and_builtins"]([3, 1, 5, 2], [1.1, 2.2])
    assert r1[0] == p1[0]
    assert r1[1] == p1[1]
    assert r1[2] == p1[2]
    assert math.isclose(r1[3], p1[3], rel_tol=1e-12)

    assert rs_mod.parse_and_str("  -123 ") == py_ns["parse_and_str"]("  -123 ")
    with pytest.raises(ValueError):
        rs_mod.parse_and_str("not_an_int")

    assert rs_mod.loop_else_and_assert([10, 20, 30], 20) == 1
    assert rs_mod.loop_else_and_assert([10, 20, 30], 99) == -99
    with pytest.raises(AssertionError, match="target must be non-negative"):
        rs_mod.loop_else_and_assert([1], -1)

    assert rs_mod.list_dict_extended() == py_ns["list_dict_extended"]()
