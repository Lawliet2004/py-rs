"""Differential end-to-end tests for Milestone 4: general unions & isinstance narrowing."""

from __future__ import annotations

import math

from pyrs import build_file
from pyrs.builder.loader import load_extension

M4_MODULE_SRC = """
from dataclasses import dataclass
import math


@dataclass
class Circle:
    r: float


@dataclass
class Rect:
    w: float
    h: float


def describe(x: int | str) -> str:
    if isinstance(x, int):
        return f"num:{x * 2}"
    return f"str:{x.upper()}"


def bool_or_int(x: int | bool) -> str:
    if isinstance(x, bool):
        return "B:T" if x else "B:F"
    return f"I:{x}"


def opt_union(x: int | str | None) -> int:
    if x is None:
        return -1
    if isinstance(x, int):
        return x + 10
    return len(x)


def shape_area(s: Circle | Rect) -> float:
    if isinstance(s, Circle):
        return math.pi * s.r * s.r
    return s.w * s.h


def make_token(flag: bool) -> int | str:
    if flag:
        return 42
    return "hello"
"""


def test_m4_unions_differential(tmp_path):
    mod_file = tmp_path / "m4_union_mod.py"
    mod_file.write_text(M4_MODULE_SRC, encoding="utf-8")
    artifact = build_file(mod_file, output_dir=tmp_path)
    rs_mod = load_extension(artifact.module_name, artifact.so_path)

    py_ns: dict = {}
    exec(M4_MODULE_SRC, py_ns)

    assert rs_mod.describe(7) == py_ns["describe"](7) == "num:14"
    assert rs_mod.describe("abc") == py_ns["describe"]("abc") == "str:ABC"

    assert rs_mod.bool_or_int(True) == py_ns["bool_or_int"](True) == "B:T"
    assert rs_mod.bool_or_int(False) == py_ns["bool_or_int"](False) == "B:F"
    assert rs_mod.bool_or_int(1) == py_ns["bool_or_int"](1) == "I:1"

    assert rs_mod.opt_union(None) == py_ns["opt_union"](None) == -1
    assert rs_mod.opt_union(5) == py_ns["opt_union"](5) == 15
    assert rs_mod.opt_union("rust") == py_ns["opt_union"]("rust") == 4

    c_rs, c_py = rs_mod.Circle(2.0), py_ns["Circle"](2.0)
    r_rs, r_py = rs_mod.Rect(3.0, 4.0), py_ns["Rect"](3.0, 4.0)
    assert math.isclose(rs_mod.shape_area(c_rs), py_ns["shape_area"](c_py), rel_tol=1e-12)
    assert math.isclose(rs_mod.shape_area(r_rs), py_ns["shape_area"](r_py), rel_tol=1e-12)

    assert rs_mod.make_token(True) == 42
    assert rs_mod.make_token(False) == "hello"
