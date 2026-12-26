"""Differential end-to-end tests for Milestone 2: exceptions and try/except/else/finally."""

from __future__ import annotations

import pytest

from pyrs import build_file
from pyrs.builder.loader import load_extension

M2_MODULE_SRC = """
class ParseError(ValueError):
    pass


def safe_div(a: int, b: int) -> int:
    try:
        q = a // b
    except ZeroDivisionError:
        return -1
    else:
        return q * 10


def parse_positive(s: str) -> int:
    val = int(s)
    if val < 0:
        raise ParseError(f"negative: {val}")
    return val


def catch_hierarchy(s: str) -> str:
    try:
        n = parse_positive(s)
        return f"ok:{n}"
    except ValueError as e:
        return f"val:{e}"


def catch_specific_and_reraise(s: str) -> int:
    try:
        return parse_positive(s)
    except ParseError:
        raise


def try_finally_and_loop(xs: list[int]) -> tuple[int, int]:
    cleaned = 0
    total = 0
    for x in xs:
        try:
            if x == 0:
                raise ValueError("zero")
            total += 100 // x
        except ValueError:
            total += 1
        finally:
            cleaned += 1
    return total, cleaned


def try_return_runs_finally(x: int) -> int:
    acc = 0
    try:
        if x > 0:
            acc = x
            return acc
        raise KeyError("miss")
    except LookupError as e:
        return len(str(e))
    finally:
        acc += 100
"""


def test_m2_exceptions_differential(tmp_path):
    mod_file = tmp_path / "m2_exc_mod.py"
    mod_file.write_text(M2_MODULE_SRC, encoding="utf-8")
    artifact = build_file(mod_file, output_dir=tmp_path)
    rs_mod = load_extension(artifact.module_name, artifact.so_path)

    py_ns: dict = {}
    exec(M2_MODULE_SRC, py_ns)

    assert rs_mod.safe_div(10, 2) == py_ns["safe_div"](10, 2) == 50
    assert rs_mod.safe_div(10, 0) == py_ns["safe_div"](10, 0) == -1

    assert rs_mod.catch_hierarchy("42") == py_ns["catch_hierarchy"]("42") == "ok:42"
    assert rs_mod.catch_hierarchy("-5") == py_ns["catch_hierarchy"]("-5") == "val:negative: -5"

    # Custom exception is exported and is a subclass of ValueError in Python!
    assert issubclass(rs_mod.ParseError, ValueError)
    with pytest.raises(rs_mod.ParseError, match="negative: -7"):
        rs_mod.catch_specific_and_reraise("-7")
    with pytest.raises(ValueError, match="negative: -7"):
        rs_mod.parse_positive("-7")

    assert rs_mod.try_finally_and_loop([2, 0, 5]) == py_ns["try_finally_and_loop"]([2, 0, 5])
    assert rs_mod.try_return_runs_finally(7) == py_ns["try_return_runs_finally"](7) == 7
    # str(KeyError('miss')) keeps the quotes.
    assert rs_mod.try_return_runs_finally(0) == py_ns["try_return_runs_finally"](0) == 6
