"""End-to-end tests for v1.1 Phase 1: overflow default, NaN/Inf, aliasing, concurrency."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pyrs import build_file, rust
from pyrs.builder.loader import load_extension
from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module


def test_checked_overflow_is_default_and_wrapping_opt_out():
    @rust
    def add_default(a: int, b: int) -> int:
        return a + b

    @rust(wrapping_overflow=True)
    def add_wrapping(a: int, b: int) -> int:
        return a + b

    max_i64 = (1 << 63) - 1
    with pytest.raises(OverflowError):
        add_default(max_i64, 1)

    assert add_wrapping(max_i64, 1) == -(1 << 63)


def test_nan_and_inf_float_to_int_match_cpython():
    @rust
    def to_int(x: float) -> int:
        return int(x)

    @rust
    def do_floor(x: float) -> int:
        return math.floor(x)

    @rust
    def do_ceil(x: float) -> int:
        return math.ceil(x)

    @rust
    def do_round(x: float) -> int:
        return round(x)

    for fn in (to_int, do_floor, do_ceil, do_round):
        with pytest.raises(ValueError):
            fn(float("nan"))
        with pytest.raises(OverflowError):
            fn(float("inf"))
        with pytest.raises(OverflowError):
            fn(float("-inf"))

    assert to_int(3.9) == 3
    assert do_floor(-2.1) == -3
    assert do_ceil(2.1) == 3
    assert do_round(2.5) == 2 and do_round(3.5) == 4


def test_container_element_aliasing_rejected_and_inplace_allowed(tmp_path: Path):
    bad_src = """
    from dataclasses import dataclass

    @dataclass
    class Pt:
        x: float

    def bad(pts: list[Pt]) -> float:
        p = pts[0]
        p.x += 1.0
        return pts[0].x
    """
    with pytest.raises(PyrsCompileError, match="copied from a container element"):
        lower_module(parse_source(bad_src), module_name="bad_alias")

    good_src = """
from dataclasses import dataclass


@dataclass
class Pt:
    x: float


def bump_inplace() -> tuple[float, list[list[int]]]:
    pts: list[Pt] = [Pt(1.0), Pt(2.0)]
    pts[0].x += 5.0
    p_copy = Pt(pts[1].x)
    p_copy.x += 10.0
    grid: list[list[int]] = [[1], [2]]
    grid[0].append(99)
    row_copy = grid[1].copy()
    row_copy.append(77)
    return pts[0].x + pts[1].x + p_copy.x + float(len(row_copy)), grid
"""
    mod_file = tmp_path / "inplace_mod.py"
    mod_file.write_text(good_src, encoding="utf-8")
    art = build_file(mod_file, output_dir=tmp_path)
    rs_mod = load_extension(art.module_name, art.so_path)

    py_ns: dict = {}
    exec(good_src, py_ns)
    assert rs_mod.bump_inplace() == py_ns["bump_inplace"]() == (22.0, [[1, 99], [2]])


def test_concurrent_cold_cache_builds_are_process_safe(tmp_path: Path):
    cache_dir = tmp_path / "shared_cache"
    worker_py = tmp_path / "worker.py"
    worker_py.write_text(
        "from pyrs import rust\n"
        f"@rust(cache_dir={str(cache_dir)!r})\n"
        "def sq_sum(n: int) -> int:\n"
        "    acc = 0\n"
        "    for i in range(n):\n"
        "        acc += i * i\n"
        "    return acc\n"
        "assert sq_sum(10) == 285\n",
        encoding="utf-8",
    )
    procs = [
        subprocess.Popen(
            [sys.executable, str(worker_py)],
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(4)
    ]
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, f"Worker failed:\nstdout={out}\nstderr={err}"
