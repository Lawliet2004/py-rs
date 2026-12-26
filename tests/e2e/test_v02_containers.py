"""End-to-end compile-and-run tests for py-rs v0.2 features (lists, math, str, tuples, dicts)."""

from __future__ import annotations

import math
import re

import pytest

from pyrs import build_file, rust
from pyrs.builder.loader import load_extension


def test_list_operations_and_iteration():
    @rust
    def process_nums(xs: list[int]) -> list[int]:
        out: list[int] = []
        for x in xs:
            if x > 0:
                out.append(x * 2)
        if out:
            out[0] = out[0] + 1
        return out

    assert process_nums([-3, 0, 2, 5, -1, 4]) == [5, 10, 8]
    assert process_nums([-5, 0]) == []


def test_list_indexing_slicing_pop_and_errors():
    @rust
    def list_ops(xs: list[int], idx: int) -> int:
        return xs[idx]

    @rust
    def list_slice(xs: list[int], lo: int, hi: int) -> list[int]:
        return xs[lo:hi]

    # Note: v1.0 rejects mutating a boundary list parameter directly (since PyO3 copies lists
    # across FFI); copy first so local mutation is explicit and matches CPython.
    @rust
    def list_pop_last(xs: list[int]) -> int:
        buf = xs.copy()
        return buf.pop()

    assert list_ops([10, 20, 30], 0) == 10
    assert list_ops([10, 20, 30], -1) == 30
    with pytest.raises(IndexError):
        list_ops([10, 20, 30], 5)
    with pytest.raises(IndexError):
        list_ops([10, 20, 30], -4)

    assert list_slice([0, 1, 2, 3, 4], 1, 4) == [1, 2, 3]
    assert list_slice([0, 1, 2, 3, 4], -3, -1) == [2, 3]
    assert list_slice([0, 1, 2], 5, 10) == []

    assert list_pop_last([7, 8, 9]) == 9
    with pytest.raises(IndexError):
        list_pop_last([])


def test_math_builtins_and_domain_errors():
    @rust
    def hyp_and_trig(a: float, b: float) -> float:
        h = math.sqrt(math.pow(a, 2) + math.pow(b, 2))
        return h + math.sin(0.0) + math.cos(0.0) + math.fabs(-2.5)

    @rust
    def floor_ceil_sum(x: float) -> int:
        return math.floor(x) + math.ceil(x)

    @rust
    def circle_area(r: float) -> float:
        return math.pi * r * r

    @rust
    def safe_log(x: float) -> float:
        return math.log(x)

    assert math.isclose(hyp_and_trig(3.0, 4.0), 5.0 + 0.0 + 1.0 + 2.5, rel_tol=1e-12)
    assert floor_ceil_sum(2.3) == 2 + 3
    assert math.isclose(circle_area(2.0), math.pi * 4.0, rel_tol=1e-12)
    assert math.isclose(safe_log(math.e), 1.0, rel_tol=1e-12)

    @rust
    def take_sqrt(x: float) -> float:
        return math.sqrt(x)

    for compiled, original, value in ((take_sqrt, math.sqrt, -4.0), (safe_log, math.log, 0.0)):
        with pytest.raises(ValueError) as expected:
            original(value)
        with pytest.raises(ValueError, match=re.escape(str(expected.value))):
            compiled(value)


def test_str_methods_and_unicode():
    @rust
    def normalize_csv(line: str) -> str:
        cleaned = line.strip().lower()
        parts = cleaned.split(",")
        out: list[str] = []
        for p in parts:
            t = p.strip()
            if t and not t.startswith("#"):
                out.append(t.upper())
        return "|".join(out)

    @rust
    def unicode_info(s: str) -> tuple[int, str, str, bool]:
        return (len(s), s[0], s[1:3], "é" in s)

    assert normalize_csv("  Apple, #skip, Banana , Cherry  ") == "APPLE|BANANA|CHERRY"
    assert unicode_info("café!") == (5, "c", "af", True)

    @rust
    def bad_split(s: str) -> list[str]:
        return s.split("")

    with pytest.raises(ValueError, match="empty separator"):
        bad_split("abc")


def test_tuple_return_and_unpacking():
    @rust
    def minmax(xs: list[int]) -> tuple[int, int]:
        lo = xs[0]
        hi = xs[0]
        for x in xs:
            if x < lo:
                lo = x
            if x > hi:
                hi = x
        return lo, hi

    @rust
    def span(xs: list[int]) -> int:
        lo, hi = (xs[0], xs[-1])
        return hi - lo

    assert minmax([5, -2, 9, 1, 4]) == (-2, 9)
    assert span([10, 20, 35]) == 25


def test_dict_operations_and_iteration():
    @rust
    def word_counts(text: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for word in text.split():
            w = word.lower()
            counts[w] = counts.get(w, 0) + 1
        return counts

    @rust
    def sum_dict_values(d: dict[str, int]) -> int:
        total = 0
        for _k, v in d.items():
            total += v
        return total

    @rust
    def lookup_strict(d: dict[str, int], key: str) -> int:
        return d[key]

    @rust
    def has_key(d: dict[str, int], key: str) -> bool:
        return key in d

    counts = word_counts("Rust makes Python fast and Python makes Rust fun")
    assert counts == {"rust": 2, "makes": 2, "python": 2, "fast": 1, "and": 1, "fun": 1}
    assert sum_dict_values(counts) == 9
    assert lookup_strict(counts, "rust") == 2
    assert has_key(counts, "python") is True
    assert has_key(counts, "missing") is False

    with pytest.raises(KeyError):
        lookup_strict(counts, "missing")


def test_build_file_with_from_math_import(tmp_path):
    src_file = tmp_path / "geom_mod.py"
    src_file.write_text(
        "from math import pi, sqrt\n\n"
        "def dist_and_area(x: float, y: float) -> tuple[float, float]:\n"
        "    r = sqrt(x * x + y * y)\n"
        "    return r, pi * r * r\n",
        encoding="utf-8",
    )
    artifact = build_file(src_file, output_dir=tmp_path)
    mod = load_extension(artifact.module_name, artifact.so_path)
    r, area = mod.dist_and_area(3.0, 4.0)
    assert math.isclose(r, 5.0, rel_tol=1e-12)
    assert math.isclose(area, math.pi * 25.0, rel_tol=1e-12)
