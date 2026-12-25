"""Wave 0 differential E2E tests verifying compiled Rust matches CPython 3.12."""

from __future__ import annotations

from pathlib import Path

import pytest

from pyrs.builder.loader import load_extension
from pyrs.decorator import build_file


def test_wave0_runtime_parity(tmp_path: Path) -> None:
    src = """\
from dataclasses import dataclass
from typing import Final

LIMIT: Final = 42
PI_APPROX: Final = 3.14

def aug_containers(xs: list[int], d: dict[str, int]) -> int:
    a = xs.copy()
    m = d.copy()
    a[0] += 5
    a[-1] += 2
    m["k"] += 3
    return a[0] + a[-1] + m["k"]

def neg_tuple_idx(t: tuple[int, str, float]) -> tuple[float, str]:
    return (t[-1], t[-2])

def chained_str_cmp(a: str, b: str, c: str) -> bool:
    return a < b < c

def finally_loop(n: int) -> int:
    hits = 0
    for i in range(n):
        try:
            if i == 1:
                continue
            if i == 3:
                break
        finally:
            hits += 1
    return hits

def finally_set_remove_and_except_err(s: set[int]) -> tuple[int, bool]:
    t = s.copy()
    hits = 0
    raised = False
    try:
        try:
            t.remove(99)
        except KeyError:
            _ = 1 // 0
        finally:
            hits += 1
    except ZeroDivisionError:
        raised = True
    return (hits, raised)

def checked_sum_overflow(xs: list[int]) -> int:
    return sum(xs)

def checked_gen_sum_overflow(xs: list[int]) -> int:
    return sum(x for x in xs)

def range_near_max() -> int:
    cnt = 0
    step = 5
    start = 9223372036854775805
    stop = 9223372036854775807
    for _ in range(start, stop, step):
        cnt += 1
    return cnt

@dataclass
class Counter:
    n: int

    def inc(self, d: int) -> int:
        self.n += d
        return self.n
"""
    mod_file = tmp_path / "wave0_e2e.py"
    mod_file.write_text(src, encoding="utf-8")
    artifact = build_file(mod_file, output_dir=tmp_path)
    mod = load_extension(artifact.module_name, artifact.so_path)

    assert mod.LIMIT == 42
    assert mod.PI_APPROX == 3.14
    assert mod.aug_containers([1, 2, 3], {"k": 10}) == 24
    assert mod.neg_tuple_idx((7, "mid", 2.5)) == (2.5, "mid")
    assert mod.chained_str_cmp("a", "b", "c") is True
    assert mod.chained_str_cmp("a", "c", "b") is False
    # i=0 (normal +1), i=1 (continue +1), i=2 (normal +1), i=3 (break +1) => 4
    assert mod.finally_loop(10) == 4
    assert mod.finally_set_remove_and_except_err({1, 2}) == (1, True)
    with pytest.raises(OverflowError):
        mod.checked_sum_overflow([9223372036854775807, 1])
    with pytest.raises(OverflowError):
        mod.checked_gen_sum_overflow([9223372036854775807, 1])
    assert mod.range_near_max() == 1
    c = mod.Counter(10)
    assert c.inc(5) == 15


def test_wave0_negative_numpy_dim_raises_value_error(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    src = """\
import numpy as np
from pyrs.types import Array1

def make_zeros(n: int) -> Array1[float]:
    return np.zeros(n)
"""
    mod_file = tmp_path / "wave0_np_e2e.py"
    mod_file.write_text(src, encoding="utf-8")
    artifact = build_file(mod_file, output_dir=tmp_path)
    mod = load_extension(artifact.module_name, artifact.so_path)
    assert np.array_equal(mod.make_zeros(3), np.zeros(3))
    with pytest.raises(ValueError):
        mod.make_zeros(-5)
