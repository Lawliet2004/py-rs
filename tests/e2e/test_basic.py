"""End-to-end compile, execute, cache, and CLI tests comparing CPython vs py-rs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import pyrs
from pyrs import build_file, get_artifact, inspect_rust, rust
from pyrs.builder.loader import load_extension


@rust
def sum_to_n(n: int) -> int:
    total: int = 0
    for i in range(n):
        total += i
    return total


@rust
def div_mod_ops(a: int, b: int) -> int:
    return (a // b) * 1000 + (a % b)


@rust
def float_div_mod(a: float, b: float) -> float:
    return (a / b) + (a // b) + (a % b)


@rust
def gcd(a: int, b: int) -> int:
    while b != 0:
        t = b
        b = a % b
        a = t
    return a


@rust
def fib_recursive(n: int) -> int:
    if n <= 1:
        return n
    return fib_recursive(n - 1) + fib_recursive(n - 2)


@rust
def range_stepped_sum(start: int, stop: int, step: int, skip: int) -> int:
    total = 0
    for i in range(start, stop, step):
        if i == skip:
            continue
        total += i
    return total


@rust
def in_bounds(x: int, lo: int, hi: int) -> bool:
    return lo <= x < hi


@rust
def greet_twice(name: str) -> str:
    a = name
    b = name + "!"
    return a + " / " + b


@rust
def rust_keyword_params(type: int, match: int) -> int:
    return type * 10 + match


@rust(checked_overflow=True)
def checked_add(a: int, b: int) -> int:
    return a + b


@rust
def pow_int(base: int, exp: int) -> int:
    return base**exp


@rust
def abs_int(x: int) -> int:
    return abs(x)


@rust
def classify_num(x: int) -> str:
    if 0 <= x < 10:
        label = "small"
    elif x < 0:
        label = "neg"
    else:
        label = "big"
    return label + "!"


def test_sum_to_n_matches_python():
    py_fn = get_artifact(sum_to_n).py_func
    for n in (0, 1, 10, 1000, 100_000):
        assert sum_to_n(n) == py_fn(n)
    assert "#![forbid(unsafe_code)]" in inspect_rust(sum_to_n)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (7, 2),
        (-7, 2),
        (7, -2),
        (-7, -2),
        (6, 2),
        (-6, 2),
        (6, -2),
        (-6, -2),
        (0, 5),
        (0, -5),
    ],
)
def test_integer_floor_div_and_modulo_match_cpython(a: int, b: int):
    py_fn = get_artifact(div_mod_ops).py_func
    assert div_mod_ops(a, b) == py_fn(a, b)


def test_float_div_and_mod_match_cpython():
    py_fn = get_artifact(float_div_mod).py_func
    for a, b in [(7.5, 2.0), (-7.5, 2.0), (7.5, -2.0), (-7.5, -2.0)]:
        assert float_div_mod(a, b) == pytest.approx(py_fn(a, b))


def test_zero_division_raises_python_exception():
    with pytest.raises(ZeroDivisionError):
        div_mod_ops(10, 0)
    with pytest.raises(ZeroDivisionError):
        float_div_mod(10.0, 0.0)


def test_overflow_and_value_errors():
    with pytest.raises(OverflowError):
        checked_add(2**63 - 1, 1)
    with pytest.raises(OverflowError):
        abs_int(-(2**63))
    with pytest.raises(OverflowError):
        div_mod_ops(-(2**63), -1)
    with pytest.raises(OverflowError, match="negative power"):
        pow_int(2, -1)  # 0.5 in Python
    with pytest.raises(ValueError):
        range_stepped_sum(0, 10, 0, -1)
    assert pow_int(2, 10) == 1024


def test_gcd_fib_and_control_flow():
    assert gcd(48, 18) == 6
    assert gcd(1071, 462) == 21
    assert fib_recursive(15) == 610
    assert range_stepped_sum(0, 10, 2, 4) == 0 + 2 + 6 + 8
    assert range_stepped_sum(10, 0, -2, 6) == 10 + 8 + 4 + 2
    assert in_bounds(5, 0, 10) is True
    assert in_bounds(10, 0, 10) is False
    assert in_bounds(-1, 0, 10) is False


def test_strings_and_rust_keyword_identifiers():
    assert greet_twice("pyrs") == "pyrs / pyrs!"
    assert rust_keyword_params(3, 7) == 37
    assert classify_num(-5) == "neg!"
    assert classify_num(5) == "small!"
    assert classify_num(42) == "big!"


def test_disk_cache_hit_and_whitespace_invariance(tmp_path: Path):
    # Share the warm Cargo target dir so the first build in tmp cache stays fast.
    cache_dir = pyrs.default_cache_dir()

    src_v1 = """
def add_one(x: int) -> int:
    return x + 1
"""
    src_v2 = """
# Different comment and extra blank lines should hit the exact same cache key.

def add_one(x: int) -> int:

    return x + 1
"""
    f1 = tmp_path / "mod_v1.py"
    f2 = tmp_path / "mod_v2.py"
    f1.write_text(src_v1, encoding="utf-8")
    f2.write_text(src_v2, encoding="utf-8")

    art1 = build_file(
        f1, module_name="cache_probe", output_dir=tmp_path / "out1", cache_dir=cache_dir
    )
    art2 = build_file(
        f2, module_name="cache_probe", output_dir=tmp_path / "out2", cache_dir=cache_dir
    )

    assert art1.cache_key == art2.cache_key
    assert art2.cache_hit is True
    assert art2.build_time_ms < 100.0


def test_aot_multi_function_module_and_cli(tmp_path: Path):
    mod_file = tmp_path / "primes_mod.py"
    mod_file.write_text(
        """
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def count_primes(limit: int) -> int:
    count = 0
    for n in range(limit):
        if is_prime(n):
            count += 1
    return count
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "dist"
    proc = subprocess.run(
        [sys.executable, "-m", "pyrs.cli", "build", str(mod_file), "-o", str(out_dir)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    suffix = ".pyd" if sys.platform == "win32" else ".so"
    so_path = out_dir / f"primes_mod{suffix}"
    assert so_path.is_file()
    compiled_mod = load_extension("primes_mod", so_path)
    assert compiled_mod.is_prime(97) is True
    assert compiled_mod.is_prime(100) is False
    assert compiled_mod.count_primes(1000) == 168
