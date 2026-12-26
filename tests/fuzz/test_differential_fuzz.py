"""Property-based differential fuzzing: CPython vs compiled py-rs."""

from __future__ import annotations

import math
import random
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pyrs import build_file
from pyrs.builder.loader import load_extension

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1

FUZZ_OPS_SRC = """
import math


def int_ops(a: int, b: int, op: int) -> int:
    if op == 0:
        return a + b
    if op == 1:
        return a - b
    if op == 2:
        return a * b
    if op == 3:
        return a // b
    if op == 4:
        return a % b
    if op == 5:
        return -a
    if op == 6:
        return abs(a)
    if op == 7:
        return a & b
    if op == 8:
        return a | b
    if op == 9:
        return a ^ b
    return a >> b


def int_divmod(a: int, b: int) -> tuple[int, int]:
    return divmod(a, b)


def float_conv(x: float, op: int) -> int:
    if op == 0:
        return int(x)
    if op == 1:
        return round(x)
    if op == 2:
        return math.floor(x)
    return math.ceil(x)


def float_binop(a: float, b: float, op: int) -> float:
    if op == 0:
        return a / b
    if op == 1:
        return a // b
    return a % b


def str_ops(s: str, idx: int, lo: int, hi: int, sub: str) -> tuple[int, str, int, int]:
    return len(s), s[lo:hi], s.find(sub), s.count(sub)


def str_index(s: str, idx: int) -> str:
    return s[idx]


def list_ops(xs: list[int], idx: int, lo: int, hi: int) -> tuple[list[int], list[int], int]:
    return xs[lo:hi], sorted(xs), xs[idx]
"""


@pytest.fixture(scope="module")
def fuzz_mods():
    py_ns: dict = {}
    exec(FUZZ_OPS_SRC, py_ns)
    with tempfile.TemporaryDirectory(prefix="pyrs_fuzz_", ignore_cleanup_errors=True) as tmp:
        p = Path(tmp) / "fuzz_ops.py"
        p.write_text(FUZZ_OPS_SRC, encoding="utf-8")
        art = build_file(p, output_dir=Path(tmp))
        rs_mod = load_extension(art.module_name, art.so_path)
        yield py_ns, rs_mod


def _assert_same_int_result(py_fn, rs_fn, *args):
    try:
        py_val = py_fn(*args)
        py_exc = None
    except Exception as exc:
        py_val = None
        py_exc = type(exc)

    try:
        rs_val = rs_fn(*args)
        rs_exc = None
    except Exception as exc:
        rs_val = None
        rs_exc = type(exc)

    if py_exc is not None:
        assert rs_exc is py_exc, (
            f"args={args}: py raised {py_exc}, rs raised {rs_exc} (val={rs_val})"
        )
    elif isinstance(py_val, int) and not (I64_MIN <= py_val <= I64_MAX):
        assert rs_exc is OverflowError, f"args={args}: py={py_val} out of i64, rs={rs_val}/{rs_exc}"
    elif isinstance(py_val, tuple) and any(
        isinstance(v, int) and not (I64_MIN <= v <= I64_MAX) for v in py_val
    ):
        assert rs_exc is OverflowError, f"args={args}: py={py_val} out of i64, rs={rs_val}/{rs_exc}"
    else:
        assert rs_exc is None, f"args={args}: py={py_val}, rs raised {rs_exc}"
        assert rs_val == py_val, f"args={args}: py={py_val} != rs={rs_val}"


i64_edge_st = st.one_of(
    st.sampled_from([I64_MIN, I64_MIN + 1, -2, -1, 0, 1, 2, I64_MAX - 1, I64_MAX]),
    st.integers(min_value=I64_MIN, max_value=I64_MAX),
)


@settings(max_examples=200, deadline=None)
@given(a=i64_edge_st, b=i64_edge_st, op=st.integers(0, 10))
def test_fuzz_int_ops(fuzz_mods, a: int, b: int, op: int):
    py_ns, rs_mod = fuzz_mods
    # Python rejects huge negative/positive shift counts differently (MemoryError/OverflowError);
    # keep right-shift count within reasonable bounds.
    if op == 10 and abs(b) > 1000:
        b = b % 128
    _assert_same_int_result(py_ns["int_ops"], rs_mod.int_ops, a, b, op)


@settings(max_examples=150, deadline=None)
@given(a=i64_edge_st, b=i64_edge_st)
def test_fuzz_divmod(fuzz_mods, a: int, b: int):
    py_ns, rs_mod = fuzz_mods
    _assert_same_int_result(py_ns["int_divmod"], rs_mod.int_divmod, a, b)


float_edge_st = st.one_of(
    st.sampled_from(
        [0.0, -0.0, 1.5, -1.5, 2.5, 3.5, -2.5, float("nan"), float("inf"), float("-inf")]
    ),
    st.floats(min_value=-1e15, max_value=1e15, allow_nan=False, allow_infinity=False),
)


@settings(max_examples=200, deadline=None)
@given(x=float_edge_st, op=st.integers(0, 3))
def test_fuzz_float_to_int(fuzz_mods, x: float, op: int):
    py_ns, rs_mod = fuzz_mods
    _assert_same_int_result(py_ns["float_conv"], rs_mod.float_conv, x, op)


@settings(max_examples=150, deadline=None)
@given(
    a=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    b=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    op=st.integers(0, 2),
)
def test_fuzz_float_binop(fuzz_mods, a: float, b: float, op: int):
    py_ns, rs_mod = fuzz_mods
    try:
        pv = py_ns["float_binop"](a, b, op)
        pe = None
    except Exception as exc:
        pv, pe = None, type(exc)
    try:
        rv = rs_mod.float_binop(a, b, op)
        re_ = None
    except Exception as exc:
        rv, re_ = None, type(exc)
    if pe is not None:
        assert re_ is pe
    else:
        assert re_ is None
        if math.isnan(pv):
            assert math.isnan(rv)
        elif math.isinf(pv):
            assert rv == pv
        else:
            assert math.isclose(rv, pv, rel_tol=1e-9, abs_tol=1e-9), f"{a}, {b}, {op}: {pv} vs {rv}"


@settings(max_examples=150, deadline=None)
@given(
    s=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=25),
    idx=st.integers(-30, 30),
    lo=st.integers(-30, 30),
    hi=st.integers(-30, 30),
    sub=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=4),
)
def test_fuzz_strings_unicode(fuzz_mods, s: str, idx: int, lo: int, hi: int, sub: str):
    py_ns, rs_mod = fuzz_mods
    assert rs_mod.str_ops(s, idx, lo, hi, sub) == py_ns["str_ops"](s, idx, lo, hi, sub)
    _assert_same_int_result(py_ns["str_index"], rs_mod.str_index, s, idx)


@settings(max_examples=150, deadline=None)
@given(
    xs=st.lists(st.integers(-1000, 1000), max_size=20),
    idx=st.integers(-25, 25),
    lo=st.integers(-25, 25),
    hi=st.integers(-25, 25),
)
def test_fuzz_lists(fuzz_mods, xs: list[int], idx: int, lo: int, hi: int):
    py_ns, rs_mod = fuzz_mods
    _assert_same_int_result(py_ns["list_ops"], rs_mod.list_ops, xs, idx, lo, hi)


def _gen_random_program(rng: random.Random, fn_idx: int) -> str:
    """Generate a valid, bounded, typed Python function with control flow and try/except."""
    lines = [f"def rand_fn_{fn_idx}(a: int, b: int) -> int:"]
    lines.append("    acc: int = a")
    for _ in range(rng.randint(2, 5)):
        kind = rng.choice(["if", "for", "try", "arith"])
        op = rng.choice(["+", "-", "*"])
        c = rng.randint(-10, 10)
        if kind == "arith":
            lines.append(f"    acc = acc {op} {c}")
        elif kind == "if":
            lines.append(f"    if acc > {c}:")
            lines.append(f"        acc += b {op} {rng.randint(-5, 5)}")
            lines.append("    else:")
            lines.append(f"        acc -= {rng.randint(1, 5)}")
        elif kind == "for":
            n = rng.randint(1, 6)
            lines.append(f"    for i in range({n}):")
            lines.append(f"        acc += i * {rng.randint(-3, 3)}")
        elif kind == "try":
            lines.append("    try:")
            lines.append(f"        acc += (a + {c}) // b")
            lines.append("    except ZeroDivisionError:")
            lines.append(f"        acc += {rng.randint(1, 9)}")
    lines.append("    return acc")
    return "\n".join(lines)


def test_fuzz_random_typed_programs(tmp_path: Path):
    rng = random.Random(20261225)
    n_funcs = 25
    src = "\n\n".join(_gen_random_program(rng, i) for i in range(n_funcs)) + "\n"

    py_ns: dict = {}
    exec(src, py_ns)

    mod_file = tmp_path / "rand_progs.py"
    mod_file.write_text(src, encoding="utf-8")
    art = build_file(mod_file, output_dir=tmp_path)
    rs_mod = load_extension(art.module_name, art.so_path)

    for i in range(n_funcs):
        py_fn = py_ns[f"rand_fn_{i}"]
        rs_fn = getattr(rs_mod, f"rand_fn_{i}")
        for _ in range(10):
            a = rng.randint(-50, 50)
            b = rng.choice([0, -3, -1, 1, 2, 7, rng.randint(-20, 20)])
            _assert_same_int_result(py_fn, rs_fn, a, b)
