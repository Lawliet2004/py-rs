"""Nothing that compiled code is given may end the process, and Ctrl-C must stop it."""

from __future__ import annotations

import _thread
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import pyrs
from pyrs import build_file, rust, transpile_source
from pyrs.builder.loader import load_extension
from pyrs.cli import main

SOURCE = """
import numpy as np
from pyrs import Array1, Array2


def zeros(n: int) -> Array1[np.float64]:
    return np.zeros(n)


def ones(n: int, m: int) -> Array2[np.float64]:
    return np.ones((n, m))


def full(n: int) -> Array1[np.float64]:
    return np.full(n, 1.5)


def count_up(n: int) -> Array1[np.int64]:
    return np.arange(n)


def depth(n: int) -> int:
    return 0 if n == 0 else 1 + depth(n - 1)


class Walker:
    def __init__(self) -> None:
        self.steps = 0

    def go(self, n: int) -> int:
        self.steps += 1
        return 0 if n == 0 else 1 + self.go(n - 1)


def shifted(xs: list[int]) -> tuple[list[int], str]:
    ys = [0] * len(xs)
    try:
        for i in range(len(xs)):
            ys[i] = xs[i] * 4611686018427387904
    except OverflowError:
        return ys, "overflow"
    return ys, ""


def below(n: int) -> int:
    if n > 5:
        return 0
    return n - 1


def above(n: int, m: int) -> int:
    if n < 2 or m <= 2:
        return 0
    return (n - 2) + (m - 3)


def set_later(n: int) -> int:
    if n < 2:
        return 0
    n = n * -1
    return n - 9223372036854775807


def down(n: int) -> int:
    if n == 0:
        return 0
    return 1 + down(n - 1)


def lists(a: int, b: int) -> tuple[int, int]:
    xs = [i * 2 for i in range(a, b)]
    ys = [[j for j in range(i)] for i in range(a, b)]
    return sum(xs) + len(xs), sum([len(y) for y in ys])


def walk(n: int) -> int:
    return Walker().go(n)


def spin_while(n: int) -> int:
    i = 0
    while i < n:
        i += 1
    return i


def spin_range(n: int) -> int:
    total = 0
    for i in range(n):
        total = (total * 31 + i) % 1000003
    return total


def spin_sum(n: int) -> int:
    return sum(i % 3 for i in range(n))


def _few(n: int) -> int:
    total = 0
    for i in range(n):
        total += i % 3
    return total


def _some(n: int) -> int:
    total = 0
    for i in range(n):
        total += _few(100) + i
    return total % 1000


def spin_in_calls(n: int) -> int:
    total = 0
    for _ in range(n // 10**6):
        total += _some(100)
    return total


def spin_deep(n: int) -> int:
    return n if n < 2 else spin_deep(n - 1) + spin_deep(n - 2)


def spin_guarded(n: int) -> int:
    i = 0
    try:
        while i < n:
            i += 1
    except Exception:
        return -1
    finally:
        print("cleaned up")
    return i
"""


@pytest.fixture(scope="module")
def native(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ModuleType]:
    folder = tmp_path_factory.mktemp("safety")
    source = folder / "safety_mod.py"
    source.write_text(SOURCE, encoding="utf-8")
    artifact = build_file(source, output_dir=folder)
    yield load_extension(artifact.module_name, artifact.so_path)


@pytest.mark.parametrize(
    "name, args",
    [("zeros", (2**57,)), ("full", (2**57,)), ("count_up", (2**57,)), ("ones", (2**28, 2**29))],
)
def test_arrays_that_do_not_fit(native: ModuleType, name: str, args: tuple[int, ...]) -> None:
    with pytest.raises(MemoryError, match="Unable to allocate"):
        getattr(native, name)(*args)


def test_arrays_beyond_any_size(native: ModuleType) -> None:
    with pytest.raises(ValueError, match="array is too big"):
        native.zeros(2**62)
    with pytest.raises(ValueError, match="array is too big"):
        native.ones(2**40, 2**40)
    with pytest.raises(ValueError, match="negative dimensions are not allowed"):
        native.ones(-1, 3)
    assert native.ones(0, 2**40).shape == (0, 2**40)
    assert native.ones(2, 3).tolist() == np.ones((2, 3)).tolist()


@pytest.mark.parametrize("name", ["depth", "walk"])
@pytest.mark.parametrize("stack", [256 * 1024, 1024 * 1024])
def test_deep_recursion_in_a_small_thread(native: ModuleType, name: str, stack: int) -> None:
    """In a process of its own: without the guard, this is a segmentation fault."""
    program = f"""
        import threading
        from pathlib import Path
        from pyrs.builder.loader import load_extension

        module = load_extension("safety_mod", Path({native.__file__!r}))

        def run():
            try:
                module.{name}(10**8)
            except RecursionError as error:
                print(error, module.{name}(100))

        threading.stack_size({stack})
        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
    """
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)], capture_output=True, text=True
    )
    assert (done.returncode, done.stdout.strip()) == (0, "maximum recursion depth exceeded 100")


def _interrupted(call: Any, *args: int) -> float:
    """How long the call goes on after Ctrl-C."""
    sent: list[float] = []

    def send() -> None:
        sent.append(time.perf_counter())
        _thread.interrupt_main()

    # Shells start background jobs with Ctrl-C ignored.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    timer = threading.Timer(0.3, send)
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            call(*args)
    finally:
        timer.join()
        signal.signal(signal.SIGINT, before)
    return time.perf_counter() - sent[0]


@pytest.mark.parametrize(
    "name, size",
    [
        ("spin_while", 10**12),
        ("spin_range", 10**12),
        ("spin_sum", 10**12),
        ("spin_in_calls", 10**13),
        ("spin_deep", 90),
    ],
)
def test_ctrl_c_stops(native: ModuleType, name: str, size: int) -> None:
    assert _interrupted(getattr(native, name), size) < 5


def test_ctrl_c_is_not_an_exception(native: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    assert _interrupted(native.spin_guarded, 10**12) < 5
    assert capsys.readouterr().out == "cleaned up\n"


def test_work_in_other_threads_goes_on(native: ModuleType) -> None:
    results: list[int] = []
    thread = threading.Thread(target=lambda: results.append(native.spin_while(10**8)))
    thread.start()
    thread.join()
    assert results == [10**8]


def test_arguments_that_a_guard_rules_out(native: ModuleType) -> None:
    low, high = -(2**63), 2**63 - 1
    assert (native.below(6), native.below(low + 1)) == (0, low)
    with pytest.raises(OverflowError):
        native.below(low)
    assert native.above(2, 3) == 0
    assert native.above(high, 2) == native.above(low, high) == 0
    with pytest.raises(OverflowError):
        native.above(high, high)
    assert native.set_later(1) == 0
    with pytest.raises(OverflowError):
        native.set_later(2)
    assert native.down(500) == 500
    for n in (-1, 10**9):
        with pytest.raises(RecursionError):
            native.down(n)


@pytest.mark.parametrize("a, b", [(0, 0), (3, 1), (-3, 4), (0, 4096), (1, 4099), (-5000, 300)])
def test_lists_over_ranges(native: ModuleType, a: int, b: int) -> None:
    expected = sum(i * 2 for i in range(a, b)) + len(range(a, b))
    assert native.lists(a, b) == (expected, sum(max(i, 0) for i in range(a, b)))


def test_overflow_keeps_what_the_loop_did_before(native: ModuleType) -> None:
    big = 4611686018427387904
    assert native.shifted([1, 0, -1]) == ([big, 0, -big], "")
    assert native.shifted([1, -2, 2, 1]) == ([big, -2 * big, 0, 0], "overflow")


# --- loops that need no look at signals do not pay for one ---


def _core(source: str) -> str:
    return transpile_source(textwrap.dedent(source)).split("mod core_impl")[1].split("pymodule")[0]


@pytest.mark.parametrize(
    "body",
    [
        "for i in range(len(xs)):\n        t += xs[i]",
        "for i in range(1, n):\n        t += xs[i - 1]",
        "for i in range(n):\n        xs[i] = 0.0",
        "for x in xs:\n        t += x",
        "for i in range(3):\n        t += 1.0",
    ],
)
def test_short_loops_are_left_alone(body: str) -> None:
    source = f"def _f(xs: list[float], n: int) -> float:\n    t = 0.0\n    {body}\n    return t\n"
    source += "def g(n: int) -> float:\n    return _f([1.0], n)\n"
    assert "py_is_due(&mut" not in _core(source)


@pytest.mark.parametrize(
    "body",
    [
        "while t < n:\n        t += 1.0",
        "for i in range(n):\n        t += 1.0",
        "for i in range(n):\n        if i < len(xs):\n            t += xs[i]",
        "for i in range(n):\n        if i > 5:\n            continue\n        t += xs[i]",
        "for i in range(n):\n        t += xs[0]",
        "for x in xs:\n        t += _f(xs, n)",
    ],
)
def test_long_loops_look_for_signals(body: str) -> None:
    source = f"def _f(xs: list[float], n: int) -> float:\n    t = 0.0\n    {body}\n    return t\n"
    source += "def g(n: int) -> float:\n    return _f([1.0], n)\n"
    assert "py_is_due(&mut" in _core(source)


@pytest.mark.parametrize(
    "body, once",
    [
        ("for i in range(n):\n        xs[i] += 1.0", True),
        ("for i in range(n):\n        rows[k][i] += xs[i] * 2.0", True),
        ("for i in range(1, n, k):\n        xs[i] = xs[i - 1]", True),
        ("for i in range(n):\n        rows[i][i] = 1.0", False),
        ("for i in range(n):\n        rows[k][i] = rows[0][i]", False),
        ("for i in range(n):\n        xs[i] = xs[0]", False),
        ("for i in range(n):\n        xs[i] = 1.0\n        xs.append(2.0)", False),
        ("for i in range(n):\n        rows[k][i] = 1.0\n        k += 1", False),
        ("for i in range(n):\n        i += 1\n        xs[i] = 1.0", False),
    ],
)
def test_bounds_are_checked_once(body: str, once: bool) -> None:
    source = (
        f"def _f(xs: list[float], rows: list[list[float]], k: int, n: int) -> None:\n    {body}\n"
    )
    source += "def g(n: int) -> None:\n    _f([1.0], [[1.0]], 0, n)\n"
    assert ("= (py_row" in _core(source)) is once


# --- NumPy arrays and threads ---

READS = """
import numpy as np
from pyrs import Array1


def total(a: Array1[np.float64], n: int) -> float:
    s = 0.0
    for _ in range(n):
        for i in range(len(a)):
            s += a[i]
    return s


def plain(n: int) -> int:
    return n + 1
"""


def test_arrays_keep_the_gil(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "reads.py"
    source.write_text(READS, encoding="utf-8")
    assert main(["emit", str(source)]) == 0
    kept = capsys.readouterr().out
    assert "py.detach(|| core_impl::plain" in kept
    assert "py.detach(|| core_impl::total" not in kept
    assert "pymodule(gil_used = true)" in kept
    assert main(["emit", str(source), "--nogil-arrays"]) == 0
    released = capsys.readouterr().out
    assert "py.detach(|| core_impl::total" in released
    assert "gil_used" not in released


def test_no_thread_changes_an_array_meanwhile(tmp_path: Path) -> None:
    source = tmp_path / "reads.py"
    source.write_text(READS, encoding="utf-8")
    artifact = build_file(source, output_dir=tmp_path)
    module = load_extension(artifact.module_name, artifact.so_path)
    a = np.ones(100_000)
    results: list[float] = []
    thread = threading.Thread(target=lambda: results.append(module.total(a, 200)))
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        thread.start()
        while thread.is_alive():
            a[0] += 1.0
            a[0] -= 1.0
    finally:
        thread.join()
        sys.setswitchinterval(old)
    # Every pass over the array saw the same value.
    assert results[0] in (200 * 100_000.0, 200 * 100_001.0)


# --- NaN ---


def _sorted(xs: list[float]) -> list[float]:
    return sorted(xs)


def test_sorting_nan_is_left_to_python() -> None:
    nan = float("nan")
    strict = rust(_sorted)
    with pytest.raises(OverflowError, match="NaN is only known to CPython"):
        strict([3.0, nan, 1.0])
    mixed = rust(fallback=True)(_sorted)
    for xs in ([3.0, nan, 1.0], [nan, 2.0, nan, 1.0, 0.5], [2.0, 1.0]):
        assert repr(mixed(xs)) == repr(sorted(xs))


def test_versions_agree() -> None:
    from pyrs.builder.cache import COMPILER_VERSION, RUNTIME_DIR

    assert pyrs.__version__ == COMPILER_VERSION
    assert f'version = "{COMPILER_VERSION}"' in (RUNTIME_DIR / "pyrs_rt/Cargo.toml").read_text()
