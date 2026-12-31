"""Hybrid mode: accelerate what compiles, keep CPython behaviour for everything else."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import ModuleType

import pytest

import pyrs
from pyrs import PyrsCompileError, rust
from pyrs.builder.loader import load_extension
from pyrs.cli import main
from pyrs.decorator import build_file

SOURCE = '''
import math, json
from dataclasses import dataclass

SCALE = 3
CONF = json.loads("{}")


def _sq(x: float, *, k: float = 2.0) -> float:
    return x * x * k


def norm(xs: list[float], p: int = 2) -> float:
    """Doc."""
    return math.sqrt(sum(_sq(x, k=1.0) for x in xs)) * SCALE ** (p - 2)


def fact(n: int) -> int:
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def uses_conf(k: str) -> bool:
    return k in CONF


def untyped(a, b):
    return a + b


def calls_untyped(a: int) -> int:
    return untyped(a, a)


@dataclass
class Point:
    x: int


def get_x(p: Point) -> int:
    return p.x
'''


def _import(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def test_accelerate_replaces_only_what_compiles(tmp_path: Path) -> None:
    path = tmp_path / "hybrid_sample.py"
    path.write_text(SOURCE)
    mod = _import(path)
    report = pyrs.accelerate(mod, cache_dir=tmp_path / "cache", strict=True)

    assert report.compiled == ("_sq", "norm", "fact", "get_x")
    assert "stays in Python" in report.skipped["uses_conf"]
    assert hasattr(mod.get_x, "__pyrs_compiled__")
    assert hasattr(mod.norm, "__pyrs_compiled__")
    assert (mod.norm.__name__, mod.norm.__doc__) == ("norm", "Doc.")
    assert mod.norm([3.0, 4.0]) == 5.0
    assert mod.norm([3.0, 4.0], p=3) == 15.0
    assert mod.fact(30) == math.factorial(30)  # beyond 64 bits: repeated in Python
    assert mod.calls_untyped(4) == 8
    assert mod.get_x(mod.Point(3)) == 3
    with pytest.raises(TypeError):
        mod.fact("x")


def test_report_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "sample.py"
    path.write_text(SOURCE)
    assert main(["report", str(path)]) == 0
    out = capsys.readouterr().out
    assert "4 of 7 top-level functions compile to Rust" in out


@rust
def _private(a: int, b: int = 5, *, c: int = 7) -> int:
    return a + b * c


@rust(fallback=True)
def power(a: int) -> int:
    return 2**a


@rust
def depth(n: int) -> int:
    return 0 if n == 0 else 1 + depth(n - 1)


def test_decorated_private_function_with_defaults() -> None:
    assert _private(1) == 36
    assert _private(1, 2, c=3) == 7
    with pytest.raises(TypeError):
        _private(1, 2, 3)


def test_fallback_covers_big_integers_and_unsupported_code() -> None:
    assert (power(3), power(100)) == (8, 2**100)
    with pytest.warns(RuntimeWarning, match="falling back"):

        @rust(fallback=True)
        def untyped(a):
            return a

    assert untyped("x") == "x"


def test_deep_recursion_raises_instead_of_crashing() -> None:
    assert depth(100) == 100
    with pytest.raises(RecursionError):
        depth(10_000_000)


def test_broad_except_does_not_hide_the_integer_limit(tmp_path: Path) -> None:
    path = tmp_path / "limits.py"
    path.write_text(
        textwrap.dedent(
            """
            def f(a: int) -> int:
                try:
                    return a * a
                except Exception:
                    return -1
            def g(a: int) -> int:
                try:
                    return 10 // a
                except Exception:
                    return -1
            """
        )
    )
    art = build_file(path, output_dir=tmp_path, cache_dir=tmp_path / "cache")
    mod = load_extension(art.module_name, art.so_path)
    assert mod.g(0) == -1
    with pytest.raises(OverflowError):
        mod.f(2**40)


def test_concurrent_builds_do_not_mix_modules(tmp_path: Path) -> None:
    results: dict[int, int] = {}

    def build(i: int) -> None:
        path = tmp_path / f"race{i}.py"
        path.write_text(f"def f() -> int:\n    return {i}\n")
        art = build_file(path, output_dir=tmp_path, cache_dir=tmp_path / "cache")
        results[i] = load_extension(art.module_name, art.so_path).f()

    threads = [threading.Thread(target=build, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == {0: 0, 1: 1, 2: 2}


def test_dataclass_named_like_a_rust_type(tmp_path: Path) -> None:
    source = """
from dataclasses import dataclass, field


@dataclass
class Vec:
    x: float
    name: str
    tags: list[str] = field(default_factory=list)

    def scale(self, py: float) -> float:
        self.x = self.x * py
        self.tags.append("s")
        return self.x


@dataclass
class Result:
    items: list[Vec]


def make(n: int) -> str:
    return "".join(str(i) for i in range(n))
"""
    path = tmp_path / "clash.py"
    path.write_text(source)
    art = build_file(path, output_dir=tmp_path, cache_dir=tmp_path / "cache")
    native = load_extension(art.module_name, art.so_path)
    python = _import(path)
    shown = []
    for m in (python, native):
        v = m.Vec(1e16, "a'b")
        v.scale(2.0)
        shown.append((repr(v), repr(m.Result([v])), m.make(3)))
    assert shown[0] == shown[1]


def test_unknown_keyword_is_a_compile_error() -> None:
    src = "def g(a: int) -> int:\n    return a\ndef f() -> int:\n    return g(b=1)\n"
    with pytest.raises(PyrsCompileError, match="unexpected keyword argument 'b'"):
        pyrs.transpile_source(src)


def test_used_keys_go_back_to_python_if_they_do_not_fit(tmp_path: Path) -> None:
    script = tmp_path / "rows.py"
    script.write_text(
        """
from collections import defaultdict
import pyrs


def add(rows: list[dict[str, float]]) -> float:
    total = 0.0
    for row in rows:
        total = row["a"]
    return total


report = pyrs.accelerate()
assert report.compiled == ("add",), report
print(add([{"a": 1.5, "b": "text"}]), add([{"a": 2}]), add([{"a": 2**70}]))
print(add([defaultdict(lambda: 7.5)]))
for bad in ([{"b": 1.0}], [3]):
    try:
        add(bad)
    except (KeyError, TypeError) as e:
        print(type(e).__name__, e)
""",
        encoding="utf-8",
    )
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert done.stdout.splitlines() == [
        "1.5 2 1180591620717411303424",
        "7.5",
        "KeyError 'a'",
        "TypeError 'int' object is not subscriptable",
    ], done.stderr
