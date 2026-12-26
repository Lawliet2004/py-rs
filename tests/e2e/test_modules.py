"""Scripts that use pyrs print the same as when pyrs leaves their functions alone."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import pyrs
from pyrs import PyrsCompileError, rust
from pyrs.builder.loader import load_extension
from pyrs.decorator import build_file

HERE = Path(__file__).parent
LIMIT = 4
changing = 1

SHOW_COMPILED = """
import runpy, sys
report = runpy.run_path(sys.argv[1], run_name="__main__").get("report")
print("compiled:", *(report.compiled if report else ()), file=sys.stderr)
"""


def _run(script: Path, *path: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, path)), "PYTHONUTF8": "1"}
    command = [sys.executable, "-c", SHOW_COMPILED, str(script)]
    return subprocess.run(command, capture_output=True, text=True, env=env, timeout=300)


@pytest.mark.parametrize("name", sorted(p.stem for p in (HERE / "modules").glob("*.py")))
def test_module_behaves_like_cpython(name: str) -> None:
    script = HERE / "modules" / f"{name}.py"
    tested = Path(pyrs.__file__).parents[1]
    plain, compiled = _run(script, HERE / "plain"), _run(script, tested)
    assert plain.returncode == 0, plain.stderr
    assert compiled.returncode == 0, compiled.stderr
    assert compiled.stdout == plain.stdout
    expected = re.search(r"^# compiled: (.*)$", script.read_text(encoding="utf-8"), re.M)
    if expected:
        found = compiled.stderr.rsplit("compiled:", 1)[1].split()
        assert sorted(found) == sorted(expected[1].split())


def test_other_decorators_are_not_ignored() -> None:
    def twice(f):  # type: ignore[no-untyped-def]
        return lambda x: f(f(x))

    with pytest.raises(PyrsCompileError, match="another decorator|missing a type|lambda|Expected"):

        @rust
        @twice
        def inc(x: int) -> int:
            return x + 1


def test_unsupported_decorator_in_a_file(tmp_path: Path) -> None:
    source = tmp_path / "deco.py"
    source.write_text(
        "from functools import cache\n\n\n@cache\n@other\ndef f(x: int) -> int:\n    return x\n"
    )
    with pytest.raises(PyrsCompileError, match="Unsupported decorator '@other'"):
        build_file(source, output_dir=tmp_path)


def test_names_a_decorated_function_cannot_use() -> None:
    def reads_changing() -> None:
        @rust
        def f(x: int) -> int:
            return x + changing

    def reads_captured() -> None:
        LIMIT = 9

        @rust
        def f(x: int) -> int:
            return x + LIMIT

    for attempt in (reads_changing, reads_captured):
        with pytest.raises(PyrsCompileError, match="Undefined variable"):
            attempt()


def bump() -> None:
    global changing
    changing += 1


CLASSES = """
from enum import Enum
from typing import NamedTuple


class Color(Enum):
    RED = 1
    BLUE = 2


class P(NamedTuple):
    x: int
    y: float = 0.5


class Box:
    MAX = 4

    def __init__(self, v: int, w: int = 2) -> None:
        self.v = v
        self.w = w

    def area(self, k: int = 1) -> int:
        return self.v * self.w * k

    def __lt__(self, other: "Box") -> bool:
        return self.v < other.v

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Box) and self.v == other.v

    def __str__(self) -> str:
        return f"Box {self.v}"


def paint(c: Color) -> str:
    return c.name


def pick(n: int) -> Color:
    return Color.RED if n else Color.BLUE


def shift(p: P) -> P:
    return P(p.x + 1, p.y)


def tally(cs: list[Color]) -> dict[Color, int]:
    out: dict[Color, int] = {}
    for c in cs:
        out[c] = out.get(c, 0) + 1
    return out
"""


def test_compiled_classes_used_from_python(tmp_path: Path) -> None:
    source = tmp_path / "shapes_mod.py"
    source.write_text(textwrap.dedent(CLASSES))
    artifact = build_file(source, output_dir=tmp_path)
    m = load_extension(artifact.module_name, artifact.so_path)
    red, blue = m.Color.RED, m.Color.BLUE
    assert m.paint(red) == "RED" and m.pick(1) == red
    assert m.tally([red, red, blue]) == {red: 2, blue: 1}
    x, y = m.shift(m.P(3))
    assert (x, y, m.P(1)[0], len(m.P(1)), tuple(m.P(1, 2.0))) == (4, 0.5, 1, 2, (1, 2.0))
    assert m.P(1) < m.P(2)
    b = m.Box(3)
    assert (m.Box.MAX, b.area(), b.area(k=3), str(b), m.Box(3, w=7).w) == (4, 6, 18, "Box 3", 7)
    assert b < m.Box(4) and b == m.Box(3) and b != m.Box(4)
    assert sorted([m.Box(5), b])[0].v == 3


def test_build_file_includes_other_files(tmp_path: Path) -> None:
    package = tmp_path / "bank"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "rules.py").write_text(
        textwrap.dedent(
            """
            FEE = 3


            class Refused(ValueError):
                pass


            def fee(x: int) -> int:
                if x > 100:
                    raise Refused(f"too much: {x}")
                return FEE


            def _low() -> int:
                return -5


            def broken(x: int) -> int:
                return undefined_name + x
            """
        )
    )
    main = package / "account.py"
    main.write_text(
        "from . import rules\nfrom .rules import fee as cost\n\n\n"
        "def _low() -> int:\n    return 1\n\n\n"
        "def pay(x: int) -> int:\n    return x + cost(x) + rules.fee(_low()) + rules._low()\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        artifact = build_file(main, output_dir=tmp_path)
        m = load_extension(artifact.module_name, artifact.so_path)
        assert m.pay(10) == 10 + 3 + 3 - 5
        assert not hasattr(m, "fee")
        from bank.rules import Refused  # type: ignore[import-not-found]

        with pytest.raises(Refused, match="too much: 200"):
            m.pay(200)
    finally:
        sys.path.remove(str(tmp_path))
    main.write_text("from .rules import broken\n\n\ndef f(x: int) -> int:\n    return broken(x)\n")
    with pytest.raises(PyrsCompileError) as info:
        build_file(main, output_dir=tmp_path)
    assert "rules.py:20:" in str(info.value) and "undefined_name" in str(info.value)
