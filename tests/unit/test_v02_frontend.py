"""Unit tests for py-rs v0.2: CLI check, caret diagnostics, algebraic types, and containers."""

from __future__ import annotations

from pathlib import Path

import pytest

from pyrs.cli import main as cli_main
from pyrs.errors import PyrsCompileError
from pyrs.frontend import lower_module, parse_source
from pyrs.ir import DictType, ListType, TupleType, Type


def _lower(src: str, *, checked_overflow: bool = False):
    parsed = parse_source(src, filename="test_v02.py")
    return lower_module(parsed, module_name="test_v02_mod", checked_overflow=checked_overflow)


def test_algebraic_type_properties():
    li = ListType(Type.INT)
    assert li.rust_type() == "Vec<i64>"
    assert str(li) == "list[int]"
    assert not li.is_copy
    assert not li.is_hashable

    tup_copy = TupleType((Type.INT, Type.BOOL))
    assert tup_copy.rust_type() == "(i64, bool)"
    assert tup_copy.is_copy
    assert tup_copy.is_hashable

    tup_str = TupleType((Type.STR, Type.FLOAT))
    assert tup_str.rust_type() == "(String, f64)"
    assert not tup_str.is_copy
    assert not tup_str.is_hashable

    d = DictType(Type.STR, ListType(Type.FLOAT))
    assert d.rust_type() == "std::collections::HashMap<String, Vec<f64>>"
    assert str(d) == "dict[str, list[float]]"
    assert not d.is_copy
    assert not d.is_hashable


def test_caret_diagnostic_formatting():
    src = "def bad(x: frozenset[int]) -> int:\n    return 0\n"
    with pytest.raises(PyrsCompileError) as exc_info:
        _lower(src)
    msg = str(exc_info.value)
    assert "test_v02.py:1:11:" in msg
    assert "1 | def bad(x: frozenset[int]) -> int:" in msg
    assert "^^^^^^^^^^^^^^" in msg


def test_cli_check_command_ok_and_error(tmp_path: Path, capsys):
    ok_file = tmp_path / "ok_mod.py"
    ok_file.write_text(
        "def sum_vals(xs: list[int]) -> int:\n"
        "    total = 0\n"
        "    for x in xs:\n"
        "        total += x\n"
        "    return total\n",
        encoding="utf-8",
    )
    rc = cli_main(["check", str(ok_file)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "pyrs: ok" in out
    assert "1 function checked" in out

    bad_file = tmp_path / "bad_mod.py"
    bad_file.write_text("def broken(d: dict[float, int]) -> int:\n    return 0\n", encoding="utf-8")
    rc = cli_main(["check", str(bad_file)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "not hashable" in err
    assert "^^^^^" in err


@pytest.mark.parametrize(
    ("src", "expected_fragment"),
    [
        (
            "def f() -> list[int]:\n    xs = []\n    return xs\n",
            "Empty list literal",
        ),
        (
            "def f() -> dict[str, int]:\n    d = {}\n    return d\n",
            "Empty dict literal",
        ),
        (
            "def f(d: dict[float, int]) -> int:\n    return 0\n",
            "not hashable",
        ),
        (
            "def f(d: dict[list[int], int]) -> int:\n    return 0\n",
            "not hashable",
        ),
        (
            "def f() -> list[int]:\n    return [1, 'two']\n",
            "Type mismatch",
        ),
        (
            "def f(t: tuple[int, int]) -> int:\n    a, b, c = t\n    return a\n",
            "arity mismatch",
        ),
        (
            "def f(d: dict[str, int]) -> int:\n    return d.get('a')\n",
            "expected 'int', got 'int \\| None'",
        ),
        (
            "from math import comb\ndef f(n: int) -> int:\n    return n\n",
            "Unsupported math import",
        ),
        (
            "def f(s: str) -> list[str]:\n    return s.split(123)\n",
            "separator must be 'str'",
        ),
    ],
)
def test_v02_compile_errors(src: str, expected_fragment: str):
    with pytest.raises(PyrsCompileError, match=expected_fragment):
        _lower(src)
