"""Functions as arguments and generators: what is refused, and with which message."""

from __future__ import annotations

import pytest

from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module

HEADER = "from collections.abc import Callable, Iterator\n"
APPLY = "def _apply(f: Callable[[int], int], x: int) -> int:\n    return f(x)\n"
ONE = "def _one(n: int) -> Iterator[int]:\n    yield n\n"
ROWS = "def _rows(xss: list[list[int]]) -> Iterator[list[int]]:\n    yield from xss\n"
GROWING = """
def _growing(n: int) -> Iterator[list[int]]:
    cur: list[int] = []
    for i in range(n):
        cur.append(i)
        yield cur
"""


@pytest.mark.parametrize(
    ("src", "match"),
    [
        (APPLY + "def f() -> int:\n    return _apply(lambda a, b: a, 1)\n", "takes 2 arguments"),
        (APPLY + "def f() -> int:\n    return _apply(lambda a: 'x', 1)\n", "returns 'str'"),
        (APPLY + "def f() -> int:\n    return _apply(open, 1)\n", "forbidden"),
        ("def f(x: int) -> Callable[[int], int]:\n    return lambda a: a\n", "only be passed"),
        (
            "def f(n: int) -> int:\n    g = lambda k: g(k - 1)\n    return g(n)\n",
            "because it calls itself",
        ),
        (ONE + "def f() -> int:\n    it = _one(1)\n    return next(it)\n", "in a loop"),
        (
            ONE + "def f(n: int) -> int:\n    for x in _one(n):\n        y = x\n    return y\n",
            "'y'",
        ),
        ("def _g(n: int):\n    yield n\ndef f() -> int:\n    return sum(_g(1))\n", "annotated"),
        (
            "def _g(n: int) -> Iterator[int]:\n    try:\n        yield n\n    except ValueError:\n"
            "        pass\ndef f() -> int:\n    return sum(_g(1))\n",
            "inside try/except",
        ),
        (GROWING + "def f(n: int) -> list[list[int]]:\n    return list(_growing(n))\n", "share"),
        (
            ROWS + "def f(n: int) -> list[list[int]]:\n    rows = [[n], [n]]\n"
            "    for row in _rows(rows):\n        row.append(1)\n    return rows\n",
            r"may share data with 'rows\(\)'",
        ),
        (
            "def _use(xs: list[int]) -> None:\n    row = xs\n    row.append(1)\n"
            "def _each(xss: list[list[int]]) -> None:\n    for xs in xss:\n        _use(xs)\n"
            "def f(n: int) -> list[list[int]]:\n    rows = [[n], [n]]\n    _each(rows)\n"
            "    return rows\n",
            "may share data",
        ),
    ],
)
def test_refused(src: str, match: str) -> None:
    with pytest.raises(PyrsCompileError, match=match):
        lower_module(parse_source(HEADER + src), module_name="m")


def test_templates_are_compiled_once_per_function() -> None:
    src = HEADER + APPLY + "def f(n: int) -> int:\n    return _apply(abs, n) + _apply(abs, 2)\n"
    names = [f.name for f in lower_module(parse_source(src), module_name="m").functions]
    assert len(names) == 3
