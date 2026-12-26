"""Programs that depend on shared mutable objects must not compile; harmless ones must."""

from __future__ import annotations

import textwrap

import pytest

from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module


def _lower(src: str) -> None:
    lower_module(parse_source(textwrap.dedent(src)), module_name="t")


@pytest.mark.parametrize(
    ("src", "match"),
    [
        (
            """
            def f(m: list[list[int]]) -> int:
                g = [r.copy() for r in m]
                row = g[0]
                g[0][0] = 9
                return row[0]
            """,
            "may share data with 'g'",
        ),
        (
            """
            def f(n: int) -> int:
                g = [[0] * n for _ in range(n)]
                h = g.copy()
                h[0][0] = 1
                return g[0][0]
            """,
            "may share data with 'h'",
        ),
        (
            """
            def f(n: int) -> list[list[int]]:
                same = [0] * n
                g = [same, same]
                for row in g:
                    row.append(1)
                return g
            """,
            "copied from a container element",
        ),
        (
            """
            def f(n: int) -> list[list[int]]:
                g = [[0] * n for _ in range(n)]
                g[1] = g[0]
                g[0][0] = 5
                return g
            """,
            "may be the same object",
        ),
        (
            """
            def f(xs: list[int]) -> list[int]:
                ys = xs
                ys.append(1)
                return ys
            """,
            "caller's argument 'xs'",
        ),
        (
            """
            def _first(g: list[list[int]]) -> list[int]:
                return g[0]
            def f(n: int) -> int:
                g = [[0] * n for _ in range(n)]
                row = _first(g)
                row.append(1)
                return len(g[0])
            """,
            "copied from a container element",
        ),
        (
            """
            def f(d: dict[int, int]) -> int:
                e = d.copy()
                for k in e:
                    e.pop(k)
                return len(e)
            """,
            "may change size while it is being iterated",
        ),
        (
            """
            def f(n: int) -> list[list[int]]:
                return [[0]] * n
            """,
            "same object",
        ),
    ],
)
def test_visible_sharing_is_rejected(src: str, match: str) -> None:
    with pytest.raises(PyrsCompileError, match=match):
        _lower(src)


@pytest.mark.parametrize(
    "src",
    [
        # The loop variable stands for the element, see places.py.
        """
        def f(n: int) -> list[list[int]]:
            g = [[0] * n for _ in range(n)]
            for row in g:
                row.append(1)
            return g
        """,
        # The alias is not read after the change.
        """
        def f(n: int) -> int:
            g = [[0] * n for _ in range(n)]
            row = g[0]
            t = row[0]
            g[0][0] = 9
            return t + g[0][0]
        """,
        # Rebinding refreshes it.
        """
        def f(n: int) -> int:
            g = [[0] * n for _ in range(n)]
            t = 0
            for i in range(n):
                row = g[i]
                t += row[0]
                g[i][0] = i
            return t
        """,
        # Swapping rows leaves every row stored once.
        """
        def f(n: int) -> list[list[int]]:
            g = [[i] * n for i in range(n)]
            g[0], g[1] = g[1], g[0]
            g[0][0] = 7
            return g
        """,
        # A helper that builds a new value does not alias its argument.
        """
        def _step(g: list[list[int]]) -> list[list[int]]:
            return [[x + 1 for x in r] for r in g]
        def f(n: int) -> list[list[int]]:
            g = [[0] * n for _ in range(n)]
            h = _step(g)
            g[0][0] = 5
            return h
        """,
        # Changing the size is fine when the loop ends right after.
        """
        def f(d: dict[int, int]) -> int:
            e = d.copy()
            for k in e:
                if k > 3:
                    del e[k]
                    break
            return len(e)
        """,
    ],
)
def test_harmless_sharing_compiles(src: str) -> None:
    _lower(src)
