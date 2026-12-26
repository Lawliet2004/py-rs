"""Functions and lambdas passed to other functions."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from functools import reduce

Step = Callable[[int], int]


def _apply(f: Callable[[int], int], xs: list[int]) -> list[int]:
    return [f(x) for x in xs]


def _fold[T, A](f: Callable[[A, T], A], start: A, xs: list[T]) -> A:
    for x in xs:
        start = f(start, x)
    return start


def _transform[T, U](xs: list[T], f: Callable[[T], U]) -> list[U]:
    out: list[U] = []
    for x in xs:
        out.append(f(x))
    return out


def _times(f: Step, n: int, x: int) -> int:
    for _ in range(n):
        x = f(x)
    return x


def _compose(f: Step, g: Step, x: int) -> int:
    return f(g(x))


def _integrate(f: Callable[[float], float], a: float, b: float, n: int = 100) -> float:
    h = (b - a) / n
    return h * sum(f(a + (i + 0.5) * h) for i in range(n))


def _twice(x: int) -> int:
    return x * 2


def _each(xs: list[int], visit: Callable[[int], None]) -> None:
    for x in xs:
        visit(x)


def _chosen(ops: int, a: float, b: float) -> float:
    if ops == 0:
        return _with(operator.add, a, b)
    if ops == 1:
        return _with(lambda x, y: x - y, a, b)
    return _with(max, a, b)


def _with(op: Callable[[float, float], float], a: float, b: float) -> float:
    return op(a, b)


def basics(xs: list[int], k: int) -> tuple[list[int], list[int], list[int], int]:
    add = lambda x: x + k  # noqa: E731
    k += 1
    return _apply(_twice, xs), _apply(add, xs), _apply(lambda x: x * k - 1, xs), add(10)


def folding(xs: list[int]) -> tuple[int, str, float, int]:
    return (
        _fold(lambda a, b: a + b, 0, xs),
        _fold(lambda a, b: a + str(b), "", xs),
        _fold(lambda a, b: a / 2 + b, 0.0, xs),
        _fold(max, 0, xs),
    )


def reducing(xs: list[int], words: list[str]) -> tuple[int, int, str, int]:
    longest = reduce(lambda a, b: a if len(a) >= len(b) else b, words)
    total = reduce(operator.mul, xs, 1)
    return total, reduce(lambda a, b: a * 10 + b, xs), longest, reduce(math.gcd, xs)


def transforming(xs: list[float]) -> tuple[list[float], list[str], list[bool], list[int]]:
    limit = 2.0
    return (
        _transform(xs, math.sqrt),
        _transform(xs, str),
        _transform(xs, lambda x: x > limit),
        _transform([str(x) for x in xs], len),
    )


def words(ws: list[str]) -> tuple[list[str], list[str]]:
    return _transform(ws, str.upper), _transform(ws, lambda w: w[::-1])


def repeated(n: int, x: int) -> tuple[int, int]:
    def step(v: int) -> int:
        return v * 3 + n

    return _times(step, n, x), _compose(step, lambda v: v - 1, x)


def area(n: int) -> tuple[float, float]:
    scale = 2.0
    return _integrate(math.sin, 0.0, math.pi, n), _integrate(lambda x: scale * x * x, 0, 3)


def collecting(xs: list[int]) -> tuple[list[int], dict[int, int]]:
    seen: list[int] = []
    counts: dict[int, int] = {}

    def visit(x: int) -> None:
        seen.append(x + 1)
        counts[x] = counts.get(x, 0) + 1

    _each(xs, visit)
    _each(xs[:2], lambda x: seen.append(x))
    return seen, counts


def choose(ops: int, a: float, b: float) -> float:
    return _chosen(ops, a, b)


def failing(xs: list[int]) -> list[int]:
    return _apply(lambda x: 10 // x, xs)
