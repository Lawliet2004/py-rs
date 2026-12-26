"""@rust functions using imports, constants, classes and helpers of their module."""

import functools
import heapq
import math as m
from collections import Counter, deque
from enum import Enum
from itertools import combinations

from pyrs import rust

N = 5
TWICE = N * 2
Row = list[int]


class Kind(Enum):
    A = 1
    B = 2


class Total:
    def __init__(self) -> None:
        self.value = 0

    def add(self, x: int) -> None:
        self.value += x


def plain(xs: Row) -> int:
    return len(xs) + TWICE


@rust
def helper(x: int) -> int:
    return plain([x]) + int(m.sqrt(16))


@rust
def everything(xs: Row) -> Row:
    heap = xs.copy()
    heapq.heapify(heap)
    q = deque(xs)
    total = Total()
    for x in xs:
        total.add(x)
    kind = Kind.A if len(xs) > 2 else Kind.B
    pairs = len(list(combinations(xs, 2)))
    first = [heapq.heappop(heap), q.popleft(), Counter(xs)[1]]
    return [*first, pairs, total.value, kind.value, helper(1), later(2)]


def later(x: int) -> int:
    return x * N


@rust
@functools.cache
def below(n: int) -> int:
    return n if n < 2 else below(n - 1) + below(n - 2)


@functools.cache
@rust
def above(n: int) -> int:
    return n if n < 2 else above(n - 1) + above(n - 2)


def twice(f):
    @functools.wraps(f)
    def g(x):
        return f(f(x))

    return g


@twice
@rust
def add_n(x: int) -> int:
    return x + N


print(everything([3, 1, 2]), helper(3), below(90), above(90), add_n(1))


class Odd(ValueError):
    """Raised by compiled code."""


@rust
def half(x: int) -> int:
    if x % 2:
        raise Odd(f"odd: {x}")
    try:
        if x > 100:
            raise Odd("large")
    except Odd as exc:
        return len(str(exc))
    return x // 2


try:
    half(3)
except Odd as exc:
    print(type(exc) is Odd, exc, half(4), half(102))
