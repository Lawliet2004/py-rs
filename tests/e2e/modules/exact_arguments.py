"""Arguments that differ a little from the annotations must still give CPython's result."""

from __future__ import annotations

import contextlib
import copy
import io
import random
from collections import Counter, defaultdict

import numpy as np

import pyrs
from numpy.typing import NDArray



def fl(x: float) -> float:
    return x


def ints(x: int) -> int:
    return x


def lst(xs: list[float]) -> list[float]:
    return [x for x in xs]


def total(xs: list[float], k: float = 2.0) -> float:
    return sum(xs) * k


def dd(d: dict[str, int], k: str) -> int:
    return d[k]


def tup(p: tuple[float, float]) -> tuple[float, float]:
    return p[1], p[0]


def vt(p: tuple[float, ...]) -> float:
    return p[0]


def fs(p: frozenset[int]) -> list[int]:
    return sorted(p)


def opt(x: float | None = None) -> float | None:
    return x


def show(x: float) -> None:
    print("x is", x)


def scale(a: NDArray[np.float64], k: float) -> None:
    for i in range(len(a)):
        a[i] *= k


def draw(n: int) -> int:
    a = random.randint(1, 10)
    return a * n ** 40


def draws(n: int) -> list[int]:
    return [random.randint(1, 10) for _ in range(n)]


def uni(x: int | str) -> str:
    return str(x)


def by(b: bytes) -> int:
    return len(b)


def push(xs: list[float], v: float) -> None:
    xs.append(v)


def many(*xs: float) -> float:
    return xs[0]


def seq(xs: list[int]) -> int:
    return len(xs)


def fi(x: float | int) -> str:
    return str(x)


def fil(xs: list[float | int | None]) -> list[str]:
    return [str(x) for x in xs]


def ulist(x: list[int] | str) -> int:
    return len(x) if isinstance(x, str) else sum(x)


def spread(n: int) -> list[int]:
    return [random.randint(1, 10) ** n for _ in range(3)]


def dropped(xs: list[int]) -> None:
    return xs.append(1)


def power(x: int, y: int) -> float:
    return pow(x, y) / 2


def whole(base: int, exponent: int) -> float:
    return base * whole(base, exponent - 1) if exponent else 1


def factor(name: str) -> float:
    return {"a": 1, "b": 10}[name]


def label(name: str) -> str:
    return f"{factor(name) * 3} ohm"


def largest(xs: list[float]) -> float:
    if not xs:
        return 0
    return max(xs)


def average(xs: list[float]) -> float:
    total = 0
    for x in xs:
        total += x
    return total


def careful(x: int, y: int) -> int:
    try:
        return x**y
    except ValueError:
        return -1


def inverse(x: int, y: int, m: int) -> int:
    return pow(x, y, m)


class Names(list):
    pass


report = pyrs.accelerate()

CALLS = [
    ('fi', 1),
    ('fi', 1.0),
    ('fi', True),
    ('fi', 'a'),
    ('fil', [1, 2.0, None]),
    ('ulist', [1, 2]),
    ('ulist', 'abc'),
    ('ulist', (1, 2)),
    ('fl', 1),
    ('fl', 1.5),
    ('fl', True),
    ('fl', np.float64(2.5)),
    ('ints', True),
    ('ints', np.int64(4)),
    ('ints', 2 ** 70),
    ('lst', [1, 2.5]),
    ('lst', (1.0, 2.0)),
    ('lst', [1.0]),
    ('total', [1, 2]),
    ('total', [1.0, 2.0]),
    ('total', [1.0], 3),
    ('dd', defaultdict(int), 'q'),
    ('dd', Counter('ab'), 'z'),
    ('dd', {'a': 1}, 'a'),
    ('dd', {'a': 1}, 'b'),
    ('tup', (1, 2.0)),
    ('vt', (1, 2)),
    ('vt', (1.0,)),
    ('vt', [1.0]),
    ('fs', frozenset([2, 1])),
    ('fs', {2, 1}),
    ('opt',),
    ('opt', None),
    ('opt', 3),
    ('opt', 3.0),
    ('show', 1),
    ('show', 2.0),
    ('scale', np.arange(3.0), 2),
    ('scale', np.arange(3.0), 2.0),
    ('scale', np.arange(3), 2.0),
    ('scale', np.arange(3, dtype=np.float32), 2.0),
    ('scale', [1.0], 2.0),
    ('draw', 1),
    ('draw', 30),
    ('draws', 3),
    ('uni', 1),
    ('uni', 'a'),
    ('uni', True),
    ('uni', 1.5),
    ('by', b'ab'),
    ('by', bytearray(b'a')),
    ('push', [1.0], 2.0),
    ('push', [1], 2.0),
    ('push', [1.0], 2),
    ('many', 1),
    ('many', 1.0),
    ('fl',),
    ('fl', 1.0, 2.0),
    ('seq', Names([1])),
    ('seq', range(3)),
    ('seq', np.arange(3)),
    ("spread", 30),
    ("spread", 2),
    ("dropped", [3]),
    ("whole", 3, 4),
    ("whole", 2, 0),
    ("label", "b"),
    ("largest", []),
    ("largest", [1.5, 2.0]),
    ("average", []),
    ("average", [1.5, 2]),
    ("power", 16, -3),
    ("power", 16, 3),
    ("careful", 16, -3),
    *(("inverse", x, y, m) for x in (0, 2, 3, -7) for y in (-1, -2, 3) for m in (1, 7, -9, 8)),
]
for name, *args in CALLS:
    given = copy.deepcopy(args)
    random.seed(5)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        try:
            shown = repr(globals()[name](*given))
        except Exception as exc:
            shown = f"{type(exc).__name__}: {exc}"
    print(name, args, "->", shown, printed.getvalue(), given, random.random())
