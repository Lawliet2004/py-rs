"""An `int` stays an `int` where a `float` is declared: such functions stay on CPython."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import NamedTuple

import pyrs

def a1(xs: list[float]) -> float:
    return sum(xs)
def a2(xs: list[float], k: int) -> float:
    return sum(xs[:k]) / 2
def a3(xs: list[float]) -> float:
    return sum(x * 2 for x in xs if x > 1)
def a4(xs: list[float]) -> str:
    return str(sum(xs, 0)) + str(sum(xs, 0.0)) + f"{sum(set(xs))}"
def a5(xs: list[float]) -> list[float]:
    return [sum(xs[i:]) for i in range(3)]
def a6(xs: list[int]) -> float:
    return sum(xs, 1.5)
def b1(x: float) -> float:
    return max(x, 0)
def b2(x: float) -> float:
    return min(1, x, 5)
def b3(x: float) -> str:
    return f"{max(0, x)}"
def b4(xs: list[float]) -> float:
    return max(xs, default=0)
def b5(x: float) -> float:
    return x or 0
def b6(x: float) -> float:
    return x and 1
def b7(x: float, n: int) -> float:
    return x if x > 1 else n
def b8(x: float) -> str:
    return str([1, x]) + str((1, x)) + str({"a": x, "b": 1})
def b9(xs: list[float]) -> float:
    return math.prod(xs)
def c1(x: float = 0) -> str:
    return str(x)
def c2(x: float) -> str:
    return c1() + c1(x) + c1(1)
@dataclass
class P:
    x: float = 0
    y: float = 1.5
def c3(n: int) -> str:
    return str(P()) + str(P(n))
class Q(NamedTuple):
    x: float
    y: float = 2
def c4(x: float) -> str:
    return str(Q(x))
def d1(x: float) -> float:
    t = 0
    for i in range(3):
        t += x
    return t
def d2(x: float) -> str:
    t = 0
    s = str(t)
    t = x
    return s + str(t)
def d3(x: float) -> float:
    a, b = 0, x
    a = b
    return a
def d4(x: float, n: int) -> list[float]:
    xs = [x]
    xs.append(n)
    xs[0] = 1
    return xs
def d5(x: float) -> float:
    d: dict[str, float] = {}
    d["a"] = 1
    return d.get("a", 0) + d.get("b", 0)
def d6(x: float) -> list[float]:
    return [0] * 2 + [x]
def d7(x: float) -> tuple[float, float]:
    return 0, x
def d8(x: float) -> float | None:
    return 0 if x > 1 else None
def d9(x: float) -> float | int:
    return 0 if x > 1 else x
def e1(x: float) -> float:
    for y in (1, x):
        if y >= 1:
            return y
    return x
def e2(x: float) -> float:
    return divmod(x, 2)[0] + round(x) + x // 1
def e3(x: float) -> list[float]:
    return sorted([x, 0.5], key=lambda v: 1 if v > 1 else v)
def e4(xs: list[float]) -> float:
    return statistics.mean(xs) + statistics.median(xs) + abs(xs[0])
def e5(x: float) -> float:
    def g(v: float) -> float:
        return 1 if v > 1 else v
    return g(x)
def e6(x: float) -> float:
    h = lambda v: 0 if v > 1 else v  # noqa: E731
    return h(x)
def e7(xs: list[float]) -> list[float]:
    return [x if x > 1 else 0 for x in xs]
def e8(xs: list[float]) -> float:
    it = (x for x in xs if x > 100)
    return next(it, 0)
def e9(x: float) -> float:
    return 2 ** 3 if x > 1 else 1.0 * 2


report = pyrs.accelerate()
# compiled: a1 a2 a3 a5 a6 d9 e2 e4

LISTS = [[], [0.5], [1.5, 2.5, 3.0]]
NUMBERS = [0.0, -1.5, 2.5, 1.0]
for name, fn in sorted(globals().items()):
    if len(name) == 2 and name[1].isdigit():
        kinds = [str(t) for n, t in fn.__annotations__.items() if n != "return"]
        firsts = {"list[float]": LISTS, "list[int]": [[], [1, 2]], "int": [0, 3]}
        for first in firsts.get(kinds[0], NUMBERS):
            try:
                print(name, first, repr(fn(first, *(1 for _ in kinds[1:]))))
            except Exception as exc:
                print(name, first, type(exc).__name__, exc)
print(repr(c1()), P(), Q(1.0))
