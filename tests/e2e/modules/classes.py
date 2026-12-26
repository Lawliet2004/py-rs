from __future__ import annotations

from dataclasses import dataclass

import pyrs


class Counter2:
    STEP = 2

    def __init__(self, start: int = 0) -> None:
        self.n = start

    def hit(self, times: int = 1) -> int:
        self.n += times * self.STEP
        return self.n


@dataclass
class Pt:
    x: int
    y: int

    def norm1(self) -> int:
        return abs(self.x) + abs(self.y)


class Tuned:
    LIMIT = 3

    def __init__(self) -> None:
        self.v = 1


Tuned.LIMIT = 10


class Patched:
    def __init__(self) -> None:
        self.v = 1

    def get(self) -> int:
        return self.v


def total(xs: list[int]) -> int:
    c = Counter2()
    for x in xs:
        c.hit(x)
    return c.n


def far(n: int) -> int:
    pts = [Pt(i, -i) for i in range(n)]
    return sum(_len(p) for p in pts)


def _len(p: Pt) -> int:
    return p.norm1()


def make(x: int) -> Pt:
    return Pt(x, x)


def tuned() -> int:
    return Tuned.LIMIT


def patched() -> int:
    return Patched().get()


Patched.get = lambda self: 99

report = pyrs.accelerate()
# compiled: total far
print(total([1, 2, 3]), far(5), _len(Pt(3, -4)), type(make(2)) is Pt, tuned(), patched())
print(total([2**62, 2**62]))
