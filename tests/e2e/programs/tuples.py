"""Tuples of any length, *args and zip(*rows)."""

from __future__ import annotations

from dataclasses import dataclass


def t1(xs: tuple[int, ...]) -> tuple[int, int]:
    return sum(xs) + len(xs), xs[-1]


def t2(*xs: int) -> int:
    return sum(xs)
def t2b(a: str, *xs: float, sep: str = "-") -> str:
    return a + sep.join(str(x) for x in xs)
def t2c(n: int) -> tuple[int, int, int, str]:
    ys = [n, n + 1]
    return t2(), t2(1, 2, n), t2(*ys), t2b("q", 1.0, 2.5, sep="+")
def t2d(n: int) -> int:
    ys = [n, n + 1]
    return t2(5, *ys, 6)


def t3(m: list[list[int]]) -> tuple[list[list[int]], list[tuple[int, ...]]]:
    return [list(r) for r in zip(*m)], list(zip(*m))
def t3r(m: list[list[int]]) -> list[list[int]]:
    return [list(r) for r in zip(*m[::-1])]


def t4(words: list[str]) -> dict[tuple[str, ...], list[str]]:
    groups: dict[tuple[str, ...], list[str]] = {}
    for w in words:
        key = tuple(sorted(w))
        groups.setdefault(key, []).append(w)
    return groups
def t4b(words: list[str]) -> str:
    return str(t4(words)) + repr(tuple([1])) + f"{tuple(words)}"


def t5(start: tuple[int, ...], n: int) -> int:
    seen: set[tuple[int, ...]] = {start}
    todo = [start]
    while todo and len(seen) < n:
        cur = todo.pop()
        for i in range(len(cur) - 1):
            nxt = cur[:i] + (cur[i + 1], cur[i]) + cur[i + 2:]
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return len(seen)


def t6(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[bool, bool, list[tuple[int, ...]], int]:
    return a < b, a == b, sorted([a, b, (0, 5)]), (a + b).count(1)


def t7(k: tuple[int, ...]) -> int:
    d: dict[tuple[int, ...], int] = {(1, 2): 5, (): 1}
    return d[k]
def t7b(k: tuple[int, str]) -> int:
    return {(1, "a"): 2}[k]


@dataclass(frozen=True)
class Poly8:
    coeffs: tuple[float, ...]
    names: tuple[str, str] = ("a", "b")
    rest: tuple[int, ...] = ()
    def __add__(self, o: "Poly8") -> "Poly8":
        n = max(len(self.coeffs), len(o.coeffs))
        a = self.coeffs + (0.0,) * (n - len(self.coeffs))
        b = o.coeffs + (0.0,) * (n - len(o.coeffs))
        return Poly8(tuple(x + y for x, y in zip(a, b)))
    def __call__(self, x: float) -> float:
        r = 0.0
        for c in reversed(self.coeffs):
            r = r * x + c
        return r
def t8(x: float) -> tuple[str, float]:
    p = Poly8((1.0, 2.0)) + Poly8((1.0, 0.0, 3.0), rest=(1, 2))
    return repr(p), p(x)


def t9(a: tuple[int, int]) -> tuple[int, ...]:
    r: tuple[int, ...] = a
    r += (9,)
    return r * 2


def t10(n: int, shape: tuple[int, ...] = (2, 3)) -> int:
    p = n
    for s in shape:
        p *= s
    return p


class Log11:
    def __init__(self) -> None:
        self.lines: list[str] = []
    def add(self, *parts: str) -> None:
        self.lines.append(" ".join(parts))
def t11(n: int) -> list[str]:
    log = Log11()
    log.add("a", "b")
    log.add()
    return log.lines
