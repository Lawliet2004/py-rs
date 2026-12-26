"""Grouping, counting, bounded deques, and ordering of objects, against CPython."""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import asdict, astuple, dataclass
from itertools import groupby


def g1(s: str) -> list[tuple[str, int]]:
    return [(k, len(list(g))) for k, g in groupby(s)]
def g2(xs: list[int]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for k, g in groupby(sorted(xs, key=lambda x: x % 3), key=lambda x: x % 3):
        out[k] = list(g)
    return out
def g3(words: list[str]) -> list[str]:
    return ["".join(g) for _, g in groupby(words, len)]
def g4(xs: list[int]) -> list[int]:
    return [x * k for k, g in groupby(xs) for x in g] + [sum(1 for _ in g) for k, g in groupby(xs)]
def g5(xs: list[int]) -> list[int]:
    return [k for k, _ in groupby(xs)]


from itertools import count


def c1(n: int) -> int:
    for i in count(1):
        if i * i > n:
            return i
    return 0
def c2(xs: list[str], s: int) -> list[str]:
    out: list[str] = []
    for i, x in zip(count(s), xs):
        out.append(f"{i}{x}")
    for i in count(s, -2):
        if i < 0:
            break
        out.append(str(i))
    return out
def c3(xs: list[str]) -> str:
    return next(f"x{i}" for i in count(1) if f"x{i}" not in xs)


def tr1(s: str) -> list[str]:
    t = str.maketrans("ab", "cd")
    u = str.maketrans("", "", "xyz")
    v = str.maketrans({"a": "AA", "b": ""})
    return [s.translate(t), s.translate(u), s.translate(v), s.translate(str.maketrans("é", "e", "a"))]
def tr2(s: str, a: str, b: str) -> str:
    return s.translate(str.maketrans(a, b))


import collections


def dq1(xs: list[int], n: int) -> list[int]:
    q = deque(maxlen=3)
    for x in xs:
        q.append(x)
    p: deque[int] = deque(xs, maxlen=n)
    p.appendleft(100)
    p.extend([7, 8])
    return list(q) + [0] + list(p) + [len(p), sum(q)]
def dq2(path: str, n: int) -> str:
    last = collections.deque(maxlen=n)
    for c in path:
        if len(last) == n and c in last:
            return "seen " + "".join(last)
        last.append(c)
    return last[0] if last else "none"
class MovingAverage:
    def __init__(self, size: int) -> None:
        self.q: deque[int] = deque(maxlen=size)
    def next(self, val: int) -> float:
        self.q.append(val)
        return sum(self.q) / len(self.q)
def dq3(xs: list[int], n: int) -> list[float]:
    m = MovingAverage(n)
    return [m.next(x) for x in xs]


@dataclass
class Pt:
    x: int
    y: int
@dataclass
class Rec:
    name: str
    n: int
    tags: list[str]
def as1(a: int) -> tuple[dict[str, int], tuple[int, int]]:
    p = Pt(a, 2)
    d = asdict(p)
    d["x"] += 1
    return d, astuple(p)
def as2(a: int) -> tuple[str, int, list[str]]:
    r = Rec("n", a, ["q"])
    t = astuple(r)
    r.tags.append("z")
    return t


@dataclass(order=True, frozen=True)
class Vv:
    x: float
    y: float = 0.0
class Ver:
    def __init__(self, a: int) -> None:
        self.a = a
    def __lt__(self, o: "Ver") -> bool:
        return self.a < o.a
def mo1(a: float) -> tuple[float, float]:
    v = Vv(a)
    vs = [Vv(1.0, 2.0), Vv(a, 1.0)]
    return max(v, Vv(3.0)).x, min(vs).y
def mo2(a: int, b: int) -> tuple[int, int]:
    return max((a, b), (b, a))
def mo3(xs: list[list[int]]) -> list[int]:
    return max(xs)
def mo4(xs: list[tuple[str, int]]) -> tuple[str, int]:
    return min(xs)


@dataclass
class Task:
    pri: int
    name: str
    def __lt__(self, other: "Task") -> bool:
        return self.pri < other.pri
def lt1(ps: list[int]) -> list[str]:
    ts = [Task(p, f"t{i}") for i, p in enumerate(ps)]
    a = [t.name for t in sorted(ts)]
    b = [t.name for t in sorted(ts, reverse=True)]
    ts.sort()
    return a + b + [t.name for t in ts] + [min(ts).name, max(ts).name]
@dataclass(order=True)
class Item:
    w: float
    name: str = ""
def lt2(ws: list[float]) -> list[str]:
    xs = [Item(w, f"n{i}") for i, w in enumerate(ws)]
    xs.sort(reverse=True)
    ys = sorted(xs)
    return [x.name for x in xs] + [y.name for y in ys]
def lt3(xs: list[str]) -> None:
    xs.sort(key=len)


def ce1(a: int, b: int, n: int) -> list[int]:
    out: list[int] = []
    for i in itertools.count(a, step=b):
        if len(out) >= n:
            break
        if i % 2:
            continue
        out.append(i)
    return out
def ce2(start: int) -> int:
    for i, c in zip(itertools.count(start), "abc"):
        print(i, c)
    return next(i for i in itertools.count() if i * i == 49)


class Box:
    def __init__(self, xs: list[int]) -> None:
        self.xs = xs[:]
    def order(self) -> None:
        self.xs.sort(key=lambda x: -x)
@dataclass
class Pn:
    a: int
    n: list[int]
def s3(xs: list[int]) -> None:
    xs.sort()
def s4(xs: list[int]) -> None:
    xs.sort(reverse=True)
def s5(xss: list[list[int]]) -> list[list[int]]:
    yss = [xs[:] for xs in xss]
    for i in range(len(yss)):
        yss[i].sort(key=lambda x: -x)
    yss.sort(key=len)
    return yss
def s6(xs: list[int]) -> dict[str, list[int]]:
    d = {"a": xs[:]}
    d["a"].sort(key=lambda x: -x)
    return d
def s7(xs: list[int]) -> list[int]:
    xs.sort(key=lambda x: x % 3)
    return xs
def s8(xs: list[int]) -> list[int]:
    b = Box(xs)
    b.order()
    return b.xs
def s9(xs: list[int]) -> list[int]:
    ps = [Pn(x, [x]) for x in xs]
    ps.sort(key=lambda p: p.a)
    ps[0].n.append(9)
    ps.sort(key=lambda p: (len(p.n), p.a), reverse=True)
    return [q for p in ps for q in p.n]
def _by(xs: list[str], n: int) -> None:
    xs.sort(key=lambda s: s[n:])
def s10(xs: list[str]) -> list[str]:
    ys = xs[:]
    _by(ys, 1)
    return ys


import heapq


def nl(xs: list[str], n: int) -> list[list[str]]:
    d = {x: i for i, x in enumerate(xs)}
    return [heapq.nlargest(n, xs, key=len), heapq.nsmallest(n, xs, key=lambda x: -d[x])]


def gr(xs: list[int]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for k, g in groupby(sorted(xs, key=lambda x: x % 3), key=lambda x: x % 3):
        out[k] = list(g)
    return out
