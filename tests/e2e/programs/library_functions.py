"""Library functions, some of which run in Python: random, time, statistics, copy and more."""

from __future__ import annotations
import math
import itertools
import functools
import operator
from collections import deque, defaultdict, Counter
from collections.abc import Callable, Iterator, Iterable, Sequence
from dataclasses import dataclass, field, replace, asdict, astuple
from enum import Enum
from typing import NamedTuple, Protocol, TypeVar, Generic, Optional
from abc import ABC, abstractmethod


import random
def r1(seed: int, n: int) -> list[float]:
    random.seed(seed)
    out = [random.random() for _ in range(n)]
    out.append(random.uniform(1, 5))
    out.append(random.gauss(0, 1))
    out.append(random.expovariate(1.5))
    return out
def r2(seed: int, n: int) -> tuple[list[int], list[int], str, list[int], list[str]]:
    random.seed(seed)
    a = [random.randint(1, 6) for _ in range(n)]
    b = [random.randrange(10), random.randrange(5, 9), random.randrange(0, 100, 7)]
    c = random.choice("abcdef")
    d = list(range(n))
    random.shuffle(d)
    return a, b, c + str(random.choice(d)), d, random.choices(["x", "y", "z"], k=4)
def r3(seed: int, n: int, k: int) -> tuple[list[int], list[str]]:
    random.seed(seed)
    s = random.sample(range(n), k)
    w = random.choices(["a", "b", "c"], weights=[1, 2, 3], k=5)
    w2 = random.choices(["a", "b", "c"], [0.1, 0.2, 0.3], k=2)
    return s, w + w2
def r4(a: int, b: int) -> str:
    try:
        return str(random.randint(a, b) > 0)
    except ValueError as e:
        return f"error {e}"
def r5(xs: list[int]) -> int:
    return random.choice(xs)
def r6(a: int, b: int) -> int:
    return random.randint(a, b)


import time
def t1(n: int) -> tuple[bool, bool, bool]:
    a = time.perf_counter()
    b = time.time()
    time.sleep(0.001)
    return time.perf_counter() - a >= 0.001, time.time() >= b, time.time_ns() > 10 ** 18


def m1(xs: list[float]) -> list[float]:
    return [math.fsum(xs), math.dist(xs, xs), math.dist((0.0, 1.5), (xs[0], 2)), math.hypot(1.5, 2.5, xs[0]), math.gamma(xs[0]), math.lgamma(4.5), math.erf(0.3), math.erfc(0.3), math.cbrt(xs[0]), math.nextafter(1.0, 2.0), math.ulp(3.0), math.remainder(7, 4), math.ldexp(1.5, 3)]
def m2(xs: list[int], ys: list[float]) -> tuple[int, float, int, bool, bool, tuple[float, int], tuple[float, float]]:
    return math.prod(xs), math.prod(ys), math.perm(7, 2), math.isclose(0.1 + 0.2, 0.3), math.isclose(1, 2, rel_tol=0.6), math.frexp(ys[0]), math.modf(ys[0])
def m3(x: float) -> str:
    try:
        return str(math.gamma(x))
    except ValueError as e:
        return str(e)
    except OverflowError as e:
        return "over " + str(e)
def m4(x: float) -> str:
    try:
        return str(math.gamma(x))
    except Exception as e:
        return str(e)


import statistics
def s1(xs: list[float]) -> list[float]:
    return [statistics.mean(xs), statistics.fmean(xs), statistics.median(xs), statistics.stdev(xs), statistics.pvariance(xs)]
def s2(xs: list[float]) -> str:
    try:
        return str(statistics.stdev(xs))
    except ValueError as e:
        return f"caught {e}"
def s3(xs: list[float]) -> str:
    try:
        return str(statistics.stdev(xs))
    except KeyError:
        return "wrong"
    except Exception as e:
        return f"any {e}"
def s4(xs: list[float]) -> float:
    return statistics.stdev(xs)


import copy
from copy import deepcopy
@dataclass
class Pt:
    x: int
    tags: list[str]
def c1(n: int) -> tuple[list[list[int]], list[list[int]], str, str, int]:
    a = [[n], [2]]
    b = copy.deepcopy(a)
    b[0].append(9)
    p = Pt(n, ["a"])
    q = deepcopy(p)
    q.tags.append("b")
    q.x = 5
    c = copy.copy(a)
    c.append([7])
    return a, b, str(p), str(q), len(c) + copy.copy(n)


from dataclasses import replace
@dataclass(frozen=True)
class Cfg:
    a: int
    b: str = "x"
    c: float = 1.5
def d1(n: int) -> tuple[str, str]:
    c = Cfg(n)
    d = replace(c, b="y", a=c.a + 1)
    return str(d), str(replace(d, c=n / 2))


import json, os.path
import logging as log
from collections import OrderedDict, namedtuple
from functools import wraps, partial
def u1(n: int) -> int:
    return n + 1


@dataclass
class It:
    n: str
    w: int
def a1(xs: list[str], k: int) -> list[str]:
    a = max(xs, key=len, default="none")
    b = min(xs, key=lambda s: (len(s), s), default="none")
    c = max(xs, default=None)
    d = min((x for x in xs if len(x) > k), key=len, default=None)
    return [a, b, str(c), str(d), "x" if d is None else d.upper()]
def a2(n: int) -> tuple[str, int]:
    items = [It("a", 3), It("b", 5)][:n]
    best = max(items, key=lambda i: i.w, default=None)
    if best is None:
        return "none", 0
    return best.n, best.w
def a3(xs: list[int], n: int) -> int:
    return max((x for x in xs), default=n) + min(xs, default=0)


def z1(xs: list[int], ys: list[str]) -> list[str]:
    out: list[str] = []
    for x, y in zip(xs, ys, strict=True):
        out.append(f"{x}{y}")
    for i, (x, y) in enumerate(zip(xs, ys, strict=False)):
        out.append(f"{i}{x}{y}")
    return out
def z2(xs: list[int], ys: list[int]) -> tuple[int, list[tuple[int, int]], dict[int, int]]:
    return sum(x * y for x, y in zip(xs, ys, strict=True)), list(zip(xs, ys, strict=True)), dict(zip(xs, ys, strict=True))


from math import isclose, prod
def m2b(xs: list[int], ys: list[float]) -> tuple[int, float, int, bool, bool, tuple[float, int], tuple[float, float], bool]:
    return math.prod(xs), prod(ys), math.perm(7, 2), math.isclose(0.1 + 0.2, 0.3), math.isclose(1, 2, rel_tol=0.6), math.frexp(ys[0]), math.modf(ys[0]), isclose(1.0, 1.1, abs_tol=0.2)
