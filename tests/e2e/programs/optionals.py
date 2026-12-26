"""Values that may be None: their text, and lookups that may find None."""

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


class C1:
    def __init__(self, n: int) -> None:
        self.n = n
    def __str__(self) -> str:
        return f"C{self.n}"
    def __repr__(self) -> str:
        return f"C({self.n})"
def _s1(b: str | None, i: int | None, x: float | None, c: C1 | None, u: int | str) -> list[str]:
    return [str(b), f"{b}", f"{b!r}", repr(b), "{}".format(b), str(i), f"{i}", str(x), f"{x}", str(c), f"{c}", f"{c!r}", repr(c), str(u), f"{u}", f"{u!r}", repr(u)]
def o1(n: int) -> list[str]:
    return _s1("z" if n else None, n if n else None, 1.0 if n else None, C1(n) if n else None, "k" if n else 3)
def o1b(b: str | None, u: int | str | None) -> list[str]:
    d = {"a": b}
    out = [str(b), f"{b}", f"<{d.get('a')}>", str(d.get("q")), str(u), f"{u}"]
    print(b, u)
    if b is not None:
        out.append(str(b) + f"{b}")
    return out


def q1(k: str, n: int) -> list[str]:
    d: dict[str, int | None] = {"a": n, "b": None}
    v = d.get(k)
    out = [str(v), str(d.get(k)), str(d.get(k, 7)), str(k in d)]
    if v is None:
        out.append("none")
    else:
        out.append(str(v + 1))
    e: dict[str, list[int] | None] = {"a": [n], "b": None}
    w = e.get(k)
    if w is not None:
        out.append(str(len(w)))
    return out
def q2(xs: list[int | None], n: int) -> list[str]:
    a = next((x for x in xs if x != n), None)
    b = next(iter(xs), None)
    return [str(a), str(b), str(a is None)]
