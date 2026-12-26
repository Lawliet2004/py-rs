"""Classes with type parameters, compiled once for each set of type arguments."""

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


class Stack1[T]:
    def __init__(self) -> None:
        self.items: list[T] = []
    def push(self, x: T) -> None:
        self.items.append(x)
    def pop(self) -> T:
        if not self.items:
            raise IndexError("empty")
        return self.items.pop()
    def __len__(self) -> int:
        return len(self.items)
def g1(n: int) -> tuple[int, str, int]:
    a: Stack1[int] = Stack1()
    b = Stack1[str]()
    for i in range(n):
        a.push(i * 2)
        b.push(str(i))
    return a.pop(), b.pop(), len(a) + len(b)


K2 = TypeVar("K2")
V2 = TypeVar("V2")
class Cache2(Generic[K2, V2]):
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.data: dict[K2, V2] = {}
        self.hits = 0
    def get(self, k: K2) -> V2 | None:
        if k in self.data:
            self.hits += 1
            return self.data[k]
        return None
    def put(self, k: K2, v: V2) -> None:
        if len(self.data) >= self.cap:
            oldest = next(iter(self.data))
            del self.data[oldest]
        self.data[k] = v
def g2(n: int) -> tuple[int, int | None, float | None]:
    c: Cache2[str, int] = Cache2(2)
    d: Cache2[int, float] = Cache2(cap=3)
    for i in range(n):
        c.put(str(i), i)
        d.put(i, i / 2)
    return c.hits, c.get("0"), d.get(n - 1)


T3 = TypeVar("T3")
@dataclass
class Pair3(Generic[T3]):
    a: T3
    b: T3
    def swap(self) -> "Pair3[T3]":
        return Pair3(self.b, self.a)
def _first3(p: Pair3[int]) -> int:
    return p.a
def g3(x: int) -> tuple[int, str, str]:
    p = Pair3(x, 5)
    q = Pair3("u", "v").swap()
    return _first3(p.swap()), q.a, str(p)


@dataclass
class Node4[T]:
    val: T
    next: "Node4[T] | None" = None
class LL4[T]:
    def __init__(self) -> None:
        self.head: Node4[T] | None = None
        self.n = 0
    def add(self, v: T) -> None:
        self.head = Node4(v, self.head)
        self.n += 1
    def items(self) -> list[T]:
        out: list[T] = []
        cur = self.head
        while cur is not None:
            out.append(cur.val)
            cur = cur.next
        return out
def g4(n: int) -> tuple[list[int], list[str]]:
    a = LL4[int]()
    b: LL4[str] = LL4()
    for i in range(n):
        a.add(i)
        b.add("x" * i)
    return a.items(), b.items()


T5 = TypeVar("T5")
class Box5(Generic[T5]):
    def __init__(self, v: T5) -> None:
        self.v = v
    def get(self) -> T5:
        return self.v
def _unbox5(b: Box5[T5], n: int) -> list[T5]:
    return [b.get() for _ in range(n)]
def g5(n: int) -> tuple[list[int], list[str]]:
    return _unbox5(Box5(7), n), _unbox5(Box5("q"), n)


T6 = TypeVar("T6")
E6 = TypeVar("E6")
@dataclass(frozen=True)
class Ok6(Generic[T6]):
    value: T6
@dataclass(frozen=True)
class Err6(Generic[E6]):
    error: E6
Result6 = Ok6[int] | Err6[str]
def _parse6(s: str) -> Ok6[int] | Err6[str]:
    if s.isdigit():
        return Ok6(int(s))
    return Err6(f"bad {s}")
def g6(xs: list[str]) -> list[str]:
    out: list[str] = []
    for x in xs:
        r = _parse6(x)
        if isinstance(r, Ok6):
            out.append(str(r.value + 1))
        else:
            out.append(r.error)
    return out


class HasKey7(Protocol):
    def key(self) -> int: ...
class Job7:
    def __init__(self, p: int) -> None:
        self.p = p
    def key(self) -> int:
        return self.p
class PQ7[T: HasKey7]:
    def __init__(self) -> None:
        self.xs: list[T] = []
    def push(self, x: T) -> None:
        self.xs.append(x)
        self.xs.sort(key=lambda j: j.key())
    def pop(self) -> T:
        return self.xs.pop(0)
def g7(ns: list[int]) -> list[int]:
    q: PQ7[Job7] = PQ7()
    for n in ns:
        q.push(Job7(n))
    return [q.pop().p for _ in ns]


class User8:
    def __init__(self, name: str) -> None:
        self.name = name
T8 = TypeVar("T8")
class Repo8(ABC, Generic[T8]):
    @abstractmethod
    def add(self, k: int, x: T8) -> None: ...
    @abstractmethod
    def find(self, k: int) -> T8 | None: ...
class MemRepo8(Repo8[User8]):
    def __init__(self) -> None:
        self.d: dict[int, User8] = {}
    def add(self, k: int, x: User8) -> None:
        self.d[k] = x
    def find(self, k: int) -> User8 | None:
        return self.d.get(k)
class Service8:
    def __init__(self, repo: Repo8[User8]) -> None:
        self.repo = repo
    def register(self, k: int, name: str) -> str:
        self.repo.add(k, User8(name))
        u = self.repo.find(k)
        return u.name if u is not None else "?"
def g8(name: str) -> str:
    return Service8(MemRepo8()).register(1, name)


class Base9[T]:
    def __init__(self, xs: list[T]) -> None:
        self.xs = xs
    def first(self) -> T:
        return self.xs[0]
    def size(self) -> int:
        return len(self.xs)
class Sub9[T](Base9[T]):
    def last(self) -> T:
        return self.xs[-1]
def g9(n: int) -> tuple[int, int, str, int]:
    a = Sub9([n, n + 1])
    b = Sub9(["x", "y"])
    return a.first(), a.last(), b.last(), b.size()


class Mat10[T]:
    def __init__(self, rows: list[list[T]]) -> None:
        self.rows = rows
    @classmethod
    def of(cls, row: list[T]) -> "Mat10[T]":
        return cls([row])
    @staticmethod
    def wrap(x: T) -> "Mat10[T]":
        return Mat10([[x]])
    def flat(self) -> list[T]:
        return [x for r in self.rows for x in r]
    def map_str(self) -> "Mat10[str]":
        return Mat10([[str(x) for x in r] for r in self.rows])
def g10(n: int) -> tuple[list[int], list[float], list[str]]:
    a = Mat10.of([n, 2])
    b = Mat10.wrap(1.5)
    return a.flat(), b.flat(), a.map_str().flat()


class Opt11[T]:
    def __init__(self, v: T | None = None) -> None:
        self.v = v
    def or_else(self, d: T) -> T:
        return self.v if self.v is not None else d
def g11(n: int) -> tuple[int, list[int], str]:
    a = Opt11(n if n > 0 else None)
    b: Opt11[list[int]] = Opt11()
    c = Opt11[dict[str, int]]({"a": n})
    return a.or_else(9), b.or_else([n]), str(c.or_else({}))


T12 = TypeVar("T12")
@dataclass
class W12(Generic[T12]):
    v: T12
class P12[T]:
    def __init__(self, v: T) -> None:
        self.v = v
    def name(self) -> str:
        return type(self).__name__ + self.__class__.__name__
def g12(n: int) -> tuple[str, str, str, bool]:
    a = W12([n])
    p = P12("x")
    return repr(a), type(a).__name__, p.name(), a == W12([1])


def _pair13[A, B](a: A, b: B) -> "Two13[A, B]":
    return Two13(a, b)
@dataclass
class Two13[A, B]:
    a: A
    b: B
    def flip(self) -> "Two13[B, A]":
        return Two13(self.b, self.a)
def g13(n: int) -> tuple[str, int]:
    t = _pair13(n, "s").flip()
    return t.a, t.b


def g14(n: int) -> tuple[int | None, str, int]:
    a = n if n > 0 else None
    b = None if n > 1 else "z"
    if a is not None:
        return a, str(b), a + 1
    return a, str(b), 0


T15 = TypeVar("T15")
@dataclass
class Named15(Generic[T15]):
    name: str
    value: T15
@dataclass
class Tagged15(Named15[T15]):
    tag: str = "t"
def g15(n: int) -> str:
    return str(Tagged15("a", n)) + str(Tagged15("b", [1.5], tag="q"))
