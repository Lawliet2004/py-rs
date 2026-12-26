"""Base classes, protocols and unions of classes whose methods are chosen at run time."""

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


class Shape1(ABC):
    @abstractmethod
    def area(self) -> float: ...
    def name(self) -> str:
        return "shape"
    def show(self) -> str:
        return f"{self.name()}:{self.area():.2f}"
class Sq1(Shape1):
    def __init__(self, s: float) -> None:
        self.s = s
    def area(self) -> float:
        return self.s ** 2
    def name(self) -> str:
        return "sq"
class Ci1(Shape1):
    def __init__(self, r: float) -> None:
        self.r = r
    def area(self) -> float:
        return 3.0 * self.r ** 2
def p1(n: int) -> tuple[float, list[str]]:
    shapes: list[Shape1] = []
    for i in range(n):
        if i % 2:
            shapes.append(Sq1(float(i)))
        else:
            shapes.append(Ci1(float(i)))
    return sum(s.area() for s in shapes), [s.show() for s in shapes]
def _total1(shapes: list[Shape1]) -> float:
    return sum(s.area() for s in shapes)
def p1b(x: float) -> float:
    return _total1([Sq1(x), Ci1(x)])
def p1c(x: float) -> tuple[float, str]:
    shapes = [Sq1(x), Ci1(1.0), Sq1(x + 1)]
    big = max(shapes, key=lambda s: s.area())
    return big.area(), type(big).__name__


class Animal2(ABC):
    def __init__(self, name: str) -> None:
        self.name = name
        self.energy = 10
    @abstractmethod
    def noise(self) -> str: ...
    def eat(self, n: int = 1) -> None:
        self.energy += n
class Dog2(Animal2):
    def noise(self) -> str:
        return "woof"
    def eat(self, n: int = 1) -> None:
        super().eat(n)
        self.energy += 1
class Cat2(Animal2):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.lives = 9
    def noise(self) -> str:
        self.energy -= 1
        return "meow" * self.lives
def p2(n: int) -> list[tuple[str, int, str]]:
    zoo: dict[str, Animal2] = {"a": Dog2("rex"), "b": Cat2("tom")}
    for _ in range(n):
        for a in zoo.values():
            a.eat(2)
            a.name += "!"
    zoo["a"].energy = 100
    zoo["b"].eat()
    return [(a.name, a.energy, a.noise()) for a in zoo.values()]


class Expr3(ABC):
    @abstractmethod
    def ev(self, env: dict[str, float]) -> float: ...
@dataclass
class Num3(Expr3):
    v: float
    def ev(self, env: dict[str, float]) -> float:
        return self.v
@dataclass
class Var3(Expr3):
    n: str
    def ev(self, env: dict[str, float]) -> float:
        return env[self.n]
@dataclass
class Bin3(Expr3):
    op: str
    l: Expr3
    r: Expr3
    def ev(self, env: dict[str, float]) -> float:
        a, b = self.l.ev(env), self.r.ev(env)
        if self.op == "+":
            return a + b
        if self.op == "*":
            return a * b
        raise ValueError(f"bad op {self.op}")
def p3(op: str, x: float) -> float:
    e = Bin3("+", Num3(1.0), Bin3(op, Var3("x"), Num3(3.0)))
    return e.ev({"x": x})
def p3b(op: str) -> str:
    return str(Bin3(op, Var3("x"), Num3(3.0)))


class Emp4:
    def __init__(self, name: str, pay: float) -> None:
        self.name = name
        self.pay = pay
    def total(self) -> float:
        return self.pay
class Mgr4(Emp4):
    def __init__(self, name: str, pay: float, bonus: float) -> None:
        super().__init__(name, pay)
        self.bonus = bonus
    def total(self) -> float:
        return super().total() + self.bonus
def _cost4(staff: list[Emp4]) -> float:
    return sum(e.total() for e in staff)
def p4(x: float) -> tuple[float, int]:
    staff: list[Emp4] = [Emp4("a", x), Mgr4("b", x, 5.0)]
    return _cost4(staff), sum(1 for e in staff if isinstance(e, Mgr4))


class Node5(ABC):
    @abstractmethod
    def w(self) -> int: ...
class Leaf5(Node5):
    def w(self) -> int:
        return 1
class Inner5(Node5):
    def __init__(self, kids: list[Node5]) -> None:
        self.kids = kids
    def w(self) -> int:
        return 1 + sum(k.w() for k in self.kids)
def _count5(n: Node5 | int) -> int:
    if isinstance(n, Node5):
        return n.w()
    return n
def p5(n: int) -> int:
    return _count5(Inner5([Leaf5(), Inner5([Leaf5(), Leaf5()])])) + _count5(n)


class HasSize6(Protocol):
    def size(self) -> int: ...
class A6:
    def __init__(self) -> None:
        self.n = 3
    def size(self) -> int:
        return self.n
class B6:
    def __init__(self, k: int) -> None:
        self.k = k
    def size(self) -> int:
        return self.k * 2
def _t6(x: HasSize6, y: HasSize6) -> int:
    return x.size() + y.size()
def p6(k: int) -> int:
    return _t6(A6(), B6(k)) + _t6(B6(k), B6(1))


class V7(ABC):
    wheels = 0
    @abstractmethod
    def go(self) -> str: ...
    def __repr__(self) -> str:
        return f"<{self.go()}>"
class Motor7(V7):
    def go(self) -> str:
        return "vroom"
class Car7(Motor7):
    wheels = 4
class Bike7(V7):
    def go(self) -> str:
        return "ring"
def _make7(kind: str) -> V7:
    if kind == "car":
        return Car7()
    if kind == "bike":
        return Bike7()
    raise ValueError(kind)
def _motor7(on: bool) -> Motor7:
    return Car7() if on else Motor7()
def p7(kind: str) -> tuple[str, str, str]:
    v = _make7(kind)
    m: V7 = _motor7(kind == "car")
    return v.go(), str([v, m]), f"{v} {m!r}"


class T8(ABC):
    @abstractmethod
    def hit(self, o: "T8") -> str: ...
    @property
    @abstractmethod
    def tag(self) -> str: ...
class R8(T8):
    @property
    def tag(self) -> str:
        return "R"
    def hit(self, o: T8) -> str:
        return f"{self.tag}>{o.tag}"
class S8(T8):
    @property
    def tag(self) -> str:
        return "S"
    def hit(self, o: T8) -> str:
        return o.tag + self.tag
def p8(n: int) -> list[str]:
    ts: list[T8] = [R8(), S8()]
    return [a.hit(b) for a in ts for b in ts]


class Tok9(ABC):
    @abstractmethod
    def txt(self) -> str: ...
class Num9(Tok9):
    def __init__(self, v: int) -> None:
        self.v = v
    def txt(self) -> str:
        return str(self.v)
class Op9(Tok9):
    def __init__(self, c: str) -> None:
        self.c = c
    def txt(self) -> str:
        return self.c
def _lex9(s: str) -> list[Tok9]:
    return [Num9(int(c)) if c.isdigit() else Op9(c) for c in s]
def _nums9(n: int) -> list[Tok9]:
    return [Num9(i) for i in range(n)]
def p9(s: str) -> tuple[str, int]:
    toks = _lex9(s)
    total = 0
    for t in toks:
        match t:
            case Num9(v=v):
                total += v
            case Op9():
                total -= 1
    return "".join(t.txt() for t in toks + _nums9(2)), total


@dataclass
class Lit10:
    v: int
@dataclass
class Neg10:
    e: "Ex10"
@dataclass
class Add10:
    a: "Ex10"
    b: "Ex10"
Ex10 = Lit10 | Neg10 | Add10
def _ev10(e: Ex10) -> int:
    if isinstance(e, Lit10):
        return e.v
    if isinstance(e, (Neg10, Add10)):
        kind = type(e).__name__
        if isinstance(e, Neg10):
            return -_ev10(e.e)
        return _ev10(e.a) + _ev10(e.b) + len(kind)
    return 0
def p10(n: int) -> tuple[int, str]:
    e = Add10(Neg10(Lit10(n)), Lit10(5))
    return _ev10(e), repr(e)


class Ev11(ABC):
    def __init__(self, at: float) -> None:
        self.at = at
    @abstractmethod
    def fire(self, log: list[str]) -> list["Ev11"]: ...
class Tick11(Ev11):
    def fire(self, log: list[str]) -> list[Ev11]:
        log.append(f"tick {self.at}")
        if self.at < 3:
            return [Tick11(self.at + 1), Stop11(self.at + 1.5)]
        return []
class Stop11(Ev11):
    def fire(self, log: list[str]) -> list[Ev11]:
        log.append(f"stop {self.at}")
        return []
class Sim11:
    def __init__(self) -> None:
        self.queue: list[Ev11] = []
        self.log: list[str] = []
    def run(self) -> None:
        while self.queue:
            self.queue.sort(key=lambda e: e.at)
            ev = self.queue.pop(0)
            for new in ev.fire(self.log):
                self.queue.append(new)
def p11(n: float) -> list[str]:
    s = Sim11()
    s.queue.append(Tick11(n))
    s.run()
    return s.log


class Sh12(ABC):
    @abstractmethod
    def area(self) -> float: ...
class Sq12(Sh12):
    def __init__(self, s: float) -> None:
        self.s = s
    def area(self) -> float:
        return self.s * self.s
class Re12(Sh12):
    def __init__(self, a: float, b: float) -> None:
        self.a = a
        self.b = b
    def area(self) -> float:
        return self.a * self.b
def total12(shapes: list[Sh12]) -> float:
    return sum(s.area() for s in shapes)
def make12(k: int) -> Sh12:
    return Sq12(2.0) if k else Re12(2.0, 3.0)
def p12(k: int) -> float:
    return total12([make12(k), make12(0)])


class K1:
    def __init__(self, n: int) -> None:
        self.n = n
    def bump(self) -> int:
        self.n += 1
        return self.n
def k1(k: int) -> tuple[list[int], int, bool]:
    a = [x.bump() + x.n for x in [K1(i) for i in range(k)]]
    b = sum(x.bump() * x.bump() for x in [K1(i) for i in range(k)])
    c = any(x.bump() > 2 for x in [K1(i) for i in range(k)])
    return a, b, c
def k1b(k: int) -> dict[str, int]:
    d = {str(i): K1(i) for i in range(k)}
    return {a: b.bump() for a, b in d.items()}
def k1c(k: int) -> list[int]:
    ys = [y for y in [K1(i) for i in range(k)] if y.bump() > 2]
    return [y.n for y in ys]
def k1d(k: int) -> int:
    return next((y.bump() for y in [K1(i) for i in range(k)] if y.bump() > 2), -1)
def k1e(m: int) -> list[int]:
    rows = [[i, i + 1] for i in range(m)]
    return [r.pop() for r in rows]
