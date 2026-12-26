from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar


class Stack:
    MAX = 4

    def __init__(self, name: str, limit: int = 3) -> None:
        self.items: list[int] = []
        self.name = name
        self.limit = min(limit, self.MAX)
        self._pushes = 0

    def push(self, x: int) -> None:
        if len(self.items) >= self.limit:
            raise OverflowError(f"{self.name} is full")
        self.items.append(x)
        self._pushes += 1

    def pop(self) -> int:
        if not self.items:
            raise IndexError("empty")
        return self.items.pop()

    def peek(self, back: int = 0) -> int:
        return self.items[-1 - back]

    @property
    def size(self) -> int:
        return len(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __contains__(self, x: int) -> bool:
        return x in self.items

    def __getitem__(self, i: int) -> int:
        return self.items[i]

    def __str__(self) -> str:
        return f"{self.name}{self.items}"


class Vec:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y

    def __add__(self, other: "Vec") -> "Vec":
        return Vec(self.x + other.x, self.y + other.y)

    def __mul__(self, k: float) -> "Vec":
        return Vec(self.x * k, self.y * k)

    def __rmul__(self, k: float) -> "Vec":
        return self * k

    def __neg__(self) -> "Vec":
        return Vec(-self.x, -self.y)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vec):
            return NotImplemented
        return self.x == other.x and self.y == other.y

    def __lt__(self, other: "Vec") -> bool:
        return self.x < other.x

    def __repr__(self) -> str:
        return f"Vec({self.x}, {self.y})"

    @classmethod
    def zero(cls) -> "Vec":
        return cls(0.0, 0.0)

    @staticmethod
    def unit(k: int = 1) -> "Vec":
        return Vec(float(k), 0.0)


class Shape(ABC):
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    @abstractmethod
    def area(self) -> float: ...

    def describe(self) -> str:
        self.calls += 1
        return f"{self.name}: {self.area():.2f} ({self.calls})"


class Rect(Shape):
    def __init__(self, w: float, h: float) -> None:
        super().__init__("rect")
        self.w = w
        self.h = h

    def area(self) -> float:
        return self.w * self.h


class Square(Rect):
    def __init__(self, s: float) -> None:
        super().__init__(s, s)
        self.name = "square"

    def describe(self) -> str:
        return "[" + super().describe() + "]"


@dataclass
class Acc:
    RATE: ClassVar[float] = 0.5
    owner: str
    balance: float = 0.0
    log: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.log.append("open " + self.owner)

    def grow(self, times: int = 1) -> float:
        for _ in range(times):
            self.balance *= 1 + self.RATE
        return self.balance

    @classmethod
    def rich(cls, owner: str) -> "Acc":
        return cls(owner, 100.0)


@dataclass(slots=True)
class Child(Acc):
    age: int = 3

    def older(self) -> int:
        self.age += 1
        return self.age


def stack_demo(xs: list[int]) -> tuple[int, int, bool, int, str, int]:
    s = Stack("s", limit=9)
    for x in xs:
        s.push(x)
    top = s.pop()
    return top, len(s), 2 in s, s[0], str(s), s.peek(back=1) + s.size


def vec_demo(a: float) -> str:
    v = Vec(a, 1.0) + Vec(1.0, 2.0)
    w = 2.0 * v
    w = w * 3.0
    big = v if v > w else w
    return f"{v} {w!r} {v == w} {v != w} {v < w} {-v} {big} {Vec.zero()} {[Vec.unit(), Vec.unit(3)]}"


def shapes(s: float) -> list[str]:
    r = Rect(s, 2.0)
    q = Square(s)
    r.describe()
    return [r.describe(), q.describe(), q.name]


def accounts() -> tuple[str, float, int, list[str]]:
    a = Acc("bob")
    b = Acc.rich("eve")
    c = Child("kid", 10.0)
    c.grow(times=2)
    return repr(a), b.grow(2) + Acc.RATE, c.older(), c.log
