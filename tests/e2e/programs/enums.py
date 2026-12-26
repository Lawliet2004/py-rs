from enum import Enum, auto
from typing import NamedTuple


class Color(Enum):
    """Doc."""

    RED = 1
    GREEN = auto()
    CRIMSON = 1

    def is_warm(self) -> bool:
        return self is Color.RED


class Op(Enum):
    ADD = "+"
    MUL = "*"

    def __str__(self) -> str:
        return self.value


class Point(NamedTuple):
    x: int
    y: int = 2

    def dist(self) -> int:
        return abs(self.x) + abs(self.y)


class Unit(NamedTuple):
    name: str
    factor: float


UNITS = 3


def _color(n: int) -> Color:
    return Color.RED if n % 2 else Color.GREEN


def colors(n: int) -> tuple[str, str, int, bool, bool, list[str]]:
    c = _color(n)
    same = c is Color.CRIMSON
    return str(c), repr(c), c.value, same, c != Color.GREEN and c.is_warm(), [m.name for m in Color]


def count_colors(xs: list[int]) -> dict[str, int]:
    seen: dict[Color, int] = {}
    for x in xs:
        c = _color(x)
        seen[c] = seen.get(c, 0) + 1
    return {k.name: v for k, v in seen.items()}


def _apply(op: Op, a: int, b: int) -> int:
    match op:
        case Op.ADD:
            return a + b
        case Op.MUL:
            return a * b
    return 0


def evaluate(a: int, b: int) -> list[str]:
    return [f"{a} {op} {b} = {_apply(op, a, b)} {op!r}" for op in Op]


def points(n: int) -> tuple[str, int, list[str], bool]:
    pts = [Point(i % 3, -i) for i in range(n)]
    pts.append(Point(1))
    top = max(pts)
    return repr(sorted(pts)), top.dist(), [str(p) for p in pts if p == Point(1, 2)], top > pts[0]


def convert(value: float, src: str) -> float:
    table = {"m": Unit("metre", 1.0), "km": Unit("kilometre", 1000.0)}
    if src not in table:
        raise ValueError(f"unknown unit {src!r}")
    return value * table[src].factor


def flag(b: bool) -> bool:
    return b is True or b is not False
