"""Structural pattern matching."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Point:
    x: int
    y: int


@dataclass
class Circle:
    center: Point
    radius: float


@dataclass
class Label:
    text: str


def _shape(s: Point | Circle | Label) -> str:
    match s:
        case Point(0, 0):
            return "origin"
        case Point(x=0, y=y):
            return f"on y at {y}"
        case Point(x, y) if x == y:
            return f"diagonal {x}"
        case Point():
            return f"point {s.x},{s.y}"
        case Circle(center=Point(x, 0), radius=r):
            return f"circle on x at {x} with {r}"
        case Circle(radius=r) if r > 10:
            return "large"
        case Circle():
            return "circle"
        case Label(text):
            return text.upper()
    return "?"


def shapes(x: int, y: int, r: float, text: str) -> list[str]:
    p = Point(x, y)
    return [_shape(p), _shape(Circle(p, r)), _shape(Label(text))]


def pair(p: tuple[int, int]) -> str:
    match p:
        case (0, y):
            return f"y={y}"
        case (x, 0):
            return f"x={x}"
        case (x, y) if x > y:
            return "falling"
        case _:
            return "other"


def listing(xs: list[int]) -> str:
    match xs:
        case []:
            return "empty"
        case [x]:
            return f"one {x}"
        case [1, *rest]:
            return f"starts with 1, then {rest}"
        case [first, *_, last] if first == last:
            return f"both ends are {first}"
        case [a, b, *more, z]:
            return f"{a} {b} {more} {z}"
        case [a, b]:
            return f"two {a} {b}"
    return "?"


def command(line: str) -> str:
    match line.split():
        case ["go", ("north" | "south") as where]:
            return "going " + where
        case ["take", item]:
            return "taking " + item
        case ["drop", *items]:
            return "dropping " + ",".join(items)
        case []:
            return "nothing"
        case [unknown, *_]:
            return "what is " + unknown
    return "never"


def value(v: int | str | float | None) -> str:
    match v:
        case None:
            return "none"
        case 3:
            return "three"
        case int(n) if n > 10:
            return f"big {n}"
        case int():
            return "int"
        case str(s):
            return "text " + s
        case float() as f:
            return f"float {f}"
    return "?"


def table(d: dict[str, int]) -> str:
    match d:
        case {"x": 0}:
            return "x is zero"
        case {"x": x, "y": y}:
            return f"{x} and {y}"
        case {}:
            return "something else"


def nested(p: tuple[str, list[tuple[int, int]]]) -> int:
    match p:
        case ("sum", [(a, b), (c, d)]):
            return a + b + c + d
        case ("first", [(a, _), *_]):
            return a
        case (name, _):
            return len(name)
