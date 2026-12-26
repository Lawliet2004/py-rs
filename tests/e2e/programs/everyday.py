"""Small things that ordinary code does."""

from enum import Enum


class Op(Enum):
    ADD = "+"
    MUL = "*"


class Level(Enum):
    LOW = 1
    HIGH = 2
    TOP = 2


def run(op: Op, a: int, b: int) -> int:
    match op:
        case Op.ADD:
            return a + b
        case Op.MUL:
            return a * b


def looked_up(signs: str, n: int) -> int:
    return sum(run(Op(c), n, 2) for c in signs)


def level(n: int) -> str:
    found = Level(n)
    return f"{found} {Level(2)!r} {found.name} {found == Level.HIGH} {found is Level.TOP}"


def with_none(n: int) -> str:
    names = ["ann", None]
    d = {"a": 1, "b": None, "c": n}
    e = {"x": None, "y": [1]}
    return f"{names} {[None, 1.5, 2.5]} {len([None, n])} {d.get('b')} {d} {d['a']} {e}"


def popped(n: int) -> dict[str, int]:
    c = {"x": 1, "y": n}
    c.pop("x", None)
    got = c.pop("y", None)
    c["got"] = got if got is not None else -1
    c["no"] = c.pop("zz", None) or 7
    if c.pop("q", None) is None:
        c["q"] = 2
    return c


def popped_list(n: int) -> list[list[int]]:
    d = {"a": [1], "b": [2]}
    out = []
    x = d.pop("a", None)
    if x:
        x.append(n)
        out.append(x)
    return out + list(d.values())


def grouped(words: list[str]) -> dict[str, set[int]]:
    found: dict[str, set[int]] = {}
    for i, w in enumerate(words):
        found.setdefault(w, set()).add(i)
    return found


def set_text(xs: list[int]) -> str:
    return f"{set(xs)} {frozenset(xs)} {[set(xs[:1])]} {set(xs[:0])}"
