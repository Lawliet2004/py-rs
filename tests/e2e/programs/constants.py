import math
import string
import sys
from typing import Final, TypeVar

T = TypeVar("T")
Matrix = list[list[int]]
Pair = tuple[int, str]

MORSE = {"A": ".-", "B": "-...", "C": "-.-."}
REVERSE = {v: k for k, v in MORSE.items()}
ROMAN = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
SQUARES = [i * i for i in range(20)]
PRIMES: set[int] = {2, 3, 5, 7}
GRID: list[list[int]] = [[0] * 3 for _ in range(2)]
GRAPH = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}
SIZE = (3, 4)
INT_MAX = sys.maxsize - 1
K = 4 * math.pi * 1e-07
NAMES: Final[dict[str, float]] = {"x": 1.0, "y": 2.5}
ALPHA = string.ascii_lowercase[::-1]
unused = []


def encode(s: str) -> str:
    return " ".join(MORSE[c] for c in s.upper() if c in MORSE)


def decode(s: str) -> str:
    return "".join([REVERSE.get(p, "?") for p in s.split(" ")])


def roman(n: int) -> str:
    out = ""
    for value, sym in ROMAN:
        while n >= value:
            out += sym
            n -= value
    return out


def misc(i: int) -> tuple[int, bool, int, int, float, float, str]:
    return SQUARES[i], i in PRIMES, len(GRID), SIZE[0] * SIZE[1], K, NAMES["x"], ALPHA[i]


def bfs(start: str) -> list[str]:
    seen = {start}
    order = [start]
    todo = [start]
    while todo:
        cur = todo.pop(0)
        for nxt in GRAPH[cur]:
            if nxt not in seen:
                seen.add(nxt)
                order.append(nxt)
                todo.append(nxt)
    return order


def copies() -> tuple[list[int], int]:
    xs = SQUARES.copy()
    xs.append(1)
    ys = list(SQUARES)
    ys[0] = 9
    return ys, sum(xs) + SQUARES[0] + INT_MAX % 7


def trace(m: Matrix) -> Pair:
    return sum([m[i][i] for i in range(len(m))]), "t"


def last(xs: list[T]) -> T:
    return xs[-1]


def use_last(xs: list[int]) -> tuple[int, str]:
    return last(xs), last(["p", "q"])


def spread(a: list[int], b: set[int], d: dict[str, int]) -> tuple[list[int], list[int], dict[str, int]]:
    return [*a, 7, *b], sorted({*a, 100}), {**d, "z": 1, **{"q": 2}}


def fmt(n: int, x: float) -> str:
    return format(n, "05d") + format(x, ".2f") + format("ab", ">5") + "{:>4}|{}".format(n, x) + "%03d %s" % (n, x)


def raising(k: int) -> int:
    x: int
    if k == 0:
        raise Exception("plain")
    if k == 1:
        raise LookupError
    if k == 2:
        raise ArithmeticError("ar")
    try:
        x = 10 // (k - 3)
    except ZeroDivisionError as e:
        raise ValueError("bad") from e
    return x


def catching(k: int) -> str:
    try:
        return str(raising(k))
    except LookupError:
        return "lookup"
    except ValueError as e:
        return f"value {e}"
    except Exception as e:
        return "any " + str(e)
