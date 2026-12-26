"""`NamedTuple` objects used as tuples, inside of compiled code and from Python."""

from typing import NamedTuple


class P(NamedTuple):
    x: int
    y: float = 2.0

    def scaled(self, k: int) -> "P":
        x, y = self
        return P(x * k, y * k)


class Word(NamedTuple):
    text: str
    count: int


def f(p: P) -> P:
    a, b = p
    return P(a + 1, b)


def _make(n: int) -> P:
    return P(n, n / 2)


def g(n: int) -> float:
    a, b = _make(n)
    c, _ = _make(n + 1)
    return a + b + c


def loop(n: int) -> float:
    ps = [_make(i) for i in range(n)]
    t = 0.0
    for x, y in ps:
        t += x * y
    for i, (x, y) in enumerate(ps):
        t += i * x - y
    return t


def comp(n: int) -> list[float]:
    ps = [P(i, i + 0.5) for i in range(n)]
    return [x + y for x, y in ps if x != 1] + [p[1] for p in ps] + [p[-2] for p in ps]


def words(text: str) -> list[tuple[str, int]]:
    ws = [Word(w, len(w)) for w in text.split()]
    ws.sort(key=lambda w: (-w[1], w[0]))
    out = [(t, c) for t, c in ws]
    a, b = min(ws)
    out.append((a, b))
    return out + [(w.text, w.count) for w in sorted(ws, reverse=True)]


def misc(p: P) -> str:
    q = p._replace(x=7)
    big = q > p
    return f"{q} {len(p)} {p[:1]} {big} {p == q} {p[0]} {q.scaled(2)} {max(p, q)}"


def table(ws: dict[str, Word]) -> dict[str, int]:
    return {k: c for k, (t, c) in ws.items() if t}


def first(ws: list[Word]) -> str:
    (t, n), *rest = ws
    return t * n + str(len(rest))


def swap(a: P, b: P) -> tuple[P, P]:
    a, b = b, a
    return a, b
