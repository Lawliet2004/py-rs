"""Results and error messages of everything that takes an index, a key or a divisor."""

from __future__ import annotations

from collections import deque

import pyrs

def a1(n: int) -> list[int]:
    xs = [1, 2]
    del xs[n]
    return xs
def a2(n: int) -> int:
    xs = [1, 2]
    return xs.pop(n)
def a3(n: int) -> list[int]:
    xs = [1, 2]
    xs[n] = 5
    return xs
def a4(n: int) -> list[int]:
    xs = [1, 2]
    xs[n] += 5
    return xs
def a5(n: int) -> int:
    return [1, 2][n]
def a6(n: int) -> list[list[int]]:
    xs = [[1], [2]]
    del xs[n][n]
    return xs
def a7(n: int) -> int:
    xs: list[int] = []
    return xs.pop() + n
def a8(n: int) -> int:
    xs: list[int] = []
    return xs.pop(n)
def b1(n: int) -> int:
    q = deque([1, 2])
    return q[n]
def b2(n: int) -> int:
    q = deque([1, 2])
    q[n] = 4
    return len(q)
def b3(n: int) -> int:
    q = deque([1, 2])
    del q[n]
    return len(q)
def b4(n: int) -> int:
    q: deque[int] = deque()
    return q.pop() + n
def b5(n: int) -> int:
    q: deque[int] = deque()
    return q.popleft() + n
def c1(n: int) -> int:
    d = {1: 2}
    del d[n]
    return len(d)
def c2(n: int) -> int:
    d = {1: 2}
    return d.pop(n)
def c3(n: int) -> int:
    d = {1: 2}
    d[n] += 1
    return d[n]
def c4(n: int) -> int:
    d: dict[int, int] = {}
    return d.popitem()[0] + n
def c5(n: int) -> int:
    s: set[int] = set()
    return s.pop() + n
def c6(n: int) -> int:
    s = {1}
    s.remove(n)
    return len(s)
def c7(n: int) -> int:
    xs = [1, 2]
    xs.remove(n)
    return xs.index(n)
def c8(n: int) -> int:
    return [1, 2].index(n)
def c9(n: int) -> int:
    return (1, 2).index(n)
def d1(n: int) -> str:
    return "ab"[n]
def d2(n: int) -> int:
    return "ab".index(str(n))
def d3(n: int) -> int:
    return "ab".rindex(str(n))
def d4(n: int) -> int:
    return b"ab"[n]
def d5(n: int) -> int:
    b = bytearray(b"ab")
    b[n] = 5
    return b[n]
def d6(n: int) -> bytearray:
    b = bytearray(b"ab")
    b[0] = n
    return b
def d9(n: int) -> bytearray:
    b = bytearray()
    b.append(n)
    return b
def e2(n: int) -> int:
    return max([x for x in [1, 2] if x > n])
def e3(n: int) -> int:
    return min(x for x in [1, 2] if x > n)
def e4(n: int) -> int:
    return 5 // n + 5 % n
def e5(n: int) -> float:
    return 5 / n
def e6(n: int) -> float:
    return 5.0 / n
def e7(n: int) -> float:
    return 5.0 // n
def e8(n: int) -> float:
    return 5.0 % n
def e9(n: int) -> int:
    return 5 % n
def f1(n: int) -> int:
    return divmod(5, n)[0]
def f2(n: int) -> list[int]:
    return list(range(0, 5, n))
def f3(n: int) -> list[int]:
    return [1, 2, 3][::n]
def f4(n: int) -> int:
    return int("x" * n)
def f5(n: int) -> float:
    return float("y" * n)
def f6(n: int) -> str:
    return chr(n - 5)
def f7(n: int) -> int:
    return ord("a" * n)
def f8(n: int) -> list[str]:
    return "a b".split("" if n else " ")
def f9(n: int) -> int:
    a, b = [1] * n
    return a + b
def g1(n: int) -> int:
    a, *b = [1] * n
    return a + len(b)
def g2(n: int) -> int:
    return 1 << n
def g3(n: int) -> int:
    return 1 >> n
def g4(n: int) -> int:
    a, b, *c = [1] * n
    return a + b
def g6(n: int) -> int:
    return next(iter([1] * (n - 5)))
def g7(n: int) -> int:
    return int(str(n), n)
def g8(n: int) -> float:
    return 0.0 ** n
def g9(n: int) -> int:
    return sum(a * b for a, b in zip([1, 2], [1] * n, strict=True))
class Holder:
    def __init__(self, items: list[int]) -> None:
        self.items = items
        self.queue: deque[int] = deque(items)
        self.table: dict[str, list[int]] = {"a": [1, 2, 3]}
        self.queues: list[deque[int]] = [deque(items), deque([7, 8, 9])]
    def drop(self, n: int) -> str:
        del self.items[n]
        del self.queue[n]
        del self.table["a"][n]
        del self.queues[1][n]
        return f"{self.items} {self.queue} {self.table} {self.queues}"
def h1(n: int) -> str:
    return Holder([4, 5, 6]).drop(n)
def h2(n: int) -> list[int]:
    q = deque([1, 2, 3, 4])
    del q[n]
    q.append(9)
    return list(q)
def h3(n: int) -> list[str]:
    xs = ["a", "b", "c", "d"]
    ys = xs[:]
    del xs[n], xs[0]
    return xs + ys
def h4(n: int) -> str:
    q = deque(["a", "b", "c"])
    q.rotate(1)
    del q[n], q[-1]
    return str(q)
def h5(n: int) -> list[list[str]]:
    grid = [["a", "b"], ["c", "d"], ["e", "f"]]
    row = grid[0]
    del grid[n]
    return grid + [row]
def h6(n: int) -> str:
    qs = [deque([1, 2, 3]) for _ in range(2)]
    for q in qs:
        del q[n]
    return str(qs)


def u1(n: int) -> int:
    a, b = [1] * n
    return a + b
def u2(n: int) -> str:
    a, b = "x" * n
    return a + b
def u3(n: int) -> int:
    a, b = range(n)
    return a + b
def u4(n: int) -> int:
    a, b = bytes([1] * n)
    return a + b
def u5(n: int) -> int:
    a, b = deque([1] * n)
    return a + b
def u6(n: int) -> int:
    a, b = tuple([1] * n)
    return a + b
def u7(n: int) -> int:
    t = 0
    for a, b in [[1] * n]:
        t += a + b
    return t
def u9(n: int) -> str:
    a, b = ("k=v" * n).split("=")
    return a + b
def v1(n: int) -> int:
    a, b = sorted([1] * n)
    return a + b
def v2(n: int) -> int:
    a, b = map(abs, [1] * n)
    return a + b
def v3(n: int) -> int:
    a, b = [v for v in range(n)]
    return a + b
def v4(n: int) -> int:
    a, b = (v for v in range(n))
    return a + b
def v5(n: int) -> int:
    [_a, (b, c)] = [[1] * n, [2] * n]
    return b + c
def v6(n: int) -> int:
    a, b, *c = [1] * n
    return a + b
def v7(n: int) -> int:
    a, b = reversed([1] * n)
    return a + b
def w1(n: int) -> str:
    a, b = list("x" * n)
    return a + b


report = pyrs.accelerate()
# compiled: a1 a2 a3 a4 a5 a6 a7 a8 b1 b2 b3 b4 b5 c1 c2 c3 c4 c5 c6 c7 c8 c9 d1 d2 d3 d4 d5 d6 d9 e2 e3 e4 e5 e6 e7 e8 e9 f1 f2 f3 f4 f5 f6 f7 f8 f9 g1 g2 g3 g4 g6 g7 g8 g9 h1 h2 h3 h4 h5 u1 u2 u3 u4 u5 u6 u7 u9 v1 v2 v3 v4 v5 v6 v7 w1

for name, fn in sorted(globals().items()):
    if len(name) == 2 and name[1].isdigit():
        for n in (0, 1, 2, 3, 9, -1, -2, -3, -9):
            try:
                print(name, n, repr(fn(n)))
            except Exception as exc:
                print(name, n, type(exc).__name__, exc)
