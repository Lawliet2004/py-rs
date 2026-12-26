"""Sets of numbers have the order of CPython, also after they crossed into Python and back."""

import random

import pyrs


def walk(s: set[int]) -> list[int]:
    return [x for x in s]


def made(xs: list[int], ys: list[int]) -> set[int]:
    s = set(xs)
    for y in ys:
        s.discard(y)
    return s


def changed(s: set[int], xs: list[int]) -> int:
    for x in xs:
        s.add(x)
        s.discard(x // 2)
    return s.pop() if s else -1


def operators(a: set[int], b: set[int]) -> list[list[int]]:
    c = a.copy()
    c ^= b
    d = set(a)
    d -= b
    e = a | b
    e &= {x * 2 for x in range(40)}
    return [list(a | b), list(a & b), list(a - b), list(a ^ b), list(c), list(d), list(e)]


def cells(n: int) -> set[tuple[int, int]]:
    return {(i, j * j % 7) for i in range(n) for j in range(n)}


def keys(xs: list[int]) -> list[int]:
    d = {x: -x for x in xs}
    return list(set(d)) + list(set(d.values()))


def text(xs: list[int]) -> str:
    s = set(xs)
    return f"{s} {frozenset(xs)} {str([s])}"


def stops_early(limit: int) -> int:
    primes = set(range(3, limit, 2))
    primes.add(2)
    for p in range(3, limit, 2):
        if p in primes:
            primes.difference_update(set(range(p * p, limit, p)))
    total = 0
    for i, p in enumerate(primes):
        if p > limit - 10:
            break
        total += i * p
    return total


report = pyrs.accelerate()
# compiled: walk made changed operators cells keys text stops_early

random.seed(3)
for size, top in ((4, 12), (9, 60), (30, 99), (30, 2**40), (200, 1000)):
    for low in (0, -top):
        xs = [random.randint(low, top) for _ in range(size)]
        ys = [random.randint(low, top) for _ in range(size)]
        a, b = set(xs), set(ys)
        for x in xs[::3]:
            a.discard(x)
        print(walk(a), list(made(xs, ys)), operators(a, b), keys(xs), text(xs))
        a = set(xs)
        print(changed(a, ys), list(a), changed(b, xs[:2]), list(b))
print([list(cells(n)) for n in range(9)], [stops_early(n) for n in (20, 60, 500)])
