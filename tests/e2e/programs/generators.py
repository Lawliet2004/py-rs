"""Generator functions used by loops and by calls that take all their values."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from dataclasses import dataclass


@dataclass
class Node:
    value: int
    left: Node | None = None
    right: Node | None = None


def _build(values: list[int], lo: int, hi: int) -> Node | None:
    if lo >= hi:
        return None
    mid = (lo + hi) // 2
    return Node(values[mid], _build(values, lo, mid), _build(values, mid + 1, hi))


def _walk(node: Node | None) -> Iterator[int]:
    if node is None:
        return
    yield from _walk(node.left)
    yield node.value
    yield from _walk(node.right)


def _count(start: int = 0, step: int = 1) -> Iterator[int]:
    while True:
        yield start
        start += step


def _primes() -> Iterator[int]:
    found: list[int] = []
    for n in _count(2):
        if all(n % p for p in found):
            found.append(n)
            yield n


def _chunks[T](xs: list[T], size: int) -> Iterator[list[T]]:
    for i in range(0, len(xs), size):
        yield xs[i : i + size]


def _collatz(n: int) -> Generator[int, None, None]:
    while n != 1:
        yield n
        n = n // 2 if n % 2 == 0 else 3 * n + 1
    yield 1


def _noisy(n: int) -> Iterator[int]:
    try:
        for i in range(n):
            print("make", i)
            yield i * i
        print("end")
    finally:
        print("closed")


def _pairs(xs: list[int]) -> Iterator[tuple[int, int]]:
    for i, x in enumerate(xs):
        for y in xs[i + 1 :]:
            yield x, y


def _inverse(xs: list[int]) -> Iterator[float]:
    for x in xs:
        yield 1 / x


def _flat(xss: list[list[int]]) -> Iterator[int]:
    for xs in xss:
        yield from xs


def tree(values: list[int]) -> tuple[list[int], int, int, list[int]]:
    root = _build(sorted(values), 0, len(values))
    total = 0
    last = -1
    for v in _walk(root):
        if v % 2:
            continue
        total += v
        last = v
        if total > 20:
            break
    return list(_walk(root)), total, last, [v * 2 for v in _walk(root) if v > 3]


def first_primes(n: int) -> tuple[list[int], int]:
    out: list[int] = []
    for p in _primes():
        if len(out) == n:
            break
        out.append(p)
    return out, sum(out)


def prime_after(limit: int) -> int:
    for p in _primes():
        if p > limit:
            return p
    return -1


def chunked(xs: list[int], words: list[str], size: int) -> tuple[list[int], list[list[str]]]:
    return [sum(c) for c in list(_chunks(xs, size))], list(_chunks(words, size))


def collatz(n: int) -> tuple[int, int, str, list[int]]:
    steps = 0
    for steps, _ in enumerate(_collatz(n), 1):
        pass
    text = ",".join(map(str, list(_collatz(n))))
    return steps, max(_collatz(n)), text, sorted(_collatz(n))[:3]


def noisy(n: int, stop: int) -> int:
    seen = 0
    for v in _noisy(n):
        print("use", v)
        if v == stop:
            break
        seen += 1
    else:
        print("all")
    return seen


def raising(n: int) -> list[str]:
    log: list[str] = []
    try:
        for v in _noisy(n):
            log.append(str(10 // (v - 1)))
    except ZeroDivisionError as e:
        log.append(str(e))
    return log


def pairs(xs: list[int], goal: int) -> tuple[int, int] | None:
    for a, b in _pairs(xs):
        if a + b == goal:
            return a, b
    return None


def nested(n: int) -> list[int]:
    out: list[int] = []
    for a in _count(1):
        if a > n:
            break
        for b in _collatz(a):
            if b > 20:
                break
            if b == 7:
                continue
            out.append(a * b)
        else:
            out.append(-a)
    return out


def inverse(xs: list[int]) -> tuple[float, list[float]]:
    total = 0.0
    seen: list[float] = []
    try:
        for v in _inverse(xs):
            total += v
            seen.append(v)
    except ZeroDivisionError:
        total = -total
    return total, seen


def flat(xss: list[list[int]]) -> tuple[int, set[int], int | None]:
    return sum(_flat(xss)), set(_flat(xss)), next(_flat(xss), None)


def first(xss: list[list[int]]) -> int:
    return next(_flat(xss))


def flags(n: int) -> bool:
    found = False
    for v in _collatz(n):
        if v > 50:
            found = True
    return found


def quiet(n: int) -> None:
    for v in _collatz(n):
        if v == 4:
            return
        print(v)


def _rows(xss: list[list[int]]) -> Iterator[list[int]]:
    yield from xss


def comprehensions(n: int, k: int) -> tuple[list[float], list[int], set[int], bool, bool]:
    return (
        [k / v for v in _collatz(n)],
        [a - b for a, b in _pairs(list(range(n))) if a + b == k],
        {v % 3 for v in _collatz(n)},
        any(p % k == 0 for p in _primes()),
        all(p < 30 for p in _primes() if p > k),
    )


def searching(n: int, words: list[str]) -> tuple[int, int | None, str | None, int]:
    return (
        next(p for p in _primes() if p > n),
        next((v for v in _collatz(n) if v > 100), None),
        next((c[0] for c in _chunks(words, 2) if len(c) == 2), None),
        sum(len(c) for c in _chunks(words, 2)),
    )


def changing(xss: list[list[int]]) -> list[list[int]]:
    rows: list[list[int]] = []
    for i, row in enumerate(_rows(xss)):
        rows.append([*row, i])
        rows[-1].append(len(row))
    return rows
