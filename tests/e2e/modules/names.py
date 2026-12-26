"""Functions, constants and variables with names that generated code uses itself."""

import pyrs

n = 8
p = 3


def drop(s: set[int], xs: list[int]) -> None:
    for x in xs:
        s.discard(x)


def init(xs: list[int]) -> set[int]:
    xs.append(n)
    return set(xs)


def py(f: frozenset[int]) -> frozenset[int]:
    return f | {p}


def map_err(s: set[int]) -> set[int]:
    s.add(1)
    return {x + 1 for x in s}


def fill_set(xs: list[int]) -> int:
    n = len(xs)
    return sum(n for n in xs) + n


def py_list_get(xs: list[int], i: int = 1) -> int:
    drop(set(xs), xs)
    return xs[i] + n * p


def divided(a: int, b: int) -> tuple[int, str]:
    return a // b, "x"


def unused(m: int) -> int:
    total = 0
    q, _ = divided(m, 3)
    _, name = divided(m, 2)
    for _ in range(m):
        for _, x in [("a", 1), ("b", 2)]:
            total += x
    return total + q + len(name)


report = pyrs.accelerate()
# compiled: drop init py map_err fill_set py_list_get divided unused

given = {1, 2, 3}
drop(given, [2])
print(given, sorted(init([1, 2])), py(frozenset([1])), sorted(map_err({5})), given)
print(fill_set([4, 5]), py_list_get([1, 2]), py_list_get(xs=[1, 2], i=0), unused(4), n, p)
print(drop.__name__, py_list_get.__name__)
