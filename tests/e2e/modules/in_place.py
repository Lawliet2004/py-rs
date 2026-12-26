"""Arguments that a compiled function changes keep their identity, type and contents."""

import pyrs


def limit(xs: list[int], k: int) -> int:
    xs.append(k)
    return k * k * k


def merge(xs: list[int], ys: list[int]) -> list[int]:
    xs.extend(ys)
    return xs


def inc(xs: list[float]) -> None:
    for i in range(len(xs)):
        xs[i] += 0.5


def swap_rows(m: list[list[int]]) -> None:
    m[0], m[1] = m[1], m[0]


def zero(m: list[list[int]], r: int) -> None:
    for i in range(len(m[r])):
        m[r][i] = 0


def shout(xs: list[int]) -> int:
    print("n =", len(xs))
    return len(xs)


class Sub(list):
    pass


report = pyrs.accelerate()
# compiled: limit merge inc zero shout
a = [1]
print(limit(a, 10**10), a)
a = [1]
print(merge(a, [2]) is a, a)
b = [5]
print(merge(b, b), b)
c = [1, 2.5, True]
print(inc(c), c)
g = [[1], [2]]
r = g[0]
print(swap_rows(g), g, g[1] is r)
row = [1, 2]
g = [row, row, [3]]
print(zero(g, 0), g, g[0] is row)
g = [[1, 2], [3]]
r = g[0]
print(zero(g, 0), g, g[0] is r, r)
z = Sub([1])
print(merge(z, [4]) is z, z, type(z).__name__, shout(z))
