"""Loops over the rows of 2-D arrays."""

import numpy as np

from pyrs.types import Array1, Array2


def row_sums(a: Array2[float]) -> list[float]:
    out: list[float] = []
    for row in a:
        out.append(row[0] + row[-1])
    return out


def numbered(a: Array2[float]) -> float:
    total = 0.0
    for i, row in enumerate(a):
        for j in range(len(row)):
            if row[j] < 0:
                continue
            total += i * row[j]
    return total


def fit(x: Array2[float], y: Array1[float], rounds: int, rate: float) -> Array1[float]:
    w = np.zeros(x.shape[1])
    for _ in range(rounds):
        for xi, yi in zip(x, y):
            error = yi - float(np.dot(xi.copy(), w))
            for k in range(len(w)):
                w[k] += rate * error * xi[k]
    return w


def scale_rows(a: Array2[float], f: list[float]) -> Array2[float]:
    b = a.copy()
    for i, k in enumerate(f):
        b[i] *= k
    for r, k in zip(a, f):
        b[0] += r * k
    return b


def nested(a: Array2[float]) -> int:
    n = 0
    for r in a:
        for s in a:
            if (r == s).all():
                n += 1
    return n


def biggest(a: Array2[float]) -> list[float]:
    return [float(max(a[i])) for i in range(len(a))]
