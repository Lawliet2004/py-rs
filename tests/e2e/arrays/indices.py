"""Single elements of arrays, read and written with every kind of index."""

from pyrs.types import Array1, Array2


def read1(a: Array1[float], i: int) -> float:
    return a[i]


def write1(a: Array1[float], i: int) -> None:
    a[i] = 9.5


def change1(a: Array1[float], i: int) -> None:
    a[i] *= 2.0


def read2(a: Array2[float], i: int, j: int) -> float:
    return a[i, j]


def write2(a: Array2[float], i: int, j: int) -> None:
    a[i, j] = 9.5


def change2(a: Array2[float], i: int, j: int) -> None:
    a[i, j] += 1.5
