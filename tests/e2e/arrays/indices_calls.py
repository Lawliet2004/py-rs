"""Calls of indices.py."""

import itertools

import numpy as np

INDICES = [0, 1, 2, 3, -1, -2, -3, -4, 2**32, -(2**32), 2**63 - 1, -(2**63)]
LINES = [
    lambda: np.arange(3.0),
    lambda: np.arange(0.0),
    lambda: np.arange(8.0)[::-2],
]
TABLES = [
    lambda: np.arange(6.0).reshape(2, 3),
    lambda: np.zeros((0, 3)),
    lambda: np.zeros((2, 0)),
    lambda: np.arange(24.0).reshape(4, 6)[::-2, 1::2],
    lambda: np.arange(6.0).reshape(3, 2).T,
]

CALLS = [
    lambda f=f, make=make, i=i: (f, (make(), i))
    for f, make, i in itertools.product(("read1", "write1", "change1"), LINES, INDICES)
] + [
    lambda f=f, make=make, i=i, j=j: (f, (make(), i, j))
    for f, make, i, j in itertools.product(
        ("read2", "write2", "change2"), TABLES, INDICES, INDICES
    )
]
