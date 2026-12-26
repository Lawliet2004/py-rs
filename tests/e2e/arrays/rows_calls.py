"""Calls of rows.py."""

import numpy as np


def N(shape, seed=1):
    return np.random.default_rng(seed).normal(size=shape)


CALLS = [
    lambda: ('row_sums', (N((3, 4)),)),
    lambda: ('row_sums', (np.zeros((0, 3)),)),
    lambda: ('numbered', (N((3, 4)),)),
    lambda: ('fit', (N((5, 2)), N(5, 3), 3, 0.1,)),
    lambda: ('fit', (N((5, 2)), N(4, 3), 3, 0.1,)),
    lambda: ('scale_rows', (N((3, 2)), [1.0, 2.0, 3.0],)),
    lambda: ('scale_rows', (N((3, 2)).T, [1.0, 2.0],)),
    lambda: ('nested', (np.ones((3, 2)),)),
    lambda: ('biggest', (N((3, 4)),)),
]
