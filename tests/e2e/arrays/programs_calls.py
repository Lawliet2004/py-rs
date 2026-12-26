"""Calls of programs.py."""

import numpy as np


def A(shape, seed=1, scale=6):
    g = np.random.default_rng(seed)
    return g.normal(size=shape) * 10.0 ** g.integers(-scale, scale + 1, size=shape)


def N(shape, seed=1):
    return np.random.default_rng(seed).normal(size=shape)


def I(shape, seed=1, k=100):
    return np.random.default_rng(seed).integers(-k, k, size=shape)


def special():
    inf, nan = float("inf"), float("nan")
    return np.array([0.0, -0.0, 1.5, -2.5, inf, -inf, nan, 7.0, -7.0, 1e300])


def small():
    return np.array([0.0, 2.0, -0.0, 0.5, 2.0, 3.0, 1.0, -2.0, 2.0, 1e-300])


CALLS = [
    lambda: ('helper_read', (A((4,5)),2,)),
    lambda: ('helper_read', (A((4,5)),9,)),
    lambda: ('helper_write', (A(6),2.5,)),
    lambda: ('rebind', (A(5),)),
    lambda: ('rebind', (np.array([]),)),
    lambda: ('local_views', (6,)),
    lambda: ('life', (np.abs(I((8,9),3,2)),)),
    lambda: ('kmeans_step', (N((20,3)),N((4,3),5),)),
    lambda: ('jacobi', (N((9,8)),5,)),
    lambda: ('jacobi', (N((2,2)),2,)),
    lambda: ('sieve', (100,)),
    lambda: ('softmax', (N(9),)),
    lambda: ('softmax', (np.array([]),)),
    lambda: ('moving', (N(20),4,)),
    lambda: ('histogram', (I(50),7,)),
    lambda: ('gens', (A(40),)),
    lambda: ('comp', (N(4),)),
    lambda: ('sorts', (A(20),)),
    lambda: ('sorts', (special(),)),
    lambda: ('fills', (A(4),3.5,)),
    lambda: ('tests', (A(4),A(4),)),
    lambda: ('tests', (special(),special(),)),
    lambda: ('tests', (A(4),A(5),)),
    lambda: ('errors', (A(3),3,)),
    lambda: ('errors', (A(3),-4,)),
    lambda: ('linalg', (N((3,3)),)),
    lambda: ('linalg', (np.zeros((2,2)),)),
    lambda: ('linalg', (N((2,3)),)),
    lambda: ('bools', (N(30),-0.5,0.5,)),
    lambda: ('where_scalar', (I(10),)),
    lambda: ('ints32', (I(10).astype(np.int32),)),
    lambda: ('f32', (np.abs(N(20)).astype(np.float32),)),
    lambda: ('minmax2', (N((4,4)),)),
    lambda: ('minmax2', (np.zeros((0,3)),)),
    lambda: ('corr', (N(50),N(50,3),)),
    lambda: ('poly', (N(5),[1.0,2.0,3.0],)),
    lambda: ('take', (N(6),np.array([0,-1,2]),)),
    lambda: ('take', (N(6),np.array([0,6]),)),
    lambda: ('stack', (N(2),N(2,2),)),
    lambda: ('var_big', (A((200,60)),)),
    lambda: ('var_big', (A((200,60)).T,)),
    lambda: ('neg_step', (I((4,6)),)),
    lambda: ('train', (np.arange(6.0).reshape(3,2)/6,np.array([1.0,2.0,3.0]),)),
    lambda: ('total', ([np.arange(3.0),N(4)],)),
    lambda: ('v16', (I((3, 4), 5, 9) * 1.0,)),
    lambda: ('v18', (I(5, 5, 9) * 1.0,)),
    lambda: ('v19', (I(5, 5, 9) * 1.0,)),
    lambda: ('v20', (I((3, 4), 5, 9) * 1.0,)),
    lambda: ('v21', (I((3, 4), 5, 9) * 1.0,)),
    lambda: ('v22', (I(5, 5, 9) * 1.0,)),
    lambda: ('v23', (I((3, 4), 5, 9) * 1.0,)),
    lambda: ('v24', (I(5, 5, 9) * 1.0,)),
    lambda: ('v27', (I(5, 5, 9) * 1.0,)),
    lambda: ('v31', (I(5, 5, 9) * 1.0,)),
    lambda: ('v35', (I(5, 5, 9) * 1.0,)),
    lambda: ('v37', (I(5, 5, 9) * 1.0,)),
]
