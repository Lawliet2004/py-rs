"""Calls of operations.py."""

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
    lambda: ('arith', (A(50),A(50,2),1.7,)),
    lambda: ('arith', (special(),small(),2.0,)),
    lambda: ('arith', (A(5),A(4),1.0,)),
    lambda: ('arith', (A(5)[::2],A(3),1.0,)),
    lambda: ('arith_int', (I(50),I(50,2),3,)),
    lambda: ('arith_int', (np.array([2**63-1,-2**63,5]),np.array([2,-1,0]),7,)),
    lambda: ('true_div', (I(20),I(20,2),)),
    lambda: ('true_div', (np.array([1,0,-1]),np.array([0,0,0]),)),
    lambda: ('powers', (I(9,1,20),np.abs(I(9,2,12)),)),
    lambda: ('powers', (np.array([2,3]),np.array([1,-1]),)),
    lambda: ('real_powers', (np.abs(N(30)),N(30,2),)),
    lambda: ('real_powers', (special(),small(),)),
    lambda: ('reduce_all', (A(1000),)),
    lambda: ('reduce_all', (A(7),)),
    lambda: ('reduce_all', (A(129),)),
    lambda: ('reduce_all', (A(20000),)),
    lambda: ('reduce_all', (A(20000)[::3],)),
    lambda: ('reduce_all', (special(),)),
    lambda: ('reduce_all', (np.array([]),)),
    lambda: ('reduce_int', (I(1000),)),
    lambda: ('reduce_int', (np.array([2**62,2**62,2**62,1]),)),
    lambda: ('reduce2', (A((30,40)),)),
    lambda: ('reduce2', (A((30,40)).T,)),
    lambda: ('reduce2', (A((300,40)),)),
    lambda: ('reduce2', (A((300,40)).T,)),
    lambda: ('reduce2', (A((30,40))[:, ::2],)),
    lambda: ('reduce2', (np.asfortranarray(A((30,40)))[::2, 1:],)),
    lambda: ('reduce2', (np.asfortranarray(A((30,40)))[::-1],)),
    lambda: ('axis_sums', (A((30,40)),)),
    lambda: ('axis_sums', (A((30,40)).T,)),
    lambda: ('axis_rows', (A((30,40)),)),
    lambda: ('normalize', (N((20,4)),)),
    lambda: ('normalize', (N((4,20)).T,)),
    lambda: ('slices', (A(20),)),
    lambda: ('slices', (A(1),)),
    lambda: ('slices', (np.array([]),)),
    lambda: ('smooth', (A(20),)),
    lambda: ('smooth', (A(2),)),
    lambda: ('smooth', (A(1),)),
    lambda: ('smooth', (np.array([]),)),
    lambda: ('step_slice', (I(10),2,8,2,)),
    lambda: ('step_slice', (I(10),8,2,-2,)),
    lambda: ('step_slice', (I(10),-3,100,1,)),
    lambda: ('step_slice', (I(10),100,-100,-3,)),
    lambda: ('step_slice', (I(10),5,5,1,)),
    lambda: ('step_slice', (I(10),1,5,0,)),
    lambda: ('step_slice', (I(10),9,-11,-1,)),
    lambda: ('reverse', (I(10),)),
    lambda: ('reverse', (I(0),)),
    lambda: ('rows_cols', (A((5,6)),2,-1,)),
    lambda: ('rows_cols', (A((5,6)),5,0,)),
    lambda: ('rows_cols', (A((5,6)),0,6,)),
    lambda: ('masks', (A(50),0.5,)),
    lambda: ('masks', (A(50),1e30,)),
    lambda: ('clip_mask', (N(30),-0.5,0.5,)),
    lambda: ('in_place', (A(8),A(8,2),)),
    lambda: ('in_place', (A(8),A(7,2),)),
    lambda: ('in_place', (A(3),A(1,2),)),
    lambda: ('in_place_int', (I(8),)),
    lambda: ('set_rows', (A((3,4)),A(4),)),
    lambda: ('set_rows', (A((3,4)),A(3),)),
    lambda: ('set_rows', (A((3,4)).T,A(3),)),
    lambda: ('shift', (A(9),)),
    lambda: ('shift', (A(9)[::-1],)),
    lambda: ('compare', (A(5),A(5),)),
    lambda: ('compare', (special(),special(),)),
    lambda: ('compare', (A(5),A(5,2),)),
    lambda: ('where', (special(),small(),)),
    lambda: ('funcs', (N(100),)),
    lambda: ('funcs', (special(),)),
    lambda: ('scalar_funcs', (2.0,)),
    lambda: ('scalar_funcs', (-1.0,)),
    lambda: ('dots', (A(100),A(100,2),)),
    lambda: ('dots', (A(37),A(37,2),)),
    lambda: ('dots', (A(3),A(4),)),
    lambda: ('matmul', (N((4,3)),N((3,3)),N(3),)),
    lambda: ('transpose', (N((4,3)),)),
    lambda: ('transpose', (N((4,3)).T,)),
    lambda: ('solve', (N((4,4)),N(4),)),
    lambda: ('solve', (np.zeros((2,2)),N(2),)),
    lambda: ('build', (5,)),
    lambda: ('build', (1,)),
    lambda: ('build', (0,)),
    lambda: ('build', (-1,)),
    lambda: ('table', ()),
    lambda: ('pipeline', (N(31),)),
    lambda: ('tolists', (I(5),N((2,3)),)),
    lambda: ('types', (I(9),)),
    lambda: ('mixed', (N(5).astype(np.float32),I(5).astype(np.int32),I(5),)),
    lambda: ('count', (I(100,1,5),5,)),
    lambda: ('reshape', (3,4,)),
    lambda: ('reshape', (0,4,)),
    lambda: ('join', (N(3),N(3,2),)),
    lambda: ('broadcast', (N((3,4)),N(4),)),
    lambda: ('broadcast', (N((3,4)),N(3),)),
    lambda: ('broadcast', (N((4,3)).T,N(4),)),
    lambda: ('outer', (N(4),)),
]
