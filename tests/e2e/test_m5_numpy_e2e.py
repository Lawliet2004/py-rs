"""Differential end-to-end tests for Milestone 5: zero-copy NumPy arrays."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyrs import build_file
from pyrs.builder.loader import load_extension

M5_MODULE_SRC = """
import numpy as np
from numpy.typing import NDArray
from pyrs.types import Array1, Array2


def scale_inplace(xs: NDArray[np.float64], k: float) -> None:
    for i in range(len(xs)):
        xs[i] = xs[i] * k


def dot1d(a: Array1[float], b: Array1[float]) -> float:
    total: float = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def sum_iter(a: Array1[np.float32]) -> float:
    acc: float = 0.0
    for v in a:
        acc += v
    return acc


def mat_trace_and_set(m: Array2[float]) -> float:
    rows, cols = m.shape
    n = min(rows, cols)
    tr: float = 0.0
    for i in range(n):
        tr += m[i, i]
        m[i, i] += 1.0
    return tr


def make_grid(rows: int, cols: int) -> Array2[float]:
    out = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            out[r, c] = float(r * cols + c)
    return out


def make_from_list(n: int) -> Array1[np.int64]:
    vals = [i * i for i in range(n)]
    return np.array(vals)
"""


def test_m5_numpy_zero_copy_differential(tmp_path):
    mod_file = tmp_path / "m5_np_mod.py"
    mod_file.write_text(M5_MODULE_SRC, encoding="utf-8")
    artifact = build_file(mod_file, output_dir=tmp_path)
    rs_mod = load_extension(artifact.module_name, artifact.so_path)

    # 1. Zero-copy in-place mutation directly visible to caller!
    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    rs_mod.scale_inplace(arr, 2.5)
    assert np.allclose(arr, [2.5, 5.0, 7.5, 10.0])

    # 2. Wrong dtype raises TypeError (no silent cast)
    wrong = np.array([1, 2, 3], dtype=np.int64)
    with pytest.raises(TypeError):
        rs_mod.scale_inplace(wrong, 2.0)

    # 3. 1D dot & f32 iteration
    a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    b = np.array([4.0, 5.0, 6.0], dtype=np.float64)
    assert math.isclose(rs_mod.dot1d(a, b), 32.0, rel_tol=1e-12)

    f32 = np.array([1.5, 2.5, 3.0], dtype=np.float32)
    assert math.isclose(rs_mod.sum_iter(f32), 7.0, rel_tol=1e-6)

    # 4. 2D in-place mutation & trace
    m = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    tr = rs_mod.mat_trace_and_set(m)
    assert math.isclose(tr, 5.0, rel_tol=1e-12)
    assert np.allclose(m, [[2.0, 2.0], [3.0, 5.0]])

    # 5. Returning newly allocated 2D and 1D arrays
    g = rs_mod.make_grid(2, 3)
    assert g.shape == (2, 3) and g.dtype == np.float64
    assert np.allclose(g, [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])

    sq = rs_mod.make_from_list(5)
    assert sq.dtype == np.int64
    assert np.array_equal(sq, [0, 1, 4, 9, 16])
