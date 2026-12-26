"""Operators, parts, reductions and functions of NumPy arrays."""

import numpy as np

from pyrs.types import Array1, Array2


def arith(a: Array1[float], b: Array1[float], k: float) -> Array1[float]:
    return (a + b) * k - a / b + 2 * b - (-a) ** 2 + a // b + a % b + 1

def arith_int(a: Array1[int], b: Array1[int], k: int) -> Array1[int]:
    return (a + b) * k - a // b + a % b + (a & 7) - (b | 1) + (a ^ b) + ~a + b ** 2

def true_div(a: Array1[int], b: Array1[int]) -> Array1[float]:
    return a / b + a / 2

def powers(a: Array1[int], b: Array1[int]) -> Array1[int]:
    return a ** b

def real_powers(a: Array1[float], b: Array1[float]) -> Array1[float]:
    return a ** b + a ** 3 + a ** 0.5 + 2.0 ** a

def reduce_all(a: Array1[float]) -> tuple[float, float, float, float, float, float, int, int]:
    return a.sum(), a.mean(), a.min(), a.max(), a.std(), np.var(a), int(a.argmin()), int(np.argmax(a))

def reduce_int(a: Array1[int]) -> tuple[int, float, int, int, float, float, int, int, int]:
    return a.sum(), a.mean(), a.min(), a.max(), a.std(), a.var(), a.argmin(), a.argmax(), a.prod()

def reduce2(m: Array2[float]) -> tuple[float, float, float, float, float, int]:
    return m.sum(), m.mean(), m.min(), m.max(), m.std(), m.argmax()

def axis_sums(m: Array2[float]) -> Array1[float]:
    return m.sum(axis=0) * m.shape[1] + m.mean(axis=0) - m.max(axis=0)

def axis_rows(m: Array2[float]) -> Array1[float]:
    return m.sum(axis=1) + np.std(m, axis=1) + m.min(axis=-1)

def normalize(m: Array2[float]) -> Array2[float]:
    return (m - m.mean(axis=0)) / m.std(axis=0)

def slices(a: Array1[float]) -> Array1[float]:
    return a[1:] - a[:-1]

def smooth(a: Array1[float]) -> Array1[float]:
    out = np.zeros(len(a))
    out[1:-1] = (a[:-2] + a[1:-1] + a[2:]) / 3.0
    out[0] = a[0]
    out[-1] = a[-1]
    return out

def step_slice(a: Array1[int], i: int, j: int, k: int) -> Array1[int]:
    return a[i:j:k].copy()

def reverse(a: Array1[int]) -> Array1[int]:
    return a[::-1].copy()

def rows_cols(m: Array2[float], i: int, j: int) -> tuple[float, float, float]:
    row = m[i]
    col = m[:, j]
    return float(row.sum()), float(col.sum()), float((row * 2).max())

def masks(a: Array1[float], t: float) -> tuple[float, int]:
    big = a[a > t]
    return float(big.sum()), int((a > t).sum())

def clip_mask(a: Array1[float], lo: float, hi: float) -> None:
    a[a < lo] = lo
    a[(a > hi) | (a == 0)] = hi

def in_place(a: Array1[float], b: Array1[float]) -> None:
    a += b
    a *= 2
    a[1:3] -= b[0:2]
    a[::2] = 0
    a /= 3

def in_place_int(a: Array1[int]) -> None:
    a += 1
    a[2:] *= 3
    a //= 2
    a **= 2

def set_rows(m: Array2[float], v: Array1[float]) -> None:
    m[0] = v
    m[:, 0] = 1.5
    m[-1, 1:] = m[0, 1:] * 2
    m[1:, 1:] += 1

def shift(a: Array1[float]) -> None:
    a[1:] = a[:-1]

def compare(a: Array1[float], b: Array1[float]) -> tuple[bool, bool, bool]:
    return bool((a == b).all()), bool(np.any(a > b)), bool((a != b).any())

def where(a: Array1[float], b: Array1[float]) -> Array1[float]:
    return np.where(a > 0, a, 0.0) + np.where(b > a, b, a) + np.where(a > b, 1, 2)

def funcs(a: Array1[float]) -> Array1[float]:
    return np.sqrt(np.abs(a)) + np.exp(a / 10) + np.sin(a) * np.cos(a) + np.log(np.abs(a) + 1) + np.floor(a) - np.ceil(a) + np.sign(a) + np.square(a) + np.maximum(a, 0.0) + np.minimum(a, 1)

def scalar_funcs(x: float) -> float:
    return np.sqrt(x) + np.exp(x) + np.pi

def dots(a: Array1[float], b: Array1[float]) -> tuple[float, float, float]:
    return float(a @ b), float(np.dot(a, b)), float(np.linalg.norm(a))

def matmul(m: Array2[float], n: Array2[float], v: Array1[float]) -> Array2[float]:
    w = m @ v
    return m @ n + w.sum()

def transpose(m: Array2[float]) -> Array2[float]:
    return m.T @ m + m.T.sum()

def solve(m: Array2[float], v: Array1[float]) -> Array1[float]:
    return np.linalg.solve(m, v)

def build(n: int) -> Array1[float]:
    x = np.arange(n) * 0.5
    y = np.linspace(0.0, 1.0, n)
    z = np.full(n, 3.0)
    return x + y * z + np.ones_like(x) + np.zeros(n)

def table() -> Array2[float]:
    return np.array([[1.0, 2.0], [3.0, 4.0]]) + np.eye(2)

def pipeline(a: Array1[float]) -> tuple[float, float, float]:
    s = np.sort(a)
    c = np.cumsum(s)
    d = np.diff(c)
    return float(np.median(a)), float(np.percentile(a, 90)), float(d.sum())

def tolists(a: Array1[int], m: Array2[float]) -> tuple[list[int], list[list[float]], list[int], int, int]:
    return a.tolist(), m.tolist(), sorted(a), max(a), sum(a)

def types(a: Array1[int]) -> Array1[np.float32]:
    return a.astype(np.float32) * 0.1 + 1

def mixed(a: Array1[np.float32], b: Array1[np.int32], c: Array1[int]) -> Array1[float]:
    return a + b + c * 1.0 + (a + a) * 2.0

def count(a: Array1[int], n: int) -> int:
    total = 0
    for i in range(n):
        total += int((a == i).sum())
    return total

def reshape(n: int, m: int) -> Array2[int]:
    return np.arange(n * m).reshape(n, m) + np.arange(m)

def join(a: Array1[float], b: Array1[float]) -> Array1[float]:
    return np.concatenate((a, b)) + np.hstack([b, a])

def broadcast(m: Array2[float], v: Array1[float]) -> Array2[float]:
    return m * v + v - m[0]

def outer(a: Array1[float]) -> Array2[float]:
    return np.outer(a, a) - a
