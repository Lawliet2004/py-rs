"""Small programs that work with NumPy arrays."""

import math

import numpy as np

from pyrs.types import Array1, Array2


def _norm(v: Array1[float]) -> float:
    return math.sqrt(float((v * v).sum()))

def _scale(v: Array1[float], k: float) -> None:
    v *= k

def helper_read(m: Array2[float], i: int) -> float:
    return _norm(m[i]) + _norm(m[:, 0]) + _norm(m[i, 1:])

def helper_write(a: Array1[float], k: float) -> float:
    _scale(a, k)
    return a.sum()

def rebind(a: Array1[float]) -> Array1[float]:
    a = a + 1.0
    a[0] = 5.0
    return a

def local_views(n: int) -> int:
    grid = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        grid[i] = np.arange(n) * i
        grid[i, i] = -1
    total = 0
    for i in range(n):
        row = grid[i]
        total += int(row.sum()) + int(row[-1])
    return total + int(grid.T[0].sum()) + int(grid[1:, 1:].sum())

def life(board: Array2[int]) -> Array2[int]:
    n, m = board.shape
    out = np.zeros((n, m), dtype=np.int64)
    for i in range(n):
        for j in range(m):
            lo, hi = max(i - 1, 0), min(i + 2, n)
            near = int(board[lo:hi, max(j - 1, 0):min(j + 2, m)].sum()) - int(board[i, j])
            out[i, j] = int(near == 3 or (near == 2 and board[i, j] == 1))
    return out

def kmeans_step(pts: Array2[float], centers: Array2[float]) -> tuple[Array1[int], float]:
    n = pts.shape[0]
    k = centers.shape[0]
    labels = np.zeros(n, dtype=np.int64)
    inertia = 0.0
    for i in range(n):
        d = ((centers - pts[i]) ** 2).sum(axis=1)
        labels[i] = d.argmin()
        inertia += float(d.min())
    return labels, inertia

def jacobi(u: Array2[float], steps: int) -> Array2[float]:
    v = u.copy()
    for _ in range(steps):
        w = v.copy()
        w[1:-1, 1:-1] = 0.25 * (v[:-2, 1:-1] + v[2:, 1:-1] + v[1:-1, :-2] + v[1:-1, 2:])
        v = w
    return v

def sieve(n: int) -> list[int]:
    is_prime = np.ones(n + 1, dtype=bool)
    is_prime[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if is_prime[i]:
            is_prime[i * i::i] = False
    return [int(i) for i in np.flatnonzero(is_prime)]

def softmax(x: Array1[float]) -> Array1[float]:
    e = np.exp(x - np.max(x))
    return e / e.sum()

def moving(a: Array1[float], w: int) -> list[float]:
    return [float(a[i:i + w].mean()) for i in range(len(a) - w + 1)]

def histogram(a: Array1[int], k: int) -> Array1[int]:
    out = np.zeros(k, dtype=np.int64)
    for v in a:
        out[v % k] += 1
    return out

def gens(a: Array1[float]) -> tuple[float, float, float, float, bool]:
    return sum(x * x for x in a), sum(a), sum(a[i] / 3 for i in range(len(a))), sum([float(x) for x in a]), any(x > 1 for x in a)

def comp(a: Array1[float]) -> Array1[float]:
    return np.array([x * 2 + 0.5 for x in a])

def sorts(a: Array1[float]) -> None:
    a.sort()

def fills(a: Array1[float], v: float) -> None:
    a.fill(v)
    a[1:] = 2

def tests(a: Array1[float], b: Array1[float]) -> tuple[bool, bool, bool, int]:
    return np.array_equal(a, b), np.allclose(a, b), bool(np.isnan(a).any()), int(np.count_nonzero(a))

def errors(a: Array1[float], i: int) -> str:
    try:
        return str(float(a[i]))
    except IndexError as e:
        return f"index: {e}"

def linalg(m: Array2[float]) -> tuple[float, Array2[float]]:
    try:
        return float(np.linalg.det(m)), np.linalg.inv(m)
    except ValueError:
        return 0.0, np.zeros((1, 1))

def bools(a: Array1[float], lo: float, hi: float) -> int:
    inside = (a >= lo) & (a < hi)
    outside = ~inside
    return int(inside.sum()) * 100 + int(outside.sum())

def where_scalar(a: Array1[int]) -> Array1[int]:
    return np.where(a % 2 == 0, a // 2, 3 * a + 1)

def ints32(a: Array1[np.int32]) -> Array1[np.int32]:
    b = a * 2 + 1
    b[b > 10] = -1
    return b

def f32(a: Array1[np.float32]) -> Array1[np.float32]:
    return np.sqrt(a) * 2 + a ** 2 - a / 3

def minmax2(m: Array2[float]) -> Array2[float]:
    return (m - m.min()) / (m.max() - m.min())

def corr(x: Array1[float], y: Array1[float]) -> float:
    dx = x - x.mean()
    dy = y - y.mean()
    return float((dx * dy).sum() / np.sqrt((dx ** 2).sum() * (dy ** 2).sum()))

def poly(x: Array1[float], cs: list[float]) -> Array1[float]:
    out = np.zeros_like(x)
    for c in cs:
        out = out * x + c
    return out

def take(a: Array1[float], idx: Array1[int]) -> Array1[float]:
    return a[idx] + a[np.argsort(a)][: len(idx)]

def stack(a: Array1[float], b: Array1[float]) -> Array2[float]:
    return np.vstack((a, b)) @ np.column_stack((a, b))

def var_big(m: Array2[float]) -> tuple[float, float]:
    return float(m[1:, 1:].copy().sum()), float(m.var())

def neg_step(m: Array2[int]) -> Array2[int]:
    return m[::-1, ::2] + m[:, 1::2][:, :1]


class Model:
    def __init__(self, n: int) -> None:
        self.w: Array1[float] = np.zeros(n)
        self.b = 0.0
    def predict(self, x: Array1[float]) -> float:
        return float((self.w * x).sum()) + self.b
    def step(self, x: Array1[float], y: float, lr: float) -> None:
        err = self.predict(x) - y
        self.w -= lr * err * x
        self.b -= lr * err
def train(xs: Array2[float], ys: Array1[float]) -> float:
    m = Model(xs.shape[1])
    for _ in range(3):
        for i in range(len(ys)):
            m.step(xs[i], ys[i], 0.1)
    return m.b + float(m.w.sum())


def total(xs: list[Array1[float]]) -> float:
    return sum(float(x.sum()) for x in xs)


def v16(m: Array2[float]) -> float:
    r = m[0]
    s = float(r.sum())
    m[0, 0] = 50.0
    r = m[1]
    return s + float(r[0])

def v18(a: Array1[float]) -> float:
    a[1:] += a[:-1]
    return float(a.sum())

def v19(a: Array1[float]) -> float:
    a[:-1] = a[1:] * 2 + a[:-1]
    return float(a.sum())

def v20(m: Array2[float]) -> float:
    m[0], m[1] = m[1].copy(), m[0].copy()
    return float(m[0, 0])

def v21(m: Array2[float]) -> float:
    m[:, 0] = m[0, 0]
    return float(m[1, 0])

def v22(a: Array1[float]) -> float:
    a -= a[0]
    return float(a[1])

def v23(m: Array2[float]) -> float:
    m /= m[0, 0]
    m -= m[0]
    return float(m[1, 1])

def v24(a: Array1[float]) -> float:
    b = a.copy()
    b[0] = 100.0
    return float(a[0])

def v27(a: Array1[float]) -> float:
    c = a + 0
    def bump() -> None:
        c[0] += 1
    bump()
    return float(c[0])

def v31(a: Array1[float]) -> float:
    b = a[1:]
    c = b + 1
    a[1] = 0.0
    return float(c @ c)

def v35(a: Array1[float]) -> Array1[float]:
    a[0] = 3.0
    return a

def v37(a: Array1[float]) -> list[Array1[float]]:
    return [a]
