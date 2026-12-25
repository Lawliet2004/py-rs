"""Zero-copy 2D NumPy Mandelbrot & 3x3 box-blur convolution benchmark."""

from __future__ import annotations

import numpy as np

from pyrs.types import Array2


def mandelbrot(out: Array2[np.int32], max_iter: int) -> None:
    rows, cols = out.shape
    for r in range(rows):
        ci = -1.2 + 2.4 * float(r) / float(rows)
        for c in range(cols):
            cr = -2.0 + 2.8 * float(c) / float(cols)
            zr: float = 0.0
            zi: float = 0.0
            it: int = 0
            while it < max_iter and zr * zr + zi * zi <= 4.0:
                nzr = zr * zr - zi * zi + cr
                zi = 2.0 * zr * zi + ci
                zr = nzr
                it += 1
            out[r, c] = it


def conv3x3(src: Array2[float], dst: Array2[float]) -> None:
    rows, cols = src.shape
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            s = (
                src[r - 1, c - 1]
                + src[r - 1, c]
                + src[r - 1, c + 1]
                + src[r, c - 1]
                + src[r, c]
                + src[r, c + 1]
                + src[r + 1, c - 1]
                + src[r + 1, c]
                + src[r + 1, c + 1]
            )
            dst[r, c] = s / 9.0
