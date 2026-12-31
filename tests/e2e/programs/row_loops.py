"""Loops over positions of lists, whose bounds are checked once before the loop."""


def add_rows(a: list[list[float]], b: list[list[float]], n: int) -> list[list[float]]:
    out: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            out[i][j] = a[i][j] + b[i][j]
    return out


def product(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    n: int = len(a)
    m: int = len(b[0])
    out: list[list[int]] = [[0] * m for _ in range(n)]
    for i in range(n):
        for k in range(len(b)):
            for j in range(m):
                out[i][j] += a[i][k] * b[k][j]
    return out


def window(xs: list[int], lo: int, hi: int) -> list[int]:
    ys: list[int] = [0] * len(xs)
    for i in range(lo, hi):
        ys[i] = xs[i - 1] + xs[i] * 10 + xs[i + 1] * 100
    return ys


def running(xs: list[int], lo: int, hi: int) -> list[int]:
    ys: list[int] = xs.copy()
    for i in range(lo, hi):
        ys[i] = ys[i] + ys[i - 1] - ys[i + 1]
    return ys


def every(n: int, lo: int, hi: int, step: int) -> list[int]:
    ys: list[int] = [0] * n
    for i in range(lo, hi, step):
        ys[i] += i
    return ys


def until_error(xs: list[int], hi: int) -> tuple[list[int], str]:
    ys: list[int] = xs.copy()
    seen: str = "fine"
    try:
        for i in range(hi):
            ys[i] = ys[i] * 4611686018427387904
    except IndexError as e:
        seen = str(e)
    except OverflowError:
        seen = "overflow"
    return ys, seen


def divided(xs: list[int], ys: list[int]) -> tuple[list[int], str]:
    out: list[int] = [-1] * len(xs)
    try:
        for i in range(len(xs)):
            out[i] = xs[i] // ys[i]
    except ZeroDivisionError as e:
        return out, str(e)
    except IndexError as e:
        return out, str(e)
    return out, ""


def first_over(xs: list[int], limit: int) -> int:
    for i in range(len(xs)):
        if xs[i] > limit:
            return i
    return -1


def stops(xs: list[int], limit: int) -> tuple[int, int]:
    total: int = 0
    i: int = -1
    for i in range(len(xs)):
        if xs[i] == 3:
            continue
        if xs[i] > limit:
            break
        total += xs[i]
    return total, i


def stops_far(n: int, at: int) -> tuple[int, int]:
    xs: list[int] = [1] * n
    total: int = 0
    for i in range(n):
        if i == at:
            break
        total += xs[i]
    return total, n


def diagonal(a: list[list[int]]) -> int:
    total: int = 0
    for i in range(len(a)):
        total += a[i][i]
    return total


def same_list(xs: list[int], n: int) -> list[int]:
    ys: list[int] = xs.copy()
    for i in range(n):
        ys[i] = ys[0] + ys[i] + len(ys)
    return ys


def growing(n: int) -> list[int]:
    ys: list[int] = [1]
    for i in range(n):
        ys.append(ys[i] * 2)
    return ys


def moved_row(a: list[list[int]], n: int) -> int:
    total: int = 0
    k: int = 0
    for i in range(n):
        total += a[k][i]
        k = 1 - k
    return total


def last_row(a: list[list[int]], k: int, n: int) -> int:
    total: int = 0
    for i in range(n):
        total += a[k][i] * a[-1][i]
    return total


def swaps_rows(a: list[list[int]], n: int) -> list[list[int]]:
    b: list[list[int]] = [row.copy() for row in a]
    for j in range(n):
        t: int = b[0][j]
        b[0][j] = b[1][j]
        b[1][j] = t
    return b


def flags(n: int) -> list[int]:
    marks: list[bool] = [True] * n
    out: list[int] = []
    for i in range(2, n):
        if marks[i]:
            out.append(i)
            for j in range(i * i, n, i):
                marks[j] = False
    return out
