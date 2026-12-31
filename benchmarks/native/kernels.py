"""The same kernels as in kernels.rs and kernels.cpp. Each takes one size and returns one number."""


def collatz(n: int) -> int:
    best: int = 0
    for start in range(1, n):
        x: int = start
        steps: int = 0
        while x != 1:
            x = x // 2 if x % 2 == 0 else 3 * x + 1
            steps += 1
        if steps > best:
            best = steps
    return best


def fib(n: int) -> int:
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


def sieve(n: int) -> int:
    flags: list[bool] = [True] * n
    count: int = 0
    for i in range(2, n):
        if flags[i]:
            count += 1
            for j in range(i * i, n, i):
                flags[j] = False
    return count


def mandelbrot(n: int) -> int:
    total: int = 0
    for py in range(n):
        for px in range(n):
            cx: float = 3.0 * px / n - 2.0
            cy: float = 2.0 * py / n - 1.0
            x: float = 0.0
            y: float = 0.0
            k: int = 0
            while k < 100 and x * x + y * y <= 4.0:
                t: float = x * x - y * y + cx
                y = 2.0 * x * y + cy
                x = t
                k += 1
            total += k
    return total


def matmul(n: int) -> float:
    a: list[list[float]] = [[float(i + j) for j in range(n)] for i in range(n)]
    b: list[list[float]] = [[float(i - j) for j in range(n)] for i in range(n)]
    c: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            v: float = a[i][k]
            for j in range(n):
                c[i][j] += v * b[k][j]
    return c[n // 2][n // 3]


def int_dict(n: int) -> int:
    d: dict[int, int] = {}
    x: int = 1
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        k: int = x % 50000
        d[k] = d.get(k, 0) + 1
    best: int = 0
    for v in d.values():
        if v > best:
            best = v
    return best


def word_dict(n: int) -> int:
    words: list[str] = ["word" + str(i % 5000) for i in range(n)]
    d: dict[str, int] = {}
    for w in words:
        d[w] = d.get(w, 0) + 1
    return len(d) + d["word7"]


def text_scan(n: int) -> int:
    s: str = "banana split 42 " * n
    count: int = 0
    for i in range(len(s)):
        if s[i] == "a" or s[i].isdigit():
            count += 1
    return count


def join_upper(n: int) -> int:
    out: list[str] = []
    for i in range(n):
        out.append(("item" + str(i)).upper())
    return len(" ".join(out))


def sort_ints(n: int) -> int:
    xs: list[int] = []
    x: int = 1
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        xs.append(x)
    xs.sort()
    return xs[n // 2]


def prefix_sum(n: int) -> int:
    xs: list[int] = [i % 1000 for i in range(n)]
    for i in range(1, n):
        xs[i] = xs[i] + xs[i - 1]
    return xs[n - 1]
