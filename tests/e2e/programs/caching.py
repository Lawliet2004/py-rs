import functools
from functools import cache, lru_cache


@functools.lru_cache(maxsize=None)
def fib(n: int) -> int:
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


@lru_cache
def ways(s: str, i: int) -> int:
    print("ways", s, i)
    if i == len(s):
        return 1
    n = ways(s, i + 1)
    if i + 2 <= len(s) and 10 <= int(s[i : i + 2]) <= 26:
        n += ways(s, i + 2)
    return n


@lru_cache(maxsize=2)
def noisy(x: float, y: bool = False) -> tuple[float, str]:
    print("run", x, y)
    if x > 100:
        raise ValueError(f"too big: {x}")
    return x * 2, "y" if y else "n"


@cache
def _table() -> tuple[int, int] | None:
    print("table")
    return None


@lru_cache(0)
def never(n: int) -> int:
    print("never")
    return n


def calls(xs: list[float]) -> list[tuple[float, str]]:
    if _table() is None and _table() is None:
        print("no table")
    never(1)
    never(1)
    return [noisy(x) for x in xs]


def grid_paths(grid: list[list[int]]) -> int:
    rows, cols = len(grid), len(grid[0])

    @cache
    def paths(r: int, c: int = 0) -> int:
        if r == rows or c == cols or grid[r][c]:
            return 0
        if (r, c) == (rows - 1, cols - 1):
            return 1
        return paths(r + 1, c) + paths(r, c + 1)

    return paths(0)


def change(coins: list[int], total: int) -> int:
    seen: list[int] = []

    @functools.cache
    def best(left: int) -> int:
        seen.append(left)
        if left == 0:
            return 0
        found = [best(left - c) for c in coins if c <= left]
        return 1 + min(found) if found else 10**6

    return best(total) * 1000 + len(seen)


def words(text: str) -> list[int]:
    @lru_cache(maxsize=None)
    def size(w: str) -> int:
        return len(w) if w else 0

    @lru_cache(maxsize=16)
    def zero() -> int:
        return 0

    return [size(w) for w in text.split(" ")] + [zero()]
