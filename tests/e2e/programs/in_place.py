import heapq


def bubble_sort(xs: list[int]) -> list[int]:
    n = len(xs)
    for i in range(n):
        for j in range(n - 1 - i):
            if xs[j] > xs[j + 1]:
                xs[j], xs[j + 1] = xs[j + 1], xs[j]
    return xs


def quick_sort(xs: list[float], lo: int, hi: int) -> None:
    if lo >= hi:
        return
    p = xs[hi]
    i = lo
    for j in range(lo, hi):
        if xs[j] < p:
            xs[i], xs[j] = xs[j], xs[i]
            i += 1
    xs[i], xs[hi] = xs[hi], xs[i]
    quick_sort(xs, lo, i - 1)
    quick_sort(xs, i + 1, hi)


def push(heap: list[tuple[int, str]], n: int, s: str) -> int:
    heapq.heappush(heap, (n, s))
    return len(heap)


def rotate(m: list[list[int]]) -> None:
    n = len(m)
    for i in range(n):
        for j in range(i + 1, n):
            m[i][j], m[j][i] = m[j][i], m[i][j]
    for i in range(n):
        m[i].reverse()


def flood(grid: list[list[int]], r: int, c: int) -> int:
    if r < 0 or c < 0 or r >= len(grid) or c >= len(grid[0]) or grid[r][c] != 1:
        return 0
    grid[r][c] = 2
    return 1 + flood(grid, r + 1, c) + flood(grid, r - 1, c) + flood(grid, r, c + 1) + flood(grid, r, c - 1)


def count(d: dict[str, int], words: list[str]) -> None:
    for w in words:
        d[w] = d.get(w, 0) + 1


def fill(s: set[int], n: int) -> set[int]:
    for i in range(n):
        s.add(i)
    s.discard(1)
    return s


def partial(xs: list[int], k: int) -> int:
    xs.append(k)
    xs[0] = 99
    return xs[k]


def limit(xs: list[int], k: int) -> int:
    xs.append(k)
    return k * k * k


def total_after(xs: list[int]) -> tuple[list[int], int]:
    ys = bubble_sort(xs)
    return list(ys), len(xs)


def merge(xs: list[int], ys: list[int]) -> list[int]:
    xs.extend(ys)
    return xs


def early(xs: list[int]) -> list[int]:
    if len(xs) < 2:
        return xs
    xs.sort()
    return xs
