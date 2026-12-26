import heapq
import string
import sys
from bisect import bisect_left, insort
from collections.abc import Sequence


def fib_memo(n: int) -> int:
    seen: dict[int, int] = {}

    def go(k: int) -> int:
        if k < 2:
            return k
        if k in seen:
            return seen[k]
        r = go(k - 1) + go(k - 2)
        seen[k] = r
        return r

    return go(n)


def subsets(nums: list[int]) -> list[list[int]]:
    result = []
    current: list[int] = []

    def backtrack(i: int) -> None:
        if i == len(nums):
            result.append(current.copy())
            return
        backtrack(i + 1)
        current.append(nums[i])
        backtrack(i + 1)
        current.pop()

    backtrack(0)
    return result


def counter(n: int) -> int:
    count = 0

    def bump(by: int = 1) -> None:
        nonlocal count
        count += by

    for i in range(n):
        bump()
        if i % 2 == 0:
            bump(by=10)
    return count


def mutual(n: int) -> bool:
    def even(k: int) -> bool:
        return True if k == 0 else odd(k - 1)

    def odd(k: int) -> bool:
        return False if k == 0 else even(k - 1)

    return even(n)


def dijkstra(edges: list[tuple[int, int, int]], n: int, start: int) -> list[int]:
    graph: dict[int, list[tuple[int, int]]] = {}
    for a, b, w in edges:
        graph.setdefault(a, []).append((b, w))
    dist = [-1] * n
    heap = [(0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if dist[u] >= 0:
            continue
        dist[u] = d
        for v, w in graph.get(u, []):
            if dist[v] < 0:
                heapq.heappush(heap, (d + w, v))
    return dist


def heapsort(xs: list[float]) -> list[float]:
    h = xs.copy()
    heapq.heapify(h)
    return [heapq.heappop(h) for _ in range(len(h))]


def sorted_insert(xs: list[int]) -> list[int]:
    out: list[int] = []
    for x in xs:
        insort(out, x)
    out.append(bisect_left(out, 3))
    return out


def caesar(s: str, k: int) -> str:
    abc = string.ascii_lowercase
    out = ""
    for ch in s:
        if ch in string.ascii_lowercase:
            out += abc[(abc.index(ch) + k) % 26]
        else:
            out += ch
    return out


def big() -> int:
    return sys.maxsize


def show(xs: list[int], name: str) -> None:
    print("hello", name, len(xs), 1.5, True, None)
    print(*xs, sep=", ", end="!\n")
    print()
    print(xs, {"a": 1}, sep="|")
    for i, x in enumerate(map(str, xs)):
        print(f"{i}:{x}", end=" ", flush=True)
    print()


def maps(s: str) -> tuple[int, int, str]:
    a, b = map(int, s.split())
    t = sum(map(lambda q: q * q, [a, b])) + len(list(filter(lambda q: q > 1, [a, b])))
    u = 0
    for x in (y * 2 for y in [a, b] if y > 1):
        u += x
    return t, u, "-".join(map(str, [a, b]))


def first[T](xs: list[T], default: T) -> T:
    return xs[0] if xs else default


def use_first(xs: list[int]) -> tuple[int, str]:
    return first(xs, 7), first(["q"], "z")


def total(xs: Sequence[float]) -> float:
    return sum(xs)
