import collections
import itertools
from collections import Counter, defaultdict, deque
from itertools import accumulate, chain, combinations, permutations, product


def bfs(grid: list[list[int]], r: int, c: int) -> int:
    seen = {(r, c)}
    todo = deque([(r, c, 0)])
    while todo:
        y, x, d = todo.popleft()
        if grid[y][x] == 9:
            return d
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            p = (y + dy, x + dx)
            if 0 <= p[0] < len(grid) and 0 <= p[1] < len(grid[0]) and p not in seen:
                if grid[p[0]][p[1]] != 1:
                    seen.add(p)
                    todo.append((*p, d + 1))
    return -1


def window(xs: list[int], k: int) -> list[int]:
    q: deque[int] = deque()
    out = []
    for i, x in enumerate(xs):
        while q and xs[q[-1]] <= x:
            q.pop()
        q.append(i)
        if q[0] <= i - k:
            q.popleft()
        if i >= k - 1:
            out.append(xs[q[0]])
    return out


def deque_ops(xs: list[int], n: int) -> tuple[str, int, int, list[int], bool, int]:
    q = collections.deque(xs)
    q.appendleft(n)
    q.extendleft([7, 8])
    q.extend(xs)
    q.rotate(n)
    q[0] = 5
    r = q.copy()
    r.reverse()
    return str(q), len(q), q.count(7), sorted(r), n in q, sum(x for x in r) + max(q) + q[-1]


def deque_error(xs: list[int], i: int) -> int:
    q = deque(xs)
    if i > 5:
        q.clear()
        return q.pop()
    return q[i]


def group(words: list[str]) -> dict[str, list[str]]:
    by: defaultdict[str, list[str]] = defaultdict(list)
    for w in words:
        by[w[0]].append(w)
        by["all"].append(w)
    return dict(by)


def count_pairs(xs: list[int]) -> list[tuple[int, int]]:
    d = defaultdict(int)
    for x in xs:
        d[x % 3] += x
    total = d[10] + len(d)
    d[5] = total
    return sorted(d.items())


def nested(pairs: list[tuple[str, int]]) -> list[tuple[str, list[tuple[int, int]]]]:
    d: defaultdict[str, dict[int, int]] = defaultdict(dict)
    s = defaultdict(set)
    for k, v in pairs:
        d[k][v] = d[k].get(v, 0) + 1
        s[k].add(v)
    return [(k, sorted(d[k].items())) for k in sorted(d) if len(s[k]) > 0]


def dist(edges: list[tuple[int, int]], n: int) -> list[float]:
    best = defaultdict(lambda: float("inf"))
    best[0] = 0.0
    for a, b in edges:
        if best[a] + 1 < best[b]:
            best[b] = best[a] + 1
    return [best[i] for i in range(n)]


def counted(s: str, k: int) -> tuple[list[tuple[str, int]], int, int, dict[str, int]]:
    c = Counter(s)
    c.update("aab")
    c["z"] += 2
    return c.most_common(k), c["missing"], len(c), dict(c)


def anagram(a: str, b: str) -> bool:
    return dict(Counter(a)) == dict(Counter(b)) if a else b == ""


def pairs(xs: list[int]) -> tuple[list[tuple[int, int]], int, list[tuple[int, int, int]]]:
    total = 0
    for a, b in combinations(xs, 2):
        if a == b:
            continue
        total += a * b
        if total > 1000:
            break
    return list(permutations(xs, 2)), total, list(itertools.combinations(xs, 3))


def products(xs: list[int], s: str) -> tuple[list[str], int]:
    n = 0
    for a, b, c in product(xs, repeat=3):
        n += a * b - c
    return [f"{x}{c}" for x, c in product(xs, s)], n


def chains(a: list[int], b: list[int], c: list[int]) -> tuple[list[int], list[int], list[int]]:
    nested = [a, b, c]
    flat = list(chain(*nested))
    return list(chain(a, b, c)), list(accumulate(flat)), sorted(chain.from_iterable(nested))


def adjacent(xs: list[int]) -> list[int]:
    return [b - a for a, b in itertools.pairwise(xs)]


def topo(edges: list[tuple[str, str]]) -> list[str]:
    graph = defaultdict(list)
    degree: Counter[str] = Counter()
    for a, b in edges:
        graph[a].append(b)
        degree[b] += 1
        degree[a] += 0
    order: list[str] = []

    def visit(n: str) -> None:
        order.append(n)
        for m in graph[n]:
            degree[m] -= 1
            if degree[m] == 0:
                visit(m)

    for n in sorted(degree):
        if degree[n] == 0 and n not in order:
            visit(n)
    return order


def by_loop(xs: list[int]) -> tuple[list[int], int, str]:
    d = defaultdict(list)
    for x in xs:
        d[x % 4].append(x)
    best = 0
    for k in d:
        best = max(best, len(d[k]))
    for k, v in d.items():
        best += k * len(v)
    return [sum(d[k]) for k in sorted(d)], best, str(dict(d))


def direct(a: str, b: str, prices: dict[str, int]) -> tuple[bool, list[tuple[str, int]], int, list[tuple[str, int]]]:
    c = Counter(prices)
    c.update({"x": 3, a: 1})
    top = max(Counter(a).values(), default=0)
    return Counter(a) == Counter(b), Counter(a + b).most_common(2), top, sorted(c.items())
