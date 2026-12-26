"""Variables that stand for an element of a list or dict, and changes made through them."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class P1:
    x: float
    v: float
class W1:
    def __init__(self, n: int) -> None:
        self.ps = [P1(float(i), 1.0) for i in range(n)]
    def step(self) -> None:
        for p in self.ps:
            p.x += p.v
    def faster(self) -> None:
        for i, p in enumerate(self.ps):
            p.v *= i
def a1(n: int) -> list[P1]:
    w = W1(n)
    w.step()
    w.faster()
    w.step()
    return w.ps
def a1s(n: int) -> list[str]:
    return [repr(p) for p in a1(n)]


def a2(n: int) -> list[float]:
    ps = [P1b(float(i), 1.0) for i in range(n)]
    for p in ps:
        p.x += 1
        if p.x > 2:
            p.v = 0.0
    return [p.x + p.v for p in ps]
@dataclass
class P1b:
    x: float
    v: float


@dataclass
class P3:
    x: float
    tags: list[str]
def a3(names: list[str]) -> dict[str, float]:
    d = {n: P3(1.0, []) for n in names}
    for p in d.values():
        p.x += 1
        p.tags.append("t")
    for n, p in d.items():
        p.x *= len(n)
    return {k: p.x + len(p.tags) for k, p in d.items()}


class B4:
    def __init__(self) -> None:
        self.acc: dict[str, P4] = {"a": P4(1.0, []), "b": P4(2.0, [])}
        self.fee = 0.5
    def pay(self, who: str, amount: float) -> float:
        acc = self.acc[who]
        acc.x += amount - self.fee
        acc.log.append(f"+{amount}")
        return acc.x
@dataclass
class P4:
    x: float
    log: list[str]
def a4(who: str) -> tuple[float, float, list[str]]:
    b = B4()
    r = b.pay(who, 5.0)
    return r, b.acc["a"].x, b.acc["a"].log


class B5:
    def __init__(self) -> None:
        self.acc: dict[str, P5] = {"a": P5(1.0, [])}
    def pay(self, who: str, amount: float) -> float:
        acc = self.acc.get(who)
        if acc is None:
            self.acc[who] = P5(amount, [])
            return amount
        acc.x += amount
        acc.log.append(f"+{amount}")
        return acc.x
@dataclass
class P5:
    x: float
    log: list[str]
def a5(who: str) -> tuple[float, float, int]:
    b = B5()
    r = b.pay(who, 5.0)
    return r, b.acc["a"].x, len(b.acc)


def a6(n: int) -> list[list[int]]:
    g = [[0] * n for _ in range(n)]
    for i in range(n):
        row = g[i]
        for j in range(n):
            row[j] = i * j
        row.append(i)
    return g


def a7(words: list[str]) -> dict[str, list[str]]:
    d: dict[str, list[str]] = {}
    for w in words:
        group = d.setdefault(w[0], [])
        group.append(w)
        group.sort()
    return d


def a8(n: int) -> list[list[int]]:
    out: list[list[int]] = [[]]
    for i in range(n):
        last = out[-1]
        if len(last) == 2:
            last = []
            out.append(last)
        last.append(i)
    return out


def a9(xs: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for a, b in sorted(xs):
        if out and out[-1][1] >= a:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _hit(p: P10, k: int) -> None:
    p.hp -= k
@dataclass
class P10:
    hp: int
def a10(n: int) -> list[int]:
    ps = [P10(i * 10) for i in range(n)]
    for p in ps:
        _hit(p, 3)
    t = ps[0]
    _hit(t, 1)
    return [p.hp for p in ps]


def a11(n: int) -> list[int]:
    ps = [P11(i * 7 % 5) for i in range(n)]
    best = ps[0]
    for p in ps:
        if p.hp > best.hp:
            best = p
    best.hp = 100
    return [p.hp for p in ps]
@dataclass
class P11:
    hp: int


def a12(n: int, k: int) -> list[int]:
    ps = [P12(i) for i in range(n)]
    for p in ps:
        if p.hp == k:
            p.hp = -1
            break
    found = next((p for p in ps if p.hp == k + 1), None)
    if found is not None:
        found.hp = -2
    return [p.hp for p in ps]
@dataclass
class P12:
    hp: int


class NoFunds(Exception):
    pass
@dataclass
class Acct:
    owner: str
    balance: float
    log: list[str] = field(default_factory=list)
class Bank:
    def __init__(self) -> None:
        self.accts: dict[str, Acct] = {}
        self.total = 0.0
    def open(self, name: str, amount: float) -> None:
        if name in self.accts:
            raise ValueError(f"{name} exists")
        self.accts[name] = Acct(name, amount)
        self.total += amount
    def transfer(self, a: str, b: str, amount: float) -> None:
        src = self.accts[a]
        dst = self.accts[b]
        if src.balance < amount:
            raise NoFunds(f"{a} has {src.balance}")
        src.balance -= amount
        dst.balance += amount
        src.log.append(f"-{amount}")
        dst.log.append(f"+{amount}")
    def interest(self, rate: float) -> None:
        for acct in self.accts.values():
            acct.balance *= 1 + rate
    def rename(self) -> None:
        for name, acct in self.accts.items():
            acct.owner = name.upper()
def bank(a: str, b: str, amount: float) -> tuple[list[tuple[str, float]], list[str]]:
    bk = Bank()
    bk.open("ann", 10.0)
    bk.open("bob", 5.0)
    bk.transfer(a, b, amount)
    bk.interest(0.5)
    bk.rename()
    return [(x.owner, x.balance) for x in bk.accts.values()], bk.accts["ann"].log


def neg(i: int) -> list[list[int]]:
    g = [[1], [2], [3]]
    row = g[i]
    row.append(9)
    g[0].append(7)
    row.append(8)
    return g


def idx(words: list[str]) -> dict[str, list[int]]:
    d: dict[str, list[int]] = {}
    for i, w in enumerate(words):
        hits = d.get(w)
        if hits is None:
            hits = []
            d[w] = hits
        hits.append(i)
    return d


def grow(n: int) -> list[list[int]]:
    xs = [[1], [2]]
    for x in xs:
        x.append(0)
        if len(xs) < n:
            xs.append([len(xs)])
    return xs


def rez(n: int) -> list[list[int]]:
    a = [[i] for i in range(n)]
    b = [[-i] for i in range(n + 1)]
    for x in reversed(a):
        x.append(len(x))
    for i, x in enumerate(a, 5):
        x.append(i)
    for x, y in zip(a, b):
        x.append(y[0])
        y.append(x[0])
    return a + b


def bce(n: int) -> tuple[list[list[int]], int]:
    a = [[i] for i in range(6)]
    r = 0
    for x in a:
        if x[0] == 1:
            continue
        if x[0] == n:
            x.append(100)
            break
        x.append(-1)
    else:
        r = 5
    return a, r


def two(i: int, j: int) -> list[list[int]]:
    g = [[0], [1], [2]]
    a = g[i]
    b = g[j]
    a.append(5)
    b.append(len(a))
    a.append(len(b))
    return g


@dataclass
class Cell:
    hits: int
    tags: dict[str, list[int]]
def nest(n: int) -> list[Cell]:
    cells = [Cell(0, {}) for _ in range(3)]
    for k in range(n):
        c = cells[k % 3]
        c.hits += 1
        t = c.tags.setdefault("k", [])
        t.append(k)
    return cells
def nest2(n: int) -> list[str]:
    return [repr(c) for c in nest(n)]


@dataclass
class Item:
    name: str
    qty: int
class Cart:
    def __init__(self) -> None:
        self.items: list[Item] = []
    def add(self, name: str, qty: int) -> None:
        found = next((i for i in self.items if i.name == name), None)
        if found is None:
            self.items.append(Item(name, qty))
        else:
            found.qty += qty
def cart(names: list[str]) -> list[tuple[str, int]]:
    c = Cart()
    for i, n in enumerate(names):
        c.add(n, i)
    return [(i.name, i.qty) for i in c.items]


@dataclass
class Item2:
    name: str
    qty: int
def bestc(vals: list[int]) -> list[tuple[str, int]]:
    items = [Item2(str(v), v) for v in vals]
    best: Item2 | None = None
    for it in items:
        if best is None or it.qty > best.qty:
            best = it
    if best is not None:
        best.qty = 1000
    return [(i.name, i.qty) for i in items]


def tr(k: str) -> tuple[dict[str, list[int]], str]:
    d = {"a": [1], "b": [2]}
    msg = ""
    try:
        v = d[k]
        v.append(5)
        v.append(10 // (len(v) - 3))
    except KeyError as e:
        msg = f"no {e}"
    except ZeroDivisionError:
        msg = "zero"
    return d, msg


def _scale(row: list[float], f: float) -> None:
    for i in range(len(row)):
        row[i] *= f
def elim(m: list[list[float]]) -> list[list[float]]:
    a = [r[:] for r in m]
    n = len(a)
    for c in range(n):
        piv = a[c]
        _scale(piv, 1 / piv[c])
        for r in range(n):
            if r != c:
                row = a[r]
                f = row[c]
                for k in range(n):
                    row[k] -= f * piv[k]
    return a


def once(n: int) -> tuple[list[list[int]], list[int]]:
    g: list[list[int]] = [[], [], []]
    seen: list[int] = []
    i = 0
    row = g[i]
    i = 2
    row.append(i)
    seen.append(len(row))
    return g, seen


def sdef(ks: list[str]) -> dict[str, dict[str, int]]:
    d: dict[str, dict[str, int]] = {}
    for k in ks:
        inner = d.setdefault(k[0], {})
        inner[k] = inner.get(k, 0) + 1
    return d
