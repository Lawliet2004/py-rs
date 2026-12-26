"""Classes whose methods change some fields while others are in use, and other class idioms."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass


class S2_o:
    def __init__(self, xs: list[int]) -> None:
        self.xs = xs
        self.total = 0
        self.log: list[str] = []
    def handle(self, x: int) -> None:
        self.total += x
        self.log.append(f"h{x}")
    def run(self) -> int:
        for x in self.xs:
            self.handle(x)
        return self.total
def g2_o(xs: list[int]) -> tuple[int, list[str]]:
    s = S2_o(xs)
    r = s.run()
    return r, s.log


class S3_o:
    def __init__(self) -> None:
        self.items: list[int] = [3, 1, 2]
        self.count = 0
    def bump(self, xs: list[int]) -> None:
        self.count += len(xs)
    def run(self) -> int:
        self.bump(self.items)
        return self.count
def g3_o() -> int:
    return S3_o().run()


class InsufficientFunds_o(Exception):
    pass
class Acct_o:
    def __init__(self, owner: str, balance: float = 0.0) -> None:
        self.owner = owner
        self.balance = balance
        self.history: list[tuple[str, float]] = []
    def deposit(self, amount: float) -> None:
        if amount <= 0:
            raise ValueError("Deposit must be positive")
        self.balance += amount
        self.history.append(("deposit", amount))
    def withdraw(self, amount: float) -> None:
        if amount > self.balance:
            raise InsufficientFunds_o(f"need {amount - self.balance:.2f} more")
        self.balance -= amount
        self.history.append(("withdraw", amount))
class Bank_o:
    def __init__(self) -> None:
        self.accounts: dict[str, Acct_o] = {}
    def open(self, owner: str, initial: float = 0.0) -> Acct_o:
        if owner in self.accounts:
            raise KeyError(owner)
        account = Acct_o(owner, initial)
        self.accounts[owner] = account
        return account
    def transfer(self, a: str, b: str, amount: float) -> None:
        self.accounts[a].withdraw(amount)
        self.accounts[b].deposit(amount)
    def total(self) -> float:
        return sum(acc.balance for acc in self.accounts.values())
def g7_o(amount: float) -> tuple[float, float, str]:
    bank = Bank_o()
    bank.open("ann", 100.0)
    bank.open("bob")
    msg = "ok"
    try:
        bank.transfer("ann", "bob", amount)
    except InsufficientFunds_o as e:
        msg = str(e)
    return bank.total(), bank.accounts["bob"].balance, msg


@dataclass
class Tok_o:
    kind: str
    text: str
class Lexer_o:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
    def peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""
    def number(self) -> Tok_o:
        start = self.pos
        while self.peek().isdigit():
            self.pos += 1
        return Tok_o("num", self.text[start:self.pos])
    def tokens(self) -> Iterator[Tok_o]:
        while self.pos < len(self.text):
            ch = self.peek()
            if ch.isspace():
                self.pos += 1
            elif ch.isdigit():
                yield self.number()
            else:
                self.pos += 1
                yield Tok_o("op", ch)
class Parser8_o:
    def __init__(self, text: str) -> None:
        self.toks = list(Lexer_o(text).tokens())
        self.i = 0
    def take(self) -> Tok_o | None:
        if self.i < len(self.toks):
            t = self.toks[self.i]
            self.i += 1
            return t
        return None
    def look(self) -> str:
        return self.toks[self.i].text if self.i < len(self.toks) else ""
    def expr(self) -> int:
        v = self.term()
        while self.look() in ("+", "-"):
            op = self.take()
            r = self.term()
            assert op is not None
            v = v + r if op.text == "+" else v - r
        return v
    def term(self) -> int:
        v = self.factor()
        while self.look() in ("*", "/"):
            op = self.take()
            r = self.factor()
            assert op is not None
            v = v * r if op.text == "*" else v // r
        return v
    def factor(self) -> int:
        t = self.take()
        if t is None:
            raise ValueError("unexpected end")
        if t.text == "(":
            v = self.expr()
            self.take()
            return v
        return int(t.text)
def g8_o(text: str) -> int:
    return Parser8_o(text).expr()


class Ev10_o:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.queue: deque[tuple[str, int]] = deque()
    def emit(self, name: str, n: int) -> None:
        self.queue.append((name, n))
    def process(self) -> list[str]:
        out: list[str] = []
        while self.queue:
            name, n = self.queue.popleft()
            self.counts[name] = self.counts.get(name, 0) + 1
            if n > 0:
                self.emit(name, n - 1)
            out.append(f"{name}:{n}")
        return out
def g10_o() -> tuple[list[str], dict[str, int]]:
    e = Ev10_o()
    e.emit("a", 2)
    e.emit("b", 0)
    r = e.process()
    return r, e.counts


class Lru12_o:
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.data: dict[str, int] = {}
        self.hits = self.misses = 0
    def get(self, key: str) -> int | None:
        if key not in self.data:
            self.misses += 1
            return None
        self.hits += 1
        value = self.data.pop(key)
        self.data[key] = value
        return value
    def put(self, key: str, value: int) -> None:
        if key in self.data:
            del self.data[key]
        elif len(self.data) >= self.cap:
            oldest = next(iter(self.data))
            del self.data[oldest]
        self.data[key] = value
def g12_o(keys: list[str]) -> tuple[int, int, dict[str, int]]:
    c = Lru12_o(2)
    for i, k in enumerate(keys):
        if c.get(k) is None:
            c.put(k, i)
    return c.hits, c.misses, c.data


@dataclass
class Num14_o:
    v: float
@dataclass
class Add14_o:
    a: Expr14
    b: Expr14
@dataclass
class Mul14_o:
    a: Expr14
    b: Expr14
Expr14 = Num14_o | Add14_o | Mul14_o
def ev14_o(e: Expr14) -> float:
    match e:
        case Num14_o(v):
            return v
        case Add14_o(a, b):
            return ev14_o(a) + ev14_o(b)
        case Mul14_o(a, b):
            return ev14_o(a) * ev14_o(b)
def g14_o(x: float) -> float:
    return ev14_o(Add14_o(Num14_o(x), Mul14_o(Num14_o(2.0), Num14_o(x))))


class S2_f:
    def __init__(self, xs: list[int]) -> None:
        self.xs = xs
        self.total = 0
        self.log: list[str] = []
    def handle(self, x: int) -> None:
        self.total += x
        self.log.append(f"h{x}")
    def run(self) -> int:
        for x in self.xs:
            self.handle(x)
        for i, x in enumerate(self.xs):
            self.total += i * x
            self.handle(0)
        return self.total
def g2_f(xs: list[int]) -> tuple[int, list[str], list[int]]:
    s = S2_f(xs.copy())
    r = s.run()
    return r, s.log, s.xs


class S2b_f:
    def __init__(self) -> None:
        self.xs = [1, 2]
        self.n = 0
    def handle(self, x: int) -> None:
        self.n += 1
        if self.n < 6:
            self.xs.append(x * 2)
    def run(self) -> list[int]:
        seen: list[int] = []
        for x in self.xs:
            self.handle(x)
            seen.append(x)
        return seen
def g2b_f() -> list[int]:
    return S2b_f().run()


class S2c_f:
    def __init__(self) -> None:
        self.xs = [1, 2]
    def handle(self, x: int) -> None:
        self.xs = [x, x, x]
    def run(self) -> list[int]:
        seen: list[int] = []
        for x in self.xs:
            self.handle(x)
            seen.append(x)
        return seen + self.xs
def g2c_f() -> list[int]:
    return S2c_f().run()


class S2h_f:
    def __init__(self) -> None:
        self.d = {1: 2, 3: 4}
        self.total = 0
    def bump(self, k: int) -> None:
        self.total += self.d[k]
    def run(self) -> int:
        for k in self.d:
            self.bump(k)
        for k, v in self.d.items():
            self.total += v
            self.bump(k)
        for v in self.d.values():
            self.bump(v - 1)
        return self.total
def g2h_f() -> int:
    return S2h_f().run()


class S3_f:
    def __init__(self) -> None:
        self.items: list[int] = [3, 1, 2]
        self.other = [9]
        self.count = 0
        self.names = "abc"
    def bump(self, xs: list[int], n: int) -> None:
        self.count += len(xs) * n
        if n > 100:
            raise ValueError("n")
    def fill(self, xs: list[int], ys: list[int]) -> None:
        for y in ys:
            xs.append(y)
            self.count += 1
    def label(self, s: str) -> str:
        self.count += 1
        return s + str(self.count)
    def run(self) -> int:
        self.bump(self.items, len(self.items))
        self.fill(self.items, self.other)
        self.fill(self.other, self.items)
        self.names = self.label(self.names)
        try:
            self.bump(self.items, 101)
        except ValueError:
            self.count += len(self.items)
        return self.count
def g3_f() -> tuple[int, list[int], list[int], str]:
    s = S3_f()
    n = s.run()
    return n, s.items, s.other, s.names


def move_all_f(src: list[int], dst: list[int]) -> None:
    pass
def _move_f(src: list[int], dst: list[int]) -> None:
    while src:
        dst.append(src.pop())
class S3e_f:
    def __init__(self) -> None:
        self.a = [1, 2, 3]
        self.b: list[int] = []
    def run(self) -> None:
        _move_f(self.a, self.b)
        _move_f(self.b, self.a)
def g3e_f() -> tuple[list[int], list[int]]:
    s = S3e_f()
    s.run()
    _move_f(s.a, s.b)
    return s.a, s.b


class Q4_f:
    def __init__(self, n: int) -> None:
        self.n = n
        self.cols: set[int] = set()
        self.d1: set[int] = set()
        self.d2: set[int] = set()
        self.board: list[int] = []
        self.found: list[list[int]] = []
    def ok(self, r: int, c: int) -> bool:
        return c not in self.cols and r + c not in self.d1 and r - c not in self.d2
    def place(self, r: int) -> None:
        if r == self.n:
            self.found.append(self.board.copy())
            return
        for c in range(self.n):
            if self.ok(r, c):
                self.cols.add(c)
                self.d1.add(r + c)
                self.d2.add(r - c)
                self.board.append(c)
                self.place(r + 1)
                self.cols.remove(c)
                self.d1.remove(r + c)
                self.d2.remove(r - c)
                self.board.pop()
def g4_f(n: int) -> list[list[int]]:
    q = Q4_f(n)
    q.place(0)
    return q.found


class S7_f:
    def __init__(self) -> None:
        self.d = {1: 2, 3: 4}
        self.names = {"a": [1], "b": [2, 3]}
        self.seen: set[int] = {1, 2, 3}
    def run(self) -> None:
        for k in self.d:
            self.d[k] = k * 100
        for k, v in self.d.items():
            self.d[k] = v + 1
        for n in self.names:
            self.names[n].append(len(n))
        for n, vs in self.names.items():
            if len(vs) > 2:
                self.names[n] = []
        for k in list(self.d):
            if k == 1:
                del self.d[k]
        for x in self.seen:
            if x == 2:
                self.seen.remove(x)
                break
def g7_f() -> tuple[dict[int, int], dict[str, list[int]], list[int]]:
    s = S7_f()
    s.run()
    return s.d, s.names, sorted(s.seen)


class S9_f:
    def __init__(self) -> None:
        self.d = {1: 2, 3: 4}
    def drop(self, k: int) -> int:
        return self.d.pop(k)
    def run(self) -> int:
        for k in self.d:
            if k == 3:
                return self.drop(k)
        return 0
def g9_f() -> int:
    return S9_f().run()


@dataclass
class N1_n:
    k: int
    s: str = "x"
def n1_n(xs: list[int], k: int) -> tuple[int, int | None, int]:
    a = next((x for x in xs if x > k), -1)
    b = next((x * 2 for x in xs if x > k), None)
    c = next(iter(xs), 0)
    return a, b, c
def n2_n(xs: list[int]) -> int:
    return next(x for x in xs if x > 5)
def n3_n(d: dict[str, int]) -> tuple[str, str | None]:
    return next(iter(d)), next((k for k, v in d.items() if v == 2), None)
def n4_n(n: int) -> str:
    ps = [N1_n(i, "s" * i) for i in range(n)]
    found = next((p for p in ps if p.k == 2), None)
    if found is None:
        return "none"
    return found.s + str(next(p.k for p in reversed(ps)))
def n5_n(xs: list[str], d: str) -> str:
    return next((x for x in xs if x.startswith("a")), d).upper()


def o1_n(a: list[int] | None, b: list[int]) -> list[int]:
    xs = a or b
    ys = a or [7]
    return xs + ys + (b and [1])
@dataclass
class O3_n:
    n: int = 3
def o3_n(x: O3_n | None) -> int:
    c = x or O3_n()
    return c.n
def o3b_n(k: int) -> int:
    return o3_n(O3_n(k)) + o3_n(None)


class A4_i:
    def __init__(self) -> None:
        self.count = 0
    def ticks(self, n: int) -> Iterator[int]:
        for i in range(n):
            self.count += 1
            yield i
def a4_i(n: int) -> tuple[int, int]:
    a = A4_i()
    t = 0
    for x in a.ticks(n):
        t += x
    return t, a.count


class A8_i:
    def __init__(self, xs: list[int]) -> None:
        self.xs = list(xs)
    def __iter__(self) -> Iterator[int]:
        for x in self.xs:
            yield x
def a8_i(xs: list[int]) -> str:
    a = A8_i(xs)
    for x in a:
        if x == 3:
            break
        if x == 5:
            return "five"
    else:
        return "none"
    for x in a:
        if x > 100:
            raise ValueError(f"big {x}")
    return "broke"


class A9_i:
    def __init__(self, xs: list[int]) -> None:
        self.xs = list(xs)
    def inv(self) -> Iterator[float]:
        for x in self.xs:
            yield 1 / x
def a9_i(xs: list[int]) -> list[float]:
    out: list[float] = []
    try:
        for v in A9_i(xs).inv():
            out.append(v)
    except ZeroDivisionError:
        out.append(-1.0)
    return out


class A10_i:
    def __init__(self, n: int) -> None:
        self.i = 0
        self.n = n
    def __iter__(self) -> A10_i:
        return self
    def __next__(self) -> int:
        if self.i >= self.n:
            raise StopIteration
        self.i += 1
        return self.i
def a10_i(n: int) -> int:
    t = 0
    for x in A10_i(n):
        t += x
    return t


class A11_i:
    def __init__(self, xs: list[int]) -> None:
        self.xs = list(xs)
    def __iter__(self) -> Iterator[int]:
        return iter(self.xs)
def a11_i(xs: list[int]) -> list[tuple[int, int]]:
    a = A11_i(xs)
    return [(i, x) for i, x in enumerate(a)]
def a11b_i(xs: list[int]) -> tuple[int, int, int, set[int], bool]:
    a = A11_i(xs)
    return sum(a), min(a), max(a), set(a), all(x > 0 for x in a)


class A12_i:
    def __init__(self, xs: list[int]) -> None:
        self.xs = list(xs)
    def __iter__(self) -> Iterator[int]:
        return iter(self.xs)
def a12_i(xs: list[int]) -> bool:
    return 3 in A12_i(xs)
