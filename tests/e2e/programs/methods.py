def finds(s: str, t: str, a: int, b: int) -> tuple[int, int, int, bool, bool]:
    return s.find(t, a), s.rfind(t, a, b), s.count(t, a, b), s.startswith(t, a), s.endswith(t, a, b)


def index_from(s: str, t: str, a: int) -> int:
    return s.index(t, a)


def pads(s: str, n: int) -> list[str]:
    return [s.ljust(n, "*"), s.rjust(n, "."), s.center(n, "-"), s.expandtabs(), s.expandtabs(3)]


def splits(s: str, n: int) -> list[list[str]]:
    return [
        s.split(",", n),
        s.rsplit(",", n),
        s.split(maxsplit=n),
        s.split(None),
        s.split(sep=","),
        s.split(None, n),
    ]


def repl(s: str, n: int) -> str:
    return s.replace("a", "bb", n)


def multi(s: str) -> tuple[bool, bool]:
    return s.startswith(("ab", "x")), s.endswith((".py", ".rs"))


def classes(s: str) -> list[bool]:
    return [
        s.isalpha(), s.isdigit(), s.isdecimal(), s.isnumeric(), s.isalnum(),
        s.isupper(), s.islower(), s.isascii(),
    ]


def set_ops(a: set[int], xs: list[int]) -> list[list[int]]:
    b = a.union(xs)
    c = a.intersection(xs)
    d = a.difference(xs, [100])
    e = set(a)
    e.difference_update(xs)
    f = set(a)
    f.intersection_update({1, 2, 3})
    g = set(a)
    g.symmetric_difference_update(set(xs))
    g.update([7, 8])
    return [sorted(b), sorted(c), sorted(d), sorted(e), sorted(f), sorted(g)]


def set_preds(a: set[int], xs: list[int]) -> tuple[bool, bool, bool]:
    return a.issubset(xs), a.issuperset(xs), a.isdisjoint(xs)


def tup(t: tuple[int, int, int], v: int) -> tuple[int, int]:
    return t.count(v), t.index(v)


def lst(xs: list[int], v: int, a: int, b: int) -> tuple[int, int]:
    return xs.index(v, a), xs.index(v, a, b)


def anyall(xs: list[int], ys: list[str]) -> tuple[bool, bool, bool, bool]:
    return any(xs), all(xs), any(ys), all(ys)


def keyed(a: str, b: str) -> tuple[str, str]:
    return max(a, b, key=len), min(a, b, key=len)


def kinds(x: int, xs: list[int]) -> tuple[bool, bool, bool]:
    return isinstance(x, int), isinstance(xs, list), isinstance(x, str)


def boolint(b: bool) -> tuple[bool, bool]:
    return isinstance(b, int), isinstance(b, (int, str))


def upd(d: dict[str, int]) -> dict[str, int]:
    e = dict(d)
    e.update(a=1, z=2)
    return e
