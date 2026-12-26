"""Programs compiled and compared with CPython by test_surface.py."""

import math


def one_ffloor(a: float, b: float) -> float:
    return a // b


def one_fmod(a: float, b: float) -> float:
    return a % b


def one_rnd(a: float, n: int) -> float:
    return round(a, n)


def one_fstr(a: float) -> str:
    return str(a)


def one_ffstr(a: float) -> str:
    return f"{a} {a:.3f} {a:e} {a:g} {a:10.2f} {a:,.2f} {a:.1%}"


def one_ifstr(a: int) -> str:
    return f"{a:05d} {a:,} {a:x} {a:#x} {a:b} {a:>8} {a:<8}| {a:^8} {a:+d}"


def one_dicto(xs: list[str]) -> dict[str, int]:
    d: dict[str, int] = {}
    for i, x in enumerate(xs):
        d[x] = i
    return d


def one_dictit(xs: list[str]) -> list[str]:
    d: dict[str, int] = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    out: list[str] = []
    for k in d:
        out.append(k)
    return out


def one_pflt(s: str) -> float:
    return float(s)


def one_fpow(a: float, b: float) -> float:
    return a**b


def one_idiv(a: int, b: int) -> float:
    return a / b


def one_chain(a: int, b: int, c: int) -> bool:
    return a < b <= c != a


def one_srepr(s: str) -> str:
    return repr(s)


def one_ssplit(s: str) -> list[str]:
    return s.split()


def one_sstrip(s: str) -> str:
    return s.strip()


def one_mathf(x: float) -> float:
    return math.log(x)


def one_mathe(x: float) -> float:
    return math.exp(x)


def one_maths(x: float) -> float:
    return math.sqrt(x) + math.sin(x)


def one_mathp(x: float, y: float) -> float:
    return math.pow(x, y)


def one_mn(xs: list[int]) -> tuple[int, int]:
    return min(xs), max(xs)


def one_mnf(xs: list[float]) -> tuple[float, float]:
    return min(xs), max(xs)


def one_mnab(a: float, b: float) -> tuple[float, float]:
    return min(a, b), max(a, b)


def one_srt(xs: list[float]) -> list[float]:
    return sorted(xs)


def one_srtr(xs: list[tuple[int, str]]) -> list[tuple[int, str]]:
    return sorted(xs, key=lambda t: t[0], reverse=True)


def one_sm(s: str) -> list[str]:
    return s.split(",")


def one_rng(a: int, b: int, c: int) -> int:
    t: int = 0
    for i in range(a, b, c):
        t += i
    return t


def one_rngv(n: int) -> int:
    i: int = -1
    for i in range(n):
        n = 0
        i += 1
    return i


def one_mutit(xs: list[int]) -> int:
    t: int = 0
    ys: list[int] = xs.copy()
    for y in ys:
        t += y
    return t


def one_wh(n: int) -> int:
    c: int = 0
    while n > 0:
        n -= 1
        if n == 3:
            continue
        c += 1
    else:
        c += 100
    return c


def one_tryf(a: int, b: int) -> int:
    r: int = 0
    try:
        r = a // b
    except ZeroDivisionError:
        r = -1
    finally:
        r += 10
    return r


def one_tryret(a: int, b: int) -> int:
    for i in range(3):
        try:
            return a // b
        except ZeroDivisionError as e:
            if i == 2:
                raise ValueError(str(e))
    return 0


def one_cat(x: int) -> str:
    try:
        if x == 0:
            raise KeyError("k")
        if x == 1:
            raise IndexError("i")
        raise OverflowError("o")
    except LookupError:
        return "lookup"
    except ArithmeticError:
        return "arith"


def one_keyerr(d: dict[str, int], k: str) -> str:
    try:
        return str(d[k])
    except KeyError as e:
        return str(e)


def one_booland(a: int, b: int) -> int:
    return a and b


def one_boolor(s: str) -> str:
    return s or "dflt"


def one_setord(xs: list[int]) -> int:
    return len(set(xs))


def one_iadd(xs: list[int], ys: list[int]) -> list[int]:
    out: list[int] = xs.copy()
    out += ys
    out.extend(ys)
    return out


def one_neglen(xs: list[int], i: int) -> int:
    return xs[i]


def one_sl(xs: list[int], a: int, b: int, c: int) -> list[int]:
    return xs[a:b:c]


def one_repl(s: str) -> tuple[str, int, int]:
    return s.replace("", "-"), s.count(""), s.find("")


def one_scmp(a: str, b: str) -> bool:
    return a < b


def one_intf(a: int, b: float) -> tuple[bool, bool]:
    return a == b, a < b


def one_lm(a: list[int], n: int) -> list[int]:
    return a * n


def one_strm(a: str, n: int) -> str:
    return a * n


def one_bigl() -> int:
    return 9223372036854775807 + 0


def g(a: int, b: int = 2) -> int:
    return a * b


def two_deflt(a: int) -> int:
    return g(a) + g(a, 3)


def g2(a: int, b: int) -> int:
    return a - b


def two_kwcall(a: int) -> int:
    return g2(b=a, a=1)


def two_walrus(xs: list[int]) -> int:
    if (n := len(xs)) > 2:
        return n
    return 0


def two_truthy(xs: list[int], s: str, n: int) -> int:
    if not xs:
        return 0
    if s and n:
        return 1
    while n:
        n -= 1
    return 2


def two_aug(n: int) -> int:
    x = n
    x <<= 2
    x |= 1
    x ^= 3
    x //= 2
    x **= 2
    x %= 7
    x >>= 1
    return x


def two_swap(xs: list[int]) -> list[int]:
    ys = xs.copy()
    ys[0], ys[1] = ys[1], ys[0]
    return ys


def two_swapv(a: int, b: int) -> int:
    for i in range(5):
        a, b = b, a + b
    return a


def two_nested(n: int) -> list[list[int]]:
    g: list[list[int]] = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            g[i][j] = i * j
            g[i][j] += 1
    return g


def two_comp2(n: int) -> list[int]:
    return [i * j for i in range(n) for j in range(i) if j % 2 == 0]


def two_comptup(d: dict[str, int]) -> list[str]:
    return [k for k, v in d.items() if v > 1]


def two_compen(xs: list[int]) -> list[int]:
    return [i * x for i, x in enumerate(xs)]


def two_sumgen(xs: list[int]) -> int:
    return sum(x * x for x in xs if x > 1)


def two_maxgen(xs: list[int]) -> int:
    return max(x * x for x in xs)


def two_maxkey(xs: list[str]) -> str:
    return max(xs, key=lambda s: len(s))


def two_maxd(xs: list[int]) -> int:
    return max(xs, default=7)


def two_strit(s: str) -> int:
    n = 0
    for c in s:
        if c in "aeiou":
            n += 1
    return n


def two_joing(xs: list[int]) -> str:
    return ",".join(str(x) for x in xs)


def two_joinm(xs: list[int]) -> str:
    return ",".join([str(x) for x in xs])


def two_star(xs: list[int]) -> int:
    a, *b = xs
    return a + len(b)


def two_slass(xs: list[int]) -> list[int]:
    ys = xs.copy()
    ys[1:2] = [9, 9]
    return ys


def two_match(n: int) -> str:
    match n:
        case 0:
            return "z"
        case 1 | 2:
            return "s"
        case _:
            return "b"


def two_forrev(n: int) -> int:
    t = 0
    for i in reversed(range(n)):
        t = t * 10 + i
    return t


def two_zip3(a: list[int], b: list[int], c: list[int]) -> int:
    t = 0
    for x, y, z in zip(a, b, c):
        t += x * y * z
    return t


def two_enst(a: list[int]) -> int:
    t = 0
    for i, x in enumerate(a, start=1):
        t += i * x
    return t


def two_itup(a: list[tuple[int, int]]) -> int:
    t = 0
    for x, y in a:
        t += x * y
    return t


def two_lam(xs: list[int]) -> list[int]:
    return sorted(xs, key=lambda x: (-x, x))


def two_isq(n: int) -> int:
    return math.isqrt(n) + math.gcd(n, 12)


def two_mhyp(a: float, b: float) -> float:
    return (
        math.hypot(a, b)
        + math.atan2(a, b)
        + math.log2(a)
        + math.asin(0.5)
        + math.tanh(a)
        + math.degrees(a)
    )


def two_mtau() -> float:
    return math.tau + math.log(8, 2) + math.copysign(1.0, -0.0) + math.trunc(2.7)


def two_ddict(xs: list[str]) -> dict[str, list[int]]:
    d: dict[str, list[int]] = {}
    for i, x in enumerate(xs):
        if x not in d:
            d[x] = []
        d[x].append(i)
    return d


def two_dsd(xs: list[str]) -> dict[str, list[int]]:
    d: dict[str, list[int]] = {}
    for i, x in enumerate(xs):
        d.setdefault(x, []).append(i)
    return d


def two_daug(xs: list[str]) -> dict[str, int]:
    d: dict[str, int] = {}
    for x in xs:
        if x in d:
            d[x] += 1
        else:
            d[x] = 1
    return d


def two_dkeys(d: dict[int, int]) -> list[int]:
    return sorted(d.keys()) + sorted(d.values()) + sorted(d)


def two_ditems(d: dict[str, int]) -> list[tuple[str, int]]:
    return sorted(d.items(), key=lambda kv: kv[1])


def two_lcmp(a: list[int], b: list[int]) -> tuple[bool, bool]:
    return a == b, a < b


def two_strj(s: str) -> str:
    out = ""
    for ch in s:
        out += ch.upper()
    return out


def two_ws(xs: list[int], t: int) -> int:
    lo, hi = 0, len(xs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] == t:
            return mid
        elif xs[mid] < t:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def fib(n: int) -> int:
    return n if n < 2 else fib(n - 1) + fib(n - 2)


def two_rec(n: int) -> int:
    return fib(n)


def dr(n: int) -> int:
    return 0 if n == 0 else 1 + dr(n - 1)


def two_deeprec(n: int) -> int:
    return dr(n)


def two_noneret(a: int) -> int | None:
    if a > 0:
        return a
    return None


def two_implnone(a: int) -> int | None:
    if a > 0:
        return a


K = 3


def two_glob(a: int) -> int:
    return a * K


"""mod"""


def two_doc(a: int) -> int:
    """doc"""
    return a


def two_elsefor(xs: list[int]) -> int:
    for x in xs:
        if x == 3:
            break
    else:
        return -1
    return 1


def two_bools(a: bool, b: bool) -> int:
    return a + b


def two_boolxor(a: bool, b: bool) -> bool:
    return a ^ b


def two_exctx(s: str) -> int:
    try:
        return int(s)
    except ValueError:
        return -1
    finally:
        pass


def two_listin(xs: list[str]) -> bool:
    return "a" in xs and "b" not in xs


def two_tupin(c: str) -> bool:
    return c in ("a", "b")


def two_rngneg(n: int) -> list[int]:
    return list(range(n, 0, -1))


def two_lstr(s: str) -> list[str]:
    return list(s)


def two_fnest(w: int, x: float) -> str:
    return f"{x:.{w}f}"


def two_strfmt(x: float) -> str:
    return "{:.2f}".format(x) + "%d" % 3


def two_stripc(s: str) -> str:
    return s.strip("x").lstrip("a").rstrip("b")


def two_mulas() -> int:
    a = b = 3
    a += 1
    return a * b


def two_annot(xs: "list[int]") -> "int":
    return len(xs)


def two_subm(m: list[list[float]], i: int) -> float:
    row = m[i]
    return row[0]


def two_mutloop() -> int:
    xs = [1, 2, 3]
    for x in xs:
        if x < 3 and len(xs) < 6:
            xs.append(x)
    return len(xs)


def three_nie() -> int:
    try:
        raise NotImplementedError("x")
    except RuntimeError:
        return 1


def three_fmt1(x: float) -> str:
    return f"{x:.3}"


def three_fmt2(x: int) -> str:
    return f"{x:x}"


def three_fmt3(x: float) -> str:
    return f"{x:e}"


def three_fmt4(x: float) -> str:
    return f"{x:.2f}"


def three_fmt5(x: float) -> str:
    return f"{x:8}|{x!r}"


def three_fmt6(x: bool, s: str) -> str:
    return f"{x:>6}|{s:>6}|{s!r}|{s:^7}|"


def three_fmt7(x: int) -> str:
    return f"{x:06}|{x:.2f}"


def three_andor(a: int, b: int) -> str:
    x = a and b
    return str(x)


def three_loopi(n: int) -> int:
    i = 0
    for i in range(n):
        pass
    return i


def three_loopx(xs: list[int]) -> int:
    x = -1
    for x in xs:
        if x > 2:
            break
    return x


def three_augpop() -> list[int]:
    ys = [0, 1]
    xs = [10, 20]
    xs[ys.pop()] += 1
    return xs + ys


def three_fin(a: int) -> int:
    x = 0
    for i in range(3):
        try:
            if i == a:
                continue
            x += 1
        finally:
            x += 10
    return x


def three_fin2(a: int) -> int:
    try:
        return a
    finally:
        a = 99


def three_shadow(x: int) -> list[int]:
    ys = [x for x in range(3)]
    return ys + [x]


def three_divm(a: int, b: int) -> tuple[int, int]:
    return a // b, a % b


def three_cmpstr(a: str) -> int:
    return max(1, len(a)) if a != "" else 0


def three_rngbig() -> int:
    t = 0
    for i in range(5, 1):
        t += 1
    return t


def three_evalord(xs: list[int]) -> list[int]:
    ys = xs.copy()
    ys.append(ys.pop() + ys.pop())
    return ys


def three_strcmp3(s: str) -> bool:
    return "a" <= s <= "z"


def three_raisekw() -> str:
    try:
        raise KeyError("k")
    except KeyError as e:
        return str(e)


def three_setdel(xs: list[int]) -> bool:
    s = set(xs)
    s.remove(5)
    return True


def three_tern(a: int) -> int:
    return (1 if a else 2) + 1


def three_neg(a: int) -> int:
    return -(a**2) + (-a) ** 2


def three_shifts(a: int) -> int:
    return ~a >> 1 & 0xFF


def three_kw(type: int, match: int) -> int:
    loop = type
    return loop + match


def three_under(xs: list[int]) -> int:
    t = 0
    for _ in xs:
        t += 1
    return t


def three_whl() -> int:
    i = 0
    while True:
        i += 1
        if i > 5:
            return i


def three_innerloop(n: int) -> int:
    for i in range(n):
        r = i
        for i in range(3):
            r += i
        if i != 2:
            return -1
    return 1


def r4_life(g: list[list[int]], n: int) -> list[list[int]]:
    h = len(g)
    w = len(g[0])
    cur = [row.copy() for row in g]
    for _ in range(n):
        nxt = [[0] * w for _ in range(h)]
        for y in range(h):
            for x in range(w):
                c = 0
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy or dx:
                            c += cur[(y + dy) % h][(x + dx) % w]
                nxt[y][x] = 1 if c == 3 or (c == 2 and cur[y][x]) else 0
        cur = nxt
    return cur


def r4_bfs(g: dict[int, list[int]], s: int) -> dict[int, int]:
    dist = {s: 0}
    q = [s]
    while q:
        u = q.pop(0)
        for v in g.get(u, []):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def r4_grp(ws: list[str]) -> dict[int, list[str]]:
    out = {}
    for w in ws:
        out.setdefault(len(w), []).append(w)
    return out


def r4_grp2(ws: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for w in ws:
        k = "".join(sorted(w))
        if k not in out:
            out[k] = []
        out[k].append(w)
    return out


def r4_matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(x * y for x, y in zip(r, c)) for c in zip(b[0], b[1])] for r in a]


def r4_matm3(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n = len(a)
    c = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ai = a[i]
        for j in range(n):
            t = 0.0
            for k in range(n):
                t += ai[k] * b[k][j]
            c[i][j] = t
    return c


def r4_lcs(a: str, b: str) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if x == y else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def r4_sieve(n: int) -> list[int]:
    s = [True] * (n + 1)
    s[0] = s[1] = False
    for i in range(2, int(n**0.5) + 1):
        if s[i]:
            for j in range(i * i, n + 1, i):
                s[j] = False
    return [i for i, p in enumerate(s) if p]


def r4_mat(x: int) -> str:
    match x:
        case 0:
            return "z"
        case 1 | 2:
            return "s"
        case n if n < 0:
            return "neg"
        case _:
            return "b"


def r4_matt(a: int, b: int) -> str:
    match (a % 3, a % 5):
        case (0, 0):
            return "FB"
        case (0, _):
            return "F"
        case (_, 0):
            return "B"
        case (x, y):
            return f"{x}{y}"


def r4_star(xs: list[int]) -> tuple[int, list[int], int]:
    a, *m, z = xs
    return a, m, z


def r4_wal(xs: list[int]) -> int:
    t = 0
    ys = xs.copy()
    while (n := len(ys)) > 0:
        t += n * ys.pop()
    return t


def r4_tri(xs: list[int]) -> list[tuple[int, int, int]]:
    return [
        (a, b, c) for a in xs for b in xs if a < b for c in xs if b < c and a * a + b * b == c * c
    ]


def r4_topk(d: dict[str, int], k: int) -> list[tuple[str, int]]:
    return sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def r4_mxk(ws: list[str]) -> str:
    return max(ws, key=len)


def r4_mnd(xs: list[int]) -> int:
    return min((x for x in xs if x > 3), default=-1)


def r4_intfloat(xs: list[float]) -> float:
    t = 0
    for x in xs:
        t += x
    return t


def r4_orv(s: str) -> str:
    return s or "dflt"


def r4_opt(d: dict[str, int], k: str) -> int:
    v = d.get(k)
    if v is None:
        return -1
    return v + 1


def r4_opt2(d: dict[str, int], k: str) -> int | None:
    v = d.get(k)
    if v is not None and v > 3:
        return v


def r4_revr(n: int) -> list[int]:
    return [i for i in reversed(range(n))] + list(range(n, 0, -2))


def r4_fmt2(a: str, b: float, n: int) -> str:
    return "{:>8}|{:.3f}|{:05d}".format(a, b, n) + " %5.1f%%" % b + f"{n:,}|{a!r}|{b:e}"


def r4_strl(xs: list[int], d: dict[str, float]) -> str:
    return str(xs) + repr(d) + f"{xs}"


def r4_ds(xs: list[int]) -> int:
    seen = set()
    n = 0
    for x in xs:
        if x in seen:
            n += 1
        seen.add(x)
    return n


def r4_slic(xs: list[int]) -> list[int]:
    ys = xs[:]
    ys[1:3] = [9, 9, 9]
    del ys[0:1]
    ys[len(ys) :] = [7]
    return ys


def r4_jac(g: list[list[float]], it: int) -> list[list[float]]:
    u = [r[:] for r in g]
    n = len(u)
    for _ in range(it):
        v = [r[:] for r in u]
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                v[i][j] = 0.25 * (u[i - 1][j] + u[i + 1][j] + u[i][j - 1] + u[i][j + 1])
        u, v = v, u
    return u


def r4_gauss(m: list[list[float]]) -> float:
    a = [r.copy() for r in m]
    n = len(a)
    det = 1.0
    for i in range(n):
        p = i
        for r in range(i + 1, n):
            if abs(a[r][i]) > abs(a[p][i]):
                p = r
        if a[p][i] == 0:
            return 0.0
        if p != i:
            a[i], a[p] = a[p], a[i]
            det = -det
        det *= a[i][i]
        for r in range(i + 1, n):
            q = a[r][i] / a[i][i]
            for c in range(i, n):
                a[r][c] -= q * a[i][c]
    return det


def r4_qs(xs: list[int]) -> list[int]:
    if len(xs) <= 1:
        return xs
    p = xs[0]
    rest = xs[1:]
    return r4_qs([x for x in rest if x < p]) + [p] + r4_qs([x for x in rest if x >= p])


def r4_perm(xs: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    if not xs:
        return [[]]
    for i in range(len(xs)):
        for p in r4_perm(xs[:i] + xs[i + 1 :]):
            out.append([xs[i]] + p)
    return out


def r4_dsize(d: dict[int, int]) -> int:
    e = d.copy()
    for k in list(e):
        if k % 2:
            del e[k]
    return len(e)


def r4_parse(s: str) -> dict[str, str]:
    out = {}
    for line in s.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def r4_caes(s: str, k: int) -> str:
    return "".join(chr((ord(c) - 97 + k) % 26 + 97) if "a" <= c <= "z" else c for c in s)


def r4_tryf(xs: list[str]) -> int:
    t = 0
    for x in xs:
        try:
            t += int(x)
        except ValueError:
            t -= 1
        else:
            t += 10
        finally:
            t *= 2
    return t


def r4_kmeans(
    ps: list[tuple[float, float]], cs: list[tuple[float, float]], it: int
) -> list[tuple[float, float]]:
    c = cs.copy()
    for _ in range(it):
        sx = [0.0] * len(c)
        sy = [0.0] * len(c)
        n = [0] * len(c)
        for x, y in ps:
            best = min(range(len(c)), key=lambda i: math.hypot(x - c[i][0], y - c[i][1]))
            sx[best] += x
            sy[best] += y
            n[best] += 1
        c = [(sx[i] / n[i], sy[i] / n[i]) if n[i] else c[i] for i in range(len(c))]
    return c


def r4_graph2(n: int, es: list[tuple[int, int]]) -> list[list[int]]:
    g = [[] for _ in range(n)]
    for a, b in es:
        g[a].append(b)
        g[b].append(a)
    return g


def r4_sumb(xs: list[int]) -> int:
    return sum(x > 2 for x in xs) + sum([1 for x in xs if x == 1])


def r4_chain(a: int) -> bool:
    return a in (1, 2, 3) and a not in {2} or a == 7


def r4_zip3(a: list[int], b: list[int], c: list[int]) -> int:
    t = 0
    for i, (x, y) in enumerate(zip(a, b)):
        t += i * x * y
    for x, y, z in zip(a, b, c):
        t += x * y - z
    return t


def r4_whls(n: int) -> int:
    while True:
        n -= 1
        if n < 0:
            return n
        if n == 5:
            break
    else:
        n = 100
    return n * 2


def r4_subarr(m: list[list[int]]) -> int:
    b = m[0]
    for r in m:
        if sum(r) > sum(b):
            b = r
    return b[0]


def c5_c1(xs: list[int]) -> list[int]:
    out = []
    for i in range(3):
        for x in xs:
            out.append(x + i)
        x = 100
        out.append(x)
    return out


def c5_c2(n: int) -> list[int]:
    a = [0, 0]
    i = 0
    i, a[i] = 1, 5
    return a + [i]


def c5_c3(xs: list[int]) -> tuple[int, int]:
    a, b = xs
    return b, a


def c5_c4(s: str) -> tuple[str, str]:
    a, b = s
    return b, a


def _g(a: int, b: int = 2, *, c: int = 3) -> int:
    return a * 100 + b * 10 + c


def c5_c5(x: int) -> list[int]:
    return [_g(x), _g(x, c=1), _g(b=4, a=x), _g(x, 7, c=0)]


def c5_c6(d: dict[str, list[int]]) -> dict[str, list[int]]:
    e = {k: v.copy() for k, v in d.items()}
    e["a"][0] += 5
    e["a"].append(1)
    e["b"] = [3]
    e["b"][0] *= 4
    return e


def c5_c7(xs: list[int]) -> int:
    t = 0
    for i in range(len(xs)):
        if xs[i] < 0:
            continue
        try:
            t += 10 // xs[i]
        except ZeroDivisionError:
            break
        finally:
            t += 1
    else:
        t += 1000
    return t


def c5_c8(a: int, b: int) -> int:
    x = a and b
    y = a or b
    return x * 10 + y


def c5_c9(a: float, b: float) -> tuple[float, float]:
    return max(a, b), min(b, a)


def c5_d1(xs: list[tuple[int, str]]) -> list[str]:
    ys = sorted(xs, key=lambda t: t[0], reverse=True)
    return [s for _, s in ys]


def c5_d2(n: int) -> int:
    i = 7
    for i in range(n):
        for j in range(i):
            pass
    return i


def c5_d3(n: int) -> list[int]:
    out = []
    for i in range(n):
        i *= 2
        out.append(i)
    return out


def c5_d4(s: str) -> int:
    match s:
        case "a" | "b" as x:
            return len(x)
        case "":
            return 0
    return -1


def c5_d5(xs: list[list[int]]) -> int:
    t = 0
    for [a, b] in xs:
        t += a * b
    for i, [a, b] in enumerate(xs):
        t += i * a
    return t


def c5_d7(x: int | None = None) -> int:
    return x if x is not None else -1


def c5_d9(a: list[int], b: list[int]) -> bool:
    return a < b or a == b


def c5_e1(n: int, k: int) -> list[int]:
    return [math.gcd(n, k), math.comb(n, k), math.factorial(k), math.isqrt(n), math.lcm(n, k)]


def c5_e2(xs: list[int]) -> list[int]:
    ys = list(xs)
    ys += [1, 2]
    ys *= 2
    return ys


def c5_e3(s: str) -> list[str]:
    a, *b = s.split(",")
    return b + [a]


def c5_e4(n: int) -> dict[int, int]:
    d = {}
    for i in range(n):
        d[i % 3] = d.get(i % 3, 0) + i
    return dict(sorted(d.items(), key=lambda kv: -kv[1]))


def c5_e5(a: int) -> int:
    x: int | None = None
    if a > 0:
        x = a
    if x and x > 3:
        return x
    if not x:
        return -1
    return x * 2


def c5_e7(xs: list[int]) -> int:
    ys = xs.copy()
    n = 0
    for y in ys:
        n += 1
        if y > 0 and n < 20:
            ys.append(y - 1)
    return n


def c5_e8(s: str) -> str:
    return s[-1] + s[::-1][:2] + s.replace("a", "bb").upper() + s.zfill(6)


def c5_e9(n: int) -> int:
    t = 0
    for i in range(n):
        if i % 2:
            continue
        for j in range(n):
            if j > i:
                break
            t += i * j
        else:
            t += 1
    return t


def c6_l1(xs: list[int]) -> list[int]:
    ys = xs.copy()
    out = []
    for y in ys:
        ys = [9]
        out.append(y)
    return out + ys


def c6_l2(n: int) -> list[list[int]]:
    g = [[1, 2], [3, 4]]
    i = 0
    for x in g[i]:
        i = 1
        g[1].append(x)
    return g


def c6_l3(n: int) -> list[list[int]]:
    g = [[1, 2], [3, 4]]
    for x in g[n]:
        g[n] = [x]
    return g


def c6_l4(n: int) -> list[list[int]]:
    g = [[1, 2], [3, 4]]
    for x in g[n]:
        if len(g[0]) < 6:
            g[0].append(x)
    return g


def c6_l5(n: int) -> int:
    g = [[1, 2], [3, 4]]
    t = 0
    for i, x in enumerate(g[n]):
        g[n] = [0]
        t += i * x
    for a, b in zip(g[0], g[1]):
        g[0].append(a)
        t += a * b
    return t


def c6_l7(g: list[list[str]]) -> str:
    h = [r.copy() for r in g]
    s = ""
    for i in range(len(h)):
        if h[i][0] == h[0][0] and h[i][0] in h[-1]:
            s += h[i][0].upper() + h[i][0]
        h[i][0] = h[0][0] + "x"
        h[i].extend(h[0])
    return s + str(h)


def c6_l8(n: int) -> int:
    g = [[1, 2, 3], [4, 5, 6]]
    t = g[0][g[0].pop() - 2] + g[1].pop() * len(g[1]) + g[1][0]
    t += g[0][g[0][0]] if g[0] == [1, 2] else g[1].pop()
    return t


def _s(xs: list[int]) -> int:
    return sum(xs)


def _m(xs: list[int], v: int) -> int:
    xs.append(v)
    return len(xs)


def c6_l9(n: int) -> list[list[int]]:
    g = [[1, 2], [3]]
    a = _s(g[0]) + _m(g[0], _s(g[1]))
    b = _m(g[1], g[0][-1]) + _s(g[1])
    return g + [[a, b]]


def c6_la(d: dict[str, dict[str, int]]) -> int:
    t = 0
    for k in d:
        for j in d[k]:
            t += d[k][j]
        if "x" in d[k] and d[k] == {"x": 1}:
            t += len(d[k])
    return t


def c6_lb(s: str) -> str:
    out = ""
    for i, c in enumerate(s):
        s = "zz"
        out += c * i
    return out + s


def c6_lc(ts: list[tuple[str, list[int]]]) -> int:
    return sum(ts[i][1][0] + len(ts[i][0]) for i in range(len(ts))) + sum(sum(t[1]) for t in ts)
