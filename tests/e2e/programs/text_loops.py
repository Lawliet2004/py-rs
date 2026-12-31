"""Loops that index a text, or that only read rows, without copying either."""


def pick(s: str, at: list[int]) -> str:
    out: str = ""
    for i in at:
        out += s[i]
    return out


def cut(s: str, starts: list[int], stops: list[int]) -> list[str]:
    out: list[str] = []
    for a in starts:
        for b in stops:
            out.append(s[a:b])
            out.append(s[a:] + "|" + s[:b])
    return out


def shrink(s: str) -> list[str]:
    out: list[str] = []
    while len(s) > 0:
        out.append(s[0] + s[-1])
        s = s[1:]
    return out


def changes_inside(s: str) -> str:
    out: str = ""
    for i in range(len(s)):
        out += s[i]
        if i == 1:
            s = "é" + s
    return out


def grows(s: str, n: int) -> str:
    i: int = 0
    while i < len(s) and i < n:
        if s[i] in "aé":
            s += s[i] + "b"
        i += 1
    return s


def lines(texts: list[str]) -> list[int]:
    out: list[int] = []
    for s in texts:
        n: int = 0
        for i in range(len(s)):
            if s[i] == "é" or s[i] == " ":
                n += i
        out.append(n)
    return out


def shadowed(s: str, others: list[str]) -> list[str]:
    out: list[str] = []
    for i in range(2):
        out.append(s[i])
        out += [s[i] for s in others]
        out.append(s[i])
    return out


def in_comprehension(s: str) -> list[int]:
    return [ord(s[i]) for i in range(len(s)) if not s[i].isdigit()]


def total(s: str) -> int:
    return sum(1 for i in range(len(s)) if s[i] == s[len(s) - 1 - i])


def ranges(s: str) -> list[bool]:
    out: list[bool] = []
    for i in range(len(s)):
        out.append("a" <= s[i] <= "z")
        out.append("a" <= s[i].lower() < "é" != s)
        out.append(s[i].isalpha() and s[i : i + 2] not in "abc")
    return out


def scores(s: str, table: dict[str, int]) -> int:
    n: int = 0
    for i in range(len(s)):
        n += table[s[i]]
    return n


def windows(s: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in range(len(s) - 1):
        out[s[i : i + 2]] = out.get(s[i : i + 2], 0) + 1
    return out


def finds(s: str, c: str) -> str:
    for i in range(len(s)):
        if s[i] == c:
            return s
    return c


def keeps(s: str) -> list[str]:
    out: list[str] = []
    for i in range(len(s)):
        try:
            out.append(s[i + 2])
        except IndexError as e:
            out.append(str(e))
            out.append(s)
    return out


def row_sum(rows: list[dict[str, int]]) -> int:
    n: int = 0
    for row in rows:
        n += row["a"] + row["b"]
    return n


def row_sums(rows: list[list[int]]) -> list[int]:
    return [row[0] * len(row) for row in rows] + [sum(row[-1] for row in rows)]


def row_parts(rows: list[dict[str, list[int]]]) -> list[list[int]]:
    out: list[list[int]] = []
    for row in rows:
        part: list[int] = list(row["a"])
        part.append(len(row))
        out.append(part)
    return out


def row_changes(rows: list[list[int]]) -> int:
    n: int = 0
    own: list[list[int]] = [list(r) for r in rows]
    for row in own:
        row[0] += 1
        n += row[0]
    for row in own:
        n += row[0]
    return n


def row_kept(rows: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for row in rows:
        if row[0] > 1:
            out.append(list(row))
    return out


def list_grows(n: int) -> int:
    rows: list[list[int]] = [[1, 2]]
    s: int = 0
    for row in rows:
        s += row[0]
        if len(rows) < n:
            rows.append([row[1], row[0] + row[1]])
    return s


def characters(s: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in s:
        if c.isalpha() or c.isspace() or c in "0123'\\\n":
            out[c] = out.get(c, 0) + ord(c)
        elif "a" <= c < "é" and c != "z" and c not in s[1:]:
            out[c + c] = len(c)
    return out


def rebuilt(s: str) -> str:
    out: str = ""
    for i in range(len(s)):
        c = s[i]
        if c.isupper() or c.islower() or c.isdigit():
            out += c
        else:
            out += "[" + c + str(i) + f"{c}{i}{c!r}" + c.upper() + "{}" + "]"
        out += s[i : i + 2]
    return out


def looked_up(s: str, table: dict[str, int]) -> list[int]:
    return [table[c] for c in s] + [table[s[i]] for i in range(len(s))]


def kept_characters(s: str) -> list[str]:
    seen: list[str] = [c for c in s if c not in "aeiou"]
    marks: set[str] = {c for c in s}
    last: str = ""
    for i, c in enumerate(s):
        if i > 0 and c == last:
            seen.append(c)
        last = c
    seen.append(last + str(len(marks)))
    return seen


def used_after(s: str) -> str:
    c: str = "none"
    for c in s:
        if c == "é":
            break
    return c


def compared(s: str) -> list[bool]:
    return [s[i] < s[i - 1] for i in range(1, len(s))] + [any(c == "x" for c in s)]


def counters(n: int) -> list[int]:
    total: int = 0
    down: int = 5
    big: int = 9223372036854775800
    for i in range(n):
        total += 3
        down -= 2
        k = (i * 7919 + 13) % 1000
        total += k * k - i % 7
        big += 1
    return [total, down, big, n * n]


def division(n: int) -> list[int]:
    return [n // 1, n // 2, n % 2, n // 8, n % 8, n // 7, n % 7, n // 1000, n % 1000, n % 1]


def depth(n: int) -> int:
    if n == 0:
        return 0
    return other(n - 1) + 1


def other(n: int) -> int:
    return depth(n)
