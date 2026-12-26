"""frozenset values, constants and set comparisons, against CPython."""

from __future__ import annotations

from dataclasses import dataclass

_VOWELS = frozenset("aeiou")
_WORDS: frozenset[str] = frozenset({"if", "else"})
_EMPTY: frozenset[int] = frozenset()
def c1(s: str) -> tuple[int, bool, list[str], int]:
    n = sum(1 for c in s if c in _VOWELS)
    return n, s in _WORDS, sorted(set(s) - _VOWELS), len(_EMPTY)
def c2(s: str) -> list[str]:
    return sorted(_VOWELS & set(s)) + sorted(_VOWELS | {"x"})


def v1(xs: list[int]) -> int:
    s = frozenset(xs)
    return len({s, frozenset([1]), frozenset({1})})
def v2(xs: list[list[int]]) -> dict[frozenset[int], int]:
    out: dict[frozenset[int], int] = {}
    for x in xs:
        k = frozenset(x)
        out[k] = out.get(k, 0) + 1
    return out
def v3(a: frozenset[int], b: set[int]) -> tuple[bool, bool, bool, list[int], str]:
    c = a | b
    return a <= c, 3 in a, a.isdisjoint(b), sorted(c - {1}), str(len(frozenset(x for x in a if x > 0)))
def v4(a: frozenset[str]) -> frozenset[str]:
    a |= {"new"}
    return a.union(["z"])
def v5(start: list[int]) -> int:
    seen: set[frozenset[int]] = set()
    todo = [frozenset(start)]
    while todo:
        cur = todo.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for x in cur:
            todo.append(cur - {x})
    return len(seen)
def v6(a: frozenset[int], b: frozenset[int]) -> list[bool]:
    return [a == b, a != b, a < b, a >= b, a.issubset(b), bool(a)]
@dataclass
class T:
    name: str
    tags: frozenset[str] = frozenset()
def v7(t: str) -> tuple[bool, int, bool]:
    x = T("a", frozenset([t]))
    return t in x.tags, len(T("b").tags), x == T("a", frozenset({t}))
def v8(xs: list[tuple[str, str]]) -> set[frozenset[str]]:
    return {frozenset(p) for p in xs}


def k1(a: set[int], b: set[int]) -> list[bool]:
    f = frozenset(b)
    return [a <= b, a < b, a >= b, a > b, a == f, a != f, f == a, f <= a, a == b]
