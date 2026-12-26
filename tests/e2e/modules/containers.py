"""Every type that is stored like a list or a set behaves like itself, not like a list or a set."""

from __future__ import annotations

from collections import Counter, deque
from typing import NamedTuple

import pyrs


def q_swap(n: int) -> str:
    x: deque[int] = deque([3, 1, 2, 1])
    x[n], x[0] = x[0], x[n]
    return str(x)


def q_cut(n: int) -> str:
    x: deque[int] = deque([3, 1, 2, 1])
    del x[n:]
    return str(x)


def q_drop(n: int) -> str:
    x: deque[int] = deque([3, 1, 2, 1])
    del x[n]
    return str(x)


def q_order(n: int) -> str:
    x: deque[int] = deque([3, 1, 2, 1])
    return str(sorted(x)) + str(sorted(x, reverse=True)) + str(x)


def q_kind(n: int) -> str:
    x: deque[int] = deque([3, 1, 2, 1])
    return f"{isinstance(x, list)} {isinstance(x, tuple)} {isinstance(x, set)} {isinstance(x, (frozenset, bytes))} {n}"


def q_find(n: int) -> str:
    x: deque[int] = deque([3, 1, 2, 1])
    return str(x.index(n)) + str(x)


def q_same(n: int) -> str:
    x: deque[int] = deque([3, 1, 2, 1])
    return str(x.copy()) + str(n in x)


def b_swap(n: int) -> str:
    x: bytes = b"\x03\x01\x02\x01"
    x[n], x[0] = x[0], x[n]
    return str(x)


def b_cut(n: int) -> str:
    x: bytes = b"\x03\x01\x02\x01"
    del x[n:]
    return str(x)


def b_drop(n: int) -> str:
    x: bytes = b"\x03\x01\x02\x01"
    del x[n]
    return str(x)


def b_order(n: int) -> str:
    x: bytes = b"\x03\x01\x02\x01"
    return str(sorted(x)) + str(sorted(x, reverse=True)) + str(x)


def b_kind(n: int) -> str:
    x: bytes = b"\x03\x01\x02\x01"
    return f"{isinstance(x, list)} {isinstance(x, tuple)} {isinstance(x, set)} {isinstance(x, (frozenset, bytes))} {n}"


def b_find(n: int) -> str:
    x: bytes = b"\x03\x01\x02\x01"
    return str(x.index(n)) + str(x)


def b_same(n: int) -> str:
    x: bytes = b"\x03\x01\x02\x01"
    return str(x.copy()) + str(n in x)


def y_swap(n: int) -> str:
    x: bytearray = bytearray(b"\x03\x01\x02\x01")
    x[n], x[0] = x[0], x[n]
    return str(x)


def y_cut(n: int) -> str:
    x: bytearray = bytearray(b"\x03\x01\x02\x01")
    del x[n:]
    return str(x)


def y_drop(n: int) -> str:
    x: bytearray = bytearray(b"\x03\x01\x02\x01")
    del x[n]
    return str(x)


def y_order(n: int) -> str:
    x: bytearray = bytearray(b"\x03\x01\x02\x01")
    return str(sorted(x)) + str(sorted(x, reverse=True)) + str(x)


def y_kind(n: int) -> str:
    x: bytearray = bytearray(b"\x03\x01\x02\x01")
    return f"{isinstance(x, list)} {isinstance(x, tuple)} {isinstance(x, set)} {isinstance(x, (frozenset, bytes))} {n}"


def y_find(n: int) -> str:
    x: bytearray = bytearray(b"\x03\x01\x02\x01")
    return str(x.index(n)) + str(x)


def y_same(n: int) -> str:
    x: bytearray = bytearray(b"\x03\x01\x02\x01")
    return str(x.copy()) + str(n in x)


def t_swap(n: int) -> str:
    x: tuple[int, ...] = tuple([3, 1, 2, 1])
    x[n], x[0] = x[0], x[n]
    return str(x)


def t_cut(n: int) -> str:
    x: tuple[int, ...] = tuple([3, 1, 2, 1])
    del x[n:]
    return str(x)


def t_drop(n: int) -> str:
    x: tuple[int, ...] = tuple([3, 1, 2, 1])
    del x[n]
    return str(x)


def t_order(n: int) -> str:
    x: tuple[int, ...] = tuple([3, 1, 2, 1])
    return str(sorted(x)) + str(sorted(x, reverse=True)) + str(x)


def t_kind(n: int) -> str:
    x: tuple[int, ...] = tuple([3, 1, 2, 1])
    return f"{isinstance(x, list)} {isinstance(x, tuple)} {isinstance(x, set)} {isinstance(x, (frozenset, bytes))} {n}"


def t_find(n: int) -> str:
    x: tuple[int, ...] = tuple([3, 1, 2, 1])
    return str(x.index(n)) + str(x)


def t_same(n: int) -> str:
    x: tuple[int, ...] = tuple([3, 1, 2, 1])
    return str(x.copy()) + str(n in x)


def l_swap(n: int) -> str:
    x: list[int] = [3, 1, 2, 1]
    x[n], x[0] = x[0], x[n]
    return str(x)


def l_cut(n: int) -> str:
    x: list[int] = [3, 1, 2, 1]
    del x[n:]
    return str(x)


def l_drop(n: int) -> str:
    x: list[int] = [3, 1, 2, 1]
    del x[n]
    return str(x)


def l_order(n: int) -> str:
    x: list[int] = [3, 1, 2, 1]
    return str(sorted(x)) + str(sorted(x, reverse=True)) + str(x)


def l_kind(n: int) -> str:
    x: list[int] = [3, 1, 2, 1]
    return f"{isinstance(x, list)} {isinstance(x, tuple)} {isinstance(x, set)} {isinstance(x, (frozenset, bytes))} {n}"


def l_find(n: int) -> str:
    x: list[int] = [3, 1, 2, 1]
    return str(x.index(n)) + str(x)


def l_same(n: int) -> str:
    x: list[int] = [3, 1, 2, 1]
    return str(x.copy()) + str(n in x)


def f_swap(n: int) -> str:
    x: frozenset[int] = frozenset([3, 1, 2])
    x[n], x[0] = x[0], x[n]
    return str(x)


def f_cut(n: int) -> str:
    x: frozenset[int] = frozenset([3, 1, 2])
    del x[n:]
    return str(x)


def f_drop(n: int) -> str:
    x: frozenset[int] = frozenset([3, 1, 2])
    del x[n]
    return str(x)


def f_order(n: int) -> str:
    x: frozenset[int] = frozenset([3, 1, 2])
    return str(sorted(x)) + str(sorted(x, reverse=True)) + str(x)


def f_kind(n: int) -> str:
    x: frozenset[int] = frozenset([3, 1, 2])
    return f"{isinstance(x, list)} {isinstance(x, tuple)} {isinstance(x, set)} {isinstance(x, (frozenset, bytes))} {n}"


def f_find(n: int) -> str:
    x: frozenset[int] = frozenset([3, 1, 2])
    return str(x.index(n)) + str(x)


def f_same(n: int) -> str:
    x: frozenset[int] = frozenset([3, 1, 2])
    return str(x.copy()) + str(n in x)


def s_swap(n: int) -> str:
    x: set[int] = {3, 1, 2}
    x[n], x[0] = x[0], x[n]
    return str(x)


def s_cut(n: int) -> str:
    x: set[int] = {3, 1, 2}
    del x[n:]
    return str(x)


def s_drop(n: int) -> str:
    x: set[int] = {3, 1, 2}
    del x[n]
    return str(x)


def s_order(n: int) -> str:
    x: set[int] = {3, 1, 2}
    return str(sorted(x)) + str(sorted(x, reverse=True)) + str(x)


def s_kind(n: int) -> str:
    x: set[int] = {3, 1, 2}
    return f"{isinstance(x, list)} {isinstance(x, tuple)} {isinstance(x, set)} {isinstance(x, (frozenset, bytes))} {n}"


def s_find(n: int) -> str:
    x: set[int] = {3, 1, 2}
    return str(x.index(n)) + str(x)


def s_same(n: int) -> str:
    x: set[int] = {3, 1, 2}
    return str(x.copy()) + str(n in x)


class Pair(NamedTuple):
    first: int
    second: str


def n_kind(n: int) -> str:
    x = Pair(n, "b")
    return f"{isinstance(x, tuple)} {isinstance(x, list)} {isinstance(x, Pair)}"


def c_drop(n: int) -> str:
    x = Counter([1, 1, 3])
    del x[n], x[3]
    return str(list(x.items()))


report = pyrs.accelerate()
# compiled: b_find b_kind b_order c_drop f_kind f_order f_same l_cut l_drop l_find l_kind l_order l_same l_swap n_kind q_drop q_kind q_order q_same q_swap s_kind s_order s_same t_find t_kind t_order y_find y_kind y_order y_same y_swap

for name, fn in sorted(globals().items()):
    if name[1:2] == "_" and name[0] in "bcflnqsty":
        for n in (0, 1, 3, 4, 9, -1, -4, -5):
            try:
                print(name, n, fn(n))
            except Exception as exc:
                print(name, n, type(exc).__name__, exc)
