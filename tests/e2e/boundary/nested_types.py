"""Containers inside containers, as parameters, results and fields."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Color(Enum):
    RED = 1
    BLUE = 2


@dataclass(frozen=True)
class Point:
    x: int
    name: str


@dataclass
class Holder:
    colors: set[Color]
    points: set[Point]
    pairs: set[tuple[Color, int]]
    groups: frozenset[tuple[int, ...]]
    maybe: set[Color | None]


@dataclass(frozen=True)
class Keys:
    version: tuple[int, tuple[int, ...], tuple[tuple[int, str], ...]]
    words: frozenset[bytes]
    table: tuple[frozenset[int], tuple[str, ...]]


def version_key(
    epoch: int, release: tuple[int, ...]
) -> tuple[int, tuple[int, ...], tuple[tuple[int, str], ...]]:
    end = len(release)
    while end > 0 and release[end - 1] == 0:
        end -= 1
    return epoch, release[:end], tuple((n, str(n)) for n in release)


def make_keys(release: tuple[int, ...], words: frozenset[bytes]) -> Keys:
    return Keys(version_key(0, release), words, (frozenset(release), ("a", "b")))


def read_keys(keys: Keys) -> tuple[int, int, int]:
    return len(keys.version[2]), len(keys.words), len(keys.table[0])


def make_holder(colors: set[Color], points: set[Point]) -> Holder:
    pairs = {(c, 1) for c in colors}
    groups = frozenset(tuple(range(p.x)) for p in points)
    return Holder(colors, points, pairs, groups, {None})


def same_holder(holder: Holder) -> Holder:
    return holder


def by_group(groups: dict[frozenset[bytes], int]) -> dict[frozenset[bytes], int]:
    return {k: v + 1 for k, v in groups.items()}


@dataclass(frozen=True, order=True)
class Rank:
    level: int | None
    tags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Reading:
    value: float
    source: int | str


@dataclass(frozen=True, eq=False)
class Token:
    text: str


@dataclass(order=True)
class Entry:
    key: tuple[int, str]
    data: bytes


def same_level(a: Rank, b: Rank) -> bool:
    return a == b


def describe(reading: Reading, token: Token) -> str:
    return f"{reading} {token.text}"


def smallest(entries: list[Entry]) -> Entry:
    return min(entries)
