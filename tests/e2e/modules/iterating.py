"""Ordinary Python code that uses compiled classes, generators and functions with callbacks."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pyrs


class Playlist:
    def __init__(self, songs: list[str]) -> None:
        self.songs = songs
        self._volume = 5

    def __iter__(self) -> Iterator[str]:
        return iter(self.songs)

    def __len__(self) -> int:
        return len(self.songs)

    def __contains__(self, song: str) -> bool:
        return song in self.songs

    @property
    def volume(self) -> int:
        return self._volume

    @volume.setter
    def volume(self, value: int) -> None:
        if not 0 <= value <= 11:
            raise ValueError(f"bad volume {value}")
        self._volume = value

    def numbered(self, start: int = 1) -> Iterator[tuple[int, str]]:
        for i, s in enumerate(self.songs, start):
            yield i, s


def countdown(n: int) -> Iterator[int]:
    while n > 0:
        yield n
        n -= 1


def apply(f: Callable[[int], int], xs: list[int]) -> list[int]:
    return [f(x) for x in xs]


def total(n: int) -> int:
    return sum(countdown(n)) + sum(apply(lambda x: x * n, [1, 2, 3]))


def longest(p: Playlist) -> str:
    best = ""
    for song in p:
        if len(song) > len(best):
            best = song
    return best


report = pyrs.accelerate()
# compiled: total


def main() -> None:
    p = Playlist(["b", "aaa", "cc"])
    print(list(p), len(p), "cc" in p, [s.upper() for s in p])
    print(dict(p.numbered()), list(p.numbered(start=5)), next(p.numbered(9)))
    p.volume = 11
    p.volume -= 3
    print(p.volume, longest(p))
    try:
        p.volume = 12
    except ValueError as e:
        print(e, p.volume)
    print(total(4), list(countdown(3)), apply(str.__len__, ["ab"]), next(countdown(2)))
    a, *rest = p
    print(a, rest, sorted(p, key=len))


if __name__ == "__main__":
    main()
