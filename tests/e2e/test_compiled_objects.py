"""Objects of compiled classes, used directly from Python."""

from __future__ import annotations

import pytest

from pyrs.builder.loader import load_extension
from pyrs.decorator import build_file

SOURCE = """
from __future__ import annotations
from collections.abc import Iterator


class Stack:
    def __init__(self, items: list[int]) -> None:
        self.items = items.copy()
        self._limit = 3

    def __iter__(self) -> Iterator[int]:
        yield from reversed(self.items)

    def __getitem__(self, i: int) -> int:
        return self.items[i]

    def __setitem__(self, i: int, value: int) -> None:
        self.items[i] = value

    def above(self, limit: int) -> Iterator[int]:
        for x in self.items:
            if x > limit:
                yield x

    @property
    def limit(self) -> int:
        return self._limit

    @limit.setter
    def limit(self, value: int) -> None:
        if value < 0:
            raise ValueError("negative limit")
        self._limit = value

    def _fill(self, out: list[int]) -> None:
        out.extend(self.items)

    def filled(self) -> list[int]:
        out: list[int] = []
        self._fill(out)
        return out


class Ticker:
    def __init__(self, n: int) -> None:
        self.n = n
        self.i = 0

    def __iter__(self) -> Ticker:
        return self

    def __next__(self) -> int:
        if self.i >= self.n:
            raise StopIteration
        self.i += 1
        return self.i

    def drain(self) -> Iterator[int]:
        while self.i < self.n:
            self.i += 1
            yield self.i

    def shares(self, total: int = 12) -> Iterator[int]:
        for k in (3, 2, 0, 1):
            yield total // k

    def forever(self) -> Iterator[int]:
        while True:
            yield self.n


def total(n: int) -> int:
    return sum(Stack([n, 1]))


def ticks(n: int) -> tuple[int, list[int], int]:
    t = Ticker(n)
    first = 0
    for x in t:
        first += x
        if x == 2:
            break
    rest = list(t.drain())
    endless = 0
    for x in t.forever():
        endless += x
        if endless > 10:
            break
    return first, rest, endless
"""


@pytest.fixture(scope="module")
def module(tmp_path_factory: pytest.TempPathFactory) -> object:
    path = tmp_path_factory.mktemp("objects") / "objects_mod.py"
    path.write_text(SOURCE)
    art = build_file(path, output_dir=path.parent)
    return load_extension(art.module_name, art.so_path)


def test_iteration(module: object) -> None:
    s = module.Stack([1, 5, 9])  # type: ignore[attr-defined]
    assert list(s) == [9, 5, 1]
    assert [x + 1 for x in s] == [10, 6, 2]
    assert next(iter(s)) == 9
    assert list(s.above(4)) == [5, 9]
    assert module.total(4) == 5  # type: ignore[attr-defined]


def test_items_and_properties(module: object) -> None:
    s = module.Stack([1, 5, 9])  # type: ignore[attr-defined]
    s[0] = 7
    assert s[0] == 7
    with pytest.raises(IndexError):
        s[3]
    s.limit = 8
    assert s.limit == 8
    with pytest.raises(ValueError, match="negative limit"):
        s.limit = -1
    assert s.limit == 8


def test_arguments_changed_in_place_are_refused(module: object) -> None:
    s = module.Stack([1])  # type: ignore[attr-defined]
    assert s.filled() == [1]
    with pytest.raises(TypeError, match="changes its argument 'out' in place"):
        s._fill([])


def test_iterator_class(module: object) -> None:
    t = module.Ticker(3)  # type: ignore[attr-defined]
    assert iter(t) is t
    assert next(t) == 1
    assert list(t) == [2, 3]
    with pytest.raises(StopIteration):
        next(t)
    assert module.ticks(4) == (3, [3, 4], 12)  # type: ignore[attr-defined]


def test_generator_gives_its_values_before_an_error(module: object) -> None:
    shares = module.Ticker(3).shares()  # type: ignore[attr-defined]
    assert iter(shares) is shares
    assert [next(shares), next(shares)] == [4, 6]
    with pytest.raises(ZeroDivisionError):
        next(shares)
    assert list(shares) == []


def test_generators_python_cannot_use(module: object) -> None:
    t = module.Ticker(3)  # type: ignore[attr-defined]
    with pytest.raises(TypeError, match="changes the object while it runs"):
        t.drain()
    with pytest.raises(TypeError, match="never ends"):
        t.forever()
