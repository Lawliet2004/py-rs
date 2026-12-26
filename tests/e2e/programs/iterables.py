"""Classes that can be iterated over, and methods that are generators."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass


class Bag:
    def __init__(self, items: list[int]) -> None:
        self.items = list(items)

    def __iter__(self) -> Iterator[int]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def big(self, limit: int = 2) -> Iterator[int]:
        for x in self.items:
            if x > limit:
                yield x


@dataclass
class Cell:
    value: str
    next: Cell | None = None


class LinkedList:
    def __init__(self, values: list[str]) -> None:
        self.head: Cell | None = None
        self.size = 0
        for v in reversed(values):
            self.push(v)

    def push(self, value: str) -> None:
        self.head = Cell(value, self.head)
        self.size += 1

    def __iter__(self) -> Iterator[str]:
        cell = self.head
        while cell:
            yield cell.value
            cell = cell.next

    def pairs(self) -> Iterator[tuple[int, str]]:
        i = 0
        for v in self:
            yield i, v
            i += 1


@dataclass
class Tree:
    key: int
    left: Tree | None = None
    right: Tree | None = None

    def insert(self, key: int) -> None:
        if key < self.key:
            if self.left is None:
                self.left = Tree(key)
            else:
                self.left.insert(key)
        elif self.right is None:
            self.right = Tree(key)
        else:
            self.right.insert(key)

    def __iter__(self) -> Iterator[int]:
        if self.left:
            yield from self.left
        yield self.key
        if self.right:
            yield from self.right

    def levels(self, depth: int = 0) -> Iterator[tuple[int, int]]:
        yield depth, self.key
        for child in (self.left, self.right):
            if child is not None:
                yield from child.levels(depth + 1)


def bags(xs: list[int]) -> tuple[int, list[int], int, list[int], bool]:
    bag = Bag(xs)
    total = 0
    for x in bag:
        total += x
    return total, sorted(bag), len(bag), [x * 2 for x in bag.big()], any(x > 5 for x in bag)


def first_big(xs: list[int], limit: int) -> int | None:
    for x in Bag(xs).big(limit):
        return x
    return None


def linked(words: list[str]) -> tuple[list[str], str, dict[str, int], int]:
    ll = LinkedList(words)
    ll.push("new")
    longest = max(ll, key=len)
    return list(ll), longest, {w: i for i, w in ll.pairs()}, ll.size


def tree(keys: list[int], stop: int) -> tuple[list[int], int, list[tuple[int, int]]]:
    root = Tree(keys[0])
    for k in keys[1:]:
        root.insert(k)
    count = 0
    for k in root:
        if k >= stop:
            break
        count += k
    return list(root), count, list(root.levels())
