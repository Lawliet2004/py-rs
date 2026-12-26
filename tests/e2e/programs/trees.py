"""Linked lists and trees built from plain classes with optional fields."""

from __future__ import annotations

from dataclasses import dataclass


class Node:
    def __init__(self, v: int, nxt: Node | None = None) -> None:
        self.v = v
        self.next = nxt


def chain(n: int) -> int:
    head: Node | None = None
    for x in range(n):
        head = Node(x, head)
    total = 0
    cur = head
    while cur is not None:
        total += cur.v
        cur = cur.next
    return total


class Tree:
    def __init__(self, key: int) -> None:
        self.key = key
        self.count = 1
        self.left: Tree | None = None
        self.right: Tree | None = None

    def insert(self, key: int) -> None:
        if key == self.key:
            self.count += 1
        elif key < self.key:
            if self.left is None:
                self.left = Tree(key)
            else:
                self.left.insert(key)
        elif self.right:
            self.right.insert(key)
        else:
            self.right = Tree(key)

    def has(self, key: int) -> bool:
        if key == self.key:
            return True
        child = self.left if key < self.key else self.right
        return child is not None and child.has(key)

    def depth(self) -> int:
        a = self.left.depth() if self.left else 0
        b = self.right.depth() if self.right is not None else 0
        return 1 + max(a, b)

    def walk(self, out: list[int]) -> None:
        if self.left is not None:
            self.left.walk(out)
        out.append(self.key * self.count)
        if self.right is not None:
            self.right.walk(out)


def _height(t: Tree | None) -> int:
    if t is None:
        return 0
    return 1 + max(_height(t.left), _height(t.right))


def _find(t: Tree | None, key: int) -> bool:
    while t is not None:
        if t.key == key:
            return True
        t = t.left if key < t.key else t.right
    return False


def _smallest(t: Tree) -> int:
    while t.left is not None:
        t = t.left
    return t.key


def tree(keys: list[int], probe: int) -> tuple[list[int], int, int, bool, bool, int]:
    root = Tree(keys[0])
    for k in keys[1:]:
        root.insert(k)
    out: list[int] = []
    root.walk(out)
    return out, root.depth(), _height(root), root.has(probe), _find(root, probe), _smallest(root)


class Stack:
    def __init__(self) -> None:
        self.head: Node | None = None
        self.size = 0

    def push(self, v: int) -> None:
        self.head = Node(v, self.head)
        self.size += 1

    def pop(self) -> int:
        if self.head is None:
            raise IndexError("empty stack")
        v = self.head.v
        self.head = self.head.next
        self.size -= 1
        return v

    def peek(self) -> int:
        return self.head.v

    def values(self) -> list[int]:
        out = []
        cur = self.head
        while cur:
            out.append(cur.v)
            cur = cur.next
        return out


def stack(xs: list[int], drop: int) -> tuple[list[int], int, int]:
    s = Stack()
    for x in xs:
        s.push(x)
    total = 0
    for _ in range(drop):
        total += s.pop()
    return s.values(), total, s.peek() + s.size


@dataclass
class Num:
    value: float


@dataclass
class Op:
    name: str
    left: Num | Op
    right: Num | Op


def _value(e: Num | Op) -> float:
    if isinstance(e, Num):
        return e.value
    a, b = _value(e.left), _value(e.right)
    if e.name == "+":
        return a + b
    if e.name == "*":
        return a * b
    raise ValueError(f"unknown operator {e.name}")


def expression(a: float, b: float, name: str) -> float:
    return _value(Op("+", Num(a), Op(name, Num(b), Op("*", Num(2.0), Num(a)))))


@dataclass
class Config:
    limit: int | None = None
    names: list[str] | None = None

    def clear(self) -> None:
        self.limit = None


def optional_fields(limit: int | None, name: str) -> str:
    c = Config(limit)
    out = ""
    if c.limit is not None and c.limit > 3:
        out += str(c.limit + 1)
        c.clear()
        out += str(c.limit is None)
    if c.names is None:
        c.names = []
    c.names.append(name)
    c.names.append(name.upper())
    if c.limit is None:
        c.limit = 5
    else:
        c.limit += 1
    c.limit += 10
    return out + ",".join(c.names) + str(c.limit)


def missing(n: int) -> str:
    s = Stack()
    if n:
        s.push(n)
    try:
        return str(s.peek())
    except AttributeError as exc:
        return str(exc)
