"""Recursive functions whose result replaces one of their arguments."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Node:
    key: int
    left: Node | None = None
    right: Node | None = None
    count: int = 1


def _insert(node: Node | None, key: int) -> Node:
    if node is None:
        return Node(key)
    if key < node.key:
        node.left = _insert(node.left, key)
    elif key > node.key:
        node.right = _insert(node.right, key)
    else:
        node.count += 1
        if key < 0:
            raise ValueError(f"negative {key} twice")
    return node


def _smallest(node: Node) -> Node:
    while node.left is not None:
        node = node.left
    return node


def _delete(node: Node | None, key: int) -> Node | None:
    if node is None:
        return None
    if key < node.key:
        node.left = _delete(node.left, key)
    elif key > node.key:
        node.right = _delete(node.right, key)
    else:
        if node.left is None:
            return node.right
        if node.right is None:
            return node.left
        node.key = _smallest(node.right).key
        node.right = _delete(node.right, node.key)
    return node


def _show(node: Node | None) -> str:
    if node is None:
        return "."
    return f"({_show(node.left)}{node.key}x{node.count}{_show(node.right)})"


def tree(keys: list[int], gone: list[int]) -> tuple[str, str]:
    root: Node | None = None
    for k in keys:
        root = _insert(root, k)
    before = _show(root)
    for k in gone:
        root = _delete(root, k)
    return before, _show(root)


def kept_after_error(keys: list[int]) -> tuple[str, list[str]]:
    root: Node | None = None
    errors: list[str] = []
    for k in keys:
        try:
            root = _insert(root, k)
        except ValueError as e:
            errors.append(str(e))
    return _show(root), errors


class Tree:
    def __init__(self) -> None:
        self.root: Node | None = None
        self.size = 0

    def add(self, key: int) -> None:
        self.root = self._add(self.root, key)
        self.size += 1

    def _add(self, node: Node | None, key: int) -> Node:
        if node is None:
            return self._new(key)
        if key < node.key:
            node.left = self._add(node.left, key)
        else:
            node.right = self._add(node.right, key)
        return node

    def _new(self, key: int) -> Node:
        return Node(key)

    def height(self) -> int:
        return self._height(self.root)

    def _height(self, node: Node | None) -> int:
        return 0 if node is None else 1 + max(self._height(node.left), self._height(node.right))


def tree_class(keys: list[int]) -> tuple[str, int, int]:
    t = Tree()
    for k in keys:
        t.add(k)
    return _show(t.root), t.size, t.height()


@dataclass
class Item:
    value: int
    next: Item | None = None


def _merge(a: Item | None, b: Item | None) -> Item | None:
    if a is None:
        return b
    if b is None:
        return a
    if a.value <= b.value:
        a.next = _merge(a.next, b)
        return a
    b.next = _merge(a, b.next)
    return b


def _items(xs: list[int]) -> Item | None:
    head: Item | None = None
    for x in reversed(xs):
        head = Item(x, head)
    return head


def merged(xs: list[int], ys: list[int]) -> list[int]:
    out: list[int] = []
    cur = _merge(_items(xs), _items(ys))
    while cur is not None:
        out.append(cur.value)
        cur = cur.next
    return out


def _without(item: Item | None, value: int) -> Item | None:
    if item is None:
        return None
    item.next = _without(item.next, value)
    return item.next if item.value == value else item


def removed(xs: list[int], value: int) -> list[int]:
    out: list[int] = []
    cur = _without(_items(xs), value)
    while cur is not None:
        out.append(cur.value)
        cur = cur.next
    return out
