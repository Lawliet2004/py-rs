"""Differential end-to-end tests for Milestone 3: @dataclass -> #[pyclass]."""

from __future__ import annotations

import math

from pyrs import build_file
from pyrs.builder.loader import load_extension

M3_MODULE_SRC = """
from dataclasses import dataclass, field
import math


@dataclass
class Vec2:
    x: float
    y: float = 0.0

    def norm(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y)

    def translate(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy

    @property
    def manhattan(self) -> float:
        return abs(self.x) + abs(self.y)

    @staticmethod
    def origin() -> "Vec2":
        return Vec2(0.0, 0.0)


@dataclass(frozen=True, order=True)
class Score:
    points: int
    name: str


@dataclass
class Bag:
    items: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.items)


@dataclass
class Node:
    val: int
    next: "Node | None" = None


def sum_norms(pts: list[Vec2]) -> float:
    total: float = 0.0
    for p in pts:
        total += p.norm()
    return total


def chain_sum(head: Node | None) -> int:
    total = 0
    cur: Node | None = head
    while cur is not None:
        total += cur.val
        cur = cur.next
    return total


def make_chain(n: int) -> Node | None:
    head: Node | None = None
    for i in range(1, n + 1):
        head = Node(i, head)
    return head
"""


def test_m3_dataclass_differential(tmp_path):
    mod_file = tmp_path / "m3_dc_mod.py"
    mod_file.write_text(M3_MODULE_SRC, encoding="utf-8")
    artifact = build_file(mod_file, output_dir=tmp_path)
    rs_mod = load_extension(artifact.module_name, artifact.so_path)

    py_ns: dict = {}
    exec(M3_MODULE_SRC, py_ns)

    # Construction, defaults, getters, setters, methods, properties, staticmethod, repr
    v_rs = rs_mod.Vec2(3.0, 4.0)
    v_py = py_ns["Vec2"](3.0, 4.0)
    assert math.isclose(v_rs.norm(), v_py.norm(), rel_tol=1e-12)
    assert math.isclose(v_rs.manhattan, v_py.manhattan, rel_tol=1e-12)
    assert repr(v_rs) == repr(v_py)

    v_rs.translate(1.0, -1.0)
    v_py.translate(1.0, -1.0)
    assert (v_rs.x, v_rs.y) == (v_py.x, v_py.y) == (4.0, 3.0)

    v_def = rs_mod.Vec2(5.0)
    assert (v_def.x, v_def.y) == (5.0, 0.0)
    assert rs_mod.Vec2.origin() == rs_mod.Vec2(0.0, 0.0)

    # Frozen + order
    s1 = rs_mod.Score(10, "alice")
    s2 = rs_mod.Score(20, "bob")
    assert s1 < s2 and s2 > s1 and s1 != s2 and s1 == rs_mod.Score(10, "alice")
    assert repr(s1) == repr(py_ns["Score"](10, "alice"))

    # default_factory=list + __len__
    b = rs_mod.Bag()
    assert len(b) == 0
    b2 = rs_mod.Bag([1, 2, 3])
    assert len(b2) == 3

    # Passing list[Vec2] across boundary
    pts_rs = [rs_mod.Vec2(3.0, 4.0), rs_mod.Vec2(6.0, 8.0)]
    pts_py = [py_ns["Vec2"](3.0, 4.0), py_ns["Vec2"](6.0, 8.0)]
    assert math.isclose(rs_mod.sum_norms(pts_rs), py_ns["sum_norms"](pts_py), rel_tol=1e-12)

    # Self-referential Node (Option<Box<Node>>)
    h_rs = rs_mod.make_chain(5)
    h_py = py_ns["make_chain"](5)
    assert rs_mod.chain_sum(h_rs) == py_ns["chain_sum"](h_py) == 15
    assert rs_mod.chain_sum(None) == 0
