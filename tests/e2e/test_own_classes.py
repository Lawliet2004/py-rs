"""`accelerate()` with objects of the module's own classes: Python keeps its classes and objects."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import pyrs

HOME = """
from dataclasses import dataclass


@dataclass
class Spot:
    row: int
    col: int = 0


def step(s: Spot) -> int:
    return s.row + s.col
"""

SOURCE = """
import copy
import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

from own_home import Spot


class Kind(Enum):
    A = 1
    B = 2


class Pair(NamedTuple):
    a: int
    b: float


@dataclass(frozen=True)
class V:
    x: float
    y: float

    def plus(self, o: "V") -> "V":
        return V(self.x + o.x, self.y + o.y)


@dataclass
class P:
    x: int
    kind: Kind = Kind.A
    tags: list[int] = field(default_factory=list)


class Body:
    def __init__(self, pos: V, mass: float) -> None:
        self.pos = pos
        self.mass = mass
        self.vx = 0.0


class Node:
    def __init__(self, value: int, next: "Node | None" = None) -> None:
        self.value = value
        self.next = next


class Num:
    def __init__(self, n: int) -> None:
        self.n = n


class Text:
    def __init__(self, s: str) -> None:
        self.s = s


def shallow(p: P) -> P:
    q = copy.copy(p)
    q.x = 7
    return q


def deep(ps: list[P]) -> list[P]:
    return copy.deepcopy(ps)


def with_x(p: P) -> P:
    return dataclasses.replace(p, x=1)


def same(p: P) -> P:
    return p


def set_x(p: P) -> P:
    p.x = 3
    return p


def pick(ps: list[P]) -> list[P]:
    return [p for p in ps if p.x > 1]


def by_x(ps: list[P]) -> dict[int, P]:
    return {p.x: p for p in ps}


def make(n: int) -> list[P]:
    return [P(i, Kind.B) for i in range(n)]


def move(bs: list[Body], dt: float) -> None:
    for b in bs:
        b.vx += dt * b.mass
        b.pos = b.pos.plus(V(b.vx, 1.0))


def push(b: Body, by: float) -> float:
    b.vx += by
    if by < 0.0:
        raise ValueError("backwards")
    return b.vx


def grow(p: P, by: int) -> int:
    p.x += by
    p.x *= by
    return p.x


def center(bs: list[Body]) -> V:
    c = V(0.0, 0.0)
    for b in bs:
        c = c.plus(b.pos)
    return c


def swap(p: Pair) -> Pair:
    return Pair(int(p.b), float(p.a))


def flip(k: Kind) -> Kind:
    return Kind.B if k == Kind.A else Kind.A


def total(n: Node | None) -> int:
    t = 0
    while n is not None:
        t += n.value
        n = n.next
    return t


def chain(k: int) -> Node | None:
    out: Node | None = None
    for i in range(k):
        out = Node(i, out)
    return out


def weigh(parts: list[Num | Text]) -> int:
    t = 0
    for p in parts:
        t += p.n if isinstance(p, Num) else len(p.s)
    return t


def right(s: Spot) -> Spot:
    return Spot(s.row, s.col + 1)


def first(a: Spot, b: Spot | None = None) -> Spot:
    return a if b is None or a.row < b.row else b
"""


def _load(folder: Path, name: str, source: str) -> ModuleType:
    path = folder / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mods(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[ModuleType, ModuleType]]:
    folder = tmp_path_factory.mktemp("own")
    sys.path.insert(0, str(folder))
    _load(folder, "own_home", HOME)
    python = _load(folder, "own_python", SOURCE)
    rust = _load(folder, "own_rust", SOURCE)
    report = pyrs.accelerate(rust, strict=True)
    assert report.skipped == {}, str(report)
    yield python, rust
    sys.path.remove(str(folder))


def _native(mods: tuple[ModuleType, ModuleType], name: str, *args: Any) -> Any:
    """The result without the fallback, to be sure that compiled code gave it."""
    return getattr(mods[1], name).__pyrs_compiled__(*args)


def test_an_object_that_comes_back_is_the_same_object(mods: tuple[ModuleType, ModuleType]) -> None:
    m = mods[1]
    ps = [m.P(i) for i in range(4)]
    assert _native(mods, "same", ps[0]) is ps[0]
    picked = _native(mods, "pick", ps)
    assert [id(p) for p in picked] == [id(ps[2]), id(ps[3])]
    assert _native(mods, "by_x", ps)[1] is ps[1]
    a, b = m.Spot(1), m.Spot(0)
    assert _native(mods, "first", a, b) is b
    assert _native(mods, "first", a) is a


def test_copies_are_new_objects(mods: tuple[ModuleType, ModuleType]) -> None:
    m = mods[1]
    p = m.P(2, m.Kind.B, [1, 2])
    for name, x in (("shallow", 7), ("with_x", 1)):
        made = _native(mods, name, p)
        assert type(made) is m.P and made is not p
        assert (made.x, made.kind, made.tags) == (x, m.Kind.B, [1, 2])
    made = _native(mods, "deep", [p])
    assert made == [p] and made[0] is not p
    assert (p.x, p.tags) == (2, [1, 2])


def test_made_objects_belong_to_the_python_class(mods: tuple[ModuleType, ModuleType]) -> None:
    m = mods[1]
    made = _native(mods, "make", 2)
    assert made == [m.P(0, m.Kind.B), m.P(1, m.Kind.B)]
    assert all(type(p) is m.P for p in made)
    assert made[0].kind is m.Kind.B
    assert vars(made[0]) == {"x": 0, "kind": m.Kind.B, "tags": []}
    assert repr(made) == repr(mods[0].make(2))
    assert _native(mods, "flip", m.Kind.B) is m.Kind.A
    pair = _native(mods, "swap", m.Pair(1, 2.0))
    assert type(pair) is m.Pair and pair == (2, 1.0)
    v = _native(mods, "center", [m.Body(m.V(1.0, 2.0), 1.0)] * 2)
    assert type(v) is m.V and v == m.V(2.0, 4.0) and hash(v) == hash(m.V(2.0, 4.0))
    spot = _native(mods, "right", m.Spot(1, 2))
    assert type(spot) is sys.modules["own_home"].Spot and spot == m.Spot(1, 3)


def test_changes_reach_the_caller(mods: tuple[ModuleType, ModuleType]) -> None:
    shown = []
    for m, call in (
        (mods[0], lambda n, *a: getattr(mods[0], n)(*a)),
        (mods[1], lambda n, *a: _native(mods, n, *a)),
    ):
        bodies = [m.Body(m.V(float(i), 0.0), 2.0) for i in range(3)]
        others = [id(b) for b in bodies]
        call("move", bodies, 0.5)
        assert [id(b) for b in bodies] == others
        p = m.P(1)
        tags = p.tags
        assert call("set_x", p) is p and p.x == 3 and p.tags is tags
        with pytest.raises(ValueError, match="backwards"):
            call("push", bodies[0], -1.0)
        shown.append([(b.vx, b.mass, repr(b.pos)) for b in bodies])
    assert shown[0] == shown[1]


def test_what_does_not_fit_runs_in_python(mods: tuple[ModuleType, ModuleType]) -> None:
    python, m = mods

    class Louder(m.P):  # type: ignore[name-defined, misc]
        pass

    loud = Louder(5)
    assert m.same(loud) is loud and m.pick([loud]) == [loud]
    results = []
    for mod in (python, m):
        body = mod.Body(mod.V(0.0, 0.0), 1.0)
        twice = [body, body]
        mod.move(twice, 1.0)  # the second visit sees the first
        big = mod.P(2**62)
        grown = mod.grow(big, 3)
        whole = mod.Body(mod.V(0.0, 0.0), 1)  # an int in place of a float
        mod.move([whole], 1.0)
        results.append((body.vx, repr(body.pos), grown, big.x, repr(whole.vx)))
        with pytest.raises(AttributeError):
            half = mod.P(1)
            del half.x
            mod.pick([half])
    assert results[0] == results[1]
    assert results[0][2] == (2**62 + 3) * 3


def test_long_and_circular_chains(mods: tuple[ModuleType, ModuleType]) -> None:
    m = mods[1]
    n = 50
    assert m.total(m.chain(n)) == sum(range(n))
    long = 60_000
    assert m.total(m.chain(long)) == sum(range(long))
    ring = m.Node(1)
    ring.next = m.Node(2, ring)
    with pytest.raises(TypeError, match="more than once|deep"):
        _native(mods, "total", ring)


def test_unions_and_replaced_classes(mods: tuple[ModuleType, ModuleType]) -> None:
    m = mods[1]
    assert _native(mods, "weigh", [m.Num(3), m.Text("four")]) == 7
    with pytest.raises(TypeError):
        _native(mods, "weigh", [m.P(1)])


def test_loading_a_module_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = SOURCE.replace("from own_home import Spot", "").split("def right")[0]
    monkeypatch.syspath_prepend(str(tmp_path))
    for _ in range(2):
        m = _load(tmp_path, "own_again", source)
        assert pyrs.accelerate(m, strict=True).skipped == {}
        assert type(m.make.__pyrs_compiled__(1)[0]) is m.P
        assert m.same.__pyrs_compiled__(m.P(1)).x == 1


def test_a_changed_list_must_not_be_shared(tmp_path: Path) -> None:
    source = """
from dataclasses import dataclass


@dataclass
class Box:
    items: list[int]


def add(xs: list[int], box: Box) -> int:
    xs.append(1)
    return len(box.items)
"""
    m = _load(tmp_path, "own_shared", source)
    assert "could hold" in pyrs.accelerate(m).skipped["add"]
    xs: list[int] = []
    assert m.add(xs, m.Box(xs)) == 1


def test_rust_decorator_with_a_class(tmp_path: Path) -> None:
    source = """
from dataclasses import dataclass

import pyrs


@pyrs.rust
def area(b: "Box") -> float:
    return b.w * b.h


@dataclass
class Box:
    w: float
    h: float
"""
    m = _load(tmp_path, "own_decorated", source)
    assert m.area(m.Box(2.0, 3)) == 6.0
    with pytest.raises(TypeError):
        m.area(3)
