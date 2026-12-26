"""Unit tests for Milestone 3: @dataclass structs and #[pyclass] codegen."""

from __future__ import annotations

import pytest

from pyrs.decorator import transpile_source
from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module


def _lower(src: str):
    return lower_module(parse_source(src), module_name="m3_unit")


def test_frozen_dataclass_rejects_field_assignment():
    src = """
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Point:
        x: float
        y: float

        def bad(self) -> None:
            self.x = 1.0
    """
    with pytest.raises(PyrsCompileError, match="frozen dataclass"):
        _lower(src)


def test_dataclass_inheritance_flattens_fields():
    src = """
    from dataclasses import dataclass

    @dataclass
    class A:
        x: int

    @dataclass
    class B(A):
        y: int
    """
    by_name = {c.name: c for c in _lower(src).classes}
    assert [f.name for f in by_name["B"].fields] == ["x", "y"]


def test_multiple_inheritance_rejected():
    src = """
    class A:
        def __init__(self) -> None:
            self.x = 1

    class B:
        def __init__(self) -> None:
            self.y = 1

    class C(A, B):
        pass
    """
    with pytest.raises(PyrsCompileError):
        _lower(src)


def test_self_referential_dataclass_boxes_field():
    src = """
    from dataclasses import dataclass

    @dataclass
    class Node:
        val: int
        next: "Node | None" = None
    """
    rs = transpile_source(src, module_name="m3_node")
    assert "pub next: Option<Box<Node>>," in rs
    assert '#[pyclass(name = "Node", eq, from_py_object)]' in rs
