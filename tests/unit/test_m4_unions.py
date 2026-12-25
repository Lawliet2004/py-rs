"""Unit tests for Milestone 4: general union types and isinstance narrowing."""

from __future__ import annotations

import pytest

from pyrs.decorator import transpile_source
from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module


def _lower(src: str):
    return lower_module(parse_source(src), module_name="m4_unit")


def test_unnarrowed_union_arithmetic_rejected():
    src = """
    def bad(x: int | str) -> int:
        return x + 1
    """
    with pytest.raises(PyrsCompileError, match="int \\| str"):
        _lower(src)


def test_union_bool_ordered_before_int_in_enum():
    src = """
    def tag(x: int | bool) -> str:
        if isinstance(x, bool):
            return "bool"
        return "int"
    """
    rs = transpile_source(src, module_name="m4_bool_int")
    assert "pub enum U_Bool_Int {" in rs
    assert rs.index("Bool(bool)") < rs.index("Int(i64)")
