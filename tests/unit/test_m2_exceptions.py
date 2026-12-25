"""Unit tests for Milestone 2: raise, try/except/else/finally, custom exceptions."""

from __future__ import annotations

import pytest

from pyrs.decorator import transpile_source
from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module


def _lower(src: str):
    return lower_module(parse_source(src), module_name="m2_unit")


def test_bare_raise_outside_except_rejected():
    src = """
    def f() -> None:
        raise
    """
    with pytest.raises(PyrsCompileError, match="Bare 'raise' is only allowed inside"):
        _lower(src)


def test_custom_exception_emits_create_exception():
    src = """
    class ParseError(ValueError):
        pass

    def check(x: int) -> int:
        if x < 0:
            raise ParseError(f"neg {x}")
        return x
    """
    rs = transpile_source(src, module_name="m2_exc")
    assert "pyo3::create_exception!(m2_exc, ParseError, pyo3::exceptions::PyValueError);" in rs
    assert "use super::ParseError;" in rs
    assert "CoreError::Custom(1_u32" in rs
