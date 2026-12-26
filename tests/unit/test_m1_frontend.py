"""Unit tests for Milestone 1: Optional, set, comprehensions, f-strings, builtins, Final."""

from __future__ import annotations

import pytest

from pyrs.decorator import transpile_source
from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module


def _lower(src: str):
    return lower_module(parse_source(src), module_name="m1_unit")


def test_optional_narrowing_and_early_return():
    src = """
    def unwrap_or_zero(x: int | None) -> int:
        if x is None:
            return 0
        return x + 1
    """
    mod = _lower(src)
    assert len(mod.functions) == 1
    rs = transpile_source(src, module_name="m1_opt")
    assert "Option<i64>" in rs


def test_optional_unhashable_set_rejected():
    src = """
    def bad() -> set[float]:
        return {1.0}
    """
    with pytest.raises(PyrsCompileError, match="not hashable"):
        _lower(src)


def test_unsupported_fstring_spec_rejected():
    src = """
    def bad(x: int) -> str:
        return f"{x:q}"
    """
    with pytest.raises(PyrsCompileError, match="Unsupported f-string format spec"):
        _lower(src)


def test_final_constant_emits_pub_const():
    src = """
    from typing import Final

    LIMIT: Final = 1024
    LABEL: Final[str] = "ok"

    def check(x: int) -> str:
        if x < LIMIT:
            return LABEL
        return "big"
    """
    rs = transpile_source(src, module_name="m1_const")
    assert "pub const C_LIMIT: i64 = 1024_i64;" in rs
    assert 'pub const C_LABEL: &str = "ok";' in rs
