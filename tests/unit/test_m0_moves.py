"""Unit tests for Milestone 0: move checking and borrow/mut-borrow inference."""

from __future__ import annotations

import pytest

from pyrs.decorator import transpile_source
from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module
from pyrs.ir import ParamMode


def _lower(src: str):
    return lower_module(parse_source(src), module_name="m0_test")


def test_use_after_move_rejected_with_hint():
    src = """
    def f() -> int:
        a: list[int] = [1, 2]
        b: list[int] = a
        b.append(3)
        return len(a)
    """
    with pytest.raises(PyrsCompileError, match="'a' may share data with 'b'") as exc_info:
        _lower(src)
    assert "Copy what you need" in str(exc_info.value)


def test_explicit_copy_allows_reuse():
    src = """
    def f() -> int:
        a: list[int] = [1, 2]
        b: list[int] = a.copy()
        b.append(3)
        return len(a) + len(b)
    """
    mod = _lower(src)
    assert len(mod.functions) == 1


def test_shared_value_is_borrowed_or_copied_when_nothing_changes_it():
    src = """
    def f() -> int:
        a: list[int] = [1, 2]
        total = 0
        for _i in range(3):
            b = a
            total += len(b)
        return total + len(a)
    """
    assert _lower(src).functions[0].cursors == frozenset({"b"})

    src = """
    def f() -> list[list[int]]:
        a: list[int] = [1, 2]
        return [a, a]
    """
    assert _lower(src).functions[0].clones == frozenset({"a"})


def test_shared_value_changed_in_loop_rejected():
    src = """
    def f() -> int:
        a: list[int] = [1, 2]
        total = 0
        for _i in range(3):
            b = a
            b.append(1)
            total += len(b)
        return total
    """
    with pytest.raises(PyrsCompileError, match="'a' may share data with 'b'"):
        _lower(src)


def test_reassign_after_move_makes_live_again():
    src = """
    def f() -> int:
        a: list[int] = [1, 2]
        b = a
        a = [10, 20, 30]
        return len(a) + len(b)
    """
    mod = _lower(src)
    assert len(mod.functions) == 1


def test_public_function_writes_container_param_back():
    src = """
    def add_one(xs: list[int]) -> None:
        xs.append(1)
    """
    assert _lower(src).functions[0].params[0].mode == ParamMode.BORROW_MUT


def test_public_mutating_container_param_rejected():
    # New rows would have to become the very objects the caller passed.
    src = """
    def swap(rows: list[list[int]]) -> None:
        rows[0], rows[1] = rows[1], rows[0]
    """
    with pytest.raises(PyrsCompileError, match="Cannot mutate 'list\\[list\\[int\\]\\]'"):
        _lower(src)


def test_same_object_twice_in_result_of_helper_rejected():
    src = """
    def _twice(row: list[int]) -> list[list[int]]:
        return [row, row]

    def f() -> list[list[int]]:
        rows = _twice([1])
        rows[0].append(2)
        return rows
    """
    with pytest.raises(PyrsCompileError, match="may be the same object"):
        _lower(src)


def test_private_helper_mutates_caller_list_via_borrow_mut():
    src = """
    def _push_twice(xs: list[int], v: int) -> None:
        xs.append(v)
        xs.append(v)

    def make_list(v: int) -> list[int]:
        out: list[int] = []
        _push_twice(out, v)
        return out
    """
    mod = _lower(src)
    helper = mod.functions[0]
    assert helper.is_private is True
    assert helper.params[0].mode == ParamMode.BORROW_MUT
    rust_src = transpile_source(src, module_name="m0_mut")
    assert "pub fn _push_twice(xs: &mut Vec<i64>, v: i64)" in rust_src
    assert "_push_twice(&mut out, v)?;" in rust_src
    assert "fn _push_twice(" not in rust_src.split("#[pyo3::pymodule]")[1]


def test_readonly_list_param_inferred_borrow():
    src = """
    def total(xs: list[int]) -> int:
        acc = 0
        for x in xs:
            acc += x
        return acc
    """
    mod = _lower(src)
    assert mod.functions[0].params[0].mode == ParamMode.BORROW
    rust_src = transpile_source(src, module_name="m0_ro")
    assert "pub fn total(xs: &Vec<i64>)" in rust_src
    assert "py.detach(|| core_impl::total(&xs))" in rust_src
