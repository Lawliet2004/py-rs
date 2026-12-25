"""Unit tests for py-rs AST parsing, type checking, mutability, and security validation."""

from __future__ import annotations

import pytest

from pyrs.errors import PyrsCompileError
from pyrs.frontend import lower_module, parse_source
from pyrs.ir import (
    AssignStmt,
    AugAssignStmt,
    DeclLocalStmt,
    ForRangeStmt,
    IfStmt,
    Type,
)


def _lower(src: str, *, checked_overflow: bool = False):
    parsed = parse_source(src, filename="test.py")
    return lower_module(parsed, module_name="test_mod", checked_overflow=checked_overflow)


def test_sum_to_n_ir_and_mutability():
    mod = _lower(
        """
        def sum_to_n(n: int) -> int:
            total: int = 0
            for i in range(n):
                total += i
            return total
        """
    )
    assert len(mod.functions) == 1
    fn = mod.functions[0]
    assert fn.name == "sum_to_n"
    assert fn.return_ty == Type.INT
    assert fn.params[0].name == "n"
    assert fn.params[0].is_mut is False

    assign, loop, _ret = fn.body
    assert isinstance(assign, AssignStmt)
    assert assign.is_declaration is True
    assert assign.is_mut is True
    assert isinstance(loop, ForRangeStmt)
    assert loop.is_mut is False
    assert isinstance(loop.body[0], AugAssignStmt)


def test_param_mutation_marks_param_mut():
    mod = _lower(
        """
        def gcd(a: int, b: int) -> int:
            while b != 0:
                t = b
                b = a % b
                a = t
            return a
        """
    )
    fn = mod.functions[0]
    assert [p.is_mut for p in fn.params] == [True, True]


def test_branch_defined_variable_is_hoisted_without_unnecessary_mut():
    mod = _lower(
        """
        def choose(x: int) -> int:
            if x > 0:
                res = x * 2
            else:
                res = -x
            return res
        """
    )
    fn = mod.functions[0]
    assert isinstance(fn.body[0], DeclLocalStmt)
    assert fn.body[0].name == "res"
    assert fn.body[0].ty == Type.INT
    assert fn.body[0].is_mut is False
    assert isinstance(fn.body[1], IfStmt)


def test_nested_branch_hoisting():
    mod = _lower(
        """
        def nested(a: int, b: int) -> int:
            if a > 0:
                if b > 0:
                    val = 10
                else:
                    val = 20
                return val
            return 0
        """
    )
    fn = mod.functions[0]
    outer_if = fn.body[0]
    assert isinstance(outer_if, IfStmt)
    assert isinstance(outer_if.body[0], DeclLocalStmt)
    assert outer_if.body[0].name == "val"


def test_stringified_future_annotations_supported():
    mod = _lower(
        """
        from __future__ import annotations

        def add(a: int, b: float) -> float:
            return a + b
        """
    )
    fn = mod.functions[0]
    assert fn.params[0].ty == Type.INT
    assert fn.params[1].ty == Type.FLOAT
    assert fn.return_ty == Type.FLOAT


def test_i64_min_literal_supported():
    mod = _lower(
        """
        def min_val() -> int:
            return -9223372036854775808
        """
    )
    assert mod.functions[0].return_ty == Type.INT


def test_sibling_forward_reference_calls_supported():
    mod = _lower(
        """
        def outer(x: int) -> int:
            return helper(x) + 1

        def helper(v: int) -> int:
            return v * 2
        """
    )
    assert [f.name for f in mod.functions] == ["outer", "helper"]


@pytest.mark.parametrize(
    ("src", "expected_fragment"),
    [
        (
            "def f(x) -> int:\n    return 1\n",
            "missing a type annotation",
        ),
        (
            "def f(x: int):\n    return x\n",
            "missing a return type annotation",
        ),
        (
            "def f(x: int) -> int:\n    y = 1\n    y = 'oops'\n    return 0\n",
            "Type mismatch",
        ),
        (
            "def f(x: int) -> int:\n    if x > 0:\n        y = 1\n    return y\n",
            "may be uninitialized",
        ),
        (
            "def f(x: int) -> int:\n    if x > 0:\n        return 1\n",
            "may exit without returning",
        ),
        (
            "def f() -> None:\n    break\n",
            "'break' outside loop",
        ),
        (
            "def f() -> None:\n    continue\n",
            "'continue' outside loop",
        ),
        (
            "def f(s: str) -> int:\n    return eval(s)\n",
            "forbidden in py-rs",
        ),
        (
            "def f(self: int) -> int:\n    return self\n",
            "reserved in Rust",
        ),
        (
            "def f(x: frozenset[int]) -> int:\n    return 0\n",
            "Unsupported type annotation",
        ),
        (
            "def f() -> int:\n    return 9223372036854775808\n",
            "overflows 64-bit",
        ),
        (
            "def f(a: int, b: str) -> int:\n    return a + b\n",
            "not supported for 'int' and 'str'",
        ),
    ],
)
def test_compile_errors(src: str, expected_fragment: str):
    with pytest.raises(PyrsCompileError, match=expected_fragment):
        _lower(src)
